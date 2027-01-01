#pragma once
// fork: the MoE placement (common.cpp, common_moe_cache_auto_impl): the expert cache with its VRAM pool, or the stock placement. test: tests/test-estimate-fork.cpp "moe place"
// Owner ("static ctx is nonsense"): the pool and the expert cache run always, also when the model fits the VRAM: the context grows in the pool,
// the prompt and decode share the VRAM, a draft's weights sit in the pool. Until then a model that fit the free VRAM (plus 1 GiB a card) or stayed within
// 1.25x of it ran stock with a static context (release b16903: Inkling 2 Mini and Qwen3.6 "fits VRAM (stock)", the draft's weights outside the pool).
// Stock stays only where the cache cannot run: no GPU, GPU memory shared with RAM (the cache would copy RAM to RAM), --moe off, a model with no layer the
// cache holds (no gate expert tensor: every expert would run from RAM on the CPU; a merged ffn_gate_up_exps is held, split in place, Inkling 2), and no room
// for the cache after the non-expert weights, the KV and the compute buffers. --moe on forces the cache past the last two VRAM checks, never onto a model it
// cannot hold.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct moe_place { bool cache; std::string why; };

// mode: --moe mode= ("stock" = --moe off, "cache" = --moe on, else automatic); cacheable: some layer has expert tensors the cache holds (moe_cache_holds_tensor);
// cache_need: bytes the cache needs before its first slot (non-expert weights, KV, compute buffers); vram_free: free VRAM over the GPUs in use
// fits: the model plus 1 GiB a card fits the free VRAM. A model with no layer the cache holds runs stock only then: past the VRAM the stock placement had no layer
// on the GPU and refused to start (Inkling 2 Mini on an 8 GB 4060, release rel_dense_q6), where the cache path ran 448 i/s 24.7 o/s (rel_fix_8gb2_w10)
static inline moe_place moe_place_pick(int n_gpu, bool shared_ram, const std::string & mode, bool cacheable, double cache_need, double vram_free, bool fits = true) {
    const double GiB = 1073741824.0;
    char b[200];
    if (n_gpu == 0)         { return { false, "no GPU" }; }
    if (mode == "stock")    { return { false, "set by hand: --moe off" }; }
    if (!cacheable && fits) { return { false, "no layer has the gate, up and down expert tensors the expert cache holds" }; }
    if (mode == "cache")    { return { true,  "set by hand: --moe on" }; }
    if (shared_ram)         { return { false, "GPU memory not faster than RAM: the cache would copy RAM to RAM" }; }
    if (cache_need > vram_free) {
        snprintf(b, sizeof b, "the cache cannot fit: %.1f GiB needed for non-expert weights, KV and compute buffers > free VRAM %.1f GiB", cache_need / GiB, vram_free / GiB);
        return { false, b };
    }
    snprintf(b, sizeof b, "the pool always: %.1f GiB for non-expert weights, KV and compute buffers, the experts in the rest of the free VRAM %.1f GiB", cache_need / GiB, vram_free / GiB);
    return { true, b };
}

// The weights of the layers the fit gave the card (the last n_gpu_layers - 1 of n_layer, the output is one more), as a tensor override pattern. Empty: the whole model is on
// the card or none of it is, nothing has to move.
// does the fit count the draft when it places the target's layers? Not for a dense model in the pool: the draft lives there and leaves for a KV that needs its room, while a layer
// the fit puts in RAM stays there (Bonsai 27B on 8 GB: a 228 MiB draft cost 3 layers, 23 against 31 answer tokens/s without a draft)
static inline bool fit_counts_draft(bool draft, int movable_layers) { return draft && movable_layers == 0; }
// whole_moves: a model that is whole on the cards moves too (dense_entries_auto, kv_short): every layer
static inline int dense_card_layers(int n_layer, int n_gpu_layers) { return n_gpu_layers < 0 || n_gpu_layers > n_layer ? n_layer + 1 : n_gpu_layers; }   // -1: the fit changed nothing, all of them and the output
static inline std::string dense_movable_pattern(int n_layer, int n_gpu_layers, bool whole_moves = false) {
    if (whole_moves) { n_gpu_layers = dense_card_layers(n_layer, n_gpu_layers); }
    if (n_layer <= 0 || n_gpu_layers <= 1 || n_gpu_layers > n_layer + (whole_moves ? 1 : 0)) { return ""; }
    std::string p = "^blk\\.(";
    for (int il = n_layer + 1 - n_gpu_layers; il < n_layer; ++il) { p += (p.back() == '(' ? "" : "|") + std::to_string(il); }
    return p + ")\\.";
}
// --moe dense-layers=stay (default): no layer comes and goes. A model that is whole on the cards keeps the fit it had while layers moved: none moved there, so its layout is
// the one of the rows. A model that is not whole is fitted again as one with fixed layers: at the pass its calls run with, the draft counted. The fit for
// moving layers leaves room for a pass of 512 and none for the draft (Glimmer 30B, simulated 8 GB, fixed layers: 22 layers and 995 i/s at a pass of 2048, 24 and
// 703 at 512). n_gpu_layers: the first fit's result (-1: it changed nothing, n_layer + 1: every layer and the output)
static inline bool dense_stay_refit(bool stay, int n_layer, int n_gpu_layers) { return stay && n_layer > 0 && n_gpu_layers >= 0 && n_gpu_layers <= n_layer; }
// The pass of a model that is not whole on the cards and keeps its layers where the fit puts them (dense_stay_refit): the layer fit's own 512 tokens, so an answer has
// every layer on the card that the last release without a pool had there. The pool's larger pass cost layers, and every answer token paid for them. 3k prompt on a
// simulated 8 GB card, draft and copying off, layers on the card and ms a token at a pass of 2048 against the last release at 512: Qwen3.8 27B 26 and 105
// against 29 and 96, Glimmer 30B 22 and 93 against 24 and 87, Gemma 4 31B 16 and 158 against 19 and 143. --prefer input keeps the pool's pass (prompts 38-64% faster there)
static inline uint32_t dense_stay_ubatch(uint32_t pool_ubatch, bool prefer_in, bool prefer_out) {
    return prefer_in && !prefer_out ? pool_ubatch : std::min<uint32_t>(pool_ubatch, 512);
}
// No --moe dense-layers given: a model that is not whole on the cards keeps the fit for layers that move, and the weights of its card layers are entries of the cache
// (--moe dense-layers=entries): they leave for a prompt's larger pass and come back for the answer. Qwen3.8 27B, simulated 8 GB, no draft: 1210 i/s and 9.1 o/s
// against 1106 and 8.5 with fixed layers. A model that is whole on the cards stays as it is: nothing would move (42.2 o/s both ways) and its pool does not take the whole
// card. Off the card a weight waits in pinned RAM, beside the layers the CPU computes: without room for all of them there (copy_b and a tenth more) the layers stay fixed. ram_b 0: not known,
// taken as enough. A fit that leaves the card only the output (n_gpu_layers 1) or nothing has no weight to move
// kv_short: the model is whole on the cards, but the KV of its longest context does not fit beside it in q4_0 (dense_kv_short): its layers must be able to leave before the KV
// goes to RAM. They stay on the card until a request asks for that
static inline bool dense_entries_auto(bool opt_given, int n_layer, int n_gpu_layers, size_t copy_b, size_t ram_b, bool kv_short = false) {
    const bool whole = n_layer > 0 && dense_card_layers(n_layer, n_gpu_layers) == n_layer + 1;
    return !opt_given && (whole ? kv_short : n_gpu_layers > 1 && dense_stay_refit(true, n_layer, n_gpu_layers)) && !(ram_b > 0 && ram_b < copy_b + copy_b / 10);
}
// May the card's layers leave at all: no switch of the user says otherwise and the whole model has room in RAM (dense_entries_auto asks the same once they are counted)
static inline bool dense_can_move(bool opt_given, int n_layer, size_t copy_b, size_t ram_b) { return !opt_given && n_layer > 0 && !(ram_b > 0 && ram_b < copy_b + copy_b / 10); }
// How many layers of a model without experts lie on the cards when the pool owns them. The layer fit runs before there is a pool: it keeps a fixed 1 GiB free, puts the
// output matrix on the card first whatever it weighs, and cannot know that the pool lends the same bytes to weights, KV and graphs in turn. Here the pool's own terms:
// room[c] = a card's free bytes less what the pool keeps for the backend, less the graph of a small pass and the pool's rounding. The cards fill from the last
// layer down, the last card first, each layer with the KV of an answer. The output matrix is a part like the others: it lies on the last card when that puts more bytes
// of the model on the cards than layers in its place. Qwen3.8 27B (995 MiB of output, layers of 217) on 2 GB: the fit left no layer there, here 5 and the output in RAM.
// out_fixed: the output matrix is the token table too and cannot be left out
// The layers at the end that the loader leaves out (a built-in draft's, when no draft runs) weigh nothing: the file holds them, the loaded model is that much smaller. Counted as
// weights they took the place of a layer that is there (Qwen3.8 27B on 2 GB: 4 layers on the card where 5 fit)
static inline void layers_not_loaded(std::vector<double> & layer_b, double rest_b, double loaded_b) {
    double missing = rest_b - loaded_b;
    for (double l : layer_b) { missing += l; }
    for (size_t il = layer_b.size(); il-- > 0 && layer_b[il] > 0.0 && missing >= layer_b[il] * 0.99; ) { missing -= layer_b[il]; layer_b[il] = 0.0; }
}
struct pool_count { bool whole = false; int n = 0; bool out = false; std::vector<int> per; double bytes = 0.0; };
static inline pool_count pool_layers_count(const std::vector<double> & layer_b, double out_b, double kv_layer_b, const std::vector<double> & room, bool out_fixed) {
    auto fill = [&](bool out) {
        pool_count r;
        r.out = out;
        r.per.assign(room.size(), 0);
        int il = (int) layer_b.size() - 1;
        for (size_t k = room.size(); k-- > 0; ) {
            double left = room[k];
            if (out && k + 1 == room.size()) {
                if (left < out_b) { r.per.assign(room.size(), 0); return r; }
                left -= out_b; r.bytes += out_b;
            }
            for (; il >= 0 && left >= layer_b[(size_t) il] + kv_layer_b; --il) { left -= layer_b[(size_t) il] + kv_layer_b; r.bytes += layer_b[(size_t) il]; r.per[k]++; r.n++; }
        }
        return r;
    };
    const pool_count with = fill(true);
    if (out_fixed) { return with; }
    const pool_count without = fill(false);
    return without.bytes > with.bytes ? without : with;
}
// Does the KV of `trained` tokens in q4_0 (9/32 of f16's bytes) fit on no card beside what lies there? room: a card's free bytes beside the model and a context of `at` tokens,
// kv and graph: what one token more takes there in f16 and in the graphs' buffers (common_auto_ctx)
struct dense_kv_card { double room = 0, kv = 0, graph = 0; };
static inline bool dense_kv_short(const std::vector<dense_kv_card> & cards, uint32_t at, uint32_t trained) {
    for (const auto & c : cards) { if (trained > at && (double) (trained - at) * (c.kv * 9.0 / 32.0 + c.graph) > c.room) { return true; } }
    return false;
}

// An expert model whose dense weights wait in RAM (the dense spill, moe_spill_from): the first layers whose dense weights come to the card for an answer and leave
// for a prompt (layer moving, as dense_entries_auto decides it for a model without experts: the spill itself says the model is not whole on the card, and a weight
// must be there to move). k: the first layers that keep their dense weights on the card for good, k_fit: those whose dense weights fit beside the KV, the buffers and
// the stream ring's least (moe_spill_from with that room; a prompt holds a whole layer of experts there instead). 0: none moves. No RAM is asked for: a weight's place
// in RAM is its own host buffer, on the card or not. GLM 5.3 Flash, DeepSeek V4 Flash and ERNIE 5.5 on a simulated 8 GB card: answers 66, 135 and 28 %
// faster with the first layers' dense weights on the card for good, prompts 30, 39 and 3 % slower: moving takes the first without the second
// --moe dense-stream=n: does layer il's dense part wait in RAM. The n layers lie evenly between the others, so each upload has as much compute in front of it as the
// others; never layer 0, which has none
static inline bool dense_streams(int il, int n_layer, int n) {
    const int64_t m = n_layer - 1, k = std::min<int64_t>(n, m);
    return il > 0 && k > 0 && il * k / m > (il - 1) * k / m;
}
// The room for them in an answer. They are pool entries that give way, so what an answer needs at least counts here (the KV's start and the small graph of a token),
// not the KV and buffers of the largest prompt pass: those take their blocks back. OLMoE on 2 GB: 0.2 GiB of dense weights stayed in RAM with 1.1 GiB of experts on the
// card, 163 graph parts a token, 91 against 234 answer tokens/s with them on the card
static inline double expert_entries_room(double vram_free, double answer_least, double non_layer, double ring_least) {
    return vram_free - answer_least - (non_layer > 0.0 ? non_layer : 0.0) - ring_least;
}
static inline int expert_entries_auto(bool opt_off, int k, int k_fit) { return !opt_off && k_fit > k ? k_fit : 0; }
// Why a dense model's layers do not move although it is not whole on the cards (dense_entries_auto refused): said as a warning, a silent stay cost Glimmer 30B on 8 GB
// 38 % of its prompt speed (700 against 1120 i/s). nullptr: they move, or nothing is lost (whole on the cards, no layer there to move, the user's own switch)
static inline const char * dense_entries_refused(bool opt_given, int n_layer, int n_gpu_layers, size_t copy_b, size_t ram_b, bool kv_short = false) {
    if (!dense_entries_auto(opt_given, n_layer, n_gpu_layers, copy_b, 0, kv_short) || dense_entries_auto(opt_given, n_layer, n_gpu_layers, copy_b, ram_b, kv_short)) { return nullptr; }
    return "too little free RAM for the whole model";
}

// A model without experts in the pool: the KV, the graphs and a draft live in it as for an expert
// model, no expert ever asks for room. --fork off: pure stock, no pool ("keep dense pure stock if -fork off"). opt: --moe dense-pool=0|1, null = default: on,
// for a model that fits the card too: the KV grows in place and
// goes to q8_0 / q4_0 before anything is refused. Speed where it fits (Glimmer, 24 GB): 1366 i/s 43.6 o/s, without 1345 / 44.6; where it does not (Qwen3.8 27B, 8 GB) its
// layers leave for the prompt: 1097 i/s, without 669, the same o/s. Off for embeddings and for several slots with a KV each (one_store: one slot, or --kv-unified):
// the growing KV is one store, whoever its cells belong to
static inline bool dense_pool_on(bool fork_off, int n_gpu, const char * opt, bool one_store, bool embd) {
    return !fork_off && n_gpu > 0 && (opt ? atoi(opt) != 0 : one_store && !embd);
}
// Its largest prompt pass. The layer fit keeps the pass's graph free on the card, so a larger pass costs layers in RAM, which every answer token pays.
// Glimmer 30B, 12.7k prompt, simulated 8 GB, pass: layers on the card, i/s, o/s: 512: 24, 703, 10.0; 1024: 23, 870, 10.1; 2048: 22, 995, 9.6;
// 4096: 1020, 8.5. A 24 GB card that holds the model: 1334, 1327, 1352, 1366 i/s, one pass of 12.7k 1276 (a sliding-window layer compares each token with
// window + pass). --prefer input|output moves one step to the larger or the smaller pass.
// shortcut: measured on one model and one card, price it from the link and the card's rate when another model wants a different size
static inline uint32_t dense_pool_ubatch(uint32_t n_ctx, bool prefer_in, bool prefer_out) {
    const uint32_t n = prefer_in == prefer_out ? 2048 : prefer_in ? 4096 : 1024;
    return std::max<uint32_t>(512, std::min(n, n_ctx));
}

// A dense model on two cards: whole layers per card, or every matrix halved over both (-sm tensor).
// Layers: a prompt's passes overlap on the cards, an answer's token goes through one card after the other. Halves: both cards compute every token
// and merge twice a layer, so an answer gains and a prompt pays for the merges. Priced from one layer of the model timed at this start (llama_gpu_probe_halves_fork):
// us for each pass length toks[i], toks[0] = 1 (an answer's token), whole on card a, whole on card b, halved. The request of n_p prompt and n_g answer tokens:
//   layers  half of the layers on each card, n_p / p passes of the slower card and one more of the faster (the start and the end of the overlap), then the sum of both
//   halves  n_p / p passes over all layers, then the halved token
// each at its best pass length. The faster way wins; a gain under 3 % keeps the layers (two cards' ways that differ by less count as equal).
// Two RTX 3090, 1024-token answers (i/s, o/s; layers -> halves): Gemma 4 31B 1757.7, 34.05 -> 1489.6, 48.53; Glimmer 1.5 30B 2463.1, 47.7 -> 1804.3, 65.61
struct halves_in  { int n_layer = 0; std::vector<int> toks; std::vector<double> a, b, half; };
struct halves_est { bool halve = false; int pass = 0; double layers_ms = 0, halves_ms = 0; };   // pass: the halves' best pass length
// The same for any number of cards and any parts: card[j][i] us of a layer
// whole on card j at toks[i], cut[i] with every matrix cut over the cards by the shares the probe ran with. Layers: as many a card as its speed asks for, as the
// load places them (src/llama-pipe-fork.h, llama_pipe_layers), so every card takes as long for a pass. shortcut: without the limit of a card's memory
// placed: the layers each card holds in the start that cuts them for the answer, as its dry run placed them (a card's memory may hold fewer than its speed asks for); empty: by speed
// May a start price the answer on every card's part of each matrix at all (common_dense_halves)? nullptr: yes, the measured times decide (cut_pick). Else why the layers stay
// whole, for the log: a way that is out must say so
struct cut_gate { bool off = false, given = false, plain = true, embedding = false, own_split = false, adapters = false, arch = true, shared_gpu = false; size_t cards = 0, max_cards = 16; double bytes = 0, room = 0; };
static inline const char * cut_refused(const cut_gate & g) {
    return g.off && !g.given ? "switched off" : g.cards < 2 ? "one card" : g.cards > g.max_cards ? "more cards than the cut takes" : g.shared_gpu ? "the GPUs share the system's RAM" :
           !g.plain ? "looped or folded weights have no parts" : !g.arch ? "no cut for this architecture" : g.embedding ? "an embedding server gives no answer" :
           g.own_split ? "the user's own split" : g.adapters ? "an adapter holds whole matrices" : !(g.bytes > 0 && g.bytes < g.room) ? "the cards do not hold the whole model" : nullptr;
}
// Bytes of weights a token of the answer reads: all of a dense model, of the experts only the ones it uses. The probe layer is made of these: with the file's bytes an
// expert model's layer looked 5 to 10 times slower than it is, and halving it a sure win
static inline double cut_read_bytes(double bytes, double experts, uint32_t used, uint32_t count) {
    return count > 0 && used > 0 && used < count ? bytes - experts * (1.0 - (double) used / count) : bytes;
}
// The one card a model runs on whose requests are a single pass (a sentence spoken, a recording written down): the passes of several cards overlap only when one follows another, so a
// second card adds the hand-over of every pass and token and wins nothing (Qwen3-ASR 0.21 s a request on one card, 0.29 on two; Cohere 0.42 and 0.56). The fastest card that
// holds the weights; of cards within 3 % the first. -1: none holds them, or there is no choice. rate: 0 where nothing was measured
static inline int one_pass_card(double need_b, const std::vector<double> & free_b, const std::vector<double> & rate) {
    if (free_b.size() < 2 || rate.size() != free_b.size() || !(need_b > 0.0)) { return -1; }
    int best = -1;
    for (size_t i = 0; i < free_b.size(); ++i) {
        if (need_b < free_b[i] && (best < 0 || rate[i] > 1.03 * rate[best])) { best = (int) i; }
    }
    return best;
}
struct cut_in { int n_layer = 0; std::vector<int> toks; std::vector<std::vector<double>> card; std::vector<double> cut, placed; };
// move_ms >= 0: the prompt on whole layers, the answer with the layers cut that have a twin on every card (src/llama-matrix-split-fork.h: as many as the slowest card holds, times
// the cards), the faster cards' other layers whole; move_ms: what all the matrices and the KV would take to their parts and back (cut_move_ms). < 0: both on the cut
static inline halves_est cut_pick(const cut_in & in, double n_p, double n_g, double move_ms = -1.0) {
    halves_est r;
    const size_t n = in.toks.size(), N = in.card.size();
    if (n < 2 || N < 2 || in.toks[0] != 1 || in.cut.size() != n) { return r; }
    for (const auto & c : in.card) { if (c.size() != n || std::any_of(c.begin(), c.end(), [](double v) { return !(v > 0); })) { return r; } }
    if (std::any_of(in.cut.begin(), in.cut.end(), [](double v) { return !(v > 0); })) { return r; }
    // whole layers, k[j] of them on card j: ms of the prompt in passes of toks[i], us of an answer's token with none and with all twins cut, the share of the layers that have twins
    struct way { double p = 0, whole = 0, cut = 0, twins = 0; int pass = 0; } fast, own;
    const auto price = [&](const std::vector<double> & k, size_t i, double passes) {
        const double least = *std::min_element(k.begin(), k.end());
        way  w;
        double top = 0, sum = 0;
        for (size_t j = 0; j < N; ++j) { const double t = k[j] * in.card[j][i]; top = std::max(top, t); sum += t; w.whole += k[j] * in.card[j][0]; w.cut += (k[j] - least) * in.card[j][0]; }
        w.p = (passes * top + sum - top) / 1e3; w.cut += N * least * in.cut[0]; w.twins = N * least / in.n_layer; w.pass = in.toks[i];
        return w;
    };
    double both_p = 0;
    for (size_t i = 1; i < n; ++i) {
        const double passes = std::max(1.0, n_p / in.toks[i]), h = in.n_layer * passes * in.cut[i] / 1e3;
        double inv = 0;
        for (const auto & c : in.card) { inv += 1.0 / c[i]; }
        std::vector<double> k;
        for (const auto & c : in.card) { k.push_back(in.n_layer / inv / c[i]); }   // by speed: every card takes as long for a pass
        const way f = price(k, i, passes), o = in.placed.size() == N ? price(in.placed, i, passes) : f;
        if (i == 1 || f.p < fast.p) { fast = f; }
        if (i == 1 || o.p < own.p)  { own  = o; }
        if (move_ms < 0 && (i == 1 || h < both_p)) { both_p = h; r.pass = in.toks[i]; }
    }
    if (move_ms >= 0) { r.pass = own.pass; }
    r.layers_ms = (n_p > 0 ? fast.p : 0) + n_g * fast.whole / 1e3;
    r.halves_ms = (n_p > 0 ? move_ms >= 0 ? own.p : both_p : 0) + (move_ms >= 0 ? move_ms * own.twins + n_g * own.cut / 1e3 : n_g * in.n_layer * in.cut[0] / 1e3);
    r.halve     = r.halves_ms < 0.97 * r.layers_ms;
    return r;
}
// One card against several for a dense model: ms of the request on card j alone, and with whole layers per card. The best way over several cards (these layers or the matrices cut) is
// taken only when it is 3 % faster than the best card that holds the model with its longest context (hold_b); else that card, and the others stay free. card: -1 = several cards.
// shortcut: the hand-over of a token between two cards' layers is not in layers_ms (not measured before the load), so a very small model looks a little better on several than it is
struct one_card { int card = -1; double one_ms = 0, several_ms = 0; };
static inline one_card one_card_pick(const cut_in & in, double n_p, double n_g, double cut_ms, double hold_b, const std::vector<double> & free_b) {
    one_card r;
    const size_t n = in.toks.size(), N = in.card.size();
    if (n < 2 || N < 2 || in.toks[0] != 1 || free_b.size() != N || !(hold_b > 0.0)) { return r; }
    for (const auto & c : in.card) { if (c.size() != n || std::any_of(c.begin(), c.end(), [](double v) { return !(v > 0); })) { return r; } }
    cut_in l = in;
    l.cut.assign(n, 1.0);   // cut_pick asks for them; only its price of whole layers is read
    r.several_ms = cut_pick(l, n_p, n_g).layers_ms;
    if (cut_ms > 0.0) { r.several_ms = std::min(r.several_ms, cut_ms); }
    int best = -1;
    for (size_t j = 0; j < N; ++j) {
        if (!(hold_b < free_b[j])) { continue; }
        double p = 0;
        for (size_t i = 1; i < n; ++i) { const double v = std::max(1.0, n_p / in.toks[i]) * in.card[j][i]; if (i == 1 || v < p) { p = v; } }
        const double ms = in.n_layer * ((n_p > 0 ? p : 0) + n_g * in.card[j][0]) / 1e3;
        if (best < 0 || ms < 0.97 * r.one_ms) { best = (int) j; r.one_ms = ms; }
    }
    if (best >= 0 && !(r.several_ms < 0.97 * r.one_ms)) { r.card = best; }
    return r;
}
// ms the matrices and the KV (bytes in all) take to their parts for one answer and back: every card gives (N-1)/N of its N-th away and takes as much in, one after the other
// on its link (gbs: GB/s). 0: the link is not measured
static inline double cut_move_ms(double bytes, size_t N, double gbs) { return gbs > 0 && N > 0 ? 4.0 * (double) (N - 1) / (double) (N * N) * bytes / (gbs * 1e6) : 0.0; }
static inline halves_est halves_pick(const halves_in & in, double n_p, double n_g) {
    cut_in c;
    c.n_layer = in.n_layer; c.toks = in.toks; c.card = { in.a, in.b }; c.cut = in.half;
    return cut_pick(c, n_p, n_g);
}
// us card j alone takes for one layer of the request: the prompt at its best pass length, the answer token by token. What the cards' shares of every matrix are
// formed from (src/llama-splitplan-fork.h, dsb_matrix_shares). 0: not measured
static inline double cut_card_us(const cut_in & in, size_t j, double n_p, double n_g) {
    const size_t n = in.toks.size();
    if (j >= in.card.size() || in.card[j].size() != n || n < 2 || !(in.card[j][0] > 0)) { return 0.0; }
    double tok = 0;
    for (size_t i = 1; i < n; ++i) {
        if (!(in.card[j][i] > 0)) { return 0.0; }
        const double v = in.card[j][i] / in.toks[i];
        if (i == 1 || v < tok) { tok = v; }
    }
    return n_p * tok + n_g * in.card[j][0];
}
// The memory of a model cut over the cards, from dry runs at two context sizes ctx[0] < ctx[1]: shared[i] is cut by the cards' shares (weights, a draft's, the
// KV), fixed[i] is whole on every card (the graphs' buffers); room[d]: what card d has free under its target. Any cards, each its own room.
// card[i][d]: all of it on card d, as the dry run placed it (whole layers per card), model[d]: the model's own weights there
struct cut_room { std::vector<double> room; uint32_t ctx[2] = { 0, 0 }; double shared[2] = { 0, 0 }, fixed[2] = { 0, 0 }; std::vector<double> card[2], model; };
static inline double cut_room_at(const double v[2], const uint32_t c[2], double ctx) { return v[0] + (v[1] - v[0]) * (ctx - c[0]) / (double) (c[1] - c[0]); }
// the largest context the cards hold together (shares by memory when it is tight), at most `trained`; 0: not even the smaller dry run's
static inline uint32_t cut_room_ctx(const cut_room & r, uint32_t trained) {
    if (r.room.empty() || r.ctx[1] <= r.ctx[0]) { return 0; }
    double all = 0;
    for (double v : r.room) { if (v <= r.fixed[0]) { return 0; } all += v; }   // a card that does not hold its own graphs
    const double N = (double) r.room.size(), need0 = r.shared[0] + N * r.fixed[0];
    if (need0 > all) { return 0; }
    const double slope = (r.shared[1] + N * r.fixed[1] - need0) / (double) (r.ctx[1] - r.ctx[0]);   // bytes a token of context
    const double c = slope > 0 ? std::min((double) trained, r.ctx[0] + (all - need0) / slope) : (double) trained;
    return (uint32_t) c / 256 * 256;
}
// the share of the model each card's memory holds at this context (above 1: all of it)
static inline std::vector<double> cut_room_caps(const cut_room & r, uint32_t ctx) {
    std::vector<double> cap;
    const double shared = cut_room_at(r.shared, r.ctx, ctx), fixed = cut_room_at(r.fixed, r.ctx, ctx);
    for (double v : r.room) { cap.push_back(shared > 0 ? std::max(0.0, (v - fixed) / shared) : 1.0); }
    return cap;
}
// The context a start gets with the matrices split over the cards. Its KV is not in the pool yet, so it follows the rule of every model without the pool: it starts at
// the expected request (prompt + answer + 1, in whole steps of 256 tokens, at least `least`) and a longer request makes it grow (llama_kv_grow): nothing is held for a
// length nobody asked for. Never above `fit`, what the cards hold. grow false (--moe ctx-grow=0): all the cards hold, fixed, as earlier
static inline uint32_t cut_start_ctx(double n_req, uint32_t least, uint32_t fit, bool grow) {
    if (!grow) { return fit; }
    const uint64_t want = ((uint64_t) std::max(0.0, n_req) + 1 + 255) / 256 * 256;
    return (uint32_t) std::min<uint64_t>(std::max<uint64_t>(want, least), fit);
}
// The largest context the cards hold with these parts: card j holds share[j] of what is cut and its own graphs, the card that fills first decides. At most
// `trained`, in whole steps of 256; 0: a card does not hold its part at any context. This is where the growth stops.
// shortcut: the parts as planned. The loader rounds a card's part of the attention matrices and of the KV to whole head groups (62.5% of them for a planned 60% with
// four groups), so a card within that step of full misses at the limit: its buffer is then refused without an abort and the context stays. Exact bytes a card need
// the loader's own split states in the dry run
static inline uint32_t room_ctx(const cut_room & r, const std::vector<double> & at0, const std::vector<double> & at1, uint32_t trained) {   // at0, at1: bytes a card at ctx[0], ctx[1]
    if (r.room.empty() || at0.size() != r.room.size() || at1.size() != r.room.size() || r.ctx[1] <= r.ctx[0]) { return 0; }
    double c = (double) trained;
    for (size_t j = 0; j < r.room.size(); ++j) {
        const double left = r.room[j] - at0[j], slope = (at1[j] - at0[j]) / (double) (r.ctx[1] - r.ctx[0]);   // free at ctx[0], bytes a token on this card
        if (slope > 0) { c = std::min(c, r.ctx[0] + left / slope); } else if (left < 0) { return 0; }
    }
    return c > 0 ? (uint32_t) c / 256 * 256 : 0;
}
static inline uint32_t cut_room_ctx_parts(const cut_room & r, const std::vector<double> & share, uint32_t trained) {
    std::vector<double> at[2];
    for (int i : { 0, 1 }) { for (double v : share) { at[i].push_back(v * r.shared[i] + r.fixed[i]); } }
    return room_ctx(r, at[0], at[1], trained);
}
// The largest context with whole layers per card and the answer's parts in the memory of the whole matrices (src/llama-halves-fork.h): beside: what every card holds on top, the
// matrices without a twin (the output's part, a place for the first group of columns)
static inline uint32_t cut_room_ctx_layers(const cut_room & r, double beside, uint32_t trained) {
    std::vector<double> at[2];
    for (int i : { 0, 1 }) { for (double v : r.card[i]) { at[i].push_back(v + beside); } }
    return room_ctx(r, at[0], at[1], trained);
}
// the first card whose memory does not hold its part (share above cap); -1: every card holds its own
static inline int cut_parts_over(const std::vector<double> & share, const std::vector<double> & cap) {
    for (size_t j = 0; j < share.size(); ++j) { if (share[j] > (j < cap.size() ? cap[j] : 0.0) + 1e-9) { return (int) j; } }
    return -1;
}

// One card or the layer split on the cache path, estimated for this start (no stored verdicts). The stock path's estimate (place_start_pick) priced only
// weights left in RAM, so on the cache path (every expert in the pools) it always tied and the tie kept the split: a broken estimate. Priced here, as the
// split's time minus one card's for n_p prompt and n_g answer tokens:
//   - the micro-batch pipeline: P passes of a call over n cards take (P + n - 1) / (n P) of one card's prompt time; only where it runs (pipe) and a call has
//     2+ passes (the cache path's passes, not the stock 4096 / 8192), and only with one card's prompt time known (p1);
//   - the hand-off at each card change of a token's path: its hidden state over the link in a prompt pass, the wait for the other card's result in decode
//     (the probe's result latency: copy both ways, the second card's launch);
//   - a looped model's rerun layers on another card than the layer whose experts they share: every pass copies those experts, every answer token its
//     used ones (a floor: the cache's real cost there was never measured).
// An unknown input drops its term and the line names it. gap >= 0 (the split is no faster, nothing priced included): one card.
// Real rows behind the tests: Inkling 2 Mini 12k/1k on two 3090s, one card 1353 i/s 69 o/s, the stock split 1134 i/s 41 o/s (runs.db 35977-78, 35922-23;
// that split had 6.2 GiB of experts on the CPU, the cache path's split was never measured); Qwen3.6 13744/1024, the stock split with its pipeline about
// 8.6k i/s against one card about 6k.

// A token's path over a two-card split at slot `split` (slots below it on the first card, the output on the last) of a model of n_phys layers whose layers
// [ls, le) run `count` times; slots: the n_phys layers, then each rerun pass appended (src/models/inkling2-loop.cpp). bounds: card changes along the path
// (layers 0..le-1, the reruns, layers le.., the output); cross: rerun slots on another card than their layer.
struct moe_loop_path { int bounds = 0, cross = 0; };
static inline moe_loop_path moe_loop_cross(int n_phys, int ls, int le, int count, int split) {
    moe_loop_path r;
    const bool loop = count > 1 && 0 <= ls && ls < le && le <= n_phys;
    auto card = [&](int s) { return s < split ? 0 : 1; };
    std::vector<int> path;
    for (int s = 0; s < (loop ? le : n_phys); ++s) { path.push_back(s); }
    for (int k = 1; loop && k < count; ++k) {
        for (int ip = ls; ip < le; ++ip) {
            const int s = n_phys + (k - 1) * (le - ls) + (ip - ls);
            path.push_back(s);
            r.cross += card(s) != card(ip);
        }
    }
    for (int s = le; loop && s < n_phys; ++s) { path.push_back(s); }
    for (size_t i = 1; i < path.size(); ++i) { r.bounds += card(path[i]) != card(path[i - 1]); }
    r.bounds += !path.empty() && card(path.back()) != 1;   // the output layer sits on the last card
    return r;
}

struct moe_cards_in {
    double p1 = -1;                                // one card's ms a prompt token; -1 unknown (before a model runs): the pipeline's saving is left out
    double pass_tokens = 0, passes_per_call = 1;   // the cache path's prompt pass and the passes a call carries
    bool   pipe = false;                           // the stock micro-batch pipeline runs on the split (the cache path: --moe pipe-stock=1)
    int    n_cards = 2, bounds = 1, cross = 0;     // moe_loop_cross
    double act_bytes = 0;                          // a token's hidden state at a card change (embedding length x 4 B)
    double link_gbs = 0;                           // the slowest card's host link; 0 unknown
    double res_ms = -1;                            // a decode step's wait for another card's result (the GPU probe's result latency); -1 unknown
    double layer_exp_bytes = 0, used_share = 1;    // one layer's expert bytes; experts a token uses / experts
    std::vector<double> rate;                      // each card's compute rate (the GPU probe's, llama_gpu_rate_fork); empty or a 0: equal cards
    std::vector<double> share;                     // each card's share of the layers on the split; empty: equal shares
};
struct moe_cards_est { bool one; double gap_ms, f; std::string why; };   // f: the split's share of one card's prompt time (the pipeline)
static inline moe_cards_est moe_cards_estimate(const moe_cards_in & in, double n_p, double n_g) {
    const double bpms    = in.link_gbs > 0 ? in.link_gbs * 1e6 : 0.0;   // bytes a ms over the link
    double P = in.pass_tokens > 0 ? std::max(1.0, std::min(in.passes_per_call, std::ceil(std::max(1.0, n_p) / in.pass_tokens))) : 1.0;
    // under the pipeline a call runs the stock path's passes (llama_context: the hill climb of llama_moe_ubadapt_next_fork starts at 2048, equal passes)
    // shortcut: 2048 is that start, copied; the climb may move it per call (4096 halves P), upgrade to its measured size once a start stores it
    if (in.pipe && n_p >= 1024) { P = std::max(P, std::ceil(std::min(n_p, in.pass_tokens > 0 ? in.pass_tokens * in.passes_per_call : n_p) / 2048.0)); }
    // the split's prompt time over the fastest card's: each card computes its share of a pass at its own rate; with the pipeline the P passes of a call overlap
    // behind the slowest stage, (sum of the stages + (P - 1) x the longest) / P, without it the cards run in turns (the sum). Equal cards: (P + n - 1) / (n P)
    // with the pipeline, 1 without. One card at a quarter of the other's rate (a 100 W cap at night) makes the split slower than the fast card alone.
    double rmax = 0.0;
    for (double r : in.rate) { rmax = std::max(rmax, r); }
    double st_sum = 0.0, st_max = 0.0;
    for (int i = 0; i < in.n_cards; ++i) {
        const double sh = (int) in.share.size() == in.n_cards ? in.share[i] : 1.0 / std::max(1, in.n_cards);
        const double sl = (int) in.rate.size() == in.n_cards && in.rate[i] > 0 && rmax > 0 ? rmax / in.rate[i] : 1.0;
        st_sum += sh * sl; st_max = std::max(st_max, sh * sl);
    }
    const double f       = in.n_cards > 1 ? (in.pipe ? (st_sum + (P - 1) * st_max) / P : st_sum) : 1.0;
    const double pipe_p  = in.p1 > 0 ? in.p1 * (f - 1) : 0.0;
    const double hand_p  = bpms > 0 ? in.bounds * in.act_bytes / bpms : 0.0;
    const double cross_p = bpms > 0 && in.pass_tokens > 0 ? in.cross * in.layer_exp_bytes / bpms / in.pass_tokens : 0.0;
    const double hand_g  = in.res_ms > 0 ? in.bounds * in.res_ms : 0.0;
    const double cross_g = bpms > 0 ? in.cross * in.layer_exp_bytes * in.used_share / bpms : 0.0;
    const double gap     = n_p * (pipe_p + hand_p + cross_p) + n_g * (hand_g + cross_g);
    std::string unk;
    if (in.p1 <= 0 && f != 1) { unk += f < 1 ? ", one card's prompt time (the pipeline's saving)" : ", one card's prompt time (the slower card's loss: one card)"; }
    if (bpms <= 0)           { unk += ", the link (hand-off and loop copies)"; }
    if (in.res_ms <= 0)      { unk += ", the result latency (decode hand-off)"; }
    char b[640];
    snprintf(b, sizeof b, "estimated for %.0f prompt + %.0f answer tokens: split minus one card %+.2f s; prompt %+.4f ms a token (pipeline %s, %.0f of %.0f-token "
        "passes a call, x %.3f; hand-off %.4f at %d card changes of %.0f B; loop copies %.4f, %d rerun layers on the other card), decode %+.3f ms a token "
        "(hand-off %.3f, loop copies %.3f)%s%s", n_p, n_g, gap / 1000, pipe_p + hand_p + cross_p, in.pipe ? "on" : "off", P, in.pass_tokens, f, hand_p,
        in.bounds, in.act_bytes, cross_p, in.cross, hand_g + cross_g, hand_g, cross_g, unk.empty() ? "" : "; unknown:", unk.empty() ? "" : unk.c_str() + 1);
    return { gap >= 0 || (in.p1 <= 0 && f > 1), gap, f, b };   // a slower card loses whatever one card's time is
}

// Dense spill (Ergo on the 8 GB laptop's 8 GB 4060 fell to stock and stock held no layer; "fix it", "look what we did k31"): when the non-expert weights
// do not fit the free VRAM, the dense weights of the LAST layers stay in host memory (dense-host, dense-stream step 1) and the cache runs: prompt passes take
// those layers' dense part to the card with the pass's own uploads, decode runs it on the CPU. The first layers keep theirs on the card as long as the room
// beside the fixed part (KV, compute buffers) and the expert pool's least (one layer's experts) holds. Returns the first spilled layer; n: none spilled.
static inline int moe_spill_from(const std::vector<double> & dense_layer, double room) {
    const int n = (int) dense_layer.size();
    double used = 0.0;
    for (int i = 0; i < n; ++i) {
        if (used + dense_layer[i] > room) { return i; }
        used += dense_layer[i];
    }
    return n;
}
