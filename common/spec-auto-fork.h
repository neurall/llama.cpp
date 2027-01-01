#pragma once
// fork: the draft a start uses, picked by measurement.
// Pure rules, no file or GPU access: tests/test-spec-auto-fork.cpp.
// Candidates: every GGUF beside the target that is a draft for it (spec_auto_compatible), the target's own MTP layers ("mtp"), and no draft ("none").
// Each start runs one candidate and records its decode time per token at the end of each request (the state file, one key per target, GPU set and
// candidate). The pick: a candidate never measured first (in the order given: "none" first, it measures the KV room spec_auto_room_ok reads, then the
// drafts), then the one with the lowest recorded time per token. A draft that does not pay loses to "none" by its own numbers, not by a size guess.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct spec_auto_meta {
    std::string arch;          // general.architecture
    int64_t     n_embd   = 0;  // <arch>.embedding_length (0: unknown)
    int64_t     n_embd_out = 0;     // <arch>.embedding_length_out: the target's width an MTP draft of its own smaller width reads and hands back (Gemma 4's assistant; 0: none)
    int64_t     n_vocab  = 0;  // tokenizer.ggml.tokens entries (0: unknown)
    uint64_t    bytes    = 0;  // file size (all shards)
    bool        mtp      = false;   // holds nextn layers (an MTP head, or a model with built-in MTP)
    bool        dflash   = false;   // a DFlash family draft (DSpark, DFlash)
    int64_t     n_ctx_train = 0;    // <arch>.context_length (0: unknown)
    int64_t     n_layer  = 0;       // the layers the text runs through: <arch>.block_count, a looped core counted once per pass (spec_auto_layers; 0: unknown)
    int64_t     n_in     = 0;       // a DFlash family draft: the target's width its input layer reads (0: unknown)
    int64_t     last_in  = 0;       // and the last target layer it reads (0: unknown)
};

// A model with a looped core runs its layers [start, end) n_pass times, and a draft counts every visit: Inkling 2 Mini has 24 layers in the file, 48 in a
// pass, and its DSpark draft, which reads layer 48, was refused as another model's (laptop: "no draft file beside the model")
static inline int64_t spec_auto_layers(int64_t n_layer, int64_t start, int64_t end, int64_t n_pass) {
    return n_layer > 0 && n_pass > 1 && start >= 0 && end > start && end <= n_layer ? n_layer + (n_pass - 1) * (end - start) : n_layer;
}

// a file that holds nothing but MTP layers is a draft, whatever its tensors are called (Gemma 4's assistant: 4 of 4 layers, no eh_proj: it was not found beside its model)
static inline bool spec_auto_all_mtp(int64_t n_layer, int64_t n_nextn) { return n_layer > 0 && n_nextn == n_layer; }

// a draft for this target: the same vocabulary, small next to the target (a head or a small model, not another full model in the same directory),
// and of a kind the engine drafts with. An MTP head also needs the target's width (its input is the target's hidden state)
static inline bool spec_auto_compatible(const spec_auto_meta & tgt, const spec_auto_meta & d) {
    if (!(d.mtp || d.dflash)) { return false; }
    if (tgt.n_vocab <= 0 || d.n_vocab != tgt.n_vocab) { return false; }
    if (tgt.bytes == 0 || d.bytes * 4 > tgt.bytes) { return false; }   // over a quarter of the target: another model, not its draft
    const int64_t width = d.n_embd_out > 0 ? d.n_embd_out : d.n_embd;
    if (d.mtp && !d.dflash && tgt.n_embd > 0 && width > 0 && width != tgt.n_embd) { return false; }
    // a DFlash family draft reads the target's own layers: another model of the same vocabulary in the directory (Qwen3.8 27B beside the drafts of Qwen3.8 Flash Next) has others
    if (d.dflash && d.n_in > 0 && tgt.n_embd > 0 && d.n_in != tgt.n_embd) { return false; }
    if (d.dflash && d.last_in > 0 && tgt.n_layer > 0 && d.last_in > tgt.n_layer) { return false; }
    return true;
}

struct spec_auto_rec { double ms_tok = 0; int n = 0; };   // decode ms per generated token over n recorded requests
static inline spec_auto_rec spec_auto_rec_parse(const char * s) {
    spec_auto_rec r;
    if (s && *s) { char * e = nullptr; r.ms_tok = strtod(s, &e); if (e && *e) { r.n = atoi(e); } }
    return r;
}
static inline std::string spec_auto_rec_str(const spec_auto_rec & r) {
    char b[64]; snprintf(b, sizeof b, "%.4f %d", r.ms_tok, r.n); return b;
}
// a request's time per token into the record: the mean over the requests recorded (requests with few tokens say little: the caller skips them)
static inline spec_auto_rec spec_auto_rec_add(spec_auto_rec r, double ms_tok) {
    if (!(ms_tok > 0)) { return r; }
    r.ms_tok = (r.ms_tok * r.n + ms_tok) / (r.n + 1);
    r.n++;
    return r;
}

// the pick: index into names. recs[i]: the record of names[i] (n == 0: never measured). free[i]: names[i] adds no bytes (the target's own MTP layers).
// A free draft never measured is picked before an unmeasured "none" (names[0]): its start drafts per request (spec_req_*), the first request runs without
// it and is recorded as none, the second with it. Was: none first, so a first start never drafted (the 8 GB laptop Qwen4 harness: two requests 57.3 o/s
// each, the hand-run pair with a stored none record 63 o/s on request 2)
// checked: this start measures the draft against no draft before the first request and unloads a loser (server-context.cpp spec_start_check_fork), and so do
// the answers: a draft is then picked whenever there is one, a never measured one first, then the fastest. Was: the first start of every model ran
// without the draft beside it, and only the later ones tried it
static inline size_t spec_auto_pick(const std::vector<std::string> & names, const std::vector<spec_auto_rec> & recs, const std::vector<bool> & free = {}, bool checked = false) {
    if (checked && names.size() > 1 && recs.size() == names.size()) {
        for (size_t i = 1; i < names.size(); ++i) { if (recs[i].n == 0) { return i; } }
        size_t best = 1;
        for (size_t i = 2; i < names.size(); ++i) { if (recs[i].ms_tok < recs[best].ms_tok) { best = i; } }
        return best;
    }
    if (!recs.empty() && recs[0].n == 0) {
        for (size_t i = 1; i < names.size() && i < recs.size() && i < free.size(); ++i) { if (free[i] && recs[i].n == 0) { return i; } }
    }
    for (size_t i = 0; i < names.size() && i < recs.size(); ++i) { if (recs[i].n == 0) { return i; } }
    size_t best = 0;
    for (size_t i = 1; i < names.size() && i < recs.size(); ++i) { if (recs[i].ms_tok < recs[best].ms_tok) { best = i; } }
    return best;
}

// KV room: a draft is a speed option, it must not shrink the largest request the server accepts. The capacity a start
// without a draft measured (the KV tiers with the expert cache at its floor, recorded at its first prompt) against the same less the draft's weights at
// the q4_0 tier's bytes per token, both capped at the model's context. A draft that leaves the capped capacity unchanged may run. Was: no check, the 1.8 GiB
// MTP head beside Qwen3.8 on an 8 GB card left room for 8960 tokens and a 14810-token request was refused (bug-log 31).
struct spec_auto_cap { uint64_t k4 = 0, f16 = 0; double row_f16 = 0; };   // tokens at q4_0 and f16, f16 KV bytes per token over all cards
static inline spec_auto_cap spec_auto_cap_parse(const char * s) {
    spec_auto_cap c;
    unsigned long long a = 0, b = 0; double r = 0;
    if (s && strcmp(s, "nopool") == 0) { c.k4 = c.f16 = UINT64_MAX; return c; }   // no expert pool: the KV is the context's own, the load's fit places a draft
    if (s && sscanf(s, "%llu %llu %lf", &a, &b, &r) == 3) { c.k4 = a; c.f16 = b; c.row_f16 = r; }
    return c;
}
static inline std::string spec_auto_cap_str(const spec_auto_cap & c) {
    char b[96]; snprintf(b, sizeof b, "%llu %llu %.1f", (unsigned long long) c.k4, (unsigned long long) c.f16, c.row_f16); return b;
}
// the tokens the draft's bytes take at the q4_0 tier (q4_0 bytes per token = f16 bytes per token x f16 tokens / q4_0 tokens, as measured)
static inline uint64_t spec_auto_room_lost(const spec_auto_cap & none, uint64_t draft_bytes) {
    if (none.k4 == 0 || none.f16 == 0 || !(none.row_f16 > 0)) { return UINT64_MAX; }
    const double row_k4 = none.row_f16 * (double) none.f16 / (double) none.k4;
    return (uint64_t) ((double) draft_bytes / row_k4 + 0.5);
}
// true: the draft fits. With it the KV at q4_0 still holds every request the cards hold at f16 without it (capped at the model's context): the draft may
// cost a long request a KV precision tier, never a request served at full precision. Not judged against the model maximum (Inkling 2
// Mini on 8 GB lost DSpark's +15% decode for 37k of 428k tokens under "no loss up to 1M"; Qwen3.8's 1.8 GiB head on 8 GB, 130816 -> 10650, stays out).
// none not measured: false for a draft with bytes (the start without a draft measures first)
static inline bool spec_auto_room_ok(const spec_auto_cap & none, uint64_t draft_bytes, int64_t n_ctx_train) {
    if (draft_bytes == 0) { return true; }   // the target's own MTP layers: nothing to measure, the room is the same with them
    if (none.k4 == UINT64_MAX) { return true; }
    const uint64_t lost = spec_auto_room_lost(none, draft_bytes);
    if (lost == UINT64_MAX) { return false; }
    const uint64_t cap  = n_ctx_train > 0 ? (uint64_t) n_ctx_train : UINT64_MAX;
    const uint64_t with = none.k4 > lost ? none.k4 - lost : 0;
    return with >= std::min(none.f16, cap);
}

// a request no KV tier holds beside the draft: does it fit once the draft is gone? cap: the capacity measured with the draft loaded. false: it is refused and
// the draft stays, the other requests need not lose it. Nothing measured yet: true, tried
static inline bool spec_auto_room_after(const spec_auto_cap & cap, uint64_t draft_bytes, uint64_t need, uint64_t n_ctx_train) {
    if (n_ctx_train > 0 && need > n_ctx_train) { return false; }
    const uint64_t back = spec_auto_room_lost(cap, draft_bytes);
    if (draft_bytes == 0 || back == UINT64_MAX || cap.k4 > UINT64_MAX - back) { return true; }
    return need <= cap.k4 + back;
}

// ---- drafting per request -------------------------------------------------------------------------------------------------------------
// "keep last 10 winning and last 10 losing decisions; losing = we used the draft and were slower than the median for that in/out ratio + context length
// bracket", "keep last 10 fastest without too", "ie 12k1k 10% faster than nondraft median". Memory only, nothing stored.
// A request's bracket: the octave of its context length (prompt + answer asked) and the octave of its in/out ratio (12k in / 1k out is one bracket).
// Without the draft: each bracket keeps the decode ms per token of its last 10 such requests; their median is the pace to beat.
// With the draft: a finished request is a winning decision when it decoded at or under that median, a losing one when slower; the last 10 winning and
// the last 10 losing are kept, each with its gain against the median.
// The next request of a bracket: no pace yet = the first tokens of its answer run without the draft and give the pace (spec_pace_sample), the rest with it
// (an answer too short for that runs whole without it); no drafted decision yet = with it; else with it when the
// bracket's kept wins are at least its kept losses. After a loss the draft is tried again once the bracket's 10 kept paces are all newer than its last
// drafted decision (10 requests without it). A bracket never seen takes the nearest seen one's lists.
struct spec_req_rec { uint32_t n_in = 0, n_out = 0; double ms_tok = 0, median = 0; int b_ctx = 0, b_ratio = 0; uint64_t seq = 0; };
struct spec_req_pace { int b_ctx = 0, b_ratio = 0; std::vector<std::pair<double, uint64_t>> ms; };   // without the draft: ms per token, request number
// the pace without the draft from the start of one answer: the median time of the sample's second half. The first tokens of an answer are slower (the experts it
// uses come to the card: Agnes 3.1 Flash 66 tokens per second over the first 48, 110 over 4096), a mean would make any draft look good
struct spec_pace_sample {
    static constexpr int N = 64;   // the shortest answer the request records count, too
    std::vector<double> ms;
    bool   on(uint32_t n_out_asked) const { return n_out_asked >= 4u * N; }   // at most a quarter of the answer waits for it
    bool   add(double v) { ms.push_back(v); return (int) ms.size() >= N; }    // true: complete
    double value() const {
        std::vector<double> v(ms.begin() + ms.size() / 2, ms.end());
        if (v.empty()) { return 0.0; }
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    }
};
struct spec_req_ring { std::vector<spec_req_rec> win, lose; std::vector<spec_req_pace> pace; uint64_t seq = 0; };
static constexpr size_t SPEC_REQ_KEEP = 10;   // the user's "last 10"

static inline int spec_req_oct(double v) { return (int) std::floor(std::log2(std::max(1.0, v))); }
static inline std::pair<int, int> spec_req_bracket(uint32_t n_in, uint32_t n_out) {
    return { spec_req_oct((double) n_in + n_out), spec_req_oct((double) std::max<uint32_t>(1, n_in) / (double) std::max<uint32_t>(1, n_out) * 1024.0) };   // ratio in 1/1024: ratios under 1 keep their octaves
}
static inline double spec_req_median(const std::vector<std::pair<double, uint64_t>> & p) {
    if (p.empty()) { return 0.0; }
    std::vector<double> v;
    for (const auto & x : p) { v.push_back(x.first); }
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}
static inline const spec_req_pace * spec_req_pace_of(const spec_req_ring & g, std::pair<int, int> b) {
    for (const auto & p : g.pace) { if (p.b_ctx == b.first && p.b_ratio == b.second) { return &p; } }
    return nullptr;
}
// a finished request: n_out_asked is the answer length its decision's bracket used, n_out the tokens it decoded. kind: 0 a pace sample (without the
// draft), 1 a winning drafted decision, -1 a losing one, 2 drafted with no pace to judge it by, 3 no sample
static inline spec_req_rec spec_req_add(spec_req_ring & g, bool drafted, uint32_t n_in, uint32_t n_out_asked, uint32_t n_out, double ms_tok, int * kind = nullptr) {
    spec_req_rec r;
    if (kind) { *kind = 3; }
    if (ms_tok <= 0.0 || n_out == 0) { return r; }
    const auto b = spec_req_bracket(n_in, n_out_asked);
    r.n_in = n_in; r.n_out = n_out; r.ms_tok = ms_tok; r.b_ctx = b.first; r.b_ratio = b.second; r.seq = ++g.seq;
    if (!drafted) {
        spec_req_pace * p = nullptr;
        for (auto & q : g.pace) { if (q.b_ctx == b.first && q.b_ratio == b.second) { p = &q; } }
        if (!p) { g.pace.push_back({ b.first, b.second, {} }); p = &g.pace.back(); }
        p->ms.push_back({ ms_tok, r.seq });
        if (p->ms.size() > SPEC_REQ_KEEP) { p->ms.erase(p->ms.begin()); }
        r.median = spec_req_median(p->ms);
        if (kind) { *kind = 0; }
        return r;
    }
    const spec_req_pace * p = spec_req_pace_of(g, b);
    if (!p) { if (kind) { *kind = 2; } return r; }
    r.median = spec_req_median(p->ms);
    const bool w = ms_tok <= r.median;
    auto & v = w ? g.win : g.lose;
    v.push_back(r);
    if (v.size() > SPEC_REQ_KEEP) { v.erase(v.begin()); }
    if (kind) { *kind = w ? 1 : -1; }
    return r;
}
// true: this request drafts. why: one line for the log
// sample: the answer begins without the draft until the pace is known (spec_pace_sample). Null: the caller cannot switch inside an answer
static inline bool spec_req_decide(const spec_req_ring & g, uint32_t n_in, uint32_t n_out_asked, std::string * why = nullptr, bool * sample = nullptr) {
    if (sample) { *sample = false; }
    const auto b = spec_req_bracket(n_in, n_out_asked);
    const spec_req_pace * p = spec_req_pace_of(g, b);
    std::pair<int, int> nb = b;
    if (!p) {   // a bracket never run without the draft: the nearest one that was
        int bd = 0;
        for (const auto & q : g.pace) {
            const int d = std::abs(q.b_ctx - b.first) + std::abs(q.b_ratio - b.second);
            if (!p || d < bd) { p = &q; bd = d; nb = { q.b_ctx, q.b_ratio }; }
        }
    }
    int dw = 0, dl = 0; uint64_t last = 0; double gain = 0.0;
    for (const auto * v : { &g.win, &g.lose }) {
        for (const auto & r : *v) {
            if (r.b_ctx != nb.first || r.b_ratio != nb.second) { continue; }
            (v == &g.win ? dw : dl)++;
            if (r.seq > last) { last = r.seq; gain = r.median > 0.0 ? 100.0 * (r.median - r.ms_tok) / r.median : 0.0; }
        }
    }
    bool on; const char * w;
    if (!p && sample && spec_pace_sample().on(n_out_asked)) { on = true; *sample = true; w = "with the draft after its first tokens: they measure the pace without it"; }
    else if (!p)            { on = false; w = "without the draft: no pace without it yet, measured first"; }
    else if (dw + dl == 0)  { on = true;  w = "with the draft: not tried in this bracket yet"; }
    else if (dw >= dl)      { on = true;  w = "with the draft: its kept decisions win"; }
    else {
        bool aged = p->ms.size() >= SPEC_REQ_KEEP;
        for (const auto & x : p->ms) { aged = aged && x.second > last; }
        on = aged;
        w = aged ? "with the draft: tried again, 10 requests without it since its last loss" : "without the draft: its kept decisions lose";
    }
    if (why) {
        char t[360];
        snprintf(t, sizeof t, "%s (bracket context 2^%d, in/out 2^%d%s; median without the draft %.3f ms a token over %zu; with it %d won, %d lost of the last %zu winning and %zu losing, "
                "the last one %+.1f%% against the median)", w, b.first, b.second - 10, nb == b ? "" : ", nearest seen bracket used", p ? spec_req_median(p->ms) : 0.0,
                p ? p->ms.size() : (size_t) 0, dw, dl, g.win.size(), g.lose.size(), gain);
        *why = t;
    }
    return on;
}

// the drafting source of each generated token of a request (lookup, MTP head, draft model, or off), as runs of token positions; the server logs
// each change and the runs at the request's end
struct spec_src_track {
    std::string cur;    // the source of the open run ("" before the first token)
    int from = 0;       // its first token position
    std::string runs;   // the closed runs, "off 0-119, ngram 120-301"
    // the source of the round that starts at token pos; true when it differs from the open run's (the run before is closed at pos - 1)
    bool step(const std::string & src, int pos) {
        if (src == cur) { return false; }
        if (cur.empty() && pos > 0) { cur = "off"; from = 0; }   // tokens before the first drafting round ran without a draft
        if (src == cur) { return false; }
        if (!cur.empty() && pos > from) { close(pos - 1); }
        cur = src; from = pos;
        return true;
    }
    // all runs up to token last (the request's last generated position)
    std::string done(int last) {
        if (!cur.empty() && last >= from) { close(last); }
        cur.clear();
        std::string r; r.swap(runs);
        return r;
    }
private:
    void close(int to) {
        char b[96]; snprintf(b, sizeof b, "%s%s %d-%d", runs.empty() ? "" : ", ", cur.c_str(), from, to);
        runs += b;
    }
};
