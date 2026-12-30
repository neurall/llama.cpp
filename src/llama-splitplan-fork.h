// The dense split planner's model of one split layer and its search, pure functions of per-layer numbers so tests/test-split-fork.cpp can run them with no GPU and no
// model. llama-dsplit-fork.cpp (dsplit_plan_compute) fills dsx_in from the model and the probe and calls dsx_plan; the reasoning behind each term is in the comments below.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

// Has the model's graph file token ranges for THIS model of the family (llm_arch_caps_fork knows only the family)? Gemma 4 has them for its dense models whose
// layers all keep their own KV (31B, 12B): not for the 26B with experts, nor for E2B / E4B (per-layer embeddings, layers that read another layer's KV).
inline bool llama_dsplit_gemma4_ranges_fork(uint32_t n_expert, uint32_t n_embd_per_layer, int64_t n_layer_kv_from_start, int64_t n_layer) {
    return n_expert == 0 && n_embd_per_layer == 0 && (n_layer_kv_from_start < 0 || n_layer_kv_from_start >= n_layer);
}

// A layer's experts in parts, in the order they are computed, each on its card: true where a part's sum goes into the next part's, on their card, so a card sends one sum to
// the others however many parts it computes. A card nobody waits for keeps its parts as they are: the owner's own (ranges: every card's rows are read by the others)
static inline std::vector<char> part_sums_join(const std::vector<int> & card, int owner, bool ranges) {
    std::vector<char> join(card.size(), 0);
    for (size_t i = 0; i + 1 < card.size(); ++i) { join[i] = card[i] == card[i + 1] && (ranges || card[i] != owner); }
    return join;
}

struct dsx_in {
    int64_t T = 0;                       // tokens of the pass
    int     L = 0;                       // layers
    std::vector<double> w, xf, E;        // per layer: compute weight (elements), share of it that is experts, expert bytes
    std::vector<double> kv_b, att_w;     // per layer: bytes of its KV cache the other card's range reads, share of the context attention
    std::vector<double> held_m, held_h;  // per layer: fraction of the experts already resident on the offload card / on the helper
    double w_sum = 0.0;
    double c_base = 0.0, att_tok = 0.0;  // compute per token without / with the part that is attention over the context (us)
    double rel = 1.0;                    // the helper's compute against the offload card's
    double Bm = 0.0, Bh = 0.0;           // upload rate of the offload card / the helper (GB/s)
    double b_in = 0.0, b_out = 0.0;      // bytes per token that cross per layer, there and back
};
struct dsx_out { double t_one = 0.0, best_split = -1.0, best_s = 0.55; std::vector<double> best_f; };

// may the split's weight copies (bytes) lie in a card's pool (cap)? pass_b: the largest pass, its graph and the KV it writes (0: not measured). A dense model needs all of it
// behind the copies. Beside experts shorter passes work too, but the copies shorten every pass of the card, split or not, and a pass streams a layer's experts once whatever its
// length: with less than an nth of the longest pass the card can run left, the uploads per token grow by more than n cards can give back. Not measured: it may fill the card.
// Whether a split wins is the planner's question, pass by pass
static inline bool split_copies_fit_fork(size_t bytes, size_t cap, bool dense, size_t pass_b, size_t n_cards) {
    const size_t longest = pass_b == 0 ? cap : std::min(pass_b, cap);
    return bytes <= cap && cap - bytes >= (dense ? pass_b : longest / std::max<size_t>(1, n_cards));
}

// One split layer, as the graph runs it (build_moe_ffn, range mode). Times in us from the start of the layer:
//   dense    both cards at once, each on its own tokens: the helper s x D / rel, the offload card (1 - s) x D
//   hand-in  an expert chain reads the hidden state of ALL tokens, so it starts when its own card's dense part is done AND the other card's tokens
//            have crossed the helper's link. This is what the first version of this model missed: it let the offload card compute experts while the
//            helper was still in its dense part, and so put 80-85% of the tokens on the helper. Measured, Qwen3.8-Flash-Next, 8.8k tokens, no experts
//            on the x4: 85% of the tokens there 135 ms per layer, 77% 127 ms (model then: 89 ms; this one: 150 and 142, the same slope).
//   chains   the offload card (1 - f) x X, the helper f x X / rel; a chain cannot end before its card's uploads of this layer have arrived
//   hand-out every range gets the other card's sum for its tokens back over the helper's link
//   link     the helper's link carries its expert uploads and all four hand-offs: the layer is never shorter than their sum
// s: the helper's share of the tokens, f: the helper's share of the layer's experts.
static inline double dsx_layer_us(const dsx_in & in, int il, double s, double f) {
    const double T = (double) in.T;
    const double cb = in.c_base * T * in.w[il] / in.w_sum;
    const double D = cb * (1.0 - in.xf[il]) + in.att_tok * in.att_w[il] * T, X = cb * in.xf[il];
    const double kv_in = in.kv_b[il] / (in.Bh * 1e3);   // the cache of this layer to the range on the other card
    const double tok_h = s * T, tok_m = (1.0 - s) * T;
    const double dense_h = s * D / in.rel + kv_in, dense_m = (1.0 - s) * D;
    const double in_m  = f < 1.0 ? tok_h * in.b_in  / (in.Bh * 1e3) : 0.0;   // the helper's tokens, to the offload card's chain
    const double in_h  = f > 0.0 ? tok_m * in.b_in  / (in.Bh * 1e3) : 0.0;   // the offload card's tokens, to the helper's chain
    const double out_h = f < 1.0 ? tok_h * in.b_out / (in.Bh * 1e3) : 0.0;   // the offload card's sum for the helper's tokens
    const double out_m = f > 0.0 ? tok_m * in.b_out / (in.Bh * 1e3) : 0.0;   // the helper's sum for the offload card's tokens
    const double up_m  = in.E[il] * (1.0 - f) * (1.0 - in.held_m[il]) / (in.Bm * 1e3);
    const double up_h  = in.E[il] * f         * (1.0 - in.held_h[il]) / (in.Bh * 1e3);
    const double end_m = f < 1.0 ? std::max(std::max(dense_m, dense_h + in_m) + (1.0 - f) * X,   up_m) : dense_m;
    const double end_h = f > 0.0 ? std::max(std::max(dense_h, dense_m + in_h) + f * X / in.rel,  up_h) : dense_h;
    const double t = std::max(std::max(end_h, end_m + out_h), std::max(end_m, f > 0.0 ? end_h + out_m : 0.0));
    return std::max(t, up_h + in_m + in_h + out_h + out_m + kv_in);
}

// One card's time (every layer on the offload card), and the best token share s of the helper with the best expert share f per layer. Experts move to the helper
// only for a clear win (10% of the layer): its hops and their stream synchronisations cost more than the model counts (Qwen3.8-Flash-Next, 3k tokens: 5% of the
// experts on the x4 cost about 3 ms per layer, measured). A dense layer (no experts) never gets any.
static inline dsx_out dsx_plan(const dsx_in & in) {
    dsx_out o;
    o.best_f.assign(in.L, 0.0);
    std::vector<double> cur_f(in.L, 0.0);
    for (int il = 0; il < in.L; ++il) {
        const double cl = (in.c_base * in.w[il] / in.w_sum + in.att_tok * in.att_w[il]) * (double) in.T;   // us: the layer on one card
        const double up = in.E[il] * (1.0 - in.held_m[il]) / (in.Bm * 1e3);
        o.t_one += std::max(cl, up);
    }
    for (double s = 0.20; s <= 0.801; s += 0.02) {
        double sum = 0.0;
        for (int il = 0; il < in.L; ++il) {
            double best_l = -1.0, bf = 0.0;
            for (int k = 0; k <= 20; ++k) {
                if (in.E[il] <= 0.0 && k > 0) { break; }   // a dense layer: no experts to share
                const double t = dsx_layer_us(in, il, s, k / 20.0);
                if (best_l < 0.0 || (k == 0 ? t < best_l : t < 0.90 * best_l)) { best_l = t; bf = k / 20.0; }
            }
            cur_f[il] = bf;
            sum += best_l;
        }
        if (o.best_split < 0.0 || sum < o.best_split) { o.best_split = sum; o.best_s = s; o.best_f = cur_f; }
    }
    return o;
}

// ---- any number of cards: the shares of the live balance and the planner's model, for N cards of any compute, link and memory ----------------
// A split pass gives every card that takes part one range of the tokens; one card, the expert card x (the fastest link), computes the experts of every
// layer for all tokens (the dense split alone; experts on the other cards are a measured trial, llama-dsplit-fork.cpp). Per card i, in microseconds:
//   a_i  per token of its range: its dense compute (measured: its dense time over its tokens; planned: the expert card's compute over its probed speed),
//        plus, for every card but x, the hand-offs of that token once per layer with experts over the slower of its own and x's link: its hidden state to
//        x (b_in bytes) and the experts' sum back (b_out). The way back holds up its next layer as much as the way there holds up the experts: both count.
//        This is what the first balance missed: on 2x RTX 3090 (x16 + x4) it equalised the dense compute alone and put 52-54% of the tokens on the x4 card,
//        where a fixed 45% was the fastest of 15/30/45/60% (GLM-5.3-Flash 3.5-bit, 15k: 420 prompt t/s against 387-389 at 30% and 60%).
//   k_i  per pass whatever its share: the KV cache of every attention layer that another card holds, read over the slower of the two links.
// The cards take equally long when k_i + s_i T a_i = lambda for every card that has a share and the shares add up to 1, s_i = (lambda - k_i) / (T a_i).
// A card takes part only when even min_share of the tokens does not make it the slowest: lambda >= k_i + min_share T a_i, its threshold (a card so slow,
// or whose fixed cost is so high, that it would hold the others up with a few tokens gets none). The sum of the shares grows with lambda and jumps by at
// least min_share where a card's threshold is passed, so lambda is the smallest value where the sum reaches 1 (found by bisection); when that is at a jump,
// the card that joins there takes what is left (it finishes a little early, the others at lambda). The expert card always keeps at least min_share (the
// router and the expert chains of the pass run there).
// The same rule gives the cards' parts of a matrix, so a card has
// two more numbers, for tokens and matrix parts alike:
//   cap  the share of the job its memory holds (1: all of it)
//   up   us to bring the whole job over its link: a share past cap is uploaded while the job runs and takes (s_i - cap) up, so the card ends at the later of its
//        compute and that upload (0: it takes nothing past cap). A fast card with little memory takes more parts than it holds at once this way.
// Caps that leave part of the job to nobody (no card may upload, and the caps add up to less than 1): no shares, an empty vector.
struct dsb_card { double a = 0.0, k = 0.0, cap = 1.0, up = 0.0; };
static inline std::vector<double> dsb_target(const std::vector<dsb_card> & c, double T, double min_share, int x) {
    const int n = (int) c.size();
    std::vector<double> s(n, 0.0);
    if (n == 0) { return s; }
    if (T <= 0.0) { T = 1.0; }
    auto share = [&](int i, double lam) {   // card i's share at lambda (0 below its threshold)
        if (c[i].a <= 0.0) { return 0.0; }
        double v = (lam - c[i].k) / (T * c[i].a);
        if (c[i].cap < 1.0) { v = std::min(v, std::max(0.0, c[i].cap) + (c[i].up > 0.0 ? lam / c[i].up : 0.0)); }
        if (i == x) { return std::max(min_share, v); }
        return lam >= c[i].k + min_share * T * c[i].a && v >= min_share * (1.0 - 1e-12) ? v : 0.0;
    };
    auto total = [&](double lam) { double t = 0.0; for (int i = 0; i < n; ++i) { t += share(i, lam); } return t; };
    double lo = 0.0, hi = 0.0;
    for (int i = 0; i < n; ++i) {   // any card alone with all the tokens (and all its uploads past its memory)
        if (c[i].a > 0.0) { hi = std::max({ hi, c[i].k + T * c[i].a, c[i].cap < 1.0 ? (1.0 - c[i].cap) * c[i].up : 0.0 }); }
    }
    if (hi <= 0.0) { if (x >= 0 && x < n) { s[x] = 1.0; } return s; }
    if (total(hi) < 1.0 - 1e-9) { return {}; }   // the cards' memory does not hold the job
    if (total(lo) >= 1.0) { hi = lo; }
    for (int it = 0; it < 200 && hi - lo > 1e-12 * hi; ++it) {
        const double mid = 0.5 * (lo + hi);
        (total(mid) >= 1.0 ? hi : lo) = mid;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { s[i] = share(i, hi); sum += s[i]; }
    if (sum > 1.0 + 1e-9) {   // at a jump: the cards that joined between lo and hi take what is left
        double joined = 0.0;
        for (int i = 0; i < n; ++i) { if (i != x && s[i] > 0.0 && share(i, lo) == 0.0) { joined += s[i]; } }
        const double left = std::max(0.0, joined - (sum - 1.0));
        for (int i = 0; i < n; ++i) { if (i != x && s[i] > 0.0 && share(i, lo) == 0.0) { s[i] *= joined > 0.0 ? left / joined : 0.0; } }
        sum = 0.0;
        for (double v : s) { sum += v; }
    }
    if (sum <= 0.0) { s.assign(n, 0.0); if (x >= 0 && x < n) { s[x] = 1.0; } return s; }
    for (double & v : s) { v /= sum; }
    return s;
}

// The cards' shares of every matrix of a model cut over them (the joint device, -sm tensor). t[j]: the time card j alone takes for the request (0: it could not be measured and
// gets nothing); cap[j]: the share of the model and its context that its memory holds (missing: all). The weights stay on the cards, so nothing crosses a link in
// proportion to a share (every card sends and gets a whole partial sum per merge, whatever its part): the shares follow the cards' speeds within their memory, and
// the links decide in the measured cut layer whether the matrices are cut at all. Cards within 3 % of each other count as equal (ways that differ by less
// count as equal; two probes of one card differ by that much). Empty: the cards' memory does not hold the model.
static inline std::vector<double> dsb_matrix_shares(std::vector<double> t, const std::vector<double> & cap, double min_share) {
    double lo = 0.0, hi = 0.0;
    for (double v : t) { if (v > 0.0) { lo = lo > 0.0 ? std::min(lo, v) : v; hi = std::max(hi, v); } }
    std::vector<dsb_card> c(t.size());
    for (size_t j = 0; j < t.size(); ++j) {
        c[j].a   = t[j] > 0.0 && hi < 1.03 * lo ? lo : t[j];
        c[j].cap = j < cap.size() ? cap[j] : 1.0;
    }
    return dsb_target(c, 1.0, min_share, -1);
}

// The tokens of every card for a pass of T tokens: s_i T, rounded so that they add up to T (largest remainder). A card that would get fewer than min_tok
// gives its share to the others (a range that small costs more in hand-offs than it saves); the expert card keeps at least min(min_tok, T).
static inline std::vector<int64_t> dsb_counts(int64_t T, const std::vector<double> & s, int64_t min_tok, int x) {
    const int n = (int) s.size();
    std::vector<double>  w(s);
    std::vector<int64_t> out(n, 0);
    if (T <= 0 || n == 0) { return out; }
    for (int round = 0; round <= n; ++round) {
        double sum = 0.0;
        for (double v : w) { sum += std::max(0.0, v); }
        if (sum <= 0.0) { out.assign(n, 0); if (x >= 0 && x < n) { out[x] = T; } return out; }
        int64_t used = 0;
        std::vector<std::pair<double, int>> rem;
        for (int i = 0; i < n; ++i) {
            const double e = std::max(0.0, w[i]) / sum * (double) T;
            out[i] = (int64_t) std::floor(e);
            used  += out[i];
            if (w[i] > 0.0) { rem.push_back({ e - std::floor(e), i }); }
        }
        std::sort(rem.begin(), rem.end(), [](const std::pair<double, int> & p, const std::pair<double, int> & q) {
            return p.first > q.first || (p.first == q.first && p.second < q.second);
        });
        for (size_t j = 0; used < T && !rem.empty(); j = (j + 1) % rem.size()) { out[rem[j].second]++; ++used; }
        int worst = -1;
        for (int i = 0; i < n; ++i) {
            if (i != x && w[i] > 0.0 && out[i] < min_tok && (worst < 0 || out[i] < out[worst])) { worst = i; }
        }
        if (worst < 0) { break; }
        w[worst] = 0.0;
    }
    if (x >= 0 && x < n) {   // the expert card's minimum, taken from the biggest ranges; a range that falls under min_tok by that goes to the expert card whole
        const int64_t need = std::min<int64_t>(min_tok, T);
        while (out[x] < need) {
            int big = -1;
            for (int i = 0; i < n; ++i) { if (i != x && out[i] > 0 && (big < 0 || out[i] > out[big])) { big = i; } }
            if (big < 0) { out[x] = T; break; }
            const int64_t take = std::min(need - out[x], out[big]);
            out[big] -= take; out[x] += take;
        }
        for (int i = 0; i < n; ++i) { if (i != x && out[i] > 0 && out[i] < min_tok) { out[x] += out[i]; out[i] = 0; } }
    }
    return out;
}
// The same counts in whole steps of the kernels' rows: a card pays more a token just above a step (Qwen3.8 27B on two RTX 3090, a pass of 4096 tokens: 638-652 us a token at 2089-2104
// rows, 612-620 below 2048), so the exact cut read the dearer card as the slower one and swung around the even cut, 1533-1552 ms a pass against 1452 at 2048 + 2048. Each
// card starts with the whole steps in its share; every further step, and the odd rest of T, goes to the card that would be done first with it: the slowest card is done as early
// as whole steps allow. s: the cards' speeds (tokens a time), as above
static inline std::vector<int64_t> dsb_counts_step(int64_t T, const std::vector<double> & s, int64_t min_tok, int x, int64_t step) {
    const std::vector<int64_t> exact = dsb_counts(T, s, min_tok, x);
    if (step <= 1) { return exact; }
    std::vector<int64_t> n(exact.size(), 0);
    int64_t left = std::max<int64_t>(0, T);
    double sum = 0.0;
    for (size_t i = 0; i < n.size(); ++i) { sum += exact[i] > 0 ? std::max(0.0, s[i]) : 0.0; }
    for (size_t i = 0; i < n.size(); ++i) {   // (by the speeds of the cards that take part: the exact counts give what a left-out card had to one card)
        const int64_t part = sum > 0.0 ? (int64_t) (std::max(0.0, s[i]) / sum * (double) T) / step * step : 0;
        n[i] = std::max(std::min(exact[i], min_tok), std::min(exact[i], part));
        left -= n[i];
    }
    while (left > 0) {
        const int64_t d = std::min(left, step);
        int best = x;
        double t_best = -1.0;
        for (size_t i = 0; i < n.size(); ++i) {
            if (exact[i] <= 0 || !(s[i] > 0.0)) { continue; }
            const double t = (double) (n[i] + d) / s[i];
            if (t_best < 0.0 || t < t_best) { t_best = t; best = (int) i; }
        }
        if (best < 0) { return exact; }
        n[best] += d;
        left -= d;
    }
    return n;
}

// The shares of the pass after a measured one, for equal own time on every card: s_i is proportional to 1 / (card i's us a token + its hand-offs). The whole step at once, calculated from the
// measured times: a prompt has two or three passes, no room for small steps. Not from the waits: on an expert model they hold the other card's experts too, and tokens moved after them made
// Flash-Next's pass slower (4472 ms at equal time, 4568 at equal waits). Empty: a card has no time
static inline std::vector<double> dsb_shares_after_pass(const std::vector<double> & c, const std::vector<double> & hop) {
    std::vector<double> s(c.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < c.size(); ++i) {
        if (!(c[i] > 0.0)) { return {}; }
        s[i] = 1.0 / (c[i] + (i < hop.size() ? hop[i] : 0.0));
        sum += s[i];
    }
    if (!(sum > 0.0)) { return {}; }
    for (double & v : s) { v /= sum; }
    return s;
}
// A card's dense us a token at context x, from its passes before (oldest first; x: the cells an average token of the pass saw). Attention makes a token dearer along the prompt, on each card
// by its own rate, so the last pass's cost is another position's: GLM 5.4's second card wants 19% of the tokens at the start and 23% from 6k on, and got 22 and 17. The slope starts at the
// one the start's probe gives (g0) and moves to the passes' own as their contexts lie further apart than the tokens of one pass (T tokens spread by T^2 / 12)
struct dsb_cost_pt { double x = 0.0, c = 0.0, T = 0.0; };
static inline double dsb_cost_at(const std::vector<dsb_cost_pt> & p, double x, double g0) {
    double W = 0.0, mx = 0.0, mc = 0.0, sxx = 0.0, sxc = 0.0, w = 1.0;
    // suspect: how fast older passes are forgotten (0.7 a pass) was chosen: after a power change the old speed stays in the shares for about six passes. The weight should
    // follow from how far a pass lies away in place and length.
    for (size_t i = p.size(); i-- > 0; w *= 0.7) { W += w; mx += w * p[i].x; mc += w * p[i].c; }
    if (W <= 0.0) { return 0.0; }
    mx /= W; mc /= W; w = 1.0;
    for (size_t i = p.size(); i-- > 0; w *= 0.7) { sxx += w * (p[i].x - mx) * (p[i].x - mx); sxc += w * (p[i].x - mx) * (p[i].c - mc); }
    const double k = std::max(1.0, p.back().T * p.back().T / 12.0), g = std::max(0.0, (sxc + k * std::max(0.0, g0)) / (sxx + k)), c = mc + g * (x - mx);
    return c > 0.0 ? c : p.back().c;
}
// The attention of a stretch of tokens, each token priced at its own position and summed: where the cost bends (a window that is full, a sparse selection) the price at the
// stretch's mean position is wrong. us_at(p): us of the token at position p. The running sums make any stretch two lookups, so every cut of a pass can be tried
struct att_sums {
    std::vector<double> sum = { 0.0 };   // [p]: all tokens before p
    template <class F> void grow(int64_t end, F && us_at) { while ((int64_t) sum.size() <= end) { sum.push_back(sum.back() + us_at((int64_t) sum.size() - 1)); } }
    double us(int64_t from, int64_t to) const { const int64_t n = (int64_t) sum.size() - 1; return sum[std::clamp<int64_t>(to, 0, n)] - sum[std::clamp<int64_t>(from, 0, n)]; }
};
// The same from each layer's own times. The cards meet at every layer's experts, so a layer's dense part lasts as long as its slower card: equal totals leave a wait in each layer whose
// ratio of the cards differs from the total's (a full-attention layer against a recurrent one). The shares with the smallest sum over the layers of the slowest card's time.
// seg[i][l]: card i's dense us a token in layer l. Unlike the waits these times hold no expert work of the other card. Empty: the cards' layers do not match
static inline double dsb_layers_us(const std::vector<std::vector<double>> & seg, const std::vector<double> & hop, const std::vector<double> & s) {
    double t = 0.0;
    for (size_t l = 0; l < seg[0].size(); ++l) {
        double w = 0.0;
        for (size_t i = 0; i < seg.size(); ++i) { w = std::max(w, s[i] * (seg[i][l] + (i < hop.size() ? hop[i] : 0.0) / (double) seg[0].size())); }
        t += w;
    }
    return t;
}
static inline std::vector<double> dsb_shares_by_layer(const std::vector<std::vector<double>> & seg, const std::vector<double> & hop) {
    std::vector<double> c(seg.size(), 0.0);
    for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i].empty() || seg[i].size() != seg[0].size()) { return {}; }
        for (double v : seg[i]) { c[i] += v; }
    }
    std::vector<double> s = dsb_shares_after_pass(c, hop);   // the start: equal totals
    if (s.size() < 2) { return {}; }
    // the sum is convex: tokens move between two cards at a time to the pair's minimum
    for (int sweep = 0; sweep < (s.size() == 2 ? 1 : 8); ++sweep) {
        for (size_t i = 0; i < s.size(); ++i) {
            for (size_t j = i + 1; j < s.size(); ++j) {
                const double both = s[i] + s[j], before = dsb_layers_us(seg, hop, s);
                std::vector<double> a = s, b = s;
                double lo = 0.0, hi = both;
                for (int it = 0; it < 60; ++it) {
                    const double m = (hi - lo) / 3.0;
                    a[i] = lo + m; a[j] = both - a[i];
                    b[i] = hi - m; b[j] = both - b[i];
                    if (dsb_layers_us(seg, hop, a) <= dsb_layers_us(seg, hop, b)) { hi = b[i]; } else { lo = a[i]; }
                }
                a[i] = (lo + hi) / 2.0; a[j] = both - a[i];
                if (dsb_layers_us(seg, hop, a) < before) { s = a; }
            }
        }
    }
    return s;
}
// The search for the cards' ratio before the first request (found live in a few token passes, nothing stored): each pass gives the next cut and the length doubles, until a
// cut moves no less than the one before (from there on it is noise), or three lengths in a row ask for less than one step of the cut (two: the first is so short that a step is an eighth of it). On the noise alone MiMo
// V2.6 stopped at 4096, 8192 or 16384 tokens from start to start, 84 to 121 s until the server was ready. That length runs once more and its times stand: the first run of a length builds its graph and reads a card up to 6% slower
struct dsb_ratio_search {
    int64_t T = 0, T_max = 0;
    int     passes = 0;
    double  moved = -1.0;
    bool    last = false;
    int64_t grain = 0;     // the step a card's tokens are cut in, 0: not known
    int     held = 0;      // the lengths in a row whose cut stood
    // the tokens of the pass that ran. Fewer than asked for (the pools took the length in several passes): no longer pass fits, so this one's times stand
    void ran(int64_t n) { if (n > 0 && n < T) { T = T_max = n; last = true; } }
    // the pass of T tokens ran with the shares s and asks for next. false: the search is done
    bool step(const std::vector<double> & s, const std::vector<double> & next) {
        ++passes;
        if (last) { return false; }
        double d = 0.0;
        for (size_t i = 0; i < s.size() && i < next.size(); ++i) { d = std::max(d, std::fabs(next[i] - s[i])); }
        const bool noise = moved >= 0.0 && d >= moved;
        moved = d;
        held = d * (double) T < (double) grain ? held + 1 : 0;
        if (noise || held >= 3 || T * 2 > T_max) { last = true; return true; }
        T *= 2;
        return true;
    }
};

// One step of the live balance, from the shares s the measured pass ran with toward the target: the first measured pass of a size goes all the way (the cards'
// speeds are known only now), later passes half way (one pass's times have noise). Nothing moves while the cards' times t_i (those with a share) are within
// `hold` of each other, relative to the longest. Returns that gap.
static inline double dsb_step(std::vector<double> & s, const std::vector<double> & target, const std::vector<double> & t, bool first, double hold) {
    double tmax = 0.0, tmin = -1.0;
    for (size_t i = 0; i < t.size() && i < s.size(); ++i) {
        if (s[i] > 0.0 && t[i] > 0.0) { tmax = std::max(tmax, t[i]); tmin = tmin < 0.0 ? t[i] : std::min(tmin, t[i]); }
    }
    const double gap = tmax > 0.0 ? (tmax - tmin) / tmax : 0.0;
    if (!first && gap < hold) { return gap; }
    double sum = 0.0;
    for (size_t i = 0; i < s.size() && i < target.size(); ++i) {
        s[i] = std::max(0.0, first ? target[i] : s[i] + 0.5 * (target[i] - s[i]));
        sum += s[i];
    }
    if (sum > 0.0) { for (double & v : s) { v /= sum; } }
    return gap;
}

// The experts' shares toward equal expert times: a card's expert time per whole share of the experts is m_i / f_i, so the shares that make those times equal
// are proportional to f_i / m_i (their sum stays what it was). A card without experts (f_i = 0) or without a measurement (m_i = 0) keeps its share.
static inline std::vector<double> dsb_expert_target(const std::vector<double> & f, const std::vector<double> & m) {
    std::vector<double> out(f);
    double sum_w = 0.0, sum_f = 0.0;
    for (size_t i = 0; i < f.size() && i < m.size(); ++i) { if (f[i] > 0.0 && m[i] > 0.0) { sum_w += f[i] / m[i]; sum_f += f[i]; } }
    if (sum_w <= 0.0) { return out; }
    for (size_t i = 0; i < f.size() && i < m.size(); ++i) { if (f[i] > 0.0 && m[i] > 0.0) { out[i] = sum_f * (f[i] / m[i]) / sum_w; } }
    return out;
}

// The experts' shares of the pass after a measured one, for the earliest end of the slowest card. f: the shares it ran with, m: each card's ms on its experts, up_all: each card's ms to load
// every expert over its own link, front: the dense parts' ms. The uploads run beside all the compute, so card i takes max(share x up_all[i], front + share x m[i] / f[i]).
// Compute alone gave a card at 100 W a quarter of the experts in passes the uploads bound: GLM 5.3, 1010 tokens, 82 GB over one link and 27 over the other, 3.7 s against 2.8 at even shares.
// Empty, the plan's shares stay: a card without experts or time
static inline std::vector<double> dsb_expert_shares_after_pass(const std::vector<double> & f, const std::vector<double> & m, const std::vector<double> & up_all, double front) {
    const size_t n = f.size();
    if (n == 0 || m.size() != n || up_all.size() != n) { return {}; }
    double hi = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!(f[i] > 0.0) || !(m[i] > 0.0)) { return {}; }
        hi = std::max({ hi, up_all[i], front + m[i] / f[i] });
    }
    const auto share = [&](size_t i, double t) { return std::max(0.0, std::min(up_all[i] > 0.0 ? t / up_all[i] : 1e9, (t - front) * f[i] / m[i])); };   // what card i finishes in t ms
    const auto sum = [&](double t) { double a = 0.0; for (size_t i = 0; i < n; ++i) { a += share(i, t); } return a; };
    double lo = 0.0;
    for (int k = 0; k < 60; ++k) { const double t = 0.5 * (lo + hi); (sum(t) < 1.0 ? lo : hi) = t; }
    std::vector<double> out(n, 0.0);
    const double all = sum(hi);
    for (size_t i = 0; i < n; ++i) { out[i] = share(i, hi) / all; }
    return out;
}

// The planner's model of a split pass over N cards (the dense split alone: x computes the experts of every layer for all tokens). Per layer, the cards'
// dense parts run at once, each on its own tokens; x's expert chain starts when every range's hidden state has arrived; its uploads run ahead of the compute.
struct dsxn_in {
    int64_t T = 0;
    int     L = 0;
    std::vector<double> w, xf, E, kv_b, att_w;   // per layer, as in dsx_in
    std::vector<int>    lcard;                   // per layer: the card (index) that holds its KV cache, -1 when none of the cards does
    std::vector<double> lB;                      // per layer: the upload rate of the card that holds its KV cache (GB/s)
    double w_sum = 0.0, c_base = 0.0, att_tok = 0.0, b_in = 0.0, b_out = 0.0;
    std::vector<double> rel, B;                  // per card: compute against the expert card's, upload rate (GB/s)
    std::vector<std::vector<double>> held;       // per card, per layer: the share of the layer's experts in that card's pool
    int    x = 0;                                // the expert card
    std::vector<int> home;                       // per layer: the card that computes its experts in the dense split alone (empty or -1: x)
    // suspect: the least share was chosen, not calculated: a card that should get 3 % of the tokens gets 5 or none. The kernels work in tiles of 128 tokens, so the least share
    // of a pass of T tokens is 128 / T.
    double min_share = 0.05;
    // a hand-off that blocks the host: us per crossing and per byte (the start's copy probe; 0, 0: the pair copies in stream order). ggml's fallback copy drains
    // both cards first, so nothing overlaps it (Vulkan copies async only within one device: MiMo 11k on two cards, split 13.5-16.5 s against one card 11.0)
    double xb_a = 0.0, xb_b = 0.0;
    // cells before the pass (< 0: every token priced at the pass's average): a token attends to the cells before it, so a range's attention is priced at its
    // middle token's cells (dsxn_att_pos)
    double c0 = -1.0;
    double ram = 0.0;   // GB/s the RAM gives in all, measured at the start: the cards' uploads share it (0: not known, no limit)
};
struct dsxn_out { double t_one = 0.0, t_split = -1.0; std::vector<double> s; };
// A pass's inputs as one line of text and back: a recorded pass is calculated again without the cards (the PASSIN lines of a token debugger's log, tests/test-split-fork.cpp).
// key=value, a list as v,v*n (n times the same), one entry per field of dsxn_in; held per card
template <class F> static inline void dsxn_fields(F & f, dsxn_in & in) {
    f.num("T", in.T); f.num("L", in.L); f.num("x", in.x); f.num("w_sum", in.w_sum); f.num("c_base", in.c_base); f.num("att_tok", in.att_tok); f.num("b_in", in.b_in); f.num("b_out", in.b_out);
    f.num("min_share", in.min_share); f.num("xb_a", in.xb_a); f.num("xb_b", in.xb_b); f.num("c0", in.c0); f.num("ram", in.ram);
    f.list("w", in.w); f.list("xf", in.xf); f.list("E", in.E); f.list("kv_b", in.kv_b); f.list("att_w", in.att_w); f.list("lcard", in.lcard); f.list("lB", in.lB); f.list("rel", in.rel); f.list("B", in.B);
    f.list("home", in.home);
    in.held.resize(in.rel.size());
    for (size_t i = 0; i < in.held.size(); ++i) { f.list(("held" + std::to_string(i)).c_str(), in.held[i]); }
}
struct dsxn_writer {
    std::string o;
    static std::string txt(double v) { char b[40]; snprintf(b, sizeof(b), "%.9g", v); return b; }
    template <class T> void num(const char * k, T & v) { o += (o.empty() ? "" : " ") + std::string(k) + "=" + txt((double) v); }
    template <class T> void list(const char * k, std::vector<T> & v) {
        o += " " + std::string(k) + "=";
        for (size_t i = 0, j; i < v.size(); i = j) {
            for (j = i + 1; j < v.size() && v[j] == v[i]; ++j) {}
            o += (i ? "," : "") + txt((double) v[i]) + (j - i > 1 ? "*" + std::to_string(j - i) : "");
        }
    }
};
struct dsxn_reader {
    const std::string & s;
    const char * at(const char * k) const { const std::string t = " " + std::string(k) + "="; const size_t p = (" " + s).find(t); return p == std::string::npos ? nullptr : s.c_str() + p + t.size() - 1; }
    template <class T> void num(const char * k, T & v) { if (const char * p = at(k)) { v = (T) strtod(p, nullptr); } }
    template <class T> void list(const char * k, std::vector<T> & v) {
        v.clear();
        char * e = nullptr;
        for (const char * p = at(k); p && *p && *p != ' '; p = *e == ',' ? e + 1 : e) {
            const double x = strtod(p, &e);
            if (e == p) { break; }
            const long n = *e == '*' ? strtol(e + 1, &e, 10) : 1;
            v.insert(v.end(), (size_t) std::max(0L, n), (T) x);
        }
    }
};
static inline std::string dsxn_save(dsxn_in in) { dsxn_writer f; dsxn_fields(f, in); return f.o; }
static inline dsxn_in dsxn_load(const std::string & line) { dsxn_reader f { line }; dsxn_in in; dsxn_fields(f, in); return in; }

// Each card's attention per token against the pass's average. The ranges go in card order, the expert card last (llama-dsplit-fork.cpp g_card_order), and a
// token attends to the cells before it: the range [A, A + s) is priced at its middle token's cells, c0 + T (A + s / 2), the pass's average at c0 + T / 2
// (att_tok is the attention that grows with the cells). GLM 12k on two Vulkan cards: the expert card's last 55% of the tokens hold 80% of the
// attention, priced at 55% the split looked 0.98 x one card, it measured 1.19.
static inline std::vector<double> dsxn_att_pos(const dsxn_in & in, const std::vector<double> & s) {
    std::vector<double> f(in.rel.size(), 1.0);
    if (!(in.c0 >= 0.0) || s.size() != f.size() || in.T <= 0) { return f; }
    const double T = (double) in.T;
    double A = 0.0;
    for (size_t i = 0; i < f.size(); ++i) { f[i] = (in.c0 + T * (A + 0.5 * s[i])) / (in.c0 + 0.5 * T); A += s[i]; }
    return f;
}

// a_i and k_i of every card over the whole pass (see dsb_card); f: each card's attention against the pass's average (dsxn_att_pos)
static inline std::vector<dsb_card> dsxn_cards(const dsxn_in & in, const std::vector<double> & f) {
    const int n = (int) in.rel.size();
    std::vector<dsb_card> c(n);
    for (int i = 0; i < n; ++i) {
        for (int il = 0; il < in.L; ++il) {
            const double D = in.c_base * in.w[il] / in.w_sum * (1.0 - in.xf[il]) + in.att_tok * in.att_w[il] * f[i];   // us per token of the layer's dense part
            c[i].a += D / std::max(1e-9, in.rel[i]);
            const bool blk = in.xb_a > 0.0 || in.xb_b > 0.0;   // blocking hand-offs: per byte at the probed rate (dsxn_layer_us adds the crossings serial)
            if (in.E[il] > 0.0 && i != in.x) { c[i].a += (in.b_in + in.b_out) * (blk ? in.xb_b : 1.0 / (std::min(in.B[i], in.B[in.x]) * 1e3)); }
            if (in.kv_b[il] > 0.0 && in.lcard[il] != i) { c[i].k += blk ? in.xb_a + in.kv_b[il] * in.xb_b : in.kv_b[il] / (std::min(in.B[i], in.lB[il]) * 1e3); }
        }
    }
    return c;
}

static inline double dsxn_layer_us(const dsxn_in & in, int il, const std::vector<double> & s, const std::vector<double> & f) {
    const double T  = (double) in.T;
    const double cb = in.c_base * T * in.w[il] / in.w_sum;
    const double Dm = cb * (1.0 - in.xf[il]), Da = in.att_tok * in.att_w[il] * T, X = cb * in.xf[il];   // the dense part: matmuls, attention (by position, f)
    const bool   moe = in.E[il] > 0.0, blk = in.xb_a > 0.0 || in.xb_b > 0.0;
    const int    xc = il < (int) in.home.size() && in.home[il] >= 0 ? in.home[il] : in.x;   // the card that computes this layer's experts
    double front = 0.0;   // when the expert card holds every range's hidden state (a layer without experts: when the last card is done)
    double serial = 0.0;  // blocking crossings (xb_a, xb_b): both cards drained, nothing overlaps them
    for (int i = 0; i < (int) s.size(); ++i) {
        if (s[i] <= 0.0) { continue; }
        double t = s[i] * (Dm + Da * f[i]) / std::max(1e-9, in.rel[i]);
        if (in.kv_b[il] > 0.0 && in.lcard[il] != i) {
            if (blk) { serial += in.xb_a + in.kv_b[il] * in.xb_b; } else { t += in.kv_b[il] / (std::min(in.B[i], in.lB[il]) * 1e3); }
        }
        if (moe && i != xc) {   // the range's hidden state to the expert card and the experts' sum back: two crossings
            const double by = s[i] * T * (in.b_in + in.b_out);
            if (blk) { serial += 2.0 * in.xb_a + by * in.xb_b; } else { t += by / (std::min(in.B[i], in.B[xc]) * 1e3); }
        }
        front = std::max(front, t);
    }
    if (!moe) { return front + serial; }
    const double up = in.E[il] * (1.0 - in.held[xc][il]) / (in.B[xc] * 1e3), Xc = X / std::max(1e-9, in.rel[xc]);
    // a blocking crossing drains the expert card, the uploads queued for the layers ahead with it (they share its backend): they stop running ahead and add
    // (two Vulkan cards: split minus one card 4.2 s on MiMo 11k against its 4.0 s upload, GLM 12k 4-5 / 4.0, qni4 2.3 / 1.7, qni3 2.2 / 1.3)
    return blk ? front + Xc + up + serial : std::max(front + Xc, up);
}

// The compute per token a timed unsplit pass took holds the slower cards' own layers at their speed: back to the expert card's speed, which the plan divides by
// `rel` again. c_us: the whole token, att_us: the attention in it, timed (att_timed) or calculated for the expert card. Needs w, w_sum, att_w, lcard, rel, x
static inline void dsxn_timed_compute(dsxn_in & in, double c_us, double att_us, bool att_timed) {
    double h = 0.0, ha = 0.0, na = 0.0;
    for (int il = 0; il < in.L; ++il) {
        const double r = std::max(1e-9, in.rel[in.lcard[il] >= 0 ? in.lcard[il] : in.x]);
        h += in.w[il] / in.w_sum / r; ha += in.att_w[il] / r; na += in.att_w[il];
    }
    ha = na > 0.0 ? ha / na : 1.0;
    const double att = std::min(c_us, att_timed ? att_us : att_us * ha);
    in.att_tok = att / ha;
    in.c_base  = (c_us - att) / h;
}

// one card at a time (an unsplit pass runs each layer on the card that holds it, a layer no card holds on the expert card) and the split with the shares that
// make the cards take equally long. Every layer priced at the expert card's speed made an unsplit pass over a card at 100 W look like 5.1 s, it took 23.1
// (NemoChonk Flash 12.7k beside a card at 280 W; the split, 6.2 s in the plan, was not taken)
static inline dsxn_out dsxn_plan(const dsxn_in & in) {
    dsxn_out o;
    for (int il = 0; il < in.L; ++il) {
        const int    i  = in.lcard[il] >= 0 ? in.lcard[il] : in.x;
        const double cl = (in.c_base * in.w[il] / in.w_sum + in.att_tok * in.att_w[il]) * (double) in.T / std::max(1e-9, in.rel[i]);
        const double up = in.E[il] * (1.0 - in.held[i][il]) / (in.B[i] * 1e3);
        o.t_one += std::max(cl, up);
    }
    o.s = dsb_target(dsxn_cards(in, std::vector<double>(in.rel.size(), 1.0)), (double) in.T, in.min_share, in.x);
    // the shares move the ranges and the ranges each card's attention: settle them together (half steps, a few rounds)
    for (int it = 0; it < 32 && in.c0 >= 0.0; ++it) {
        const std::vector<double> s1 = dsb_target(dsxn_cards(in, dsxn_att_pos(in, o.s)), (double) in.T, in.min_share, in.x);
        double d = 0.0;
        for (size_t i = 0; i < s1.size() && i < o.s.size(); ++i) { d = std::max(d, std::fabs(s1[i] - o.s[i])); o.s[i] = 0.5 * (o.s[i] + s1[i]); }
        if (d < 1e-4) { break; }
    }
    const std::vector<double> f = dsxn_att_pos(in, o.s);
    o.t_split = 0.0;
    for (int il = 0; il < in.L; ++il) { o.t_split += dsxn_layer_us(in, il, o.s, f); }
    return o;
}

// The dense split plus experts on the helpers (prefill mode "dense split + experts"). fx: each card's share
// of every layer's experts (the expert card's is 1 - the helpers'). Per layer the dense parts run as in dsxn_layer_us; then every card with a share computes it:
// its compute at its speed, plus (a helper) the other ranges' hidden states in and their expert sums back over its link; its uploads run ahead.
// suspect: X, the experts' kernels, is tokens x a rate alone. The kernels also read every expert of the layer out of video memory once a pass, however few tokens it got: a short pass comes
// out too fast and the shares of both cards with it. todo: X from volume and bandwidth: the bytes the kernels read (an expert again for every tile of rows it gets) / the card's measured
// video memory rate less what its uploads write meanwhile, against the compute of the rows. The same X stands in dsxn_layer_us, dsxn_expert_shares, dsxn_plan and dsxn_parts
static inline double dsxn_layer_x_us(const dsxn_in & in, int il, const std::vector<double> & s, const std::vector<double> & f, const std::vector<double> & fx) {
    if (in.E[il] <= 0.0) { return dsxn_layer_us(in, il, s, f); }
    const double T  = (double) in.T;
    const double cb = in.c_base * T * in.w[il] / in.w_sum;
    const double Dm = cb * (1.0 - in.xf[il]), Da = in.att_tok * in.att_w[il] * T, X = cb * in.xf[il];
    const bool   blk = in.xb_a > 0.0 || in.xb_b > 0.0;
    double front = 0.0, serial = 0.0;
    for (int i = 0; i < (int) s.size(); ++i) {
        if (s[i] <= 0.0) { continue; }
        double t = s[i] * (Dm + Da * f[i]) / std::max(1e-9, in.rel[i]);
        if (in.kv_b[il] > 0.0 && in.lcard[il] != i) {
            if (blk) { serial += in.xb_a + in.kv_b[il] * in.xb_b; } else { t += in.kv_b[il] / (std::min(in.B[i], in.lB[il]) * 1e3); }
        }
        if (i != in.x) {
            const double by = s[i] * T * (in.b_in + in.b_out);
            if (blk) { serial += 2.0 * in.xb_a + by * in.xb_b; } else { t += by / (std::min(in.B[i], in.B[in.x]) * 1e3); }
        }
        front = std::max(front, t);
    }
    double end = 0.0, up_all = 0.0, chain_max = 0.0, bytes = 0.0;
    for (int i = 0; i < (int) fx.size() && i < (int) in.rel.size(); ++i) {
        if (fx[i] <= 0.0) { continue; }
        double chain = fx[i] * X / std::max(1e-9, in.rel[i]);
        if (i != in.x) {   // the other ranges' hidden states to this helper and its expert sums back
            const double by = (1.0 - (i < (int) s.size() ? s[i] : 0.0)) * T * (in.b_in + in.b_out);
            if (blk) { serial += 2.0 * in.xb_a + by * in.xb_b; } else { chain += by / (std::min(in.B[i], in.B[in.x]) * 1e3); }
        }
        const double by = fx[i] * in.E[il] * (1.0 - in.held[i][il]), up = by / (in.B[i] * 1e3);
        bytes += by; up_all += up; chain_max = std::max(chain_max, chain);
        end = std::max(end, std::max(front + chain, up));
    }
    if (in.ram > 0.0) { end = std::max(end, bytes / (in.ram * 1e3)); }   // the links side by side ask for more than the RAM gives
    return blk ? front + chain_max + up_all + serial : end;
}
// The dense split alone has two forms: every layer's experts on the expert card, or each layer's on the card whose blocks hold them (home): no upload of what is held there, at that card's
// speed. true: home is the shorter; t: the time of the chosen one. DeepSeek V4 at 280 + 100 W: at home 2500 ms against 3040 for 441 tokens; from about 8000 the slow card's compute costs more
static inline bool dsxn_split_home(const dsxn_in & in, const std::vector<int> & home, const std::vector<double> & s, double & t) {
    dsxn_in h = in, x = in;
    h.home = home; x.home.clear();
    const std::vector<double> f = dsxn_att_pos(in, s);
    double th = 0.0, tx = 0.0;
    for (int il = 0; il < in.L; ++il) { th += dsxn_layer_us(h, il, s, f); tx += dsxn_layer_us(x, il, s, f); }
    t = std::min(th, tx);
    return th < tx;
}
// The experts' shares of the cards for "dense split + experts": every card's expert chain ends together, a card's time for all the experts being the larger of
// its compute (X / rel) and its uploads (the bytes it does not hold over its link), summed over the expert layers. Out: fx per card, summing to 1.
static inline std::vector<double> dsxn_expert_shares(const dsxn_in & in) {
    const int n = (int) in.rel.size();
    std::vector<double> t(n, 0.0), fx(n, 0.0);
    for (int il = 0; il < in.L; ++il) {
        if (in.E[il] <= 0.0) { continue; }
        const double X = in.c_base * (double) in.T * in.w[il] / in.w_sum * in.xf[il];
        for (int i = 0; i < n; ++i) { t[i] += std::max(X / std::max(1e-9, in.rel[i]), in.E[il] * (1.0 - in.held[i][il]) / (in.B[i] * 1e3)); }
    }
    double inv = 0.0;
    for (int i = 0; i < n; ++i) { if (t[i] > 0.0) { inv += 1.0 / t[i]; } }
    for (int i = 0; i < n; ++i) { fx[i] = t[i] > 0.0 && inv > 0.0 ? 1.0 / t[i] / inv : 0.0; }
    return fx;
}
// the pass with the dense split's shares s and the experts at fx
static inline double dsxn_split_x_us(const dsxn_in & in, const std::vector<double> & s, const std::vector<double> & fx) {
    const std::vector<double> f = dsxn_att_pos(in, s);
    double t = 0.0;
    for (int il = 0; il < in.L; ++il) { t += dsxn_layer_x_us(in, il, s, f, fx); }
    return t;
}

// What each card does in a pass by the calculation (us): its dense part, its experts, its uploads. s: each card's share of the tokens, fx: of the experts (empty: the dense split alone,
// every layer's experts on one card); s empty: the pass is not cut, every layer runs on the card that holds it. Beside the kernel times of a pass that ran it says which part of the
// calculation is wrong. fx in the result: the card's share of the experts' work
struct dsxn_part { double dense = 0.0, experts = 0.0, up = 0.0, fx = 0.0; };
static inline std::vector<dsxn_part> dsxn_parts(const dsxn_in & in, const std::vector<double> & s, const std::vector<double> & fx) {
    const int n = (int) in.rel.size();
    const double T = (double) in.T;
    const std::vector<double> f = s.empty() ? std::vector<double>(n, 1.0) : dsxn_att_pos(in, s);
    std::vector<dsxn_part> c(n);
    double all = 0.0;
    for (int il = 0; il < in.L; ++il) {
        const double cb = in.c_base * T * in.w[il] / in.w_sum, Dm = cb * (1.0 - in.xf[il]), Da = in.att_tok * in.att_w[il] * T, X = cb * in.xf[il];
        const int xc = il < (int) in.home.size() && in.home[il] >= 0 ? in.home[il] : in.x;   // as in dsxn_layer_us
        all += X;
        for (int i = 0; i < n; ++i) {
            const double own = i == (in.lcard[il] >= 0 ? in.lcard[il] : in.x) ? 1.0 : 0.0, sh = s.empty() ? own : i < (int) s.size() ? s[i] : 0.0,
                         xh = s.empty() ? own : fx.empty() ? (i == xc ? 1.0 : 0.0) : i < (int) fx.size() ? fx[i] : 0.0;
            c[i].fx      += xh * X;
            c[i].dense   += sh * (Dm + Da * f[i]) / std::max(1e-9, in.rel[i]);
            c[i].experts += xh * X / std::max(1e-9, in.rel[i]);
            c[i].up      += xh * in.E[il] * (1.0 - in.held[i][il]) / (in.B[i] * 1e3);
        }
    }
    for (auto & q : c) { q.fx = all > 0.0 ? q.fx / all : 0.0; }
    return c;
}
// a cut pass with the shares it was given: the dense split alone (fx empty) or with shared experts
static inline double dsxn_cut_us(const dsxn_in & in, const std::vector<double> & s, const std::vector<double> & fx) {
    if (!fx.empty()) { return dsxn_split_x_us(in, s, fx); }
    const std::vector<double> f = dsxn_att_pos(in, s);
    double t = 0.0;
    for (int il = 0; il < in.L; ++il) { t += dsxn_layer_us(in, il, s, f); }
    return t;
}

// the split as it runs: the dense parts over the cards, the experts on the expert card or shared, whichever is faster. The pass planner priced the first alone and called a pass
// of DeepSeek V4.1 7.4 s that the split planner called 3.9 and that took 3.5
static inline double dsxn_split_best_us(const dsxn_in & in, const dsxn_out & o) {
    return o.t_split > 0.0 ? std::min(o.t_split, dsxn_split_x_us(in, o.s, dsxn_expert_shares(in))) : o.t_split;
}

// "dense split + experts by whole layers": two cards, helper 0 takes every expert of K MoE layers,
// the expert card the rest, so no layer sums experts across cards. The layers go in the order of what the helper holds of them (most first: no uploads for
// those); K is the prefix length with the least pass time. K = 0 is the dense split alone, so t is never above it. Out: t (us), K, order (MoE layers, held first).
struct dsxn_layers_out { double t = 0.0; int K = 0; std::vector<int> order; };
static inline dsxn_layers_out dsxn_split_layers_us(const dsxn_in & in, const std::vector<double> & s) {
    dsxn_layers_out o;
    const std::vector<double> f = dsxn_att_pos(in, s);
    std::vector<double> alone(in.L, 0.0), gain(in.L, 0.0);
    for (int il = 0; il < in.L; ++il) { alone[il] = dsxn_layer_us(in, il, s, f); o.t += alone[il]; }
    if (in.rel.size() != 2 || in.x != 1) { return o; }
    const std::vector<double> fx = { 1.0, 0.0 };
    for (int il = 0; il < in.L; ++il) {
        if (in.E[il] <= 0.0) { continue; }
        o.order.push_back(il);
        gain[il] = dsxn_layer_x_us(in, il, s, f, fx) - alone[il];
    }
    std::stable_sort(o.order.begin(), o.order.end(), [&](int a, int b) { return in.held[0][a] != in.held[0][b] ? in.held[0][a] > in.held[0][b] : gain[a] < gain[b]; });
    double t = o.t, best = o.t;
    for (int k = 0; k < (int) o.order.size(); ++k) {
        t += gain[o.order[k]];
        if (t < best) { best = t; o.K = k + 1; }
    }
    o.t = best;
    return o;
}

// Which split mode a call runs (the combinations of the dense split with experts on the helpers): mode 0 the dense split alone, then each
// "dense split + experts" variant. m[k], v[k]: each mode's model mean and variance for the pass (us, m < 0: that model has no sample); r[k]: the plan's ratio
// of mode k's modelled pass to mode 0's (r[0] = 1, <= 0: not modelled); ok[k]: mode k may be picked. A mode never measured is priced from a measured one
// times the ratio of the two (the plan is trusted for ratios, never for sizes); with nothing measured the ratios alone pick. Out: the mode and every mode's mean.
struct dsf_xmode { int mode = 0; std::vector<double> mu, v; };
static inline dsf_xmode dsf_split_mode(const std::vector<double> & m, const std::vector<double> & v, const std::vector<double> & r, const std::vector<bool> & ok) {
    dsf_xmode o;
    const size_t n = m.size();
    o.mu.assign(n, -1.0); o.v.assign(n, 0.0);
    int ref = -1;   // the measured mode the others are priced from: mode 0 when measured, else the first measured one with a ratio
    for (size_t k = 0; k < n && ref < 0; ++k) { if (m[k] >= 0.0 && (k == 0 || r[k] > 0.0)) { ref = (int) k; } }
    for (size_t k = 0; k < n; ++k) {
        if (m[k] >= 0.0) { o.mu[k] = m[k]; o.v[k] = v[k]; continue; }
        if (ref >= 0 && r[k] > 0.0 && r[ref] > 0.0) { const double q = r[k] / r[ref]; o.mu[k] = m[ref] * q; o.v[k] = v[ref] * q * q; }
    }
    bool any = false;
    for (size_t k = 0; k < n; ++k) { any = any || m[k] >= 0.0; }
    double best = 1e300;
    for (size_t k = 0; k < n; ++k) {
        if (k > 0 && !ok[k]) { continue; }
        const double score = any ? o.mu[k] : (r[k] > 0.0 ? r[k] : -1.0);   // nothing measured: the ratios
        if (score > 0.0 && score < best) { best = score; o.mode = (int) k; }
    }
    return o;
}

// May the dense split take a prompt call from its one-card path? With --moe staging=0 only a call that streams into the cache's blocks (stream, mix, layer parallel,
// a prediction): the split's expert card reads that stream. A chain or decode chain call has none, and its experts were plain graph inputs, every expert of every
// layer copied when its layer came up (Qwen3.8 IQ3_S 2442 tokens, 2 x 3090: 50 GB at 15.9 GB/s, 3.0 s against the chain's 2.45). Staged: any call.
static inline bool llama_dsplit_may_take_call_fork(bool no_staging, bool stream_call) { return !no_staging || stream_call; }

// A call picked for the prompt chain goes to the split's stream instead, every layer's experts shared over the cards: the chain sends a layer's misses over its home card's link alone, one card
// after the other (GLM 5.3, 2317 tokens: 6.1 s, both cards waiting 4.7 s of it, against 2.7 s with both links busy). Times in us of the same call, a measured one before a calculated one; <= 0: unknown
static inline bool dsx_shared_stream_takes(double split_took, double split_calc, double chain_took, double chain_calc) {
    const double s = split_took > 0.0 ? split_took : split_calc, c = chain_took > 0.0 ? chain_took : chain_calc;
    return s > 0.0 && c > 0.0 && s < c;
}

// Why a context's graph cannot take token ranges, nullptr when it can: one rule for the planner's pick (llama_dsplit_decide_fork) and the graph builder
// (ds_plan), so the planner considers the split only where it is possible. They were the builder's alone: Qwen4 16k with the MTP draft
// (bug-log 60) keeps recurrent state per sequence for the draft's rollback; the planner chose the split, filled the copies and streamed 8.29 GB
// of experts to the expert card for a graph built without ranges, 3.6-3.8 s a pass against 2.6 s on one card. tests/test-split-fork.cpp
// the recurrent state count the rule below weighs (planner and builder alike): 0 when the builder keeps the state where token ranges cannot touch it.
// replay_joined: rollback by replay (one state plus the last ubatch's inputs) and a builder that runs its recurrent parts joined on the layer's card
// (qwen4exp, qwen35moe); state_joined: a builder whose only per-sequence state lives in a part that always runs for all tokens on the layer's card, any
// rollback (deepseek4 / 4.1: the attention with its compressors runs joined, only the FFN half takes ranges). DeepSeek-V4.1 with the DSpark draft:
// the planner chose the split and the builder refused it ("the context keeps recurrent state per sequence"), a pass built one-card
static inline uint32_t llama_dsplit_rs_seq_fork(uint32_t n_rs_seq, bool rs_replay, bool replay_joined, bool state_joined) {
    return (rs_replay && replay_joined) || state_joined ? 0 : n_rs_seq;
}
static inline const char * llama_dsplit_ctx_refusal_fork(uint32_t n_rs_seq, size_t n_loras, bool kv_parts) {
    if (kv_parts)      { return "the attention runs in parts on several cards (--moe attn-split)"; }   // its KV heads are on them (llama_kv_cache)
    if (n_rs_seq != 0) { return "the context keeps recurrent state per sequence"; }
    if (n_loras > 0)   { return "an adapter is loaded"; }   // it is looked up by the weight tensor: the copies on the other cards would run without it
    return nullptr;
}

// The helpers' expert shares a pass-size bucket starts with (n_dev cards, the expert card last): the expert trial's shares in force (trial_f, one per
// helper), the expert card the rest; every expert on the expert card when no trial matches the cards. A bucket with nothing stored reads as this too, so a
// read before the bucket exists gives what it is created with (three readers read 0 there, the helper idled, qni4-i -19%).
static inline std::vector<double> llama_dsplit_f_fresh_fork(size_t n_dev, const std::vector<double> & trial_f) {
    std::vector<double> f(n_dev, 0.0);
    if (n_dev == 0) { return f; }
    f[n_dev - 1] = 1.0;
    if (n_dev >= 2 && trial_f.size() == n_dev - 1) {
        double sum = 0.0;
        for (size_t i = 0; i + 1 < n_dev; ++i) { f[i] = trial_f[i]; sum += trial_f[i]; }
        f[n_dev - 1] = 1.0 - sum;
    }
    return f;
}

// One card's part of the planner's hardware key (llama-dsplit-fork.cpp dsplit_hw_key): backend, vendor + device id (the name where there is no sysfs), slot,
// link "generation x width" (4x16 = PCIe 4.0 x16; with_gen false for the run-time check: an idle link drops its generation). The backend is part of it: CUDA
// and Vulkan drive one card at their own speeds, and under one key a Vulkan run read the split time CUDA measured (MiMo 11k: 7.7 s planned,
// 15.5 s run, one Vulkan card 11.0 s).
inline std::string dsplit_card_key(const std::string & backend, const std::string & id, const std::string & slot, int gen, const std::string & wid, bool with_gen) {
    return backend + ":" + id + "@" + slot + "/" + (!with_gen ? std::string() : gen ? std::to_string(gen) : std::string("?")) + "x" + (wid.empty() ? std::string("?") : wid) + ";";
}

// The experts-on-the-helpers trial's two decisions (dsplit_expert_trial_impl, llama-dsplit-fork.cpp), pure so tests/test-crossover-fork.cpp runs them (X5).
// The start of helper i's expert share: half its idle time xw over extra, what all the experts would add to its chain (the other half stays, the chain must
// not become the long pole), at most its even share ev (0: none known; capped: it was). The try is made where one helper's start is 2% or more.
// A helper's idle time in a measured split pass: the pass less its kernels and its waits for its own uploads. Was its wait in front of splits that read
// another GPU's tensor only; where the hand-offs go through host memory (no peer copies) no split carries that mark, every wait was counted as stall and
// the idle time read 0 ms, so the trial never started (GLM 30k on 2 cards: pass 83680 ms, kernels 53895, stall 29785, "waited at most 0 ms";
// split-experts=1 was 17-40% faster than the dense split alone on GLM-5.3 12k, 30-37% on MiMo 12k).
// -1 when the pass carries no timing (no span, or no kernels on a card that ran tokens): not measured is not "no idle time" (bughotspots.md item 4).
static inline double dsplit_idle_ms(double span, double kernels, double up_wait) {
    if (span <= 0.0 || kernels <= 0.0) { return -1.0; }
    return std::max(0.0, span - kernels - up_wait);
}
// The least expert share a helper can be given: one expert of a layer (a share under 1 / n_expert moves nothing). 0 when the expert count is not known.
static inline double dsplit_least_share(uint32_t n_expert) { return n_expert > 0 ? 1.0 / (double) n_expert : 0.0; }
// The helpers' expert shares at which each helper's chain ends with the expert card's. Per unit share, helper i takes extra_i ms more work (the expert card's
// expert time at its speed or the uploads over its link, plus hand-offs) and the expert card sheds `saved` ms (its expert kernels plus its waits for their
// uploads). Every helper given a share ends with the expert card: idle_i - f_i extra_i = saved x sum_j f_j. Solved for the sum, then each f_i; a helper whose
// idle cannot pay its part gets 0 and the rest is solved again. idle_i < 0 (not measured) or extra_i <= 0: no share. Replaces "half the idle over extra"
// (the 0.5 was not derived; one helper on an equal card, saved = extra, gives idle / (2 extra), the old start).
static inline std::vector<double> dsplit_xshares_balance(const std::vector<double> & idle, const std::vector<double> & extra, double saved) {
    const size_t n = idle.size();
    const double sv = std::max(0.0, saved);
    std::vector<double> f(n, 0.0);
    std::vector<char> on(n, 0);
    for (size_t i = 0; i < n; ++i) { on[i] = i < extra.size() && idle[i] > 0.0 && extra[i] > 0.0; }
    for (bool drop = true; drop; ) {
        drop = false;
        double a = 0.0, b = 0.0;
        for (size_t i = 0; i < n; ++i) { if (on[i]) { a += idle[i] / extra[i]; b += 1.0 / extra[i]; } }
        const double S = a / (1.0 + sv * b);
        for (size_t i = 0; i < n; ++i) {
            f[i] = on[i] ? (idle[i] - sv * S) / extra[i] : 0.0;
            if (f[i] < 0.0) { on[i] = 0; f[i] = 0.0; drop = true; }
        }
    }
    return f;
}
// The start share of a helper: the balanced share, at most its even share (ev: the cards' expert chains end together) and at most all of them.
static inline double dsplit_xtrial_start(double f_bal, double ev, bool * capped) {
    *capped = ev > 0.0 && f_bal > ev;
    return std::min(1.0, *capped ? ev : std::max(0.0, f_bal));
}
// An experts pass judged against the dense-split-alone reference measured before it, without a reference pass of its own: only when the reference's
// context correction (corr, us per token: the attention cost per token and cell times the cells between the two passes) cannot flip the verdict, so
// both the corrected and the uncorrected reference give the same answer. A prompt of one pass per call (GLM-5.3 12k: 12412 tokens in one pass, every call
// from 0 cells) has corr 0, and the reference pass of a pair cost a whole call (12.8 s against 10.1 s with the experts on the helper).
// noise: the measured relative pass-to-pass difference of the dense split alone (dsplit_noise_add); < 0 not measured yet: never decides without its reference pass.
static inline bool dsplit_xtrial_ref_decides(double exp_v, double ref_v, double corr, double noise) {
    return noise >= 0.0 && exp_v > 0.0 && ref_v > 0.0 && std::fabs(exp_v - ref_v) > std::fabs(corr) + noise * ref_v;
}
// The pass-to-pass noise of the dense split alone, from consecutive passes of it: the mean relative difference of a pass against the one before, taken to the
// same context (the attention cost per token and cell, as the reference). Replaces the trial's fixed "faster by 1%": over 5883 such pairs in the logs
// the difference was 0.6% at the median, 1.6% at p75 and 11% at p90 (cold passes, context growth), so no one margin fits every machine and model.
struct dsplit_noise { double sum = 0.0; int n = 0; double prev_v = 0.0, prev_cm = -1.0; };
static inline void dsplit_noise_add(dsplit_noise & z, double v, double cm, double att) {
    if (v <= 0.0) { return; }
    if (z.prev_v > 0.0) {
        const double prev = z.prev_v + (z.prev_cm >= 0.0 && cm >= 0.0 ? att * (cm - z.prev_cm) : 0.0);
        if (prev > 0.0) { z.sum += std::fabs(v - prev) / std::max(v, prev); z.n++; }
    }
    z.prev_v = v; z.prev_cm = cm;
}
static inline double dsplit_noise_of(const dsplit_noise & z) { return z.n > 0 ? z.sum / (double) z.n : -1.0; }
// The size class of a pass of n tokens: classes x1.41 apart above 256 tokens (the size part of dsplit_bucket_of, which adds the context band).
static inline int dsplit_size_class(int64_t n) {
    int b = 0;
    double edge = 256.0;
    while ((double) n > edge * 1.2 && b < 40) { edge *= 1.41421356; ++b; }
    return b;
}
// The attention cost per token and cell of the dense split alone (us), from its own consecutive passes of one size class in one request: the least-squares
// slope of their differences, sum(dc dv) / sum(dc^2), which drops each request's own level (a request starts on other cache contents; a pass at fewer
// cells than the one before starts a new request). The trial took this slope from the moe-cache's prompt fit, which is fitted once per request and stays 0
// on the split path: all 870 pair verdicts in the logs..15 ran with 0, so an experts pass was judged against a reference a whole pass
// earlier in the context (Qwen3.6 60k, passes of 5728: 0.0025 us per cell, 14 of 221 us a token) and the same 0 went into the noise.
struct dsplit_att { double sxy = 0.0, sxx = 0.0; int n = 0; double prev_v = 0.0, prev_cm = -1.0; int prev_k = -1; };
static inline void dsplit_att_add(dsplit_att & a, double v, double cm, int64_t T) {
    if (v <= 0.0 || cm < 0.0 || T <= 0) { return; }
    const int k = dsplit_size_class(T);
    if (a.prev_cm >= 0.0 && cm > a.prev_cm && k == a.prev_k) {
        const double dc = cm - a.prev_cm;
        a.sxy += dc * (v - a.prev_v); a.sxx += dc * dc; a.n++;
    }
    a.prev_v = v; a.prev_cm = cm; a.prev_k = k;
}
// us per token and cell; < 0: not measured (no two passes of one size class in one request yet). A falling trend reads as 0: more cells never take work off.
static inline double dsplit_att_of(const dsplit_att & a) { return a.n > 0 && a.sxx > 0.0 ? std::max(0.0, a.sxy / a.sxx) : -1.0; }
// A layer-major step (the call runs one group of layers, or one half of a layer, over all its tokens: llama_lm_window_fork, llama_lm_phase_fork) is no pass
// of the split planner: its time and card times are the group's, not the model's. Booked as whole passes, the 96 steps of one Qwen-Next IQ4_XS 17.6k call
// (48 layers x 2 halves of 8.8k tokens, 0.4-0.6 s each; planner_guardpass, layer-major rotation) taught the split model 0.39 s for an 8.8k-token
// pass that takes 15.9 s (NIS 6330, then a negative time per token), a model the state file keeps. The window is read over n layers: [0, n), phase 0, is the model.
static inline bool dsf_lm_step(int lo, int hi, int n, int phase) { return phase != 0 || lo > 0 || hi < n; }
// A pair's verdict at its reference pass (noise: dsplit_noise_of; not measured counts as no margin, the pair's reference pass is measured itself): exp_v the experts pass (us per token), ref_v the dense split alone right after it (taken to the experts pass's
// context), fi the helpers' shares the experts pass ran with, exp_idle each helper's wait in it as a share of the pass, even_shares() the most a helper is
// given (asked only when faster). Faster by more than the measured noise (earlier: 1%): each helper that still idled in the experts pass gets the balanced step from that idle
// (dsplit_xshares_balance with the start's extra and saved; it grows only by one expert of a layer or more, `least`) (phase 1), else settled (phase 3, a new
// pair in 8 passes); not faster: half, a bisection between 0 and the share tried (phase 1); under one expert of a layer together: abandoned (phase 2, a new try
// in 8 passes). exp_idle in ms. wait -1: unchanged; tot: the shares before abandoning. (earlier: x1.5 while idle over 10%, abandoned under 2%.)
struct dsplit_xverdict { std::vector<double> f; int phase = 1, wait = -1; bool better = false, more = false, abandoned = false; double tot = 0.0; };
template <class EvenShares>
static inline dsplit_xverdict dsplit_xtrial_verdict(double exp_v, double ref_v, std::vector<double> fi, const std::vector<double> & exp_idle,
                                                    const std::vector<double> & extra, double saved, double least, double noise, EvenShares even_shares) {
    dsplit_xverdict o;
    o.better = exp_v > 0.0 && exp_v < ref_v * (1.0 - std::max(0.0, noise));
    if (o.better) {
        // more while the helper idled in the EXPERTS pass (this pass is the dense split alone, where a helper always waits: read here, every faster pair
        // grew the share to 100% and the trial never settled), up to its even share
        const std::vector<double> ev = even_shares();
        std::vector<double> idle(fi.size(), -1.0);   // only helpers holding a share under their cap grow
        for (size_t i = 0; i < fi.size(); ++i) {
            const double cap = i < ev.size() && ev[i] > 0.0 ? ev[i] : 1.0;
            if (fi[i] > 0.0 && fi[i] < cap && i < exp_idle.size()) { idle[i] = exp_idle[i]; }
        }
        const std::vector<double> d = dsplit_xshares_balance(idle, extra, saved);
        for (size_t i = 0; i < fi.size(); ++i) {
            const double cap = i < ev.size() && ev[i] > 0.0 ? ev[i] : 1.0;
            if (d[i] >= least && d[i] > 0.0) { fi[i] = std::min(cap, fi[i] + d[i]); o.more = true; }
        }
        o.phase = o.more ? 1 : 3;
        if (!o.more) { o.wait = 8; }
    } else {
        for (double & v : fi) { v *= 0.5; }
        o.phase = 1;
    }
    for (double v : fi) { o.tot += v; }
    if (o.tot < least) {
        std::fill(fi.begin(), fi.end(), 0.0);
        o.phase = 2; o.wait = 8; o.abandoned = true;
    }
    o.f = std::move(fi);
    return o;
}
