// multidevice (ggml/src/ggml-multidevice-fork.h): a layer's pair of matrices cut into unequal parts over 2 to 4 cards, every card computing its part and the
// partial sums merged as they arrive, against the same pair computed whole. The cards are CPU backends here, each with its own memory: the code under test uses
// only the calls every backend has, so the same test passes on any mix of cards.
#include "../ggml/src/ggml-multidevice-fork.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int g_failed = 0;
static void check(const char * what, bool ok, const std::string & why = "") {
    printf("  %-110s %s%s%s\n", what, ok ? "OK" : "FAILED", why.empty() ? "" : "  ", why.c_str());
    g_failed += !ok;
}
static std::string list(const std::vector<int64_t> & v) { std::string s; for (int64_t x : v) { s += (s.empty() ? "" : " ") + std::to_string(x); } return s; }

static uint32_t g_seed = 12345;
static float rnd() { g_seed = g_seed * 1664525u + 1013904223u; return ((g_seed >> 8) & 0xffff) / 32768.0f - 1.0f; }

// the weights of the pair as a model file has them: W1 [n_in, n_hid], W2 [n_hid, n_out], quantized
struct pair_data { ggml_type type; int64_t n_in, n_hid, n_out, T; std::vector<uint8_t> w1, w2; std::vector<float> x; };
static pair_data make_pair(ggml_type type, int64_t n_in, int64_t n_hid, int64_t n_out, int64_t T) {
    pair_data d { type, n_in, n_hid, n_out, T, {}, {}, {} };
    std::vector<float> f1((size_t) (n_in * n_hid)), f2((size_t) (n_hid * n_out));
    for (float & v : f1) { v = rnd() * 0.2f; }
    for (float & v : f2) { v = rnd() * 0.2f; }
    d.w1.resize(ggml_row_size(type, n_in) * (size_t) n_hid);
    d.w2.resize(ggml_row_size(type, n_hid) * (size_t) n_out);
    ggml_quantize_chunk(type, f1.data(), d.w1.data(), 0, n_hid, n_in, nullptr);
    ggml_quantize_chunk(type, f2.data(), d.w2.data(), 0, n_out, n_hid, nullptr);
    d.x.resize((size_t) (n_in * T));
    for (float & v : d.x) { v = rnd(); }
    return d;
}

// one card: its backend, its part of both matrices (ne of the n_hid hidden values, 0: the whole pair) and the graph of its partial sum
struct card {
    ggml_backend_t        be  = nullptr;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_gallocr_t        ga  = nullptr;
    ggml_tensor *         w1 = nullptr, * w2 = nullptr, * x = nullptr, * out = nullptr;
    ggml_cgraph *         gf = nullptr;
    ggml_multi_merge      merge;
};
static void card_free(card & c) {
    ggml_multi_merge_free(c.merge);
    if (c.ga)  { ggml_gallocr_free(c.ga); }
    if (c.buf) { ggml_backend_buffer_free(c.buf); }
    if (c.ctx) { ggml_free(c.ctx); }
    if (c.be)  { ggml_backend_free(c.be); }
    c = card();
}
static bool card_init(card & c, const pair_data & d, int64_t ne) {
    c.be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (c.be == nullptr) { return false; }
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    c.ctx = ggml_init(ip);
    c.w1  = ggml_new_tensor_2d(c.ctx, d.type, d.n_in, ne);
    c.w2  = ggml_new_tensor_2d(c.ctx, d.type, ne, d.n_out);
    c.x   = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, d.n_in, d.T);
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, c.be);
    if (c.buf == nullptr) { return false; }
    ggml_backend_tensor_set(c.x, d.x.data(), 0, ggml_nbytes(c.x));
    c.out = ggml_mul_mat(c.ctx, c.w2, ggml_gelu(c.ctx, ggml_mul_mat(c.ctx, c.w1, c.x)));
    c.gf  = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, c.out);
    c.ga  = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c.be));
    return ggml_gallocr_alloc_graph(c.ga, c.gf);
}

// The pair over the cards with these shares, the cards finishing in the order `finish` (indices into the cards that have a part). A card sends its partial when
// it finishes; a partial that reaches a card still computing waits in its slot and is added once that card has finished and sent its own, as its queue would run
// it. Returns the largest difference of any card's sum to the whole result, relative to the result's largest value; < 0: something failed.
static double run_cut(const pair_data & d, const std::vector<double> & share, const std::vector<int> & finish, const std::vector<float> & whole, std::string & note) {
    const std::vector<int64_t> ne = ggml_multi_cut(d.n_hid, ggml_blck_size(d.type), share);
    note = "parts " + list(ne);
    if (ne.empty()) { return -1.0; }
    std::vector<card> cards;
    for (int64_t n : ne) { if (n > 0) { cards.emplace_back(); if (!card_init(cards.back(), d, n)) { return -1.0; } } }
    const int N = (int) cards.size();
    {   // the whole matrices' data to the parts: W1 by outputs (whole rows), W2 by inputs (whole blocks of every row)
        ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * meta = ggml_init(ip);
        ggml_tensor * w1 = ggml_new_tensor_2d(meta, d.type, d.n_in, d.n_hid), * w2 = ggml_new_tensor_2d(meta, d.type, d.n_hid, d.n_out);
        std::vector<ggml_tensor *> p1, p2;
        for (card & c : cards) { p1.push_back(c.w1); p2.push_back(c.w2); }
        const bool ok = ggml_multi_distribute(w1, d.w1.data(), 1, p1.data(), p1.size()) && ggml_multi_distribute(w2, d.w2.data(), 0, p2.data(), p2.size());
        ggml_free(meta);
        if (!ok) { return -1.0; }
    }
    for (card & c : cards) { if (!ggml_multi_merge_init(c.merge, c.be, c.out, N - 1)) { return -1.0; } }
    // slot of sender s on receiver r: the senders in card order without r itself
    const auto slot = [](int s, int r) { return s < r ? s : s - 1; };
    std::vector<bool> done(N, false);
    std::vector<std::vector<int>> waiting(N);   // partials that arrived at a card before it finished
    std::vector<int> bells(N, 0);
    bool ok = true;
    const auto arrive = [&](int r, int s) {
        const int left = ggml_multi_arrive(cards[r].merge, slot(s, r));
        ok &= left >= 0;
        if (left == 0) { bells[r]++; }
    };
    for (int f : finish) {
        card & c = cards[f];
        ok &= ggml_backend_graph_compute(c.be, c.gf) == GGML_STATUS_SUCCESS;
        ggml_multi_merge_begin(c.merge, c.out);
        for (int r = 0; r < N; ++r) { if (r != f) { ggml_multi_send(c.be, c.out, cards[r].merge, slot(f, r)); } }   // before anything is added to it
        done[f] = true;
        for (int s : waiting[f]) { arrive(f, s); }
        for (int r = 0; r < N; ++r) {
            if (r == f) { continue; }
            if (done[r]) { arrive(r, f); } else { waiting[r].push_back(f); }
        }
        // a card's sum is whole exactly when the last card has finished
        for (int r = 0; r < N; ++r) { ok &= bells[r] == (N == 1 || std::all_of(done.begin(), done.end(), [](bool b) { return b; }) ? (N > 1) : 0); }
    }
    double worst = 0.0, top = 0.0;
    for (float v : whole) { top = std::max(top, (double) std::fabs(v)); }
    for (card & c : cards) {
        ggml_backend_synchronize(c.be);
        std::vector<float> got(whole.size());
        ggml_backend_tensor_get(c.out, got.data(), 0, ggml_nbytes(c.out));
        for (size_t i = 0; i < got.size(); ++i) { worst = std::max(worst, (double) std::fabs(got[i] - whole[i])); }
    }
    for (card & c : cards) { card_free(c); }
    return ok && top > 0.0 ? worst / top : -1.0;
}

int main() {
    ggml_backend_load_all();   // the CPU backend may be a module (GGML_BACKEND_DL): reached through the registry
    printf("multidevice: cut points\n");
    check("60/40 of 1024 in blocks of 32: 608 + 416", ggml_multi_cut(1024, 32, { 0.6, 0.4 }) == std::vector<int64_t>({ 608, 416 }), list(ggml_multi_cut(1024, 32, { 0.6, 0.4 })));
    check("a quarter for the second card: 768 + 256", ggml_multi_cut(1024, 32, { 3, 1 }) == std::vector<int64_t>({ 768, 256 }));
    check("three equal cards: 352 + 320 + 352, nobody more than half a block off", ggml_multi_cut(1024, 32, { 1, 1, 1 }) == std::vector<int64_t>({ 352, 320, 352 }));
    check("a card without a share has no part, the last card with one ends the matrix", ggml_multi_cut(1024, 32, { 0.5, 0.0, 0.5, 0.0 }) == std::vector<int64_t>({ 512, 0, 512, 0 }));
    check("a share smaller than half a step: an empty part", ggml_multi_cut(1024, 256, { 0.95, 0.05 }) == std::vector<int64_t>({ 1024, 0 }));
    check("32 heads in groups of 8 (4 KV heads), 60/40: 16 + 16; 70/30: 24 + 8", ggml_multi_cut(32, 8, { 0.6, 0.4 }) == std::vector<int64_t>({ 16, 16 }) &&
          ggml_multi_cut(32, 8, { 0.7, 0.3 }) == std::vector<int64_t>({ 24, 8 }));
    check("a matrix that is not whole steps, or no share at all: no cut", ggml_multi_cut(1000, 32, { 1, 1 }).empty() && ggml_multi_cut(1024, 32, { 0, 0 }).empty());
    {
        bool ok = true;
        for (int it = 0; it < 2000; ++it) {   // any shares of 2 to 6 cards: whole steps, the parts add up, each within half a step of its share
            const int n_card = 2 + it % 5;
            std::vector<double> s(n_card);
            double sum = 0.0;
            for (double & v : s) { v = it % 7 == 0 && &v != &s[0] ? 0.0 : 0.05 + (rnd() + 1.0); sum += v; }
            const int64_t step = (it % 3 == 0) ? 256 : 32, n = step * (4 + it % 40);
            const auto ne = ggml_multi_cut(n, step, s);
            int64_t tot = 0;
            double run = 0.0;
            for (int j = 0; j < n_card; ++j) {
                run += s[j];
                tot += ne[j];
                ok &= ne[j] % step == 0 && (s[j] > 0.0 || ne[j] == 0) && std::fabs((double) tot - run / sum * (double) n) <= 0.5 * (double) step + 1e-6;
            }
            ok &= tot == n;
        }
        check("random shares of 2 to 6 cards: whole steps, the parts make up the matrix, every border within half a step of the shares", ok);
    }

    printf("multidevice: a cut pair of matrices against the whole pair\n");
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K }) {
        const pair_data d = make_pair(type, 256, 2048, 256, 5);
        std::vector<float> whole((size_t) (d.n_out * d.T));
        {
            card c;
            std::string note;
            const bool ok = card_init(c, d, d.n_hid) && (ggml_backend_tensor_set(c.w1, d.w1.data(), 0, d.w1.size()), ggml_backend_tensor_set(c.w2, d.w2.data(), 0, d.w2.size()), true) &&
                            ggml_backend_graph_compute(c.be, c.gf) == GGML_STATUS_SUCCESS;
            if (ok) { ggml_backend_tensor_get(c.out, whole.data(), 0, ggml_nbytes(c.out)); }
            check((std::string(ggml_type_name(type)) + ": the whole pair on one card").c_str(), ok);
            card_free(c);
        }
        struct { std::vector<double> share; std::vector<int> finish; const char * what; } cases[] = {
            { { 1, 1 },             { 0, 1 },       "2 cards, equal parts" },
            { { 0.6, 0.4 },         { 1, 0 },       "2 cards, 60/40, the smaller part finishes first" },
            { { 0.75, 0.25 },       { 0, 1 },       "2 cards, a quarter for the second" },
            { { 0.5, 0.3, 0.2 },    { 2, 0, 1 },    "3 cards, 50/30/20, finishing 3rd, 1st, 2nd" },
            { { 0.4, 0.3, 0.2, 0.1 }, { 3, 1, 0, 2 }, "4 cards, 40/30/20/10, finishing 4th, 2nd, 1st, 3rd" },
            { { 0.5, 0.0, 0.5 },    { 1, 0 },       "3 cards, the middle one without a part" },
            { { 1.0, 0.0 },         { 0 },          "2 cards, everything on the first: nothing to merge" },
        };
        for (const auto & k : cases) {
            std::string note;
            const double err = run_cut(d, k.share, k.finish, whole, note);
            check((std::string(ggml_type_name(type)) + ": " + k.what + ": every card ends with the whole pair's result").c_str(), err >= 0.0 && err < 1e-4,
                  note + ", largest difference " + std::to_string(err));
        }
    }
    printf(g_failed ? "%d FAILED\n" : "all passed\n", g_failed);
    return g_failed != 0;
}
