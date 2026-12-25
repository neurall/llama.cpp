// fork: every kernel a model's layer runs, ours against stock's, on the same card; fails when one of ours is slower (user 2026-12-25).
//   test-kernels-vs-stock-fork STOCK_DIR OURS_DIR [ROUNDS]     stock's and our library folders (libggml*.so), run in turns, each round a new process
//   test-kernels-vs-stock-fork --time DIR [PART_OF_A_NAME]     one side: "case<TAB>us" lines
// Without noise: a piece is timed in a short and a long graph and only the difference counts (what a graph costs whatever is in it has a row of its own). Every round runs
// stock, ours, stock again, and compares inside the round, so a warmer card or a lower clock hits all three. Stock against itself is the noise: ours is slower when the
// middle of its rounds lies further behind stock than stock ever was from itself.
// Only the public ggml functions are used, so the one program runs on both libraries (LD_LIBRARY_PATH). Without a stock folder or a CUDA card it is skipped.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using T = ggml_tensor;
struct G { ggml_context * in, * g; };   // inputs and weights | the graph
static ggml_cgraph * g_graph = nullptr;     // the graph being built, for a piece with a second result (a state store)

static T * f32(const G & c, int64_t a, int64_t b = 1, int64_t d = 1) { return ggml_new_tensor_3d(c.in, GGML_TYPE_F32, a, b, d); }
static T * w(const G & c, ggml_type t, int64_t a, int64_t b, int64_t d = 1) { return ggml_new_tensor_3d(c.in, t, a, b, d); }

struct kase {
    std::string name;
    const char * file;    // the kernel's source under ggml/src/ggml-cuda, stock's own
    const char * fused;   // our fused kernels made from it: rebuilt with it
    int reps;             // copies of the piece in the graph
    std::function<std::pair<T *, std::function<T *(T *)>>(const G &)> make;   // the first input, and one copy of the piece from the copy before it: a layer's kernels wait for each other
};

static const char * const GRAPH_COST = "a graph's own cost, whatever is in it";

static std::vector<kase> cases() {
    std::vector<kase> v;
    const int64_t E = 5376, F = 21504;   // a 31B model's width and feed-forward
    const char * NF = "norm-q8-fork.cu, fusion.cu, hcmix-fork.cu", * VF = "mmvq-impl-fork.cuh, mmvq-mix-fork.cu";
    for (int n : { 1, 512 }) {
        const std::string s = n == 1 ? ", 1 token" : ", 512 tokens";
        const int r = n == 1 ? 48 : 4;
        using P = std::pair<T *, std::function<T *(T *)>>;
        v.push_back({ "norm" + s, "norm.cu", NF, r, [=](const G & c) { return P{ f32(c, E, n), [=](T * x) { return ggml_rms_norm(c.g, x, 1e-6f); } }; } });
        v.push_back({ "norm x weight" + s, "norm.cu", NF, r, [=](const G & c) { T * m = f32(c, E); return P{ f32(c, E, n), [=](T * x) { return ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m); } }; } });
        v.push_back({ "norm x weight + residual" + s, "norm.cu", NF, r, [=](const G & c) { T * m = f32(c, E), * a = f32(c, E, n); return P{ f32(c, E, n), [=](T * x) { return ggml_add(c.g, ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m), a); } }; } });
        v.push_back({ "norm into 2 matrices (8-bit), added" + s, "norm.cu", "norm-q8-fork.cu, q8-store-fork.cuh, quantize.cu", r / 4, [=](const G & c) {
            T * m = f32(c, E), * a = w(c, GGML_TYPE_Q4_K, E, E), * b = w(c, GGML_TYPE_Q4_K, E, E);
            return P{ f32(c, E, n), [=](T * x) { T * y = ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m); return ggml_add(c.g, ggml_mul_mat(c.g, a, y), ggml_mul_mat(c.g, b, y)); } }; } });
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M, GGML_TYPE_F16 }) {
            const bool q = ggml_is_quantized(t);
            v.push_back({ std::string("matrix ") + ggml_type_name(t) + ", there and back" + s, !q ? "mmf.cu / mmvf.cu" : n == 1 ? "mmvq.cu, quantize.cu" : "mmq.cuh, quantize.cu", !q ? "-" : n == 1 ? VF : "mmq-few.cu, mmq-load-tiles.cuh", n == 1 ? 8 : 2,
                          [=](const G & c) { T * a = w(c, t, E, 8192), * b = w(c, t, 8192, E); return P{ f32(c, E, n), [=](T * x) { return ggml_mul_mat(c.g, b, ggml_mul_mat(c.g, a, x)); } }; } });
        }
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q3_K }) {   // few long rows, then many short ones
            v.push_back({ std::string("matrix ") + ggml_type_name(t) + ", 12288 to 2048 and back" + s, n == 1 ? "mmvq.cu, quantize.cu" : "mmq.cuh, quantize.cu", n == 1 ? VF : "mmq-few.cu, mmq-load-tiles.cuh", n == 1 ? 8 : 2,
                          [=](const G & c) { T * a = w(c, t, 12288, 2048), * b = w(c, t, 2048, 12288); return P{ f32(c, 12288, n), [=](T * x) { return ggml_mul_mat(c.g, b, ggml_mul_mat(c.g, a, x)); } }; } });
        }
        for (int glu = 0; glu < 2; ++glu) {   // both ways models write it: one GLU operation (Gemma), activation and multiply apart
            v.push_back({ std::string("feed-forward, ") + (glu ? "one GLU" : "activation, multiply") + s, "mmvq.cu / mmq.cuh, unary.cu", "ew-epi-fork.cuh, glu-q8-fork.cu, gated-add-fork.cu, fusion.cu", 2, [=](const G & c) {
                T * a = w(c, GGML_TYPE_Q4_K, E, F), * b = w(c, GGML_TYPE_Q4_K, E, F), * d = w(c, GGML_TYPE_Q4_K, F, E);
                return P{ f32(c, E, n), [=](T * x) { T * g = ggml_mul_mat(c.g, a, x), * u = ggml_mul_mat(c.g, b, x); return ggml_mul_mat(c.g, d, glu ? ggml_geglu_split(c.g, u, g) : ggml_mul(c.g, ggml_gelu(c.g, g), u)); } }; } });
        }
        v.push_back({ "query norm + rope" + s, "rope.cu, norm.cu", "fusion.cu (rms_norm_mul_rope)", r, [=](const G & c) {
            T * m = f32(c, 256), * p = ggml_new_tensor_1d(c.in, GGML_TYPE_I32, n);
            return P{ f32(c, 256, 32, n), [=](T * x) { return ggml_rope_ext(c.g, ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m), p, nullptr, 256, 0, 131072, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f); } }; } });
        struct at { int d, h, k, cells; ggml_type t; };
        for (at a : { at{ 256, 32, 16, 4096, GGML_TYPE_F16 }, at{ 512, 32, 4, 16384, GGML_TYPE_F16 }, at{ 128, 32, 8, 16384, GGML_TYPE_F16 }, at{ 64, 16, 16, 4096, GGML_TYPE_F16 },
                      at{ 128, 32, 8, 16384, GGML_TYPE_Q8_0 }, at{ 128, 32, 8, 16384, GGML_TYPE_Q4_0 } }) {
            v.push_back({ "attention head " + std::to_string(a.d) + ", " + std::to_string(a.h) + "/" + std::to_string(a.k) + " heads, " + std::to_string(a.cells) + " cells " + ggml_type_name(a.t) + s, "fattn-mma-f16.cuh, fattn-common.cuh, fattn.cu", "-", n == 1 ? 16 : 2, [=](const G & c) {
                T * K = w(c, a.t, (int64_t) a.d * a.k, a.cells), * V = w(c, a.t, (int64_t) a.d * a.k, a.cells), * m = w(c, GGML_TYPE_F16, a.cells, n);
                return P{ f32(c, (int64_t) a.d * a.h, n), [=](T * x) {
                    auto kv = [&](T * z) { return ggml_permute(c.g, ggml_view_3d(c.g, z, a.d, a.k, a.cells, ggml_row_size(z->type, a.d), z->nb[1], 0), 0, 2, 1, 3); };   // as the KV cache hands it out
                    T * q = ggml_permute(c.g, ggml_reshape_3d(c.g, x, a.d, a.h, n), 0, 2, 1, 3);
                    return ggml_reshape_2d(c.g, ggml_flash_attn_ext(c.g, q, kv(K), kv(V), m, 1.0f / sqrtf((float) a.d), 0.0f, 0.0f), (int64_t) a.d * a.h, n);
                } }; } });
        }
        v.push_back({ "KV write f16" + s, "set-rows.cu", "rope.cu (rope_set_rows)", r, [=](const G & c) {
            T * x = f32(c, 4096, n), * i = ggml_new_tensor_1d(c.in, GGML_TYPE_I64, n); ggml_set_name(i, "seq"); return P{ w(c, GGML_TYPE_F16, 4096, 8192), [=](T * K) { return ggml_set_rows(c.g, K, x, i); } }; } });
        v.push_back({ "experts q4_K, 8 of 64, there and back" + s, "mmvq.cu / mmid.cu", "mmvq-mix-fork.cu, mix-fork.cu", 2, [=](const G & c) {
            T * a = w(c, GGML_TYPE_Q4_K, 2048, 1024, 64), * b = w(c, GGML_TYPE_Q4_K, 1024, 2048, 64), * i = ggml_new_tensor_2d(c.in, GGML_TYPE_I32, 8, n); ggml_set_name(i, "ids");
            return P{ f32(c, 2048, 8, n), [=](T * x) { return ggml_mul_mat_id(c.g, b, ggml_mul_mat_id(c.g, a, x, i), i); } }; } });
        v.push_back({ "router: softmax, order" + s, "softmax.cu, argsort.cu", "topk-moe.cu", r, [=](const G & c) {
            return P{ f32(c, 64, n), [=](T * x) { return ggml_cast(c.g, ggml_argsort(c.g, ggml_soft_max(c.g, x), GGML_SORT_ORDER_DESC), GGML_TYPE_F32); } }; } });
        v.push_back({ "recurrent step (gated delta net)" + s, "gated_delta_net.cu", "-", r / 4, [=](const G & c) {
            const int64_t d = 128, h = 32;
            T * q = f32(c, d, h, n), * k = f32(c, d, h, n), * a = f32(c, d, h, n), * g = f32(c, 1, h, n), * b = f32(c, 1, h, n);
            return P{ f32(c, d, d, h), [=](T * x) {   // x: the state, from step to step
                T * o = ggml_gated_delta_net_ext(c.g, q, k, a, g, b, x, nullptr, nullptr, nullptr, nullptr, false);
                return ggml_view_3d(c.g, o, d, d, h, d * 4, d * d * 4, d * h * n * 4); } }; } });
        v.push_back({ "recurrent short convolution, stored, SiLU" + s, "ssm-conv.cu, concat.cu, unary.cu", "conv-step-fork.cu", r / 4, [=](const G & c) {
            const int64_t C = 8192;
            T * past = f32(c, 3, C), * k = f32(c, 4, C), * cell = f32(c, 3 * C);
            return P{ f32(c, C, n), [=](T * x) {
                T * in = ggml_concat(c.g, past, ggml_cont(c.g, ggml_transpose(c.g, x)), 0);
                ggml_build_forward_expand(g_graph, ggml_cpy(c.g, ggml_view_2d(c.g, in, 3, C, in->nb[1], n * in->nb[0]), cell));
                return ggml_reshape_2d(c.g, ggml_silu(c.g, ggml_ssm_conv(c.g, in, k)), C, n); } }; } });
        v.push_back({ "add, multiply" + s, "binbcast.cu", "ew-chain-fork.cu", r, [=](const G & c) { T * y = f32(c, E, n), * m = f32(c, E); return P{ f32(c, E, n), [=](T * x) { return ggml_mul(c.g, ggml_add(c.g, x, y), m); } }; } });
    }
    return v;
}

static int time_side(const char * dir, const char * only) {
    ggml_backend_load_all_from_path(dir);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) { fprintf(stderr, "no CUDA0 from %s\n", dir); return 2; }
    ggml_backend_t be[2] = { ggml_backend_dev_init(dev, nullptr), ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) };
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    bool first = true;
    for (const kase & k : cases()) {
        if (only && k.name.find(only) == std::string::npos) { continue; }
        ggml_init_params p = { ggml_tensor_overhead() * 4096 + ggml_graph_overhead(), nullptr, true };
        G c = { ggml_init(p), ggml_init(p) };
        auto piece = k.make(c);
        const int n_short = std::max(1, k.reps / 2), n_long = n_short + k.reps;
        ggml_cgraph * gf[2] = { ggml_new_graph(c.g), ggml_new_graph(c.g) };
        for (int g = 0; g < 2; ++g) {
            T * x = piece.first; g_graph = gf[g];
            for (int i = 0; i < (g ? n_long : n_short); ++i) { x = piece.second(x); }
            ggml_set_output(x); ggml_build_forward_expand(gf[g], x);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c.in, be[0]);
        if (!buf) { fprintf(stderr, "%s: no memory\n", k.name.c_str()); return 2; }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buf, 0);
        for (T * t = ggml_get_first_tensor(c.in); t; t = ggml_get_next_tensor(c.in, t)) {
            const size_t n = ggml_nelements(t);
            if (t->type == GGML_TYPE_F32) { std::vector<float> d(n); for (float & x : d) { x = nd(rng); } ggml_backend_tensor_set(t, d.data(), 0, n * 4); }
            if (!strcmp(t->name, "seq"))  { std::vector<int64_t> d(n); for (size_t i = 0; i < n; ++i) { d[i] = i; } ggml_backend_tensor_set(t, d.data(), 0, n * 8); }
            if (!strcmp(t->name, "ids"))  { std::vector<int32_t> d(n); for (size_t i = 0; i < n; ++i) { d[i] = (int) ((i / 8 * 7 + i % 8 * 5) % 64); } ggml_backend_tensor_set(t, d.data(), 0, n * 4); }
        }
        ggml_backend_sched_t sc[2];
        for (auto & x : sc) { x = ggml_backend_sched_new(be, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false); }
        auto run = [&](int g) { const int64_t t0 = ggml_time_us(); if (ggml_backend_sched_graph_compute(sc[g], gf[g]) != GGML_STATUS_SUCCESS) { exit(2); } return (double) (ggml_time_us() - t0); };
        for (const int64_t t0 = ggml_time_us(); first && ggml_time_us() - t0 < 500000;) { run(0); run(1); }   // the card's clocks come up
        for (int i = 0; i < 4; ++i) { run(0); run(1); }   // the driver's graph is recorded in the first calls
        std::vector<double> us[2];
        for (const int64_t t0 = ggml_time_us(); us[0].size() < 9 || ggml_time_us() - t0 < 20000;) { for (int g = 0; g < 2; ++g) { us[g].push_back(run(g)); } }   // in turns
        for (auto & v : us) { std::sort(v.begin(), v.end()); }
        const double a = us[0][us[0].size() / 2], b = us[1][us[1].size() / 2], one = (b - a) / k.reps;
        const bool cpu = ggml_backend_sched_get_n_splits(sc[0]) != 1;
        if (first) { printf("%s\t%.3f\n", GRAPH_COST, a - n_short * one); }
        printf("%s\t%.3f%s\n", k.name.c_str(), one, cpu ? "\tCPU" : "");
        first = false;
        for (auto & x : sc) { ggml_backend_sched_free(x); }
        ggml_backend_buffer_free(buf); ggml_free(c.g); ggml_free(c.in);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && !strcmp(argv[1], "--time")) { return time_side(argv[2], argc > 3 ? argv[3] : nullptr); }
    const std::string dir[2] = { argc > 1 ? argv[1] : getenv("STOCK_DIR") ? getenv("STOCK_DIR") : "", argc > 2 ? argv[2] : getenv("OURS_DIR") ? getenv("OURS_DIR") : "" };
    const int rounds = argc > 3 ? atoi(argv[3]) : 5;
    if (dir[0].empty() || dir[1].empty()) { printf("skipped: no folders given (STOCK_DIR OURS_DIR)\n"); return 0; }
    std::map<std::string, std::vector<double>> t[3];   // stock, ours, stock again
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < 3; ++i) {
            const int run = r % 2 ? 2 - i : i, s = run == 1;   // ours between the two of stock
            const std::string cmd = "LD_LIBRARY_PATH='" + dir[s] + "' CUDA_VISIBLE_DEVICES=" + (getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "0") + " '" + argv[0] + "' --time '" + dir[s] + "' 2>/dev/null";
            FILE * f = popen(cmd.c_str(), "r");
            char line[512];
            while (f && fgets(line, sizeof(line), f)) { if (char * tab = strchr(line, '\t')) { *tab = 0; t[run][line].push_back(atof(tab + 1)); if (strstr(tab + 1, "CPU")) { printf("%s: %s ran on the CPU\n", s ? "ours" : "stock", line); } } }
            if (!f || pclose(f) != 0) { printf("%s side failed: %s\n", s ? "our" : "stock's", cmd.c_str()); return 1; }
        }
    }
    int slow = 0, fast = 0;
    std::vector<kase> rows = cases();
    rows.push_back({ GRAPH_COST, "ggml-cuda.cu (graph_compute)", "-", 1, nullptr });
    printf("%-62s %10s %10s %8s %8s\n", "us a call, middle of the rounds", "stock", "ours", "ours", "noise");
    for (const kase & k : rows) {
        const std::vector<double> & a = t[0][k.name], & b = t[1][k.name], & c = t[2][k.name];
        if (a.size() != (size_t) rounds || b.size() != a.size() || c.size() != a.size()) { printf("%-62s not measured on both sides\n", k.name.c_str()); ++slow; continue; }
        std::vector<double> x, d;
        double noise = 0.0;
        for (int r = 0; r < rounds; ++r) { const double m = (a[r] + c[r]) / 2.0; x.push_back(m); d.push_back(b[r] / m - 1.0); noise = std::max(noise, std::fabs(a[r] - c[r]) / m); }
        std::sort(x.begin(), x.end()); std::sort(d.begin(), d.end());
        const double by = d[rounds / 2];
        slow += by > noise; fast += by < -noise;
        printf("%-62s %10.2f %10.2f %+7.1f%% %7.1f%% %s\n", k.name.c_str(), x[rounds / 2], x[rounds / 2] * (1.0 + by), by * 100.0, noise * 100.0, by > noise ? "SLOWER" : by < -noise ? "faster" : "same");
        if (by > noise) { printf("    rebuild from stock: %s | fused kernels made from it: %s\n", k.file, k.fused); }
    }
    printf("%d slower, %d faster, %zu cases: %s\n", slow, fast, rows.size(), slow ? "FAILED" : "ok");
    return slow > 0;
}
