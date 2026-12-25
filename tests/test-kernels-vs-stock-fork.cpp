// fork: every kernel a model's layer runs, ours against stock's, on the same card; fails when one of ours is slower (user 2026-12-25).
//   test-kernels-vs-stock-fork STOCK_DIR OURS_DIR [ROUNDS]     stock's and our library folders (libggml*.so), run in turns, each round a new process
//   test-kernels-vs-stock-fork --time DIR [PART_OF_A_NAME]     one side: "case<TAB>us" lines
// Slower: our fastest round is behind stock's slowest one. No tolerance to choose: 7 rounds against 7 that only differ by noise separate like that once in 3432 cases.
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

static T * f32(const G & c, int64_t a, int64_t b = 1, int64_t d = 1) { return ggml_new_tensor_3d(c.in, GGML_TYPE_F32, a, b, d); }
static T * w(const G & c, ggml_type t, int64_t a, int64_t b, int64_t d = 1) { return ggml_new_tensor_3d(c.in, t, a, b, d); }

struct kase {
    std::string name;
    const char * file;    // the kernel's source under ggml/src/ggml-cuda, stock's own
    const char * fused;   // our fused kernels made from it: rebuilt with it
    int reps;             // copies of the piece in the graph
    std::function<std::function<T *()>(const G &)> make;   // makes the inputs once, then one copy of the piece per call
};

static std::vector<kase> cases() {
    std::vector<kase> v;
    const int64_t E = 5376, F = 21504;   // a 31B model's width and feed-forward
    const char * NF = "norm-q8-fork.cu, fusion.cu, hcmix-fork.cu", * VF = "mmvq-impl-fork.cuh, mmvq-mix-fork.cu";
    for (int n : { 1, 512 }) {
        const std::string s = n == 1 ? ", 1 token" : ", 512 tokens";
        const int r = n == 1 ? 48 : 4;
        v.push_back({ "norm" + s, "norm.cu", NF, r, [=](const G & c) { T * x = f32(c, E, n); return [=] { return ggml_rms_norm(c.g, x, 1e-6f); }; } });
        v.push_back({ "norm x weight" + s, "norm.cu", NF, r, [=](const G & c) { T * x = f32(c, E, n), * m = f32(c, E); return [=] { return ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m); }; } });
        v.push_back({ "norm x weight + residual" + s, "norm.cu", NF, r, [=](const G & c) { T * x = f32(c, E, n), * m = f32(c, E), * a = f32(c, E, n); return [=] { return ggml_add(c.g, ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m), a); }; } });
        v.push_back({ "norm into 2 matrices (8-bit)" + s, "norm.cu", "norm-q8-fork.cu, q8-store-fork.cuh, quantize.cu", r / 4, [=](const G & c) {
            T * x = f32(c, E, n), * m = f32(c, E), * a = w(c, GGML_TYPE_Q4_K, E, 2048), * b = w(c, GGML_TYPE_Q4_K, E, 2048);
            return [=] { T * y = ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m); return ggml_add(c.g, ggml_mul_mat(c.g, a, y), ggml_mul_mat(c.g, b, y)); }; } });
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_0, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M, GGML_TYPE_F16 }) {
            const bool q = ggml_is_quantized(t);
            v.push_back({ std::string("matrix ") + ggml_type_name(t) + s, !q ? "mmf.cu / mmvf.cu" : n == 1 ? "mmvq.cu, quantize.cu" : "mmq.cuh, quantize.cu", !q ? "-" : n == 1 ? VF : "mmq-few.cu, mmq-load-tiles.cuh", n == 1 ? 8 : 2,
                          [=](const G & c) { T * a = w(c, t, E, 8192), * x = f32(c, E, n); return [=] { return ggml_mul_mat(c.g, a, x); }; } });
        }
        for (int glu = 0; glu < 2; ++glu) {   // both ways models write it: one GLU operation (Gemma), activation and multiply apart
            v.push_back({ std::string("feed-forward, ") + (glu ? "one GLU" : "activation, multiply") + s, "mmvq.cu / mmq.cuh, unary.cu", "ew-epi-fork.cuh, glu-q8-fork.cu, gated-add-fork.cu, fusion.cu", 2, [=](const G & c) {
                T * x = f32(c, E, n), * a = w(c, GGML_TYPE_Q4_K, E, F), * b = w(c, GGML_TYPE_Q4_K, E, F), * d = w(c, GGML_TYPE_Q4_K, F, E);
                return [=] { T * g = ggml_mul_mat(c.g, a, x), * u = ggml_mul_mat(c.g, b, x); return ggml_mul_mat(c.g, d, glu ? ggml_geglu_split(c.g, u, g) : ggml_mul(c.g, ggml_gelu(c.g, g), u)); }; } });
        }
        v.push_back({ "query norm + rope" + s, "rope.cu, norm.cu", "fusion.cu (rms_norm_mul_rope)", r, [=](const G & c) {
            T * x = f32(c, 256, 32, n), * m = f32(c, 256), * p = ggml_new_tensor_1d(c.in, GGML_TYPE_I32, n);
            return [=] { return ggml_rope_ext(c.g, ggml_mul(c.g, ggml_rms_norm(c.g, x, 1e-6f), m), p, nullptr, 256, 0, 131072, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f); }; } });
        struct at { int d, h, k, cells; };
        for (at a : { at{ 256, 32, 16, 4096 }, at{ 512, 32, 4, 16384 }, at{ 128, 32, 8, 16384 }, at{ 64, 16, 16, 4096 } }) {
            v.push_back({ "attention head " + std::to_string(a.d) + ", " + std::to_string(a.h) + "/" + std::to_string(a.k) + " heads, " + std::to_string(a.cells) + " cells" + s, "fattn-mma-f16.cuh, fattn-common.cuh, fattn.cu", "-", n == 1 ? 16 : 2, [=](const G & c) {
                T * q = f32(c, a.d, n, a.h), * K = w(c, GGML_TYPE_F16, (int64_t) a.d * a.k, a.cells), * V = w(c, GGML_TYPE_F16, (int64_t) a.d * a.k, a.cells), * m = w(c, GGML_TYPE_F16, a.cells, n);
                return [=] {
                    auto kv = [&](T * z) { return ggml_permute(c.g, ggml_view_3d(c.g, z, a.d, a.k, a.cells, ggml_row_size(z->type, a.d), z->nb[1], 0), 0, 2, 1, 3); };   // as the KV cache hands it out
                    return ggml_flash_attn_ext(c.g, q, kv(K), kv(V), m, 1.0f / sqrtf((float) a.d), 0.0f, 0.0f);
                }; } });
        }
        v.push_back({ "KV write f16" + s, "set-rows.cu", "rope.cu (rope_set_rows)", r, [=](const G & c) {
            T * K = w(c, GGML_TYPE_F16, 4096, 8192), * x = f32(c, 4096, n), * i = ggml_new_tensor_1d(c.in, GGML_TYPE_I64, n); ggml_set_name(i, "seq"); return [=] { return ggml_set_rows(c.g, K, x, i); }; } });
        v.push_back({ "experts q4_K, 8 of 64" + s, "mmvq.cu / mmid.cu", "mmvq-mix-fork.cu, mix-fork.cu", 2, [=](const G & c) {
            T * a = w(c, GGML_TYPE_Q4_K, 2048, 1024, 64), * x = f32(c, 2048, 1, n), * i = ggml_new_tensor_2d(c.in, GGML_TYPE_I32, 8, n); ggml_set_name(i, "ids"); return [=] { return ggml_mul_mat_id(c.g, a, x, i); }; } });
        v.push_back({ "router: softmax, best 8 of 64" + s, "softmax.cu, argsort.cu", "topk-moe.cu", r, [=](const G & c) {
            T * x = f32(c, 64, n); return [=] { return ggml_cont(c.g, ggml_argsort_top_k(c.g, ggml_soft_max(c.g, x), 8)); }; } });
        v.push_back({ "add, multiply" + s, "binbcast.cu", "ew-chain-fork.cu", r, [=](const G & c) { T * x = f32(c, E, n), * y = f32(c, E, n), * m = f32(c, E); return [=] { return ggml_mul(c.g, ggml_add(c.g, x, y), m); }; } });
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
        std::vector<T *> outs;
        for (int i = 0; i < k.reps; ++i) { outs.push_back(piece()); }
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
        ggml_cgraph * gf = ggml_new_graph(c.g);
        for (T * o : outs) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }
        ggml_backend_sched_t s = ggml_backend_sched_new(be, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
        std::vector<double> us;
        auto run = [&] { const int64_t t0 = ggml_time_us(); if (ggml_backend_sched_graph_compute(s, gf) != GGML_STATUS_SUCCESS) { exit(2); } return (double) (ggml_time_us() - t0); };
        for (const int64_t t0 = ggml_time_us(); first && ggml_time_us() - t0 < 500000;) { run(); }   // the card's clocks come up
        first = false;
        for (int i = 0; i < 4; ++i) { run(); }   // the driver's graph is recorded in the first calls
        for (const int64_t t0 = ggml_time_us(); us.size() < 9 || ggml_time_us() - t0 < 15000;) { us.push_back(run()); }
        std::sort(us.begin(), us.end());
        const bool cpu = ggml_backend_sched_get_n_splits(s) != 1;
        printf("%s\t%.3f%s\n", k.name.c_str(), us[us.size() / 2] / k.reps, cpu ? "\tCPU" : "");
        ggml_backend_sched_free(s); ggml_backend_buffer_free(buf); ggml_free(c.g); ggml_free(c.in);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && !strcmp(argv[1], "--time")) { return time_side(argv[2], argc > 3 ? argv[3] : nullptr); }
    const std::string dir[2] = { argc > 1 ? argv[1] : getenv("STOCK_DIR") ? getenv("STOCK_DIR") : "", argc > 2 ? argv[2] : getenv("OURS_DIR") ? getenv("OURS_DIR") : "" };
    const int rounds = argc > 3 ? atoi(argv[3]) : 7;
    if (dir[0].empty() || dir[1].empty()) { printf("skipped: no folders given (STOCK_DIR OURS_DIR)\n"); return 0; }
    std::map<std::string, std::vector<double>> t[2];
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < 2; ++i) {
            const int s = (r + i) % 2;   // who goes first changes every round
            const std::string cmd = "LD_LIBRARY_PATH='" + dir[s] + "' CUDA_VISIBLE_DEVICES=" + (getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "0") + " '" + argv[0] + "' --time '" + dir[s] + "' 2>/dev/null";
            FILE * f = popen(cmd.c_str(), "r");
            char line[512];
            while (f && fgets(line, sizeof(line), f)) { if (char * tab = strchr(line, '\t')) { *tab = 0; t[s][line].push_back(atof(tab + 1)); if (strstr(tab + 1, "CPU")) { printf("%s: %s ran on the CPU\n", s ? "ours" : "stock", line); } } }
            if (!f || pclose(f) != 0) { printf("%s side failed: %s\n", s ? "our" : "stock's", cmd.c_str()); return 1; }
        }
    }
    int slow = 0, fast = 0;
    printf("%-62s %10s %10s %8s\n", "us a call, middle of the rounds", "stock", "ours", "ours");
    for (const kase & k : cases()) {
        std::vector<double> & a = t[0][k.name], & b = t[1][k.name];
        if (a.size() != (size_t) rounds || b.size() != (size_t) rounds) { printf("%-62s not measured on both sides\n", k.name.c_str()); ++slow; continue; }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        const double x = a[rounds / 2], y = b[rounds / 2];
        const bool behind = b.front() > a.back(), ahead = b.back() < a.front();
        slow += behind; fast += ahead;
        printf("%-62s %10.2f %10.2f %+7.1f%% %s\n", k.name.c_str(), x, y, (y / x - 1.0) * 100.0, behind ? "SLOWER" : ahead ? "faster" : "same");
        if (behind) { printf("    rebuild from stock: %s | fused kernels made from it: %s\n", k.file, k.fused); }
    }
    printf("%d slower, %d faster, %zu cases: %s\n", slow, fast, cases().size(), slow ? "FAILED" : "ok");
    return slow > 0;
}
