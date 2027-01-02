// fork: with the processor's sums in the card's order (--moe gpu-shape=1) a matrix gives the same bits on the processor and on a CUDA card, in every format the
// switch knows; a format it does not know makes two equal runs of an expert model differ. Without a CUDA card: nothing to compare, passes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// experts > 0: the product of one token with n_used of so many matrices, each row by its own expert, as an expert model asks for it
static std::vector<float> product(ggml_backend_t backend, ggml_type type, int64_t n, int64_t rows, const std::vector<uint8_t> & w, const std::vector<float> & x, int experts = 0) {
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true });
    const int n_used = 8;
    ggml_tensor * a = experts ? ggml_new_tensor_3d(ctx, type, n, rows / experts, experts) : ggml_new_tensor_2d(ctx, type, n, rows), * ids = experts ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1) : nullptr;
    ggml_tensor * b = experts ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, 1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n), * y = experts ? ggml_mul_mat_id(ctx, a, b, ids) : ggml_mul_mat(ctx, a, b);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, w.data(), 0, w.size());
    ggml_backend_tensor_set(b, x.data(), 0, ggml_nbytes(b));
    if (ids) { std::vector<int32_t> id; for (int i = 0; i < n_used; i++) { id.push_back((i * 5 + 3) % experts); } ggml_backend_tensor_set(ids, id.data(), 0, ggml_nbytes(ids)); }
    std::vector<float> res(ggml_nelements(y));
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) { res.clear(); }
    if (!res.empty()) { ggml_backend_tensor_get(y, res.data(), 0, ggml_nbytes(y)); }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), card = ggml_backend_dev_by_name("CUDA0");
    if (!cpu || !card) { printf("no CUDA card: nothing to compare\n"); return 0; }
    const auto set = (void (*)(int)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_cpu_set_gpu_shape");
    if (!set) { printf("the switch is missing\n"); return 1; }
    ggml_backend_t on_cpu = ggml_backend_dev_init(cpu, nullptr), on_card = ggml_backend_dev_init(card, nullptr);
    int bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist;
    for (const ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS }) {
        for (const int64_t n : { 512, 2048, 2560, 3072 }) { for (const int experts : { 0, 16 }) {
            const int64_t rows = 512;
            std::vector<float> f(n*rows), x(n), even(n, 1.0f);
            for (float & v : f) { v = dist(rng); }
            for (float & v : x) { v = dist(rng); }
            std::vector<uint8_t> w(ggml_row_size(type, n)*rows);
            ggml_quantize_chunk(type, f.data(), w.data(), 0, rows, n, even.data());
            const auto c = product(on_card, type, n, rows, w, x, experts);
            set(0);
            const auto usual = product(on_cpu, type, n, rows, w, x, experts);
            set(1);
            const auto same = product(on_cpu, type, n, rows, w, x, experts);
            const auto differ = [&](const std::vector<float> & p) { int k = 0; for (size_t i = 0; i < c.size() && i < p.size(); i++) { k += memcmp(&c[i], &p[i], 4) != 0; } return c.empty() || p.empty() ? -1 : k; };
            const int d = differ(same);
            printf("  %-8s rows of %4d, %s: %3d of %d differ from the card, with the usual sums %3d  %s\n", ggml_type_name(type), (int) n, experts ? "experts " : "a matrix", d, (int) c.size(), differ(usual), d == 0 ? "OK" : "FAILED");
            bad += d != 0;
        } }
    }
    ggml_backend_free(on_cpu);
    ggml_backend_free(on_card);
    printf("%s\n", bad ? "FAILED" : "OK");
    return bad != 0;
}
