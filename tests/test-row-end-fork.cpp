// What lies in the memory behind a weight does not change a product. The matrix kernels read a row in tiles of 256 or 512 values, so they read past the last row
// of a weight whose rows are no multiple of that, and zero times a value that is not a number is not a number. Stable Diffusion 2.1 has rows of 320: once its
// weights lay where other ones had been before, every picture was made of values that are no numbers (2026-12-28).
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"

#include <cmath>
#include <cstdio>
#include <vector>

struct shape {
    int64_t row, rows, cols, experts; // experts 0: a plain matrix
};

// the product of a weight and an input, with every byte behind the weight's last row set to `behind`. Empty: the card has no memory behind it, or not this product
static std::vector<float> product(ggml_backend_t backend, ggml_type type, const shape & s, int behind) {
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, s.row, s.rows, s.experts ? s.experts : 1);
    ggml_tensor * x = s.experts ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, s.row, 1, s.cols) : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, s.row, s.cols);
    ggml_tensor * ids = s.experts ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, s.cols) : nullptr;
    ggml_tensor * one = ggml_needs_scale(type) ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, s.experts ? s.experts : 1) : nullptr;
    ggml_tensor * out = s.experts ? ggml_mul_mat_id_ext(ctx.get(), w, x, ids, one, nullptr) : ggml_mul_mat_ext(ctx.get(), w, x, one, nullptr);
    if (!ggml_backend_supports_op(backend, out)) {
        return {};
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    const size_t n = ggml_nbytes(w), room = ggml_backend_buffer_get_alloc_size(buf.get(), w);
    if (room == n || !buf->iface.memset_tensor) {
        return {};
    }
    std::vector<uint8_t> bytes(n);
    for (size_t i = 0; i < n; i++) {
        bytes[i] = 0x20 + i * 7 % 0x1c; // a small number as a scale of every format
    }
    ggml_backend_tensor_set(w, bytes.data(), 0, n);
    buf->iface.memset_tensor(buf.get(), w, (uint8_t) behind, n, room - n);
    std::vector<float> in(ggml_nelements(x));
    for (size_t i = 0; i < in.size(); i++) {
        in[i] = sinf(0.37f * (float) i);
    }
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));
    if (one) {
        const std::vector<float> scale(ggml_nelements(one), 1.0f);
        ggml_backend_tensor_set(one, scale.data(), 0, ggml_nbytes(one));
    }
    if (ids) {
        std::vector<int32_t> which(s.cols);
        for (size_t i = 0; i < which.size(); i++) {
            which[i] = (int32_t) (s.experts - 1 - i % s.experts);
        }
        ggml_backend_tensor_set(ids, which.data(), 0, ggml_nbytes(ids));
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> r(ggml_nelements(out));
    ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
    return r;
}

int main() {
    ggml_backend_load_all();
    int n_run = 0, n_bad = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        GGML_ASSERT(backend);
        for (int t = 0; t < GGML_TYPE_COUNT; t++) {
            const ggml_type type = (ggml_type) t;
            const int64_t   nb   = ggml_blck_size(type);
            if (!ggml_is_quantized(type) || nb >= 256) {
                continue; // a block fills a tile: a row cannot end inside one
            }
            for (const int64_t row : { nb, 256 - nb, 256 + nb, (int64_t) 768, 1280 + nb }) {
                for (const shape & s : { shape{ row, 128, 40, 0 }, { row, 100, 128, 0 }, { row, 640, 512, 0 }, { row, 128, 256, 4 }, { row, 100, 512, 3 } }) {
                    const std::vector<float> zero = product(backend.get(), type, s, 0), ones = product(backend.get(), type, s, 0xff);
                    size_t n_diff = 0;
                    for (size_t k = 0; k < zero.size(); k++) {
                        n_diff += !(zero[k] == ones[k]);
                    }
                    n_run += !zero.empty();
                    n_bad += n_diff > 0;
                    if (n_diff > 0) {
                        printf("%s, %s, rows of %d values, %d rows, %d columns, %d experts: %zu of %zu values follow the bytes behind the weight\n", ggml_backend_dev_name(dev), ggml_type_name(type),
                            (int) s.row, (int) s.rows, (int) s.cols, (int) s.experts, n_diff, zero.size());
                    }
                }
            }
        }
    }
    printf("%d products, %d follow the bytes behind the weight\n", n_run, n_bad);
    return n_bad > 0;
}
