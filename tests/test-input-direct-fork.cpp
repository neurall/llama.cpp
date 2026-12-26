// A graph's own inputs do not wait behind the uploads a card has queued (ggml_backend_tensor_set_input_fork, ggml-backend.cpp). A card has one upload queue: 50 KB of
// row indices stood behind 0.5 to 1.9 GB of expert uploads in front of every sparse attention layer, both cards idle (GLM 5.3, 12k prompt, 2026-12-26).
// Every card: a second stream queues uploads, then an input goes to the first stream, once as a copy and once read by the card. The read has to be there while the
// uploads still run, with the right bytes, at every size and alignment a graph has, and with the bytes of the call when the caller writes the next graph's inputs into
// the same memory at once (the first version was not in the list of pending host reads: wrong logits in 7 models). No card: nothing tested
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-fork-api.h"

#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
    void ggml_backend_sched_inputs_direct_fork(bool on);
    void ggml_backend_tensor_set_input_fork(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
}
GGML_FORK_API void ggml_backend_host_touch_fork(const void * p, size_t len, int write);

int main() {
    ggml_backend_load_all();
    int n_fail = 0, n_cards = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || !ggml_backend_dev_host_buffer_type(dev)) { continue; }
        n_cards++;
        ggml_backend_t graph = ggml_backend_dev_init(dev, nullptr), uploads = ggml_backend_dev_init(dev, nullptr);
        const size_t big = 256u << 20, room = 1u << 20;
        const int n_big = 12;
        ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), big);
        ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * ex = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, big), * in = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, room);
        ggml_backend_buffer_t card = ggml_backend_alloc_ctx_tensors(ctx, uploads);
        if (!host || !card) { printf("%s: no memory for the test\n", ggml_backend_dev_name(dev)); return 1; }
        unsigned char * h = (unsigned char *) ggml_backend_buffer_get_base(host);
        for (size_t k = 0; k < big; ++k) { h[k] = (unsigned char) (k * 31 + (k >> 9)); }
        ggml_backend_tensor_set_input_fork(graph, in, h, 0, 50000);   // the first launch of a kernel loads its code, through the same upload queue
        ggml_backend_synchronize(graph);
        double ms[2] = { 0, 0 };
        for (int direct = 0; direct < 2; ++direct) {
            ggml_backend_sched_inputs_direct_fork(direct != 0);
            for (int k = 0; k < n_big; ++k) { ggml_backend_tensor_set_async(uploads, ex, h, 0, big); }
            const int64_t t0 = ggml_time_us();
            ggml_backend_tensor_set_input_fork(graph, in, h, 0, 50000);
            ggml_backend_synchronize(graph);
            ms[direct] = (ggml_time_us() - t0) / 1e3;
            ggml_backend_synchronize(uploads);
        }
        const bool fast = ms[1] < ms[0] / 2;
        int n_wrong = 0;
        std::vector<unsigned char> got(room);
        for (const size_t n : { (size_t) 1, (size_t) 4, (size_t) 15, (size_t) 16, (size_t) 17, (size_t) 4100, (size_t) 65537, room - 64 }) {
            for (const size_t off : { (size_t) 0, (size_t) 4, (size_t) 48 }) {
                ggml_backend_tensor_memset(in, 0, 0, room);
                ggml_backend_tensor_set_input_fork(graph, in, h + 1000 + off, off, n);
                ggml_backend_synchronize(graph);
                ggml_backend_tensor_get(in, got.data(), 0, room);
                bool ok = memcmp(got.data() + off, h + 1000 + off, n) == 0;
                for (size_t k = 0; k < room && ok; ++k) { ok = (k >= off && k < off + n) || got[k] == 0; }
                n_wrong += !ok;
            }
        }
        // memory the card cannot read in a kernel: the copy as before
        std::vector<unsigned char> plain(4096, 7);
        ggml_backend_tensor_set_input_fork(graph, in, plain.data(), 0, plain.size());
        ggml_backend_synchronize(graph);
        ggml_backend_tensor_get(in, got.data(), 0, plain.size());
        n_wrong += memcmp(got.data(), plain.data(), plain.size()) != 0;
        // the source is written again right after the call, as every caller does for its next graph (it asks first, ggml_backend_host_touch_fork): the card must still get
        // the bytes of this call, though its stream is busy and reads them later
        int n_late = 0;
        for (const size_t n : { (size_t) 256, (size_t) 50000, (size_t) 300000 }) {
            for (int k = 0; k < 4; ++k) { ggml_backend_tensor_set_async(graph, ex, h, 0, big - room); }   // not over the source below: a writer there would wait for these
            unsigned char * src = h + big - room;
            memset(src, 1, n);
            ggml_backend_tensor_set_input_fork(graph, in, src, 0, n);
            ggml_backend_host_touch_fork(src, n, 1);
            memset(src, 2, n);
            ggml_backend_synchronize(graph);
            ggml_backend_tensor_get(in, got.data(), 0, n);
            for (size_t k = 0; k < n; ++k) { if (got[k] != 1) { n_late++; break; } }
        }
        n_fail += n_late != 0;
        printf("%s: an input whose source is written again right after the call: %d of 3 got the later bytes  %s\n", ggml_backend_dev_name(dev), n_late, n_late == 0 ? "ok" : "FAILED");
        printf("%s: an input behind %zu MiB of uploads: %.2f ms as a copy, %.2f ms read by the card  %s; bytes: %d wrong of 25  %s\n", ggml_backend_dev_name(dev), n_big * (big >> 20), ms[0], ms[1],
               fast ? "ok" : "FAILED", n_wrong, n_wrong == 0 ? "ok" : "FAILED");
        n_fail += !fast + (n_wrong != 0);
        ggml_free(ctx); ggml_backend_buffer_free(card); ggml_backend_buffer_free(host); ggml_backend_free(uploads); ggml_backend_free(graph);
    }
    if (n_cards == 0) { printf("no card: nothing tested\n"); }
    return n_fail == 0 ? 0 : 1;
}
