// the list of a network's layers (src/llama-layerlist-fork.h): what the code that moves dense layers reads instead of the network
#undef NDEBUG
#include "../src/llama-layerlist-fork.h"

#include "ggml-cpp.h"
#include "llama.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

LLAMA_API bool llama_layer_pool_lay_fork(const llama_layer_list_fork & ll, size_t front);
LLAMA_API void llama_layer_pool_close_fork(void);

// a weight that comes to a place on the card where another one was has zeros behind its last row: the kernels read a row in tiles of 512 values. Stable Diffusion 2.1 has rows of 320, and once its
// layers had been placed a second time every picture held values that were no numbers (2026-12-28). Needs a card, takes 1 GiB of it
static void test_zeros_behind_a_weight() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || !host) {
            continue;
        }
        ggml_context_ptr      ctx(ggml_init({ ggml_tensor_overhead() * 8, nullptr, true }));
        llama_layer_list_fork ll;
        ll.owner     = ctx.get();
        ll.devs      = { dev };
        ll.layer_dev = { dev };
        ll.n_layer   = 1;
        ll.ram_fixed = true;
        for (const int64_t row : { 320, 640, 1024, 1280 }) {
            ll.add(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, row, 64), 0, -1, 0);
        }
        ggml_backend_buffer_ptr ram(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), host));
        assert(ram);
        ggml_backend_buffer_set_usage(ram.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto & e : ll.tensors) {
            memset(e.t->data, 1, ggml_nbytes(e.t));
        }
        for (int turn = 0; turn < 2; turn++) {
            assert(llama_layer_pool_lay_fork(ll, 0));
            for (const auto & e : ll.tensors) {
                assert(e.t->buffer != ram.get());
                const size_t         n = ggml_nbytes(e.t);
                std::vector<uint8_t> b(ggml_backend_buffer_get_alloc_size(e.t->buffer, e.t));
                ggml_tensor          bytes = {};
                bytes.type   = GGML_TYPE_I8;
                bytes.buffer = e.t->buffer;
                bytes.data   = e.t->data;
                bytes.ne[0]  = (int64_t) b.size();
                bytes.nb[0]  = 1;
                for (int d = 1; d < GGML_MAX_DIMS; d++) {
                    bytes.ne[d] = 1;
                    bytes.nb[d] = b.size();
                }
                ggml_backend_tensor_get(&bytes, b.data(), 0, b.size());
                for (size_t k = 0; k < b.size(); k++) {
                    if (b[k] != (k < n ? 1 : 0)) {
                        printf("%s, placed %d times, rows of %d values: byte %zu of %zu is %d, the weight has %zu\n", ggml_backend_dev_name(dev), turn + 1, (int) e.t->ne[0], k, b.size(), b[k], n);
                        exit(1);
                    }
                }
            }
            ggml_backend_buffer_clear(ll.tensors[0].t->buffer, 0xff); // what the next one finds there
        }
        llama_layer_pool_close_fork();
        printf("%s: zeros behind each weight\n", ggml_backend_dev_name(dev));
    }
}

int main() {
    char place = 0;
    ggml_backend_dev_t cpu = reinterpret_cast<ggml_backend_dev_t>(&place); // compared only, never called

    // names: only "<prefix>N.<rest>" is a layer's
    assert(llama_layer_of_name_fork("blk.0.attn_q.weight", "blk.") == 0);
    assert(llama_layer_of_name_fork("blk.31.ffn_up.weight", "blk.") == 31);
    assert(llama_layer_of_name_fork("dit.blocks.7.ffn.0.weight", "dit.blocks.") == 7);
    for (const char * name : { "token_embd.weight", "blk.", "blk.x.weight", "blk.-1.weight", "blk.3", "blk.03.weight", "blk.3x.weight", "v.blk.3.weight" }) {
        assert(llama_layer_of_name_fork(name, "blk.") == -1);
    }

    // a network is loaded, goes away and is loaded again: each list is made of the tensors that exist then
    for (int load = 0; load < 2; load++) {
        ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * 8, nullptr, true }));
        ggml_tensor * embd   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
        ggml_tensor * a      = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 16);
        ggml_tensor * shared = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);

        llama_layer_list_fork ll;
        ll.owner     = ctx.get();
        ll.layer_dev = { cpu, cpu };
        ll.add(embd, -1, -1, 0);
        ll.add(a, 0, 5, 4096);
        ll.add(shared, 0, 5, 8192);
        ll.add(shared, 1, 5, 8192); // layer 1 uses it too: its bytes count once
        ll.add(nullptr, 1, -1, 0);

        assert(ll.tensors.size() == 3);
        size_t bytes = 0;
        for (const auto & e : ll.tensors) {
            bytes += ggml_nbytes(e.t);
        }
        assert(bytes == (8 + 16 + 32) * sizeof(float));
        assert(ll.tensors[0].t == embd && ll.tensors[1].t == a && ll.tensors[2].t == shared);
        assert(ll.tensors[2].il == 0 && ll.tensors[1].fd == 5 && ll.tensors[1].off == 4096);
        assert(ll.dev_of(ll.tensors[0]) == nullptr && ll.dev_of(ll.tensors[1]) == cpu);
        ll.layer_dev.clear();
        assert(ll.dev_of(ll.tensors[1]) == nullptr);

        // the buffers change between the load and the start of the pool: the list shows the buffer a tensor has now
        assert(ll.tensors[1].t->buffer == nullptr);
        ggml_backend_buffer_ptr first(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        assert(first && ll.tensors[1].t->buffer == first.get());
        ggml_backend_buffer_ptr second(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 4096));
        a->buffer = second.get();
        a->data   = ggml_backend_buffer_get_base(second.get());
        assert(ll.tensors[1].t->buffer == second.get());
    }

    // before a card is asked: the pool takes all that is free, less what it leaves the driver
#ifdef _WIN32
    _putenv_s("GGML_SIM_VRAM_MB", "1024");
#else
    setenv("GGML_SIM_VRAM_MB", "1024", 1);
#endif
    ggml_backend_load_all();
    test_zeros_behind_a_weight();

    printf("ok\n");
    return 0;
}
