// the list of a network's layers (src/llama-layerlist-fork.h): what the code that moves dense layers reads instead of the network
#undef NDEBUG
#include "../src/llama-layerlist-fork.h"

#include "ggml-cpp.h"

#include <cassert>
#include <cstdio>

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

    printf("ok\n");
    return 0;
}
