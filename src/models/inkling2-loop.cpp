#include "models.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

// fork (layer-major): visit v of the graph, in its order: the prelude [0, core_start), the core [core_start, core_end) n_passes times (pass 0 in the physical
// slots, pass p > 0 in slots n_phys + (p - 1) x core), then the coda [core_end, n_phys)
int llama_model_inkling2_loop::lm_visit_phys_fork(int v) const {
    const int core = (int) (core_end - core_start), loop_end = (int) core_start + (int) n_passes * core;
    if (v < (int) core_start) { return v; }
    if (v < loop_end)         { return (int) core_start + (v - (int) core_start) % core; }
    return v - ((int) n_passes - 1) * core;
}
int llama_model_inkling2_loop::lm_visit_slot_fork(int v) const {
    const int core = (int) (core_end - core_start), loop_end = (int) core_start + (int) n_passes * core;
    if (v < (int) core_start || v >= loop_end) { return lm_visit_phys_fork(v); }
    const int p = (v - (int) core_start) / core, ip = (int) core_start + (v - (int) core_start) % core;
    return p == 0 ? ip : n_phys + (p - 1) * core + (ip - (int) core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
        // fork: and its KV on the card that runs those weights (the layer split counted the slots as layers of their own: slots 25+ kept their KV
        // on the second card, every query block copied it across, 92 GiB reserved at a 1024-token pass)
        copy_layer_dev_fork(il, layer_phys(il));
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    // the walk (build_walk), in graph order = the visits of lm_visit_slot_fork / lm_visit_phys_fork: values are X indices (the stream after visit k)
    std::vector<visit_plan> plan;
    std::vector<int> blocks;
    int cur = -1;
    auto add = [&](int il, int ip, const std::vector<int> * bank, int bank_out, const loop_layer * loop) {
        visit_plan p;
        p.slot = il; p.phys = ip; p.in = cur; p.blocks = blocks;
        if (bank) { p.bank = *bank; p.bank_out = bank_out; p.loop = loop; }
        if (ip % hparams.attn_res_block_size == 0) { blocks.push_back(cur); }   // build_layer banks its input as a block start
        cur = (int) plan.size();
        plan.push_back(std::move(p));
    };

    for (int il = 0; il < start; ++il) {
        add(il, il, nullptr, -2, nullptr);
    }

    // every pass starts from the prelude output
    const int  prelude        = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<int> bank;
        int bank_out = -2;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            if (pass == 0) {
                add(il, ip, nullptr, -2, nullptr);
            } else {
                add(il, ip, &bank, bank_out, &m.loop_layers[ip - start]);
            }
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        add(il, il, nullptr, -2, nullptr);
    }
    GGML_ASSERT((int) plan.size() == n_layer);
    build_walk(plan, blocks, cur);
}
