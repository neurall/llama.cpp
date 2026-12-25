#pragma once
// fork: model classes only this fork has. Kept out of models.h (included by every model file): a change here rebuilds only
// llama-model.cpp and the files of these models. A new fork model adds its class here, not to models.h.

#include "models.h"

// ERNIE 5.5: DeepSeek-V4 HCA layers (plus an output gate and a VHA head mix) with MLA layers in between,
// latent MoE with split-feature routing, situ activations and a MultiMax head
struct llama_model_ernie5_5 : public llama_model_deepseek4 {
    llama_model_ernie5_5(const struct llama_model_params & params) : llama_model_deepseek4(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llama_model_deepseek4::graph {
        graph(const llm_graph_params & params, no_build) : llama_model_deepseek4::graph(params, no_build{}) {}
        graph(const llm_graph_params & params);

        // hc mixes with the ERNIE pre-norm factor 1 / (sqrt(mean(x^2)) + eps)
        hc_pre build_hc_pre_ernie(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        // an MLA layer's query, its cache row [kv latent | rope | indexer key], q_c (shared with the indexer) and
        // the output gate
        struct mla_qk {
            ggml_tensor * q;
            ggml_tensor * k;
            ggml_tensor * q_c;
            ggml_tensor * gate;
        };
        mla_qk build_mla_qk(const llama_layer & layer, ggml_tensor * cur, ggml_tensor * inp_pos, int il) const;

        // the cells the lightning indexer picks: top_k of the older ones plus the window (idx_mask, see
        // llama_kv_cache_dsv4_raw_context::set_input_attn_mask_idx)
        ggml_tensor * build_mla_top_k(
                const llama_layer & layer,
                ggml_tensor * cur,
                ggml_tensor * q_c,
                ggml_tensor * k,
                ggml_tensor * idx_mask,
                ggml_tensor * inp_pos,
                int il) const;

        // attention over the cache rows k, then VHA, gate and the output projection; n_kv_max > 0 bounds the cells
        // kq_mask leaves visible per query (the indexer's selection), see ggml_flash_attn_ext_set_n_kv_max; r >= 0: range r of a dense split pass
        ggml_tensor * build_mla_out(
                const llama_layer & layer,
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * kq_mask,
                ggml_tensor * gate,
                int64_t n_kv_max,
                int il,
                int r = -1) const;

        ggml_tensor * build_mla_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il) const;
        // the queries of the tokens in qk over the cache rows k: the whole pass, or range r of a dense split pass
        ggml_tensor * build_mla_attend(
                llm_graph_input_dsv4_raw * inp_attn,
                const llama_layer & layer,
                const mla_qk & qk,
                ggml_tensor * k,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il,
                int r = -1) const;
        std::vector<ggml_tensor *> build_mla_attention_ranges(   // as build_attention_ranges
                llm_graph_input_dsv4 * inp_dsv4,
                const std::vector<llama_layer> & layer,
                const std::vector<ggml_tensor *> & cur,
                ggml_tensor * inp_pos,
                int il) const;

        ggml_tensor * build_latent_moe(ggml_tensor * cur, int il) const;
        struct ernie_route { ggml_tensor * probs, * selected, * routed; };   // fork: the latent MoE's routing and input (dense split ranges route on their card)
        ernie_route   ernie_route_of(const llama_layer & layer, ggml_tensor * cur, int il) const;
        ggml_tensor * ernie_moe_post(const llama_layer & layer, ggml_tensor * moe_out, ggml_tensor * cur, int il) const;
        ggml_tensor * build_layer_ffn_hc(ggml_tensor * rh, int il);   // fork (layer-major): the FFN of one layer on the hc-wide residual

        ggml_tensor * build_multimax(ggml_tensor * logits) const;
    };

    // the MTP draft block: an MLA layer on [enorm(e) | hnorm(h)], with its own mHC head; dense attention
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// llama_model_ergo: declared upstream (models.h, #33485); the fork keeps its own ergo.cpp

struct llama_model_dflash::graph_ernie : public llama_model_ernie5_5::graph {
    graph_ernie(const llm_graph_params & params);
};
