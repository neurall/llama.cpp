#pragma once

#include "llama-memory-hybrid.h"
#include "llama-kv-cache-kpool.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus an indexer cache over the attention cells, for block-sparse attention (glm5-next, kimi-k31, qwen4exp)

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    // fork: every ggml tensor this memory owns (moving a layer between GPUs, see llama_swap_layers_fork); false: a part is not covered
    bool visit_tensors_fork(const std::function<void(ggml_tensor *)> & f) const override {
        return llama_memory_hybrid::visit_tensors_fork(f) && (!mem_idx || mem_idx->get_cache()->visit_tensors_fork(f));
    }

    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache_kpool * get_mem_idx() const;   // nullptr when the model carries no indexer

    void set_mtp_dsa_index_share(bool enabled);
    bool get_mtp_dsa_index_share() const { return mtp_dsa_index_share; }
    void set_mtp_dsa_selection(const int32_t * data, size_t size);
    const std::vector<int32_t> & get_mtp_dsa_selection() const { return mtp_dsa_selection; }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    const std::unique_ptr<llama_kv_cache_kpool> mem_idx;

    bool mtp_dsa_index_share = false;
    std::vector<int32_t> mtp_dsa_selection;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    using kpool_access    = llama_kv_cache_kpool_context::kpool_access;
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;
    bool replay_fork(uint32_t i) override;   // fork (layer-major prompt): attention, recurrent and indexer memory back to ubatch i

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API, see llama_kv_cache_kpool_context
    //

    const llama_kv_cache_context * get_idx() const { return kpool.get_idx(); }

    uint32_t get_n_stream   () const { return kpool.get_n_stream();    }
    uint32_t get_n_kpool    () const { return kpool.get_n_kpool();     }
    uint32_t get_n_kpool_new() const { return kpool.get_n_kpool_new(); }

    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const {
        return kpool.get_kpool_access(ctx, il, n_embd);
    }

    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const {
        kpool.set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos);
    }

private:
    llama_kv_cache_kpool_context kpool;
};
