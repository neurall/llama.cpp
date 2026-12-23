#pragma once
// fork: the fork's additions to the llama API (MoE expert cache options and stats, live parameters, the state file, thread autotune, KV tiers).
// Kept out of llama.h, which most files include: a change here rebuilds only the files that use these. New fork API goes here.
// Stays in llama.h: the fields of llama_model_params / llama_context_params (struct layout).

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

    // decode thread-count autotune (A/B slices on measured token time; LLAMA_THREAD_AUTOTUNE=0 off)
    LLAMA_API void llama_set_thread_autotune(struct llama_context * ctx, bool on);
    // same for the batch (prompt) thread count, on full prompt batches scored in tokens/s; off unless asked
    // n_max: the size of the attached batch thread pool (the most threads a candidate may use), 0 = the current count
    LLAMA_API void llama_set_batch_thread_autotune(struct llama_context * ctx, bool on, int32_t n_max);

    // MoE expert cache: while deferred, decodes don't start the cache (warmup runs), so its
    // auto size sees the VRAM left after models loaded later (speculative draft, mmproj)
    LLAMA_API void llama_moe_cache_defer_fork(struct llama_context * ctx, bool defer);

    // Expert cache tuning knobs as "NAME=value,NAME=value" (MARGIN, GATE, WAIT, BIG, ...; see --moe). A knob named here is never self-tuned.
    LLAMA_API void llama_moe_set_options(const char * opts);

    // The --moe KEY=VALUE settings (keys lowercase with '-': state, mode, log, logdir, policy, ...): set while the command line is parsed, NULL from get when the key was not given
    LLAMA_API void         llama_moe_set_opt(const char * key, const char * value);
    LLAMA_API size_t       llama_ram_floor_bytes_fork(void);   // RAM the system must keep free (kernel watermarks, Windows low-memory signal, LLAMA_RAM_FLOOR_GB)
    LLAMA_API const char * llama_moe_get_opt(const char * key);
    LLAMA_API void         llama_moe_decision_fork(const char * name, const char * value, const char * why);   // GET /moe/stats "decisions": what an automatic choice decided and why (common.cpp calls it; Windows needs the export)
    LLAMA_API uint32_t     llama_moe_prefill_pass_fork(uint32_t n_tokens, uint32_t ub_max);   // the pass size of equal passes for a prompt (the server cuts its checkpoints at it); wraps llama_moe_cache_prefill_ubatch_fork
    LLAMA_API int          llama_moe_stats_json_fork(char * buf, int cap);   // GET /moe/stats body

    // fork: live parameters of the running process (read at every use, changed over HTTP: GET / POST /moe/params in the server). name -> double.
    // llama_moe_live_get returns NAN for an unknown name; set clamps to the parameter's range and returns false for an unknown name.
    LLAMA_API double llama_moe_live_get(const char * name);
    LLAMA_API bool   llama_moe_live_set(const char * name, double value);
    // all parameters as JSON {"name": {"value": v, "default": d, "min": a, "max": b, "help": "..."}, ...}, truncated to cap bytes (0-terminated); returns the length
    LLAMA_API int    llama_moe_live_json(char * buf, int cap);

    // One flat INI file for what the engine learns per model (hot experts, tuner decisions, MoE placement): [section] key = value.
    // LLAMA_MOE_STATE=<file> moves it, =0 turns it off. The section of the running model is set once with llama_state_set_model().
    LLAMA_API bool llama_state_get(const char * section, const char * key, char * value, size_t n); // false: missing / off / too small
    LLAMA_API bool llama_state_set(const char * section, const char * key, const char * value);
    LLAMA_API bool llama_state_erase(const char * section, const char * key_prefix);              // every key of the section starting with it
    LLAMA_API void llama_state_set_model(const char * section);
    LLAMA_API void llama_state_set_place(const char * prefix);                                    // key prefix of this hardware's placement records; the engine keeps the seen link bandwidth under it
    LLAMA_API void llama_state_suppress_writes(bool suppress);                                    // true: the state is marked for deletion, nothing more is written (the engine's exit save included)

    // What the engine runs with right now, for logs and the server: MoE cache state and hit counters (decode only, since start),
    // the live values of the self-tuned knobs, thread counts and batch sizes. -1 = not applicable.
    struct llama_tuning_info {
        bool     moe_active;
        uint64_t moe_hits, moe_misses, moe_uploads;
        uint64_t moe_evictions, moe_up_bytes; // churn: experts evicted from the cache, bytes uploaded to it
        // cache pressure (counters since start, indices LLAMA_MOE_PR_*: see src/llama-moecache-fork.cpp): demand against capacity and who declined a swap
        uint64_t moe_pr[16];
        int32_t  moe_layers, moe_slots_min, moe_slots_max;
        int32_t  margin, gate, wait, big, predict, self_tune;
        int32_t  n_threads, n_threads_batch, n_batch, n_ubatch;
        // per card (the first 4): KV at the tail of the expert pool (--moe kv-tail=1): cells in use, the pool's blocks and what they hold now
        int32_t  kvt_n;
        char     kvt_dev[4][16];
        uint64_t kvt_cells[4], kvt_cap[4];   // tokens in use / tokens the card can back now
        uint64_t kvt_cap_min, kvt_ctx_train;   // capacity / the model's trained context: the context that fits is the smaller
                       // the smallest capacity over the cards: the tokens a request can really have

        double   kvt_kv_mib[4], kvt_moe_gib[4];
        uint64_t kvt_blocks[4], kvt_free[4], kvt_lent[4], kvt_kv_blocks[4];
        uint64_t kvt_claim_n, kvt_release_n, kvt_evicted;   // blocks claimed / given back / experts evicted by claims since the process started
    };
    LLAMA_API void llama_get_tuning_info(const struct llama_context * ctx, struct llama_tuning_info * info);

    // qkv-ram-fallback (fork/docs/qkv-ram-fallback.md): choose the KV tier for a request of n_tokens (prompt + answer): f16, q8_0/q8_0 or q4_0/q4_0, all in the expert
    // pool. A change converts the cells the cache holds in place (no rebuild, nothing lost). min_tier: the lowest tier allowed (0 = any; -1 = above the tier now, which
    // llama_decode does by itself when the KV of a tier is full). Returns the tier (0..2), with bit 8 set when the KV was converted; -1 when no enabled tier
    // (--moe kv-fallback=LIST) holds the request (note says why); -2 when the expert pool does not exist yet (nothing is changed).
    LLAMA_API int32_t llama_kv_fit_select(struct llama_context * ctx, uint32_t n_tokens, int32_t min_tier, char * note, size_t note_size);

    // a context without the expert pool: rebuild its KV for n_ctx_seq tokens per sequence, the model stays loaded. The cells are lost (save the state first).
    // host: the KV in RAM (attention on the CPU). False: no memory for it, the old size is back (or the KV grows in the pool by itself and nothing was done).
    LLAMA_API bool llama_kv_grow(struct llama_context * ctx, uint32_t n_ctx_seq, bool host);
#ifdef __cplusplus
}
#endif
