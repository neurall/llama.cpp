#pragma once
// fork: the fork's additions to the ggml-backend API (MoE expert source / fill / split / bell callbacks, the scheduler's external buffer and
// expert staging slots). Kept out of ggml-backend.h, which most files include: a change here rebuilds only the files that use these.

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // MoE expert source lookup: when the scheduler offloads a host-resident expert
    // matmul it copies only the used experts to the device. If this callback returns
    // true, expert `expert` of `weight` is already resident on `dev` at `*data` (same
    // bytes, inside `*buffer`) and is copied device-to-device instead of over PCIe.
    typedef bool (*ggml_backend_moe_src_cb_t)(const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev,
                                             const void ** data, ggml_backend_buffer_t * buffer, void * user_data);
    GGML_API void ggml_backend_set_moe_src_callback(ggml_backend_moe_src_cb_t cb, void * user_data);

    // MoE expert cache fill: after the used experts of `weight` were copied to `dev` for an
    // offloaded matmul, the scheduler asks for each one whether the cache wants to keep it; if this
    // returns true it copies the expert device-to-device (same stream) to `*data` in `*buffer`
    typedef bool (*ggml_backend_moe_fill_cb_t)(const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev,
                                              void ** data, ggml_backend_buffer_t * buffer, void * user_data);
    GGML_API void ggml_backend_set_moe_fill_callback(ggml_backend_moe_fill_cb_t cb, void * user_data);
    // the registered callbacks, called from the expert copy of the scheduler's user (false: none registered or not resident / not wanted)
    GGML_API bool ggml_backend_moe_src (const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev, const void ** data, ggml_backend_buffer_t * buffer);
    GGML_API bool ggml_backend_moe_fill(const struct ggml_tensor * weight, int32_t expert, ggml_backend_dev_t dev, void ** data, ggml_backend_buffer_t * buffer);

    // called before each non-CPU split is launched, while no split is executing on that backend
    // (the MoE expert cache publishes prefetched experts here, between layers)
    typedef void (*ggml_backend_split_cb_t)(ggml_backend_t backend, void * user_data);
    GGML_API void ggml_backend_set_split_callback(ggml_backend_split_cb_t cb, void * user_data);

    // fork: the decode bell (ggml/src/ggml-bell-fork.h). A split whose graph holds a ggml_moe_bell is served by this callback: it waits for each bell of the graph
    // and writes the rows the card asks for. It runs on a thread of the scheduler's own, from before the split's graph is launched; the scheduler goes on to the
    // next split when it has returned. It must not call into the split's backend: the launch may be standing behind the kernel that waits for these rows.
    typedef void (*ggml_backend_split_bell_cb_t)(ggml_backend_t backend, struct ggml_cgraph * graph, void * user_data);
    GGML_API void ggml_backend_set_split_bell_callback(ggml_backend_split_bell_cb_t cb, void * user_data);

    // fork: a device that computes like a GPU: discrete or integrated (the iGPU of an APU shares the host RAM but is a GPU to the scheduler and the planners)
    static inline bool ggml_backend_dev_is_gpu(ggml_backend_dev_t device) {
        enum ggml_backend_dev_type t = ggml_backend_dev_type(device);
        return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }

    // fork: reallocations of all schedulers: count, us waiting for the backends, us re-planning, graphs placed by a kept plan (reset: zero them after)
    GGML_API void                 ggml_backend_sched_realloc_stats_fork(int64_t out[4], bool reset);

    // fork: compute graphs of `backend` go into an external buffer (the expert-cache pool); the scheduler's own buffer is freed now
    GGML_API void   ggml_backend_sched_set_external_buffer(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_buffer_t buffer, size_t offset, size_t capacity);
    // fork: bytes of the backend's compute buffer the current allocated graph uses (what the graph allocator placed there)
    GGML_API size_t ggml_backend_sched_graph_peak(ggml_backend_sched_t sched, ggml_backend_t backend);
    // fork: prefetch overlap: N >= 2 staging slots for full expert tensors uploaded on a second stream while the previous split computes (0 = off)
    GGML_API void   ggml_backend_sched_set_prefetch_experts_slots(ggml_backend_sched_t sched, int n_slots);
    GGML_API int    ggml_backend_sched_get_prefetch_experts_slots(ggml_backend_sched_t sched);
    // fork: bytes of one staging slot for the current graph (0: nothing is staged)
    GGML_API size_t ggml_backend_sched_prefetch_slot_bytes(ggml_backend_sched_t sched);
    // fork: the same for the splits of one card (0 when the card runs no staged expert matmul in the current graph)
    GGML_API size_t ggml_backend_sched_prefetch_slot_bytes_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev);
    // fork: lend staging slots of card `dev`: ranges of `buffer` from offset, capacity bytes (NULL = allocate); one call per card
    GGML_API void   ggml_backend_sched_set_prefetch_region_dev(ggml_backend_sched_t sched, ggml_backend_dev_t dev, ggml_backend_buffer_t buffer, size_t offset, size_t capacity, bool only);
    // fork: staging slots are ranges of `buffer` the host owns (offset, capacity bytes); buffer == NULL: the scheduler allocates them
    GGML_API void   ggml_backend_sched_set_prefetch_region(ggml_backend_sched_t sched, ggml_backend_buffer_t buffer, size_t offset, size_t capacity, bool only);

    // fork: time the host thread spends in a blocking call of the split loop (site 1-8, see ggml-backend.cpp); GGML_PF_STATS=1 prints them
    GGML_API void                 ggml_backend_sched_sync_stat_add(int site, long long us);
#ifdef  __cplusplus
}
#endif
