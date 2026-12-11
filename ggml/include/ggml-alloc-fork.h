#pragma once
// fork: the graph allocator's fork API (plans kept per graph shape, an external buffer, the graph peak). Kept out of ggml-alloc.h: only the
// allocator and the scheduler use these.

#include "ggml-alloc.h"

#ifdef  __cplusplus
extern "C" {
#endif

// fork: plans kept per graph shape: store after a reserve, load (true: placed as before, no planning) before planning again
GGML_API void ggml_gallocr_plan_store_fork(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids);
GGML_API bool ggml_gallocr_plan_load_fork (ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids);

// fork: place the graphs of buffer_id inside `buffer` from `offset` on, at most `capacity` bytes, instead of a buffer the allocator owns.
// The allocator's current buffer for that id is freed now; the external one is never freed, resized or marked as compute by the allocator.
// buffer == NULL: back to own buffers
// fork: bytes from the buffer start to the end of the highest tensor the allocator placed for the current graph (multi-chunk: chunk-local)
GGML_API size_t ggml_gallocr_get_graph_peak(ggml_gallocr_t galloc, int buffer_id);
GGML_API void ggml_gallocr_set_external_buffer(ggml_gallocr_t galloc, int buffer_id, ggml_backend_buffer_t buffer, size_t offset, size_t capacity);
#ifdef  __cplusplus
}
#endif
