#pragma once
// fork: after a CUDA out-of-memory inside a decode call, is the call taken back and run again (llama_context::decode)?
//   inst        the error carries no byte count: not an allocation the pool could not make, but a CUDA graph that could not be instantiated or CUDA's own memory
//   own         ... CUDA's own memory (a kernel loaded on its first use, cuBLAS, a CUDA graph): fit < 0
//   room        ... and CUDA's room at the pool's tail could grow for it
//   shrink      ... it could not, but the call is big enough to run in smaller passes
//   guard       the CUDA backend's kernel-load guard stopped the graph before it ran or loaded anything (fit -2): a precaution, not a failure
//   splittable  an allocation the pool could not make: the call is bigger than the smallest pass
// The guard trips when the card has less free than a kernel's code may need, at most 4 times in a row; then it lets the graph run (every kernel may be
// loaded already). With the room at its most the call was not run again: the request failed at the first trip ("Compute error"), where the same graph
// had run a moment later. A guard trip is always run again; the guard's own count ends it.
// (Qwen3.8 Flash Next with an MTP draft, a 3-token verify call, GGML_CUDA_LOAD_GUARD_TEST=3, 2026-11-28.)  test: tests/test-oomretry-fork.cpp
// Smaller passes after CUDA's own memory ran out with its room at its most: only for a real failure. A guard trip is not one: the kernel's code needs the
// same few MiB at any pass size, and the lower tokens x cells ceiling stayed for the rest of the start (Qwen3.6 16k, a 157-token call at 288 cells: every
// later call ran in passes of 32-64 tokens, the decode chain 458 ms against 289 in one pass, 2026-12-15).
static inline bool oom_shrinks_pass_fork(bool own, bool room, bool guard, bool splittable) { return own && !room && !guard && splittable; }
static inline bool oom_take_back_fork(bool inst, bool own, bool room, bool shrink, bool guard, bool splittable) {
    if (!inst) { return splittable; }
    return !own || room || shrink || guard;
}
