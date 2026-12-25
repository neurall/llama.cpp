#pragma once
// fork: when a context on the joint device (-sm tensor: every matrix cut over the cards) may run its last graph again. Pure; tests/test-bugreplay-fork.cpp.
//
// The joint device keeps a graph tensor's per-card tensors in the buffer the tensor is in, in two tables that take turns (ggml-backend-meta.cpp,
// stc_compute): an allocation fills the table the last built graph left free, building a graph empties the other one. That holds one graph at a time. A
// target and its draft (an MTP head) share the KV buffer, and here each has its own scheduler and runs its graph again as long as its shape stays. So after
// the other context allocated a graph, this one's KV views are in a table that is emptied and filled again: a graph the joint device builds again without
// its allocation finds no per-card tensor for them (GGML_ASSERT(bcj.nodes[i]): Gemma 4 31B and Qwen3.8 27B with their drafts, rows 56632-34 and 56643-45
// of 2026-12-25: the draft's second one-row call after a target call), and one it does not build again reads per-card tensors a later allocation wrote over.
//
// The rule: a graph on the joint device is run again only while no context on that device has allocated a graph since this one was allocated.
// seq: the count of graph allocations of the contexts on the joint device, built: its value at this graph's own allocation.
#include <cstdint>

static inline bool joint_graph_reusable(bool joint, uint64_t built, uint64_t seq) { return !joint || built == seq; }
