#pragma once
// fork: a split's identity must not depend on where a backend's graph_optimize put its nodes. The scheduler and the cstream hook named a split by its first
// node; a CUDA reorder moved another node in front, the hook found no marker, queued no wait for the layer's expert uploads, and the matmul read blocks still
// being uploaded (NaN logits, Qwen3.8 at 8 GB, release b18685, 2026-12-17). Test: tests/test-splithead-fork.cpp.
#include "ggml.h"

#include <cstring>

// Put `head` (the node the split was cut at) back at nodes[0], the others keep their order. Legal for any dependency-keeping reorder: the cut node was first,
// so nothing in the split comes before it. Returns 1 when it had moved, 0 when it is first already (or there is no head), -1 when it is not in the split.
static inline int ggml_split_keep_head_fork(struct ggml_tensor ** nodes, int n_nodes, struct ggml_tensor * head) {
    if (head == NULL || n_nodes <= 0 || nodes[0] == head) {
        return 0;
    }
    int k = 1;
    while (k < n_nodes && nodes[k] != head) {
        ++k;
    }
    if (k == n_nodes) {
        return -1;
    }
    for (; k > 0; --k) {
        nodes[k] = nodes[k - 1];
    }
    nodes[0] = head;
    return 1;
}

// A marker name is `prefix` then "<n>" or "<n>-s<m>" and nothing else: a node derived from a marker ("... (view)", "... (reshaped)") may sit in another split
// and must not make that split look like the marker's.
static inline bool ggml_split_marker_name_fork(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) {
        return false;
    }
    const char * p = name + n;
    for (int part = 0; part < 2; ++part) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        while (*p >= '0' && *p <= '9') {
            ++p;
        }
        if (*p == '\0') {
            return true;
        }
        if (part == 1 || p[0] != '-' || p[1] != 's') {
            return false;
        }
        p += 2;
    }
    return false;
}

// The first node of a split named as a marker of `prefix` (ggml_split_marker_name_fork), wherever it sits in the split; NULL when none. The cstream hook
// finds its layer marker with it.
static inline struct ggml_tensor * ggml_split_marker_fork(struct ggml_cgraph * g, const char * prefix) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        struct ggml_tensor * t = ggml_graph_node(g, i);
        if (ggml_split_marker_name_fork(ggml_get_name(t), prefix)) {
            return t;
        }
    }
    return NULL;
}
