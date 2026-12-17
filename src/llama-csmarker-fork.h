#pragma once
// fork: what a cstream split's layer marker ("ffn_moe_cs_slots-<il>[-s<shadow>]") means for the wait on that layer's uploads (hardening 13, 2026-12-17).
// A marker that does not match the cache is a miss: the split's compute must wait for every pending upload of its card (fail closed), never skip the wait as
// before. Test: tests/test-splithead-fork.cpp.
#include <cstddef>

enum cs_marker_verdict {
    CS_MARKER_LAYER,        // the layer's own entry: wait for its uploads
    CS_MARKER_SHADOW,       // a shadow of the layer (another card's part, a further chunk): wait for the shadow's uploads
    CS_MARKER_NOT_STREAMED, // a layer the stream does not serve: its matmuls read no streamed block, nothing to wait for
    CS_MARKER_MISS,         // the marker names no layer or no shadow of it: wait for everything pending
};

// il: the marker's layer; n_il: size of the layer -> entry map; entry: that map's value for il (-1: not streamed); shadow: the marker's shadow index or -1;
// n_shadows: shadows built; shadow_il: the layer of shadow `shadow` (ignored when out of range)
static inline cs_marker_verdict cs_marker_check(int il, size_t n_il, int entry, int shadow, size_t n_shadows, int shadow_il) {
    if (il < 0 || (size_t) il >= n_il) {
        return CS_MARKER_MISS;
    }
    if (entry < 0) {
        return CS_MARKER_NOT_STREAMED;
    }
    if (shadow < 0) {
        return CS_MARKER_LAYER;
    }
    return (size_t) shadow < n_shadows && shadow_il == il ? CS_MARKER_SHADOW : CS_MARKER_MISS;
}
