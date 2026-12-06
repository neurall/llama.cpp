// fork: does a bell layer's fetch of its missed experts make copies (file reads into the bell's arena or vectors)?
//
// Copies need a cap on their bytes (the commit left) and are worth fetching side by side. A miss read in place needs neither: its pointer is the RAM
// pool's block or the tensor's own host bytes. in_place(k, slice) says so for miss k's slice (0 up, 1 gate, 2 down).
// Pure: tests/test-bellfetch-fork.cpp.
#pragma once

template <typename F>
static inline bool bell_fetch_copies(int n_miss, F && in_place) {
    for (int k = 0; k < n_miss; ++k) {
        for (int sl = 0; sl < 3; ++sl) {
            if (!in_place(k, sl)) { return true; }
        }
    }
    return false;
}
