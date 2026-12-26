#pragma once
// fork: a sequence's state taken between two passes of a running prompt call (llama_state_mark_fork, llama-context.cpp). The host's part (which cells hold what) is written at
// once; the tensors' copies go into each card's queue behind the pass before and in front of the pass after, so nobody waits. The place is pinned RAM: into other RAM the copy
// would wait for the card. A tensor's rows at one distance are one copy: in the pool all layers' rows of a cell lie together, so each cell is a piece of its own, and a copy
// each was 159666 copies and 33.5 s of the host in the middle of Muse Glimmer 30B's prompt (78 tensors x 2047 window cells, 2026-12-26). Test: tests/test-io-queued-fork.cpp
#include "llama-io.h"
#include "../ggml/src/ggml-run2d-fork.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

class llama_io_write_queued : public llama_io_write_i {
public:
    llama_io_write_queued(uint8_t * p, size_t len) : base(p), left(len) {}
    void write(const void * src, size_t size) override { memcpy(base + take(size), src, size); }
    void write_tensor(ggml_tensor * t, size_t offset, size_t size) override {
        to.push_back(take(size));
        tensors.push_back(t); from.push_back(offset); sizes.push_back(size);
    }
    size_t n_bytes() override { return done; }
    size_t n_pieces() const { return tensors.size(); }
    // copy(tensor, destination, offset, size, n, distance in the tensor, distance at the destination) for every run of rows; their number
    template <typename F> size_t queue(F copy) const {
        size_t n = 0;
        for (size_t i = 0, k = 0; i < tensors.size(); i += k, ++n) {
            size_t st = 0, sd = 0;
            k = ggml_backend_tensor_run_2d(tensors.data(), from.data(), sizes.data(), to.data(), i, tensors.size(), &st, &sd);
            copy(tensors[i], base + to[i], from[i], sizes[i], k, st, sd);
        }
        return n;
    }
private:
    size_t take(size_t size) {
        if (size > left) { throw std::runtime_error("the state grew past its place"); }
        const size_t at = done;
        left -= size; done += size;
        return at;
    }
    uint8_t * base;
    size_t left, done = 0;
    std::vector<const ggml_tensor *> tensors;
    std::vector<size_t> from, sizes, to;
};
