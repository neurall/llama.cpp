#pragma once
// fork: what each GPU did in the graph that a scheduler measured last, from stamps in its stream (ggml/src/ggml-backend.cpp, ggml_sched_card_stat: the same fields)
#include "ggml-backend.h"

#include <cstdint>

extern "C" {
    struct sched_card_stat { ggml_backend_t backend; int64_t dense_us, moe_us, first_us, last_us; int n_dense, n_moe; int64_t wait_dense_us, wait_moe_us, max_wait_us;
                             int64_t up_wait_us, xwait_us, host_us, link_us; };
    // returns the number of GPUs, 0: nothing was measured. gen: counts the measured graphs
    GGML_API int  ggml_backend_sched_card_stats(struct sched_card_stat * out, int cap, long * gen);
    GGML_API int  ggml_backend_sched_card_dense_fork(ggml_backend_t backend, int64_t * out, int cap);   // a card's dense us layer by layer, of the measurement summed last
    GGML_API void ggml_backend_sched_card_stats_all(bool on); // every graph on several GPUs is measured from now on
}
