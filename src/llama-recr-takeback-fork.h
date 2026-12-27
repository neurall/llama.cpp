#pragma once
#include <cstdint>

// fork: a pass whose graph never ran (the kernel-load guard or the pool refused it) is taken back by seq_rm, and its find_slot had already moved the replay
// counters on: rs_rep = the rows the last pass left pending (to replay in this pass), rs_pend = this pass's own tokens. Its graph never wrote those rows, so
// the retry's find_slot replayed rows nobody wrote (NaN out of GATED_DELTA_NET: NemoChonk Flash with its MTP head, 2026-12-21, the 1-token pass after
// drafting turned off, run again after "CUDA out of memory ... the call is taken back") and dropped the rows still pending from before.
// The take-back restores the pending rows the refused pass was to replay; no rollback into them (rs_max 0), the retry's find_slot sets it again.
inline void llama_recr_take_back_fork(uint32_t & rs_pend, uint32_t & rs_max, uint32_t rs_rep) {
    rs_pend = rs_rep;
    rs_max  = 0;
}

// a pass that needs none of the undo data: longer than a rollback can take back (it stays pending for nobody), nothing pending before it, and every state in its
// own cell. Its graph drops the reads and writes of the pending rows: about 6 launches a layer, which took a 512-token pass over two cards past the 1024
// launches a stream queues, and the host blocked on one card while the other waited 22 ms a pass (Qwen3.8 27B with copying, 2280 against 2540 i/s)
// one: a single token is such a pass too: find_slot never leaves it pending, so its graph replayed an empty list and stored inputs nobody reads. Answer rounds
// without a copy took 7.8 ms against 6.7-6.9 ms with copying off (Qwen4 35B, 2026-12-27)
inline bool llama_rs_plain_pass_fork(bool in_place, uint32_t n_seq_tokens, uint32_t n_rs_seq, uint32_t n_rep_max, bool one) {
    return in_place && (n_seq_tokens > n_rs_seq + 1 || (one && n_seq_tokens == 1)) && n_rep_max == 0;
}
