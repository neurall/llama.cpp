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
