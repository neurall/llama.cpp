#pragma once
// fork: an MTP draft asked of a model without MTP layers (no draft file) cannot run. It must leave the speculative types before the target context is made:
// any type left there gives the target rollback snapshots (n_rs_seq) on every token. Inkling 2 Mini IQ3_S, no MTP layers, --spec-type draft-mtp: the draft
// context failed and the server served without it, but the target kept the snapshots: 16.0 o/s against 17.9 without the type (PC1, 2026-12-19)
#include <cstdint>

inline bool common_spec_mtp_drop_fork(bool mtp_asked, bool has_draft_file, int64_t n_layer_nextn) {
    return mtp_asked && !has_draft_file && n_layer_nextn <= 0;
}

// fork: a draft file (-md, an MTP head too) sits in the card's pool beside the target's fixed part (non-expert weights, KV, compute: cache_need) and the
// expert cache's ring, whose floor is one layer of experts in the most chunks a layer can take. When the three do not fit the free VRAM the pool cannot hold
// the ring and the server aborted at start (W10 4060 8 GB, NemoChonk Nano IQ2_M + its 3.3 GB MTP head: "the ring reserve holds less than one layer",
// 2026-12-21). The draft gives way instead: the target serves without it. 0 for cache_need or vram_free: not known (no expert cache), the draft is kept.
inline bool common_spec_draft_room_fork(double draft_bytes, double cache_need, double vram_free, double ring_min) {
    return cache_need <= 0 || vram_free <= 0 || cache_need + draft_bytes + ring_min <= vram_free;
}
