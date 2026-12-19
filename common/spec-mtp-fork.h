#pragma once
// fork: an MTP draft asked of a model without MTP layers (no draft file) cannot run. It must leave the speculative types before the target context is made:
// any type left there gives the target rollback snapshots (n_rs_seq) on every token. Inkling 2 Mini IQ3_S, no MTP layers, --spec-type draft-mtp: the draft
// context failed and the server served without it, but the target kept the snapshots: 16.0 o/s against 17.9 without the type (PC1, 2026-12-19)
#include <cstdint>

inline bool common_spec_mtp_drop_fork(bool mtp_asked, bool has_draft_file, int64_t n_layer_nextn) {
    return mtp_asked && !has_draft_file && n_layer_nextn <= 0;
}
