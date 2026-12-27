#pragma once
// fork: an MTP draft asked of a model without MTP layers (no draft file) cannot run. It must leave the speculative types before the target context is made:
// any type left there gives the target rollback snapshots (n_rs_seq) on every token. Inkling 2 Mini IQ3_S, no MTP layers, --spec-type draft-mtp: the draft
// context failed and the server served without it, but the target kept the snapshots: 16.0 o/s against 17.9 without the type (PC1, 2026-12-19)
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

// fork: an architecture whose MTP graph the engine cannot build yet offers no MTP draft, whatever its file holds. hy_v4_flash: the loader skips the MTP block's
// tensors and the graph builder refuses the MTP graph. Its file still listed MTP layers, so automatic mode asked for the MTP draft: the draft context was made
// three times, failed each time, and the server said "failed to create MTP context" at every start (Hy4-flash, 2026-12-24). Take the arch out here when its
// MTP graph exists.
inline bool common_spec_mtp_arch_runs_fork(const char * arch) { return !arch || std::strcmp(arch, "hy_v4_flash") != 0; }

inline bool common_spec_mtp_drop_fork(bool mtp_asked, bool has_draft_file, int64_t n_layer_nextn) {
    return mtp_asked && !has_draft_file && n_layer_nextn <= 0;
}

// fork: a draft file (-md, an MTP head too) sits in the card's pool beside the target's fixed part (non-expert weights, KV, compute: cache_need) and the
// expert cache's ring, whose floor is one layer of experts in the most chunks a layer can take. When they do not fit the free VRAM the pool cannot hold the
// ring and the server aborted at start (W10 4060 8 GB, NemoChonk Nano IQ2_M + its 3.3 GB MTP head: "the ring reserve holds less than one layer",
// 2026-12-21). Then the draft's experts stay in RAM (its step runs them on the CPU, as the target's misses do: user 2026-12-21 "make mtp head experts stay
// in ram on 8g"), and only when its other weights do not fit either does the target serve without it.
// Returns 2: the whole draft on the card, 1: its experts in RAM, 0: no draft. 0 for cache_need or vram_free: not known (no expert cache), the draft is kept.
enum { SPEC_DRAFT_DROP = 0, SPEC_DRAFT_EXPS_RAM = 1, SPEC_DRAFT_CARD = 2 };
//
// most: the largest share of the room left for the target's experts a draft may take (user 2026-12-23: "prevent load and test in obvious not worth" cases). At 70%
// accepted a round of 2, 3, 4 rows gives 1.70, 2.19, 2.53 tokens and misses at least 1.60, 2.14, 2.61 times the experts of one row (four recorded routings), so a
// draft wins next to nothing on experts that are not on a card, and it takes their room. Past starts: over half of it lost or found no room (GLM 5.3 on two 8 GB
// cards, NemoChonk Nano on the 8 GB laptop, NemoChonk Flash on one card), and so did 40% (Nano on one 8 GB card); the largest share that won was 33%. Close is not
// loaded (user 2026-12-23), so the line is 35%; under it the start check decides. 1: no such limit (--moe draft-start-check=0)
inline int common_spec_draft_room_fork(double draft_bytes, double draft_expert_bytes, double cache_need, double vram_free, double ring_min, double most = 1.0) {
    if (cache_need <= 0 || vram_free <= 0) { return SPEC_DRAFT_CARD; }
    const double room = most * (vram_free - cache_need);
    if (cache_need + draft_bytes + ring_min <= vram_free) { return draft_bytes <= room ? SPEC_DRAFT_CARD : SPEC_DRAFT_DROP; }
    const double rest = draft_bytes - draft_expert_bytes;
    if (draft_expert_bytes > 0 && cache_need + rest + ring_min <= vram_free && rest <= room) { return SPEC_DRAFT_EXPS_RAM; }
    return SPEC_DRAFT_DROP;
}

// The automatic pick's draft found no room: the first of the other drafts beside the model that has some (bytes, expert bytes: one entry a draft, the fastest measured
// first). -1: none. Qwen3.6 35B on a 6 GB card: the 0.95 GiB DSpark was refused and the 0.35 GiB MTP head beside it never tried (2026-12-27)
inline int common_spec_draft_next_fork(const std::vector<double> & bytes, const std::vector<double> & expert_bytes, double cache_need, double vram_free, double ring_min, double most) {
    for (size_t i = 0; i < bytes.size(); ++i) {
        if (common_spec_draft_room_fork(bytes[i], expert_bytes[i], cache_need, vram_free, ring_min, most) != SPEC_DRAFT_DROP) { return (int) i; }
    }
    return -1;
}

// A draft file that is not loaded takes its own types with it (first..last: the draft models' range of common_speculative_type), copying stays: ERNIE 5.5 Flash, whose
// 10.3 GiB draft was refused, also lost its copies (2026-12-27). true: some type is left, false: none, `none` stands there
template <typename T> bool common_spec_drop_drafts_fork(std::vector<T> & types, T first, T last, T none) {
    types.erase(std::remove_if(types.begin(), types.end(), [&](T t) { return (t >= first && t <= last) || t == none; }), types.end());
    if (!types.empty()) { return true; }
    types = { none };
    return false;
}
