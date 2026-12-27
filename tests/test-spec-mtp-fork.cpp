// common/spec-mtp-fork.h: when an asked MTP draft leaves the speculative types before the target context is made
#undef NDEBUG   // a release build keeps the asserts
#include "../common/spec-mtp-fork.h"
#include <cassert>
#include <cstdio>

int main() {
    assert( common_spec_mtp_drop_fork(true,  false, 0));   // Inkling 2 Mini: no MTP layers, no draft file: dropped
    assert(!common_spec_mtp_drop_fork(true,  false, 1));   // Qwen3.8 / MiMo: own MTP layers: kept
    assert(!common_spec_mtp_drop_fork(true,  true,  0));   // a draft file runs as the MTP draft: kept
    assert(!common_spec_mtp_drop_fork(false, false, 0));   // MTP not asked: nothing to drop
    assert(!common_spec_mtp_arch_runs_fork("hy_v4_flash"));   // Hy4-flash: the engine has no MTP graph for it: its MTP layers are no draft
    assert( common_spec_mtp_arch_runs_fork("qwen35"));        // an architecture with its MTP graph
    assert( common_spec_mtp_arch_runs_fork(nullptr));
    // draft room: W10 4060, NemoChonk Nano IQ2_M: fixed part 5.8 GiB, free 6.9 GiB, MTP head 3.3 GiB (2.9 of it experts): the ring got 216 MiB and the start aborted
    const double G = 1073741824.0;
    assert(common_spec_draft_room_fork(3.3 * G, 2.9 * G, 5.8 * G, 6.9 * G, 0.1 * G) == SPEC_DRAFT_EXPS_RAM);   // its experts stay in RAM
    assert(common_spec_draft_room_fork(3.3 * G, 2.9 * G, 5.8 * G, 22.0 * G, 0.1 * G) == SPEC_DRAFT_CARD);     // a 24 GB card keeps it whole
    assert(common_spec_draft_room_fork(3.3 * G, 2.9 * G, 0.0, 6.9 * G, 0.1 * G) == SPEC_DRAFT_CARD);          // no expert cache: not judged here
    assert(common_spec_draft_room_fork(3.3 * G, 0.0, 5.8 * G, 6.9 * G, 0.1 * G) == SPEC_DRAFT_DROP);         // a dense draft that does not fit: none
    // over 35% of the experts' room: not loaded
    assert(common_spec_draft_room_fork(3.3 * G, 2.4 * G, 5.8 * G, 8.0 * G, 0.1 * G, 0.35) == SPEC_DRAFT_DROP);      // Nano on one 8 GB card: 0.9 of 2.2 GiB, lost
    assert(common_spec_draft_room_fork(4.6 * G, 0.0, 11.0 * G, 16.0 * G, 0.1 * G, 0.35) == SPEC_DRAFT_DROP);        // GLM 5.3 on two 8 GB cards
    assert(common_spec_draft_room_fork(3.3 * G, 2.4 * G, 5.8 * G, 6.9 * G, 0.1 * G, 0.35) == SPEC_DRAFT_DROP);      // Nano on the 8 GB laptop: 0.9 of 1.1 GiB
    assert(common_spec_draft_room_fork(3.3 * G, 2.4 * G, 6.1 * G, 16.0 * G, 0.1 * G, 0.35) == SPEC_DRAFT_CARD);     // Nano on two 8 GB cards: wins
    assert(common_spec_draft_room_fork(8.8 * G, 7.0 * G, 12.2 * G, 46.6 * G, 0.1 * G, 0.35) == SPEC_DRAFT_CARD);    // NemoChonk Flash on two cards: wins
    assert(common_spec_draft_room_fork(8.8 * G, 7.0 * G, 12.2 * G, 23.3 * G, 0.1 * G, 0.35) == SPEC_DRAFT_DROP && common_spec_draft_room_fork(8.8 * G, 7.0 * G, 12.2 * G, 23.3 * G, 0.1 * G) == SPEC_DRAFT_CARD);
    assert(common_spec_draft_room_fork(3.3 * G, 1.0 * G, 5.8 * G, 6.9 * G, 0.1 * G) == SPEC_DRAFT_DROP);     // 2.3 GiB left on the card is still too much
    // a refused draft leaves copying on (0 none, 1..7 drafts, 11 copies)
    std::vector<int> both = { 5, 11 }, alone = { 5 };
    assert( common_spec_drop_drafts_fork(both,  1, 7, 0) && both  == std::vector<int>{ 11 });
    assert(!common_spec_drop_drafts_fork(alone, 1, 7, 0) && alone == std::vector<int>{ 0 });
    // Qwen3.6 35B on a 6 GB card (2026-12-27): the 0.95 GiB DSpark is refused, the 0.35 GiB MTP head beside it has room; nothing fits: no draft
    assert(common_spec_draft_room_fork(0.95 * G, 0.5 * G, 3.7 * G, 6.0 * G, 0.03 * G, 0.35) == SPEC_DRAFT_DROP);
    assert(common_spec_draft_next_fork({ 0.95 * G, 0.35 * G }, { 0.5 * G, 0.0 }, 3.7 * G, 6.0 * G, 0.03 * G, 0.35) == 1);
    assert(common_spec_draft_next_fork({ 0.95 * G }, { 0.5 * G }, 3.7 * G, 6.0 * G, 0.03 * G, 0.35) == -1);
    assert(common_spec_draft_next_fork({}, {}, 3.7 * G, 6.0 * G, 0.03 * G, 0.35) == -1);
    printf("test-spec-mtp-fork: ok\n");
    return 0;
}
