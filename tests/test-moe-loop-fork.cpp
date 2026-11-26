// fork: one expert-cache layer per expert tensor (src/llama-moe-loop-fork.h). The inkling2_loop shape: 24 physical layers, the core [6, 18) run 3 times, slots
// 24..47 share layers 6..17's tensors. Every slot must find the first slot of its tensor as its owner, every owner its run count, and a model without a loop
// one cache layer per slot.
#include "../src/llama-moe-loop-fork.h"

#include <cstdio>

int main() {
    int bad = 0;
    // the loop shape
    int t[24];
    std::vector<const void *> ups;
    for (int i = 0; i < 24; ++i) { ups.push_back(&t[i]); }
    for (int pass = 1; pass < 3; ++pass) { for (int i = 6; i < 18; ++i) { ups.push_back(&t[i]); } }
    const std::vector<int> own = expert_slot_owner_fork(ups);
    const std::vector<int> n   = expert_slot_runs_fork(own);
    for (int s = 0; s < 48; ++s) {
        const int want = s < 24 ? s : 6 + (s - 24) % 12;
        bad += own[(size_t) s] != want;
    }
    int owners = 0;
    for (int s = 0; s < 48; ++s) {
        const int want = s < 6 || (s >= 18 && s < 24) ? 1 : s < 18 ? 3 : 0;
        bad += n[(size_t) s] != want;
        owners += n[(size_t) s] > 0;
    }
    bad += owners != 24;   // 24 cache layers, not 48
    // no loop, a slot without experts (a dense layer)
    int u[4];
    const std::vector<const void *> plain = { &u[0], nullptr, &u[2], &u[3] };
    const std::vector<int> po = expert_slot_owner_fork(plain);
    bad += po[0] != 0 || po[1] != -1 || po[2] != 2 || po[3] != 3;
    const std::vector<int> pn = expert_slot_runs_fork(po);
    bad += pn[0] != 1 || pn[1] != 0 || pn[2] != 1 || pn[3] != 1;
    printf("test-moe-loop-fork: %d bad\n", bad);
    return bad == 0 ? 0 : 1;
}
