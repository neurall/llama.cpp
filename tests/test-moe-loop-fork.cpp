// fork: one expert-cache layer per expert tensor (src/llama-moe-loop-fork.h). The inkling2_loop shape: 24 physical layers, the core [6, 18) run 3 times, slots
// 24..47 share layers 6..17's tensors. Every slot must find the first slot of its tensor as its owner, every owner its run count, and a model without a loop
// one cache layer per slot.
#include "../src/llama-moe-loop-fork.h"

#include <cstdio>
#include <set>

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
    // the path of a run: decode and a layer's own slot read the cache; a later run in a prompt pass reads the layer's blocks (the old rule: the plain path),
    // in a stream pass it streams into a shadow entry of its own (pool-v2: plain); --moe loop-plain=1 gives the old rule back
    //                                  later  prompt stream plain  pool-v2
    bad += llama_moe_loop_path_of_fork(false, true,  true,  false, false) != LOOP_PATH_CACHE;        // the first run: the layer's own entry
    bad += llama_moe_loop_path_of_fork(true,  false, false, false, false) != LOOP_PATH_CACHE;        // decode
    bad += llama_moe_loop_path_of_fork(true,  false, false, true,  false) != LOOP_PATH_CACHE;        // decode with loop-plain: as before
    bad += llama_moe_loop_path_of_fork(true,  true,  false, false, false) != LOOP_PATH_CACHE;        // a prompt chain pass (18 tokens): the blocks (old rule: plain)
    bad += llama_moe_loop_path_of_fork(true,  true,  false, true,  false) != LOOP_PATH_PLAIN;        // the same with loop-plain=1
    bad += llama_moe_loop_path_of_fork(true,  true,  true,  false, false) != LOOP_PATH_RUN_SHADOW;   // a stream pass (12k): a shadow entry per run (was plain)
    bad += llama_moe_loop_path_of_fork(true,  false, true,  false, false) != LOOP_PATH_RUN_SHADOW;   // the start-up measure of the stream
    bad += llama_moe_loop_path_of_fork(true,  true,  true,  true,  false) != LOOP_PATH_PLAIN;        // a stream pass with loop-plain=1
    bad += llama_moe_loop_path_of_fork(true,  true,  true,  false, true)  != LOOP_PATH_PLAIN;        // a stream pass on pool-v2
    // the shadow keys: the layer's own slot keeps the old key (link + chunk << 8); a run's keys differ from every other key
    std::set<int> keys;
    int n_keys = 0;
    for (int run = -1; run < 48; ++run) {
        for (int link = 0; link < 4; ++link) {
            for (int chunk = 0; chunk < 16; ++chunk) {
                const int k = cs_shadow_key_fork(link, chunk, run);
                if (run < 0) { bad += k != link + (chunk << 8); }
                keys.insert(k); n_keys++;
            }
        }
    }
    bad += (int) keys.size() != n_keys;
    printf("test-moe-loop-fork: %d bad\n", bad);
    return bad == 0 ? 0 : 1;
}
