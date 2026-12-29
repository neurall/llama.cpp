// fork: which expert tensors the loader leaves to the RAM pool (src/llama-pinplan-fork.h): a fused gate_up tensor that fits the pin budget is pinned, so
// the expert cache can split it in place; every other expert tensor of a model past the budget goes to the pool
#include "../src/llama-pinplan-fork.h"
#include <cstdio>
#include <string>
#include <vector>
static int bad = 0;
static void check(bool ok, const char * what) { printf("  %-80s %s\n", what, ok ? "OK" : "FAILED"); bad += !ok; }
// Inkling 2 Mini UD-IQ4_XS (/m/ink, 14.64 GiB): the host tensors in tensor order are each layer's fused gate_up and down experts (the rest is on the card, the
// token table read by rows is never pinned). the 8 GB laptop 4060 8 GB, 31 GB RAM: pin budget 8.4 GiB gave the pool 0.1 GiB (decode 11.1 o/s), 12.7 GiB gave it 4.0 (26.1 o/s)
static const size_t GU[24] = { 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 382205952, 467140608, 467140608, 382205952, 360972288 };
static const size_t DN[24] = { 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 191102976, 233570304, 233570304, 233570304, 191102976 };
static void inkling(double budget_gib) {
    std::vector<std::string> nm; std::vector<size_t> by;
    for (int l = 0; l < 24; ++l) {
        nm.push_back("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight"); by.push_back(GU[l]);
        nm.push_back("blk." + std::to_string(l) + ".ffn_down_exps.weight");    by.push_back(DN[l]);
    }
    std::vector<const char *> np; for (auto & s : nm) { np.push_back(s.c_str()); }
    const size_t G = (size_t) 1 << 30, budget = (size_t) (budget_gib * G), model = 15721776512ull;
    const pin_plan_fork_split_t s = pin_plan_fork_split(np.data(), by.data(), (int) np.size(), true, model, budget);
    printf("  Inkling, budget %.1f GiB, model %.1f GiB: loader pins %.2f GiB, pool %.2f GiB\n", budget_gib, model / (double) G, s.loader / (double) G, s.pool / (double) G);
    char what[128];
    snprintf(what, sizeof what, "budget %.1f GiB: the loader pins no expert, the pool picks by heat from the whole budget", budget_gib);
    check(s.loader == 0 && s.pool == budget, what);
}
int main() {
    check(pin_plan_fork_pool_tensor("blk.3.ffn_down_exps.weight", true, true), "an expert tensor goes to the pool even when it fits");
    check(pin_plan_fork_pool_tensor("blk.3.ffn_gate_up_exps.weight", true, true), "a fused gate_up tensor that fits goes to the pool too: the cache splits it into views of the file");
    check(pin_plan_fork_pool_tensor("blk.3.ffn_gate_up_exps.weight", true, false), "a fused gate_up tensor over the budget goes to the pool");
    check(!pin_plan_fork_pool_tensor("blk.3.attn_q.weight", true, true) && !pin_plan_fork_pool_tensor("blk.3.ffn_down_exps.weight", false, false),
          "no pool for a non-expert tensor, nor with the pool off (or a model within the budget)");
    check(!pin_plan_fork_pool_tensor("blk.3.ffn_down_exps.scale", true, true) && !pin_plan_fork_pool_tensor("blk.3.ffn_gate_up_exps.scale", true, false),
          "an expert tensor's per-expert scale stays a host tensor (its bytes are read whole at the cache's start)");
    {   // bug-log 49: the loader's freeze guard cut the RAM pool's budget too; under --moe sim-ram its RAM moved with the two-card machine's (Qwen4 8 GB: 15.6, then 14.3 GiB)
        const size_t G = (size_t) 1 << 30, phys = (size_t) (251.53 * G), keep = 24 * G, budget = (size_t) (19.3 * G);
        size_t o1 = 0, o2 = 0, o3 = 0, o4 = 0;
        const size_t c1 = pin_plan_fork_guard(budget, phys - (size_t) (211.88 * G), keep, true, &o1);
        const size_t c2 = pin_plan_fork_guard(budget, phys - (size_t) (213.25 * G), keep, true, &o2);
        check(o1 == budget && o2 == budget, "RAM pool on: the budget option is the asked one whatever the sim's hold (the pool caps itself by RAM available less the floor)");
        check(c1 < budget && c2 < c1, "the loader's own pin is still cut by the guard");
        const size_t c3 = pin_plan_fork_guard(budget, phys - (size_t) (213.25 * G), keep, false, &o3);
        check(o3 == c3 && c3 == c2, "RAM pool off (or pin-lazy): the option carries the cut, as before");
        const size_t c4 = pin_plan_fork_guard(26 * G, 32 * G, keep, true, &o4);
        check(c4 == 8 * G && o4 == 26 * G, "a 32 GiB Linux box: the loader pins up to 8 GiB, the pool is not held at 8 GiB");
        size_t o5 = 0;
        check(pin_plan_fork_guard(10 * G, 64 * G, keep, false, &o5) == 10 * G && o5 == 10 * G, "a budget under the guard: unchanged");
    }
    inkling(8.4);
    inkling(12.7);
    printf("test-pinplan-fork: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
