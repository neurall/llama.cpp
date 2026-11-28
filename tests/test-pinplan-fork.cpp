// fork: which expert tensors the loader leaves to the RAM pool (src/llama-pinplan-fork.h): a fused gate_up tensor that fits the pin budget is pinned, so
// the expert cache can split it in place; every other expert tensor of a model past the budget goes to the pool
#include "../src/llama-pinplan-fork.h"
#include <cstdio>
static int bad = 0;
static void check(bool ok, const char * what) { printf("  %-80s %s\n", what, ok ? "OK" : "FAILED"); bad += !ok; }
int main() {
    check(pin_plan_fork_pool_tensor("blk.3.ffn_down_exps.weight", true, true), "an expert tensor goes to the pool even when it fits");
    check(!pin_plan_fork_pool_tensor("blk.3.ffn_gate_up_exps.weight", true, true), "a fused gate_up tensor that fits is pinned: the cache splits it in place");
    check(pin_plan_fork_pool_tensor("blk.3.ffn_gate_up_exps.weight", true, false), "a fused gate_up tensor over the budget goes to the pool");
    check(!pin_plan_fork_pool_tensor("blk.3.attn_q.weight", true, true) && !pin_plan_fork_pool_tensor("blk.3.ffn_down_exps.weight", false, false),
          "no pool for a non-expert tensor, nor with the pool off (or a model within the budget)");
    printf("test-pinplan-fork: %s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
