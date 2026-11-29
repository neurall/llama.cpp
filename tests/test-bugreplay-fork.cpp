// Replay of the known bad splits/passes/paths (fork/docs/bug-log.md and the server logs it cites) against the pool-always code. Pure, no GPU, no model.
// build: cmake --build <dir> --target test-bugreplay-fork;  run: ctest -R test-bugreplay-fork
// A KNOWN FAIL case is printed and not counted: it starts passing when the planner strikes the per-layer host step for a pass with nothing off its card.
#include "../common/moe-place-fork.h"
#include "../src/llama-estimate-fork.h"
#include "../src/llama-hostsync-fork.h"
#include "../src/llama-rls-fork.h"

#include <cstdio>

static int n_failed = 0;
static void check(const char * what, bool ok) {
    printf("  %-110s %s\n", what, ok ? "OK" : "FAILED");
    if (!ok) { n_failed++; }
}

int main() {
    const double GiB = 1073741824.0;
    // placement. Release b16903 placed Qwen3.6 (11.4 GiB, 2 x 3090 46.6 GiB free) "fits VRAM (stock)": a static context, no pool (bug-log: MoE model that fits the VRAM placed stock)
    check("Qwen3.6 fits 2 x 3090: the cache, the pool always", moe_place_pick(2, false, "", true, 4.0 * GiB, 46.6 * GiB).cache);
    // Inkling 2 Mini (merged gate_up): stock until the cache split it in place (0db36b5fbb, 2026-11-25, ran stock); now cacheable, the pool always
    const bool ink = moe_cache_holds_tensor("blk.0.ffn_gate_up_exps.weight");
    check("Inkling 2 Mini merged gate_up: a layer the cache holds", ink);
    check("Inkling 2 Mini merged gate_up, automatic: the cache, the pool always", moe_place_pick(2, false, "", ink, 4.0 * GiB, 46.6 * GiB).cache);
    check("Inkling 2 Mini merged gate_up, --moe on: the cache", moe_place_pick(2, false, "cache", ink, 4.0 * GiB, 46.6 * GiB).cache);
    check("Inkling 2 Mini merged gate_up past the VRAM (14.7 GiB, one 8 GB 4060, 6.9 free): the cache", moe_place_pick(1, false, "", ink, 2.0 * GiB, 6.9 * GiB, false).cache);
    check("no layer the cache holds, fits the VRAM: stock, also with --moe on", !moe_place_pick(2, false, "", false, 4.0 * GiB, 46.6 * GiB).cache &&
          !moe_place_pick(2, false, "cache", false, 4.0 * GiB, 46.6 * GiB).cache);
    check("GLM 3.0-bit one 3090 10.9 GiB free: the cache cannot fit, stock", !moe_place_pick(1, false, "", true, 14.0 * GiB, 10.9 * GiB).cache);
    check("shared-RAM iGPU (780M): stock", !moe_place_pick(1, true, "", true, 4.0 * GiB, 20.0 * GiB).cache);
    check("--moe off: stock", !moe_place_pick(2, false, "stock", true, 4.0 * GiB, 46.6 * GiB).cache);
    check("no GPU: stock", !moe_place_pick(0, false, "", true, 4.0 * GiB, 0).cache);

    // cards. Qwen3.6, 2 x 3090, no pipeline on the cache path, one card's prompt time unknown (pool_always_fits-fd-12k-default.server.log line 18): one card
    // (fpdiag day: one card 6833/7053 i/s against -ts 1,1 6658/6885)
    {
        moe_cards_in q;
        q.pipe = false; q.p1 = -1; q.link_gbs = 26.6; q.act_bytes = 8192; q.res_ms = -1; q.pass_tokens = 4096; q.passes_per_call = 2; q.bounds = 1;
        q.layer_exp_bytes = 226.5e6; q.used_share = 8.0 / 256;
        check("Qwen3.6 2 x 3090, pipeline off, nothing measured, 6000 + 600: one card", moe_cards_estimate(q, 6000, 600).one);
    }

    // pass count / report (INV fix 240abd51a1): Qwen3.6 12k 2026-11-26 (runs.db 36155-36158), the planner said 1 pass of 6912, the context ran 2 of 3456
    {
        const double U = 164e3;
        const rls_plan plan{ 6912, 1, 6912, U };
        const rls_plan q = rls_plan_ran(plan, { 6912, 2, 3456, 2 * U }, 6912);
        check("Qwen3.6 6912: decision line passes=2 pass_tokens=3456 (the passes that ran)", q.P == 2 && q.ub == 3456);
        check("Qwen3.6 6912: no INV phi at the report", !rls_report_phi_off(3456.0, 6912.0 / q.P, 0, true));
        check("Qwen3.6 6912: the old rule (the planner's count) reads INV phi", rls_report_phi_off(3456.0, 6912.0 / plan.P, 0, true));
        // K3 2026-11-15 (split_ab-k3-1pass.server.log): the KV retry cut 2436 to 1824 + 612
        const rls_plan k = rls_plan_ran({ 2436, 1, 2436, 20.5e6 }, { 2436, 2, 1824, 41e6 }, 2436);
        check("K3 2436 cut to 1824 + 612: passes=2 pass_tokens=1824", k.P == 2 && k.ub == 1824);
        // GLM two Vulkan cards 2026-11-16: 6 passes ran as planned
        check("GLM 9472 in 6 passes: unchanged, 6", rls_plan_ran({ 9472, 6, 1536, 6 * U }, { 9472, 6, 1664, 6 * U }, 9472).P == 6);
    }

    // host syncs. Qwen3.6 12k, pipe_first_wait-fpw-12k-pipe.server.log call 2: PP_CHAIN, 40 layers, 2 passes of 3414, nothing off the card, 78 waits over 1 ms logged
    {
        const pp_sync_plan s = pp_host_syncs(PP_CHAIN, 40, 2, 3414, 0);
        check("call 2 (prompt chain, 40 layers, 2 passes, 0 off card): flagged, 80 syncs >= the 78 logged waits", s.flag && s.syncs == 80 && s.syncs >= 78 && !s.why.empty());
        check("13740-token stream pass, 0 off card: no flag", !pp_host_syncs(PP_RING, 40, 1, 13740, 0).flag);
        check("4-token chain tail: no flag (the chains are the rule under 32 tokens)", !pp_host_syncs(PP_CHAIN, 40, 1, 4, 0).flag);
        check("2-token warmup decode chain with 10240 off the card: no flag", !pp_host_syncs(PP_DEC, 40, 1, 2, 10240).flag);
    }

    // KNOWN FAILURE: the planner, fed call 2's plan line (n 6828, xo 256, chain_sw true, busy false), picks the prompt chain; every arm unknown (rls_known needs n > 1)
    {
        double mu[PP_PATHS], var[PP_PATHS], sd[PP_PATHS];
        bool ok[PP_PATHS], known[PP_PATHS], tonly[PP_PATHS], kn[PP_PATHS];
        int runs[PP_PATHS];
        for (int p = 0; p < PP_PATHS; ++p) { mu[p] = 3516.0; sd[p] = 3317.0; ok[p] = true; kn[p] = false; runs[p] = 0; }
        mu[PP_RING] = 3470; sd[PP_RING] = 3313; mu[PP_MIX] = 3306; sd[PP_MIX] = 3309; mu[PP_CHAIN] = 3306; sd[PP_CHAIN] = 3309;
        mu[PP_DEC] = 6611; sd[PP_DEC] = 4684; mu[PP_LP] = 6624; sd[PP_LP] = 382; ok[PP_DENSE] = false;
        for (int p = 0; p < PP_PATHS; ++p) { var[p] = sd[p] * sd[p]; }
        pp_path_rules(6828, 256, true, false, mu, runs, kn, ok, known, tonly);
        const pp_pick_out o = pp_pick(mu, var, ok, known, tonly, 1.0, nullptr);
        const pp_sync_plan s = pp_host_syncs(o.pick, 40, 2, 3414, 0);
        printf("  planner pick %d (%s), host syncs %d, flag %d\n", o.pick, o.why, s.syncs, (int) s.flag);
        if (s.flag) { printf("  KNOWN FAIL: the planner picks a path with a per-layer host step for a pass with nothing off its card (%s)\n", s.why.c_str()); }
        else        { printf("  KNOWN FAIL now passes: remove the marker and count it\n"); }
    }

    printf("test-bugreplay-fork: %s\n", n_failed ? "FAILED" : "ok");
    return n_failed ? 1 : 0;
}
