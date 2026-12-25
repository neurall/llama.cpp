// Unit test of the op offload decision (src/llama-opoffload-fork.h). No GPU, no model.
// build: cmake --build <dir> --target test-opoffload-fork;  run: ctest -R test-opoffload-fork
#include "../src/llama-opoffload-fork.h"

#include <algorithm>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    const size_t MiB = 1ull << 20;
    {   // the attention of a layer runs on the card that holds its KV (GLM 5.3 Flash, simulated 8 GB card, 2026-12-25: the rule before never pinned it, and a
        // layer with its weights in RAM copied 70 MB of KV down for every answer token)
        CHECK(attn_on_kv_card_fork(true, true, true, false));     // the KV on a card that runs the op: there
        CHECK(!attn_on_kv_card_fork(true, false, true, false));   // the KV in host memory (a layer the stock placement keeps on the CPU): the scheduler's pick
        CHECK(!attn_on_kv_card_fork(true, true, false, false));   // a card without a kernel for this K-V pair: the scheduler's pick
        CHECK(!attn_on_kv_card_fork(true, true, true, true));     // a part the attention split computes on another card: left there
        CHECK(!attn_on_kv_card_fork(false, true, true, false));   // --moe attn-on-kv-card=0: as before
    }
    {   // where the rows of an attention's K are stored (DeepSeek V4 Flash, 2026-12-25: its K is a concat of two caches on the card; only views were followed,
        // so no card was found and its 21 attentions stayed on the CPU)
        ggml_tensor raw{}, csa{}, host{}, rv{}, cv{}, hv{}, cat{}, cat_view{}, mixed{}, other{};
        raw.buffer = (ggml_backend_buffer *) 0x10; csa.buffer = (ggml_backend_buffer *) 0x20; host.buffer = (ggml_backend_buffer *) 0x30;
        rv.view_src = &raw; cv.view_src = &csa; hv.view_src = &host;
        cat.op = GGML_OP_CONCAT; cat.src[0] = &rv; cat.src[1] = &cv; cat_view.view_src = &cat;
        mixed.op = GGML_OP_CONCAT; mixed.src[0] = &rv; mixed.src[1] = &hv;
        other.op = GGML_OP_MUL_MAT; other.src[0] = &rv; other.src[1] = &cv;
        const auto one_card  = [&](ggml_tensor * t) -> void * { return t == &host ? nullptr : (void *) 0x1; };
        const auto two_cards = [&](ggml_tensor * t) -> void * { return t == &raw ? (void *) 0x1 : (void *) 0x2; };
        std::vector<ggml_tensor *> made;
        CHECK(attn_rows_dev_fork(&rv, one_card, made) == (void *) 0x1 && made.empty());                              // a view of one cache: its card
        CHECK(attn_rows_dev_fork(&cat_view, one_card, made) == (void *) 0x1 && made.size() == 1 && made[0] == &cat);   // two caches of one card joined: that card, and the concat runs there
        made.clear();
        CHECK(attn_rows_dev_fork(&cat_view, two_cards, made) == nullptr);   // the caches on two cards: the scheduler's pick
        CHECK(attn_rows_dev_fork(&mixed, one_card, made) == nullptr);       // one cache in host memory: the scheduler's pick
        CHECK(attn_rows_dev_fork(&hv, one_card, made) == nullptr);          // a cache in host memory
        CHECK(attn_rows_dev_fork(&other, one_card, made) == nullptr);       // a K computed another way: the scheduler's pick
    }
    {   // a run without the expert cache (Inkling 2 Mini, 7154 MiB simulated card, 3964 MiB free): 13218152448 bytes at 8192 tokens; the graph is linear through the origin
        const size_t lt = 13218152448ull, lt2 = lt / 2, free_b = 3964 * MiB, margin = 484 * MiB;
        const uint32_t u = ub_fit_nocache_fork(lt, lt2, 8192, free_b, margin);
        const double per_tok = (double) (lt - lt2) / 4096;
        CHECK((double) lt > (double) (free_b - margin));                     // the configured size does not fit: the miss
        CHECK(u < 8192 && u >= 128 && u % 32 == 0);
        CHECK(per_tok * u <= (double) (free_b - margin));                    // the cut size fits
        CHECK(per_tok * (u + 32) > (double) (free_b - margin));              // and is the largest that does
        CHECK(ub_fit_nocache_fork(lt, lt2, 8192, 16000 * MiB, margin) == 8192);   // a card that holds it: no cut
        CHECK(ub_fit_nocache_fork(lt, lt2, 8192, 300 * MiB, margin) == 0);        // none fits
        printf("no-cache cut: 8192 -> %u\n", u);
    }
    // RTX 4060 8 GB on W10, Inkling 2 Mini 12k (2026-11-26): "graph 10147 MiB at 8192 tokens, 8356 at 4096: 6566 MiB fixed ... + 0.437 MiB a token;
    // free 5950 MiB < 8737 MiB for a 512-token pass"; Windows margin 484 MiB, KV arena fixed part 1440 MiB, 32768 B a cell
    const opoff_plan_fork p = opoff_plan_fork_calc(10147 * MiB, 8356 * MiB, 8192, 5950 * MiB, 484 * MiB, 0, 1440 * MiB, 32768);
    CHECK(p.off);
    CHECK(p.fixed / MiB > 6560 && p.fixed / MiB < 6570);
    CHECK(p.per_tok / MiB > 0.43 && p.per_tok / MiB < 0.44);
    CHECK(p.need / MiB > 8940 && p.need / MiB < 9010);   // + the KV of 8192 cells beside the 512-token pass
    // without op offload the pass takes at most half of what the margins leave: at 8192 tokens the KV got 10240 cells and the 18642-token prompt failed
    CHECK(p.ubatch >= 512 && p.ubatch < 8192 && p.ubatch % 32 == 0);
    CHECK((double) p.ubatch * p.per_tok <= p.left / 2 + p.per_tok * 32);
    // the same graph on a 24 GB card keeps op offload and its micro-batch
    const opoff_plan_fork big = opoff_plan_fork_calc(10147 * MiB, 8356 * MiB, 8192, 22000 * MiB, 384 * MiB, 0, 1440 * MiB, 32768);
    CHECK(!big.off && big.ubatch == 0);
    // a graph that grows with tokens alone (no fixed part) on a card it fits: kept
    const opoff_plan_fork lin = opoff_plan_fork_calc(4096 * MiB, 2048 * MiB, 8192, 5950 * MiB, 484 * MiB, 0, 1440 * MiB, 32768);
    CHECK(!lin.off && lin.fixed / MiB < 1);
    // nothing left beside the margins: the smallest pass, never 0
    const opoff_plan_fork none = opoff_plan_fork_calc(10147 * MiB, 8356 * MiB, 8192, 1500 * MiB, 484 * MiB, 0, 1440 * MiB, 32768);
    CHECK(none.off && none.ubatch == 512);
    // a second measure that did not shrink (lt2 >= lt): no decision
    CHECK(!opoff_plan_fork_calc(4096 * MiB, 4096 * MiB, 8192, 100 * MiB, 484 * MiB, 0, 0, 0).off);
    // W10 retry 2026-11-27: the 512-token try ("graph 7081 MiB at 544 tokens, 6887 at 272: 6692 MiB fixed") must still be checked and refused
    CHECK(opoff_check_due_fork(true, 48, 512));          // the old rule (n_tokens > 512) skipped it: every request then failed with "Compute error"
    CHECK(!opoff_check_due_fork(true, 0, 512));          // a CPU run keeps the old way
    CHECK(!opoff_check_due_fork(false, 48, 512));        // no op offload: nothing to check
    CHECK(opoff_check_due_fork(false, 48, 8192));
    CHECK(opoff_plan_fork_calc(7040 * MiB, 6886 * MiB, 512, 5950 * MiB, 484 * MiB, 0, 1440 * MiB, 32768).off);
    // a 256-token pass that fits is not refused for what a 512-token pass would need
    CHECK(!opoff_plan_fork_calc(4000 * MiB, 3944 * MiB, 256, 5990 * MiB, 484 * MiB, 0, 1440 * MiB, 32768).off);
    // W10 --no-op-offload 2026-11-27: "free 5950 MiB, margin 3212 (KV fixed 2728, 0.031 MiB a cell), graph 7205 MiB at 16384 -> 5792": KV got 4608 cells
    const double g = 7205.0 * MiB / 16384;
    const uint32_t full = ub_cut_fork(5950 * MiB, 3212 * MiB, g, 32768, 16384, false);
    CHECK(full >= 5700 && full <= 5800);                  // the old cut: the 12k prompt did not fit the KV
    const uint32_t half = ub_cut_fork(5950 * MiB, 3212 * MiB, g, 32768, 16384, true);
    CHECK(half >= 512 && half < full);
    CHECK((5950.0 - 3212) * MiB - half * g >= 12846.0 * 32768);   // the KV holds the 12846-token prompt beside that pass
    CHECK(ub_cut_fork(3000 * MiB, 3212 * MiB, g, 32768, 16384, true) == 0);
    // card sweep 16 / 12 / 11 / 8 GB (user 2026-11-27), Inkling 2 Mini on W10's measured shape: graph 10147 MiB at 8192 tokens, 8356 at 4096 with op
    // offload (6566 MiB fixed + 0.437 a token), 0.44 a token without; free = card - 2238 MiB (the 4060: 8188 total, 5950 free); margin 484, KV fixed
    // 1440, 32768 B a cell. Each card either exits at start (default: op offload kept no room) or runs a pass of 512+ tokens whose KV holds a prompt
    // of the configured micro-batch beside it. The old cut (graph bytes / tokens) gave 12 GB a 6368-token pass and the KV nothing (PC1 sim, KV 0 MiB).
    for (int gb : { 16, 12, 11, 8 }) {
        const double free_m = gb * 1024.0 - 4 - 2238, margin_m = 484 + 1440, cell_m = 32768.0 / MiB;
        for (bool noop : { false, true }) {
            const opoff_plan_fork pl = opoff_plan_fork_calc(10147 * MiB, 8356 * MiB, 8192, (size_t) (free_m * MiB), 484 * MiB, 0, 1440 * MiB, 32768);
            if (!noop && pl.off) { printf("  %2d GB default: exits at start (op offload's copies leave no room)\n", gb); continue; }
            const double fixed_m = noop ? 0 : pl.fixed / MiB, tok_m = noop ? 0.44 : pl.per_tok / MiB;
            uint32_t u = noop ? ub_cut_fork((size_t) (free_m * MiB), (size_t) (margin_m * MiB), tok_m * MiB, 32768, 8192, true) : pl.ubatch_on;
            u = std::min<uint32_t>(u, 8192);
            const double kv_cells = (free_m - margin_m - (fixed_m + tok_m * u)) / cell_m;
            printf("  %2d GB %s: pass %u tokens, KV %.0f cells\n", gb, noop ? "--no-op-offload" : "default", u, kv_cells);
            CHECK(u >= 512 && kv_cells >= 8192);
        }
    }
    // the op offload exit: Inkling 2 fused cache on 8 GB stopped at start although the cache serves it (2026-11-28); old rule = n_gpu_layers > 0
    if (!opoff_oom_exits_fork(49, false)) { fprintf(stderr, "FAIL: GPU run without the cache must stop\n"); ++g_fail; }
    if (opoff_oom_exits_fork(49, true))   { fprintf(stderr, "FAIL: GPU run with the cache must go on with op offload off\n"); ++g_fail; }
    if (opoff_oom_exits_fork(0, false))   { fprintf(stderr, "FAIL: -ngl 0 keeps the old way\n"); ++g_fail; }
    {   // the pools' fit after a real reserve refused a size (merge_rel, Qwen3.8 14k, 2 x 8 GB sim, 2026-12-11): the free-VRAM cut asked 16384; the probes:
        // CUDA0 graph 2178.5 + scratch 222.3 MiB at 8032 tokens, 2169.8 + 221.4 at 8000, room 2405; CUDA1 925.2 + 65.3 / 921.6 + 65.0, room 2168. The real
        // reserve refused 8032; the step-down fit at 8000 backed up to 8032 again (old rule: no gap), 1660 times
        const auto M = [&](double m) { return (size_t) (m * MiB); };
        const size_t s0[2]   = { M(2178.5 + 222.3), M(925.2 + 65.3) };   // at the refused 8032
        const size_t s[2]    = { M(2169.8 + 221.4), M(921.6 + 65.0) };   // at 8000
        const size_t room[2] = { M(2405), M(2168) };
        const size_t none[2] = { 0, 0 };
        CHECK(ub_up_fork(8000, 16384, s, none, room, 2) == 8032);        // the old rule: back to the refused size
        CHECK(ub_fit_gap_fork(s0[1], room[1], 0) == 0);                  // a card that fit for real learns nothing
        CHECK(ub_fit_gap_fork(M(2216), M(114), M(2047)) == 0);           // the probe refused 4096 tokens as well (Glimmer + draft, 8 GB): nothing missed, 512 tokens (302 MiB) fit
        CHECK(ub_fit_gap_fork(M(2216), M(1900), M(400)) == M(84));       // it refused, and the real graph is larger still: the difference
        for (double short_m : { 0.5, 4.0, 200.0 }) {                      // whatever the real reserve's shortfall on CUDA0
            const size_t gap[2] = { ub_fit_gap_fork(s0[0], room[0], M(short_m)), ub_fit_gap_fork(s0[1], room[1], 0) };
            CHECK(s0[0] + gap[0] > room[0]);                             // the probe now refuses what the real reserve refused
            CHECK(ub_up_fork(8000, 16384, s, gap, room, 2) < 8032);       // and the fit does not go back up to it
        }
        CHECK(ub_up_fork(8000, 0, s, none, room, 2) == 0);               // no free-VRAM cut (or a refused size): no back-up
        CHECK(ub_up_fork(8000, 16384, s, none, room, 2) <= 16384);
        const size_t big[2] = { M(9000), M(9000) };
        {   // GLM 5.3 on 8 GB: 1984 tokens found beside 709 MiB of draft weights on the second card; with them lent out a 3178-token prompt is one pass
            const size_t M = 1024 * 1024, gs[2] = { 1029 * M, 1015 * M }, with[2] = { 1878 * M, 1018 * M }, without[2] = { 1878 * M, 1727 * M };
            CHECK(ub_up_fork(1984, 3840, gs, none, with, 2) == 0);
            const uint32_t up = ub_up_fork(1984, 3840, gs, none, without, 2);
            CHECK(up >= 3178 && up <= 3840);
        }
        CHECK(ub_up_fork(8000, 16384, s, none, big, 2) == 16384);        // the pools hold the asked size: back up to it, no further
        {   // token pieces: GLM 5.3 with a draft (MiB at 3936 tokens; the second card is the tight one), then a graph they cut to 60 %
            const size_t plain[2] = { 1979, 1981 }, same[2] = { 2041, 1981 }, less[2] = { 1300, 1200 }, no_gap[2] = { 0, 0 }, rooms[2] = { 2130, 1971 };
            CHECK(!ub_pieces_help_fork(3936, plain, same, no_gap, rooms, 2));
            CHECK( ub_pieces_help_fork(3936, plain, less, no_gap, rooms, 2));
        }
    }
    if (g_fail) { fprintf(stderr, "test-opoffload-fork: %d failed\n", g_fail); return 1; }
    printf("test-opoffload-fork: ok\n");
    return 0;
}
