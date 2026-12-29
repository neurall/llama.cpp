// fork: the sparse attention gate (src/llama-sparsegate-fork.h): the overlap from the counted lists, the gather's time scaled to them, the pick from the
// probe's times. Numbers of the Qwen4-35B-A3B probe on an RTX 3090 (masked / gather us for 512 queries, selection 2051, disjoint lists of the probe)
#include "../src/llama-sparsegate-fork.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
static void report(const char * what, bool ok, const std::string & d = "") { printf("%s  %s%s%s\n", ok ? "OK  " : "FAIL", what, d.empty() ? "" : ": ", d.c_str()); g_fail += !ok; }

int main() {
    const int64_t n_sel = 2051;
    const int64_t C[4]  = { 4096, 8192, 16384, 32768 };
    const double  td[4] = { 4733, 9395, 18672, 37220 };
    const double  ts[4] = { 5192, 10251, 20490, 20443 };
    const double  lp[4] = { 4096, 8192, 16384, 16408 };   // the probe's lists: min(C, 8 x selection)

    report("no lists counted: overlap 0", llama_sparse_overlap_fork(0, 0, n_sel) == 0.0);
    report("overlap = mean cells a list over the selection", std::fabs(llama_sparse_overlap_fork(3700ull * 2048, 2048, n_sel) - 3700.0 / 2051.0) < 1e-12);
    report("no overlap: the probe's time as measured", llama_sparse_gather_us_fork(ts[2], lp[2], C[2], 0.0, n_sel) == ts[2]);
    report("no probe lists (another backend): the time as measured", llama_sparse_gather_us_fork(ts[2], 0.0, C[2], 1.8, n_sel) == ts[2]);
    const double s16 = llama_sparse_gather_us_fork(ts[2], lp[2], C[2], 1.8, n_sel);
    report("lists of 1.8x the selection at 16k: the time by their share of the probe's", std::fabs(s16 - ts[2] * 1.8 * 2051 / 16384) < 1e-6, std::to_string(s16));
    report("a list holds at most the context", llama_sparse_gather_us_fork(ts[0], lp[0], C[0], 3.0, n_sel) == ts[0]);

    const int32_t g0 = llama_sparse_gate_pick_fork(C, td, ts, lp, 4, 0.0, n_sel);
    report("the probe's own lists: the gather from between 16k and 32k (the masked pass at 16k)", g0 > 16384 && g0 < 32768, std::to_string(g0));
    const int32_t g1 = llama_sparse_gate_pick_fork(C, td, ts, lp, 4, 1.8, n_sel);
    report("measured lists of 1.8x: the gather from 4k (wins at the shortest length)", g1 == 4096, std::to_string(g1));
    const double td2[2] = { 100, 200 }, ts2[2] = { 150, 150 }, lp2[2] = { 1, 1 };
    const int64_t C2[2] = { 1000, 2000 };
    report("the change between two lengths is interpolated", llama_sparse_gate_pick_fork(C2, td2, ts2, lp2, 2, 0.0, 1) == 1500);
    const double ts3[2] = { 300, 300 };
    report("never wins: 0", llama_sparse_gate_pick_fork(C2, td2, ts3, lp2, 2, 0.0, 1) == 0);
    report("no lengths measured: 0", llama_sparse_gate_pick_fork(C2, td2, ts2, lp2, 0, 1.0, 1) == 0);

    // the probe's selections: distinct cells inside the context, scattered over all of it, whole runs for a model that picks pools
    for (const int64_t run : { 1, 4 }) {
        for (const int64_t c : { 2048, 4096, 8192, 32768 }) {
            const int64_t n = 2048;
            bool distinct = true, inside = true, whole = true;
            int64_t next = 0, lo = c, hi = 0;
            std::vector<char> seen(c, 0);
            for (int64_t j = 0, last = -2; j < n; ++j) {
                const int64_t x = llama_sparse_probe_cell_fork(7, j, n, c, run);
                inside = inside && x >= 0 && x < c;
                if (!inside) { break; }
                distinct = distinct && !seen[x];
                seen[x] = 1;
                next += x == last + 1;
                whole = whole && (j % run == 0 || x == last + 1);
                last = x; lo = std::min(lo, x); hi = std::max(hi, x);
            }
            const std::string at = " (runs of " + std::to_string(run) + ", " + std::to_string(c) + " cells)";
            report(("probe selection: distinct cells inside the context, whole runs" + at).c_str(), distinct && inside && whole);
            report(("probe selection: spread over the whole context" + at).c_str(), lo < c / 16 && hi >= c - c / 16);
            if (c >= 8192) { report(("probe selection: not side by side" + at).c_str(), next < n * (run - 1) / run + n / 2, std::to_string(next)); }
        }
    }
    report("probe selection: a pool more than the context has stays inside", llama_sparse_probe_cell_fork(3, 4098, 4099, 4096, 4) < 4096);
    // GLM 5.4 at 8k cells, us for 512 queries: masked 11181; the gather 6211 with cells side by side, 23800 as measured in a prompt. The later half of a
    // divided pass: 2944 queries over 8192 cells
    const int64_t Cg[2] = { 4096, 8192 };
    const double tg[2] = { 5709, 11181 }, sg_old[2] = { 6191, 6211 }, sg[2] = { 19000, 23800 }, lg[2] = { 0, 0 };
    report("GLM 5.4's later half: cells side by side picked the gather", llama_sparse_gather_wins_fork(Cg, tg, sg_old, lg, 2, 1.24, 2048, 8192, 2944));
    report("GLM 5.4's later half: scattered cells pick the masked pass", !llama_sparse_gather_wins_fork(Cg, tg, sg, lg, 2, 1.24, 2048, 8192, 2944));

    // one pass priced at the cells its queries see
    report("decode sees every cell", llama_sparse_visible_share_fork(16384, 1) == 1.0);
    report("a 16k prompt in one pass sees about half", std::fabs(llama_sparse_visible_share_fork(16384, 16384) - 0.5) < 1e-3);
    report("the last 4k of 16k cells see 7/8", std::fabs(llama_sparse_visible_share_fork(16384, 4096) - 0.875) < 1e-3);
    const double s16m = llama_sparse_gather_us_fork(ts[2], lp[2], C[2], 1.8, n_sel);
    report("Qwen4 16k one pass, lists 1.8x: the gather still wins (measured 117 vs 226 ms)", llama_sparse_gather_wins_fork(C, td, ts, lp, 4, 1.8, n_sel, 16384, 16384),
           std::to_string(td[2] * 0.5 / s16m));
    report("the probe's own lists at 16k: masked", !llama_sparse_gather_wins_fork(C, td, ts, lp, 4, 0.0, n_sel, 16384, 16384));
    // lists of 3.5x at 8k: gather ts[1] x 7178 / 8192 = 8982 us against masked 9395: wins priced at every cell, loses at the half a one-pass prompt sees
    report("8k one pass, lists 3.5x: the masked pass (the old rule took the gather)", llama_sparse_gate_pick_fork(C, td, ts, lp, 4, 3.5, n_sel) <= 8192 &&
           !llama_sparse_gather_wins_fork(C, td, ts, lp, 4, 3.5, n_sel, 8192, 8192));
    report("8k decode-like pass, lists 3.5x: the gather", llama_sparse_gather_wins_fork(C, td, ts, lp, 4, 3.5, n_sel, 8192, 64));
    report("past the longest length: masked time grows with the cells", llama_sparse_gather_wins_fork(C, td, ts, lp, 4, 1.8, n_sel, 65536, 512));
    report("no lengths measured: never", !llama_sparse_gather_wins_fork(C, td, ts, lp, 0, 1.8, n_sel, 8192, 512));
    return g_fail ? 1 : 0;
}
