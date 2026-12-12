// fork: the sparse attention gate (src/llama-sparsegate-fork.h): the overlap from the counted lists, the gather's time scaled to them, the pick from the
// probe's times. Numbers of the Qwen4-35B-A3B probe on an RTX 3090 (masked / gather us for 512 queries, selection 2051, disjoint lists of the probe)
#include "../src/llama-sparsegate-fork.h"

#include <cmath>
#include <cstdio>
#include <string>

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
    return g_fail ? 1 : 0;
}
