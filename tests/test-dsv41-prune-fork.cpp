#undef NDEBUG   // a release build keeps the asserts
#include <cmath>
#include "../src/llama-dsv41-prune-fork.h"
#include <cstdio>
#include <cstdlib>
#define assert(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)   // runs in release builds too (NDEBUG drops <cassert>)
#include <climits>
#include <vector>


int main() {
    // DeepSeek-V4.1-Flash: kv sources 2, 8, 14, 20 of 40 layers, candidate source 20, Engram layers 1 and 14
    int32_t kv_src[40];
    for (int il = 0; il < 40; ++il) { kv_src[il] = il < 2 ? il : il < 8 ? 2 : il < 14 ? 8 : il < 20 ? 14 : 20; }
    assert(dsv41_prune_layer_fork(kv_src, 40) == 20);
    std::vector<bool> ple(40, false); ple[1] = ple[14] = true;
    assert(dsv41_prune_allowed_fork(20, 40, 20, ple));
    assert(!dsv41_prune_allowed_fork(20, 40, 21, ple));       // candidate source after the prune layer
    ple[30] = true;
    assert(!dsv41_prune_allowed_fork(20, 40, 20, ple));       // an Engram layer after it
    assert(!dsv41_prune_allowed_fork(39, 40, 20, std::vector<bool>(40, false)));   // nothing after it
    assert(!dsv41_prune_allowed_fork(-1, 40, -1, std::vector<bool>(40, false)));

    // pass of 4 tokens at 0..3, output at 1000, window 128: skipped; output at 130: token 3 within 127, kept
    int32_t pos[4] = {0, 1, 2, 3};
    int32_t out[4] = {1000, 1000, 1000, 1000};
    assert(dsv41_pass_skips_upper_fork(pos, out, 4, 128));
    int32_t near[4] = {130, 130, 130, 130};
    assert(!dsv41_pass_skips_upper_fork(pos, near, 4, 128));
    int32_t edge[4] = {131, 131, 131, 131};                   // 131 - 3 = 128: outside the window
    assert(dsv41_pass_skips_upper_fork(pos, edge, 4, 128));
    int32_t none[4] = {1000, INT32_MAX, 1000, 1000};          // a token with no output position is kept
    assert(!dsv41_pass_skips_upper_fork(pos, none, 4, 128));
    assert(!dsv41_pass_skips_upper_fork(pos, out, 0, 128));   // empty pass
    // DeepSeek-V4.1-Flash: 19 layers after layer 20, window 128: the output reaches 2432 positions back (plus the rollback margin)
    assert(dsv41_keep_window_fork(20, 40, 128, 0) == 19*128);
    assert(dsv41_keep_window_fork(20, 40, 128, 8) == 19*128 + 8);
    // a pass ending 1000 tokens before the output is NOT skipped (the window chain of 19 layers reaches it), one ending 3000 before is
    int32_t p2[1] = {16383};
    int32_t o1[1] = {17383};
    int32_t o3[1] = {19383};
    assert(!dsv41_pass_skips_upper_fork(p2, o1, 1, dsv41_keep_window_fork(20, 40, 128, 0)));
    assert(dsv41_pass_skips_upper_fork(p2, o3, 1, dsv41_keep_window_fork(20, 40, 128, 0)));
    // rows kept at the end: positions 0..9999, output at 9999, window 2432: the last 2432 rows
    {
        std::vector<int32_t> ps(10000), os(10000, 9999);
        for (int i = 0; i < 10000; ++i) { ps[i] = i; }
        assert(dsv41_keep_rows_fork(ps.data(), os.data(), 10000, 2432) == 2432);
        assert(dsv41_keep_rows_fork(ps.data(), os.data(), 10000, 20000) == 10000);   // nothing pruned
        std::vector<int32_t> far(10000, 50000);
        assert(dsv41_keep_rows_fork(ps.data(), far.data(), 10000, 2432) == 0);       // whole pass pruned
        os[5000] = 7000;                                                              // a second sequence: kept row before pruned ones
        assert(dsv41_keep_rows_fork(ps.data(), os.data(), 10000, 2432) == 10000);
    }
    // the one-card work share of a pruned pass (the split planner's price): 40 layers, prune after 20, window 2432
    {
        const double f_all  = dsv41_pass_work_share_fork(20, 40, 0, 13504, 13503, 2432);    // one pass ending at the output: 21 + 19 x 2432/13504 layers of 40
        assert(std::fabs(f_all - (21.0 + 19.0 * 2432.0 / 13504.0) / 40.0) < 1e-9);
        assert(dsv41_pass_work_share_fork(20, 40, 0, 4096, 13503, 2432) == 21.0 / 40.0);   // a pass far before the output: lower layers only
        assert(dsv41_pass_work_share_fork(20, 40, 0, 1000, 999, 2432) == 1.0);              // a short prompt: every row kept
        assert(dsv41_pass_work_share_fork(-1, 40, 0, 13504, 13503, 2432) == 1.0);           // a model that does not prune
    }
    printf("test-dsv41-prune-fork: all passed\n");
    return 0;
}
