// fork: hcf2_pick_kb_fork (ggml/src/ggml-cuda/hcmix-pick-fork.h): the hc mix down kernel's K slice picked by estimated bytes a busiest SM
#undef NDEBUG   // a release build keeps the asserts
#include "../ggml/src/ggml-cuda/hcmix-pick-fork.h"

#include <cassert>
#include <cstdio>

int main() {
    // Qwen4 decode on a 3090 (82 SMs): K 8192, R 260, 1 token, n_embd 2048, 4 streams, 256 up blocks; lat_bytes = 0.6 us x 936 GB/s / 82 ~ 6850
    const double lat = 0.6e-6 * 936e9 / 82;
    const int sd4[3] = { 4 * 82, 4 * 82, 4 * 82 };   // 4 blocks an SM (launch bounds)
    const int su4[3] = { 4 * 82, 4 * 82, 4 * 82 };
    hcf2_pick_fork p = hcf2_pick_kb_fork(8192, 260, 1, 2048, true, 256, 4, false, sd4, su4, lat);
    assert(p.kb == 1024);   // 264 blocks in one wave of 328 slots beat 528 in two once a wave costs a latency
    // 3 blocks an SM (246 slots): 264 blocks take two waves; the estimate must see it
    const int sd3[3] = { 3 * 82, 3 * 82, 3 * 82 };
    assert(hcf2_est_down_fork(8192, 260, 1, 1024, sd3[2], lat) > hcf2_est_down_fork(8192, 260, 1, 1024, sd4[2], lat));
    // with no latency cost, smaller slices spread the bytes better (the estimate must move with the device numbers, not stay fixed)
    p = hcf2_pick_kb_fork(8192, 260, 1, 2048, true, 256, 4, false, sd4, su4, 0.0);
    assert(p.kb == 256);
    // det mode: every up block reads all partials, so small slices cost the up kernel: never smaller than the atomic pick
    const hcf2_pick_fork pd = hcf2_pick_kb_fork(8192, 260, 4, 2048, true, 256, 4, true, sd4, su4, lat);
    const hcf2_pick_fork pa = hcf2_pick_kb_fork(8192, 260, 4, 2048, true, 256, 4, false, sd4, su4, lat);
    assert(pd.kb >= pa.kb);
    assert(pd.est_up > pa.est_up);
    // a slice must divide K, and n_embd when the norm is deferred
    p = hcf2_pick_kb_fork(1536, 260, 1, 768, true, 96, 2, false, sd4, su4, lat);
    assert(p.kb == 256);   // 512 divides 1536 but not 768; 1024 divides neither
    // det up stages K/kb partials: a slice whose up block does not fit (slots 0) is never picked
    const int su_det[3] = { 0, 2 * 82, 4 * 82 };
    p = hcf2_pick_kb_fork(8192, 260, 2, 2048, true, 256, 4, true, sd4, su_det, 0.0);
    assert(p.kb != 256);
    const int su_none[3] = { 0, 0, 0 };
    assert(hcf2_pick_kb_fork(8192, 260, 2, 2048, true, 256, 4, true, sd4, su_none, lat).kb == 0);
    // nothing fits: kb 0 (the caller does not fuse)
    p = hcf2_pick_kb_fork(384, 260, 1, 384, false, 12, 1, false, sd4, su4, lat);
    assert(p.kb == 0);
    {   // the up kernel's block. Qwen4 on a 3090: 8192 Q6_K rows, every block reads 8 slices x 260 sums (8320 B)
        const int s4[3] = { 4 * 82, 2 * 82, 1 * 82 };   // slots at 8, 16, 32 warps (64 registers a thread: 4, 2, 1 blocks an SM)
        const hcf2_pick_up_fork u = hcf2_pick_up_warps_fork(2048, 4, 4, 8320.0, s4, 82, lat);
        assert(u.warps == 32);   // 64 blocks, one an SM: the sums read once on the busiest SM, where 256 blocks of 8 warps put four blocks and four reads
        assert(u.est == 128 * 210.0 + 8320.0 + lat);
        assert(hcf2_est_up_sm_fork(256, 32, 8320.0, 4 * 82, 82, lat) == 4 * (32 * 210.0 + 8320.0) + lat);
        // 3 blocks of 8 warps an SM (246 slots): the last 10 blocks are a second wave, seen as one more block and one more latency
        assert(hcf2_est_up_sm_fork(256, 32, 8320.0, 3 * 82, 82, lat) == 3 * (32 * 210.0 + 8320.0) + (32 * 210.0 + 8320.0) + 2 * lat);
        // nothing to read of the down kernel and no latency: the blocks' own rows decide, and 64 large blocks on 82 SMs still carry 128 rows on the busiest
        const hcf2_pick_up_fork v = hcf2_pick_up_warps_fork(2048, 4, 4, 0.0, s4, 82, 0.0);
        assert(v.warps == 8 && v.est == 4 * 32 * 210.0);
        // a card with many SMs: 256 small blocks are one an SM, large blocks gain nothing
        const int s256[3] = { 4 * 256, 2 * 256, 1 * 256 };
        assert(hcf2_pick_up_warps_fork(2048, 4, 4, 8320.0, s256, 256, lat).warps == 8);
        // a block that does not fit is never picked; none fits: 0
        const int s_no32[3] = { 4 * 82, 2 * 82, 0 };
        assert(hcf2_pick_up_warps_fork(2048, 4, 4, 8320.0, s_no32, 82, lat).warps == 16);
        const int s_none[3] = { 0, 0, 0 };
        assert(hcf2_pick_up_warps_fork(2048, 4, 4, 8320.0, s_none, 82, lat).warps == 0);
        // 3 streams: 8 and 16 warps give no whole columns (32, 64 rows), 32 warps do not either (128 rows): none
        assert(hcf2_pick_up_warps_fork(2048, 3, 4, 8320.0, s4, 82, lat).warps == 0);
    }
    {   // the down kernel's rows a block. Qwen4 on a 3090, slice 1024: 8 rows = 33 x 8 blocks, four on the busiest SM, each staging the 4 KB slice of x
        const int s4[3] = { 4 * 82, 2 * 82, 1 * 82 };
        const hcf2_pick_down_fork q = hcf2_pick_down_rows_fork(8192, 260, 1, 1024, s4, 82, lat);
        assert(q.rows == 32 && q.est == 32.0 * 1024 / 32 * 34 + 1024 * 4.0 + lat);   // 9 x 8 = 72 blocks, one an SM
        assert(hcf2_est_down_sm_fork(8192, 260, 1, 1024, 8, 4 * 82, 82, lat) == 4 * (8.0 * 1024 / 32 * 34 + 1024 * 4.0) + lat);
        // a card with many SMs holds every small block on its own SM: 8 rows stay
        const int s512[3] = { 4 * 512, 2 * 512, 1 * 512 };
        assert(hcf2_pick_down_rows_fork(8192, 260, 1, 1024, s512, 512, lat).rows == 8);
        // 32 rows a block do not fit (the driver's slots 0): 16
        const int s_no32[3] = { 4 * 82, 2 * 82, 0 };
        assert(hcf2_pick_down_rows_fork(8192, 260, 1, 1024, s_no32, 82, lat).rows == 16);
        const int s_none[3] = { 0, 0, 0 };
        assert(hcf2_pick_down_rows_fork(8192, 260, 1, 1024, s_none, 82, lat).rows == 0);
    }
    printf("test-hcmix-pick-fork: ok\n");
    return 0;
}
