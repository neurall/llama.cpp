#include <vector>
// fork: the host side of launch_fattn (fattn-common.cuh), out of the header: it was compiled into every FA template instance, so an edit here
// rebuilt all of them (92% of the HIP compile time on W10). The template kernels it launches come in lk, taken where launch_fattn is instantiated.
#include "fattn-common.cuh"

// fork (fattn.cu), declared here and not in fattn-common.cuh: a line in that header recompiles all FA template instances
void ggml_cuda_flash_attn_ext_count_lists_fork(const ggml_tensor * mask, int32_t * counts, int32_t n_queries, int32_t n_kv_max, cudaStream_t stream);   // fork (fattn.cu)
void ggml_cuda_flash_attn_ext_lists_add_fork(const int32_t * counts, int n_lists, cudaStream_t stream);   // fork (fattn.cu)

void launch_fattn_impl(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, fattn_kernel_t fattn_kernel, const fattn_launch_kernels & lk,
    const int nwarps, const size_t nbytes_shared,
    const int nbatch_fa, const bool need_f16_K, const bool need_f16_V, const bool stream_k, const bool use_sparse,
    const int warp_size, const bool async_kv_preload, const bool fold_gqa
) {
    const int DV     = lk.DV;
    const int ncols1 = lk.ncols1;
    const int ncols2 = lk.ncols2;
    const int ncols  = ncols1 * ncols2;
    size_t * const plan = ggml_cuda_fattn_plan_fork;   // fork: see above
    auto plan_take = [plan](size_t n) { if (n > 0) { *plan = GGML_PAD(*plan, 256) + n; } };
    auto plan_take_or = [plan, &plan_take](ggml_cuda_pool_alloc<half> & mem, half * & out, int64_t n) {
        if (plan) { plan_take(size_t(n) * sizeof(half)); } else { out = mem.alloc(n); }
    };

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    const ggml_tensor * bias      = bias_indexed ? dst->src[6] : nullptr;
    const ggml_tensor * bias_idxs = bias_indexed ? dst->src[7] : nullptr;

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1];
    GGML_ASSERT(!kv_rows || !use_sparse);

    ggml_tensor * KQV = dst;

    GGML_ASSERT(Q->type == GGML_TYPE_F32);
    GGML_ASSERT(KQV->type == GGML_TYPE_F32);

    GGML_ASSERT(Q->nb[0] == ggml_element_size(Q));
    GGML_ASSERT(K->nb[0] == ggml_element_size(K));
    GGML_ASSERT(V->nb[0] == ggml_element_size(V));

    GGML_ASSERT(!mask || mask->type == GGML_TYPE_F16);

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t main_stream = plan ? nullptr : ctx.stream();
    const int id  = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(KQV, need_f16_K, need_f16_V);

    // fork: see ggml_cuda_fattn_f16_scratch_fork
    ggml_cuda_pool_alloc<half> K_f16_scratch(pool);
    ggml_cuda_pool_alloc<half> V_f16_scratch(pool);
    half * K_f16 = (half *) f16_extra.K;
    half * V_f16 = (half *) f16_extra.V;
    if (ggml_cuda_fattn_f16_scratch_fork[ctx.device]) {
        if (need_f16_K && K->type != GGML_TYPE_F16) {
            plan_take_or(K_f16_scratch, K_f16, ggml_nelements(K));
        }
        if (need_f16_V && V->type != GGML_TYPE_F16 && !V_is_K_view) {
            plan_take_or(V_f16_scratch, V_f16, ggml_nelements(V));
        }
    }

    // fork: allocated before KV_max (scan) and dst_tmp/dst_tmp_meta, so declared before them: the pool frees in reverse declaration order and the VMM pool
    // is LIFO (declared after them, it aborted "ptr == pool_addr + pool_used" when the stream-k fixup took dst_tmp_meta; test-backend-ops FA n_kv_max cases)
    ggml_cuda_pool_alloc<int32_t> lists_counts(pool);   // held to the end like the other buffers, so the scratch plan's sum is the real peak (test-scratch-fork)
    ggml_cuda_pool_alloc<int>    KV_max(pool);
    ggml_cuda_pool_alloc<float>  dst_tmp(pool);
    ggml_cuda_pool_alloc<float2> dst_tmp_meta(pool);

    const char * K_data = (const char *) K->data;
    size_t nb11 = K->nb[1];
    size_t nb12 = K->nb[2];
    size_t nb13 = K->nb[3];

    const char * V_data = (const char *) V->data;
    size_t nb21 = V->nb[1];
    size_t nb22 = V->nb[2];
    size_t nb23 = V->nb[3];

    GGML_ASSERT(!stream_k || !fold_gqa);
    const int gqa_ratio    = Q->ne[2] / K->ne[2];
    const int ncols1_eff   = (fold_gqa && ncols2 > gqa_ratio) ? (ncols / gqa_ratio) : ncols1;
    const int ntiles_x     = ((Q->ne[1] + ncols1_eff - 1) / ncols1_eff);
    const int ntiles_z_gqa = ((gqa_ratio + ncols2 - 1) / ncols2);
    const int ntiles_dst   = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    int32_t n_kv_max = 0;
    if (use_sparse) {
        GGML_ASSERT(mask != nullptr);
        const int32_t n_kv_max_query = ggml_get_op_params_i32(KQV, 4);
        GGML_ASSERT(n_kv_max_query > 0);
        n_kv_max = std::min<int64_t>(K->ne[1], int64_t(ncols1)*n_kv_max_query);

        const size_t n_lists = size_t(ntiles_x) * mask->ne[3];

        if (plan) {
            plan_take((size_t(n_kv_max)*n_lists + n_lists) * sizeof(int));
        } else {
            KV_max.alloc(size_t(n_kv_max)*n_lists + n_lists);
            ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, KV_max.ptr + size_t(n_kv_max)*n_lists, Q->ne[1], ncols1, n_kv_max, main_stream);
            if (ncols1 == 8) { ggml_cuda_flash_attn_ext_lists_add_fork(KV_max.ptr + size_t(n_kv_max)*n_lists, int(n_lists), main_stream); }   // fork: the planner's measured overlap
            static const bool log_lists = getenv("GGML_CUDA_FA_SPARSE_LOG") != nullptr;   // dev: how many cells the lists of a call hold (a sync per call)
            cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
            if (log_lists) { CUDA_CHECK(cudaStreamIsCapturing(main_stream, &capturing)); }
            if (log_lists && capturing == cudaStreamCaptureStatusNone) {
                std::vector<int32_t> cnt(n_lists);
                CUDA_CHECK(cudaMemcpyAsync(cnt.data(), KV_max.ptr + size_t(n_kv_max)*n_lists, n_lists*sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream));
                CUDA_CHECK(cudaStreamSynchronize(main_stream));
                double sum = 0.0; int32_t mx = 0;
                for (int32_t c : cnt) { sum += c; mx = std::max(mx, c); }
                GGML_LOG_WARN("fa sparse lists: %zu lists of %d queries, %lld cells, top-k %d: mean %.0f cells (%.2f x top-k), max %d\n", n_lists, ncols1,
                        (long long) K->ne[1], n_kv_max_query, sum / n_lists, sum / n_lists / n_kv_max_query, mx);
            }
        }
    }

    // fork: a prompt pass of a model whose attention selects cells, on the masked path: the lengths of the 8-query lists a gather would build, for the planner's
    // measured overlap (llama-dsplit-fork.cpp sparse_gate_pick); one read of the mask, about 1% of the attention it goes with
    if (!use_sparse && mask && !kv_rows && mask->ne[2] == 1 && Q->ne[1] >= 64 && ggml_get_op_params_i32(KQV, 4) > 0) {
        const int32_t n_kv_list = std::min<int64_t>(K->ne[1], 8*int64_t(ggml_get_op_params_i32(KQV, 4)));
        const int     n_lists   = int((Q->ne[1] + 7)/8 * mask->ne[3]);
        if (plan) {
            plan_take(size_t(n_lists)*sizeof(int32_t));   // the scratch plan counts the lists' bytes too (test-scratch-fork)
        } else {
            int32_t * counts = lists_counts.alloc(n_lists);
            ggml_cuda_flash_attn_ext_count_lists_fork(mask, counts, int32_t(Q->ne[1]), n_kv_list, main_stream);
            ggml_cuda_flash_attn_ext_lists_add_fork(counts, n_lists, main_stream);
        }
    }

    // fork: a gather reads only the rows of its index lists: with few enough of them only those rows become f16, each at its place in a whole copy, so the kernel reads it as before.
    // A decode token at 137k cells converts 2048 rows of a layer, not 137k. A prompt pass, whose lists cover most cells, converts everything (--moe fattn-rows=0: always).
    const int64_t n_rows_fork = use_sparse ? int64_t(n_kv_max) * int64_t(ntiles_x) * mask->ne[3] : 0;
    const auto rows_to_f16 = [&](const ggml_tensor * T, half * y) {
        const size_t ts = ggml_type_size(T->type);
        return !plan && use_sparse && ggml_cuda_fattn_rows_fork && n_rows_fork*4 <= T->ne[1] &&
            ggml_cuda_to_fp16_rows(T->type, T->data, y, KV_max.ptr, n_rows_fork, T->ne[0], T->ne[1], T->ne[2], T->ne[3], T->nb[1] / ts, T->nb[2] / ts, T->nb[3] / ts, main_stream);
    };

    // the QSA row lists (kv_rows): the kernel reads only the listed K/V rows, and row 0 for the padding, so only those become f16 (a sparse
    // gather converts its rows with rows_to_f16 above)
    const int32_t * rows   = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    const int64_t   n_rows = kv_rows ? ggml_nelements(kv_rows) : 0;

    if (!plan && need_f16_K && K->type != GGML_TYPE_F16) {
        const size_t bs = ggml_blck_size(K->type);
        const size_t ts = ggml_type_size(K->type);

        GGML_ASSERT(K_f16 != nullptr);
        if (rows_to_f16(K, K_f16)) {
            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        } else if (ggml_is_contiguously_allocated(K)) {
            // the row lists index one K/V stream: with several streams (separate slots) convert all of it
            const to_fp16_rows_cuda_t to_fp16_rows = rows && (kv_rows || K->ne[3] == 1) && nb12*bs == K->ne[0]*ts && nb11 == K->ne[2]*nb12 ?
                ggml_get_to_fp16_rows_cuda(K->type) : nullptr;
            if (to_fp16_rows) {
                to_fp16_rows(K_data, K_f16, K->ne[0]*K->ne[2], K->ne[1], rows, n_rows, main_stream);
            } else {
                to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(K->type);
                to_fp16(K_data, K_f16, ggml_nelements(K), main_stream);
            }

            nb11 = nb11*bs*sizeof(half)/ts;
            nb12 = nb12*bs*sizeof(half)/ts;
            nb13 = nb13*bs*sizeof(half)/ts;
        } else {
            GGML_ASSERT(K->nb[0] == ts);
            to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            const int64_t s01 = nb11 / ts;
            const int64_t s02 = nb12 / ts;
            const int64_t s03 = nb13 / ts;
            to_fp16(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], s01, s02, s03, main_stream);

            nb11 = K->ne[0] * sizeof(half);
            nb12 = K->ne[1] * nb11;
            nb13 = K->ne[2] * nb12;
        }
        K_data = (char *) K_f16;
    }

    if (!plan && need_f16_V && V->type != GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21   = nb11;
            nb22   = nb12;
            nb23   = nb13;
        } else {
            const size_t bs = ggml_blck_size(V->type);
            const size_t ts = ggml_type_size(V->type);

            GGML_ASSERT(V_f16 != nullptr);
            if (rows_to_f16(V, V_f16)) {
                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            } else if (ggml_is_contiguously_allocated(V)) {
                const to_fp16_rows_cuda_t to_fp16_rows = rows && (kv_rows || V->ne[3] == 1) && nb22*bs == V->ne[0]*ts && nb21 == V->ne[2]*nb22 ?
                    ggml_get_to_fp16_rows_cuda(V->type) : nullptr;
                if (to_fp16_rows) {
                    to_fp16_rows(V_data, V_f16, V->ne[0]*V->ne[2], V->ne[1], rows, n_rows, main_stream);
                } else {
                    to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(V->type);
                    to_fp16(V_data, V_f16, ggml_nelements(V), main_stream);
                }
                V_data = (char *) V_f16;

                nb21 = nb21*bs*sizeof(half)/ts;
                nb22 = nb22*bs*sizeof(half)/ts;
                nb23 = nb23*bs*sizeof(half)/ts;
            } else {
                GGML_ASSERT(V->nb[0] == ts);
                to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
                const int64_t s01 = nb21 / ts;
                const int64_t s02 = nb22 / ts;
                const int64_t s03 = nb23 / ts;
                to_fp16(V_data, V_f16, V->ne[0], V->ne[1], V->ne[2], V->ne[3], s01, s02, s03, main_stream);

                nb21 = V->ne[0] * sizeof(half);
                nb22 = V->ne[1] * nb21;
                nb23 = V->ne[2] * nb22;
            }
            V_data = (char *) V_f16;
        }
    }

    // fork: not in a plan (see ggml_cuda_fattn_plan_fork): it converts nothing, so the strides are still the quantized ones, and it launches nothing
    if (!plan) {
        GGML_ASSERT(nb11 % lk.K_stride == 0);
        GGML_ASSERT(nb12 % lk.K_stride == 0);
        GGML_ASSERT(nb13 % lk.K_stride == 0);

        GGML_ASSERT(nb21 % lk.V_stride == 0);
        GGML_ASSERT(nb22 % lk.V_stride == 0);
        GGML_ASSERT(nb23 % lk.V_stride == 0);
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // fork: an indexed bias is looked up per (query, key), so it takes the cut too (Inkling 2 read the masked future cells of every prompt pass)
    // fork: the scan reads at most the mask's rows (n_rows): a mask not padded to whole tiles keeps the scan (upstream turned it off there: MiMo 12k FA +88%)
    const bool scan_mask = !use_sparse && ncols1_eff == ncols1 && mask && mask->ne[2] == 1 &&
        n_kv_cols % FATTN_KQ_STRIDE == 0 && (Q->ne[1] >= 1024 || Q->ne[3] > 1 || kv_rows);
    if (scan_mask && plan) {
        plan_take(size_t(ntiles_x) * Q->ne[3] * sizeof(int));   // KV_max below
    } else if (scan_mask) {
        const int64_t s31 = mask->nb[1] / sizeof(half2);
        const int64_t s33 = mask->nb[3] / sizeof(half2);

        const dim3 blocks_num_KV_max(ntiles_x, Q->ne[3], 1);
        const dim3 block_dim_KV_max(FATTN_KQ_STRIDE/2, 1, 1);

        const int ne_KV_max = blocks_num_KV_max.x*blocks_num_KV_max.y;
        const int iter_k = mask->ne[0] / FATTN_KQ_STRIDE;   // fork: the mask's columns (from k0 on), with kv_rows n_kv_cols

        KV_max.alloc(ne_KV_max);
        ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_KV_max, block_dim_KV_max, 0, main_stream);
        lk.mask_to_KV_max(launch_params,
            (const half2 *) mask->data, KV_max.ptr, iter_k, s31, init_fastdiv_values(mask->ne[3]), s33, int(n_kv_cols - mask->ne[0]), int(mask->ne[1]));   // upstream 499cfcc9db: a mask shared by every sequence   // fork: k0 (0 with kv_rows: the mask has a column per row)
        CUDA_CHECK(cudaGetLastError());
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows) {
        nb13 = 0;
        nb23 = 0;
    }

    const dim3 block_dim(warp_size, nwarps, 1);
    int max_blocks_per_sm = 1; // Max. number of active blocks limited by occupancy.
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared));
    GGML_ASSERT(max_blocks_per_sm > 0);
    int parallel_blocks = max_blocks_per_sm;

    const int64_t n_kv = use_sparse ? n_kv_max : n_kv_cols;
    const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa; // Max. number of parallel blocks limited by KV cache length.

    dim3 blocks_num;
    if (stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const bool prefer_whole_tiles = GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10 && async_kv_preload && scan_mask;

        auto should_use_stream_k = [prefer_whole_tiles](const int cc, const int ntiles_dst, const int max_blocks, const int DKQ) {
            const int tiles_nwaves             = (ntiles_dst + max_blocks - 1) / max_blocks;
            const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);

            if (prefer_whole_tiles && tiles_efficiency_percent >= 75) {
                return false;
            }
            if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return true;
            }
            if (amd_wmma_available(cc) && DKQ == 64) {
                return true; // TODO better configuration
            }
            return tiles_efficiency_percent < 75;
        };

        const int  max_blocks   = max_blocks_per_sm*nsm;
        const bool use_stream_k = should_use_stream_k(cc, ntiles_dst, max_blocks, Q->ne[0]);

        blocks_num.x = ntiles_dst;
        blocks_num.y = 1;
        blocks_num.z = 1;

        if(use_stream_k) {
            const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst;
            const int max_efficiency_loss_percent = 5;
            const int efficiency_loss_percent = nblocks_stream_k_rounded > 0
                ? 100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded) / nblocks_stream_k_raw
                : 100;
            const int nblocks_stream_k = efficiency_loss_percent <= max_efficiency_loss_percent
                ? nblocks_stream_k_rounded
                : nblocks_stream_k_raw;

            blocks_num.x = nblocks_stream_k;
        }

        if (ntiles_dst % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            if (plan) {
                plan_take((size_t(blocks_num.x) * ncols * (2 + DV/2)) * sizeof(float2));
            } else {
                dst_tmp_meta.alloc((size_t(blocks_num.x) * ncols * (2 + DV/2)));
            }
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = std::min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const int blocks_per_wave = nsm * max_blocks_per_sm;
        int nwaves_best = 0;
        int efficiency_percent_best = 0;
        for (int parallel_blocks_test = parallel_blocks; parallel_blocks_test <= ntiles_KV; ++parallel_blocks_test) {
            const int nblocks_total = ntiles_dst * parallel_blocks_test;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int efficiency_percent = 100 * nblocks_total / (nwaves*blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 && nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        blocks_num.x = ntiles_x;
        blocks_num.y = parallel_blocks;
        blocks_num.z = ntiles_z_gqa*K->ne[2]*Q->ne[3];

        if (parallel_blocks > 1) {
            if (plan) {
                plan_take(parallel_blocks*ggml_nelements(KQV) * sizeof(float));
                plan_take(parallel_blocks*ggml_nrows(KQV) * sizeof(float2));
            } else {
                dst_tmp.alloc(parallel_blocks*ggml_nelements(KQV));
                dst_tmp_meta.alloc(parallel_blocks*ggml_nrows(KQV));
            }
        }
    }
    if (plan) {
        return;
    }

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) KQV->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = Q->ne[2];
    const uint32_t n_head_log2 = 1u << uint32_t(floorf(log2f(float(n_head))));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // TODO other tensor dimensions after removal of WMMA kernel:
    const uint3 ne01 = init_fastdiv_values(Q->ne[1]);

    GGML_ASSERT(block_dim.x % warp_size == 0);

    ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num, block_dim, nbytes_shared, main_stream);
    ggml_cuda_kernel_launch(fattn_kernel, launch_params,
        (const float2 *) Q->data,
        (const char *) K_data,
        (const char *) V_data,
        mask ? ((const half *) mask->data) : nullptr,
        sinks ? ((const float *) sinks->data) : nullptr,
        KV_max.ptr,
        kv_rows ? (const int *) kv_rows->data : nullptr,
        !stream_k && parallel_blocks > 1 ? dst_tmp.ptr : (float *) KQV->data, dst_tmp_meta.ptr,
        scale, max_bias, m0, m1, n_head_log2, logit_softcap,
        Q->ne[0], ne01, Q->ne[2], Q->ne[3],
        int32_t(Q->nb[1] / sizeof(float2)), int32_t(Q->nb[2] / sizeof(float2)), int32_t(Q->nb[3] / sizeof(float2)),
        K->ne[0], n_kv, K->ne[2], K->ne[3],
        int32_t(nb11 / lk.K_stride), int32_t(nb12 / lk.K_stride), int64_t(nb13 / lk.K_stride),
        int32_t(nb21 / lk.V_stride), int32_t(nb22 / lk.V_stride), int64_t(nb23 / lk.V_stride),
        mask ? mask->ne[1] : 0, mask ? mask->ne[2] : 0, mask ? mask->ne[3] : 0,
        // fork: the kernels take the number of mask columns from this stride (k0, the cells before the first one, is K's cells less it): a single row cut out of a
        // wider mask is contiguous to ggml and has the wider one's stride (a last block of one query, DeepSeek V4: zeros or NaN, 2026-12-26)
        mask ? int32_t(mask->ne[1] == 1 ? mask->ne[0] : mask->nb[1] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[2] / sizeof(half)) : 0,
        mask ? int64_t(mask->nb[3] / sizeof(half)) : 0,
        fattn_bias_indexed{bias_indexed ? (const float   *) bias->data : nullptr,
                           bias_indexed ? (const int32_t *) bias_idxs->data : nullptr,
                           bias_indexed ? bias->ne[0] : 0,
                           bias_indexed ? bias_idxs->ne[0] : 0,
                           bias_indexed ? bias->ne[0]*bias->ne[1] : 0,
                           bias_indexed ? init_fastdiv_values(gqa_ratio) : make_uint3(0, 0, 0)}
    );
    CUDA_CHECK(cudaGetLastError());

    if (stream_k) {
        if ((int)blocks_num.x % ntiles_dst == 0 && (int)blocks_num.x > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const int nblocks_sk  = (int)blocks_num.x;
            const int bpt         = nblocks_sk / ntiles_dst;

            const uint3 fd0 = init_fastdiv_values(ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd1 = init_fastdiv_values(ntiles_x * ntiles_z_gqa);
            const uint3 fd2 = init_fastdiv_values(ntiles_x);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {(unsigned)ntiles_dst, (unsigned)ncols1, (unsigned)ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(lk.fixup_uniform, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], K->ne[2], nblocks_sk,
                 gqa_ratio, bpt, fd0, fd1, fd2);
        } else if (ntiles_dst % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const int total_work = ntiles_KV * ntiles_dst;

            const uint3 fd_k_j_z_ne12 = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa * K->ne[2]);
            const uint3 fd_k_j_z      = init_fastdiv_values(ntiles_KV * ntiles_x * ntiles_z_gqa);
            const uint3 fd_k_j        = init_fastdiv_values(ntiles_KV * ntiles_x);
            const uint3 fd_k          = init_fastdiv_values(ntiles_KV);

            const dim3 block_dim_combine(DV, 1, 1);
            const dim3 blocks_num_combine = {blocks_num.x, (unsigned)ncols1, (unsigned)ncols2};

            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, 0, main_stream);
            ggml_cuda_kernel_launch(lk.fixup_general, launch_params,
                (float *) KQV->data, dst_tmp_meta.ptr,
                 Q->ne[1], Q->ne[2], gqa_ratio, total_work,
                 fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k);
        }
    } else if (parallel_blocks > 1) {
        const dim3 block_dim_combine(DV, 1, 1);
        const dim3 blocks_num_combine(Q->ne[1], Q->ne[2], Q->ne[3]);
        const size_t nbytes_shared_combine = parallel_blocks*sizeof(float2);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks_num_combine, block_dim_combine, nbytes_shared_combine, main_stream);
        lk.combine(launch_params,
            dst_tmp.ptr, dst_tmp_meta.ptr, (float *) KQV->data, parallel_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
}
