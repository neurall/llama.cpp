// Prototype search for faster iq matvec kernels (n = 1..8 columns). One type and one n per binary: -DTY=GGML_TYPE_IQ3_S -DNC=8.
// REF = ggml's mul_mat_vec_q as wired today. mv<nwarps, rpb, DEC>: lean kernel with the same thread layout;
// DEC 0 = vec_dot per column (as today), 1 = sub-block decoded once into registers and reused for all columns, 2 = same + grid table in shared memory,
// 3 = as 1 with float fma math instead of dp4a.
// usage: iqmv-proto DEVICE PASSES REPS [filter]   prints: type n variant us_median us_min us_max maxerr_vs_dequant maxdiff_vs_ref
#include "mmvq-impl-fork.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef TY
#define TY GGML_TYPE_IQ3_S
#endif
#ifndef NC
#define NC 8
#endif

// ---- decode one 32-weight sub-block into 8 ints of 4 int8, once
template <ggml_type type> struct wdec { int w[8]; int ls; float d; float delta; };

template <ggml_type type, typename TAB>
static __device__ __forceinline__ void mv_decode(const void * __restrict__ vbq, const int kbx, const int iqs, const TAB * __restrict__ tab, wdec<type> & o) {
    if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;
        const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const int qh = bq3->qh[iqs/2];
        const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gx = tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
            const int gy = tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
            const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);
            o.w[l0 + 0] = __vsub4(gx ^ signs0, signs0);
            o.w[l0 + 1] = __vsub4(gy ^ signs1, signs1);
        }
        o.ls = 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        o.d  = __half2float(bq3->d);
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int gx = tab[q3[l0 + 0]];
            const int gy = tab[q3[l0 + 1]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            o.w[l0 + 0] = __vsub4(gx ^ signs0, signs0);
            o.w[l0 + 1] = __vsub4(gy ^ signs1, signs1);
        }
        o.ls = aux32 >> 28;
        o.d  = __half2float(bq3->d);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;
        const int q2 = get_int_b2(bq2->qs, iqs);
        const uint8_t * aux8 = (const uint8_t *) &q2;
        const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2 *) tab)[aux8[k0/2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            o.w[k0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            o.w[k0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        o.ls = aux32 >> 27 | 1;
        o.d  = __half2float(bq2->d);
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;
        const int       qs_packed = get_int_b2(bq1->qs, iqs);
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const int qh = bq1->qh[iqs];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int grid = tab[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];
            o.w[l0 + 0] = (grid >> 0) & 0x0F0F0F0F;
            o.w[l0 + 1] = (grid >> 4) & 0x0F0F0F0F;
        }
        o.d     = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
        o.delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    }
}

// same value as ggml's vec_dot for the sub-block, from the decoded weights and the 8 ints u of the activation block
template <ggml_type type>
static __device__ __forceinline__ float mv_dot(const wdec<type> & o, const int * u, const block_q8_1 * __restrict__ yb, const bool fl = false) {
    int sumi = 0;
    if (fl) {   // float math: one fma per product, exact (the sum fits 24 bits)
        float sf = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            sf += (float) (int8_t) (o.w[k/4] >> (8*(k%4))) * (float) (int8_t) (u[k/4] >> (8*(k%4)));
        }
        sumi = (int) sf;
    } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        sumi = ggml_cuda_dp4a(o.w[k], u[k], sumi);
    }
    }
    if constexpr (type == GGML_TYPE_IQ3_S) {
        sumi *= o.ls;
        return (o.d * __low2float(yb->ds)) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        sumi = (o.ls*sumi + sumi/2)/2;
        return (o.d * __low2float(yb->ds)) * sumi;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        sumi = sumi * o.ls / 8;
        return (o.d * __low2float(yb->ds)) * sumi;
    } else {
        const float2 ds = __half22float2(yb->ds);
        return o.d * (ds.x*sumi + ds.y*o.delta);
    }
}

template <ggml_type type> static constexpr __host__ __device__ int mv_tab_n() {
    return type == GGML_TYPE_IQ3_S ? 512 : type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ2_XXS ? 512 : NGRID_IQ1S;
}
template <ggml_type type> static __device__ __forceinline__ const uint32_t * mv_tab() {
    if constexpr (type == GGML_TYPE_IQ3_S)   return iq3s_grid;
    if constexpr (type == GGML_TYPE_IQ3_XXS) return iq3xxs_grid;
    if constexpr (type == GGML_TYPE_IQ2_XXS) return (const uint32_t *) iq2xxs_grid;
    return iq1s_grid_gpu;
}

template <ggml_type type, int ncols_dst, int nwarps, int rpb, int DEC>
__launch_bounds__(nwarps*32, 1)
static __global__ void mv(const void * __restrict__ vx, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rpb*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    __shared__ uint32_t stab[DEC == 2 ? mv_tab_n<type>() : 1];
    const uint32_t * tab = mv_tab<type>();
    if constexpr (DEC == 2) {
        for (int i = tid; i < mv_tab_n<type>(); i += nwarps*warp_size) {
            stab[i] = tab[i];
        }
        __syncthreads();
        tab = stab;
    }

    float tmp[ncols_dst][rpb] = {{0.0f}};
    const int kbx_offset = row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (tid % (qi/vdr));
        if constexpr (DEC == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        } else {
            wdec<type> o[rpb];
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                mv_decode<type>(vx, kbx_offset + i*stride_row_x + kbx, kqs, tab, o[i]);
            }
            const int sub = kqs / vdr;   // the 32-weight sub-block: iqs (iq1) or iqs/2
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const block_q8_1 * yb = &y[j*stride_col_y + kby + sub];
                int u[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u[k] = get_int_b4(yb->qs, k);
                }
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    tmp[j][i] += mv_dot<type>(o[i], u, yb, DEC == 3);
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rpb][warp_size];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if (threadIdx.x == i) {
                dst[j*stride_col_dst + row0 + i] = tmp[j][i];
            }
        }
    }
}

// ---- host
static const int M = 4096, K = 14336, RD = 256;   // RD distinct quantized rows, tiled

struct variant { std::string name; void (*launch)(const void *, const block_q8_1 *, float *, cudaStream_t); std::vector<double> us; double err = 0, dref = 0; };

template <int nwarps, int rpb, int DEC>
static void launch_mv(const void * vx, const block_q8_1 * y, float * dst, cudaStream_t) {
    mv<TY, NC, nwarps, rpb, DEC><<<M/rpb, dim3(32, nwarps, 1)>>>(vx, y, dst, K, K/ggml_cuda_type_traits<TY>::qk, K/QK8_1, M);
}
static void launch_ref(const void * vx, const block_q8_1 * y, float * dst, cudaStream_t stream) {
    const mmvq_parameter_table_id table_id = MMVQ_PARAMETERS_GENERIC;
    std::pair<dim3, dim3> dims = calc_launch_params<TY>(NC, M, 1, 1, 32, table_id);
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_mm_fusion_args_device fusion{};
    (void) stream;
    mul_mat_vec_q<TY, NC, false><<<dims.first, dims.second>>>(vx, (const void *) y, (const int32_t *) nullptr, fusion, dst,
        (uint32_t) K, one, (uint32_t) (K/ggml_cuda_type_traits<TY>::qk), (uint32_t) (K/QK8_1), (uint32_t) M, one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u);
}

static __global__ void flush_k(int * p, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0, passes = argc > 2 ? atoi(argv[2]) : 5, reps = argc > 3 ? atoi(argv[3]) : 20;
    const char * filter = argc > 4 ? argv[4] : "";
    CK(cudaSetDevice(dev));
    const char * tname = ggml_type_name(TY);
    const size_t bs = ggml_type_size(TY), row_bytes = bs*(K/ggml_blck_size(TY));

    // weights: RD rows of gaussian data through ggml's quantizer (cached), tiled to M rows
    std::vector<uint8_t> wq(RD*row_bytes);
    std::vector<float> wf((size_t) RD*K);
    char cache[256]; snprintf(cache, sizeof(cache), "/tmp/claude-1000/iqmv-w-%s.bin", tname);
    FILE * f = fopen(cache, "rb");
    if (!f || fread(wq.data(), 1, wq.size(), f) != wq.size()) {
        std::mt19937 rng(1234); std::normal_distribution<float> nd(0.0f, 0.02f);
        for (float & v : wf) v = nd(rng);
        ggml_quantize_init(TY);
        ggml_quantize_chunk(TY, wf.data(), wq.data(), 0, RD, K, nullptr);
        FILE * g = fopen(cache, "wb"); fwrite(wq.data(), 1, wq.size(), g); fclose(g);
    }
    if (f) fclose(f);
    ggml_get_type_traits(TY)->to_float(wq.data(), wf.data(), (int64_t) RD*K);

    // activations: NC columns, block_q8_1 as quantize_q8_1 makes them
    std::vector<block_q8_1> yq((size_t) NC*K/QK8_1);
    std::vector<float> yf((size_t) NC*K);
    {
        std::mt19937 rng(99); std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t b = 0; b < yq.size(); ++b) {
            float x[QK8_1], amax = 0; int sum = 0;
            for (int i = 0; i < QK8_1; ++i) { x[i] = nd(rng); amax = std::max(amax, fabsf(x[i])); }
            const float d = amax/127.0f;
            for (int i = 0; i < QK8_1; ++i) { const int q = (int) roundf(x[i]/d); yq[b].qs[i] = q; sum += q; yf[b*QK8_1 + i] = q*ggml_fp16_to_fp32(ggml_fp32_to_fp16(d)); }
            const ggml_fp16_t hh[2] = { ggml_fp32_to_fp16(d), ggml_fp32_to_fp16(d*sum) }; memcpy(&yq[b].ds, hh, 4);   // bits, not a numeric conversion to half
        }
    }
    std::vector<double> ref((size_t) NC*RD);
    double rms = 0;
    for (int j = 0; j < NC; ++j) for (int r = 0; r < RD; ++r) {
        double s = 0;
        for (int c = 0; c < K; ++c) s += (double) wf[(size_t) r*K + c]*yf[(size_t) j*K + c];
        ref[j*RD + r] = s; rms += s*s;
    }
    rms = sqrt(rms/ref.size());

    void * dw; block_q8_1 * dy; float * dd; int * dfl; const int NFL = 32 << 20;
    CK(cudaMalloc(&dw, M*row_bytes)); CK(cudaMalloc(&dy, yq.size()*sizeof(block_q8_1))); CK(cudaMalloc(&dd, sizeof(float)*M*NC)); CK(cudaMalloc(&dfl, sizeof(int)*NFL));
    for (int t = 0; t < M/RD; ++t) CK(cudaMemcpy((char *) dw + t*RD*row_bytes, wq.data(), RD*row_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, yq.data(), yq.size()*sizeof(block_q8_1), cudaMemcpyHostToDevice));
    CK(cudaMemset(dfl, 0, sizeof(int)*NFL));

    std::vector<variant> vs;
    vs.push_back({"REF", launch_ref});
#define V(w, r, d) vs.push_back({"w" #w "r" #r "d" #d, launch_mv<w, r, d>});
#define VR(w, r) V(w, r, 0) V(w, r, 1) V(w, r, 2)
#define VW(w) VR(w, 1) VR(w, 2) VR(w, 4) VR(w, 8)
    VW(1) VW(2) VW(3) VW(4) V(1, 8, 3) V(2, 4, 3) V(1, 16, 1) V(1, 16, 2) V(2, 16, 1) V(2, 16, 2)   // 16 rows: 3+ warps exceed the shared memory at 8 columns
    if (*filter) vs.erase(std::remove_if(vs.begin() + 1, vs.end(), [&](const variant & v) { return !strstr(filter, v.name.c_str()); }), vs.end());

    std::vector<float> out((size_t) M*NC), out_ref;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int p = 0; p < passes; ++p) {
        for (size_t q = 0; q < vs.size(); ++q) {
            variant & v = vs[(q + p*7) % vs.size()];   // rotate the order between passes
            flush_k<<<NFL/256, 256>>>(dfl, NFL);   // 128 MB touched: L2 holds none of the weights
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int r = 0; r < reps; ++r) v.launch(dw, dy, dd, 0);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            v.us.push_back(ms*1000.0/reps);
        }
    }
    for (variant & v : vs) {   // check after timing
        CK(cudaMemset(dd, 0, sizeof(float)*M*NC));
        v.launch(dw, dy, dd, 0);
        CK(cudaMemcpy(out.data(), dd, sizeof(float)*M*NC, cudaMemcpyDeviceToHost));
        if (out_ref.empty()) out_ref = out;
        for (int j = 0; j < NC; ++j) for (int r = 0; r < M; ++r) {
            v.err  = std::max(v.err,  fabs(out[(size_t) j*M + r] - ref[j*RD + r % RD])/rms);
            v.dref = std::max(v.dref, fabs((double) out[(size_t) j*M + r] - out_ref[(size_t) j*M + r])/rms);
        }
        std::sort(v.us.begin(), v.us.end());
        printf("%s n=%d %-8s %7.1f %7.1f %7.1f err %.1e dref %.1e\n", tname, NC, v.name.c_str(), v.us[v.us.size()/2], v.us.front(), v.us.back(), v.err, v.dref);
    }
    return 0;
}
