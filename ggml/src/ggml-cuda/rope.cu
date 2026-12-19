#include "../ggml-det-math.h"
#include "convert.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/common-math.cuh"
#include "cpy-utils.cuh"
#include "ggml.h"
#include "rope.cuh"

struct rope_corr_dims {
    float v[2];
};


struct mrope_sections {
    int v[4];
};

static __device__ float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template<bool forward>
static __device__ void rope_yarn(
        const float theta_extrap, const float freq_scale, const rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
        float mscale, float & cos_theta, float & sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * ggml_det_logf(ggml_det_div(1.0f, freq_scale));
    }
    float sin_raw, cos_raw;
    ggml_det_sincosf(theta, &sin_raw, &cos_raw);   // fast-math sinf/cosf cannot be reproduced on the CPU
    cos_theta = cos_raw * mscale;
    sin_theta = sin_raw * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_norm(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 + i1 * s01 + i2 * s02 + i3 * s03;
    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0;
        idst += row_indices[i2] * set_rows_stride;
    }

    const auto & store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            float2 v = make_float2(x0, x1);
            ggml_cuda_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<half, D>) {
            half2 v = make_half2(x0, x1);
            ggml_cuda_memcpy_1<4>(dst + idst, &v);
        } else if constexpr (std::is_same_v<nv_bfloat16, D>) {
            const __align__(4) nv_bfloat16 v[2] = { ggml_cuda_cast<nv_bfloat16>(x0), ggml_cuda_cast<nv_bfloat16>(x1) };
            ggml_cuda_memcpy_1<sizeof(v)>(dst + idst, v);
        } else {   // fork: f8_e4m3 cache (fused set_rows): the conversion set-rows.cu uses, so fused == unfused
            const __align__(2) D v[2] = { ggml_cuda_cast<D>(x0), ggml_cuda_cast<D>(x1) };
            ggml_cuda_memcpy_1<sizeof(v)>(dst + idst, v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        store_coaelsced(ggml_cuda_cast<float>(x[ix + 0]), ggml_cuda_cast<float>(x[ix + 1]));
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*ggml_det_powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + 1]);

    store_coaelsced(x0 * cos_theta - x1 * sin_theta, x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_neox(const T *            x,
                                 D *                  dst,
                                 const int            ne00,
                                 const int            ne01,
                                 const int            ne02,
                                 const int            s01,
                                 const int            s02,
                                 const int            s03,
                                 const int            s1,
                                 const int            s2,
                                 const int            s3,
                                 const int            n_dims,
                                 const int            n_offs,
                                 const int32_t *      pos,
                                 const float          freq_scale,
                                 const float          ext_factor,
                                 const float          attn_factor,
                                 const rope_corr_dims corr_dims,
                                 const float          theta_scale,
                                 const float *        freq_factors,
                                 const int64_t *      row_indices,
                                 const int            set_rows_stride,
                                 const bool           inplace) {
    ggml_cuda_pdl_lc();
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;
    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0 / 2 + 0] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_cuda_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2]*ggml_det_powf(theta_scale, iw/2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]          = ggml_cuda_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs/2 + n_dims / 2] = ggml_cuda_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

static __device__ __forceinline__ int rope_mrope_pos_idx(
        const int iw, const int channel, const int nchannels,
        const mrope_sections sections, const bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static __global__ void rope_multi(const T *            x,
                                  D *                  dst,
                                  const int            ne00,
                                  const int            ne01,
                                  const int            ne02,
                                  const int            s01,
                                  const int            s02,
                                  const int            s03,
                                  const int            s1,
                                  const int            s2,
                                  const int            s3,
                                  const int            n_dims,
                                  const int            n_offs,
                                  const int32_t *      pos,
                                  const float          freq_scale,
                                  const float          ext_factor,
                                  const float          attn_factor,
                                  const rope_corr_dims corr_dims,
                                  const float          theta_scale,
                                  const float *        freq_factors,
                                  const mrope_sections sections,
                                  const bool           is_imrope,
                                  const int64_t *      row_indices,
                                  const int            set_rows_stride,
                                  const bool           inplace) {
    const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();

    // Fusion optimization: ROPE + VIEW + SET_ROWS.
    // The rope output is viewed as a 1D tensor and offset based on a row index in row_indices.
    if (set_rows_stride != 0) {
        idst = i1 * s1 + i0 / 2;
        idst += row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        if (inplace) {
            return;
        }
        dst[idst + i0/2 + 0] = ggml_cuda_cast<D>(x[ix + i0/2 + 0]);
        dst[idst + i0/2 + 1] = ggml_cuda_cast<D>(x[ix + i0/2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[rope_mrope_pos_idx(iw, i2, ne02, sections, is_imrope)] * ggml_det_powf(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = ggml_cuda_cast<float>(x[ix + n_offs/2 + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_offs/2 + n_dims/2]);

    dst[idst + n_offs/2 + 0]        = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_offs/2 + n_dims/2] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
}

template <bool forward, bool has_ff, typename T>
static __global__ void rope_vision(const T *            x,
                                   T *                  dst,
                                   const int            ne00,
                                   const int            ne01,
                                   const int            ne02,
                                   const int            s01,
                                   const int            s02,
                                   const int            s03,
                                   const int            s1,
                                   const int            s2,
                                   const int            s3,
                                   const int            n_dims,
                                   const int32_t *      pos,
                                   const float          freq_scale,
                                   const float          ext_factor,
                                   const float          attn_factor,
                                   const rope_corr_dims corr_dims,
                                   const float          theta_scale,
                                   const float *        freq_factors,
                                   const mrope_sections sections) {
    const int i0 = 2*(blockDim.y*blockIdx.y + threadIdx.y);

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = blockDim.x*blockIdx.x + threadIdx.x;

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int       idst = i0 / 2 + i1 * s1  + i2 * s2  + i3 * s3;
    const int ix   = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    ggml_cuda_pdl_sync();
    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base  = pos[i2] * ggml_det_powf(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base  = pos[i2 + ne02] * ggml_det_powf(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
    const float x1 = ggml_cuda_cast<float>(x[ix + n_dims]);

    dst[idst + 0]      = ggml_cuda_cast<T>(x0*cos_theta - x1*sin_theta);
    dst[idst + n_dims] = ggml_cuda_cast<T>(x0*sin_theta + x1*cos_theta);
}

// fork: values per block of the fused quantized cache: 32 for q8_0 / q4_0, QK_TBQ3_0 for tbq3_0
template <typename B>
static constexpr int rope_quant_qk = std::is_same_v<B, float> ? 1 : std::is_same_v<B, block_tbq3_0> ? QK_TBQ3_0 : QK8_0;   // float: a plain f32 row (the query)

// fork: the q8_0 / q4_0 / tbq3_0 block set-rows.cu writes (cpy-utils.cuh), the same function so a fused write is the unfused one bit for bit
template <typename B>
static __device__ __forceinline__ void rope_quantize_block(const float * x, B * y) {
    if constexpr (std::is_same_v<B, float>) {
        *y = *x;
    } else if constexpr (std::is_same_v<B, block_q8_0>) {
        quantize_f32_q8_0_block(x, y);
    } else if constexpr (std::is_same_v<B, block_q4_0>) {
        quantize_f32_q4_0_block(x, y);
    } else {
        static_assert(std::is_same_v<B, block_tbq3_0>, "q8_0, q4_0 or tbq3_0");
        quantize_f32_tbq3_0_block(x, y);
    }
}

// fork: the Hadamard rotation of a quantized cache (llama_mul_mat_hadamard, run by fwht.cu) on the staged row: each n_rot chunk scaled, then the butterflies
// in fwht_cuda's order (stage h = 1, 2, ..., n_rot/2; lower = a + b, upper = a - b), so the fused row equals the unfused one bit for bit. n_rot 0: no rotation.
static __device__ __forceinline__ void rope_hadamard_row(float * s, const int n, const int n_rot, const float scale, const int tid, const int nt) {
    if (n_rot == 0) {
        return;
    }
    for (int i = tid; i < n; i += nt) {
        s[i] *= scale;
    }
    __syncthreads();
    for (int h = 1; h < n_rot; h *= 2) {
        for (int k = tid; k < n/2; k += nt) {   // pair k: lower index i (bit h clear) of its chunk
            const int i = (k / h) * 2*h + k % h;
            const float a = s[i];
            const float b = s[i + h];
            s[i]     = a + b;
            s[i + h] = a - b;
        }
        __syncthreads();
    }
}

// fork: fused ROPE + VIEW + SET_ROWS into a q8_0 / q4_0 cache. One CUDA block per rope row (a head of a token): the roped row is staged in shared memory with
// rope_norm's / rope_neox's math (neox pairs i and i + n_dims/2, so a row's blocks need the whole row), then thread b quantizes block b (32 values; QK_TBQ3_0 for tbq3_0).
// F32 rope only (an F16 rope's unfused output is rounded to F16 before set_rows quantizes it); ne00 a multiple of the block (ggml_cuda_should_fuse_rope_set_rows, ggml_cuda_fuse_rope_hdmd_n_rot).
template <bool has_ff, bool neox, typename B>
static __global__ void rope_set_rows_quant(const float *        x,
                                           B *                  dst,
                                           const int            ne00,
                                           const int            ne01,
                                           const int            s01,
                                           const int            s02,
                                           const int            n_dims,
                                           const int            n_offs,
                                           const int32_t *      pos,
                                           const float          freq_scale,
                                           const float          ext_factor,
                                           const float          attn_factor,
                                           const rope_corr_dims corr_dims,
                                           const float          theta_scale,
                                           const float *        freq_factors,
                                           const int64_t *      row_indices,
                                           const int64_t        set_rows_stride,
                                           const int            n_rot,
                                           const float          rot_scale) {
    extern __shared__ float s_row[];
    const int i1 = blockIdx.x % ne01;
    const int i2 = blockIdx.x / ne01;
    const float * xr = x + (int64_t) i1*s01 + (int64_t) i2*s02;

    for (int i0 = 2*threadIdx.x; i0 < ne00; i0 += 2*blockDim.x) {
        if (i0 < n_offs || i0 >= n_offs + n_dims) {
            s_row[i0 + 0] = xr[i0 + 0];
            s_row[i0 + 1] = xr[i0 + 1];
            continue;
        }
        const int iw = i0 - n_offs;
        const float theta_base  = pos[i2]*ggml_det_powf(theta_scale, iw/2.0f);
        const float freq_factor = has_ff ? freq_factors[iw/2] : 1.0f;
        float cos_theta;
        float sin_theta;
        rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);
        const int a = neox ? n_offs + iw/2 : i0;
        const int b = neox ? a + n_dims/2  : i0 + 1;
        const float x0 = xr[a];
        const float x1 = xr[b];
        s_row[a] = x0 * cos_theta - x1 * sin_theta;
        s_row[b] = x0 * sin_theta + x1 * cos_theta;
    }
    __syncthreads();
    rope_hadamard_row(s_row, ne00, n_rot, rot_scale, threadIdx.x, blockDim.x);

    constexpr int qk = rope_quant_qk<B>;
    B * d = dst + (row_indices ? row_indices[i2] : i2)*set_rows_stride + (int64_t) i1*(ne00/qk);   // no row indices: token i2's row (a contiguous f32 out)
    for (int ib = threadIdx.x; ib < ne00/qk; ib += blockDim.x) {
        rope_quantize_block(s_row + ib*qk, d + ib);
    }
}

template <typename B>
static void rope_set_rows_quant_cuda(const float * x, B * dst, const int ne00, const int ne01, const int s01, const int s02, const int n_dims,
                                     const int n_offs, const int nr, const int32_t * pos, const float freq_scale, const float freq_base,
                                     const float ext_factor, const float attn_factor, const rope_corr_dims corr_dims, const float * freq_factors,
                                     const int64_t * row_indices, const int64_t set_rows_stride, const bool neox, const int n_rot, cudaStream_t stream) {
    GGML_ASSERT(ne00 % rope_quant_qk<B> == 0 && (n_rot == 0 || ne00 % n_rot == 0));
    const float  rot_scale   = n_rot ? 1 / sqrtf(n_rot) : 1.0f;   // fwht.cu's scale
    const float  theta_scale = powf(freq_base, -2.0f / n_dims);
    const dim3   block_dims(std::min(ne00/2, CUDA_ROPE_BLOCK_SIZE), 1, 1);
    const size_t shmem = (size_t) ne00*sizeof(float);
    auto launch = [&](auto kernel) {
        kernel<<<nr, block_dims, shmem, stream>>>(x, dst, ne00, ne01, s01, s02, n_dims, n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                                                   theta_scale, freq_factors, row_indices, set_rows_stride, n_rot, rot_scale);
    };
    if (neox) {
        if (freq_factors) { launch(rope_set_rows_quant<true,  true,  B>); } else { launch(rope_set_rows_quant<false, true,  B>); }
    } else {
        if (freq_factors) { launch(rope_set_rows_quant<true,  false, B>); } else { launch(rope_set_rows_quant<false, false, B>); }
    }
}

template <bool forward, typename T, typename D>
static void rope_norm_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        rope_norm<forward, false><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        rope_norm<forward, true><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_neox_cuda(const T *            x,
                           D *                  dst,
                           const int            ne00,
                           const int            ne01,
                           const int            ne02,
                           const int            s01,
                           const int            s02,
                           const int            s03,
                           const int            s1,
                           const int            s2,
                           const int            s3,
                           const int            n_dims,
                           const int            n_offs,
                           const int            nr,
                           const int32_t *      pos,
                           const float          freq_scale,
                           const float          freq_base,
                           const float          ext_factor,
                           const float          attn_factor,
                           const rope_corr_dims corr_dims,
                           const float *        freq_factors,
                           const int64_t *      row_indices,
                           const int            set_rows_stride,
                           const bool           inplace,
                           cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const ggml_cuda_kernel_launch_params launch_params = {block_nums, block_dims, 0, stream};

    if (freq_factors == nullptr) {
        ggml_cuda_kernel_launch(rope_neox<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    } else {
        ggml_cuda_kernel_launch(rope_neox<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T, typename D>
static void rope_multi_cuda(const T *            x,
                            D *                  dst,
                            const int            ne00,
                            const int            ne01,
                            const int            ne02,
                            const int            s01,
                            const int            s02,
                            const int            s03,
                            const int            s1,
                            const int            s2,
                            const int            s3,
                            const int            n_dims,
                            const int            n_offs,
                            const int            nr,
                            const int32_t *      pos,
                            const float          freq_scale,
                            const float          freq_base,
                            const float          ext_factor,
                            const float          attn_factor,
                            const rope_corr_dims corr_dims,
                            const float *        freq_factors,
                            const mrope_sections sections,
                            const bool           is_imrope,
                            const int64_t *      row_indices,
                            const int            set_rows_stride,
                            const bool           inplace,
                            cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, false, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    } else {
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        ggml_cuda_kernel_launch(rope_multi<forward, true, T, D>, launch_params,
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride, inplace);
    }
}

template <bool forward, typename T>
static void rope_vision_cuda(const T *            x,
                             T *                  dst,
                             const int            ne00,
                             const int            ne01,
                             const int            ne02,
                             const int            s01,
                             const int            s02,
                             const int            s03,
                             const int            s1,
                             const int            s2,
                             const int            s3,
                             const int            n_dims,
                             const int            nr,
                             const int32_t *      pos,
                             const float          freq_scale,
                             const float          freq_base,
                             const float          ext_factor,
                             const float          attn_factor,
                             const rope_corr_dims corr_dims,
                             const float *        freq_factors,
                             const mrope_sections sections,
                             cudaStream_t         stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dim3 block_dims(1, CUDA_ROPE_BLOCK_SIZE, 1);
    const int  n_blocks_x = (ne00 + 2 * CUDA_ROPE_BLOCK_SIZE - 1) / (2 * CUDA_ROPE_BLOCK_SIZE);
    const dim3 block_nums(nr, n_blocks_x, 1);
    // break down (head_dim, heads, seq) into (CUDA_ROPE_BLOCK_SIZE, x, heads * seq)
    // where x ~= ceil(head_dim / CUDA_ROPE_BLOCK_SIZE);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    if (freq_factors == nullptr) {
        rope_vision<forward, false, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    } else {
        rope_vision<forward, true, T><<<block_nums, block_dims, 0, stream>>>(
            x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims, pos, freq_scale, ext_factor,
            attn_factor, corr_dims, theta_scale, freq_factors, sections);
    }
}

template <bool forward>
void ggml_cuda_op_rope_impl(ggml_backend_cuda_context & ctx,
                            ggml_tensor *               dst,
                            const ggml_tensor *         fused_out = nullptr,
                            const int                   n_rot     = 0,     // fork: the Hadamard rotation between rope and set_rows (fused)
                            ggml_tensor *               rot_out   = nullptr) {   // fork: rope + rotation into this f32 tensor (no set_rows)
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const float * src0_d = (const float *)src0->data;
    const float * src1_d = (const float *)src1->data;

    void *          dst_d           = dst->data;
    const int64_t * row_indices     = nullptr;
    ggml_type       dst_type        = dst->type;
    int             set_rows_stride = 0;

    // fused_out is the SET_ROWS (ROPE+VIEW+SET_ROWS) or the CPY (ROPE+CPY) that takes the rope result, it is written instead of dst
    if (fused_out != nullptr) {
        GGML_ASSERT(forward);
        dst_d    = fused_out->data;
        dst_type = fused_out->type;
        if (fused_out->op == GGML_OP_SET_ROWS) {
            row_indices     = (const int64_t *) fused_out->src[1]->data;
            set_rows_stride = fused_out->nb[1] / ggml_type_size(fused_out->type);
        }
    }
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    // When not fused, src0 and dst types must match
    // When fused (ROPE+VIEW+SET_ROWS or ROPE+CPY), the fused output can have another type (dst_type), the dispatch below checks the type pairs
    GGML_ASSERT(src0->type == dst->type || (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const int n_offs     = ((int32_t *) dst->op_params)[15];
    mrope_sections sections;

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = dst_d == src0->data;

    // RoPE alteration for extended context
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 || sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00/2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t * pos = (const int32_t *) src1_d;

    const float * freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *) src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (rot_out != nullptr) {   // fork: rope + the Hadamard rotation of a quantized cache, f32 out (the query: ggml_cuda_fuse_rope_hdmd_q_fork)
        GGML_ASSERT(fused_out == nullptr && n_rot > 0 && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && !is_mrope && !is_vision && src0->ne[3] == 1);
        rope_set_rows_quant_cuda((const float *) src0_d, (float *) rot_out->data, ne00, ne01, s01, s02, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                 ext_factor, attn_factor, corr_dims, freq_factors, nullptr, ne00*ne01, is_neox, n_rot, stream);
    } else if (dst_type == GGML_TYPE_Q8_0 || dst_type == GGML_TYPE_Q4_0 || dst_type == GGML_TYPE_TBQ3_0) {   // fork: fused into a quantized cache (ggml_cuda_should_fuse_rope_set_rows)
        GGML_ASSERT(fused_out != nullptr && fused_out->op == GGML_OP_SET_ROWS && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && !is_mrope && !is_vision);
        if (dst_type == GGML_TYPE_Q8_0) {
            rope_set_rows_quant_cuda((const float *) src0_d, (block_q8_0 *) dst_d, ne00, ne01, s01, s02, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims, freq_factors, row_indices, set_rows_stride, is_neox, n_rot, stream);
        } else if (dst_type == GGML_TYPE_Q4_0) {
            rope_set_rows_quant_cuda((const float *) src0_d, (block_q4_0 *) dst_d, ne00, ne01, s01, s02, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims, freq_factors, row_indices, set_rows_stride, is_neox, n_rot, stream);
        } else {
            rope_set_rows_quant_cuda((const float *) src0_d, (block_tbq3_0 *) dst_d, ne00, ne01, s01, s02, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims, freq_factors, row_indices, set_rows_stride, is_neox, n_rot, stream);
        }
    } else if (is_neox) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F8_E4M3) {   // fork: fused into an f8_e4m3 cache
            rope_neox_cuda<forward, float, ggml_fp8_e4m3_t>((const float *) src0_d, (ggml_fp8_e4m3_t *) dst_d, ne00, ne01, ne02, s01, s02,
                                                            s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                            ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                            set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_neox_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_neox_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_neox_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_mrope && !is_vision) {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                   s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                   ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                   row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                  row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F8_E4M3) {   // fork: fused into an f8_e4m3 cache
            rope_multi_cuda<forward, float, ggml_fp8_e4m3_t>((const float *) src0_d, (ggml_fp8_e4m3_t *) dst_d, ne00, ne01, ne02, s01, s02,
                                                             s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                             ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                             row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                 row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_multi_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                               s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                               ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                               row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_multi_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                        row_indices, set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_multi_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                         s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                         ext_factor, attn_factor, corr_dims, freq_factors, sections, is_imrope,
                                                         row_indices, set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else if (is_vision) {
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_cuda<forward>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_cuda<forward>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            rope_vision_cuda<forward>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02, s03, s1,
                                      s2, s3, n_dims, nr, pos, freq_scale, freq_base, ext_factor, attn_factor,
                                      corr_dims, freq_factors, sections, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    } else {
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, float, float>((const float *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                  s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                  ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                  set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, float, half>((const float *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                 s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                 ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                 set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F8_E4M3) {   // fork: fused into an f8_e4m3 cache
            rope_norm_cuda<forward, float, ggml_fp8_e4m3_t>((const float *) src0_d, (ggml_fp8_e4m3_t *) dst_d, ne00, ne01, ne02, s01, s02,
                                                            s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                            ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                            set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, half, half>((const half *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
            rope_norm_cuda<forward, nv_bfloat16, nv_bfloat16>((const nv_bfloat16 *) src0_d, (nv_bfloat16 *) dst_d, ne00, ne01, ne02, s01, s02,
                                                              s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                              ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                              set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
            rope_norm_cuda<forward, nv_bfloat16, half>((const nv_bfloat16 *) src0_d, (half *) dst_d, ne00, ne01, ne02, s01, s02,
                                                       s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                       ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                       set_rows_stride, inplace, stream);
        } else if (src0->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
            rope_norm_cuda<forward, nv_bfloat16, float>((const nv_bfloat16 *) src0_d, (float *) dst_d, ne00, ne01, ne02, s01, s02,
                                                        s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                                        ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                                                        set_rows_stride, inplace, stream);
        } else {
            GGML_ABORT("fatal error");
        }
    }
}

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<true>(ctx, dst);
}

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_rope_impl<false>(ctx, dst);
}

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * out, int n_rot) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, out, n_rot);
}

// fork: ROPE + RESHAPE + MUL_MAT(Hadamard) + RESHAPE (the query of a quantized cache): the rotated rope rows into out (the MUL_MAT)
void ggml_cuda_op_rope_hdmd_f32_fork(ggml_backend_cuda_context & ctx, ggml_tensor * rope, ggml_tensor * out, int n_rot) {
    ggml_cuda_op_rope_impl<true>(ctx, rope, nullptr, n_rot, out);
}

// fork: MUL_MAT(Hadamard) + RESHAPE + VIEW + SET_ROWS (the value of a quantized cache, no rope): x [ne00, ne01, tokens] contiguous f32, rotated and
// quantized into the cache rows, the rope kernel's staging with no rotary dims
void ggml_cuda_op_hdmd_set_rows_fork(ggml_backend_cuda_context & ctx, const float * x, int64_t ne00, int64_t ne01, int64_t ne02, const ggml_tensor * set_rows, int n_rot) {
    const int64_t * row_indices = (const int64_t *) set_rows->src[1]->data;
    const int64_t   stride      = set_rows->nb[1] / ggml_type_size(set_rows->type);
    const rope_corr_dims corr_dims = {};
    const int nr = (int) (ne01*ne02);
#define HDMD_V(B) rope_set_rows_quant_cuda(x, (B *) set_rows->data, (int) ne00, (int) ne01, (int) ne00, (int) (ne00*ne01), 0, 0, nr, nullptr, 1.0f, 1.0f, \
                                           0.0f, 1.0f, corr_dims, nullptr, row_indices, stride, false, n_rot, ctx.stream())
    switch (set_rows->type) {
        case GGML_TYPE_Q8_0:   HDMD_V(block_q8_0);   break;
        case GGML_TYPE_Q4_0:   HDMD_V(block_q4_0);   break;
        case GGML_TYPE_TBQ3_0: HDMD_V(block_tbq3_0); break;
        default: GGML_ABORT("hdmd set_rows: q8_0, q4_0 or tbq3_0");
    }
#undef HDMD_V
}

// fused RMS_NORM + MUL + ROPE (+ VIEW + SET_ROWS or + CPY)
// one block per row: block_reduce gives the norm scale, then each thread applies mul and rope to the elements it owns
template <int block_size, bool has_ff, typename T, typename D, bool supports_mrope>
static __global__ void rms_norm_mul_rope(
        const T * x, D * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope,
        const int n_rot, const float rot_scale) {   // fork: the Hadamard rotation before a quantized cache (rope_hadamard_row), n_rot 0: none
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc = x + sample*s03 + channel*s02 + row*s01;

            const uint32_t mul_row     = fastmodulo(row,     mul_nrows_packed);
            const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
            const uint32_t mul_sample  = fastmodulo(sample,  mul_nsamples_packed);
            const float * mulc = mul + mul_sample*mul_s03 + mul_channel*mul_s02 + mul_row*mul_s01;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = ggml_cuda_cast<float>(xc[col]);
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float scale = rsqrtf(tmp/ncols + eps);

            if constexpr (std::is_same_v<D, block_q8_0> || std::is_same_v<D, block_q4_0> || std::is_same_v<D, block_tbq3_0>) {
                // fork: into a q8_0 / q4_0 cache (set_rows only, no mrope, ncols % 32 == 0): the row staged behind s_sum, then one thread per block (32 values, QK_TBQ3_0 for tbq3_0)
                // quantizes it as set-rows.cu does (rope_set_rows_quant)
                float * s_row = s_sum + 32;
                for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                    const int ix0 = is_neox && i0 < n_dims ? i0/2              : i0 + 0;
                    const int ix1 = is_neox && i0 < n_dims ? i0/2 + n_dims/2   : i0 + 1;
                    const float x0 = scale * ggml_cuda_cast<float>(xc[ix0]) * mulc[fastmodulo(ix0, mul_ncols_packed)];
                    const float x1 = scale * ggml_cuda_cast<float>(xc[ix1]) * mulc[fastmodulo(ix1, mul_ncols_packed)];
                    if (i0 >= n_dims) {
                        s_row[ix0] = x0;
                        s_row[ix1] = x1;
                        continue;
                    }
                    const float theta_base  = pos[channel]*ggml_det_powf(theta_scale, i0/2.0f);
                    const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;
                    float cos_theta;
                    float sin_theta;
                    rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);
                    s_row[ix0] = x0*cos_theta - x1*sin_theta;
                    s_row[ix1] = x0*sin_theta + x1*cos_theta;
                }
                __syncthreads();
                rope_hadamard_row(s_row, ncols, n_rot, rot_scale, tid, block_size);
                constexpr int qk = rope_quant_qk<D>;
                D * dq = dst + row_indices[channel]*set_rows_stride + row*s1/qk;
                for (int ib = tid; ib < ncols/qk; ib += block_size) {
                    rope_quantize_block(s_row + ib*qk, dq + ib);
                }
                __syncthreads();   // s_row and s_sum are written again for the next channel
            } else {
            int64_t idst = sample*s3 + channel*s2 + row*s1;
            if (set_rows_stride != 0) {
                idst = row*s1 + row_indices[channel]*set_rows_stride;
            }
            D * dstc = dst + idst;

            for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
                int ix0;
                int ix1;
                if ((is_neox || (supports_mrope && is_mrope)) && i0 < n_dims) {
                    ix0 = i0/2;
                    ix1 = i0/2 + n_dims/2;
                } else {
                    ix0 = i0 + 0;
                    ix1 = i0 + 1;
                }

                const float x0 = scale * ggml_cuda_cast<float>(xc[ix0]) * mulc[fastmodulo(ix0, mul_ncols_packed)];
                const float x1 = scale * ggml_cuda_cast<float>(xc[ix1]) * mulc[fastmodulo(ix1, mul_ncols_packed)];

                if (i0 >= n_dims) {
                    dstc[ix0] = ggml_cuda_cast<D>(x0);
                    dstc[ix1] = ggml_cuda_cast<D>(x1);
                    continue;
                }

                const int pos_idx = supports_mrope && is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;

                const float theta_base  = pos[pos_idx]*ggml_det_powf(theta_scale, i0/2.0f);
                const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

                dstc[ix0] = ggml_cuda_cast<D>(x0*cos_theta - x1*sin_theta);
                dstc[ix1] = ggml_cuda_cast<D>(x0*sin_theta + x1*cos_theta);
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
            }   // fork: the quantized branch above
        }
    }
}

template <typename T, typename D>
static void rms_norm_mul_rope_cuda(
        const T * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const uint32_t mul_ncols, const uint32_t mul_nrows,
        const uint32_t mul_nchannels, const uint32_t mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims,
        const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope, cudaStream_t stream, const int n_rot = 0) {
    GGML_ASSERT(ncols % 2 == 0 && (n_rot == 0 || ncols % n_rot == 0));
    const float rot_scale = n_rot ? 1 / sqrtf(n_rot) : 1.0f;   // fwht.cu's scale

    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

    auto launch_block = [&](auto bs_tag, auto mrope_tag) {
        constexpr int block_size = decltype(bs_tag)::value;
        constexpr bool supports_mrope = decltype(mrope_tag)::value;
        const dim3 block_dims(block_size, 1, 1);
        constexpr bool quant = std::is_same_v<D, block_q8_0> || std::is_same_v<D, block_q4_0> || std::is_same_v<D, block_tbq3_0>;
        const size_t shmem = quant ? (32 + (size_t) ncols) * sizeof(float) : block_size > WARP_SIZE ? 32 * sizeof(float) : 0;   // quant: the staged row behind s_sum
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, shmem, stream};
        if (freq_factors == nullptr) {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, false, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, n_rot, rot_scale);
        } else {
            ggml_cuda_kernel_launch(rms_norm_mul_rope<block_size, true, T, D, supports_mrope>, launch_params,
                x, dst, ncols, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps, mul, mul_s01, mul_s02, mul_s03,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                n_dims, pos, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, n_rot, rot_scale);
        }
    };

    // Keep the wider launch and compile out multi-axis indexing for single-token NEOX.
    if (is_neox && !is_mrope && nchannels == 1 && nsamples == 1 && ncols <= 8 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 256>{}, std::false_type{});
    } else if (ncols <= 2 * WARP_SIZE) {
        launch_block(std::integral_constant<int, WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 4 * WARP_SIZE) {
        launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
    } else if (ncols <= 8 * WARP_SIZE) {
        if (nchannels == 1 && nsamples == 1) {
            launch_block(std::integral_constant<int, 256>{}, std::true_type{});
        } else {
            launch_block(std::integral_constant<int, 2 * WARP_SIZE>{}, std::true_type{});
        }
    } else if (ncols < 1024) {
        launch_block(std::integral_constant<int, 256>{}, std::true_type{});
    } else {
        launch_block(std::integral_constant<int, 1024>{}, std::true_type{});
    }
}

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out, int n_rot) {
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(rope->type == x->type);

    void *          dst_d           = rope->data;
    ggml_type       dst_type        = rope->type;
    const int64_t * row_indices     = nullptr;
    int             set_rows_stride = 0;

    // out is the SET_ROWS or the CPY that takes the rope result, it is written instead of rope
    if (out != nullptr) {
        dst_d    = out->data;
        dst_type = out->type;
        if (out->op == GGML_OP_SET_ROWS) {
            row_indices     = (const int64_t *) out->src[1]->data;
            set_rows_stride = out->nb[1] / ggml_type_size(out->type);
        }
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    mrope_sections sections;

    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const float * freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr_dims.v);

    const size_t ts0 = ggml_type_size(x->type);
    GGML_ASSERT(x->nb[0] == ts0);
    const int64_t s01 = x->nb[1] / ts0;
    const int64_t s02 = x->nb[2] / ts0;
    const int64_t s03 = x->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const size_t ts_dst = ggml_type_size(rope->type);
    const int64_t s1 = rope->nb[1] / ts_dst;
    const int64_t s2 = rope->nb[2] / ts_dst;
    const int64_t s3 = rope->nb[3] / ts_dst;

    cudaStream_t stream = ctx.stream();

    auto launch = [&](const auto * x_d, auto * dst_t) {
        rms_norm_mul_rope_cuda(x_d, dst_t,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    };

    if (x->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
        launch((const float *) x->data, (float *) dst_d);
    } else if (x->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
        launch((const float *) x->data, (half *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F32) {
        launch((const nv_bfloat16 *) x->data, (float *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_F16) {
        launch((const nv_bfloat16 *) x->data, (half *) dst_d);
    } else if (x->type == GGML_TYPE_BF16 && dst_type == GGML_TYPE_BF16) {
        launch((const nv_bfloat16 *) x->data, (nv_bfloat16 *) dst_d);
    } else if (x->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F8_E4M3) {   // fork: into an f8_e4m3 cache, per value as set-rows.cu converts it (no rotation: not a block type)
        GGML_ASSERT(out != nullptr && out->op == GGML_OP_SET_ROWS);
        rms_norm_mul_rope_cuda((const float *) x->data, (ggml_fp8_e4m3_t *) dst_d,
            x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
            (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
            mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
            freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
    } else if (x->type == GGML_TYPE_F32 && (dst_type == GGML_TYPE_Q8_0 || dst_type == GGML_TYPE_Q4_0 || dst_type == GGML_TYPE_TBQ3_0)) {   // fork: into a quantized cache (ggml_cuda_should_fuse_rope_set_rows)
        GGML_ASSERT(out != nullptr && out->op == GGML_OP_SET_ROWS && !is_mrope && x->ne[0] % (dst_type == GGML_TYPE_TBQ3_0 ? QK_TBQ3_0 : QK8_0) == 0 && s1 == x->ne[0]);
        if (dst_type == GGML_TYPE_Q8_0) {
            rms_norm_mul_rope_cuda((const float *) x->data, (block_q8_0 *) dst_d,
                x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
                (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
                mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
                n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream, n_rot);
        } else if (dst_type == GGML_TYPE_Q4_0) {
            rms_norm_mul_rope_cuda((const float *) x->data, (block_q4_0 *) dst_d,
                x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
                (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
                mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
                n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream, n_rot);
        } else if (dst_type == GGML_TYPE_TBQ3_0) {
            rms_norm_mul_rope_cuda((const float *) x->data, (block_tbq3_0 *) dst_d,
                x->ne[0], x->ne[1], x->ne[2], x->ne[3], s01, s02, s03, s1, s2, s3, eps,
                (const float *) mul_src->data, mul_s01, mul_s02, mul_s03,
                mul_src->ne[0], mul_src->ne[1], mul_src->ne[2], mul_src->ne[3],
                n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims,
                freq_factors, sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream, n_rot);
        }
    } else {
        GGML_ABORT("fatal error");
    }
}
