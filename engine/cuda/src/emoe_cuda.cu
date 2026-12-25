/*
 * RTX 4090 (Ada Lovelace sm_89) CUDA backend for the emoe tiered MoE engine.
 * Implements pinned/registered host staging, multi-stream async H2D/D2H transfers,
 * partitioned timing vs sync-only CUDA events, sm_89 __dp4a + uint4 + shared-memory
 * quantized MoE GEMV kernels (Q4_0, Q8_0, Q4_K, Q6_K, IQ2_XXS), and fused single-launch
 * weighted top_k expert accumulation.
 *
 * Alignment safety:
 * - Q4_0 (18B), Q8_0 (34B), Q6_K (210B), and IQ2_XXS (66B) blocks are 2 mod 4 (2 mod 16).
 * - Each warp cooperatively stages row tiles into 16-byte-aligned shared memory using
 *   interior 128-bit uint4 global loads plus safe byte head/tail copies, shifting the
 *   destination offset so `dst + head` is always 16-byte aligned.
 * - Individual lanes read only their assigned bytes via explicit little-endian helpers
 *   instead of copying entire block structs per lane.
 */

#include "emoe_cuda.h"
#include "emoe_iq2_tables.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EMOE_ALIGN16(n) (((n) + 15u) & ~15u)
#define EMOE_WARPS_PER_BLOCK 4u
#define EMOE_THREADS_PER_BLOCK (EMOE_WARPS_PER_BLOCK * 32u)

#define EMOE_TILE_BLOCKS_32 16u   /* 16 * 32 = 512 elems per tile */
#define EMOE_TILE_BLOCKS_256 2u   /* 2 * 256 = 512 elems per tile */
#define EMOE_TILE_ELEMS 512u
#define EMOE_TILE_SUBS_32 (EMOE_TILE_ELEMS / 32u)

#define EMOE_Q4_0_BLOCK_BYTES 18u
#define EMOE_Q8_0_BLOCK_BYTES 34u
#define EMOE_Q4_K_BLOCK_BYTES 144u
#define EMOE_Q6_K_BLOCK_BYTES 210u
#define EMOE_IQ2_XXS_BLOCK_BYTES 66u

__device__ __constant__ uint64_t k_iq2xxs_grid[256] = {
    EMOE_IQ2XXS_GRID_INIT
};

struct emoe_cuda_ctx {
    int device_id;
    uint32_t num_streams;
    cudaStream_t *streams;
    /* Timing-enabled events for emoe_cuda_record_event / emoe_cuda_event_elapsed_ms. */
    cudaEvent_t events[EMOE_CUDA_MAX_EVENTS];
    uint8_t event_recorded[EMOE_CUDA_MAX_EVENTS];
    /* Partitioned sync-only events created with cudaEventDisableTiming. */
    cudaEvent_t sync_events[EMOE_CUDA_MAX_EVENTS];
    uint8_t sync_event_recorded[EMOE_CUDA_MAX_EVENTS];
};

typedef struct emoe_dispatch_batch_args {
    const float *ptrs[EMOE_DISPATCH_MAX_FUSED];
    float weights[EMOE_DISPATCH_MAX_FUSED];
    uint32_t count;
} emoe_dispatch_batch_args_t;

static emoe_status_t map_cuda_err(cudaError_t err) {
    if (err == cudaSuccess) {
        return EMOE_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return EMOE_ERR_OUT_OF_MEMORY;
    }
    if (err == cudaErrorNoDevice || err == cudaErrorInvalidDevice) {
        return EMOE_ERR_NO_DEVICE;
    }
    return EMOE_ERR_CUDA;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint16_t load_u16_le(const uint8_t *p) {
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8u));
}

__device__ __forceinline__ uint32_t load_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8u)
         | ((uint32_t)p[2] << 16u)
         | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ float load_fp16_le(const uint8_t *p) {
    const uint16_t bits = load_u16_le(p);
    __half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ int32_t load_s8x4_aligned(const int8_t *p) {
    return *(const int32_t *)p;
}

__device__ __forceinline__ int32_t pack_s8x4(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return (int32_t)((uint32_t)(uint8_t)a0
                   | ((uint32_t)(uint8_t)a1 << 8u)
                   | ((uint32_t)(uint8_t)a2 << 16u)
                   | ((uint32_t)(uint8_t)a3 << 24u));
}

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int32_t a0 = (int32_t)(int8_t)((uint32_t)a & 0xFFu);
    const int32_t a1 = (int32_t)(int8_t)(((uint32_t)a >> 8u) & 0xFFu);
    const int32_t a2 = (int32_t)(int8_t)(((uint32_t)a >> 16u) & 0xFFu);
    const int32_t a3 = (int32_t)(int8_t)(((uint32_t)a >> 24u) & 0xFFu);
    const int32_t b0 = (int32_t)(int8_t)((uint32_t)b & 0xFFu);
    const int32_t b1 = (int32_t)(int8_t)(((uint32_t)b >> 8u) & 0xFFu);
    const int32_t b2 = (int32_t)(int8_t)(((uint32_t)b >> 16u) & 0xFFu);
    const int32_t b3 = (int32_t)(int8_t)(((uint32_t)b >> 24u) & 0xFFu);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

__device__ __forceinline__ void get_scale_min_k4_dev(
    int j,
    const uint8_t *q,
    uint8_t *d,
    uint8_t *m
) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u));
        *m = (uint8_t)((q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u));
    }
}

/*
 * Warp-cooperative 128-bit uint4 staging copy of `[src, src + nbytes)` into a
 * 16-byte-aligned shared-memory buffer of capacity `EMOE_ALIGN16(max_bytes) + 16`.
 * Handles arbitrary source alignment (including odd 18B/34B/66B/210B blocks) without
 * misaligned loads/stores or out-of-bounds over-reads.
 */
__device__ __forceinline__ const uint8_t *load_row_bytes_coop(
    const uint8_t *src,
    size_t nbytes,
    uint8_t *smem_raw,
    uint32_t lane
) {
    size_t head = (16u - (size_t)((uintptr_t)src & 15u)) & 15u;
    if (head > nbytes) {
        for (size_t i = lane; i < nbytes; i += 32u) {
            smem_raw[i] = src[i];
        }
        __syncwarp(0xFFFFFFFFu);
        return smem_raw;
    }

    const size_t offset = (head == 0u) ? 0u : (16u - head);
    uint8_t *dst = smem_raw + offset;
    if (lane < head) {
        dst[lane] = src[lane];
    }

    const size_t vec_bytes = nbytes - head;
    const size_t vec_count = vec_bytes >> 4u;
    const uint4 *vsrc = (const uint4 *)(src + head);
    uint4 *vdst = (uint4 *)(dst + head);
    for (size_t v = lane; v < vec_count; v += 32u) {
        vdst[v] = vsrc[v];
    }

    const size_t tail_start = head + (vec_count << 4u);
    for (size_t i = tail_start + lane; i < nbytes; i += 32u) {
        dst[i] = src[i];
    }

    __syncwarp(0xFFFFFFFFu);
    return dst;
}

/*
 * Cooperatively loads a tile of `num_subs * 32` floats from `x + x_base` (using uint4
 * vectorized loads when 16-byte aligned) and quantizes each 32-element sub-block into
 * dual signed int8 planes (hi + residual lo, ~14-bit precision) for pure signed __dp4a.
 * All EMOE_WARPS_PER_BLOCK warps must call this uniformly before __syncthreads().
 */
__device__ __forceinline__ void load_and_quantize_x_tile(
    const float *__restrict__ x,
    uint32_t x_base,
    uint32_t num_subs,
    uint32_t warp_id,
    uint32_t lane,
    float s_x_tmp[EMOE_WARPS_PER_BLOCK][32],
    int8_t *s_xq_hi,
    int8_t *s_xq_lo,
    float *s_xd
) {
    for (uint32_t sub = warp_id; sub < num_subs; sub += EMOE_WARPS_PER_BLOCK) {
        const float *xp = x + (size_t)x_base + (size_t)sub * 32u;
        float xv;
        if ((((uintptr_t)xp) & 15u) == 0u) {
            if (lane < 8u) {
                const uint4 v = ((const uint4 *)xp)[lane];
                float f0, f1, f2, f3;
                memcpy(&f0, &v.x, sizeof(f0));
                memcpy(&f1, &v.y, sizeof(f1));
                memcpy(&f2, &v.z, sizeof(f2));
                memcpy(&f3, &v.w, sizeof(f3));
                s_x_tmp[warp_id][lane * 4u + 0u] = f0;
                s_x_tmp[warp_id][lane * 4u + 1u] = f1;
                s_x_tmp[warp_id][lane * 4u + 2u] = f2;
                s_x_tmp[warp_id][lane * 4u + 3u] = f3;
            }
            __syncwarp(0xFFFFFFFFu);
            xv = s_x_tmp[warp_id][lane];
        } else {
            xv = xp[lane];
        }

        float amax = fabsf(xv);
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
        }

        float d_x = 0.0f;
        int8_t q_hi = 0;
        int8_t q_lo = 0;
        if (amax > 0.0f) {
            const float candidate_d = amax * (1.0f / 127.0f);
            if (candidate_d > 0.0f) {
                d_x = candidate_d;
                const float scaled = xv / candidate_d;
                float hi_f = rintf(scaled);
                if (hi_f > 127.0f) hi_f = 127.0f;
                if (hi_f < -127.0f) hi_f = -127.0f;
                float lo_f = rintf((scaled - hi_f) * 127.0f);
                if (lo_f > 127.0f) lo_f = 127.0f;
                if (lo_f < -127.0f) lo_f = -127.0f;
                q_hi = (int8_t)((int32_t)hi_f);
                q_lo = (int8_t)((int32_t)lo_f);
            }
        }

        s_xq_hi[sub * 32u + lane] = q_hi;
        s_xq_lo[sub * 32u + lane] = q_lo;
        if (lane == 0u) {
            s_xd[sub] = d_x;
        }
    }
}

/*
 * One warp computes one output row for Q4_0 weights [out_dim, in_dim] against float x[in_dim].
 * Each Q4_0 block is 18 bytes (fp16 d + 16B packed nibbles): low nibbles = 0..15, high = 16..31.
 */
__global__ void moe_gemv_q4_0_kernel(
    const uint8_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    __shared__ __align__(16) int8_t s_xq_hi[EMOE_TILE_ELEMS];
    __shared__ __align__(16) int8_t s_xq_lo[EMOE_TILE_ELEMS];
    __shared__ float s_xd[EMOE_TILE_SUBS_32];
    __shared__ float s_x_tmp[EMOE_WARPS_PER_BLOCK][32];
    __shared__ __align__(16) uint8_t s_w[EMOE_WARPS_PER_BLOCK][EMOE_ALIGN16(EMOE_TILE_BLOCKS_32 * EMOE_Q4_0_BLOCK_BYTES) + 16u];
    static_assert((sizeof(s_w[0]) % 16u) == 0u, "s_w row stride must stay 16-byte aligned");

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * EMOE_WARPS_PER_BLOCK + warp_id;
    const bool row_valid = (row < out_dim);
    const uint32_t blk_lane = lane >> 3;
    const uint32_t chunk4 = lane & 7u;
    const uint32_t qs_off = 2u + (chunk4 & 3u) * 4u;
    const uint32_t is_hi = (chunk4 >= 4u) ? 1u : 0u;
    const size_t row_bytes = (size_t)blocks_per_row * EMOE_Q4_0_BLOCK_BYTES;

    float acc = 0.0f;

    for (uint32_t tile_b = 0; tile_b < blocks_per_row; tile_b += EMOE_TILE_BLOCKS_32) {
        const uint32_t rem = blocks_per_row - tile_b;
        const uint32_t tile_blocks = (rem < EMOE_TILE_BLOCKS_32) ? rem : EMOE_TILE_BLOCKS_32;

        load_and_quantize_x_tile(
            x, tile_b * 32u, tile_blocks, warp_id, lane, s_x_tmp, s_xq_hi, s_xq_lo, s_xd
        );
        __syncthreads();

        if (row_valid) {
            const uint8_t *tile_src = weights + (size_t)row * row_bytes + (size_t)tile_b * EMOE_Q4_0_BLOCK_BYTES;
            const uint8_t *w_smem = load_row_bytes_coop(
                tile_src, (size_t)tile_blocks * EMOE_Q4_0_BLOCK_BYTES, s_w[warp_id], lane
            );
            for (uint32_t b = blk_lane; b < tile_blocks; b += 4u) {
                const uint8_t *bp = w_smem + (size_t)b * EMOE_Q4_0_BLOCK_BYTES;
                const float d_w = load_fp16_le(bp);
                const uint32_t packed = load_u32_le(bp + qs_off);
                const uint32_t nibs = is_hi ? ((packed >> 4u) & 0x0F0F0F0Fu) : (packed & 0x0F0F0F0Fu);
                const int32_t w4 = pack_s8x4(
                    (int8_t)((int32_t)(nibs & 0xFFu) - 8),
                    (int8_t)((int32_t)((nibs >> 8u) & 0xFFu) - 8),
                    (int8_t)((int32_t)((nibs >> 16u) & 0xFFu) - 8),
                    (int8_t)((int32_t)((nibs >> 24u) & 0xFFu) - 8)
                );
                const uint32_t x_off = b * 32u + chunk4 * 4u;
                const int32_t x4_hi = load_s8x4_aligned(s_xq_hi + x_off);
                const int32_t x4_lo = load_s8x4_aligned(s_xq_lo + x_off);
                const int32_t dot_hi = dp4a_s8(w4, x4_hi, 0);
                const int32_t dot_lo = dp4a_s8(w4, x4_lo, 0);
                acc = fmaf(d_w * s_xd[b], (float)dot_hi + (float)dot_lo * (1.0f / 127.0f), acc);
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            y[row] = acc;
        }
    }
}

/*
 * One warp computes one output row for Q8_0 weights [out_dim, in_dim] against float x[in_dim].
 * Each Q8_0 block is 34 bytes (fp16 d + 32 int8 weights).
 */
__global__ void moe_gemv_q8_0_kernel(
    const uint8_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    __shared__ __align__(16) int8_t s_xq_hi[EMOE_TILE_ELEMS];
    __shared__ __align__(16) int8_t s_xq_lo[EMOE_TILE_ELEMS];
    __shared__ float s_xd[EMOE_TILE_SUBS_32];
    __shared__ float s_x_tmp[EMOE_WARPS_PER_BLOCK][32];
    __shared__ __align__(16) uint8_t s_w[EMOE_WARPS_PER_BLOCK][EMOE_ALIGN16(EMOE_TILE_BLOCKS_32 * EMOE_Q8_0_BLOCK_BYTES) + 16u];
    static_assert((sizeof(s_w[0]) % 16u) == 0u, "s_w row stride must stay 16-byte aligned");

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * EMOE_WARPS_PER_BLOCK + warp_id;
    const bool row_valid = (row < out_dim);
    const uint32_t blk_lane = lane >> 3;
    const uint32_t chunk4 = lane & 7u;
    const uint32_t qs_off = 2u + chunk4 * 4u;
    const size_t row_bytes = (size_t)blocks_per_row * EMOE_Q8_0_BLOCK_BYTES;

    float acc = 0.0f;

    for (uint32_t tile_b = 0; tile_b < blocks_per_row; tile_b += EMOE_TILE_BLOCKS_32) {
        const uint32_t rem = blocks_per_row - tile_b;
        const uint32_t tile_blocks = (rem < EMOE_TILE_BLOCKS_32) ? rem : EMOE_TILE_BLOCKS_32;

        load_and_quantize_x_tile(
            x, tile_b * 32u, tile_blocks, warp_id, lane, s_x_tmp, s_xq_hi, s_xq_lo, s_xd
        );
        __syncthreads();

        if (row_valid) {
            const uint8_t *tile_src = weights + (size_t)row * row_bytes + (size_t)tile_b * EMOE_Q8_0_BLOCK_BYTES;
            const uint8_t *w_smem = load_row_bytes_coop(
                tile_src, (size_t)tile_blocks * EMOE_Q8_0_BLOCK_BYTES, s_w[warp_id], lane
            );
            for (uint32_t b = blk_lane; b < tile_blocks; b += 4u) {
                const uint8_t *bp = w_smem + (size_t)b * EMOE_Q8_0_BLOCK_BYTES;
                const float d_w = load_fp16_le(bp);
                const int32_t w4 = (int32_t)load_u32_le(bp + qs_off);
                const uint32_t x_off = b * 32u + chunk4 * 4u;
                const int32_t x4_hi = load_s8x4_aligned(s_xq_hi + x_off);
                const int32_t x4_lo = load_s8x4_aligned(s_xq_lo + x_off);
                const int32_t dot_hi = dp4a_s8(w4, x4_hi, 0);
                const int32_t dot_lo = dp4a_s8(w4, x4_lo, 0);
                acc = fmaf(d_w * s_xd[b], (float)dot_hi + (float)dot_lo * (1.0f / 127.0f), acc);
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            y[row] = acc;
        }
    }
}

/*
 * One warp computes one output row for GGML Q4_K weights (144B per 256-elem super-block).
 * All 32 lanes map cleanly to (4 groups of 64 elems) x (8 chunks of 4 elems).
 */
__global__ void moe_gemv_q4_k_kernel(
    const uint8_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    __shared__ __align__(16) int8_t s_xq_hi[EMOE_TILE_ELEMS];
    __shared__ __align__(16) int8_t s_xq_lo[EMOE_TILE_ELEMS];
    __shared__ float s_xd[EMOE_TILE_SUBS_32];
    __shared__ float s_x_tmp[EMOE_WARPS_PER_BLOCK][32];
    __shared__ __align__(16) uint8_t s_w[EMOE_WARPS_PER_BLOCK][EMOE_ALIGN16(EMOE_TILE_BLOCKS_256 * EMOE_Q4_K_BLOCK_BYTES) + 16u];
    static_assert((sizeof(s_w[0]) % 16u) == 0u, "s_w row stride must stay 16-byte aligned");

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * EMOE_WARPS_PER_BLOCK + warp_id;
    const bool row_valid = (row < out_dim);
    const uint32_t half_pair = lane >> 3;
    const uint32_t chunk4 = lane & 7u;
    const size_t row_bytes = (size_t)blocks_per_row * EMOE_Q4_K_BLOCK_BYTES;

    float acc = 0.0f;

    for (uint32_t tile_sb = 0; tile_sb < blocks_per_row; tile_sb += EMOE_TILE_BLOCKS_256) {
        const uint32_t rem = blocks_per_row - tile_sb;
        const uint32_t tile_blocks = (rem < EMOE_TILE_BLOCKS_256) ? rem : EMOE_TILE_BLOCKS_256;

        load_and_quantize_x_tile(
            x, tile_sb * 256u, tile_blocks * 8u, warp_id, lane, s_x_tmp, s_xq_hi, s_xq_lo, s_xd
        );
        __syncthreads();

        if (row_valid) {
            const uint8_t *tile_src = weights + (size_t)row * row_bytes + (size_t)tile_sb * EMOE_Q4_K_BLOCK_BYTES;
            const uint8_t *w_smem = load_row_bytes_coop(
                tile_src, (size_t)tile_blocks * EMOE_Q4_K_BLOCK_BYTES, s_w[warp_id], lane
            );
            for (uint32_t sb = 0; sb < tile_blocks; ++sb) {
                const uint8_t *bp = w_smem + (size_t)sb * EMOE_Q4_K_BLOCK_BYTES;
                const float d = load_fp16_le(bp);
                const float dmin = load_fp16_le(bp + 2u);
                const uint8_t *scales = bp + 4u;
                const uint32_t packed = load_u32_le(bp + 16u + half_pair * 32u + chunk4 * 4u);

                for (uint32_t hi = 0; hi < 2u; ++hi) {
                    const uint32_t is = half_pair * 2u + hi;
                    uint8_t sc = 0u;
                    uint8_t m = 0u;
                    get_scale_min_k4_dev((int)is, scales, &sc, &m);
                    const int32_t w4 = (int32_t)(hi ? ((packed >> 4u) & 0x0F0F0F0Fu) : (packed & 0x0F0F0F0Fu));
                    const uint32_t sub_idx = sb * 8u + is;
                    const uint32_t x_off = sub_idx * 32u + chunk4 * 4u;
                    const int32_t x4_hi = load_s8x4_aligned(s_xq_hi + x_off);
                    const int32_t x4_lo = load_s8x4_aligned(s_xq_lo + x_off);
                    const int32_t dot_hi = dp4a_s8(w4, x4_hi, 0);
                    const int32_t dot_lo = dp4a_s8(w4, x4_lo, 0);
                    const int32_t sx_hi = dp4a_s8(0x01010101, x4_hi, 0);
                    const int32_t sx_lo = dp4a_s8(0x01010101, x4_lo, 0);
                    const float xd = s_xd[sub_idx];
                    const float pos = (d * (float)sc) * xd * ((float)dot_hi + (float)dot_lo * (1.0f / 127.0f));
                    const float neg = (dmin * (float)m) * xd * ((float)sx_hi + (float)sx_lo * (1.0f / 127.0f));
                    acc += (pos - neg);
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            y[row] = acc;
        }
    }
}

/*
 * One warp computes one output row for GGML Q6_K weights (210B per 256-elem super-block).
 * All 32 lanes execute contiguous 4-element __dp4a dots within identical 16-elem scale groups.
 */
__global__ void moe_gemv_q6_k_kernel(
    const uint8_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    __shared__ __align__(16) int8_t s_xq_hi[EMOE_TILE_ELEMS];
    __shared__ __align__(16) int8_t s_xq_lo[EMOE_TILE_ELEMS];
    __shared__ float s_xd[EMOE_TILE_SUBS_32];
    __shared__ float s_x_tmp[EMOE_WARPS_PER_BLOCK][32];
    __shared__ __align__(16) uint8_t s_w[EMOE_WARPS_PER_BLOCK][EMOE_ALIGN16(EMOE_TILE_BLOCKS_256 * EMOE_Q6_K_BLOCK_BYTES) + 16u];
    static_assert((sizeof(s_w[0]) % 16u) == 0u, "s_w row stride must stay 16-byte aligned");

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * EMOE_WARPS_PER_BLOCK + warp_id;
    const bool row_valid = (row < out_dim);
    const uint32_t half = lane >> 4;
    const uint32_t grp = (lane >> 3) & 1u;
    const uint32_t c = (lane & 7u) * 4u;
    const uint32_t is = c >> 4; /* 0 for c=0..12, 1 for c=16..28 */
    const size_t row_bytes = (size_t)blocks_per_row * EMOE_Q6_K_BLOCK_BYTES;

    float acc = 0.0f;

    for (uint32_t tile_sb = 0; tile_sb < blocks_per_row; tile_sb += EMOE_TILE_BLOCKS_256) {
        const uint32_t rem = blocks_per_row - tile_sb;
        const uint32_t tile_blocks = (rem < EMOE_TILE_BLOCKS_256) ? rem : EMOE_TILE_BLOCKS_256;

        load_and_quantize_x_tile(
            x, tile_sb * 256u, tile_blocks * 8u, warp_id, lane, s_x_tmp, s_xq_hi, s_xq_lo, s_xd
        );
        __syncthreads();

        if (row_valid) {
            const uint8_t *tile_src = weights + (size_t)row * row_bytes + (size_t)tile_sb * EMOE_Q6_K_BLOCK_BYTES;
            const uint8_t *w_smem = load_row_bytes_coop(
                tile_src, (size_t)tile_blocks * EMOE_Q6_K_BLOCK_BYTES, s_w[warp_id], lane
            );
            for (uint32_t sb = 0; sb < tile_blocks; ++sb) {
                const uint8_t *bp = w_smem + (size_t)sb * EMOE_Q6_K_BLOCK_BYTES;
                const uint8_t *ql_p = bp + half * 64u + c;
                const uint8_t *qh_p = bp + 128u + half * 32u + c;
                const int8_t *sc_p = (const int8_t *)(bp + 192u + half * 8u);
                const float d = load_fp16_le(bp + 208u);

                const uint32_t ql0 = load_u32_le(ql_p);
                const uint32_t ql1 = load_u32_le(ql_p + 32u);
                const uint32_t qh0 = load_u32_le(qh_p);

                const uint32_t shift_a = grp ? 4u : 0u;
                const uint32_t shift_b = grp ? 6u : 2u;

                int8_t qa[4], qb[4];
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t b_ql0 = (ql0 >> (8u * k)) & 0xFFu;
                    const uint32_t b_ql1 = (ql1 >> (8u * k)) & 0xFFu;
                    const uint32_t b_qh = (qh0 >> (8u * k)) & 0xFFu;
                    const uint32_t lo_a = grp ? (b_ql0 >> 4u) : (b_ql0 & 0x0Fu);
                    const uint32_t lo_b = grp ? (b_ql1 >> 4u) : (b_ql1 & 0x0Fu);
                    qa[k] = (int8_t)((int32_t)(lo_a | (((b_qh >> shift_a) & 3u) << 4u)) - 32);
                    qb[k] = (int8_t)((int32_t)(lo_b | (((b_qh >> shift_b) & 3u) << 4u)) - 32);
                }

                const int32_t wa = pack_s8x4(qa[0], qa[1], qa[2], qa[3]);
                const int32_t wb = pack_s8x4(qb[0], qb[1], qb[2], qb[3]);

                const uint32_t sub_a = sb * 8u + half * 4u + (grp ? 2u : 0u);
                const uint32_t sub_b = sub_a + 1u;
                const uint32_t x_off_a = sub_a * 32u + c;
                const uint32_t x_off_b = sub_b * 32u + c;

                const int32_t dot_a_hi = dp4a_s8(wa, load_s8x4_aligned(s_xq_hi + x_off_a), 0);
                const int32_t dot_a_lo = dp4a_s8(wa, load_s8x4_aligned(s_xq_lo + x_off_a), 0);
                const int32_t dot_b_hi = dp4a_s8(wb, load_s8x4_aligned(s_xq_hi + x_off_b), 0);
                const int32_t dot_b_lo = dp4a_s8(wb, load_s8x4_aligned(s_xq_lo + x_off_b), 0);

                const float sc_a = (float)sc_p[is + (grp ? 4u : 0u)];
                const float sc_b = (float)sc_p[is + (grp ? 6u : 2u)];
                acc = fmaf(d * sc_a * s_xd[sub_a], (float)dot_a_hi + (float)dot_a_lo * (1.0f / 127.0f), acc);
                acc = fmaf(d * sc_b * s_xd[sub_b], (float)dot_b_hi + (float)dot_b_lo * (1.0f / 127.0f), acc);
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            y[row] = acc;
        }
    }
}

/*
 * One warp computes one output row for GGML IQ2_XXS weights (66B per 256-elem super-block).
 * All 32 lanes process an entire 256-elem super-block in one step (8 ib32 groups x 4 grid words).
 */
__global__ void moe_gemv_iq2_xxs_kernel(
    const uint8_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    __shared__ __align__(16) int8_t s_xq_hi[EMOE_TILE_ELEMS];
    __shared__ __align__(16) int8_t s_xq_lo[EMOE_TILE_ELEMS];
    __shared__ float s_xd[EMOE_TILE_SUBS_32];
    __shared__ float s_x_tmp[EMOE_WARPS_PER_BLOCK][32];
    __shared__ __align__(16) uint8_t s_w[EMOE_WARPS_PER_BLOCK][EMOE_ALIGN16(EMOE_TILE_BLOCKS_256 * EMOE_IQ2_XXS_BLOCK_BYTES) + 16u];
    static_assert((sizeof(s_w[0]) % 16u) == 0u, "s_w row stride must stay 16-byte aligned");

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * EMOE_WARPS_PER_BLOCK + warp_id;
    const bool row_valid = (row < out_dim);
    const uint32_t ib32 = lane >> 2;
    const uint32_t l = lane & 3u;
    const size_t row_bytes = (size_t)blocks_per_row * EMOE_IQ2_XXS_BLOCK_BYTES;

    float acc = 0.0f;

    for (uint32_t tile_sb = 0; tile_sb < blocks_per_row; tile_sb += EMOE_TILE_BLOCKS_256) {
        const uint32_t rem = blocks_per_row - tile_sb;
        const uint32_t tile_blocks = (rem < EMOE_TILE_BLOCKS_256) ? rem : EMOE_TILE_BLOCKS_256;

        load_and_quantize_x_tile(
            x, tile_sb * 256u, tile_blocks * 8u, warp_id, lane, s_x_tmp, s_xq_hi, s_xq_lo, s_xd
        );
        __syncthreads();

        if (row_valid) {
            const uint8_t *tile_src = weights + (size_t)row * row_bytes + (size_t)tile_sb * EMOE_IQ2_XXS_BLOCK_BYTES;
            const uint8_t *w_smem = load_row_bytes_coop(
                tile_src, (size_t)tile_blocks * EMOE_IQ2_XXS_BLOCK_BYTES, s_w[warp_id], lane
            );
            for (uint32_t sb = 0; sb < tile_blocks; ++sb) {
                const uint8_t *bp = w_smem + (size_t)sb * EMOE_IQ2_XXS_BLOCK_BYTES;
                const float d = load_fp16_le(bp);
                const uint32_t aux0 = load_u32_le(bp + 2u + ib32 * 8u);
                const uint32_t aux1 = load_u32_le(bp + 2u + ib32 * 8u + 4u);
                const float db = d * (0.5f + (float)(aux1 >> 28u)) * 0.25f;

                const uint32_t grid_idx = (aux0 >> (8u * l)) & 0xFFu;
                const uint64_t g64 = k_iq2xxs_grid[grid_idx];
                const uint32_t s7 = (aux1 >> (7u * l)) & 0x7Fu;
                const uint32_t signs = s7 | (((uint32_t)__popc(s7) & 1u) << 7u);

                int8_t wv[8];
                for (uint32_t j = 0; j < 8u; ++j) {
                    const int32_t mag = (int32_t)((g64 >> (8u * j)) & 0xFFu);
                    wv[j] = (int8_t)((signs & (1u << j)) ? -mag : mag);
                }
                const int32_t w4_0 = pack_s8x4(wv[0], wv[1], wv[2], wv[3]);
                const int32_t w4_1 = pack_s8x4(wv[4], wv[5], wv[6], wv[7]);

                const uint32_t sub_idx = sb * 8u + ib32;
                const uint32_t x_off = sub_idx * 32u + l * 8u;
                int32_t dot_hi = dp4a_s8(w4_0, load_s8x4_aligned(s_xq_hi + x_off), 0);
                int32_t dot_lo = dp4a_s8(w4_0, load_s8x4_aligned(s_xq_lo + x_off), 0);
                dot_hi = dp4a_s8(w4_1, load_s8x4_aligned(s_xq_hi + x_off + 4u), dot_hi);
                dot_lo = dp4a_s8(w4_1, load_s8x4_aligned(s_xq_lo + x_off + 4u), dot_lo);

                acc = fmaf(db * s_xd[sub_idx], (float)dot_hi + (float)dot_lo * (1.0f / 127.0f), acc);
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            y[row] = acc;
        }
    }
}

__global__ void moe_dispatch_batch_fused_kernel(
    emoe_dispatch_batch_args_t args,
    float *__restrict__ final_out,
    uint32_t out_dim,
    int overwrite
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_dim) {
        return;
    }
    float acc = overwrite ? 0.0f : final_out[idx];
    for (uint32_t i = 0; i < args.count; ++i) {
        acc = fmaf(args.weights[i], args.ptrs[i][idx], acc);
    }
    final_out[idx] = acc;
}

const char *emoe_status_str(emoe_status_t status) {
    switch (status) {
        case EMOE_OK: return "ok";
        case EMOE_ERR_INVALID_ARG: return "invalid argument";
        case EMOE_ERR_NO_DEVICE: return "no CUDA device";
        case EMOE_ERR_OUT_OF_MEMORY: return "out of memory";
        case EMOE_ERR_CUDA: return "CUDA runtime error";
        case EMOE_ERR_UNSUPPORTED: return "unsupported operation";
        case EMOE_ERR_INTERNAL: return "internal error";
        default: return "unknown status";
    }
}

emoe_status_t emoe_cuda_get_device_info(int device_id, emoe_device_info_t *out) {
    if (!out || device_id < 0) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || device_id >= count) {
        return EMOE_ERR_NO_DEVICE;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }

    size_t free_b = 0;
    size_t total_b = 0;
    (void)cudaSetDevice(device_id);
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        free_b = 0;
        total_b = prop.totalGlobalMem;
    }

    out->compute_major = prop.major;
    out->compute_minor = prop.minor;
    out->total_vram_bytes = (uint64_t)total_b;
    out->free_vram_bytes = (uint64_t)free_b;
    out->sm_count = (uint32_t)prop.multiProcessorCount;
    out->is_cpu_ref = 0u;
    {
        size_t n = strnlen(prop.name, sizeof(out->name) - 1u);
        memcpy(out->name, prop.name, n);
        out->name[n] = '\0';
    }
    return EMOE_OK;
}

emoe_status_t emoe_cuda_init(int device_id, uint32_t num_streams, emoe_cuda_ctx_t **out) {
    if (!out || device_id < 0 || num_streams == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    *out = NULL;

    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }

    emoe_cuda_ctx_t *ctx = (emoe_cuda_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        return EMOE_ERR_OUT_OF_MEMORY;
    }
    ctx->device_id = device_id;
    ctx->num_streams = num_streams;
    ctx->streams = (cudaStream_t *)calloc((size_t)num_streams, sizeof(cudaStream_t));
    if (!ctx->streams) {
        free(ctx);
        return EMOE_ERR_OUT_OF_MEMORY;
    }

    for (uint32_t i = 0; i < num_streams; ++i) {
        err = cudaStreamCreateWithFlags(&ctx->streams[i], cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            for (uint32_t j = 0; j < i; ++j) {
                cudaStreamDestroy(ctx->streams[j]);
            }
            free(ctx->streams);
            free(ctx);
            return map_cuda_err(err);
        }
    }

    for (uint32_t i = 0; i < EMOE_CUDA_MAX_EVENTS; ++i) {
        err = cudaEventCreate(&ctx->events[i]);
        if (err != cudaSuccess) {
            for (uint32_t j = 0; j < i; ++j) {
                cudaEventDestroy(ctx->events[j]);
            }
            for (uint32_t j = 0; j < num_streams; ++j) {
                cudaStreamDestroy(ctx->streams[j]);
            }
            free(ctx->streams);
            free(ctx);
            return map_cuda_err(err);
        }
    }

    for (uint32_t i = 0; i < EMOE_CUDA_MAX_EVENTS; ++i) {
        err = cudaEventCreateWithFlags(&ctx->sync_events[i], cudaEventDisableTiming);
        if (err != cudaSuccess) {
            for (uint32_t j = 0; j < i; ++j) {
                cudaEventDestroy(ctx->sync_events[j]);
            }
            for (uint32_t j = 0; j < EMOE_CUDA_MAX_EVENTS; ++j) {
                cudaEventDestroy(ctx->events[j]);
            }
            for (uint32_t j = 0; j < num_streams; ++j) {
                cudaStreamDestroy(ctx->streams[j]);
            }
            free(ctx->streams);
            free(ctx);
            return map_cuda_err(err);
        }
    }

    *out = ctx;
    return EMOE_OK;
}

void emoe_cuda_destroy(emoe_cuda_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    (void)cudaSetDevice(ctx->device_id);
    for (uint32_t i = 0; i < EMOE_CUDA_MAX_EVENTS; ++i) {
        cudaEventDestroy(ctx->sync_events[i]);
        cudaEventDestroy(ctx->events[i]);
    }
    for (uint32_t i = 0; i < ctx->num_streams; ++i) {
        cudaStreamDestroy(ctx->streams[i]);
    }
    free(ctx->streams);
    free(ctx);
}

emoe_status_t emoe_cuda_alloc_pinned(size_t bytes, emoe_pinned_buf_t *out) {
    if (!out || bytes == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    void *ptr = NULL;
    cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    out->ptr = ptr;
    out->bytes = bytes;
    out->is_cuda_pinned = 1u;
    out->reserved = EMOE_PIN_OWNED_ALLOC;
    return EMOE_OK;
}

emoe_status_t emoe_cuda_host_register(void *ptr, size_t bytes, emoe_pinned_buf_t *out) {
    if (!ptr || bytes == 0u || !out) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    cudaError_t err = cudaHostRegister(ptr, bytes, cudaHostRegisterDefault);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    out->ptr = ptr;
    out->bytes = bytes;
    out->is_cuda_pinned = 1u;
    out->reserved = EMOE_PIN_REGISTERED;
    return EMOE_OK;
}

emoe_status_t emoe_cuda_host_unregister(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr || buf->reserved != EMOE_PIN_REGISTERED) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSuccess;
    if (buf->is_cuda_pinned != 0u) {
        err = cudaHostUnregister(buf->ptr);
    }
    if (err == cudaSuccess) {
        memset(buf, 0, sizeof(*buf));
    }
    return map_cuda_err(err);
}

void emoe_cuda_free_pinned(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr) {
        return;
    }
    if (buf->reserved == EMOE_PIN_REGISTERED) {
        (void)emoe_cuda_host_unregister(buf);
        return;
    }
    cudaFreeHost(buf->ptr);
    memset(buf, 0, sizeof(*buf));
}

emoe_status_t emoe_cuda_alloc_device(emoe_cuda_ctx_t *ctx, size_t bytes, void **d_ptr) {
    if (!ctx || !d_ptr || bytes == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    *d_ptr = NULL;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaMalloc(d_ptr, bytes);
    return map_cuda_err(err);
}

void emoe_cuda_free_device(emoe_cuda_ctx_t *ctx, void *d_ptr) {
    if (!ctx || !d_ptr) {
        return;
    }
    (void)cudaSetDevice(ctx->device_id);
    cudaFree(d_ptr);
}

emoe_status_t emoe_cuda_memcpy_h2d_async(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    void *d_dst,
    const void *h_src,
    size_t bytes
) {
    if (!ctx || stream_id >= ctx->num_streams || !d_dst || !h_src) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (bytes == 0u) {
        return EMOE_OK;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaMemcpyAsync(d_dst, h_src, bytes, cudaMemcpyHostToDevice, ctx->streams[stream_id]);
    return map_cuda_err(err);
}

emoe_status_t emoe_cuda_memcpy_d2h_async(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    void *h_dst,
    const void *d_src,
    size_t bytes
) {
    if (!ctx || stream_id >= ctx->num_streams || !h_dst || !d_src) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (bytes == 0u) {
        return EMOE_OK;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaMemcpyAsync(h_dst, d_src, bytes, cudaMemcpyDeviceToHost, ctx->streams[stream_id]);
    return map_cuda_err(err);
}

emoe_status_t emoe_cuda_record_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t event_id
) {
    if (!ctx || stream_id >= ctx->num_streams || event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaEventRecord(ctx->events[event_id], ctx->streams[stream_id]);
    if (err == cudaSuccess) {
        ctx->event_recorded[event_id] = 1u;
    }
    return map_cuda_err(err);
}

emoe_status_t emoe_cuda_event_elapsed_ms(
    emoe_cuda_ctx_t *ctx,
    uint32_t start_ev,
    uint32_t end_ev,
    float *ms_out
) {
    if (!ctx || !ms_out || start_ev >= EMOE_CUDA_MAX_EVENTS || end_ev >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (!ctx->event_recorded[start_ev] || !ctx->event_recorded[end_ev]) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaEventSynchronize(ctx->events[end_ev]);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaEventElapsedTime(ms_out, ctx->events[start_ev], ctx->events[end_ev]);
    return map_cuda_err(err);
}

emoe_status_t emoe_cuda_stream_sync(emoe_cuda_ctx_t *ctx, uint32_t stream_id) {
    if (!ctx || stream_id >= ctx->num_streams) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    return map_cuda_err(cudaStreamSynchronize(ctx->streams[stream_id]));
}

emoe_status_t emoe_cuda_record_sync_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t sync_event_id
) {
    if (!ctx || stream_id >= ctx->num_streams || sync_event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaEventRecord(ctx->sync_events[sync_event_id], ctx->streams[stream_id]);
    if (err == cudaSuccess) {
        ctx->sync_event_recorded[sync_event_id] = 1u;
    }
    return map_cuda_err(err);
}

emoe_status_t emoe_cuda_stream_wait_sync_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t sync_event_id
) {
    if (!ctx || stream_id >= ctx->num_streams || sync_event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (!ctx->sync_event_recorded[sync_event_id]) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    return map_cuda_err(cudaStreamWaitEvent(ctx->streams[stream_id], ctx->sync_events[sync_event_id], 0u));
}

emoe_status_t emoe_cuda_sync_event_query(
    emoe_cuda_ctx_t *ctx,
    uint32_t sync_event_id,
    uint32_t *ready_out
) {
    if (!ctx || !ready_out || sync_event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (!ctx->sync_event_recorded[sync_event_id]) {
        return EMOE_ERR_INVALID_ARG;
    }
    *ready_out = 0u;
    cudaError_t err = cudaSetDevice(ctx->device_id);
    if (err != cudaSuccess) {
        return map_cuda_err(err);
    }
    err = cudaEventQuery(ctx->sync_events[sync_event_id]);
    if (err == cudaSuccess) {
        *ready_out = 1u;
        return EMOE_OK;
    }
    if (err == cudaErrorNotReady) {
        return EMOE_OK;
    }
    return map_cuda_err(err);
}

static emoe_status_t validate_gemv_args(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t block_elems
) {
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % block_elems) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    return map_cuda_err(cudaSetDevice(ctx->device_id));
}

emoe_status_t emoe_cuda_moe_gemv_q4_0(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
) {
    emoe_status_t st = validate_gemv_args(
        ctx, stream_id, d_weights, d_input, d_output, out_dim, in_dim, EMOE_Q4_0_BLOCK_ELEMS
    );
    if (st != EMOE_OK) {
        return st;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_Q4_0_BLOCK_ELEMS;
    const uint32_t grid = (out_dim - 1u) / EMOE_WARPS_PER_BLOCK + 1u;

    moe_gemv_q4_0_kernel<<<grid, EMOE_THREADS_PER_BLOCK, 0, ctx->streams[stream_id]>>>(
        (const uint8_t *)d_weights, d_input, d_output, out_dim, blocks_per_row
    );
    return map_cuda_err(cudaGetLastError());
}

emoe_status_t emoe_cuda_moe_gemv_q8_0(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
) {
    emoe_status_t st = validate_gemv_args(
        ctx, stream_id, d_weights, d_input, d_output, out_dim, in_dim, EMOE_Q8_0_BLOCK_ELEMS
    );
    if (st != EMOE_OK) {
        return st;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_Q8_0_BLOCK_ELEMS;
    const uint32_t grid = (out_dim - 1u) / EMOE_WARPS_PER_BLOCK + 1u;

    moe_gemv_q8_0_kernel<<<grid, EMOE_THREADS_PER_BLOCK, 0, ctx->streams[stream_id]>>>(
        (const uint8_t *)d_weights, d_input, d_output, out_dim, blocks_per_row
    );
    return map_cuda_err(cudaGetLastError());
}

emoe_status_t emoe_cuda_moe_gemv_q4_k(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
) {
    emoe_status_t st = validate_gemv_args(
        ctx, stream_id, d_weights, d_input, d_output, out_dim, in_dim, EMOE_Q4_K_BLOCK_ELEMS
    );
    if (st != EMOE_OK) {
        return st;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_Q4_K_BLOCK_ELEMS;
    const uint32_t grid = (out_dim - 1u) / EMOE_WARPS_PER_BLOCK + 1u;

    moe_gemv_q4_k_kernel<<<grid, EMOE_THREADS_PER_BLOCK, 0, ctx->streams[stream_id]>>>(
        (const uint8_t *)d_weights, d_input, d_output, out_dim, blocks_per_row
    );
    return map_cuda_err(cudaGetLastError());
}

emoe_status_t emoe_cuda_moe_gemv_q6_k(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
) {
    emoe_status_t st = validate_gemv_args(
        ctx, stream_id, d_weights, d_input, d_output, out_dim, in_dim, EMOE_Q6_K_BLOCK_ELEMS
    );
    if (st != EMOE_OK) {
        return st;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_Q6_K_BLOCK_ELEMS;
    const uint32_t grid = (out_dim - 1u) / EMOE_WARPS_PER_BLOCK + 1u;

    moe_gemv_q6_k_kernel<<<grid, EMOE_THREADS_PER_BLOCK, 0, ctx->streams[stream_id]>>>(
        (const uint8_t *)d_weights, d_input, d_output, out_dim, blocks_per_row
    );
    return map_cuda_err(cudaGetLastError());
}

emoe_status_t emoe_cuda_moe_gemv_iq2_xxs(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
) {
    emoe_status_t st = validate_gemv_args(
        ctx, stream_id, d_weights, d_input, d_output, out_dim, in_dim, EMOE_IQ2_XXS_BLOCK_ELEMS
    );
    if (st != EMOE_OK) {
        return st;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_IQ2_XXS_BLOCK_ELEMS;
    const uint32_t grid = (out_dim - 1u) / EMOE_WARPS_PER_BLOCK + 1u;

    moe_gemv_iq2_xxs_kernel<<<grid, EMOE_THREADS_PER_BLOCK, 0, ctx->streams[stream_id]>>>(
        (const uint8_t *)d_weights, d_input, d_output, out_dim, blocks_per_row
    );
    return map_cuda_err(cudaGetLastError());
}

emoe_status_t emoe_cuda_moe_dispatch_batch(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const float *const *d_expert_outputs,
    const float *h_routing_weights,
    uint32_t num_active,
    uint32_t out_dim,
    float *d_final_out
) {
    if (!ctx || stream_id >= ctx->num_streams || !d_expert_outputs || !h_routing_weights || !d_final_out) {
        return EMOE_ERR_INVALID_ARG;
    }
    cudaError_t dev_err = cudaSetDevice(ctx->device_id);
    if (dev_err != cudaSuccess) {
        return map_cuda_err(dev_err);
    }
    if (out_dim == 0u) {
        return EMOE_OK;
    }
    if (num_active == 0u) {
        return map_cuda_err(cudaMemsetAsync(d_final_out, 0, (size_t)out_dim * sizeof(float), ctx->streams[stream_id]));
    }
    for (uint32_t i = 0; i < num_active; ++i) {
        if (!d_expert_outputs[i]) {
            return EMOE_ERR_INVALID_ARG;
        }
    }

    const uint32_t threads = 256u;
    const uint32_t grid = (out_dim - 1u) / threads + 1u;
    for (uint32_t base = 0; base < num_active; base += EMOE_DISPATCH_MAX_FUSED) {
        emoe_dispatch_batch_args_t args;
        memset(&args, 0, sizeof(args));
        const uint32_t rem = num_active - base;
        const uint32_t count = (rem < EMOE_DISPATCH_MAX_FUSED) ? rem : EMOE_DISPATCH_MAX_FUSED;
        args.count = count;
        for (uint32_t i = 0; i < count; ++i) {
            args.ptrs[i] = d_expert_outputs[base + i];
            args.weights[i] = h_routing_weights[base + i];
        }
        moe_dispatch_batch_fused_kernel<<<grid, threads, 0, ctx->streams[stream_id]>>>(
            args,
            d_final_out,
            out_dim,
            base == 0u ? 1 : 0
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return map_cuda_err(err);
        }
    }
    return EMOE_OK;
}
