/*
 * Portable C11 CPU reference implementation of emoe_cuda.h.
 * Compiled and tested locally via CMake/CTest on macOS M5 Max (no nvcc required).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "emoe_cuda.h"
#include "emoe_iq2_tables.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint64_t k_iq2xxs_grid[256] = {
    EMOE_IQ2XXS_GRID_INIT
};

struct emoe_cuda_ctx {
    int device_id;
    uint32_t num_streams;
    uint64_t event_ns[EMOE_CUDA_MAX_EVENTS];
    uint8_t event_recorded[EMOE_CUDA_MAX_EVENTS];
    uint8_t sync_event_recorded[EMOE_CUDA_MAX_EVENTS];
};

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint16_t load_u16_le(const uint8_t *p) {
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8u));
}

static uint32_t load_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8u)
         | ((uint32_t)p[2] << 16u)
         | ((uint32_t)p[3] << 24u);
}

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t f_bits;

    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            /* Subnormal half -> normalized float32 */
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp--;
            }
            mant &= 0x03FFu;
            f_bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float out;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u));
        *m = (uint8_t)((q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u));
    }
}

static uint32_t popcount7(uint32_t x) {
    uint32_t c = 0u;
    for (uint32_t i = 0; i < 7u; ++i) {
        c += (x >> i) & 1u;
    }
    return c;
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
    out->compute_major = 8;
    out->compute_minor = 9;
    out->total_vram_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    out->free_vram_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    out->sm_count = 128u;
    out->is_cpu_ref = 1u;
    strncpy(out->name, "emoe-cpu-ref (simulated sm_89)", sizeof(out->name) - 1u);
    return EMOE_OK;
}

emoe_status_t emoe_cuda_init(int device_id, uint32_t num_streams, emoe_cuda_ctx_t **out) {
    if (!out || device_id < 0 || num_streams == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    emoe_cuda_ctx_t *ctx = (emoe_cuda_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        return EMOE_ERR_OUT_OF_MEMORY;
    }
    ctx->device_id = device_id;
    ctx->num_streams = num_streams;
    *out = ctx;
    return EMOE_OK;
}

void emoe_cuda_destroy(emoe_cuda_ctx_t *ctx) {
    free(ctx);
}

emoe_status_t emoe_cuda_alloc_pinned(size_t bytes, emoe_pinned_buf_t *out) {
    if (!out || bytes == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096u, bytes) != 0 || !ptr) {
        return EMOE_ERR_OUT_OF_MEMORY;
    }
    memset(ptr, 0, bytes);
    out->ptr = ptr;
    out->bytes = bytes;
    out->is_cuda_pinned = 0u;
    out->reserved = EMOE_PIN_OWNED_ALLOC;
    return EMOE_OK;
}

emoe_status_t emoe_cuda_host_register(void *ptr, size_t bytes, emoe_pinned_buf_t *out) {
    if (!ptr || bytes == 0u || !out) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->ptr = ptr;
    out->bytes = bytes;
    out->is_cuda_pinned = 0u;
    out->reserved = EMOE_PIN_REGISTERED;
    return EMOE_OK;
}

emoe_status_t emoe_cuda_host_unregister(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr || buf->reserved != EMOE_PIN_REGISTERED) {
        return EMOE_ERR_INVALID_ARG;
    }
    memset(buf, 0, sizeof(*buf));
    return EMOE_OK;
}

void emoe_cuda_free_pinned(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr) {
        return;
    }
    if (buf->reserved == EMOE_PIN_REGISTERED) {
        (void)emoe_cuda_host_unregister(buf);
        return;
    }
    free(buf->ptr);
    memset(buf, 0, sizeof(*buf));
}

emoe_status_t emoe_cuda_alloc_device(emoe_cuda_ctx_t *ctx, size_t bytes, void **d_ptr) {
    if (!ctx || !d_ptr || bytes == 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    void *ptr = NULL;
    if (posix_memalign(&ptr, 256u, bytes) != 0 || !ptr) {
        return EMOE_ERR_OUT_OF_MEMORY;
    }
    memset(ptr, 0, bytes);
    *d_ptr = ptr;
    return EMOE_OK;
}

void emoe_cuda_free_device(emoe_cuda_ctx_t *ctx, void *d_ptr) {
    (void)ctx;
    free(d_ptr);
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
    if (bytes > 0u) {
        memcpy(d_dst, h_src, bytes);
    }
    return EMOE_OK;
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
    if (bytes > 0u) {
        memcpy(h_dst, d_src, bytes);
    }
    return EMOE_OK;
}

emoe_status_t emoe_cuda_record_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t event_id
) {
    if (!ctx || stream_id >= ctx->num_streams || event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    ctx->event_ns[event_id] = monotonic_ns();
    ctx->event_recorded[event_id] = 1u;
    return EMOE_OK;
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
    uint64_t s = ctx->event_ns[start_ev];
    uint64_t e = ctx->event_ns[end_ev];
    if (e >= s) {
        *ms_out = (float)((double)(e - s) / 1e6);
    } else {
        *ms_out = -(float)((double)(s - e) / 1e6);
    }
    return EMOE_OK;
}

emoe_status_t emoe_cuda_stream_sync(emoe_cuda_ctx_t *ctx, uint32_t stream_id) {
    if (!ctx || stream_id >= ctx->num_streams) {
        return EMOE_ERR_INVALID_ARG;
    }
    return EMOE_OK;
}

emoe_status_t emoe_cuda_record_sync_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t sync_event_id
) {
    if (!ctx || stream_id >= ctx->num_streams || sync_event_id >= EMOE_CUDA_MAX_EVENTS) {
        return EMOE_ERR_INVALID_ARG;
    }
    ctx->sync_event_recorded[sync_event_id] = 1u;
    return EMOE_OK;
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
    return EMOE_OK;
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
    *ready_out = 1u;
    return EMOE_OK;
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_Q4_0_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint8_t *raw = (const uint8_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q4_0_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const uint8_t *row = raw + (size_t)r * (size_t)bpr * 18u;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint8_t *bp = row + (size_t)b * 18u;
            float d = fp16_to_fp32(load_u16_le(bp));
            const uint8_t *qs = bp + 2u;
            uint32_t base = b * EMOE_Q4_0_BLOCK_ELEMS;
            for (uint32_t j = 0; j < 16u; ++j) {
                int32_t q_lo = (int32_t)(qs[j] & 0x0Fu) - 8;
                int32_t q_hi = (int32_t)(qs[j] >> 4u) - 8;
                acc += (d * (float)q_lo) * d_input[base + j];
                acc += (d * (float)q_hi) * d_input[base + j + 16u];
            }
        }
        d_output[r] = acc;
    }
    return EMOE_OK;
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_Q8_0_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint8_t *raw = (const uint8_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q8_0_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const uint8_t *row = raw + (size_t)r * (size_t)bpr * 34u;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint8_t *bp = row + (size_t)b * 34u;
            float d = fp16_to_fp32(load_u16_le(bp));
            const int8_t *qs = (const int8_t *)(bp + 2u);
            uint32_t base = b * EMOE_Q8_0_BLOCK_ELEMS;
            for (uint32_t j = 0; j < 32u; ++j) {
                acc += (d * (float)qs[j]) * d_input[base + j];
            }
        }
        d_output[r] = acc;
    }
    return EMOE_OK;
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_Q4_K_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint8_t *raw = (const uint8_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q4_K_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const uint8_t *row = raw + (size_t)r * (size_t)bpr * 144u;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint8_t *bp = row + (size_t)b * 144u;
            const float d = fp16_to_fp32(load_u16_le(bp));
            const float dmin = fp16_to_fp32(load_u16_le(bp + 2u));
            const uint8_t *scales = bp + 4u;
            const uint8_t *q = bp + 16u;
            const uint32_t base = b * EMOE_Q4_K_BLOCK_ELEMS;
            for (uint32_t g = 0; g < 4u; ++g) {
                uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                get_scale_min_k4((int)(g * 2u), scales, &sc0, &m0);
                get_scale_min_k4((int)(g * 2u + 1u), scales, &sc1, &m1);
                const float d1 = d * (float)sc0;
                const float min1 = dmin * (float)m0;
                const float d2 = d * (float)sc1;
                const float min2 = dmin * (float)m1;
                const uint8_t *qg = q + g * 32u;
                const uint32_t xbase = base + g * 64u;
                for (uint32_t l = 0; l < 32u; ++l) {
                    acc += (d1 * (float)(qg[l] & 0x0Fu) - min1) * d_input[xbase + l];
                    acc += (d2 * (float)(qg[l] >> 4u) - min2) * d_input[xbase + l + 32u];
                }
            }
        }
        d_output[r] = acc;
    }
    return EMOE_OK;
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_Q6_K_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint8_t *raw = (const uint8_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q6_K_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const uint8_t *row = raw + (size_t)r * (size_t)bpr * 210u;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint8_t *bp = row + (size_t)b * 210u;
            const uint8_t *ql = bp;
            const uint8_t *qh = bp + 128u;
            const int8_t *sc = (const int8_t *)(bp + 192u);
            const float d = fp16_to_fp32(load_u16_le(bp + 208u));
            uint32_t base = b * EMOE_Q6_K_BLOCK_ELEMS;

            for (uint32_t half = 0; half < 2u; ++half) {
                for (uint32_t l = 0; l < 32u; ++l) {
                    const uint32_t is = l / 16u;
                    const int32_t q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0u) & 3u) << 4u)) - 32;
                    const int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2u) & 3u) << 4u)) - 32;
                    const int32_t q3 = (int32_t)((ql[l] >> 4u) | (((qh[l] >> 4u) & 3u) << 4u)) - 32;
                    const int32_t q4 = (int32_t)((ql[l + 32u] >> 4u) | (((qh[l] >> 6u) & 3u) << 4u)) - 32;
                    acc += (d * (float)sc[is + 0u] * (float)q1) * d_input[base + l + 0u];
                    acc += (d * (float)sc[is + 2u] * (float)q2) * d_input[base + l + 32u];
                    acc += (d * (float)sc[is + 4u] * (float)q3) * d_input[base + l + 64u];
                    acc += (d * (float)sc[is + 6u] * (float)q4) * d_input[base + l + 96u];
                }
                base += 128u;
                ql += 64u;
                qh += 32u;
                sc += 8u;
            }
        }
        d_output[r] = acc;
    }
    return EMOE_OK;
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_IQ2_XXS_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint8_t *raw = (const uint8_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_IQ2_XXS_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const uint8_t *row = raw + (size_t)r * (size_t)bpr * 66u;
        for (uint32_t b = 0; b < bpr; ++b) {
            const uint8_t *bp = row + (size_t)b * 66u;
            const float d = fp16_to_fp32(load_u16_le(bp));
            const uint32_t base = b * EMOE_IQ2_XXS_BLOCK_ELEMS;
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                const uint32_t aux0 = load_u32_le(bp + 2u + ib32 * 8u);
                const uint32_t aux1 = load_u32_le(bp + 2u + ib32 * 8u + 4u);
                const float db = d * (0.5f + (float)(aux1 >> 28u)) * 0.25f;
                for (uint32_t l = 0; l < 4u; ++l) {
                    const uint32_t grid_idx = (aux0 >> (8u * l)) & 0xFFu;
                    const uint64_t g64 = k_iq2xxs_grid[grid_idx];
                    const uint32_t s7 = (aux1 >> (7u * l)) & 0x7Fu;
                    const uint32_t signs = s7 | ((popcount7(s7) & 1u) << 7u);
                    const uint32_t xbase = base + ib32 * 32u + l * 8u;
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const float gv = (float)((g64 >> (8u * j)) & 0xFFu);
                        const float sgn = (signs & (1u << j)) ? -1.0f : 1.0f;
                        acc += (db * gv * sgn) * d_input[xbase + j];
                    }
                }
            }
        }
        d_output[r] = acc;
    }
    return EMOE_OK;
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
    if (out_dim == 0u) {
        return EMOE_OK;
    }
    for (uint32_t i = 0; i < num_active; ++i) {
        if (!d_expert_outputs[i]) {
            return EMOE_ERR_INVALID_ARG;
        }
    }
    for (uint32_t j = 0; j < out_dim; ++j) {
        d_final_out[j] = 0.0f;
    }
    for (uint32_t i = 0; i < num_active; ++i) {
        const float w = h_routing_weights[i];
        const float *src = d_expert_outputs[i];
        for (uint32_t j = 0; j < out_dim; ++j) {
            d_final_out[j] += w * src[j];
        }
    }
    return EMOE_OK;
}
