/*
 * Portable C11 CPU reference implementation of emoe_cuda.h.
 * Compiled and tested locally via CMake/CTest on macOS M5 Max (no nvcc required).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "emoe_cuda.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
    return EMOE_OK;
}

void emoe_cuda_free_pinned(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr) {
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
    const emoe_q4_0_block_t *blocks = (const emoe_q4_0_block_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q4_0_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const emoe_q4_0_block_t *row = blocks + (size_t)r * (size_t)bpr;
        for (uint32_t b = 0; b < bpr; ++b) {
            float d = fp16_to_fp32(row[b].d);
            uint32_t base = b * EMOE_Q4_0_BLOCK_ELEMS;
            for (uint32_t j = 0; j < 16u; ++j) {
                int32_t q_lo = (int32_t)(row[b].qs[j] & 0x0Fu) - 8;
                int32_t q_hi = (int32_t)(row[b].qs[j] >> 4u) - 8;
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
    const emoe_q8_0_block_t *blocks = (const emoe_q8_0_block_t *)d_weights;
    const uint32_t bpr = in_dim / EMOE_Q8_0_BLOCK_ELEMS;

    for (uint32_t r = 0; r < out_dim; ++r) {
        float acc = 0.0f;
        const emoe_q8_0_block_t *row = blocks + (size_t)r * (size_t)bpr;
        for (uint32_t b = 0; b < bpr; ++b) {
            float d = fp16_to_fp32(row[b].d);
            uint32_t base = b * EMOE_Q8_0_BLOCK_ELEMS;
            for (uint32_t j = 0; j < 32u; ++j) {
                acc += (d * (float)row[b].qs[j]) * d_input[base + j];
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
    for (uint32_t j = 0; j < out_dim; ++j) {
        d_final_out[j] = 0.0f;
    }
    for (uint32_t i = 0; i < num_active; ++i) {
        if (!d_expert_outputs[i]) {
            return EMOE_ERR_INVALID_ARG;
        }
        float w = h_routing_weights[i];
        const float *src = d_expert_outputs[i];
        for (uint32_t j = 0; j < out_dim; ++j) {
            d_final_out[j] += w * src[j];
        }
    }
    return EMOE_OK;
}
