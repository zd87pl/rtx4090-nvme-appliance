#include "emoe_cuda.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Encode common positive/negative power-of-two scales cleanly in IEEE-754 fp16. */
static uint16_t fp32_to_fp16_simple(float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13u) & 0x03FFu;
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | mant);
}

static double oracle_fp16(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t exp = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t f_bits;
    if (exp == 0u) {
        f_bits = sign;
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f;
    memcpy(&f, &f_bits, sizeof(f));
    return (double)f;
}

static void check_abi_layout(void) {
    assert(sizeof(emoe_q4_0_block_t) == 18u);
    assert(sizeof(emoe_q8_0_block_t) == 34u);
    assert(sizeof(emoe_pinned_buf_t) == 24u);
    assert(sizeof(emoe_expert_desc_t) == 32u);
    assert(sizeof(emoe_device_info_t) == 160u);
}

int main(void) {
    check_abi_layout();

    emoe_device_info_t info;
    assert(emoe_cuda_get_device_info(0, &info) == EMOE_OK);
    assert(info.compute_major == 8 && info.compute_minor == 9);
    assert(info.total_vram_bytes >= 24ULL * 1024ULL * 1024ULL * 1024ULL);

    emoe_cuda_ctx_t *ctx = NULL;
    assert(emoe_cuda_init(0, 3u, &ctx) == EMOE_OK);
    assert(ctx != NULL);

    /* Pinned buffer + H2D/D2H round-trip + event timing */
    emoe_pinned_buf_t pinned;
    assert(emoe_cuda_alloc_pinned(4096u, &pinned) == EMOE_OK);
    assert(((uintptr_t)pinned.ptr % 4096u) == 0u);
    uint8_t *pbytes = (uint8_t *)pinned.ptr;
    for (size_t i = 0; i < 1024u; ++i) {
        pbytes[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }

    void *d_buf = NULL;
    assert(emoe_cuda_alloc_device(ctx, 1024u, &d_buf) == EMOE_OK);
    assert(emoe_cuda_record_event(ctx, 0u, 0u) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_buf, pinned.ptr, 1024u) == EMOE_OK);
    assert(emoe_cuda_record_event(ctx, 0u, 1u) == EMOE_OK);
    float elapsed_ms = -1.0f;
    assert(emoe_cuda_event_elapsed_ms(ctx, 0u, 1u, &elapsed_ms) == EMOE_OK);
    assert(elapsed_ms >= 0.0f);

    /* Partitioned sync-only event API must not collide with timing events. */
    uint32_t sync_ready = 0u;
    assert(emoe_cuda_sync_event_query(ctx, 0u, &sync_ready) == EMOE_ERR_INVALID_ARG);
    assert(emoe_cuda_record_sync_event(ctx, 0u, 0u) == EMOE_OK);
    assert(emoe_cuda_stream_wait_sync_event(ctx, 1u, 0u) == EMOE_OK);
    assert(emoe_cuda_sync_event_query(ctx, 0u, &sync_ready) == EMOE_OK);
    assert(sync_ready == 1u);

    uint8_t verify[1024];
    memset(verify, 0, sizeof(verify));
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, verify, d_buf, 1024u) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    assert(memcmp(verify, pbytes, 1024u) == 0);
    emoe_cuda_free_device(ctx, d_buf);
    emoe_cuda_free_pinned(&pinned);

    /* Q4_0 GEMV accuracy vs FP64 oracle */
    const uint32_t out_dim = 4u;
    const uint32_t in_dim = 64u;
    const uint32_t bpr = in_dim / EMOE_Q4_0_BLOCK_ELEMS;
    emoe_q4_0_block_t w_q4[4 * 2];
    float x[64];
    for (uint32_t i = 0; i < in_dim; ++i) {
        x[i] = ((float)((int32_t)i - 32)) * 0.03125f;
    }
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr; ++b) {
            emoe_q4_0_block_t *blk = &w_q4[r * bpr + b];
            blk->d = fp32_to_fp16_simple(0.25f * (float)(r + 1u));
            for (uint32_t j = 0; j < 16u; ++j) {
                uint8_t lo = (uint8_t)((r * 3u + b + j) & 0x0Fu);
                uint8_t hi = (uint8_t)((r * 5u + b * 2u + j + 7u) & 0x0Fu);
                blk->qs[j] = (uint8_t)(lo | (hi << 4u));
            }
        }
    }
    void *d_w4 = NULL, *d_x = NULL, *d_y0 = NULL, *d_y1 = NULL, *d_final = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q4), &d_w4) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, sizeof(x), &d_x) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_y0) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_y1) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_final) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_w4, w_q4, sizeof(w_q4)) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_x, x, sizeof(x)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q4_0(ctx, 0u, d_w4, (const float *)d_x, (float *)d_y0, out_dim, in_dim) == EMOE_OK);
    float y0[4];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, y0, d_y0, sizeof(y0)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr; ++b) {
            emoe_q4_0_block_t *blk = &w_q4[r * bpr + b];
            double d = oracle_fp16(blk->d);
            for (uint32_t j = 0; j < 16u; ++j) {
                ref += (d * (double)((int32_t)(blk->qs[j] & 0x0Fu) - 8)) * (double)x[b * 32u + j];
                ref += (d * (double)((int32_t)(blk->qs[j] >> 4u) - 8)) * (double)x[b * 32u + j + 16u];
            }
        }
        assert(fabs((double)y0[r] - ref) < 1e-4);
    }

    /* Q8_0 GEMV accuracy vs FP64 oracle */
    emoe_q8_0_block_t w_q8[4 * 2];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr; ++b) {
            emoe_q8_0_block_t *blk = &w_q8[r * bpr + b];
            blk->d = fp32_to_fp16_simple(0.125f * (float)(b + 1u));
            for (uint32_t j = 0; j < 32u; ++j) {
                blk->qs[j] = (int8_t)((int32_t)((r * 13u + j * 3u) % 61u) - 30);
            }
        }
    }
    void *d_w8 = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q8), &d_w8) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 1u, d_w8, w_q8, sizeof(w_q8)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q8_0(ctx, 1u, d_w8, (const float *)d_x, (float *)d_y1, out_dim, in_dim) == EMOE_OK);
    float y1[4];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 1u, y1, d_y1, sizeof(y1)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 1u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr; ++b) {
            emoe_q8_0_block_t *blk = &w_q8[r * bpr + b];
            double d = oracle_fp16(blk->d);
            for (uint32_t j = 0; j < 32u; ++j) {
                ref += (d * (double)blk->qs[j]) * (double)x[b * 32u + j];
            }
        }
        assert(fabs((double)y1[r] - ref) < 1e-4);
    }

    /* Weighted top_k dispatch */
    const float *outs[2] = {(const float *)d_y0, (const float *)d_y1};
    const float weights[2] = {0.7f, 0.3f};
    assert(emoe_cuda_moe_dispatch_batch(ctx, 0u, outs, weights, 2u, out_dim, (float *)d_final) == EMOE_OK);
    float yf[4];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, yf, d_final, sizeof(yf)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.7 * (double)y0[r] + 0.3 * (double)y1[r];
        assert(fabs((double)yf[r] - ref) < 1e-4);
    }

    emoe_cuda_free_device(ctx, d_w8);
    emoe_cuda_free_device(ctx, d_w4);
    emoe_cuda_free_device(ctx, d_x);
    emoe_cuda_free_device(ctx, d_y0);
    emoe_cuda_free_device(ctx, d_y1);
    emoe_cuda_free_device(ctx, d_final);
    emoe_cuda_destroy(ctx);

    printf("test_cuda_abi: PASS (%s, elapsed=%.4f ms)\n", info.name, elapsed_ms);
    return 0;
}
