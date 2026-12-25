#include "emoe_cuda.h"
#include "../src/emoe_iq2_tables.h"

/*
 * CMake Release builds define NDEBUG, which turns every assert() into a no-op.
 * This test performs its CUDA/CPU-ref API calls *inside* assert(), so under
 * NDEBUG those calls (init, pinned alloc, memcpy, GEMV, ...) were compiled out,
 * leaving outputs uninitialized and crashing (SIGSEGV) while also tripping
 * -Wuninitialized / -Wunused warnings. Keep assertions enabled in all build types.
 */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint64_t k_oracle_iq2xxs_grid[256] = {
    EMOE_IQ2XXS_GRID_INIT
};

/* Encode common positive/negative values cleanly in IEEE-754 fp16. */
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

static void oracle_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u));
        *m = (uint8_t)((q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u));
    }
}

static uint32_t oracle_popcount7(uint32_t x) {
    uint32_t c = 0u;
    for (uint32_t i = 0; i < 7u; ++i) {
        c += (x >> i) & 1u;
    }
    return c;
}

static void check_abi_layout(void) {
    assert(sizeof(emoe_q4_0_block_t) == 18u);
    assert(sizeof(emoe_q8_0_block_t) == 34u);
    assert(sizeof(emoe_q4_k_block_t) == 144u);
    assert(sizeof(emoe_q6_k_block_t) == 210u);
    assert(sizeof(emoe_iq2_xxs_block_t) == 66u);
    assert(sizeof(emoe_pinned_buf_t) == 24u);
    assert(sizeof(emoe_expert_desc_t) == 32u);
    assert(sizeof(emoe_device_info_t) == 160u);
}

static void assert_close(float got, double ref, double abs_tol, double rel_tol, const char *label) {
    double diff = fabs((double)got - ref);
    double tol = abs_tol + rel_tol * fabs(ref);
    if (diff > tol) {
        fprintf(stderr, "FAIL %s: got=%g ref=%g diff=%g tol=%g\n", label, (double)got, ref, diff, tol);
        assert(diff <= tol);
    }
}

int main(void) {
    check_abi_layout();

    emoe_device_info_t info;
    assert(emoe_cuda_get_device_info(0, &info) == EMOE_OK);
    assert(info.compute_major > 0);
    if (info.is_cpu_ref) {
        assert(info.compute_major == 8 && info.compute_minor == 9);
    }
    assert(info.total_vram_bytes > 0ULL);

    /* DP4A dual-int8 quantization on GPU achieves ~1e-3 relative tol; CPU ref is exact fp32. */
    const double gemv_abs_tol = info.is_cpu_ref ? 1e-4 : 1e-2;
    const double gemv_rel_tol = info.is_cpu_ref ? 1e-5 : 1e-2;

    emoe_cuda_ctx_t *ctx = NULL;
    assert(emoe_cuda_init(0, 3u, &ctx) == EMOE_OK);
    assert(ctx != NULL);

    /* Pinned alloc + H2D/D2H round-trip + event timing */
    emoe_pinned_buf_t pinned;
    assert(emoe_cuda_alloc_pinned(4096u, &pinned) == EMOE_OK);
    assert(((uintptr_t)pinned.ptr % 4096u) == 0u);
    assert(pinned.reserved == EMOE_PIN_OWNED_ALLOC);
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

    /* cudaHostRegister / cudaHostUnregister ownership & error checks */
    uint8_t *caller_buf = (uint8_t *)malloc(4096u);
    assert(caller_buf != NULL);
    for (size_t i = 0; i < 1024u; ++i) {
        caller_buf[i] = (uint8_t)((i * 19u + 7u) & 0xFFu);
    }
    emoe_pinned_buf_t reg;
    assert(emoe_cuda_host_register(NULL, 4096u, &reg) == EMOE_ERR_INVALID_ARG);
    assert(emoe_cuda_host_register(caller_buf, 0u, &reg) == EMOE_ERR_INVALID_ARG);
    assert(emoe_cuda_host_register(caller_buf, 4096u, &reg) == EMOE_OK);
    assert(reg.ptr == caller_buf);
    assert(reg.bytes == 4096u);
    assert(reg.reserved == EMOE_PIN_REGISTERED);
    /* Owned alloc must be rejected by host_unregister. */
    assert(emoe_cuda_host_unregister(&pinned) == EMOE_ERR_INVALID_ARG);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_buf, reg.ptr, 1024u) == EMOE_OK);
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, verify, d_buf, 1024u) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    assert(memcmp(verify, caller_buf, 1024u) == 0);
    assert(emoe_cuda_host_unregister(&reg) == EMOE_OK);
    assert(reg.ptr == NULL);
    assert(emoe_cuda_host_unregister(&reg) == EMOE_ERR_INVALID_ARG);
    /* Re-register and verify free_pinned delegates to unregister without freeing caller_buf. */
    assert(emoe_cuda_host_register(caller_buf, 4096u, &reg) == EMOE_OK);
    emoe_cuda_free_pinned(&reg);
    assert(reg.ptr == NULL);
    assert(caller_buf[0] == 7u);
    free(caller_buf);

    emoe_cuda_free_device(ctx, d_buf);
    emoe_cuda_free_pinned(&pinned);

    /* Common input vector x[512] covering > 1 super-block / odd-block counts. */
    const uint32_t out_dim = 5u; /* non-multiple of EMOE_WARPS_PER_BLOCK=4 */
    const uint32_t in_dim_32 = 96u; /* 3 (odd!) 32-elem blocks per row */
    const uint32_t bpr_32 = in_dim_32 / EMOE_Q4_0_BLOCK_ELEMS;
    const uint32_t in_dim_256 = 512u; /* 2 super-blocks per row (odd-aligned Q6_K/IQ2_XXS) */
    const uint32_t bpr_256 = in_dim_256 / 256u;

    float x512[512];
    for (uint32_t i = 0; i < in_dim_256; ++i) {
        x512[i] = ((float)((int32_t)(i % 64u) - 32)) * 0.03125f;
    }

    void *d_x = NULL, *d_y0 = NULL, *d_y1 = NULL, *d_final = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(x512), &d_x) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_y0) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_y1) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_final) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_x, x512, sizeof(x512)) == EMOE_OK);

    /* Q4_0 GEMV (3 odd blocks/row, 5 rows, plus +1B unaligned device buffer offset test!) */
    emoe_q4_0_block_t w_q4[5 * 3];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr_32; ++b) {
            emoe_q4_0_block_t *blk = &w_q4[r * bpr_32 + b];
            blk->d = fp32_to_fp16_simple(0.25f * (float)(r + 1u));
            for (uint32_t j = 0; j < 16u; ++j) {
                uint8_t lo = (uint8_t)((r * 3u + b + j) & 0x0Fu);
                uint8_t hi = (uint8_t)((r * 5u + b * 2u + j + 7u) & 0x0Fu);
                blk->qs[j] = (uint8_t)(lo | (hi << 4u));
            }
        }
    }
    uint8_t w_q4_unaligned[sizeof(w_q4) + 3u];
    memset(w_q4_unaligned, 0xAA, sizeof(w_q4_unaligned));
    memcpy(w_q4_unaligned + 3u, w_q4, sizeof(w_q4));
    void *d_w4 = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q4_unaligned), &d_w4) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_w4, w_q4_unaligned, sizeof(w_q4_unaligned)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q4_0(ctx, 0u, (const uint8_t *)d_w4 + 3u, (const float *)d_x, (float *)d_y0, out_dim, in_dim_32) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q4_0(ctx, 0u, d_w4, (const float *)d_x, (float *)d_y0, out_dim, 31u) == EMOE_ERR_INVALID_ARG);
    float y0[5];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, y0, d_y0, sizeof(y0)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr_32; ++b) {
            emoe_q4_0_block_t *blk = &w_q4[r * bpr_32 + b];
            double d = oracle_fp16(blk->d);
            for (uint32_t j = 0; j < 16u; ++j) {
                ref += (d * (double)((int32_t)(blk->qs[j] & 0x0Fu) - 8)) * (double)x512[b * 32u + j];
                ref += (d * (double)((int32_t)(blk->qs[j] >> 4u) - 8)) * (double)x512[b * 32u + j + 16u];
            }
        }
        assert_close(y0[r], ref, gemv_abs_tol, gemv_rel_tol, "q4_0_unaligned");
    }

    /* Q8_0 GEMV (3 odd blocks/row, 5 rows, +1B unaligned buffer offset) */
    emoe_q8_0_block_t w_q8[5 * 3];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr_32; ++b) {
            emoe_q8_0_block_t *blk = &w_q8[r * bpr_32 + b];
            blk->d = fp32_to_fp16_simple(0.125f * (float)(b + 1u));
            for (uint32_t j = 0; j < 32u; ++j) {
                blk->qs[j] = (int8_t)((int32_t)((r * 13u + b * 7u + j * 3u) % 61u) - 30);
            }
        }
    }
    uint8_t w_q8_unaligned[sizeof(w_q8) + 1u];
    w_q8_unaligned[0] = 0x55;
    memcpy(w_q8_unaligned + 1u, w_q8, sizeof(w_q8));
    void *d_w8 = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q8_unaligned), &d_w8) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 1u, d_w8, w_q8_unaligned, sizeof(w_q8_unaligned)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q8_0(ctx, 1u, (const uint8_t *)d_w8 + 1u, (const float *)d_x, (float *)d_y1, out_dim, in_dim_32) == EMOE_OK);
    float y1[5];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 1u, y1, d_y1, sizeof(y1)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 1u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr_32; ++b) {
            emoe_q8_0_block_t *blk = &w_q8[r * bpr_32 + b];
            double d = oracle_fp16(blk->d);
            for (uint32_t j = 0; j < 32u; ++j) {
                ref += (d * (double)blk->qs[j]) * (double)x512[b * 32u + j];
            }
        }
        assert_close(y1[r], ref, gemv_abs_tol, gemv_rel_tol, "q8_0_unaligned");
    }

    /* Q4_K GEMV (5 rows x 2 super-blocks = 512 elems, exercises all 8 packed 6-bit scales/mins) */
    emoe_q4_k_block_t w_q4k[5 * 2];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_q4_k_block_t *blk = &w_q4k[r * bpr_256 + b];
            blk->d = fp32_to_fp16_simple(0.0625f * (float)(b + 1u));
            blk->dmin = fp32_to_fp16_simple(0.03125f * (float)((r % 3u) + 1u));
            for (uint32_t i = 0; i < 12u; ++i) {
                blk->scales[i] = (uint8_t)(((r * 29u + b * 17u + i * 37u) & 0xFFu));
            }
            for (uint32_t i = 0; i < 128u; ++i) {
                uint8_t lo = (uint8_t)((r + b * 3u + i) & 0x0Fu);
                uint8_t hi = (uint8_t)((r * 2u + b + i * 5u) & 0x0Fu);
                blk->qs[i] = (uint8_t)(lo | (hi << 4u));
            }
        }
    }
    void *d_w4k = NULL, *d_yk = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q4k), &d_w4k) == EMOE_OK);
    assert(emoe_cuda_alloc_device(ctx, out_dim * sizeof(float), &d_yk) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 0u, d_w4k, w_q4k, sizeof(w_q4k)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q4_k(ctx, 0u, d_w4k, (const float *)d_x, (float *)d_yk, out_dim, in_dim_256) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q4_k(ctx, 0u, d_w4k, (const float *)d_x, (float *)d_yk, out_dim, 128u) == EMOE_ERR_INVALID_ARG);
    float yk[5];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, yk, d_yk, sizeof(yk)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_q4_k_block_t *blk = &w_q4k[r * bpr_256 + b];
            double d = oracle_fp16(blk->d);
            double dmin = oracle_fp16(blk->dmin);
            for (uint32_t g = 0; g < 4u; ++g) {
                uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                oracle_get_scale_min_k4((int)(g * 2u), blk->scales, &sc0, &m0);
                oracle_get_scale_min_k4((int)(g * 2u + 1u), blk->scales, &sc1, &m1);
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint8_t q = blk->qs[g * 32u + l];
                    ref += (d * (double)sc0 * (double)(q & 0x0Fu) - dmin * (double)m0) * (double)x512[b * 256u + g * 64u + l];
                    ref += (d * (double)sc1 * (double)(q >> 4u) - dmin * (double)m1) * (double)x512[b * 256u + g * 64u + l + 32u];
                }
            }
        }
        assert_close(yk[r], ref, info.is_cpu_ref ? 1e-3 : 1e-2, info.is_cpu_ref ? 1e-5 : 1e-2, "q4_k");
    }

    /* Q6_K GEMV (5 rows x 2 super-blocks, odd 210B blocks!) */
    emoe_q6_k_block_t w_q6k[5 * 2];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_q6_k_block_t *blk = &w_q6k[r * bpr_256 + b];
            for (uint32_t i = 0; i < 128u; ++i) {
                blk->ql[i] = (uint8_t)((r * 17u + b * 23u + i * 7u) & 0xFFu);
            }
            for (uint32_t i = 0; i < 64u; ++i) {
                blk->qh[i] = (uint8_t)((r * 31u + b * 11u + i * 13u) & 0xFFu);
            }
            for (uint32_t i = 0; i < 16u; ++i) {
                blk->scales[i] = (int8_t)((int32_t)((r * 5u + b * 3u + i * 7u) % 25u) - 12);
            }
            blk->d = fp32_to_fp16_simple(0.03125f * (float)(b + 1u));
        }
    }
    void *d_w6k = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_q6k), &d_w6k) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 1u, d_w6k, w_q6k, sizeof(w_q6k)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_q6_k(ctx, 1u, d_w6k, (const float *)d_x, (float *)d_yk, out_dim, in_dim_256) == EMOE_OK);
    assert(emoe_cuda_memcpy_d2h_async(ctx, 1u, yk, d_yk, sizeof(yk)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 1u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_q6_k_block_t *blk = &w_q6k[r * bpr_256 + b];
            double d = oracle_fp16(blk->d);
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint8_t *ql = blk->ql + half * 64u;
                const uint8_t *qh = blk->qh + half * 32u;
                const int8_t *sc = blk->scales + half * 8u;
                uint32_t base = b * 256u + half * 128u;
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint32_t is = l / 16u;
                    int32_t q1 = (int32_t)((ql[l] & 0x0Fu) | (((qh[l] >> 0u) & 3u) << 4u)) - 32;
                    int32_t q2 = (int32_t)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2u) & 3u) << 4u)) - 32;
                    int32_t q3 = (int32_t)((ql[l] >> 4u) | (((qh[l] >> 4u) & 3u) << 4u)) - 32;
                    int32_t q4 = (int32_t)((ql[l + 32u] >> 4u) | (((qh[l] >> 6u) & 3u) << 4u)) - 32;
                    ref += (d * (double)sc[is + 0u] * (double)q1) * (double)x512[base + l];
                    ref += (d * (double)sc[is + 2u] * (double)q2) * (double)x512[base + l + 32u];
                    ref += (d * (double)sc[is + 4u] * (double)q3) * (double)x512[base + l + 64u];
                    ref += (d * (double)sc[is + 6u] * (double)q4) * (double)x512[base + l + 96u];
                }
            }
        }
        assert_close(yk[r], ref, info.is_cpu_ref ? 1e-3 : 1e-2, info.is_cpu_ref ? 1e-5 : 1e-2, "q6_k");
    }

    /* IQ2_XXS GEMV (5 rows x 2 super-blocks, odd 66B blocks + canonical GGML codebook!) */
    emoe_iq2_xxs_block_t w_iq2[5 * 2];
    for (uint32_t r = 0; r < out_dim; ++r) {
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_iq2_xxs_block_t *blk = &w_iq2[r * bpr_256 + b];
            blk->d = fp32_to_fp16_simple(0.0625f * (float)(b + 1u));
            for (uint32_t i = 0; i < 32u; ++i) {
                blk->qs[i] = (uint16_t)(((r * 971u + b * 521u + i * 257u) & 0xFFFFu));
            }
        }
    }
    void *d_wiq2 = NULL;
    assert(emoe_cuda_alloc_device(ctx, sizeof(w_iq2), &d_wiq2) == EMOE_OK);
    assert(emoe_cuda_memcpy_h2d_async(ctx, 2u, d_wiq2, w_iq2, sizeof(w_iq2)) == EMOE_OK);
    assert(emoe_cuda_moe_gemv_iq2_xxs(ctx, 2u, d_wiq2, (const float *)d_x, (float *)d_yk, out_dim, in_dim_256) == EMOE_OK);
    assert(emoe_cuda_memcpy_d2h_async(ctx, 2u, yk, d_yk, sizeof(yk)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 2u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < bpr_256; ++b) {
            emoe_iq2_xxs_block_t *blk = &w_iq2[r * bpr_256 + b];
            double d = oracle_fp16(blk->d);
            const uint8_t *qs = (const uint8_t *)blk->qs;
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint32_t aux0 = 0u, aux1 = 0u;
                memcpy(&aux0, qs + ib32 * 8u, 4u);
                memcpy(&aux1, qs + ib32 * 8u + 4u, 4u);
                double db = d * (0.5 + (double)(aux1 >> 28u)) * 0.25;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t g64 = k_oracle_iq2xxs_grid[(aux0 >> (8u * l)) & 0xFFu];
                    uint32_t s7 = (aux1 >> (7u * l)) & 0x7Fu;
                    uint32_t signs = s7 | ((oracle_popcount7(s7) & 1u) << 7u);
                    for (uint32_t j = 0; j < 8u; ++j) {
                        double gv = (double)((g64 >> (8u * j)) & 0xFFu);
                        double sgn = (signs & (1u << j)) ? -1.0 : 1.0;
                        ref += (db * gv * sgn) * (double)x512[b * 256u + ib32 * 32u + l * 8u + j];
                    }
                }
            }
        }
        assert_close(yk[r], ref, info.is_cpu_ref ? 1e-3 : 1e-2, info.is_cpu_ref ? 1e-5 : 1e-2, "iq2_xxs");
    }

    /* Fused weighted top_k dispatch: 2 active, 0 active, and 18 active (> EMOE_DISPATCH_MAX_FUSED chunking) */
    const float *outs[2] = {(const float *)d_y0, (const float *)d_y1};
    const float weights[2] = {0.7f, 0.3f};
    assert(emoe_cuda_moe_dispatch_batch(ctx, 0u, outs, weights, 2u, out_dim, (float *)d_final) == EMOE_OK);
    float yf[5];
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, yf, d_final, sizeof(yf)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.7 * (double)y0[r] + 0.3 * (double)y1[r];
        assert_close(yf[r], ref, 1e-4, 0.0, "dispatch_2");
    }

    const float *outs_18[18];
    float weights_18[18];
    for (uint32_t i = 0; i < 18u; ++i) {
        outs_18[i] = (i & 1u) ? (const float *)d_y1 : (const float *)d_y0;
        weights_18[i] = 0.1f * (float)((i % 5u) + 1u);
    }
    assert(emoe_cuda_moe_dispatch_batch(ctx, 0u, outs_18, weights_18, 18u, out_dim, (float *)d_final) == EMOE_OK);
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, yf, d_final, sizeof(yf)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        double ref = 0.0;
        for (uint32_t i = 0; i < 18u; ++i) {
            ref += (double)weights_18[i] * (double)((i & 1u) ? y1[r] : y0[r]);
        }
        assert_close(yf[r], ref, 1e-3, 0.0, "dispatch_18");
    }

    assert(emoe_cuda_moe_dispatch_batch(ctx, 0u, outs, weights, 0u, out_dim, (float *)d_final) == EMOE_OK);
    assert(emoe_cuda_memcpy_d2h_async(ctx, 0u, yf, d_final, sizeof(yf)) == EMOE_OK);
    assert(emoe_cuda_stream_sync(ctx, 0u) == EMOE_OK);
    for (uint32_t r = 0; r < out_dim; ++r) {
        assert_close(yf[r], 0.0, 1e-7, 0.0, "dispatch_0");
    }

    /* Null pointer in expert output list must be rejected. */
    const float *bad_outs[2] = {(const float *)d_y0, NULL};
    assert(emoe_cuda_moe_dispatch_batch(ctx, 0u, bad_outs, weights, 2u, out_dim, (float *)d_final) == EMOE_ERR_INVALID_ARG);

    emoe_cuda_free_device(ctx, d_wiq2);
    emoe_cuda_free_device(ctx, d_w6k);
    emoe_cuda_free_device(ctx, d_w4k);
    emoe_cuda_free_device(ctx, d_yk);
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
