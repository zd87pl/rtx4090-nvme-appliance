#ifndef EMOE_CUDA_H
#define EMOE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMOE_CUDA_MAX_EVENTS 64u
#define EMOE_Q4_0_BLOCK_ELEMS 32u
#define EMOE_Q8_0_BLOCK_ELEMS 32u
#define EMOE_Q4_K_BLOCK_ELEMS 256u
#define EMOE_Q6_K_BLOCK_ELEMS 256u
#define EMOE_IQ2_XXS_BLOCK_ELEMS 256u
#define EMOE_DISPATCH_MAX_FUSED 16u

/* Ownership tags stored in emoe_pinned_buf_t.reserved (preserves 24-byte ABI). */
#define EMOE_PIN_OWNED_ALLOC 0u
#define EMOE_PIN_REGISTERED 1u

typedef enum emoe_status {
    EMOE_OK = 0,
    EMOE_ERR_INVALID_ARG = 1,
    EMOE_ERR_NO_DEVICE = 2,
    EMOE_ERR_OUT_OF_MEMORY = 3,
    EMOE_ERR_CUDA = 4,
    EMOE_ERR_UNSUPPORTED = 5,
    EMOE_ERR_INTERNAL = 6
} emoe_status_t;

typedef enum emoe_quant_type {
    EMOE_Q_F32 = 0,
    EMOE_Q_F16 = 1,
    EMOE_Q_BF16 = 2,
    EMOE_Q_Q8_0 = 3,
    EMOE_Q_Q4_0 = 4,
    EMOE_Q_Q4_K = 5,
    EMOE_Q_Q2_K = 6,
    EMOE_Q_IQ2_XXS = 7,
    EMOE_Q_Q5_K = 8,
    EMOE_Q_Q6_K = 9,
    EMOE_Q_IQ2_XS = 10,
    EMOE_Q_IQ3_XXS = 11,
    EMOE_Q_IQ4_XS = 12
} emoe_quant_type_t;

typedef struct emoe_device_info {
    int32_t compute_major;
    int32_t compute_minor;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    uint32_t sm_count;
    uint32_t is_cpu_ref;
    char name[128];
} emoe_device_info_t;

typedef struct emoe_pinned_buf {
    void *ptr;
    size_t bytes;
    uint32_t is_cuda_pinned;
    uint32_t reserved; /* EMOE_PIN_OWNED_ALLOC or EMOE_PIN_REGISTERED */
} emoe_pinned_buf_t;

typedef struct emoe_expert_desc {
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t quant_type;
    uint32_t reserved;
    uint64_t byte_size;
    const void *d_weights;
} emoe_expert_desc_t;

/* GGML-compatible Q4_0 block (18 bytes: fp16 scale + 32 4-bit weights offset by -8). */
typedef struct emoe_q4_0_block {
    uint16_t d;
    uint8_t qs[16];
} emoe_q4_0_block_t;

/* GGML-compatible Q8_0 block (34 bytes: fp16 scale + 32 int8 weights). */
typedef struct emoe_q8_0_block {
    uint16_t d;
    int8_t qs[32];
} emoe_q8_0_block_t;

/* GGML-compatible Q4_K super-block (144 bytes: fp16 d, dmin + 12B scales/mins + 128B 4-bit qs). */
typedef struct emoe_q4_k_block {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} emoe_q4_k_block_t;

/* GGML-compatible Q6_K super-block (210 bytes: 128B ql + 64B qh + 16B int8 scales + fp16 d). */
typedef struct emoe_q6_k_block {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} emoe_q6_k_block_t;

/* GGML-compatible IQ2_XXS super-block (66 bytes: fp16 d + 32 x uint16_t packed grid/sign words). */
typedef struct emoe_iq2_xxs_block {
    uint16_t d;
    uint16_t qs[32];
} emoe_iq2_xxs_block_t;

typedef struct emoe_cuda_ctx emoe_cuda_ctx_t;

const char *emoe_status_str(emoe_status_t status);

emoe_status_t emoe_cuda_get_device_info(int device_id, emoe_device_info_t *out);

emoe_status_t emoe_cuda_init(int device_id, uint32_t num_streams, emoe_cuda_ctx_t **out);
void emoe_cuda_destroy(emoe_cuda_ctx_t *ctx);

emoe_status_t emoe_cuda_alloc_pinned(size_t bytes, emoe_pinned_buf_t *out);
void emoe_cuda_free_pinned(emoe_pinned_buf_t *buf);

/*
 * Pin/unpin caller-owned host memory (e.g., StagingRing mlock buffers) via cudaHostRegister /
 * cudaHostUnregister without transferring allocation ownership.
 */
emoe_status_t emoe_cuda_host_register(void *ptr, size_t bytes, emoe_pinned_buf_t *out);
emoe_status_t emoe_cuda_host_unregister(emoe_pinned_buf_t *buf);

emoe_status_t emoe_cuda_alloc_device(emoe_cuda_ctx_t *ctx, size_t bytes, void **d_ptr);
void emoe_cuda_free_device(emoe_cuda_ctx_t *ctx, void *d_ptr);

emoe_status_t emoe_cuda_memcpy_h2d_async(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    void *d_dst,
    const void *h_src,
    size_t bytes
);

emoe_status_t emoe_cuda_memcpy_d2h_async(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    void *h_dst,
    const void *d_src,
    size_t bytes
);

emoe_status_t emoe_cuda_record_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t event_id
);

emoe_status_t emoe_cuda_event_elapsed_ms(
    emoe_cuda_ctx_t *ctx,
    uint32_t start_ev,
    uint32_t end_ev,
    float *ms_out
);

emoe_status_t emoe_cuda_stream_sync(emoe_cuda_ctx_t *ctx, uint32_t stream_id);

/*
 * Dedicated sync-only event API backed by partitioned cudaEventDisableTiming slots.
 * Keeps timing event slots (emoe_cuda_record_event / emoe_cuda_event_elapsed_ms) untouched.
 */
emoe_status_t emoe_cuda_record_sync_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t sync_event_id
);

emoe_status_t emoe_cuda_stream_wait_sync_event(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    uint32_t sync_event_id
);

/* Sets *ready_out to 1 if completed, 0 if still pending (non-polling cudaEventQuery). */
emoe_status_t emoe_cuda_sync_event_query(
    emoe_cuda_ctx_t *ctx,
    uint32_t sync_event_id,
    uint32_t *ready_out
);

emoe_status_t emoe_cuda_moe_gemv_q4_0(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
);

emoe_status_t emoe_cuda_moe_gemv_q8_0(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
);

emoe_status_t emoe_cuda_moe_gemv_q4_k(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
);

emoe_status_t emoe_cuda_moe_gemv_q6_k(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
);

emoe_status_t emoe_cuda_moe_gemv_iq2_xxs(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const void *d_weights,
    const float *d_input,
    float *d_output,
    uint32_t out_dim,
    uint32_t in_dim
);

/*
 * Fused weighted top_k expert output accumulation.
 * Single kernel launch for num_active <= EMOE_DISPATCH_MAX_FUSED (16);
 * larger active counts are fused in chunks of up to 16 experts.
 */
emoe_status_t emoe_cuda_moe_dispatch_batch(
    emoe_cuda_ctx_t *ctx,
    uint32_t stream_id,
    const float *const *d_expert_outputs,
    const float *h_routing_weights,
    uint32_t num_active,
    uint32_t out_dim,
    float *d_final_out
);

#ifdef __cplusplus
}
#endif

#endif /* EMOE_CUDA_H */
