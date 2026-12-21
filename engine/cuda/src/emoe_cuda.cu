/*
 * RTX 4090 (Ada Lovelace sm_89) CUDA backend for the emoe tiered MoE engine.
 * Implements pinned host staging allocations, multi-stream async H2D/D2H transfers,
 * CUDA events, warp-shuffle quantized Q4_0 / Q8_0 MoE GEMV kernels, and weighted
 * top_k expert output accumulation.
 */

#include "emoe_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

/*
 * One warp computes one output row for Q4_0 weights [out_dim, in_dim] against float x[in_dim].
 * Each Q4_0 block has 32 elements: low nibbles = elems 0..15, high nibbles = elems 16..31.
 */
__global__ void moe_gemv_q4_0_kernel(
    const emoe_q4_0_block_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * warps_per_block + warp_id;
    if (row >= out_dim) {
        return;
    }

    const emoe_q4_0_block_t *row_ptr = weights + (size_t)row * (size_t)blocks_per_row;
    float acc = 0.0f;

    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const emoe_q4_0_block_t blk = row_ptr[b];
        __half scale_h;
        memcpy(&scale_h, &blk.d, sizeof(scale_h));
        const float d = __half2float(scale_h);

        const uint32_t base = b * 32u;
        const uint32_t byte_idx = lane & 15u;
        const uint8_t packed = blk.qs[byte_idx];
        const int32_t q = (lane < 16u) ? ((int32_t)(packed & 0x0Fu) - 8)
                                       : ((int32_t)(packed >> 4u) - 8);
        acc = fmaf(d * (float)q, x[base + lane], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

/*
 * One warp computes one output row for Q8_0 weights [out_dim, in_dim] against float x[in_dim].
 */
__global__ void moe_gemv_q8_0_kernel(
    const emoe_q8_0_block_t *__restrict__ weights,
    const float *__restrict__ x,
    float *__restrict__ y,
    uint32_t out_dim,
    uint32_t blocks_per_row
) {
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * warps_per_block + warp_id;
    if (row >= out_dim) {
        return;
    }

    const emoe_q8_0_block_t *row_ptr = weights + (size_t)row * (size_t)blocks_per_row;
    float acc = 0.0f;

    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const emoe_q8_0_block_t blk = row_ptr[b];
        __half scale_h;
        memcpy(&scale_h, &blk.d, sizeof(scale_h));
        const float d = __half2float(scale_h);

        const uint32_t base = b * 32u;
        const float w = d * (float)blk.qs[lane];
        acc = fmaf(w, x[base + lane], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

__global__ void moe_dispatch_accum_kernel(
    const float *__restrict__ expert_out,
    float weight,
    float *__restrict__ final_out,
    uint32_t out_dim,
    int overwrite
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_dim) {
        if (overwrite) {
            final_out[idx] = weight * expert_out[idx];
        } else {
            final_out[idx] = fmaf(weight, expert_out[idx], final_out[idx]);
        }
    }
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
    strncpy(out->name, prop.name, sizeof(out->name) - 1u);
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
    return EMOE_OK;
}

void emoe_cuda_free_pinned(emoe_pinned_buf_t *buf) {
    if (!buf || !buf->ptr) {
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
    const uint32_t blocks_per_row = in_dim / EMOE_Q4_0_BLOCK_ELEMS;
    const uint32_t warps_per_block = 4u;
    const uint32_t threads = warps_per_block * 32u;
    const uint32_t grid = (out_dim + warps_per_block - 1u) / warps_per_block;

    moe_gemv_q4_0_kernel<<<grid, threads, 0, ctx->streams[stream_id]>>>(
        (const emoe_q4_0_block_t *)d_weights,
        d_input,
        d_output,
        out_dim,
        blocks_per_row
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
    if (!ctx || stream_id >= ctx->num_streams || !d_weights || !d_input || !d_output) {
        return EMOE_ERR_INVALID_ARG;
    }
    if (out_dim == 0u || in_dim == 0u || (in_dim % EMOE_Q8_0_BLOCK_ELEMS) != 0u) {
        return EMOE_ERR_INVALID_ARG;
    }
    const uint32_t blocks_per_row = in_dim / EMOE_Q8_0_BLOCK_ELEMS;
    const uint32_t warps_per_block = 4u;
    const uint32_t threads = warps_per_block * 32u;
    const uint32_t grid = (out_dim + warps_per_block - 1u) / warps_per_block;

    moe_gemv_q8_0_kernel<<<grid, threads, 0, ctx->streams[stream_id]>>>(
        (const emoe_q8_0_block_t *)d_weights,
        d_input,
        d_output,
        out_dim,
        blocks_per_row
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
    if (out_dim == 0u) {
        return EMOE_OK;
    }
    if (num_active == 0u) {
        return map_cuda_err(cudaMemsetAsync(d_final_out, 0, (size_t)out_dim * sizeof(float), ctx->streams[stream_id]));
    }
    const uint32_t threads = 256u;
    const uint32_t grid = (out_dim + threads - 1u) / threads;
    for (uint32_t i = 0; i < num_active; ++i) {
        if (!d_expert_outputs[i]) {
            return EMOE_ERR_INVALID_ARG;
        }
        moe_dispatch_accum_kernel<<<grid, threads, 0, ctx->streams[stream_id]>>>(
            d_expert_outputs[i],
            h_routing_weights[i],
            d_final_out,
            out_dim,
            i == 0u ? 1 : 0
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return map_cuda_err(err);
        }
    }
    return EMOE_OK;
}
