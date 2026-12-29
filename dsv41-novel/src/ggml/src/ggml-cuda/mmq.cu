//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "mmq.cuh"

void ggml_cuda_op_mul_mat_q(ggml_backend_cuda_context & ctx, enum ggml_type type, const mmq_args & args) {
    auto stream = ctx.stream();
    switch (type) {
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_PQ2_0:
            mul_mat_q_case<GGML_TYPE_PQ2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_0:
            mul_mat_q_case<GGML_TYPE_Q6_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S_R4:
            mul_mat_q_case<GGML_TYPE_IQ3_S_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S_R4:
            mul_mat_q_case<GGML_TYPE_IQ2_S_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS_R4:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_S_R4:
            mul_mat_q_case<GGML_TYPE_IQ1_S_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_MXFP4_R8:
            mul_mat_q_case<GGML_TYPE_MXFP4_R8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4_KS:
            mul_mat_q_case<GGML_TYPE_NVFP4_KS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_KL:
            mul_mat_q_case<GGML_TYPE_IQ2_KL>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_KS:
            mul_mat_q_case<GGML_TYPE_IQ3_KS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_KS_R16:
            mul_mat_q_case<GGML_TYPE_IQ3_KS_R16>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_KSS:
            mul_mat_q_case<GGML_TYPE_IQ4_KSS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NT:
            mul_mat_q_case<GGML_TYPE_IQ4_NT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_NT:
            mul_mat_q_case<GGML_TYPE_IQ3_NT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_KS:
            mul_mat_q_case<GGML_TYPE_IQ4_KS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_KS_R4:
            mul_mat_q_case<GGML_TYPE_IQ4_KS_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_KS_R16:
            mul_mat_q_case<GGML_TYPE_IQ4_KS_R16>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_KS_R16:
            mul_mat_q_case<GGML_TYPE_IQ5_KS_R16>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_KT:
            mul_mat_q_case<GGML_TYPE_IQ4_KT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_KT:
            mul_mat_q_case<GGML_TYPE_IQ1_KT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_KT:
            mul_mat_q_case<GGML_TYPE_IQ2_KT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_KT:
            mul_mat_q_case<GGML_TYPE_IQ3_KT>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_KS:
            mul_mat_q_case<GGML_TYPE_IQ5_KS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_KS_R4:
            mul_mat_q_case<GGML_TYPE_IQ5_KS_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_KS:
            mul_mat_q_case<GGML_TYPE_IQ2_KS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_K:
            mul_mat_q_case<GGML_TYPE_IQ2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_K:
            mul_mat_q_case<GGML_TYPE_IQ3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_K:
            mul_mat_q_case<GGML_TYPE_IQ4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_K:
            mul_mat_q_case<GGML_TYPE_IQ5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ6_K:
            mul_mat_q_case<GGML_TYPE_IQ6_K>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_K_R4:
            mul_mat_q_case<GGML_TYPE_IQ2_K_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_K_R4:
            mul_mat_q_case<GGML_TYPE_IQ3_K_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K_R4:
            mul_mat_q_case<GGML_TYPE_Q3_K_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_K_R4:
            mul_mat_q_case<GGML_TYPE_IQ4_K_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ5_K_R4:
            mul_mat_q_case<GGML_TYPE_IQ5_K_R4>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_T:
            mul_mat_q_case<GGML_TYPE_TQ2_T>(ctx, args, stream);
            break;
        case GGML_TYPE_TQK6:
            mul_mat_q_case<GGML_TYPE_TQK6>(ctx, args, stream);
            break;
        case GGML_TYPE_TQK7:
            mul_mat_q_case<GGML_TYPE_TQK7>(ctx, args, stream);
            break;
        case GGML_TYPE_TQP5:
            mul_mat_q_case<GGML_TYPE_TQP5>(ctx, args, stream);
            break;
        case GGML_TYPE_TQP6:
            mul_mat_q_case<GGML_TYPE_TQP6>(ctx, args, stream);
            break;
        case GGML_TYPE_TQP7:
            mul_mat_q_case<GGML_TYPE_TQP7>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void ggml_cuda_op_mul_mat_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, [[maybe_unused]] cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t nb01 = ggml_row_size(src0->type, ne00);

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();
    const int compute_capability = ggml_cuda_info().devices[id].cc;

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const mmq_args args = {src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff, nb01, src1_padded_row_size, src1_ncols, ne11, nrows_dst};

    ggml_cuda_op_mul_mat_q(ctx, src0->type, args);

    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddf_i);
}


template <ggml_type type>
static bool mmq_tile_fits_smpbo(int cc, int smpbo) {
    const int mmq_x_max = get_mmq_x_max_host(cc);
    const int mmq_y     = get_mmq_y_host(cc);
    for (int mmq_x = 8; mmq_x <= mmq_x_max; mmq_x += 8) {
        const int granularity = mmq_get_granularity_host(mmq_x, cc);
        if (mmq_x % granularity == 0 && mmq_get_shmem<type>(mmq_x, mmq_y, cc) <= smpbo) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

        const int smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    switch (type) {
        case GGML_TYPE_Q2_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q2_K>(cc, smpbo); break;
        case GGML_TYPE_Q3_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q3_K>(cc, smpbo); break;
        case GGML_TYPE_Q6_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q6_K>(cc, smpbo); break;
        case GGML_TYPE_IQ2_XS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_XS>(cc, smpbo); break;
        case GGML_TYPE_IQ2_S: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_S>(cc, smpbo); break;
        case GGML_TYPE_IQ2_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_K>(cc, smpbo); break;
        case GGML_TYPE_IQ2_K_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_K_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ3_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_K>(cc, smpbo); break;
        case GGML_TYPE_IQ4_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_K>(cc, smpbo); break;
        case GGML_TYPE_IQ5_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ5_K>(cc, smpbo); break;
        case GGML_TYPE_IQ6_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ6_K>(cc, smpbo); break;
        case GGML_TYPE_IQ3_K_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_K_R4>(cc, smpbo); break;
        case GGML_TYPE_Q3_K_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q3_K_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ4_K_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_K_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ5_K_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ5_K_R4>(cc, smpbo); break;
        case GGML_TYPE_Q4_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q4_0>(cc, smpbo); break;
        case GGML_TYPE_Q4_1: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q4_1>(cc, smpbo); break;
        case GGML_TYPE_Q5_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q5_0>(cc, smpbo); break;
        case GGML_TYPE_Q5_1: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q5_1>(cc, smpbo); break;
        case GGML_TYPE_Q6_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q6_0>(cc, smpbo); break;
        case GGML_TYPE_Q8_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q8_0>(cc, smpbo); break;
        case GGML_TYPE_Q2_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q2_0>(cc, smpbo); break;
        case GGML_TYPE_PQ2_0: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_PQ2_0>(cc, smpbo); break;
        case GGML_TYPE_Q4_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q4_K>(cc, smpbo); break;
        case GGML_TYPE_Q5_K: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_Q5_K>(cc, smpbo); break;
        case GGML_TYPE_IQ2_XXS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_XXS>(cc, smpbo); break;
        case GGML_TYPE_IQ3_XXS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_XXS>(cc, smpbo); break;
        case GGML_TYPE_IQ3_S: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_S>(cc, smpbo); break;
        case GGML_TYPE_IQ3_S_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_S_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ2_S_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_S_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ3_XXS_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_XXS_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ1_S: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ1_S>(cc, smpbo); break;
        case GGML_TYPE_IQ1_S_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ1_S_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ4_XS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_XS>(cc, smpbo); break;
        case GGML_TYPE_IQ4_NL: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_NL>(cc, smpbo); break;
        case GGML_TYPE_MXFP4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_MXFP4>(cc, smpbo); break;
        case GGML_TYPE_MXFP4_R8: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_MXFP4_R8>(cc, smpbo); break;
        case GGML_TYPE_NVFP4_KS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_NVFP4_KS>(cc, smpbo); break;
        case GGML_TYPE_IQ2_KL: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_KL>(cc, smpbo); break;
        case GGML_TYPE_IQ3_KS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_KS>(cc, smpbo); break;
        case GGML_TYPE_IQ3_KS_R16: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_KS_R16>(cc, smpbo); break;
        case GGML_TYPE_IQ4_KSS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_KSS>(cc, smpbo); break;
        case GGML_TYPE_IQ4_NT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_NT>(cc, smpbo); break;
        case GGML_TYPE_IQ3_NT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_NT>(cc, smpbo); break;
        case GGML_TYPE_IQ4_KS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_KS>(cc, smpbo); break;
        case GGML_TYPE_IQ4_KS_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_KS_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ4_KS_R16: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_KS_R16>(cc, smpbo); break;
        case GGML_TYPE_IQ5_KS_R16: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ5_KS_R16>(cc, smpbo); break;
        case GGML_TYPE_IQ5_KS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ5_KS>(cc, smpbo); break;
        case GGML_TYPE_IQ5_KS_R4: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ5_KS_R4>(cc, smpbo); break;
        case GGML_TYPE_IQ2_KS: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_KS>(cc, smpbo); break;
        case GGML_TYPE_IQ1_KT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ1_KT>(cc, smpbo); break;
        case GGML_TYPE_IQ2_KT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ2_KT>(cc, smpbo); break;
        case GGML_TYPE_IQ3_KT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ3_KT>(cc, smpbo); break;
        case GGML_TYPE_IQ4_KT: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_IQ4_KT>(cc, smpbo); break;
        case GGML_TYPE_TQ2_T: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQ2_T>(cc, smpbo); break;
        case GGML_TYPE_TQK6: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQK6>(cc, smpbo); break;
        case GGML_TYPE_TQK7: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQK7>(cc, smpbo); break;
        case GGML_TYPE_TQP5: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQP5>(cc, smpbo); break;
        case GGML_TYPE_TQP6: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQP6>(cc, smpbo); break;
        case GGML_TYPE_TQP7: mmq_supported = mmq_tile_fits_smpbo<GGML_TYPE_TQP7>(cc, smpbo); break;
        default: mmq_supported = false; break;
    }

    if (!mmq_supported) {
        return false;
    }

    if (int8_mma_available(cc)) {
        return true;
    }
    if (type == GGML_TYPE_IQ1_S_R4) {
        return false;
    }

    if (cc < MIN_CC_DP4A) {
        return false;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (cc < CC_OFFSET_AMD) {
        // On Volta, large-batch quantized matmuls otherwise fall back through
        // fp16 cuBLAS temporaries. Keep using MMQ for pre-Turing NVIDIA.
        return cc < CC_TURING || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    return cc < CC_RDNA3 || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
