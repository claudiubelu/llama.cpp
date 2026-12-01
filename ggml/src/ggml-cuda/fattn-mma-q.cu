#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"

// EXPERIMENT (2026-10-22): one-token decode on a quantized K/V cache (q8_0/q4_0, q8_0/q8_0, q4_0/q4_0) with the MMA
// kernel, K/V tiles dequantized in the kernel (ggml_cuda_flash_attn_ext_mma_q_case). Replaces the vector kernel for
// head size 256 with GQA 4/8: the vector kernel streams the quantized cache at ~1/3 of the memory bandwidth.
// GGML_CUDA_FA_MMA_Q=0 disables it.

static bool ggml_cuda_fattn_mma_q_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_FA_MMA_Q");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

template <int D, int ncols1, int ncols2>
static bool ggml_cuda_flash_attn_ext_mma_q_types(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type_K, const ggml_type type_V) {
    if (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_mma_q_case<D, D, ncols1, ncols2, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0>(ctx, dst);
        return true;
    }
    if (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0) {
        ggml_cuda_flash_attn_ext_mma_q_case<D, D, ncols1, ncols2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
        return true;
    }
    if (type_K == GGML_TYPE_Q4_0 && type_V == GGML_TYPE_Q4_0) {
        ggml_cuda_flash_attn_ext_mma_q_case<D, D, ncols1, ncols2, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
        return true;
    }
    return false;
}

bool ggml_cuda_flash_attn_ext_mma_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!ggml_cuda_fattn_mma_q_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!turing_mma_available(cc)) {
        return false;
    }

    float max_bias;
    memcpy(&max_bias,      (const float *) KQV->op_params + 1, sizeof(float));
    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    if (Q->ne[1] != 1 || Q->ne[3] != 1 || !mask || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (K->ne[0] != 256 || V->ne[0] != 256) {
        return false;
    }
    // byte strides are passed in units of 4 bytes; whole 64-row tiles (the cache is padded to FATTN_KQ_STRIDE)
    if (K->nb[1] % 4 != 0 || K->nb[2] % 4 != 0 || V->nb[1] % 4 != 0 || V->nb[2] % 4 != 0 || K->ne[1] % FATTN_KQ_STRIDE != 0) {
        return false;
    }

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    if (gqa_ratio % 8 == 0) {
        return ggml_cuda_flash_attn_ext_mma_q_types<256, 1, 8>(ctx, dst, K->type, V->type);
    }
    if (gqa_ratio % 4 == 0) {
        return ggml_cuda_flash_attn_ext_mma_q_types<256, 2, 4>(ctx, dst, K->type, V->type);
    }
    return false;
}
