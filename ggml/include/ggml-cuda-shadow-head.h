#pragma once

// The live shadow's early-anchor provisional head kernel (src/llama-shadow-heads.h), kept out of ggml-cuda.h so that
// changing it does not rebuild every CUDA source. Reached through ggml_backend_reg_get_proc_address(reg,
// "ggml_backend_cuda_shadow_head") as ggml_backend_cuda_shadow_head_t.

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

// Live shadow early-anchor provisional head (llama-shadow-heads.h): three small kernels per head (no cooperative
// launch) on the backend's stream.
// Reached through ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_shadow_head") as ggml_backend_cuda_shadow_head_t;
// returns false (nothing queued) if the backend is not CUDA or the shape is unsupported. All pointers are device memory.
//   x = concat(inputs[a][0 .. in_dim)) ; h = GELU_erf(W1 x + b1) ; s = sigmoid(W2 h + b2)   [n_visits, n_expert]
//   per visit: top_k by s (ties to the lower id), P = rates[v][clip(upper_bound(edges[v], s) - 1, 0, n_edges[v] - 2)]
//   out[v * (1 + 3 top_k)] = #(P > gate), then top_k ids, top_k scores (float bits), top_k P (float bits)
#define GGML_CUDA_SHADOW_HEAD_MAX_INPUTS 8
struct ggml_cuda_shadow_head_args {
    int32_t        n_inputs;
    const float *  inputs[GGML_CUDA_SHADOW_HEAD_MAX_INPUTS];
    int32_t        in_dim;     // floats per input row
    int32_t        hidden;
    int32_t        n_visits;
    int32_t        n_expert;
    int32_t        top_k;
    int32_t        max_edges;  // row stride of edges; rates rows are max_edges - 1
    int32_t        w_f16;      // 1: w1 / w2 are F16, 0: F32
    const void *   w1;         // [hidden][in_dim * n_inputs]
    const float *  b1;         // [hidden]
    const void *   w2;         // [n_visits * n_expert][hidden]
    const float *  b2;         // [n_visits * n_expert]
    const double * edges;      // [n_visits][max_edges]
    const float *  rates;      // [n_visits][max_edges - 1]
    const int32_t * n_edges;   // [n_visits]
    double         gate;
    float *        scratch;    // [hidden + n_visits * n_expert]
    int32_t *      out;        // [n_visits * (1 + 3 top_k)]
};
typedef bool (*ggml_backend_cuda_shadow_head_t)(ggml_backend_t backend, const struct ggml_cuda_shadow_head_args * args);

#ifdef  __cplusplus
}
#endif
