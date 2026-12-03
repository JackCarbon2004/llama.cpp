#pragma once

// gpt-oss anchor-MLP heads (src/llama-shadow-heads.h, sidecar version 3; research repo gptoss/mlp_engine_train.py, class
// MLPs), kept out of ggml-cuda.h so that changing them does not rebuild every CUDA source. Reached through
// ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_gptoss_head") as ggml_backend_cuda_gptoss_head_t; returns
// false (nothing queued) if the backend is not CUDA or the shape is unsupported. All pointers are device memory.
//
// One head serves the target layers of one anchor a. Store rows (one per target position, row_stride floats) hold
// [z | x]: z = (x - mu) @ P (anchor_dim floats, rNNN inputs) and x = h / rms(h) (width floats). For each served layer l:
//   in       = concat over the head's input anchors i of row(i, pos)[in_off .. in_off + in_dim)
//              (+ the same over the mean of rows pos-1 .. pos-context that exist, zeros if none, when context > 0)
//   hid[l]   = GELU_erf(U[l] in + Ub[l])                                   [hidden]
//   logit[l] = s[l] * (W[l] x_a + b[l]) + V[l]^T hid[l] + Vb[l]            [n_expert], x_a = row(fire anchor, pos) x part
//   top_k by logit (ties to the lower id), P = sigmoid(logit)
//   out[l * (1 + 3 top_k)] = #(P > gate), then top_k ids, top_k logits (float bits), top_k P (float bits)

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_CUDA_GPTOSS_HEAD_MAX_INPUTS 8

struct ggml_cuda_gptoss_head_args {
    int32_t        n_inputs;                                   // anchors feeding the MLP input, in input order
    const float *  stores[GGML_CUDA_GPTOSS_HEAD_MAX_INPUTS];   // row 0 of each input anchor's store
    const float *  fire_store;                                 // row 0 of the firing anchor's store (the prior's x_a)
    int32_t        row_stride;                                 // floats per store row
    int32_t        in_off;                                     // the input slice of a row
    int32_t        in_dim;
    int32_t        x_off;                                      // the x part of a row (width floats)
    int32_t        width;
    int32_t        pos;
    int32_t        context;
    int32_t        n_layers;
    int32_t        hidden;
    int32_t        n_expert;
    int32_t        top_k;
    int32_t        w_f16;                                      // 1: U / V / W are F16, 0: F32
    const void *   U;                                          // [n_layers][hidden][d_in]
    const float *  Ub;                                         // [n_layers][hidden]
    const void *   V;                                          // [n_layers][hidden][n_expert]
    const float *  Vb;                                         // [n_layers][n_expert]
    const float *  s;                                          // [n_layers]
    const void *   W;                                          // [n_layers][n_expert][width]
    const float *  b;                                          // [n_layers][n_expert]
    double         gate;
    float *        scratch;   // [d_in + n_layers * hidden + n_layers * n_chunks * n_expert + n_layers * n_expert]
    int32_t *      out;       // [n_layers * (1 + 3 top_k)]
};

// floats of scratch the head needs (n_chunks = ceil(hidden / 64))
static inline int64_t ggml_cuda_gptoss_head_scratch(int32_t d_in, int32_t n_layers, int32_t hidden, int32_t n_expert) {
    const int64_t n_chunks = (hidden + 63) / 64;
    return (int64_t) d_in + (int64_t) n_layers * hidden + (int64_t) n_layers * n_chunks * n_expert + (int64_t) n_layers * n_expert;
}

typedef bool (*ggml_backend_cuda_gptoss_head_t)(ggml_backend_t backend, const struct ggml_cuda_gptoss_head_args * args);

#ifdef  __cplusplus
}
#endif
