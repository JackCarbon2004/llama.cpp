#pragma once

#include "common.cuh"
#include "ggml-cuda.h"
#include "ggml-cuda-shadow-head.h"

// Live shadow early-anchor provisional head: three small kernels (ggml-cuda-shadow-head.h, ggml_cuda_shadow_head_args).
// Returns false without queuing anything if the shape is unsupported.
bool ggml_cuda_shadow_head_launch(cudaStream_t stream, const ggml_cuda_shadow_head_args & args);
