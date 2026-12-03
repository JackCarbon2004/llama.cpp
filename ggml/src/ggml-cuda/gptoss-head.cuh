#pragma once

#include "common.cuh"
#include "ggml-cuda-gptoss-head.h"

// gpt-oss anchor-MLP head (ggml-cuda-gptoss-head.h, ggml_cuda_gptoss_head_args): five small kernels.
// Returns false without queuing anything if the shape is unsupported.
bool ggml_cuda_gptoss_head_supported(const ggml_cuda_gptoss_head_args & args);
bool ggml_cuda_gptoss_head_launch(cudaStream_t stream, const ggml_cuda_gptoss_head_args & args);
