#include "shadow-head.cuh"

// Live shadow early-anchor provisional head (src/llama-shadow-heads.h): three small kernels per head and token, queued
// back to back on the heads' own stream (no cooperative launch, so nothing waits for grid co-residency next to the
// target's and the shadow's kernels; the phases meet through the global scratch, ordered by the stream):
//   1. h = GELU_erf(W1 x + b1), x the concatenated anchor rows (F32, read straight from the shadow's anchor store);
//      one warp per output row, F32 accumulation; h to scratch[0, hidden)
//   2. s = W2 h + b2 for all n_visits x n_expert outputs, one warp per row; to scratch[hidden, hidden + n_out)
//   3. one block: top-k per visit (one warp per visit, ties to the lower id), sigmoid, the per-visit binned
//      calibration (F64 edges, as llama_shadow_calib) and the P > gate count

static constexpr int SH_THREADS = 256;
static constexpr int SH_WARPS   = SH_THREADS / WARP_SIZE;
static constexpr int SH_MAX_K   = 32;
static constexpr size_t SH_SMEM_MAX = 48 * 1024;
// phase 3's static shared memory (s_val, s_id), counted against the 48 KiB budget with its dynamic part
static constexpr size_t SH_STATIC_SMEM = 2 * sizeof(float) * SH_WARPS * SH_MAX_K;

template <typename T> struct sh_row;

template <> struct sh_row<half> {
    // dot(row[0 .. n), x) over the warp, n even
    static __device__ __forceinline__ float dot(const void * w, int64_t row, int n, const float * x, int lane) {
        const half2 * r = (const half2 *) w + row * (n / 2);
        float acc = 0.0f;
        for (int j = lane; j < n / 2; j += WARP_SIZE) {
            const float2 f = __half22float2(r[j]);
            acc += f.x * x[2 * j] + f.y * x[2 * j + 1];
        }
        return warp_reduce_sum(acc);
    }
};

template <> struct sh_row<float> {
    static __device__ __forceinline__ float dot(const void * w, int64_t row, int n, const float * x, int lane) {
        const float * r = (const float *) w + row * n;
        float acc = 0.0f;
        for (int j = lane; j < n; j += WARP_SIZE) {
            acc += r[j] * x[j];
        }
        return warp_reduce_sum(acc);
    }
};

template <typename T>
static __global__ void __launch_bounds__(SH_THREADS) shadow_head_hidden(const ggml_cuda_shadow_head_args a) {
    extern __shared__ float x[];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int d_in = a.in_dim * a.n_inputs;
    for (int i = tid; i < d_in; i += SH_THREADS) {
        const int in = i / a.in_dim;
        x[i] = a.inputs[in][i - in * a.in_dim];
    }
    __syncthreads();
    const int r = blockIdx.x * SH_WARPS + warp;
    if (r < a.hidden) {
        const float v = sh_row<T>::dot(a.w1, r, d_in, x, lane) + a.b1[r];
        if (lane == 0) {
            a.scratch[r] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
        }
    }
}

template <typename T>
static __global__ void __launch_bounds__(SH_THREADS) shadow_head_logits(const ggml_cuda_shadow_head_args a) {
    extern __shared__ float h[];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    for (int i = tid; i < a.hidden; i += SH_THREADS) {
        h[i] = a.scratch[i];
    }
    __syncthreads();
    const int r = blockIdx.x * SH_WARPS + warp;
    if (r < a.n_visits * a.n_expert) {
        const float v = sh_row<T>::dot(a.w2, r, a.hidden, h, lane) + a.b2[r];
        if (lane == 0) {
            a.scratch[a.hidden + r] = v;
        }
    }
}

static __global__ void __launch_bounds__(SH_THREADS) shadow_head_select(const ggml_cuda_shadow_head_args a) {
    extern __shared__ float lg[];
    __shared__ float s_val[SH_WARPS][SH_MAX_K];
    __shared__ int   s_id [SH_WARPS][SH_MAX_K];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int n_out = a.n_visits * a.n_expert;
    for (int i = tid; i < n_out; i += SH_THREADS) {
        lg[i] = a.scratch[a.hidden + i];
    }
    __syncthreads();
    const int stride = 1 + 3 * a.top_k;
    for (int v = warp; v < a.n_visits; v += SH_WARPS) {
        float * l = lg + v * a.n_expert;
        for (int t = 0; t < a.top_k; ++t) {
            float best = -INFINITY;
            int   bi   = a.n_expert;
            for (int j = lane; j < a.n_expert; j += WARP_SIZE) {
                // a picked expert is masked with NaN, which compares false with everything (a -inf logit can still
                // be picked once, but never twice)
                if (l[j] > best || (l[j] == best && j < bi)) {
                    best = l[j];
                    bi   = j;
                }
            }
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffff, best, off);
                const int   oi = __shfl_xor_sync(0xffffffff, bi,   off);
                if (ob > best || (ob == best && oi < bi)) {
                    best = ob;
                    bi   = oi;
                }
            }
            if (lane == 0) {
                s_val[warp][t] = best;
                s_id [warp][t] = bi;
                if (bi < a.n_expert) {
                    l[bi] = NAN;
                }
            }
            __syncwarp();
        }
        int32_t * o = a.out + (int64_t) v * stride;
        bool keep = false;
        if (lane < a.top_k) {
            const float  s  = 1.0f / (1.0f + expf(-s_val[warp][lane]));
            const double sd = (double) s;
            const int     ne = a.n_edges[v];
            const double * e = a.edges + (int64_t) v * a.max_edges;
            int ub = 0;
            for (int i = 0; i < ne; ++i) {
                ub += e[i] <= sd ? 1 : 0;
            }
            const int   b = min(max(ub - 1, 0), ne - 2);
            const float p = a.rates[(int64_t) v * (a.max_edges - 1) + b];
            keep = (double) p > a.gate;
            o[1 + lane]               = s_id[warp][lane];
            o[1 + a.top_k + lane]     = __float_as_int(s);
            o[1 + 2 * a.top_k + lane] = __float_as_int(p);
        }
        const unsigned kept = __ballot_sync(0xffffffff, keep);
        if (lane == 0) {
            o[0] = __popc(kept);
        }
    }
}

static bool ggml_cuda_shadow_head_supported(int32_t in_dim, int32_t n_inputs, int32_t hidden, int32_t n_visits, int32_t n_expert,
                                            int32_t top_k) {
    const int d_in = in_dim * n_inputs;
    return n_inputs >= 1 && n_inputs <= GGML_CUDA_SHADOW_HEAD_MAX_INPUTS && in_dim >= 1 && d_in % 2 == 0 && hidden >= 2 &&
           hidden % 2 == 0 && n_visits >= 1 && top_k >= 1 && top_k <= SH_MAX_K && n_expert >= top_k &&
           sizeof(float) * (size_t) d_in <= SH_SMEM_MAX && sizeof(float) * (size_t) hidden <= SH_SMEM_MAX &&
           sizeof(float) * (size_t) n_visits * n_expert + SH_STATIC_SMEM <= SH_SMEM_MAX;
}

bool ggml_cuda_shadow_head_launch(cudaStream_t stream, const ggml_cuda_shadow_head_args & a) {
    if (!ggml_cuda_shadow_head_supported(a.in_dim, a.n_inputs, a.hidden, a.n_visits, a.n_expert, a.top_k) ||
        a.max_edges < 2 || !a.scratch) {
        return false;
    }
    const int d_in  = a.in_dim * a.n_inputs;
    const int n_out = a.n_visits * a.n_expert;
    const dim3 g1((a.hidden + SH_WARPS - 1) / SH_WARPS), g2((n_out + SH_WARPS - 1) / SH_WARPS);
    if (a.w_f16) {
        shadow_head_hidden<half><<<g1, SH_THREADS, sizeof(float) * d_in, stream>>>(a);
        shadow_head_logits<half><<<g2, SH_THREADS, sizeof(float) * a.hidden, stream>>>(a);
    } else {
        shadow_head_hidden<float><<<g1, SH_THREADS, sizeof(float) * d_in, stream>>>(a);
        shadow_head_logits<float><<<g2, SH_THREADS, sizeof(float) * a.hidden, stream>>>(a);
    }
    shadow_head_select<<<1, SH_THREADS, sizeof(float) * n_out, stream>>>(a);
    const cudaError_t err = cudaGetLastError();   // consumes a launch error so it does not stick to later calls
    return err == cudaSuccess;
}
