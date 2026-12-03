#include "gptoss-head.cuh"

// gpt-oss anchor-MLP head (src/llama-shadow-heads.h, sidecar version 3): five small kernels per head and token, queued
// back to back on the heads' own stream; the phases meet through the global scratch, ordered by the stream. Every sum
// runs in a fixed order (no atomics), so a launch is deterministic and its top-k matches the CPU reference.
//   1. one block: the input row in[d_in] from the anchor stores (current row, and the mean of the context rows)
//   2. hid = GELU_erf(U[l] in + Ub[l]) for all layers, one warp per (layer, hidden) row
//   3. partial[l][chunk][e] = sum over 64 hidden units of the chunk of hid[l][h] V[l][h][e], a block per (layer, chunk),
//      a thread per expert (V rows read coalesced)
//   4. logit[l][e] = s[l] (W[l][e] . x_a + b[l][e]) + Vb[l][e] + the chunk partials in order, one warp per (l, e)
//   5. one block: top-k per layer (a warp per layer, ties to the lower id), sigmoid, the P > gate count

static constexpr int GH_THREADS = 256;
static constexpr int GH_WARPS   = GH_THREADS / WARP_SIZE;
static constexpr int GH_MAX_K   = 32;
static constexpr int GH_CHUNK   = 64;
static constexpr size_t GH_SMEM_MAX = 48 * 1024;
static constexpr size_t GH_STATIC_SMEM = 2 * sizeof(float) * GH_WARPS * GH_MAX_K;

template <typename T> struct gh_row;

template <> struct gh_row<half> {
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
    static __device__ __forceinline__ float at(const void * w, int64_t i) {
        return __half2float(((const half *) w)[i]);
    }
};

template <> struct gh_row<float> {
    static __device__ __forceinline__ float dot(const void * w, int64_t row, int n, const float * x, int lane) {
        const float * r = (const float *) w + row * n;
        float acc = 0.0f;
        for (int j = lane; j < n; j += WARP_SIZE) {
            acc += r[j] * x[j];
        }
        return warp_reduce_sum(acc);
    }
    static __device__ __forceinline__ float at(const void * w, int64_t i) {
        return ((const float *) w)[i];
    }
};

static __device__ __forceinline__ int gh_d_cur(const ggml_cuda_gptoss_head_args & a) {
    return a.n_inputs * a.in_dim;
}

static __device__ __forceinline__ int gh_d_in(const ggml_cuda_gptoss_head_args & a) {
    return gh_d_cur(a) * (a.context > 0 ? 2 : 1);
}

static __global__ void __launch_bounds__(GH_THREADS) gptoss_head_gather(const ggml_cuda_gptoss_head_args a) {
    float * x = a.scratch;
    const int d_cur = gh_d_cur(a);
    const int n_ctx = min(a.context, a.pos);   // the context rows that exist (pos - 1 .. pos - context >= 0)
    for (int i = threadIdx.x; i < d_cur; i += GH_THREADS) {
        const int ia = i / a.in_dim, c = i - ia * a.in_dim;
        const float * st = a.stores[ia] + a.in_off + c;
        x[i] = st[(int64_t) a.pos * a.row_stride];
        if (a.context > 0) {
            float acc = 0.0f;
            for (int s = 1; s <= n_ctx; ++s) {
                acc += st[(int64_t) (a.pos - s) * a.row_stride];
            }
            x[d_cur + i] = n_ctx > 0 ? acc / (float) n_ctx : 0.0f;
        }
    }
}

template <typename T>
static __global__ void __launch_bounds__(GH_THREADS) gptoss_head_hidden(const ggml_cuda_gptoss_head_args a) {
    extern __shared__ float x[];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int d_in = gh_d_in(a);
    for (int i = tid; i < d_in; i += GH_THREADS) {
        x[i] = a.scratch[i];
    }
    __syncthreads();
    const int r = blockIdx.x * GH_WARPS + warp;   // l * hidden + h
    if (r < a.n_layers * a.hidden) {
        const float v = gh_row<T>::dot(a.U, r, d_in, x, lane) + a.Ub[r];
        if (lane == 0) {
            a.scratch[d_in + r] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
        }
    }
}

template <typename T>
static __global__ void gptoss_head_partial(const ggml_cuda_gptoss_head_args a) {
    __shared__ float hid[GH_CHUNK];
    const int l = blockIdx.x, c = blockIdx.y, e = threadIdx.x;
    const int d_in = gh_d_in(a);
    const int h0 = c * GH_CHUNK, nh = min(GH_CHUNK, a.hidden - h0);
    const float * hs = a.scratch + d_in + (int64_t) l * a.hidden + h0;
    for (int i = threadIdx.x; i < nh; i += blockDim.x) {
        hid[i] = hs[i];
    }
    __syncthreads();
    if (e < a.n_expert) {
        float acc = 0.0f;
        const int64_t base = ((int64_t) l * a.hidden + h0) * a.n_expert + e;
        for (int h = 0; h < nh; ++h) {
            acc += hid[h] * gh_row<T>::at(a.V, base + (int64_t) h * a.n_expert);
        }
        const int n_chunks = (a.hidden + GH_CHUNK - 1) / GH_CHUNK;
        a.scratch[d_in + (int64_t) a.n_layers * a.hidden + ((int64_t) l * n_chunks + c) * a.n_expert + e] = acc;
    }
}

template <typename T>
static __global__ void __launch_bounds__(GH_THREADS) gptoss_head_logits(const ggml_cuda_gptoss_head_args a) {
    extern __shared__ float xa[];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const float * src = a.fire_store + (int64_t) a.pos * a.row_stride + a.x_off;
    for (int i = tid; i < a.width; i += GH_THREADS) {
        xa[i] = src[i];
    }
    __syncthreads();
    const int r = blockIdx.x * GH_WARPS + warp;   // l * n_expert + e
    if (r < a.n_layers * a.n_expert) {
        const int l = r / a.n_expert, e = r - l * a.n_expert;
        const float prior = gh_row<T>::dot(a.W, r, a.width, xa, lane) + a.b[r];
        if (lane == 0) {
            const int d_in = gh_d_in(a);
            const int n_chunks = (a.hidden + GH_CHUNK - 1) / GH_CHUNK;
            const float * part = a.scratch + d_in + (int64_t) a.n_layers * a.hidden + (int64_t) l * n_chunks * a.n_expert + e;
            float mlp = a.Vb[r];
            for (int c = 0; c < n_chunks; ++c) {
                mlp += part[(int64_t) c * a.n_expert];
            }
            a.scratch[d_in + (int64_t) a.n_layers * a.hidden + (int64_t) a.n_layers * n_chunks * a.n_expert + r] =
                a.s[l] * prior + mlp;
        }
    }
}

static __global__ void __launch_bounds__(GH_THREADS) gptoss_head_select(const ggml_cuda_gptoss_head_args a) {
    extern __shared__ float lg[];
    __shared__ float s_val[GH_WARPS][GH_MAX_K];
    __shared__ int   s_id [GH_WARPS][GH_MAX_K];
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int n_out = a.n_layers * a.n_expert;
    const int n_chunks = (a.hidden + GH_CHUNK - 1) / GH_CHUNK;
    const float * logits = a.scratch + gh_d_in(a) + (int64_t) a.n_layers * a.hidden + (int64_t) a.n_layers * n_chunks * a.n_expert;
    for (int i = tid; i < n_out; i += GH_THREADS) {
        lg[i] = logits[i];
    }
    __syncthreads();
    const int stride = 1 + 3 * a.top_k;
    for (int v = warp; v < a.n_layers; v += GH_WARPS) {
        float * l = lg + v * a.n_expert;
        for (int t = 0; t < a.top_k; ++t) {
            float best = -INFINITY;
            int   bi   = a.n_expert;
            for (int j = lane; j < a.n_expert; j += WARP_SIZE) {
                // a picked expert is masked with NaN, which compares false with everything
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
            const float lv = s_val[warp][lane];
            const float p  = 1.0f / (1.0f + expf(-lv));
            keep = (double) p > a.gate;
            o[1 + lane]               = s_id[warp][lane];
            o[1 + a.top_k + lane]     = __float_as_int(lv);
            o[1 + 2 * a.top_k + lane] = __float_as_int(p);
        }
        const unsigned kept = __ballot_sync(0xffffffff, keep);
        if (lane == 0) {
            o[0] = __popc(kept);
        }
    }
}

bool ggml_cuda_gptoss_head_supported(const ggml_cuda_gptoss_head_args & a) {
    const int64_t d_cur = (int64_t) a.n_inputs * a.in_dim;
    const int64_t d_in  = d_cur * (a.context > 0 ? 2 : 1);
    return a.n_inputs >= 1 && a.n_inputs <= GGML_CUDA_GPTOSS_HEAD_MAX_INPUTS && a.in_dim >= 1 && d_in % 2 == 0 &&
           a.width >= 2 && a.width % 2 == 0 && a.hidden >= 1 && a.n_layers >= 1 && a.context >= 0 &&
           a.top_k >= 1 && a.top_k <= GH_MAX_K && a.n_expert >= a.top_k && a.n_expert <= GH_THREADS &&
           a.pos >= 0 && a.row_stride >= a.in_off + a.in_dim && a.row_stride >= a.x_off + a.width &&
           sizeof(float) * (size_t) d_in <= GH_SMEM_MAX && sizeof(float) * (size_t) a.width <= GH_SMEM_MAX &&
           sizeof(float) * (size_t) a.n_layers * a.n_expert + GH_STATIC_SMEM <= GH_SMEM_MAX;
}

bool ggml_cuda_gptoss_head_launch(cudaStream_t stream, const ggml_cuda_gptoss_head_args & a) {
    if (!ggml_cuda_gptoss_head_supported(a) || !a.scratch || !a.out || !a.fire_store) {
        return false;
    }
    for (int i = 0; i < a.n_inputs; ++i) {
        if (!a.stores[i]) {
            return false;
        }
    }
    const int d_in = (int) ((int64_t) a.n_inputs * a.in_dim * (a.context > 0 ? 2 : 1));
    const int n_chunks = (a.hidden + GH_CHUNK - 1) / GH_CHUNK;
    const int n_out = a.n_layers * a.n_expert;
    const dim3 g2((a.n_layers * a.hidden + GH_WARPS - 1) / GH_WARPS), g3(a.n_layers, n_chunks),
               g4((n_out + GH_WARPS - 1) / GH_WARPS);
    const int t3 = ((a.n_expert + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
    gptoss_head_gather<<<1, GH_THREADS, 0, stream>>>(a);
    if (a.w_f16) {
        gptoss_head_hidden <half><<<g2, GH_THREADS, sizeof(float) * d_in, stream>>>(a);
        gptoss_head_partial<half><<<g3, t3, 0, stream>>>(a);
        gptoss_head_logits <half><<<g4, GH_THREADS, sizeof(float) * a.width, stream>>>(a);
    } else {
        gptoss_head_hidden <float><<<g2, GH_THREADS, sizeof(float) * d_in, stream>>>(a);
        gptoss_head_partial<float><<<g3, t3, 0, stream>>>(a);
        gptoss_head_logits <float><<<g4, GH_THREADS, sizeof(float) * a.width, stream>>>(a);
    }
    gptoss_head_select<<<1, GH_THREADS, sizeof(float) * n_out, stream>>>(a);
    const cudaError_t err = cudaGetLastError();   // consumes a launch error so it does not stick to later calls
    return err == cudaSuccess;
}
