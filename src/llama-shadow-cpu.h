#pragma once

// LLAMA_SHADOW_CPU=1 (0035): a fused host-side runner for the gpt-oss route shadow (models/gptoss-shadow.cpp).
//
// The stock live shadow is a ggml graph on its own CUDA stream: about 2,900 nodes per token, with its weights (92% of
// them its own experts), KV cache and compute buffers in VRAM. That VRAM is expert cache the target cannot use. This
// runner evaluates the same model in host memory with hand-written loops: no graph, no scheduler, no kernels, nothing
// on the device. A token-only shadow never touches the GPU. A KV-borrow shadow (0028) keeps a host mirror of the
// target's cached K/V, filled with one batched readback per eval (ggml_backend_tensor_get_n): the new token's rows of
// all layers in one hand-off.
//
// The math is the graph's (same weights, same order of operations per layer); the arithmetic differs (F32 sums over
// F16 weights on the CPU against the CUDA kernels'), so the router logits agree to rounding, not bit for bit. The
// target's router stays authoritative: these are forecasts for prefetching, nothing else reads them.

#include "llama.h"
#include "llama-shadow.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model_gptoss_shadow;
struct llama_kvb_link;

class llama_shadow_cpu {
public:
    struct eval_opts {
        bool keep_full_outputs = false;
        bool topk_logits       = false;
        // chunked release (single-token evals): the callback runs after each chunk's last router, before that layer's
        // experts, so a layer's forecast leaves as soon as it exists
        const std::vector<int32_t> *        chunk_ends = nullptr;
        const llama_shadow_chunk_callback * on_chunk   = nullptr;
    };

    struct counters {
        uint64_t evals        = 0;   // single-token evals
        uint64_t eval_us      = 0;
        uint64_t mirror_us    = 0;   // of eval_us: the K/V readback (all evals)
        uint64_t mirror_calls = 0;
        uint64_t mirror_rows  = 0;   // positions read back
        uint64_t mirror_bytes = 0;
        uint64_t premirror_us    = 0;   // of the mirror totals: readbacks made by mirror(), on the caller's thread
        uint64_t premirror_calls = 0;
        uint64_t premirror_rows  = 0;
        uint64_t first_us     = 0;   // single-token evals: eval start to the first router's forecast
        uint64_t prefill_us   = 0;
        uint64_t prefill_tok  = 0;
        // single-token evals, by phase: LN1 + q/k/v, own attention + output projection, the borrow, LN2 + router, experts
        uint64_t phase_us[5]  = { 0, 0, 0, 0, 0 };
    };

    // throws std::runtime_error on a model the runner does not cover. kv_type: the runner's own K/V, F16 or F32
    // (GGML_TYPE_COUNT: F16 unless the experts and the embedding are F32, as the stock shadow chooses)
    static std::unique_ptr<llama_shadow_cpu> create(const llama_model_gptoss_shadow & model, uint32_t n_ctx, int32_t n_threads,
            ggml_type kv_type = GGML_TYPE_COUNT);
    ~llama_shadow_cpu();

    // As llama_shadow::eval. Positions must continue the cached ones (the next position after the last evaluated).
    bool eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out, const eval_opts & opts);
    void clear_kv();

    // KV-borrow (0039): reads back the rows of every cell of `caches` (a snapshot of the target's cells) at a position
    // below p_end that the mirror does not hold yet. For the thread that decodes with the target, between its decodes;
    // it does not wait for a running eval. An eval whose rows are all mirrored never reads the device.
    bool mirror(const std::vector<struct llama_kvb_cache_state> & caches, llama_pos p_end);

    // KV-borrow: the link whose snapshot (link->caches) each eval reads; null unlinks. False (err set) when the target's
    // cache is not one the mirror covers (K/V other than F16 / F32, transposed V, rotated caches).
    bool set_kv_borrow(const llama_kvb_link * link, std::string & err);

    size_t      host_bytes() const;   // the runner's own allocations (weights it copied, KV, mirror)
    counters    stats() const;
    std::string describe() const;

private:
    struct impl;
    std::unique_ptr<impl> p;
    explicit llama_shadow_cpu(std::unique_ptr<impl> ip);
};
