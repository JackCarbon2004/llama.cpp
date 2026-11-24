#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_shadow_params {
    int32_t   n_gpu_layers      = 999; // 0 = CPU-only
    int32_t   main_gpu          = 0;
    int32_t   n_threads         = 4;
    uint32_t  n_ctx             = 0;   // 0 = model n_ctx_train
    uint32_t  n_ubatch          = 512;
    ggml_type type_k            = GGML_TYPE_F32; // GGML_TYPE_COUNT = auto (F16 for F16 weights, else F32)
    ggml_type type_v            = GGML_TYPE_F32; // GGML_TYPE_COUNT = auto
    bool      keep_full_outputs = false; // copy full [T, V, E] logits and softmax probs

    ggml_backend_sched_eval_callback cb_eval    = nullptr;
    void *                           cb_eval_ud = nullptr;
};

struct llama_shadow_output {
    int32_t n_tokens      = 0;
    int32_t n_visits      = 0;
    int32_t n_expert      = 0;
    int32_t n_expert_used = 0;

    // token-major: index = ((t * n_visits) + v) * stride + j
    std::vector<int32_t> ids;    // [T * V * k] descending top-k expert IDs
    std::vector<float>   scores; // [T * V * k] top-k probabilities from full E-way softmax
    std::vector<float>   logits; // [T * V * E] when keep_full_outputs
    std::vector<float>   probs;  // [T * V * E] when keep_full_outputs
};

class llama_shadow {
public:
    LLAMA_API static std::unique_ptr<llama_shadow> create(
            const std::string & gguf_path,
            const llama_shadow_params & params = {});

    LLAMA_API ~llama_shadow();

    // Evaluate tokens at explicit positions (single sequence 0).
    // Appends to per-visit KV cache. Returns false on out-of-range pos/token or compute failure.
    LLAMA_API bool eval(
            const llama_token * tokens,
            const llama_pos   * pos,
            int32_t             n_tokens,
            llama_shadow_output & out);

    // Clear per-visit KV cache (e.g. between sequences or on decode discontinuity).
    LLAMA_API void clear_kv();

    LLAMA_API int32_t  n_visits()      const;
    LLAMA_API int32_t  n_expert()      const;
    LLAMA_API int32_t  n_expert_used() const;
    LLAMA_API uint32_t n_embd()        const;
    LLAMA_API uint32_t n_ctx_train()   const;
    LLAMA_API uint32_t n_vocab()       const;

    LLAMA_API const std::vector<uint32_t> & schedule_target_slot() const;
    LLAMA_API const std::vector<uint32_t> & schedule_phys()        const;
    LLAMA_API const std::vector<uint32_t> & schedule_pass()        const;
    LLAMA_API const std::string           & target_tokenizer()     const;
    LLAMA_API const std::string           & checkpoint_sha256()    const;

    LLAMA_API size_t vram_weights_bytes() const;
    LLAMA_API size_t vram_kv_bytes()      const;
    LLAMA_API size_t vram_compute_bytes() const;
    LLAMA_API ggml_type weight_type()     const;
    LLAMA_API ggml_type kv_type_k()       const;
    LLAMA_API ggml_type kv_type_v()       const;
    LLAMA_API bool      uses_pinned_staging() const;

private:
    struct impl;
    explicit llama_shadow(std::unique_ptr<impl> pimpl);
    std::unique_ptr<impl> pimpl;
};
