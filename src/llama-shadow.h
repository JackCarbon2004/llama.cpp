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
    bool      topk_logits       = false; // also return the router logits of the top-k experts (for logit calibration)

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
    std::vector<float>   topk_logits; // [T * V * k] router logits of the top-k experts, when params.topk_logits
    std::vector<float>   logits; // [T * V * E] when keep_full_outputs
    std::vector<float>   probs;  // [T * V * E] when keep_full_outputs
};

// Per-visit monotone binned calibration map (llamacpp/convert_calib.py sidecar GGUF): shadow score of a predicted
// expert -> P(the target selects that expert at that visit), as inkling/calibrate_scores.py fits it and
// llamacpp/shadow_mct.py --calib applies it:  b = clip(upper_bound(edges[v], s) - 1, 0, n_edges[v] - 2); P = rates[v][b].
struct llama_shadow_calib {
    enum class score_kind { softmax, logit };

    score_kind  kind      = score_kind::softmax; // which shadow score the map was fitted on
    bool        round_f16 = false;               // round the runtime score to F16 before lookup (fit used F16 scores)
    std::string path;
    std::string source;                          // source .npz name and sha256

    std::vector<std::vector<double>> edges;      // [visit][n_edges], strictly increasing
    std::vector<std::vector<float>>  rates;      // [visit][n_edges - 1], nondecreasing in [0, 1]

    std::vector<int32_t> probe_visit;            // NumPy reference lookups stored in the sidecar
    std::vector<float>   probe_score;
    std::vector<float>   probe_expected;

    // Loads and validates the sidecar; throws std::runtime_error on a malformed map or any probe mismatch.
    LLAMA_API static std::unique_ptr<llama_shadow_calib> load(const std::string & path);

    LLAMA_API float  apply(int32_t visit, float score) const;
    // Calibrated scores of the top-k hint at (token t, visit v) of a shadow eval, in the IDs' order. Returns false if
    // the output lacks the score the map needs (a logit map needs an eval with llama_shadow_params::topk_logits).
    LLAMA_API bool   hint_scores(const llama_shadow_output & out, int32_t t, int32_t v, std::vector<float> & dst) const;
    LLAMA_API size_t count_probe_mismatches() const;

    int32_t      n_visits()   const { return (int32_t) edges.size(); }
    const char * score_name() const { return kind == score_kind::logit ? "logit" : "softmax"; }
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
