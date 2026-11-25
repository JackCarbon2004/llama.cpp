#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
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
    // Chunked route release: exclusive end visit of each chunk (increasing; n_visits is appended if missing). The graph
    // then completes each chunk's outputs before later visits run, and a single-token eval with a chunk callback hands
    // each chunk over as soon as it is computed. Empty: one chunk (the unchunked graph).
    std::vector<int32_t> chunk_ends;
    // Experimental: F32 copies of the small F16 weights made once instead of cast on every eval (593 fewer kernels per
    // token). The conversion is exact, but on CUDA the outputs are NOT bit-identical to the original graph (op fusion
    // differs), so it is off by default.
    bool      lean_graph        = false;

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

// Prelude token table (llamacpp/convert_table.py sidecar GGUF, LLAMA_SHADOW_TABLE): for each token id and prelude pass,
// the top-k experts the target picked most often for that token at that pass, with calibrated P(selected) scores; a
// global per-pass top-k for unseen ids. Ready the moment a token is sampled, before the shadow runs.
struct llama_shadow_table {
    int32_t n_passes = 0;
    int32_t k        = 0;
    bool    calibrated = false;
    std::string path;
    std::string source;

    std::vector<int32_t> token_ids;     // [K] increasing
    std::vector<uint8_t> ids;           // [K, n_passes, k] descending score
    std::vector<float>   scores;        // [K, n_passes, k]
    std::vector<uint8_t> global_ids;    // [n_passes, k]
    std::vector<float>   global_scores; // [n_passes, k]

    // Loads, validates and checks the stored probes; throws std::runtime_error on any mismatch.
    LLAMA_API static std::unique_ptr<llama_shadow_table> load(const std::string & path);

    // Row for (token, pass): pointers to k IDs and k scores; returns false when the global fallback is used.
    LLAMA_API bool lookup(llama_token token, int32_t pass, const uint8_t ** row_ids, const float ** row_scores) const;

    // Union of two hint lists (table and shadow), each expert at the larger of its two scores, best `cap` by score,
    // ties to the lower ID (as llamacpp/convert_table.py merge_union).
    LLAMA_API static void merge_union(const int32_t * ids_a, const float * sc_a, int32_t n_a,
                                      const int32_t * ids_b, const float * sc_b, int32_t n_b, int32_t cap,
                                      std::vector<int32_t> & ids_out, std::vector<float> & sc_out);
};

// Host-side phases of the last eval, in microseconds (ggml_time_us), and how often the graph was (re)built.
struct llama_shadow_eval_profile {
    int64_t prep_us    = 0; // batch, KV slot, graph reuse check or rebuild, inputs: before the first kernel can run
    int64_t compute_us = 0; // ggml_backend_sched_graph_compute (with chunked release: includes the chunk callbacks)
    int64_t read_us    = 0; // final readback of the packed outputs
    size_t  n_builds   = 0; // graph builds since creation (a reused graph is not rebuilt)
};

// Called during a single-token eval, once per chunk in visit order, as soon as visits [v_begin, v_end) are computed:
// out.ids / out.scores (and out.topk_logits) of token 0 are final for those visits. Runs on the evaluating thread.
using llama_shadow_chunk_callback = std::function<void(const llama_shadow_output & out, int32_t v_begin, int32_t v_end)>;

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

    // As eval; with chunk_ends set and n_tokens == 1, on_chunk is called as each chunk completes (bit-identical outputs).
    LLAMA_API bool eval(
            const llama_token * tokens,
            const llama_pos   * pos,
            int32_t             n_tokens,
            llama_shadow_output & out,
            const llama_shadow_chunk_callback & on_chunk);

    // Clear per-visit KV cache (e.g. between sequences or on decode discontinuity).
    LLAMA_API void clear_kv();

    LLAMA_API int32_t  n_visits()      const;
    LLAMA_API int32_t  n_expert()      const;
    LLAMA_API int32_t  n_expert_used() const;
    LLAMA_API uint32_t n_embd()        const;
    LLAMA_API uint32_t n_ctx_train()   const;
    LLAMA_API uint32_t n_vocab()       const;
    LLAMA_API uint32_t core_start()    const; // first physical layer of the loop core
    LLAMA_API uint32_t core_end()      const; // exclusive end of the loop core
    LLAMA_API const std::vector<int32_t> & route_chunk_ends() const; // empty when unchunked
    // Sets chunk ends as llama_shadow_params::chunk_ends does (empty or one chunk: unchunked); false if invalid.
    LLAMA_API bool set_route_chunk_ends(const std::vector<int32_t> & ends);
    // Chunk ends from a spec (LLAMA_SHADOW_CHUNKS): ""/"0"/"1"/"off" -> none; "pass" -> prelude, each loop pass, coda;
    // "N" (N > 1) -> N near-equal chunks; "a,b,c" -> explicit exclusive ends. Throws std::runtime_error if malformed.
    LLAMA_API std::vector<int32_t> chunk_ends_from_spec(const std::string & spec) const;
    LLAMA_API llama_shadow_eval_profile last_eval_profile() const;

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
