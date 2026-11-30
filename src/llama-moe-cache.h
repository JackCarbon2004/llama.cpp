#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
struct llm_graph_context;

// A single per-visit routing hint submitted by a live predictor (e.g. llama_shadow).
struct llama_moe_hint {
    uint64_t             epoch       = 0;  // sequence epoch; stale epochs are rejected/retired
    int32_t              pos         = -1; // decoded token position (0-based)
    int32_t              visit       = -1; // visit ordinal within token [0, n_visits)
    int32_t              target_slot = -1; // expected unrolled target layer slot (matches cache layer il)
    uint32_t             generation  = 0;  // monotonically increasing version for replacement at same (pos, visit)
    int64_t              submit_us   = 0;  // ggml_time_us() at submission (filled on submit if 0)
    std::vector<int32_t> ids;              // expert IDs in priority order (empty allowed as explicit empty hint)
    std::vector<float>   scores;           // optional probabilities parallel to ids (or empty)
};

// Metadata for the currently executing target ubatch, set on the target scheduler thread.
struct llama_moe_cache_ubatch_info {
    uint64_t epoch         = 0;
    int32_t  pos           = -1;
    int32_t  n_tokens      = 0;
    int32_t  n_seqs        = 0;
    int32_t  seq_id        = -1;
    bool     single_decode = false;
};

struct llama_moe_hint_queue_config {
    std::vector<uint32_t> schedule_target_slot; // [n_visits] visit ordinal -> target layer slot
    int32_t               n_expert      = 0;
    int32_t               n_expert_used = 0;
    size_t                capacity      = 1024; // bounded inbox capacity in hints
    size_t                lead          = 1;    // issue window [cur_ord + 1, cur_ord + lead]
    float                 gate          = 0.0f; // probability threshold when hint scores are present
    bool                  discard_hints = false; // drain & account hints but discard before upload
    uint64_t              initial_epoch = 1;
};

struct llama_moe_hint_queue_stats {
    size_t submitted           = 0;
    size_t accepted            = 0;
    size_t empty_hints         = 0;
    size_t rejected_epoch      = 0;
    size_t rejected_range      = 0;
    size_t rejected_overflow   = 0;
    size_t superseded          = 0;
    size_t ignored_stale_gen   = 0;
    size_t retired_late        = 0;
    size_t retired_passed      = 0;
    size_t retired_epoch       = 0;
    size_t canceled_reset      = 0;
    size_t issued_hints        = 0;
    size_t discarded_hints     = 0;
    size_t gaps                = 0;
    size_t dest_seen           = 0;
    size_t dest_had_hint       = 0;
    size_t dest_missed_deadline = 0;
    size_t lead_sum            = 0;
    size_t lead_count          = 0;
    int64_t submit_to_need_us_sum = 0;
    int64_t issue_to_need_us_sum  = 0;
    size_t  need_matched_count    = 0;
    std::vector<size_t> lead_sum_by_visit;
    std::vector<size_t> lead_count_by_visit;
    std::vector<size_t>  missed_deadline_by_visit;     // destinations reached with no issued hint, by visit
    std::vector<int64_t> submit_to_need_us_by_visit;   // sum over destinations that had a hint, by visit
    std::vector<size_t>  need_matched_by_visit;
};

// Thread-safe bounded nonblocking producer inbox + single-scheduler-thread sparse destination timeline.
// Exposed for direct unit testing of queue semantics without requiring a full target model.
// Size check for one MCT1 record (il, n_used, n_ids, ids[n_ids]) read as replay hints. A recorded trace holds
// n_tokens * n_used IDs per lookup, but a gated hint file (llamacpp/shadow_mct.py --gate/--calib) keeps only the experts
// that pass the gate, so n_ids need not be a multiple of n_used: any 0 <= n_ids <= max_batch * n_expert_used is valid.
LLAMA_API bool llama_moe_mct1_record_size_ok(int32_t n_used, int32_t n_ids, int32_t n_expert_used, int32_t max_batch);

class LLAMA_API llama_moe_hint_queue {
public:
    struct issued_hint {
        int32_t              target_slot = -1;
        int32_t              visit       = -1;
        int32_t              pos         = -1;
        size_t               lead        = 0; // dest_ord - cur_ord
        std::vector<int32_t> ids;
        bool                 first_issue = false; // this collection is the hint's first issue
    };

    llama_moe_hint_queue() = default;
    explicit llama_moe_hint_queue(const llama_moe_hint_queue_config & cfg);

    void configure(const llama_moe_hint_queue_config & cfg);

    // Producer API (thread-safe, bounded, nonblocking)
    bool   submit(llama_moe_hint hint);
    size_t submit_batch(std::vector<llama_moe_hint> hints);

    // Target scheduler thread API
    void drain(uint64_t epoch, int32_t cur_pos, int32_t cur_visit, int32_t cur_slot, int64_t now_us);
    void collect_to_issue(int32_t cur_pos, int32_t cur_visit, int64_t now_us, std::vector<issued_hint> & out);
    // LLAMA_MOE_CACHE_PREFETCH_BUDGET: the upload budget of the lookup that collected h ran out before all of h was
    // uploaded; collect it again at the next lookup (the experts already uploaded are then skipped). unstarted: none of
    // it was uploaded and this was its first issue, so it counts as not issued yet (issue stats and deadline)
    void carry(const issued_hint & h, bool unstarted);
    // as drain, without retiring or deadline accounting for cur: moves the inbox into the timeline (for a pump between
    // lookups, e.g. the sampling hook issuing the next token's first visits)
    void ingest(uint64_t epoch, int32_t cur_pos, int32_t cur_visit);
    void reset(uint64_t new_epoch);

    int32_t  visit_of_slot(int32_t target_slot) const;
    int32_t  n_visits() const { return (int32_t) cfg_.schedule_target_slot.size(); }
    size_t   lead() const { return cfg_.lead; }
    bool     discard_hints() const { return cfg_.discard_hints; }
    uint64_t active_epoch() const;
    size_t   pending_count() const { return timeline_.size(); }

    llama_moe_hint_queue_stats stats() const;

private:
    struct timeline_entry {
        llama_moe_hint hint;
        bool           issued           = false;
        uint32_t       issued_gen       = 0;
        bool           carry            = false; // collect again although issued (LLAMA_MOE_CACHE_PREFETCH_BUDGET)
        size_t         first_issue_lead = 0;
        int64_t        first_issue_us   = 0;
    };

    bool validate_hint(const llama_moe_hint & h) const;

    llama_moe_hint_queue_config cfg_;
    std::vector<int32_t>        slot_to_visit_;

    mutable std::mutex          mtx_;
    uint64_t                    active_epoch_ = 1;
    std::vector<llama_moe_hint> inbox_;
    // Producer-side counters guarded by mtx_
    size_t prod_submitted_         = 0;
    size_t prod_accepted_          = 0;
    size_t prod_empty_hints_       = 0;
    size_t prod_rejected_epoch_    = 0;
    size_t prod_rejected_range_    = 0;
    size_t prod_rejected_overflow_ = 0;
    size_t prod_canceled_inbox_    = 0;

    // Scheduler-thread-only state
    std::map<int64_t, timeline_entry> timeline_;
    bool    has_last_ord_ = false;
    int64_t last_ord_     = -1;
    llama_moe_hint_queue_stats sched_stats_;
};

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the device copy of the expert bias b of a cached layer, nullptr if there is none (0025, LLAMA_MOE_CACHE_HOST_BIAS)
    ggml_tensor * get_bias(const ggml_tensor * b) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // Live programmatic prefetch API (independent of LLAMA_MOE_CACHE_PREFETCH replay file)
    bool init_live_prefetch(const llama_moe_hint_queue_config & cfg);
    bool is_live_prefetch_enabled() const;
    bool is_replay_prefetch_enabled() const;
    bool is_layer_cached(int32_t il) const;

    // Thread-safe bounded nonblocking hint submission (called from predictor thread or caller)
    bool   submit_hint(llama_moe_hint hint);
    size_t submit_hints(std::vector<llama_moe_hint> hints);

    // Target scheduler thread controls
    void reset_live_hints(uint64_t new_epoch);
    // Between decodes (the sampling hook, after hints for the next token were submitted): issue the live hints whose
    // destinations are within the lead window of the previous token's last visit, i.e. the next token's first visits,
    // instead of waiting for its visit 0 lookup (where visit 0 is already too late). prev_pos = the previous position.
    // Returns the number of hints issued.
    size_t pump_live_prefetch(uint64_t epoch, int32_t prev_pos);
    void set_ubatch_info(const llama_moe_cache_ubatch_info & info);

    llama_moe_hint_queue_stats live_hint_stats() const;
    void log_stats() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
