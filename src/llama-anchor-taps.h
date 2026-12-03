#pragma once

// Target-side anchor taps for a re-anchored (line A) live shadow; plans/LLAMACPP_ANCHOR_TAPS.md in the research repo.
//
// The target's graph projects its layer output at each tap visit (P after the prelude, A_n / B_n at the centre and end
// of loop pass n), z = ((x - mean) / std) @ basis with the shadow's projection tensors, and writes z into the shadow's
// anchor store row of each token's position (a device-side ggml_set_rows, on the target's stream). The target's eval
// callback asks for exactly those write nodes: right after a write is queued it records an event on the target's
// backend and publishes (epoch, positions). The shadow's worker, before the pass that reads anchor j, waits on the host
// until the write is published and then queues a device-side wait on the event (llama_shadow_anchor_source), so no
// host synchronization of either stream happens per layer. The target's router stays authoritative: anchors only
// change the shadow's hints for later visits.

#include "llama.h"
#include "llama-shadow.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

class llama_shadow_heads;

struct llama_anchor_taps : public llama_shadow_anchor_source {
    // tap configuration, fixed after init and add_extra (both before the first target graph is built)
    llama_shadow *       shadow = nullptr;
    std::vector<int32_t> visits;       // per anchor j: the target visit (build_layer call ordinal) whose l_out it is
    uint32_t             rows   = 0;   // positions the store holds
    int64_t              timeout_us = 2000000; // a waiter gives up (and the eval fails) after this long
    int32_t              n_shadow = 0; // anchors 0 .. n_shadow - 1 are the shadow's (its projection and store)
    uint32_t             n_target_visits = 0;

    bool init(llama_shadow * shadow, uint32_t n_target_visits);
    // heads without a shadow (sidecar version 3, gpt-oss): no shadow anchors; every anchor is a sidecar's (add_extra),
    // stores of `rows` positions on `device`
    bool init_headless(ggml_backend_dev_t device, uint32_t rows, uint32_t n_target_visits);

    // 0021: an anchor the shadow does not read (A3 / B3 for UA-288), declared by a heads sidecar (version 2) that owns
    // its projection and store (llama_shadow_heads::init_taps): anchor index j must be n_anchors() (no gaps), its tap
    // visit inside the target. Only heads wait for it; the shadow's anchors, waits and counters are unchanged.
    bool add_extra(int32_t j, int32_t visit, const llama_shadow_heads * set, int32_t tap);
    int32_t n_anchors() const { return (int32_t) visits.size(); }
    // the store anchor j is written to: the shadow's for j < n_shadow, else the sidecar's
    ggml_tensor * store(int32_t j) const;

    // --- target graph (graph build time) ------------------------------------------------------------------------
    // the write node of anchor j for layer output cur [n_embd, n_tokens] at the positions in pos (I32 [n_tokens])
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, int32_t j) const;
    bool          covers(llama_pos pos_end) const { return pos_end <= (llama_pos) rows; }

    // --- target thread (per ubatch) -----------------------------------------------------------------------------
    // the graph's write nodes (llm_graph_result::t_anchor_taps) and the ubatch's identity, before its compute
    void begin_ubatch(uint64_t epoch, llama_pos pos_end, const std::vector<ggml_tensor *> & nodes,
                      ggml_backend_sched_t sched, ggml_backend_sched_eval_callback user_cb, void * user_ud);
    static bool eval_cb(ggml_tensor * t, bool ask, void * ud);

    // --- shadow worker ------------------------------------------------------------------------------------------
    void set_job_epoch(uint64_t epoch) { job_epoch.store(epoch, std::memory_order_release); }
    bool wait_anchor(int32_t j, llama_pos pos_end, ggml_backend_t backend) override;
    // early-anchor heads (LLAMA_SHADOW_HEADS, their own thread): as wait_anchor, for an explicit epoch, counted in
    // head_st instead of st, so the shadow's own anchor counters and wait times are unchanged
    // publish_us (optional): the host time of the publish the wait returned on, read under the lock
    bool wait_head(int32_t j, uint64_t epoch, llama_pos pos_end, ggml_backend_t backend, int64_t * publish_us = nullptr);

    // epoch changes, disable and shutdown: wake every waiter (a waiter of a stale epoch returns false)
    void set_active_epoch(uint64_t epoch);
    void stop();

    // --- counters -----------------------------------------------------------------------------------------------
    struct stats {
        uint64_t published   = 0; // anchor writes recorded (per anchor and ubatch)
        uint64_t waits       = 0;
        uint64_t waits_ready = 0; // the write was already queued when the shadow asked (no host block)
        uint64_t waits_stale = 0; // a later ubatch's write was queued already (the device wait over-waits)
        uint64_t waits_fail  = 0; // epoch changed, stopped or timed out
        int64_t  block_us    = 0; // host time the shadow worker spent blocked in wait_anchor
        int64_t  slack_us    = 0; // for ready waits: how long before the shadow asked the write was queued
        uint64_t foreign     = 0; // tap nodes on a backend of another device (taps then disabled)
    };
    std::vector<stats> st;                  // per anchor, guarded by mtx
    std::vector<stats> head_st;             // per anchor: the early-anchor heads' waits, guarded by mtx
    std::vector<int64_t> last_publish_us;   // per anchor: host time of its latest publish (guarded by mtx)
    std::vector<int64_t> last_wait_us;      // per anchor: host time its latest successful wait returned (guarded by mtx)

    stats   total() const;   // over the shadow's anchors only, except foreign: every anchor's
    int64_t publish_us(int32_t j) const;
    int64_t wait_us(int32_t j) const;

    ~llama_anchor_taps() override;

private:
    struct published {
        uint64_t  epoch   = 0;
        llama_pos pos_end = 0;
    };

    mutable std::mutex      mtx;
    std::condition_variable cv;
    std::vector<published>  pub;
    struct extra_ref {
        const llama_shadow_heads * set = nullptr;
        int32_t                    tap = -1;
    };
    std::vector<extra_ref>  extra;   // anchors n_shadow .. n_anchors() - 1
    std::vector<ggml_backend_event_t> events;
    ggml_backend_dev_t      dev = nullptr;

    std::atomic<uint64_t> job_epoch{0};
    std::atomic<uint64_t> active_epoch{0};
    bool                  stopped = false;

    // current target ubatch (target thread only)
    uint64_t                          ub_epoch   = 0;
    llama_pos                         ub_pos_end = 0;
    std::vector<ggml_tensor *>        ub_nodes;
    ggml_backend_sched_t              ub_sched   = nullptr;
    ggml_backend_sched_eval_callback  ub_user_cb = nullptr;
    void *                            ub_user_ud = nullptr;

    void publish(int32_t j, ggml_backend_t backend);
    bool wait_for(int32_t j, uint64_t epoch, llama_pos pos_end, ggml_backend_t backend, bool head, int64_t * publish_us = nullptr);
};
