#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-shadow.h"
#include "llama-kvb.h"
#include "llama-anchor-taps.h"
#include "llama-shadow-heads.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"
#include "models/models.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

//
// llama_context::shadow_controller
//

struct llama_context::shadow_controller {
    struct job {
        uint64_t                 epoch        = 0;
        std::vector<llama_token> tokens;
        std::vector<llama_pos>   pos;          // target positions (hints, anchor waits, dumps)
        bool                     submit_hints = false;
        uint32_t                 generation   = 1;
        llama_pos                off          = 0;      // LLAMA_SHADOW_SLIDE: the shadow evaluates pos - off
        bool                     slide        = false;  // clear the shadow's KV and move to off before this job
        // KV-borrow (0028): the target cache's cells when the job was made (main thread); the eval reads only these
        std::vector<llama_kvb_cache_state> kvb;
        // CPU runner (0039): every K/V row the job reads is already in the host mirror (copied on the main thread),
        // so its eval never reads the target's cache; hint_last: a job of several tokens the target has passed, merged
        // while the worker was busy; only its last token's forecasts are submitted
        bool                     kvb_mirrored = false;
        bool                     hint_last    = false;
    };

    // KV-borrow (0028, llama-kvb.h): a borrow shadow reads the target's own KV cache (views of its storage, same
    // device). Jobs made at the sampling hook read cells < pos, all written by earlier decodes (the hook follows the
    // logits readback; the target's scheduler is synchronized first). Jobs made for a decoded ubatch (prefill, a
    // restart) read cells of that ubatch, so they are held until the target has computed it (after_ubatch), and the
    // target's next ubatch waits until they are done (a later ubatch may reuse sliding-window cells they read).
    // Physical safety: before the target computes a ubatch at positions >= p0, every borrow job
    // for a position < p0 has finished reading (kvb_wait_older), so a cell a job admits is never rewritten under it (the
    // SWA ring may reuse any cell masked for the target's next position). The job for p0 itself overlaps the target's
    // decode of p0, which writes only cells that job masks. Before the caller mutates the target's memory (clear,
    // seq_rm, state load), it calls llama_shadow_quiesce.
    bool                     kvb_on      = false;
    llama_kvb_link           kvb_link;
    const llama_context *    kvb_ctx     = nullptr;   // its scheduler is read at each fence (sched_reserve may replace it)
    bool                     kvb_in_ubatch = false;
    std::vector<job>         kvb_deferred;
    size_t                   kvb_deferred_jobs = 0;
    size_t                   kvb_snapshots     = 0;
    int64_t                  kvb_wait_us       = 0;   // main thread blocked on deferred (prefill) jobs
    llama_pos                kvb_running_pos   = -1;  // first position of the job the worker is running (under mtx)
    size_t                   kvb_order_waits   = 0;   // target ubatches that waited for an older borrow job
    int64_t                  kvb_order_wait_us = 0;
    // LLAMA_SHADOW_PREFILL_ASYNC (0039, on by default; CPU runner with KV-borrow only): the jobs of a decoded ubatch
    // (a prompt) no longer hold the target until the shadow has evaluated them. Their K/V rows are copied into the
    // runner's host mirror on the main thread (after_ubatch), the shadow evaluates them in the background, and the
    // target decodes on by demand loading. Tokens sampled while the worker is busy are mirrored the same way and
    // merged into one job without hints (but for its last token), so the shadow catches up in one batched eval. A
    // mirrored job never reads the device, so no target ubatch waits for it (kvb_wait_older).
    bool                     prefill_async     = true;
    bool                     kvb_async         = false;  // prefill_async, a borrow shadow on the CPU runner, not sync
    size_t                   async_premirrors  = 0;      // jobs mirrored on the main thread
    size_t                   async_merged      = 0;      // sampled tokens merged into a pending job
    size_t                   catchup_tokens    = 0;      // under mtx: tokens of merged jobs, and their eval time
    int64_t                  catchup_us        = 0;

    llama_moe_cache *             cache = nullptr;
    std::unique_ptr<llama_shadow> shadow;
    std::string                   gguf_path;

    // Optional per-visit calibration map (LLAMA_SHADOW_CALIB): hint scores become P(expert selected) before the gate
    std::unique_ptr<llama_shadow_calib> calib;

    // Prelude token table (LLAMA_SHADOW_TABLE): its hints for visits [0, table->n_passes) are submitted from the
    // sampling hook, before the shadow runs. Mode replace: the shadow does not hint those visits; union: the shadow's
    // hint for them replaces the table's with the union of both (best n_expert_used by score), as a newer generation;
    // provisional: the shadow's own hint replaces the table's as a newer generation (the table only covers the visits
    // the shadow hints too late, e.g. 0-1 and 6-8 of a re-anchored shadow at lead 4).
    std::unique_ptr<llama_shadow_table> table;
    bool   table_union     = false;
    bool   table_provisional = false;
    bool   table_pump        = false;   // LLAMA_SHADOW_TABLE_PUMP: issue the first visits' table hints at the sampling hook
    size_t table_pumped      = 0;
    // LLAMA_SHADOW_PREPUMP=1 (0036): just before a single-token decode is computed, issue the prefetches of the hints the
    // shadow has released for that token so far, instead of from its visit-0 lookup (where visit 0 can never be on time
    // and the first visits' copies start a layer late). It pays with a shadow whose first forecasts arrive within the
    // decode's own setup: the CPU runner (0035) with per-layer release. LLAMA_SHADOW_PREPUMP_WAIT_US (0): wait up to
    // this long for LLAMA_SHADOW_PREPUMP_VISITS (1) released visits before issuing (the wait is the target's time).
    bool    prepump          = false;
    int32_t prepump_wait_us  = 0;
    int32_t prepump_visits   = 1;
    size_t  prepump_calls    = 0;
    size_t  prepump_issued   = 0;
    size_t  prepump_ready    = 0;       // released visits found at the call, summed
    int64_t prepump_us       = 0;       // main-thread time in the hook, the wait included
    std::atomic<int64_t> released_at{ -1 };   // (pos << 16) | visits of the newest chunk the worker released
    float  table_gate      = 0.0f;   // optional extra threshold on table scores before submission
    size_t table_hints     = 0;
    size_t table_seen      = 0;      // sampled tokens found in the table (others use the global fallback)
    size_t table_tokens    = 0;

    // Chunked hint release (LLAMA_SHADOW_CHUNKS): a single-token eval submits each chunk's hints as soon as that chunk
    // of the visit schedule is computed, instead of all visits after the whole step. Telemetry per chunk: time from
    // eval start to release (worker thread).
    std::vector<int32_t> chunk_ends;
    std::vector<int64_t> chunk_release_us_sum;
    std::vector<size_t>  chunk_release_n;

    // Line A (LLAMA_SHADOW_ANCHORS=1): the target's anchor taps feed the shadow's later passes (llama-anchor-taps.h).
    // Per anchored stage (first visit of its pass): time from the anchor being published by the target, and from the
    // shadow's wait returning, to that stage's chunk being released (worker thread, under mtx).
    // 0021: declared before taps, so the taps (whose extra anchors point into these sidecars) are destroyed first
    std::vector<std::unique_ptr<llama_shadow_heads>> head_sets;
    std::unique_ptr<llama_anchor_taps> taps;
    std::vector<int32_t> stage_first_visit;     // anchored stages, by first visit
    std::vector<int64_t> stage_from_publish_us; // sums
    std::vector<int64_t> stage_from_wait_us;
    std::vector<size_t>  stage_n;
    bool                 taps_cb_set = false;   // main thread: the target scheduler's eval callback is the taps'
    bool                 lean        = false;   // LLAMA_SHADOW_LEAN

    // LLAMA_SHADOW_HEADS (engine Idea 3, llama-shadow-heads.h): early-anchor provisional heads from comma-separated
    // sidecars. Their own thread waits for each head's firing anchor (the target's tap, as the shadow's staged waits
    // do), runs the head's fused kernel on its own stream on the shadow's device and submits the experts with
    // P > the head's gate as generation 1. The shadow's own hints for those visits then go out as generation 2 and
    // supersede them; LLAMA_SHADOW_HEADS_SHADOW=0 instead drops the shadow's hints at head visits (heads only there).
    struct head_ref {
        llama_shadow_heads * set = nullptr;
        int32_t h           = 0;
        int32_t fire_anchor = 0;
        int32_t fire_visit  = 0;     // target visit of the firing anchor's tap
        // telemetry (head_mtx)
        size_t  evals = 0, wait_fails = 0, hints = 0, visits_hinted = 0, accepted = 0;
        int64_t wait_us = 0;         // head thread blocked waiting for the firing anchor
        int64_t run_us  = 0;         // kernel + readback + submit, after the wait
        int64_t from_publish_us = 0; // firing anchor published by the target -> hints submitted
    };
    struct head_job {
        uint64_t  epoch = 0;
        llama_pos pos   = 0;
    };
    std::vector<head_ref>   heads;              // in firing order
    std::vector<uint8_t>    head_visit;         // [n_visits]: some head hints this visit
    bool                    heads_shadow = true;
    // LLAMA_SHADOW_SKIP_EVAL=1 (needs heads): the shadow never evaluates; the taps and the heads run as usual, so the
    // heads are the only predictor (the anchor-MLP chain without a transformer). LLAMA_SHADOW_HINT_VISITS=4-5,...:
    // the shadow's own hints go out only at these visits (the heads' hints are not affected).
    bool                    skip_eval    = false;
    // heads only, no shadow loaded (LLAMA_SHADOW_HEADS with version-3 sidecars and no LLAMA_SHADOW_GGUF; gpt-oss anchor
    // MLPs): one visit per target layer, the taps' own device and stores
    bool                    headless     = false;
    std::vector<uint32_t>   headless_sched;     // target slot of each visit (identity over the target's layers)
    ggml_backend_dev_t      headless_dev = nullptr;
    int32_t                 headless_n_expert = 0;
    int32_t                 headless_width    = 0;
    int32_t n_visits_all() const { return shadow ? shadow->n_visits() : (int32_t) headless_sched.size(); }
    const std::vector<uint32_t> & sched_slots() const { return shadow ? shadow->schedule_target_slot() : headless_sched; }
    int32_t n_anchor_shadow() const { return shadow ? shadow->n_anchor() : 0; }
    // positions the controller can follow: the shadow's context (or its anchor store when sliding), else the taps' store
    uint32_t pos_limit() const {
        return shadow ? (slide_w > 0 ? shadow->anchor_rows() : shadow->n_ctx_train()) : (taps ? taps->rows : 0u);
    }
    std::vector<uint8_t>    hint_visits;        // [n_visits] when set: the shadow may hint this visit
    size_t                  skipped_jobs = 0;
    ggml_backend_t          head_backend = nullptr;
    std::thread             head_worker;
    mutable std::mutex      head_mtx;
    std::condition_variable head_cv;
    std::condition_variable head_cv_idle;
    std::deque<head_job>    head_jobs;
    bool                    head_stop    = false;
    bool                    head_busy    = false;   // the head thread is evaluating a job (head_mtx)
    std::atomic<bool>       heads_failed{false};
    size_t                  head_drops   = 0;   // jobs dropped because the head thread was 2 tokens behind
    FILE *                  head_dump    = nullptr;   // LLAMA_SHADOW_HEADS_DUMP
    bool                 fused       = false;   // LLAMA_SHADOW_FUSED

    // LLAMA_SHADOW_DUMP_HINTS: every single-token eval's 48 visits (IDs and the hint scores as submitted) for an MCT1
    // replay of the same predictions (llamacpp/shadow_mct.py --from-dump); LLAMA_SHADOW_ANCHOR_DUMP: the projected
    // anchors in the store at shutdown, [positions, n_anchor, anchor_dim] float32 .npy (tap parity on the pod)
    FILE *      hint_dump = nullptr;
    std::string anchor_dump_path;


    bool   sync_mode     = false;
    bool   discard_hints = false;
    int    max_behind    = 8;
    float  gate          = 0.0f;

    // LLAMA_SHADOW_SLIDE (0018), main thread: window width (0 = off), the current offset (target position - shadow
    // position), and the sequence's tokens by target position (the window is re-prefilled from them)
    int32_t                  slide_w = 0;
    llama_pos                pos_off = 0;
    std::vector<llama_token> hist;
    // worker thread (under mtx for the totals): slides done and their re-prefill time
    size_t  slides     = 0;
    int64_t slide_us   = 0;

    // Sequence tracking on the target main/scheduler thread
    bool        active               = true;
    uint64_t    epoch                = 1;
    llama_pos   next_pos             = 0;
    bool        has_prefetched_token = false;
    llama_token prefetched_token     = LLAMA_TOKEN_NULL;
    llama_pos   prefetched_pos       = -1;
    std::string disable_reason;

    // Cross-thread worker state
    std::atomic<uint64_t> active_epoch{1};
    std::atomic<bool>     worker_failed{false};

    mutable std::mutex      mtx;
    std::condition_variable cv;
    std::condition_variable cv_idle;
    std::deque<job>         pending_jobs;
    bool                    worker_busy = false;
    bool                    stop_worker = false;
    std::thread             worker;

    // Reusable output scratch owned by the executing thread (worker in async mode, main in sync mode)
    llama_shadow_output scratch_out;

    // Telemetry (guarded by mtx or main-thread-only)
    size_t  prefill_tokens   = 0;
    int64_t prefill_us       = 0;
    size_t  eval_tokens      = 0;
    int64_t eval_us          = 0;
    size_t  hints_submitted  = 0;
    size_t  hints_accepted   = 0;
    size_t  behind_drops     = 0;
    size_t  epoch_resets     = 0;
    int64_t hook_overhead_us = 0;
    int64_t last_sample_us    = 0;   // main thread
    llama_pos last_sample_pos = -1;
    int64_t token_interval_us = 0;
    size_t  token_intervals   = 0;
    size_t  hook_calls       = 0;
    mutable bool stats_logged = false;
    bool         initialized  = false;   // try_create finished (the destructor of an aborted one logs no stats)

    // LLAMA_SHADOW_HEADS without LLAMA_SHADOW_GGUF: heads only, nothing else loaded (sidecar version 3, gpt-oss anchor
    // MLPs). The target's taps feed the heads' stores; the heads hint the target layers they serve as generation 1.
    // LLAMA_SHADOW_DISCARD=1 runs them and drops their hints (the cost arm).
    static std::unique_ptr<shadow_controller> create_headless(
            const llama_model & target_model,
            const llama_cparams & cparams,
            llama_moe_cache * moe_cache,
            const char * heads_list) {
        auto env_bool = [](const char * name, bool def) {
            const char * v = getenv(name);
            return (v && *v) ? (std::atoi(v) != 0) : def;
        };
        auto env_int = [](const char * name, int def) {
            const char * v = getenv(name);
            return (v && *v) ? std::atoi(v) : def;
        };
        try {
            auto ctrl = std::make_unique<shadow_controller>();
            ctrl->cache         = moe_cache;
            ctrl->gguf_path     = "(none: heads only)";
            ctrl->headless      = true;
            ctrl->skip_eval     = true;
            ctrl->sync_mode     = false;
            ctrl->discard_hints = env_bool("LLAMA_SHADOW_DISCARD", false);
            const auto & thp = target_model.hparams;
            const int32_t n_layer = (int32_t) thp.n_layer();
            for (int32_t il = 0; il < n_layer; ++il) {
                ctrl->headless_sched.push_back((uint32_t) il);
            }
            ctrl->headless_n_expert = (int32_t) thp.n_expert;
            ctrl->headless_width    = (int32_t) thp.n_embd;
            ggml_backend_dev_t dev = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count() && !dev; ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    dev = d;
                }
            }
            if (!dev || target_model.dev_layer(0) != dev) {
                throw std::runtime_error("heads only: the target's layers must be on the first GPU");
            }
            ctrl->headless_dev = dev;
            ctrl->taps = std::make_unique<llama_anchor_taps>();
            ctrl->taps->timeout_us = (int64_t) std::max(1, env_int("LLAMA_SHADOW_ANCHOR_TIMEOUT_MS", 2000)) * 1000;
            if (!ctrl->taps->init_headless(dev, cparams.n_ctx, (uint32_t) n_layer)) {
                throw std::runtime_error("anchor taps could not be set up");
            }
            ctrl->taps->set_active_epoch(ctrl->epoch);
            if (const char * dump = getenv("LLAMA_SHADOW_ANCHOR_DUMP"); dump && *dump) {
                ctrl->anchor_dump_path = dump;
            }
            ctrl->setup_heads(heads_list, false);
            if (ctrl->heads.empty()) {
                LLAMA_LOG_INFO("llama_shadow: heads only with taps-only sidecars: taps run, nothing hints\n");
            }
            for (int32_t il = 0; il < n_layer; ++il) {
                if (ctrl->head_visit[il] && !moe_cache->is_layer_cached(il)) {
                    throw std::runtime_error(format("heads hint layer %d, which llama_moe_cache does not cache", il));
                }
            }
            llama_moe_hint_queue_config qcfg;
            qcfg.schedule_target_slot = ctrl->headless_sched;
            qcfg.n_expert             = (int32_t) thp.n_expert;
            qcfg.n_expert_used        = (int32_t) thp.n_expert_used_max();
            qcfg.capacity             = (size_t) std::max(64, env_int("LLAMA_SHADOW_QUEUE_CAP", 1024));
            qcfg.lead                 = 0;   // inherit LLAMA_MOE_CACHE_LEAD (default 1)
            qcfg.gate                 = 0.0f;
            qcfg.discard_hints        = ctrl->discard_hints;
            qcfg.initial_epoch        = ctrl->epoch;
            if (!moe_cache->init_live_prefetch(qcfg)) {
                throw std::runtime_error("llama_moe_cache::init_live_prefetch failed");
            }
            size_t head_bytes = 0;
            for (const auto & set : ctrl->head_sets) {
                for (const auto & h : set->heads) {
                    for (const ggml_tensor * t : { h.U, h.Ub, h.V, h.Vb, h.s, h.W, h.b }) {
                        head_bytes += t ? ggml_nbytes(t) : 0;
                    }
                }
            }
            LLAMA_LOG_INFO("llama_shadow: enabled heads only (no shadow loaded; heads = %zu, taps = %d, discard = %d, store rows = %u, head weights = %.2f MiB)\n",
                    ctrl->heads.size(), ctrl->taps->n_anchors(), ctrl->discard_hints ? 1 : 0, ctrl->taps->rows,
                    head_bytes / (1024.0 * 1024.0));
            if (!ctrl->heads.empty()) {
                ctrl->head_worker = std::thread([c = ctrl.get()]() { c->head_loop(); });
            }
            ctrl->initialized = true;
            return ctrl;
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("llama_shadow: heads only disabled (%s); continuing with demand decode\n", err.what());
            return nullptr;
        }
    }

    static std::unique_ptr<shadow_controller> try_create(
            const llama_model & target_model,
            const llama_cparams & cparams,
            llama_moe_cache * moe_cache) {
        const char * path = getenv("LLAMA_SHADOW_GGUF");
        const char * heads_only = getenv("LLAMA_SHADOW_HEADS");
        const bool headless = (!path || !*path) && heads_only && *heads_only;
        if ((!path || !*path) && !headless) {
            return nullptr;
        }
        if (target_model.no_alloc() || target_model.hparams.vocab_only) {
            return nullptr;
        }
        if (!moe_cache) {
            LLAMA_LOG_WARN("llama_shadow: LLAMA_SHADOW_GGUF set, but MoE cache is disabled; live shadow skipped\n");
            return nullptr;
        }
        if (moe_cache->is_replay_prefetch_enabled()) {
            LLAMA_LOG_WARN("llama_shadow: LLAMA_SHADOW_GGUF ignored while LLAMA_MOE_CACHE_PREFETCH replay is active\n");
            return nullptr;
        }
        if (cparams.moe_cache_cpu_share > 0.0f) {
            LLAMA_LOG_WARN("llama_shadow: live hints require uploads-only MoE cache (--moe-cache-cpu-share 0); disabled\n");
            return nullptr;
        }

        auto env_bool = [](const char * name, bool def) {
            const char * v = getenv(name);
            return (v && *v) ? (std::atoi(v) != 0) : def;
        };
        auto env_int = [](const char * name, int def) {
            const char * v = getenv(name);
            return (v && *v) ? std::atoi(v) : def;
        };
        auto env_float = [](const char * name, float def) {
            const char * v = getenv(name);
            return (v && *v) ? std::strtof(v, nullptr) : def;
        };

        if (headless) {
            return create_headless(target_model, cparams, moe_cache, heads_only);
        }

        try {
            auto ctrl = std::make_unique<shadow_controller>();
            ctrl->cache         = moe_cache;
            ctrl->gguf_path     = path;
            ctrl->sync_mode     = env_bool("LLAMA_SHADOW_SYNC", false);
            ctrl->discard_hints = env_bool("LLAMA_SHADOW_DISCARD", false);
            ctrl->max_behind    = std::max(0, env_int("LLAMA_SHADOW_MAX_BEHIND", 8));
            ctrl->prefill_async = env_bool("LLAMA_SHADOW_PREFILL_ASYNC", true);
            ctrl->gate          = std::max(0.0f, env_float("LLAMA_SHADOW_GATE", 0.0f));

            const size_t queue_cap = (size_t) std::max(64, env_int("LLAMA_SHADOW_QUEUE_CAP", 1024));
            const int n_threads    = std::max(1, env_int("LLAMA_SHADOW_THREADS", 2));

            ggml_type kv_type = GGML_TYPE_COUNT; // auto: match shadow weight dtype
            if (const char * kv_env = getenv("LLAMA_SHADOW_KV_TYPE"); kv_env && *kv_env) {
                if (std::strcmp(kv_env, "f16") == 0 || std::strcmp(kv_env, "F16") == 0) {
                    kv_type = GGML_TYPE_F16;
                } else if (std::strcmp(kv_env, "f32") == 0 || std::strcmp(kv_env, "F32") == 0) {
                    kv_type = GGML_TYPE_F32;
                } else if (std::strcmp(kv_env, "auto") != 0) {
                    LLAMA_LOG_WARN("llama_shadow: unknown LLAMA_SHADOW_KV_TYPE='%s', using auto\n", kv_env);
                }
            }

            llama_shadow_params sp;
            sp.n_gpu_layers      = 999;
            sp.main_gpu          = 0;
            sp.n_threads         = n_threads;
            sp.n_ctx             = 0;
            sp.n_ubatch          = 512;
            sp.type_k            = kv_type;
            sp.type_v            = kv_type;
            sp.keep_full_outputs = false;
            // LLAMA_SHADOW_SLIDE=<W> (0018): past the shadow's trained context, clear its KV and re-prefill it on the
            // last W tokens at positions 0..W-1, then go on; the anchor store grows to the target's context so the
            // taps keep writing target rows. 0 (default): the shadow turns itself off at its context's end, as before.
            ctrl->slide_w = std::max(0, env_int("LLAMA_SHADOW_SLIDE", 0));
            if (ctrl->slide_w > 0) {
                sp.anchor_rows = cparams.n_ctx;
            }
            // overhead options: LLAMA_SHADOW_LEAN=1 (precast F32 small weights, fewer kernels; not bit-identical on
            // CUDA), LLAMA_SHADOW_STREAM_PRIO=low|high|<int> (the shadow's own CUDA streams only)
            sp.lean_graph = env_bool("LLAMA_SHADOW_LEAN", false);
            ctrl->lean    = sp.lean_graph;
            // LLAMA_SHADOW_FUSED=1: fewer, larger kernels per visit (implies lean; not bit-identical, off by default)
            sp.fused_graph = env_bool("LLAMA_SHADOW_FUSED", false);
            ctrl->fused    = sp.fused_graph;
            // engine hygiene (IDEAS.md idea 2): LLAMA_SHADOW_EVENT_BLOCKING=1 (blocking-sync chunk events),
            // LLAMA_SHADOW_TOPK_READBACK=1 (read back 8 top-k logits per visit, not all 128)
            sp.blocking_events = env_bool("LLAMA_SHADOW_EVENT_BLOCKING", false);
            sp.topk_readback   = env_bool("LLAMA_SHADOW_TOPK_READBACK", false);
            LLAMA_LOG_INFO("llama_shadow: hygiene: blocking events = %d, top-k readback = %d\n",
                    sp.blocking_events ? 1 : 0, sp.topk_readback ? 1 : 0);
            if (const char * prio = getenv("LLAMA_SHADOW_STREAM_PRIO"); prio && *prio) {
                sp.backend_params = std::string("stream_priority=") + prio;
            }

            // A calibrated run must never fall back to raw gating silently: a bad map disables the live shadow.
            if (const char * calib_env = getenv("LLAMA_SHADOW_CALIB"); calib_env && *calib_env) {
                ctrl->calib    = llama_shadow_calib::load(calib_env);
                sp.topk_logits = ctrl->calib->kind == llama_shadow_calib::score_kind::logit;
            }
            // default gate (0016): 0.5 on calibrated P(selected), the 4090's best live arm with the in-flight cap (+7.2%
            // vs +6.2% at 0.6667; results/llamacpp/live_inflight_4090). Uncalibrated scores keep no gate (0).
            if (const char * g = getenv("LLAMA_SHADOW_GATE"); !(g && *g) && ctrl->calib) {
                ctrl->gate = 0.5f;
                LLAMA_LOG_INFO("llama_shadow: gate = 0.5 on calibrated P(selected) (default; LLAMA_SHADOW_GATE to change)\n");
            }

            ctrl->shadow = llama_shadow::create(ctrl->gguf_path, sp);
            auto * sh = ctrl->shadow.get();

            if (ctrl->calib && ctrl->calib->n_visits() != sh->n_visits()) {
                throw std::runtime_error(format("calibration map has %d visits, shadow %d",
                        ctrl->calib->n_visits(), sh->n_visits()));
            }
            if (ctrl->slide_w > 0) {
                if (ctrl->slide_w < 2 || (uint32_t) ctrl->slide_w >= sh->n_ctx_train()) {
                    LLAMA_LOG_WARN("llama_shadow: LLAMA_SHADOW_SLIDE=%d must be 2..%u; sliding off\n", ctrl->slide_w,
                            sh->n_ctx_train() - 1);
                    ctrl->slide_w = 0;
                } else {
                    LLAMA_LOG_INFO("llama_shadow: sliding window = %d tokens past the shadow's %u positions (anchor store %u rows)\n",
                            ctrl->slide_w, sh->n_ctx_train(), sh->anchor_rows());
                }
            }

            const char * chunks_env = getenv("LLAMA_SHADOW_CHUNKS");
            // an anchored shadow defaults to one chunk per pass: each pass starts right after its anchors arrive
            const char * chunks_spec = chunks_env ? chunks_env : (sh->reads_anchors() ? "pass" : "");
            if (!sh->set_route_chunk_ends(sh->chunk_ends_from_spec(chunks_spec))) {
                throw std::runtime_error("LLAMA_SHADOW_CHUNKS: chunk ends must increase within (0, n_visits]");
            }
            ctrl->chunk_ends = sh->route_chunk_ends();

            if (const char * tab = getenv("LLAMA_SHADOW_TABLE"); tab && *tab) {
                ctrl->table = llama_shadow_table::load(tab);
                if (ctrl->table->n_passes > sh->n_visits() || ctrl->table->k > sh->n_expert_used()) {
                    throw std::runtime_error("prelude table has more passes or experts than the shadow");
                }
                // table passes are the first visits: the prelude and, since 0011, the first loop pass (visits whose
                // physical layer is the visit itself), e.g. a 10-pass table for visits 0-9
                for (int32_t v = 0; v < ctrl->table->n_passes; ++v) {
                    if ((int32_t) sh->schedule_phys()[v] != v) {
                        throw std::runtime_error("token table passes do not match the shadow's first-pass visits");
                    }
                }
                const char * mode = getenv("LLAMA_SHADOW_TABLE_MODE");
                const std::string m = mode ? mode : "replace";
                if (m != "replace" && m != "union" && m != "provisional") {
                    throw std::runtime_error("LLAMA_SHADOW_TABLE_MODE must be replace, union or provisional");
                }
                ctrl->table_union       = m == "union";
                ctrl->table_provisional = m == "provisional";
                ctrl->table_gate  = std::max(0.0f, env_float("LLAMA_SHADOW_TABLE_GATE", 0.0f));
                ctrl->table_pump  = env_bool("LLAMA_SHADOW_TABLE_PUMP", false);
            }
            ctrl->chunk_release_us_sum.assign(ctrl->chunk_ends.size(), 0);
            ctrl->chunk_release_n.assign(ctrl->chunk_ends.size(), 0);
            ctrl->prepump         = env_bool("LLAMA_SHADOW_PREPUMP", false);
            ctrl->prepump_wait_us = std::max(0, env_int("LLAMA_SHADOW_PREPUMP_WAIT_US", 0));
            ctrl->prepump_visits  = std::max(1, env_int("LLAMA_SHADOW_PREPUMP_VISITS", 1));
            if (ctrl->prepump) {
                LLAMA_LOG_INFO("llama_shadow: prepump = 1: released hints are issued before each single-token decode (wait up to %d us for %d visits)\n",
                        ctrl->prepump_wait_us, ctrl->prepump_visits);
            }

            // Validate target/shadow contract before activating live hints
            const auto & thp = target_model.hparams;
            // The shadow's embedding may be padded past the tokenizer (Inkling: 201024 rows vs 200058 tokens);
            // every target token id must have a shadow row, so the shadow needs at least the target's vocab.
            if (sh->n_vocab() < (uint32_t) target_model.vocab.n_tokens()) {
                throw std::runtime_error(format("vocab mismatch: shadow=%u < target=%u",
                        sh->n_vocab(), (uint32_t) target_model.vocab.n_tokens()));
            }
            if (sh->n_expert() != (int32_t) thp.n_expert) {
                throw std::runtime_error(format("expert count mismatch: shadow=%d target=%u",
                        sh->n_expert(), thp.n_expert));
            }
            if (sh->n_expert_used() != (int32_t) thp.n_expert_used_max()) {
                throw std::runtime_error(format("expert_used mismatch: shadow=%d target=%u",
                        sh->n_expert_used(), thp.n_expert_used_max()));
            }
            if (sh->n_visits() != (int32_t) thp.n_layer()) {
                throw std::runtime_error(format("visit/layer count mismatch: shadow=%d target=%u",
                        sh->n_visits(), thp.n_layer()));
            }

            const auto & sched_slots = sh->schedule_target_slot();
            if (target_model.arch == LLM_ARCH_INKLING2_LOOP) {
                const auto & tm = static_cast<const llama_model_inkling2_loop &>(target_model);
                const uint32_t core_depth = tm.core_end - tm.core_start;
                std::vector<uint32_t> expected;
                expected.reserve(thp.n_layer());
                for (uint32_t i = 0; i < tm.core_start; ++i) {
                    expected.push_back(i);
                }
                for (uint32_t p = 0; p < tm.n_passes; ++p) {
                    for (uint32_t i = tm.core_start; i < tm.core_end; ++i) {
                        expected.push_back(p == 0 ? i : (uint32_t) tm.n_phys + (p - 1) * core_depth + (i - tm.core_start));
                    }
                }
                for (uint32_t i = tm.core_end; i < (uint32_t) tm.n_phys; ++i) {
                    expected.push_back(i);
                }
                if (expected != sched_slots) {
                    throw std::runtime_error("shadow schedule_target_slot does not match inkling2_loop target schedule");
                }
            }

            for (uint32_t slot : sched_slots) {
                if (!moe_cache->is_layer_cached((int32_t) slot)) {
                    throw std::runtime_error(format("target layer slot %u is not cached in llama_moe_cache", slot));
                }
            }

            if (sh->line() == "A" && sh->reads_anchors()) {
                if (!env_bool("LLAMA_SHADOW_ANCHORS", false)) {
                    throw std::runtime_error("a line-A shadow reads the target's anchors: set LLAMA_SHADOW_ANCHORS=1 to tap them");
                }
                if (target_model.arch != LLM_ARCH_INKLING2_LOOP) {
                    throw std::runtime_error("anchor taps need an inkling2_loop target");
                }
                if ((int32_t) thp.n_embd != sh->anchor_width()) {
                    throw std::runtime_error(format("anchor width mismatch: target n_embd=%u, shadow projection width=%d",
                            thp.n_embd, sh->anchor_width()));
                }
                ctrl->taps = std::make_unique<llama_anchor_taps>();
                ctrl->taps->timeout_us = (int64_t) std::max(1, env_int("LLAMA_SHADOW_ANCHOR_TIMEOUT_MS", 2000)) * 1000;
                if (!ctrl->taps->init(sh, thp.n_layer())) {
                    throw std::runtime_error("anchor taps could not be set up");
                }
                ctrl->taps->set_active_epoch(ctrl->epoch);
                sh->set_anchor_source(ctrl->taps.get());
                if (ctrl->sync_mode) {
                    // a blocking eval runs before the target decodes the token, so it would wait for its own anchors
                    LLAMA_LOG_WARN("llama_shadow: LLAMA_SHADOW_SYNC=1 is incompatible with anchor taps; using the async worker\n");
                    ctrl->sync_mode = false;
                }
                for (int32_t j = 0; j < sh->n_anchor(); ++j) {
                    const int32_t first = sh->anchor_first_visit(j);
                    if (std::find(ctrl->stage_first_visit.begin(), ctrl->stage_first_visit.end(), first) == ctrl->stage_first_visit.end()) {
                        ctrl->stage_first_visit.push_back(first);
                    }
                    if (std::find(ctrl->chunk_ends.begin(), ctrl->chunk_ends.end(), first) == ctrl->chunk_ends.end()) {
                        LLAMA_LOG_WARN("llama_shadow: anchor %d first enters visit %d, which starts no chunk: its eval waits for it before visit 0\n", j, first);
                    }
                }
                ctrl->stage_from_publish_us.assign(ctrl->stage_first_visit.size(), 0);
                ctrl->stage_from_wait_us.assign(ctrl->stage_first_visit.size(), 0);
                ctrl->stage_n.assign(ctrl->stage_first_visit.size(), 0);
            } else if (sh->line() == "A") {
                LLAMA_LOG_INFO("llama_shadow: line-A anchor-free control (anchor.zeros): no taps\n");
            }
            if (const char * hp = getenv("LLAMA_SHADOW_HEADS"); hp && *hp) {
                ctrl->setup_heads(hp, env_bool("LLAMA_SHADOW_HEADS_SHADOW", true));
            }
            ctrl->skip_eval = env_bool("LLAMA_SHADOW_SKIP_EVAL", false);
            if (ctrl->skip_eval && ctrl->heads.empty()) {
                throw std::runtime_error("LLAMA_SHADOW_SKIP_EVAL needs LLAMA_SHADOW_HEADS (nothing would predict)");
            }
            if (ctrl->skip_eval) {
                LLAMA_LOG_INFO("llama_shadow: skip_eval = 1: the shadow does not evaluate; heads only (%zu)\n", ctrl->heads.size());
            }
            if (const char * hv = getenv("LLAMA_SHADOW_HINT_VISITS"); hv && *hv) {
                // comma-separated visits or inclusive ranges a-b
                const int32_t nv = sh->n_visits();
                ctrl->hint_visits.assign(nv, 0);
                std::string s(hv), shown;
                size_t p = 0;
                while (p <= s.size()) {
                    size_t q = s.find(',', p);
                    if (q == std::string::npos) {
                        q = s.size();
                    }
                    const std::string part = s.substr(p, q - p);
                    p = q + 1;
                    if (part.empty()) {
                        continue;
                    }
                    const size_t dash = part.find('-');
                    const int lo = std::stoi(part.substr(0, dash));
                    const int hi = dash == std::string::npos ? lo : std::stoi(part.substr(dash + 1));
                    if (lo < 0 || hi < lo || hi >= nv) {
                        throw std::runtime_error("LLAMA_SHADOW_HINT_VISITS: bad visit range " + part);
                    }
                    for (int v = lo; v <= hi; ++v) {
                        ctrl->hint_visits[v] = 1;
                    }
                    shown += (shown.empty() ? "" : ",") + part;
                }
                LLAMA_LOG_INFO("llama_shadow: hint_visits = %s: the shadow's own hints go out only at these visits\n", shown.c_str());
            }
            if (const char * dump = getenv("LLAMA_SHADOW_DUMP_HINTS"); dump && *dump) {
                ctrl->hint_dump = std::fopen(dump, "wb");
                if (!ctrl->hint_dump) {
                    throw std::runtime_error(std::string("cannot open LLAMA_SHADOW_DUMP_HINTS ") + dump);
                }
                // SHD1 header: n_visits, top-k, score kind (1: calibrated P(selected), 0: top-k softmax)
                const int32_t hdr[3] = { sh->n_visits(), sh->n_expert_used(), ctrl->calib ? 1 : 0 };
                std::fwrite("SHD1", 1, 4, ctrl->hint_dump);
                std::fwrite(hdr, sizeof(int32_t), 3, ctrl->hint_dump);
            }
            if (const char * dump = getenv("LLAMA_SHADOW_ANCHOR_DUMP"); dump && *dump) {
                ctrl->anchor_dump_path = dump;
            }

            llama_moe_hint_queue_config qcfg;
            qcfg.schedule_target_slot = sched_slots;
            qcfg.n_expert             = sh->n_expert();
            qcfg.n_expert_used        = sh->n_expert_used();
            qcfg.capacity             = queue_cap;
            qcfg.lead                 = 0; // inherit LLAMA_MOE_CACHE_LEAD (default 1)
            qcfg.gate                 = ctrl->gate;
            qcfg.discard_hints        = ctrl->discard_hints;
            qcfg.initial_epoch        = ctrl->epoch;

            if (!moe_cache->init_live_prefetch(qcfg)) {
                throw std::runtime_error("llama_moe_cache::init_live_prefetch failed");
            }

            const double w_mib = sh->vram_weights_bytes() / (1024.0 * 1024.0);
            const double k_mib = sh->vram_kv_bytes()      / (1024.0 * 1024.0);
            const double c_mib = sh->vram_compute_bytes() / (1024.0 * 1024.0);
            LLAMA_LOG_INFO("llama_shadow: enabled from '%s' (mode=%s, discard=%d, gate=%.4f, max_behind=%d, weights=%s, kv=%s/%s, pinned_staging=%d)\n",
                    ctrl->gguf_path.c_str(),
                    ctrl->sync_mode ? "blocking" : "async",
                    ctrl->discard_hints ? 1 : 0,
                    ctrl->gate,
                    ctrl->max_behind,
                    ggml_type_name(sh->weight_type()),
                    ggml_type_name(sh->kv_type_k()),
                    ggml_type_name(sh->kv_type_v()),
                    sh->uses_pinned_staging() ? 1 : 0);
            LLAMA_LOG_INFO("llama_shadow: VRAM = %.2f MiB (weights %.2f, kv %.2f, compute %.2f), ctx = %u, visits = %d, tokenizer = '%s', sha256 = '%s'\n",
                    w_mib + k_mib + c_mib, w_mib, k_mib, c_mib,
                    sh->n_ctx_train(), sh->n_visits(),
                    sh->target_tokenizer().c_str(),
                    sh->checkpoint_sha256().c_str());
            if (ctrl->calib) {
                LLAMA_LOG_INFO("llama_shadow: calibration = '%s' (score = %s, input = %s, visits = %d, probes ok = %zu, source = %s); gate thresholds P(selected)\n",
                        ctrl->calib->path.c_str(), ctrl->calib->score_name(), ctrl->calib->round_f16 ? "f16" : "f32",
                        ctrl->calib->n_visits(), ctrl->calib->probe_visit.size(), ctrl->calib->source.c_str());
            } else {
                LLAMA_LOG_INFO("llama_shadow: calibration = none; gate thresholds the raw top-k softmax\n");
            }
            if (ctrl->table) {
                LLAMA_LOG_INFO("llama_shadow: table = '%s' (passes = %d, k = %d, tokens = %zu, scores = %s, mode = %s, table_gate = %.4f, source = %s)\n",
                        ctrl->table->path.c_str(), ctrl->table->n_passes, ctrl->table->k, ctrl->table->token_ids.size(),
                        ctrl->table->calibrated ? "calibrated" : "raw", ctrl->table_provisional ? "provisional" : ctrl->table_union ? "union" : "replace",
                        ctrl->table_gate, ctrl->table->source.c_str());
                if (!ctrl->calib) {
                    LLAMA_LOG_WARN("llama_shadow: table scores are P(selected) but the shadow's are raw softmax (no LLAMA_SHADOW_CALIB); one gate applies to both\n");
                }
            } else {
                LLAMA_LOG_INFO("llama_shadow: table = none\n");
            }
            if (!ctrl->chunk_ends.empty()) {
                std::string ends;
                for (int32_t e : ctrl->chunk_ends) {
                    ends += (ends.empty() ? "" : ",") + std::to_string(e);
                }
                LLAMA_LOG_INFO("llama_shadow: chunked release = %zu chunks, ends = %s\n", ctrl->chunk_ends.size(), ends.c_str());
            } else {
                LLAMA_LOG_INFO("llama_shadow: chunked release = off\n");
            }
            if (ctrl->taps) {
                std::string taps_s;
                for (int32_t j = 0; j < sh->n_anchor(); ++j) {
                    taps_s += format("%s%d:visit%d->visit%d", j ? "," : "", j, ctrl->taps->visits[j], sh->anchor_first_visit(j));
                }
                LLAMA_LOG_INFO("llama_shadow: anchors = %d taps (line %s, stage %s, inject %s, dim %d, width %d, store rows %u, timeout %lld ms): %s\n",
                        sh->n_anchor(), sh->line().c_str(), sh->stage().c_str(), sh->anchor_inject().c_str(),
                        sh->anchor_dim(), sh->anchor_width(), sh->anchor_rows(),
                        (long long) (ctrl->taps->timeout_us / 1000), taps_s.c_str());
            }

            if (!ctrl->sync_mode) {
                ctrl->worker = std::thread([c = ctrl.get()]() { c->worker_loop(); });
            }
            if (!ctrl->heads.empty()) {
                ctrl->head_worker = std::thread([c = ctrl.get()]() { c->head_loop(); });
            }
            ctrl->initialized = true;
            return ctrl;
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("llama_shadow: live shadow disabled (%s); continuing with demand decode\n", err.what());
            return nullptr;
        }
    }

    ~shadow_controller() {
        shutdown();
        if (!stats_logged && initialized) {   // an aborted try_create logs nothing about half-built state
            log_stats();
        }
        if (hint_dump) {
            std::fclose(hint_dump);
            hint_dump = nullptr;
        }
        if (head_dump) {
            std::fclose(head_dump);
            head_dump = nullptr;
        }
        if (!anchor_dump_path.empty()) {
            dump_anchors();
        }
    }

    // .npy [rows, n_anchor, anchor_dim] float32 of the store's first next_pos rows (the positions decoded so far)
    void dump_anchors() const {
        const bool own_taps = !shadow && taps && taps->n_anchors() > 0;   // heads only: the sidecars' stores
        if ((!own_taps && (!shadow || !shadow->reads_anchors())) || next_pos <= 0) {
            LLAMA_LOG_WARN("llama_shadow: LLAMA_SHADOW_ANCHOR_DUMP: nothing to dump\n");
            return;
        }
        const int32_t n = std::min<int32_t>(next_pos, (int32_t) (shadow ? shadow->anchor_rows() : taps->rows));
        // the shadow's anchors, then the sidecars' extra taps (0021), in store index order (heads only: store rows)
        const int32_t na = taps ? taps->n_anchors() : shadow->n_anchor();
        const int32_t r  = shadow ? shadow->anchor_dim() : (int32_t) taps->store(0)->ne[0];
        std::vector<float> z((size_t) n * r), out((size_t) n * na * r);
        for (int32_t j = 0; j < na; ++j) {
            bool ok = false;
            if (shadow && j < shadow->n_anchor()) {
                ok = shadow->get_anchors(j, 0, n, z.data());
            } else if (ggml_tensor * st = taps->store(j); st && (int64_t) n <= st->ne[1]) {
                ggml_backend_tensor_get(st, z.data(), 0, (size_t) n * st->nb[1]);
                ok = true;
            }
            if (!ok) {
                LLAMA_LOG_WARN("llama_shadow: anchor dump: reading anchor %d failed\n", j);
                return;
            }
            for (int32_t t = 0; t < n; ++t) {
                std::memcpy(out.data() + ((size_t) t * na + j) * r, z.data() + (size_t) t * r, (size_t) r * sizeof(float));
            }
        }
        FILE * f = std::fopen(anchor_dump_path.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("llama_shadow: cannot write %s\n", anchor_dump_path.c_str());
            return;
        }
        std::string hdr = format("{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d, %d), }", n, na, r);
        while ((10 + hdr.size() + 1) % 64) {
            hdr += ' ';
        }
        hdr += '\n';
        const uint16_t hl = (uint16_t) hdr.size();
        std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
        std::fwrite(&hl, 2, 1, f);
        std::fwrite(hdr.data(), 1, hdr.size(), f);
        std::fwrite(out.data(), sizeof(float), out.size(), f);
        std::fclose(f);
        LLAMA_LOG_INFO("llama_shadow: anchor dump: %d positions x %d anchors x %d -> %s\n", n, na, r, anchor_dump_path.c_str());
    }

    // the taps to build into the target graph of this ubatch, or none (shadow off, positions beyond the store)
    const llama_anchor_taps * taps_for(const llama_ubatch & ub) const {
        if (!taps || !active) {
            return nullptr;
        }
        if (ub.pos) {
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                if (ub.pos[i] < 0 || !taps->covers(ub.pos[i] + 1)) {
                    return nullptr;
                }
            }
        }
        return taps.get();
    }

    // target thread, before the ubatch's graph is computed: arm the taps' eval callback, or restore the user's
    void before_compute(const llm_graph_result * res, const llama_ubatch & ub, ggml_backend_sched_t sched,
                        ggml_backend_sched_eval_callback user_cb, void * user_ud) {
        if (prepump && active && cache && !discard_hints && ub.n_tokens == 1 && ub.pos && ub.pos[0] > 0) {
            const int64_t t0 = ggml_time_us();
            const int64_t want = ((int64_t) ub.pos[0] << 16) | (int64_t) prepump_visits;
            auto ready = [&]() {
                const int64_t r = released_at.load(std::memory_order_acquire);
                return (r >> 16) == (int64_t) ub.pos[0] ? (int32_t) (r & 0xffff) : 0;
            };
            if (prepump_wait_us > 0) {
                while (released_at.load(std::memory_order_acquire) < want && ggml_time_us() - t0 < prepump_wait_us &&
                        !worker_failed.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
            prepump_ready  += (size_t) ready();
            prepump_issued += cache->pump_live_prefetch(epoch, ub.pos[0] - 1);
            prepump_calls++;
            prepump_us += ggml_time_us() - t0;
        }
        if (taps && !res->t_anchor_taps.empty()) {
            llama_pos pos_end = 0;
            for (uint32_t i = 0; ub.pos && i < ub.n_tokens; ++i) {
                pos_end = std::max(pos_end, ub.pos[i] + 1);
            }
            taps->begin_ubatch(epoch, pos_end, res->t_anchor_taps, sched, user_cb, user_ud);
            taps_cb_set = true;
        } else if (taps_cb_set) {
            ggml_backend_sched_set_eval_callback(sched, user_cb, user_ud);
            ggml_backend_sched_set_eval_callback_nosync(sched, false);
            taps_cb_set = false;
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop_worker = true;
            pending_jobs.clear();
        }
        {
            std::lock_guard<std::mutex> lock(head_mtx);
            head_stop = true;
            head_jobs.clear();
        }
        head_cv.notify_all();
        if (taps) {
            taps->stop();   // a worker blocked on an anchor returns
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        if (head_worker.joinable()) {
            head_worker.join();
        }
        if (head_backend) {
            ggml_backend_free(head_backend);
            head_backend = nullptr;
        }
    }

    void wait_worker_idle() {
        if (sync_mode) {
            return;
        }
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv_idle.wait(lock, [&]() { return !worker_busy && pending_jobs.empty(); });
        }
        if (head_worker.joinable()) {
            // the head thread too: after an epoch change its anchor wait returns at once, and it must not read the
            // anchor store (or dump) while the new sequence starts writing the same rows
            std::unique_lock<std::mutex> lock(head_mtx);
            head_cv_idle.wait(lock, [&]() { return !head_busy || head_stop; });
        }
    }

    void reset_for_new_sequence(const char * reason) {
        epoch++;
        active_epoch.store(epoch, std::memory_order_release);
        if (taps) {
            taps->set_active_epoch(epoch);   // a worker waiting on the old epoch's anchors returns
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            pending_jobs.clear();
            epoch_resets++;
        }
        {
            std::lock_guard<std::mutex> lock(head_mtx);
            head_jobs.clear();
        }
        if (cache) {
            cache->reset_live_hints(epoch);
        }
        wait_worker_idle();
        if (shadow) {
            shadow->clear_kv();
            if (slide_w > 0) {
                shadow->set_pos_offset(0);
            }
        }
        pos_off = 0;
        hist.clear();
        next_pos             = 0;
        has_prefetched_token = false;
        prefetched_token     = LLAMA_TOKEN_NULL;
        prefetched_pos       = -1;
        LLAMA_LOG_INFO("llama_shadow: reset to epoch %llu (%s)\n", (unsigned long long) epoch, reason);
    }

    void disable(const char * reason) {
        if (!active) {
            return;
        }
        active = false;
        disable_reason = reason ? reason : "unknown";
        epoch++;
        active_epoch.store(epoch, std::memory_order_release);
        if (taps) {
            taps->set_active_epoch(epoch);
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            pending_jobs.clear();
        }
        {
            std::lock_guard<std::mutex> lock(head_mtx);
            head_jobs.clear();
        }
        if (cache) {
            cache->reset_live_hints(epoch);
        }
        has_prefetched_token = false;
        LLAMA_LOG_WARN("llama_shadow: disabled live hints at pos=%d, epoch=%llu (%s); demand decode continues\n",
                (int) next_pos, (unsigned long long) epoch, disable_reason.c_str());
    }

    void enqueue_or_run(job j) {
        if (!active) {
            return;
        }
        if (kvb_on && kvb_in_ubatch) {
            kvb_deferred.push_back(std::move(j));   // released by after_ubatch, once the target computed the ubatch
            return;
        }
        if (!heads.empty() && j.submit_hints && j.tokens.size() == 1 && !heads_failed.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lock(head_mtx);
                while (head_jobs.size() >= 2) {   // stale tokens: their visits have passed
                    head_jobs.pop_front();
                    head_drops++;
                }
                head_jobs.push_back({ j.epoch, j.pos[0] });
            }
            head_cv.notify_one();
        }
        if (skip_eval) {
            skipped_jobs++;   // LLAMA_SHADOW_SKIP_EVAL: the heads are the only predictor
            return;
        }
        if (sync_mode) {
            execute_job(j);
            if (worker_failed.load(std::memory_order_acquire)) {
                disable("shadow eval failed");
            }
            return;
        }
        bool too_far_behind = false;
        {
            std::lock_guard<std::mutex> lock(mtx);
            // 0039: a sampled token behind a pending token job joins it (one batched eval when the worker is free)
            job * b = kvb_async && j.kvb_mirrored && j.submit_hints && !j.slide && j.tokens.size() == 1 &&
                    !pending_jobs.empty() ? &pending_jobs.back() : nullptr;
            if (b != nullptr && b->kvb_mirrored && !b->slide && b->epoch == j.epoch && b->off == j.off &&
                    b->generation == j.generation && !b->pos.empty() && b->pos.back() + 1 == j.pos[0] &&
                    (b->hint_last || (b->submit_hints && b->tokens.size() == 1))) {
                b->tokens.push_back(j.tokens[0]);
                b->pos.push_back(j.pos[0]);
                b->kvb          = std::move(j.kvb);
                b->submit_hints = false;
                b->hint_last    = true;
                async_merged++;
                return;
            }
            const size_t outstanding = pending_jobs.size() + (worker_busy ? 1 : 0);
            if (max_behind > 0 && outstanding >= (size_t) max_behind) {
                behind_drops++;
                too_far_behind = true;
            } else {
                pending_jobs.push_back(std::move(j));
            }
        }
        if (too_far_behind) {
            disable("shadow persistently behind target");
            return;
        }
        cv.notify_one();
    }

    void on_sampled_token(llama_token token, llama_pos pos, llama_seq_id seq_id) {
        const int64_t t0 = ggml_time_us();
        hook_calls++;
        // the target's per-token wall time: interval between consecutive sampling hooks (decode + sampling)
        if (last_sample_us > 0 && pos == last_sample_pos + 1) {
            token_interval_us += t0 - last_sample_us;
            token_intervals++;
        }
        last_sample_us  = t0;
        last_sample_pos = pos;
        if (!active) {
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }
        if (worker_failed.load(std::memory_order_acquire)) {
            disable("shadow eval failed");
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }
        if (seq_id != 0) {
            disable("multi-sequence sampling unsupported");
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }
        if (pos < 0 || (uint32_t) pos >= pos_limit()) {
            disable(slide_w > 0 ? "sampled position exceeds the anchor store" : "sampled position exceeds shadow context window");
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }
        if (token < 0 || (shadow && (uint32_t) token >= shadow->n_vocab())) {
            disable("sampled token out of shadow vocabulary");
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }
        if (has_prefetched_token || pos != next_pos) {
            disable("sampled token position discontinuity");
            hook_overhead_us += ggml_time_us() - t0;
            return;
        }

        has_prefetched_token = true;
        prefetched_token     = token;
        prefetched_pos       = pos;
        next_pos             = pos + 1;

        if (kvb_on) {
            ggml_backend_sched_synchronize(kvb_ctx->get_sched());   // normally a no-op: the logits readback already waited
        }

        if (table && cache) {
            submit_table_hints(token, pos);
            if (table_pump) {
                // LLAMA_SHADOW_TABLE_PUMP: issue the table's hints for this token's first visits now, before its
                // decode starts, instead of from the visit 0 lookup (visit 0 itself could never be on time there)
                table_pumped += cache->pump_live_prefetch(epoch, pos - 1);
            }
        }

        hist_put(pos, token);
        if (slide_w > 0 && pos - pos_off >= (llama_pos) shadow->n_ctx_train()) {
            // the shadow is out of positions: re-prefill it on the window's earlier W - 1 tokens, then this token
            // runs at shadow position W - 1 as usual
            if (!queue_slide(pos - (slide_w - 1), pos)) {
                hook_overhead_us += ggml_time_us() - t0;
                return;
            }
        }

        job j;
        j.epoch        = epoch;
        j.tokens       = { token };
        j.pos          = { pos };
        j.submit_hints = true;
        j.generation   = 1;
        j.off          = pos_off;
        kvb_snapshot(j);
        if (kvb_async) {
            bool busy = false;
            {
                std::lock_guard<std::mutex> lock(mtx);
                busy = worker_busy || !pending_jobs.empty();
            }
            if (busy) {
                kvb_premirror(j, pos);   // the job reads rows below pos; the worker would read them too late
            }
        }
        enqueue_or_run(std::move(j));

        hook_overhead_us += ggml_time_us() - t0;
    }

    // LLAMA_SHADOW_SLIDE (main thread)
    void hist_put(llama_pos p, llama_token t) {
        if (slide_w <= 0 || p < 0) {
            return;
        }
        if ((size_t) p >= hist.size()) {
            hist.resize((size_t) p + 1, LLAMA_TOKEN_NULL);
        }
        hist[p] = t;
    }

    // queue a job that clears the shadow, moves it to offset new_off and re-prefills target positions [new_off, end)
    // from the history at shadow positions 0.., without hints; later jobs evaluate at pos - new_off
    bool queue_slide(llama_pos new_off, llama_pos end) {
        job s;
        s.epoch        = epoch;
        s.slide        = true;
        s.off          = new_off;
        s.submit_hints = false;
        for (llama_pos p = new_off; p < end; ++p) {
            if (p < 0 || (size_t) p >= hist.size() || hist[p] == LLAMA_TOKEN_NULL) {
                disable("sliding window: a window token is missing from the history");
                return false;
            }
            s.tokens.push_back(hist[p]);
            s.pos.push_back(p);
        }
        if (s.tokens.empty()) {   // W >= 2 is enforced at setup, so a window always has an earlier token
            disable("sliding window: empty window");
            return false;
        }
        pos_off = new_off;
        if (!kvb_in_ubatch) {
            kvb_snapshot(s);   // from the sampling hook: the window's cells are all in the cache
        }
        enqueue_or_run(std::move(s));
        return active;
    }

    // Table hints for the prelude visits of the token just sampled (main thread, sampling hook)
    void submit_table_hints(llama_token token, llama_pos pos) {
        const auto & sched = shadow->schedule_target_slot();
        const int64_t now = ggml_time_us();
        std::vector<llama_moe_hint> batch;
        batch.reserve(table->n_passes);
        bool seen = false;
        for (int32_t v = 0; v < table->n_passes; ++v) {
            const uint8_t * ri = nullptr;
            const float   * rs = nullptr;
            seen = table->lookup(token, v, &ri, &rs);
            llama_moe_hint h;
            h.epoch       = epoch;
            h.pos         = pos;
            h.visit       = v;
            h.target_slot = (int32_t) sched[v];
            h.generation  = 1;
            h.submit_us   = now;
            for (int32_t i = 0; i < table->k; ++i) {
                if (rs[i] >= table_gate) {
                    h.ids.push_back(ri[i]);
                    h.scores.push_back(rs[i]);
                }
            }
            batch.push_back(std::move(h));
        }
        table_tokens++;
        table_seen += seen ? 1 : 0;
        table_hints += cache->submit_hints(std::move(batch));
    }

    llama_moe_cache_ubatch_info on_ubatch(const llama_ubatch & ubatch) {
        if (kvb_on && ubatch.pos != nullptr && ubatch.n_tokens > 0) {
            kvb_wait_older(ubatch.pos[0]);   // KV-borrow: no older job may still read cells this ubatch can rewrite
        }
        kvb_in_ubatch = true;   // KV-borrow: jobs queued from here wait for this ubatch (after_ubatch)
        struct reset_flag { bool & f; ~reset_flag() { f = false; } } kvb_flag_guard{ kvb_in_ubatch };
        llama_moe_cache_ubatch_info info;
        info.epoch    = epoch;
        info.n_tokens = (int32_t) ubatch.n_tokens;
        info.n_seqs   = (int32_t) ubatch.n_seqs;

        const bool single_seq0 =
            ubatch.token != nullptr &&
            ubatch.n_tokens > 0 &&
            ubatch.n_seqs == 1 &&
            ubatch.n_seq_id != nullptr &&
            ubatch.seq_id != nullptr &&
            ubatch.pos != nullptr;

        bool all_seq0_contig = single_seq0 && ubatch.pos[0] >= 0;
        if (all_seq0_contig) {
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != 0 ||
                        ubatch.pos[i] != ubatch.pos[0] + (llama_pos) i) {
                    all_seq0_contig = false;
                    break;
                }
            }
        }

        if (all_seq0_contig && ubatch.n_tokens == 1) {
            info.seq_id        = 0;
            info.pos           = ubatch.pos[0];
            info.single_decode = true;
        }

        if (active) {
            if (worker_failed.load(std::memory_order_acquire)) {
                disable("shadow eval failed");
            } else if (!all_seq0_contig) {
                disable("unsupported batch layout or multi-sequence decode");
            } else {
                const llama_pos pos0 = ubatch.pos[0];
                const llama_pos pos_end = pos0 + (llama_pos) ubatch.n_tokens;
                const llama_pos limit = (llama_pos) pos_limit();
                if (pos_end > limit) {
                    disable(slide_w > 0 ? "decode position exceeds the anchor store" : "decode position exceeds shadow context window");
                } else if (ubatch.n_tokens == 1 && has_prefetched_token) {
                    if (pos0 == prefetched_pos && ubatch.token[0] == prefetched_token) {
                        // Already launched immediately after sampling
                        has_prefetched_token = false;
                    } else if (pos0 == 0) {
                        // New sequence restarted at position 0 (e.g. after warmup clear)
                        reset_for_new_sequence("restart at pos 0");
                        queue_ubatch(ubatch, pos0, pos_end);
                    } else {
                        disable("decoded token/pos disagreed with sampled forecast");
                    }
                } else if (has_prefetched_token) {
                    if (pos0 == 0) {
                        reset_for_new_sequence("restart at pos 0");
                        queue_ubatch(ubatch, pos0, pos_end);
                    } else {
                        disable("unexpected multi-token batch after sampled forecast");
                    }
                } else if (pos0 == 0 && next_pos > 0) {
                    reset_for_new_sequence("restart at pos 0");
                    queue_ubatch(ubatch, pos0, pos_end);
                } else if (pos0 != next_pos) {
                    disable("decode position discontinuity");
                } else {
                    queue_ubatch(ubatch, pos0, pos_end);
                }
            }
        }

        info.epoch = epoch;
        return info;
    }

    // the job for a decoded ubatch's tokens [pos0, pos_end) (main thread). LLAMA_SHADOW_SLIDE: when they would pass
    // the shadow's positions, re-prefill the window that ends with them instead (no hints for this ubatch)
    void queue_ubatch(const llama_ubatch & ubatch, llama_pos pos0, llama_pos pos_end) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            hist_put(ubatch.pos[i], ubatch.token[i]);
        }
        next_pos = pos_end;
        if (slide_w > 0 && pos_end - pos_off > (llama_pos) shadow->n_ctx_train()) {
            queue_slide(std::max<llama_pos>(0, pos_end - slide_w), pos_end);
            return;
        }
        job j;
        j.epoch = epoch;
        j.tokens.assign(ubatch.token, ubatch.token + ubatch.n_tokens);
        j.pos.assign(ubatch.pos, ubatch.pos + ubatch.n_tokens);
        j.submit_hints = (ubatch.n_tokens == 1);
        j.generation   = 1;
        j.off          = pos_off;
        (void) pos0;
        enqueue_or_run(std::move(j));
    }

    void execute_job(const job & j) {
        if (j.epoch != active_epoch.load(std::memory_order_acquire)) {
            return;
        }
        size_t n_sub = 0;
        size_t n_acc = 0;
        bool   hint_fail = false;
        // hints of token t, visits [v0, v1), from the eval output as it stands
        auto submit_range = [&](const llama_shadow_output & so, int32_t t_begin, int32_t t_end, int32_t v0, int32_t v1) {
            if (!((j.submit_hints || j.hint_last) && cache && j.epoch == active_epoch.load(std::memory_order_acquire))) {
                return;
            }
            const int32_t n_vis  = so.n_visits;
            const int32_t n_used = so.n_expert_used;
            const auto & sched   = shadow->schedule_target_slot();
            const int64_t sub_us = ggml_time_us();

            std::vector<llama_moe_hint> batch;
            batch.reserve((size_t) (t_end - t_begin) * (v1 - v0));
            for (int32_t t = t_begin; t < t_end; ++t) {
                for (int32_t v = v0; v < v1; ++v) {
                    const size_t base = ((size_t) t * n_vis + v) * n_used;
                    llama_moe_hint h;
                    h.epoch       = j.epoch;
                    h.pos         = j.pos[t];
                    h.visit       = v;
                    h.target_slot = (int32_t) sched[v];
                    h.generation  = j.generation;
                    h.submit_us   = sub_us;
                    h.ids.assign(so.ids.data() + base, so.ids.data() + base + n_used);
                    if (calib) {
                        // per-visit monotone map, so the descending priority order of the IDs is kept
                        if (!calib->hint_scores(so, t, v, h.scores)) {
                            hint_fail = true;
                            return;
                        }
                    } else {
                        h.scores.assign(so.scores.data() + base, so.scores.data() + base + n_used);
                    }
                    if (!hint_visits.empty() && !hint_visits[v]) {
                        continue;   // LLAMA_SHADOW_HINT_VISITS: not one of the shadow's visits
                    }
                    // once the heads have failed the shadow hints their visits again, at its own generation
                    if (!head_visit.empty() && head_visit[v] && !heads_failed.load(std::memory_order_acquire)) {
                        if (!heads_shadow) {
                            continue;   // LLAMA_SHADOW_HEADS_SHADOW=0: only the head hints this visit
                        }
                        h.generation = j.generation + 1;   // supersedes the head's provisional hint
                    }
                    if (table && v < table->n_passes && table_provisional) {
                        h.generation = j.generation + 1;   // the shadow's hint supersedes the table's
                    } else if (table && v < table->n_passes) {
                        if (!table_union) {
                            continue;   // the table hinted this visit at the sampling hook
                        }
                        const uint8_t * ri = nullptr;
                        const float   * rs = nullptr;
                        table->lookup(j.tokens[t], v, &ri, &rs);
                        std::vector<int32_t> tid;
                        std::vector<float>   tsc;
                        for (int32_t i = 0; i < table->k; ++i) {
                            if (rs[i] >= table_gate) {
                                tid.push_back(ri[i]);
                                tsc.push_back(rs[i]);
                            }
                        }
                        std::vector<int32_t> uid;
                        std::vector<float>   usc;
                        llama_shadow_table::merge_union(tid.data(), tsc.data(), (int32_t) tid.size(),
                                h.ids.data(), h.scores.data(), (int32_t) h.ids.size(), n_used, uid, usc);
                        h.ids        = std::move(uid);
                        h.scores     = std::move(usc);
                        h.generation = j.generation + 1;   // supersedes the table's hint for this visit
                    }
                    batch.push_back(std::move(h));
                }
            }
            n_sub += batch.size();
            n_acc += cache->submit_hints(std::move(batch));
        };

        const int64_t t0 = ggml_time_us();
        int32_t released = 0;   // visits of token 0 already submitted by chunks
        bool ok = false;
        if (taps) {
            taps->set_job_epoch(j.epoch);
        }
        // LLAMA_SHADOW_SLIDE: a slide job starts a new window; every job evaluates at shadow positions pos - off
        if (j.slide) {
            shadow->clear_kv();
            if (!shadow->set_pos_offset(j.off)) {
                worker_failed.store(true, std::memory_order_release);
                return;
            }
        }
        std::vector<llama_pos> spos(j.pos.size());
        for (size_t i = 0; i < j.pos.size(); ++i) {
            spos[i] = j.pos[i] - j.off;
        }
        if (kvb_on) {
            if (j.kvb.empty()) {
                LLAMA_LOG_ERROR("llama_shadow: KV-borrow job at pos %d without a cache snapshot\n", j.pos.empty() ? -1 : (int) j.pos[0]);
                worker_failed.store(true, std::memory_order_release);
                return;
            }
            kvb_link.caches = j.kvb;   // the worker is the link's only reader once linked
        }
        // anchored stage starting at visit v0 released now: latency from its anchors' publish and wait return
        auto stage_latency = [&](int32_t v0) {
            for (size_t s = 0; s < stage_first_visit.size(); ++s) {
                if (stage_first_visit[s] != v0) {
                    continue;
                }
                int64_t pub_us = 0, wait_us = 0;
                for (int32_t a = 0; a < shadow->n_anchor(); ++a) {
                    if (shadow->anchor_first_visit(a) == v0) {
                        pub_us  = std::max(pub_us,  taps->publish_us(a));
                        wait_us = std::max(wait_us, taps->wait_us(a));
                    }
                }
                const int64_t now = ggml_time_us();
                std::lock_guard<std::mutex> lock(mtx);
                stage_from_publish_us[s] += now - pub_us;
                stage_from_wait_us[s]    += now - wait_us;
                stage_n[s]++;
            }
        };
        if (!chunk_ends.empty() && j.submit_hints && j.tokens.size() == 1) {
            const llama_shadow_chunk_callback on_chunk = [&](const llama_shadow_output & so, int32_t v0, int32_t v1) {
                submit_range(so, 0, 1, v0, v1);
                released = v1;
                released_at.store(((int64_t) j.pos[0] << 16) | (int64_t) v1, std::memory_order_release);
                if (taps) {
                    stage_latency(v0);
                }
                const int64_t rel = ggml_time_us() - t0;
                for (size_t c = 0; c < chunk_ends.size(); ++c) {
                    if (chunk_ends[c] == v1) {
                        std::lock_guard<std::mutex> lock(mtx);
                        chunk_release_us_sum[c] += rel;
                        chunk_release_n[c]++;
                    }
                }
            };
            ok = shadow->eval(j.tokens.data(), spos.data(), 1, scratch_out, on_chunk);
        } else {
            ok = shadow->eval(j.tokens.data(), spos.data(), (int32_t) j.tokens.size(), scratch_out);
        }
        const int64_t dt = ggml_time_us() - t0;
        if (!ok) {
            if (j.epoch != active_epoch.load(std::memory_order_acquire)) {
                return;   // abandoned: the sequence was reset or hints disabled while it waited for anchors
            }
            worker_failed.store(true, std::memory_order_release);
            return;
        }
        // the dump has every decoded token's forecasts: a merged job's (0039) too, though only its last are submitted
        if (hint_dump && ((j.submit_hints && j.tokens.size() == 1) || j.hint_last) &&
                j.epoch == active_epoch.load(std::memory_order_acquire)) {
            const int32_t n_vis = scratch_out.n_visits, k = scratch_out.n_expert_used;
            std::vector<float> sc;
            for (int32_t t = 0; t < scratch_out.n_tokens; ++t) {
                std::fwrite(&j.pos[t], sizeof(int32_t), 1, hint_dump);
                for (int32_t v = 0; v < n_vis; ++v) {
                    const size_t base = ((size_t) t * n_vis + v) * k;
                    if (calib) {
                        calib->hint_scores(scratch_out, t, v, sc);
                    } else {
                        sc.assign(scratch_out.scores.data() + base, scratch_out.scores.data() + base + k);
                    }
                    std::fwrite(scratch_out.ids.data() + base, sizeof(int32_t), k, hint_dump);
                    std::fwrite(sc.data(), sizeof(float), k, hint_dump);
                }
            }
        }
        if (j.hint_last) {
            submit_range(scratch_out, scratch_out.n_tokens - 1, scratch_out.n_tokens, 0, scratch_out.n_visits);
        } else if (released < scratch_out.n_visits) {
            if (released > 0) {
                submit_range(scratch_out, 0, 1, released, scratch_out.n_visits);
            } else {
                submit_range(scratch_out, 0, scratch_out.n_tokens, 0, scratch_out.n_visits);
            }
        }
        if (hint_fail) {
            worker_failed.store(true, std::memory_order_release);
            return;
        }

        std::lock_guard<std::mutex> lock(mtx);
        if (j.slide) {
            slides++;
            slide_us += dt;
        } else if (j.hint_last) {
            catchup_tokens += j.tokens.size();
            catchup_us     += dt;
        } else if (!j.submit_hints && j.tokens.size() > 1) {
            prefill_tokens += j.tokens.size();
            prefill_us     += dt;
        } else {
            eval_tokens    += j.tokens.size();
            eval_us        += dt;
        }
        hints_submitted += n_sub;
        hints_accepted  += n_acc;
    }

    // KV-borrow (0028): link a borrow shadow to the target's KV cache, or turn the live shadow off (it cannot run
    // without the link). Called once from the llama_context constructor, after the memory exists.
    void link_kv_borrow(const llama_context * ctx, const llama_model & target, ggml_backend_sched_t target_sched) {
        if (!shadow || shadow->kvb_kv_heads() <= 0 || !active) {
            return;
        }
        try {
            if (target.arch != LLM_ARCH_OPENAI_MOE) {
                throw std::runtime_error(std::string("KV-borrow is defined for gpt-oss targets, got ") + llm_arch_name(target.arch));
            }
            std::string err;
            if (!llama_kvb_link_build(ctx, kvb_link, err)) {
                throw std::runtime_error(err);
            }
            if ((int32_t) kvb_link.layers.size() != shadow->n_visits()) {
                throw std::runtime_error(format("target has %zu layers, the shadow %d", kvb_link.layers.size(), shadow->n_visits()));
            }
            ggml_backend_t be = shadow->compute_backend();
            // LLAMA_SHADOW_CPU (0035): the runner mirrors the target's K/V rows in host memory (a batched readback per
            // eval), so nothing of the target's cache has to be readable by a shadow backend; set_kv_borrow checks what
            // the mirror covers (F16 / F32 K/V, V not transposed, no rotations) and throws otherwise
            const bool on_cpu = shadow->on_cpu_runner();
            for (int32_t il = 0; il < (int32_t) kvb_link.layers.size(); ++il) {
                const auto & L = kvb_link.layers[il];
                if (L.n_head_kv != shadow->kvb_kv_heads() || L.head_dim != shadow->kvb_head_dim()) {
                    throw std::runtime_error(format("layer %d: target K/V %d x %d, the shadow was trained on %d x %d",
                            il, L.n_head_kv, L.head_dim, shadow->kvb_kv_heads(), shadow->kvb_head_dim()));
                }
                if (L.swa != shadow->kvb_sliding(il)) {
                    throw std::runtime_error(format("layer %d: target %s, the shadow was trained on a %s layer", il,
                            L.swa ? "sliding" : "full", shadow->kvb_sliding(il) ? "sliding" : "full"));
                }
                if (on_cpu) {
                    continue;
                }
                for (ggml_tensor * t : { L.k, L.v }) {
                    if (t == nullptr || t->buffer == nullptr ||
                            !ggml_backend_supports_buft(be, ggml_backend_buffer_get_type(t->buffer))) {
                        throw std::runtime_error(format("layer %d: the target's K/V buffer (%s) is not readable by the shadow's backend (%s)",
                                il, t && t->buffer ? ggml_backend_buffer_name(t->buffer) : "none", ggml_backend_name(be)));
                    }
                }
            }
            if (!on_cpu) {
                // the attention op itself must run on the shadow's backend reading the cache view in place (a CUDA build
                // without flash-attention kernels would otherwise copy the cache to the CPU every layer, every token)
                ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * pc = ggml_init(ip);
                const auto & L0 = kvb_link.layers[0];
                const int64_t D = L0.head_dim, G = L0.n_head_kv, H = (int64_t) shadow->kvb_kv_heads() * shadow->kvb_queries();
                ggml_tensor * q  = ggml_new_tensor_3d(pc, GGML_TYPE_F32, D, 1, H);
                ggml_tensor * kv = ggml_permute(pc, ggml_view_3d(pc, L0.k, D, G, 256, ggml_row_size(L0.k->type, D),
                        ggml_row_size(L0.k->type, L0.k->ne[0]), 0), 0, 2, 1, 3);
                ggml_tensor * probe;
                if (!L0.v_trans) {
                    ggml_tensor * vv = ggml_permute(pc, ggml_view_3d(pc, L0.v, D, G, 256, ggml_row_size(L0.v->type, D),
                            ggml_row_size(L0.v->type, L0.v->ne[0]), 0), 0, 2, 1, 3);
                    ggml_tensor * mk = ggml_new_tensor_2d(pc, GGML_TYPE_F16, 256, 1);
                    probe = ggml_flash_attn_ext(pc, q, kv, vv, mk, L0.kq_scale, 0.0f, 0.0f);
                    ggml_tensor * sk = ggml_new_tensor_1d(pc, GGML_TYPE_F32, H);
                    ggml_flash_attn_ext_add_sinks(probe, sk);
                    ggml_prec_set_acc(probe, GGML_PREC_F32);
                } else {
                    probe = ggml_mul_mat(pc, kv, q);
                }
                const bool ok = ggml_backend_supports_op(be, probe);
                ggml_free(pc);
                if (!ok) {
                    throw std::runtime_error(format("the shadow's backend (%s) cannot run the borrow's %s on the target's %s cache",
                            ggml_backend_name(be), L0.v_trans ? "mul_mat" : "flash attention", ggml_type_name(L0.k->type)));
                }
                for (const auto & L : kvb_link.layers) {
                    for (ggml_tensor * t : { L.k_rot, L.v_rot, L.rope.factors }) {
                        if (t && (!t->buffer || !ggml_backend_supports_buft(be, ggml_backend_buffer_get_type(t->buffer)))) {
                            throw std::runtime_error("a rotation or rope-factor tensor of the target is not readable by the shadow's backend");
                        }
                    }
                }
            }
            if (shadow->kvb_window() != kvb_link.n_swa) {
                throw std::runtime_error(format("target sliding window %d, the shadow was trained on %d", kvb_link.n_swa, shadow->kvb_window()));
            }
            if (slide_w > 0) {
                // a slide re-prefill can need cells the SWA ring has already dropped: untested, refused
                throw std::runtime_error("LLAMA_SHADOW_SLIDE is not supported with KV-borrow");
            }
            (void) target_sched;
            kvb_ctx   = ctx;
            kvb_on    = true;
            kvb_async = prefill_async && on_cpu && !sync_mode;
            shadow->set_kv_borrow(&kvb_link);
            LLAMA_LOG_INFO("llama_shadow: KV-borrow linked (G = %d, D = %d, r = %d, window = %d%s): %s\n",
                    shadow->kvb_kv_heads(), shadow->kvb_head_dim(), shadow->kvb_queries(), shadow->kvb_window(),
                    on_cpu ? ", host mirror" : "", kvb_link.desc.c_str());
        } catch (const std::exception & e) {
            LLAMA_LOG_WARN("llama_shadow: KV-borrow link failed (%s)\n", e.what());
            disable("KV-borrow shadow without a readable target KV cache");
        }
    }

    // KV-borrow: the cells as they stand now (main thread)
    void kvb_snapshot(job & j) {
        if (kvb_on) {
            llama_kvb_snapshot(kvb_ctx, j.kvb);
            kvb_snapshots++;
        }
    }

    // 0039 (main thread): copy the rows below p_end the job's snapshot admits into the runner's mirror
    bool kvb_premirror(job & j, llama_pos p_end) {
        if (!kvb_async || j.kvb.empty() || !shadow->kvb_mirror(j.kvb, p_end)) {
            return false;
        }
        j.kvb_mirrored = true;
        async_premirrors++;
        return true;
    }

    // KV-borrow (main thread, right after the target queued a ubatch): release the jobs of that ubatch, then wait for
    // them, so the next target ubatch cannot reuse a sliding-window cell they read
    // KV-borrow (main thread, before the target computes a ubatch starting at p0): wait until no job for a position < p0
    // is queued or running (see kvb_on)
    void kvb_wait_older(llama_pos p0) {
        if (!kvb_on || sync_mode) {
            return;
        }
        auto older = [&]() {
            if (kvb_running_pos >= 0 && kvb_running_pos < p0) {
                return true;
            }
            for (const auto & q : pending_jobs) {
                if (!q.kvb_mirrored && !q.pos.empty() && q.pos.front() < p0) {
                    return true;
                }
            }
            return false;
        };
        std::unique_lock<std::mutex> lock(mtx);
        if (!older()) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        cv_idle.wait(lock, [&]() { return !older(); });
        kvb_order_waits++;
        kvb_order_wait_us += ggml_time_us() - t0;
    }

    // KV-borrow: llama_shadow_quiesce, before the caller mutates the target's memory
    void kvb_quiesce() {
        if (kvb_on) {
            wait_worker_idle();
        }
    }

    void after_ubatch() {
        if (!kvb_on || kvb_deferred.empty()) {
            kvb_deferred.clear();
            return;
        }
        const int64_t t0 = ggml_time_us();
        ggml_backend_sched_synchronize(kvb_ctx->get_sched());   // the ubatch's K/V are in the cache
        std::vector<job> jobs;
        jobs.swap(kvb_deferred);
        bool hold = !kvb_async;
        for (auto & j : jobs) {
            kvb_snapshot(j);
            kvb_deferred_jobs++;
            if (kvb_async && !(!j.pos.empty() && kvb_premirror(j, j.pos.back() + 1))) {
                hold = true;   // not mirrored: the job reads the cache itself, as before
            }
            enqueue_or_run(std::move(j));
        }
        if (hold) {
            wait_worker_idle();
        }
        kvb_wait_us += ggml_time_us() - t0;
    }

    // LLAMA_SHADOW_HEADS: load, check against the shadow and its taps, put the weights on the shadow's device
    void setup_heads(const std::string & list, bool shadow_at_head_visits) {
        if (!taps) {
            throw std::runtime_error("LLAMA_SHADOW_HEADS needs anchor taps (a re-anchored shadow and LLAMA_SHADOW_ANCHORS=1)");
        }
        ggml_backend_dev_t hdev = shadow ? ggml_backend_get_device(shadow->compute_backend()) : headless_dev;
        head_visit.assign(n_visits_all(), 0);
        std::vector<std::unique_ptr<llama_shadow_heads>> loaded;
        size_t p = 0;
        while (p <= list.size()) {
            size_t q = list.find(',', p);
            if (q == std::string::npos) {
                q = list.size();
            }
            const std::string path = list.substr(p, q - p);
            p = q + 1;
            if (path.empty()) {
                continue;
            }
            auto set = llama_shadow_heads::load(path);
            if (!shadow) {
                if (set->version != 3 || set->n_expert != headless_n_expert || set->width != headless_width) {
                    throw std::runtime_error(format("heads %s: heads only needs a version-3 sidecar with n_expert %d and width %d (it has version %d, %d, %d)",
                            path.c_str(), headless_n_expert, headless_width, set->version, set->n_expert, set->width));
                }
            } else if (set->version == 3) {
                throw std::runtime_error("heads " + path + ": a version-3 (gpt-oss) sidecar runs without a shadow (unset LLAMA_SHADOW_GGUF)");
            } else if (set->n_expert != shadow->n_expert() || set->top_k != shadow->n_expert_used() ||
                    set->anchor_dim != shadow->anchor_dim()) {
                throw std::runtime_error(format("heads %s: n_expert %d, top_k %d, anchor_dim %d do not match the shadow's %d, %d, %d",
                        path.c_str(), set->n_expert, set->top_k, set->anchor_dim, shadow->n_expert(),
                        shadow->n_expert_used(), shadow->anchor_dim()));
            }
            if (!set->heads.empty() && !set->init_device(hdev)) {
                throw std::runtime_error("heads " + path + ": the shadow's device has no fused head kernel");
            }
            loaded.push_back(std::move(set));
        }
        // owned by the controller before anything points into them (head_ref::set, the taps' extra anchors)
        const size_t base = head_sets.size();
        for (auto & set : loaded) {
            head_sets.push_back(std::move(set));
        }
        loaded.clear();
        // 0021: taps the sidecars declare for anchors past the shadow's (A3 / B3 for UA-288), in index order, no gaps;
        // the same anchor in two sidecars must be the same tap byte for byte (the first is used)
        {
            std::map<int32_t, std::pair<llama_shadow_heads *, int32_t>> declared;
            for (size_t i = base; i < head_sets.size(); ++i) {
                const auto & set = head_sets[i];
                for (int32_t t = 0; t < (int32_t) set->taps.size(); ++t) {
                    const auto & tp = set->taps[t];
                    if (tp.anchor < n_anchor_shadow()) {
                        LLAMA_LOG_INFO("llama_shadow: %s declares a tap of %s, which the shadow taps itself: the shadow's is used\n",
                                set->path.c_str(), tp.name.c_str());
                        continue;
                    }
                    auto it = declared.find(tp.anchor);
                    if (it == declared.end()) {
                        declared[tp.anchor] = { set.get(), t };
                    } else if (!llama_shadow_heads::same_tap(it->second.first->taps[it->second.second], tp)) {
                        throw std::runtime_error(format("heads %s: tap %s differs from the one in %s",
                                set->path.c_str(), tp.name.c_str(), it->second.first->path.c_str()));
                    }
                }
            }
            for (const auto & [j, src] : declared) {
                if (j != taps->n_anchors()) {
                    throw std::runtime_error(format("heads: tap of anchor %d leaves a gap after the %d tapped anchors", j, taps->n_anchors()));
                }
                const auto & tp = src.first->taps[src.second];
                const int32_t expect = shadow ? shadow->anchor_tap_visit(j) : tp.visit;   // heads only: the sidecar's layer
                if (tp.visit != expect) {
                    throw std::runtime_error(format("heads %s: tap %s is declared at visit %d, the target's layout puts anchor %d at visit %d",
                            src.first->path.c_str(), tp.name.c_str(), tp.visit, j, expect));
                }
                if (!src.first->init_taps(hdev, taps->rows) || !taps->add_extra(j, tp.visit, src.first, src.second)) {
                    throw std::runtime_error(format("heads %s: cannot set up the tap of %s", src.first->path.c_str(), tp.name.c_str()));
                }
                LLAMA_LOG_INFO("llama_shadow: extra tap %s (anchor %d, target visit %d, store rows %u) from %s (%s)\n",
                        tp.name.c_str(), j, tp.visit, taps->rows, src.first->path.c_str(), tp.source.c_str());
            }
        }
        for (size_t i = base; i < head_sets.size(); ++i) {
            const auto & set = head_sets[i];
            // validate every head of this sidecar into a local list first; the controller's heads only ever point
            // into sidecars head_sets already owns (a throw here must not leave dangling head_ref::set pointers)
            std::vector<head_ref> staged;
            std::vector<uint8_t>  visit_mark = head_visit;
            for (int32_t h = 0; h < (int32_t) set->heads.size(); ++h) {
                const auto & hd = set->heads[h];
                for (int32_t a : hd.input_anchor) {
                    if (a >= taps->n_anchors()) {
                        throw std::runtime_error(format("head %s reads anchor %d, the target taps %d (the shadow %d, sidecars %d)",
                                hd.name.c_str(), a, taps->n_anchors(), n_anchor_shadow(), taps->n_anchors() - n_anchor_shadow()));
                    }
                }
                if (hd.fire_anchor >= taps->n_anchors()) {
                    throw std::runtime_error("head " + hd.name + " fires after an anchor the target does not tap");
                }
                head_ref r;
                r.set         = set.get();
                r.h           = h;
                r.fire_anchor = hd.fire_anchor;
                r.fire_visit  = taps->visits[hd.fire_anchor];
                for (int32_t v : hd.visits) {
                    if (v <= r.fire_visit || v >= n_visits_all() || visit_mark[v]) {
                        throw std::runtime_error(format("head %s: visit %d is not after its firing visit %d, out of range, or hinted twice",
                                hd.name.c_str(), v, r.fire_visit));
                    }
                    visit_mark[v] = 1;
                }
                staged.push_back(r);
            }
            heads.insert(heads.end(), staged.begin(), staged.end());
            head_visit = std::move(visit_mark);
        }
        if (heads.empty()) {
            if (taps->n_anchors() > n_anchor_shadow()) {
                LLAMA_LOG_INFO("llama_shadow: heads = 0 (taps-only sidecars: %d extra taps, no head thread)\n",
                        taps->n_anchors() - n_anchor_shadow());
                return;
            }
            throw std::runtime_error("LLAMA_SHADOW_HEADS names no heads");
        }
        std::stable_sort(heads.begin(), heads.end(), [](const head_ref & a, const head_ref & b) { return a.fire_visit < b.fire_visit; });
        heads_shadow = shadow_at_head_visits;
        head_backend = ggml_backend_dev_init(hdev, nullptr);
        if (!head_backend) {
            throw std::runtime_error("LLAMA_SHADOW_HEADS: cannot create the heads' backend");
        }
        if (const char * dump = getenv("LLAMA_SHADOW_HEADS_DUMP"); dump && *dump) {
            head_dump = std::fopen(dump, "wb");
            if (!head_dump) {
                throw std::runtime_error(std::string("cannot open LLAMA_SHADOW_HEADS_DUMP ") + dump);
            }
            // SHH1, int32 top-k; then per head eval and visit: int32 pos, visit, k IDs, k sigmoid scores, k calibrated P
            const int32_t k = shadow ? shadow->n_expert_used() : heads.front().set->top_k;
            std::fwrite("SHH1", 1, 4, head_dump);
            std::fwrite(&k, sizeof(int32_t), 1, head_dump);
        }
        for (const auto & r : heads) {
            const auto & hd = r.set->heads[r.h];
            std::string in, vis;
            for (size_t i = 0; i < hd.inputs.size(); ++i) {
                in += (i ? "," : "") + hd.inputs[i];
            }
            for (size_t i = 0; i < hd.visits.size(); ++i) {
                vis += (i ? "," : "") + std::to_string(hd.visits[i]);
            }
            LLAMA_LOG_INFO("llama_shadow: head %s (%s): inputs %s -> visits %s, fires after %s (tap visit %d), d_in %d, hidden %d, %s, gate P > %.4f, %s\n",
                    hd.name.c_str(), r.set->path.c_str(), in.c_str(), vis.c_str(), hd.fire_after.c_str(), r.fire_visit,
                    hd.d_in, hd.hidden, hd.w_f16 ? "F16" : "F32", hd.gate, hd.source.c_str());
        }
        LLAMA_LOG_INFO("llama_shadow: heads = %zu (generation 1; the shadow's hints at head visits: %s), own stream on %s\n",
                heads.size(), heads_shadow ? "generation 2, supersede" : "dropped (LLAMA_SHADOW_HEADS_SHADOW=0)",
                ggml_backend_dev_name(hdev));
    }

    // head thread: per decoded token, each head in firing order: wait for its anchor, run, submit generation-1 hints
    void head_loop() {
        std::vector<ggml_tensor *> stores;
        for (int32_t j = 0; j < taps->n_anchors(); ++j) {
            stores.push_back(taps->store(j));   // the shadow's stores, then the sidecars' extra taps (0021)
        }
        const auto & sched = sched_slots();
        llama_shadow_head_result res;
        auto set_idle = [&]() {
            {
                std::lock_guard<std::mutex> lock(head_mtx);
                head_busy = false;
            }
            head_cv_idle.notify_all();
        };
        while (true) {
            head_job hj;
            {
                std::unique_lock<std::mutex> lock(head_mtx);
                head_cv.wait(lock, [&]() { return head_stop || !head_jobs.empty(); });
                if (head_stop) {
                    return;
                }
                hj = head_jobs.front();
                head_jobs.pop_front();
                head_busy = true;
            }
            for (auto & r : heads) {
                if (hj.epoch != active_epoch.load(std::memory_order_acquire)) {
                    break;
                }
                const int64_t t0 = ggml_time_us();
                int64_t pub = 0;   // the publish this wait woke on (not a later token's)
                if (!taps->wait_head(r.fire_anchor, hj.epoch, hj.pos + 1, head_backend, &pub)) {
                    std::lock_guard<std::mutex> lock(head_mtx);
                    r.wait_fails++;
                    r.wait_us += ggml_time_us() - t0;
                    break;   // epoch changed, stopped or timed out: this token's later heads too
                }
                const int64_t t1 = ggml_time_us();
                // launch queues behind the tap's device event; finish waits on a blocking-sync event (no core spin)
                if (!r.set->launch(r.h, head_backend, stores, hj.pos) || !r.set->finish(r.h, head_backend, res)) {
                    heads_failed.store(true, std::memory_order_release);
                    LLAMA_LOG_WARN("llama_shadow: head %s failed at pos %d; early-anchor heads off, the shadow continues\n",
                            r.set->heads[r.h].name.c_str(), (int) hj.pos);
                    set_idle();
                    return;
                }
                const int64_t t_done = ggml_time_us();
                const bool live = hj.epoch == active_epoch.load(std::memory_order_acquire);
                const auto & hd = r.set->heads[r.h];
                const int32_t k = res.k;
                std::vector<llama_moe_hint> batch;
                size_t n_hints = 0;
                for (int32_t a = 0; a < res.n_visits; ++a) {
                    llama_moe_hint h;
                    h.epoch       = hj.epoch;
                    h.pos         = hj.pos;
                    h.visit       = hd.visits[a];
                    h.target_slot = (int32_t) sched[h.visit];
                    h.generation  = 1;
                    h.submit_us   = t_done;
                    for (int32_t q = 0; q < k; ++q) {
                        if ((double) res.p[(size_t) a * k + q] > hd.gate) {
                            h.ids.push_back(res.ids[(size_t) a * k + q]);
                            h.scores.push_back(res.p[(size_t) a * k + q]);
                        }
                    }
                    if (head_dump && live) {   // a stale epoch's predictions are not dumped
                        const int32_t rec[2] = { (int32_t) hj.pos, h.visit };
                        std::fwrite(rec, sizeof(int32_t), 2, head_dump);
                        std::fwrite(res.ids.data() + (size_t) a * k, sizeof(int32_t), k, head_dump);
                        std::fwrite(res.raw.data() + (size_t) a * k, sizeof(float), k, head_dump);
                        std::fwrite(res.p.data() + (size_t) a * k, sizeof(float), k, head_dump);
                    }
                    if (!h.ids.empty()) {   // nothing confident: leave the visit to the shadow
                        n_hints += h.ids.size();
                        batch.push_back(std::move(h));
                    }
                }
                const size_t n_vis = batch.size();
                size_t acc = 0;
                if (!batch.empty() && cache && live) {
                    acc = cache->submit_hints(std::move(batch));
                }
                const int64_t t2 = ggml_time_us();
                std::lock_guard<std::mutex> lock(head_mtx);
                r.evals++;
                r.hints           += n_hints;
                r.visits_hinted   += n_vis;
                r.accepted        += acc;
                r.wait_us         += t1 - t0;
                r.run_us          += t2 - t1;   // device wait on the tap + kernel + readback + submit
                r.from_publish_us += pub > 0 && pub <= t2 ? t2 - pub : 0;
            }
            set_idle();
        }
    }

    void worker_loop() {
        while (true) {
            job j;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&]() { return stop_worker || !pending_jobs.empty(); });
                if (stop_worker && pending_jobs.empty()) {
                    return;
                }
                j = std::move(pending_jobs.front());
                pending_jobs.pop_front();
                worker_busy = true;
                kvb_running_pos = j.pos.empty() || j.kvb_mirrored ? -1 : j.pos.front();
            }

            execute_job(j);

            {
                std::lock_guard<std::mutex> lock(mtx);
                worker_busy = false;
                kvb_running_pos = -1;
                if (pending_jobs.empty() || kvb_on) {
                    cv_idle.notify_all();   // KV-borrow: kvb_wait_older waits for one job, not for idle
                }
            }
        }
    }

    void log_stats() const {
        stats_logged = true;
        size_t pf_tok = 0, ev_tok = 0, h_sub = 0, h_acc = 0, b_drop = 0, resets = 0;
        int64_t pf_us = 0, ev_us = 0;
        {
            std::lock_guard<std::mutex> lock(mtx);
            pf_tok = prefill_tokens;
            pf_us  = prefill_us;
            ev_tok = eval_tokens;
            ev_us  = eval_us;
            h_sub  = hints_submitted;
            h_acc  = hints_accepted;
            b_drop = behind_drops;
            resets = epoch_resets;
        }
        const double w_mib = shadow ? shadow->vram_weights_bytes() / (1024.0 * 1024.0) : 0.0;
        const double k_mib = shadow ? shadow->vram_kv_bytes()      / (1024.0 * 1024.0) : 0.0;
        const double c_mib = shadow ? shadow->vram_compute_bytes() / (1024.0 * 1024.0) : 0.0;
        const double ev_ms_per_tok = ev_tok > 0 ? (ev_us / 1000.0) / ev_tok : 0.0;
        const double hook_ms_per_call = hook_calls > 0 ? (hook_overhead_us / 1000.0) / hook_calls : 0.0;
        if (kvb_on) {
            LLAMA_LOG_INFO("llama_shadow: KV-borrow: snapshots = %zu, deferred (ubatch) jobs = %zu, main thread waited %.2f ms for them\n",
                    kvb_snapshots, kvb_deferred_jobs, kvb_wait_us / 1000.0);
            LLAMA_LOG_INFO("llama_shadow: KV-borrow: target ubatches that waited for an older borrow job = %zu (%.2f ms in all)\n",
                    kvb_order_waits, kvb_order_wait_us / 1000.0);
            size_t cu_tok = 0;
            int64_t cu_us = 0;
            {
                std::lock_guard<std::mutex> lock(mtx);
                cu_tok = catchup_tokens;
                cu_us  = catchup_us;
            }
            LLAMA_LOG_INFO("llama_shadow: KV-borrow: prefill async = %d, jobs mirrored on the main thread = %zu, sampled tokens merged = %zu, catch-up evals = %zu tokens in %.2f ms\n",
                    kvb_async ? 1 : 0, async_premirrors, async_merged, cu_tok, cu_us / 1000.0);
        }
        if (shadow && shadow->on_cpu_runner()) {
            LLAMA_LOG_INFO("llama_shadow: cpu runner: %s\n", shadow->cpu_runner_summary().c_str());
        }
        LLAMA_LOG_INFO("llama_shadow: summary: mode=%s, discard=%d, active=%d%s%s, vram=%.2f MiB (w=%.2f kv=%.2f cmp=%.2f)\n",
                sync_mode ? "blocking" : "async",
                discard_hints ? 1 : 0,
                active ? 1 : 0,
                disable_reason.empty() ? "" : " disable_reason=",
                disable_reason.c_str(),
                w_mib + k_mib + c_mib, w_mib, k_mib, c_mib);
        LLAMA_LOG_INFO("llama_shadow: timing: prefill = %.2f ms / %zu tokens, decode_eval = %.2f ms / %zu tokens (%.3f ms/tok), sampling_hook_exposed = %.3f ms / %zu calls (%.4f ms/call), hints_submitted = %zu, accepted = %zu, behind_drops = %zu, resets = %zu\n",
                pf_us / 1000.0, pf_tok,
                ev_us / 1000.0, ev_tok, ev_ms_per_tok,
                hook_overhead_us / 1000.0, hook_calls, hook_ms_per_call,
                h_sub, h_acc, b_drop, resets);
        if (slide_w > 0) {
            size_t n_sl = 0;
            int64_t sl_us = 0;
            {
                std::lock_guard<std::mutex> lock(mtx);
                n_sl  = slides;
                sl_us = slide_us;
            }
            LLAMA_LOG_INFO("llama_shadow: slides = %zu (window %d, re-prefill %.2f ms in all, %.2f ms each), last offset = %d\n",
                    n_sl, slide_w, sl_us / 1000.0, n_sl ? sl_us / 1000.0 / n_sl : 0.0, (int) pos_off);
        }
        if (table) {
            LLAMA_LOG_INFO("llama_shadow: table: %zu sampled tokens (%zu in the table, the rest global fallback), %zu table hints accepted, mode = %s, pump = %d (%zu hints issued at the sampling hook)\n",
                    table_tokens, table_seen, table_hints, table_provisional ? "provisional" : table_union ? "union" : "replace",
                    table_pump ? 1 : 0, table_pumped);
        }
        if (prepump) {
            LLAMA_LOG_INFO("llama_shadow: prepump: calls = %zu, prefetches issued = %zu (%.2f per call), released visits at the call = %.2f, main thread = %.4f ms per call\n",
                    prepump_calls, prepump_issued, prepump_calls ? (double) prepump_issued / prepump_calls : 0.0,
                    prepump_calls ? (double) prepump_ready / prepump_calls : 0.0,
                    prepump_calls ? prepump_us / 1000.0 / prepump_calls : 0.0);
        }
        if (!chunk_ends.empty()) {
            std::string rel;
            {
                std::lock_guard<std::mutex> lock(mtx);
                for (size_t c = 0; c < chunk_ends.size(); ++c) {
                    char buf[48];
                    snprintf(buf, sizeof(buf), "%s%d:%.3f", c ? "," : "", chunk_ends[c],
                            chunk_release_n[c] ? chunk_release_us_sum[c] / 1000.0 / chunk_release_n[c] : -1.0);
                    rel += buf;
                }
            }
            LLAMA_LOG_INFO("llama_shadow: chunk_release_ms_after_eval_start (end_visit:ms) = %s\n", rel.c_str());
        }
        {
            // overhead: the shadow's step (eval wall, worker thread) against the target's token interval; the share is
            // how much of each token the shadow is running beside the target (not GPU time: the GPUs are shared)
            const double tok_ms  = token_intervals ? token_interval_us / 1000.0 / token_intervals : 0.0;
            const double step_ms = ev_tok > 0 ? ev_us / 1000.0 / ev_tok : 0.0;
            LLAMA_LOG_INFO("llama_shadow: overhead: target token interval = %.3f ms (%zu tokens), shadow step = %.3f ms, step/interval = %.3f, lean = %d, fused = %d, chunks = %zu\n",
                    tok_ms, token_intervals, step_ms, tok_ms > 0 ? step_ms / tok_ms : 0.0, lean ? 1 : 0, fused ? 1 : 0, chunk_ends.size());
            if (skip_eval) {
                LLAMA_LOG_INFO("llama_shadow: skip_eval: %zu shadow jobs skipped (heads only)\n", skipped_jobs);
            }
        }
        if (taps) {
            const auto t = taps->total();
            LLAMA_LOG_INFO("llama_shadow: anchors: published = %llu, waits = %llu (ready %llu, stale %llu, failed %llu), worker_blocked = %.3f ms total (%.4f ms/wait), ready_slack = %.4f ms/wait, foreign_device = %llu\n",
                    (unsigned long long) t.published, (unsigned long long) t.waits, (unsigned long long) t.waits_ready,
                    (unsigned long long) t.waits_stale, (unsigned long long) t.waits_fail,
                    t.block_us / 1000.0, t.waits ? t.block_us / 1000.0 / t.waits : 0.0,
                    t.waits_ready ? t.slack_us / 1000.0 / t.waits_ready : 0.0, (unsigned long long) t.foreign);
            std::string per, stages;
            {
                std::lock_guard<std::mutex> lock(mtx);
                for (size_t s = 0; s < stage_first_visit.size(); ++s) {
                    stages += format("%s%d:%.3f/%.3f", s ? "," : "", stage_first_visit[s],
                            stage_n[s] ? stage_from_publish_us[s] / 1000.0 / stage_n[s] : -1.0,
                            stage_n[s] ? stage_from_wait_us[s] / 1000.0 / stage_n[s] : -1.0);
                }
            }
            for (size_t a = 0; a < (size_t) taps->n_shadow && a < taps->st.size(); ++a) {
                const auto s = taps->st[a];
                per += format("%s%zu:%llu/%.4f", a ? "," : "", a, (unsigned long long) s.waits,
                        s.waits ? s.block_us / 1000.0 / s.waits : 0.0);
            }
            LLAMA_LOG_INFO("llama_shadow: anchor_blocked_ms_per_wait (anchor:waits/ms) = %s\n", per.c_str());
            LLAMA_LOG_INFO("llama_shadow: anchored_stage_release_ms (first_visit:after_publish/after_wait) = %s\n", stages.c_str());
            if (taps->n_anchors() > taps->n_shadow) {
                std::string ex;
                for (int32_t a = taps->n_shadow; a < taps->n_anchors(); ++a) {
                    const auto s = taps->st[a];
                    const auto h = taps->head_st[a];
                    ex += format("%s%d@visit%d:published=%llu,head_waits=%llu(ready %llu, failed %llu, %.4f ms/wait),foreign=%llu", ex.empty() ? "" : "; ",
                            a, taps->visits[a], (unsigned long long) s.published, (unsigned long long) h.waits,
                            (unsigned long long) h.waits_ready, (unsigned long long) h.waits_fail,
                            h.waits ? h.block_us / 1000.0 / h.waits : 0.0, (unsigned long long) s.foreign);
                }
                LLAMA_LOG_INFO("llama_shadow: extra taps = %d: %s\n", taps->n_anchors() - taps->n_shadow, ex.c_str());
            }
        }
        if (!heads.empty()) {
            std::lock_guard<std::mutex> lock(head_mtx);
            LLAMA_LOG_INFO("llama_shadow: heads: failed = %d, jobs dropped (behind) = %zu, shadow at head visits = %s\n",
                    heads_failed.load() ? 1 : 0, head_drops, heads_shadow ? "gen2" : "off");
            for (const auto & r : heads) {
                const auto & hd = r.set->heads[r.h];
                const double n = r.evals ? (double) r.evals : 1.0;
                LLAMA_LOG_INFO("llama_shadow: head %s: evals = %zu, wait_fails = %zu, hints = %.3f/eval over %.3f visits/eval, accepted = %zu, wait = %.4f ms/eval, run = %.4f ms/eval, publish_to_submit = %.4f ms/eval\n",
                        hd.name.c_str(), r.evals, r.wait_fails, r.hints / n, r.visits_hinted / n, r.accepted,
                        r.wait_us / 1000.0 / n, r.run_us / 1000.0 / n, r.from_publish_us / 1000.0 / n);
            }
        }
    }
};

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            // LLAMA_TARGET_STREAM_PRIO=high|<int>: the target's GPU streams at a higher priority than the live shadow's
            // (CUDA's default priority is already its lowest, so only raising the target separates them)
            const char * tprio = getenv("LLAMA_TARGET_STREAM_PRIO");
            const std::string tparams = tprio && *tprio ? std::string("stream_priority=") + tprio : std::string();
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, tparams.empty() ? nullptr : tparams.c_str());
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (moe_cache) {
            shadow_ctrl = shadow_controller::try_create(model, cparams, moe_cache.get());
            if (shadow_ctrl) {
                shadow_ctrl->link_kv_borrow(this, model, sched.get());
            }
            if (shadow_ctrl && shadow_ctrl->taps) {
                sched_reserve();   // the decode graphs now carry the anchor taps
            }
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // stop and join any live shadow worker before synchronizing or freeing moe_cache
    shadow_ctrl.reset();

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        if (shadow_ctrl) {
            shadow_ctrl->kvb_quiesce();   // KV-borrow: the update moves or rewrites cells a shadow job may read
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (shadow_ctrl) {
        shadow_ctrl->before_compute(res, ubatch, sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    }

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        if (shadow_ctrl) {
            const auto info = shadow_ctrl->on_ubatch(ubatch);
            if (moe_cache) {
                moe_cache->set_ubatch_info(info);
            }
        } else if (moe_cache) {
            llama_moe_cache_ubatch_info info;
            info.n_tokens = (int32_t) ubatch.n_tokens;
            info.n_seqs   = (int32_t) ubatch.n_seqs;
            if (ubatch.n_tokens == 1 && ubatch.n_seqs == 1 && ubatch.n_seq_id && ubatch.seq_id && ubatch.pos &&
                    ubatch.n_seq_id[0] == 1 && ubatch.seq_id[0][0] == 0 && ubatch.pos[0] >= 0) {
                info.seq_id        = 0;
                info.pos           = ubatch.pos[0];
                info.single_decode = true;
            }
            moe_cache->set_ubatch_info(info);
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (res && shadow_ctrl) {
            shadow_ctrl->after_ubatch();   // KV-borrow: this ubatch's own shadow jobs, now that its K/V exist
        }

        if (!res) {
            if (shadow_ctrl) {
                shadow_ctrl->kvb_deferred.clear();
                shadow_ctrl->disable("target decode failed or aborted");
            }
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.anchor_taps =*/ shadow_ctrl ? shadow_ctrl->taps_for(ubatch) : nullptr,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    if (shadow_ctrl) {
        shadow_ctrl->kvb_quiesce();   // KV-borrow: the restore overwrites the cache
        shadow_ctrl->disable("state_set_data restored context state");
    }
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    if (shadow_ctrl) {
        shadow_ctrl->kvb_quiesce();   // KV-borrow: the restore overwrites the cache
        shadow_ctrl->disable("state_seq_set_data restored sequence state");
    }
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (shadow_ctrl) {
        shadow_ctrl->kvb_quiesce();   // KV-borrow: the restore overwrites the cache
        shadow_ctrl->disable("state_load_file restored session state");
    }
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (shadow_ctrl) {
        shadow_ctrl->kvb_quiesce();   // KV-borrow: the restore overwrites the cache
        shadow_ctrl->disable("state_seq_load_file restored sequence state");
    }
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
    llama_moe_cache_print_stats(ctx);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

void llama_context::shadow_notify_sampled(llama_token token, llama_pos pos, llama_seq_id seq_id) {
    if (shadow_ctrl) {
        shadow_ctrl->on_sampled_token(token, pos, seq_id);
    }
}

void llama_context::shadow_quiesce() {
    if (shadow_ctrl) {
        shadow_ctrl->kvb_quiesce();
    }
}

void llama_context::log_moe_cache_stats() const {
    if (shadow_ctrl) {
        shadow_ctrl->log_stats();
    }
    if (moe_cache) {
        moe_cache->log_stats();
    }
}

void llama_shadow_notify_sampled(
        struct llama_context * ctx,
                 llama_token   token,
                   llama_pos   pos,
                llama_seq_id   seq_id) {
    if (ctx) {
        ctx->shadow_notify_sampled(token, pos, seq_id);
    }
}

void llama_shadow_quiesce(struct llama_context * ctx) {
    if (ctx) {
        ctx->shadow_quiesce();
    }
}

void llama_moe_cache_print_stats(const struct llama_context * ctx) {
    if (ctx) {
        ctx->log_moe_cache_stats();
    }
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
