#pragma once

// LLAMA_MOE_CACHE_CLOCK (default off): a GPU- and CPU-time record of the MoE cache's lookups and prefetch uploads, to
// measure the copy stalls and host overheads that the hit / miss counters cannot see (a hit on a prefetch whose upload
// has not finished is counted as a hit, but the compute stream still waits for it).
//
// GPU marks are CUDA timing events, each recorded once on a stream; nothing is read back until the end of the run, when
// all marks are resolved against the first one (cudaEventElapsedTime) and summed per visit. Per lookup (copy()):
//   R  = the compute stream reaches the lookup, before the selected experts are read back: the router's output is ready
//   L  = after the CPU synchronized the compute stream for that readback (the stream is idle, so L is also the CPU time
//        of the lookup, and maps CPU times onto the GPU clock)
//   go = the compute stream passes the lookup's dependencies: its waits on prefetched batches, the demand uploads of its
//        misses and the slot map upload
//   moe start ~ max(go, L + CPU time from the readback's return to copy()'s return): the expert kernels are queued by
//        the scheduler only after copy() returns, so CPU work in copy() (planning, uploads, issuing prefetches) can idle
//        the GPU even with nothing to wait for
//   stall = go - L ; wait_stall = max(0, last done of the batches it joined - L) ; router_to_moe = moe start - R
// CPU sections of copy() (ggml_time_us): readback (get + synchronize), plan (including the joins' event waits and
// slot-reuse syncs), demand upload calls, slot map upload call, issuing prefetches (and, within it, event creation,
// upload calls and event records), and the whole of copy() after the readback.
// Per prefetch batch (one upload, one target visit): done = its upload finished on the prefetch stream (and start =
// the stream began it, with LLAMA_MOE_CACHE_CLOCK=2), the CPU issue time, and the lookup that joined it, if any, with
// whether its upload had finished just before the join's wait (cudaEventQuery).
//
// LLAMA_MOE_CACHE_CLOCK_DUMP=<path> writes every record as CSV (see finish) for a wall-clock cache simulator.
// LLAMA_MOE_CACHE_CLOCK_MARKS=<n> (default 131072) timing events, created when the clock starts; recording stops (and
// the log says so) when they run out.

#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "llama.h"

// timing marks on streams; CUDA events in the engine, a fake in llama-shadow-cache-test
struct LLAMA_API llama_moe_clock_timer {
    virtual ~llama_moe_clock_timer() = default;
    // record a new mark on the stream, -1 if none is left
    virtual int32_t mark(ggml_backend_t stream) = 0;
    // 1 if the mark has completed, 0 if not yet, -1 if unknown
    virtual int     query(int32_t m) = 0;
    // to - from in ms, once both have completed
    virtual bool    elapsed_ms(int32_t from, int32_t to, double & ms) = 0;
    virtual size_t  capacity() const = 0;
};

// CUDA timing events of device dev (ggml_backend_cuda_event_new_timing / _query / _elapsed_ms, ggml-cuda-clock.h);
// nullptr if dev is not a CUDA device or the backend lacks them
LLAMA_API std::unique_ptr<llama_moe_clock_timer> llama_moe_clock_cuda_timer(ggml_backend_dev_t dev, size_t capacity);

// CPU time of the sections of one lookup's copy(), in us
struct llama_moe_clock_cpu {
    int64_t readback      = 0; // get the selected experts + synchronize the compute stream
    int64_t plan          = 0; // plan(), including the joins' event waits and slot-reuse syncs
    int64_t reuse_sync    = 0; // of which: CPU syncs on a prefetch upload whose reserved slot a demand miss takes
    int64_t demand_upload = 0; // the demand misses' upload calls
    int64_t slot_map      = 0; // the slot map upload call (pageable host memory)
    int64_t issue         = 0; // issuing prefetches (issue_prefetch / issue_live_prefetch)
    int64_t issue_event   = 0; // of which: creating / taking events
    int64_t issue_upload  = 0; // of which: upload calls
    int64_t issue_record  = 0; // of which: event records (and the cross-device ready wait)
    int64_t after_sync    = 0; // copy() from the readback's return to its own return
    int32_t issued_batches = 0;
};

static constexpr int LLAMA_MOE_CLOCK_N_CPU = 10;

struct llama_moe_clock_totals {
    int64_t decode_tokens      = 0;
    int64_t decode_lookups     = 0;
    int64_t batches            = 0;
    int64_t batches_joined     = 0;
    int64_t hit_joins          = 0; // joins of kind 0: a hit on the batch
    int64_t reuse_syncs        = 0; // joins of kind 1 / 2: a demand miss waited for the upload into a slot it takes over
    int64_t joined_not_ready   = 0; // upload not finished just before the join's wait (event query)
    int64_t joined_late        = 0; // done > L of the joining lookup (GPU time)
    double  stall_ms           = 0; // sum of go - L, decode lookups
    double  wait_stall_ms      = 0; // sum of max(0, last joined done - L), decode lookups
    double  readback_gpu_ms    = 0; // sum of L - R
    double  launch_gap_ms      = 0; // sum of max(0, moe start - go): CPU-bound
    double  router_to_moe_ms   = 0; // sum of moe start - R
    double  compute_ms         = 0; // sum of R(next visit) - moe start within a token
    int64_t compute_n          = 0;
    double  token_gap_ms       = 0; // sum of R(visit 0 of the next token) - moe start(last visit)
    int64_t token_gap_n        = 0;
    double  issue_to_need_ms   = 0; // sum over hit joins of L(join) - GPU issue time
    double  late_ms            = 0; // sum over joins of max(0, done - L(join))
    double  copy_ms            = 0; // sum of done - start (LLAMA_MOE_CACHE_CLOCK=2)
    int64_t copy_n             = 0;
    double  copy_bytes         = 0;
    double  cpu_us[LLAMA_MOE_CLOCK_N_CPU] = {}; // sums of the llama_moe_clock_cpu sections over decode lookups
    double  self_us            = 0; // the clock's own marks and queries during decode lookups (in after_sync)
    double  launch_gap_adj_ms  = 0; // launch_gap with the clock's own CPU time in copy() removed
    double  pump_us            = 0; // issuing at the sampling hook (pump_live_prefetch)
    int64_t pump_n             = 0;
    bool    full               = false; // ran out of marks
    int64_t dropped            = 0;     // records not taken after that
};

// per visit (decode lookups; index = the lookup's visit in its token)
struct llama_moe_clock_by_visit {
    std::vector<int64_t> lookups;
    std::vector<double>  stall_ms;          // sum
    std::vector<double>  wait_stall_ms;     // sum
    std::vector<double>  launch_gap_ms;     // sum
    std::vector<double>  router_to_moe_ms;  // sum
    std::vector<double>  compute_ms;        // sum of R(next) - moe start
    std::vector<int64_t> compute_n;
    std::vector<int64_t> joined;            // batches joined at this visit (any kind)
    std::vector<int64_t> reuse;             // of those, kinds 1 / 2
    std::vector<int64_t> not_ready;         // of those, not finished just before the wait (event query)
    std::vector<int64_t> late;              // of those, done > L (GPU time)
    std::vector<double>  late_ms;           // sum of max(0, done - L)
    std::vector<double>  issue_to_need_ms;  // sum of L - GPU issue time, over hit joins
    std::vector<int64_t> hit_joins;         // joins of kind 0
    std::vector<std::vector<double>> cpu_us; // [section][visit] sums
};

class LLAMA_API llama_moe_clock {
public:
    // level 1: R, L, go and done marks; level 2: also each batch's start
    llama_moe_clock(std::unique_ptr<llama_moe_clock_timer> timer, int level, FILE * dump);
    ~llama_moe_clock();

    // before the readback of the selected experts (records R); returns the lookup's id, -1 if not recorded.
    // visit: the lookup's visit within its token, -1 for multi-token ubatches
    int32_t lookup_begin(ggml_backend_t compute, int32_t pos, int32_t visit, int32_t layer, int32_t n_tokens);
    // after the CPU synchronized the compute stream (records L)
    void    lookup_synced(int32_t lookup, ggml_backend_t compute, int64_t cpu_us);
    // the lookup depends on a prefetched batch, called just before its wait: kind 0 = a hit, the compute stream waits
    // on its upload; 1 = a demand miss takes a slot still reserved by the batch (CPU sync); 2 = a demand miss takes an
    // expired slot of the batch (stream wait). Queries the batch's done mark now.
    void    lookup_join(int32_t lookup, int32_t batch, int kind);
    // after the lookup's waits, demand uploads and slot map upload are queued on the compute stream (records go)
    void    lookup_end(int32_t lookup, ggml_backend_t compute, int32_t n_hit, int32_t n_miss, size_t miss_bytes);
    // at copy()'s return: its CPU sections
    void    lookup_exit(int32_t lookup, const llama_moe_clock_cpu & cpu, int64_t cpu_exit_us);

    // a prefetch upload of one target visit, before its copies are queued on the copy stream; returns its id or -1.
    // issue_pos / issue_visit: where the issuing lookup was (pumped: the sampling hook)
    int32_t batch_begin(ggml_backend_t copy, int64_t cpu_us, int32_t target_pos, int32_t target_visit, int32_t target_layer,
                        int32_t lead, int32_t issue_pos, int32_t issue_visit, bool pumped);
    // after its copies are queued
    void    batch_end(int32_t batch, ggml_backend_t copy, int32_t n_experts, size_t bytes);
    // CPU time of one pump call at the sampling hook
    void    add_pump(int64_t us) { tot.pump_us += (double) us; tot.pump_n++; }

    // resolve every mark (all recorded work must have completed: the caller synchronizes the streams), sum per visit
    // and write the dump; later calls do nothing
    void    finish();

    const llama_moe_clock_totals   & totals()   const { return tot; }
    const llama_moe_clock_by_visit & by_visit() const { return vis; }
    bool    finished() const { return done_; }
    void    log() const;

private:
    struct lookup_rec {
        int32_t pos, visit, layer, n_tokens;
        int64_t cpu_us = 0, cpu_exit_us = 0;
        int64_t self_us = 0;     // the clock's own marks / queries between L and copy()'s return
        int32_t m_R = -1, m_L = -1, m_go = -1;
        int32_t n_hit = 0, n_miss = 0;
        size_t  miss_bytes = 0;
        int32_t n_join = 0, n_join_not_ready = 0;
        llama_moe_clock_cpu cpu;
        double  R = 0, L = 0, go = 0, moe = 0, moe_adj = 0, wait_done = -1; // resolved
    };
    struct batch_rec {
        int64_t cpu_us;
        int32_t target_pos, target_visit, target_layer, lead, issue_pos, issue_visit;
        bool    pumped;
        int32_t anchor;          // the last synced lookup before the issue (CPU to GPU time), -1 if none
        int32_t m_start = -1, m_done = -1;
        int32_t n_experts = 0;
        size_t  bytes = 0;
        int32_t join = -1;       // joining lookup
        int8_t  join_kind = -1;
        int8_t  ready = -1;      // event query just before the join's wait
        double  issue = 0, start = -1, done = -1; // resolved
    };

    bool    take(int n);
    int32_t mark(ggml_backend_t stream); // timer->mark, timed into self_acc
    int64_t self_acc = 0;
    double  at(int32_t m, bool & ok);

    std::unique_ptr<llama_moe_clock_timer> timer;
    int     level;
    FILE *  dump;
    int32_t m_origin = -1;
    int64_t cpu_origin_us = 0;
    bool    have_cpu_origin = false;
    int32_t last_synced = -1;
    size_t  used = 0;
    bool    done_ = false;
    std::vector<lookup_rec> lookups;
    std::vector<batch_rec>  batches;
    llama_moe_clock_totals   tot;
    llama_moe_clock_by_visit vis;
};
