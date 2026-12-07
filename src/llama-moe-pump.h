#pragma once

// LLAMA_MOE_CACHE_PUMP=1 (llama-moe-cache.cpp, default off): a demand-first transport for prefetched experts.
//
// Why. On gpt-oss-120b (RTX 4090, 20% cache; the 0020 clock, results/llamacpp/gptoss_e1_4090_try6) the compute stream
// waits 16 of a token's 24 ms for demand copies, so the host-to-device link is the resource a hint has to use well.
// Without the pump a prefetch is one cudaMemcpyAsync of a whole expert (12.6 MiB, 0.51 ms) on the prefetch stream, and
// the copy engine serves that stream until it is empty: a demand copy queued meanwhile starts only when the prefetch
// copy ends (median +0.34 ms on 4 lookups per token with live hints). That is why hints only pay under an in-flight
// cap of 1, and why a wrong hint costs as much as a right one saves.
//
// What. One worker thread per device copies the queued experts on the prefetch stream, one expert at a time:
//   - in chunks, with at most `depth` chunks queued on the stream, so a demand copy waits for chunks, not experts;
//   - demand first: between hold_begin() and the completion of the demand copies recorded by hold_end() it queues
//     nothing;
//   - earliest target first: the next expert is the queued one with the smallest (target lookup, rank in its hint);
//   - a lookup that needs an expert the pump has not started takes it back and copies it itself (take()); one that needs
//     the expert in flight makes the pump queue the rest of it at once (it is then a demand copy in all but name);
//   - an expert whose target lookup has passed is dropped if it was not started, and finished or abandoned if it was
//     (drop_passed).
// The cache's own state (slots, the LRU, reservations) stays on the compute thread: the pump only moves bytes.
//
// This header has no ggml or CUDA in it: the copies, marks and queries go through llama_moe_pump_io, so
// llama-shadow-cache-test drives the same code with a fake link.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

// one contiguous copy of an item: n bytes from src to dst + dst_off (dst is the io's own handle, e.g. a bank tensor)
struct llama_moe_pump_seg {
    void *       dst     = nullptr;
    size_t       dst_off = 0;
    const void * src     = nullptr;
    size_t       n       = 0;
};

struct llama_moe_pump_item {
    enum state_t {
        QUEUED,    // not started: nothing was written to its slot
        ACTIVE,    // the worker is queuing its chunks
        ENQUEUED,  // every chunk is on the stream and its done mark is recorded (the copy may still be running)
        TAKEN,     // taken back before it started (take / drop_passed / retire): the pump never touches it
        ABORTED,   // stopped after some chunks; its done mark is recorded after the last one (the slot is partial)
    };

    // set by the owner before push() and not changed afterwards
    std::vector<llama_moe_pump_seg> segs;
    int64_t target = 0;         // the lookup that needs it: smaller first
    int32_t rank   = 0;         // position in its hint: smaller first among equal targets
    void *  done   = nullptr;   // the io's handle of its done mark (an event the compute stream can wait on)
    void *  user   = nullptr;   // the owner's (e.g. the cache slot)
    std::shared_ptr<void> keep; // kept alive until the item reaches a final state (the owner of `done`)

    // guarded by the pump's mutex
    state_t state  = QUEUED;
    bool    urgent = false;     // a lookup waits for it: queue the rest without pacing or holds
    bool    abort  = false;     // stop after the current chunk
    bool    late_seen = false;  // drop_passed has already seen it in flight past its target
    size_t  bytes_queued = 0;
};

using llama_moe_pump_item_ptr = std::shared_ptr<llama_moe_pump_item>;

// the stream the worker copies on, and the demand copies' completion; called from the worker thread only
struct llama_moe_pump_io {
    virtual ~llama_moe_pump_io() = default;
    // queue n bytes of seg from offset off on the stream (asynchronous)
    virtual void copy(const llama_moe_pump_seg & seg, size_t off, size_t n) = 0;
    // pace mark i (0 <= i < depth): record it after the copies queued so far; reached(i): they have completed
    virtual void mark(int i) = 0;
    virtual bool reached(int i) = 0;
    // record the item's done mark after the copies queued so far
    virtual void record_done(void * done) = 0;
    // true once the demand copies marked by the owner before hold_end() have completed
    virtual bool demand_done() = 0;
    // between polls
    virtual void relax() { std::this_thread::yield(); }
};

struct llama_moe_pump_stats {
    uint64_t pushed       = 0;
    uint64_t enqueued     = 0; // experts the worker queued completely
    uint64_t taken_hit    = 0; // not started when a lookup needed them: copied by the compute thread
    uint64_t urgent       = 0; // in flight when a lookup needed them
    uint64_t dropped      = 0; // not started when their target passed (or the sequence ended)
    uint64_t aborted      = 0; // stopped part-way
    uint64_t finished_late = 0; // in flight when their target passed, and finished (late = finish)
    uint64_t chunks       = 0;
    uint64_t bytes        = 0;
    uint64_t holds        = 0;
    uint64_t hold_waits   = 0; // worker loops that found a hold
    int64_t  active_us    = 0; // worker time from picking an expert to its last chunk queued
    int64_t  held_us      = 0; // of which: waiting for demand copies
    int64_t  settle_us    = 0; // compute thread waiting for the worker (urgent / abort hand-over)
};

class llama_moe_pump {
public:
    enum class hit_t {
        NONE,   // not a pump item (or already final and complete): nothing to do
        TAKEN,  // not started: the caller copies the expert itself, into the slot the item reserved
        WAIT,   // its done mark is recorded: the caller's stream waits on it
    };

    llama_moe_pump(size_t chunk_bytes, int depth) : chunk_(std::max<size_t>(chunk_bytes, 4096)), depth_(std::max(1, depth)) {}
    ~llama_moe_pump() { stop(); }

    llama_moe_pump(const llama_moe_pump &) = delete;
    llama_moe_pump & operator=(const llama_moe_pump &) = delete;

    void start(llama_moe_pump_io * io) {
        io_ = io;
        worker_ = std::thread([this]() { loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    size_t chunk_bytes() const { return chunk_; }
    int    depth() const { return depth_; }

    // --- owner (compute thread) -----------------------------------------------------------------------------------

    void push(const llama_moe_pump_item_ptr & it) {
        {
            std::lock_guard<std::mutex> lock(m_);
            it->state = llama_moe_pump_item::QUEUED;
            q_.push_back(it);
            st_.pushed++;
        }
        cv_.notify_one();
    }

    // experts queued or in flight
    size_t occupancy() const {
        std::lock_guard<std::mutex> lock(m_);
        return q_.size();
    }

    // a lookup selected the item's expert. TAKEN: it was never started and is now the caller's to copy. WAIT: every
    // chunk is queued and its done mark recorded (the worker was told to hurry if it was in flight, and this call
    // waited for that): the caller's stream must wait on the mark.
    hit_t hit(const llama_moe_pump_item_ptr & it, bool * was_active = nullptr) {
        std::unique_lock<std::mutex> lock(m_);
        if (was_active) {
            *was_active = it->state == llama_moe_pump_item::ACTIVE;
        }
        switch (it->state) {
            case llama_moe_pump_item::QUEUED:
                erase(it);
                it->state = llama_moe_pump_item::TAKEN;
                it->keep.reset();
                st_.taken_hit++;
                return hit_t::TAKEN;
            case llama_moe_pump_item::ACTIVE: {
                it->urgent = true;
                st_.urgent++;
                const auto t0 = std::chrono::steady_clock::now();
                wait_not_active(lock, it);
                st_.settle_us += us_since(t0);
                return hit_t::WAIT;
            }
            case llama_moe_pump_item::ENQUEUED:
            case llama_moe_pump_item::ABORTED:
                return hit_t::WAIT;
            case llama_moe_pump_item::TAKEN:
                break;
        }
        return hit_t::NONE;
    }

    // the item's slot is about to be given to another expert. After this the pump writes nothing more to it; WAIT: a
    // done mark is recorded after the last chunk it did write, and whoever writes the slot next on another stream must
    // wait on it; NONE: nothing was written.
    hit_t retire(const llama_moe_pump_item_ptr & it) {
        std::unique_lock<std::mutex> lock(m_);
        switch (it->state) {
            case llama_moe_pump_item::QUEUED:
                erase(it);
                it->state = llama_moe_pump_item::TAKEN;
                it->keep.reset();
                st_.dropped++;
                return hit_t::NONE;
            case llama_moe_pump_item::ACTIVE: {
                it->abort = true;
                const auto t0 = std::chrono::steady_clock::now();
                wait_not_active(lock, it);
                st_.settle_us += us_since(t0);
                return hit_t::WAIT;
            }
            case llama_moe_pump_item::ENQUEUED:
            case llama_moe_pump_item::ABORTED:
                return hit_t::WAIT;
            case llama_moe_pump_item::TAKEN:
                break;
        }
        return hit_t::NONE;
    }

    // the lookups up to `target` are behind us: queued items for them are dropped (returned in `dropped`: their slots
    // hold nothing), and with abort_active the one in flight is told to stop (returned in `aborting`: its slot is
    // partial; retire() or hit() before anything else writes it). Without abort_active it is finished and stays valid.
    void drop_passed(int64_t target, bool abort_active, std::vector<llama_moe_pump_item_ptr> & dropped,
            std::vector<llama_moe_pump_item_ptr> & aborting) {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t i = 0; i < q_.size();) {
            llama_moe_pump_item_ptr & it = q_[i];
            if (it->target > target) {
                i++;
                continue;
            }
            if (it->state == llama_moe_pump_item::QUEUED) {
                it->state = llama_moe_pump_item::TAKEN;
                it->keep.reset();
                st_.dropped++;
                dropped.push_back(std::move(it));
                q_.erase(q_.begin() + (std::ptrdiff_t) i);
                continue;
            }
            if (it->state == llama_moe_pump_item::ACTIVE && !it->late_seen) {
                it->late_seen = true;
                if (abort_active && !it->urgent) {
                    it->abort = true;
                    aborting.push_back(it);
                } else {
                    st_.finished_late++;
                }
            }
            i++;
        }
    }

    // demand copies are about to be queued on another stream: the worker queues no further chunk (it does not recall
    // the ones already queued) until hold_end()'s demand_done() is true, or hold_cancel()
    void hold_begin() {
        hold_.store(((hold_.load(std::memory_order_relaxed) >> 2) + 1) << 2 | 1, std::memory_order_release);
    }
    // the demand copies are queued and the mark demand_done() reads is recorded after them
    void hold_end() {
        hold_.fetch_or(2, std::memory_order_release);
        st_holds_.fetch_add(1, std::memory_order_relaxed);
    }
    void hold_cancel() {
        hold_.fetch_and(~(uint64_t) 3, std::memory_order_release);
    }

    llama_moe_pump_stats stats() const {
        std::lock_guard<std::mutex> lock(m_);
        llama_moe_pump_stats s = st_;
        s.holds = st_holds_.load(std::memory_order_relaxed);
        return s;
    }

    // block until the worker has nothing queued or in flight (tests, shutdown)
    void wait_idle() {
        std::unique_lock<std::mutex> lock(m_);
        cv_done_.wait(lock, [&]() { return q_.empty(); });
    }

private:
    static int64_t us_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }

    // the worker leaves ACTIVE within a few copy calls of being told to hurry or stop: poll for that first (a sleeping
    // wait costs tens of microseconds to wake, on the lookup's critical path), then sleep
    void wait_not_active(std::unique_lock<std::mutex> & lock, const llama_moe_pump_item_ptr & it) {
        for (int i = 0; i < 4000 && it->state == llama_moe_pump_item::ACTIVE; ++i) {
            lock.unlock();
            std::this_thread::yield();
            lock.lock();
        }
        cv_done_.wait(lock, [&]() { return it->state != llama_moe_pump_item::ACTIVE; });
    }

    void erase(const llama_moe_pump_item_ptr & it) {
        q_.erase(std::remove(q_.begin(), q_.end(), it), q_.end());
        if (q_.empty()) {
            cv_done_.notify_all();
        }
    }

    // true while demand copies hold the link; clears the hold once they have completed
    bool held() {
        const uint64_t h = hold_.load(std::memory_order_acquire);
        if ((h & 1) == 0) {
            return false;
        }
        if ((h & 2) != 0 && io_->demand_done()) {
            uint64_t expect = h;
            if (hold_.compare_exchange_strong(expect, h & ~(uint64_t) 3, std::memory_order_acq_rel)) {
                return false;
            }
        }
        return true;
    }

    void loop() {
        std::vector<int> flying; // pace marks of the chunks on the stream, oldest first
        int next_mark = 0;
        // a hold met before an expert is chosen; it is counted with the expert that starts after it
        bool pre_held = false;
        std::chrono::steady_clock::time_point pre_t;
        const auto any_queued = [&]() {
            return std::any_of(q_.begin(), q_.end(), [](const llama_moe_pump_item_ptr & e) {
                return e->state == llama_moe_pump_item::QUEUED;
            });
        };
        for (;;) {
            llama_moe_pump_item_ptr it;
            {
                std::unique_lock<std::mutex> lock(m_);
                if (pre_held && !any_queued()) {
                    // everything that waited behind the hold was taken back or dropped
                    st_.hold_waits++;
                    st_.held_us += us_since(pre_t);
                    pre_held = false;
                }
                cv_.wait(lock, [&]() { return stop_ || any_queued(); });
                if (stop_) {
                    return;
                }
            }
            // Demand copies hold the link: nothing new starts. The expert is chosen when the hold ends, from what is
            // queued then, and until then a lookup that needs an unstarted expert takes it back (hit: TAKEN) and
            // copies it in order with its other copies.
            if (held()) {
                if (!pre_held) {
                    pre_held = true;
                    pre_t = std::chrono::steady_clock::now();
                }
                io_->relax();
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                for (auto & e : q_) {
                    if (e->state == llama_moe_pump_item::QUEUED &&
                            (!it || e->target < it->target || (e->target == it->target && e->rank < it->rank))) {
                        it = e;
                    }
                }
                if (!it) {
                    continue; // taken back or dropped since the wait
                }
                it->state = llama_moe_pump_item::ACTIVE;
            }
            const auto t0 = pre_held ? pre_t : std::chrono::steady_clock::now();
            int64_t  held_us = pre_held ? us_since(pre_t) : 0;
            uint64_t n_chunks = 0, n_bytes = 0, n_hold_waits = pre_held ? 1 : 0;
            pre_held = false;
            bool aborted = false;
            for (size_t is = 0; is < it->segs.size() && !aborted; ++is) {
                const llama_moe_pump_seg & seg = it->segs[is];
                for (size_t off = 0; off < seg.n && !aborted;) {
                    // wait for room on the stream and for the link, unless a lookup is waiting for this expert
                    bool counted = false;
                    std::chrono::steady_clock::time_point th;
                    for (;;) {
                        bool urgent, abort;
                        {
                            std::lock_guard<std::mutex> lock(m_);
                            urgent = it->urgent;
                            abort  = it->abort && !it->urgent;
                            if (stop_) {
                                abort = true;
                            }
                        }
                        if (abort) {
                            aborted = true;
                            break;
                        }
                        if (urgent) {
                            break;
                        }
                        while (!flying.empty() && io_->reached(flying.front())) {
                            flying.erase(flying.begin());
                        }
                        if (held()) {
                            if (!counted) {
                                counted = true;
                                n_hold_waits++;
                                th = std::chrono::steady_clock::now();
                            }
                            io_->relax();
                            continue;
                        }
                        if ((int) flying.size() < depth_) {
                            break;
                        }
                        io_->relax();
                    }
                    if (counted) {
                        held_us += us_since(th);
                    }
                    if (aborted) {
                        break;
                    }
                    const size_t n = std::min(chunk_, seg.n - off);
                    io_->copy(seg, off, n);
                    off += n;
                    n_chunks++;
                    n_bytes += n;
                    // an urgent expert is not paced: its marks would only be overwritten, so mark once at its end
                    if ((int) flying.size() < depth_) {
                        io_->mark(next_mark);
                        flying.push_back(next_mark);
                        next_mark = (next_mark + 1) % depth_;
                    }
                }
            }
            if (!flying.empty()) {
                // the newest mark must follow every chunk queued (an urgent run queues past its marks)
                const int last = flying.back();
                io_->mark(last);
            }
            io_->record_done(it->done);
            {
                std::lock_guard<std::mutex> lock(m_);
                it->bytes_queued = n_bytes;
                it->state = aborted ? llama_moe_pump_item::ABORTED : llama_moe_pump_item::ENQUEUED;
                it->keep.reset();
                q_.erase(std::remove(q_.begin(), q_.end(), it), q_.end());
                st_.chunks     += n_chunks;
                st_.bytes      += n_bytes;
                st_.hold_waits += n_hold_waits;
                st_.active_us  += us_since(t0);
                st_.held_us    += held_us;
                if (aborted) {
                    st_.aborted++;
                } else {
                    st_.enqueued++;
                }
            }
            cv_done_.notify_all();
        }
    }

    const size_t chunk_;
    const int    depth_;

    llama_moe_pump_io * io_ = nullptr;
    std::thread         worker_;

    mutable std::mutex      m_;
    std::condition_variable cv_;      // work for the worker
    std::condition_variable cv_done_; // an item left ACTIVE, or the queue emptied
    std::vector<llama_moe_pump_item_ptr> q_; // QUEUED and the ACTIVE one
    bool stop_ = false;
    llama_moe_pump_stats st_;
    std::atomic<uint64_t> st_holds_{0};

    // bit 0: held; bit 1: the demand copies are queued and marked; the rest: a generation, so that the worker cannot
    // clear a hold that began after it looked
    std::atomic<uint64_t> hold_{0};
};
