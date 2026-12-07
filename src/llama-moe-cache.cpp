#include "llama-moe-cache.h"
#include "llama-moe-clock.h"
#include "llama-moe-inflight.h"
#include "llama-moe-pump.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cuda-clock.h" // ggml_backend_cuda_event_query_t (0013), for LLAMA_MOE_CACHE_PREFETCH_INFLIGHT

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// LLAMA_MOE_CACHE_EVENT_POOL=1: upload events are recycled instead of created and destroyed for every batch. Safe because
// a stream wait captures the event's most recent record when it is queued, and a batch's event is only synchronized
// through the batch, which returns it to the pool when its last slot lets go of it.
struct moe_cache_event_pool {
    std::mutex                        mtx;
    std::vector<ggml_backend_event_t> free_events;
    size_t                            created = 0;
    size_t                            reused  = 0;
    ~moe_cache_event_pool() {
        for (ggml_backend_event_t ev : free_events) {
            ggml_backend_event_free(ev);
        }
    }
    ggml_backend_event_t get(ggml_backend_dev_t dev) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!free_events.empty()) {
                ggml_backend_event_t ev = free_events.back();
                free_events.pop_back();
                reused++;
                return ev;
            }
            created++;
        }
        return ggml_backend_event_new(dev);
    }
    void put(ggml_backend_event_t ev) {
        std::lock_guard<std::mutex> lk(mtx);
        free_events.push_back(ev);
    }
};

struct moe_cache_prefetch_batch {
    ggml_backend_event_ptr event;
    bool joined = false; // the compute stream has a dependency on this upload
    int32_t clock_id = -1; // LLAMA_MOE_CACHE_CLOCK: the batch's record
    std::shared_ptr<moe_cache_event_pool> pool; // set: the event goes back to this pool
    // LLAMA_MOE_CACHE_PUMP: the pump's item for this (one-expert) batch. The event is recorded by the pump's worker
    // once every chunk is queued, so nothing may wait on it before llama_moe_pump::hit / retire say so
    llama_moe_pump_item_ptr item;
    // LLAMA_MOE_CACHE_PUMP: the batch whose (abandoned or late) copy wrote this batch's slot last. The pump queues this
    // batch's chunks behind it on its own stream, but if this batch's copy never starts, whoever writes the slot instead
    // on another stream (the lookup that takes the expert back, or a demand miss that takes the slot) must wait for it
    std::shared_ptr<moe_cache_prefetch_batch> pred;
    ~moe_cache_prefetch_batch() {
        if (pool && event) {
            pool->put(event.release());
        }
    }
};

struct moe_cache_prefetch_slot {
    std::shared_ptr<moe_cache_prefetch_batch> batch;
    uint64_t lookup = 0;
};

struct moe_cache_prefetch_stats {
    size_t  issued             = 0;
    size_t  used               = 0;
    size_t  waits              = 0;
    size_t  reuse_waits        = 0;
    size_t  bytes              = 0;
    size_t  demand_evictions   = 0;
    size_t  prefetch_evictions = 0;
    int64_t sync_wait_us       = 0;
    // LLAMA_MOE_CACHE_PREFETCH_BUDGET
    size_t  budget_cut_lookups = 0; // lookups (and pump calls) whose budget ran out with uploads left
    size_t  budget_carried     = 0; // hints cut by the budget (live: carried to a later lookup; replay: retried)
    size_t  budget_unstarted   = 0; // of those, nothing uploaded yet
    // LLAMA_MOE_CACHE_PREFETCH_INFLIGHT: like the budget's, for hints cut by the in-flight cap (a tie counts here)
    size_t  inflight_cut_lookups = 0;
    size_t  inflight_carried     = 0;
    size_t  inflight_unstarted   = 0;
    size_t  inflight_issues      = 0; // issue calls (lookups and pump calls) that asked a stream for its queued experts
    size_t  inflight_pending_sum = 0; // queued experts found at those calls
    size_t  inflight_full        = 0; // of those calls, pending >= the cap (nothing could be added)
    size_t  inflight_queries     = 0; // event queries
    int64_t inflight_query_us    = 0;
    // LLAMA_MOE_CACHE_PREFETCH_GATE
    size_t  gate_records = 0;          // lookups with demand uploads that recorded the gate event
    size_t  gate_waits   = 0;          // of those, the prefetch stream waited on it (the lookup issued prefetch uploads)
    // LLAMA_MOE_CACHE_CLOCK: the clock and the current lookup's record, if set; each join is reported just before its
    // wait (llama_moe_clock::lookup_join: 0 = a hit, 1 = demand reuses a reserved slot, 2 = an expired one)
    llama_moe_clock * clock        = nullptr;
    int32_t           clock_lookup = -1;
    // LLAMA_MOE_CACHE_PUMP (llama-moe-pump.h): set while a lookup plans
    llama_moe_pump * pump = nullptr;
    size_t  pump_inplace  = 0; // hits on an expert the pump had not started: copied by the lookup itself (a demand copy)
    size_t  pump_urgent   = 0; // hits on the expert the pump was copying
    size_t  pump_released = 0; // slots freed because their expert's copy was dropped or abandoned
};

// LLAMA_MOE_CACHE_PUMP: before anything waits on a batch's event. hit: the lookup selected the batch's expert; else its
// slot is being given away. Returns the event the caller's stream must wait on before it reads or writes the slot, or
// nullptr if there is none: the batch's own event once its copy is queued, or, if that copy never started, the event of
// the copy that wrote the slot before it (pred). *inplace: the caller must copy the expert into its slot itself
static ggml_backend_event_t moe_cache_pump_settle(moe_cache_prefetch_batch & batch, moe_cache_prefetch_stats & stats, bool hit, bool * inplace) {
    if (inplace) {
        *inplace = false;
    }
    if (!batch.item || !stats.pump) {
        return batch.event.get(); // uploaded when it was issued
    }
    bool was_active = false;
    const llama_moe_pump::hit_t r = hit ? stats.pump->hit(batch.item, &was_active) : stats.pump->retire(batch.item);
    if (r == llama_moe_pump::hit_t::WAIT) {
        stats.pump_urgent += hit && was_active ? 1 : 0;
        return batch.event.get();
    }
    if (hit && r == llama_moe_pump::hit_t::TAKEN) {
        stats.pump_inplace++;
        if (inplace) {
            *inplace = true;
        }
    }
    return batch.pred ? batch.pred->event.get() : nullptr;
}

struct moe_cache_hint {
    int32_t layer;
    std::vector<int32_t> ids;
};

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    std::vector<moe_cache_prefetch_slot> prefetched;

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<std::pair<int32_t, int32_t>> inplace; // (expert, slot) of plan()'s hits the caller must copy itself
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // LLAMA_MOE_CACHE_PUMP: slot s holds no valid expert (its copy was dropped or abandoned): unmap its key and make it
    // the first victim (the least recently used end of class 0, where victim() returns an unused slot at once)
    void release(int32_t s) {
        if (key_of[s] < 0) {
            return;
        }
        slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        key_of[s] = -1;
        n_filled--;
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0] = s;
        list_of[s] = 0;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il, uint64_t lookup) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s]) &&
                    (prefetched.empty() || !prefetched[s].batch || prefetched[s].lookup <= lookup)) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il, uint64_t lookup) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il, lookup);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        return res;
    }

    bool replace(int32_t il, int32_t e, int32_t s, int c) {
        const bool evicted = key_of[s] >= 0;
        if (evicted) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        } else {
            n_filled++;
        }
        key_of[s] = make_key(il, e);
        slot_map[il][e] = s;
        move(s, c);
        return evicted;
    }

    // returns true if the caller must copy the expert into slot s itself (LLAMA_MOE_CACHE_PUMP: its prefetch was
    // queued but not started)
    bool consume(int32_t s, ggml_backend_t backend, moe_cache_prefetch_stats & stats) {
        if (prefetched.empty() || !prefetched[s].batch) {
            return false;
        }
        auto & batch = prefetched[s].batch;
        bool inplace = false;
        if (!batch->joined) {
            if (ggml_backend_event_t ev = moe_cache_pump_settle(*batch, stats, true, &inplace)) {
                if (stats.clock && batch->clock_id >= 0) {
                    stats.clock->lookup_join(stats.clock_lookup, batch->clock_id, 0);
                }
                ggml_backend_event_wait(backend, ev);
                stats.waits++;
            }
            batch->joined = true;
        }
        if (!inplace) {
            stats.used++;
        }
        batch.reset();
        return inplace;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    // advance: false for a lookup of a layer that shares the experts of an earlier layer (the passes of a looped layer),
    // so the half-life stays in tokens; il is then the earlier, canonical layer, whose keys and slot map are shared
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool advance,
            ggml_backend_t backend, uint64_t lookup, moe_cache_prefetch_stats & stats) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        inplace.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                // LLAMA_MOE_CACHE_PUMP: a prefetch that was queued but not started is this lookup's to copy, into the
                // slot it reserved: a miss in all but the slot
                if (consume(slots[e], backend, stats)) {
                    inplace.push_back({ e, slots[e] });
                } else {
                    n_hit++;
                }
                move(slots[e], class_of(key));
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            int32_t s = victim(il, lookup);
            if (s < 0) {
                // Demand can take a reserved slot only after its upload finishes.
                s = victim(il, UINT64_MAX);
                GGML_ASSERT(s >= 0 && prefetched[s].batch);
                auto & batch = prefetched[s].batch;
                if (stats.clock && batch->clock_id >= 0 && !batch->joined) {
                    stats.clock->lookup_join(stats.clock_lookup, batch->clock_id, 1);
                }
                // without the pump: as before, the CPU waits for the upload. LLAMA_MOE_CACHE_PUMP: the pump stops
                // writing the slot first, and a copy that never started needs no wait
                ggml_backend_event_t ev = batch->event.get();
                if (batch->item) {
                    ev = batch->joined ? nullptr : moe_cache_pump_settle(*batch, stats, false, nullptr);
                }
                if (ev) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_event_synchronize(ev);
                    stats.sync_wait_us += ggml_time_us() - t0;
                }
                batch->joined = true;
                stats.reuse_waits++;
            }
            if (!prefetched.empty() && prefetched[s].batch) {
                auto & batch = prefetched[s].batch;
                if (!batch->joined) {
                    if (ggml_backend_event_t ev = moe_cache_pump_settle(*batch, stats, false, nullptr)) {
                        if (stats.clock && batch->clock_id >= 0) {
                            stats.clock->lookup_join(stats.clock_lookup, batch->clock_id, 2);
                        }
                        ggml_backend_event_wait(backend, ev);
                    }
                    batch->joined = true;
                    stats.reuse_waits++;
                }
                batch.reset();
            }
            if (replace(il, e, s, class_of(make_key(il, e)))) {
                stats.demand_evictions++;
            }
            fills.push_back({ e, s });
        }
        if (advance) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// LLAMA_MOE_CACHE_PUMP: a pump item and the cache slot its expert was given
struct moe_cache_pump_item : llama_moe_pump_item {
    int32_t ig   = -1;
    int32_t slot = -1;
};

// LLAMA_MOE_CACHE_PUMP: the pump's link, a device's prefetch stream. Used by the pump's worker thread only (the compute
// thread queues nothing on that stream while the pump is on); demand_done is recorded by the compute thread on its own
// stream and only queried here
struct moe_cache_pump_io : llama_moe_pump_io {
    ggml_backend_t                      stream = nullptr;
    std::vector<ggml_backend_event_ptr> pace;
    ggml_backend_event_ptr              demand_done_ev;
    ggml_backend_cuda_event_query_t     query = nullptr;

    void copy(const llama_moe_pump_seg & seg, size_t off, size_t n) override {
        ggml_backend_tensor_set_async(stream, (ggml_tensor *) seg.dst, (const uint8_t *) seg.src + off, seg.dst_off + off, n);
    }
    void mark(int i) override { ggml_backend_event_record(pace[i].get(), stream); }
    bool reached(int i) override { return query(pace[i].get()) != 0; }
    void record_done(void * done) override { ggml_backend_event_record((ggml_backend_event_t) done, stream); }
    bool demand_done() override { return query(demand_done_ev.get()) != 0; }
    // between polls of an event: a few microseconds without a driver call (every query takes the driver's lock, which the
    // compute thread's kernel launches need too), yielding the core meanwhile
    void relax() override {
        const int64_t t0 = ggml_time_us();
        do {
            std::this_thread::yield();
        } while (ggml_time_us() - t0 < 4);
    }
};

}

//
// llama_moe_hint_queue
//

llama_moe_hint_queue::llama_moe_hint_queue(const llama_moe_hint_queue_config & cfg) {
    configure(cfg);
}

void llama_moe_hint_queue::configure(const llama_moe_hint_queue_config & cfg) {
    std::lock_guard<std::mutex> lock(mtx_);
    cfg_ = cfg;
    cfg_.capacity = std::max<size_t>(1, cfg_.capacity);
    cfg_.lead     = std::max<size_t>(1, cfg_.lead);
    active_epoch_ = cfg_.initial_epoch;

    uint32_t max_slot = 0;
    for (uint32_t s : cfg_.schedule_target_slot) {
        max_slot = std::max(max_slot, s);
    }
    slot_to_visit_.assign(cfg_.schedule_target_slot.empty() ? 0 : (size_t) max_slot + 1, -1);
    for (size_t v = 0; v < cfg_.schedule_target_slot.size(); ++v) {
        slot_to_visit_[cfg_.schedule_target_slot[v]] = (int32_t) v;
    }

    inbox_.clear();
    inbox_.reserve(std::min<size_t>(cfg_.capacity, 1024));
    timeline_.clear();
    has_last_ord_ = false;
    last_ord_     = -1;

    prod_submitted_         = 0;
    prod_accepted_          = 0;
    prod_empty_hints_       = 0;
    prod_rejected_epoch_    = 0;
    prod_rejected_range_    = 0;
    prod_rejected_overflow_ = 0;
    prod_canceled_inbox_    = 0;

    sched_stats_ = {};
    sched_stats_.lead_sum_by_visit.assign(cfg_.schedule_target_slot.size(), 0);
    sched_stats_.lead_count_by_visit.assign(cfg_.schedule_target_slot.size(), 0);
    sched_stats_.missed_deadline_by_visit.assign(cfg_.schedule_target_slot.size(), 0);
    sched_stats_.submit_to_need_us_by_visit.assign(cfg_.schedule_target_slot.size(), 0);
    sched_stats_.need_matched_by_visit.assign(cfg_.schedule_target_slot.size(), 0);
}

bool llama_moe_hint_queue::validate_hint(const llama_moe_hint & h) const {
    const int32_t n_vis = (int32_t) cfg_.schedule_target_slot.size();
    if (n_vis <= 0 || cfg_.n_expert <= 0 || cfg_.n_expert_used <= 0) {
        return false;
    }
    if (h.pos < 0 || h.visit < 0 || h.visit >= n_vis) {
        return false;
    }
    if (h.target_slot != (int32_t) cfg_.schedule_target_slot[h.visit]) {
        return false;
    }
    if (h.ids.size() > (size_t) cfg_.n_expert_used) {
        return false;
    }
    if (!h.scores.empty() && h.scores.size() != h.ids.size()) {
        return false;
    }
    for (int32_t id : h.ids) {
        if (id < 0 || id >= cfg_.n_expert) {
            return false;
        }
    }
    for (float s : h.scores) {
        if (!std::isfinite(s)) {
            return false;
        }
    }
    return true;
}

bool llama_moe_hint_queue::submit(llama_moe_hint hint) {
    if (hint.submit_us == 0) {
        hint.submit_us = ggml_time_us();
    }
    std::lock_guard<std::mutex> lock(mtx_);
    prod_submitted_++;
    if (hint.epoch != active_epoch_) {
        prod_rejected_epoch_++;
        return false;
    }
    if (!validate_hint(hint)) {
        prod_rejected_range_++;
        return false;
    }
    if (inbox_.size() >= cfg_.capacity) {
        prod_rejected_overflow_++;
        return false;
    }
    if (hint.ids.empty()) {
        prod_empty_hints_++;
    }
    inbox_.push_back(std::move(hint));
    prod_accepted_++;
    return true;
}

size_t llama_moe_hint_queue::submit_batch(std::vector<llama_moe_hint> hints) {
    const int64_t now = ggml_time_us();
    size_t accepted = 0;
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto & hint : hints) {
        if (hint.submit_us == 0) {
            hint.submit_us = now;
        }
        prod_submitted_++;
        if (hint.epoch != active_epoch_) {
            prod_rejected_epoch_++;
            continue;
        }
        if (!validate_hint(hint)) {
            prod_rejected_range_++;
            continue;
        }
        if (inbox_.size() >= cfg_.capacity) {
            prod_rejected_overflow_++;
            continue;
        }
        if (hint.ids.empty()) {
            prod_empty_hints_++;
        }
        inbox_.push_back(std::move(hint));
        prod_accepted_++;
        accepted++;
    }
    return accepted;
}

int32_t llama_moe_hint_queue::visit_of_slot(int32_t target_slot) const {
    if (target_slot < 0 || (size_t) target_slot >= slot_to_visit_.size()) {
        return -1;
    }
    return slot_to_visit_[target_slot];
}

uint64_t llama_moe_hint_queue::active_epoch() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_epoch_;
}

void llama_moe_hint_queue::drain(uint64_t epoch, int32_t cur_pos, int32_t cur_visit, int32_t cur_slot, int64_t now_us) {
    const int32_t n_vis = (int32_t) cfg_.schedule_target_slot.size();
    if (n_vis <= 0 || cur_pos < 0 || cur_visit < 0 || cur_visit >= n_vis ||
            (int32_t) cfg_.schedule_target_slot[cur_visit] != cur_slot) {
        return;
    }

    std::vector<llama_moe_hint> drained;
    uint64_t cur_active_epoch = 0;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        cur_active_epoch = active_epoch_;
        drained.swap(inbox_);
    }

    const int64_t cur_ord = (int64_t) cur_pos * n_vis + cur_visit;

    // Retire passed destinations and measure submit/issue-to-need timing for cur_ord
    bool cur_had_issued_hint = false;
    for (auto it = timeline_.begin(); it != timeline_.end() && it->first <= cur_ord; ) {
        if (it->first < cur_ord) {
            if (!it->second.issued) {
                sched_stats_.retired_passed++;
            }
        } else {
            if (it->second.issued) {
                cur_had_issued_hint = true;
                sched_stats_.dest_had_hint++;
                sched_stats_.need_matched_count++;
                sched_stats_.submit_to_need_us_sum += std::max<int64_t>(0, now_us - it->second.hint.submit_us);
                if ((size_t) cur_visit < sched_stats_.need_matched_by_visit.size()) {
                    sched_stats_.submit_to_need_us_by_visit[cur_visit] += std::max<int64_t>(0, now_us - it->second.hint.submit_us);
                    sched_stats_.need_matched_by_visit[cur_visit]++;
                }
                sched_stats_.issue_to_need_us_sum  += std::max<int64_t>(0, now_us - it->second.first_issue_us);
            } else {
                sched_stats_.retired_passed++;
            }
        }
        it = timeline_.erase(it);
    }

    if (has_last_ord_) {
        sched_stats_.dest_seen++;
        if (!cur_had_issued_hint) {
            sched_stats_.dest_missed_deadline++;
            if ((size_t) cur_visit < sched_stats_.missed_deadline_by_visit.size()) {
                sched_stats_.missed_deadline_by_visit[cur_visit]++;
            }
        }
    }
    has_last_ord_ = true;
    last_ord_     = cur_ord;

    for (auto & h : drained) {
        if (h.epoch != epoch || h.epoch != cur_active_epoch) {
            sched_stats_.retired_epoch++;
            continue;
        }
        const int64_t dest_ord = (int64_t) h.pos * n_vis + h.visit;
        if (dest_ord <= cur_ord) {
            sched_stats_.retired_late++;
            continue;
        }
        auto it = timeline_.find(dest_ord);
        if (it == timeline_.end()) {
            timeline_entry entry;
            entry.hint = std::move(h);
            timeline_.emplace(dest_ord, std::move(entry));
        } else if (h.generation > it->second.hint.generation) {
            it->second.hint = std::move(h);
            sched_stats_.superseded++;
        } else {
            sched_stats_.ignored_stale_gen++;
        }
    }
}

void llama_moe_hint_queue::ingest(uint64_t epoch, int32_t cur_pos, int32_t cur_visit) {
    const int32_t n_vis = (int32_t) cfg_.schedule_target_slot.size();
    if (n_vis <= 0 || cur_pos < 0 || cur_visit < 0 || cur_visit >= n_vis) {
        return;
    }
    std::vector<llama_moe_hint> drained;
    uint64_t cur_active_epoch = 0;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        cur_active_epoch = active_epoch_;
        drained.swap(inbox_);
    }
    const int64_t cur_ord = (int64_t) cur_pos * n_vis + cur_visit;
    for (auto & h : drained) {
        if (h.epoch != epoch || h.epoch != cur_active_epoch) {
            sched_stats_.retired_epoch++;
            continue;
        }
        const int64_t dest_ord = (int64_t) h.pos * n_vis + h.visit;
        if (dest_ord <= cur_ord) {
            sched_stats_.retired_late++;
            continue;
        }
        auto it = timeline_.find(dest_ord);
        if (it == timeline_.end()) {
            timeline_entry entry;
            entry.hint = std::move(h);
            timeline_.emplace(dest_ord, std::move(entry));
        } else if (h.generation > it->second.hint.generation) {
            it->second.hint = std::move(h);
            sched_stats_.superseded++;
        } else {
            sched_stats_.ignored_stale_gen++;
        }
    }
}

void llama_moe_hint_queue::collect_to_issue(int32_t cur_pos, int32_t cur_visit, int64_t now_us, std::vector<issued_hint> & out) {
    out.clear();
    const int32_t n_vis = (int32_t) cfg_.schedule_target_slot.size();
    if (n_vis <= 0 || cur_pos < 0 || cur_visit < 0 || cur_visit >= n_vis) {
        return;
    }

    const int64_t cur_ord = (int64_t) cur_pos * n_vis + cur_visit;
    for (size_t d = 1; d <= cfg_.lead; ++d) {
        const int64_t dest_ord = cur_ord + (int64_t) d;
        auto it = timeline_.find(dest_ord);
        if (it == timeline_.end()) {
            // Sparse gap: do NOT pull later destinations forward.
            sched_stats_.gaps++;
            continue;
        }
        timeline_entry & entry = it->second;
        if (entry.issued && !entry.carry && entry.hint.generation <= entry.issued_gen) {
            continue;
        }
        entry.carry = false;
        const bool first_issue = !entry.issued;

        std::vector<int32_t> filtered;
        filtered.reserve(entry.hint.ids.size());
        const bool use_gate = cfg_.gate > 0.0f && entry.hint.scores.size() == entry.hint.ids.size();
        for (size_t i = 0; i < entry.hint.ids.size(); ++i) {
            if (!use_gate || entry.hint.scores[i] >= cfg_.gate) {
                filtered.push_back(entry.hint.ids[i]);
            }
        }

        if (!entry.issued) {
            entry.issued           = true;
            entry.first_issue_lead = d;
            entry.first_issue_us   = now_us;
            sched_stats_.issued_hints++;
            sched_stats_.lead_sum   += d;
            sched_stats_.lead_count += 1;
            if ((size_t) entry.hint.visit < sched_stats_.lead_sum_by_visit.size()) {
                sched_stats_.lead_sum_by_visit[entry.hint.visit]   += d;
                sched_stats_.lead_count_by_visit[entry.hint.visit] += 1;
            }
        }
        entry.issued_gen = entry.hint.generation;

        if (cfg_.discard_hints) {
            sched_stats_.discarded_hints++;
            continue;
        }
        if (!filtered.empty()) {
            out.push_back({
                entry.hint.target_slot,
                entry.hint.visit,
                entry.hint.pos,
                d,
                std::move(filtered),
                first_issue,
            });
        }
    }
}

void llama_moe_hint_queue::carry(const issued_hint & h, bool unstarted) {
    const int32_t n_vis = (int32_t) cfg_.schedule_target_slot.size();
    if (n_vis <= 0 || h.pos < 0 || h.visit < 0 || h.visit >= n_vis) {
        return;
    }
    auto it = timeline_.find((int64_t) h.pos * n_vis + h.visit);
    if (it == timeline_.end()) {
        return;
    }
    timeline_entry & entry = it->second;
    entry.carry = true;
    if (unstarted && h.first_issue && entry.issued) {
        // undo collect_to_issue's first-issue accounting: the hint has not reached the copy stream
        entry.issued     = false;
        entry.issued_gen = 0;
        sched_stats_.issued_hints--;
        sched_stats_.lead_sum   -= entry.first_issue_lead;
        sched_stats_.lead_count -= 1;
        if ((size_t) entry.hint.visit < sched_stats_.lead_sum_by_visit.size()) {
            sched_stats_.lead_sum_by_visit[entry.hint.visit]   -= entry.first_issue_lead;
            sched_stats_.lead_count_by_visit[entry.hint.visit] -= 1;
        }
        entry.first_issue_lead = 0;
        entry.first_issue_us   = 0;
    }
}

void llama_moe_hint_queue::reset(uint64_t new_epoch) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        active_epoch_ = new_epoch;
        prod_canceled_inbox_ += inbox_.size();
        inbox_.clear();
    }
    sched_stats_.canceled_reset += timeline_.size();
    timeline_.clear();
    has_last_ord_ = false;
    last_ord_     = -1;
}

llama_moe_hint_queue_stats llama_moe_hint_queue::stats() const {
    llama_moe_hint_queue_stats s = sched_stats_;
    std::lock_guard<std::mutex> lock(mtx_);
    s.submitted         = prod_submitted_;
    s.accepted          = prod_accepted_;
    s.empty_hints       = prod_empty_hints_;
    s.rejected_epoch    = prod_rejected_epoch_;
    s.rejected_range    = prod_rejected_range_;
    s.rejected_overflow = prod_rejected_overflow_;
    s.canceled_reset   += prod_canceled_inbox_;
    return s;
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
        ggml_backend_ptr prefetch_backend;
        ggml_backend_event_ptr prefetch_ready;
        std::shared_ptr<moe_cache_event_pool> event_pool; // LLAMA_MOE_CACHE_EVENT_POOL / LLAMA_MOE_CACHE_EXPERT_EVENTS
        // LLAMA_MOE_CACHE_PREFETCH_INFLIGHT: the prefetch stream's batches in issue order (holding them keeps their
        // events out of the pool until they are found completed)
        llama_moe_inflight_fifo<std::shared_ptr<moe_cache_prefetch_batch>> inflight;
        // LLAMA_MOE_CACHE_PREFETCH_GATE: recorded on the compute stream after a lookup's demand uploads, waited on by the
        // prefetch stream before that lookup's prefetch uploads; one event is enough, as the wait is queued before the
        // next record and captures the record it follows
        ggml_backend_event_ptr demand_done;
        // LLAMA_MOE_CACHE_PUMP (llama-moe-pump.h): this device's prefetch uploads go through a worker thread, in chunks,
        // behind the demand uploads. pump is declared after its io and destroyed (stopped) first
        std::unique_ptr<moe_cache_pump_io> pump_io;
        std::unique_ptr<llama_moe_pump>    pump;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t canon = -1;                 // the first layer with the same expert tensors (itself if none): its keys and slots
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<int32_t> prefetch_slots; // mutable slot map, separate from the async copy source
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    // 0025: device copies of the expert biases of the cached layers (gpt-oss), see init_device_biases
    std::unordered_map<const ggml_tensor *, ggml_tensor *> bias_copies; // host expert bias -> its copy on the layer's device
    std::vector<ggml_context_ptr>        bias_ctxs;
    std::vector<ggml_backend_buffer_ptr> bias_bufs;

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    enum class prefetch_mode_t {
        NONE,
        REPLAY,
        LIVE,
    };

    bool no_alloc_ = false;
    prefetch_mode_t prefetch_mode = prefetch_mode_t::NONE;
    bool prefetch_uploader_ready = false;

    std::unique_ptr<FILE, decltype(&fclose)> prefetch_file{nullptr, fclose};
    std::deque<moe_cache_hint> hints;
    size_t prefetch_lead = 1;
    // LLAMA_MOE_CACHE_PREFETCH_BUDGET=<B>: at most B expert uploads issued per lookup (and per pump call), earliest
    // target first; the rest stay open and are issued at a later lookup. 0 (default): no budget
    size_t prefetch_budget = 0;
    // LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=<K>: at each issue (lookup or pump call), at most K - (experts still queued on
    // the device's prefetch stream) uploads are added, earliest target first; the rest are carried (live) or issued
    // again (replay) like the budget's. Needs 0013's event query. 0: no cap. Default (0016): 1 for live prefetch (the
    // shadow's hints), 0 for replay
    size_t prefetch_inflight = 0;
    ggml_backend_cuda_event_query_t event_query = nullptr;
    std::vector<int64_t> inflight_room; // per device, for the current issue call: uploads left under the cap, -1 = not asked
    // LLAMA_MOE_CACHE_PREFETCH_GATE=1: a lookup's prefetch uploads wait (on the GPU) for its demand uploads
    bool prefetch_gate = false;
    bool gate_armed    = false; // the current lookup recorded its device's demand_done
    // LLAMA_MOE_CACHE_PUMP=1: see llama-moe-pump.h. pump_cap: experts queued or in flight at most (the in-flight cap's
    // value, default 3). pump_abort: a copy still in flight when its target lookup has passed is abandoned and its slot
    // freed (LLAMA_MOE_CACHE_PUMP_LATE=abort, the default) or finished and kept (=finish). LLAMA_MOE_CACHE_HINT_TOPK=<k>:
    // only the first k experts of a hint are prefetched (0: all)
    bool   pump_on    = false;
    bool   pump_abort = true;
    size_t pump_cap   = 3;
    size_t hint_topk  = 0;
    // LLAMA_MOE_CACHE_REPLAY_TOKEN_LEAD=1: a replay issues no hint of a later token (a live predictor has none before
    // the token is sampled); the lead then ends at the current token's last layer
    bool   replay_token_lead = false;
    std::vector<llama_moe_pump_item_ptr> pump_dropped, pump_aborting;
    uint64_t prefetch_lookup = 0;
    bool prefetch_eof = false;
    bool prefetch_enabled = false;
    moe_cache_prefetch_stats prefetch_stats;
    std::vector<moe_cache_lru::fill> prefetch_fills;
    // LLAMA_MOE_CACHE_EXPERT_EVENTS=1: one event per prefetched expert, uploaded in hint order (the shadow's descending
    // score), so the target waits only for the expert it reads, not for the whole visit's batch. Implies the event pool.
    bool expert_events = false;
    std::vector<std::shared_ptr<moe_cache_prefetch_batch>> prefetch_batches;
    std::vector<moe_cache_lru::fill> one_fill;

    llama_moe_hint_queue live_queue;
    llama_moe_cache_ubatch_info ubatch_info;
    std::vector<llama_moe_hint_queue::issued_hint> live_issued;
    mutable bool stats_logged = false;

    // LLAMA_MOE_CACHE_CLOCK (llama-moe-clock.h): started at the first lookup, finished in log_stats
    std::unique_ptr<llama_moe_clock> clock;
    bool clock_tried = false;
    llama_moe_clock_cpu clock_cpu; // the current lookup's CPU sections (issue_hint_upload adds to the issue parts)
    uint64_t clock_epoch = 0;
    int32_t  clock_pos   = INT32_MIN;
    int32_t  clock_visit = -1;  // the current lookup's visit within its token
    int32_t  clock_issue_pos = -1, clock_issue_visit = -1; // where the live prefetches being issued come from
    bool     clock_pumped = false;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)), no_alloc_(no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        const char * prefetch_path = getenv("LLAMA_MOE_CACHE_PREFETCH");
        if (prefetch_path && !*prefetch_path) {
            prefetch_path = nullptr;
        }
        if (devices.empty()) {
            if (prefetch_path) {
                LLAMA_LOG_WARN("llama_moe_cache: prefetch disabled (no CUDA cache device)\n");
                return;
            }
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        // a layer whose expert tensors are those of an earlier layer (the unrolled passes of a looped layer, e.g. inkling2_loop)
        // shares that layer's keys and slots: the same expert is cached once, and a later pass hits what an earlier one loaded
        std::vector<int32_t> aliases;
        std::vector<int32_t> canon_group(model.layers.size(), -1);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            int32_t canon = (int32_t) il;
            for (size_t jl = 0; jl < il && canon == (int32_t) il; ++jl) {
                if (layers[jl].canon == (int32_t) jl && llama_moe_cache_layer_experts(model.layers[jl]) == experts) {
                    canon = (int32_t) jl;
                }
            }
            layers[il].canon = canon;
            if (canon != (int32_t) il) {
                aliases.push_back((int32_t) il);
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            canon_group[il] = (int32_t) (it - groups.begin());
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            if (prefetch_path) {
                LLAMA_LOG_WARN("llama_moe_cache: prefetch disabled (no cache groups)\n");
            }
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            if (prefetch_path && std::strcmp(path, prefetch_path) == 0) {
                throw std::runtime_error("the MoE cache trace and prefetch paths must differ");
            }
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        for (int32_t il : aliases) {
            const int32_t ig = canon_group[layers[il].canon];
            if (ig >= 0 && groups[ig].n_slots > 0) {
                n_tensors_host += n_zero > 0 ? 3 : 1;
            }
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }
        for (int32_t il : aliases) {
            layer & l = layers[il];
            const layer & c = layers[l.canon];
            if (c.ig < 0) {
                continue;
            }
            const group & g = groups[c.ig];
            l.ig      = c.ig;
            l.experts = c.experts;
            l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
            ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
            layer_of[l.slot_map] = { il, false };
            buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            if (n_zero > 0) {
                l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                layer_of[l.slot_map_cpu] = { il, true };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        init_device_biases(model, no_alloc);

        if (prefetch_path) {
            init_prefetch_replay(prefetch_path, no_alloc);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    bool read_prefetch_header(FILE * file) const {
        char magic[4];
        uint32_t header[3];
        if (fread(magic, 1, sizeof(magic), file) != sizeof(magic) || std::memcmp(magic, "MCT1", 4) != 0 ||
                fread(header, sizeof(uint32_t), 3, file) != 3 ||
                header[0] != layers.size() || header[1] != (uint32_t) n_expert_used || header[2] > layers.size()) {
            return false;
        }

        for (uint32_t i = 0; i < header[2]; ++i) {
            uint32_t group_header[3];
            uint64_t metadata[5]; // split, split_sum, host bytes, device host bytes, alignment
            uint32_t n_tensors;
            if (fread(group_header, sizeof(uint32_t), 3, file) != 3 || group_header[2] > layers.size() ||
                    fseek(file, group_header[2]*sizeof(uint32_t), SEEK_CUR) != 0 ||
                    fread(metadata, sizeof(uint64_t), 5, file) != 5 ||
                    fread(&n_tensors, sizeof(uint32_t), 1, file) != 1 || n_tensors > 4 ||
                    fread(metadata, sizeof(uint64_t), n_tensors, file) != n_tensors) {
                return false;
            }
        }
        return true;
    }

    bool init_prefetch_uploader(bool no_alloc, size_t lead_override = 0, bool live = false) {
        if (no_alloc) {
            return false;
        }
        if (prefetch_uploader_ready) {
            if (lead_override > 0) {
                prefetch_lead = lead_override;
            }
            return true;
        }

        if (lead_override > 0) {
            if (lead_override > LLAMA_MAX_LAYERS) {
                LLAMA_LOG_WARN("llama_moe_cache: prefetch disabled (lead must be 1 to %d)\n", LLAMA_MAX_LAYERS);
                return false;
            }
            prefetch_lead = lead_override;
        } else if (const char * lead = getenv("LLAMA_MOE_CACHE_LEAD"); lead && *lead) {
            char * end = nullptr;
            const long value = std::strtol(lead, &end, 10);
            if (*end || value < 1 || value > LLAMA_MAX_LAYERS) {
                LLAMA_LOG_WARN("llama_moe_cache: prefetch disabled (LLAMA_MOE_CACHE_LEAD must be 1 to %d)\n", LLAMA_MAX_LAYERS);
                return false;
            }
            prefetch_lead = (size_t) value;
        }
        if (const char * pb = getenv("LLAMA_MOE_CACHE_PREFETCH_BUDGET"); pb && *pb) {
            char * end = nullptr;
            const long value = std::strtol(pb, &end, 10);
            if (*end || value < 0) {
                LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PREFETCH_BUDGET must be >= 0; ignored\n");
            } else {
                prefetch_budget = (size_t) value;
                if (prefetch_budget > 0) {
                    LLAMA_LOG_INFO("llama_moe_cache: prefetch budget = %zu expert uploads per lookup\n", prefetch_budget);
                }
            }
        }
        // live default (0016): a cap of 1 took the 4090's live gain from +2.2% to +6.2% at the same gate, and replay's
        // from +10.0% to +13.1% (results/llamacpp/live_inflight_4090); replay keeps no cap unless asked, so its arms
        // stay comparable with earlier runs
        const bool inflight_default = live;
        prefetch_inflight = inflight_default ? 1 : 0;
        bool inflight_set = false;
        if (const char * pk = getenv("LLAMA_MOE_CACHE_PREFETCH_INFLIGHT"); pk && *pk) {
            char * end = nullptr;
            const long value = std::strtol(pk, &end, 10);
            if (*end || value < 0) {
                LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PREFETCH_INFLIGHT must be >= 0; ignored\n");
            } else {
                prefetch_inflight = (size_t) value;
                inflight_set = true;
            }
        }
        if (const char * pg = getenv("LLAMA_MOE_CACHE_PREFETCH_GATE"); pg && *pg) {
            prefetch_gate = std::atoi(pg) != 0;
        }

        for (device & d : devices) {
            if (!d.buf) {
                continue;
            }
            const ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (reg == nullptr || std::strcmp(ggml_backend_reg_name(reg), "CUDA") != 0 ||
                    d.buft != ggml_backend_dev_buffer_type(dev)) {
                continue;
            }
            d.prefetch_ready.reset(ggml_backend_event_new(dev));
            if (d.prefetch_ready) {
                // LLAMA_PREFETCH_STREAM_PRIO=high|<int>: the expert uploads' stream priority (default: CUDA's lowest)
                const char * uprio = getenv("LLAMA_PREFETCH_STREAM_PRIO");
                const std::string uparams = uprio && *uprio ? std::string("stream_priority=") + uprio : std::string();
                d.prefetch_backend.reset(ggml_backend_dev_init(dev, uparams.empty() ? nullptr : uparams.c_str()));
            }
            if (d.prefetch_backend && prefetch_inflight > 0 && !event_query) {
                event_query = (ggml_backend_cuda_event_query_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_query");
            }
            if (d.prefetch_backend && prefetch_gate) {
                d.demand_done.reset(ggml_backend_event_new(dev));
            }
        }
        if (std::none_of(devices.begin(), devices.end(), [](const device & d) { return bool(d.prefetch_backend); })) {
            LLAMA_LOG_WARN("llama_moe_cache: prefetch disabled (no CUDA cache device with events)\n");
            return false;
        }
        inflight_room.assign(devices.size(), -1);
        if (prefetch_inflight > 0) {
            if (!event_query) {
                LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PREFETCH_INFLIGHT ignored (no CUDA event query; needs 0013)\n");
                prefetch_inflight = 0;
            } else {
                LLAMA_LOG_INFO("llama_moe_cache: prefetch inflight = %zu experts queued on the prefetch stream at most%s\n",
                    prefetch_inflight, inflight_set ? "" : " (live default; LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=0 for no cap)");
            }
        } else if (inflight_default) {
            LLAMA_LOG_INFO("llama_moe_cache: prefetch inflight = 0 (no cap, set by LLAMA_MOE_CACHE_PREFETCH_INFLIGHT; live default is 1)\n");
        }
        if (prefetch_gate) {
            if (std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.prefetch_backend && !d.demand_done; })) {
                LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PREFETCH_GATE ignored (cannot create its event)\n");
                prefetch_gate = false;
            } else {
                LLAMA_LOG_INFO("llama_moe_cache: prefetch gate = 1 (a lookup's prefetch uploads wait for its demand uploads)\n");
            }
        }
        {
            auto env_on = [](const char * name) { const char * v = getenv(name); return v && *v && std::atoi(v) != 0; };
            expert_events = env_on("LLAMA_MOE_CACHE_EXPERT_EVENTS");
            const bool pool = expert_events || env_on("LLAMA_MOE_CACHE_EVENT_POOL");
            for (device & d : devices) {
                if (pool && d.prefetch_backend) {
                    d.event_pool = std::make_shared<moe_cache_event_pool>();
                }
            }
            LLAMA_LOG_INFO("llama_moe_cache: upload events: pool = %d, per expert = %d\n", pool ? 1 : 0, expert_events ? 1 : 0);
        }

        init_pump(inflight_set);

        bool pageable = false;
        for (group & g : groups) {
            const device & d = devices[g.id];
            if (!d.prefetch_backend || g.n_slots == 0) {
                continue;
            }
            g.lru.prefetched.resize(g.n_slots);
            const auto host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.prefetch_slots.assign(g.lru.n_expert, g.lru.empty);
                if (g.lru.slot_map[il] != nullptr) {
                    std::copy_n(g.lru.slot_map[il], g.lru.n_expert, l.prefetch_slots.data());
                }
                g.lru.slot_map[il] = l.prefetch_slots.data();
                for (const ggml_tensor * w : l.experts) {
                    pageable |= host_buft == nullptr || ggml_backend_buffer_get_type(w->buffer) != host_buft;
                }
            }
        }
        prefetch_uploader_ready = true;
        if (pageable) {
            LLAMA_LOG_WARN("llama_moe_cache: some prefetch sources are outside CUDA_Host; pageable copies can limit overlap\n");
        }
        return true;
    }

    // LLAMA_MOE_CACHE_PUMP=1 (llama-moe-pump.h): prefetch uploads through a worker thread, in chunks, behind demand.
    //   LLAMA_MOE_CACHE_PUMP_CHUNK_KIB  chunk size (default 2048)
    //   LLAMA_MOE_CACHE_PUMP_DEPTH      chunks queued on the stream at most (default 1)
    //   LLAMA_MOE_CACHE_PUMP_LATE       abort (default) | finish: a copy in flight when its target lookup has passed
    //   LLAMA_MOE_CACHE_PREFETCH_INFLIGHT  experts queued or in flight at most (default 3 with the pump)
    //   LLAMA_MOE_CACHE_HINT_TOPK       prefetch only the first k experts of a hint (default 0: all)
    //   LLAMA_MOE_CACHE_REPLAY_TOKEN_LEAD=1  a replay does not look past the current token
    void init_pump(bool inflight_set) {
        auto env_on  = [](const char * name) { const char * v = getenv(name); return v && *v && std::atoi(v) != 0; };
        auto env_num = [](const char * name, long def) {
            const char * v = getenv(name);
            if (!(v && *v)) {
                return def;
            }
            char * end = nullptr;
            const long x = std::strtol(v, &end, 10);
            return *end || x < 0 ? def : x;
        };
        hint_topk         = (size_t) env_num("LLAMA_MOE_CACHE_HINT_TOPK", 0);
        replay_token_lead = env_on("LLAMA_MOE_CACHE_REPLAY_TOKEN_LEAD");
        if (hint_topk > 0 || replay_token_lead) {
            LLAMA_LOG_INFO("llama_moe_cache: hint top-k = %zu (0: all), replay token lead = %d\n", hint_topk, replay_token_lead ? 1 : 0);
        }
        if (!env_on("LLAMA_MOE_CACHE_PUMP")) {
            return;
        }
        device * dev = nullptr;
        size_t n_dev = 0;
        for (device & d : devices) {
            if (d.prefetch_backend) {
                dev = &d;
                n_dev++;
            }
        }
        const char * why = nullptr;
        ggml_backend_cuda_event_query_t query = event_query;
        if (n_dev != 1 || devices.size() != 1) {
            why = "one cache device is supported";
        } else {
            const ggml_backend_dev_t gdev = ggml_backend_get_device(dev->backend);
            // the worker thread makes CUDA calls without selecting a device, so the device must be the default one
            if (std::strcmp(ggml_backend_dev_name(gdev), "CUDA0") != 0) {
                why = "the cache device must be CUDA0";
            } else if (!query) {
                query = (ggml_backend_cuda_event_query_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(gdev), "ggml_backend_cuda_event_query");
                if (!query) {
                    why = "no CUDA event query (needs 0013)";
                }
            }
        }
        if (why) {
            LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PUMP ignored (%s)\n", why);
            return;
        }
        const size_t chunk = (size_t) std::max(64L, env_num("LLAMA_MOE_CACHE_PUMP_CHUNK_KIB", 2048)) * 1024;
        const int    depth = (int) std::min(8L, std::max(1L, env_num("LLAMA_MOE_CACHE_PUMP_DEPTH", 1)));
        const char * late  = getenv("LLAMA_MOE_CACHE_PUMP_LATE");
        pump_abort = !(late && std::strcmp(late, "finish") == 0);
        pump_cap   = inflight_set && prefetch_inflight > 0 ? prefetch_inflight : 3;
        // the pump has its own cap and holds: the stream FIFO's cap, the gate and the per-batch events do not apply
        prefetch_inflight = 0;
        prefetch_gate     = false;
        expert_events     = true;
        const ggml_backend_dev_t gdev = ggml_backend_get_device(dev->backend);
        auto io = std::make_unique<moe_cache_pump_io>();
        io->stream = dev->prefetch_backend.get();
        io->query  = query;
        io->demand_done_ev.reset(ggml_backend_event_new(gdev));
        for (int i = 0; i < depth; ++i) {
            io->pace.emplace_back(ggml_backend_event_new(gdev));
        }
        if (!io->demand_done_ev || std::any_of(io->pace.begin(), io->pace.end(), [](const ggml_backend_event_ptr & e) { return !e; })) {
            LLAMA_LOG_WARN("llama_moe_cache: LLAMA_MOE_CACHE_PUMP ignored (cannot create its events)\n");
            return;
        }
        if (!dev->event_pool) {
            dev->event_pool = std::make_shared<moe_cache_event_pool>();
        }
        dev->pump_io = std::move(io);
        dev->pump    = std::make_unique<llama_moe_pump>(chunk, depth);
        dev->pump->start(dev->pump_io.get());
        pump_on = true;
        prefetch_stats.pump = dev->pump.get();
        LLAMA_LOG_INFO("llama_moe_cache: pump: on, chunk = %zu KiB, depth = %d, cap = %zu experts queued or in flight, late = %s\n",
            chunk / 1024, depth, pump_cap, pump_abort ? "abort" : "finish");
    }

    // LLAMA_MOE_CACHE_PUMP: the lookups up to `target` are behind us. A queued copy for one of them is dropped and its
    // slot freed (nothing was written to it). The copy in flight is abandoned (pump_abort) and its slot freed too; its
    // batch stays on the slot, so that whoever takes the slot next first lets the pump stop and waits for the chunks
    // already queued (moe_cache_pump_settle)
    void pump_sweep(int64_t target) {
        for (device & d : devices) {
            if (!d.pump) {
                continue;
            }
            pump_dropped.clear();
            pump_aborting.clear();
            d.pump->drop_passed(target, pump_abort, pump_dropped, pump_aborting);
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto & it : pass == 0 ? pump_dropped : pump_aborting) {
                    const auto * pi = static_cast<const moe_cache_pump_item *>(it.get());
                    group & g = groups[pi->ig];
                    auto & ps = g.lru.prefetched[pi->slot];
                    if (!ps.batch || ps.batch->item != it) {
                        continue; // the slot was taken over meanwhile
                    }
                    ps.lookup = 0;
                    if (pass == 0) {
                        // nothing of this copy was written; the copy before it (pred) may still be on the stream, and
                        // whoever takes the slot next waits for it
                        std::shared_ptr<moe_cache_prefetch_batch> pred = std::move(ps.batch->pred);
                        ps.batch = std::move(pred);
                    }
                    g.lru.release(pi->slot);
                    prefetch_stats.pump_released++;
                }
            }
            pump_dropped.clear();
            pump_aborting.clear();
        }
    }

    void init_prefetch_replay(const char * path, bool no_alloc) {
        if (!init_prefetch_uploader(no_alloc)) {
            return;
        }
        prefetch_file.reset(fopen(path, "rb"));
        if (!prefetch_file || !read_prefetch_header(prefetch_file.get())) {
            stop_prefetch("cannot read MCT1 header");
            return;
        }
        prefetch_mode    = prefetch_mode_t::REPLAY;
        prefetch_enabled = true;
        LLAMA_LOG_INFO("llama_moe_cache: replay prefetch enabled, lead = %zu lookups\n", prefetch_lead);
    }

    bool init_live_prefetch(const llama_moe_hint_queue_config & cfg) {
        if (no_alloc_) {
            return false;
        }
        if (prefetch_mode == prefetch_mode_t::REPLAY) {
            LLAMA_LOG_WARN("llama_moe_cache: live prefetch not enabled (LLAMA_MOE_CACHE_PREFETCH replay is active)\n");
            return false;
        }
        if (cpu_share > 0.0f) {
            LLAMA_LOG_WARN("llama_moe_cache: live prefetch requires uploads-only cache (cpu_share == 0)\n");
            return false;
        }
        if (cfg.schedule_target_slot.empty()) {
            LLAMA_LOG_WARN("llama_moe_cache: live prefetch disabled (empty schedule)\n");
            return false;
        }
        for (uint32_t slot : cfg.schedule_target_slot) {
            if (slot >= layers.size() || layers[slot].ig < 0) {
                LLAMA_LOG_WARN("llama_moe_cache: live prefetch disabled (layer slot %u is not cached)\n", slot);
                return false;
            }
        }
        if (!init_prefetch_uploader(no_alloc_, cfg.lead, /*live =*/ true)) {
            return false;
        }
        llama_moe_hint_queue_config resolved = cfg;
        resolved.lead = prefetch_lead;
        live_queue.configure(resolved);
        prefetch_mode    = prefetch_mode_t::LIVE;
        prefetch_enabled = true;
        LLAMA_LOG_INFO("llama_moe_cache: live prefetch enabled, lead = %zu lookups, queue_cap = %zu, gate = %.4f, discard = %d\n",
            prefetch_lead, resolved.capacity, resolved.gate, resolved.discard_hints ? 1 : 0);
        return true;
    }

    void reset_live_hints(uint64_t new_epoch) {
        live_queue.reset(new_epoch);
        if (pump_on) {
            pump_sweep(INT64_MAX); // the old sequence's queued copies
        }
        // Release reservation protection for pending prefetches while keeping CUDA events alive for safe synchronization.
        for (group & g : groups) {
            for (auto & slot : g.lru.prefetched) {
                slot.lookup = 0;
            }
        }
    }

    // t_pos / t_visit / t_lead: the hint's target and lead (live hints), for LLAMA_MOE_CACHE_CLOCK only
    bool issue_hint_upload(const group & current_group, int32_t current_layer, int32_t target_layer,
            const std::vector<int32_t> & hint_ids, uint64_t dest_lookup,
            int32_t t_pos = -1, int32_t t_visit = -1, int32_t t_lead = -1,
            size_t cap = SIZE_MAX, size_t * n_uploaded = nullptr, bool * cut = nullptr) {
        if (n_uploaded) {
            *n_uploaded = 0;
        }
        if (cut) {
            *cut = false;
        }
        if (target_layer < 0 || (size_t) target_layer >= layers.size() || layers[target_layer].ig < 0) {
            return true;
        }
        const int32_t il = layers[target_layer].canon;
        const layer & l = layers[il];
        group & g = groups[l.ig];
        device & d = devices[g.id];
        if (g.lru.prefetched.empty()) {
            return true;
        }

        prefetch_fills.clear();
        prefetch_batches.clear();
        std::shared_ptr<moe_cache_prefetch_batch> batch;
        size_t i_hint = 0;
        for (int32_t e : hint_ids) {
            if (hint_topk > 0 && i_hint++ >= hint_topk) {
                break; // LLAMA_MOE_CACHE_HINT_TOPK
            }
            if (e < 0 || e >= g.lru.n_expert || g.lru.slot_map[il][e] < g.n_slots) {
                continue;
            }
            if (prefetch_fills.size() >= cap) {
                // LLAMA_MOE_CACHE_PREFETCH_BUDGET: uploads of this hint are left for a later lookup
                if (cut) {
                    *cut = true;
                }
                break;
            }
            const int32_t s = g.lru.victim(&g == &current_group ? current_layer : -1, prefetch_lookup);
            if (s < 0) {
                break;
            }
            if (!batch || expert_events) {
                const int64_t t_ev = clock ? ggml_time_us() : 0;
                const ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                ggml_backend_event_ptr event(d.event_pool ? d.event_pool->get(dev) : ggml_backend_event_new(dev));
                if (!event) {
                    return false;
                }
                batch = std::make_shared<moe_cache_prefetch_batch>();
                batch->event = std::move(event);
                batch->pool  = d.event_pool;
                prefetch_batches.push_back(batch);
                if (clock) {
                    clock_cpu.issue_event += ggml_time_us() - t_ev;
                    clock_cpu.issued_batches++;
                }
            }
            const float crf = g.lru.decayed_crf(il, g.lru.make_key(il, e));
            const int c = crf < 1.0f ? 0 : std::min(moe_cache_lru::n_class - 1, (int) std::log2(crf));
            // Reusing an expired slot is ordered after its old upload on the same stream.
            if (g.lru.replace(il, e, s, c)) {
                prefetch_stats.prefetch_evictions++;
            }
            if (pump_on && d.pump) {
                // LLAMA_MOE_CACHE_PUMP: that order only holds for what is already on the stream. The slot's previous
                // copy may be queued or in flight in the pump: it is stopped here, and if it wrote anything the new
                // batch remembers it (pred), in case the new copy is done by another stream after all
                auto & old = g.lru.prefetched[s].batch;
                if (old && !old->joined) {
                    if (old->item) {
                        if (prefetch_stats.pump->retire(old->item) == llama_moe_pump::hit_t::WAIT) {
                            batch->pred = old;
                        } else {
                            batch->pred = old->pred;
                        }
                    } else {
                        batch->pred = old;
                    }
                    if (batch->pred) {
                        batch->pred->pred.reset(); // one is enough: its event follows everything queued before it
                    }
                }
            }
            g.lru.prefetched[s] = {batch, dest_lookup};
            prefetch_fills.push_back({e, s});
        }
        if (prefetch_fills.empty()) {
            return true;
        }

        if (pump_on && d.pump) {
            // LLAMA_MOE_CACHE_PUMP: hand each expert to the pump (one item and one event per expert, in hint order).
            // Its event is recorded by the pump's worker after the last chunk is queued
            size_t bytes = 0;
            for (size_t i = 0; i < prefetch_fills.size(); ++i) {
                const moe_cache_lru::fill & f = prefetch_fills[i];
                auto item = std::make_shared<moe_cache_pump_item>();
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = w->nb[2];
                    item->segs.push_back({ g.banks[ip], f.slot*expert_size, (const uint8_t *) w->data + f.expert*expert_size, expert_size });
                    bytes += expert_size;
                }
                item->target = (int64_t) dest_lookup;
                item->rank   = (int32_t) i;
                item->done   = prefetch_batches[i]->event.get();
                item->keep   = prefetch_batches[i];
                item->ig     = (int32_t) (&g - groups.data());
                item->slot   = f.slot;
                prefetch_batches[i]->item = item;
                d.pump->push(item);
            }
            prefetch_batches.clear();
            prefetch_stats.issued += prefetch_fills.size();
            prefetch_stats.bytes  += bytes;
            if (n_uploaded) {
                *n_uploaded = prefetch_fills.size();
            }
            return true;
        }

        // On another device, earlier graph splits can still read the bank.
        const int64_t t_rd = clock ? ggml_time_us() : 0;
        if (current_group.id != g.id) {
            ggml_backend_event_record(d.prefetch_ready.get(), d.backend);
            ggml_backend_event_wait(d.prefetch_backend.get(), d.prefetch_ready.get());
        }
        // LLAMA_MOE_CACHE_PREFETCH_GATE: the lookup's first prefetch upload on its own device waits for its demand uploads
        if (gate_armed && current_group.id == g.id) {
            ggml_backend_event_wait(d.prefetch_backend.get(), d.demand_done.get());
            gate_armed = false;
            prefetch_stats.gate_waits++;
        }
        if (clock) {
            clock_cpu.issue_record += ggml_time_us() - t_rd;
        }
        size_t bytes = 0;
        ggml_backend_t copy_stream = d.prefetch_backend.get();
        auto clock_begin = [&](moe_cache_prefetch_batch & b) {
            if (clock) {
                b.clock_id = clock->batch_begin(copy_stream, ggml_time_us(), t_pos, t_visit, target_layer, t_lead,
                        clock_issue_pos, clock_issue_visit, clock_pumped);
            }
        };
        auto clock_end = [&](const moe_cache_prefetch_batch & b, size_t n, size_t nb) {
            if (clock && b.clock_id >= 0) {
                clock->batch_end(b.clock_id, copy_stream, (int32_t) n, nb);
            }
        };
        // the upload calls and the event record (with the clock's own marks, timed with the record) of one batch
        auto upload_batch = [&](moe_cache_prefetch_batch & b, const std::vector<moe_cache_lru::fill> & f) {
            const int64_t t0 = clock ? ggml_time_us() : 0;
            clock_begin(b);
            const int64_t t1 = clock ? ggml_time_us() : 0;
            const size_t nb = upload(copy_stream, l, g, f);
            const int64_t t2 = clock ? ggml_time_us() : 0;
            ggml_backend_event_record(b.event.get(), copy_stream);
            clock_end(b, f.size(), nb);
            if (clock) {
                clock_cpu.issue_upload += t2 - t1;
                clock_cpu.issue_record += (t1 - t0) + (ggml_time_us() - t2);
            }
            return nb;
        };
        if (expert_events) {
            // hint order, one upload and one event per expert
            for (size_t i = 0; i < prefetch_fills.size(); ++i) {
                one_fill.assign(1, prefetch_fills[i]);
                bytes += upload_batch(*prefetch_batches[i], one_fill);
            }
        } else {
            std::sort(prefetch_fills.begin(), prefetch_fills.end(),
                    [](const moe_cache_lru::fill & a, const moe_cache_lru::fill & b) { return a.expert < b.expert; });
            bytes = upload_batch(*batch, prefetch_fills);
        }
        if (prefetch_inflight > 0) {
            for (const auto & b : prefetch_batches) {
                d.inflight.push(b, expert_events ? 1 : prefetch_fills.size());
            }
        }
        prefetch_batches.clear();
        prefetch_stats.issued += prefetch_fills.size();
        prefetch_stats.bytes  += bytes;
        if (n_uploaded) {
            *n_uploaded = prefetch_fills.size();
        }
        return true;
    }

    // the device whose prefetch stream uploads the experts of target_layer, -1 if it is not prefetched
    int32_t prefetch_device_of(int32_t target_layer) const {
        if (target_layer < 0 || (size_t) target_layer >= layers.size() || layers[target_layer].ig < 0) {
            return -1;
        }
        const group & g = groups[layers[layers[target_layer].canon].ig];
        return g.lru.prefetched.empty() ? -1 : g.id;
    }

    // LLAMA_MOE_CACHE_PREFETCH_INFLIGHT: uploads the current issue call may still add on device dev (SIZE_MAX without a
    // cap); its stream is asked for its queued experts once per issue call (begin_issue resets that)
    void begin_issue() {
        std::fill(inflight_room.begin(), inflight_room.end(), -1);
    }
    bool capped() const {
        return prefetch_inflight > 0 || pump_on;
    }
    size_t inflight_left(int32_t dev) {
        if (pump_on && dev >= 0 && devices[dev].pump) {
            // LLAMA_MOE_CACHE_PUMP: room under the pump's cap (experts queued or in flight), asked once per issue call
            int64_t & room = inflight_room[dev];
            if (room < 0) {
                const size_t occ = devices[dev].pump->occupancy();
                prefetch_stats.inflight_issues      += 1;
                prefetch_stats.inflight_pending_sum += occ;
                prefetch_stats.inflight_full        += occ >= pump_cap ? 1 : 0;
                room = (int64_t) (pump_cap > occ ? pump_cap - occ : 0);
            }
            return (size_t) room;
        }
        if (prefetch_inflight == 0 || dev < 0) {
            return SIZE_MAX;
        }
        int64_t & room = inflight_room[dev];
        if (room < 0) {
            const int64_t t0 = ggml_time_us();
            size_t nq = 0;
            const size_t pend = devices[dev].inflight.pending([&](const std::shared_ptr<moe_cache_prefetch_batch> & b) {
                return event_query(b->event.get()) != 0; // 1: completed, -1: error, not waited on
            }, &nq);
            prefetch_stats.inflight_query_us    += ggml_time_us() - t0;
            prefetch_stats.inflight_queries     += nq;
            prefetch_stats.inflight_issues      += 1;
            prefetch_stats.inflight_pending_sum += pend;
            prefetch_stats.inflight_full        += pend >= prefetch_inflight ? 1 : 0;
            room = (int64_t) llama_moe_inflight_cap(SIZE_MAX, prefetch_inflight, pend);
        }
        return (size_t) room;
    }

    // after one hint's issue under the budget (left) and the in-flight room of its device: charge both, and count a cut
    // (cut_budget / cut_inflight: this issue call had one). Returns true if the hint was cut.
    bool charge_issue(int32_t dev, size_t room, size_t n_up, bool cut, size_t & left, bool & cut_budget, bool & cut_inflight,
            bool unstarted, bool first_issue) {
        if (prefetch_budget > 0) {
            left -= std::min(left, n_up);
        }
        if (capped() && dev >= 0) {
            inflight_room[dev] -= (int64_t) std::min(room, n_up);
        }
        if (!cut) {
            return false;
        }
        // the cap passed was min(budget left, room): the smaller one cut it (a tie counts as the in-flight cap's)
        const bool by_inflight = capped() && room <= (prefetch_budget > 0 ? left + n_up : SIZE_MAX);
        if (by_inflight) {
            prefetch_stats.inflight_carried++;
            prefetch_stats.inflight_unstarted += unstarted && first_issue ? 1 : 0;
            cut_inflight = true;
        } else {
            prefetch_stats.budget_carried++;
            prefetch_stats.budget_unstarted += unstarted && first_issue ? 1 : 0;
            cut_budget = true;
        }
        return true;
    }

    void issue_live_prefetch(const group & current_group, int32_t current_layer, int32_t cur_pos, int32_t cur_visit, int64_t now_us) {
        live_queue.collect_to_issue(cur_pos, cur_visit, now_us, live_issued);
        clock_issue_pos   = cur_pos;
        clock_issue_visit = cur_visit;
        clock_pumped      = current_layer < 0; // pump_live_prefetch, at the sampling hook
        begin_issue();
        const bool limited = prefetch_budget > 0 || capped();
        size_t left = prefetch_budget > 0 ? prefetch_budget : SIZE_MAX;
        bool   cut_budget = false, cut_inflight = false;
        for (const auto & item : live_issued) {
            size_t n_up = 0;
            bool   cut  = false;
            const int32_t dev  = capped() ? prefetch_device_of(item.target_slot) : -1;
            const size_t  room = inflight_left(dev);
            const bool ok = issue_hint_upload(current_group, current_layer, item.target_slot, item.ids, prefetch_lookup + item.lead,
                        item.pos, item.visit, (int32_t) item.lead, std::min(left, room), &n_up, &cut);
            if (ok && limited) {
                const bool unstarted = n_up == 0;
                if (charge_issue(dev, room, n_up, cut, left, cut_budget, cut_inflight, unstarted, item.first_issue)) {
                    live_queue.carry(item, unstarted);
                }
            }
            if (!ok) {
                LLAMA_LOG_WARN("llama_moe_cache: live prefetch stopped at lookup %llu (CUDA event unavailable)\n",
                    (unsigned long long) prefetch_lookup);
                prefetch_mode = prefetch_mode_t::NONE;
                return;
            }
        }
        prefetch_stats.budget_cut_lookups   += cut_budget   ? 1 : 0;
        prefetch_stats.inflight_cut_lookups += cut_inflight ? 1 : 0;
    }

    // LLAMA_MOE_CACHE_CLOCK=1|2, LLAMA_MOE_CACHE_CLOCK_DUMP=<path> (implies 1), LLAMA_MOE_CACHE_CLOCK_MARKS=<n>
    void start_clock(ggml_backend_t backend) {
        const char * lv   = getenv("LLAMA_MOE_CACHE_CLOCK");
        const char * path = getenv("LLAMA_MOE_CACHE_CLOCK_DUMP");
        int level = lv && *lv ? std::atoi(lv) : 0;
        if (level <= 0 && path && *path) {
            level = 1;
        }
        if (level <= 0) {
            return;
        }
        const char * mk = getenv("LLAMA_MOE_CACHE_CLOCK_MARKS");
        const long long n_marks = mk && *mk ? std::atoll(mk) : 131072;
        if (devices.size() != 1) {
            LLAMA_LOG_WARN("llama_moe_cache: clock: off (%zu cache devices; one is supported)\n", devices.size());
            return;
        }
        const int64_t t0 = ggml_time_us();
        auto timer = llama_moe_clock_cuda_timer(ggml_backend_get_device(backend), (size_t) std::max(16LL, n_marks));
        if (!timer) {
            LLAMA_LOG_WARN("llama_moe_cache: clock: off (no CUDA timing events on this backend)\n");
            return;
        }
        FILE * dump = nullptr;
        if (path && *path) {
            dump = std::fopen(path, "w");
            if (!dump) {
                LLAMA_LOG_WARN("llama_moe_cache: clock: cannot open the dump '%s'\n", path);
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: clock: on, level = %d, marks = %zu (created in %.1f ms), dump = '%s'\n", level,
                timer->capacity(), (ggml_time_us() - t0) / 1000.0, dump ? path : "");
        clock = std::make_unique<llama_moe_clock>(std::move(timer), level, dump);
    }

    void finish_clock() const {
        if (!clock || clock->finished()) {
            return;
        }
        for (const device & d : devices) {
            ggml_backend_synchronize(d.backend);
            if (d.prefetch_backend) {
                ggml_backend_synchronize(d.prefetch_backend.get());
            }
        }
        clock->finish();
        clock->log();
    }

    void stop_prefetch(const char * reason) {
        LLAMA_LOG_WARN("llama_moe_cache: prefetch stopped at lookup %llu (%s)\n", (unsigned long long) prefetch_lookup, reason);
        prefetch_file.reset();
        hints.clear();
    }

    void read_hints(size_t count) {
        while (hints.size() < count && !prefetch_eof) {
            FILE * file = prefetch_file.get();
            int32_t record[3];
            const size_t n = fread(record, 1, sizeof(record), file);
            if (n == 0 && feof(file) && !ferror(file)) {
                prefetch_eof = true;
                return;
            }
            if (n != sizeof(record) || record[0] < 0 || (size_t) record[0] >= layers.size()) {
                stop_prefetch("invalid MCT1 record or layer");
                return;
            }
            const int32_t il = record[0];
            const int32_t n_used = record[1];
            const int32_t n_ids = record[2];
            const layer & l = layers[il];
            if (l.ig < 0 || !llama_moe_mct1_record_size_ok(n_used, n_ids, n_expert_used, (int32_t) max_batch)) {
                stop_prefetch("invalid MCT1 record size or uncached layer");
                return;
            }
            moe_cache_hint hint{il, std::vector<int32_t>(n_ids)};
            if (n_ids > 0 && (fread(hint.ids.data(), sizeof(int32_t), hint.ids.size(), file) != hint.ids.size() ||
                    std::any_of(hint.ids.begin(), hint.ids.end(), [&](int32_t e) { return e < 0 || e >= groups[l.ig].lru.n_expert; }))) {
                stop_prefetch("invalid MCT1 expert IDs");
                return;
            }
            hints.push_back(std::move(hint));
        }
    }

    void match_hint(int32_t il) {
        read_hints(1);
        if (!prefetch_file) {
            return;
        }
        if (hints.empty()) {
            stop_prefetch("end of MCT1 file");
        } else if (hints.front().layer != il) {
            stop_prefetch("MCT1 layer does not match the cache lookup");
        } else {
            hints.pop_front();
        }
    }

    void issue_prefetch(const group & current_group, int32_t current_layer, int32_t current_layer_slot) {
        read_hints(prefetch_lead);
        if (prefetch_file && prefetch_eof && hints.empty()) {
            stop_prefetch("end of MCT1 file");
            return;
        }
        clock_issue_pos   = ubatch_info.pos;
        clock_issue_visit = clock_visit;
        clock_pumped      = false;
        begin_issue();
        const bool limited = prefetch_budget > 0 || capped();
        size_t left = prefetch_budget > 0 ? prefetch_budget : SIZE_MAX;
        bool   cut_budget = false, cut_inflight = false;
        // LLAMA_MOE_CACHE_REPLAY_TOKEN_LEAD: only the current token's later layers (a single-token lookup of layer il
        // has layers.size() - 1 - il lookups left in its token)
        size_t n_hints = hints.size();
        if (replay_token_lead && current_layer >= 0 && ubatch_info.single_decode) {
            n_hints = std::min(n_hints, layers.size() - 1 - (size_t) current_layer_slot);
        }
        for (size_t i = 0; i < n_hints; ++i) {
            const moe_cache_hint & hint = hints[i];
            size_t n_up = 0;
            bool   cut  = false;
            const int32_t dev  = capped() ? prefetch_device_of(hint.layer) : -1;
            const size_t  room = inflight_left(dev);
            // the replay's target is i + 1 lookups ahead (its visit and token follow from the lookup order); a hint cut
            // by the budget or the in-flight cap is issued again at the next lookup, as every lookup issues its whole
            // lead window
            const bool ok = issue_hint_upload(current_group, current_layer, hint.layer, hint.ids, prefetch_lookup + i + 1,
                        -1, -1, (int32_t) (i + 1), std::min(left, room), &n_up, &cut);
            if (ok && limited) {
                charge_issue(dev, room, n_up, cut, left, cut_budget, cut_inflight, n_up == 0, true);
            }
            if (!ok) {
                stop_prefetch("CUDA event unavailable");
                return;
            }
        }
        prefetch_stats.budget_cut_lookups   += cut_budget   ? 1 : 0;
        prefetch_stats.inflight_cut_lookups += cut_inflight ? 1 : 0;
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        for (device & d : devices) {
            if (d.pump) {
                d.pump->stop(); // before its stream is synchronized and freed
            }
        }
        for (device & d : devices) {
            if (d.prefetch_backend) {
                ggml_backend_synchronize(d.prefetch_backend.get());
            }
        }
        if (!stats_logged) {
            log_stats();
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    // 0025: the expert biases of a cached layer (gpt-oss: gate, up and down, F32 [n_ff, n_expert] each) stay where the
    // model put them, which is host memory with --cpu-moe. Their ADD_ID ops then go to the CPU for small batches, so every
    // decode layer makes three CPU round trips, and each hands its result back with a synchronous upload from the pinned
    // CPU compute buffer (ggml_backend_tensor_copy on cudaStreamPerThread). That upload waits behind an in-flight prefetch
    // copy, so a layer step that overlaps a prefetch ends ~0.16 ms after the copy (the 0020 clock pod, 2026-11-30). The
    // cache keeps a device copy of them (~159 MiB for gpt-oss-120b), and the graph reads it with the cached experts, so
    // the ADD_IDs stay on the GPU and a decode layer has no CPU split. LLAMA_MOE_CACHE_HOST_BIAS=1 keeps the host biases
    // (the graph before 0025).
    void init_device_biases(const llama_model & model, bool no_alloc) {
        const char * env = getenv("LLAMA_MOE_CACHE_HOST_BIAS");
        const bool keep_host = env && *env && std::atoi(env) != 0;
        std::vector<std::vector<ggml_tensor *>> per_dev(devices.size());
        size_t n_found = 0;
        size_t bytes   = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || il >= model.layers.size()) {
                continue;
            }
            const llama_layer & ml = model.layers[il];
            for (ggml_tensor * b : { ml.ffn_gate_exps_b, ml.ffn_up_exps_b, ml.ffn_down_exps_b, ml.ffn_gate_up_exps_b }) {
                if (b == nullptr || !llama_moe_cache_is_host_weight(b)) {
                    continue;
                }
                auto & v = per_dev[groups[l.ig].id];
                if (std::find(v.begin(), v.end(), b) == v.end()) {
                    v.push_back(b);
                    n_found++;
                    bytes += ggml_nbytes(b);
                }
            }
        }
        if (n_found == 0) {
            return;
        }
        if (keep_host) {
            LLAMA_LOG_INFO("llama_moe_cache: expert biases: %zu tensors (%.2f MiB) kept in host memory (LLAMA_MOE_CACHE_HOST_BIAS=1)\n",
                n_found, bytes/1024.0/1024.0);
            return;
        }
        bias_ctxs.resize(devices.size());
        bias_bufs.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            if (per_dev[id].empty()) {
                continue;
            }
            ggml_init_params params = {
                /*.mem_size   =*/ per_dev[id].size()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            bias_ctxs[id].reset(ggml_init(params));
            if (!bias_ctxs[id]) {
                throw std::runtime_error("failed to create the MoE cache bias context");
            }
            for (ggml_tensor * b : per_dev[id]) {
                ggml_tensor * c = ggml_dup_tensor(bias_ctxs[id].get(), b);
                ggml_format_name(c, "moe_cache.%s", b->name);
                bias_copies[b] = c;
            }
            bias_bufs[id] = llama_memory_bufs::alloc_buf(bias_ctxs[id].get(), devices[id].buft, no_alloc, "MoE cache biases");
            // as weights: the scheduler runs the ops that read them on their device
            ggml_backend_buffer_set_usage(bias_bufs[id].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (!no_alloc) {
                for (ggml_tensor * b : per_dev[id]) {
                    if (b->data != nullptr) {
                        ggml_backend_tensor_set(bias_copies[b], b->data, 0, ggml_nbytes(b));
                    }
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: expert biases: %zu tensors (%.2f MiB) copied to the device, their ADD_IDs run there "
            "(LLAMA_MOE_CACHE_HOST_BIAS=1 keeps them in host memory)\n", n_found, bytes/1024.0/1024.0);
    }

    ggml_tensor * get_bias(const ggml_tensor * b) const {
        const auto it = bias_copies.find(b);
        return it != bias_copies.end() ? it->second : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        if (!g.lru.prefetched.empty()) {
            for (int64_t i = 0; i < n; ++i) {
                if (g.lru.consume(slots[e] + i, backend, prefetch_stats)) {
                    // LLAMA_MOE_CACHE_PUMP: its prefetch had not started; copy it into its slot before it is read
                    one_fill.assign(1, { (int32_t) (e + i), (int32_t) (slots[e] + i) });
                    stats_copy.bytes += upload(backend, layers[b.il], g, one_fill);
                }
            }
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];

        // LLAMA_MOE_CACHE_CLOCK: R before the readback, L after it, while the compute stream is idle
        int32_t clock_lookup = -1;
        if (!clock_tried) {
            clock_tried = true;
            start_clock(backend);
        }
        if (clock) {
            const int32_t n_tok = (int32_t) sel->src[0]->ne[1];
            if (n_tok == 1 && ubatch_info.pos >= 0) {
                if (ubatch_info.pos != clock_pos || ubatch_info.epoch != clock_epoch) {
                    clock_pos   = ubatch_info.pos;
                    clock_epoch = ubatch_info.epoch;
                    clock_visit = 0;
                } else {
                    clock_visit++;
                }
            } else {
                clock_pos   = INT32_MIN;
                clock_visit = -1;
            }
            clock_lookup = clock->lookup_begin(backend, n_tok == 1 ? ubatch_info.pos : -1, clock_visit, il, n_tok);
            clock_cpu = llama_moe_clock_cpu();
        }
        const int64_t t_rb = clock_lookup >= 0 ? ggml_time_us() : 0;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        // LLAMA_MOE_CACHE_PUMP: from here until this lookup's demand uploads are done the pump queues no further chunk
        // (released at once below if the lookup has nothing to upload)
        llama_moe_pump * pump = pump_on ? devices[g.id].pump.get() : nullptr;
        if (pump) {
            pump->hold_begin();
        }

        int64_t t_sync = 0;
        if (clock_lookup >= 0) {
            t_sync = ggml_time_us();
            clock_cpu.readback = t_sync - t_rb;
            clock->lookup_synced(clock_lookup, backend, t_sync);
            prefetch_stats.clock        = clock.get();
            prefetch_stats.clock_lookup = clock_lookup;
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        if (prefetch_mode == prefetch_mode_t::REPLAY && prefetch_file) {
            match_hint(il);
        }

        int32_t live_visit = -1;
        int64_t live_now_us = 0;
        if (prefetch_mode == prefetch_mode_t::LIVE && ubatch_info.single_decode) {
            live_visit = live_queue.visit_of_slot(il);
            if (live_visit >= 0) {
                live_now_us = ggml_time_us();
                live_queue.drain(ubatch_info.epoch, ubatch_info.pos, live_visit, il, live_now_us);
            }
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const int32_t ic = l.canon >= 0 ? l.canon : il; // a looped layer's later passes use the keys and slots of its first
        const bool prefetch_clock_active =
            (prefetch_mode == prefetch_mode_t::REPLAY && bool(prefetch_file)) ||
            (prefetch_mode == prefetch_mode_t::LIVE);
        const int64_t t_plan0 = clock_lookup >= 0 ? ggml_time_us() : 0;
        const int64_t sync0   = prefetch_stats.sync_wait_us;
        if (!g.lru.plan(ic, ids.data(), ids.size(), sel->src[0]->ne[1], n_used, n_zero, n_cpu, fills, cpu, n_hit, ic == il,
                backend, prefetch_clock_active ? prefetch_lookup : UINT64_MAX, prefetch_stats)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (clock_lookup >= 0) {
            clock_cpu.plan       = ggml_time_us() - t_plan0;
            clock_cpu.reuse_sync = prefetch_stats.sync_wait_us - sync0;
            prefetch_stats.clock = nullptr;
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const int64_t t_up0 = clock_lookup >= 0 ? ggml_time_us() : 0;
        // LLAMA_MOE_CACHE_PUMP: the selected experts whose prefetch was queued but not started are uploaded here, into
        // the slots they were given (counted with the misses: each is a blocking demand copy)
        for (const auto & pr : g.lru.inplace) {
            fills.push_back({ pr.first, pr.second });
        }
        const size_t bytes = upload(backend, l, g, fills);
        if (pump) {
            if (fills.empty()) {
                pump->hold_cancel();
            } else {
                ggml_backend_event_record(devices[g.id].pump_io->demand_done_ev.get(), backend);
                pump->hold_end();
            }
        }
        if (clock_lookup >= 0) {
            clock_cpu.demand_upload = ggml_time_us() - t_up0;
        }
        // LLAMA_MOE_CACHE_PREFETCH_GATE: this lookup's prefetch uploads (issued below) wait for its demand uploads
        gate_armed = false;
        if (prefetch_gate && !fills.empty() && prefetch_mode != prefetch_mode_t::NONE && devices[g.id].demand_done) {
            ggml_backend_event_record(devices[g.id].demand_done.get(), backend);
            gate_armed = true;
            prefetch_stats.gate_records++;
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        void * map = layers[ic].slot_map->data;
        if (!g.lru.prefetched.empty()) {
            std::copy_n(g.lru.slot_map[ic], g.lru.n_expert, (int32_t *) map);
        }
        const int64_t t_sm0 = clock_lookup >= 0 ? ggml_time_us() : 0;
        ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(l.slot_map));

        int64_t t_iss0 = 0;
        if (clock_lookup >= 0) {
            t_iss0 = ggml_time_us();
            clock_cpu.slot_map = t_iss0 - t_sm0;
            clock->lookup_end(clock_lookup, backend, (int32_t) n_hit, (int32_t) (fills.size() + cpu.size()), bytes);
        }

        if (pump_on) {
            pump_sweep((int64_t) prefetch_lookup); // copies queued for this lookup or an earlier one were not needed
        }
        if (prefetch_mode == prefetch_mode_t::REPLAY && prefetch_file) {
            issue_prefetch(g, ic, il);
            prefetch_lookup++;
        } else if (prefetch_mode == prefetch_mode_t::LIVE) {
            if (live_visit >= 0) {
                issue_live_prefetch(g, ic, ubatch_info.pos, live_visit, live_now_us);
            }
            prefetch_lookup++;
        }
        gate_armed = false; // a later lookup's or the pump's uploads do not wait on this one's demand uploads
        if (clock_lookup >= 0) {
            const int64_t t_end = ggml_time_us();
            clock_cpu.issue      = t_end - t_iss0;
            clock_cpu.after_sync = t_end - t_sync;
            clock->lookup_exit(clock_lookup, clock_cpu, t_end);
        }
        return true;
    }

    static size_t upload(ggml_backend_t backend, const layer & l, const group & g, const std::vector<moe_cache_lru::fill> & fills) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }
        return bytes;
    }

    void log_stats() const {
        stats_logged = true;
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (prefetch_enabled) {
            LLAMA_LOG_INFO("llama_moe_cache: prefetch: issued = %zu, used = %zu, wasted = %zu, demand batch waits = %zu, slot reuse waits = %zu, sync wait = %.3f ms, demand misses = %zu, prefetch uploaded = %.2f MiB, evictions = %zu (demand %zu, prefetch %zu)\n",
                prefetch_stats.issued, prefetch_stats.used, prefetch_stats.issued - prefetch_stats.used, prefetch_stats.waits,
                prefetch_stats.reuse_waits, prefetch_stats.sync_wait_us / 1000.0,
                stats_small.misses + stats_large.misses, prefetch_stats.bytes / 1024.0 / 1024.0,
                prefetch_stats.demand_evictions + prefetch_stats.prefetch_evictions,
                prefetch_stats.demand_evictions, prefetch_stats.prefetch_evictions);
            if (prefetch_budget > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: prefetch budget = %zu uploads per lookup: cut at %zu lookups, %zu hints carried (%zu not started)\n",
                    prefetch_budget, prefetch_stats.budget_cut_lookups, prefetch_stats.budget_carried, prefetch_stats.budget_unstarted);
            }
            if (prefetch_inflight > 0) {
                const size_t n = prefetch_stats.inflight_issues;
                LLAMA_LOG_INFO("llama_moe_cache: prefetch inflight = %zu: cut at %zu lookups, %zu hints carried (%zu not started), pending at issue = %.3f experts (mean of %zu issues, %zu full), event queries = %zu (%.3f ms)\n",
                    prefetch_inflight, prefetch_stats.inflight_cut_lookups, prefetch_stats.inflight_carried,
                    prefetch_stats.inflight_unstarted, n > 0 ? (double) prefetch_stats.inflight_pending_sum / n : 0.0, n,
                    prefetch_stats.inflight_full, prefetch_stats.inflight_queries, prefetch_stats.inflight_query_us / 1000.0);
            }
            if (prefetch_gate) {
                LLAMA_LOG_INFO("llama_moe_cache: prefetch gate: demand records = %zu, gate waits = %zu\n",
                    prefetch_stats.gate_records, prefetch_stats.gate_waits);
            }
            for (const device & d : devices) {
                if (!d.pump) {
                    continue;
                }
                const llama_moe_pump_stats ps = d.pump->stats();
                const size_t n_iss = prefetch_stats.inflight_issues;
                LLAMA_LOG_INFO("llama_moe_cache: pump: pushed = %llu, copied = %llu, taken back at a hit (copied by the lookup) = %llu, in flight at a hit = %llu, dropped unstarted = %llu, abandoned = %llu, finished late = %llu, slots freed = %zu\n",
                    (unsigned long long) ps.pushed, (unsigned long long) ps.enqueued, (unsigned long long) ps.taken_hit,
                    (unsigned long long) ps.urgent, (unsigned long long) ps.dropped, (unsigned long long) ps.aborted,
                    (unsigned long long) ps.finished_late, prefetch_stats.pump_released);
                LLAMA_LOG_INFO("llama_moe_cache: pump: chunks = %llu (%.2f MiB), demand holds = %llu (worker found %llu, waited %.3f ms), worker active = %.3f ms, lookups waited %.3f ms for the worker, occupancy at issue = %.3f of %zu (mean of %zu issues, %zu full)\n",
                    (unsigned long long) ps.chunks, ps.bytes / 1024.0 / 1024.0, (unsigned long long) ps.holds,
                    (unsigned long long) ps.hold_waits, ps.held_us / 1000.0, ps.active_us / 1000.0, ps.settle_us / 1000.0,
                    n_iss > 0 ? (double) prefetch_stats.inflight_pending_sum / n_iss : 0.0, pump_cap, n_iss, prefetch_stats.inflight_full);
            }
            for (const device & d : devices) {
                if (d.event_pool) {
                    LLAMA_LOG_INFO("llama_moe_cache: upload event pool: created = %zu, reused = %zu, per expert = %d\n",
                        d.event_pool->created, d.event_pool->reused, expert_events ? 1 : 0);
                }
            }
        }
        if (prefetch_mode == prefetch_mode_t::LIVE) {
            const auto qs = live_queue.stats();
            const double mean_lead = qs.lead_count > 0 ? (double) qs.lead_sum / qs.lead_count : 0.0;
            const double mean_sub_ms = qs.need_matched_count > 0 ? (double) qs.submit_to_need_us_sum / (1000.0 * qs.need_matched_count) : 0.0;
            const double mean_iss_ms = qs.need_matched_count > 0 ? (double) qs.issue_to_need_us_sum  / (1000.0 * qs.need_matched_count) : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: live_hints: submitted = %zu, accepted = %zu, empty = %zu, rejected = %zu (epoch %zu, range %zu, overflow %zu), superseded = %zu, retired_late = %zu, retired_passed = %zu, canceled = %zu\n",
                qs.submitted, qs.accepted, qs.empty_hints,
                qs.rejected_epoch + qs.rejected_range + qs.rejected_overflow,
                qs.rejected_epoch, qs.rejected_range, qs.rejected_overflow,
                qs.superseded, qs.retired_late, qs.retired_passed, qs.canceled_reset);
            LLAMA_LOG_INFO("llama_moe_cache: live_hints: issued_hints = %zu, discarded = %zu, gaps = %zu, dest_seen = %zu, had_hint = %zu, missed_deadline = %zu, mean_lead = %.2f, submit_to_need = %.3f ms, issue_to_need = %.3f ms\n",
                qs.issued_hints, qs.discarded_hints, qs.gaps, qs.dest_seen, qs.dest_had_hint, qs.dest_missed_deadline,
                mean_lead, mean_sub_ms, mean_iss_ms);
            if (!qs.lead_count_by_visit.empty() && qs.lead_count > 0) {
                std::string per_visit;
                for (size_t v = 0; v < qs.lead_count_by_visit.size(); ++v) {
                    if (v > 0) {
                        per_visit += ",";
                    }
                    char buf[24];
                    if (qs.lead_count_by_visit[v] > 0) {
                        snprintf(buf, sizeof(buf), "%.2f", (double) qs.lead_sum_by_visit[v] / qs.lead_count_by_visit[v]);
                    } else {
                        snprintf(buf, sizeof(buf), "-");
                    }
                    per_visit += buf;
                }
                LLAMA_LOG_INFO("llama_moe_cache: live_hints: mean_lead_by_visit[%zu] = %s\n",
                    qs.lead_count_by_visit.size(), per_visit.c_str());
            }
            if (!qs.missed_deadline_by_visit.empty()) {
                std::string missed, need;
                for (size_t v = 0; v < qs.missed_deadline_by_visit.size(); ++v) {
                    char buf[24];
                    snprintf(buf, sizeof(buf), "%s%zu", v ? "," : "", qs.missed_deadline_by_visit[v]);
                    missed += buf;
                    if (qs.need_matched_by_visit[v] > 0) {
                        snprintf(buf, sizeof(buf), "%s%.2f", v ? "," : "", qs.submit_to_need_us_by_visit[v] / 1000.0 / qs.need_matched_by_visit[v]);
                    } else {
                        snprintf(buf, sizeof(buf), "%s-", v ? "," : "");
                    }
                    need += buf;
                }
                LLAMA_LOG_INFO("llama_moe_cache: live_hints: missed_deadline_by_visit[%zu] = %s\n", qs.missed_deadline_by_visit.size(), missed.c_str());
                LLAMA_LOG_INFO("llama_moe_cache: live_hints: submit_to_need_ms_by_visit[%zu] = %s\n", qs.missed_deadline_by_visit.size(), need.c_str());
            }
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        finish_clock();
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_bias(const ggml_tensor * b) const {
    return pimpl->get_bias(b);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::init_live_prefetch(const llama_moe_hint_queue_config & cfg) {
    return pimpl->init_live_prefetch(cfg);
}

bool llama_moe_cache::is_live_prefetch_enabled() const {
    return pimpl->prefetch_mode == impl::prefetch_mode_t::LIVE;
}

bool llama_moe_cache::is_replay_prefetch_enabled() const {
    return pimpl->prefetch_mode == impl::prefetch_mode_t::REPLAY;
}

bool llama_moe_cache::is_layer_cached(int32_t il) const {
    return il >= 0 && (size_t) il < pimpl->layers.size() && pimpl->layers[il].ig >= 0;
}

bool llama_moe_cache::submit_hint(llama_moe_hint hint) {
    return pimpl->live_queue.submit(std::move(hint));
}

size_t llama_moe_cache::submit_hints(std::vector<llama_moe_hint> hints) {
    return pimpl->live_queue.submit_batch(std::move(hints));
}

void llama_moe_cache::reset_live_hints(uint64_t new_epoch) {
    pimpl->reset_live_hints(new_epoch);
}

size_t llama_moe_cache::pump_live_prefetch(uint64_t epoch, int32_t prev_pos) {
    auto & p = *pimpl;
    if (p.prefetch_mode != impl::prefetch_mode_t::LIVE || prev_pos < 0 || p.groups.empty() || p.prefetch_lookup == 0) {
        return 0;
    }
    const int32_t last = p.live_queue.n_visits() - 1;
    const int64_t now  = ggml_time_us();
    p.live_queue.ingest(epoch, prev_pos, last);
    // issue as if from the previous token's last lookup: deadlines (lookup + lead) and victim ages then match the
    // queue's ordinals; no layer is being computed, so no slot is protected as current
    p.prefetch_lookup--;
    const size_t before = p.prefetch_stats.issued;
    p.issue_live_prefetch(p.groups[0], -1, prev_pos, last, now);
    p.prefetch_lookup++;
    if (p.clock) {
        p.clock->add_pump(ggml_time_us() - now);
    }
    return p.prefetch_stats.issued - before;
}

void llama_moe_cache::set_ubatch_info(const llama_moe_cache_ubatch_info & info) {
    pimpl->ubatch_info = info;
}

llama_moe_hint_queue_stats llama_moe_cache::live_hint_stats() const {
    return pimpl->live_queue.stats();
}

void llama_moe_cache::log_stats() const {
    pimpl->log_stats();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    for (const auto & b : pimpl->bias_bufs) {
        if (b) {
            res[ggml_backend_buffer_get_type(b.get())] += ggml_backend_buffer_get_size(b.get());
        }
    }
    return res;
}

bool llama_moe_mct1_record_size_ok(int32_t n_used, int32_t n_ids, int32_t n_expert_used, int32_t max_batch) {
    // Gated hint records may hold fewer IDs than n_used (2026-11-24: the old n_ids % n_used == 0 rule stopped every
    // gated or calibrated replay at lookup 0).
    return n_used >= 0 && n_used <= n_expert_used && n_ids >= 0 && (int64_t) n_ids <= (int64_t) max_batch * n_expert_used;
}
