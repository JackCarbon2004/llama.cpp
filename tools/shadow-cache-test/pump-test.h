#pragma once

// llama_moe_pump (src/llama-moe-pump.h, LLAMA_MOE_CACHE_PUMP) against a fake link: a stream that completes its copies
// only when the test says so (manual) or at once (auto), and a demand-done flag the test owns. Included by
// shadow-cache-test.cpp; the CHECK macro and counters are its.

#include "llama-moe-pump.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace pump_test {

struct fake_link : llama_moe_pump_io {
    struct op {
        void * dst;
        size_t dst_off;
        size_t n;
    };
    bool               automatic = true;   // copies complete as they are queued
    std::mutex         m;
    std::vector<op>    ops;                // every copy queued, in stream order
    std::vector<void *> dones;             // record_done calls, in order
    std::vector<size_t> done_at;           // ops queued when each done mark was recorded
    size_t             completed = 0;      // manual: copies the "device" has finished
    std::vector<size_t> mark_at = std::vector<size_t>(8, 0);
    std::atomic<bool>  demand{ false };
    std::atomic<uint64_t> demand_polls{ 0 };

    void copy(const llama_moe_pump_seg & seg, size_t off, size_t n) override {
        std::lock_guard<std::mutex> lock(m);
        ops.push_back({ seg.dst, seg.dst_off + off, n });
        if (automatic) {
            completed = ops.size();
        }
    }
    void mark(int i) override {
        std::lock_guard<std::mutex> lock(m);
        mark_at[i] = ops.size();
    }
    bool reached(int i) override {
        std::lock_guard<std::mutex> lock(m);
        return completed >= mark_at[i];
    }
    void record_done(void * done) override {
        std::lock_guard<std::mutex> lock(m);
        dones.push_back(done);
        done_at.push_back(ops.size());
    }
    bool demand_done() override {
        demand_polls.fetch_add(1);
        return demand.load();
    }

    size_t n_ops() {
        std::lock_guard<std::mutex> lock(m);
        return ops.size();
    }
    size_t n_dones() {
        std::lock_guard<std::mutex> lock(m);
        return dones.size();
    }
    void complete(size_t n) {
        std::lock_guard<std::mutex> lock(m);
        completed = std::min(ops.size(), completed + n);
    }
    void complete_all() {
        std::lock_guard<std::mutex> lock(m);
        completed = ops.size();
    }
};

inline llama_moe_pump_item_ptr make_item(int64_t target, int32_t rank, size_t bytes, int tag, size_t n_segs = 1) {
    static char src[1 << 20];
    auto it = std::make_shared<llama_moe_pump_item>();
    for (size_t s = 0; s < n_segs; ++s) {
        it->segs.push_back({ (void *) (intptr_t) (tag * 16 + (int) s + 1), 0, src, bytes });
    }
    it->target = target;
    it->rank   = rank;
    it->done   = (void *) (intptr_t) (tag + 1000);
    return it;
}

template <typename F>
inline bool wait_for(F && cond, int ms = 20000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!cond()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

inline void settle() {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

// earliest target first, then rank; chunking; one done mark per item after its last chunk
inline bool test_order_and_chunks() {
    fake_link link;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    pump.hold_begin();                     // nothing starts while the three are pushed
    auto a = make_item(5, 1, 10000, 1);
    auto b = make_item(3, 0, 4096, 2);
    auto c = make_item(5, 0, 4097, 3, 2);
    pump.push(a);
    pump.push(b);
    pump.push(c);
    settle();
    CHECK(link.n_ops() == 0);
    CHECK(pump.occupancy() == 3);
    pump.hold_cancel();
    pump.wait_idle();
    CHECK(link.dones.size() == 3);
    CHECK(link.dones[0] == b->done && link.dones[1] == c->done && link.dones[2] == a->done);
    // b: 1 chunk; c: 2 segments of 4097 bytes = 2 chunks each; a: 10000 bytes = 3 chunks
    CHECK(link.ops.size() == 1 + 4 + 3);
    CHECK(link.done_at[0] == 1 && link.done_at[1] == 5 && link.done_at[2] == 8);
    CHECK(link.ops[1].n == 4096 && link.ops[2].n == 1 && link.ops[2].dst_off == 4096);
    CHECK(link.ops[5].n == 4096 && link.ops[6].n == 4096 && link.ops[7].n == 10000 - 8192 && link.ops[7].dst_off == 8192);
    CHECK(a->state == llama_moe_pump_item::ENQUEUED && b->state == llama_moe_pump_item::ENQUEUED);
    CHECK(a->bytes_queued == 10000 && c->bytes_queued == 2 * 4097);
    const auto st = pump.stats();
    CHECK(st.pushed == 3 && st.enqueued == 3 && st.chunks == 8 && st.bytes == 10000 + 4096 + 2 * 4097);
    return true;
}

// at most `depth` chunks on the stream: the next one is queued only when an earlier one has completed
inline bool test_depth_pacing() {
    for (int depth = 1; depth <= 2; ++depth) {
        fake_link link;
        link.automatic = false;
        llama_moe_pump pump(4096, depth);
        pump.start(&link);
        auto a = make_item(1, 0, 5 * 4096, 1);
        pump.push(a);
        CHECK(wait_for([&]() { return link.n_ops() == (size_t) depth; }));
        settle();
        CHECK(link.n_ops() == (size_t) depth);    // not one more
        link.complete(1);
        CHECK(wait_for([&]() { return link.n_ops() == (size_t) depth + 1; }));
        settle();
        CHECK(link.n_ops() == (size_t) depth + 1);
        CHECK(link.n_dones() == 0);
        link.automatic = true;
        link.complete_all();
        pump.wait_idle();
        CHECK(link.n_ops() == 5 && link.n_dones() == 1);
        // the next item is paced after the previous one's last chunk
        link.automatic = false;
        auto b = make_item(2, 0, 3 * 4096, 2);
        pump.push(b);
        CHECK(wait_for([&]() { return link.n_ops() == 5 + (size_t) depth; }));
        settle();
        CHECK(link.n_ops() == 5 + (size_t) depth);
        link.automatic = true;
        link.complete_all();
        pump.wait_idle();
        CHECK(link.n_ops() == 8);
    }
    return true;
}

// demand first: nothing is queued from hold_begin until the demand copies marked by hold_end have completed
inline bool test_hold() {
    fake_link link;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    auto a = make_item(1, 0, 3 * 4096, 1);
    pump.hold_begin();
    pump.push(a);
    settle();
    CHECK(link.n_ops() == 0);
    CHECK(link.demand_polls.load() == 0);          // not asked before hold_end: the mark is not recorded yet
    pump.hold_end();
    CHECK(wait_for([&]() { return link.demand_polls.load() > 0; }));
    settle();
    CHECK(link.n_ops() == 0);
    link.demand = true;
    pump.wait_idle();
    CHECK(link.n_ops() == 3);

    // a hold in the middle of an expert stops it between chunks; a second hold begun before the first is cleared holds
    link.automatic = false;
    link.demand = false;
    auto b = make_item(2, 0, 4 * 4096, 2);
    pump.push(b);
    CHECK(wait_for([&]() { return link.n_ops() == 4; }));
    pump.hold_begin();
    pump.hold_end();
    link.complete_all();
    settle();
    CHECK(link.n_ops() == 4);                      // chunk 2 is not queued under the hold
    pump.hold_begin();                             // the next lookup's hold; its demand mark is not recorded yet
    link.demand = true;                            // the first lookup's demand copies finished
    settle();
    CHECK(link.n_ops() == 4);
    pump.hold_cancel();                            // that lookup had nothing to upload
    CHECK(wait_for([&]() { return link.n_ops() == 5; }));
    link.automatic = true;
    link.complete_all();
    pump.wait_idle();
    CHECK(link.n_ops() == 7);
    CHECK(pump.stats().holds == 2);
    return true;
}

// under a hold nothing new starts: a lookup that needs an unstarted expert takes it back, and the next expert is the
// earliest of what is queued when the hold ends, not of what was queued when it began
inline bool test_hold_defers_choice() {
    fake_link link;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    pump.hold_begin();
    auto a = make_item(5, 0, 4096, 1);
    auto b = make_item(7, 0, 4096, 2);
    pump.push(a);
    pump.push(b);
    pump.hold_end();
    CHECK(wait_for([&]() { return link.demand_polls.load() > 0; }));   // the worker has met the hold
    settle();
    CHECK(link.n_ops() == 0);
    CHECK(pump.hit(a) == llama_moe_pump::hit_t::TAKEN);
    auto c = make_item(3, 0, 4096, 3);             // arrives during the hold and is needed before b
    pump.push(c);
    settle();
    CHECK(link.n_ops() == 0 && pump.occupancy() == 2);
    link.demand = true;
    pump.wait_idle();
    CHECK(link.dones.size() == 2 && link.dones[0] == c->done && link.dones[1] == b->done);
    llama_moe_pump_stats st = pump.stats();
    CHECK(st.taken_hit == 1 && st.enqueued == 2 && st.hold_waits == 1);

    // everything behind a hold is taken back: the worker goes back to sleep, and the hold is still counted
    link.demand = false;
    const uint64_t polls = link.demand_polls.load();
    pump.hold_begin();
    auto d = make_item(9, 0, 4096, 4);
    pump.push(d);
    pump.hold_end();
    CHECK(wait_for([&]() { return link.demand_polls.load() > polls; }));
    CHECK(pump.hit(d) == llama_moe_pump::hit_t::TAKEN);
    CHECK(wait_for([&]() { return pump.stats().hold_waits == 2; }));
    link.demand = true;
    pump.wait_idle();
    CHECK(link.n_ops() == 2);
    return true;
}

// a lookup selects an expert the pump has not started: it is the lookup's to copy, and the pump never touches it
inline bool test_hit_takes_queued() {
    fake_link link;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    auto keep = std::make_shared<int>(7);
    auto a = make_item(4, 0, 4096, 1);
    a->keep = keep;
    pump.hold_begin();
    pump.push(a);
    CHECK(keep.use_count() == 2);
    CHECK(pump.hit(a) == llama_moe_pump::hit_t::TAKEN);
    CHECK(a->state == llama_moe_pump_item::TAKEN);
    CHECK(keep.use_count() == 1);                  // the item no longer holds its owner
    CHECK(pump.occupancy() == 0);
    pump.hold_cancel();
    settle();
    CHECK(link.n_ops() == 0 && link.n_dones() == 0);
    CHECK(pump.hit(a) == llama_moe_pump::hit_t::NONE);
    CHECK(pump.stats().taken_hit == 1);
    return true;
}

// a lookup selects the expert in flight: the pump queues the rest at once (no pacing, no hold), records its done mark,
// and only then hit() returns WAIT
inline bool test_hit_hurries_active() {
    fake_link link;
    link.automatic = false;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    auto keep = std::make_shared<int>(7);
    auto a = make_item(4, 0, 6 * 4096, 1);
    a->keep = keep;
    pump.push(a);
    CHECK(wait_for([&]() { return link.n_ops() == 1; }));
    pump.hold_begin();                             // the lookup's own hold must not stop the expert it waits for
    CHECK(pump.hit(a) == llama_moe_pump::hit_t::WAIT);
    CHECK(link.n_ops() == 6 && link.n_dones() == 1 && link.done_at[0] == 6);
    CHECK(a->state == llama_moe_pump_item::ENQUEUED);
    CHECK(keep.use_count() == 1);
    CHECK(pump.hit(a) == llama_moe_pump::hit_t::WAIT);   // idempotent
    // the next expert is paced behind the hurried one's last chunk, and held by the lookup
    auto b = make_item(5, 0, 2 * 4096, 2);
    pump.push(b);
    settle();
    CHECK(link.n_ops() == 6);
    pump.hold_cancel();
    settle();
    CHECK(link.n_ops() == 6);                      // still waiting for the hurried chunks to complete
    link.complete(5);
    settle();
    CHECK(link.n_ops() == 6);
    link.complete(1);
    CHECK(wait_for([&]() { return link.n_ops() == 7; }));
    link.automatic = true;
    link.complete_all();
    pump.wait_idle();
    CHECK(pump.stats().urgent == 1);
    return true;
}

// a slot is taken away: a queued copy never starts; the one in flight stops after the chunks already queued, and its
// done mark follows them
inline bool test_retire() {
    fake_link link;
    link.automatic = false;
    llama_moe_pump pump(4096, 1);
    pump.start(&link);
    auto a = make_item(4, 0, 6 * 4096, 1);
    auto b = make_item(5, 0, 4096, 2);
    pump.push(a);
    CHECK(wait_for([&]() { return link.n_ops() == 1; }));
    pump.push(b);
    CHECK(pump.retire(b) == llama_moe_pump::hit_t::NONE);
    CHECK(b->state == llama_moe_pump_item::TAKEN);
    CHECK(pump.retire(a) == llama_moe_pump::hit_t::WAIT);
    CHECK(a->state == llama_moe_pump_item::ABORTED);
    CHECK(link.n_ops() == 1 && link.n_dones() == 1 && link.done_at[0] == 1);
    CHECK(a->bytes_queued == 4096);
    CHECK(pump.occupancy() == 0);
    // the stream goes on with the next expert once the abandoned chunk has completed
    auto c = make_item(6, 0, 4096, 3);
    pump.push(c);
    settle();
    CHECK(link.n_ops() == 1);
    link.automatic = true;
    link.complete_all();
    pump.wait_idle();
    CHECK(link.n_ops() == 2 && c->state == llama_moe_pump_item::ENQUEUED);
    const auto st = pump.stats();
    CHECK(st.aborted == 1 && st.dropped == 1 && st.enqueued == 1);
    return true;
}

// targets behind the current lookup: queued ones are dropped, the one in flight is abandoned or finished
inline bool test_drop_passed() {
    for (int abort = 0; abort <= 1; ++abort) {
        fake_link link;
        link.automatic = false;
        llama_moe_pump pump(4096, 1);
        pump.start(&link);
        auto a = make_item(2, 0, 3 * 4096, 1);
        pump.push(a);
        CHECK(wait_for([&]() { return link.n_ops() == 1; }));
        auto b = make_item(3, 0, 4096, 2);
        auto c = make_item(5, 0, 4096, 3);
        auto d = make_item(9, 0, 4096, 4);
        pump.push(b);
        pump.push(c);
        pump.push(d);
        std::vector<llama_moe_pump_item_ptr> dropped, aborting;
        pump.drop_passed(5, abort != 0, dropped, aborting);
        CHECK(dropped.size() == 2 && dropped[0] == b && dropped[1] == c);
        CHECK(b->state == llama_moe_pump_item::TAKEN && c->state == llama_moe_pump_item::TAKEN);
        CHECK(aborting.size() == (abort ? 1u : 0u));
        // a second sweep reports nothing twice
        dropped.clear();
        aborting.clear();
        pump.drop_passed(6, abort != 0, dropped, aborting);
        CHECK(dropped.empty() && aborting.empty());
        if (abort) {
            CHECK(pump.retire(a) == llama_moe_pump::hit_t::WAIT);
            CHECK(a->state == llama_moe_pump_item::ABORTED && link.n_ops() == 1);
        }
        link.automatic = true;
        link.complete_all();
        pump.wait_idle();
        CHECK(d->state == llama_moe_pump_item::ENQUEUED);
        if (!abort) {
            CHECK(a->state == llama_moe_pump_item::ENQUEUED && link.n_ops() == 4);
            CHECK(pump.stats().finished_late == 1);
        } else {
            CHECK(link.n_ops() == 2);
        }
        // everything, at the end of a sequence
        auto e = make_item(100, 0, 4096, 5);
        pump.hold_begin();
        pump.push(e);
        dropped.clear();
        pump.drop_passed(INT64_MAX, true, dropped, aborting);
        CHECK(dropped.size() == 1 && pump.occupancy() == 0);
        pump.hold_cancel();
    }
    return true;
}

// random pushes, hits, retires, sweeps and holds from an "owner" thread against the worker on a link that completes
// copies late: every item ends in a final state, with its bytes and done mark consistent with that state
inline bool test_stress() {
    struct slow_link : fake_link {
        std::atomic<bool> stop{ false };
        std::thread t;
        slow_link() {
            automatic = false;
            t = std::thread([this]() {
                std::mt19937 rng(11);
                while (!stop.load()) {
                    complete(1 + rng() % 3);
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 30));
                }
            });
        }
        ~slow_link() override {
            stop = true;
            t.join();
        }
    } link;
    llama_moe_pump pump(1024, 2);
    pump.start(&link);
    std::mt19937 rng(5);
    std::vector<llama_moe_pump_item_ptr> items;
    std::vector<int> hit_wait;   // hit() or retire() returned WAIT: the done mark must be recorded by then
    int64_t lookup = 0;
    const int n_items = 4000;
    for (int i = 0; i < n_items; ++i) {
        auto it = make_item(lookup + 1 + rng() % 6, (int32_t) (rng() % 4), 1024 * (1 + rng() % 6), i, 1 + rng() % 3);
        it->done = (void *) (intptr_t) (i + 1);
        items.push_back(it);
        hit_wait.push_back(0);
        pump.push(it);
        const unsigned r = rng() % 16;
        if (r < 3 && !items.empty()) {
            const size_t j = items.size() - 1 - rng() % std::min<size_t>(items.size(), 4);
            const auto res = pump.hit(items[j]);
            if (res == llama_moe_pump::hit_t::WAIT) {
                std::lock_guard<std::mutex> lock(link.m);
                if (std::find(link.dones.begin(), link.dones.end(), items[j]->done) == link.dones.end()) {
                    CHECK(!"hit() returned WAIT before the done mark was recorded");
                }
                hit_wait[j] = 1;
            }
        } else if (r < 5) {
            const size_t j = items.size() - 1 - rng() % std::min<size_t>(items.size(), 4);
            const auto res = pump.retire(items[j]);
            if (res == llama_moe_pump::hit_t::WAIT) {
                std::lock_guard<std::mutex> lock(link.m);
                if (std::find(link.dones.begin(), link.dones.end(), items[j]->done) == link.dones.end()) {
                    CHECK(!"retire() returned WAIT before the done mark was recorded");
                }
            }
        } else if (r < 8) {
            pump.hold_begin();
            link.demand = false;
            if (rng() % 2) {
                pump.hold_end();
                std::this_thread::sleep_for(std::chrono::microseconds(rng() % 40));
                link.demand = true;
            } else {
                pump.hold_cancel();
            }
        }
        if (i % 3 == 0) {
            lookup++;
            std::vector<llama_moe_pump_item_ptr> dropped, aborting;
            pump.drop_passed(lookup, rng() % 2 == 0, dropped, aborting);
            for (auto & d : aborting) {
                CHECK(pump.retire(d) == llama_moe_pump::hit_t::WAIT);
            }
        }
        while (pump.occupancy() > 6) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
    pump.hold_cancel();
    pump.wait_idle();
    link.complete_all();
    // per item: copies queued (by dst tag) and done marks
    std::vector<size_t> bytes(n_items, 0), n_done(n_items, 0), done_pos(n_items, 0), last_op(n_items, 0);
    for (size_t k = 0; k < link.ops.size(); ++k) {
        const int tag = (int) (((intptr_t) link.ops[k].dst - 1) / 16);
        bytes[tag] += link.ops[k].n;
        last_op[tag] = k + 1;
    }
    for (size_t k = 0; k < link.dones.size(); ++k) {
        const int tag = (int) ((intptr_t) link.dones[k] - 1);
        n_done[tag]++;
        done_pos[tag] = link.done_at[k];
    }
    size_t n_enq = 0, n_taken = 0, n_abort = 0;
    for (int i = 0; i < n_items; ++i) {
        size_t total = 0;
        for (const auto & s : items[i]->segs) {
            total += s.n;
        }
        switch (items[i]->state) {
            case llama_moe_pump_item::ENQUEUED:
                CHECK(bytes[i] == total && n_done[i] == 1 && done_pos[i] >= last_op[i]);
                n_enq++;
                break;
            case llama_moe_pump_item::ABORTED:
                CHECK(bytes[i] < total && n_done[i] == 1 && done_pos[i] >= last_op[i]);
                n_abort++;
                break;
            case llama_moe_pump_item::TAKEN:
                CHECK(bytes[i] == 0 && n_done[i] == 0);
                n_taken++;
                break;
            default:
                CHECK(!"an item was left queued or active");
        }
        CHECK(!items[i]->keep);
    }
    const auto st = pump.stats();
    CHECK(st.pushed == (uint64_t) n_items && st.enqueued == n_enq && st.aborted == n_abort);
    CHECK(st.taken_hit + st.dropped == n_taken);
    CHECK(n_enq > 0 && n_taken > 0 && n_abort > 0);
    std::printf("  pump stress: %zu copied, %zu taken back or dropped, %zu abandoned, %llu chunks, %llu urgent\n", n_enq, n_taken,
            n_abort, (unsigned long long) st.chunks, (unsigned long long) st.urgent);
    return true;
}

} // namespace pump_test
