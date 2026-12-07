#include "fakegpu.h"
#include "llama-moe-cache.h"
#include "llama-moe-clock.h"
#include "llama-moe-inflight.h"
#include "llama-shadow.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                    \
            return false;                                                                \
        }                                                                                \
    } while (0)

// Looped 8-visit schedule matching asymmetric.f32.gguf:
// prelude [0], core [1,2] x 3 passes -> slots [1,2], [4,5], [6,7], coda [3]
const std::vector<uint32_t> kSched8 = { 0, 1, 2, 4, 5, 6, 7, 3 };

llama_moe_hint_queue_config make_cfg(size_t lead = 4, size_t cap = 64, float gate = 0.0f, bool discard = false) {
    llama_moe_hint_queue_config cfg;
    cfg.schedule_target_slot = kSched8;
    cfg.n_expert             = 16;
    cfg.n_expert_used        = 4;
    cfg.capacity             = cap;
    cfg.lead                 = lead;
    cfg.gate                 = gate;
    cfg.discard_hints        = discard;
    cfg.initial_epoch        = 1;
    return cfg;
}

llama_moe_hint make_hint(uint64_t epoch, int32_t pos, int32_t visit, uint32_t gen,
        std::vector<int32_t> ids, std::vector<float> scores = {}, int64_t submit_us = 1000) {
    llama_moe_hint h;
    h.epoch       = epoch;
    h.pos         = pos;
    h.visit       = visit;
    h.target_slot = (visit >= 0 && (size_t) visit < kSched8.size()) ? (int32_t) kSched8[visit] : -1;
    h.generation  = gen;
    h.submit_us   = submit_us;
    h.ids         = std::move(ids);
    h.scores      = std::move(scores);
    return h;
}

// LLAMA_SHADOW_TABLE_PUMP (0011): the sampling hook ingests the next token's hints and issues them as if from the
// previous token's last visit, so visit 0 gets lead 1 and visits 1-3 leads 2-4; visit 0's lookup then counts the
// deadline as met, and nothing already issued is issued again
bool test_pump_ingest_from_previous_token() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4));
    for (int32_t v = 0; v < 5; ++v) {
        CHECK(q.submit(make_hint(1, 11, v, 1, { v, v + 8 })));
    }
    CHECK(q.submit(make_hint(1, 10, 6, 1, { 1 })));   // stale: passed before the pump
    q.ingest(1, 10, 7);
    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.collect_to_issue(10, 7, 1500, issued);
    CHECK(issued.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(issued[i].pos == 11);
        CHECK(issued[i].visit == (int32_t) i);
        CHECK(issued[i].lead == i + 1);
    }
    auto st = q.stats();
    CHECK(st.retired_late == 1);
    CHECK(st.dest_seen == 0);   // ingest does no deadline accounting
    q.drain(1, 11, 0, (int32_t) kSched8[0], 2000);
    q.collect_to_issue(11, 0, 2000, issued);
    CHECK(issued.size() == 1);  // only visit 4 is new; visits 1-3 were issued by the pump
    CHECK(issued[0].visit == 4);
    st = q.stats();
    CHECK(st.dest_had_hint == 1);
    CHECK(st.dest_missed_deadline == 0);
    CHECK(st.missed_deadline_by_visit[0] == 0);
    // a newer generation for a pumped visit is issued again (the shadow superseding a provisional table hint)
    CHECK(q.submit(make_hint(1, 11, 2, 2, { 5, 6 })));
    q.drain(1, 11, 1, (int32_t) kSched8[1], 2500);
    q.collect_to_issue(11, 1, 2500, issued);
    bool reissued = false;
    for (const auto & it : issued) {
        reissued |= it.visit == 2 && it.ids == std::vector<int32_t>{ 5, 6 };
    }
    CHECK(reissued);
    return true;
}

// LLAMA_MOE_CACHE_PREFETCH_BUDGET: a hint the budget cut is collected again at the next lookup; one cut before any of it
// was uploaded is not counted as issued, and misses its deadline if it is still starved when its visit comes
bool test_budget_carry() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4));
    for (int32_t v = 1; v <= 4; ++v) {
        CHECK(q.submit(make_hint(1, 10, v, 1, { v, v + 8 })));
    }
    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.drain(1, 10, 0, (int32_t) kSched8[0], 2000);
    q.collect_to_issue(10, 0, 2000, issued);
    CHECK(issued.size() == 4);
    for (const auto & it : issued) {
        CHECK(it.first_issue);
    }
    q.carry(issued[2], /*unstarted=*/true);   // visit 3: nothing uploaded
    q.carry(issued[3], /*unstarted=*/false);  // visit 4: partly uploaded
    auto st = q.stats();
    CHECK(st.issued_hints == 3);
    CHECK(st.lead_count == 3 && st.lead_sum == 1 + 2 + 4);

    q.drain(1, 10, 1, (int32_t) kSched8[1], 2500);
    q.collect_to_issue(10, 1, 2500, issued);
    CHECK(issued.size() == 2);                // visits 3 and 4 again (visit 2 was issued and not carried)
    CHECK(issued[0].visit == 3 && issued[0].first_issue && issued[0].lead == 2);
    CHECK(issued[1].visit == 4 && !issued[1].first_issue && issued[1].lead == 3);
    st = q.stats();
    CHECK(st.issued_hints == 4);
    CHECK(st.dest_had_hint == 1 && st.dest_missed_deadline == 0);

    q.carry(issued[0], /*unstarted=*/true);   // visit 3 starved again
    q.drain(1, 10, 2, (int32_t) kSched8[2], 3000);
    q.collect_to_issue(10, 2, 3000, issued);
    CHECK(issued.size() == 1 && issued[0].visit == 3 && issued[0].lead == 1); // still open, now lead 1
    q.carry(issued[0], /*unstarted=*/true);
    q.drain(1, 10, 3, (int32_t) kSched8[3], 3500);
    st = q.stats();
    CHECK(st.issued_hints == 3);
    CHECK(st.missed_deadline_by_visit[3] == 1 && st.dest_missed_deadline == 1);
    // not carried: issued once, not again
    q.collect_to_issue(10, 3, 3500, issued);
    CHECK(issued.empty());
    return true;
}

// LLAMA_MOE_CACHE_PREFETCH_INFLIGHT: the queued experts of a FIFO stream, asked newest -> oldest
bool test_inflight_fifo() {
    llama_moe_inflight_fifo<int> f;
    std::vector<bool> done(4, false); // what each batch's event query would say
    auto q = [&](int id) { return (bool) done[id]; };
    CHECK(f.pending(q) == 0 && f.size() == 0);
    f.push(0, 3);
    f.push(1, 2);
    f.push(2, 1);
    size_t nq = 0;
    CHECK(f.pending(q, &nq) == 6 && nq == 3 && f.size() == 3); // nothing done: every batch asked
    done[0] = true;
    nq = 0;
    CHECK(f.pending(q, &nq) == 3 && nq == 3 && f.size() == 2); // 2 and 1 queued; 0 found done and dropped
    done[1] = true;
    f.push(3, 4);
    nq = 0;
    CHECK(f.pending(q, &nq) == 5 && nq == 3 && f.size() == 2); // 3 and 2 queued; stops at 1
    done[2] = true;
    done[3] = true;
    nq = 0;
    CHECK(f.pending(q, &nq) == 0 && nq == 1 && f.size() == 0); // the newest is done, so all are: one query
    return true;
}

bool test_inflight_cap() {
    CHECK(llama_moe_inflight_cap(SIZE_MAX, 0, 7) == SIZE_MAX); // no cap, no budget
    CHECK(llama_moe_inflight_cap(4, 0, 7) == 4);               // the budget alone
    CHECK(llama_moe_inflight_cap(SIZE_MAX, 1, 0) == 1);
    CHECK(llama_moe_inflight_cap(SIZE_MAX, 1, 1) == 0);
    CHECK(llama_moe_inflight_cap(SIZE_MAX, 2, 9) == 0);        // over the cap: nothing, never negative
    CHECK(llama_moe_inflight_cap(3, 4, 0) == 3);               // the budget is the smaller
    CHECK(llama_moe_inflight_cap(3, 4, 2) == 2);
    return true;
}

// issue_live_prefetch's loop under LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=1: the room is asked once per issue call, each
// hint (earliest target first) takes what is left, and a cut hint is carried to the next lookup
bool test_inflight_carry() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4));
    for (int32_t v = 1; v <= 3; ++v) {
        CHECK(q.submit(make_hint(1, 10, v, 1, { v, v + 8 })));
    }
    llama_moe_inflight_fifo<int> fifo;
    std::vector<bool> done;          // per fake batch
    std::map<int32_t, size_t> got;   // experts of each visit's hint uploaded so far
    std::vector<llama_moe_hint_queue::issued_hint> issued;
    const size_t K = 1;
    auto issue = [&](int32_t visit, int64_t now) {
        q.drain(1, 10, visit, (int32_t) kSched8[visit], now);
        q.collect_to_issue(10, visit, now, issued);
        size_t room = llama_moe_inflight_cap(SIZE_MAX, K, fifo.pending([&](int id) { return (bool) done[id]; }));
        std::map<int32_t, size_t> up;
        for (const auto & it : issued) {
            const size_t need = it.ids.size() - got[it.visit];
            const size_t n_up = std::min(room, need);
            room -= n_up;
            got[it.visit] += n_up;
            up[it.visit] = n_up;
            if (n_up > 0) {
                fifo.push((int) done.size(), n_up);
                done.push_back(false);
            }
            if (n_up < need) {
                q.carry(it, n_up == 0);
            }
        }
        return up;
    };
    auto up = issue(0, 2000);  // nothing queued: room 1, visit 1 gets one expert, 2 and 3 none
    CHECK(issued.size() == 3);
    CHECK(up[1] == 1 && up[2] == 0 && up[3] == 0);
    CHECK(fifo.size() == 1);
    up = issue(1, 2500);       // visit 1 is due (its second expert is left to demand); the batch is still queued: room 0
    CHECK(issued.size() == 2 && issued[0].visit == 2 && issued[1].visit == 3);
    CHECK(up[2] == 0 && up[3] == 0);
    done[0] = true;
    up = issue(2, 3000);       // the batch completed: room 1, and visit 3 (2 is due) gets one
    CHECK(issued.size() == 1 && issued[0].visit == 3 && up[3] == 1);
    CHECK(fifo.size() == 1);
    const auto st = q.stats();
    CHECK(st.missed_deadline_by_visit[2] == 1); // visit 2 never started before its lookup
    return true;
}

bool test_lead_window_and_retirement() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4));
    for (int32_t v = 0; v < 8; ++v) {
        CHECK(q.submit(make_hint(1, 10, v, 1, { v, (v + 1) % 16 }, {}, 1000 + v * 10)));
    }

    // At cur=(10, 0): v=0 is already at cur_ord -> retired as late; v=1..4 issued with leads 1..4
    q.drain(1, 10, 0, (int32_t) kSched8[0], 2000);
    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.collect_to_issue(10, 0, 2000, issued);

    CHECK(issued.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        const int32_t v = (int32_t) (i + 1);
        CHECK(issued[i].pos == 10);
        CHECK(issued[i].visit == v);
        CHECK(issued[i].target_slot == (int32_t) kSched8[v]);
        CHECK(issued[i].lead == i + 1);
        CHECK(issued[i].ids == (std::vector<int32_t>{ v, (v + 1) % 16 }));
    }

    auto st = q.stats();
    CHECK(st.retired_late == 1);
    CHECK(st.issued_hints == 4);
    CHECK(st.gaps == 0);

    // At cur=(10, 1): v=1 matches need (submit_to_need = 3000 - 1010 = 1990 us, issue_to_need = 1000 us)
    // v=2..4 already issued (not re-issued); v=5 newly issued at lead 4 (target_slot=6, looped alias!)
    q.drain(1, 10, 1, (int32_t) kSched8[1], 3000);
    q.collect_to_issue(10, 1, 3000, issued);
    CHECK(issued.size() == 1);
    CHECK(issued[0].visit == 5);
    CHECK(issued[0].target_slot == 6);
    CHECK(issued[0].lead == 4);

    st = q.stats();
    CHECK(st.dest_seen == 1);
    CHECK(st.dest_had_hint == 1);
    CHECK(st.dest_missed_deadline == 0);
    CHECK(st.need_matched_count == 1);
    CHECK(st.submit_to_need_us_sum == 1990);
    CHECK(st.issue_to_need_us_sum == 1000);
    return true;
}

bool test_sparse_gaps_no_compression() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4));
    // Submit ONLY v=3 and v=6 (leaving gaps at v=1,2,4,5)
    CHECK(q.submit(make_hint(1, 5, 3, 1, { 2, 3 })));
    CHECK(q.submit(make_hint(1, 5, 6, 1, { 7, 8 })));

    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.drain(1, 5, 0, (int32_t) kSched8[0], 5000);
    q.collect_to_issue(5, 0, 5000, issued);

    // At (5, 0) with lead 4: window is v=1,2,3,4 -> ONLY v=3 (lead 3) is issued, v=6 must NOT be pulled early!
    CHECK(issued.size() == 1);
    CHECK(issued[0].visit == 3);
    CHECK(issued[0].target_slot == 4);
    CHECK(issued[0].lead == 3);
    CHECK(q.stats().gaps == 3); // v=1,2,4

    // At (5, 1): v=1 missed deadline, window v=2,3,4,5 still does not include v=6
    q.drain(1, 5, 1, (int32_t) kSched8[1], 6000);
    q.collect_to_issue(5, 1, 6000, issued);
    CHECK(issued.empty());
    CHECK(q.stats().dest_missed_deadline == 1);

    // At (5, 2): window v=3,4,5,6 -> v=6 is now issued at lead 4!
    q.drain(1, 5, 2, (int32_t) kSched8[2], 7000);
    q.collect_to_issue(5, 2, 7000, issued);
    CHECK(issued.size() == 1);
    CHECK(issued[0].visit == 6);
    CHECK(issued[0].target_slot == 7);
    CHECK(issued[0].lead == 4);
    return true;
}

bool test_validation_alias_and_empty_hints() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/2));

    // Wrong target_slot: visit 3 expects unrolled slot 4, NOT physical layer 1
    auto bad_alias = make_hint(1, 2, 3, 1, { 0, 1 });
    bad_alias.target_slot = 1;
    CHECK(!q.submit(bad_alias));

    // Wrong expert IDs
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { -1 })));
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { 16 })));
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { 0, 1, 2, 3, 4 }))); // > n_expert_used (4)

    // Bad scores
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { 0, 1 }, { 0.5f }))); // length mismatch
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { 0 }, { std::numeric_limits<float>::quiet_NaN() })));
    CHECK(!q.submit(make_hint(1, 2, 1, 1, { 0 }, { std::numeric_limits<float>::infinity() })));

    // Out-of-range pos/visit
    CHECK(!q.submit(make_hint(1, -1, 1, 1, { 0 })));
    auto bad_visit = make_hint(1, 2, 0, 1, { 0 });
    bad_visit.visit = 8;
    CHECK(!q.submit(bad_visit));

    // Wrong epoch
    CHECK(!q.submit(make_hint(99, 2, 1, 1, { 0 })));

    auto st = q.stats();
    CHECK(st.rejected_range == 9);
    CHECK(st.rejected_epoch == 1);
    CHECK(st.accepted == 0);

    // Valid empty hint occupies destination without being treated as a gap and emits 0 uploads
    CHECK(q.submit(make_hint(1, 2, 1, 1, {}, {})));
    CHECK(q.stats().empty_hints == 1);

    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.drain(1, 2, 0, (int32_t) kSched8[0], 1000);
    q.collect_to_issue(2, 0, 1000, issued);
    CHECK(issued.empty());
    st = q.stats();
    CHECK(st.issued_hints == 1); // empty hint was processed at destination (2,1)
    CHECK(st.gaps == 1);         // only (2,2) was a gap, not (2,1)
    return true;
}

bool test_supersede_and_passed_retirement() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/2));

    // Pending superseding before issue
    CHECK(q.submit(make_hint(1, 3, 5, 1, { 1, 2 })));
    CHECK(q.submit(make_hint(1, 3, 5, 2, { 9, 10 })));
    CHECK(q.submit(make_hint(1, 3, 5, 1, { 3, 4 }))); // stale generation -> ignored
    CHECK(q.submit(make_hint(1, 3, 2, 1, { 5, 6 }))); // will be skipped past -> retired_passed

    std::vector<llama_moe_hint_queue::issued_hint> issued;
    q.drain(1, 3, 0, (int32_t) kSched8[0], 1000);
    // Jump directly to (3, 4), skipping (3, 2)
    q.drain(1, 3, 4, (int32_t) kSched8[4], 2000);
    q.collect_to_issue(3, 4, 2000, issued);

    CHECK(issued.size() == 1);
    CHECK(issued[0].visit == 5);
    CHECK(issued[0].ids == (std::vector<int32_t>{ 9, 10 }));

    // Supersede AFTER already issued (gen 3 > gen 2) before (3, 5) arrives
    CHECK(q.submit(make_hint(1, 3, 5, 3, { 11, 12 })));
    q.drain(1, 3, 4, (int32_t) kSched8[4], 2500);
    q.collect_to_issue(3, 4, 2500, issued);
    CHECK(issued.size() == 1);
    CHECK(issued[0].ids == (std::vector<int32_t>{ 11, 12 }));

    auto st = q.stats();
    CHECK(st.superseded == 2);
    CHECK(st.ignored_stale_gen == 1);
    CHECK(st.retired_passed == 1);
    return true;
}

bool test_gate_and_discard_mode() {
    {
        llama_moe_hint_queue q(make_cfg(/*lead=*/2, /*cap=*/32, /*gate=*/0.25f, /*discard=*/false));
        CHECK(q.submit(make_hint(1, 1, 1, 1, { 4, 5, 6, 7 }, { 0.40f, 0.25f, 0.249f, 0.01f })));
        std::vector<llama_moe_hint_queue::issued_hint> issued;
        q.drain(1, 1, 0, (int32_t) kSched8[0], 1000);
        q.collect_to_issue(1, 0, 1000, issued);
        CHECK(issued.size() == 1);
        CHECK(issued[0].ids == (std::vector<int32_t>{ 4, 5 }));
    }
    {
        llama_moe_hint_queue q(make_cfg(/*lead=*/2, /*cap=*/32, /*gate=*/0.0f, /*discard=*/true));
        CHECK(q.submit(make_hint(1, 1, 1, 1, { 4, 5 })));
        std::vector<llama_moe_hint_queue::issued_hint> issued;
        q.drain(1, 1, 0, (int32_t) kSched8[0], 1000);
        q.collect_to_issue(1, 0, 1000, issued);
        CHECK(issued.empty());
        CHECK(q.stats().discarded_hints == 1);
        CHECK(q.stats().issued_hints == 1);
    }
    return true;
}

bool test_epoch_reset_and_overflow() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4, /*cap=*/8));
    // Fill bounded capacity=8, verify overflow is nonblocking and rejected
    for (int i = 0; i < 12; ++i) {
        const bool ok = q.submit(make_hint(1, 10 + i / 8, i % 8, 1, { i % 16 }));
        CHECK(ok == (i < 8));
    }
    auto st = q.stats();
    CHECK(st.accepted == 8);
    CHECK(st.rejected_overflow == 4);

    // Drain into timeline, enqueue 2 more into inbox, then reset to epoch 2
    q.drain(1, 9, 7, (int32_t) kSched8[7], 1000);
    CHECK(q.pending_count() == 8);
    CHECK(q.submit(make_hint(1, 12, 0, 1, { 1 })));
    CHECK(q.submit(make_hint(1, 12, 1, 1, { 2 })));

    q.reset(2);
    CHECK(q.active_epoch() == 2);
    CHECK(q.pending_count() == 0);
    CHECK(!q.submit(make_hint(1, 12, 2, 1, { 3 }))); // stale epoch rejected
    CHECK(q.submit(make_hint(2, 0, 1, 1, { 4 })));   // new epoch accepted

    st = q.stats();
    CHECK(st.canceled_reset == 10); // 8 timeline + 2 inbox
    CHECK(st.rejected_epoch == 1);
    return true;
}

bool test_replay_parity_matched_availability() {
    // Compare matched-availability stream across 4 tokens x 8 visits at lead=1 and lead=4
    for (size_t lead : { size_t(1), size_t(4) }) {
        llama_moe_hint_queue q(make_cfg(lead, /*cap=*/256));
        const int n_tok = 4;
        const int n_vis = (int) kSched8.size();

        // Pre-submit all future hints (matched availability to replay file!)
        for (int p = 0; p < n_tok; ++p) {
            for (int v = 0; v < n_vis; ++v) {
                CHECK(q.submit(make_hint(1, p, v, 1, { (p * 3 + v) % 16, (p * 5 + v + 1) % 16 })));
            }
        }

        // Track what replay issues for the first time at each lookup k = p*n_vis + v
        std::vector<int64_t> replay_ords;
        std::vector<int64_t> live_ords;
        std::vector<bool>    replay_seen(n_tok * n_vis, false);

        std::vector<llama_moe_hint_queue::issued_hint> issued;
        for (int p = 0; p < n_tok; ++p) {
            for (int v = 0; v < n_vis; ++v) {
                const int k = p * n_vis + v;
                q.drain(1, p, v, (int32_t) kSched8[v], (int64_t) k * 100);
                q.collect_to_issue(p, v, (int64_t) k * 100, issued);
                for (const auto & h : issued) {
                    const int64_t ord = (int64_t) h.pos * n_vis + h.visit;
                    CHECK(h.lead == (size_t) (ord - k));
                    CHECK(h.target_slot == (int32_t) kSched8[h.visit]);
                    live_ords.push_back(ord);
                }
                for (size_t d = 1; d <= lead; ++d) {
                    const int dest = k + (int) d;
                    if (dest < n_tok * n_vis && !replay_seen[dest]) {
                        replay_seen[dest] = true;
                        replay_ords.push_back(dest);
                    }
                }
            }
        }
        CHECK(live_ords == replay_ords);
        auto st = q.stats();
        CHECK(st.issued_hints == (size_t) (n_tok * n_vis - 1));
        CHECK(st.dest_missed_deadline == 0);
        CHECK(st.dest_had_hint == (size_t) (n_tok * n_vis - 1));
    }
    return true;
}

bool test_concurrent_producer_consumer() {
    llama_moe_hint_queue q(make_cfg(/*lead=*/4, /*cap=*/32));
    std::atomic<bool> done{false};

    std::thread producer([&]() {
        for (int p = 0; p < 200; ++p) {
            std::vector<llama_moe_hint> batch;
            batch.reserve(kSched8.size());
            for (int v = 0; v < (int) kSched8.size(); ++v) {
                batch.push_back(make_hint(1, p, v, 1, { (p + v) % 16, (p + v + 3) % 16 }));
            }
            q.submit_batch(std::move(batch));
            if (p % 25 == 0) {
                std::this_thread::yield();
            }
        }
        done.store(true, std::memory_order_release);
    });

    std::vector<llama_moe_hint_queue::issued_hint> issued;
    for (int p = 0; p < 200; ++p) {
        for (int v = 0; v < (int) kSched8.size(); ++v) {
            q.drain(1, p, v, (int32_t) kSched8[v], ggml_time_us());
            q.collect_to_issue(p, v, ggml_time_us(), issued);
            for (const auto & h : issued) {
                CHECK(h.target_slot == (int32_t) kSched8[h.visit]);
            }
        }
    }
    producer.join();
    CHECK(done.load());

    auto st = q.stats();
    CHECK(st.submitted == 200u * kSched8.size());
    CHECK(st.submitted == st.accepted + st.rejected_epoch + st.rejected_range + st.rejected_overflow);
    return true;
}

bool test_shadow_end_to_end_live_pipeline(const std::string & model_path, bool use_gpu) {
    llama_shadow_params sp;
    sp.n_gpu_layers      = use_gpu ? 999 : 0;
    sp.n_threads         = 2;
    sp.type_k            = GGML_TYPE_COUNT; // auto
    sp.type_v            = GGML_TYPE_COUNT;
    sp.keep_full_outputs = false;

    auto shadow = llama_shadow::create(model_path, sp);
    CHECK(shadow != nullptr);
    if (use_gpu) {
        CHECK(shadow->uses_pinned_staging());
    }

    llama_moe_hint_queue_config cfg;
    cfg.schedule_target_slot = shadow->schedule_target_slot();
    cfg.n_expert             = shadow->n_expert();
    cfg.n_expert_used        = shadow->n_expert_used();
    cfg.capacity             = 512;
    cfg.lead                 = 4;
    cfg.initial_epoch        = 1;

    llama_moe_hint_queue q(cfg);

    // Prefill 2 tokens [1, 3] at pos [0, 1], then incrementally predict pos 2 and pos 3
    llama_shadow_output out;
    const llama_token prefill_toks[2] = { 1, 3 };
    const llama_pos   prefill_pos[2]  = { 0, 1 };
    CHECK(shadow->eval(prefill_toks, prefill_pos, 2, out));

    const llama_token dec_toks[2] = { 5, 7 };
    const int32_t n_vis  = shadow->n_visits();
    const int32_t n_used = shadow->n_expert_used();
    const auto & sched   = shadow->schedule_target_slot();

    for (int step = 0; step < 2; ++step) {
        const llama_pos p = 2 + step;
        CHECK(shadow->eval(&dec_toks[step], &p, 1, out));
        CHECK(out.n_tokens == 1 && out.n_visits == n_vis && out.n_expert_used == n_used);

        std::vector<llama_moe_hint> batch;
        batch.reserve(n_vis);
        for (int32_t v = 0; v < n_vis; ++v) {
            const size_t base = (size_t) v * n_used;
            llama_moe_hint h;
            h.epoch       = 1;
            h.pos         = p;
            h.visit       = v;
            h.target_slot = (int32_t) sched[v];
            h.generation  = 1;
            h.ids.assign(out.ids.data() + base, out.ids.data() + base + n_used);
            h.scores.assign(out.scores.data() + base, out.scores.data() + base + n_used);
            batch.push_back(std::move(h));
        }
        CHECK(q.submit_batch(std::move(batch)) == (size_t) n_vis);

        // Simulate target walking visits 0..n_vis-1 for position p
        std::vector<llama_moe_hint_queue::issued_hint> issued;
        int issued_for_p = 0;
        for (int32_t v = 0; v < n_vis; ++v) {
            q.drain(1, p, v, (int32_t) sched[v], ggml_time_us());
            q.collect_to_issue(p, v, ggml_time_us(), issued);
            for (const auto & ih : issued) {
                CHECK(ih.pos == p);
                CHECK(ih.target_slot == (int32_t) sched[ih.visit]);
                const size_t base = (size_t) ih.visit * n_used;
                CHECK(ih.ids.size() == (size_t) n_used);
                for (int32_t j = 0; j < n_used; ++j) {
                    CHECK(ih.ids[j] == out.ids[base + j]);
                }
                issued_for_p++;
            }
        }
        // Visit 0 of each token arrives at cur_ord -> retired late; visits 1..n_vis-1 issued!
        CHECK(issued_for_p == n_vis - 1);
    }

    auto st = q.stats();
    CHECK(st.accepted == (size_t) (2 * n_vis));
    CHECK(st.issued_hints == (size_t) (2 * (n_vis - 1)));
    CHECK(st.retired_late == 2); // visit 0 of each of the 2 tokens
    std::printf("  shadow e2e (%s, %s, kv=%s, pinned=%d): visits=%d issued=%zu late=%zu\n",
            model_path.c_str(), use_gpu ? "CUDA" : "CPU", ggml_type_name(shadow->kv_type_k()),
            shadow->uses_pinned_staging() ? 1 : 0, n_vis, st.issued_hints, st.retired_late);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Calibration map (LLAMA_SHADOW_CALIB) tests
// ---------------------------------------------------------------------------------------------------------------

struct calib_spec {
    std::string                      score       = "softmax";
    std::string                      input_dtype = "f32";
    uint32_t                         version     = 1;
    std::vector<std::vector<double>> edges;
    std::vector<std::vector<float>>  rates;
    std::vector<int32_t>             probe_visit;
    std::vector<float>               probe_score;
    std::vector<float>               probe_expected;
};

// Independent reference: linear scan for the last edge <= s (NumPy searchsorted side="right" minus one), clipped.
float ref_lookup(const calib_spec & c, int32_t v, float score) {
    const float s = c.input_dtype == "f16" ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(score)) : score;
    const auto & e = c.edges[v];
    int64_t b = -1;
    if (std::isnan(s)) {
        b = (int64_t) e.size() - 1;
    } else {
        for (size_t i = 0; i < e.size(); ++i) {
            if (e[i] <= (double) s) {
                b = (int64_t) i;
            }
        }
    }
    b = std::max<int64_t>(0, std::min<int64_t>(b, (int64_t) c.rates[v].size() - 1));
    return c.rates[v][b];
}

void add_probes(calib_spec & c) {
    c.probe_visit.clear();
    c.probe_score.clear();
    for (int32_t v = 0; v < (int32_t) c.edges.size(); ++v) {
        const auto & e = c.edges[v];
        for (size_t i = 0; i < e.size(); ++i) {
            const float x = (float) e[i];
            for (float s : { x, std::nextafter(x, -INFINITY), std::nextafter(x, INFINITY) }) {
                c.probe_visit.push_back(v);
                c.probe_score.push_back(s);
            }
            if (i + 1 < e.size()) {
                c.probe_visit.push_back(v);
                c.probe_score.push_back((float) ((e[i] + e[i + 1]) / 2));
            }
        }
        for (float s : { (float) e.front() - 1.0f, (float) e.back() + 1.0f, -INFINITY, INFINITY }) {
            c.probe_visit.push_back(v);
            c.probe_score.push_back(s);
        }
    }
    c.probe_expected.clear();
    for (size_t i = 0; i < c.probe_visit.size(); ++i) {
        c.probe_expected.push_back(ref_lookup(c, c.probe_visit[i], c.probe_score[i]));
    }
}

std::string write_calib(const calib_spec & c, const char * name) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "shadow_calib");
    gguf_set_val_u32(ctx, "shadow_calib.version", c.version);
    gguf_set_val_str(ctx, "shadow_calib.score", c.score.c_str());
    gguf_set_val_str(ctx, "shadow_calib.input_dtype", c.input_dtype.c_str());
    gguf_set_val_u32(ctx, "shadow_calib.n_visits", (uint32_t) c.edges.size());
    gguf_set_val_str(ctx, "shadow_calib.source", "synthetic");
    std::vector<int32_t> ne;
    std::vector<double>  ev;
    std::vector<float>   rv;
    for (size_t v = 0; v < c.edges.size(); ++v) {
        ne.push_back((int32_t) c.edges[v].size());
        ev.insert(ev.end(), c.edges[v].begin(), c.edges[v].end());
        rv.insert(rv.end(), c.rates[v].begin(), c.rates[v].end());
    }
    gguf_set_arr_data(ctx, "shadow_calib.n_edges", GGUF_TYPE_INT32, ne.data(), ne.size());
    gguf_set_arr_data(ctx, "shadow_calib.edges", GGUF_TYPE_FLOAT64, ev.data(), ev.size());
    gguf_set_arr_data(ctx, "shadow_calib.rates", GGUF_TYPE_FLOAT32, rv.data(), rv.size());
    gguf_set_arr_data(ctx, "shadow_calib.probe.visit", GGUF_TYPE_INT32, c.probe_visit.data(), c.probe_visit.size());
    gguf_set_arr_data(ctx, "shadow_calib.probe.score", GGUF_TYPE_FLOAT32, c.probe_score.data(), c.probe_score.size());
    gguf_set_arr_data(ctx, "shadow_calib.probe.expected", GGUF_TYPE_FLOAT32, c.probe_expected.data(), c.probe_expected.size());
    const bool ok = gguf_write_to_file(ctx, path.c_str(), /*only_meta =*/ true);
    gguf_free(ctx);
    return ok ? path : std::string();
}

bool load_throws(const std::string & path) {
    try {
        llama_shadow_calib::load(path);
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

calib_spec synthetic_spec(int32_t n_visits) {
    calib_spec c;
    for (int32_t v = 0; v < n_visits; ++v) {
        // visit-dependent edges and rates so a visit mix-up is caught
        c.edges.push_back({ 0.0, 0.01 * (v + 1), 0.05 + 0.01 * v, 0.2, 1.0 });
        c.rates.push_back({ 0.05f, 0.25f + 0.01f * v, 0.5f, 0.9f });
    }
    add_probes(c);
    return c;
}

bool test_calib_synthetic() {
    // 1. Lookup semantics against the independent reference, F32 and F16 input rounding
    for (const char * dtype : { "f32", "f16" }) {
        calib_spec c = synthetic_spec(3);
        c.input_dtype = dtype;
        add_probes(c);
        const std::string path = write_calib(c, "shadow_calib_synth.gguf");
        CHECK(!path.empty());
        auto m = llama_shadow_calib::load(path);
        CHECK(m != nullptr && m->n_visits() == 3);
        CHECK(m->count_probe_mismatches() == 0);
        CHECK(m->round_f16 == (std::strcmp(dtype, "f16") == 0));
        // right-closed bins: a score equal to an edge falls in the bin that starts there
        CHECK(m->apply(0, 0.2f) == (c.input_dtype == "f16" ? ref_lookup(c, 0, 0.2f) : 0.9f));
        CHECK(m->apply(1, 0.0f) == 0.05f);
        CHECK(m->apply(2, -5.0f) == 0.05f);   // below the first edge -> first bin
        CHECK(m->apply(2, 7.0f) == 0.9f);     // above the last edge  -> last bin
        CHECK(m->apply(2, NAN) == 0.9f);      // NaN sorts last, as in NumPy
        CHECK(m->apply(1, 0.03f) == c.rates[1][1]);   // visit-specific rate
        CHECK(m->apply(2, 0.04f) == c.rates[2][1]);
        CHECK(m->apply(2, 0.03f) == 0.05f);           // 0.03f < 0.03 (double edge): first bin
    }
    // 2. Malformed maps are refused
    {
        calib_spec c = synthetic_spec(2);
        c.probe_expected[3] += 0.125f;                 // a probe that disagrees
        CHECK(load_throws(write_calib(c, "shadow_calib_bad_probe.gguf")));
    }
    {
        calib_spec c = synthetic_spec(2);
        c.rates[1] = { 0.5f, 0.4f, 0.6f, 0.7f };       // not monotone
        add_probes(c);
        CHECK(load_throws(write_calib(c, "shadow_calib_bad_rates.gguf")));
    }
    {
        calib_spec c = synthetic_spec(2);
        c.edges[0] = { 0.0, 0.2, 0.2, 0.3, 1.0 };      // repeated edge
        add_probes(c);
        CHECK(load_throws(write_calib(c, "shadow_calib_bad_edges.gguf")));
    }
    {
        calib_spec c = synthetic_spec(2);
        c.score = "probability";
        CHECK(load_throws(write_calib(c, "shadow_calib_bad_score.gguf")));
    }
    {
        calib_spec c = synthetic_spec(2);
        c.version = 2;
        CHECK(load_throws(write_calib(c, "shadow_calib_bad_version.gguf")));
    }
    CHECK(load_throws((std::filesystem::temp_directory_path() / "shadow_calib_missing.gguf").string()));

    // 3. hint_scores reads the score the map was fitted on, and refuses a logit map without topk_logits
    {
        calib_spec c = synthetic_spec(2);
        auto m = llama_shadow_calib::load(write_calib(c, "shadow_calib_hint.gguf"));
        llama_shadow_output out;
        out.n_tokens = 1; out.n_visits = 2; out.n_expert = 8; out.n_expert_used = 3;
        out.ids         = { 1, 2, 3, 4, 5, 6 };
        out.scores      = { 0.6f, 0.1f, 0.001f, 0.3f, 0.04f, 0.02f };
        out.topk_logits = { 0.9f, 0.15f, 0.0f, 0.5f, 0.1f, -1.0f };
        std::vector<float> p;
        CHECK(m->hint_scores(out, 0, 1, p));
        CHECK(p == (std::vector<float>{ 0.9f, c.rates[1][1], 0.05f }));
        m->kind = llama_shadow_calib::score_kind::logit;
        CHECK(m->hint_scores(out, 0, 1, p));
        CHECK(p == (std::vector<float>{ 0.9f, 0.5f, 0.05f }));
        out.topk_logits.clear();
        CHECK(!m->hint_scores(out, 0, 1, p));
        CHECK(!m->hint_scores(out, 0, 2, p));   // visit out of range
    }
    // 4. Gate on calibrated scores issues the prefix whose P(selected) >= gate
    {
        llama_moe_hint_queue q(make_cfg(/*lead=*/2, /*cap=*/32, /*gate=*/0.5f, /*discard=*/false));
        calib_spec c = synthetic_spec(8);
        auto m = llama_shadow_calib::load(write_calib(c, "shadow_calib_gate.gguf"));
        const std::vector<float> raw = { 0.6f, 0.1f, 0.07f, 0.001f };  // raw softmax: 0.1 would pass a raw 0.05 gate
        std::vector<float> cal;
        for (float s : raw) {
            cal.push_back(m->apply(1, s));
        }
        CHECK(cal == (std::vector<float>{ 0.9f, 0.5f, 0.5f, 0.05f }));
        CHECK(q.submit(make_hint(1, 1, 1, 1, { 4, 5, 6, 7 }, cal)));
        std::vector<llama_moe_hint_queue::issued_hint> issued;
        q.drain(1, 1, 0, (int32_t) kSched8[0], 1000);
        q.collect_to_issue(1, 0, 1000, issued);
        CHECK(issued.size() == 1);
        CHECK(issued[0].ids == (std::vector<int32_t>{ 4, 5, 6 }));
    }
    return true;
}

// A sidecar written by llamacpp/convert_calib.py: loading it re-checks every NumPy probe bit for bit.
bool test_calib_sidecar(const std::string & path) {
    std::unique_ptr<llama_shadow_calib> m;
    try {
        m = llama_shadow_calib::load(path);
    } catch (const std::exception & err) {
        std::fprintf(stderr, "  calib load failed: %s\n", err.what());
        CHECK(false);
    }
    CHECK(m->count_probe_mismatches() == 0);
    for (int32_t v = 0; v < m->n_visits(); ++v) {
        CHECK(m->rates[v].size() + 1 == m->edges[v].size());
    }
    std::printf("  calib %s: score=%s input=%s visits=%d probes=%zu (all match NumPy), source=%s\n",
            path.c_str(), m->score_name(), m->round_f16 ? "f16" : "f32", m->n_visits(), m->probe_visit.size(),
            m->source.c_str());
    return true;
}

// Live path with a real shadow: top-k logits match the full logits on both readback paths (pinned single-token
// staging and multi-token), calibrated hint scores are nonincreasing in rank, and the calibrated gate keeps a prefix.
bool test_calib_shadow(const std::string & model_path, const std::string & calib_path, bool use_gpu) {
    auto m = llama_shadow_calib::load(calib_path);

    llama_shadow_params sp;
    sp.n_gpu_layers = use_gpu ? 999 : 0;
    sp.n_threads    = 2;
    sp.type_k       = GGML_TYPE_COUNT;
    sp.type_v       = GGML_TYPE_COUNT;

    llama_shadow_params sp_lgt = sp;
    sp_lgt.topk_logits = true;
    llama_shadow_params sp_full = sp;
    sp_full.keep_full_outputs = true;

    auto a = llama_shadow::create(model_path, sp_lgt);
    auto b = llama_shadow::create(model_path, sp_full);
    CHECK(a && b);
    if (m->n_visits() != a->n_visits()) {
        std::printf("  calib %s has %d visits, model %d: skipped\n", calib_path.c_str(), m->n_visits(), a->n_visits());
        return true;
    }
    const int32_t n_vis  = a->n_visits();
    const int32_t n_used = a->n_expert_used();
    const int32_t n_exp  = a->n_expert();

    const std::vector<llama_token> toks = { 1, 3, 5, 7, 11, 13 };
    std::vector<llama_pos> pos(toks.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        pos[i] = (llama_pos) i;
    }

    size_t n_checked = 0, n_pass_half = 0, n_hint = 0;
    float max_err = 0.0f;
    auto compare = [&](const llama_shadow_output & oa, const llama_shadow_output & ob) {
        if (oa.ids != ob.ids || (int32_t) oa.topk_logits.size() != oa.n_tokens * n_vis * n_used) {
            return false;
        }
        std::vector<float> p;
        for (int32_t t = 0; t < oa.n_tokens; ++t) {
            for (int32_t v = 0; v < n_vis; ++v) {
                const size_t base = ((size_t) t * n_vis + v) * n_used;
                for (int32_t j = 0; j < n_used; ++j) {
                    const float full = ob.logits[((size_t) t * n_vis + v) * n_exp + oa.ids[base + j]];
                    max_err = std::max(max_err, std::fabs(full - oa.topk_logits[base + j]));
                }
                if (!m->hint_scores(oa, t, v, p)) {
                    return false;
                }
                for (int32_t j = 0; j < n_used; ++j) {
                    if (j > 0 && p[j] > p[j - 1]) {
                        return false;
                    }
                    const float src = m->kind == llama_shadow_calib::score_kind::logit ? oa.topk_logits[base + j] : oa.scores[base + j];
                    if (p[j] != m->apply(v, src)) {
                        return false;
                    }
                    n_pass_half += p[j] >= 0.5f;
                    n_hint++;
                }
                n_checked++;
            }
        }
        return true;
    };

    llama_shadow_output oa, ob;
    // multi-token prefill (pageable readback), then single tokens (pinned staging on GPU)
    CHECK(a->eval(toks.data(), pos.data(), 4, oa));
    CHECK(b->eval(toks.data(), pos.data(), 4, ob));
    CHECK(compare(oa, ob));
    for (size_t i = 4; i < toks.size(); ++i) {
        CHECK(a->eval(&toks[i], &pos[i], 1, oa));
        CHECK(b->eval(&toks[i], &pos[i], 1, ob));
        CHECK(compare(oa, ob));
    }
    CHECK(max_err <= 1e-4f);
    std::printf("  calib live (%s, %s, %s map): %zu token-visits, top-k logit max err %.3g, %.1f%% of top-%d hints at P >= 0.5\n",
            model_path.c_str(), use_gpu ? "CUDA" : "CPU", m->score_name(), n_checked, max_err,
            100.0 * n_pass_half / std::max<size_t>(1, n_hint), n_used);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// MCT1 replay records (LLAMA_MOE_CACHE_PREFETCH)
// ---------------------------------------------------------------------------------------------------------------

bool test_mct1_gated_record_sizes() {
    const int32_t k = 8, mb = 32;
    // recorded trace records: n_tokens * n_used IDs
    CHECK(llama_moe_mct1_record_size_ok(8, 8, k, mb));
    CHECK(llama_moe_mct1_record_size_ok(8, 32 * 8, k, mb));
    // gated hint records (shadow_mct.py --gate/--calib): fewer IDs than n_used, including none; these stopped every
    // gated replay at lookup 0 before the fix
    CHECK(llama_moe_mct1_record_size_ok(8, 3, k, mb));
    CHECK(llama_moe_mct1_record_size_ok(8, 0, k, mb));
    CHECK(llama_moe_mct1_record_size_ok(3, 3, k, mb));   // writer since the fix: n_used = len(ids)
    CHECK(llama_moe_mct1_record_size_ok(0, 0, k, mb));
    // still rejected
    CHECK(!llama_moe_mct1_record_size_ok(9, 8, k, mb));
    CHECK(!llama_moe_mct1_record_size_ok(-1, 0, k, mb));
    CHECK(!llama_moe_mct1_record_size_ok(8, -1, k, mb));
    CHECK(!llama_moe_mct1_record_size_ok(8, 32 * 8 + 1, k, mb));
    return true;
}

// Every record of an MCT1 file (a trace or a hint file) passes the reader's size check.
bool test_mct1_file(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    CHECK(f != nullptr);
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0; ) {
        b.insert(b.end(), buf, buf + n);
    }
    std::fclose(f);
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, b.data() + o, 4); return v; };
    CHECK(b.size() >= 16 && std::memcmp(b.data(), "MCT1", 4) == 0);
    const uint32_t n_layer = u32(4), n_used = u32(8), n_group = u32(12);
    size_t o = 16;
    for (uint32_t g = 0; g < n_group; ++g) {  // header layout as in llamacpp/shadow_mct.py read_mct
        CHECK(o + 12 <= b.size());
        o += 12 + 4 * (size_t) u32(o + 8) + 16 + 24;
        CHECK(o + 4 <= b.size());
        o += 4 + 8 * (size_t) u32(o);
    }
    size_t n_rec = 0, n_short = 0, n_ids_total = 0;
    while (o < b.size()) {
        CHECK(o + 12 <= b.size());
        int32_t r[3];
        std::memcpy(r, b.data() + o, 12);
        o += 12;
        CHECK(r[0] >= 0 && (uint32_t) r[0] < n_layer);
        CHECK(llama_moe_mct1_record_size_ok(r[1], r[2], (int32_t) n_used, 32));
        CHECK(o + 4 * (size_t) r[2] <= b.size());
        o += 4 * (size_t) r[2];
        n_rec++;
        n_short += r[2] < (int32_t) n_used;
        n_ids_total += r[2];
    }
    CHECK(n_rec > 0);
    std::printf("  mct1 %s: %zu records, %.2f IDs per record, %zu shorter than n_used = %u, all pass the reader's size check\n",
            path.c_str(), n_rec, (double) n_ids_total / n_rec, n_short, n_used);
    return true;
}

// Chunked release (LLAMA_SHADOW_CHUNKS) on a real shadow, synthetic tokens: unchunked and chunked shadows in the live
// configuration agree bit for bit on every decode, in the final output and in each chunk as released, in order.
bool test_chunked_release(const std::string & model_path, const std::string & spec, bool use_gpu) {
    llama_shadow_params sp;
    sp.n_gpu_layers = use_gpu ? 999 : 0;
    sp.n_threads    = 2;
    sp.type_k       = GGML_TYPE_COUNT;
    sp.type_v       = GGML_TYPE_COUNT;
    sp.topk_logits  = true;
    llama_shadow_params sa = sp;
    sa.lean_graph = false;    // reference: the original graph, one chunk
    auto a = llama_shadow::create(model_path, sa);
    auto b = llama_shadow::create(model_path, sp);
    CHECK(a && b);
    CHECK(b->set_route_chunk_ends(b->chunk_ends_from_spec(spec)));
    const auto ends = b->route_chunk_ends();
    CHECK(!ends.empty() && ends.back() == b->n_visits());
    const int32_t k = a->n_expert_used();

    const int32_t n_ctx = (int32_t) a->n_ctx_train();
    const int32_t n_prefill = std::min(24, n_ctx / 2), n_dec = std::min(16, n_ctx - n_prefill);
    std::vector<llama_token> toks(n_prefill + n_dec);
    std::vector<llama_pos>   pos(toks.size());
    uint32_t x = 12345;
    for (size_t i = 0; i < toks.size(); ++i) {
        x = x * 1664525u + 1013904223u;
        toks[i] = (llama_token) ((x >> 8) % std::min<uint32_t>(a->n_vocab(), 200000u));
        pos[i]  = (llama_pos) i;
    }
    auto same = [](const llama_shadow_output & p, const llama_shadow_output & q) {
        return p.ids == q.ids && p.scores.size() == q.scores.size() && p.topk_logits.size() == q.topk_logits.size() &&
               std::memcmp(p.scores.data(), q.scores.data(), p.scores.size() * sizeof(float)) == 0 &&
               std::memcmp(p.topk_logits.data(), q.topk_logits.data(), p.topk_logits.size() * sizeof(float)) == 0;
    };
    llama_shadow_output oa, ob;
    CHECK(a->eval(toks.data(), pos.data(), n_prefill, oa));
    CHECK(b->eval(toks.data(), pos.data(), n_prefill, ob));
    CHECK(same(oa, ob));

    std::vector<int32_t> seen, snap_ids;
    std::vector<float>   snap_sc, snap_lg;
    const llama_shadow_chunk_callback cb = [&](const llama_shadow_output & so, int32_t v0, int32_t v1) {
        seen.push_back(v1);
        snap_ids.insert(snap_ids.end(), so.ids.begin() + (size_t) v0 * k, so.ids.begin() + (size_t) v1 * k);
        snap_sc.insert(snap_sc.end(), so.scores.begin() + (size_t) v0 * k, so.scores.begin() + (size_t) v1 * k);
        snap_lg.insert(snap_lg.end(), so.topk_logits.begin() + (size_t) v0 * k, so.topk_logits.begin() + (size_t) v1 * k);
    };
    for (int32_t i = n_prefill; i < n_prefill + n_dec; ++i) {
        seen.clear(); snap_ids.clear(); snap_sc.clear(); snap_lg.clear();
        CHECK(a->eval(&toks[i], &pos[i], 1, oa));
        CHECK(b->eval(&toks[i], &pos[i], 1, ob, cb));
        CHECK(same(oa, ob));
        CHECK(seen == ends);
        CHECK(snap_ids == oa.ids);
        CHECK(std::memcmp(snap_sc.data(), oa.scores.data(), snap_sc.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(snap_lg.data(), oa.topk_logits.data(), snap_lg.size() * sizeof(float)) == 0);
    }
    // a multi-token eval on a chunked shadow ignores the callback and still matches
    seen.clear();
    a->clear_kv(); b->clear_kv();
    CHECK(a->eval(toks.data(), pos.data(), n_prefill + n_dec, oa));
    CHECK(b->eval(toks.data(), pos.data(), n_prefill + n_dec, ob, cb));
    CHECK(seen.empty() && same(oa, ob));
    std::printf("  chunked release (%s, %s, spec '%s', %zu chunks): %d decodes bit-identical to unchunked, chunks released in order\n",
            model_path.c_str(), use_gpu ? "CUDA" : "CPU", spec.c_str(), ends.size(), n_dec);
    return true;
}

// Prelude token table (LLAMA_SHADOW_TABLE)
bool test_table_union_rule() {
    std::vector<int32_t> ids;
    std::vector<float>   sc;
    const int32_t a_ids[] = { 5, 9, 2 };
    const float   a_sc[]  = { 0.9f, 0.6f, 0.4f };
    const int32_t b_ids[] = { 9, 7, 2, 11 };
    const float   b_sc[]  = { 0.8f, 0.6f, 0.3f, 0.1f };
    llama_shadow_table::merge_union(a_ids, a_sc, 3, b_ids, b_sc, 4, 8, ids, sc);
    // larger score per expert, descending, ties to the lower ID
    CHECK(ids == (std::vector<int32_t>{ 5, 9, 7, 2, 11 }));
    CHECK(sc  == (std::vector<float>{ 0.9f, 0.8f, 0.6f, 0.4f, 0.1f }));
    llama_shadow_table::merge_union(a_ids, a_sc, 3, b_ids, b_sc, 4, 3, ids, sc);
    CHECK(ids == (std::vector<int32_t>{ 5, 9, 7 }));
    llama_shadow_table::merge_union(nullptr, nullptr, 0, b_ids, b_sc, 4, 8, ids, sc);
    CHECK(ids == (std::vector<int32_t>{ 9, 7, 2, 11 }));
    const int32_t c_ids[] = { 3, 1 };
    const float   c_sc[]  = { 0.5f, 0.5f };
    llama_shadow_table::merge_union(c_ids, c_sc, 2, nullptr, nullptr, 0, 8, ids, sc);
    CHECK(ids == (std::vector<int32_t>{ 1, 3 }));
    return true;
}

// A sidecar written by llamacpp/convert_table.py: loading re-checks its probes; rows are descending and in range.
bool test_table_sidecar(const std::string & path) {
    std::unique_ptr<llama_shadow_table> t;
    try {
        t = llama_shadow_table::load(path);
    } catch (const std::exception & err) {
        std::fprintf(stderr, "  table load failed: %s\n", err.what());
        CHECK(false);
    }
    CHECK(t->n_passes > 0 && t->k > 0 && !t->token_ids.empty());
    const uint8_t * ri = nullptr;
    const float   * rs = nullptr;
    CHECK(t->lookup(t->token_ids[0], 0, &ri, &rs));
    CHECK(!t->lookup(-1, 0, &ri, &rs));                      // unseen -> global fallback
    CHECK(ri == t->global_ids.data() && rs == t->global_scores.data());
    for (int32_t p = 0; p < t->n_passes; ++p) {
        t->lookup(t->token_ids.back(), p, &ri, &rs);
        for (int32_t j = 0; j < t->k; ++j) {
            CHECK(ri[j] < 128 && rs[j] >= 0.0f && rs[j] <= 1.0f && (j == 0 || rs[j] <= rs[j - 1]));
        }
    }
    std::printf("  table %s: %zu token ids x %d passes x top-%d, %s scores, probes ok\n", path.c_str(),
            t->token_ids.size(), t->n_passes, t->k, t->calibrated ? "calibrated" : "raw");
    return true;
}

// LLAMA_MOE_CACHE_CLOCK bookkeeping (llama-moe-clock.h) on a fake timer: each stream has a time the test sets, a mark
// takes its stream's time, and a mark has completed once the "GPU now" has reached it
struct fake_clock_timer : llama_moe_clock_timer {
    std::map<ggml_backend_t, double> t;
    std::vector<double> marks;
    double gpu_now = 0.0;
    size_t cap;
    explicit fake_clock_timer(size_t cap) : cap(cap) {}
    int32_t mark(ggml_backend_t s) override {
        if (marks.size() >= cap) {
            return -1;
        }
        marks.push_back(t[s]);
        return (int32_t) marks.size() - 1;
    }
    int query(int32_t m) override { return m >= 0 && (size_t) m < marks.size() ? (marks[m] <= gpu_now ? 1 : 0) : -1; }
    bool elapsed_ms(int32_t a, int32_t b, double & ms) override {
        if (a < 0 || b < 0 || (size_t) a >= marks.size() || (size_t) b >= marks.size()) {
            return false;
        }
        ms = marks[b] - marks[a];
        return true;
    }
    size_t capacity() const override { return cap; }
};

static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

bool test_clock_timeline() {
    // two tokens of two visits: a prefetch for visit 1 that lands late, a pumped prefetch for the next token's visit 0
    // that lands in time, one that is never used, and CPU work in copy() that delays the expert kernels
    ggml_backend_t C = (ggml_backend_t) (uintptr_t) 1; // compute stream
    ggml_backend_t P = (ggml_backend_t) (uintptr_t) 2; // copy stream
    auto owned = std::make_unique<fake_clock_timer>(1024);
    fake_clock_timer * ft = owned.get();
    FILE * dump = std::tmpfile();
    CHECK(dump != nullptr);
    llama_moe_clock clk(std::move(owned), 2, dump);
    auto cpu = [](double gpu_ms) { return (int64_t) std::llround(1000 + 1000 * gpu_ms); }; // CPU us = GPU ms + 1 ms
    llama_moe_clock_cpu c0;
    c0.plan = 5; c0.slot_map = 2; c0.issue = 30; c0.issue_upload = 20; c0.after_sync = 80; c0.issued_batches = 2;

    // token 10, visit 0: router done at -0.01, synced at 0, deps at 0.05, copy() returns at 0.08 (CPU)
    ft->t[C] = -0.01; const int32_t l0 = clk.lookup_begin(C, 10, 0, 0, 1);
    ft->t[C] = 0.0;   clk.lookup_synced(l0, C, cpu(0.0));
    ft->t[C] = 0.05;  clk.lookup_end(l0, C, 4, 0, 0);
    ft->t[P] = 0.10;  const int32_t b0 = clk.batch_begin(P, cpu(0.06), 10, 1, 1, 1, 10, 0, false);
    ft->t[P] = 0.90;  clk.batch_end(b0, P, 3, 3 << 20);
    ft->t[P] = 0.90;  const int32_t b2 = clk.batch_begin(P, cpu(0.07), 10, 1, 1, 1, 10, 0, false); // never joined
    ft->t[P] = 1.00;  clk.batch_end(b2, P, 1, 1 << 20);
    clk.lookup_exit(l0, c0, cpu(0.08));

    // visit 1: joins b0 before it lands
    ft->t[C] = 0.49;  const int32_t l1 = clk.lookup_begin(C, 10, 1, 1, 1);
    ft->t[C] = 0.5;   ft->gpu_now = 0.5; clk.lookup_synced(l1, C, cpu(0.5));
    clk.lookup_join(l1, b0, 0);
    ft->t[C] = 0.95;  clk.lookup_end(l1, C, 3, 1, 1 << 20);
    clk.lookup_exit(l1, llama_moe_clock_cpu(), cpu(0.51));
    // the pump at the sampling hook
    ft->t[P] = 1.00;  const int32_t b1 = clk.batch_begin(P, cpu(0.6), 11, 0, 0, 1, 10, 1, true);
    ft->t[P] = 1.20;  clk.batch_end(b1, P, 2, 2 << 20);
    clk.add_pump(40);

    // token 11, visit 0: b1 has landed; copy() returns after its deps (CPU-bound launch gap 0.01)
    ft->t[C] = 1.99;  const int32_t l2 = clk.lookup_begin(C, 11, 0, 0, 1);
    ft->t[C] = 2.0;   ft->gpu_now = 2.0; clk.lookup_synced(l2, C, cpu(2.0));
    clk.lookup_join(l2, b1, 0);
    clk.lookup_join(l2, b1, 0);                     // a second hit on the same batch is not a second join
    ft->t[C] = 2.01;  clk.lookup_end(l2, C, 2, 0, 0);
    clk.lookup_exit(l2, llama_moe_clock_cpu(), cpu(2.02));

    // a prefill lookup is not a decode lookup
    ft->t[C] = 2.99;  const int32_t l3 = clk.lookup_begin(C, -1, -1, 0, 7);
    ft->t[C] = 3.0;   clk.lookup_synced(l3, C, cpu(3.0));
    ft->t[C] = 3.5;   clk.lookup_end(l3, C, 0, 8, 8 << 20);

    clk.finish();
    const auto & T = clk.totals();
    const auto & V = clk.by_visit();
    CHECK(T.decode_tokens == 2 && T.decode_lookups == 3);
    CHECK(T.batches == 3 && T.batches_joined == 2 && T.hit_joins == 2 && T.reuse_syncs == 0);
    CHECK(T.joined_not_ready == 1 && T.joined_late == 1);
    CHECK(V.lookups.size() == 2 && V.lookups[0] == 2 && V.lookups[1] == 1);
    CHECK(near(V.stall_ms[0], 0.05 + 0.01) && near(V.stall_ms[1], 0.45));
    CHECK(near(V.wait_stall_ms[0], 0.0) && near(V.wait_stall_ms[1], 0.4));
    CHECK(near(V.late_ms[1], 0.4) && V.late[1] == 1 && V.not_ready[1] == 1 && V.not_ready[0] == 0);
    // the expert kernels start at max(go, L + CPU time to copy()'s return): 0.08, 0.95, 2.02
    CHECK(near(V.launch_gap_ms[0], 0.03 + 0.01) && near(V.launch_gap_ms[1], 0.0));
    CHECK(near(V.router_to_moe_ms[0], 0.09 + 0.03) && near(V.router_to_moe_ms[1], 0.46));
    CHECK(near(T.readback_gpu_ms, 0.03));
    CHECK(V.compute_n[0] == 1 && near(V.compute_ms[0], 0.49 - 0.08) && V.compute_n[1] == 0);
    CHECK(T.token_gap_n == 1 && near(T.token_gap_ms, 1.99 - 0.95));
    // issue times on the GPU clock: b0 from l0 (0.06 ms), b1 from l1 (0.6 ms)
    CHECK(near(V.issue_to_need_ms[1], 0.5 - 0.06) && near(V.issue_to_need_ms[0], 2.0 - 0.6));
    CHECK(T.copy_n == 3 && near(T.copy_ms, 0.8 + 0.1 + 0.2));
    CHECK(near(T.stall_ms, 0.06 + 0.45) && near(T.wait_stall_ms, 0.4));
    // CPU sections: readback, plan, reuse_sync, demand_upload, slot_map, issue, issue_event, issue_upload, issue_record, after_sync
    CHECK(near(T.cpu_us[1], 5) && near(T.cpu_us[4], 2) && near(T.cpu_us[5], 30) && near(T.cpu_us[7], 20) && near(T.cpu_us[9], 80));
    CHECK(near(V.cpu_us[9][0], 80) && near(V.cpu_us[9][1], 0) && T.pump_n == 1 && near(T.pump_us, 40));

    std::rewind(dump);
    char line[1024];
    int n_l = 0, n_b = 0, n_hdr = 0;
    bool pumped_ok = false, late_ok = false, l0_ok = false;
    while (std::fgets(line, sizeof(line), dump)) {
        if (line[0] == '#') { n_hdr++; }
        if (line[0] == 'L') {
            n_l++;
            int id, pos, visit, layer, ntok, nhit, nmiss, njoin, nnr, nbat;
            long long mbytes, s[10], self_us;
            double cpu_ms, R, L, go, moe, wd;
            const int n = std::sscanf(line, "L,%d,%d,%d,%d,%d,%lf,%lf,%lf,%lf,%lf,%d,%d,%lld,%d,%d,%lf,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld",
                    &id, &pos, &visit, &layer, &ntok, &cpu_ms, &R, &L, &go, &moe, &nhit, &nmiss, &mbytes, &njoin, &nnr, &wd, &nbat, &self_us,
                    &s[0], &s[1], &s[2], &s[3], &s[4], &s[5], &s[6], &s[7], &s[8], &s[9]);
            CHECK(n == 28);
            if (id == l0) {
                l0_ok = near(R, -0.01) && near(L, 0.0) && near(go, 0.05) && near(moe, 0.08) && nbat == 2 && s[1] == 5 && s[9] == 80;
            }
        }
        if (line[0] == 'B') {
            n_b++;
            int id, anchor, ipos, ivis, pumped, tpos, tvis, tl, lead, ne, join, kind, ready;
            long long bytes;
            double cpu_ms, issue, start, done, need;
            const int n = std::sscanf(line, "B,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lf,%lf,%lf,%lf,%d,%d,%d,%lf", &id, &anchor,
                    &ipos, &ivis, &pumped, &tpos, &tvis, &tl, &lead, &ne, &bytes, &cpu_ms, &issue, &start, &done, &join, &kind,
                    &ready, &need);
            CHECK(n == 19);
            if (id == b1) {
                pumped_ok = pumped == 1 && tpos == 11 && tvis == 0 && join == l2 && ready == 1 && near(need, 2.0) && anchor == l1;
            }
            if (id == b0) {
                late_ok = ready == 0 && near(done, 0.9) && near(start, 0.1) && near(issue, 0.06) && ne == 3;
            }
        }
    }
    // the clock closes the dump (a tmpfile) when it goes out of scope
    CHECK(n_hdr == 3 && n_l == 4 && n_b == 3 && pumped_ok && late_ok && l0_ok);
    return true;
}

bool test_clock_full() {
    // out of marks: later records are dropped and counted, the earlier ones still resolve
    auto owned = std::make_unique<fake_clock_timer>(7);
    fake_clock_timer * ft = owned.get();
    llama_moe_clock clk(std::move(owned), 1, nullptr);
    ggml_backend_t C = (ggml_backend_t) (uintptr_t) 1;
    for (int v = 0; v < 4; ++v) {
        ft->t[C] = v;
        const int32_t l = clk.lookup_begin(C, 5, v, v, 1);
        clk.lookup_synced(l, C, 1000 + 1000 * v);
        ft->t[C] = v + 0.25;
        clk.lookup_end(l, C, 1, 0, 0);
    }
    clk.finish();
    CHECK(clk.totals().full && clk.totals().dropped == 2 && clk.totals().decode_lookups == 2);
    CHECK(near(clk.totals().stall_ms, 0.5) && clk.totals().compute_n == 1 && near(clk.totals().compute_ms, 0.75));
    return true;
}

} // namespace

#include "pump-test.h"

namespace {

void run_test(const char * name, bool ok) {
    if (ok) {
        std::printf("[PASS] %s\n", name);
        ++g_pass;
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::vector<std::string> calib_paths;
    std::vector<std::string> mct_paths;
    std::vector<std::string> chunk_specs;
    std::vector<std::string> table_paths;
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--calib") == 0 && i + 1 < argc) {
            calib_paths.push_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--mct") == 0 && i + 1 < argc) {
            mct_paths.push_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) {
            chunk_specs.push_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--table") == 0 && i + 1 < argc) {
            table_paths.push_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            cpu_only = true;
        }
    }

    llama_backend_init();
    llama_fakegpu_register();   // LLAMA_FAKEGPU=1: a stand-in GPU for tests (tools/shadow-fakegpu)

    run_test("lead_window_and_retirement",     test_lead_window_and_retirement());
    run_test("pump_ingest_from_prev_token",    test_pump_ingest_from_previous_token());
    run_test("budget_carry",                   test_budget_carry());
    run_test("clock_timeline",                 test_clock_timeline());
    run_test("clock_full",                     test_clock_full());
    run_test("inflight_fifo",                  test_inflight_fifo());
    run_test("inflight_cap",                   test_inflight_cap());
    run_test("inflight_carry",                 test_inflight_carry());
    run_test("pump_order_and_chunks",          pump_test::test_order_and_chunks());
    run_test("pump_depth_pacing",              pump_test::test_depth_pacing());
    run_test("pump_hold",                      pump_test::test_hold());
    run_test("pump_hold_defers_choice",        pump_test::test_hold_defers_choice());
    run_test("pump_hit_takes_queued",          pump_test::test_hit_takes_queued());
    run_test("pump_hit_hurries_active",        pump_test::test_hit_hurries_active());
    run_test("pump_retire",                    pump_test::test_retire());
    run_test("pump_drop_passed",               pump_test::test_drop_passed());
    run_test("pump_stress",                    pump_test::test_stress());
    run_test("sparse_gaps_no_compression",     test_sparse_gaps_no_compression());
    run_test("validation_alias_and_empty",     test_validation_alias_and_empty_hints());
    run_test("supersede_and_passed_retire",    test_supersede_and_passed_retirement());
    run_test("gate_and_discard_mode",          test_gate_and_discard_mode());
    run_test("epoch_reset_and_overflow",       test_epoch_reset_and_overflow());
    run_test("replay_parity_matched_avail",    test_replay_parity_matched_availability());
    run_test("concurrent_producer_consumer",   test_concurrent_producer_consumer());
    run_test("calib_synthetic_map",            test_calib_synthetic());
    run_test("mct1_gated_record_sizes",        test_mct1_gated_record_sizes());
    run_test("table_union_rule",               test_table_union_rule());
    for (const auto & tp : table_paths) {
        run_test("table_sidecar_probes",       test_table_sidecar(tp));
    }
    for (const auto & mp : mct_paths) {
        run_test("mct1_file_records",          test_mct1_file(mp));
    }
    for (const auto & cp : calib_paths) {
        run_test("calib_sidecar_probes",       test_calib_sidecar(cp));
    }

    if (!model_path.empty()) {
        run_test("shadow_e2e_live_pipeline", test_shadow_end_to_end_live_pipeline(model_path, !cpu_only));
        for (const auto & cp : calib_paths) {
            run_test("calib_shadow_topk_logits", test_calib_shadow(model_path, cp, !cpu_only));
        }
        for (const auto & cs : chunk_specs) {
            run_test("chunked_release_parity",   test_chunked_release(model_path, cs, !cpu_only));
        }
    }

    llama_backend_free();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
