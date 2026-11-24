#include "llama-moe-cache.h"
#include "llama-shadow.h"
#include "ggml.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            cpu_only = true;
        }
    }

    llama_backend_init();

    run_test("lead_window_and_retirement",     test_lead_window_and_retirement());
    run_test("sparse_gaps_no_compression",     test_sparse_gaps_no_compression());
    run_test("validation_alias_and_empty",     test_validation_alias_and_empty_hints());
    run_test("supersede_and_passed_retire",    test_supersede_and_passed_retirement());
    run_test("gate_and_discard_mode",          test_gate_and_discard_mode());
    run_test("epoch_reset_and_overflow",       test_epoch_reset_and_overflow());
    run_test("replay_parity_matched_avail",    test_replay_parity_matched_availability());
    run_test("concurrent_producer_consumer",   test_concurrent_producer_consumer());

    if (!model_path.empty()) {
        run_test("shadow_e2e_live_pipeline", test_shadow_end_to_end_live_pipeline(model_path, !cpu_only));
    }

    llama_backend_free();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
