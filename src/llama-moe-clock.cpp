#include "llama-moe-clock.h"

#include "llama-impl.h"

#include "ggml-cuda-clock.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace {

struct cuda_timer : llama_moe_clock_timer {
    ggml_backend_cuda_event_query_t      fn_query   = nullptr;
    ggml_backend_cuda_event_elapsed_ms_t fn_elapsed = nullptr;
    std::vector<ggml_backend_event_t>    events;
    size_t next = 0;

    ~cuda_timer() override {
        for (ggml_backend_event_t ev : events) {
            ggml_backend_event_free(ev);
        }
    }
    int32_t mark(ggml_backend_t stream) override {
        if (next >= events.size()) {
            return -1;
        }
        ggml_backend_event_record(events[next], stream);
        return (int32_t) next++;
    }
    int query(int32_t m) override {
        return m >= 0 && (size_t) m < next ? fn_query(events[m]) : -1;
    }
    bool elapsed_ms(int32_t from, int32_t to, double & ms) override {
        if (from < 0 || to < 0 || (size_t) from >= next || (size_t) to >= next) {
            return false;
        }
        float f = 0.0f;
        if (!fn_elapsed(events[from], events[to], &f)) {
            return false;
        }
        ms = f;
        return true;
    }
    size_t capacity() const override { return events.size(); }
};

std::string join_vec(const std::vector<double> & v, const std::vector<int64_t> * n, int prec) {
    std::string s;
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            s += ',';
        }
        if (n && (*n)[i] == 0) {
            s += '-';
            continue;
        }
        std::snprintf(buf, sizeof(buf), "%.*f", prec, n ? v[i] / (double) (*n)[i] : v[i]);
        s += buf;
    }
    return s;
}

std::string join_int(const std::vector<int64_t> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            s += ',';
        }
        s += std::to_string(v[i]);
    }
    return s;
}

} // namespace

std::unique_ptr<llama_moe_clock_timer> llama_moe_clock_cuda_timer(ggml_backend_dev_t dev, size_t capacity) {
    if (dev == nullptr) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr || std::strcmp(ggml_backend_reg_name(reg), "CUDA") != 0) {
        return nullptr;
    }
    auto fn_new = (ggml_backend_cuda_event_new_timing_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_new_timing");
    auto fn_q   = (ggml_backend_cuda_event_query_t)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_query");
    auto fn_el  = (ggml_backend_cuda_event_elapsed_ms_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_elapsed_ms");
    if (!fn_new || !fn_q || !fn_el) {
        return nullptr;
    }
    auto t = std::make_unique<cuda_timer>();
    t->fn_query   = fn_q;
    t->fn_elapsed = fn_el;
    t->events.reserve(capacity);
    for (size_t i = 0; i < capacity; ++i) {
        ggml_backend_event_t ev = fn_new(dev);
        if (!ev) {
            break;
        }
        t->events.push_back(ev);
    }
    if (t->events.empty()) {
        return nullptr;
    }
    return t;
}


static const char * const k_cpu_names[LLAMA_MOE_CLOCK_N_CPU] = {
    "readback", "plan", "reuse_sync", "demand_upload", "slot_map", "issue", "issue_event", "issue_upload", "issue_record",
    "after_sync",
};

static void cpu_array(const llama_moe_clock_cpu & c, int64_t out[LLAMA_MOE_CLOCK_N_CPU]) {
    out[0] = c.readback;      out[1] = c.plan;         out[2] = c.reuse_sync;   out[3] = c.demand_upload;
    out[4] = c.slot_map;      out[5] = c.issue;        out[6] = c.issue_event;  out[7] = c.issue_upload;
    out[8] = c.issue_record;  out[9] = c.after_sync;
}

llama_moe_clock::llama_moe_clock(std::unique_ptr<llama_moe_clock_timer> timer, int level, FILE * dump) :
        timer(std::move(timer)), level(level), dump(dump) {
    lookups.reserve(1 << 14);
    batches.reserve(1 << 14);
}

llama_moe_clock::~llama_moe_clock() {
    if (dump) {
        fclose(dump);
    }
}

int32_t llama_moe_clock::mark(ggml_backend_t stream) {
    const int64_t t0 = ggml_time_us();
    const int32_t m = timer->mark(stream);
    self_acc += ggml_time_us() - t0;
    return m;
}

bool llama_moe_clock::take(int n) {
    if (done_ || tot.full) {
        tot.dropped++;
        return false;
    }
    if (used + (size_t) n > timer->capacity()) {
        tot.full = true;
        tot.dropped++;
        return false;
    }
    used += (size_t) n;
    return true;
}

int32_t llama_moe_clock::lookup_begin(ggml_backend_t compute, int32_t pos, int32_t visit, int32_t layer, int32_t n_tokens) {
    // R now, L at lookup_synced, go at lookup_end
    if (!take(3)) {
        return -1;
    }
    lookup_rec r;
    r.pos = pos; r.visit = visit; r.layer = layer; r.n_tokens = n_tokens;
    r.m_R = mark(compute);
    lookups.push_back(r);
    return (int32_t) lookups.size() - 1;
}

void llama_moe_clock::lookup_synced(int32_t lookup, ggml_backend_t compute, int64_t cpu_us) {
    if (lookup < 0 || (size_t) lookup >= lookups.size()) {
        return;
    }
    lookup_rec & r = lookups[lookup];
    self_acc = 0;
    r.m_L    = mark(compute);
    r.cpu_us = cpu_us;
    if (m_origin < 0) {
        m_origin      = r.m_L;
        cpu_origin_us = cpu_us;
        have_cpu_origin = true;
    }
    last_synced = lookup;
}

void llama_moe_clock::lookup_join(int32_t lookup, int32_t batch, int kind) {
    if (lookup < 0 || batch < 0 || (size_t) lookup >= lookups.size() || (size_t) batch >= batches.size()) {
        return;
    }
    batch_rec & b = batches[batch];
    if (b.join >= 0) {
        return;
    }
    b.join      = lookup;
    b.join_kind = (int8_t) kind;
    const int64_t t0 = ggml_time_us();
    b.ready     = (int8_t) (b.m_done >= 0 ? timer->query(b.m_done) : -1);
    self_acc += ggml_time_us() - t0;
    lookups[lookup].n_join++;
    if (b.ready == 0) {
        lookups[lookup].n_join_not_ready++;
    }
}

void llama_moe_clock::lookup_end(int32_t lookup, ggml_backend_t compute, int32_t n_hit, int32_t n_miss, size_t miss_bytes) {
    if (lookup < 0 || (size_t) lookup >= lookups.size()) {
        return;
    }
    lookup_rec & r = lookups[lookup];
    r.m_go       = mark(compute);
    r.n_hit      = n_hit;
    r.n_miss     = n_miss;
    r.miss_bytes = miss_bytes;
}

void llama_moe_clock::lookup_exit(int32_t lookup, const llama_moe_clock_cpu & cpu, int64_t cpu_exit_us) {
    if (lookup < 0 || (size_t) lookup >= lookups.size()) {
        return;
    }
    lookups[lookup].cpu         = cpu;
    lookups[lookup].cpu_exit_us = cpu_exit_us;
    lookups[lookup].self_us     = self_acc;
}

int32_t llama_moe_clock::batch_begin(ggml_backend_t copy, int64_t cpu_us, int32_t target_pos, int32_t target_visit, int32_t target_layer,
        int32_t lead, int32_t issue_pos, int32_t issue_visit, bool pumped) {
    if (!take(level >= 2 ? 2 : 1)) {
        return -1;
    }
    batch_rec b;
    b.cpu_us = cpu_us;
    b.target_pos = target_pos; b.target_visit = target_visit; b.target_layer = target_layer; b.lead = lead;
    b.issue_pos = issue_pos; b.issue_visit = issue_visit; b.pumped = pumped;
    b.anchor = last_synced;
    if (level >= 2) {
        b.m_start = mark(copy);
    }
    batches.push_back(b);
    return (int32_t) batches.size() - 1;
}

void llama_moe_clock::batch_end(int32_t batch, ggml_backend_t copy, int32_t n_experts, size_t bytes) {
    if (batch < 0 || (size_t) batch >= batches.size()) {
        return;
    }
    batch_rec & b = batches[batch];
    b.m_done    = mark(copy);
    b.n_experts = n_experts;
    b.bytes     = bytes;
}

double llama_moe_clock::at(int32_t m, bool & ok) {
    double ms = 0.0;
    if (m < 0 || m_origin < 0 || !timer->elapsed_ms(m_origin, m, ms)) {
        ok = false;
        return -1.0;
    }
    return ms;
}

void llama_moe_clock::finish() {
    if (done_) {
        return;
    }
    done_ = true;
    int64_t unresolved = 0;
    for (lookup_rec & r : lookups) {
        bool ok = true;
        r.R  = at(r.m_R, ok);
        r.L  = at(r.m_L, ok);
        r.go = at(r.m_go, ok);
        // the expert kernels are queued after copy() returns
        r.moe     = r.cpu_exit_us > 0 ? std::max(r.go, r.L + (r.cpu_exit_us - r.cpu_us) / 1000.0) : r.go;
        r.moe_adj = r.cpu_exit_us > 0 ? std::max(r.go, r.L + (r.cpu_exit_us - r.cpu_us - r.self_us) / 1000.0) : r.go;
        unresolved += ok ? 0 : 1;
    }
    for (batch_rec & b : batches) {
        bool ok = true;
        b.done = at(b.m_done, ok);
        if (b.m_start >= 0) {
            b.start = at(b.m_start, ok);
        }
        unresolved += ok ? 0 : 1;
        // CPU issue time on the GPU clock: the anchor lookup's L is both (the compute stream was idle there)
        b.issue = b.anchor >= 0 ? lookups[b.anchor].L + (b.cpu_us - lookups[b.anchor].cpu_us) / 1000.0
                                : (b.cpu_us - cpu_origin_us) / 1000.0;
        if (b.join >= 0 && b.done >= 0) {
            lookup_rec & r = lookups[b.join];
            r.wait_done = std::max(r.wait_done, b.done);
        }
    }
    if (unresolved > 0) {
        LLAMA_LOG_WARN("llama_moe_cache: clock: %lld records with unresolved marks\n", (long long) unresolved);
    }

    // per visit
    int32_t n_vis = 0;
    for (const lookup_rec & r : lookups) {
        n_vis = std::max(n_vis, r.visit + 1);
    }
    vis.lookups.assign(n_vis, 0);          vis.stall_ms.assign(n_vis, 0.0);      vis.wait_stall_ms.assign(n_vis, 0.0);
    vis.launch_gap_ms.assign(n_vis, 0.0);  vis.router_to_moe_ms.assign(n_vis, 0.0);
    vis.compute_ms.assign(n_vis, 0.0);     vis.compute_n.assign(n_vis, 0);       vis.joined.assign(n_vis, 0);
    vis.reuse.assign(n_vis, 0);            vis.not_ready.assign(n_vis, 0);       vis.late.assign(n_vis, 0);
    vis.late_ms.assign(n_vis, 0.0);        vis.issue_to_need_ms.assign(n_vis, 0.0); vis.hit_joins.assign(n_vis, 0);
    vis.cpu_us.assign(LLAMA_MOE_CLOCK_N_CPU, std::vector<double>(n_vis, 0.0));

    int32_t prev = -1; // previous decode lookup
    int32_t last_pos = INT32_MIN;
    for (size_t i = 0; i < lookups.size(); ++i) {
        const lookup_rec & r = lookups[i];
        if (r.n_tokens != 1 || r.visit < 0) {
            prev = -1;
            continue;
        }
        tot.decode_lookups++;
        if (r.pos != last_pos) {
            tot.decode_tokens++;
            last_pos = r.pos;
        }
        const double stall  = std::max(0.0, r.go - r.L);
        const double wstall = r.wait_done >= 0 ? std::max(0.0, r.wait_done - r.L) : 0.0;
        const double lgap   = std::max(0.0, r.moe - r.go);
        tot.stall_ms         += stall;
        tot.wait_stall_ms    += wstall;
        tot.readback_gpu_ms  += r.L - r.R;
        tot.launch_gap_ms    += lgap;
        tot.launch_gap_adj_ms += std::max(0.0, r.moe_adj - r.go);
        tot.self_us          += (double) r.self_us;
        tot.router_to_moe_ms += r.moe - r.R;
        vis.lookups[r.visit]++;
        vis.stall_ms[r.visit]         += stall;
        vis.wait_stall_ms[r.visit]    += wstall;
        vis.launch_gap_ms[r.visit]    += lgap;
        vis.router_to_moe_ms[r.visit] += r.moe - r.R;
        int64_t c[LLAMA_MOE_CLOCK_N_CPU];
        cpu_array(r.cpu, c);
        for (int k = 0; k < LLAMA_MOE_CLOCK_N_CPU; ++k) {
            tot.cpu_us[k] += (double) c[k];
            vis.cpu_us[k][r.visit] += (double) c[k];
        }
        if (prev >= 0) {
            const lookup_rec & p = lookups[prev];
            if (p.pos == r.pos && r.visit == p.visit + 1) {
                tot.compute_ms += r.R - p.moe;
                tot.compute_n++;
                vis.compute_ms[p.visit] += r.R - p.moe;
                vis.compute_n[p.visit]++;
            } else if (r.pos == p.pos + 1 && r.visit == 0) {
                tot.token_gap_ms += r.R - p.moe;
                tot.token_gap_n++;
            }
        }
        prev = (int32_t) i;
    }
    for (const batch_rec & b : batches) {
        tot.batches++;
        if (b.m_start >= 0 && b.start >= 0 && b.done >= 0) {
            tot.copy_ms += b.done - b.start;
            tot.copy_n++;
            tot.copy_bytes += (double) b.bytes;
        }
        if (b.join < 0) {
            continue;
        }
        tot.batches_joined++;
        if (b.join_kind != 0) {
            // a demand miss waited for the upload into a slot it takes over: a stall, not a hit
            tot.reuse_syncs++;
        }
        const lookup_rec & r = lookups[b.join];
        const bool not_ready = b.ready == 0;
        const bool late      = b.done > r.L;
        const double late_ms = std::max(0.0, b.done - r.L);
        tot.joined_not_ready += not_ready ? 1 : 0;
        tot.joined_late      += late ? 1 : 0;
        tot.late_ms          += late_ms;
        if (b.join_kind == 0) {
            tot.issue_to_need_ms += r.L - b.issue;
            tot.hit_joins++;
        }
        if (r.n_tokens == 1 && r.visit >= 0) {
            vis.joined[r.visit]++;
            vis.reuse[r.visit]     += b.join_kind != 0 ? 1 : 0;
            vis.not_ready[r.visit] += not_ready ? 1 : 0;
            vis.late[r.visit]      += late ? 1 : 0;
            vis.late_ms[r.visit]   += late_ms;
            if (b.join_kind == 0) {
                vis.issue_to_need_ms[r.visit] += r.L - b.issue;
                vis.hit_joins[r.visit]++;
            }
        }
    }

    if (dump) {
        std::fprintf(dump, "# llama_moe_cache clock v2: GPU ms from the first lookup's L; CPU ms from the same lookup's CPU time; CPU sections in us\n");
        std::fprintf(dump, "# L,id,pos,visit,layer,n_tokens,cpu_ms,R_ms,L_ms,go_ms,moe_ms,n_hit,n_miss,miss_bytes,n_join,n_join_not_ready,wait_done_ms,"
                           "issued_batches,self_us");
        for (int k = 0; k < LLAMA_MOE_CLOCK_N_CPU; ++k) {
            std::fprintf(dump, ",%s_us", k_cpu_names[k]);
        }
        std::fprintf(dump, "\n");
        std::fprintf(dump, "# B,id,issue_lookup,issue_pos,issue_visit,pumped,target_pos,target_visit,target_layer,lead,n_experts,bytes,"
                           "cpu_issue_ms,issue_ms,start_ms,done_ms,join_lookup,join_kind,ready_at_join,need_ms\n");
        for (size_t i = 0; i < lookups.size(); ++i) {
            const lookup_rec & r = lookups[i];
            std::fprintf(dump, "L,%zu,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%zu,%d,%d,%.4f,%d,%lld", i, r.pos, r.visit, r.layer,
                    r.n_tokens, (r.cpu_us - cpu_origin_us) / 1000.0, r.R, r.L, r.go, r.moe, r.n_hit, r.n_miss, r.miss_bytes,
                    r.n_join, r.n_join_not_ready, r.wait_done, r.cpu.issued_batches, (long long) r.self_us);
            int64_t c[LLAMA_MOE_CLOCK_N_CPU];
            cpu_array(r.cpu, c);
            for (int k = 0; k < LLAMA_MOE_CLOCK_N_CPU; ++k) {
                std::fprintf(dump, ",%lld", (long long) c[k]);
            }
            std::fprintf(dump, "\n");
        }
        for (size_t i = 0; i < batches.size(); ++i) {
            const batch_rec & b = batches[i];
            std::fprintf(dump, "B,%zu,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%.4f\n", i, b.anchor, b.issue_pos,
                    b.issue_visit, b.pumped ? 1 : 0, b.target_pos, b.target_visit, b.target_layer, b.lead, b.n_experts, b.bytes,
                    (b.cpu_us - cpu_origin_us) / 1000.0, b.issue, b.start, b.done, b.join, (int) b.join_kind, (int) b.ready,
                    b.join >= 0 ? lookups[b.join].L : -1.0);
        }
        std::fflush(dump);
    }
}

void llama_moe_clock::log() const {
    if (!done_) {
        return;
    }
    const double ntok = (double) std::max<int64_t>(1, tot.decode_tokens);
    LLAMA_LOG_INFO("llama_moe_cache: clock: level = %d, marks = %zu of %zu%s, decode tokens = %lld, decode lookups = %lld, "
                   "batches = %lld (joined %lld: hits %lld, reuse %lld), joined_not_ready = %lld, joined_late = %lld\n",
            level, used, timer->capacity(), tot.full ? " (FULL: later records dropped)" : "", (long long) tot.decode_tokens,
            (long long) tot.decode_lookups, (long long) tot.batches, (long long) tot.batches_joined, (long long) tot.hit_joins,
            (long long) tot.reuse_syncs, (long long) tot.joined_not_ready, (long long) tot.joined_late);
    LLAMA_LOG_INFO("llama_moe_cache: clock: stall = %.3f ms/token (wait_stall %.3f, rest %.3f), late = %.3f ms/token, "
                   "readback = %.3f ms/token, launch_gap = %.3f ms/token, router_to_moe = %.3f ms/token, "
                   "launch_gap_without_clock = %.3f ms/token, clock_self = %.3f ms/token, "
                   "compute between lookups = %.4f ms, token gap = %.3f ms, issue_to_need (hits) = %.3f ms, copy = %.4f ms/batch (%.2f GB/s)\n",
            tot.stall_ms / ntok, tot.wait_stall_ms / ntok, (tot.stall_ms - tot.wait_stall_ms) / ntok, tot.late_ms / ntok,
            tot.readback_gpu_ms / ntok, tot.launch_gap_ms / ntok, tot.router_to_moe_ms / ntok,
            tot.launch_gap_adj_ms / ntok, tot.self_us / 1000.0 / ntok,
            tot.compute_n ? tot.compute_ms / tot.compute_n : 0.0, tot.token_gap_n ? tot.token_gap_ms / tot.token_gap_n : 0.0,
            tot.hit_joins ? tot.issue_to_need_ms / tot.hit_joins : 0.0,
            tot.copy_n ? tot.copy_ms / tot.copy_n : 0.0, tot.copy_ms > 0 ? tot.copy_bytes / (tot.copy_ms * 1e6) : 0.0);
    {
        std::string s;
        char buf[96];
        for (int k = 0; k < LLAMA_MOE_CLOCK_N_CPU; ++k) {
            std::snprintf(buf, sizeof(buf), "%s%s %.3f", k ? ", " : "", k_cpu_names[k], tot.cpu_us[k] / 1000.0 / ntok);
            s += buf;
        }
        std::snprintf(buf, sizeof(buf), ", pump %.3f (%lld calls)", tot.pump_us / 1000.0 / ntok, (long long) tot.pump_n);
        s += buf;
        LLAMA_LOG_INFO("llama_moe_cache: clock: cpu_ms_per_token: %s\n", s.c_str());
    }
    const size_t nv = vis.lookups.size();
    auto per_tok = [&](const std::vector<double> & v) {
        std::vector<double> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            o[i] = v[i] / ntok;
        }
        return o;
    };
    auto cpu_mean = [&](int k) {
        std::vector<double> o(nv);
        for (size_t i = 0; i < nv; ++i) {
            o[i] = vis.lookups[i] ? vis.cpu_us[k][i] / 1000.0 / (double) vis.lookups[i] : 0.0;
        }
        return o;
    };
    LLAMA_LOG_INFO("llama_moe_cache: clock: stall_ms_per_token_by_visit[%zu] = %s\n", nv, join_vec(per_tok(vis.stall_ms), nullptr, 4).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: wait_stall_ms_per_token_by_visit[%zu] = %s\n", nv, join_vec(per_tok(vis.wait_stall_ms), nullptr, 4).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: late_ms_per_token_by_visit[%zu] = %s\n", nv, join_vec(per_tok(vis.late_ms), nullptr, 4).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: launch_gap_ms_per_token_by_visit[%zu] = %s\n", nv, join_vec(per_tok(vis.launch_gap_ms), nullptr, 4).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: router_to_moe_ms_by_visit[%zu] = %s\n", nv, join_vec(vis.router_to_moe_ms, &vis.lookups, 4).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: joined_by_visit[%zu] = %s\n", nv, join_int(vis.joined).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: reuse_by_visit[%zu] = %s\n", nv, join_int(vis.reuse).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: not_ready_by_visit[%zu] = %s\n", nv, join_int(vis.not_ready).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: late_by_visit[%zu] = %s\n", nv, join_int(vis.late).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: issue_to_need_ms_by_visit[%zu] = %s\n", nv, join_vec(vis.issue_to_need_ms, &vis.hit_joins, 3).c_str());
    LLAMA_LOG_INFO("llama_moe_cache: clock: compute_ms_by_visit[%zu] = %s\n", nv, join_vec(vis.compute_ms, &vis.compute_n, 4).c_str());
    for (int k : { 1, 2, 4, 5, 9 }) { // plan, reuse_sync, slot_map, issue, after_sync
        LLAMA_LOG_INFO("llama_moe_cache: clock: cpu_%s_ms_by_visit[%zu] = %s\n", k_cpu_names[k], nv, join_vec(cpu_mean(k), nullptr, 4).c_str());
    }
}
