#include "llama-anchor-taps.h"

#include "llama-impl.h"
#include "llama-shadow-heads.h"

#include <chrono>

bool llama_anchor_taps::init(llama_shadow * sh, uint32_t n_target_visits) {
    shadow = sh;
    if (!shadow || !shadow->reads_anchors()) {
        LLAMA_LOG_WARN("%s: the shadow reads no anchors\n", __func__);
        return false;
    }
    if (shadow->anchor_width() <= 0) {
        LLAMA_LOG_WARN("%s: the shadow GGUF carries no anchor projection (re-export with --projection)\n", __func__);
        return false;
    }
    ggml_backend_t be = shadow->compute_backend();
    dev = be ? ggml_backend_get_device(be) : nullptr;
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        LLAMA_LOG_WARN("%s: anchor taps need the shadow on a GPU (device events)\n", __func__);
        return false;
    }
    const int32_t n = shadow->n_anchor();
    n_shadow = n;
    this->n_target_visits = n_target_visits;
    rows = shadow->anchor_rows();
    visits.resize(n);
    pub.assign(n, {});
    st.assign(n, {});
    head_st.assign(n, {});
    last_publish_us.assign(n, 0);
    last_wait_us.assign(n, 0);
    for (int32_t j = 0; j < n; ++j) {
        visits[j] = shadow->anchor_tap_visit(j);
        if (visits[j] < 0 || (uint32_t) visits[j] >= n_target_visits) {
            LLAMA_LOG_WARN("%s: anchor %d taps visit %d outside the target's %u visits\n", __func__, j, visits[j], n_target_visits);
            return false;
        }
        ggml_backend_event_t ev = ggml_backend_event_new(dev);
        if (!ev) {
            LLAMA_LOG_WARN("%s: device %s has no events\n", __func__, ggml_backend_dev_name(dev));
            return false;
        }
        events.push_back(ev);
    }
    return true;
}

bool llama_anchor_taps::init_headless(ggml_backend_dev_t device, uint32_t n_rows, uint32_t n_target_visits) {
    shadow = nullptr;
    if (!device || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU || n_rows == 0) {
        LLAMA_LOG_WARN("%s: anchor taps need a GPU device (device events) and a store of at least one row\n", __func__);
        return false;
    }
    dev      = device;
    n_shadow = 0;
    rows     = n_rows;
    this->n_target_visits = n_target_visits;
    return true;
}

llama_anchor_taps::~llama_anchor_taps() {
    for (ggml_backend_event_t ev : events) {
        ggml_backend_event_free(ev);
    }
}

bool llama_anchor_taps::add_extra(int32_t j, int32_t visit, const llama_shadow_heads * set, int32_t tap) {
    if (!set || tap < 0 || tap >= (int32_t) set->taps.size() || !set->taps_ready()) {
        LLAMA_LOG_WARN("%s: anchor %d: the sidecar's tap is not on the device\n", __func__, j);
        return false;
    }
    const auto & t = set->taps[tap];
    if (j != n_anchors() || t.anchor != j) {
        LLAMA_LOG_WARN("%s: anchor %d is not the next anchor (%d taps so far)\n", __func__, j, n_anchors());
        return false;
    }
    if (visit < 0 || (uint32_t) visit >= n_target_visits) {
        LLAMA_LOG_WARN("%s: anchor %d taps visit %d outside the target's %u visits\n", __func__, j, visit, n_target_visits);
        return false;
    }
    if (shadow && (t.width != shadow->anchor_width() || t.store->ne[0] != shadow->anchor_dim() || t.store->ne[1] < (int64_t) rows)) {
        LLAMA_LOG_WARN("%s: anchor %d: width %d / dim %lld / rows %lld do not match the shadow's %d / %d / %u\n", __func__, j,
                t.width, (long long) t.store->ne[0], (long long) t.store->ne[1], shadow->anchor_width(), shadow->anchor_dim(), rows);
        return false;
    }
    if (!shadow && t.store->ne[1] < (int64_t) rows) {
        LLAMA_LOG_WARN("%s: anchor %d: the store holds %lld rows, the taps need %u\n", __func__, j, (long long) t.store->ne[1], rows);
        return false;
    }
    ggml_backend_buffer_t sb = t.store->buffer;
    if (!sb || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(sb)) != dev) {
        LLAMA_LOG_WARN("%s: anchor %d: the store is not on the shadow's device\n", __func__, j);
        return false;
    }
    ggml_backend_event_t ev = ggml_backend_event_new(dev);
    if (!ev) {
        LLAMA_LOG_WARN("%s: device %s has no events\n", __func__, ggml_backend_dev_name(dev));
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx);
    events.push_back(ev);
    visits.push_back(visit);
    pub.push_back({});
    st.push_back({});
    head_st.push_back({});
    last_publish_us.push_back(0);
    last_wait_us.push_back(0);
    extra.push_back({ set, tap });
    return true;
}

ggml_tensor * llama_anchor_taps::store(int32_t j) const {
    if (j < 0 || j >= n_anchors()) {
        return nullptr;
    }
    if (j < n_shadow) {
        return shadow->anchor_store(j);
    }
    const auto & e = extra[j - n_shadow];
    return e.set->taps[e.tap].store;
}

ggml_tensor * llama_anchor_taps::build(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, int32_t j) const {
    ggml_tensor * z = nullptr;                                                       // [anchor_dim, n_tokens]
    if (j < n_shadow) {
        z = shadow->build_anchor_projection(ctx, cur, j);
    } else {
        const auto & e = extra[j - n_shadow];
        z = e.set->build_tap_projection(ctx, cur, e.tap);                            // the same ops, the sidecar's tensors
    }
    ggml_tensor * w = ggml_set_rows(ctx, store(j), z, pos);                          // store rows = positions
    ggml_format_name(w, "anchor_tap-%d", j);
    return w;
}

void llama_anchor_taps::begin_ubatch(uint64_t epoch, llama_pos pos_end, const std::vector<ggml_tensor *> & nodes,
                                     ggml_backend_sched_t sched, ggml_backend_sched_eval_callback user_cb, void * user_ud) {
    ub_epoch   = epoch;
    ub_pos_end = pos_end;
    ub_nodes   = nodes;
    ub_sched   = sched;
    ub_user_cb = user_cb;
    ub_user_ud = user_ud;
    ggml_backend_sched_set_eval_callback(sched, eval_cb, this);
    // without a user callback nothing reads node data on the host: queue the step without per-segment syncs
    ggml_backend_sched_set_eval_callback_nosync(sched, user_cb == nullptr);
}

bool llama_anchor_taps::eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * self = (llama_anchor_taps *) ud;
    int32_t j = -1;
    for (size_t i = 0; i < self->ub_nodes.size(); ++i) {
        if (self->ub_nodes[i] == t) {
            j = (int32_t) i;
            break;
        }
    }
    const bool user = self->ub_user_cb && self->ub_user_cb(t, true, self->ub_user_ud);
    if (ask) {
        return j >= 0 || user;
    }
    if (j >= 0) {
        self->publish(j, ggml_backend_sched_get_tensor_backend(self->ub_sched, t));
    }
    return user ? self->ub_user_cb(t, false, self->ub_user_ud) : true;
}

void llama_anchor_taps::publish(int32_t j, ggml_backend_t backend) {
    if (!backend || ggml_backend_get_device(backend) != dev) {
        std::lock_guard<std::mutex> lk(mtx);
        st[j].foreign++;
        return;   // never published: the waiter times out, the eval fails and live hints stop
    }
    // the segment ending at the write is queued (not necessarily run): the event completes when the write has run
    ggml_backend_event_record(events[j], backend);
    {
        std::lock_guard<std::mutex> lk(mtx);
        pub[j] = { ub_epoch, ub_pos_end };
        last_publish_us[j] = ggml_time_us();
        st[j].published++;
    }
    cv.notify_all();
}

bool llama_anchor_taps::wait_anchor(int32_t j, llama_pos pos_end, ggml_backend_t backend) {
    return wait_for(j, job_epoch.load(std::memory_order_acquire), pos_end, backend, false);
}

bool llama_anchor_taps::wait_head(int32_t j, uint64_t epoch, llama_pos pos_end, ggml_backend_t backend, int64_t * publish_us) {
    return wait_for(j, epoch, pos_end, backend, true, publish_us);
}

bool llama_anchor_taps::wait_for(int32_t j, uint64_t e, llama_pos pos_end, ggml_backend_t backend, bool head, int64_t * publish_us) {
    if (j < 0 || j >= (int32_t) pub.size()) {
        return false;
    }
    const int64_t  t0 = ggml_time_us();
    std::unique_lock<std::mutex> lk(mtx);
    auto ready = [&]() { return pub[j].epoch == e && pub[j].pos_end >= pos_end; };
    auto dead  = [&]() { return stopped || active_epoch.load(std::memory_order_acquire) != e; };
    const bool was_ready = ready();
    if (!was_ready && !dead()) {
        cv.wait_for(lk, std::chrono::microseconds(timeout_us), [&]() { return ready() || dead(); });
    }
    const bool ok = ready() && !dead();
    auto & s = head ? head_st[j] : st[j];
    s.waits++;
    s.block_us += ggml_time_us() - t0;
    if (!ok) {
        s.waits_fail++;
        return false;
    }
    if (was_ready) {
        s.waits_ready++;
        s.slack_us += t0 - last_publish_us[j];
    }
    if (pub[j].pos_end > pos_end) {
        s.waits_stale++;
    }
    if (publish_us) {
        *publish_us = last_publish_us[j];
    }
    if (!head) {
        last_wait_us[j] = ggml_time_us();
    }
    lk.unlock();
    // a later record (next ubatch) may replace the one we saw: the stream then waits longer, never on older data
    ggml_backend_event_wait(backend, events[j]);
    return true;
}

void llama_anchor_taps::set_active_epoch(uint64_t epoch) {
    {
        std::lock_guard<std::mutex> lk(mtx);
        active_epoch.store(epoch, std::memory_order_release);
    }
    cv.notify_all();
}

void llama_anchor_taps::stop() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stopped = true;
    }
    cv.notify_all();
}

llama_anchor_taps::stats llama_anchor_taps::total() const {
    std::lock_guard<std::mutex> lk(mtx);
    stats r;
    for (int32_t j = 0; j < (int32_t) st.size(); ++j) {
        const auto & s = st[j];
        r.foreign += s.foreign;   // every anchor's: a foreign extra tap (0021) must show in foreign_device too
        if (j >= n_shadow) {
            continue;             // the rest over the shadow's anchors only (the extra taps have their own log line)
        }
        r.published   += s.published;
        r.waits       += s.waits;
        r.waits_ready += s.waits_ready;
        r.waits_stale += s.waits_stale;
        r.waits_fail  += s.waits_fail;
        r.block_us    += s.block_us;
        r.slack_us    += s.slack_us;
    }
    return r;
}

int64_t llama_anchor_taps::wait_us(int32_t j) const {
    std::lock_guard<std::mutex> lk(mtx);
    return j >= 0 && j < (int32_t) last_wait_us.size() ? last_wait_us[j] : 0;
}

int64_t llama_anchor_taps::publish_us(int32_t j) const {
    std::lock_guard<std::mutex> lk(mtx);
    return j >= 0 && j < (int32_t) last_publish_us.size() ? last_publish_us[j] : 0;
}
