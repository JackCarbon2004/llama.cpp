#include "llama-shadow.h"

#include "llama-adapter.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "models/models.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

struct llama_shadow::impl {
    llama_shadow_params params;

    llama_model * model_raw = nullptr;
    const llama_model_inkling2_shadow * shadow_model = nullptr;

    llama_cparams cparams = {};

    std::unique_ptr<llama_adapter_cvec>  cvec;
    std::unique_ptr<llama_adapter_loras> loras;
    std::unique_ptr<llama_batch_allocr>  balloc;
    llama_memory_ptr                     memory;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr>           backends;
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    ggml_backend_sched_ptr sched;
    llm_graph_result_ptr   gf_res;
    bool                   gf_active = false;

    llama_cross cross = {};
    std::map<llama_seq_id, llama_sampler *> empty_samplers;

    size_t vram_weights = 0;
    size_t vram_kv      = 0;
    size_t vram_compute = 0;

    ggml_type kv_type_k = GGML_TYPE_F32;
    ggml_type kv_type_v = GGML_TYPE_F32;

    // Pinned host staging buffer for compact route_ids / route_scores readback (single-token fast path)
    ggml_backend_buffer_ptr staging_buf;
    void *                  staging_ptr          = nullptr;
    size_t                  staging_bytes        = 0;
    bool                    staging_pinned       = false;
    std::vector<float>      logit_scratch;       // multi-token topk_logits readback
    llama_shadow_eval_profile prof;

    impl(const std::string & gguf_path, const llama_shadow_params & p) : params(p) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = params.n_gpu_layers;
        mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu     = params.main_gpu;
        mparams.load_mode    = LLAMA_LOAD_MODE_NONE;

        model_raw = llama_model_load_from_file(gguf_path.c_str(), mparams);
        if (model_raw == nullptr) {
            throw std::runtime_error("llama_shadow: failed to load model from " + gguf_path);
        }
        // gptoss_shadow derives from inkling2_shadow (identity schedule, no loop), so both share this runtime
        if (model_raw->arch != LLM_ARCH_INKLING2_SHADOW && model_raw->arch != LLM_ARCH_GPTOSS_SHADOW) {
            const std::string got = model_raw->arch_name();
            llama_model_free(model_raw);
            model_raw = nullptr;
            throw std::runtime_error("llama_shadow: expected inkling2_shadow or gptoss_shadow architecture, got " + got);
        }
        shadow_model = static_cast<const llama_model_inkling2_shadow *>(model_raw);

        if (params.lean_graph) {
            precast_small_f16();
        }

        if (!params.chunk_ends.empty() && !set_route_chunk_ends(params.chunk_ends)) {
            llama_model_free(model_raw);
            model_raw = nullptr;
            throw std::runtime_error("llama_shadow: chunk ends must increase within (0, n_visits]");
        }

        const auto & hparams = model_raw->hparams;
        const uint32_t n_ctx = params.n_ctx > 0
            ? std::min(params.n_ctx, hparams.n_ctx_train)
            : hparams.n_ctx_train;
        const uint32_t n_ubatch = std::min(std::max(1u, params.n_ubatch), n_ctx);

        cparams.n_ctx                  = n_ctx;
        cparams.n_ctx_seq              = n_ctx;
        cparams.n_batch                = n_ctx;
        cparams.n_ubatch               = n_ubatch;
        cparams.n_seq_max              = 1;
        cparams.n_threads              = std::max(1, params.n_threads);
        cparams.n_threads_batch        = std::max(1, params.n_threads);
        cparams.n_ctx_orig_yarn        = hparams.n_ctx_train;
        cparams.rope_freq_base         = hparams.rope_freq_base_train;
        cparams.rope_freq_scale        = hparams.rope_freq_scale_train;
        cparams.causal_attn            = true;
        cparams.flash_attn             = false; // shadow head_dim (e.g. 26 for U-104) uses standard MHA
        cparams.offload_kqv            = params.n_gpu_layers > 0 && !model_raw->devices.empty();
        cparams.kv_unified             = false;
        cparams.embeddings             = false;
        cparams.ctx_type               = LLAMA_CONTEXT_TYPE_DEFAULT;
        cparams.pooling_type           = LLAMA_POOLING_TYPE_NONE;
        cparams.cb_eval                = params.cb_eval;
        cparams.cb_eval_user_data      = params.cb_eval_ud;
        cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);

        cvec   = std::make_unique<llama_adapter_cvec>();
        loras  = std::make_unique<llama_adapter_loras>();
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), false);

        // Own dedicated GPU backend (separate CUDA stream) + CPU backend
        for (const auto & dev : model_raw->devices) {
            if (params.n_gpu_layers <= 0) {
                break;
            }
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(std::string("llama_shadow: failed to init backend ") + ggml_backend_dev_name(dev.dev));
            }
            backends.emplace_back(backend);
        }

        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("llama_shadow: failed to init CPU backend");
        }
        backends.emplace_back(backend_cpu);

        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (fn) {
                    set_n_threads_fns.emplace_back(backend.get(), fn);
                }
            }
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model_raw->devices.empty() && params.n_gpu_layers > 0) {
                auto * host_buft = ggml_backend_dev_host_buffer_type(model_raw->devices[0].dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }
            backend_ptrs.push_back(backend.get());
            backend_buft.push_back(buft);
        }

        const ggml_type auto_kv_type =
            (model_raw->tok_embd && model_raw->tok_embd->type == GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        kv_type_k = params.type_k == GGML_TYPE_COUNT ? auto_kv_type : params.type_k;
        kv_type_v = params.type_v == GGML_TYPE_COUNT ? auto_kv_type : params.type_v;

        llama_memory_params mem_params = {
            /*.type_k    =*/ kv_type_k,
            /*.type_v    =*/ kv_type_v,
            /*.swa_full  =*/ false,
            /*.ctx_type  =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
            /*.mem_other =*/ nullptr,
            /*.no_alloc  =*/ false,
        };
        memory.reset(model_raw->create_memory(mem_params, cparams));
        if (!memory) {
            throw std::runtime_error("llama_shadow: failed to create KV cache memory");
        }

        // Allocate pinned host staging buffer for compact single-token [V * k] IDs + scores transfer
        {
            const size_t n_vis  = (size_t) shadow_model->n_visits();
            const size_t n_used = (size_t) hparams.n_expert_used();
            const size_t ids_b  = GGML_PAD(n_vis * n_used * sizeof(int32_t), 64);
            const size_t scr_b  = GGML_PAD(n_vis * n_used * sizeof(float),   64);
            // with topk_logits, room for the full [E, V] router logits of one token after the IDs and scores
            const size_t lgt_b  = params.topk_logits ? GGML_PAD(n_vis * hparams.n_expert * sizeof(float), 64) : 0;
            staging_bytes = ids_b + scr_b + lgt_b;
            if (!model_raw->devices.empty() && params.n_gpu_layers > 0) {
                if (auto * host_buft = ggml_backend_dev_host_buffer_type(model_raw->devices[0].dev)) {
                    staging_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, staging_bytes));
                    if (staging_buf) {
                        staging_ptr    = ggml_backend_buffer_get_base(staging_buf.get());
                        staging_pinned = true;
                    }
                }
            }
        }

        const int64_t max_nodes = std::max<int64_t>(4096, (int64_t) model_raw->n_tensors() * model_raw->graph_nodes_per_tensor());
        gf_res = std::make_unique<llm_graph_result>(max_nodes);

        sched.reset(ggml_backend_sched_new(
                backend_ptrs.data(),
                backend_buft.data(),
                (int) backend_ptrs.size(),
                (size_t) max_nodes,
                /*parallel =*/ false,
                /*op_offload =*/ true));
        if (!sched) {
            throw std::runtime_error("llama_shadow: failed to create backend scheduler");
        }

        // Reserve worst-case graph (n_ubatch tokens) once
        {
            const auto mctx = memory->init_full();
            llama_ubatch ubatch = balloc->ubatch_reserve(n_ubatch, 1);
            gf_res->reset();
            ggml_backend_sched_reset(sched.get());
            const auto gparams = make_graph_params(ubatch, mctx.get());
            ggml_cgraph * gf = model_raw->build_graph(gparams);
            if (!gf || !ggml_backend_sched_reserve(sched.get(), gf)) {
                throw std::runtime_error("llama_shadow: failed to reserve compute graph");
            }
            gf_res->reset();
            gf_active = false;
        }

        // Measure GPU VRAM usage (weights, KV, compute buffer)
        auto is_gpu_buft = [](ggml_backend_buffer_type_t b) {
            ggml_backend_dev_t d = ggml_backend_buft_get_device(b);
            if (!d) {
                return false;
            }
            const auto t = ggml_backend_dev_type(d);
            return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
        };
        for (const auto & [buft, sz] : model_raw->memory_breakdown()) {
            if (is_gpu_buft(buft)) {
                vram_weights += sz;
            }
        }
        for (const auto & b : precast_bufs) {
            if (is_gpu_buft(ggml_backend_buffer_get_type(b.get()))) {
                vram_weights += ggml_backend_buffer_get_size(b.get());
            }
        }
        for (const auto & [buft, sz] : memory->memory_breakdown()) {
            if (is_gpu_buft(buft)) {
                vram_kv += sz;
            }
        }
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (is_gpu_buft(backend_buft[i])) {
                vram_compute += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            }
        }
    }

    ~impl() {
        if (rel_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(rel_mtx);
                rel_stop = true;
            }
            rel_cv.notify_all();
            rel_thread.join();
        }
        for (auto & b : backends) {
            if (b) {
                ggml_backend_synchronize(b.get());
            }
        }
        for (ggml_backend_event_t ev : chunk_events) {
            ggml_backend_event_free(ev);
        }
        chunk_events.clear();
        chunk_stage_buf.reset();
        gf_res.reset();
        sched.reset();
        memory.reset();
        backends.clear();
        if (model_raw) {
            llama_model_free(model_raw);
            model_raw = nullptr;
        }
    }

    llm_graph_params make_graph_params(const llama_ubatch & ubatch, const llama_memory_context_i * mctx) const {
        llm_graph_cb cb = [](const llama_ubatch &, ggml_tensor * cur, const char * name, int il) {
            if (il >= 0) {
                ggml_format_name(cur, "%s-%d", name, il);
            } else {
                ggml_set_name(cur, name);
            }
        };
        return {
            /*.model         =*/ model_raw,
            /*.cparams       =*/ cparams,
            /*.ubatch        =*/ ubatch,
            /*.gtype         =*/ LLM_GRAPH_TYPE_DEFAULT,
            /*.sched         =*/ sched.get(),
            /*.backend_cpu   =*/ backend_cpu,
            /*.cvec          =*/ cvec.get(),
            /*.loras         =*/ loras.get(),
            /*.mctx          =*/ mctx,
            /*.cross         =*/ &cross,
            /*.moe_cache     =*/ nullptr,
            /*.layer_inp_dev =*/ nullptr,
            /*.layer_inp_src =*/ nullptr,
            /*.h_nextn_dev   =*/ nullptr,
            /*.h_nextn_src   =*/ nullptr,
            /*.samplers      =*/ empty_samplers,
            /*.n_outputs     =*/ ubatch.n_tokens,
            /*.cb            =*/ cb,
            /*.res           =*/ gf_res.get(),
        };
    }

    bool setup_chunk_async() {
        const auto & done = gf_res->get_route_chunk_done();
        if (chunk_async_checked) {
            return chunk_async_ok && chunk_events.size() >= done.size();
        }
        chunk_async_checked = true;
        if (done.empty() || params.n_gpu_layers <= 0) {
            return false;
        }
        chunk_backend = ggml_backend_sched_get_tensor_backend(sched.get(), done[0]);
        ggml_backend_dev_t dev = chunk_backend ? ggml_backend_get_device(chunk_backend) : nullptr;
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            return false;
        }
        for (size_t c = 0; c < done.size(); ++c) {
            ggml_backend_event_t ev = ggml_backend_event_new(dev);
            if (!ev) {
                return false;
            }
            chunk_events.push_back(ev);
        }
        const size_t n_vis = (size_t) shadow_model->n_visits();
        const size_t k = model_raw->hparams.n_expert_used(), ne = model_raw->hparams.n_expert;
        const size_t ids_b = GGML_PAD(n_vis * k * sizeof(int32_t), 64), scr_b = GGML_PAD(n_vis * k * sizeof(float), 64);
        const size_t lgt_b = GGML_PAD(n_vis * ne * sizeof(float), 64);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            return false;
        }
        chunk_stage_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, ids_b + scr_b + lgt_b));
        if (!chunk_stage_buf) {
            return false;
        }
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(chunk_stage_buf.get());
        chunk_stage_ids    = (int32_t *) base;
        chunk_stage_scores = (float *) (base + ids_b);
        chunk_stage_logits = (float *) (base + ids_b + scr_b);
        rel_thread = std::thread([this]() { releaser_loop(); });
        chunk_async_ok = true;
        return true;
    }

    // F32 copies of the F16 tensors the graph passes through as_f32 (norm weights and biases, residual and message
    // queries, expert biases), in the same buffer type as each source; F16 -> F32 is exact, so outputs are unchanged.
    std::vector<ggml_context_ptr>        precast_ctxs;
    std::vector<ggml_backend_buffer_ptr> precast_bufs;

    void precast_small_f16() {
        auto * m = static_cast<llama_model_inkling2_shadow *>(model_raw);
        std::vector<ggml_tensor *> src;
        auto add = [&](ggml_tensor * t) {
            if (t && t->type == GGML_TYPE_F16 && t->buffer && std::find(src.begin(), src.end(), t) == src.end()) {
                src.push_back(t);
            }
        };
        for (int il = 0; il < m->n_layer_phys(); ++il) {
            const auto & l = m->layers[il];
            add(l.attn_norm); add(l.attn_norm_b); add(l.ffn_norm); add(l.ffn_norm_b);
            add(l.attn_res_query); add(l.ffn_res_query); add(l.ffn_up_exps_b); add(l.ffn_down_exps_b);
        }
        for (const auto & ll : m->loop_layers) {
            add(ll.msg_query);
        }
        if (src.empty()) {
            return;
        }
        std::map<ggml_backend_buffer_type_t, std::vector<ggml_tensor *>> by_buft;
        for (ggml_tensor * t : src) {
            by_buft[ggml_backend_buffer_get_type(t->buffer)].push_back(t);
        }
        std::vector<ggml_fp16_t> h;
        std::vector<float>       f;
        for (auto & [buft, ts] : by_buft) {
            ggml_init_params ip = { ggml_tensor_overhead() * ts.size(), nullptr, /*no_alloc =*/ true };
            ggml_context_ptr ctx(ggml_init(ip));
            std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs;
            for (ggml_tensor * t : ts) {
                ggml_tensor * c = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, ggml_n_dims(t), t->ne);
                ggml_format_name(c, "%s.f32", t->name);
                pairs.emplace_back(t, c);
            }
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
            if (!buf) {
                LLAMA_LOG_WARN("llama_shadow: could not allocate F32 weight copies; casting in the graph\n");
                m->f32_weights.clear();
                return;
            }
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto & [t, c] : pairs) {
                const int64_t n = ggml_nelements(t);
                h.resize(n);
                f.resize(n);
                ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(h.data(), f.data(), n);
                ggml_backend_tensor_set(c, f.data(), 0, n * sizeof(float));
                m->f32_weights[t] = c;
            }
            precast_ctxs.push_back(std::move(ctx));
            precast_bufs.push_back(std::move(buf));
        }
    }

    bool set_route_chunk_ends(std::vector<int32_t> ends) {
        const int32_t nv = shadow_model->n_visits();
        if (!ends.empty() && ends.back() != nv) {
            ends.push_back(nv);
        }
        for (size_t i = 0; i < ends.size(); ++i) {
            if (ends[i] <= (i == 0 ? 0 : ends[i - 1]) || ends[i] > nv) {
                return false;
            }
        }
        if (ends.size() <= 1) {   // one chunk is the unchunked graph
            ends.clear();
        }
        static_cast<llama_model_inkling2_shadow *>(model_raw)->route_chunk_ends = ends;
        gf_active = false;        // rebuild the graph with the new outputs
        return true;
    }

    // Scheduler eval callback for chunked release: asks for each chunk's completing node, in order, reads that chunk's
    // outputs for token 0 and hands them to the chunk callback; forwards everything else to the user callback.
    struct chunk_release {
        impl *                              self   = nullptr;
        llama_shadow_output *               out    = nullptr;
        const llama_shadow_chunk_callback * cb     = nullptr;
        size_t                              next   = 0;
        bool                                active = false;
        bool                                async  = false; // queue copies + events, release after the step is queued
        std::vector<float>                  lgt;
    } chunk_rel;

    // Asynchronous chunk release: one event per chunk on the chunk outputs' backend and a pinned staging area holding
    // every visit's IDs, scores and full logits. Set up on the first chunked eval; unavailable (e.g. CPU): blocking.
    bool                              chunk_async_checked = false;
    bool                              chunk_async_ok      = false;
    ggml_backend_t                    chunk_backend       = nullptr;
    std::vector<ggml_backend_event_t> chunk_events;
    ggml_backend_buffer_ptr           chunk_stage_buf;
    int32_t *                         chunk_stage_ids     = nullptr;
    float *                           chunk_stage_scores  = nullptr;
    float *                           chunk_stage_logits  = nullptr;

    // Releaser thread: waits on each chunk's event as soon as the eval thread has recorded it (while later segments are
    // still being queued), copies that chunk from staging into the output and calls the chunk callback.
    std::thread             rel_thread;
    std::mutex              rel_mtx;
    std::condition_variable rel_cv;
    size_t                  rel_total    = 0;     // chunks to release in the current eval (0: idle)
    size_t                  rel_recorded = 0;     // chunks whose event the eval thread has recorded
    size_t                  rel_released = 0;
    bool                    rel_abort    = false; // compute failed: release nothing more
    bool                    rel_stop     = false;
    llama_shadow_output *               rel_out = nullptr;
    const llama_shadow_chunk_callback * rel_cb  = nullptr;

    void releaser_loop() {
        std::unique_lock<std::mutex> lk(rel_mtx);
        while (true) {
            rel_cv.wait(lk, [&]() {
                return rel_stop || (rel_released < rel_total && (rel_abort || rel_recorded > rel_released));
            });
            if (rel_stop) {
                return;
            }
            if (rel_abort) {
                rel_released = rel_total;
                rel_cv.notify_all();
                continue;
            }
            const size_t c = rel_released;
            lk.unlock();
            release_chunk(c);
            lk.lock();
            rel_released = c + 1;
            rel_cv.notify_all();
        }
    }

    void release_chunk(size_t c) {
        ggml_backend_event_synchronize(chunk_events[c]);
        llama_shadow_output & out = *rel_out;
        const auto & ends = shadow_model->route_chunk_ends;
        const int32_t k = out.n_expert_used, ne = out.n_expert;
        const int32_t v0 = c == 0 ? 0 : ends[c - 1], v1 = ends[c];
        const size_t b = (size_t) v0 * k, n = (size_t) (v1 - v0) * k;
        std::memcpy(out.ids.data()    + b, chunk_stage_ids    + b, n * sizeof(int32_t));
        std::memcpy(out.scores.data() + b, chunk_stage_scores + b, n * sizeof(float));
        if (params.topk_logits) {
            for (size_t i = 0; i < n; ++i) {
                const int32_t e = out.ids[b + i];
                const size_t  r = (b + i) / k;   // visit
                out.topk_logits[b + i] = (e >= 0 && e < ne) ? chunk_stage_logits[r * ne + e] : -INFINITY;
            }
        }
        (*rel_cb)(out, v0, v1);
    }

    static bool chunk_eval_cb(ggml_tensor * t, bool ask, void * ud) {
        auto * self = (impl *) ud;
        auto & cr   = self->chunk_rel;
        const auto & done = self->gf_res->get_route_chunk_done();
        const bool is_chunk = cr.active && cr.next < done.size() && t == done[cr.next];
        const bool user = self->cparams.cb_eval && self->cparams.cb_eval(t, true, self->cparams.cb_eval_user_data);
        if (ask) {
            return is_chunk || user;
        }
        if (is_chunk) {
            const size_t c = cr.next++;
            const auto & ends = self->shadow_model->route_chunk_ends;
            const int32_t v0 = c == 0 ? 0 : ends[c - 1];
            const int32_t v1 = ends[c];
            const int32_t nv = v1 - v0;
            llama_shadow_output & out = *cr.out;
            const int32_t k = out.n_expert_used, ne = out.n_expert;
            if (cr.async) {   // queue the reads behind the chunk's kernels; the step continues without a host sync
                ggml_backend_t be = self->chunk_backend;
                ggml_backend_tensor_get_async(be, self->gf_res->get_route_chunk_ids()[c],    self->chunk_stage_ids    + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(int32_t));
                ggml_backend_tensor_get_async(be, self->gf_res->get_route_chunk_scores()[c], self->chunk_stage_scores + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(float));
                if (self->params.topk_logits) {
                    ggml_backend_tensor_get_async(be, self->gf_res->get_route_chunk_logits()[c], self->chunk_stage_logits + (size_t) v0 * ne, 0, (size_t) nv * ne * sizeof(float));
                }
                ggml_backend_event_record(self->chunk_events[c], be);
                {
                    std::lock_guard<std::mutex> lk(self->rel_mtx);
                    self->rel_recorded = c + 1;
                }
                self->rel_cv.notify_all();
                return true;
            }
            ggml_backend_tensor_get(self->gf_res->get_route_chunk_ids()[c],    out.ids.data()    + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(int32_t));
            ggml_backend_tensor_get(self->gf_res->get_route_chunk_scores()[c], out.scores.data() + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(float));
            if (self->params.topk_logits) {
                cr.lgt.resize((size_t) nv * ne);
                ggml_backend_tensor_get(self->gf_res->get_route_chunk_logits()[c], cr.lgt.data(), 0, cr.lgt.size() * sizeof(float));
                for (int32_t r = 0; r < nv; ++r) {
                    for (int32_t j = 0; j < k; ++j) {
                        const int32_t e = out.ids[(size_t) (v0 + r) * k + j];
                        out.topk_logits[(size_t) (v0 + r) * k + j] = (e >= 0 && e < ne) ? cr.lgt[(size_t) r * ne + e] : -INFINITY;
                    }
                }
            }
            (*cr.cb)(out, v0, v1);
        }
        return user ? self->cparams.cb_eval(t, false, self->cparams.cb_eval_user_data) : true;
    }

    bool eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out,
              const llama_shadow_chunk_callback * on_chunk = nullptr) {
        if (n_tokens <= 0 || tokens == nullptr || pos == nullptr) {
            return false;
        }
        const int64_t t_start = ggml_time_us();
        prof.prep_us = prof.compute_us = prof.read_us = 0;
        const uint32_t n_vocab = shadow_model->n_vocab;
        const uint32_t n_ctx   = cparams.n_ctx;
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (tokens[i] < 0 || (uint32_t) tokens[i] >= n_vocab) {
                LLAMA_LOG_ERROR("%s: token[%d]=%d out of range [0, %u)\n", __func__, i, tokens[i], n_vocab);
                return false;
            }
            if (pos[i] < 0 || (uint32_t) pos[i] >= n_ctx) {
                LLAMA_LOG_ERROR("%s: pos[%d]=%d out of range [0, %u)\n", __func__, i, pos[i], n_ctx);
                return false;
            }
        }

        const auto & hparams = model_raw->hparams;
        llama_batch_ext batch(
                (size_t) n_tokens,
                hparams.n_embd_inp(),
                hparams.n_embd_inp_enc(),
                1,
                memory.get(),
                (llama_token) n_vocab,
                hparams.n_pos_per_embd());

        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t idx = batch.add_token(0);
            if (idx < 0 || !batch.set_token_id(idx, tokens[i]) ||
                    !batch.set_token_pos(idx, &pos[i]) || !batch.set_output(idx, true)) {
                LLAMA_LOG_ERROR("%s: failed to populate batch at %d\n", __func__, i);
                return false;
            }
        }

        if (!balloc->init(batch, model_raw->vocab, /*output_all =*/ true)) {
            LLAMA_LOG_ERROR("%s: balloc->init failed\n", __func__);
            return false;
        }

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, /*embd_all =*/ false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: memory->init_batch failed (status=%d)\n", __func__, mctx ? (int) mctx->get_status() : -1);
            return false;
        }

        const int32_t n_vis  = shadow_model->n_visits();
        const int32_t n_exp  = (int32_t) hparams.n_expert;
        const int32_t n_used = (int32_t) hparams.n_expert_used();

        out.n_tokens      = n_tokens;
        out.n_visits      = n_vis;
        out.n_expert      = n_exp;
        out.n_expert_used = n_used;
        out.ids.resize((size_t) n_tokens * n_vis * n_used);
        out.scores.resize((size_t) n_tokens * n_vis * n_used);
        if (params.topk_logits) {
            out.topk_logits.resize((size_t) n_tokens * n_vis * n_used);
        } else {
            out.topk_logits.clear();
        }
        if (params.keep_full_outputs) {
            out.logits.resize((size_t) n_tokens * n_vis * n_exp);
            out.probs.resize((size_t) n_tokens * n_vis * n_exp);
        } else {
            out.logits.clear();
            out.probs.clear();
        }

        for (const auto & fn : set_n_threads_fns) {
            fn.second(fn.first, cparams.n_threads);
        }

        int32_t tok_off = 0;
        int64_t t_read_end = t_start;
        do {
            const auto & ubatch = mctx->get_ubatch();
            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: mctx->apply failed\n", __func__);
                return false;
            }

            const auto gparams = make_graph_params(ubatch, mctx.get());
            if (!gf_active || !gf_res->can_reuse(gparams)) {
                gf_active = false;
                gf_res->reset();
                ggml_backend_sched_reset(sched.get());
                ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

                prof.n_builds++;
                ggml_cgraph * gf = model_raw->build_graph(gparams);
                if (!gf || !ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                    LLAMA_LOG_ERROR("%s: failed to build or allocate shadow graph\n", __func__);
                    return false;
                }
                if (const char * st = getenv("LLAMA_SHADOW_GRAPH_STATS"); st && *st && *st != '0') {
                    // op histogram of the built graph (views and no-ops counted apart), for kernel-count work
                    std::map<std::string, int> ops;
                    int n_compute = 0;
                    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                        ggml_tensor * t = ggml_graph_node(gf, i);
                        const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                                          t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
                        n_compute += !view;
                        ops[std::string(ggml_op_desc(t)) + (t->op == GGML_OP_CPY && t->src[0] && t->src[0]->type != t->type ? "(cast)" : "")]++;
                    }
                    std::string s;
                    for (const auto & [op, n] : ops) {
                        s += " " + op + "=" + std::to_string(n);
                    }
                    LLAMA_LOG_INFO("llama_shadow: graph n_tokens=%u nodes=%d compute=%d:%s\n", ubatch.n_tokens,
                            ggml_graph_n_nodes(gf), n_compute, s.c_str());
                }
                gf_active = true;
            }

            gf_res->set_inputs(&ubatch);

            // chunked release only for a single-token eval; otherwise the scheduler runs as before
            chunk_rel = {};
            chunk_rel.active = on_chunk != nullptr && *on_chunk && n_tokens == 1 && ubatch.n_tokens == 1 &&
                               !gf_res->get_route_chunk_done().empty();
            if (chunk_rel.active) {
                chunk_rel.self  = this;
                chunk_rel.out   = &out;
                chunk_rel.cb    = on_chunk;
                chunk_rel.async = cparams.cb_eval == nullptr && setup_chunk_async();
                ggml_backend_sched_set_eval_callback(sched.get(), chunk_eval_cb, this);
                ggml_backend_sched_set_eval_callback_nosync(sched.get(), chunk_rel.async);
            } else {
                ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
                ggml_backend_sched_set_eval_callback_nosync(sched.get(), false);
            }

            const int64_t t_compute = ggml_time_us();
            prof.prep_us += t_compute - (tok_off == 0 ? t_start : t_read_end);
            ggml_status status = GGML_STATUS_SUCCESS;
            if (chunk_rel.active && chunk_rel.async) {
                // queue the whole step; the releaser thread hands each chunk over as soon as its event completes
                {
                    std::lock_guard<std::mutex> lk(rel_mtx);
                    rel_total    = gf_res->get_route_chunk_done().size();
                    rel_recorded = rel_released = 0;
                    rel_abort    = false;
                    rel_out      = &out;
                    rel_cb       = on_chunk;
                }
                status = ggml_backend_sched_graph_compute_async(sched.get(), gf_res->get_gf());
                {
                    std::unique_lock<std::mutex> lk(rel_mtx);
                    if (status != GGML_STATUS_SUCCESS || rel_recorded < rel_total) {
                        rel_abort = true;
                        rel_cv.notify_all();
                    }
                    rel_cv.wait(lk, [&]() { return rel_released >= rel_total; });
                    rel_total = 0;
                }
                ggml_backend_sched_synchronize(sched.get());
            } else {
                status = ggml_backend_sched_graph_compute(sched.get(), gf_res->get_gf());
            }
            const int64_t t_computed = ggml_time_us();
            prof.compute_us += t_computed - t_compute;
            const bool all_chunks = !chunk_rel.active || chunk_rel.next == gf_res->get_route_chunk_done().size();
            chunk_rel.active = false;
            if (!all_chunks) {
                LLAMA_LOG_ERROR("%s: chunked release saw %zu of %zu chunks\n", __func__, chunk_rel.next,
                        gf_res->get_route_chunk_done().size());
                return false;
            }
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: shadow graph compute failed (status=%d)\n", __func__, (int) status);
                return false;
            }

            const int32_t nt = (int32_t) ubatch.n_tokens;
            const bool released_all = chunk_rel.async && all_chunks && !params.keep_full_outputs;
            const size_t n_k = (size_t) nt * n_vis * n_used;
            const size_t n_e = (size_t) nt * n_vis * n_exp;

            if (released_all) {
                // every visit's IDs, scores and top-k logits came through its chunk's staging copy
            } else if (nt == 1 && staging_ptr != nullptr) {
                const size_t ids_b = GGML_PAD(n_k * sizeof(int32_t), 64);
                int32_t * ids_stage = (int32_t *) staging_ptr;
                float   * scr_stage = (float *)   ((uint8_t *) staging_ptr + ids_b);
                ggml_backend_tensor_get(gf_res->get_route_ids(),    ids_stage, 0, n_k * sizeof(int32_t));
                ggml_backend_tensor_get(gf_res->get_route_scores(), scr_stage, 0, n_k * sizeof(float));
                std::memcpy(out.ids.data()    + (size_t) tok_off * n_vis * n_used, ids_stage, n_k * sizeof(int32_t));
                std::memcpy(out.scores.data() + (size_t) tok_off * n_vis * n_used, scr_stage, n_k * sizeof(float));
            } else {
                ggml_backend_tensor_get(gf_res->get_route_ids(),    out.ids.data()    + (size_t) tok_off * n_vis * n_used, 0, n_k * sizeof(int32_t));
                ggml_backend_tensor_get(gf_res->get_route_scores(), out.scores.data() + (size_t) tok_off * n_vis * n_used, 0, n_k * sizeof(float));
            }
            if (params.keep_full_outputs) {
                ggml_backend_tensor_get(gf_res->get_route_logits(), out.logits.data() + (size_t) tok_off * n_vis * n_exp, 0, n_e * sizeof(float));
                ggml_backend_tensor_get(gf_res->get_route_probs(),  out.probs.data()  + (size_t) tok_off * n_vis * n_exp, 0, n_e * sizeof(float));
            }
            if (params.topk_logits && !released_all) {
                // gather the router logits of the top-k IDs; route_logits is [E, V, T], so row (t, v) is contiguous
                const float * lgt = nullptr;
                if (params.keep_full_outputs) {
                    lgt = out.logits.data() + (size_t) tok_off * n_vis * n_exp;
                } else if (nt == 1 && staging_ptr != nullptr) {
                    const size_t off = GGML_PAD(n_k * sizeof(int32_t), 64) + GGML_PAD(n_k * sizeof(float), 64);
                    float * lgt_stage = (float *) ((uint8_t *) staging_ptr + off);
                    ggml_backend_tensor_get(gf_res->get_route_logits(), lgt_stage, 0, n_e * sizeof(float));
                    lgt = lgt_stage;
                } else {
                    logit_scratch.resize(n_e);
                    ggml_backend_tensor_get(gf_res->get_route_logits(), logit_scratch.data(), 0, n_e * sizeof(float));
                    lgt = logit_scratch.data();
                }
                const int32_t * ids = out.ids.data()         + (size_t) tok_off * n_vis * n_used;
                float         * dst = out.topk_logits.data() + (size_t) tok_off * n_vis * n_used;
                for (size_t r = 0; r < (size_t) nt * n_vis; ++r) {
                    for (int32_t j = 0; j < n_used; ++j) {
                        const int32_t e = ids[r * n_used + j];
                        dst[r * n_used + j] = (e >= 0 && e < n_exp) ? lgt[r * n_exp + e] : -INFINITY;
                    }
                }
            }
            tok_off += nt;
            t_read_end = ggml_time_us();
            prof.read_us += t_read_end - t_computed;
        } while (mctx->next());

        return tok_off == n_tokens;
    }

    void clear_kv() {
        if (memory) {
            memory->clear(true);
        }
        gf_active = false;
    }
};

llama_shadow::llama_shadow(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}
llama_shadow::~llama_shadow() = default;

std::unique_ptr<llama_shadow> llama_shadow::create(const std::string & gguf_path, const llama_shadow_params & params) {
    return std::unique_ptr<llama_shadow>(new llama_shadow(std::make_unique<impl>(gguf_path, params)));
}

bool llama_shadow::eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out) {
    return pimpl->eval(tokens, pos, n_tokens, out);
}

bool llama_shadow::eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out,
        const llama_shadow_chunk_callback & on_chunk) {
    return pimpl->eval(tokens, pos, n_tokens, out, &on_chunk);
}

bool llama_shadow::set_route_chunk_ends(const std::vector<int32_t> & ends) { return pimpl->set_route_chunk_ends(ends); }

std::vector<int32_t> llama_shadow::chunk_ends_from_spec(const std::string & s) const {
    std::vector<int32_t> ends;
    const int32_t nv = n_visits();
    if (s.empty() || s == "0" || s == "1" || s == "off") {
        return ends;
    }
    if (s == "pass") {
        const auto & phys = schedule_phys();
        for (int32_t v = 1; v < nv; ++v) {
            if (phys[v] == core_start() || phys[v] == core_end()) {
                ends.push_back(v);
            }
        }
        ends.push_back(nv);
        return ends;
    }
    auto to_int = [&](const std::string & x) {
        char * endp = nullptr;
        const long n = std::strtol(x.c_str(), &endp, 10);
        if (x.empty() || *endp != '\0') {
            throw std::runtime_error("bad chunk spec '" + s + "': expected off, pass, a chunk count or a list of chunk ends");
        }
        return (int32_t) n;
    };
    if (s.find(',') == std::string::npos) {
        const int32_t n = to_int(s);
        if (n <= 1) {
            throw std::runtime_error("bad chunk spec '" + s + "'");
        }
        for (int32_t i = 1; i <= n; ++i) {
            const int32_t e = (int32_t) (((int64_t) i * nv + n / 2) / n);
            if (e > 0 && (ends.empty() || e > ends.back())) {
                ends.push_back(e);
            }
        }
        return ends;
    }
    size_t p = 0;
    while (p <= s.size()) {
        const size_t q = std::min(s.find(',', p), s.size());
        ends.push_back(to_int(s.substr(p, q - p)));
        p = q + 1;
    }
    return ends;
}

llama_shadow_eval_profile llama_shadow::last_eval_profile() const { return pimpl->prof; }

uint32_t llama_shadow::core_start() const { return pimpl->shadow_model->core_start; }
uint32_t llama_shadow::core_end()   const { return pimpl->shadow_model->core_end; }
const std::vector<int32_t> & llama_shadow::route_chunk_ends() const { return pimpl->shadow_model->route_chunk_ends; }

void llama_shadow::clear_kv() { pimpl->clear_kv(); }

int32_t  llama_shadow::n_visits()      const { return pimpl->shadow_model->n_visits(); }
int32_t  llama_shadow::n_expert()      const { return (int32_t) pimpl->model_raw->hparams.n_expert; }
int32_t  llama_shadow::n_expert_used() const { return (int32_t) pimpl->model_raw->hparams.n_expert_used(); }
uint32_t llama_shadow::n_embd()        const { return pimpl->model_raw->hparams.n_embd; }
uint32_t llama_shadow::n_ctx_train()   const { return pimpl->model_raw->hparams.n_ctx_train; }
uint32_t llama_shadow::n_vocab()       const { return pimpl->shadow_model->n_vocab; }

const std::vector<uint32_t> & llama_shadow::schedule_target_slot() const { return pimpl->shadow_model->schedule_target_slot; }
const std::vector<uint32_t> & llama_shadow::schedule_phys()        const { return pimpl->shadow_model->schedule_phys; }
const std::vector<uint32_t> & llama_shadow::schedule_pass()        const { return pimpl->shadow_model->schedule_pass; }
const std::string           & llama_shadow::target_tokenizer()     const { return pimpl->shadow_model->target_tokenizer; }
const std::string           & llama_shadow::checkpoint_sha256()    const { return pimpl->shadow_model->checkpoint_sha256; }

size_t llama_shadow::vram_weights_bytes() const { return pimpl->vram_weights; }
size_t llama_shadow::vram_kv_bytes()      const { return pimpl->vram_kv; }
size_t llama_shadow::vram_compute_bytes() const { return pimpl->vram_compute; }
ggml_type llama_shadow::weight_type()     const { return pimpl->model_raw->tok_embd ? pimpl->model_raw->tok_embd->type : GGML_TYPE_F32; }
ggml_type llama_shadow::kv_type_k()       const { return pimpl->kv_type_k; }
ggml_type llama_shadow::kv_type_v()       const { return pimpl->kv_type_v; }
bool      llama_shadow::uses_pinned_staging() const { return pimpl->staging_pinned; }

//
// llama_shadow_calib
//

std::unique_ptr<llama_shadow_calib> llama_shadow_calib::load(const std::string & path) {
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * raw = gguf_init_from_file(path.c_str(), ip);
    if (!raw) {
        throw std::runtime_error("llama_shadow_calib: cannot read GGUF " + path);
    }
    gguf_context_ptr ctx(raw);

    auto key = [&](const char * name) {
        const int64_t id = gguf_find_key(raw, (std::string("shadow_calib.") + name).c_str());
        if (id < 0) {
            throw std::runtime_error(std::string("llama_shadow_calib: missing key shadow_calib.") + name);
        }
        return id;
    };
    auto get_str = [&](const char * name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_STRING) {
            throw std::runtime_error(std::string("llama_shadow_calib: shadow_calib.") + name + " is not a string");
        }
        return std::string(gguf_get_val_str(raw, id));
    };
    auto get_u32 = [&](const char * name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_UINT32) {
            throw std::runtime_error(std::string("llama_shadow_calib: shadow_calib.") + name + " is not uint32");
        }
        return gguf_get_val_u32(raw, id);
    };
    struct arr { const void * data; size_t n; };
    auto get_arr = [&](const char * name, gguf_type type) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(raw, id) != type) {
            throw std::runtime_error(std::string("llama_shadow_calib: shadow_calib.") + name + " has the wrong type");
        }
        return arr { gguf_get_arr_data(raw, id), gguf_get_arr_n(raw, id) };
    };

    if (get_u32("version") != 1) {
        throw std::runtime_error("llama_shadow_calib: unsupported shadow_calib.version (expected 1)");
    }

    auto c = std::make_unique<llama_shadow_calib>();
    c->path = path;

    const std::string score = get_str("score");
    if (score == "softmax") {
        c->kind = score_kind::softmax;
    } else if (score == "logit") {
        c->kind = score_kind::logit;
    } else {
        throw std::runtime_error("llama_shadow_calib: unknown shadow_calib.score '" + score + "'");
    }
    const std::string in_dtype = get_str("input_dtype");
    if (in_dtype != "f32" && in_dtype != "f16") {
        throw std::runtime_error("llama_shadow_calib: unknown shadow_calib.input_dtype '" + in_dtype + "'");
    }
    c->round_f16 = in_dtype == "f16";
    c->source    = get_str("source");

    const size_t n_vis = get_u32("n_visits");
    const arr ne = get_arr("n_edges", GGUF_TYPE_INT32);
    const arr ev = get_arr("edges",   GGUF_TYPE_FLOAT64);
    const arr rv = get_arr("rates",   GGUF_TYPE_FLOAT32);
    if (n_vis == 0 || ne.n != n_vis) {
        throw std::runtime_error("llama_shadow_calib: n_edges length does not match n_visits");
    }
    const int32_t * ne_p = (const int32_t *) ne.data;
    const double  * ev_p = (const double  *) ev.data;
    const float   * rv_p = (const float   *) rv.data;
    size_t e_off = 0;
    size_t r_off = 0;
    c->edges.resize(n_vis);
    c->rates.resize(n_vis);
    for (size_t v = 0; v < n_vis; ++v) {
        const int32_t n = ne_p[v];
        if (n < 2 || e_off + (size_t) n > ev.n || r_off + (size_t) (n - 1) > rv.n) {
            throw std::runtime_error(format("llama_shadow_calib: visit %zu has a bad edge count %d", v, n));
        }
        c->edges[v].assign(ev_p + e_off, ev_p + e_off + n);
        c->rates[v].assign(rv_p + r_off, rv_p + r_off + n - 1);
        e_off += n;
        r_off += n - 1;
        for (int32_t i = 0; i < n; ++i) {
            if (!std::isfinite(c->edges[v][i]) || (i > 0 && !(c->edges[v][i] > c->edges[v][i - 1]))) {
                throw std::runtime_error(format("llama_shadow_calib: visit %zu edges are not finite and increasing", v));
            }
        }
        for (int32_t i = 0; i + 1 < n; ++i) {
            const float r = c->rates[v][i];
            if (!(r >= 0.0f && r <= 1.0f) || (i > 0 && r < c->rates[v][i - 1])) {
                throw std::runtime_error(format("llama_shadow_calib: visit %zu rates are not nondecreasing in [0, 1]", v));
            }
        }
    }
    if (e_off != ev.n || r_off != rv.n) {
        throw std::runtime_error("llama_shadow_calib: edges/rates lengths do not match n_edges");
    }

    const arr pv = get_arr("probe.visit",    GGUF_TYPE_INT32);
    const arr ps = get_arr("probe.score",    GGUF_TYPE_FLOAT32);
    const arr pe = get_arr("probe.expected", GGUF_TYPE_FLOAT32);
    if (pv.n == 0 || pv.n != ps.n || pv.n != pe.n) {
        throw std::runtime_error("llama_shadow_calib: probe arrays are empty or of different lengths");
    }
    c->probe_visit.assign((const int32_t *) pv.data, (const int32_t *) pv.data + pv.n);
    c->probe_score.assign((const float *) ps.data, (const float *) ps.data + ps.n);
    c->probe_expected.assign((const float *) pe.data, (const float *) pe.data + pe.n);
    for (int32_t v : c->probe_visit) {
        if (v < 0 || (size_t) v >= n_vis) {
            throw std::runtime_error("llama_shadow_calib: probe visit out of range");
        }
    }
    const size_t bad = c->count_probe_mismatches();
    if (bad != 0) {
        throw std::runtime_error(format("llama_shadow_calib: %zu of %zu probes disagree with the NumPy lookup", bad, pv.n));
    }
    return c;
}

float llama_shadow_calib::apply(int32_t visit, float score) const {
    const auto & e = edges[visit];
    const auto & r = rates[visit];
    const float s = round_f16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(score)) : score;
    // NumPy: clip(searchsorted(e, s, side="right") - 1, 0, n - 2). NaN sorts last there; std::upper_bound also
    // returns end() for NaN because every comparison with it is false.
    const ptrdiff_t ub = std::upper_bound(e.begin(), e.end(), (double) s) - e.begin();
    const ptrdiff_t b  = std::min<ptrdiff_t>(std::max<ptrdiff_t>(ub - 1, 0), (ptrdiff_t) r.size() - 1);
    return r[b];
}

bool llama_shadow_calib::hint_scores(const llama_shadow_output & out, int32_t t, int32_t v, std::vector<float> & dst) const {
    const size_t base = ((size_t) t * out.n_visits + v) * out.n_expert_used;
    const std::vector<float> & src = kind == score_kind::logit ? out.topk_logits : out.scores;
    if (v < 0 || v >= n_visits() || src.size() < base + out.n_expert_used) {
        return false;
    }
    dst.resize(out.n_expert_used);
    for (int32_t i = 0; i < out.n_expert_used; ++i) {
        dst[i] = apply(v, src[base + i]);
    }
    return true;
}

size_t llama_shadow_calib::count_probe_mismatches() const {
    size_t bad = 0;
    for (size_t i = 0; i < probe_visit.size(); ++i) {
        const float got = apply(probe_visit[i], probe_score[i]);
        if (std::memcmp(&got, &probe_expected[i], sizeof(float)) != 0) {
            ++bad;
        }
    }
    return bad;
}

//
// llama_shadow_table
//

std::unique_ptr<llama_shadow_table> llama_shadow_table::load(const std::string & path) {
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * raw = gguf_init_from_file(path.c_str(), ip);
    if (!raw) {
        throw std::runtime_error("llama_shadow_table: cannot read GGUF " + path);
    }
    gguf_context_ptr ctx(raw);
    auto key = [&](const char * name) {
        const int64_t id = gguf_find_key(raw, (std::string("shadow_table.") + name).c_str());
        if (id < 0) {
            throw std::runtime_error(std::string("llama_shadow_table: missing key shadow_table.") + name);
        }
        return id;
    };
    auto u32 = [&](const char * name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_UINT32) {
            throw std::runtime_error(std::string("llama_shadow_table: shadow_table.") + name + " is not uint32");
        }
        return gguf_get_val_u32(raw, id);
    };
    auto str = [&](const char * name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_STRING) {
            throw std::runtime_error(std::string("llama_shadow_table: shadow_table.") + name + " is not a string");
        }
        return std::string(gguf_get_val_str(raw, id));
    };
    auto arr = [&](const char * name, gguf_type type, size_t n_expected) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(raw, id) != type) {
            throw std::runtime_error(std::string("llama_shadow_table: shadow_table.") + name + " has the wrong type");
        }
        const size_t n = gguf_get_arr_n(raw, id);
        if (n_expected != SIZE_MAX && n != n_expected) {
            throw std::runtime_error(format("llama_shadow_table: shadow_table.%s has %zu values, expected %zu", name, n, n_expected));
        }
        return std::make_pair(gguf_get_arr_data(raw, id), n);
    };
    if (u32("version") != 1) {
        throw std::runtime_error("llama_shadow_table: unsupported shadow_table.version (expected 1)");
    }
    auto t = std::make_unique<llama_shadow_table>();
    t->path       = path;
    t->n_passes   = (int32_t) u32("n_passes");
    t->k          = (int32_t) u32("k");
    t->calibrated = str("score") == "calibrated";
    t->source     = str("source");
    if (t->n_passes <= 0 || t->k <= 0 || t->k > 255) {
        throw std::runtime_error("llama_shadow_table: bad n_passes or k");
    }
    const auto [tok_p, n_tok] = arr("token_ids", GGUF_TYPE_INT32, SIZE_MAX);
    const size_t row = (size_t) t->n_passes * t->k;
    const auto [ids_p, n_ids] = arr("ids", GGUF_TYPE_UINT8, n_tok * row);
    const auto [sc_p, n_sc]   = arr("scores", GGUF_TYPE_FLOAT32, n_tok * row);
    const auto [gi_p, n_gi]   = arr("global_ids", GGUF_TYPE_UINT8, row);
    const auto [gs_p, n_gs]   = arr("global_scores", GGUF_TYPE_FLOAT32, row);
    GGML_UNUSED(n_ids); GGML_UNUSED(n_sc); GGML_UNUSED(n_gi); GGML_UNUSED(n_gs);
    t->token_ids.assign((const int32_t *) tok_p, (const int32_t *) tok_p + n_tok);
    t->ids.assign((const uint8_t *) ids_p, (const uint8_t *) ids_p + n_tok * row);
    t->scores.assign((const float *) sc_p, (const float *) sc_p + n_tok * row);
    t->global_ids.assign((const uint8_t *) gi_p, (const uint8_t *) gi_p + row);
    t->global_scores.assign((const float *) gs_p, (const float *) gs_p + row);
    for (size_t i = 1; i < t->token_ids.size(); ++i) {
        if (t->token_ids[i] <= t->token_ids[i - 1]) {
            throw std::runtime_error("llama_shadow_table: token ids are not increasing");
        }
    }
    for (size_t r = 0; r * t->k < t->scores.size(); ++r) {
        for (int32_t j = 0; j < t->k; ++j) {
            const float s = t->scores[r * t->k + j];
            if (!(s >= 0.0f && s <= 1.0f) || (j > 0 && s > t->scores[r * t->k + j - 1])) {
                throw std::runtime_error("llama_shadow_table: scores must be in [0, 1] and descending within a row");
            }
        }
    }
    // probes written by the exporter from its NumPy arrays
    const auto [pt_p, n_pt] = arr("probe.token", GGUF_TYPE_INT32, SIZE_MAX);
    const auto [pp_p, n_pp] = arr("probe.pass", GGUF_TYPE_INT32, n_pt);
    const auto [pi_p, n_pi] = arr("probe.ids", GGUF_TYPE_UINT8, n_pt * t->k);
    const auto [ps_p, n_ps] = arr("probe.scores", GGUF_TYPE_FLOAT32, n_pt * t->k);
    GGML_UNUSED(n_pp); GGML_UNUSED(n_pi); GGML_UNUSED(n_ps);
    for (size_t i = 0; i < n_pt; ++i) {
        const uint8_t * ri = nullptr;
        const float   * rs = nullptr;
        const int32_t pass = ((const int32_t *) pp_p)[i];
        if (pass < 0 || pass >= t->n_passes) {
            throw std::runtime_error("llama_shadow_table: probe pass out of range");
        }
        t->lookup(((const int32_t *) pt_p)[i], pass, &ri, &rs);
        if (std::memcmp(ri, (const uint8_t *) pi_p + i * t->k, t->k) != 0 ||
            std::memcmp(rs, (const float *) ps_p + i * t->k, t->k * sizeof(float)) != 0) {
            throw std::runtime_error(format("llama_shadow_table: probe %zu disagrees with the exporter", i));
        }
    }
    return t;
}

bool llama_shadow_table::lookup(llama_token token, int32_t pass, const uint8_t ** row_ids, const float ** row_scores) const {
    const auto it = std::lower_bound(token_ids.begin(), token_ids.end(), (int32_t) token);
    if (it != token_ids.end() && *it == token) {
        const size_t off = ((size_t) (it - token_ids.begin()) * n_passes + pass) * k;
        *row_ids    = ids.data() + off;
        *row_scores = scores.data() + off;
        return true;
    }
    *row_ids    = global_ids.data() + (size_t) pass * k;
    *row_scores = global_scores.data() + (size_t) pass * k;
    return false;
}

void llama_shadow_table::merge_union(const int32_t * ids_a, const float * sc_a, int32_t n_a,
                                     const int32_t * ids_b, const float * sc_b, int32_t n_b, int32_t cap,
                                     std::vector<int32_t> & ids_out, std::vector<float> & sc_out) {
    std::vector<std::pair<int32_t, float>> m;
    auto add = [&](int32_t e, float s) {
        for (auto & x : m) {
            if (x.first == e) {
                x.second = std::max(x.second, s);
                return;
            }
        }
        m.emplace_back(e, s);
    };
    for (int32_t i = 0; i < n_a; ++i) add(ids_a[i], sc_a[i]);
    for (int32_t i = 0; i < n_b; ++i) add(ids_b[i], sc_b[i]);
    std::sort(m.begin(), m.end(), [](const auto & x, const auto & y) {
        return x.second != y.second ? x.second > y.second : x.first < y.first;
    });
    if ((int32_t) m.size() > cap) {
        m.resize(cap);
    }
    ids_out.clear();
    sc_out.clear();
    for (const auto & x : m) {
        ids_out.push_back(x.first);
        sc_out.push_back(x.second);
    }
}
