#include "llama-shadow.h"

#include "llama-shadow-cpu.h"
#include "llama-adapter.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kvb.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "models/models.h"

#include "ggml-alloc.h"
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

// type of the expert matrices (most of a shadow GGUF), else the token embedding's
static ggml_type weight_type_of(const llama_model * m) {
    const auto * s = static_cast<const llama_model_inkling2_shadow *>(m);
    if (s && !s->layers.empty() && s->layers[0].ffn_up_exps) {
        return s->layers[0].ffn_up_exps->type;
    }
    return m && m->tok_embd ? m->tok_embd->type : GGML_TYPE_F32;
}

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
    int                       kvb_graphs_logged = 0;

    // Line A: device store of projected anchors (one [anchor_dim, rows] tensor per injected anchor) and its producer
    ggml_context_ptr              anchor_ctx;
    ggml_backend_buffer_ptr       anchor_buf;
    uint32_t                      n_anchor_rows = 0;
    llama_shadow_anchor_source *  anchor_src    = nullptr;
    // staged release: the anchors to wait for right after chunk c is queued (its end is their first reader)
    std::vector<std::vector<int32_t>> anchor_wait_after_chunk;
    llama_pos                         anchor_pos_end = 0;
    llama_pos                         pos_offset     = 0;   // LLAMA_SHADOW_SLIDE: target position = shadow position + this

    // LLAMA_SHADOW_CPU=1 (0035, llama-shadow-cpu.h): the gpt-oss shadow runs in host memory with fused loops; no backend,
    // scheduler, graph or KV memory of this struct exists then, and eval / clear_kv / set_kv_borrow go to the runner
    std::unique_ptr<llama_shadow_cpu> cpu;

    bool prepare_anchor_waits(const llama_ubatch & ubatch) {
        anchor_pos_end = 0;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            anchor_pos_end = std::max(anchor_pos_end, ubatch.pos[i] + 1);
        }
        anchor_pos_end += pos_offset;   // the taps publish target positions
        const auto & ends = shadow_model->route_chunk_ends;
        anchor_wait_after_chunk.assign(chunk_rel.active ? ends.size() : 0, {});
        for (uint32_t j = 0; j < shadow_model->n_anchor; ++j) {
            const int32_t first = shadow_model->anchor_first_visit((int) j);
            bool staged = false;
            for (size_t c = 0; c < anchor_wait_after_chunk.size() && !staged; ++c) {
                if (ends[c] == first) {
                    anchor_wait_after_chunk[c].push_back((int32_t) j);
                    staged = true;
                }
            }
            if (!staged && !anchor_src->wait_anchor((int32_t) j, anchor_pos_end, backend_ptrs[0])) {
                LLAMA_LOG_ERROR("%s: anchor %u for positions < %d did not arrive\n", __func__, j, (int) anchor_pos_end);
                return false;
            }
        }
        return true;
    }

    // called on the eval thread once chunk c is queued (async) or released (blocking): the next segment reads these
    bool wait_stage_anchors(size_t c) {
        if (c >= anchor_wait_after_chunk.size()) {
            return true;
        }
        for (int32_t j : anchor_wait_after_chunk[c]) {
            if (!anchor_src->wait_anchor(j, anchor_pos_end, backend_ptrs[0])) {
                LLAMA_LOG_ERROR("%s: anchor %d for positions < %d did not arrive\n", __func__, j, (int) anchor_pos_end);
                return false;
            }
        }
        return true;
    }

    impl(const std::string & gguf_path, const llama_shadow_params & p) : params(p) {
        const char * cpu_env  = getenv("LLAMA_SHADOW_CPU");
        const bool   want_cpu = cpu_env && *cpu_env && *cpu_env != '0';
        if (want_cpu) {
            params.n_gpu_layers = 0;       // the weights stay in host memory (mapped); nothing is put on a device
            params.lean_graph   = false;
            params.fused_graph  = false;
        }
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = params.n_gpu_layers;
        mparams.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mparams.main_gpu     = params.main_gpu;
        mparams.load_mode    = LLAMA_LOAD_MODE_NONE;

        // LLAMA_SHADOW_CPU_EXPERTS=1 (measurement hook, plans/kvb_engine/SHADOW_VRAM.md): the shadow's own expert weights
        // (ffn_up_exps / ffn_down_exps and their biases, ~94% of a gptoss_shadow) stay in host memory and their ops run
        // on the CPU backend, as llama.cpp's --cpu-moe does for a target; everything else as n_gpu_layers says
        llama_model_tensor_buft_override cpu_exps[2] = { { nullptr, nullptr }, { nullptr, nullptr } };
        if (const char * v = getenv("LLAMA_SHADOW_CPU_EXPERTS"); v && *v && *v != '0') {
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (cpu_dev != nullptr) {
                cpu_exps[0] = { "\\.ffn_(up|down)_exps", ggml_backend_dev_buffer_type(cpu_dev) };
                mparams.tensor_buft_overrides = cpu_exps;
                LLAMA_LOG_INFO("llama_shadow: expert weights in host memory, computed on the CPU (LLAMA_SHADOW_CPU_EXPERTS)\n");
            }
        }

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

        if (want_cpu && model_raw->arch != LLM_ARCH_GPTOSS_SHADOW) {
            llama_model_free(model_raw);
            model_raw = nullptr;
            throw std::runtime_error("llama_shadow: LLAMA_SHADOW_CPU covers gptoss_shadow models only");
        }
        if (params.lean_graph || params.fused_graph) {
            precast_small_f16();
        }
        if (!want_cpu) {
            fold_kvb_norm();   // the runner folds the borrow's LayerNorm itself
        }
        if (params.fused_graph) {
            build_fused_weights();
        }
        static_cast<llama_model_inkling2_shadow *>(model_raw)->route_chunk_topk = params.topk_readback && params.topk_logits;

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

        if (want_cpu) {
            try {
                cpu = llama_shadow_cpu::create(*gptoss(), n_ctx, std::max(1, params.n_threads), params.type_k);
            } catch (...) {
                llama_model_free(model_raw);
                model_raw = nullptr;
                throw;
            }
            kv_type_k = kv_type_v = params.type_k == GGML_TYPE_F16 || params.type_k == GGML_TYPE_F32 ? params.type_k
                    : weight_type_of(model_raw) == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
            LLAMA_LOG_INFO("llama_shadow: CPU runner (LLAMA_SHADOW_CPU): %s; %.2f MiB of its own host memory, no VRAM\n",
                    cpu->describe().c_str(), cpu->host_bytes() / (1024.0 * 1024.0));
            return;
        }

        cvec   = std::make_unique<llama_adapter_cvec>();
        loras  = std::make_unique<llama_adapter_loras>();
        balloc = std::make_unique<llama_batch_allocr>(hparams.n_pos_per_embd(), false);

        // Own dedicated GPU backend (separate CUDA stream) + CPU backend
        for (const auto & dev : model_raw->devices) {
            if (params.n_gpu_layers <= 0) {
                break;
            }
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, params.backend_params.empty() ? nullptr : params.backend_params.c_str());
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

        // auto: F32 KV for an F32 shadow, else F16 (F16 weights, or a quantized GGUF such as llama-quantize Q8_0); the
        // embedding and the experts are checked, as an experts-only Q8_0 GGUF keeps its embedding F16 or F32
        const bool all_f32 = (!model_raw->tok_embd || model_raw->tok_embd->type == GGML_TYPE_F32) &&
                             weight_type_of(model_raw) == GGML_TYPE_F32;
        const ggml_type auto_kv_type = all_f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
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

        // Line A: the anchor store must exist before the graph is reserved (the graph reads it)
        if (shadow_model->reads_anchors()) {
            auto * sm = static_cast<llama_model_inkling2_shadow *>(model_raw);
            n_anchor_rows = std::max(params.anchor_rows, n_ctx);
            ggml_init_params ip = { ggml_tensor_overhead() * (sm->n_anchor + 1), nullptr, /*no_alloc =*/ true };
            anchor_ctx.reset(ggml_init(ip));
            sm->anchor_store.clear();
            for (uint32_t j = 0; j < sm->n_anchor; ++j) {
                ggml_tensor * t = ggml_new_tensor_2d(anchor_ctx.get(), GGML_TYPE_F32, sm->anchor_dim, n_anchor_rows);
                ggml_format_name(t, "anchor_store-%u", j);
                sm->anchor_store.push_back(t);
            }
            anchor_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(anchor_ctx.get(), backend_buft[0]));
            if (!anchor_buf) {
                throw std::runtime_error("llama_shadow: failed to allocate the anchor store");
            }
            ggml_backend_buffer_clear(anchor_buf.get(), 0);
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
        using event_new_t = ggml_backend_event_t (*)(ggml_backend_dev_t);
        event_new_t new_blocking = nullptr;
        if (params.blocking_events) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            new_blocking = reg ? (event_new_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_new_blocking") : nullptr;
            LLAMA_LOG_INFO("llama_shadow: chunk events: %s\n", new_blocking ? "blocking sync" : "default (no blocking-sync event on this backend)");
        }
        for (size_t c = 0; c < done.size(); ++c) {
            ggml_backend_event_t ev = new_blocking ? new_blocking(dev) : ggml_backend_event_new(dev);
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

    // KV-borrow (0028): fold each borrow LayerNorm's weight and bias into its query projection, once, into new tensors
    // beside the originals: Wq' = Wq diag(g), bq' = bq + Wq beta. The graph then runs norm -> Wq' -> + bq' (2 kernels
    // fewer per layer and token; the same function up to rounding: the products are rounded once more to Wq's type).
    // LLAMA_SHADOW_KVB_FOLD=0 keeps the unfolded graph (the parity reference).
    std::vector<ggml_context_ptr>        kvb_fold_ctxs;
    std::vector<ggml_backend_buffer_ptr> kvb_fold_bufs;
    int                                  kvb_folded = 0;

    void fold_kvb_norm() {
        if (model_raw->arch != LLM_ARCH_GPTOSS_SHADOW) {
            return;
        }
        auto * m = static_cast<llama_model_gptoss_shadow *>(model_raw);
        if (!m->has_kvb()) {
            return;
        }
        if (const char * v = getenv("LLAMA_SHADOW_KVB_FOLD"); v && *v && std::atoi(v) == 0) {
            LLAMA_LOG_INFO("llama_shadow: KV-borrow: LayerNorm fold off (LLAMA_SHADOW_KVB_FOLD=0)\n");
            return;
        }
        // readable: plain host memory, or a GPU device's buffer (which implements tensor_get). A CPU "extra" buffer type
        // (e.g. AMX, which packs F16 matmul weights and cannot give them back) is neither: then nothing is folded
        auto readable = [](const ggml_tensor * t) {
            if (!(t && t->buffer && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) && ggml_is_contiguous(t))) {
                return false;
            }
            if (ggml_backend_buffer_is_host(t->buffer)) {
                return true;
            }
            const ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
            return dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        };
        for (const auto & b : m->kvb) {
            if (!readable(b.norm) || !readable(b.norm_b) || !readable(b.wq) || !readable(b.bq) ||
                    b.wq->buffer != m->kvb[0].wq->buffer || b.wq->type != m->kvb[0].wq->type) {
                LLAMA_LOG_INFO("llama_shadow: KV-borrow: LayerNorm not folded (needs F16/F32 borrow weights in host or GPU memory)\n");
                return;
            }
        }
        const size_t n_layers = m->kvb.size();
        ggml_init_params ip = { ggml_tensor_overhead() * 2 * n_layers, nullptr, /*no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(ip));
        std::vector<std::pair<ggml_tensor *, ggml_tensor *>> made;
        for (size_t il = 0; il < n_layers; ++il) {
            const auto & b = m->kvb[il];
            ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), b.wq->type, b.wq->ne[0], b.wq->ne[1]);
            ggml_tensor * c = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, b.bq->ne[0]);
            ggml_format_name(w, "blk.%zu.kvb_q.weight.folded", il);
            ggml_format_name(c, "blk.%zu.kvb_q.bias.folded", il);
            made.emplace_back(w, c);
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(m->kvb[0].wq->buffer)));
        if (!buf) {
            LLAMA_LOG_WARN("llama_shadow: KV-borrow: could not allocate the folded projections; using the unfolded graph\n");
            return;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<ggml_fp16_t> h;
        auto read_f32 = [&](const ggml_tensor * t, std::vector<float> & out) {
            const int64_t n = ggml_nelements(t);
            out.resize(n);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
            } else {
                h.resize(n);
                ggml_backend_tensor_get(t, h.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(h.data(), out.data(), n);
            }
        };
        std::vector<float> wq, g, beta, bq;
        for (size_t il = 0; il < n_layers; ++il) {
            auto & b = m->kvb[il];
            read_f32(b.wq, wq);
            read_f32(b.norm, g);
            read_f32(b.norm_b, beta);
            read_f32(b.bq, bq);
            // a padded shadow (0033) stores Wq with zero columns past the norm's width: those stay zero
            const int64_t W = b.wq->ne[0], Q = b.wq->ne[1], Wn = (int64_t) g.size();
            GGML_ASSERT(Wn <= W && (int64_t) beta.size() == Wn && (int64_t) bq.size() == Q);
            for (int64_t j = 0; j < Q; ++j) {
                double acc = bq[j];
                float * row = wq.data() + j * W;
                for (int64_t i = 0; i < Wn; ++i) {
                    acc += (double) row[i] * (double) beta[i];
                    row[i] = (float) ((double) row[i] * (double) g[i]);
                }
                bq[j] = (float) acc;
            }
            if (b.wq->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(made[il].first, wq.data(), 0, wq.size() * sizeof(float));
            } else {
                h.resize(wq.size());
                ggml_fp32_to_fp16_row(wq.data(), h.data(), (int64_t) wq.size());
                ggml_backend_tensor_set(made[il].first, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
            }
            ggml_backend_tensor_set(made[il].second, bq.data(), 0, bq.size() * sizeof(float));
        }
        for (size_t il = 0; il < n_layers; ++il) {
            m->kvb[il].wq_fold = made[il].first;
            m->kvb[il].bq_fold = made[il].second;
        }
        kvb_fold_ctxs.push_back(std::move(ctx));
        kvb_fold_bufs.push_back(std::move(buf));
        kvb_folded = (int) n_layers;
        LLAMA_LOG_INFO("llama_shadow: KV-borrow: LayerNorm folded into the query projection at %zu layers (2 kernels fewer per layer; LLAMA_SHADOW_KVB_FOLD=0 to keep it apart)\n",
                n_layers);
    }

    // Fused graph weights (params.fused_graph): stacked copies made once on the weights' buffer type. Q/K/V projections
    // become one [W, W, 3] tensor per physical layer; each loop layer's four message gates one [2W, R, 4] down projection
    // and one [R, 2W, 4] forget/gain projection whose forget rows are negated (tanh is odd, so the graph gets -tanh(F)
    // directly); the loop layers' message queries one F32 [W, 4 * depth] tensor. Constant I32 id columns select the
    // gates for MUL_MAT_ID. Any unsupported weight type leaves the model unfused (with a warning).
    void build_fused_weights() {
        auto * m = static_cast<llama_model_inkling2_shadow *>(model_raw);
        const int64_t W = m->hparams.n_embd;
        const int64_t R = m->gate_rank;
        const int     depth = (int) (m->core_end - m->core_start);
        const int     NC = llama_model_inkling2::LOOP_CTRL_COUNT;
        auto plain = [](const ggml_tensor * t) {
            return t && t->buffer && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_Q8_0) &&
                   ggml_is_contiguous(t);
        };
        const ggml_tensor * wq0 = m->layers[0].wq;
        bool ok = plain(wq0) && (int) m->loop_layers.size() == depth;
        for (int il = 0; ok && il < m->n_layer_phys(); ++il) {
            const auto & l = m->layers[il];
            ok = plain(l.wq) && plain(l.wk) && plain(l.wv) && l.wq->type == wq0->type && l.wk->type == wq0->type &&
                 l.wv->type == wq0->type && l.wq->buffer == wq0->buffer && l.wk->buffer == wq0->buffer && l.wv->buffer == wq0->buffer;
        }
        for (int li = 0; ok && li < depth; ++li) {
            const auto & ll = m->loop_layers[li];
            for (int c = 0; ok && c < NC; ++c) {
                // every loop layer's gates share layer 0's types (the stacks are allocated with them), and the message
                // queries are F16 / F32 (they are converted, not copied)
                ok = plain(ll.ctrl_down[c]) && plain(ll.ctrl_gain[c]) && plain(ll.ctrl_forget[c]) &&
                     ll.ctrl_down[c]->type == m->loop_layers[0].ctrl_down[0]->type &&
                     ll.ctrl_gain[c]->type == m->loop_layers[0].ctrl_forget[0]->type &&
                     ll.ctrl_forget[c]->type == m->loop_layers[0].ctrl_forget[0]->type &&
                     ll.msg_query && ll.msg_query->buffer && ggml_is_contiguous(ll.msg_query) &&
                     (ll.msg_query->type == GGML_TYPE_F16 || ll.msg_query->type == GGML_TYPE_F32);
            }
        }
        if (!ok) {
            LLAMA_LOG_WARN("llama_shadow: fused graph needs contiguous F16/F32/Q8_0 projection and gate weights; using the unfused graph\n");
            return;
        }
        const ggml_type tdown = m->loop_layers[0].ctrl_down[0]->type;
        const ggml_type tfg   = m->loop_layers[0].ctrl_forget[0]->type;
        const int64_t   n_ids = m->hparams.n_ctx_train;

        const size_t n_tensors = (size_t) m->n_layer_phys() + 2 * (size_t) depth + 3;
        ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(ip));
        llama_model_inkling2_shadow::fused_tensors f;
        for (int il = 0; il < m->n_layer_phys(); ++il) {
            f.wqkv.push_back(ggml_new_tensor_3d(ctx.get(), wq0->type, W, W, 3));
            ggml_format_name(f.wqkv.back(), "blk.%d.attn_qkv_stack", il);
        }
        for (int li = 0; li < depth; ++li) {
            f.gate_down.push_back(ggml_new_tensor_3d(ctx.get(), tdown, 2 * W, R, NC));
            ggml_format_name(f.gate_down.back(), "blk.%d.loop_gate_down_stack", (int) m->core_start + li);
            f.gate_fg.push_back(ggml_new_tensor_3d(ctx.get(), tfg, R, 2 * W, NC));
            ggml_format_name(f.gate_fg.back(), "blk.%d.loop_gate_fg_stack", (int) m->core_start + li);
        }
        f.msg_query = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, W, (int64_t) NC * depth);
        ggml_set_name(f.msg_query, "loop_msg_query_stack");
        f.ids_qkv = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 3, n_ids);
        ggml_set_name(f.ids_qkv, "loop_gate_ids_qkv");
        f.ids_ffn = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_ids);
        ggml_set_name(f.ids_ffn, "loop_gate_ids_ffn");
        f.n_ids = n_ids;

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_buffer_get_type(wq0->buffer)));
        if (!buf) {
            LLAMA_LOG_WARN("llama_shadow: could not allocate the fused graph weights; using the unfused graph\n");
            return;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<uint8_t> bytes;
        auto put = [&](ggml_tensor * dst, size_t off, const ggml_tensor * src, bool negate) {
            GGML_ASSERT(src->type == dst->type && off + ggml_nbytes(src) <= ggml_nbytes(dst));
            const size_t n = ggml_nbytes(src);
            bytes.resize(n);
            ggml_backend_tensor_get(src, bytes.data(), 0, n);
            if (negate) {   // exact sign flip
                if (src->type == GGML_TYPE_F16) {
                    auto * h = reinterpret_cast<uint16_t *>(bytes.data());
                    for (size_t i = 0; i < n / 2; ++i) h[i] ^= 0x8000u;
                } else if (src->type == GGML_TYPE_Q8_0) {   // each block is (F16 scale, 32 x int8): flip the scale's sign
                    const size_t bs = ggml_type_size(GGML_TYPE_Q8_0);
                    for (size_t b = 0; b + bs <= n; b += bs) {
                        bytes[b + 1] ^= 0x80u;   // the little-endian F16 scale's sign bit
                    }
                } else {
                    auto * x = reinterpret_cast<float *>(bytes.data());
                    for (size_t i = 0; i < n / 4; ++i) x[i] = -x[i];
                }
            }
            ggml_backend_tensor_set(dst, bytes.data(), off, n);
        };
        for (int il = 0; il < m->n_layer_phys(); ++il) {
            const auto & l = m->layers[il];
            const size_t s = ggml_nbytes(l.wq);
            put(f.wqkv[il], 0, l.wq, false);
            put(f.wqkv[il], s, l.wk, false);
            put(f.wqkv[il], 2 * s, l.wv, false);
        }
        std::vector<float> q((size_t) W * NC * depth);
        for (int li = 0; li < depth; ++li) {
            const auto & ll = m->loop_layers[li];
            size_t off_d = 0, off_fg = 0;
            for (int c = 0; c < NC; ++c) {
                put(f.gate_down[li], off_d, ll.ctrl_down[c], false);
                off_d += ggml_nbytes(ll.ctrl_down[c]);
                put(f.gate_fg[li], off_fg, ll.ctrl_forget[c], true);   // output rows [0, W): -forget
                off_fg += ggml_nbytes(ll.ctrl_forget[c]);
                put(f.gate_fg[li], off_fg, ll.ctrl_gain[c], false);    // output rows [W, 2W): gain
                off_fg += ggml_nbytes(ll.ctrl_gain[c]);
            }
            const ggml_tensor * mq = ll.msg_query;   // [W, 4]
            const size_t n = (size_t) W * NC;
            if (mq->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(mq, q.data() + (size_t) li * n, 0, n * sizeof(float));
            } else {
                std::vector<ggml_fp16_t> h(n);
                ggml_backend_tensor_get(mq, h.data(), 0, n * sizeof(ggml_fp16_t));
                ggml_fp16_to_fp32_row(h.data(), q.data() + (size_t) li * n, (int64_t) n);
            }
        }
        ggml_backend_tensor_set(f.msg_query, q.data(), 0, q.size() * sizeof(float));
        std::vector<int32_t> ids((size_t) 3 * n_ids);
        for (int64_t t = 0; t < n_ids; ++t) {
            ids[3 * t + 0] = llama_model_inkling2::LOOP_CTRL_Q;
            ids[3 * t + 1] = llama_model_inkling2::LOOP_CTRL_K;
            ids[3 * t + 2] = llama_model_inkling2::LOOP_CTRL_V;
        }
        ggml_backend_tensor_set(f.ids_qkv, ids.data(), 0, ids.size() * sizeof(int32_t));
        ids.assign((size_t) n_ids, llama_model_inkling2::LOOP_CTRL_FFN);
        ggml_backend_tensor_set(f.ids_ffn, ids.data(), 0, ids.size() * sizeof(int32_t));

        m->fused = f;
        precast_ctxs.push_back(std::move(ctx));
        precast_bufs.push_back(std::move(buf));
        LLAMA_LOG_INFO("llama_shadow: fused graph weights: %d stacked q/k/v, %d stacked gate pairs, %lld message queries\n",
                m->n_layer_phys(), depth, (long long) (NC * depth));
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
        if (params.topk_logits && shadow_model->route_chunk_topk) {
            std::memcpy(out.topk_logits.data() + b, chunk_stage_logits + b, n * sizeof(float));
        } else if (params.topk_logits) {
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
                if (self->params.topk_logits && self->shadow_model->route_chunk_topk) {
                    ggml_backend_tensor_get_async(be, self->gf_res->get_route_chunk_topk()[c], self->chunk_stage_logits + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(float));
                } else if (self->params.topk_logits) {
                    ggml_backend_tensor_get_async(be, self->gf_res->get_route_chunk_logits()[c], self->chunk_stage_logits + (size_t) v0 * ne, 0, (size_t) nv * ne * sizeof(float));
                }
                ggml_backend_event_record(self->chunk_events[c], be);
                {
                    std::lock_guard<std::mutex> lk(self->rel_mtx);
                    self->rel_recorded = c + 1;
                }
                self->rel_cv.notify_all();
                // the releaser hands chunk c over meanwhile; a failed anchor stops the step (the eval then fails)
                return self->wait_stage_anchors(c);
            }
            ggml_backend_tensor_get(self->gf_res->get_route_chunk_ids()[c],    out.ids.data()    + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(int32_t));
            ggml_backend_tensor_get(self->gf_res->get_route_chunk_scores()[c], out.scores.data() + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(float));
            if (self->params.topk_logits && self->shadow_model->route_chunk_topk) {
                ggml_backend_tensor_get(self->gf_res->get_route_chunk_topk()[c], out.topk_logits.data() + (size_t) v0 * k, 0, (size_t) nv * k * sizeof(float));
            } else if (self->params.topk_logits) {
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
            if (!self->wait_stage_anchors(c)) {
                return false;
            }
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
        if (cpu) {
            if (const auto * g = gptoss(); g->has_kvb()) {
                auto * link = const_cast<llama_kvb_link *>(g->kvb_link);
                if (link == nullptr || link->caches.empty()) {
                    LLAMA_LOG_ERROR("%s: a KV-borrow shadow was evaluated without a linked target KV cache\n", __func__);
                    return false;
                }
                link->pos_offset = pos_offset;
            }
            llama_shadow_cpu::eval_opts o;
            o.keep_full_outputs = params.keep_full_outputs;
            o.topk_logits       = params.topk_logits;
            o.chunk_ends        = &shadow_model->route_chunk_ends;
            o.on_chunk          = on_chunk;
            const bool ok = cpu->eval(tokens, pos, n_tokens, out, o);
            prof.compute_us = ggml_time_us() - t_start;
            return ok;
        }
        if (const auto * g = gptoss(); g && g->has_kvb()) {
            // KV-borrow (0028): the caller's snapshot of the target cache must be in place for this eval
            auto * link = const_cast<llama_kvb_link *>(g->kvb_link);
            if (link == nullptr || link->caches.empty()) {
                LLAMA_LOG_ERROR("%s: a KV-borrow shadow was evaluated without a linked target KV cache\n", __func__);
                return false;
            }
            for (const auto & L : link->layers) {
                if (L.cache < 0 || (size_t) L.cache >= link->caches.size() || link->caches[L.cache].n_kv == 0 ||
                        link->caches[L.cache].n_kv > L.kv_size || link->caches[L.cache].cell_pos.size() != link->caches[L.cache].n_kv) {
                    LLAMA_LOG_ERROR("%s: KV-borrow snapshot does not match the linked cache\n", __func__);
                    return false;
                }
            }
            link->pos_offset = pos_offset;
        }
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
                if (const auto * g = gptoss(); g && g->has_kvb() && kvb_graphs_logged < 4) {
                    // the borrow's ops must run on the shadow's own backend, reading the target's cache in place
                    kvb_graphs_logged++;
                    LLAMA_LOG_INFO("llama_shadow: KV-borrow graph: n_tokens = %u, nodes = %d, splits = %d, copies = %d\n",
                            ubatch.n_tokens, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(sched.get()),
                            ggml_backend_sched_get_n_copies(sched.get()));
                }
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

            // Line A: anchors whose first reader starts a chunk are waited for inside the chunk callback, right after
            // the chunk before it is queued (staged release); every other anchor before the step starts
            if (shadow_model->reads_anchors() && anchor_src != nullptr && !prepare_anchor_waits(ubatch)) {
                return false;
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
        if (cpu) {
            cpu->clear_kv();
        }
        if (memory) {
            memory->clear(true);
        }
        gf_active = false;
    }

    const llama_model_gptoss_shadow * gptoss() const {
        return model_raw && model_raw->arch == LLM_ARCH_GPTOSS_SHADOW
            ? static_cast<const llama_model_gptoss_shadow *>(model_raw) : nullptr;
    }

    void set_kv_borrow(llama_kvb_link * link) {
        const auto * g = gptoss();
        if (g == nullptr || !g->has_kvb()) {
            return;
        }
        if (cpu) {
            std::string err;
            if (!cpu->set_kv_borrow(link, err)) {
                throw std::runtime_error("llama_shadow: CPU runner: " + err);
            }
        }
        g->kvb_link = link;
        gf_active = false;   // the graph holds views of the linked cache
    }

    // LLAMA_SHADOW_SLIDE (0018): positions passed to eval are shadow positions; the anchor store keeps target rows, so
    // the graph reads row (position + offset) and the anchor waits are for target positions. Call with the KV cleared.
    bool set_pos_offset(llama_pos off) {
        if (cpu) {
            // the runner keeps its own K/V by shadow position; a KV-borrow shadow cannot slide (the controller refuses)
            pos_offset = off;
            return off >= 0;
        }
        if (off < 0 || (uint32_t) off + cparams.n_ctx > n_anchor_rows) {
            LLAMA_LOG_ERROR("%s: offset %d + context %u exceeds the anchor store's %u rows\n", __func__, (int) off,
                    cparams.n_ctx, n_anchor_rows);
            return false;
        }
        pos_offset = off;
        if (shadow_model) {
            shadow_model->anchor_row_offset = (int32_t) off;
        }
        gf_active = false;   // the store view's offset is part of the graph
        return true;
    }

    ggml_tensor * store(int32_t j) const {
        if (!shadow_model->reads_anchors() || j < 0 || j >= (int32_t) shadow_model->anchor_store.size()) {
            return nullptr;
        }
        return shadow_model->anchor_store[j];
    }

    bool rows_ok(int32_t j, llama_pos pos0, int32_t n) const {
        return store(j) != nullptr && n > 0 && pos0 >= 0 && (uint32_t) pos0 + (uint32_t) n <= n_anchor_rows;
    }

    // z = ((x - mean) / std) @ basis, as inkling/shadow/data.py Projection and record_trace.py --anchors proj
    ggml_tensor * build_projection(ggml_context * ctx, ggml_tensor * x, int32_t j) const {
        const auto & a = shadow_model->anchors.at(j);
        GGML_ASSERT(a.basis_t && x->ne[0] == a.mean->ne[0]);
        ggml_tensor * xn = ggml_div(ctx, ggml_sub(ctx, x, a.mean), a.std);
        ggml_tensor * z  = ggml_mul_mat(ctx, a.basis_t, xn);
        ggml_prec_set_acc(z, GGML_PREC_F32);
        return z;
    }

    bool project_host(int32_t j, llama_pos pos0, int32_t n, const float * x) {
        if (!rows_ok(j, pos0, n) || shadow_model->anchor_width == 0 || x == nullptr) {
            return false;
        }
        ggml_backend_t backend = backend_ptrs[0];
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, /*no_alloc =*/ true };
        ggml_context_ptr ctx(ggml_init(ip));
        ggml_tensor * xt   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, shadow_model->anchor_width, n);
        ggml_tensor * rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
        ggml_set_input(xt);
        ggml_set_input(rows);
        ggml_tensor * outp = ggml_set_rows(ctx.get(), store(j), build_projection(ctx.get(), xt, j), rows);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, outp);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        bool ok = ggml_gallocr_alloc_graph(ga, gf);
        if (ok) {
            std::vector<int32_t> r(n);
            for (int32_t i = 0; i < n; ++i) {
                r[i] = pos0 + i;
            }
            ggml_backend_tensor_set(xt, x, 0, (size_t) n * shadow_model->anchor_width * sizeof(float));
            ggml_backend_tensor_set(rows, r.data(), 0, r.size() * sizeof(int32_t));
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        }
        ggml_gallocr_free(ga);
        return ok;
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
    if (s == "coarse") {
        // the fewest chunks that still start every anchored pass right after its anchors: anchored shadow 6,18,30,48
        // (pass 3 released with the coda); token-only 6,42,48 (prelude, the three loop passes, coda)
        if (reads_anchors()) {
            for (int32_t j = 0; j < n_anchor(); ++j) {
                const int32_t f = anchor_first_visit(j);
                if (std::find(ends.begin(), ends.end(), f) == ends.end()) {
                    ends.push_back(f);
                }
            }
        } else {
            ends.push_back((int32_t) core_start());
            ends.push_back((int32_t) core_start() + (int32_t) (pimpl->shadow_model->n_passes * (core_end() - core_start())));
        }
        std::sort(ends.begin(), ends.end());
        ends.push_back(nv);
        return ends;
    }
    if (s == "early" || s.rfind("early:", 0) == 0) {
        // engine_ideas IDEAS.md idea 1: the pass ends plus one early split N visits (default 3) after each pass start, so
        // the first visits after an anchor release without waiting for the whole pass: anchored UA-288 6,9,18,21,30,33,42,48
        int32_t off = 3;
        if (s.size() > 6) {
            char * endp = nullptr;
            off = (int32_t) std::strtol(s.c_str() + 6, &endp, 10);
            if (*endp != '\0' || off < 1) {
                throw std::runtime_error("bad chunk spec '" + s + "': expected early or early:N with N >= 1");
            }
        }
        ends = chunk_ends_from_spec("pass");
        const auto & phys = schedule_phys();
        std::vector<int32_t> extra;
        for (int32_t v = 1; v < nv; ++v) {
            if (phys[v] == core_start() && phys[v - 1] != core_start()) {   // a pass starts at v
                const auto next = std::upper_bound(ends.begin(), ends.end(), v);
                if (next != ends.end() && v + off < *next) {
                    extra.push_back(v + off);
                }
            }
        }
        ends.insert(ends.end(), extra.begin(), extra.end());
        std::sort(ends.begin(), ends.end());
        return ends;
    }
    auto to_int = [&](const std::string & x) {
        char * endp = nullptr;
        const long n = std::strtol(x.c_str(), &endp, 10);
        if (x.empty() || *endp != '\0') {
            throw std::runtime_error("bad chunk spec '" + s + "': expected off, pass, coarse, early[:N], a chunk count or a list of chunk ends");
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
bool llama_shadow::set_pos_offset(llama_pos off) { return pimpl->set_pos_offset(off); }
int32_t llama_shadow::kvb_kv_heads() const { const auto * g = pimpl->gptoss(); return g ? (int32_t) g->kvb_kv_heads : 0; }
int32_t llama_shadow::kvb_head_dim() const { const auto * g = pimpl->gptoss(); return g ? (int32_t) g->kvb_head_dim : 0; }
int32_t llama_shadow::kvb_queries()  const { const auto * g = pimpl->gptoss(); return g ? (int32_t) g->kvb_r        : 0; }
int32_t llama_shadow::kvb_window()   const { const auto * g = pimpl->gptoss(); return g ? (int32_t) g->kvb_window   : 0; }
bool llama_shadow::kvb_sliding(int32_t il) const {
    const auto * g = pimpl->gptoss();
    return g && il >= 0 && (size_t) il < g->kvb_sliding.size() && g->kvb_sliding[il] != 0;
}
void llama_shadow::set_kv_borrow(llama_kvb_link * link) { pimpl->set_kv_borrow(link); }
bool llama_shadow::kvb_mirror(const std::vector<llama_kvb_cache_state> & caches, llama_pos p_end) {
    const auto * g = pimpl->gptoss();
    return pimpl->cpu && g && g->has_kvb() && pimpl->pos_offset == 0 && pimpl->cpu->mirror(caches, p_end);
}
llama_pos llama_shadow::pos_offset() const { return pimpl->pos_offset; }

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
// the logged weight type: the experts' (most of the bytes; an experts-only Q8_0 GGUF reports q8_0), else the embedding's
ggml_type llama_shadow::weight_type()     const { return weight_type_of(pimpl->model_raw); }
ggml_type llama_shadow::kv_type_k()       const { return pimpl->kv_type_k; }
ggml_type llama_shadow::kv_type_v()       const { return pimpl->kv_type_v; }
bool      llama_shadow::uses_pinned_staging() const { return pimpl->staging_pinned; }

const std::string & llama_shadow::line()          const { return pimpl->shadow_model->line; }
const std::string & llama_shadow::stage()         const { return pimpl->shadow_model->stage; }
const std::string & llama_shadow::anchor_inject() const { return pimpl->shadow_model->anchor_inject; }
bool     llama_shadow::anchor_zeros()  const { return pimpl->shadow_model->anchor_zeros; }
bool     llama_shadow::reads_anchors() const { return pimpl->shadow_model->reads_anchors(); }
int32_t  llama_shadow::n_anchor()      const { return (int32_t) pimpl->shadow_model->n_anchor; }
int32_t  llama_shadow::anchor_dim()    const { return (int32_t) pimpl->shadow_model->anchor_dim; }
int32_t  llama_shadow::anchor_width()  const { return (int32_t) pimpl->shadow_model->anchor_width; }
uint32_t llama_shadow::anchor_rows()   const { return pimpl->n_anchor_rows; }
int32_t  llama_shadow::anchor_tap_visit(int32_t j)   const { return pimpl->shadow_model->anchor_tap_visit(j); }
int32_t  llama_shadow::anchor_first_visit(int32_t j) const { return pimpl->shadow_model->anchor_first_visit(j); }
ggml_tensor * llama_shadow::anchor_store(int32_t j) const { return pimpl->store(j); }
ggml_backend_t llama_shadow::compute_backend() const { return pimpl->backend_ptrs.empty() ? nullptr : pimpl->backend_ptrs[0]; }
bool llama_shadow::on_cpu_runner() const { return pimpl->cpu != nullptr; }
std::string llama_shadow::cpu_runner_summary() const {
    if (!pimpl->cpu) {
        return "";
    }
    const auto c = pimpl->cpu->stats();
    const double ne = c.evals ? 1000.0 * (double) c.evals : 1.0;
    return format("evals = %llu (%.3f ms each: q/k/v %.3f, attention %.3f, borrow %.3f, router %.3f, experts %.3f; first forecast after %.3f ms), "
                  "K/V readback = %llu calls, %llu rows, %.2f MiB, %.3f ms per call (on the target's thread: %llu calls, %llu rows, %.2f ms in all), "
                  "prefill = %llu tokens in %.2f ms, own host memory = %.2f MiB; %s",
            (unsigned long long) c.evals, c.evals ? c.eval_us / 1000.0 / c.evals : 0.0,
            c.phase_us[0] / ne, c.phase_us[1] / ne, c.phase_us[2] / ne, c.phase_us[3] / ne, c.phase_us[4] / ne,
            c.evals ? c.first_us / 1000.0 / c.evals : 0.0,
            (unsigned long long) c.mirror_calls, (unsigned long long) c.mirror_rows, c.mirror_bytes / (1024.0 * 1024.0),
            c.mirror_calls ? c.mirror_us / 1000.0 / c.mirror_calls : 0.0,
            (unsigned long long) c.premirror_calls, (unsigned long long) c.premirror_rows, c.premirror_us / 1000.0,
            (unsigned long long) c.prefill_tok, c.prefill_us / 1000.0, pimpl->cpu->host_bytes() / (1024.0 * 1024.0),
            pimpl->cpu->describe().c_str());
}
void llama_shadow::set_anchor_source(llama_shadow_anchor_source * source) { pimpl->anchor_src = source; }

ggml_tensor * llama_shadow::build_anchor_projection(ggml_context * ctx, ggml_tensor * x, int32_t j) const {
    return pimpl->build_projection(ctx, x, j);
}

bool llama_shadow::set_anchors(int32_t j, llama_pos pos0, int32_t n, const float * z) {
    if (!pimpl->rows_ok(j, pos0, n) || z == nullptr) {
        return false;
    }
    ggml_tensor * t = pimpl->store(j);
    ggml_backend_tensor_set(t, z, (size_t) pos0 * t->nb[1], (size_t) n * t->nb[1]);
    return true;
}

bool llama_shadow::get_anchors(int32_t j, llama_pos pos0, int32_t n, float * z) const {
    if (!pimpl->rows_ok(j, pos0, n) || z == nullptr) {
        return false;
    }
    const ggml_tensor * t = pimpl->store(j);
    ggml_backend_tensor_get(t, z, (size_t) pos0 * t->nb[1], (size_t) n * t->nb[1]);
    return true;
}

bool llama_shadow::project_anchors(int32_t j, llama_pos pos0, int32_t n, const float * x) {
    return pimpl->project_host(j, pos0, n, x);
}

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
