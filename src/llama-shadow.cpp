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
#include <cstring>
#include <stdexcept>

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
        if (model_raw->arch != LLM_ARCH_INKLING2_SHADOW) {
            const std::string got = model_raw->arch_name();
            llama_model_free(model_raw);
            model_raw = nullptr;
            throw std::runtime_error("llama_shadow: expected inkling2_shadow architecture, got " + got);
        }
        shadow_model = static_cast<const llama_model_inkling2_shadow *>(model_raw);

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
        for (auto & b : backends) {
            if (b) {
                ggml_backend_synchronize(b.get());
            }
        }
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

    bool eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out) {
        if (n_tokens <= 0 || tokens == nullptr || pos == nullptr) {
            return false;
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

                ggml_cgraph * gf = model_raw->build_graph(gparams);
                if (!gf || !ggml_backend_sched_alloc_graph(sched.get(), gf)) {
                    LLAMA_LOG_ERROR("%s: failed to build or allocate shadow graph\n", __func__);
                    return false;
                }
                gf_active = true;
            }

            gf_res->set_inputs(&ubatch);

            const ggml_status status = ggml_backend_sched_graph_compute(sched.get(), gf_res->get_gf());
            if (status != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: shadow graph compute failed (status=%d)\n", __func__, (int) status);
                return false;
            }

            const int32_t nt = (int32_t) ubatch.n_tokens;
            const size_t n_k = (size_t) nt * n_vis * n_used;
            const size_t n_e = (size_t) nt * n_vis * n_exp;

            if (nt == 1 && staging_ptr != nullptr) {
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
            if (params.topk_logits) {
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
