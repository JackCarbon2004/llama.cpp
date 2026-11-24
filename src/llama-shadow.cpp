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

#include <algorithm>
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
            staging_bytes = ids_b + scr_b;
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
