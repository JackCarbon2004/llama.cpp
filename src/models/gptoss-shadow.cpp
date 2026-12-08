#include "models.h"

#include "../llama-impl.h"
#include "../llama-kvb.h"

#include <array>
#include <cmath>
#include <stdexcept>

// Route-only gpt-oss shadow (research code: gptoss/shadow.py, exported by llamacpp/gptoss_shadow_gguf.py).
// A plain pre-LayerNorm causal transformer with the target's depth, expert count and top-k: learned absolute positions,
// multi-head attention without biases and without RoPE, and per layer its own tiny MoE (router without bias, experts
// width -> width -> width with biases, exact GELU, softmax over the top-k router logits). Layer l's router logits are the
// forecast for target layer l, so the visit schedule is the identity and there is no loop (core_start = core_end = L).

void llama_model_gptoss_shadow::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_SHADOW_SCHEMA_VERSION, schema_version);
    if (schema_version != 1) {
        throw std::runtime_error(format("gptoss_shadow: unsupported schema_version %u (expected 1)", schema_version));
    }
    ml.get_key(LLM_KV_VOCAB_SIZE,               n_vocab);
    ml.get_key(LLM_KV_SHADOW_LINE,              line);
    ml.get_key(LLM_KV_SHADOW_CHECKPOINT_SHA256, checkpoint_sha256, false);
    ml.get_key(LLM_KV_SHADOW_TARGET_TOKENIZER,  target_tokenizer,  false);
    if (line != "U") {
        throw std::runtime_error(format("gptoss_shadow: token-only loader supports line U, got '%s'", line.c_str()));
    }

    n_phys = hparams.n_layer();
    if (!n_vocab || !hparams.n_ctx_train || !hparams.n_embd || n_phys <= 0 ||
        !hparams.n_head(0) || hparams.n_embd % hparams.n_head(0) != 0 ||
        !hparams.n_expert || !hparams.n_expert_used(0) || hparams.n_expert_used(0) > hparams.n_expert ||
        hparams.n_layer_nextn != 0) {
        throw std::runtime_error(format(
                "gptoss_shadow: invalid hparams (vocab=%u, ctx=%u, embd=%u, head=%u, layers=%d, experts=%u/%u)",
                n_vocab, hparams.n_ctx_train, hparams.n_embd, hparams.n_head(0), n_phys,
                hparams.n_expert_used(0), hparams.n_expert));
    }

    // no loop: one pass over the physical layers, visit v = layer v = target cache slot v
    core_start = (uint32_t) n_phys;
    core_end   = (uint32_t) n_phys;
    n_passes   = 1;
    gate_rank  = 0;
    anchor_dim = 0;
    schedule_phys.resize(n_phys);
    schedule_pass.assign(n_phys, 0);
    schedule_target_slot.resize(n_phys);
    for (int i = 0; i < n_phys; ++i) {
        schedule_phys[i]        = (uint32_t) i;
        schedule_target_slot[i] = (uint32_t) i;
    }

    uint32_t n_ff_exp = hparams.n_embd;
    if (const ggml_tensor * up0 = ml.get_tensor_meta("blk.0.ffn_up_exps.weight")) {
        n_ff_exp = (uint32_t) up0->ne[1];
    }
    // padded input width (0033): a GGUF exported with --pad-to stores every matrix that reads the residual stream with
    // zero columns from n_embd up to n_in (and the expert hidden width padded the same way), so block quantizations
    // (Q8_0 / Q4_0: rows of 32) fit a width such as 360; the graph pads the activations to match. Unpadded: n_in = n_embd
    if (const ggml_tensor * q0 = ml.get_tensor_meta("blk.0.attn_q.weight")) {
        const int64_t n_in = q0->ne[0];
        if (n_in < (int64_t) hparams.n_embd || n_in >= (int64_t) hparams.n_embd + 256 || n_ff_exp < hparams.n_embd) {
            throw std::runtime_error(format("gptoss_shadow: invalid padded width %lld (n_embd %u, expert hidden %u)",
                    (long long) n_in, hparams.n_embd, n_ff_exp));
        }
    }
    for (int i = 0; i < n_phys; ++i) {
        hparams.n_ff_exp_arr[i] = n_ff_exp;
    }

    hparams.f_norm_eps        = 1e-5f;   // PyTorch nn.LayerNorm default
    hparams.swa_type          = LLAMA_SWA_TYPE_NONE;
    hparams.causal_attn       = true;
    hparams.expert_router_f32 = true;
    hparams.rope_pattern.fill(false);
    hparams.n_rot_full        = 0;
    hparams.n_rot_swa         = 0;

    // KV-borrow (0028): present only in GGUFs exported from a --kv-borrow checkpoint (gptoss_shadow.kv_borrow.*)
    uint32_t kvh = 0;
    if (ml.get_key(LLM_KV_SHADOW_KVB_KV_HEADS, kvh, false) && kvh > 0) {
        kvb_kv_heads = kvh;
        ml.get_key(LLM_KV_SHADOW_KVB_HEAD_DIM, kvb_head_dim);
        ml.get_key(LLM_KV_SHADOW_KVB_QUERIES,  kvb_r);
        ml.get_key(LLM_KV_SHADOW_KVB_WINDOW,   kvb_window);
        ml.get_arr(LLM_KV_SHADOW_KVB_SLIDING,  kvb_sliding);
        if (!kvb_head_dim || !kvb_r || (int) kvb_sliding.size() != n_phys) {
            throw std::runtime_error(format("gptoss_shadow: invalid kv_borrow hparams (heads=%u, dim=%u, r=%u, sliding=%zu, layers=%d)",
                    kvb_kv_heads, kvb_head_dim, kvb_r, kvb_sliding.size(), n_phys));
        }
        for (uint32_t sl : kvb_sliding) {
            if (sl > 1 || (sl == 1 && kvb_window == 0)) {
                throw std::runtime_error("gptoss_shadow: kv_borrow.sliding must be 0/1, and a sliding layer needs a window");
            }
        }
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_gptoss_shadow::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    // input width of the matrices that read the residual stream: n_embd, or the padded width (0033)
    int64_t n_in = n_embd;
    if (const ggml_tensor * q0 = ml.get_tensor_meta("blk.0.attn_q.weight")) {
        n_in = q0->ne[0];
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, (int64_t) n_vocab}, 0);
    pos_embd = create_tensor(tn(LLM_TENSOR_POS_EMBD,   "weight"), {n_embd, n_ctx_train},       0);

    for (int i = 0; i < n_phys; ++i) {
        auto & layer = layers[i];
        const int64_t n_ff_exp = hparams.n_ff_exp(i);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_in, n_embd}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_in, n_embd}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_in, n_embd}, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_in, n_embd}, 0);

        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.attn_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "bias",   i), {n_embd}, 0);
        layer.ffn_norm    = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);
        layer.ffn_norm_b  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "bias",   i), {n_embd}, 0);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_in, n_expert},             0);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_in, n_ff_exp, n_expert},   0);
        layer.ffn_up_exps_b   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "bias",   i), {n_ff_exp, n_expert},         0);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
        layer.ffn_down_exps_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "bias",   i), {n_embd, n_expert},           0);
    }

    if (has_kvb()) {
        const int64_t n_q = (int64_t) kvb_kv_heads * kvb_r * kvb_head_dim;
        kvb.resize(n_phys);
        for (int i = 0; i < n_phys; ++i) {
            auto & b = kvb[i];
            b.norm   = create_tensor(tn(LLM_TENSOR_KVB_NORM,  "weight", i), {n_embd},      0);
            b.norm_b = create_tensor(tn(LLM_TENSOR_KVB_NORM,  "bias",   i), {n_embd},      0);
            b.wq     = create_tensor(tn(LLM_TENSOR_KVB_Q,     "weight", i), {n_in, n_q},   0);
            b.bq     = create_tensor(tn(LLM_TENSOR_KVB_Q,     "bias",   i), {n_q},         0);
            b.wo     = create_tensor(tn(LLM_TENSOR_KVB_OUT,   "weight", i), {n_q, n_embd}, 0);
            b.bo     = create_tensor(tn(LLM_TENSOR_KVB_OUT,   "bias",   i), {n_embd},      0);
            b.sinks  = create_tensor(tn(LLM_TENSOR_KVB_SINKS,             i), {(int64_t) kvb_kv_heads * kvb_r}, 0);
        }
    }
}

void llama_model_gptoss_shadow::post_arch_tensors(llama_model_loader &) {
    // one visit per physical layer: nothing to share
}

namespace {

// KV-borrow graph inputs: the borrow queries' TARGET positions (rotary) and one mask per (target cache, sliding) pair the
// layers use, from the link's cell snapshot: [n_kv, n_tokens], 0 where llama_kvb_allowed, else -inf (F16 for flash
// attention, F32 for the transposed-V path).
class llm_graph_input_kvb : public llm_graph_input_i {
public:
    llm_graph_input_kvb(const llama_kvb_link * link, uint32_t n_tokens) : link(link), n_tokens(n_tokens) {
        for (const auto & c : link->caches) {
            n_kv.push_back(c.n_kv);
        }
        mask.assign(link->caches.size(), { nullptr, nullptr });
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->n_tokens == n_tokens && ubatch->pos);
        GGML_ASSERT(link->caches.size() == n_kv.size());
        std::vector<int32_t> p(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            p[i] = ubatch->pos[i] + link->pos_offset;
        }
        ggml_backend_tensor_set(pos, p.data(), 0, p.size() * sizeof(int32_t));
        std::vector<float>       m;
        std::vector<ggml_fp16_t> m16;
        for (size_t c = 0; c < mask.size(); ++c) {
            const auto & st = link->caches[c];
            GGML_ASSERT(st.n_kv == n_kv[c] && st.cell_pos.size() == st.n_kv);
            for (int swa = 0; swa < 2; ++swa) {
                if (!mask[c][swa]) {
                    continue;
                }
                m.assign((size_t) st.n_kv * n_tokens, -INFINITY);
                for (uint32_t i = 0; i < n_tokens; ++i) {
                    for (uint32_t j = 0; j < st.n_kv; ++j) {
                        if (llama_kvb_allowed(st.cell_pos[j], p[i], swa != 0, link->n_swa)) {
                            m[(size_t) i * st.n_kv + j] = 0.0f;
                        }
                    }
                }
                if (mask[c][swa]->type == GGML_TYPE_F16) {   // the flash-attention mask, filled as F16 (no cast kernel)
                    m16.resize(m.size());
                    ggml_fp32_to_fp16_row(m.data(), m16.data(), (int64_t) m.size());
                    ggml_backend_tensor_set(mask[c][swa], m16.data(), 0, m16.size() * sizeof(ggml_fp16_t));
                } else {
                    ggml_backend_tensor_set(mask[c][swa], m.data(), 0, m.size() * sizeof(float));
                }
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (params.ubatch.n_tokens != n_tokens || link->caches.size() != n_kv.size()) {
            return false;
        }
        for (size_t c = 0; c < n_kv.size(); ++c) {
            if (link->caches[c].n_kv != n_kv[c]) {
                return false;
            }
        }
        return true;
    }

    ggml_tensor * pos = nullptr;
    std::vector<std::array<ggml_tensor *, 2>> mask;   // [cache][sliding]

    const llama_kvb_link * link;
    const uint32_t         n_tokens;
    std::vector<uint32_t>  n_kv;
};

} // namespace

llama_model_gptoss_shadow::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_gptoss_shadow &>(model);
    const int n_vis = m.n_visits();
    GGML_ASSERT(n_vis == m.n_phys);

    auto as_f32 = [&](ggml_tensor * t) -> ggml_tensor * {
        if (t->type == GGML_TYPE_F32) {
            return t;
        }
        if (auto it = m.f32_weights.find(t); it != m.f32_weights.end()) {
            return it->second;
        }
        return ggml_cast(ctx0, t, GGML_TYPE_F32);
    };

    const bool exact_f32 = model.tok_embd->type == GGML_TYPE_F32;
    auto shadow_mm = [&](ggml_tensor * a, ggml_tensor * b) -> ggml_tensor * {
        ggml_tensor * res = ggml_mul_mat(ctx0, a, b);
        if (exact_f32 || a->type == GGML_TYPE_F32) {
            ggml_prec_set_acc(res, GGML_PREC_F32);
        }
        return res;
    };
    auto shadow_mm_id = [&](ggml_tensor * a, ggml_tensor * b, ggml_tensor * ids) -> ggml_tensor * {
        ggml_tensor * res = ggml_mul_mat_id(ctx0, a, b, ids);
        if (exact_f32 || a->type == GGML_TYPE_F32) {
            ggml_prec_set_acc(res, GGML_PREC_F32);
        }
        return res;
    };
    auto layer_norm = [&](ggml_tensor * cur, ggml_tensor * w, ggml_tensor * b) -> ggml_tensor * {
        cur = ggml_norm(ctx0, cur, hparams.f_norm_eps);
        cur = ggml_mul(ctx0, cur, as_f32(w));
        return ggml_add(ctx0, cur, as_f32(b));
    };
    // padded input width (0033): zero-pad an activation [n_embd, ...] to the weights' input width (a no-op unpadded)
    const int64_t n_in = model.layers[0].wq->ne[0];
    auto pad_in = [&](ggml_tensor * x) -> ggml_tensor * {
        return n_in == n_embd ? x : ggml_pad(ctx0, x, (int) (n_in - n_embd), 0, 0, 0);
    };
    auto concat_tree = [&](std::vector<ggml_tensor *> items) -> ggml_tensor * {
        GGML_ASSERT(!items.empty());
        while (items.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((items.size() + 1) / 2);
            for (size_t i = 0; i < items.size(); i += 2) {
                next.push_back(i + 1 < items.size() ? ggml_concat(ctx0, items[i], items[i + 1], 1) : items[i]);
            }
            items = std::move(next);
        }
        return items[0];
    };

    llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_pos = build_inp_pos();

    // KV-borrow (0028): inputs and views of the target's KV cache storage, linked by llama_shadow::set_kv_borrow
    const llama_kvb_link * link = m.has_kvb() ? m.kvb_link : nullptr;
    llm_graph_input_kvb * inp_kvb = nullptr;
    // (no link yet: the scheduler's reserve at load builds the plain graph; llama_shadow::eval refuses to run a borrow
    // shadow unlinked, and linking rebuilds the graph, whose larger compute buffer the allocator then grows)
    if (m.has_kvb() && link != nullptr) {
        GGML_ASSERT((int) link->layers.size() == n_vis);
        auto inp = std::make_unique<llm_graph_input_kvb>(link, (uint32_t) n_tokens);
        inp->pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->pos);
        ggml_set_name(inp->pos, "kvb_pos");
        for (int il = 0; il < n_vis; ++il) {
            const auto & src = link->layers[il];
            auto & mk = inp->mask.at(src.cache)[src.swa ? 1 : 0];
            if (!mk) {
                // F16 for flash attention (V not transposed), F32 for soft_max_ext
                mk = ggml_new_tensor_2d(ctx0, src.v_trans ? GGML_TYPE_F32 : GGML_TYPE_F16, link->caches[src.cache].n_kv, n_tokens);
                ggml_set_input(mk);
                ggml_format_name(mk, "kvb_mask_c%d_s%d", src.cache, src.swa ? 1 : 0);
            }
        }
        inp_kvb = static_cast<llm_graph_input_kvb *>(res->add_input(std::move(inp)));
    }

    // BorrowAttention (research gptoss/kv_borrow.py): Wo(attn(rope(Wq(LN(x))), K_target[j < s], V_target[j < s], sinks))
    auto build_kvb = [&](int il, ggml_tensor * x) -> ggml_tensor * {
        const auto & b   = m.kvb[il];
        const auto & src = link->layers[il];
        const int64_t G = m.kvb_kv_heads, H = (int64_t) m.kvb_kv_heads * m.kvb_r, D = m.kvb_head_dim;
        const uint32_t n_kv = link->caches[src.cache].n_kv;

        ggml_tensor * q;
        if (b.wq_fold) {
            // Wq(g * n + beta) + bq = (Wq diag(g)) n + (Wq beta + bq): the LayerNorm's affine is in the folded weights
            q = ggml_add(ctx0, shadow_mm(b.wq_fold, pad_in(ggml_norm(ctx0, x, hparams.f_norm_eps))), b.bq_fold);   // [H*D, T]
        } else {
            ggml_tensor * xn = pad_in(layer_norm(x, b.norm, b.norm_b));
            q = ggml_add(ctx0, shadow_mm(b.wq, xn), as_f32(b.bq));                         // [H*D, T]
        }
        q = ggml_reshape_3d(ctx0, q, D, H, n_tokens);
        if (src.rope.n_rot > 0) {
            const auto & rp = src.rope;
            q = ggml_rope_ext(ctx0, q, inp_kvb->pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base,
                    rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
            if (!rp.truncate) {
                q = ggml_rope_set_truncate(q, false);   // the target's own YaRN convention (LLAMA_ROPE_YARN_TRUNCATE)
            }
        }
        if (src.k_rot) {
            q = llama_mul_mat_hadamard(ctx0, q, src.k_rot);   // the cache keeps keys rotated (quantized K)
        }
        cb(q, "kvb_q", il);

        // the target cache's cells [0, n_kv) of stream 0, as llama_kv_cache::get_k / get_v view them
        ggml_tensor * k = ggml_view_3d(ctx0, src.k, D, G, n_kv,
                ggml_row_size(src.k->type, D), ggml_row_size(src.k->type, src.k->ne[0]), 0);
        k = ggml_permute(ctx0, k, 0, 2, 1, 3);                                             // [D, n_kv, G]

        ggml_tensor * mk = inp_kvb->mask[src.cache][src.swa ? 1 : 0];
        ggml_tensor * qp = ggml_permute(ctx0, q, 0, 2, 1, 3);                             // [D, T, H]
        ggml_tensor * out;
        if (!src.v_trans) {
            ggml_tensor * v = ggml_view_3d(ctx0, src.v, D, G, n_kv,
                    ggml_row_size(src.v->type, D), ggml_row_size(src.v->type, src.v->ne[0]), 0);
            v = ggml_permute(ctx0, v, 0, 2, 1, 3);                                         // [D, n_kv, G]
            out = ggml_flash_attn_ext(ctx0, qp, k, v, mk, src.kq_scale, 0.0f, 0.0f);     // [D, H, T]
            ggml_flash_attn_ext_add_sinks(out, b.sinks);
            ggml_prec_set_acc(out, GGML_PREC_F32);
        } else {
            // a target without flash attention keeps V transposed: [kv_size, n_embd_v_gqa] (cells contiguous)
            ggml_tensor * kq = ggml_mul_mat(ctx0, k, qp);                                  // [n_kv, T, H]
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx0, kq, mk, src.kq_scale, 0.0f);
            ggml_soft_max_add_sinks(kq, b.sinks);
            ggml_tensor * v = ggml_view_3d(ctx0, src.v, n_kv, D, G,
                    ggml_row_size(src.v->type, src.kv_size), ggml_row_size(src.v->type, (int64_t) src.kv_size * D), 0);
            ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);                                 // [D, T, H]
            out = ggml_permute(ctx0, kqv, 0, 2, 1, 3);                                     // [D, H, T]
        }
        if (src.v_rot) {
            out = llama_mul_mat_hadamard(ctx0, out, src.v_rot);
        }
        out = ggml_reshape_2d(ctx0, ggml_is_contiguous(out) ? out : ggml_cont(ctx0, out), H * D, n_tokens);   // FA output is contiguous already
        cb(out, "kvb_attn", il);
        ggml_tensor * o = ggml_add(ctx0, shadow_mm(b.wo, out), as_f32(b.bo));
        cb(o, "kvb_out", il);
        return o;
    };

    ggml_tensor * cur = ggml_add(ctx0, build_inp_embd(model.tok_embd), ggml_get_rows(ctx0, model.pos_embd, inp_pos));
    cb(cur, "residual_embedding_position", -1);

    std::vector<ggml_tensor *> visit_logits, visit_ids;
    visit_logits.reserve(n_vis);
    visit_ids.reserve(n_vis);

    // chunked route outputs, as inkling2_shadow: each chunk's outputs are expanded right after its last visit
    const std::vector<int32_t> & chunk_ends = m.route_chunk_ends;
    const bool chunked = !chunk_ends.empty();
    size_t chunk_idx = 0, chunk_first = 0;
    std::vector<ggml_tensor *> chunk_logits, chunk_ids, chunk_probs, chunk_scores;
    auto finish_chunk = [&]() {
        std::vector<ggml_tensor *> lg(visit_logits.begin() + chunk_first, visit_logits.end());
        std::vector<ggml_tensor *> id(visit_ids.begin()    + chunk_first, visit_ids.end());
        const int64_t nv = (int64_t) lg.size();
        ggml_tensor * cl = concat_tree(std::move(lg));
        ggml_tensor * ci = concat_tree(std::move(id));
        ggml_tensor * cp = ggml_soft_max(ctx0, cl);
        ggml_tensor * cs = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cp, 1, n_expert, nv * n_tokens),
                                               ggml_reshape_2d(ctx0, ci, n_expert_used, nv * n_tokens));
        ggml_build_forward_expand(gf, cs);
        res->t_route_chunk_done.push_back(cs);
        res->t_route_chunk_logits.push_back(cl);
        res->t_route_chunk_ids.push_back(ci);
        res->t_route_chunk_scores.push_back(ggml_reshape_3d(ctx0, cs, n_expert_used, nv, n_tokens));
        chunk_logits.push_back(cl);
        chunk_ids.push_back(ci);
        chunk_probs.push_back(cp);
        chunk_scores.push_back(res->t_route_chunk_scores.back());
        chunk_first = visit_logits.size();
        chunk_idx++;
    };

    for (int il = 0; il < n_vis; ++il) {
        const auto & layer = model.layers[il];

        // x = x + attn(LN1(x)): q, k, v from one normed input, n_head heads, scale 1/sqrt(head_dim), causal
        ggml_tensor * xn   = pad_in(layer_norm(cur, layer.attn_norm, layer.attn_norm_b));
        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wq, xn), n_embd_head_k, n_head,    n_tokens);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wk, xn), n_embd_head_k, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wv, xn), n_embd_head_v, n_head_kv, n_tokens);
        ggml_tensor * delta = build_attn(inp_attn,
                n_in == n_embd ? layer.wo : nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                1.0f / sqrtf((float) n_embd_head_k), il);
        if (n_in != n_embd) {   // padded: the heads' output [n_embd, T] is padded before the output projection
            delta = build_lora_mm(layer.wo, pad_in(delta));
        }
        if (exact_f32 && delta->op == GGML_OP_MUL_MAT) {
            ggml_prec_set_acc(delta, GGML_PREC_F32);
        }
        cur = ggml_add(ctx0, cur, delta);

        if (inp_kvb) {
            cur = ggml_add(ctx0, cur, build_kvb(il, cur));   // x1 = x + a; x1 + borrow(x1), as attach_borrow
        }

        // h = LN2(x); router logits; the shadow's own tiny experts on its own top-k
        ggml_tensor * h      = pad_in(layer_norm(cur, layer.ffn_norm, layer.ffn_norm_b));   // [n_in, T]
        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, h);   // [E, T], F32 acc via expert_router_f32
        cb(logits, "shadow_route_logits", il);

        ggml_tensor * selected = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, logits, (int) n_expert_used));   // I32 [k, T]
        ggml_tensor * top_logits = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits, 1, n_expert, n_tokens), selected);
        ggml_tensor * weights = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, top_logits, n_expert_used, n_tokens));
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);

        ggml_tensor * h3 = ggml_reshape_3d(ctx0, h, n_in, 1, n_tokens);
        ggml_tensor * up = shadow_mm_id(layer.ffn_up_exps, h3, selected);
        up = ggml_add_id(ctx0, up, as_f32(layer.ffn_up_exps_b), selected);
        up = ggml_gelu_erf(ctx0, up);
        ggml_tensor * down = shadow_mm_id(layer.ffn_down_exps, up, selected);
        down = ggml_add_id(ctx0, down, as_f32(layer.ffn_down_exps_b), selected);
        down = ggml_mul(ctx0, down, weights);

        ggml_tensor * moe_out = ggml_view_2d(ctx0, down, n_embd, n_tokens, down->nb[2], 0);
        for (int64_t k = 1; k < n_expert_used; ++k) {
            moe_out = ggml_add(ctx0, moe_out, ggml_view_2d(ctx0, down, n_embd, n_tokens, down->nb[2], k * down->nb[1]));
        }
        if (n_expert_used == 1) {
            moe_out = ggml_cont(ctx0, moe_out);
        }
        cur = ggml_add(ctx0, cur, moe_out);
        if (il == 0) {
            cb(cur, "residual_after_block0", -1);
        }

        visit_logits.push_back(ggml_reshape_3d(ctx0, logits, n_expert, 1, n_tokens));
        visit_ids.push_back(ggml_reshape_3d(ctx0, selected, n_expert_used, 1, n_tokens));
        if (chunked && chunk_idx < chunk_ends.size() && (int32_t) visit_logits.size() == chunk_ends[chunk_idx]) {
            finish_chunk();
        }
    }
    cb(cur, "residual_after_coda", -1);

    ggml_tensor * route_logits = nullptr;
    ggml_tensor * route_ids    = nullptr;
    ggml_tensor * route_probs  = nullptr;
    ggml_tensor * route_scores = nullptr;
    if (chunked) {
        GGML_ASSERT(chunk_idx == chunk_ends.size() && chunk_first == visit_logits.size());
        route_logits = concat_tree(std::move(chunk_logits));
        route_ids    = concat_tree(std::move(chunk_ids));
        route_probs  = concat_tree(std::move(chunk_probs));
        route_scores = concat_tree(std::move(chunk_scores));
    } else {
        route_logits = concat_tree(std::move(visit_logits));
        route_ids    = concat_tree(std::move(visit_ids));
        route_probs  = ggml_soft_max(ctx0, route_logits);
        ggml_tensor * probs_flat = ggml_reshape_3d(ctx0, route_probs, 1, n_expert, (int64_t) n_vis * n_tokens);
        ggml_tensor * ids_flat   = ggml_reshape_2d(ctx0, route_ids, n_expert_used, (int64_t) n_vis * n_tokens);
        route_scores = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, probs_flat, ids_flat), n_expert_used, n_vis, n_tokens);
    }

    ggml_set_name(route_logits, "shadow_route_logits_all");
    ggml_set_name(route_probs,  "shadow_route_probs_all");
    ggml_set_name(route_ids,    "shadow_route_ids_all");
    ggml_set_name(route_scores, "shadow_route_scores_all");

    res->t_route_logits = route_logits;
    res->t_route_probs  = route_probs;
    res->t_route_ids    = route_ids;
    res->t_route_scores = route_scores;

    ggml_build_forward_expand(gf, route_logits);
    ggml_build_forward_expand(gf, route_probs);
    ggml_build_forward_expand(gf, route_ids);
    ggml_build_forward_expand(gf, route_scores);
}

std::unique_ptr<llm_graph_context> llama_model_gptoss_shadow::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
