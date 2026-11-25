#include "models.h"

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

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_gptoss_shadow::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, (int64_t) n_vocab}, 0);
    pos_embd = create_tensor(tn(LLM_TENSOR_POS_EMBD,   "weight"), {n_embd, n_ctx_train},       0);

    for (int i = 0; i < n_phys; ++i) {
        auto & layer = layers[i];
        const int64_t n_ff_exp = hparams.n_ff_exp(i);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd}, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_embd}, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_embd}, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);

        layer.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        layer.attn_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "bias",   i), {n_embd}, 0);
        layer.ffn_norm    = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);
        layer.ffn_norm_b  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "bias",   i), {n_embd}, 0);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_expert},           0);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_up_exps_b   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "bias",   i), {n_ff_exp, n_expert},         0);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
        layer.ffn_down_exps_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "bias",   i), {n_embd, n_expert},           0);
    }
}

void llama_model_gptoss_shadow::post_arch_tensors(llama_model_loader &) {
    // one visit per physical layer: nothing to share
}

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
        ggml_tensor * xn   = layer_norm(cur, layer.attn_norm, layer.attn_norm_b);
        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wq, xn), n_embd_head_k, n_head,    n_tokens);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wk, xn), n_embd_head_k, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wv, xn), n_embd_head_v, n_head_kv, n_tokens);
        ggml_tensor * delta = build_attn(inp_attn,
                layer.wo, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                1.0f / sqrtf((float) n_embd_head_k), il);
        if (exact_f32 && delta->op == GGML_OP_MUL_MAT) {
            ggml_prec_set_acc(delta, GGML_PREC_F32);
        }
        cur = ggml_add(ctx0, cur, delta);

        // h = LN2(x); router logits; the shadow's own tiny experts on its own top-k
        ggml_tensor * h      = layer_norm(cur, layer.ffn_norm, layer.ffn_norm_b);
        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, h);   // [E, T], F32 acc via expert_router_f32
        cb(logits, "shadow_route_logits", il);

        ggml_tensor * selected = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, logits, (int) n_expert_used));   // I32 [k, T]
        ggml_tensor * top_logits = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits, 1, n_expert, n_tokens), selected);
        ggml_tensor * weights = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, top_logits, n_expert_used, n_tokens));
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);

        ggml_tensor * h3 = ggml_reshape_3d(ctx0, h, n_embd, 1, n_tokens);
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
