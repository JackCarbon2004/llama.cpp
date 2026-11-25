#include "models.h"

#include <cmath>
#include <stdexcept>

int llama_model_inkling2_shadow::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_shadow::load_vocab(llama_model_loader & ml) {
    // Route-only shadow GGUFs omit tokenizer arrays; llama_vocab::load maps missing tokenizer.ggml.model to LLAMA_VOCAB_TYPE_NONE.
    llama_model_base::load_vocab(ml);
}

void llama_model_inkling2_shadow::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_SHADOW_SCHEMA_VERSION, schema_version);
    if (schema_version != 1) {
        throw std::runtime_error(format("inkling2_shadow: unsupported schema_version %u (expected 1)", schema_version));
    }

    ml.get_key(LLM_KV_VOCAB_SIZE,           n_vocab);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,  hparams.attn_res_block_size);
    ml.get_key(LLM_KV_LOOP_START,           core_start);
    ml.get_key(LLM_KV_LOOP_END,             core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,           n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK,       gate_rank);
    ml.get_key(LLM_KV_SHADOW_LINE,          line);
    ml.get_key(LLM_KV_SHADOW_STAGE,         stage,             false);
    ml.get_key(LLM_KV_SHADOW_ANCHOR_ZEROS,  anchor_zeros,      false);
    ml.get_key(LLM_KV_SHADOW_ANCHOR_DIM,    anchor_dim,        false);
    ml.get_key(LLM_KV_SHADOW_CHECKPOINT_SHA256, checkpoint_sha256, false);
    ml.get_key(LLM_KV_SHADOW_TARGET_TOKENIZER,  target_tokenizer,  false);

    ml.get_arr(LLM_KV_SHADOW_SCHEDULE_PHYSICAL_LAYER, schedule_phys);
    ml.get_arr(LLM_KV_SHADOW_SCHEDULE_PASS,           schedule_pass);
    ml.get_arr(LLM_KV_SHADOW_SCHEDULE_TARGET_SLOT,    schedule_target_slot);

    if (line != "U" && line != "M") {
        throw std::runtime_error(format("inkling2_shadow: token-only loader supports line U or M, got '%s'", line.c_str()));
    }

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;

    if (!n_vocab || !hparams.n_ctx_train || !hparams.n_embd ||
        !hparams.n_head(0) || hparams.n_embd % hparams.n_head(0) != 0 ||
        !hparams.n_expert || !hparams.n_expert_used(0) || hparams.n_expert_used(0) > hparams.n_expert ||
        !block || !gate_rank || n_passes < 1 ||
        core_start == 0 || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block != 0 || (core_end - core_start) != 2 * block ||
        hparams.n_layer_nextn != 0) {
        throw std::runtime_error(format(
                "inkling2_shadow: invalid hparams (vocab=%u, ctx=%u, embd=%u, head=%u, n_phys=%d, core=[%u,%u), passes=%u, block=%u, gate_rank=%u, experts=%u/%u)",
                n_vocab, hparams.n_ctx_train, hparams.n_embd, hparams.n_head(0), n_phys,
                core_start, core_end, n_passes, block, gate_rank, hparams.n_expert_used(0), hparams.n_expert));
    }

    const size_t n_slot = (size_t) n_phys + (size_t) (n_passes - 1) * (core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_shadow: %zu visits exceed LLAMA_MAX_LAYERS (%d)", n_slot, LLAMA_MAX_LAYERS));
    }

    if (schedule_phys.size() != n_slot || schedule_pass.size() != n_slot || schedule_target_slot.size() != n_slot) {
        throw std::runtime_error("inkling2_shadow: schedule metadata length disagrees with architecture");
    }

    // Verify schedule matches Architecture.schedule and target cache slot numbering
    size_t v = 0;
    auto check_visit = [&](uint32_t phys, uint32_t pass, uint32_t slot) {
        if (schedule_phys[v] != phys || schedule_pass[v] != pass || schedule_target_slot[v] != slot) {
            throw std::runtime_error(format(
                    "inkling2_shadow: schedule mismatch at visit %zu (got phys=%u pass=%u slot=%u, expected phys=%u pass=%u slot=%u)",
                    v, schedule_phys[v], schedule_pass[v], schedule_target_slot[v], phys, pass, slot));
        }
        ++v;
    };
    const uint32_t core_depth = core_end - core_start;
    for (uint32_t i = 0; i < core_start; ++i) {
        check_visit(i, 0, i);
    }
    for (uint32_t p = 0; p < n_passes; ++p) {
        for (uint32_t i = core_start; i < core_end; ++i) {
            const uint32_t slot = p == 0 ? i : (uint32_t) n_phys + (p - 1) * core_depth + (i - core_start);
            check_visit(i, p, slot);
        }
    }
    for (uint32_t i = core_end; i < (uint32_t) n_phys; ++i) {
        check_visit(i, 0, i);
    }

    // Determine expert inner dimension from blk.0.ffn_up_exps.weight ([in, inner, E] in ggml)
    uint32_t n_ff_exp = hparams.n_embd;
    if (const ggml_tensor * up0 = ml.get_tensor_meta("blk.0.ffn_up_exps.weight")) {
        n_ff_exp = (uint32_t) up0->ne[1];
    }
    for (int i = 0; i < n_phys; ++i) {
        hparams.n_ff_exp_arr[i] = n_ff_exp;
    }

    // PyTorch nn.LayerNorm default eps=1e-5; read_states & MessageGate F.rms_norm eps=1e-6
    hparams.f_norm_eps        = 1e-5f;
    hparams.f_norm_rms_eps    = 1e-6f;
    hparams.swa_type          = LLAMA_SWA_TYPE_NONE;
    hparams.causal_attn       = true;
    hparams.expert_router_f32 = true;
    hparams.rope_pattern.fill(false);
    hparams.n_rot_full        = 0;
    hparams.n_rot_swa         = 0;

    // Expand to per-visit KV cache slots before load_tensors() allocates layers and memory
    hparams.n_layer_all = (uint32_t) n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = 0;
        hparams.is_recr_impl[il]      = 0;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2_shadow::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, (int64_t) n_vocab}, 0);
    pos_embd = create_tensor(tn(LLM_TENSOR_POS_EMBD,   "weight"), {n_embd, n_ctx_train},       0);

    // Route-only model: no output_norm and no LM head (output == nullptr).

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

        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd, 1}, 0);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_expert},            0);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert},  0);
        layer.ffn_up_exps_b   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "bias",   i), {n_ff_exp, n_expert},          0);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd, n_expert},  0);
        layer.ffn_down_exps_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "bias",   i), {n_embd, n_expert},            0);
    }

    const int64_t rank = gate_rank;
    const llm_tensor down[llama_model_inkling2::LOOP_CTRL_COUNT] = {
        LLM_TENSOR_LOOP_Q_CTRL_DOWN, LLM_TENSOR_LOOP_K_CTRL_DOWN,
        LLM_TENSOR_LOOP_V_CTRL_DOWN, LLM_TENSOR_LOOP_FFN_CTRL_DOWN
    };
    const llm_tensor gain[llama_model_inkling2::LOOP_CTRL_COUNT] = {
        LLM_TENSOR_LOOP_Q_CTRL_GAIN, LLM_TENSOR_LOOP_K_CTRL_GAIN,
        LLM_TENSOR_LOOP_V_CTRL_GAIN, LLM_TENSOR_LOOP_FFN_CTRL_GAIN
    };
    const llm_tensor forget[llama_model_inkling2::LOOP_CTRL_COUNT] = {
        LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET,
        LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET
    };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, llama_model_inkling2::LOOP_CTRL_COUNT}, 0);
        for (int c = 0; c < llama_model_inkling2::LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2 * n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd},     0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd},     0);
        }
    }
}

void llama_model_inkling2_shadow::post_arch_tensors(llama_model_loader &) {
    // Share physical weights across visits; each visit slot keeps its own KV cache.
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

llama_model_inkling2_shadow::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_inkling2_shadow &>(model);
    const int start      = (int) m.core_start;
    const int end        = (int) m.core_end;
    const int block_size = (int) hparams.attn_res_block_size;
    const int center     = start + block_size;
    const int n_vis      = m.n_visits();

    // Small weights (norms, queries, biases) may be stored as F16 in compact GGUFs;
    // cast to F32 for elementwise/add_id/mix ops where CUDA/CPU kernels require F32.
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

    // Match PyTorch inkling/shadow/model.py::read_states(saved, query)
    // list: S tensors of [W, T], query: [W, Q] -> returns [W, Q, T]
    auto read_states = [&](const std::vector<ggml_tensor *> & list, ggml_tensor * query) -> ggml_tensor * {
        GGML_ASSERT(!list.empty());
        ggml_tensor * states = ggml_reshape_3d(ctx0, list[0], n_embd, 1, n_tokens);
        for (size_t i = 1; i < list.size(); ++i) {
            states = ggml_concat(ctx0, states, ggml_reshape_3d(ctx0, list[i], n_embd, 1, n_tokens), 1);
        }
        states = ggml_rms_norm(ctx0, states, 1e-6f);

        ggml_tensor * q       = as_f32(query); // [W, Q]
        ggml_tensor * queries = ggml_repeat(ctx0, q, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, q->ne[1], n_tokens));

        // states: [W, S, T], queries: [W, Q, T] -> scores: [S, Q, T]
        ggml_tensor * scores = shadow_mm(states, queries);
        scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f / sqrtf((float) n_embd), 0.0f);

        // states^T: [S, W, T], scores: [S, Q, T] -> [W, Q, T]
        return shadow_mm(ggml_cont(ctx0, ggml_transpose(ctx0, states)), scores);
    };

    // Match PyTorch nn.LayerNorm(width) (eps = 1e-5)
    auto layer_norm = [&](ggml_tensor * cur, ggml_tensor * w, ggml_tensor * b) -> ggml_tensor * {
        cur = ggml_norm(ctx0, cur, hparams.f_norm_eps);
        cur = ggml_mul(ctx0, cur, as_f32(w));
        cur = ggml_add(ctx0, cur, as_f32(b));
        return cur;
    };

    // Match PyTorch inkling/shadow/model.py::MessageGate.forward(x, message)
    auto message_gate = [&](ggml_tensor * cur, ggml_tensor * msg, const llama_model_inkling2::loop_layer & loop, int ctrl) -> ggml_tensor * {
        ggml_tensor * gate_in = ggml_concat(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), ggml_rms_norm(ctx0, msg, 1e-6f), 0);
        ggml_tensor * z       = shadow_mm(loop.ctrl_down[ctrl], gate_in);
        ggml_tensor * forget  = ggml_tanh(ctx0, shadow_mm(loop.ctrl_forget[ctrl], z));
        ggml_tensor * gain    = ggml_tanh(ctx0, shadow_mm(loop.ctrl_gain[ctrl],   z));
        ggml_tensor * keep    = ggml_scale_bias(ctx0, forget, -1.0f, 1.0f); // 1 - tanh(forget(z))
        return ggml_add(ctx0, ggml_mul(ctx0, keep, cur), ggml_mul(ctx0, gain, msg));
    };

    // Balanced binary-tree concat along dim 1 to avoid O(V^2) intermediate copies
    auto concat_tree = [&](std::vector<ggml_tensor *> items) -> ggml_tensor * {
        GGML_ASSERT(!items.empty());
        while (items.size() > 1) {
            std::vector<ggml_tensor *> next;
            next.reserve((items.size() + 1) / 2);
            for (size_t i = 0; i < items.size(); i += 2) {
                if (i + 1 < items.size()) {
                    next.push_back(ggml_concat(ctx0, items[i], items[i + 1], 1));
                } else {
                    next.push_back(items[i]);
                }
            }
            items = std::move(next);
        }
        return items[0];
    };

    llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();
    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * tok_emb = build_inp_embd(model.tok_embd);
    ggml_tensor * pos_emb = ggml_get_rows(ctx0, model.pos_embd, inp_pos);
    ggml_tensor * cur     = ggml_add(ctx0, tok_emb, pos_emb);
    cb(cur, "residual_embedding_position", -1);

    std::vector<ggml_tensor *> visit_logits;
    std::vector<ggml_tensor *> visit_ids;
    visit_logits.reserve(n_vis);
    visit_ids.reserve(n_vis);

    int visit_idx = 0;

    // Chunked route outputs: after the last visit of each chunk, build and expand that chunk's outputs so they precede
    // every later visit in graph order. Concatenation only copies and soft_max is per row, so the packed outputs equal
    // the one-chunk graph's.
    const std::vector<int32_t> & chunk_ends = m.route_chunk_ends;
    const bool chunked = !chunk_ends.empty();
    size_t chunk_idx = 0, chunk_first = 0;
    std::vector<ggml_tensor *> chunk_logits, chunk_ids, chunk_probs, chunk_scores;
    auto finish_chunk = [&]() {
        std::vector<ggml_tensor *> lg(visit_logits.begin() + chunk_first, visit_logits.end());
        std::vector<ggml_tensor *> id(visit_ids.begin()    + chunk_first, visit_ids.end());
        const int64_t nv = (int64_t) lg.size();
        ggml_tensor * cl = concat_tree(std::move(lg));          // [E, nv, T]
        ggml_tensor * ci = concat_tree(std::move(id));          // [k, nv, T]
        ggml_tensor * cp = ggml_soft_max(ctx0, cl);                // [E, nv, T]
        ggml_tensor * cs = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, cp, 1, n_expert, nv * n_tokens),
                                               ggml_reshape_2d(ctx0, ci, n_expert_used, nv * n_tokens)); // [1, k, nv*T]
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

    auto build_visit = [&](int il, int ip, ggml_tensor * x, std::vector<ggml_tensor *> & saved,
                           const std::pair<ggml_tensor *, ggml_tensor *> * previous,
                           const llama_model_inkling2::loop_layer * loop) -> ggml_tensor * {
        GGML_ASSERT(!previous == !loop);
        const int v = visit_idx++;
        const auto & layer = model.layers[il];

        ggml_tensor * msg_all = nullptr;
        if (previous != nullptr) {
            msg_all = read_states({ previous->first, previous->second }, loop->msg_query); // [W, 4, T]
        }
        auto get_msg = [&](int c) -> ggml_tensor * {
            return ggml_cont(ctx0, ggml_view_2d(ctx0, msg_all, n_embd, n_tokens, msg_all->nb[2], c * msg_all->nb[1]));
        };

        // Attention inputs: block 0 has no attn_res_query and no loop messages
        ggml_tensor * inputs[3] = { nullptr, nullptr, nullptr };
        if (layer.attn_res_query == nullptr) {
            inputs[0] = layer_norm(x, layer.attn_norm, layer.attn_norm_b);
            inputs[1] = inputs[0];
            inputs[2] = inputs[0];
        } else {
            std::vector<ggml_tensor *> attn_list = saved;
            attn_list.push_back(x);
            ggml_tensor * mixed = read_states(attn_list, layer.attn_res_query); // [W, 3, T]
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_cont(ctx0, ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j * mixed->nb[1]));
                inputs[j] = layer_norm(inputs[j], layer.attn_norm, layer.attn_norm_b);
                if (msg_all != nullptr) {
                    inputs[j] = message_gate(inputs[j], get_msg(j), *loop, j);
                }
            }
        }

        // 4-head causal self-attention with per-visit KV slot `il`
        ggml_tensor * Qcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wq, inputs[0]), n_embd_head_k, n_head,    n_tokens);
        ggml_tensor * Kcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wk, inputs[1]), n_embd_head_k, n_head_kv, n_tokens);
        ggml_tensor * Vcur = ggml_reshape_3d(ctx0, shadow_mm(layer.wv, inputs[2]), n_embd_head_v, n_head_kv, n_tokens);

        ggml_tensor * delta = build_attn(inp_attn,
                layer.wo, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                1.0f / sqrtf((float) n_embd_head_k), il);
        if (exact_f32 && delta->op == GGML_OP_MUL_MAT) {
            ggml_prec_set_acc(delta, GGML_PREC_F32);
        }

        // Block-attention residual boundary
        ggml_tensor * residual = nullptr;
        if (ip % block_size == 0) {
            saved.push_back(x);
            residual = delta;
        } else {
            residual = ggml_add(ctx0, x, delta);
        }

        // MLP input mix + LayerNorm + optional pass-message gate
        std::vector<ggml_tensor *> mlp_list = saved;
        mlp_list.push_back(residual);
        ggml_tensor * h = ggml_reshape_2d(ctx0, read_states(mlp_list, layer.ffn_res_query), n_embd, n_tokens);
        h = layer_norm(h, layer.ffn_norm, layer.ffn_norm_b);
        if (msg_all != nullptr) {
            h = message_gate(h, get_msg(llama_model_inkling2::LOOP_CTRL_FFN), *loop, llama_model_inkling2::LOOP_CTRL_FFN);
        }

        // Router logits + top-k softmax for the shadow's own tiny experts
        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, h); // [E, T] (F32 acc via expert_router_f32)
        cb(logits, "shadow_route_logits", v);

        ggml_tensor * selected = ggml_argsort_top_k(ctx0, logits, (int) n_expert_used); // I32 [k, T]
        ggml_tensor * selected_cont = ggml_cont(ctx0, selected);

        ggml_tensor * top_logits = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, logits, 1, n_expert, n_tokens), selected_cont); // [1, k, T]
        ggml_tensor * weights = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, top_logits, n_expert_used, n_tokens)); // [k, T]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens); // [1, k, T]

        // Tiny experts: exact GELU (ggml_gelu_erf), indexed weights + indexed biases, no gated up-proj
        ggml_tensor * h3   = ggml_reshape_3d(ctx0, h, n_embd, 1, n_tokens);
        ggml_tensor * up   = shadow_mm_id(layer.ffn_up_exps, h3, selected_cont);
        up = ggml_add_id(ctx0, up, as_f32(layer.ffn_up_exps_b), selected_cont);
        up = ggml_gelu_erf(ctx0, up);

        ggml_tensor * down = shadow_mm_id(layer.ffn_down_exps, up, selected_cont);
        down = ggml_add_id(ctx0, down, as_f32(layer.ffn_down_exps_b), selected_cont);
        down = ggml_mul(ctx0, down, weights);

        ggml_tensor * moe_out = ggml_view_2d(ctx0, down, n_embd, n_tokens, down->nb[2], 0);
        for (int64_t k = 1; k < n_expert_used; ++k) {
            ggml_tensor * ek = ggml_view_2d(ctx0, down, n_embd, n_tokens, down->nb[2], k * down->nb[1]);
            moe_out = ggml_add(ctx0, moe_out, ek);
        }
        if (n_expert_used == 1) {
            moe_out = ggml_cont(ctx0, moe_out);
        }

        ggml_tensor * out = ggml_add(ctx0, residual, moe_out);
        if (v == 0) {
            cb(out, "residual_after_block0", -1);
        }

        visit_logits.push_back(ggml_reshape_3d(ctx0, logits, n_expert, 1, n_tokens));
        visit_ids.push_back(ggml_reshape_3d(ctx0, selected_cont, n_expert_used, 1, n_tokens));
        if (chunked && chunk_idx < chunk_ends.size() && visit_idx == chunk_ends[chunk_idx]) {
            finish_chunk();
        }
        return out;
    };

    // Prelude: physical layers [0, core_start)
    std::vector<ggml_tensor *> saved;
    for (int ip = 0; ip < start; ++ip) {
        cur = build_visit(ip, ip, cur, saved, nullptr, nullptr);
    }
    ggml_tensor * p = cur;
    cb(p, "residual_after_prelude", -1);

    // Core loop: n_passes passes over [core_start, core_end)
    std::vector<ggml_tensor *> loop_saved;
    ggml_tensor * end_state = nullptr;
    std::pair<ggml_tensor *, ggml_tensor *> prev_pair = { nullptr, nullptr };
    bool has_prev = false;

    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        loop_saved = saved; // fresh copy of prelude's saved list each pass
        ggml_tensor * x = p;
        for (int ip = start; ip < center; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (int) (pass - 1) * (end - start) + (ip - start);
            const auto * loop = has_prev ? &m.loop_layers[ip - start] : nullptr;
            x = build_visit(il, ip, x, loop_saved, has_prev ? &prev_pair : nullptr, loop);
        }
        ggml_tensor * mid = x;
        for (int ip = center; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (int) (pass - 1) * (end - start) + (ip - start);
            const auto * loop = has_prev ? &m.loop_layers[ip - start] : nullptr;
            x = build_visit(il, ip, x, loop_saved, has_prev ? &prev_pair : nullptr, loop);
        }
        end_state = x;
        {
            char name[64];
            snprintf(name, sizeof(name), "residual_after_core_pass_%u", pass + 1);
            cb(end_state, name, -1);
        }
        prev_pair = { mid, end_state };
        has_prev  = true;
    }

    // Coda: physical layers [core_end, n_phys) using last pass's loop_saved and no messages
    cur = end_state;
    for (int ip = end; ip < m.n_phys; ++ip) {
        cur = build_visit(ip, ip, cur, loop_saved, nullptr, nullptr);
    }
    cb(cur, "residual_after_coda", -1);
    GGML_ASSERT(visit_idx == n_vis);

    // Pack per-visit route outputs:
    //   t_route_logits: [E, V, T] F32
    //   t_route_probs:  [E, V, T] F32 (full E-way softmax per visit)
    //   t_route_ids:    [k, V, T] I32 (compact top-k IDs in descending logit order)
    //   t_route_scores: [k, V, T] F32 (top-k probabilities from full E-way softmax)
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

std::unique_ptr<llm_graph_context> llama_model_inkling2_shadow::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
