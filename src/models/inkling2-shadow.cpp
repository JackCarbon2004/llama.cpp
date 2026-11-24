#include "models.h"

#include <cmath>
#include <stdexcept>

int llama_model_inkling2_shadow::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_shadow::load_vocab(llama_model_loader & ml) {
    // Route-only shadow GGUFs omit tokenizer arrays and carry target_tokenizer identity + vocab_size.
    if (gguf_find_key(ml.metadata, LLM_KV(arch)(LLM_KV_TOKENIZER_MODEL).c_str()) >= 0) {
        llama_model_base::load_vocab(ml);
    }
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
    throw std::runtime_error("inkling2_shadow: forward graph not yet implemented (Step 3)");
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_shadow::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
