#include "llama-kvb.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cells.h"
#include "llama-model.h"

#include "ggml.h"

#include <algorithm>

namespace {

// the caches of ctx's memory, base (full attention) first: llama_kv_cache_iswa gives {base, swa}, a plain cache {itself}
std::vector<const llama_kv_cache *> kvb_caches(const llama_context * ctx) {
    llama_memory_i * mem = ctx->get_memory();
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        return { iswa->get_base(), iswa->get_swa() };
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return { kv };
    }
    return {};
}

bool kvb_type_ok(ggml_type t) {
    // types the flash-attention / mul_mat paths read directly; scaled types (F8_E4M3) keep a per-tensor scale the
    // borrow graph does not apply
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            return true;
        default:
            return false;
    }
}

} // namespace

bool llama_kvb_link_build(const llama_context * ctx, llama_kvb_link & link, std::string & err) {
    link = {};
    const llama_model   & model   = ctx->get_model();
    const llama_cparams & cparams = ctx->get_cparams();
    const auto & hp = model.hparams;

    const auto caches = kvb_caches(ctx);
    if (caches.empty() || std::any_of(caches.begin(), caches.end(), [](const llama_kv_cache * c) { return c == nullptr; })) {
        err = "the target has no KV cache the shadow can read";
        return false;
    }
    for (const auto * c : caches) {
        if (c->get_n_stream() != 1) {
            err = format("the target's KV cache has %u streams (KV-borrow reads stream 0 only)", c->get_n_stream());
            return false;
        }
        if (!kvb_type_ok(c->type_k()) || !kvb_type_ok(c->type_v())) {
            err = format("unsupported target KV cache types %s/%s", ggml_type_name(c->type_k()), ggml_type_name(c->type_v()));
            return false;
        }
    }

    const int32_t n_layer = (int32_t) hp.n_layer();
    link.n_swa = (int32_t) hp.n_swa;
    link.layers.resize(n_layer);
    link.caches.resize(caches.size());
    for (int32_t il = 0; il < n_layer; ++il) {
        auto & L = link.layers[il];
        int32_t ci = -1;
        for (size_t c = 0; c < caches.size(); ++c) {
            if (caches[c]->has_layer(il)) {
                ci = (int32_t) c;
                break;
            }
        }
        if (ci < 0) {
            err = format("target layer %d has no KV cache (shared or absent K/V are not supported)", il);
            return false;
        }
        const llama_kv_cache * kv = caches[ci];
        L.cache     = ci;
        L.k         = kv->get_k_storage(il);
        L.v         = kv->get_v_storage(il);
        L.v_trans   = kv->get_v_trans();
        L.kv_size   = kv->get_size();
        L.k_rot     = kv->get_k_rot().at(il);
        L.v_rot     = kv->get_v_rot().at(il);
        L.swa       = hp.is_swa(il);
        L.n_head_kv = (int32_t) hp.n_head_kv(il);
        L.head_dim  = (int32_t) hp.n_embd_head_k(il);
        L.rope      = model.get_rope_params(cparams, il);
        // the target's own attention scale: gpt-oss uses 1/sqrt(head_dim) (models/openai-moe.cpp)
        L.kq_scale  = 1.0f / sqrtf((float) hp.n_embd_head_k(il));
        if (hp.n_embd_head_v(il) != hp.n_embd_head_k(il) || L.k->ne[0] != (int64_t) L.n_head_kv * L.head_dim) {
            err = format("target layer %d: unsupported K/V shapes (k %lld, v %lld, heads %d x %d)", il,
                    (long long) L.k->ne[0], (long long) (L.v_trans ? L.v->ne[1] : L.v->ne[0]), L.n_head_kv, L.head_dim);
            return false;
        }
        if (L.rope.type & GGML_ROPE_TYPE_MROPE) {
            err = format("target layer %d uses M-RoPE (not supported by KV-borrow)", il);
            return false;
        }
    }
    link.desc = format("%zu cache(s): ", caches.size());
    for (size_t c = 0; c < caches.size(); ++c) {
        link.desc += format("%s%s %u cells %s/%s%s", c ? ", " : "", caches.size() == 2 ? (c == 0 ? "base" : "swa") : "kv",
                caches[c]->get_size(), ggml_type_name(caches[c]->type_k()), ggml_type_name(caches[c]->type_v()),
                caches[c]->get_v_trans() ? " v_trans" : "");
    }
    link.desc += format("; n_swa %d", link.n_swa);
    return true;
}

void llama_kvb_snapshot(const llama_context * ctx, std::vector<llama_kvb_cache_state> & out) {
    const auto caches = kvb_caches(ctx);
    out.resize(caches.size());
    for (size_t c = 0; c < caches.size(); ++c) {
        const llama_kv_cells & cells = caches[c]->get_cells(0);
        const uint32_t size = cells.size();
        // the target's own read range (llama_kv_cache::get_n_kv): used cells padded to 256, at most the cache
        const uint32_t n_pad = 256;
        const uint32_t n_kv  = std::min(size, std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad)));
        auto & st = out[c];
        st.n_kv = n_kv;
        st.cell_pos.assign(n_kv, -1);
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, 0)) {
                st.cell_pos[j] = cells.pos_get(j);
            }
        }
    }
}
