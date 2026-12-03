#include "llama-shadow-heads.h"

#include "llama-impl.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-cuda-shadow-head.h"
#include "ggml-cuda-gptoss-head.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

int32_t llama_shadow_heads::anchor_index(const std::string & name) {
    if (name == "P") {
        return 0;
    }
    if (name.size() < 2 || (name[0] != 'A' && name[0] != 'B')) {
        return -1;
    }
    for (size_t i = 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return -1;
        }
    }
    const int n = std::atoi(name.c_str() + 1);
    if (n < 1) {
        return -1;
    }
    return name[0] == 'A' ? 2 * n - 1 : 2 * n;
}

llama_shadow_heads::~llama_shadow_heads() {
    if (store_buf) {
        ggml_backend_buffer_free(store_buf);
    }
    if (taps_buf) {
        ggml_backend_buffer_free(taps_buf);
    }
    if (store_ctx) {
        ggml_free(store_ctx);
    }
    if (taps_ctx) {
        ggml_free(taps_ctx);
    }
    for (auto & d : dev) {
        if (d.done) {
            ggml_backend_event_free(d.done);
        }
    }
    if (host_buf) {
        ggml_backend_buffer_free(host_buf);
    }
    if (dev_buf) {
        ggml_backend_buffer_free(dev_buf);
    }
    if (dev_ctx) {
        ggml_free(dev_ctx);
    }
    if (host_ctx) {
        ggml_free(host_ctx);
    }
}

std::unique_ptr<llama_shadow_heads> llama_shadow_heads::load(const std::string & path) {
    ggml_context * tctx = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ false, /*.ctx =*/ &tctx };
    gguf_context * raw = gguf_init_from_file(path.c_str(), ip);
    if (!raw) {
        throw std::runtime_error("llama_shadow_heads: cannot read GGUF " + path);
    }
    auto res = std::unique_ptr<llama_shadow_heads>(new llama_shadow_heads());
    res->host_ctx = tctx;
    res->path     = path;
    gguf_context_ptr ctx(raw);

    auto fail = [&](const std::string & what) -> std::runtime_error {
        return std::runtime_error("llama_shadow_heads: " + path + ": " + what);
    };
    auto key = [&](const std::string & name) {
        const int64_t id = gguf_find_key(raw, ("shadow_heads." + name).c_str());
        if (id < 0) {
            throw fail("missing key shadow_heads." + name);
        }
        return id;
    };
    auto get_str = [&](const std::string & name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_STRING) {
            throw fail("shadow_heads." + name + " is not a string");
        }
        return std::string(gguf_get_val_str(raw, id));
    };
    auto get_u32 = [&](const std::string & name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_UINT32) {
            throw fail("shadow_heads." + name + " is not uint32");
        }
        return (int32_t) gguf_get_val_u32(raw, id);
    };
    auto get_f64 = [&](const std::string & name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_FLOAT64) {
            throw fail("shadow_heads." + name + " is not float64");
        }
        return gguf_get_val_f64(raw, id);
    };
    auto get_arr = [&](const std::string & name, gguf_type type, auto * dst) {
        using T = std::remove_pointer_t<decltype(dst)>;
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(raw, id) != type) {
            throw fail("shadow_heads." + name + " has the wrong type");
        }
        const size_t n = gguf_get_arr_n(raw, id);
        const T * p = (const T *) gguf_get_arr_data(raw, id);
        return std::vector<T>(p, p + n);
    };
    auto get_strs = [&](const std::string & name) {
        const int64_t id = key(name);
        if (gguf_get_kv_type(raw, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(raw, id) != GGUF_TYPE_STRING) {
            throw fail("shadow_heads." + name + " is not a string array");
        }
        std::vector<std::string> out;
        for (size_t i = 0; i < gguf_get_arr_n(raw, id); ++i) {
            out.emplace_back(gguf_get_arr_str(raw, id, i));
        }
        return out;
    };
    auto tensor = [&](const std::string & name) {
        ggml_tensor * t = ggml_get_tensor(tctx, name.c_str());
        if (!t) {
            throw fail("missing tensor " + name);
        }
        return t;
    };

    res->version = get_u32("version");
    if (res->version != 1 && res->version != 2 && res->version != 3) {
        throw fail("unsupported shadow_heads.version (expected 1, 2 with taps, or 3 for gpt-oss anchor MLPs)");
    }
    const int32_t n_heads = get_u32("n_heads");
    res->n_expert   = get_u32("n_expert");
    res->top_k      = get_u32("top_k");
    res->anchor_dim = get_u32("anchor_dim");
    res->source     = get_str("source");
    if (n_heads < 0 || res->n_expert < 1 || res->top_k < 1 || res->top_k > 32 || res->top_k > res->n_expert ||
            res->anchor_dim < (res->version == 3 ? 0 : 1)) {
        throw fail("bad header (n_heads, n_expert, top_k, anchor_dim)");
    }

    // version 3: gpt-oss anchor MLPs (llamacpp/convert_gptoss_heads.py), no shadow
    if (res->version == 3) {
        res->width      = get_u32("width");
        res->norm_eps   = get_f64("norm_eps");
        res->input_kind = get_str("input");
        res->lead       = get_u32("lead");
        const int32_t r = res->anchor_dim;
        if (res->width < 2 || res->width % 2 || !(res->norm_eps > 0.0) ||
                (res->input_kind == "full") != (r == 0) || (r > 0 && res->input_kind != "r" + std::to_string(r))) {
            throw fail("version 3: bad width, norm_eps or input (rNNN needs anchor_dim NNN, full needs 0)");
        }
        const auto names = get_strs("taps");
        if (names.empty() || names.size() > GGML_CUDA_GPTOSS_HEAD_MAX_INPUTS) {
            throw fail("version 3 needs 1-8 taps");
        }
        auto tap_of = [&](const std::string & n) {
            for (size_t t = 0; t < names.size(); ++t) {
                if (names[t] == n) {
                    return (int32_t) t;
                }
            }
            throw fail("unknown tap " + n);
        };
        for (size_t ti = 0; ti < names.size(); ++ti) {
            const auto & n = names[ti];
            llama_shadow_tap t;
            t.name      = n;
            t.anchor    = (int32_t) ti;
            const int64_t vid = key("tap." + n + ".visit");
            if (gguf_get_kv_type(raw, vid) != GGUF_TYPE_INT32) {
                throw fail("shadow_heads.tap." + n + ".visit is not int32");
            }
            t.visit     = gguf_get_val_i32(raw, vid);
            t.source    = get_str("tap." + n + ".source");
            t.width     = res->width;
            t.row_width = r + res->width;
            t.norm_eps  = res->norm_eps;
            if (t.visit < 0 || (ti > 0 && t.visit <= res->taps.back().visit)) {
                throw fail("tap " + n + ": visits must be >= 0 and increase");
            }
            if (r > 0) {
                t.mean    = tensor("tap." + n + ".mean");
                t.basis_t = tensor("tap." + n + ".basis_t");
                if (t.mean->type != GGML_TYPE_F32 || t.basis_t->type != GGML_TYPE_F32 || ggml_n_dims(t.mean) != 1 ||
                        t.mean->ne[0] != res->width || ggml_n_dims(t.basis_t) != 2 || t.basis_t->ne[0] != res->width ||
                        t.basis_t->ne[1] != r || !ggml_is_contiguous(t.basis_t)) {
                    throw fail("tap " + n + ": needs F32 mean [width] and basis_t [width, anchor_dim]");
                }
                for (const ggml_tensor * x : { t.mean, t.basis_t }) {
                    const float * d = (const float *) x->data;
                    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
                        if (!std::isfinite(d[i])) {
                            throw fail("tap " + n + ": mean and basis_t must be finite");
                        }
                    }
                }
            }
            res->taps.push_back(std::move(t));
        }
        std::vector<int32_t> all_layers;
        for (int32_t i = 0; i < n_heads; ++i) {
            const std::string k = "head." + std::to_string(i) + ".";
            llama_shadow_head h;
            h.kind       = 3;
            h.name       = get_str(k + "name");
            h.source     = get_str(k + "source");
            h.inputs     = get_strs(k + "inputs");
            h.visits     = get_arr(k + "layers", GGUF_TYPE_INT32, (int32_t *) nullptr);
            h.fire_after = get_str(k + "fire_after");
            h.d_in       = get_u32(k + "d_in");
            h.hidden     = get_u32(k + "hidden");
            h.context    = get_u32(k + "context");
            h.gate       = get_f64(k + "gate");
            h.in_off     = 0;
            h.in_dim     = r > 0 ? r : res->width;
            if (h.inputs.empty() || h.inputs.size() > GGML_CUDA_GPTOSS_HEAD_MAX_INPUTS || h.visits.empty() || h.hidden < 1 ||
                    h.context < 0) {
                throw fail("head " + h.name + ": needs 1-8 inputs, at least one layer, hidden >= 1, context >= 0");
            }
            for (const auto & a : h.inputs) {
                h.input_anchor.push_back(tap_of(a));
            }
            h.fire_anchor = tap_of(h.fire_after);
            for (int32_t a : h.input_anchor) {
                if (a > h.fire_anchor) {
                    throw fail("head " + h.name + ": reads a tap after its firing tap " + h.fire_after);
                }
            }
            if (h.d_in != (int32_t) h.inputs.size() * h.in_dim * (h.context > 0 ? 2 : 1)) {
                throw fail("head " + h.name + ": d_in must be inputs x input width (x 2 with context)");
            }
            for (int32_t L : h.visits) {
                if (L <= res->taps[h.fire_anchor].visit || std::find(all_layers.begin(), all_layers.end(), L) != all_layers.end()) {
                    throw fail("head " + h.name + ": layer " + std::to_string(L) + " is not after its tap or is served twice");
                }
                all_layers.push_back(L);
            }
            const int64_t nL = h.n_visits(), H = h.hidden, E = res->n_expert, D = h.d_in, Wd = res->width;
            h.U  = tensor(k + "U");
            h.Ub = tensor(k + "Ub");
            h.V  = tensor(k + "V");
            h.Vb = tensor(k + "Vb");
            h.s  = tensor(k + "s");
            h.W  = tensor(k + "W");
            h.b  = tensor(k + "b");
            auto shape = [](const ggml_tensor * t, int64_t a, int64_t b, int64_t c) {
                return t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1 && ggml_is_contiguous(t);
            };
            if (h.U->type != h.V->type || h.U->type != h.W->type || (h.U->type != GGML_TYPE_F16 && h.U->type != GGML_TYPE_F32) ||
                    h.Ub->type != GGML_TYPE_F32 || h.Vb->type != GGML_TYPE_F32 || h.s->type != GGML_TYPE_F32 ||
                    h.b->type != GGML_TYPE_F32 || !shape(h.U, D, H, nL) || !shape(h.Ub, H, nL, 1) || !shape(h.V, E, H, nL) ||
                    !shape(h.Vb, E, nL, 1) || !shape(h.s, nL, 1, 1) || !shape(h.W, Wd, E, nL) || !shape(h.b, E, nL, 1)) {
                throw fail("head " + h.name + ": U [d_in, hidden, layers], V [n_expert, hidden, layers], W [width, n_expert, "
                           "layers] (all F16 or all F32), Ub / Vb / s / b F32 of matching shapes");
            }
            h.w_f16 = h.U->type == GGML_TYPE_F16;
            for (const ggml_tensor * t : { h.U, h.V, h.W }) {
                auto & dst = t == h.U ? h.U_f32 : t == h.V ? h.V_f32 : h.W_f32;
                dst.resize(ggml_nelements(t));
                if (h.w_f16) {
                    ggml_fp16_to_fp32_row((const ggml_fp16_t *) t->data, dst.data(), ggml_nelements(t));
                } else {
                    std::memcpy(dst.data(), t->data, ggml_nbytes(t));
                }
            }
            res->heads.push_back(std::move(h));

            // the stored probes: the CPU reference must reproduce them (ids exactly, logits to 1e-3 relative)
            const auto & hh = res->heads.back();
            const auto px   = get_arr(k + "probe.x",   GGUF_TYPE_FLOAT32, (float *) nullptr);
            const auto pxa  = get_arr(k + "probe.xa",  GGUF_TYPE_FLOAT32, (float *) nullptr);
            const auto pid  = get_arr(k + "probe.ids", GGUF_TYPE_INT32,   (int32_t *) nullptr);
            const auto praw = get_arr(k + "probe.raw", GGUF_TYPE_FLOAT32, (float *) nullptr);
            const size_t per = (size_t) nL * res->top_k, n_probe = px.size() / std::max<int64_t>(1, D);
            if (px.empty() || px.size() % D || pxa.size() != n_probe * Wd || pid.size() != n_probe * per || praw.size() != pid.size()) {
                throw fail("head " + hh.name + ": malformed probes");
            }
            llama_shadow_head_result rr;
            for (size_t n = 0; n < n_probe; ++n) {
                res->eval_cpu_v3(i, px.data() + n * D, pxa.data() + n * Wd, rr);
                for (size_t q = 0; q < per; ++q) {
                    const float ref = praw[n * per + q];
                    if (rr.ids[q] != pid[n * per + q] || std::fabs(rr.raw[q] - ref) > 1e-3f * std::max(1.0f, std::fabs(ref))) {
                        throw fail("head " + hh.name + ": probe " + std::to_string(n) + " mismatch (id " +
                                std::to_string(rr.ids[q]) + " vs " + std::to_string(pid[n * per + q]) + ")");
                    }
                }
            }
        }
        if (n_heads == 0 && res->taps.empty()) {
            throw fail("no heads and no taps");
        }
        return res;
    }

    // version 2: target taps for anchors the shadow does not read (convert_heads.py --tap), in store index order
    if (res->version == 2) {
        const auto names = get_strs("taps");
        if (names.empty()) {
            throw fail("version 2 without taps");
        }
        for (const auto & n : names) {
            llama_shadow_tap t;
            t.name   = n;
            t.anchor = anchor_index(n);
            if (t.anchor < 0) {
                throw fail("tap of unknown anchor " + n);
            }
            if (!res->taps.empty() && t.anchor != res->taps.back().anchor + 1) {
                throw fail("taps must be consecutive anchors in store index order (" + n + ")");
            }
            const int64_t vid = key("tap." + n + ".visit");
            if (gguf_get_kv_type(raw, vid) != GGUF_TYPE_INT32) {
                throw fail("shadow_heads.tap." + n + ".visit is not int32");
            }
            t.visit   = gguf_get_val_i32(raw, vid);
            t.source  = get_str("tap." + n + ".source");
            t.mean    = tensor("tap." + n + ".mean");
            t.stdev     = tensor("tap." + n + ".std");
            t.basis_t = tensor("tap." + n + ".basis_t");
            t.width   = (int32_t) t.mean->ne[0];
            if (t.visit < 0 || t.mean->type != GGML_TYPE_F32 || t.stdev->type != GGML_TYPE_F32 || t.basis_t->type != GGML_TYPE_F32 ||
                    ggml_n_dims(t.mean) != 1 || !ggml_are_same_shape(t.mean, t.stdev) || t.basis_t->ne[0] != t.width ||
                    t.basis_t->ne[1] != res->anchor_dim || !ggml_is_contiguous(t.basis_t)) {
                throw fail("tap " + n + ": needs visit >= 0 and F32 mean / std [width], basis_t [width, anchor_dim]");
            }
            if (ggml_n_dims(t.basis_t) != 2) {
                throw fail("tap " + n + ": basis_t must be 2-D");
            }
            const float * sd = (const float *) t.stdev->data, * mu = (const float *) t.mean->data;
            for (int64_t i = 0; i < t.width; ++i) {
                if (!(sd[i] > 0.0f) || !std::isfinite(sd[i]) || !std::isfinite(mu[i])) {
                    throw fail("tap " + n + ": mean must be finite, std positive and finite");
                }
            }
            const float * bt = (const float *) t.basis_t->data;
            for (int64_t i = 0; i < ggml_nelements(t.basis_t); ++i) {
                if (!std::isfinite(bt[i])) {
                    throw fail("tap " + n + ": basis_t must be finite");
                }
            }
            res->taps.push_back(std::move(t));
        }
    } else if (gguf_find_key(raw, "shadow_heads.taps") >= 0) {
        throw fail("taps in a version-1 sidecar");
    }
    if (n_heads == 0 && res->taps.empty()) {
        throw fail("no heads and no taps");
    }

    std::vector<int32_t> all_visits;
    for (int32_t i = 0; i < n_heads; ++i) {
        const std::string k = "head." + std::to_string(i) + ".";
        llama_shadow_head h;
        h.name       = get_str(k + "name");
        h.source     = get_str(k + "source");
        h.inputs     = get_strs(k + "inputs");
        h.visits     = get_arr(k + "visits", GGUF_TYPE_INT32, (int32_t *) nullptr);
        h.fire_after = get_str(k + "fire_after");
        h.d_in       = get_u32(k + "d_in");
        h.hidden     = get_u32(k + "hidden");
        h.gate       = get_f64(k + "gate");
        if (get_str(k + "activation") != "gelu_erf" || get_str(k + "output") != "sigmoid") {
            throw fail("head " + h.name + ": only activation gelu_erf and output sigmoid are supported");
        }
        if (h.inputs.empty() || h.inputs.size() > GGML_CUDA_SHADOW_HEAD_MAX_INPUTS || h.visits.empty()) {
            throw fail("head " + h.name + ": needs 1-8 inputs and at least one visit");
        }
        int32_t latest = -1;
        for (const auto & a : h.inputs) {
            const int32_t j = anchor_index(a);
            if (j < 0) {
                throw fail("head " + h.name + ": unknown anchor " + a);
            }
            h.input_anchor.push_back(j);
            latest = std::max(latest, j);
        }
        h.fire_anchor = anchor_index(h.fire_after);
        if (h.fire_anchor < latest) {
            throw fail("head " + h.name + ": fires after " + h.fire_after + ", before all its inputs are written");
        }
        if (h.d_in != (int32_t) h.inputs.size() * res->anchor_dim || h.d_in % 2 || h.hidden < 2 || h.hidden % 2) {
            throw fail("head " + h.name + ": d_in must be inputs x anchor_dim, d_in and hidden even");
        }
        for (int32_t v : h.visits) {
            if (v < 0 || std::find(all_visits.begin(), all_visits.end(), v) != all_visits.end()) {
                throw fail("head " + h.name + ": visit " + std::to_string(v) + " is negative or predicted twice");
            }
            all_visits.push_back(v);
        }
        const int32_t nv = h.n_visits(), n_out = nv * res->n_expert;
        // as ggml_cuda_shadow_head_supported: each phase's shared memory within 48 KiB (phase 3 has 2 KiB static)
        if ((size_t) std::max(h.d_in, h.hidden) * sizeof(float) > 48 * 1024 ||
                (size_t) n_out * sizeof(float) + 2048 > 48 * 1024) {
            throw fail("head " + h.name + ": too wide for the fused kernel's shared memory");
        }

        h.n_edges = get_arr(k + "n_edges", GGUF_TYPE_INT32, (int32_t *) nullptr);
        const auto fe = get_arr(k + "edges", GGUF_TYPE_FLOAT64, (double *) nullptr);
        const auto fr = get_arr(k + "rates", GGUF_TYPE_FLOAT32, (float *) nullptr);
        if ((int32_t) h.n_edges.size() != nv) {
            throw fail("head " + h.name + ": n_edges has the wrong length");
        }
        size_t se = 0, sr = 0;
        for (int32_t ne : h.n_edges) {
            if (ne < 2) {
                throw fail("head " + h.name + ": fewer than 2 edges");
            }
            h.max_edges = std::max(h.max_edges, ne);
            se += ne;
            sr += ne - 1;
        }
        if (fe.size() != se || fr.size() != sr) {
            throw fail("head " + h.name + ": edges / rates lengths disagree with n_edges");
        }
        h.edges.assign((size_t) nv * h.max_edges, std::numeric_limits<double>::infinity());
        h.rates.assign((size_t) nv * (h.max_edges - 1), 0.0f);
        size_t oe = 0, orr = 0;
        for (int32_t v = 0; v < nv; ++v) {
            const int32_t ne = h.n_edges[v];
            for (int32_t e = 0; e < ne; ++e) {
                h.edges[(size_t) v * h.max_edges + e] = fe[oe + e];
                if (e > 0 && !(fe[oe + e] > fe[oe + e - 1])) {
                    throw fail("head " + h.name + ": edges must increase strictly");
                }
            }
            for (int32_t e = 0; e < h.max_edges - 1; ++e) {
                const float r = fr[orr + std::min(e, ne - 2)];
                h.rates[(size_t) v * (h.max_edges - 1) + e] = r;
                if (e < ne - 1 && (!(r >= 0.0f && r <= 1.0f) || (e > 0 && r < fr[orr + e - 1]))) {
                    throw fail("head " + h.name + ": rates must be nondecreasing in [0, 1]");
                }
            }
            oe += ne;
            orr += ne - 1;
        }

        const std::string t = "head." + std::to_string(i) + ".";
        h.w1 = tensor(t + "w1");
        h.b1 = tensor(t + "b1");
        h.w2 = tensor(t + "w2");
        h.b2 = tensor(t + "b2");
        if (h.w1->type != h.w2->type || (h.w1->type != GGML_TYPE_F16 && h.w1->type != GGML_TYPE_F32) ||
                h.b1->type != GGML_TYPE_F32 || h.b2->type != GGML_TYPE_F32) {
            throw fail("head " + h.name + ": w1 / w2 must both be F16 or F32, b1 / b2 F32");
        }
        h.w_f16 = h.w1->type == GGML_TYPE_F16;
        for (const ggml_tensor * t : { h.w1, h.w2 }) {
            auto & dst = t == h.w1 ? h.w1_f32 : h.w2_f32;
            dst.resize(ggml_nelements(t));
            if (h.w_f16) {
                ggml_fp16_to_fp32_row((const ggml_fp16_t *) t->data, dst.data(), ggml_nelements(t));
            } else {
                std::memcpy(dst.data(), t->data, ggml_nbytes(t));
            }
        }
        if (h.w1->ne[0] != h.d_in || h.w1->ne[1] != h.hidden || ggml_nelements(h.b1) != h.hidden ||
                h.w2->ne[0] != h.hidden || h.w2->ne[1] != n_out || ggml_nelements(h.b2) != n_out ||
                !ggml_is_contiguous(h.w1) || !ggml_is_contiguous(h.w2)) {
            throw fail("head " + h.name + ": tensor shapes do not match d_in / hidden / visits x n_expert");
        }
        res->heads.push_back(std::move(h));

        // the stored probes: the CPU reference must reproduce them
        const auto px  = get_arr(k + "probe.x",   GGUF_TYPE_FLOAT32, (float *) nullptr);
        const auto pid = get_arr(k + "probe.ids", GGUF_TYPE_INT32,   (int32_t *) nullptr);
        const auto praw= get_arr(k + "probe.raw", GGUF_TYPE_FLOAT32, (float *) nullptr);
        const auto pp  = get_arr(k + "probe.p",   GGUF_TYPE_FLOAT32, (float *) nullptr);
        const auto & hh = res->heads.back();
        const size_t per = (size_t) nv * res->top_k;
        if (px.empty() || px.size() % hh.d_in || pid.size() != px.size() / hh.d_in * per || praw.size() != pid.size() ||
                pp.size() != pid.size()) {
            throw fail("head " + hh.name + ": malformed probes");
        }
        llama_shadow_head_result r;
        for (size_t n = 0; n < px.size() / hh.d_in; ++n) {
            res->eval_cpu(i, px.data() + n * hh.d_in, r);
            for (size_t q = 0; q < per; ++q) {
                if (r.ids[q] != pid[n * per + q] || r.p[q] != pp[n * per + q] ||
                        std::fabs(r.raw[q] - praw[n * per + q]) > 1e-4f) {
                    throw fail("head " + hh.name + ": probe " + std::to_string(n) + " mismatch (id " +
                            std::to_string(r.ids[q]) + " vs " + std::to_string(pid[n * per + q]) + ")");
                }
            }
        }
    }
    return res;
}

bool llama_shadow_heads::init_taps(ggml_backend_dev_t device, uint32_t rows) {
    if (taps_ready()) {
        return true;
    }
    if (taps.empty() || !device || rows == 0 || taps_ctx || store_ctx) {   // empty, or an earlier attempt failed
        return false;
    }
    // as the shadow: the projections in a weights buffer (the target graph reads them as weights), the stores in a
    // plain buffer of the same device, zeroed
    ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead() * 3 * taps.size() + 1024, /*.mem_buffer =*/ nullptr,
                            /*.no_alloc =*/ true };
    taps_ctx = ggml_init(ip);
    ggml_init_params sp = { /*.mem_size =*/ ggml_tensor_overhead() * taps.size() + 1024, /*.mem_buffer =*/ nullptr,
                            /*.no_alloc =*/ true };
    store_ctx = ggml_init(sp);
    for (auto & t : taps) {
        if (t.mean) {
            t.d_mean    = ggml_dup_tensor(taps_ctx, t.mean);
            ggml_format_name(t.d_mean,    "tap_mean-%d", t.anchor);
        }
        if (t.stdev) {
            t.d_std     = ggml_dup_tensor(taps_ctx, t.stdev);
            ggml_format_name(t.d_std,     "tap_std-%d", t.anchor);
        }
        if (t.basis_t) {
            t.d_basis_t = ggml_dup_tensor(taps_ctx, t.basis_t);
            ggml_format_name(t.d_basis_t, "tap_basis_t-%d", t.anchor);
        }
        t.store     = ggml_new_tensor_2d(store_ctx, GGML_TYPE_F32, version == 3 ? t.row_width : anchor_dim, rows);
        ggml_format_name(t.store,     "anchor_store-%d", t.anchor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
    taps_buf  = ggml_get_first_tensor(taps_ctx) ? ggml_backend_alloc_ctx_tensors_from_buft(taps_ctx, buft)
                                                : ggml_backend_buft_alloc_buffer(buft, 64);   // version 3, full inputs
    store_buf = ggml_backend_alloc_ctx_tensors_from_buft(store_ctx, buft);
    if (!taps_buf || !store_buf) {
        LLAMA_LOG_WARN("%s: cannot allocate the taps' device buffers\n", __func__);
        return false;
    }
    ggml_backend_buffer_set_usage(taps_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(store_buf, 0);
    for (auto & t : taps) {
        if (t.d_mean) {
            ggml_backend_tensor_set(t.d_mean,    t.mean->data,    0, ggml_nbytes(t.mean));
        }
        if (t.d_std) {
            ggml_backend_tensor_set(t.d_std,     t.stdev->data,     0, ggml_nbytes(t.stdev));
        }
        if (t.d_basis_t) {
            ggml_backend_tensor_set(t.d_basis_t, t.basis_t->data, 0, ggml_nbytes(t.basis_t));
        }
    }
    return true;
}

ggml_tensor * llama_shadow_heads::build_tap_projection(ggml_context * ctx, ggml_tensor * x, int32_t ti) const {
    const auto & t = taps.at(ti);
    if (version == 3) {
        // [z | x] per token: x = h / rms(h) (no gain), z = (x - mu) @ P for rNNN inputs
        GGML_ASSERT(x->ne[0] == t.width);
        ggml_tensor * xr = ggml_rms_norm(ctx, x, (float) t.norm_eps);
        if (anchor_dim == 0) {
            return xr;
        }
        GGML_ASSERT(t.d_basis_t && t.d_mean);
        ggml_tensor * z = ggml_mul_mat(ctx, t.d_basis_t, ggml_sub(ctx, xr, t.d_mean));
        ggml_prec_set_acc(z, GGML_PREC_F32);
        return ggml_concat(ctx, z, xr, 0);
    }
    GGML_ASSERT(t.d_basis_t && x->ne[0] == t.width);
    ggml_tensor * xn = ggml_div(ctx, ggml_sub(ctx, x, t.d_mean), t.d_std);
    ggml_tensor * z  = ggml_mul_mat(ctx, t.d_basis_t, xn);
    ggml_prec_set_acc(z, GGML_PREC_F32);
    return z;
}

void llama_shadow_heads::project_cpu(int32_t ti, const float * x, float * z) const {
    const auto & t = taps.at(ti);
    if (version == 3) {   // z [anchor_dim] then x [width]
        double ss = 0.0;
        for (int32_t i = 0; i < t.width; ++i) {
            ss += (double) x[i] * x[i];
        }
        const double inv = 1.0 / std::sqrt(ss / t.width + t.norm_eps);
        std::vector<double> xr(t.width);
        for (int32_t i = 0; i < t.width; ++i) {
            xr[i] = x[i] * inv;
            z[anchor_dim + i] = (float) xr[i];
        }
        if (anchor_dim > 0) {
            const float * mu = (const float *) t.mean->data, * b = (const float *) t.basis_t->data;
            for (int32_t r = 0; r < anchor_dim; ++r) {
                double acc = 0.0;
                for (int32_t i = 0; i < t.width; ++i) {
                    acc += (double) b[(size_t) r * t.width + i] * (xr[i] - mu[i]);
                }
                z[r] = (float) acc;
            }
        }
        return;
    }
    const float * mean = (const float *) t.mean->data, * sd = (const float *) t.stdev->data;
    const float * b = (const float *) t.basis_t->data;   // [anchor_dim][width]
    std::vector<double> xn(t.width);
    for (int32_t i = 0; i < t.width; ++i) {
        xn[i] = ((double) x[i] - mean[i]) / sd[i];
    }
    for (int32_t r = 0; r < anchor_dim; ++r) {
        double acc = 0.0;
        const float * row = b + (size_t) r * t.width;
        for (int32_t i = 0; i < t.width; ++i) {
            acc += (double) row[i] * xn[i];
        }
        z[r] = (float) acc;
    }
}

bool llama_shadow_heads::same_tap(const llama_shadow_tap & a, const llama_shadow_tap & b) {
    auto same = [](const ggml_tensor * x, const ggml_tensor * y) {
        if (!x || !y) {
            return x == y;
        }
        return ggml_are_same_shape(x, y) && x->type == y->type && std::memcmp(x->data, y->data, ggml_nbytes(x)) == 0;
    };
    return a.anchor == b.anchor && a.visit == b.visit && a.row_width == b.row_width && a.norm_eps == b.norm_eps &&
           same(a.mean, b.mean) && same(a.stdev, b.stdev) && same(a.basis_t, b.basis_t);
}

void llama_shadow_heads::gather_cpu(int32_t hi, const std::vector<const float *> & rows, llama_pos pos, float * in, float * xa) const {
    const llama_shadow_head & h = heads[hi];
    const int32_t rw = taps.at(h.fire_anchor).row_width, d_cur = (int32_t) h.input_anchor.size() * h.in_dim;
    const int32_t n_ctx = std::min<int32_t>(h.context, pos);
    for (size_t ia = 0; ia < h.input_anchor.size(); ++ia) {
        const float * st = rows[h.input_anchor[ia]] + h.in_off;
        for (int32_t c = 0; c < h.in_dim; ++c) {
            in[ia * h.in_dim + c] = st[(size_t) pos * rw + c];
            if (h.context > 0) {
                float acc = 0.0f;   // as the kernel: F32, rows pos - 1 .. pos - n_ctx in order
                for (int32_t s = 1; s <= n_ctx; ++s) {
                    acc += st[(size_t) (pos - s) * rw + c];
                }
                in[d_cur + ia * h.in_dim + c] = n_ctx > 0 ? acc / (float) n_ctx : 0.0f;
            }
        }
    }
    const float * x = rows[h.fire_anchor] + (size_t) pos * rw + anchor_dim;
    std::copy(x, x + width, xa);
}

void llama_shadow_heads::eval_cpu_v3(int32_t hi, const float * in, const float * xa, llama_shadow_head_result & r) const {
    const llama_shadow_head & h = heads[hi];
    const int32_t nL = h.n_visits(), E = n_expert, k = top_k, H = h.hidden, D = h.d_in, Wd = width;
    const float * Ub = (const float *) h.Ub->data, * Vb = (const float *) h.Vb->data;
    const float * sc = (const float *) h.s->data, * bb = (const float *) h.b->data;
    std::vector<double> hid(H), lg(E);
    r.n_visits = nL;
    r.k = k;
    r.ids.assign((size_t) nL * k, -1);
    r.raw.assign((size_t) nL * k, 0.0f);
    r.p.assign((size_t) nL * k, 0.0f);
    r.n_keep.assign(nL, 0);
    std::vector<int32_t> order(E);
    for (int32_t l = 0; l < nL; ++l) {
        for (int32_t o = 0; o < H; ++o) {
            double acc = Ub[(size_t) l * H + o];
            const float * row = h.U_f32.data() + ((size_t) l * H + o) * D;
            for (int32_t i = 0; i < D; ++i) {
                acc += (double) row[i] * (double) in[i];
            }
            hid[o] = 0.5 * acc * (1.0 + std::erf(acc / std::sqrt(2.0)));
        }
        for (int32_t e = 0; e < E; ++e) {
            double prior = bb[(size_t) l * E + e];
            const float * wr = h.W_f32.data() + ((size_t) l * E + e) * Wd;
            for (int32_t i = 0; i < Wd; ++i) {
                prior += (double) wr[i] * (double) xa[i];
            }
            double mlp = Vb[(size_t) l * E + e];
            for (int32_t o = 0; o < H; ++o) {
                mlp += hid[o] * (double) h.V_f32[((size_t) l * H + o) * E + e];
            }
            lg[e] = (double) sc[l] * prior + mlp;
        }
        for (int32_t e = 0; e < E; ++e) {
            order[e] = e;
        }
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return lg[a] > lg[b] || (lg[a] == lg[b] && a < b);
        });
        for (int32_t t = 0; t < k; ++t) {
            const double v = lg[order[t]];
            const float  p = (float) (1.0 / (1.0 + std::exp(-v)));
            r.ids[(size_t) l * k + t] = order[t];
            r.raw[(size_t) l * k + t] = (float) v;
            r.p  [(size_t) l * k + t] = p;
            r.n_keep[l] += (double) p > h.gate ? 1 : 0;
        }
    }
}

void llama_shadow_heads::eval_cpu(int32_t hi, const float * x, llama_shadow_head_result & r) const {
    const llama_shadow_head & h = heads[hi];
    const int32_t nv = h.n_visits(), E = n_expert, k = top_k;
    std::vector<double> hid(h.hidden), s((size_t) nv * E);
    for (int32_t o = 0; o < h.hidden; ++o) {
        double acc = ((const float *) h.b1->data)[o];
        const float * row = h.w1_f32.data() + (size_t) o * h.d_in;
        for (int32_t i = 0; i < h.d_in; ++i) {
            acc += (double) row[i] * (double) x[i];
        }
        hid[o] = 0.5 * acc * (1.0 + std::erf(acc / std::sqrt(2.0)));
    }
    for (int32_t o = 0; o < nv * E; ++o) {
        double acc = ((const float *) h.b2->data)[o];
        const float * row = h.w2_f32.data() + (size_t) o * h.hidden;
        for (int32_t i = 0; i < h.hidden; ++i) {
            acc += (double) row[i] * hid[i];
        }
        s[o] = 1.0 / (1.0 + std::exp(-acc));
    }
    r.n_visits = nv;
    r.k = k;
    r.ids.assign((size_t) nv * k, -1);
    r.raw.assign((size_t) nv * k, 0.0f);
    r.p.assign((size_t) nv * k, 0.0f);
    r.n_keep.assign(nv, 0);
    std::vector<int32_t> order(E);
    for (int32_t v = 0; v < nv; ++v) {
        for (int32_t e = 0; e < E; ++e) {
            order[e] = e;
        }
        const double * sv = s.data() + (size_t) v * E;
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return sv[a] > sv[b] || (sv[a] == sv[b] && a < b);
        });
        for (int32_t t = 0; t < k; ++t) {
            const float sc = (float) sv[order[t]];
            const double * e = h.edges.data() + (size_t) v * h.max_edges;
            const int32_t ne = h.n_edges[v];
            const int32_t ub = (int32_t) (std::upper_bound(e, e + ne, (double) sc) - e);
            const int32_t b  = std::min(std::max(ub - 1, 0), ne - 2);
            const float   p  = h.rates[(size_t) v * (h.max_edges - 1) + b];
            r.ids[(size_t) v * k + t] = order[t];
            r.raw[(size_t) v * k + t] = sc;
            r.p  [(size_t) v * k + t] = p;
            r.n_keep[v] += (double) p > h.gate ? 1 : 0;
        }
    }
}

bool llama_shadow_heads::init_device(ggml_backend_dev_t device) {
    if (dev_ready) {
        return true;
    }
    if (!device || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    head_fn = reg ? ggml_backend_reg_get_proc_address(reg, version == 3 ? "ggml_backend_cuda_gptoss_head"
                                                                         : "ggml_backend_cuda_shadow_head") : nullptr;
    if (!head_fn) {
        return false;
    }
    ggml_init_params ip = { /*.mem_size =*/ ggml_tensor_overhead() * 16 * heads.size() + 1024, /*.mem_buffer =*/ nullptr,
                            /*.no_alloc =*/ true };
    dev_ctx = ggml_init(ip);
    dev.resize(heads.size());
    for (size_t i = 0; i < heads.size(); ++i) {
        const auto & h = heads[i];
        auto & d = dev[i];
        const int32_t nv = h.n_visits();
        d.out     = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, nv * (1 + 3 * top_k));
        if (h.kind == 3) {
            d.U  = ggml_dup_tensor(dev_ctx, h.U);
            d.Ub = ggml_dup_tensor(dev_ctx, h.Ub);
            d.V  = ggml_dup_tensor(dev_ctx, h.V);
            d.Vb = ggml_dup_tensor(dev_ctx, h.Vb);
            d.s  = ggml_dup_tensor(dev_ctx, h.s);
            d.W  = ggml_dup_tensor(dev_ctx, h.W);
            d.b  = ggml_dup_tensor(dev_ctx, h.b);
            d.scratch = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, ggml_cuda_gptoss_head_scratch(h.d_in, nv, h.hidden, n_expert));
            continue;
        }
        d.w1      = ggml_dup_tensor(dev_ctx, h.w1);
        d.b1      = ggml_dup_tensor(dev_ctx, h.b1);
        d.w2      = ggml_dup_tensor(dev_ctx, h.w2);
        d.b2      = ggml_dup_tensor(dev_ctx, h.b2);
        d.edges   = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F64, h.max_edges, nv);
        d.rates   = ggml_new_tensor_2d(dev_ctx, GGML_TYPE_F32, h.max_edges - 1, nv);
        d.n_edges = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_I32, nv);
        d.scratch = ggml_new_tensor_1d(dev_ctx, GGML_TYPE_F32, h.hidden + nv * n_expert);
    }
    dev_buf = ggml_backend_alloc_ctx_tensors_from_buft(dev_ctx, ggml_backend_dev_buffer_type(device));
    if (!dev_buf) {
        LLAMA_LOG_WARN("%s: cannot allocate the heads' device buffer\n", __func__);
        return false;
    }
    // results come back through pinned host memory (a pageable readback of these few hundred bytes cost ~0.1 ms more)
    size_t out_bytes = 0;
    for (const auto & d : dev) {
        out_bytes += GGML_PAD(ggml_nbytes(d.out), 64);
    }
    ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(device);
    host_buf = ggml_backend_buft_alloc_buffer(hbt ? hbt : ggml_backend_cpu_buffer_type(), out_bytes);
    if (!host_buf) {
        LLAMA_LOG_WARN("%s: cannot allocate the heads' result buffer\n", __func__);
        return false;
    }
    char * hbase = (char *) ggml_backend_buffer_get_base(host_buf);
    for (auto & d : dev) {
        d.host_out = (int32_t *) hbase;
        hbase += GGML_PAD(ggml_nbytes(d.out), 64);
    }
    for (size_t i = 0; i < heads.size(); ++i) {
        const auto & h = heads[i];
        auto & d = dev[i];
        if (h.kind == 3) {
            for (auto [dst, src] : { std::pair{ d.U, h.U }, { d.Ub, h.Ub }, { d.V, h.V }, { d.Vb, h.Vb }, { d.s, h.s },
                                     { d.W, h.W }, { d.b, h.b } }) {
                ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
            }
            continue;
        }
        ggml_backend_tensor_set(d.w1, h.w1->data, 0, ggml_nbytes(h.w1));
        ggml_backend_tensor_set(d.b1, h.b1->data, 0, ggml_nbytes(h.b1));
        ggml_backend_tensor_set(d.w2, h.w2->data, 0, ggml_nbytes(h.w2));
        ggml_backend_tensor_set(d.b2, h.b2->data, 0, ggml_nbytes(h.b2));
        ggml_backend_tensor_set(d.edges, h.edges.data(), 0, ggml_nbytes(d.edges));
        ggml_backend_tensor_set(d.rates, h.rates.data(), 0, ggml_nbytes(d.rates));
        ggml_backend_tensor_set(d.n_edges, h.n_edges.data(), 0, ggml_nbytes(d.n_edges));
    }
    // finish() waits on an event recorded after the readback: with cudaEventBlockingSync (0008's registry proc) the head
    // thread sleeps while the stream waits for the tap and runs the head, instead of spinning a core in a stream sync
    using event_new_t = ggml_backend_event_t (*)(ggml_backend_dev_t);
    auto new_blocking = reg ? (event_new_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_event_new_blocking") : nullptr;
    for (auto & d : dev) {
        d.done = new_blocking ? new_blocking(device) : ggml_backend_event_new(device);
        if (!d.done) {
            LLAMA_LOG_WARN("%s: cannot create the heads' completion events\n", __func__);
            return false;
        }
    }
    dev_ready = true;
    return true;
}

bool llama_shadow_heads::launch(int32_t hi, ggml_backend_t backend, const std::vector<ggml_tensor *> & stores, llama_pos pos) {
    if (!dev_ready || hi < 0 || hi >= (int32_t) heads.size() || !backend) {
        return false;
    }
    const auto & h = heads[hi];
    auto & d = dev[hi];
    if (h.kind == 3) {
        ggml_cuda_gptoss_head_args g = {};
        g.n_inputs = (int32_t) h.input_anchor.size();
        const int32_t rw = taps.at(h.fire_anchor).row_width;
        for (int32_t i = 0; i <= g.n_inputs; ++i) {
            const int32_t j = i < g.n_inputs ? h.input_anchor[i] : h.fire_anchor;
            if (j >= (int32_t) stores.size() || !stores[j] || stores[j]->type != GGML_TYPE_F32 || stores[j]->ne[0] != rw ||
                    pos < 0 || pos >= stores[j]->ne[1] || !ggml_is_contiguous(stores[j])) {
                return false;
            }
            (i < g.n_inputs ? g.stores[i] : g.fire_store) = (const float *) stores[j]->data;
        }
        g.row_stride = rw;
        g.in_off     = h.in_off;
        g.in_dim     = h.in_dim;
        g.x_off      = anchor_dim;
        g.width      = width;
        g.pos        = pos;
        g.context    = h.context;
        g.n_layers   = h.n_visits();
        g.hidden     = h.hidden;
        g.n_expert   = n_expert;
        g.top_k      = top_k;
        g.w_f16      = h.w_f16 ? 1 : 0;
        g.U  = d.U->data;
        g.Ub = (const float *) d.Ub->data;
        g.V  = d.V->data;
        g.Vb = (const float *) d.Vb->data;
        g.s  = (const float *) d.s->data;
        g.W  = d.W->data;
        g.b  = (const float *) d.b->data;
        g.gate    = h.gate;
        g.scratch = (float *) d.scratch->data;
        g.out     = (int32_t *) d.out->data;
        if (!((ggml_backend_cuda_gptoss_head_t) head_fn)(backend, &g)) {
            return false;
        }
        ggml_backend_tensor_get_async(backend, d.out, d.host_out, 0, ggml_nbytes(d.out));
        ggml_backend_event_record(d.done, backend);
        return true;
    }
    ggml_cuda_shadow_head_args a = {};
    a.n_inputs = (int32_t) h.inputs.size();
    for (int32_t i = 0; i < a.n_inputs; ++i) {
        const int32_t j = h.input_anchor[i];
        if (j >= (int32_t) stores.size() || !stores[j] || stores[j]->type != GGML_TYPE_F32 ||
                stores[j]->ne[0] != anchor_dim || pos < 0 || pos >= stores[j]->ne[1]) {
            return false;
        }
        a.inputs[i] = (const float *) ((const char *) stores[j]->data + (size_t) pos * stores[j]->nb[1]);
    }
    a.in_dim     = anchor_dim;
    a.hidden     = h.hidden;
    a.n_visits   = h.n_visits();
    a.n_expert   = n_expert;
    a.top_k      = top_k;
    a.max_edges  = h.max_edges;
    a.w_f16      = h.w_f16 ? 1 : 0;
    a.w1         = d.w1->data;
    a.b1         = (const float *) d.b1->data;
    a.w2         = d.w2->data;
    a.b2         = (const float *) d.b2->data;
    a.edges      = (const double *) d.edges->data;
    a.rates      = (const float *) d.rates->data;
    a.n_edges    = (const int32_t *) d.n_edges->data;
    a.gate       = h.gate;
    a.scratch    = (float *) d.scratch->data;
    a.out        = (int32_t *) d.out->data;
    if (!((ggml_backend_cuda_shadow_head_t) head_fn)(backend, &a)) {
        return false;
    }
    ggml_backend_tensor_get_async(backend, d.out, d.host_out, 0, ggml_nbytes(d.out));
    ggml_backend_event_record(d.done, backend);
    return true;
}

bool llama_shadow_heads::finish(int32_t hi, ggml_backend_t backend, llama_shadow_head_result & r) {
    if (!dev_ready || hi < 0 || hi >= (int32_t) heads.size()) {
        return false;
    }
    GGML_UNUSED(backend);
    ggml_backend_event_synchronize(dev[hi].done);
    const auto & h = heads[hi];
    const int32_t * o = dev[hi].host_out;
    const int32_t nv = h.n_visits(), k = top_k, stride = 1 + 3 * k;
    r.n_visits = nv;
    r.k = k;
    r.ids.resize((size_t) nv * k);
    r.raw.resize((size_t) nv * k);
    r.p.resize((size_t) nv * k);
    r.n_keep.resize(nv);
    for (int32_t v = 0; v < nv; ++v) {
        const int32_t * ov = o + (size_t) v * stride;
        r.n_keep[v] = ov[0];
        for (int32_t t = 0; t < k; ++t) {
            const int32_t id = ov[1 + t];
            if (id < 0 || id >= n_expert) {
                return false;
            }
            r.ids[(size_t) v * k + t] = id;
            std::memcpy(&r.raw[(size_t) v * k + t], &ov[1 + k + t], sizeof(float));
            std::memcpy(&r.p  [(size_t) v * k + t], &ov[1 + 2 * k + t], sizeof(float));
        }
    }
    return true;
}
