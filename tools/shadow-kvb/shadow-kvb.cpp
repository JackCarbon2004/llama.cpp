// llama-shadow-kvb: parity driver for the KV-borrow gpt-oss shadow (0028; research repo llamacpp/kvb_parity.py).
//
// Runs a target (gpt-oss GGUF) and a borrow shadow (gptoss_shadow GGUF with kv_borrow tensors) on one token window and
// writes what the PyTorch reference needs to recompute the same thing:
//   <out>.logits.f32  [n, L, E] the shadow's router logits per position and layer
//   <out>.kv.f32      [L, 2, G, n, D] the target's cached K (post-rotary) and V for positions 0..n-1 (read back from the
//                     cache after the run; a position no longer in the cache is NaN)
//   <out>.json        shapes, mode, cache types and the n_kv each eval read
// Modes:
//   steps    for s = 0..n-1: snapshot the target's cells, the shadow evaluates token s alone (it reads cells < s),
//            then the target decodes token s. This is the live order (the sampling hook precedes the decode).
//   prefill  the target decodes all n tokens (one ubatch), then the shadow evaluates all n at once (query s reads
//            cells < s of the same cache). This is the controller's deferred prefill job.
//
//   llama-shadow-kvb -m target.gguf -s shadow.gguf -t tokens.i32 -n 200 --mode steps --ctk f32 --fa on -o out/run
#include "fakegpu.h"
#include "llama.h"
#include "llama-kvb.h"
#include "llama-shadow.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void usage() {
    fprintf(stderr, "usage: llama-shadow-kvb -m TARGET -s SHADOW -t TOKENS.i32 -n N [--mode steps|prefill] [--ctk f32|f16|q8_0] "
                    "[--ctv TYPE] [--fa on|off] [--ctx N] [--threads N] [--ngl N (target and shadow on the GPU)] [--ubatch N] [--swa-ring (a sliding-window ring, not full size)] -o OUT_PREFIX\n");
}

static ggml_type parse_type(const std::string & s) {
    if (s == "f32")  return GGML_TYPE_F32;
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    fprintf(stderr, "unknown cache type %s\n", s.c_str());
    exit(1);
}

int main(int argc, char ** argv) {
    std::string target_path, shadow_path, tokens_path, out, mode = "steps", ctk = "f16", ctv, fa = "on";
    int n = 0, n_ctx = 1024, threads = 4, ngl = 0, ubatch = 0;
    bool swa_ring = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(); exit(1); } return argv[++i]; };
        if      (a == "-m") target_path = next();
        else if (a == "-s") shadow_path = next();
        else if (a == "-t") tokens_path = next();
        else if (a == "-n") n = std::stoi(next());
        else if (a == "-o") out = next();
        else if (a == "--mode") mode = next();
        else if (a == "--ctk") ctk = next();
        else if (a == "--ctv") ctv = next();
        else if (a == "--fa") fa = next();
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ngl") ngl = std::stoi(next());
        else if (a == "--ubatch") ubatch = std::stoi(next());
        else if (a == "--swa-ring") swa_ring = true;
        else { usage(); return 1; }
    }
    if (target_path.empty() || shadow_path.empty() || tokens_path.empty() || out.empty() || n <= 0 ||
            (mode != "steps" && mode != "prefill")) {
        usage();
        return 1;
    }
    if (ctv.empty()) {
        ctv = ctk;
    }
    if (getenv("LLAMA_SHADOW_GGUF") || getenv("LLAMA_SHADOW_HEADS")) {
        fprintf(stderr, "unset LLAMA_SHADOW_GGUF / LLAMA_SHADOW_HEADS: this tool drives the shadow itself\n");
        return 1;
    }

    std::vector<llama_token> tokens;
    {
        std::ifstream f(tokens_path, std::ios::binary);
        int32_t t;
        while (f.read(reinterpret_cast<char *>(&t), sizeof(t))) {
            tokens.push_back(t);
        }
    }
    if ((int) tokens.size() < n) {
        fprintf(stderr, "%s has %zu tokens < n = %d\n", tokens_path.c_str(), tokens.size(), n);
        return 1;
    }

    llama_backend_init();
    llama_fakegpu_register();   // LLAMA_FAKEGPU=1: a stand-in GPU for tests (tools/shadow-fakegpu)
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(target_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", target_path.c_str());
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = std::max(n, 1);
    cp.n_ubatch        = ubatch > 0 ? ubatch : std::max(n, 1);
    cp.swa_full        = !swa_ring;   // the ring: pad256(n_swa + n_ubatch) cells, reused as positions leave the window
    cp.n_seq_max       = 1;
    cp.n_threads       = threads;
    cp.n_threads_batch = threads;
    cp.type_k          = parse_type(ctk);
    cp.type_v          = parse_type(ctv);
    cp.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf         = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create the target context\n");
        return 1;
    }

    llama_kvb_link link;
    std::string err;
    if (!llama_kvb_link_build(ctx, link, err)) {
        fprintf(stderr, "link: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "link: %s\n", link.desc.c_str());
    // --no-borrow: a token-only shadow, timed (and its logits written) in the same step order, without the link
    const bool no_borrow = getenv("KVB_NO_BORROW") != nullptr;

    llama_shadow_params sp;
    sp.n_gpu_layers      = ngl;
    sp.n_threads         = threads;
    sp.keep_full_outputs = true;
    sp.type_k = sp.type_v = GGML_TYPE_F32;
    auto shadow = llama_shadow::create(shadow_path, sp);
    if (!shadow || (shadow->kvb_kv_heads() <= 0) != no_borrow) {
        fprintf(stderr, "%s is %sa KV-borrow shadow (KVB_NO_BORROW=1 runs a token-only one)\n", shadow_path.c_str(), no_borrow ? "" : "not ");
        return 1;
    }
    const int L = shadow->n_visits(), E = shadow->n_expert();
    if (no_borrow) {
        if ((int) link.layers.size() != L) {
            fprintf(stderr, "shadow (%d layers) does not match the target (%zu)\n", L, link.layers.size());
            return 1;
        }
    } else if ((int) link.layers.size() != L || shadow->kvb_window() != link.n_swa) {
        fprintf(stderr, "shadow (%d layers, window %d) does not match the target (%zu, %d)\n", L, shadow->kvb_window(),
                link.layers.size(), link.n_swa);
        return 1;
    }
    for (int il = 0; il < L && !no_borrow; ++il) {
        if (link.layers[il].swa != shadow->kvb_sliding(il) || link.layers[il].n_head_kv != shadow->kvb_kv_heads() ||
                link.layers[il].head_dim != shadow->kvb_head_dim()) {
            fprintf(stderr, "layer %d: target and shadow disagree on the borrow geometry\n", il);
            return 1;
        }
    }
    if (!no_borrow) {
        shadow->set_kv_borrow(&link);
    }
    fprintf(stderr, "shadow loaded: %d layers, %d experts, borrow G %d D %d r %d\n", L, E, shadow->kvb_kv_heads(),
            shadow->kvb_head_dim(), shadow->kvb_queries());

    std::vector<float> logits((size_t) n * L * E, 0.0f);
    std::vector<std::vector<uint32_t>> n_kv_seen;
    llama_shadow_output so;
    auto keep = [&](int t0, int nt) {
        for (int t = 0; t < nt; ++t) {
            for (int v = 0; v < L; ++v) {
                memcpy(&logits[(((size_t) (t0 + t)) * L + v) * E], &so.logits[(((size_t) t) * L + v) * E], E * sizeof(float));
            }
        }
    };
    auto record_nkv = [&]() {
        std::vector<uint32_t> r;
        for (const auto & c : link.caches) {
            r.push_back(c.n_kv);
        }
        n_kv_seen.push_back(r);
    };

    std::vector<double> eval_ms;   // steps: wall time of each one-token shadow eval (0033: quantized-shadow timing)
    if (mode == "steps") {
        for (int s = 0; s < n; ++s) {
            llama_kvb_snapshot(ctx, link.caches);
            record_nkv();
            llama_pos p = s;
            const int64_t t0 = ggml_time_us();
            if (!shadow->eval(&tokens[s], &p, 1, so)) {
                fprintf(stderr, "shadow eval failed at %d\n", s);
                return 1;
            }
            eval_ms.push_back((ggml_time_us() - t0) / 1000.0);
            keep(s, 1);
            if (s == 0 || getenv("KVB_TRACE")) {
                fprintf(stderr, "step %d ok\n", s);
            }
            llama_batch b = llama_batch_get_one(&tokens[s], 1);
            if (llama_decode(ctx, b) != 0) {
                fprintf(stderr, "target decode failed at %d\n", s);
                return 1;
            }
            llama_synchronize(ctx);
            if (getenv("KVB_TRACE")) {
                fprintf(stderr, "decode %d ok\n", s);
            }
        }
    } else {
        llama_batch b = llama_batch_get_one(tokens.data(), n);
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "target decode failed\n");
            return 1;
        }
        llama_synchronize(ctx);
        llama_kvb_snapshot(ctx, link.caches);
        record_nkv();
        std::vector<llama_pos> pos(n);
        for (int i = 0; i < n; ++i) {
            pos[i] = i;
        }
        if (!shadow->eval(tokens.data(), pos.data(), n, so)) {
            fprintf(stderr, "shadow eval failed\n");
            return 1;
        }
        keep(0, n);
    }

    // the target's K/V by position, read back from the cache storage
    llama_kvb_snapshot(ctx, link.caches);
    const int G = link.layers[0].n_head_kv, D = link.layers[0].head_dim;
    std::vector<float> kv((size_t) L * 2 * G * n * D, NAN);
    std::vector<uint8_t> raw;
    std::vector<float> row;
    for (int il = 0; il < L; ++il) {
        const auto & src = link.layers[il];
        const auto & st  = link.caches[src.cache];
        for (int w = 0; w < 2; ++w) {
            ggml_tensor * t = w == 0 ? src.k : src.v;
            raw.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
            const auto * tt = ggml_get_type_traits(t->type);
            auto to_f32 = [&](const uint8_t * x, float * y, int64_t k) {
                if (t->type == GGML_TYPE_F32) {
                    memcpy(y, x, k * sizeof(float));   // F32 has no to_float
                } else {
                    tt->to_float(x, y, k);
                }
            };
            const bool trans = w == 1 && src.v_trans;
            if (!trans) {
                row.resize(t->ne[0]);
                for (uint32_t c = 0; c < st.n_kv; ++c) {
                    const llama_pos p = st.cell_pos[c];
                    if (p < 0 || p >= n) {
                        continue;
                    }
                    to_f32(raw.data() + c * t->nb[1], row.data(), t->ne[0]);
                    for (int g = 0; g < G; ++g) {
                        memcpy(&kv[((((size_t) il * 2 + w) * G + g) * n + p) * D], &row[(size_t) g * D], D * sizeof(float));
                    }
                }
            } else {
                // transposed V (llama_kv_cache::get_v, v_trans): the tensor is declared [n_embd_v_gqa, kv_size] but holds
                // channel r's kv_size cells contiguously at r * kv_size
                const int64_t kvs = src.kv_size;
                row.resize(kvs);
                for (int64_t r = 0; r < t->ne[0]; ++r) {
                    to_f32(raw.data() + ggml_row_size(t->type, kvs) * r, row.data(), kvs);
                    const int g = (int) (r / D), d = (int) (r % D);
                    if (g >= G) {
                        continue;
                    }
                    for (uint32_t c = 0; c < st.n_kv; ++c) {
                        const llama_pos p = st.cell_pos[c];
                        if (p >= 0 && p < n) {
                            kv[((((size_t) il * 2 + w) * G + g) * n + p) * D + d] = row[c];
                        }
                    }
                }
            }
        }
    }

    auto write = [&](const std::string & path, const std::vector<float> & v) {
        FILE * f = fopen(path.c_str(), "wb");
        if (!f || fwrite(v.data(), sizeof(float), v.size(), f) != v.size()) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            exit(1);
        }
        fclose(f);
    };
    write(out + ".logits.f32", logits);
    write(out + ".kv.f32", kv);
    {
        FILE * f = fopen((out + ".json").c_str(), "w");
        fprintf(f, "{\"n\": %d, \"layers\": %d, \"experts\": %d, \"kv_heads\": %d, \"head_dim\": %d, \"queries\": %d, "
                   "\"window\": %d, \"mode\": \"%s\", \"ctk\": \"%s\", \"ctv\": \"%s\", \"fa\": \"%s\", \"link\": \"%s\", "
                   "\"sliding\": [", n, L, E, G, D, no_borrow ? 0 : shadow->kvb_queries(), link.n_swa, mode.c_str(), ctk.c_str(),
                ctv.c_str(), fa.c_str(), link.desc.c_str());
        for (int il = 0; il < L; ++il) {
            fprintf(f, "%s%d", il ? ", " : "", link.layers[il].swa ? 1 : 0);
        }
        fprintf(f, "], \"n_kv_first\": [");
        for (size_t c = 0; c < n_kv_seen.front().size(); ++c) {
            fprintf(f, "%s%u", c ? ", " : "", n_kv_seen.front()[c]);
        }
        fprintf(f, "], \"n_kv_last\": [");
        for (size_t c = 0; c < n_kv_seen.back().size(); ++c) {
            fprintf(f, "%s%u", c ? ", " : "", n_kv_seen.back()[c]);
        }
        double med = 0.0, mean = 0.0;
        if (eval_ms.size() > 16) {   // after 16 warm-up steps
            std::vector<double> e(eval_ms.begin() + 16, eval_ms.end());
            for (double x : e) { mean += x; }
            mean /= (double) e.size();
            std::sort(e.begin(), e.end());
            med = e[e.size() / 2];
        }
        fprintf(f, "], \"evals\": %zu, \"graph_builds\": %zu, \"eval_ms_median\": %.4f, \"eval_ms_mean\": %.4f}\n",
                n_kv_seen.size(), shadow->last_eval_profile().n_builds, med, mean);
        fclose(f);
    }
    fprintf(stderr, "wrote %s.{logits.f32, kv.f32, json}: n = %d, %d layers, %d experts, mode %s, graph builds %zu\n",
            out.c_str(), n, L, E, mode.c_str(), shadow->last_eval_profile().n_builds);

    if (shadow->on_cpu_runner()) {
        fprintf(stderr, "cpu runner: %s\n", shadow->cpu_runner_summary().c_str());
    }
    shadow.reset();
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
