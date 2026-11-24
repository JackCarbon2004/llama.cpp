#include "llama.h"
#include "llama-shadow.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct npy_array {
    std::string descr;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;

    int64_t nelements() const {
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        return n;
    }

    const int32_t * as_i32() const {
        if (descr != "<i4" && descr != "|i4") {
            throw std::runtime_error("expected <i4 array, got " + descr);
        }
        return reinterpret_cast<const int32_t *>(data.data());
    }

    const float * as_f32() const {
        if (descr != "<f4" && descr != "|f4") {
            throw std::runtime_error("expected <f4 array, got " + descr);
        }
        return reinterpret_cast<const float *>(data.data());
    }
};

static uint16_t read_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static uint32_t read_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static npy_array parse_npy(const uint8_t * buf, size_t size) {
    if (size < 10 || std::memcmp(buf, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("invalid NPY magic");
    }
    const uint8_t major = buf[6];
    size_t hdr_len = 0;
    size_t hdr_off = 0;
    if (major == 1) {
        hdr_len = read_u16(buf + 8);
        hdr_off = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) {
            throw std::runtime_error("truncated NPY v2 header");
        }
        hdr_len = read_u32(buf + 8);
        hdr_off = 12;
    } else {
        throw std::runtime_error("unsupported NPY version");
    }
    if (hdr_off + hdr_len > size) {
        throw std::runtime_error("NPY header exceeds buffer");
    }
    const std::string hdr(reinterpret_cast<const char *>(buf + hdr_off), hdr_len);

    npy_array arr;
    // Extract 'descr': '...'
    {
        const size_t k = hdr.find("'descr'");
        if (k == std::string::npos) {
            throw std::runtime_error("NPY header missing descr");
        }
        const size_t q1 = hdr.find('\'', hdr.find(':', k) + 1);
        const size_t q2 = hdr.find('\'', q1 + 1);
        arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }
    // Extract 'shape': (d0, d1, ...)
    {
        const size_t k = hdr.find("'shape'");
        if (k == std::string::npos) {
            throw std::runtime_error("NPY header missing shape");
        }
        const size_t p1 = hdr.find('(', k);
        const size_t p2 = hdr.find(')', p1 + 1);
        std::string inner = hdr.substr(p1 + 1, p2 - p1 - 1);
        size_t pos = 0;
        while (pos < inner.size()) {
            while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',')) {
                ++pos;
            }
            if (pos >= inner.size()) {
                break;
            }
            char * end = nullptr;
            const long long v = std::strtoll(inner.c_str() + pos, &end, 10);
            arr.shape.push_back((int64_t) v);
            pos = (size_t) (end - inner.c_str());
        }
    }

    const size_t data_off = hdr_off + hdr_len;
    arr.data.assign(buf + data_off, buf + size);
    return arr;
}

// Minimal uncompressed ZIP (NPZ from numpy.savez) reader
static std::map<std::string, npy_array> load_npz(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("failed to open NPZ file: " + path);
    }
    const size_t fsize = (size_t) f.tellg();
    f.seekg(0);
    std::vector<uint8_t> raw(fsize);
    if (!f.read(reinterpret_cast<char *>(raw.data()), fsize)) {
        throw std::runtime_error("failed to read NPZ file: " + path);
    }

    // Locate End of Central Directory (0x06054b50)
    size_t eocd = std::string::npos;
    const size_t min_off = fsize > 65557 ? fsize - 65557 : 0;
    for (size_t i = fsize - 22; i >= min_off; --i) {
        if (read_u32(raw.data() + i) == 0x06054b50u) {
            eocd = i;
            break;
        }
        if (i == 0) {
            break;
        }
    }
    if (eocd == std::string::npos) {
        throw std::runtime_error("NPZ missing ZIP EOCD: " + path);
    }

    const uint16_t n_entries = read_u16(raw.data() + eocd + 10);
    const uint32_t cd_off    = read_u32(raw.data() + eocd + 16);

    std::map<std::string, npy_array> result;
    size_t p = cd_off;
    for (uint16_t idx = 0; idx < n_entries; ++idx) {
        if (p + 46 > fsize || read_u32(raw.data() + p) != 0x02014b50u) {
            throw std::runtime_error("invalid ZIP central directory entry");
        }
        const uint16_t method    = read_u16(raw.data() + p + 10);
        const uint32_t comp_sz   = read_u32(raw.data() + p + 20);
        const uint32_t uncomp_sz = read_u32(raw.data() + p + 24);
        const uint16_t name_len  = read_u16(raw.data() + p + 28);
        const uint16_t extra_len = read_u16(raw.data() + p + 30);
        const uint16_t comm_len  = read_u16(raw.data() + p + 32);
        const uint32_t loc_off   = read_u32(raw.data() + p + 42);

        if (method != 0) {
            throw std::runtime_error("compressed NPZ entries are not supported (expected np.savez STORE)");
        }
        std::string name(reinterpret_cast<const char *>(raw.data() + p + 46), name_len);
        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name.resize(name.size() - 4);
        }
        p += 46 + name_len + extra_len + comm_len;

        if (loc_off + 30 > fsize || read_u32(raw.data() + loc_off) != 0x04034b50u) {
            throw std::runtime_error("invalid ZIP local file header");
        }
        const uint16_t loc_name  = read_u16(raw.data() + loc_off + 26);
        const uint16_t loc_extra = read_u16(raw.data() + loc_off + 28);
        const size_t data_off    = (size_t) loc_off + 30 + loc_name + loc_extra;
        if (data_off + comp_sz > fsize || comp_sz != uncomp_sz) {
            throw std::runtime_error("truncated ZIP entry data for " + name);
        }
        result.emplace(std::move(name), parse_npy(raw.data() + data_off, uncomp_sz));
    }
    return result;
}

struct residual_capture {
    std::map<std::string, std::vector<float>> tensors;
};

static bool capture_residuals_cb(ggml_tensor * t, bool ask, void * user_data) {
    static const char * const wanted[] = {
        "residual_embedding_position",
        "residual_after_block0",
        "residual_after_prelude",
        "residual_after_core_pass_1",
        "residual_after_core_pass_2",
        "residual_after_core_pass_3",
        "residual_after_coda",
    };
    const char * name = ggml_get_name(t);
    bool match = false;
    for (const char * w : wanted) {
        if (std::strcmp(name, w) == 0) {
            match = true;
            break;
        }
    }
    if (ask) {
        return match;
    }
    if (match && t->type == GGML_TYPE_F32) {
        auto * cap = static_cast<residual_capture *>(user_data);
        std::vector<float> buf((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        cap->tensors[name] = std::move(buf);
    }
    return true;
}

static void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "Usage: %s --model <shadow.gguf> --fixture <ref.npz> [options]\n"
        "  --mode full|incremental|prefill-inc   (default: full)\n"
        "  --prefill-len N                       (for prefill-inc, default: T/2)\n"
        "  --cpu                                 run on CPU only (n_gpu_layers=0)\n"
        "  --kv-f16                              use F16 KV cache (default: F32)\n"
        "  --check-residuals                     compare named residual checkpoints (full mode)\n"
        "  --allow-diff                          return 0 even when top-k sets differ (e.g. F16)\n"
        "  --bench N                             time N incremental single-token decodes after prefill\n",
        argv0);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string fixture_path;
    std::string mode = "full";
    int32_t prefill_len = -1;
    bool use_cpu = false;
    bool kv_f16 = false;
    bool check_residuals = false;
    bool allow_diff = false;
    int32_t bench_steps = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--fixture" && i + 1 < argc) {
            fixture_path = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--prefill-len" && i + 1 < argc) {
            prefill_len = std::atoi(argv[++i]);
        } else if (arg == "--cpu") {
            use_cpu = true;
        } else if (arg == "--kv-f16") {
            kv_f16 = true;
        } else if (arg == "--check-residuals") {
            check_residuals = true;
        } else if (arg == "--allow-diff") {
            allow_diff = true;
        } else if (arg == "--bench" && i + 1 < argc) {
            bench_steps = std::atoi(argv[++i]);
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }
    if (model_path.empty() || fixture_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    llama_backend_init();

    try {
        const auto npz = load_npz(fixture_path);
        const auto & tok_arr   = npz.at("token_ids");
        const auto & pos_arr   = npz.at("positions");
        const auto & logit_arr = npz.at("logits");
        const auto & prob_arr  = npz.at("probabilities");
        const auto & topk_arr  = npz.at("topk_ids");

        const int32_t T = (int32_t) tok_arr.shape.at(0);
        const int32_t V = (int32_t) logit_arr.shape.at(1);
        const int32_t E = (int32_t) logit_arr.shape.at(2);
        const int32_t K = (int32_t) topk_arr.shape.at(2);

        const int32_t * tokens = tok_arr.as_i32();
        const int32_t * pos    = pos_arr.as_i32();
        const float   * ref_logits = logit_arr.as_f32();
        const float   * ref_probs  = prob_arr.as_f32();
        const int32_t * ref_topk   = topk_arr.as_i32();

        residual_capture cap;
        llama_shadow_params sparams;
        sparams.n_gpu_layers      = use_cpu ? 0 : 999;
        sparams.type_k            = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        sparams.type_v            = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        sparams.keep_full_outputs = true;
        if (check_residuals && mode == "full") {
            sparams.cb_eval    = capture_residuals_cb;
            sparams.cb_eval_ud = &cap;
        }

        auto shadow = llama_shadow::create(model_path, sparams);

        if (shadow->n_visits() != V || shadow->n_expert() != E || shadow->n_expert_used() != K) {
            std::fprintf(stderr, "Shape mismatch: model=(V=%d, E=%d, K=%d) fixture=(V=%d, E=%d, K=%d)\n",
                    shadow->n_visits(), shadow->n_expert(), shadow->n_expert_used(), V, E, K);
            return 1;
        }

        // Verify schedule arrays against fixture
        if (npz.count("visit_physical_layer") && npz.count("visit_pass") && npz.count("visit_target_slot")) {
            const int32_t * f_phys = npz.at("visit_physical_layer").as_i32();
            const int32_t * f_pass = npz.at("visit_pass").as_i32();
            const int32_t * f_slot = npz.at("visit_target_slot").as_i32();
            for (int32_t v = 0; v < V; ++v) {
                if ((int32_t) shadow->schedule_phys()[v] != f_phys[v] ||
                    (int32_t) shadow->schedule_pass()[v] != f_pass[v] ||
                    (int32_t) shadow->schedule_target_slot()[v] != f_slot[v]) {
                    std::fprintf(stderr, "Schedule mismatch at visit %d\n", v);
                    return 1;
                }
            }
        }

        llama_shadow_output actual;
        actual.n_tokens      = T;
        actual.n_visits      = V;
        actual.n_expert      = E;
        actual.n_expert_used = K;
        actual.ids.resize((size_t) T * V * K);
        actual.scores.resize((size_t) T * V * K);
        actual.logits.resize((size_t) T * V * E);
        actual.probs.resize((size_t) T * V * E);

        auto copy_slice = [&](const llama_shadow_output & src, int32_t t_dst, int32_t n_tok) {
            std::memcpy(actual.ids.data()    + (size_t) t_dst * V * K, src.ids.data(),    (size_t) n_tok * V * K * sizeof(int32_t));
            std::memcpy(actual.scores.data() + (size_t) t_dst * V * K, src.scores.data(), (size_t) n_tok * V * K * sizeof(float));
            std::memcpy(actual.logits.data() + (size_t) t_dst * V * E, src.logits.data(), (size_t) n_tok * V * E * sizeof(float));
            std::memcpy(actual.probs.data()  + (size_t) t_dst * V * E, src.probs.data(),  (size_t) n_tok * V * E * sizeof(float));
        };

        if (mode == "full") {
            if (!shadow->eval(tokens, pos, T, actual)) {
                std::fprintf(stderr, "shadow->eval (full) failed\n");
                return 1;
            }
        } else if (mode == "incremental") {
            llama_shadow_output step;
            for (int32_t t = 0; t < T; ++t) {
                if (!shadow->eval(&tokens[t], &pos[t], 1, step)) {
                    std::fprintf(stderr, "shadow->eval (incremental step %d) failed\n", t);
                    return 1;
                }
                copy_slice(step, t, 1);
            }
        } else if (mode == "prefill-inc") {
            const int32_t P = prefill_len > 0 ? std::min(prefill_len, T) : std::max(1, T / 2);
            llama_shadow_output chunk;
            if (!shadow->eval(tokens, pos, P, chunk)) {
                std::fprintf(stderr, "shadow->eval (prefill %d) failed\n", P);
                return 1;
            }
            copy_slice(chunk, 0, P);
            for (int32_t t = P; t < T; ++t) {
                if (!shadow->eval(&tokens[t], &pos[t], 1, chunk)) {
                    std::fprintf(stderr, "shadow->eval (inc step %d) failed\n", t);
                    return 1;
                }
                copy_slice(chunk, t, 1);
            }
        } else {
            std::fprintf(stderr, "Unknown --mode %s\n", mode.c_str());
            return 2;
        }

        // Compare named residual checkpoints if requested
        if (check_residuals && mode == "full") {
            std::printf("Residual checkpoints:\n");
            for (const auto & [name, vec] : cap.tensors) {
                if (!npz.count(name)) {
                    continue;
                }
                const auto & ref = npz.at(name);
                const float * rptr = ref.as_f32();
                const size_t n = std::min(vec.size(), (size_t) ref.nelements());
                double max_err = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    max_err = std::max(max_err, (double) std::fabs(vec[i] - rptr[i]));
                }
                std::printf("  %-30s  n=%zu  max_abs_err=%.9g\n", name.c_str(), n, max_err);
            }
        }

        // Per-visit metrics
        double overall_max_logit = 0.0;
        double overall_max_prob  = 0.0;
        double overall_max_score = 0.0;
        int64_t total_exact = 0;
        int64_t total_hits  = 0;
        const int64_t total_tv = (int64_t) T * V;

        std::vector<double>  v_max_logit(V, 0.0);
        std::vector<double>  v_max_prob(V, 0.0);
        std::vector<int32_t> v_exact(V, 0);
        std::vector<int64_t> v_hits(V, 0);

        std::vector<int32_t> s_ref(K), s_act(K);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t v = 0; v < V; ++v) {
                const size_t e_off = ((size_t) t * V + v) * E;
                for (int32_t e = 0; e < E; ++e) {
                    const double dl = std::fabs((double) actual.logits[e_off + e] - (double) ref_logits[e_off + e]);
                    const double dp = std::fabs((double) actual.probs[e_off + e]  - (double) ref_probs[e_off + e]);
                    if (dl > v_max_logit[v]) v_max_logit[v] = dl;
                    if (dp > v_max_prob[v])  v_max_prob[v]  = dp;
                    if (dl > overall_max_logit) overall_max_logit = dl;
                    if (dp > overall_max_prob)  overall_max_prob  = dp;
                }

                const size_t k_off = ((size_t) t * V + v) * K;
                for (int32_t k = 0; k < K; ++k) {
                    const int32_t id = actual.ids[k_off + k];
                    const double ds = std::fabs((double) actual.scores[k_off + k] - (double) actual.probs[e_off + id]);
                    if (ds > overall_max_score) overall_max_score = ds;
                    s_ref[k] = ref_topk[k_off + k];
                    s_act[k] = id;
                }
                std::sort(s_ref.begin(), s_ref.end());
                std::sort(s_act.begin(), s_act.end());
                if (s_ref == s_act) {
                    v_exact[v]++;
                    total_exact++;
                }
                for (int32_t k = 0; k < K; ++k) {
                    if (std::binary_search(s_act.begin(), s_act.end(), s_ref[k])) {
                        v_hits[v]++;
                        total_hits++;
                    }
                }
            }
        }

        std::printf("Model: %s (%s, kv=%s)\n", model_path.c_str(), use_cpu ? "CPU" : "CUDA", kv_f16 ? "F16" : "F32");
        std::printf("Fixture: %s (mode=%s, T=%d, V=%d, E=%d, K=%d)\n", fixture_path.c_str(), mode.c_str(), T, V, E, K);
        std::printf("VRAM: weights=%.2f MiB, kv=%.2f MiB, compute=%.2f MiB, total=%.2f MiB\n",
                shadow->vram_weights_bytes() / 1048576.0,
                shadow->vram_kv_bytes()      / 1048576.0,
                shadow->vram_compute_bytes() / 1048576.0,
                (shadow->vram_weights_bytes() + shadow->vram_kv_bytes() + shadow->vram_compute_bytes()) / 1048576.0);
        std::printf("Summary: max_abs_logit_err=%.9g  max_abs_prob_err=%.9g  max_score_gather_err=%.9g\n",
                overall_max_logit, overall_max_prob, overall_max_score);
        std::printf("Top-%d agreement: exact_sets=%lld/%lld (%.4f%%)  mean_recall=%.6f\n",
                K, (long long) total_exact, (long long) total_tv,
                100.0 * total_exact / total_tv,
                (double) total_hits / (total_tv * K));

        std::printf("Per-visit:\n");
        for (int32_t v = 0; v < V; ++v) {
            std::printf("  v=%2d phys=%2u slot=%2u  max_logit_err=%.6g  max_prob_err=%.6g  exact=%d/%d  recall=%.6f\n",
                    v, shadow->schedule_phys()[v], shadow->schedule_target_slot()[v],
                    v_max_logit[v], v_max_prob[v], v_exact[v], T,
                    (double) v_hits[v] / ((double) T * K));
        }

        if (bench_steps > 0) {
            shadow->clear_kv();
            // Switch to compact mode benchmark (timed with existing shadow; note keep_full_outputs still copies logits if enabled)
            llama_shadow_output tmp;
            const int32_t p_len = std::min<int32_t>(T, (int32_t) shadow->n_ctx_train() - bench_steps - 1);
            if (p_len > 0) {
                shadow->eval(tokens, pos, p_len, tmp);
            }
            std::vector<double> ms;
            ms.reserve(bench_steps);
            for (int32_t s = 0; s < bench_steps; ++s) {
                const llama_token tok = tokens[s % T];
                const llama_pos   p   = p_len + s;
                const auto t0 = std::chrono::steady_clock::now();
                if (!shadow->eval(&tok, &p, 1, tmp)) {
                    std::fprintf(stderr, "bench step %d failed\n", s);
                    return 1;
                }
                const auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            double sum = 0.0;
            for (double x : ms) sum += x;
            std::printf("Bench (%d single-token steps after %d-tok prefill): mean=%.3f ms  median=%.3f ms  p95=%.3f ms  min=%.3f ms\n",
                    bench_steps, p_len, sum / ms.size(), ms[ms.size() / 2],
                    ms[(size_t) (0.95 * (ms.size() - 1))], ms.front());
        }

        llama_backend_free();
        return (total_exact == total_tv || allow_diff) ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
}
