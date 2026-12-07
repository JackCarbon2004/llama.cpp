#include "fakegpu.h"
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
#include <thread>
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

// Staged anchors (--anchor-stage DELAY_MS, line A): the store rows of every decoded position are written only when the
// shadow waits for them (llama_shadow_anchor_source), and the last anchored stage's anchors only after DELAY_MS. The
// decodes must still match the PyTorch reference (each anchor is read only after its wait), no anchor may be waited
// for before the step starts, and every chunk before the delayed stage must be released before the delayed anchors
// arrive (their hints are not held back by later passes' anchors).
struct staged_anchor_source : public llama_shadow_anchor_source {
    llama_shadow * sh      = nullptr;
    const float *  z       = nullptr; // fixture anchors [T, n_names, dim]
    int32_t        n_names = 0;
    int32_t        last_first_visit = 0;
    int32_t        delay_ms = 0;
    std::chrono::steady_clock::time_point t0;
    std::vector<std::pair<int32_t, double>> waits;   // (anchor, ms after eval start when the wait returned)

    bool wait_anchor(int32_t j, llama_pos pos_end, ggml_backend_t) override {
        if (sh->anchor_first_visit(j) == last_first_visit && delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        const int32_t r = sh->anchor_dim();
        const llama_pos p = pos_end - 1;
        std::vector<float> row(z + ((size_t) p * n_names + j) * r, z + ((size_t) p * n_names + j + 1) * r);
        const bool ok = sh->set_anchors(j, p, 1, row.data());
        waits.emplace_back(j, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return ok;
    }
};

int run_anchor_stage_test(const std::string & model_path, const npy_array & anchors, const int32_t * tokens,
                          const int32_t * pos, const int32_t * ref_topk, const float * ref_logits, int32_t T, int32_t E,
                          int32_t prefill_len, bool use_cpu, bool kv_f16, const std::string & spec, int32_t delay_ms,
                          bool lean, bool fused) {
    llama_shadow_params p;
    p.n_gpu_layers = use_cpu ? 0 : 999;
    p.type_k       = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    p.type_v       = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    p.topk_logits  = true;
    p.lean_graph   = lean;
    p.fused_graph  = fused;
    std::printf("Anchor stage test: %s graph\n", fused ? "fused" : lean ? "lean" : "reference");
    auto sh = llama_shadow::create(model_path, p);
    if (!sh->reads_anchors()) {
        std::fprintf(stderr, "--anchor-stage needs a line-A shadow that reads anchors\n");
        return 2;
    }
    if (!sh->set_route_chunk_ends(sh->chunk_ends_from_spec(spec.empty() ? "pass" : spec))) {
        std::fprintf(stderr, "invalid chunk spec '%s'\n", spec.c_str());
        return 2;
    }
    const auto & ends = sh->route_chunk_ends();
    const int32_t nv = sh->n_visits(), k = sh->n_expert_used(), r = sh->anchor_dim();
    const int32_t n_names = (int32_t) anchors.shape.at(1);
    const float * z = anchors.as_f32();
    const int32_t P = prefill_len > 0 ? std::min(prefill_len, T - 1) : T / 2;

    // prefill: anchors of positions < P written up front (the controller's multi-token path waits for all of them)
    std::vector<float> rows((size_t) P * r);
    for (int32_t j = 0; j < sh->n_anchor(); ++j) {
        for (int32_t t = 0; t < P; ++t) {
            std::memcpy(rows.data() + (size_t) t * r, z + ((size_t) t * n_names + j) * r, (size_t) r * sizeof(float));
        }
        sh->set_anchors(j, pos[0], P, rows.data());
    }
    llama_shadow_output out;
    if (!sh->eval(tokens, pos, P, out)) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }

    staged_anchor_source src;
    src.sh = sh.get();
    src.z = z;
    src.n_names = n_names;
    src.delay_ms = delay_ms;
    for (int32_t j = 0; j < sh->n_anchor(); ++j) {
        src.last_first_visit = std::max(src.last_first_visit, sh->anchor_first_visit(j));
    }
    sh->set_anchor_source(&src);

    std::vector<std::pair<int32_t, double>> released;   // (chunk end, ms after eval start)
    llama_shadow_chunk_callback cb = [&](const llama_shadow_output &, int32_t, int32_t v1) {
        released.emplace_back(v1, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - src.t0).count());
    };
    size_t exact = 0, total = 0, early_waits = 0, held_back = 0, steps = 0;
    double max_err = 0.0, rel_before = 0.0, delayed_at = 0.0;
    for (int32_t t = P; t < T; ++t) {
        src.waits.clear();
        released.clear();
        src.t0 = std::chrono::steady_clock::now();
        if (!sh->eval(&tokens[t], &pos[t], 1, out, cb)) {
            std::fprintf(stderr, "staged decode %d failed\n", t);
            return 1;
        }
        steps++;
        if (src.waits.size() != (size_t) sh->n_anchor()) {
            early_waits++;
        }
        double delayed = 1e30;
        for (const auto & w : src.waits) {
            if (sh->anchor_first_visit(w.first) == src.last_first_visit) {
                delayed = std::min(delayed, w.second);
            }
        }
        for (const auto & c : released) {
            // only meaningful with a delay: without one the last anchors may well arrive before pass 2 is released
            if (delay_ms > 0 && c.first <= src.last_first_visit && c.second > delayed) {
                held_back++;
            }
            if (c.first == src.last_first_visit) {
                rel_before += c.second;
            }
        }
        delayed_at += delayed;
        for (int32_t v = 0; v < nv; ++v) {
            const int32_t * a = out.ids.data() + (size_t) v * k;
            const int32_t * b = ref_topk + ((size_t) t * nv + v) * k;
            std::vector<int32_t> sa(a, a + k), sb(b, b + k);
            std::sort(sa.begin(), sa.end());
            std::sort(sb.begin(), sb.end());
            exact += sa == sb;
            total++;
            for (int32_t j = 0; j < k; ++j) {
                const float ref = ref_logits[((size_t) t * nv + v) * E + a[j]];
                max_err = std::max(max_err, (double) std::fabs(out.topk_logits[(size_t) v * k + j] - ref));
            }
        }
    }
    std::printf("Anchor stage test (%s, kv=%s, chunks %zu, delay %d ms on the anchors of visit %d): %zu decodes, exact top-k %zu/%zu, "
                "max |topk logit - ref| = %.9g, decodes without exactly one wait per anchor = %zu, chunks released after the delayed anchors = %zu; "
                "mean ms after eval start: chunk ending at visit %d released %.3f, delayed anchors arrived %.3f\n",
            use_cpu ? "CPU" : "CUDA", kv_f16 ? "f16" : "f32", ends.size(), delay_ms, src.last_first_visit, steps, exact, total,
            max_err, early_waits, held_back, src.last_first_visit, rel_before / std::max<size_t>(1, steps),
            delayed_at / std::max<size_t>(1, steps));
    return (exact == total && early_waits == 0 && held_back == 0) ? 0 : 1;
}

// Chunked release parity (--chunks SPEC): an unchunked and a chunked shadow, both in the live configuration (compact
// outputs + top-k logits), run the same prefill and single-token decodes. Every decode's IDs, scores and top-k logits
// must be bit-identical, both in the final output and in each chunk as the chunk callback saw it.
int run_chunk_parity(const std::string & model_path, const int32_t * tokens, const int32_t * pos, int32_t T,
                     int32_t prefill_len, bool use_cpu, bool kv_f16, const std::string & spec, int32_t bench_steps,
                     bool lean, bool fused, bool hygiene) {
    llama_shadow_params p;
    p.n_gpu_layers = use_cpu ? 0 : 999;
    p.type_k       = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    p.type_v       = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    p.topk_logits  = true;
    p.lean_graph   = lean;
    p.fused_graph  = fused;
    // --hygiene: blocking-sync chunk events and top-k logit readback (the unchunked reference reads all logits, so
    // the released top-k logits are checked against it)
    p.blocking_events = hygiene;
    p.topk_readback   = hygiene;
    llama_shadow_params pa = p;
    // reference: the graph as it was (in-graph casts, query repeat, one chunk); with --fused, the lean graph
    pa.lean_graph  = fused;
    pa.fused_graph = false;
    auto a = llama_shadow::create(model_path, pa);
    auto b = llama_shadow::create(model_path, p);
    auto c = llama_shadow::create(model_path, p);   // candidate graph, unchunked (timing only)
    if (!b->set_route_chunk_ends(b->chunk_ends_from_spec(spec))) {
        std::fprintf(stderr, "invalid chunk spec '%s'\n", spec.c_str());
        return 2;
    }
    const auto & ends = b->route_chunk_ends();
    std::string es;
    for (int32_t e : ends) {
        es += (es.empty() ? "" : ",") + std::to_string(e);
    }
    const int32_t nv = a->n_visits(), k = a->n_expert_used();
    const int32_t P = prefill_len > 0 ? std::min(prefill_len, T - 1) : T / 2;
    std::printf("Chunk parity: reference = %s unchunked graph, candidate = chunked%s\n", fused ? "lean" : "original",
            fused ? " fused graph (stacked weights, fewer kernels)" : lean ? " lean graph (precast F32 weights)" : "");
    if (hygiene) {
        std::printf("Chunk parity: candidate with blocking-sync chunk events and top-k logit readback\n");
    }
    std::printf("Chunk parity: spec '%s' -> %zu chunks, ends = %s; prefill %d, decodes %d (%s, kv=%s)\n", spec.c_str(),
            ends.size(), es.c_str(), P, T - P, use_cpu ? "CPU" : "CUDA", kv_f16 ? "f16" : "f32");

    auto same = [](const llama_shadow_output & x, const llama_shadow_output & y) {
        return x.ids == y.ids &&
               x.scores.size() == y.scores.size() &&
               std::memcmp(x.scores.data(), y.scores.data(), x.scores.size() * sizeof(float)) == 0 &&
               x.topk_logits.size() == y.topk_logits.size() &&
               std::memcmp(x.topk_logits.data(), y.topk_logits.data(), x.topk_logits.size() * sizeof(float)) == 0;
    };

    llama_shadow_output oa, ob;
    if (!a->eval(tokens, pos, P, oa) || !b->eval(tokens, pos, P, ob)) {
        std::fprintf(stderr, "prefill failed\n");
        return 1;
    }
    size_t bad_prefill = same(oa, ob) ? 0 : 1;

    // snapshots of each chunk as released: ids, scores, logits for visits [v0, v1)
    std::vector<int32_t> snap_ids;
    std::vector<float>   snap_scores, snap_logits;
    std::vector<int32_t> seen_ends;
    llama_shadow_chunk_callback cb = [&](const llama_shadow_output & so, int32_t v0, int32_t v1) {
        seen_ends.push_back(v1);
        snap_ids.insert(snap_ids.end(), so.ids.begin() + (size_t) v0 * k, so.ids.begin() + (size_t) v1 * k);
        snap_scores.insert(snap_scores.end(), so.scores.begin() + (size_t) v0 * k, so.scores.begin() + (size_t) v1 * k);
        snap_logits.insert(snap_logits.end(), so.topk_logits.begin() + (size_t) v0 * k, so.topk_logits.begin() + (size_t) v1 * k);
    };
    size_t steps = 0, bad_final = 0, bad_snap = 0, bad_order = 0;
    // top-k set agreement of the candidate's decodes with the reference (the measure for a non-bit-identical candidate)
    int64_t set_total = 0, set_exact = 0, set_hits = 0;
    auto add_sets = [&](const llama_shadow_output & ref, const llama_shadow_output & cand) {
        std::vector<int32_t> r(k), s(k);
        for (size_t o = 0; o + k <= ref.ids.size() && o + k <= cand.ids.size(); o += k) {
            std::copy(ref.ids.begin() + o, ref.ids.begin() + o + k, r.begin());
            std::copy(cand.ids.begin() + o, cand.ids.begin() + o + k, s.begin());
            std::sort(r.begin(), r.end());
            std::sort(s.begin(), s.end());
            set_total++;
            set_exact += r == s ? 1 : 0;
            for (int32_t x : r) {
                set_hits += std::binary_search(s.begin(), s.end(), x) ? 1 : 0;
            }
        }
    };
    for (int32_t t = P; t < T; ++t) {
        snap_ids.clear(); snap_scores.clear(); snap_logits.clear(); seen_ends.clear();
        if (!a->eval(&tokens[t], &pos[t], 1, oa) || !b->eval(&tokens[t], &pos[t], 1, ob, cb)) {
            std::fprintf(stderr, "decode %d failed\n", t);
            return 1;
        }
        steps++;
        bad_final += same(oa, ob) ? 0 : 1;
        bad_order += seen_ends == ends ? 0 : 1;
        add_sets(oa, ob);
        // released chunks must equal the candidate's own final outputs (the reference's too when those are identical)
        const bool snap_ok = snap_ids == ob.ids && snap_scores.size() == ob.scores.size() &&
            std::memcmp(snap_scores.data(), ob.scores.data(), snap_scores.size() * sizeof(float)) == 0 &&
            std::memcmp(snap_logits.data(), ob.topk_logits.data(), snap_logits.size() * sizeof(float)) == 0;
        bad_snap += snap_ok ? 0 : 1;
    }
    std::printf("Chunk parity: prefill outputs %s; %zu decodes: final outputs differ in %zu, released chunks differ in %zu, "
                "chunk order wrong in %zu (%d visits x %d experts each)\n",
            bad_prefill ? "DIFFER" : "identical", steps, bad_final, bad_snap, bad_order, nv, k);
    if (fused) {
        std::printf("Fused parity: decodes vs lean reference, Top-%d agreement: exact_sets=%lld/%lld (%.4f%%)  mean_recall=%.6f\n",
                k, (long long) set_exact, (long long) set_total, set_total ? 100.0 * set_exact / set_total : 0.0,
                set_total ? (double) set_hits / ((double) set_total * k) : 0.0);
    }
    // a fused candidate is not bit-identical to the reference: its gate is the set agreement above (parity_gate.py)
    const bool ok = (fused || (bad_prefill == 0 && bad_final == 0)) && bad_snap == 0 && bad_order == 0 && steps > 0;

    if (bench_steps > 0) {
        a->clear_kv();
        b->clear_kv();
        a->eval(tokens, pos, P, oa);
        b->eval(tokens, pos, P, ob);
        llama_shadow_output oc;
        c->eval(tokens, pos, P, oc);
        std::vector<double> ta, tb, tc, td, pa, pb, ca, cb2;
        std::vector<std::vector<double>> rel(ends.size());
        std::chrono::steady_clock::time_point t0;
        size_t ci = 0;
        llama_shadow_chunk_callback tcb = [&](const llama_shadow_output &, int32_t, int32_t) {
            rel[ci++].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        };
        for (int32_t s = 0; s < bench_steps && P + s < (int32_t) a->n_ctx_train(); ++s) {
            const llama_token tok = tokens[s % T];
            const llama_pos   ps  = P + s;
            auto t1 = std::chrono::steady_clock::now();
            a->eval(&tok, &ps, 1, oa);
            auto t2 = std::chrono::steady_clock::now();
            ta.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            pa.push_back(a->last_eval_profile().prep_us / 1000.0);
            ca.push_back(a->last_eval_profile().compute_us / 1000.0);
            ci = 0;
            t0 = std::chrono::steady_clock::now();
            b->eval(&tok, &ps, 1, ob, tcb);
            tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            pb.push_back(b->last_eval_profile().prep_us / 1000.0);
            cb2.push_back(b->last_eval_profile().compute_us / 1000.0);
            auto t3 = std::chrono::steady_clock::now();
            c->eval(&tok, &ps, 1, oc);
            td.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count());
        }
        // chunked graph without the callback (one segment): cost of the extra output nodes alone
        for (int32_t s = 0; s < bench_steps && P + (int32_t) ta.size() + s < (int32_t) a->n_ctx_train(); ++s) {
            const llama_token tok = tokens[s % T];
            const llama_pos   ps  = P + (llama_pos) ta.size() + s;
            auto t1 = std::chrono::steady_clock::now();
            b->eval(&tok, &ps, 1, ob);
            tc.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
        }
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? -1.0 : v[v.size() / 2]; };
        auto mn  = [](const std::vector<double> & v) { return v.empty() ? -1.0 : *std::min_element(v.begin(), v.end()); };
        std::string rs;
        for (size_t c = 0; c < ends.size(); ++c) {
            char buf[48];
            std::snprintf(buf, sizeof(buf), "%s%d:%.3f", c ? "," : "", ends[c], med(rel[c]));
            rs += buf;
        }
        std::printf("Chunk bench (%zu steps after %d-tok prefill, interleaved): unchunked (%s graph) median %.3f ms (min %.3f); "
                    "unchunked candidate median %.3f ms (min %.3f); chunked candidate median %.3f ms (min %.3f); "
                    "chunk release median ms after eval start (end_visit:ms) = %s\n",
                ta.size(), P, fused ? "lean" : "old", med(ta), mn(ta), med(td), mn(td), med(tb), mn(tb), rs.c_str());
        std::printf("Chunk bench: chunked graph without callback median %.3f ms (min %.3f); host prep median %.3f / %.3f ms, "
                    "sched compute median %.3f / %.3f ms (unchunked / chunked); graph builds %zu / %zu\n",
                med(tc), mn(tc), med(pa), med(pb), med(ca), med(cb2), a->last_eval_profile().n_builds, b->last_eval_profile().n_builds);
    }
    return ok ? 0 : 1;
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
        "  --bench N                             time N incremental single-token decodes after prefill\n"
        "  --chunks SPEC                         chunked-release parity (unchunked vs chunked, bit for bit) and timing\n"
        "  --lean                                with --chunks: candidate also uses precast F32 weights (lean_graph)\n"
        "  --hygiene                             with --chunks: blocking-sync chunk events and top-k logit readback\n"
        "  --fused                               fused graph (fused_graph, implies lean); with --chunks the reference is\n"
        "                                        the lean graph and the gate is top-k set agreement, not bit equality\n"
        "  --anchor-stage DELAY_MS               line A: staged anchors written only when waited for (last stage delayed);\n"
        "                                        uses --chunks SPEC (default pass) and --prefill-len\n"
        "  --anchors proj|raw                    line A: feed the fixture's projected anchors, or its raw target\n"
        "                                        states through the runtime projection (default: proj)\n",
        argv0);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string fixture_path;
    std::string mode = "full";
    std::string anchor_mode = "proj";
    int32_t anchor_stage_ms = -1;
    int32_t prefill_len = -1;
    bool use_cpu = false;
    bool kv_f16 = false;
    bool check_residuals = false;
    bool allow_diff = false;
    int32_t bench_steps = 0;
    std::string chunks_spec;
    bool lean = false;
    bool fused = false;
    bool hygiene = false;
    std::string backend_params;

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
        } else if (arg == "--anchor-stage" && i + 1 < argc) {
            anchor_stage_ms = std::atoi(argv[++i]);
        } else if (arg == "--anchors" && i + 1 < argc) {
            anchor_mode = argv[++i];
        } else if (arg == "--bench" && i + 1 < argc) {
            bench_steps = std::atoi(argv[++i]);
        } else if (arg == "--chunks" && i + 1 < argc) {
            chunks_spec = argv[++i];
        } else if (arg == "--backend-params" && i + 1 < argc) {
            backend_params = argv[++i];
        } else if (arg == "--lean") {
            lean = true;
        } else if (arg == "--fused") {
            fused = true;
        } else if (arg == "--hygiene") {
            hygiene = true;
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
    llama_fakegpu_register();   // LLAMA_FAKEGPU=1: a stand-in GPU for tests (tools/shadow-fakegpu)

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

        if (anchor_stage_ms >= 0) {
            if (!npz.count("anchors")) {
                std::fprintf(stderr, "--anchor-stage needs a fixture with 'anchors'\n");
                return 1;
            }
            const int rc = run_anchor_stage_test(model_path, npz.at("anchors"), tokens, pos, ref_topk, ref_logits, T, E,
                    prefill_len, use_cpu, kv_f16, chunks_spec, anchor_stage_ms, lean, fused);
            llama_backend_free();
            return rc;
        }
        if (!chunks_spec.empty()) {
            const int rc = run_chunk_parity(model_path, tokens, pos, T, prefill_len, use_cpu, kv_f16, chunks_spec, bench_steps, lean, fused, hygiene);
            llama_backend_free();
            return rc;
        }

        residual_capture cap;
        llama_shadow_params sparams;
        sparams.n_gpu_layers      = use_cpu ? 0 : 999;
        sparams.type_k            = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        sparams.type_v            = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        sparams.keep_full_outputs = true;
        sparams.lean_graph        = lean;
        sparams.fused_graph       = fused;
        sparams.backend_params    = backend_params;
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

        // Line A: fill the anchor store from the fixture ([T, n_anchor_names, D], positions contiguous from pos[0])
        if (shadow->reads_anchors()) {
            const bool raw = anchor_mode == "raw";
            if (!raw && anchor_mode != "proj") {
                std::fprintf(stderr, "Unknown --anchors %s\n", anchor_mode.c_str());
                return 2;
            }
            const char * key = raw ? "anchors_raw" : "anchors";
            if (!npz.count(key)) {
                std::fprintf(stderr, "Line-A shadow needs fixture array '%s'\n", key);
                return 1;
            }
            const auto & arr = npz.at(key);
            const int32_t n_names = (int32_t) arr.shape.at(1);
            const int32_t D       = (int32_t) arr.shape.at(2);
            const int32_t want    = raw ? shadow->anchor_width() : shadow->anchor_dim();
            if ((int32_t) arr.shape.at(0) != T || n_names < shadow->n_anchor() || D != want) {
                std::fprintf(stderr, "Anchor array %s has shape [%d, %d, %d], expected [%d, >= %d, %d]\n", key,
                        (int) arr.shape.at(0), n_names, D, T, shadow->n_anchor(), want);
                return 1;
            }
            for (int32_t t = 1; t < T; ++t) {
                if (pos[t] != pos[0] + t) {
                    std::fprintf(stderr, "Anchor fixtures need contiguous positions\n");
                    return 1;
                }
            }
            const float * src = arr.as_f32();
            std::vector<float> rows((size_t) T * D);
            double proj_err = 0.0;
            for (int32_t j = 0; j < shadow->n_anchor(); ++j) {
                for (int32_t t = 0; t < T; ++t) {
                    std::memcpy(rows.data() + (size_t) t * D, src + ((size_t) t * n_names + j) * D, (size_t) D * sizeof(float));
                }
                const bool ok = raw ? shadow->project_anchors(j, pos[0], T, rows.data())
                                    : shadow->set_anchors(j, pos[0], T, rows.data());
                if (!ok) {
                    std::fprintf(stderr, "Writing anchor %d failed\n", j);
                    return 1;
                }
                if (raw && npz.count("anchors")) {
                    // the runtime projection against the PyTorch one (F32, different summation order)
                    const auto & ref = npz.at("anchors");
                    const int32_t r = shadow->anchor_dim();
                    std::vector<float> z((size_t) T * r);
                    shadow->get_anchors(j, pos[0], T, z.data());
                    for (int32_t t = 0; t < T; ++t) {
                        for (int32_t c = 0; c < r; ++c) {
                            const float e = ref.as_f32()[((size_t) t * ref.shape.at(1) + j) * r + c];
                            proj_err = std::max(proj_err, (double) std::fabs(z[(size_t) t * r + c] - e));
                        }
                    }
                }
            }
            std::printf("anchors: %s, %d injected (%s, %s), dim %d, width %d%s", key, shadow->n_anchor(),
                    shadow->stage().c_str(), shadow->anchor_inject().c_str(), shadow->anchor_dim(), shadow->anchor_width(),
                    raw ? "" : "\n");
            if (raw) {
                std::printf(", projection max_abs_err vs fixture = %.9g\n", proj_err);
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
