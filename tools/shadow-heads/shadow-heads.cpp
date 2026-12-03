// llama-shadow-heads: parity and latency check of the live shadow's early-anchor heads (src/llama-shadow-heads.h).
//
//   llama-shadow-heads --heads heads.gguf --anchors taps.npy [--out result.bin] [--n N] [--bench R] [--cpu-only]
//
// taps.npy: float32 [positions, n_anchor, anchor_dim] projected anchors in store index order (P, A1, B1, A2, B2, ...), e.g.
// a live run's LLAMA_SHADOW_ANCHOR_DUMP. The anchors go into device stores laid out as the shadow's ([anchor_dim, rows]
// F32, row = position); every head then runs at every position through the same launch / finish path the live
// controller uses, and through the CPU reference. Prints CPU vs device agreement and writes both results for
// llamacpp/heads_parity.py (which compares them with the PyTorch heads). --bench R times R extra launch + readback
// rounds per head (wall time on the host, as the head thread sees it).
//
// 0021, version-2 sidecars with taps (A3 / B3): --raw raw.npy (float32 [positions, n_raw_anchors, width], the trace's
// full-width anchors in store index order, e.g. llamacpp/anchor_tap_check.py's trace_raw64.npy) runs each tap's
// projection the way the target graph does (llama_shadow_heads::build_tap_projection + ggml_set_rows into the tap's
// store, on the device) and the CPU reference, prints their agreement and writes the device result to --proj-out
// (float32 [positions, n_taps, anchor_dim]) for heads_parity.py --taps. --anchors may then be omitted for a taps-only
// sidecar.
//
// Version 3 (gpt-oss anchor MLPs): store rows are [z | x] (anchor_dim + width floats), --anchors is the live run's
// LLAMA_SHADOW_ANCHOR_DUMP of those rows (float32 [positions, n_taps, anchor_dim + width]); the heads run at every
// position (the context rows are the earlier positions of the same file). --raw takes the trace's raw residuals
// [positions, n_taps, width] and checks the taps' [z | x] rows.

#include "llama-shadow-heads.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

static bool read_npy_f32(const std::string & path, std::vector<float> & data, std::vector<int64_t> & shape) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        return false;
    }
    uint8_t ver[2];
    f.read((char *) ver, 2);
    uint32_t hl = 0;
    if (ver[0] == 1) {
        uint16_t h16;
        f.read((char *) &h16, 2);
        hl = h16;
    } else {
        f.read((char *) &hl, 4);
    }
    std::string hdr(hl, ' ');
    f.read(&hdr[0], hl);
    if (hdr.find("'<f4'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) {
        fprintf(stderr, "%s: need a C-order float32 .npy\n", path.c_str());
        return false;
    }
    const size_t a = hdr.find('('), b = hdr.find(')');
    std::string dims = hdr.substr(a + 1, b - a - 1);
    shape.clear();
    size_t p = 0;
    while (p < dims.size()) {
        while (p < dims.size() && (dims[p] == ' ' || dims[p] == ',')) {
            ++p;
        }
        if (p >= dims.size()) {
            break;
        }
        shape.push_back(std::stoll(dims.substr(p)));
        while (p < dims.size() && dims[p] != ',') {
            ++p;
        }
    }
    size_t n = 1;
    for (int64_t s : shape) {
        n *= (size_t) s;
    }
    data.resize(n);
    f.read((char *) data.data(), n * sizeof(float));
    return (size_t) f.gcount() == n * sizeof(float);
}

static bool write_npy_f32(const std::string & path, const std::vector<float> & data, const std::vector<int64_t> & shape) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    std::string dims;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    }
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + hdr.size() + 1) % 64) {
        hdr += ' ';
    }
    hdr += '\n';
    const uint16_t hl = (uint16_t) hdr.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(data.data(), sizeof(float), data.size(), f);
    fclose(f);
    return true;
}

// the taps' projections on the device (as the target graph builds them) and on the CPU; returns the exit code
static int check_taps(llama_shadow_heads & hs, const std::string & raw_path, const std::string & proj_out, int n_limit, bool cpu_only) {
    std::vector<float> raw;
    std::vector<int64_t> shp;
    if (!read_npy_f32(raw_path, raw, shp) || shp.size() != 3) {
        fprintf(stderr, "cannot read %s as float32 [positions, n_anchor, width]\n", raw_path.c_str());
        return 1;
    }
    const int64_t N = n_limit > 0 ? std::min<int64_t>(n_limit, shp[0]) : shp[0], NA = shp[1], W = shp[2];
    const int64_t R = hs.version == 3 ? hs.taps[0].row_width : hs.anchor_dim, NT = (int64_t) hs.taps.size();
    for (const auto & t : hs.taps) {
        if (t.anchor >= NA || t.width != W) {
            fprintf(stderr, "tap %s: anchor %d / width %d not in %s (%lld anchors x %lld)\n", t.name.c_str(), t.anchor, t.width,
                    raw_path.c_str(), (long long) NA, (long long) W);
            return 1;
        }
    }
    ggml_backend_dev_t dev = cpu_only ? nullptr : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_t be = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (dev && (!be || !hs.init_taps(dev, (uint32_t) N))) {
        fprintf(stderr, "cannot set up the taps on %s\n", ggml_backend_dev_name(dev));
        return 1;
    }
    std::vector<float> out((size_t) N * NT * R), zc(R), zd((size_t) N * R), x((size_t) N * W);
    int rc = 0;
    for (int64_t ti = 0; ti < NT; ++ti) {
        const auto & t = hs.taps[ti];
        for (int64_t n = 0; n < N; ++n) {
            std::memcpy(x.data() + n * W, raw.data() + ((size_t) n * NA + t.anchor) * W, W * sizeof(float));
        }
        double max_err = 0.0, max_ref = 0.0;
        if (be) {
            // the target graph's tap: z = projection(x), set_rows into the store at the positions
            ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, N);
            ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
            ggml_tensor * w = ggml_set_rows(ctx, t.store, hs.build_tap_projection(ctx, xt, (int32_t) ti), rows);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, w);
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            if (!ggml_gallocr_alloc_graph(ga, gf)) {
                fprintf(stderr, "tap %s: cannot allocate the projection graph\n", t.name.c_str());
                return 1;
            }
            std::vector<int32_t> r(N);
            for (int64_t n = 0; n < N; ++n) {
                r[n] = (int32_t) n;
            }
            ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
            ggml_backend_tensor_set(rows, r.data(), 0, r.size() * sizeof(int32_t));
            if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "tap %s: projection graph failed\n", t.name.c_str());
                return 1;
            }
            ggml_backend_tensor_get(t.store, zd.data(), 0, (size_t) N * t.store->nb[1]);
            ggml_gallocr_free(ga);
            ggml_free(ctx);
        }
        for (int64_t n = 0; n < N; ++n) {
            hs.project_cpu((int32_t) ti, x.data() + n * W, zc.data());
            for (int64_t c = 0; c < R; ++c) {
                const float v = be ? zd[(size_t) n * R + c] : zc[c];
                out[((size_t) n * NT + ti) * R + c] = v;
                if (!std::isfinite(v) || !std::isfinite(zc[c])) {
                    max_err = std::numeric_limits<double>::infinity();   // std::max would skip a NaN
                }
                max_err = std::max(max_err, (double) std::fabs(v - zc[c]));
                max_ref = std::max(max_ref, (double) std::fabs(zc[c]));
            }
        }
        printf("tap %s (anchor %d, visit %d): %lld positions, %s vs CPU reference: max |diff| %.3g (max |z| %.3g)\n",
               t.name.c_str(), t.anchor, t.visit, (long long) N, be ? ggml_backend_dev_name(dev) : "CPU", max_err, max_ref);
        if (max_err > 1e-3 * std::max(1.0, max_ref)) {
            rc = 3;
        }
    }
    if (!proj_out.empty() && !write_npy_f32(proj_out, out, { N, NT, R })) {
        fprintf(stderr, "cannot write %s\n", proj_out.c_str());
        return 1;
    }
    if (be) {
        ggml_backend_free(be);
    }
    return rc;
}

int main(int argc, char ** argv) {
    std::string heads_path, anchors_path, out_path, raw_path, proj_out;
    int n_limit = 0, bench = 0;
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--heads") {
            heads_path = next();
        } else if (a == "--anchors") {
            anchors_path = next();
        } else if (a == "--out") {
            out_path = next();
        } else if (a == "--n") {
            n_limit = std::stoi(next());
        } else if (a == "--bench") {
            bench = std::stoi(next());
        } else if (a == "--cpu-only") {
            cpu_only = true;
        } else if (a == "--raw") {
            raw_path = next();
        } else if (a == "--proj-out") {
            proj_out = next();
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (heads_path.empty() || (anchors_path.empty() && raw_path.empty())) {
        fprintf(stderr, "usage: %s --heads heads.gguf --anchors taps.npy [--out result.bin] [--n N] [--bench R] [--cpu-only]\n"
                        "          [--raw raw.npy [--proj-out z.npy]]   (version-2 taps)\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();

    std::unique_ptr<llama_shadow_heads> hs;
    try {
        hs = llama_shadow_heads::load(heads_path);
    } catch (const std::exception & e) {
        fprintf(stderr, "load failed: %s\n", e.what());
        return 1;
    }
    printf("heads: %s (version %d, %zu heads, %zu taps, n_expert %d, top_k %d, anchor_dim %d); probes ok\n", heads_path.c_str(),
           hs->version, hs->heads.size(), hs->taps.size(), hs->n_expert, hs->top_k, hs->anchor_dim);
    for (const auto & t : hs->taps) {
        printf("  tap %s: anchor %d at target visit %d, width %d -> %d, %s\n", t.name.c_str(), t.anchor, t.visit, t.width,
               hs->anchor_dim, t.source.c_str());
    }
    int rc_taps = 0;
    if (!raw_path.empty()) {
        if (hs->taps.empty()) {
            fprintf(stderr, "--raw: the sidecar has no taps\n");
            return 1;
        }
        rc_taps = check_taps(*hs, raw_path, proj_out, n_limit, cpu_only);
        if (rc_taps == 1 || anchors_path.empty()) {
            return rc_taps;
        }
    }
    if (hs->heads.empty()) {
        fprintf(stderr, "--anchors: the sidecar has no heads (taps only); use --raw\n");
        return 2;
    }
    for (size_t h = 0; h < hs->heads.size(); ++h) {
        const auto & hd = hs->heads[h];
        std::string in, vis;
        for (size_t i = 0; i < hd.inputs.size(); ++i) {
            in += (i ? "," : "") + hd.inputs[i] + "=" + std::to_string(hd.input_anchor[i]);
        }
        for (size_t i = 0; i < hd.visits.size(); ++i) {
            vis += (i ? "," : "") + std::to_string(hd.visits[i]);
        }
        printf("  head %zu %s: inputs %s -> visits %s, fires after %s, d_in %d, hidden %d, %s, gate %.6f\n", h,
               hd.name.c_str(), in.c_str(), vis.c_str(), hd.fire_after.c_str(), hd.d_in, hd.hidden,
               hd.w_f16 ? "F16" : "F32", hd.gate);
    }

    std::vector<float> anc;
    std::vector<int64_t> shp;
    const int64_t row_w = hs->version == 3 ? hs->taps[0].row_width : hs->anchor_dim;
    if (!read_npy_f32(anchors_path, anc, shp) || shp.size() != 3 || shp[2] != row_w) {
        fprintf(stderr, "cannot read %s as float32 [positions, n_anchor, %lld]\n", anchors_path.c_str(), (long long) row_w);
        return 1;
    }
    const int64_t N = n_limit > 0 ? std::min<int64_t>(n_limit, shp[0]) : shp[0], NA = shp[1], D = shp[2];
    for (const auto & hd : hs->heads) {
        for (int32_t j : hd.input_anchor) {
            if (j >= NA) {
                fprintf(stderr, "head %s reads anchor %d, the file has %lld\n", hd.name.c_str(), j, (long long) NA);
                return 1;
            }
        }
    }
    printf("anchors: %s, %lld positions x %lld anchors x %lld\n", anchors_path.c_str(), (long long) N, (long long) NA, (long long) D);

    // device stores and backend
    ggml_backend_dev_t dev = cpu_only ? nullptr : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_t be = nullptr;
    ggml_context * sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<ggml_tensor *> stores;
    if (dev) {
        if (!hs->init_device(dev)) {
            fprintf(stderr, "device %s has no fused head kernel\n", ggml_backend_dev_name(dev));
            return 1;
        }
        be = ggml_backend_dev_init(dev, nullptr);
        ggml_init_params ip = { ggml_tensor_overhead() * (NA + 1), nullptr, true };
        sctx = ggml_init(ip);
        for (int64_t j = 0; j < NA; ++j) {
            stores.push_back(ggml_new_tensor_2d(sctx, GGML_TYPE_F32, D, N));
        }
        sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, ggml_backend_dev_buffer_type(dev));
        std::vector<float> rows((size_t) N * D);
        for (int64_t j = 0; j < NA; ++j) {
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(rows.data() + t * D, anc.data() + ((size_t) t * NA + j) * D, D * sizeof(float));
            }
            ggml_backend_tensor_set(stores[j], rows.data(), 0, rows.size() * sizeof(float));
        }
        printf("device: %s\n", ggml_backend_dev_name(dev));
    } else {
        printf("device: none (CPU reference only)\n");
    }

    FILE * fo = out_path.empty() ? nullptr : fopen(out_path.c_str(), "wb");
    if (fo) {
        const int32_t hdr[4] = { (int32_t) hs->heads.size(), (int32_t) N, hs->top_k, dev ? 1 : 0 };
        fwrite("SHP1", 1, 4, fo);
        fwrite(hdr, sizeof(int32_t), 4, fo);
        for (const auto & hd : hs->heads) {
            const int32_t nv = hd.n_visits();
            fwrite(&nv, sizeof(int32_t), 1, fo);
        }
    }
    // version 3: per-anchor host copies of the store rows, for the CPU gather
    std::vector<std::vector<float>> host_rows;
    std::vector<const float *> host_ptr;
    if (hs->version == 3) {
        host_rows.resize(NA);
        for (int64_t j = 0; j < NA; ++j) {
            host_rows[j].resize((size_t) N * D);
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(host_rows[j].data() + t * D, anc.data() + ((size_t) t * NA + j) * D, D * sizeof(float));
            }
            host_ptr.push_back(host_rows[j].data());
        }
    }
    int rc = 0;
    for (size_t h = 0; h < hs->heads.size(); ++h) {
        const auto & hd = hs->heads[h];
        const int32_t nv = hd.n_visits(), k = hs->top_k;
        std::vector<float> x(hd.d_in), xa(std::max(1, hs->width));
        size_t same_order = 0, same_set = 0, p_diff = 0, keep_diff = 0, total = 0;
        double max_raw = 0.0;
        llama_shadow_head_result rc_cpu, rc_dev;
        for (int64_t t = 0; t < N; ++t) {
            if (hd.kind == 3) {
                hs->gather_cpu((int32_t) h, host_ptr, (llama_pos) t, x.data(), xa.data());
                hs->eval_cpu_v3((int32_t) h, x.data(), xa.data(), rc_cpu);
            } else {
                for (size_t i = 0; i < hd.inputs.size(); ++i) {
                    std::memcpy(x.data() + i * D, anc.data() + ((size_t) t * NA + hd.input_anchor[i]) * D, D * sizeof(float));
                }
                hs->eval_cpu((int32_t) h, x.data(), rc_cpu);
            }
            if (dev) {
                if (!hs->launch((int32_t) h, be, stores, (llama_pos) t) || !hs->finish((int32_t) h, be, rc_dev)) {
                    fprintf(stderr, "head %zu: device eval failed at position %lld\n", h, (long long) t);
                    return 1;
                }
                for (int32_t v = 0; v < nv; ++v) {
                    const size_t b = (size_t) v * k;
                    bool order = true, set = true;
                    for (int32_t q = 0; q < k; ++q) {
                        order &= rc_cpu.ids[b + q] == rc_dev.ids[b + q];
                        set &= std::find(rc_dev.ids.begin() + b, rc_dev.ids.begin() + b + k, rc_cpu.ids[b + q]) != rc_dev.ids.begin() + b + k;
                        if (rc_cpu.ids[b + q] == rc_dev.ids[b + q]) {
                            max_raw = std::max(max_raw, (double) std::fabs(rc_cpu.raw[b + q] - rc_dev.raw[b + q]));
                            p_diff += rc_cpu.p[b + q] != rc_dev.p[b + q];
                        }
                    }
                    same_order += order;
                    same_set += set;
                    keep_diff += rc_cpu.n_keep[v] != rc_dev.n_keep[v];
                    total++;
                }
            }
            if (fo) {
                for (const auto * r : { &rc_cpu, &rc_dev }) {
                    if (r == &rc_dev && !dev) {
                        break;
                    }
                    fwrite(r->ids.data(), sizeof(int32_t), (size_t) nv * k, fo);
                    fwrite(r->raw.data(), sizeof(float), (size_t) nv * k, fo);
                    fwrite(r->p.data(), sizeof(float), (size_t) nv * k, fo);
                    fwrite(r->n_keep.data(), sizeof(int32_t), nv, fo);
                }
            }
        }
        if (dev) {
            printf("head %zu %s: CPU vs device over %zu (position, visit): top-%d order %.5f, set %.5f, max |score diff| %.3g, "
                   "P differs on %zu same-rank hints, kept-count differs on %zu\n", h, hd.name.c_str(), total, k,
                   (double) same_order / total, (double) same_set / total, max_raw, p_diff, keep_diff);
            if ((double) same_set / total < 0.999) {
                rc = 3;
            }
        }
        if (dev && bench > 0) {
            std::vector<double> us;
            for (int r = 0; r < bench + 10; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                hs->launch((int32_t) h, be, stores, (llama_pos) (r % N));
                hs->finish((int32_t) h, be, rc_dev);
                const double dt = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (r >= 10) {
                    us.push_back(dt);
                }
            }
            std::sort(us.begin(), us.end());
            double m = 0;
            for (double u : us) {
                m += u;
            }
            printf("head %zu %s: launch + readback wall time over %d rounds: mean %.1f us, p50 %.1f, p90 %.1f, p99 %.1f\n", h,
                   hd.name.c_str(), bench, m / us.size(), us[us.size() / 2], us[us.size() * 9 / 10], us[us.size() * 99 / 100]);
        }
    }
    if (fo) {
        fclose(fo);
    }
    if (rc == 0) {
        rc = rc_taps;
    }
    if (sbuf) {
        ggml_backend_buffer_free(sbuf);
    }
    if (sctx) {
        ggml_free(sctx);
    }
    if (be) {
        ggml_backend_free(be);
    }
    return rc;
}
