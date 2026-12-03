#pragma once

// Early-anchor provisional heads for the live shadow (LLAMA_SHADOW_HEADS; research repo llamacpp/convert_heads.py and
// results/llamacpp/early_heads/READOUT.md, engine Idea 3).
//
// A head reads the rank-256 anchors the target's taps already wrote for the current token (the shadow's anchor store,
// llama-anchor-taps.h) and predicts the target's experts at a few later visits, as soon as its last anchor is written:
//   h = GELU_erf(W1 x + b1) (standardization folded into W1), s = sigmoid(W2 h + b2), top-k per visit, calibrated
//   P = rates[v][bin(s)], and the live controller hints the experts with P > gate as generation 1. The shadow's own
// hints for those visits come later as generation 2 and supersede them. The target's router stays authoritative.
//
// What a head is (which anchors it reads, in order; which visits it predicts; after which anchor it fires; its widths;
// its calibration and gate) is the sidecar's metadata, so a different head needs only a different sidecar.
//
// Version 2 (0021, the 7-head anchor-MLP chain): a sidecar may also declare target taps for anchors the shadow does not
// read (A3 / B3 for UA-288, which reads P..B2), with their projection (z = ((x - mean) / std) @ basis, the shadow GGUF's
// layout). The live controller adds them to the target's anchor taps (llama_anchor_taps::add_extra) with stores the
// sidecar owns, so heads can read them while the shadow and its anchors stay exactly as they were. A sidecar may hold
// taps and no heads (a taps-only sidecar, for the tap parity check).
//
// Version 3 (gpt-oss anchor MLPs, research repo llamacpp/convert_gptoss_heads.py from gptoss/mlp_engine_train.py): no
// shadow. Each tap writes one store row per position, [z | x]: x = h / rms(h) (RMS norm without gain, the target's eps)
// and, for rNNN inputs, z = (x - mu) @ P (anchor_dim = NNN; 0 for full-width inputs). A head serves the target layers of
// one anchor with independent per-layer MLPs on the concatenated z (or x) of its input anchors (and their mean over the
// previous `context` positions) plus the target's router of that layer on the firing anchor's x as a prior:
//   logit[l] = s[l] (W[l] x_a + b[l]) + V[l]^T GELU_erf(U[l] in + Ub[l]) + Vb[l], top_k, P = sigmoid(logit)
// Tap indices are the order of shadow_heads.taps; visits are target layers (gpt-oss: one visit per layer).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_shadow_head_result {
    int32_t n_visits = 0;
    int32_t k        = 0;
    std::vector<int32_t> ids;     // [n_visits * k] descending score
    std::vector<float>   raw;     // [n_visits * k] sigmoid scores
    std::vector<float>   p;       // [n_visits * k] calibrated P(selected)
    std::vector<int32_t> n_keep;  // [n_visits] count with P > gate
};

struct llama_shadow_head {
    std::string              name;
    std::string              source;
    std::vector<std::string> inputs;        // anchor names, in input order
    std::vector<int32_t>     input_anchor;  // anchor store index of each input (P = 0, A_n = 2n - 1, B_n = 2n)
    std::vector<int32_t>     visits;        // predicted target visits, in output order
    std::string              fire_after;    // the anchor whose tap triggers the head
    int32_t                  fire_anchor = -1;
    int32_t                  d_in   = 0;
    int32_t                  hidden = 0;
    double                   gate   = 2.0 / 3.0;
    bool                     w_f16  = true;

    std::vector<int32_t> n_edges;   // [n_visits]
    int32_t              max_edges = 0;
    std::vector<double>  edges;     // [n_visits][max_edges], padded with +inf
    std::vector<float>   rates;     // [n_visits][max_edges - 1], padded with the last rate
    // version 3 (gpt-oss): visits are the served target layers, input_anchor / fire_anchor are tap indices
    int32_t kind    = 1;             // 1: shared hidden layer (versions 1 and 2), 3: per-layer MLPs + router prior
    int32_t context = 0;             // also the mean of the inputs at the previous `context` positions
    int32_t in_off  = 0;             // the input slice of a store row
    int32_t in_dim  = 0;
    ggml_tensor * U = nullptr, * Ub = nullptr, * V = nullptr, * Vb = nullptr, * s = nullptr, * W = nullptr, * b = nullptr;
    std::vector<float> U_f32, V_f32, W_f32;   // CPU reference copies

    ggml_tensor * w1 = nullptr;     // host copies (sidecar context): [d_in, hidden], [hidden], [hidden, n_out], [n_out]
    ggml_tensor * b1 = nullptr;
    ggml_tensor * w2 = nullptr;
    ggml_tensor * b2 = nullptr;
    std::vector<float> w1_f32, w2_f32;  // CPU reference copies of w1 / w2

    int32_t n_visits() const { return (int32_t) visits.size(); }
};

// a target tap the sidecar declares (version 2): anchor `name` (store index `anchor`) is the layer output of target visit
// `visit`, projected with mean / std / basis_t (F32 host copies in the sidecar's context; device copies after init_taps)
struct llama_shadow_tap {
    std::string   name;
    std::string   source;
    int32_t       anchor = -1;
    int32_t       visit  = -1;
    int32_t       width  = 0;          // raw anchor width (the target's n_embd)
    int32_t       row_width = 0;       // floats per store row (version 3: anchor_dim + width; else anchor_dim)
    double        norm_eps  = -1.0;    // version 3: RMS-normalize x with this eps before projecting
    ggml_tensor * mean    = nullptr;   // [width]
    ggml_tensor * stdev   = nullptr;   // [width] (not `std`: GCC rejects a member that changes the meaning of std::)
    ggml_tensor * basis_t = nullptr;   // [width, anchor_dim] (ggml order)
    // on the device (init_taps)
    ggml_tensor * d_mean = nullptr, * d_std = nullptr, * d_basis_t = nullptr;
    ggml_tensor * store  = nullptr;    // [anchor_dim, rows] F32, row = target position, zeroed
};

class llama_shadow_heads {
public:
    // Loads and validates the sidecar and checks its stored probes with the CPU reference; throws std::runtime_error.
    LLAMA_API static std::unique_ptr<llama_shadow_heads> load(const std::string & path);
    LLAMA_API ~llama_shadow_heads();

    // anchor name -> anchor store index (P = 0, A_n = 2n - 1, B_n = 2n), -1 if malformed
    LLAMA_API static int32_t anchor_index(const std::string & name);

    // CPU reference (double accumulation): x = the head's raw input row [d_in] (its anchors concatenated)
    LLAMA_API void eval_cpu(int32_t h, const float * x, llama_shadow_head_result & r) const;
    // version 3 CPU reference: in = the input [d_in] (gather_cpu), xa = the firing anchor's x [width]
    LLAMA_API void eval_cpu_v3(int32_t h, const float * in, const float * xa, llama_shadow_head_result & r) const;
    // version 3: the kernel's gather from host copies of the stores (rows[t] = tap t's store, row_width floats per row)
    LLAMA_API void gather_cpu(int32_t h, const std::vector<const float *> & rows, llama_pos pos, float * in, float * xa) const;

    // Version-2 taps: device copies of their projections and a zeroed [anchor_dim, rows] F32 store each, on `dev`
    LLAMA_API bool init_taps(ggml_backend_dev_t dev, uint32_t rows);
    LLAMA_API bool taps_ready() const { return taps_buf != nullptr && store_buf != nullptr; }
    // z = ((x - mean) / std) @ basis with F32 accumulation, x [width, n_tokens] -> [anchor_dim, n_tokens]: the same ops as
    // the shadow's anchor projection (llama-shadow.cpp build_projection), for tap t's device tensors
    LLAMA_API ggml_tensor * build_tap_projection(ggml_context * ctx, ggml_tensor * x, int32_t t) const;
    // CPU reference of tap t's projection (double accumulation): x [width] -> z [anchor_dim]
    LLAMA_API void project_cpu(int32_t t, const float * x, float * z) const;
    // the two taps hold the same anchor, visit and projection bytes
    LLAMA_API static bool same_tap(const llama_shadow_tap & a, const llama_shadow_tap & b);

    // Copies the weights and the calibration to `dev` and allocates per-head scratch. Returns false if the device's
    // backend has no fused head kernel (then only eval_cpu works).
    LLAMA_API bool init_device(ggml_backend_dev_t dev);
    LLAMA_API bool device_ready() const { return dev_ready; }

    // Queues head h's kernel on `backend` (a backend of the init_device device), reading row `pos` of each input
    // anchor's store (stores[j]: [anchor_dim, rows] F32 on that device), plus the readback of its result. Does not wait.
    LLAMA_API bool launch(int32_t h, ggml_backend_t backend, const std::vector<ggml_tensor *> & stores, llama_pos pos);
    // Waits for `backend` and parses head h's result of the last launch.
    LLAMA_API bool finish(int32_t h, ggml_backend_t backend, llama_shadow_head_result & r);

    std::string                    path;
    std::string                    source;
    int32_t                        n_expert   = 0;
    int32_t                        top_k      = 0;
    int32_t                        anchor_dim = 0;
    int32_t                        version    = 1;
    int32_t                        width      = 0;     // version 3: the target's n_embd (the x part of a store row)
    double                         norm_eps   = 0.0;   // version 3
    std::string                    input_kind;         // version 3: "rNNN" or "full"
    int32_t                        lead       = 0;     // version 3: the engine lead the layers were assigned for
    std::vector<llama_shadow_head> heads;
    std::vector<llama_shadow_tap>  taps;       // version 2, in store index order

private:
    ggml_context * host_ctx = nullptr;     // sidecar tensors
    ggml_context * dev_ctx  = nullptr;     // device copies and scratch
    ggml_backend_buffer_t dev_buf = nullptr;
    ggml_backend_buffer_t host_buf = nullptr;  // the heads' result buffers
    ggml_context * taps_ctx  = nullptr;    // the taps' device projections (a weights buffer)
    ggml_context * store_ctx = nullptr;    // the taps' anchor stores
    ggml_backend_buffer_t taps_buf  = nullptr;
    ggml_backend_buffer_t store_buf = nullptr;
    void * head_fn = nullptr;              // ggml_backend_cuda_shadow_head_t (version 3: ggml_backend_cuda_gptoss_head_t)
    bool dev_ready = false;

    struct dev_head {
        ggml_tensor * w1 = nullptr, * b1 = nullptr, * w2 = nullptr, * b2 = nullptr;
        ggml_tensor * edges = nullptr, * rates = nullptr, * n_edges = nullptr;
        ggml_tensor * scratch = nullptr, * out = nullptr;
        ggml_tensor * U = nullptr, * Ub = nullptr, * V = nullptr, * Vb = nullptr, * s = nullptr, * W = nullptr, * b = nullptr;
        ggml_backend_event_t done = nullptr;   // recorded after the readback; blocking-sync where the backend offers it
        int32_t * host_out = nullptr;   // in host_buf (pinned when the device has a host buffer type)
    };
    std::vector<dev_head> dev;
};
