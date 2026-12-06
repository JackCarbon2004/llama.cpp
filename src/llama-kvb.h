#pragma once

// KV-borrow (0028): the live gpt-oss shadow reads the TARGET's KV cache (research repo gptoss/kv_borrow.py,
// BorrowAttention; plans/kvb_engine/DESIGN.md). At shadow layer l, after the shadow's own attention and before its
// router, one query per target KV group (r per group) attends over the target's layer-l keys and values of tokens j < s
// (sliding layers: j > s - window), with the target's rotary on the query and a learned sink per head. The target's
// router stays authoritative: the shadow only forecasts routes for prefetching.
//
// The link is plain data: views of the target cache's own storage tensors (no copy), the target's rotary per layer,
// and a host snapshot of the cells' positions taken on the controller's main thread when a job is created (the cells
// are main-thread state; the device data of every cell the snapshot admits was written before the job was queued).

#include "llama.h"
#include "llama-model.h"   // llama_rope_params

#include <cstdint>
#include <string>
#include <vector>

struct ggml_tensor;
struct llama_context;

struct llama_kvb_layer_src {
    ggml_tensor * k       = nullptr;  // the target cache's K storage [n_embd_k_gqa, kv_size] (stream 0)
    ggml_tensor * v       = nullptr;  // V storage [n_embd_v_gqa, kv_size], or [kv_size, n_embd_v_gqa] when v_trans
    ggml_tensor * k_rot   = nullptr;  // the cache's Hadamard rotations (quantized caches only), or null
    ggml_tensor * v_rot   = nullptr;
    bool          v_trans = false;
    uint32_t      kv_size = 0;
    int32_t       cache   = 0;        // index into llama_kvb_link::caches
    bool          swa     = false;    // the target layer attends over a sliding window
    int32_t       n_head_kv = 0;
    int32_t       head_dim  = 0;
    float         kq_scale  = 0.0f;   // the target's attention scale (gpt-oss: 1/sqrt(64))
    llama_rope_params rope;           // the target's rotary for this layer: applied to the borrow query
};

struct llama_kvb_cache_state {
    uint32_t               n_kv = 0;  // cells [0, n_kv) are read: the target's own padding (256), <= kv_size
    std::vector<llama_pos> cell_pos;  // [n_kv]: the cell's position in sequence 0, or -1 (empty or another sequence)
};

struct llama_kvb_link {
    std::vector<llama_kvb_layer_src>   layers;   // per target layer = per shadow layer (matched depth)
    int32_t                            n_swa = 0;
    std::vector<llama_kvb_cache_state> caches;   // the snapshot the next eval reads (one per target KV cache)
    llama_pos                          pos_offset = 0;   // target position = shadow position + this (set by llama_shadow)
    std::string                        desc;     // for the log: caches, types, layout
};

// Builds the link to ctx's KV cache (llama_kv_cache or llama_kv_cache_iswa, one stream). Fails (err set) on anything the
// borrow graph does not support: no KV cache, several streams, K/V with per-tensor scales, layers without a cache.
LLAMA_API bool llama_kvb_link_build(const llama_context * ctx, llama_kvb_link & link, std::string & err);

// Fills link.caches from ctx's cells (call on the thread that decodes with ctx, between decodes).
LLAMA_API void llama_kvb_snapshot(const llama_context * ctx, std::vector<llama_kvb_cache_state> & caches);

// The mask rule of BorrowAttention: query at target position s may read cell position p iff 0 <= p < s and, at a
// sliding layer, p > s - n_swa.
static inline bool llama_kvb_allowed(llama_pos p, llama_pos s, bool swa, int32_t n_swa) {
    return p >= 0 && p < s && (!swa || p > s - n_swa);
}
