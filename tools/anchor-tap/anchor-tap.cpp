// Decode exact token IDs through the target with the live shadow's anchor taps on, for tap parity against a trace.
//
//   ANCHOR_TAP_TOKENS=window.i32 LLAMA_SHADOW_GGUF=ua288.gguf LLAMA_SHADOW_ANCHORS=1 \
//   LLAMA_SHADOW_ANCHOR_DUMP=taps.npy llama-anchor-tap -m target.gguf -c 2048 -b 1024 -ub 512 --no-warmup \
//       --moe-cache-mib N --moe-cache-cpu-share 0 [target flags]
//
// ANCHOR_TAP_TOKENS holds little-endian int32 token IDs (positions 0..n-1, no BOS added). The whole window is decoded as
// one prompt (llama_decode splits it into ubatches); the shadow's controller writes the projected anchors it captured,
// [n, n_anchor, anchor_dim] float32, to LLAMA_SHADOW_ANCHOR_DUMP when the context is freed. llamacpp/anchor_tap_check.py
// compares them with the trace's anchors projected in PyTorch.
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    const char * path = std::getenv("ANCHOR_TAP_TOKENS");
    if (!path || !*path) {
        std::fprintf(stderr, "set ANCHOR_TAP_TOKENS to an int32 token file\n");
        return 1;
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const std::streamsize bytes = f.tellg();
    if (!f || bytes <= 0 || bytes % 4) {
        std::fprintf(stderr, "%s: not an int32 token file\n", path);
        return 1;
    }
    std::vector<llama_token> tokens((size_t) bytes / 4);
    f.seekg(0);
    f.read((char *) tokens.data(), bytes);

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    params.warmup = false;
    {
        auto init = common_init_from_params(params);
        llama_context * ctx = init->context();
        if (!ctx) {
            std::fprintf(stderr, "failed to create the context\n");
            return 1;
        }
        if ((int) tokens.size() > (int) llama_n_batch(ctx)) {
            std::fprintf(stderr, "%zu tokens exceed n_batch %u (pass -b)\n", tokens.size(), llama_n_batch(ctx));
            return 1;
        }
        const int64_t t0 = ggml_time_us();
        if (llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        llama_synchronize(ctx);
        std::fprintf(stderr, "anchor-tap: decoded %zu tokens in %.1f ms\n", tokens.size(), (ggml_time_us() - t0) / 1000.0);
        // the context is freed here; the shadow controller then writes LLAMA_SHADOW_ANCHOR_DUMP
    }
    llama_backend_free();
    return 0;
}
