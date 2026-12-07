// llama-shadow-tf: teacher-forced decode benchmark over fixed token windows, the protocol of the research engine's
// gptoss/offload/bench.py (and repeat.py), so llama.cpp and that engine can be timed on the same tokens and routes.
//
// For each window row: clear the context memory, decode tokens[0 .. P-2] as one batch (untimed; > 32 tokens, so the
// MoE cache neither traces nor replays it), then N single-token steps: step t feeds tokens[P-1+t] at position P-1+t
// and is timed from just before llama_decode to the logits being readable (synchronized). Right before each step the
// live shadow is told the token (llama_shadow_notify_sampled, a no-op without LLAMA_SHADOW_GGUF), as llama-completion
// does after sampling. Per step it records the argmax of the logits and an FNV-1a hash of the full logits row, so runs
// that differ only in prefetch hints can be checked bit for bit (the target's router stays authoritative).
//
//   llama-shadow-tf --windows windows.i32 --rows 0-15 --tf-prompt 512 --tf-new 128 --tf-out run.json \
//       -m gpt-oss-120b-mxfp4.gguf -ngl 99 --cpu-moe --load-mode none --moe-cache-mib 11648 -c 1024 -t 13
//
// windows.i32: raw little-endian int32 [W, S] (S given by --tf-seq, default 1024). Every other argument goes to
// common_params_parse. The context must hold P-1+N tokens.

#include "fakegpu.h"
#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<int> parse_rows(const std::string & spec) {
    std::vector<int> out;
    size_t i = 0;
    while (i <= spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) {
            j = spec.size();
        }
        const std::string part = spec.substr(i, j - i);
        if (!part.empty()) {
            const size_t d = part.find('-');
            const int lo = std::atoi(part.substr(0, d).c_str());
            const int hi = d == std::string::npos ? lo : std::atoi(part.substr(d + 1).c_str());
            for (int r = lo; r <= hi; ++r) {
                out.push_back(r);
            }
        }
        i = j + 1;
    }
    return out;
}

static void batch_set(llama_batch & b, int i, llama_token tok, llama_pos pos, bool logits) {
    b.token[i]     = tok;
    b.pos[i]       = pos;
    b.n_seq_id[i]  = 1;
    b.seq_id[i][0] = 0;
    b.logits[i]    = logits;
    b.n_tokens     = i + 1;
}

static uint64_t fnv1a(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char ** argv) {
    std::string windows_path, rows_spec = "0", out_path;
    int prompt = 512, n_new = 128, seq = 1024, warmup = 2;

    // our options first; the rest is a normal llama.cpp command line
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if      (a == "--windows")   { windows_path = next(); }
        else if (a == "--rows")      { rows_spec    = next(); }
        else if (a == "--tf-prompt") { prompt       = std::atoi(next().c_str()); }
        else if (a == "--tf-new")    { n_new        = std::atoi(next().c_str()); }
        else if (a == "--tf-seq")    { seq          = std::atoi(next().c_str()); }
        else if (a == "--tf-warmup") { warmup       = std::atoi(next().c_str()); }
        else if (a == "--tf-out")    { out_path     = next(); }
        else                         { rest.push_back(argv[i]); }
    }
    if (windows_path.empty() || prompt < 2 || n_new < 1 || prompt - 1 + n_new > seq) {
        fprintf(stderr, "usage: %s --windows FILE.i32 [--rows 0-15] [--tf-prompt 512] [--tf-new 128] [--tf-seq 1024] "
                        "[--tf-warmup 2] [--tf-out run.json] <llama.cpp args>\n", argv[0]);
        return 1;
    }

    std::vector<int32_t> all;
    {
        std::ifstream f(windows_path, std::ios::binary | std::ios::ate);
        if (!f) {
            fprintf(stderr, "cannot open %s\n", windows_path.c_str());
            return 1;
        }
        const size_t bytes = (size_t) f.tellg();
        if (bytes % (sizeof(int32_t) * seq)) {
            fprintf(stderr, "%s: %zu bytes is not a whole number of %d-token windows\n", windows_path.c_str(), bytes, seq);
            return 1;
        }
        all.resize(bytes / sizeof(int32_t));
        f.seekg(0);
        f.read((char *) all.data(), bytes);
    }
    const int n_windows = (int) (all.size() / seq);
    const std::vector<int> rows = parse_rows(rows_spec);
    for (int r : rows) {
        if (r < 0 || r >= n_windows) {
            fprintf(stderr, "row %d outside the %d windows\n", r, n_windows);
            return 1;
        }
    }

    common_params params;
    common_init();
    int rargc = (int) rest.size();
    if (!common_params_parse(rargc, rest.data(), params, LLAMA_EXAMPLE_COMPLETION)) {
        return 1;
    }
    params.warmup = false;   // a warmup decode would add MoE-cache records ahead of the windows'
    if ((int) params.n_batch < prompt - 1 || (int) params.n_ubatch < prompt - 1) {
        params.n_batch  = std::max((int) params.n_batch,  prompt - 1);
        params.n_ubatch = std::max((int) params.n_ubatch, prompt - 1);
    }
    if (params.n_ctx != 0 && (int) params.n_ctx < prompt - 1 + n_new) {
        fprintf(stderr, "context %d cannot hold %d tokens\n", params.n_ctx, prompt - 1 + n_new);
        return 1;
    }

    llama_backend_init();
    llama_fakegpu_register();   // LLAMA_FAKEGPU=1: a stand-in GPU for tests (tools/shadow-fakegpu)
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    llama_context * ctx   = init->context();
    llama_model   * model = init->model();
    if (!ctx || !model) {
        fprintf(stderr, "failed to load the model or create the context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);

    struct window_result {
        int row;
        double prefill_ms;
        std::vector<double>   step_ms;
        std::vector<int32_t>  argmax;
        std::vector<uint64_t> hash;
        int correct = 0;
    };
    std::vector<window_result> results;
    results.reserve(rows.size());

    using clk = std::chrono::steady_clock;
    const auto t_all = clk::now();
    for (int r : rows) {
        const int32_t * w = all.data() + (size_t) r * seq;
        window_result res;
        res.row = r;
        llama_shadow_quiesce(ctx);   // KV-borrow: no shadow job may read the cache while it is cleared
        llama_memory_clear(mem, true);

        std::vector<llama_token> pre(w, w + prompt - 1);
        llama_batch b = llama_batch_init(prompt - 1, 0, 1);
        for (int i = 0; i < prompt - 1; ++i) {
            batch_set(b, i, pre[i], i, false);
        }
        const auto t0 = clk::now();
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "prefill failed (row %d)\n", r);
            return 1;
        }
        llama_synchronize(ctx);
        res.prefill_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        llama_batch_free(b);

        llama_batch one = llama_batch_init(1, 0, 1);
        for (int t = 0; t < n_new; ++t) {
            const llama_token tok = w[prompt - 1 + t];
            const llama_pos   pos = prompt - 1 + t;
            batch_set(one, 0, tok, pos, true);
            const auto s0 = clk::now();
            llama_shadow_notify_sampled(ctx, tok, pos, 0);
            if (llama_decode(ctx, one) != 0) {
                fprintf(stderr, "decode failed (row %d, step %d)\n", r, t);
                return 1;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);   // synchronizes
            const double ms = std::chrono::duration<double, std::milli>(clk::now() - s0).count();
            res.step_ms.push_back(ms);
            const int am = (int) (std::max_element(logits, logits + n_vocab) - logits);
            res.argmax.push_back(am);
            res.hash.push_back(fnv1a(logits, sizeof(float) * n_vocab));
            res.correct += (am == w[prompt + t]);
        }
        llama_batch_free(one);
        double s = 0;
        int n = 0;
        for (int t = warmup; t < n_new; ++t) {
            s += res.step_ms[t];
            n++;
        }
        fprintf(stderr, "shadow-tf: row %d prefill %.1f ms, decode %.3f ms/token (after %d warmup), top-1 %d/%d\n",
                r, res.prefill_ms, n ? s / n : 0.0, warmup, res.correct, n_new);
        results.push_back(std::move(res));
    }
    const double wall_s = std::chrono::duration<double>(clk::now() - t_all).count();

    // summary over all windows' timed steps (after the per-window warmup steps)
    double sum = 0;
    size_t cnt = 0, correct = 0;
    uint64_t run_hash = 1469598103934665603ULL;
    std::vector<double> all_ms;
    for (const auto & res : results) {
        for (int t = warmup; t < n_new; ++t) {
            sum += res.step_ms[t];
            all_ms.push_back(res.step_ms[t]);
            cnt++;
        }
        correct += res.correct;
        run_hash = fnv1a(res.hash.data(), res.hash.size() * sizeof(uint64_t)) ^ (run_hash * 1099511628211ULL);
    }
    std::sort(all_ms.begin(), all_ms.end());
    const double mean = cnt ? sum / cnt : 0.0;
    const double median = all_ms.empty() ? 0.0 : all_ms[all_ms.size() / 2];
    fprintf(stderr, "shadow-tf: %zu windows, %zu timed steps: mean %.3f ms/token (%.2f tok/s), median %.3f ms, "
                    "top-1 %.4f, logits hash %016" PRIx64 ", wall %.1f s\n",
            results.size(), cnt, mean, mean > 0 ? 1000.0 / mean : 0.0, median,
            (double) correct / (results.size() * n_new), run_hash, wall_s);

    if (!out_path.empty()) {
        std::string wpath;   // JSON string: escape backslashes and quotes (Windows paths)
        for (char c : windows_path) {
            if (c == '\\' || c == '"') {
                wpath += '\\';
            }
            wpath += c;
        }
        FILE * f = fopen(out_path.c_str(), "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", out_path.c_str());
            return 1;
        }
        fprintf(f, "{\"prompt\": %d, \"new\": %d, \"warmup\": %d, \"windows\": \"%s\", \"mean_ms\": %.4f, "
                   "\"median_ms\": %.4f, \"tok_s\": %.4f, \"top1\": %.6f, \"logits_hash\": \"%016" PRIx64 "\", "
                   "\"wall_s\": %.2f, \"rows\": [\n",
                prompt, n_new, warmup, wpath.c_str(), mean, median, mean > 0 ? 1000.0 / mean : 0.0,
                (double) correct / (results.size() * n_new), run_hash, wall_s);
        for (size_t i = 0; i < results.size(); ++i) {
            const auto & res = results[i];
            fprintf(f, " {\"row\": %d, \"prefill_ms\": %.3f, \"correct\": %d, \"step_ms\": [", res.row, res.prefill_ms,
                    res.correct);
            for (size_t t = 0; t < res.step_ms.size(); ++t) {
                fprintf(f, "%s%.4f", t ? ", " : "", res.step_ms[t]);
            }
            fprintf(f, "], \"argmax\": [");
            for (size_t t = 0; t < res.argmax.size(); ++t) {
                fprintf(f, "%s%d", t ? ", " : "", res.argmax[t]);
            }
            fprintf(f, "], \"hash\": [");
            for (size_t t = 0; t < res.hash.size(); ++t) {
                fprintf(f, "%s\"%016" PRIx64 "\"", t ? ", " : "", res.hash[t]);
            }
            fprintf(f, "]}%s\n", i + 1 < results.size() ? "," : "");
        }
        fprintf(f, "]}\n");
        fclose(f);
    }

    llama_perf_context_print(ctx);   // ends with the MoE cache / prefetch / live shadow statistics
    return 0;
}
