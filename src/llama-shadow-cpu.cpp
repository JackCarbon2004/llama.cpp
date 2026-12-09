#include "llama-shadow-cpu.h"

#include "llama-impl.h"
#include "llama-kvb.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>

#if defined(__linux__)
#    include <sys/mman.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#    define SCPU_X86 1
#    if defined(__GNUC__) || defined(__clang__)
#        define SCPU_TARGET __attribute__((target("avx2,fma,f16c")))
#    else
#        define SCPU_TARGET
#    endif
#else
#    define SCPU_X86 0
#    define SCPU_TARGET
#endif

namespace {

// AVX2 + FMA + F16C, checked once at create (every x86-64 host this runs on has them; the plain loops are the fallback)
bool g_simd = false;

inline float e2f(float v)       { return v; }
inline float e2f(ggml_fp16_t v) { return ggml_fp16_to_fp32(v); }

inline void cpu_pause() {
#if SCPU_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// kernels: E is the stored element type (float or ggml_fp16_t); activations are always F32
// ---------------------------------------------------------------------------------------------------------------------

template <typename E>
float dot_ref(const E * a, const float * b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += e2f(a[i]) * b[i];
    }
    return s;
}

template <typename E>
void head_accum_ref(const E * V, size_t stride, int n, const float * p, int hd, float * out) {
    for (int d = 0; d < hd; ++d) {
        out[d] = 0.0f;
    }
    for (int j = 0; j < n; ++j) {
        const E * row = V + (size_t) j * stride;
        for (int d = 0; d < hd; ++d) {
            out[d] += p[j] * e2f(row[d]);
        }
    }
}

void softmax_ref(float * v, int n, const float * sink) {
    float m = sink ? *sink : -INFINITY;
    for (int i = 0; i < n; ++i) {
        m = std::max(m, v[i]);
    }
    float sum = sink ? expf(*sink - m) : 0.0f;
    for (int i = 0; i < n; ++i) {
        v[i] = expf(v[i] - m);
        sum += v[i];
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (int i = 0; i < n; ++i) {
        v[i] *= inv;
    }
}

#if SCPU_X86

SCPU_TARGET inline __m256 ld8(const float * p)       { return _mm256_loadu_ps(p); }
SCPU_TARGET inline __m256 ld8(const ggml_fp16_t * p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) p)); }

SCPU_TARGET inline float hsum8(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

template <typename E>
SCPU_TARGET inline float dot_simd(const E * a, const float * b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(ld8(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(ld8(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(ld8(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(ld8(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_ps(ld8(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float s = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) {
        s += e2f(a[i]) * b[i];
    }
    return s;
}

// the horizontal sums of four vectors
SCPU_TARGET inline __m128 hsum4x(__m256 a, __m256 b, __m256 c, __m256 d) {
    const __m256 abcd = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(abcd), _mm256_extractf128_ps(abcd, 1));
}

// y[r] = <W[r], x>, eight rows at a time (eight independent FMA chains, one reduction for the eight sums)
template <typename E>
SCPU_TARGET void gemv_simd(const E * W, int rows, int cols, size_t stride, const float * x, float * y) {
    const int c8 = cols & ~7;
    // the eight interleaved row streams are not a pattern the hardware prefetcher follows, and the weights are cold
    // (read once per token): fetch two blocks ahead by hand
    const size_t blk = 8 * stride * sizeof(E);
    for (size_t o = 0; o < 2 * blk && rows >= 24; o += 64) {
        _mm_prefetch((const char *) W + blk + o, _MM_HINT_T0);
    }
    int r = 0;
    for (; r + 8 <= rows; r += 8) {
        const E * w0 = W + (size_t) r * stride;
        if (r + 32 <= rows) {
            const char * pf = (const char *) (w0 + 24 * stride);
            for (size_t o = 0; o < blk; o += 64) {
                _mm_prefetch(pf + o, _MM_HINT_T0);
            }
        }
        const E * w1 = w0 + stride, * w2 = w1 + stride, * w3 = w2 + stride;
        const E * w4 = w3 + stride, * w5 = w4 + stride, * w6 = w5 + stride, * w7 = w6 + stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int c = 0; c < c8; c += 8) {
            const __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(ld8(w0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(ld8(w1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(ld8(w2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(ld8(w3 + c), xv, a3);
            a4 = _mm256_fmadd_ps(ld8(w4 + c), xv, a4);
            a5 = _mm256_fmadd_ps(ld8(w5 + c), xv, a5);
            a6 = _mm256_fmadd_ps(ld8(w6 + c), xv, a6);
            a7 = _mm256_fmadd_ps(ld8(w7 + c), xv, a7);
        }
        _mm_storeu_ps(y + r,     hsum4x(a0, a1, a2, a3));
        _mm_storeu_ps(y + r + 4, hsum4x(a4, a5, a6, a7));
        if (c8 < cols) {
            const E * w[8] = { w0, w1, w2, w3, w4, w5, w6, w7 };
            for (int i = 0; i < 8; ++i) {
                float t = 0.0f;
                for (int c = c8; c < cols; ++c) {
                    t += e2f(w[i][c]) * x[c];
                }
                y[r + i] += t;
            }
        }
    }
    for (; r < rows; ++r) {
        y[r] = dot_simd(W + (size_t) r * stride, x, cols);
    }
}

template <typename E>
SCPU_TARGET void matvec_simd(const E * W, int rows, int cols, size_t stride, const float * x, const float * bias, float * y) {
    gemv_simd(W, rows, cols, stride, x, y);
    if (bias) {
        int r = 0;
        for (; r + 8 <= rows; r += 8) {
            _mm256_storeu_ps(y + r, _mm256_add_ps(_mm256_loadu_ps(y + r), _mm256_loadu_ps(bias + r)));
        }
        for (; r < rows; ++r) {
            y[r] += bias[r];
        }
    }
}

template <typename E>
SCPU_TARGET void head_scores_simd(const E * K, size_t stride, int n, const float * q, int hd, float scale, float * sc) {
    gemv_simd(K, n, hd, stride, q, sc);
    const __m256 sv = _mm256_set1_ps(scale);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        _mm256_storeu_ps(sc + j, _mm256_mul_ps(_mm256_loadu_ps(sc + j), sv));
    }
    for (; j < n; ++j) {
        sc[j] *= scale;
    }
}

// Scores of every head in one sequential pass over the rows: sc[h * sn + j] = scale * <K[j][(h / r) hd ..], q[h hd ..]>.
// For 4 or 8 query heads of a width that is a multiple of 8; the caller falls back to the per-head kernels otherwise.
template <typename E>
SCPU_TARGET void attn_scores_simd(const E * K, size_t stride, int j0, int j1, const float * q, int nh, int r, int hd, float scale,
        float * sc, size_t sn) {
    const __m128 sv = _mm_set1_ps(scale);
    if (nh == 4) {
        const size_t o0 = 0, o1 = (size_t) (1 / r) * hd, o2 = (size_t) (2 / r) * hd, o3 = (size_t) (3 / r) * hd;
        int j = j0;
        for (; j + 2 <= j1; j += 2) {   // two rows at a time: eight FMA chains
            const E * a = K + (size_t) j * stride;
            const E * b = a + stride;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
            for (int d = 0; d < hd; d += 8) {
                const __m256 q0 = _mm256_loadu_ps(q + d), q1 = _mm256_loadu_ps(q + hd + d);
                const __m256 q2 = _mm256_loadu_ps(q + 2 * hd + d), q3 = _mm256_loadu_ps(q + 3 * hd + d);
                a0 = _mm256_fmadd_ps(ld8(a + o0 + d), q0, a0);
                a1 = _mm256_fmadd_ps(ld8(a + o1 + d), q1, a1);
                a2 = _mm256_fmadd_ps(ld8(a + o2 + d), q2, a2);
                a3 = _mm256_fmadd_ps(ld8(a + o3 + d), q3, a3);
                b0 = _mm256_fmadd_ps(ld8(b + o0 + d), q0, b0);
                b1 = _mm256_fmadd_ps(ld8(b + o1 + d), q1, b1);
                b2 = _mm256_fmadd_ps(ld8(b + o2 + d), q2, b2);
                b3 = _mm256_fmadd_ps(ld8(b + o3 + d), q3, b3);
            }
            float ra[4], rb[4];
            _mm_storeu_ps(ra, _mm_mul_ps(hsum4x(a0, a1, a2, a3), sv));
            _mm_storeu_ps(rb, _mm_mul_ps(hsum4x(b0, b1, b2, b3), sv));
            for (int h = 0; h < 4; ++h) {
                sc[(size_t) h * sn + j]     = ra[h];
                sc[(size_t) h * sn + j + 1] = rb[h];
            }
        }
        for (; j < j1; ++j) {
            const E * a = K + (size_t) j * stride;
            for (int h = 0; h < 4; ++h) {
                sc[(size_t) h * sn + j] = scale * dot_simd(a + (size_t) (h / r) * hd, q + (size_t) h * hd, hd);
            }
        }
        return;
    }
    // nh == 8
    size_t off[8];
    for (int h = 0; h < 8; ++h) {
        off[h] = (size_t) (h / r) * hd;
    }
    for (int j = j0; j < j1; ++j) {
        const E * a = K + (size_t) j * stride;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int d = 0; d < hd; d += 8) {
            a0 = _mm256_fmadd_ps(ld8(a + off[0] + d), _mm256_loadu_ps(q + d),          a0);
            a1 = _mm256_fmadd_ps(ld8(a + off[1] + d), _mm256_loadu_ps(q + hd + d),     a1);
            a2 = _mm256_fmadd_ps(ld8(a + off[2] + d), _mm256_loadu_ps(q + 2 * hd + d), a2);
            a3 = _mm256_fmadd_ps(ld8(a + off[3] + d), _mm256_loadu_ps(q + 3 * hd + d), a3);
            a4 = _mm256_fmadd_ps(ld8(a + off[4] + d), _mm256_loadu_ps(q + 4 * hd + d), a4);
            a5 = _mm256_fmadd_ps(ld8(a + off[5] + d), _mm256_loadu_ps(q + 5 * hd + d), a5);
            a6 = _mm256_fmadd_ps(ld8(a + off[6] + d), _mm256_loadu_ps(q + 6 * hd + d), a6);
            a7 = _mm256_fmadd_ps(ld8(a + off[7] + d), _mm256_loadu_ps(q + 7 * hd + d), a7);
        }
        float ra[8];
        _mm_storeu_ps(ra,     _mm_mul_ps(hsum4x(a0, a1, a2, a3), sv));
        _mm_storeu_ps(ra + 4, _mm_mul_ps(hsum4x(a4, a5, a6, a7), sv));
        for (int h = 0; h < 8; ++h) {
            sc[(size_t) h * sn + j] = ra[h];
        }
    }
}

// out[h hd + d] += sum_j p[h * sn + j] * V[j][(h / r) hd + d], one sequential pass over the rows (out starts at zero)
template <typename E>
SCPU_TARGET void attn_accum_simd(const E * V, size_t stride, int j0, int j1, const float * p, size_t sn, int nh, int r, int hd, float * out) {
    for (int j = j0; j < j1; ++j) {
        const E * row = V + (size_t) j * stride;
        for (int h = 0; h < nh; ++h) {
            const __m256 a = _mm256_set1_ps(p[(size_t) h * sn + j]);
            const E * v = row + (size_t) (h / r) * hd;
            float *   o = out + (size_t) h * hd;
            for (int d = 0; d < hd; d += 8) {
                _mm256_storeu_ps(o + d, _mm256_fmadd_ps(a, ld8(v + d), _mm256_loadu_ps(o + d)));
            }
        }
    }
}

SCPU_TARGET void f32_to_f16_simd(const float * x, ggml_fp16_t * y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128((__m128i *) (y + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    if (i < n) {
        ggml_fp32_to_fp16_row(x + i, y + i, n - i);
    }
}

// exact-erf GELU through erfc (Numerical Recipes' Chebyshev fit, fractional error under 1.2e-7): x / 2 * erfc(-x / sqrt 2)
SCPU_TARGET inline __m256 exp8(__m256 x);
SCPU_TARGET void gelu_erf_simd(float * v, int n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(v + i);
        const __m256 z = _mm256_mul_ps(_mm256_andnot_ps(sign, x), _mm256_set1_ps(0.70710678118654752440f));
        const __m256 t = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(_mm256_set1_ps(0.5f), z, _mm256_set1_ps(1.0f)));
        __m256 p = _mm256_set1_ps(0.17087277f);
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.82215223f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.48851587f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.13520398f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.27886807f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.18628806f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.09678418f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.37409196f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.00002368f));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.26551223f));
        const __m256 erfc_z = _mm256_mul_ps(t, exp8(_mm256_fnmadd_ps(z, z, p)));          // erfc(|x| / sqrt 2)
        // x < 0: 1 + erf = erfc(z); x >= 0: 1 + erf = 2 - erfc(z)
        const __m256 neg  = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
        const __m256 one_plus_erf = _mm256_blendv_ps(_mm256_sub_ps(_mm256_set1_ps(2.0f), erfc_z), erfc_z, neg);
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), one_plus_erf));
    }
    for (; i < n; ++i) {
        v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.70710678118654752440f));
    }
}

// out[d] = sum_j p[j] * V[j][d], the accumulators kept in registers (up to 64 dims a pass)
template <typename E>
SCPU_TARGET void head_accum_simd(const E * V, size_t stride, int n, const float * p, int hd, float * out) {
    int d0 = 0;
    for (; d0 + 64 <= hd; d0 += 64) {
        __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0, r4 = r0, r5 = r0, r6 = r0, r7 = r0;
        for (int j = 0; j < n; ++j) {
            const E * row = V + (size_t) j * stride + d0;
            const __m256 a = _mm256_set1_ps(p[j]);
            r0 = _mm256_fmadd_ps(a, ld8(row),      r0);
            r1 = _mm256_fmadd_ps(a, ld8(row + 8),  r1);
            r2 = _mm256_fmadd_ps(a, ld8(row + 16), r2);
            r3 = _mm256_fmadd_ps(a, ld8(row + 24), r3);
            r4 = _mm256_fmadd_ps(a, ld8(row + 32), r4);
            r5 = _mm256_fmadd_ps(a, ld8(row + 40), r5);
            r6 = _mm256_fmadd_ps(a, ld8(row + 48), r6);
            r7 = _mm256_fmadd_ps(a, ld8(row + 56), r7);
        }
        _mm256_storeu_ps(out + d0,      r0);
        _mm256_storeu_ps(out + d0 + 8,  r1);
        _mm256_storeu_ps(out + d0 + 16, r2);
        _mm256_storeu_ps(out + d0 + 24, r3);
        _mm256_storeu_ps(out + d0 + 32, r4);
        _mm256_storeu_ps(out + d0 + 40, r5);
        _mm256_storeu_ps(out + d0 + 48, r6);
        _mm256_storeu_ps(out + d0 + 56, r7);
    }
    for (; d0 + 32 <= hd; d0 += 32) {
        __m256 r0 = _mm256_setzero_ps(), r1 = r0, r2 = r0, r3 = r0;
        for (int j = 0; j < n; ++j) {
            const E * row = V + (size_t) j * stride + d0;
            const __m256 a = _mm256_set1_ps(p[j]);
            r0 = _mm256_fmadd_ps(a, ld8(row),      r0);
            r1 = _mm256_fmadd_ps(a, ld8(row + 8),  r1);
            r2 = _mm256_fmadd_ps(a, ld8(row + 16), r2);
            r3 = _mm256_fmadd_ps(a, ld8(row + 24), r3);
        }
        _mm256_storeu_ps(out + d0,      r0);
        _mm256_storeu_ps(out + d0 + 8,  r1);
        _mm256_storeu_ps(out + d0 + 16, r2);
        _mm256_storeu_ps(out + d0 + 24, r3);
    }
    for (; d0 + 8 <= hd; d0 += 8) {
        __m256 r0 = _mm256_setzero_ps();
        for (int j = 0; j < n; ++j) {
            r0 = _mm256_fmadd_ps(_mm256_set1_ps(p[j]), ld8(V + (size_t) j * stride + d0), r0);
        }
        _mm256_storeu_ps(out + d0, r0);
    }
    for (; d0 < hd; ++d0) {
        float s = 0.0f;
        for (int j = 0; j < n; ++j) {
            s += p[j] * e2f(V[(size_t) j * stride + d0]);
        }
        out[d0] = s;
    }
}

// exp for softmax arguments (Cephes single precision, about 1e-7 relative)
SCPU_TARGET inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z, x), _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

SCPU_TARGET void softmax_simd(float * v, int n, const float * sink) {
    float m = sink ? *sink : -INFINITY;
    int i = 0;
    if (n >= 8) {
        __m256 mv = _mm256_loadu_ps(v);
        for (i = 8; i + 8 <= n; i += 8) {
            mv = _mm256_max_ps(mv, _mm256_loadu_ps(v + i));
        }
        __m128 lo = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        m = std::max(m, _mm_cvtss_f32(lo));
    }
    for (; i < n; ++i) {
        m = std::max(m, v[i]);
    }
    float sum = sink ? expf(*sink - m) : 0.0f;
    const __m256 mm = _mm256_set1_ps(m);
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(v + i), mm));
        _mm256_storeu_ps(v + i, e);
        acc = _mm256_add_ps(acc, e);
    }
    sum += hsum8(acc);
    for (; i < n; ++i) {
        v[i] = expf(v[i] - m);
        sum += v[i];
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    const __m256 iv = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), iv));
    }
    for (; i < n; ++i) {
        v[i] *= inv;
    }
}

#endif // SCPU_X86

template <typename E>
inline void matvec(const E * W, int rows, int cols, size_t stride, const float * x, const float * bias, float * y) {
#if SCPU_X86
    if (g_simd) {
        matvec_simd(W, rows, cols, stride, x, bias, y);
        return;
    }
#endif
    for (int r = 0; r < rows; ++r) {
        const float s = dot_ref(W + (size_t) r * stride, x, cols);
        y[r] = bias ? s + bias[r] : s;
    }
}

template <typename E>
inline void head_scores(const E * K, size_t stride, int n, const float * q, int hd, float scale, float * sc) {
#if SCPU_X86
    if (g_simd) {
        head_scores_simd(K, stride, n, q, hd, scale, sc);
        return;
    }
#endif
    for (int j = 0; j < n; ++j) {
        sc[j] = scale * dot_ref(K + (size_t) j * stride, q, hd);
    }
}

template <typename E>
inline void head_accum(const E * V, size_t stride, int n, const float * p, int hd, float * out) {
#if SCPU_X86
    if (g_simd) {
        head_accum_simd(V, stride, n, p, hd, out);
        return;
    }
#endif
    head_accum_ref(V, stride, n, p, hd, out);
}

inline void f32_to_f16(const float * x, ggml_fp16_t * y, int n) {
#if SCPU_X86
    if (g_simd) {
        f32_to_f16_simd(x, y, n);
        return;
    }
#endif
    ggml_fp32_to_fp16_row(x, y, n);
}

inline void prefetch_bytes(const void * p, size_t n) {
#if SCPU_X86
    for (size_t o = 0; o < n; o += 64) {
        _mm_prefetch((const char *) p + o, _MM_HINT_T0);
    }
#else
    (void) p;
    (void) n;
#endif
}

inline void softmax_ip(float * v, int n, const float * sink) {
#if SCPU_X86
    if (g_simd) {
        softmax_simd(v, n, sink);
        return;
    }
#endif
    softmax_ref(v, n, sink);
}

// ggml_norm, then the affine when given: y = (x - mean) / sqrt(var + eps) * g + b
void layer_norm(const float * x, int n, float eps, const float * g, const float * b, float * y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += x[i];
    }
    const float mean = (float) (sum / n);
    double sum2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const float d = x[i] - mean;
        y[i] = d;
        sum2 += (double) d * d;
    }
    const float scale = 1.0f / sqrtf((float) (sum2 / n) + eps);
    if (g) {
        for (int i = 0; i < n; ++i) {
            y[i] = y[i] * scale * g[i] + b[i];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            y[i] *= scale;
        }
    }
}

inline void gelu_erf_ip(float * v, int n) {
#if SCPU_X86
    if (g_simd) {
        gelu_erf_simd(v, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.70710678118654752440f));
    }
}

// descending top-k, ties to the lower id
void top_k(const float * lg, int n, int k, int32_t * ids) {
    int m = 0;
    for (int e = 0; e < n; ++e) {
        int at = m;
        while (at > 0 && lg[e] > lg[ids[at - 1]]) {
            --at;
        }
        if (at >= k) {
            continue;
        }
        const int last = std::min(m, k - 1);
        for (int i = last; i > at; --i) {
            ids[i] = ids[i - 1];
        }
        ids[at] = e;
        m = std::min(m + 1, k);
    }
}

// ggml's rotary cache (ggml-cpu ops.cpp ggml_rope_cache_init / rope_yarn): cs[i0] = cos, cs[i0 + 1] = sin
void rope_cache(float p, const llama_rope_params & rp, const float * freq_factors, int ne0, float * cs) {
    const float theta_scale = powf(rp.freq_base, -2.0f / (float) rp.n_rot);
    // ggml_rope_yarn_corr_dims (ggml.c): the correction range, in whole dims unless the target's convention says not
    auto corr_dim = [&](float n_rot) {
        return (float) rp.n_rot * logf((float) rp.n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * logf(rp.freq_base));
    };
    float c_start = corr_dim(rp.beta_fast), c_end = corr_dim(rp.beta_slow);
    if (rp.truncate) {
        c_start = floorf(c_start);
        c_end   = ceilf(c_end);
    }
    const float corr[2] = { std::max(0.0f, c_start), std::min((float) (rp.n_rot - 1), c_end) };
    float theta = p;
    for (int i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        const float theta_extrap = theta / ff;
        const float theta_interp = rp.freq_scale * theta_extrap;
        float th     = theta_interp;
        float mscale = rp.attn_factor;
        if (rp.ext_factor != 0.0f) {
            const float y    = ((float) (i0 / 2) - corr[0]) / std::max(0.001f, corr[1] - corr[0]);
            const float ramp = (1.0f - std::min(1.0f, std::max(0.0f, y))) * rp.ext_factor;
            th = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            mscale *= 1.0f + 0.1f * logf(1.0f / rp.freq_scale);
        }
        cs[i0]     = cosf(th) * mscale;
        cs[i0 + 1] = sinf(th) * mscale;
        theta *= theta_scale;
    }
}

// rotate one head in place (dims [0, n_rot); the rest stay)
void rope_apply(float * v, int n_rot, bool neox, const float * cs) {
    if (neox) {
        const int half = n_rot / 2;
        for (int i0 = 0; i0 < n_rot; i0 += 2) {
            const int   ic = i0 / 2;
            const float x0 = v[ic], x1 = v[ic + half];
            v[ic]        = x0 * cs[i0] - x1 * cs[i0 + 1];
            v[ic + half] = x0 * cs[i0 + 1] + x1 * cs[i0];
        }
    } else {
        for (int i0 = 0; i0 < n_rot; i0 += 2) {
            const float x0 = v[i0], x1 = v[i0 + 1];
            v[i0]     = x0 * cs[i0] - x1 * cs[i0 + 1];
            v[i0 + 1] = x0 * cs[i0 + 1] + x1 * cs[i0];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// a small spinning pool: the tasks of one eval are tens of microseconds each, far below a futex wake, so the helpers
// spin between tasks while an eval is running (heat) and sleep on a condition variable otherwise
// ---------------------------------------------------------------------------------------------------------------------

class spin_pool {
public:
    explicit spin_pool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) {
            th_.emplace_back([this]() { worker(); });
        }
    }
    ~spin_pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_.store(true, std::memory_order_release);
            hot_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto & t : th_) {
            t.join();
        }
    }
    int size() const { return n_; }

    void heat(bool on) {
        if (n_ == 1) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            hot_.store(on, std::memory_order_release);
        }
        if (on) {
            cv_.notify_all();
        }
    }

    // f(i) for i in [0, n_tasks), on the caller and the helpers; returns when all are done
    template <typename F>
    void run(int n_tasks, F && f) {
        if (n_tasks <= 0) {
            return;
        }
        if (n_ == 1 || n_tasks == 1 || !hot_.load(std::memory_order_relaxed)) {
            for (int i = 0; i < n_tasks; ++i) {
                f(i);
            }
            return;
        }
        typedef typename std::remove_reference<F>::type fn_t;
        ctx_ = (void *) &f;
        fn_  = [](void * c, int i) { (*static_cast<fn_t *>(c))(i); };
        done_.store(0, std::memory_order_relaxed);
        gen_++;
        state_.store(pack(gen_, (uint32_t) n_tasks, 0), std::memory_order_release);
        while (claim()) {
        }
        while (done_.load(std::memory_order_acquire) < n_tasks) {
            cpu_pause();
        }
    }

private:
    static uint64_t pack(uint32_t gen, uint32_t n, uint32_t next) { return ((uint64_t) gen << 32) | ((uint64_t) n << 16) | next; }

    bool claim() {
        uint64_t s = state_.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t n = (uint32_t) ((s >> 16) & 0xffff), next = (uint32_t) (s & 0xffff);
            if (next >= n) {
                return false;
            }
            if (state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                fn_(ctx_, (int) next);
                done_.fetch_add(1, std::memory_order_release);
                return true;
            }
        }
    }

    void worker() {
        for (;;) {
            if (!hot_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this]() { return hot_.load(std::memory_order_acquire); });
            }
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            if (!claim()) {
                cpu_pause();
            }
        }
    }

    const int                n_;
    std::vector<std::thread> th_;
    std::mutex               m_;
    std::condition_variable  cv_;
    std::atomic<bool>        hot_{ false };
    std::atomic<bool>        stop_{ false };
    std::atomic<uint64_t>    state_{ 0 };
    std::atomic<int>         done_{ 0 };
    uint32_t                 gen_ = 0;
    void *                   ctx_ = nullptr;
    void                  (* fn_)(void *, int) = nullptr;
};

// ---------------------------------------------------------------------------------------------------------------------
// weights
// ---------------------------------------------------------------------------------------------------------------------

const void * host_data(const ggml_tensor * t, std::vector<uint8_t> & tmp) {
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        return t->data;
    }
    tmp.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
    return tmp.data();
}

void tensor_f32(const ggml_tensor * t, std::vector<float> & dst) {
    if (t == nullptr) {
        throw std::runtime_error("shadow cpu: a weight tensor is missing");
    }
    const int64_t n = ggml_nelements(t);
    dst.resize((size_t) n);
    std::vector<uint8_t> tmp;
    const void * d = host_data(t, tmp);
    if (t->type == GGML_TYPE_F32) {
        memcpy(dst.data(), d, (size_t) n * sizeof(float));
        return;
    }
    const auto * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr || tt->to_float == nullptr) {
        throw std::runtime_error(std::string("shadow cpu: no float conversion for ") + ggml_type_name(t->type));
    }
    tt->to_float(d, dst.data(), n);
}

// A weight matrix, [rows][stride] elements, read in place when the file stores it as F16 or F32 in host memory, else (a
// block-quantized file) converted once to F16. Every weight is read once per token from memory the target's own host
// work has pushed out of the caches, so the bytes read set the step time: nothing is widened to F32 copies.
struct mat {
    const ggml_fp16_t *      w16 = nullptr;
    const float *            w32 = nullptr;
    size_t                   stride = 0;   // elements per row as stored (the padded input width of a padded file)
    std::vector<ggml_fp16_t> own;

    void load(const ggml_tensor * t, int64_t rows, int64_t min_cols) {
        if (t == nullptr) {
            throw std::runtime_error("shadow cpu: a weight tensor is missing");
        }
        stride = (size_t) t->ne[0];
        if (t->ne[0] < min_cols || ggml_nelements(t) != rows * t->ne[0]) {
            throw std::runtime_error(std::string("shadow cpu: unexpected shape of ") + t->name);
        }
        const bool host = t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer);
        if (host && t->type == GGML_TYPE_F16) {
            w16 = (const ggml_fp16_t *) t->data;
        } else if (host && t->type == GGML_TYPE_F32) {
            w32 = (const float *) t->data;
        } else {
            std::vector<float> full;
            tensor_f32(t, full);
            own.resize(full.size());
            ggml_fp32_to_fp16_row(full.data(), own.data(), (int64_t) full.size());
            w16 = own.data();
        }
    }
    // y[r] = <row (row0 + r), x[0, cols)> + bias[r], r in [0, rows)
    void mul(size_t row0, int rows, int cols, const float * x, const float * bias, float * y) const {
        if (w16) {
            matvec(w16 + row0 * stride, rows, cols, stride, x, bias, y);
        } else {
            matvec(w32 + row0 * stride, rows, cols, stride, x, bias, y);
        }
    }
    // start fetching the first bytes of rows [row0, ...) (the kernels prefetch ahead of themselves from there)
    void touch(size_t row0, size_t bytes) const {
        prefetch_bytes(w16 ? (const void *) (w16 + row0 * stride) : (const void *) (w32 + row0 * stride), bytes);
    }
    size_t own_bytes() const { return own.size() * sizeof(ggml_fp16_t); }

    // the bytes of a matrix read in place (0 when it was converted), and moving them to `dst`
    size_t in_place_bytes(int64_t rows) const {
        return own.empty() ? (size_t) rows * stride * (w16 ? sizeof(ggml_fp16_t) : sizeof(float)) : 0;
    }
    void move_to(void * dst, size_t bytes) {
        memcpy(dst, w16 ? (const void *) w16 : (const void *) w32, bytes);
        if (w16) {
            w16 = (const ggml_fp16_t *) dst;
        } else {
            w32 = (const float *) dst;
        }
    }
};

// One block of anonymous memory for the weights (LLAMA_SHADOW_CPU_COPY, on by default): the mapped GGUF's pages are 4 KiB
// page-cache pages wherever the file was first read (another NUMA node, perhaps), and a token reads every matrix once,
// cold. A private copy is placed by first touch on the node this thread runs on and, on Linux, may be backed by huge
// pages (fewer TLB misses on reads that are already bound by memory latency).
struct arena {
    void * base  = nullptr;
    size_t bytes = 0;
    bool   mapped = false;

    bool alloc(size_t n) {
        if (n == 0) {
            return false;
        }
#if defined(__linux__)
        const size_t huge = (size_t) 2 << 20;
        const size_t sz   = (n + huge - 1) / huge * huge;
        void * p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            madvise(p, sz, MADV_HUGEPAGE);
            base   = p;
            bytes  = sz;
            mapped = true;
            return true;
        }
#endif
        base  = malloc(n);
        bytes = base ? n : 0;
        return base != nullptr;
    }
    ~arena() {
        if (base == nullptr) {
            return;
        }
#if defined(__linux__)
        if (mapped) {
            munmap(base, bytes);
            return;
        }
#endif
        free(base);
    }
};

struct layer_w {
    std::vector<float> ln1_g, ln1_b, ln2_g, ln2_b;
    mat                wq, wk, wv, wo;   // [W][n_in]
    mat                wg;               // [E][n_in]
    mat                up;               // [E n_ff][n_in]
    mat                dn;               // [E W][n_ff]
    std::vector<float> up_b;             // [E][n_ff]
    std::vector<float> dn_b;             // [E][W]
    // KV-borrow
    std::vector<float> bn_g, bn_b;       // the borrow's LayerNorm
    mat                bwq;              // [H D][n_in]
    std::vector<float> bbq;              // [H D]
    mat                bwo;              // [W][H D]
    std::vector<float> bbo;              // [W]
    std::vector<float> sinks;            // [H]
};

struct scratch {
    std::vector<float> x, q, n1, qkv, att, sc, xn, bq, bo, h, logits, probs, up, dn, tmp, cs, part;
};

} // namespace

// ---------------------------------------------------------------------------------------------------------------------

struct llama_shadow_cpu::impl {
    // geometry
    int   W = 0, n_ff = 0, E = 0, K = 0, L = 0, nh = 0, hd = 0, n_ctx = 0, n_vocab = 0;
    float eps = 1e-5f;

    // embeddings
    const ggml_tensor *      tok = nullptr;   // [n_vocab][W], read in place (F16 / F32) or from tok_own
    std::vector<ggml_fp16_t> tok_own;
    const ggml_fp16_t *      tok16 = nullptr;
    const float *            tok32 = nullptr;
    std::vector<float>       pos_emb;         // [n_ctx][W]

    std::vector<layer_w> layers;
    arena                weights;   // the matrices' private copy (LLAMA_SHADOW_CPU_COPY), in the order a token reads them

    // own K/V by position: [L][2][n_ctx][W]; F16 unless every weight is F32 (the stock shadow's automatic KV type)
    bool                     kv_f16 = true;
    std::vector<ggml_fp16_t> kv16;
    std::vector<float>       kv32;
    int                      n_filled = 0;    // positions [0, n_filled) are cached

    // KV-borrow
    bool                 has_kvb = false;
    int                  G = 0, R = 0, H = 0, D = 0, HD = 0, window = 0;
    std::vector<uint8_t> sliding;
    const llama_kvb_link * link = nullptr;
    ggml_type            m_type = GGML_TYPE_F16;    // the target cache's K/V type: F16 or F32
    size_t               m_row  = 0;                // bytes of one position's K (or V) row: G * D elements
    // The mirror: [L][2][n_ctx] rows by target position. In the target device's pinned host memory when it has such a
    // buffer type, so the per-token readback is a queue of truly asynchronous copies and one wait (to pageable memory
    // each small device-to-host copy blocks); else plain memory.
    std::vector<uint8_t>    mbuf;
    ggml_backend_buffer_ptr mpin;
    uint8_t *               mptr   = nullptr;
    size_t                  mbytes = 0;
    bool                    batched_read = false;   // LLAMA_SHADOW_CPU_BATCHED_READ: large reads through the batched call too
    std::vector<std::vector<uint8_t>> mhave;        // [cache][n_ctx]: the position's rows of that cache are mirrored
    std::vector<std::vector<float>>   rope_ff;      // [L]: the target's rotary frequency factors, when it has any
    // scratch of mirror_update
    std::vector<const ggml_tensor *> g_tensors;
    std::vector<size_t>              g_off, g_size, g_doff;

    std::unique_ptr<spin_pool> pool;
    std::vector<scratch>       scr;      // [threads]
    std::vector<float>         X, Q;     // multi-token evals: [T][W]
    std::vector<int32_t>       ids_t;    // multi-token: [T][K]
    std::vector<float>         wts_t;    // multi-token: [T][K]

    size_t      own_bytes = 0;
    counters    cnt;
    uint64_t *  tph = nullptr;   // the phase timers while a single-token eval is in route()
    std::string desc;
    std::mutex  mtx;   // eval against clear_kv / set_kv_borrow
    std::mutex  mmtx;  // the mirror's readbacks (an eval's against mirror()'s, 0039); taken after mtx

    size_t kv_at(int l, int w, int pos) const { return (((size_t) l * 2 + w) * n_ctx + pos) * W; }
    size_t m_at(int l, int w, int pos) const { return (((size_t) l * 2 + w) * n_ctx + pos) * m_row; }

    void init_scratch(scratch & s) const {
        s.x.resize(W);
        s.q.resize(W);
        s.n1.resize(W);
        s.qkv.resize((size_t) 3 * W);
        s.att.resize(std::max(W, HD));
        s.sc.resize((size_t) std::max(nh, H) * n_ctx);
        s.xn.resize(W);
        s.bq.resize(std::max(1, HD));
        s.bo.resize(std::max(1, HD));
        s.h.resize(W);
        s.logits.resize(E);
        s.probs.resize(E);
        s.up.resize((size_t) K * n_ff);
        s.dn.resize((size_t) K * W);
        s.tmp.resize(std::max(W, HD));
        s.cs.resize(std::max(2, D + 2));
    }

    void load(const llama_model_gptoss_shadow & m, uint32_t ctx, int32_t n_threads, ggml_type kv_type) {
        const auto & hp = m.hparams;
        W       = (int) hp.n_embd;
        E       = (int) hp.n_expert;
        K       = (int) hp.n_expert_used(0);
        L       = m.n_phys;
        nh      = (int) hp.n_head(0);
        n_ctx   = (int) std::min<uint32_t>(ctx > 0 ? ctx : hp.n_ctx_train, hp.n_ctx_train);
        n_vocab = (int) m.n_vocab;
        eps     = hp.f_norm_eps;
        n_ff    = (int) hp.n_ff_exp(0);
        if (W <= 0 || E <= 0 || K <= 0 || K > E || K > 16 || L <= 0 || nh <= 0 || W % nh != 0 || n_ctx <= 0 || n_ff <= 0) {
            throw std::runtime_error("shadow cpu: invalid shadow geometry");
        }
        if (hp.n_head_kv(0) != hp.n_head(0)) {
            throw std::runtime_error("shadow cpu: grouped-query shadows are not covered");
        }
        hd = W / nh;
        for (int il = 0; il < L; ++il) {
            if ((int) hp.n_head(il) != nh || (int) hp.n_expert_used(il) != K || (int) hp.n_ff_exp(il) != n_ff) {
                throw std::runtime_error("shadow cpu: layers differ in shape");
            }
        }

        // embeddings
        tok = m.tok_embd;
        if (tok == nullptr || m.pos_embd == nullptr || tok->ne[0] != W || tok->ne[1] < n_vocab) {
            throw std::runtime_error("shadow cpu: unexpected embedding tensors");
        }
        const bool tok_host = tok->buffer == nullptr || ggml_backend_buffer_is_host(tok->buffer);
        if (tok_host && tok->type == GGML_TYPE_F16) {
            tok16 = (const ggml_fp16_t *) tok->data;
        } else if (tok_host && tok->type == GGML_TYPE_F32) {
            tok32 = (const float *) tok->data;
        } else {
            std::vector<float> full;
            tensor_f32(tok, full);
            tok_own.resize(full.size());
            ggml_fp32_to_fp16_row(full.data(), tok_own.data(), (int64_t) full.size());
            tok16 = tok_own.data();
            own_bytes += tok_own.size() * sizeof(ggml_fp16_t);
        }
        {
            std::vector<float> full;
            tensor_f32(m.pos_embd, full);
            if (m.pos_embd->ne[0] != W || m.pos_embd->ne[1] < n_ctx) {
                throw std::runtime_error("shadow cpu: unexpected position embedding");
            }
            pos_emb.assign(full.begin(), full.begin() + (size_t) n_ctx * W);
            own_bytes += pos_emb.size() * sizeof(float);
        }

        has_kvb = m.has_kvb();
        if (has_kvb) {
            G      = (int) m.kvb_kv_heads;
            R      = (int) m.kvb_r;
            D      = (int) m.kvb_head_dim;
            H      = G * R;
            HD     = H * D;
            window = (int) m.kvb_window;
            sliding.assign(m.kvb_sliding.begin(), m.kvb_sliding.end());
            if (D % 2 != 0) {
                throw std::runtime_error("shadow cpu: odd borrow head width");
            }
        }

        bool all_f32 = tok->type == GGML_TYPE_F32;
        layers.resize(L);
        for (int il = 0; il < L; ++il) {
            const auto & src = m.layers[il];
            auto & dst = layers[il];
            tensor_f32(src.attn_norm,   dst.ln1_g);
            tensor_f32(src.attn_norm_b, dst.ln1_b);
            tensor_f32(src.ffn_norm,    dst.ln2_g);
            tensor_f32(src.ffn_norm_b,  dst.ln2_b);
            dst.wq.load(src.wq, W, W);
            dst.wk.load(src.wk, W, W);
            dst.wv.load(src.wv, W, W);
            dst.wo.load(src.wo, W, W);
            dst.wg.load(src.ffn_gate_inp, E, W);
            if (src.ffn_up_exps == nullptr || src.ffn_down_exps == nullptr || src.ffn_up_exps->ne[1] != n_ff ||
                    src.ffn_up_exps->ne[2] != E || src.ffn_down_exps->ne[0] != n_ff || src.ffn_down_exps->ne[1] != W ||
                    src.ffn_down_exps->ne[2] != E) {
                throw std::runtime_error("shadow cpu: unexpected expert shapes");
            }
            dst.up.load(src.ffn_up_exps,   (int64_t) E * n_ff, W);
            dst.dn.load(src.ffn_down_exps, (int64_t) E * W,    n_ff);
            tensor_f32(src.ffn_up_exps_b,   dst.up_b);
            tensor_f32(src.ffn_down_exps_b, dst.dn_b);
            if ((int) dst.ln1_g.size() != W || (int) dst.ln1_b.size() != W || (int) dst.ln2_g.size() != W ||
                    (int) dst.ln2_b.size() != W || (int) dst.up_b.size() != E * n_ff || (int) dst.dn_b.size() != E * W) {
                throw std::runtime_error("shadow cpu: unexpected norm or bias shapes");
            }
            all_f32 = all_f32 && src.ffn_up_exps->type == GGML_TYPE_F32;
            own_bytes += dst.wq.own_bytes() + dst.wk.own_bytes() + dst.wv.own_bytes() + dst.wo.own_bytes() + dst.wg.own_bytes() +
                         dst.up.own_bytes() + dst.dn.own_bytes() + (dst.up_b.size() + dst.dn_b.size()) * sizeof(float);

            if (has_kvb) {
                const auto & kb = m.kvb.at(il);
                tensor_f32(kb.norm,   dst.bn_g);
                tensor_f32(kb.norm_b, dst.bn_b);
                dst.bwq.load(kb.wq, HD, W);
                tensor_f32(kb.bq, dst.bbq);
                dst.bwo.load(kb.wo, W, HD);
                tensor_f32(kb.bo, dst.bbo);
                tensor_f32(kb.sinks, dst.sinks);
                if ((int) dst.bn_g.size() != W || (int) dst.bn_b.size() != W || (int) dst.bbq.size() != HD ||
                        (int) dst.bbo.size() != W || (int) dst.sinks.size() != H) {
                    throw std::runtime_error("shadow cpu: unexpected borrow shapes");
                }
                own_bytes += dst.bwq.own_bytes() + dst.bwo.own_bytes();
            }
        }

        // the matrices that are read in place move to one private block, in the order a token reads them
        bool copy = true;
        if (const char * v = getenv("LLAMA_SHADOW_CPU_COPY"); v && *v == '0') {
            copy = false;
        }
        struct item { mat * m; int64_t rows; };
        std::vector<item> items;
        size_t total = 0;
        for (auto & lw : layers) {
            for (const item & it : { item{ &lw.wq, W }, item{ &lw.wk, W }, item{ &lw.wv, W }, item{ &lw.wo, W },
                                     item{ &lw.bwq, HD }, item{ &lw.bwo, W }, item{ &lw.wg, E },
                                     item{ &lw.up, (int64_t) E * n_ff }, item{ &lw.dn, (int64_t) E * W } }) {
                if (it.m->w16 == nullptr && it.m->w32 == nullptr) {
                    continue;   // no borrow block
                }
                const size_t b = it.m->in_place_bytes(it.rows);
                if (b > 0) {
                    items.push_back(it);
                    total += (b + 63) / 64 * 64;
                }
            }
        }
        if (copy && total > 0 && weights.alloc(total)) {
            size_t off = 0;
            for (const item & it : items) {
                const size_t b = it.m->in_place_bytes(it.rows);
                it.m->move_to((uint8_t *) weights.base + off, b);
                off += (b + 63) / 64 * 64;
            }
            own_bytes += total;
        } else {
            copy = false;
        }

        kv_f16 = kv_type == GGML_TYPE_F16 || (kv_type != GGML_TYPE_F32 && !all_f32);
        const size_t kv_elems = (size_t) L * 2 * n_ctx * W;
        if (kv_f16) {
            kv16.assign(kv_elems, 0);
            own_bytes += kv_elems * sizeof(ggml_fp16_t);
        } else {
            kv32.assign(kv_elems, 0.0f);
            own_bytes += kv_elems * sizeof(float);
        }

        pool = std::make_unique<spin_pool>(std::max(1, n_threads));
        scr.resize(pool->size());
        for (auto & s : scr) {
            init_scratch(s);
        }

        desc = format("width %d, %d layers, %d heads, %d experts (top-%d, hidden %d), ctx %d, weights %s%s, own KV %s, %d thread(s), %s",
                W, L, nh, E, K, n_ff, n_ctx,
                layers[0].up.w32 ? "F32" : "F16",
                !layers[0].up.own.empty() ? " (converted)" : copy ? (weights.mapped ? " (private copy, huge pages advised)" : " (private copy)") : " in place",
                kv_f16 ? "F16" : "F32", pool->size(), g_simd ? "AVX2+FMA+F16C" : "plain loops");
        if (has_kvb) {
            desc += format(", borrow G %d r %d D %d window %d", G, R, D, window);
        }
    }

    // ---- the mirror of the target's K/V ----------------------------------------------------------------------------

    bool link_check(const llama_kvb_link * lk, std::string & err) {
        if (!has_kvb) {
            err = "the shadow has no borrow block";
            return false;
        }
        if ((int) lk->layers.size() != L || lk->n_swa != window) {
            err = format("target has %zu layers and window %d, the shadow %d and %d", lk->layers.size(), lk->n_swa, L, window);
            return false;
        }
        ggml_type kt = GGML_TYPE_COUNT;
        for (int il = 0; il < L; ++il) {
            const auto & s = lk->layers[il];
            if (s.k == nullptr || s.v == nullptr || s.v_trans || s.k_rot || s.v_rot) {
                err = format("layer %d: a transposed or rotated target cache is not mirrored (use flash attention and F16 K/V)", il);
                return false;
            }
            if (s.n_head_kv != G || s.head_dim != D || s.k->ne[0] != (int64_t) G * D || s.v->ne[0] != (int64_t) G * D) {
                err = format("layer %d: target K/V %d x %d, the shadow was trained on %d x %d", il, s.n_head_kv, s.head_dim, G, D);
                return false;
            }
            if (s.swa != (sliding[il] != 0)) {
                err = format("layer %d: sliding / full disagreement with the target", il);
                return false;
            }
            if (s.k->type != s.v->type || (s.k->type != GGML_TYPE_F16 && s.k->type != GGML_TYPE_F32) ||
                    (kt != GGML_TYPE_COUNT && s.k->type != kt)) {
                err = format("layer %d: target K/V types %s / %s (the mirror covers F16 and F32, one type for all layers)", il,
                        ggml_type_name(s.k->type), ggml_type_name(s.v->type));
                return false;
            }
            kt = s.k->type;
            if (s.rope.n_rot > 0) {
                if (s.rope.n_rot > D || s.rope.n_rot % 2 != 0 || s.rope.n_offs != 0 ||
                        (s.rope.type != GGML_ROPE_TYPE_NORMAL && s.rope.type != GGML_ROPE_TYPE_NEOX)) {
                    err = format("layer %d: the target's rotary (type %d, %d dims, offset %d) is not covered", il, s.rope.type,
                            s.rope.n_rot, s.rope.n_offs);
                    return false;
                }
            }
            if (s.cache < 0 || s.cache > 7) {
                err = "unexpected cache index";
                return false;
            }
        }
        m_type = kt;
        return true;
    }

    bool set_link(const llama_kvb_link * lk, std::string & err) {
        std::lock_guard<std::mutex> g(mtx);
        if (lk == nullptr) {
            link = nullptr;
            return true;
        }
        if (!link_check(lk, err)) {
            return false;
        }
        m_row = (size_t) G * D * (m_type == GGML_TYPE_F16 ? sizeof(ggml_fp16_t) : sizeof(float));
        const size_t bytes = (size_t) L * 2 * n_ctx * m_row;
        if (mbytes != bytes) {
            mpin.reset();
            mbuf.clear();
            mptr = nullptr;
            ggml_backend_buffer_t kb = lk->layers[0].k->view_src ? lk->layers[0].k->view_src->buffer : lk->layers[0].k->buffer;
            ggml_backend_dev_t dev = kb ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(kb)) : nullptr;
            ggml_backend_buffer_type_t hb = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            bool pinned = true;
            if (const char * v = getenv("LLAMA_SHADOW_CPU_PINNED"); v && *v == '0') {
                pinned = false;
            }
            if (const char * v = getenv("LLAMA_SHADOW_CPU_BATCHED_READ"); v && *v && *v != '0') {
                batched_read = true;
            }
            if (hb != nullptr && pinned) {
                mpin.reset(ggml_backend_buft_alloc_buffer(hb, bytes));
                if (mpin) {
                    mptr = (uint8_t *) ggml_backend_buffer_get_base(mpin.get());
                }
            }
            if (mptr == nullptr) {
                mpin.reset();
                mbuf.assign(bytes, 0);
                mptr = mbuf.data();
            } else {
                memset(mptr, 0, bytes);
            }
            own_bytes += bytes - mbytes;
            mbytes = bytes;
            desc += mpin ? ", mirror in pinned host memory" : ", mirror in plain memory";
        }
        int n_caches = 0;
        rope_ff.assign(L, {});
        for (int il = 0; il < L; ++il) {
            const auto & s = lk->layers[il];
            n_caches = std::max(n_caches, s.cache + 1);
            if (s.rope.n_rot > 0 && s.rope.factors != nullptr) {
                const int n = s.rope.n_rot / 2;
                if (s.rope.factors->type != GGML_TYPE_F32 || ggml_nelements(s.rope.factors) < n) {
                    err = "the target's rotary factors have an unexpected shape";
                    return false;
                }
                rope_ff[il].resize((size_t) D / 2, 1.0f);
                ggml_backend_tensor_get(s.rope.factors, rope_ff[il].data(), 0, (size_t) n * sizeof(float));
            }
        }
        mhave.assign(n_caches, std::vector<uint8_t>((size_t) n_ctx, 0));
        link = lk;
        return true;
    }

    // Reads back the rows of every snapshot cell whose position is below p_end and not mirrored yet: all layers, K and
    // V, in one batched call (CUDA: one hand-off).
    bool mirror_update(llama_pos p_end, const std::vector<llama_kvb_cache_state> & caches, bool pre = false) {
        std::lock_guard<std::mutex> mg(mmtx);
        const int64_t t0 = ggml_time_us();
        g_tensors.clear();
        g_off.clear();
        g_size.clear();
        g_doff.clear();
        struct range { int cache; uint32_t cell0; llama_pos pos0; uint32_t n; };
        std::vector<range> ranges;
        if (caches.size() < mhave.size()) {
            LLAMA_LOG_ERROR("%s: the snapshot has %zu caches, the link %zu\n", __func__, caches.size(), mhave.size());
            return false;
        }
        size_t rows = 0;
        for (int c = 0; c < (int) mhave.size(); ++c) {
            const auto & st = caches[c];
            auto & have = mhave[c];
            for (uint32_t j = 0; j < st.n_kv && j < st.cell_pos.size(); ++j) {
                const llama_pos q = st.cell_pos[j];
                if (q < 0 || q >= p_end || q >= n_ctx || have[q]) {
                    continue;
                }
                if (!ranges.empty() && ranges.back().cache == c && ranges.back().cell0 + ranges.back().n == j &&
                        ranges.back().pos0 + (llama_pos) ranges.back().n == q) {
                    ranges.back().n++;
                } else {
                    ranges.push_back({ c, j, q, 1 });
                }
                rows++;
            }
        }
        if (ranges.empty()) {
            return true;
        }
        size_t bytes = 0;
        for (int il = 0; il < L; ++il) {
            const auto & s = link->layers[il];
            const size_t krow = ggml_row_size(s.k->type, s.k->ne[0]);
            for (const auto & r : ranges) {
                if (r.cache != s.cache) {
                    continue;
                }
                if ((uint64_t) r.cell0 + r.n > (uint64_t) s.k->ne[1] || krow != m_row) {
                    LLAMA_LOG_ERROR("%s: a snapshot cell lies outside the target's K/V storage\n", __func__);
                    return false;
                }
                for (int w = 0; w < 2; ++w) {
                    g_tensors.push_back(w == 0 ? s.k : s.v);
                    g_off.push_back((size_t) r.cell0 * m_row);
                    g_size.push_back((size_t) r.n * m_row);
                    g_doff.push_back(m_at(il, w, r.pos0));
                    bytes += (size_t) r.n * m_row;
                }
            }
        }
        // A token's rows (72 reads of ~1 KiB) go out as one batched call: a queue of asynchronous copies and one wait. A
        // prefill's ranges are read one by one: for large reads the batched call first tries to register the destination
        // span with the device, which fails on memory that is already pinned and showed as a brief ~390 MiB transient
        // in the device's used memory (nvidia-smi) at each prompt. LLAMA_SHADOW_CPU_BATCHED_READ=1: always batched.
        bool big = false;
        for (size_t sz : g_size) {
            big = big || sz > (size_t) 64 * 1024;
        }
        if (big && !batched_read) {
            for (size_t i = 0; i < g_tensors.size(); ++i) {
                ggml_backend_tensor_get(g_tensors[i], mptr + g_doff[i], g_off[i], g_size[i]);
            }
        } else {
            ggml_backend_tensor_get_n(g_tensors.data(), mptr, g_off.data(), g_size.data(), g_doff.data(), g_tensors.size());
        }
        for (const auto & r : ranges) {
            memset(mhave[r.cache].data() + r.pos0, 1, r.n);
        }
        cnt.mirror_calls++;
        cnt.mirror_rows  += rows;
        cnt.mirror_bytes += bytes;
        cnt.mirror_us    += (uint64_t) (ggml_time_us() - t0);
        if (pre) {
            cnt.premirror_calls++;
            cnt.premirror_rows += rows;
            cnt.premirror_us   += (uint64_t) (ggml_time_us() - t0);
        }
        return true;
    }

    // the mirrored positions a borrow query at target position pt reads at layer il: [lo, pt)
    int borrow_lo(int il, llama_pos pt) const {
        return sliding[il] ? std::max<llama_pos>(0, pt - window + 1) : 0;
    }

    bool mirror_covers(llama_pos pt) const {
        for (int il = 0; il < L; ++il) {
            const auto & have = mhave[link->layers[il].cache];
            for (llama_pos q = borrow_lo(il, pt); q < pt; ++q) {
                if (!have[q]) {
                    return false;
                }
            }
        }
        return true;
    }

    // ---- one layer of one token ------------------------------------------------------------------------------------

    // f(r0, r1) over [0, rows) in the pool's threads (blocks of eight rows), or inline
    template <typename F>
    void par_rows(bool par, int rows, F && f) {
        const int nt = par ? pool->size() : 1;
        if (nt == 1 || rows < 64) {
            f(0, rows);
            return;
        }
        pool->run(nt, [&](int i) {
            const int r0 = (int) ((int64_t) rows * i / nt) & ~7;
            const int r1 = i + 1 == nt ? rows : (int) ((int64_t) rows * (i + 1) / nt) & ~7;
            if (r1 > r0) {
                f(r0, r1);
            }
        });
    }

    void pmul(bool par, const mat & m, size_t row0, int rows, int cols, const float * x, const float * bias, float * y) {
        par_rows(par, rows, [&](int r0, int r1) {
            m.mul(row0 + r0, r1 - r0, cols, x, bias ? bias + r0 : nullptr, y + r0);
        });
    }

    // LN1, the q / k / v projections; k and v go to the cache at position p, q stays in s.qkv[0, W)
    void phase_a(int il, llama_pos p, const float * x, scratch & s, bool par) {
        const auto & lw = layers[il];
        layer_norm(x, W, eps, lw.ln1_g.data(), lw.ln1_b.data(), s.n1.data());
        const mat * const ms[3] = { &lw.wq, &lw.wk, &lw.wv };
        const int nt = par ? pool->size() : 1;
        if (nt == 1) {
            for (int j = 0; j < 3; ++j) {
                ms[j]->mul(0, W, W, s.n1.data(), nullptr, s.qkv.data() + (size_t) j * W);
            }
        } else {
            pool->run(3 * nt, [&](int i) {
                const int j  = i / nt, c = i % nt;
                const int r0 = (int) ((int64_t) W * c / nt) & ~7;
                const int r1 = c + 1 == nt ? W : (int) ((int64_t) W * (c + 1) / nt) & ~7;
                if (r1 > r0) {
                    ms[j]->mul((size_t) r0, r1 - r0, W, s.n1.data(), nullptr, s.qkv.data() + (size_t) j * W + r0);
                }
            });
        }
        if (kv_f16) {
            f32_to_f16(s.qkv.data() + W,     kv16.data() + kv_at(il, 0, p), W);
            f32_to_f16(s.qkv.data() + 2 * W, kv16.data() + kv_at(il, 1, p), W);
        } else {
            memcpy(kv32.data() + kv_at(il, 0, p), s.qkv.data() + W,     (size_t) W * sizeof(float));
            memcpy(kv32.data() + kv_at(il, 1, p), s.qkv.data() + 2 * W, (size_t) W * sizeof(float));
        }
    }

    // Attention of nq query heads (r per K/V head) of width d over rows [0, n) of K and V (row stride `stride`
    // elements): scores, softmax (with the head's sink logit when given), the value mix into out[nq d]. One sequential
    // pass over K and one over V when the fused kernels cover the shape; rows split over the pool when par.
    template <typename Et>
    void attention(const Et * Kp, const Et * Vp, size_t stride, int n, const float * q, int nq, int r, int d, float scale,
            const float * sinks, scratch & s, float * out, bool par) {
        const size_t sn = (size_t) n_ctx;
        float * sc = s.sc.data();
        std::fill(out, out + (size_t) nq * d, 0.0f);
        if (n <= 0) {
            return;   // nothing to read: with a sink the mix is zero, as the graph's
        }
#if SCPU_X86
        if (g_simd && (nq == 4 || nq == 8) && d % 8 == 0) {
            const int nt = par && n >= 128 ? pool->size() : 1;
            auto rows = [&](int i, int & j0, int & j1) {
                j0 = (int) ((int64_t) n * i / nt) & ~1;
                j1 = i + 1 == nt ? n : (int) ((int64_t) n * (i + 1) / nt) & ~1;
            };
            if (nt == 1) {
                attn_scores_simd(Kp, stride, 0, n, q, nq, r, d, scale, sc, sn);
            } else {
                pool->run(nt, [&](int i) {
                    int j0, j1;
                    rows(i, j0, j1);
                    attn_scores_simd(Kp, stride, j0, j1, q, nq, r, d, scale, sc, sn);
                });
            }
            for (int h = 0; h < nq; ++h) {
                softmax_ip(sc + (size_t) h * sn, n, sinks ? &sinks[h] : nullptr);
            }
            if (nt == 1) {
                attn_accum_simd(Vp, stride, 0, n, sc, sn, nq, r, d, out);
            } else {
                const size_t w = (size_t) nq * d;
                if (s.part.size() < w * nt) {
                    s.part.resize(w * nt);
                }
                std::fill(s.part.begin(), s.part.begin() + w * nt, 0.0f);
                pool->run(nt, [&](int i) {
                    int j0, j1;
                    rows(i, j0, j1);
                    attn_accum_simd(Vp, stride, j0, j1, sc, sn, nq, r, d, s.part.data() + w * i);
                });
                for (int i = 0; i < nt; ++i) {
                    const float * pp = s.part.data() + w * i;
                    for (size_t k = 0; k < w; ++k) {
                        out[k] += pp[k];
                    }
                }
            }
            return;
        }
#endif
        auto one = [&](int h) {
            const size_t off = (size_t) (h / r) * d;
            head_scores(Kp + off, stride, n, q + (size_t) h * d, d, scale, sc + (size_t) h * sn);
            softmax_ip(sc + (size_t) h * sn, n, sinks ? &sinks[h] : nullptr);
            head_accum(Vp + off, stride, n, sc + (size_t) h * sn, d, out + (size_t) h * d);
        };
        if (par && n >= 64) {
            pool->run(nq, one);
        } else {
            for (int h = 0; h < nq; ++h) {
                one(h);
            }
        }
    }

    // x += Wo attn(Wq' norm(x) + bq' with the target's rotary; the target's K/V of earlier tokens; sinks) + bo
    void borrow(int il, llama_pos p, float * x, scratch & s, bool par) {
        const auto & lw  = layers[il];
        const auto & src = link->layers[il];
        const llama_pos pt = p + link->pos_offset;
        layer_norm(x, W, eps, lw.bn_g.data(), lw.bn_b.data(), s.xn.data());
        pmul(par, lw.bwq, 0, HD, W, s.xn.data(), lw.bbq.data(), s.bq.data());
        if (src.rope.n_rot > 0) {
            rope_cache((float) pt, src.rope, rope_ff[il].empty() ? nullptr : rope_ff[il].data(), D, s.cs.data());
            for (int h = 0; h < H; ++h) {
                rope_apply(s.bq.data() + (size_t) h * D, src.rope.n_rot, src.rope.type == GGML_ROPE_TYPE_NEOX, s.cs.data());
            }
        }
        const int lo = borrow_lo(il, pt);
        const int n  = (int) pt - lo;
        const uint8_t * mk = mptr + m_at(il, 0, lo);
        const uint8_t * mv = mptr + m_at(il, 1, lo);
        lw.bwo.touch(0, 4096);
        if (m_type == GGML_TYPE_F16) {
            attention((const ggml_fp16_t *) mk, (const ggml_fp16_t *) mv, (size_t) G * D, n, s.bq.data(), H, R, D, src.kq_scale,
                    lw.sinks.data(), s, s.bo.data(), par);
        } else {
            attention((const float *) mk, (const float *) mv, (size_t) G * D, n, s.bq.data(), H, R, D, src.kq_scale,
                    lw.sinks.data(), s, s.bo.data(), par);
        }
        pmul(par, lw.bwo, 0, W, HD, s.bo.data(), lw.bbo.data(), s.tmp.data());
        for (int i = 0; i < W; ++i) {
            x[i] += s.tmp[i];
        }
    }

    // attention, the borrow, LN2 and the router: the layer's forecast (ids descending, scores from the E-way softmax),
    // and the top-k mixing weights for the experts. q is the query phase_a left.
    void route(int il, llama_pos p, const float * q, float * x, scratch & s, bool par, int32_t * ids, float * scores,
            float * topk_logits, float * wts, float * full_logits, float * full_probs) {
        const auto & lw = layers[il];
        int64_t t1 = tph ? ggml_time_us() : 0;
        const float att_scale = 1.0f / sqrtf((float) hd);
        lw.wo.touch(0, 4096);
        if (kv_f16) {
            attention(kv16.data() + kv_at(il, 0, 0), kv16.data() + kv_at(il, 1, 0), (size_t) W, (int) p + 1, q, nh, 1, hd, att_scale,
                    nullptr, s, s.att.data(), par);
        } else {
            attention(kv32.data() + kv_at(il, 0, 0), kv32.data() + kv_at(il, 1, 0), (size_t) W, (int) p + 1, q, nh, 1, hd, att_scale,
                    nullptr, s, s.att.data(), par);
        }
        pmul(par, lw.wo, 0, W, W, s.att.data(), nullptr, s.tmp.data());
        for (int i = 0; i < W; ++i) {
            x[i] += s.tmp[i];
        }
        if (tph) {
            const int64_t t2 = ggml_time_us();
            tph[1] += (uint64_t) (t2 - t1);
            t1 = t2;
        }
        if (link != nullptr) {
            borrow(il, p, x, s, par);
        }
        if (tph) {
            const int64_t t2 = ggml_time_us();
            tph[2] += (uint64_t) (t2 - t1);
            t1 = t2;
        }
        layer_norm(x, W, eps, lw.ln2_g.data(), lw.ln2_b.data(), s.h.data());
        pmul(par, lw.wg, 0, E, W, s.h.data(), nullptr, s.logits.data());
        top_k(s.logits.data(), E, K, ids);
        for (int j = 0; j < K; ++j) {
            wts[j] = s.logits[ids[j]];
            lw.up.touch((size_t) ids[j] * n_ff, 4096);   // the chosen experts are cold: start their first pages now
        }
        if (topk_logits) {
            memcpy(topk_logits, wts, (size_t) K * sizeof(float));
        }
        softmax_ref(wts, K, nullptr);
        if (full_logits) {
            memcpy(full_logits, s.logits.data(), (size_t) E * sizeof(float));
        }
        memcpy(s.probs.data(), s.logits.data(), (size_t) E * sizeof(float));
        softmax_ip(s.probs.data(), E, nullptr);
        for (int j = 0; j < K; ++j) {
            scores[j] = s.probs[ids[j]];
        }
        if (full_probs) {
            memcpy(full_probs, s.probs.data(), (size_t) E * sizeof(float));
        }
        if (tph) {
            tph[3] += (uint64_t) (ggml_time_us() - t1);
        }
    }

    // x += sum_j w_j (down_e gelu(up_e h + b_up) + b_down), e = ids[j]; h is what route left in s.h
    void experts(int il, float * x, scratch & s, bool par, const int32_t * ids, const float * wts) {
        const auto & lw = layers[il];
        auto one = [&](int j) {
            const int e = ids[j];
            float * up = s.up.data() + (size_t) j * n_ff;
            float * dn = s.dn.data() + (size_t) j * W;
            lw.dn.touch((size_t) e * W, 4096);
            lw.up.mul((size_t) e * n_ff, n_ff, W, s.h.data(), lw.up_b.data() + (size_t) e * n_ff, up);
            gelu_erf_ip(up, n_ff);
            lw.dn.mul((size_t) e * W, W, n_ff, up, lw.dn_b.data() + (size_t) e * W, dn);
        };
        if (par) {
            pool->run(K, one);
        } else {
            for (int j = 0; j < K; ++j) {
                one(j);
            }
        }
        for (int j = 0; j < K; ++j) {
            const float * dn = s.dn.data() + (size_t) j * W;
            const float   w  = wts[j];
            for (int i = 0; i < W; ++i) {
                x[i] += w * dn[i];
            }
        }
    }

    void embed(llama_token t, llama_pos p, float * x) const {
        const float * pe = pos_emb.data() + (size_t) p * W;
        if (tok16) {
            const ggml_fp16_t * row = tok16 + (size_t) t * W;
            for (int i = 0; i < W; ++i) {
                x[i] = ggml_fp16_to_fp32(row[i]) + pe[i];
            }
        } else {
            const float * row = tok32 + (size_t) t * W;
            for (int i = 0; i < W; ++i) {
                x[i] = row[i] + pe[i];
            }
        }
    }

    bool eval(const llama_token * tokens, const llama_pos * pos, int32_t T, llama_shadow_output & out, const eval_opts & o) {
        std::lock_guard<std::mutex> g(mtx);
        const int64_t t0 = ggml_time_us();
        if (T <= 0) {
            return false;
        }
        for (int32_t t = 0; t < T; ++t) {
            if (tokens[t] < 0 || tokens[t] >= n_vocab || pos[t] != n_filled + t || pos[t] >= n_ctx) {
                LLAMA_LOG_ERROR("%s: token %d at position %d does not continue the %d cached positions (context %d, vocabulary %d)\n",
                        __func__, (int) tokens[t], (int) pos[t], n_filled, n_ctx, n_vocab);
                return false;
            }
        }
        if (has_kvb && link == nullptr) {
            LLAMA_LOG_ERROR("%s: a KV-borrow shadow needs the target's KV cache (set_kv_borrow)\n", __func__);
            return false;
        }
        const llama_pos p0 = pos[0];
        if (link != nullptr) {
            const llama_pos pt_end = p0 + T - 1 + link->pos_offset;   // the last query reads positions below this
            if (link->pos_offset != 0 || pt_end >= n_ctx) {
                LLAMA_LOG_ERROR("%s: the mirror covers target positions below %d without an offset\n", __func__, n_ctx);
                return false;
            }
            if (!mirror_update(pt_end, link->caches)) {
                return false;
            }
            for (int32_t t = 0; t < T; ++t) {
                if (!mirror_covers(p0 + t)) {
                    LLAMA_LOG_ERROR("%s: the target's K/V for a position before %d are no longer in its cache\n", __func__, (int) (p0 + t));
                    return false;
                }
            }
        }

        out.n_tokens      = T;
        out.n_visits      = L;
        out.n_expert      = E;
        out.n_expert_used = K;
        out.ids.resize((size_t) T * L * K);
        out.scores.resize((size_t) T * L * K);
        if (o.topk_logits) {
            out.topk_logits.resize((size_t) T * L * K);
        } else {
            out.topk_logits.clear();
        }
        if (o.keep_full_outputs) {
            out.logits.resize((size_t) T * L * E);
            out.probs.resize((size_t) T * L * E);
        } else {
            out.logits.clear();
            out.probs.clear();
        }
        auto at_k = [&](std::vector<float> & v, int32_t t, int il) { return v.empty() ? nullptr : v.data() + ((size_t) t * L + il) * K; };
        auto at_e = [&](std::vector<float> & v, int32_t t, int il) { return v.empty() ? nullptr : v.data() + ((size_t) t * L + il) * E; };

        pool->heat(true);
        if (T == 1) {
            scratch & s = scr[0];
            const bool par = pool->size() > 1;
            const bool chunked = o.on_chunk != nullptr && *o.on_chunk && o.chunk_ends != nullptr && !o.chunk_ends->empty();
            size_t chunk = 0;
            int32_t released = 0;
            float wts[16];
            embed(tokens[0], p0, s.x.data());
            for (int il = 0; il < L; ++il) {
                const int64_t ta = ggml_time_us();
                phase_a(il, p0, s.x.data(), s, par);
                int32_t * ids = out.ids.data() + (size_t) il * K;
                tph = &cnt.phase_us[0];
                tph[0] += (uint64_t) (ggml_time_us() - ta);
                route(il, p0, s.qkv.data(), s.x.data(), s, par, ids, out.scores.data() + (size_t) il * K,
                        at_k(out.topk_logits, 0, il), wts, at_e(out.logits, 0, il), at_e(out.probs, 0, il));
                tph = nullptr;
                if (il == 0) {
                    cnt.first_us += (uint64_t) (ggml_time_us() - t0);
                }
                if (chunked && chunk < o.chunk_ends->size() && (*o.chunk_ends)[chunk] == il + 1) {
                    (*o.on_chunk)(out, released, il + 1);   // the forecast leaves before this layer's experts run
                    released = il + 1;
                    chunk++;
                }
                if (il + 1 < L) {   // the last layer's experts feed nothing
                    const int64_t te = ggml_time_us();
                    experts(il, s.x.data(), s, par, ids, wts);
                    cnt.phase_us[4] += (uint64_t) (ggml_time_us() - te);
                }
            }
            n_filled = p0 + 1;
            cnt.evals++;
            cnt.eval_us += (uint64_t) (ggml_time_us() - t0);
        } else {
            X.resize((size_t) T * W);
            Q.resize((size_t) T * W);
            ids_t.resize((size_t) T * K);
            wts_t.resize((size_t) T * K);
            for (int32_t t = 0; t < T; ++t) {
                embed(tokens[t], p0 + t, X.data() + (size_t) t * W);
            }
            const int nb = std::min<int>(pool->size(), T);
            auto block = [&](int b, int32_t & b0, int32_t & b1) {
                b0 = (int32_t) ((int64_t) T * b / nb);
                b1 = (int32_t) ((int64_t) T * (b + 1) / nb);
            };
            for (int il = 0; il < L; ++il) {
                // every token's K/V of this layer first: a query reads the keys of the tokens before it in the batch
                pool->run(nb, [&](int b) {
                    int32_t b0, b1;
                    block(b, b0, b1);
                    scratch & s = scr[b];
                    for (int32_t t = b0; t < b1; ++t) {
                        phase_a(il, p0 + t, X.data() + (size_t) t * W, s, false);
                        memcpy(Q.data() + (size_t) t * W, s.qkv.data(), (size_t) W * sizeof(float));
                    }
                });
                pool->run(nb, [&](int b) {
                    int32_t b0, b1;
                    block(b, b0, b1);
                    scratch & s = scr[b];
                    for (int32_t t = b0; t < b1; ++t) {
                        float *   x   = X.data() + (size_t) t * W;
                        int32_t * ids = out.ids.data() + ((size_t) t * L + il) * K;
                        float *   wts = wts_t.data() + (size_t) t * K;
                        route(il, p0 + t, Q.data() + (size_t) t * W, x, s, false, ids,
                                out.scores.data() + ((size_t) t * L + il) * K, at_k(out.topk_logits, t, il), wts,
                                at_e(out.logits, t, il), at_e(out.probs, t, il));
                        if (il + 1 < L) {
                            experts(il, x, s, false, ids, wts);
                        }
                    }
                });
            }
            n_filled = p0 + T;
            cnt.prefill_tok += (uint64_t) T;
            cnt.prefill_us  += (uint64_t) (ggml_time_us() - t0);
        }
        pool->heat(false);
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> g(mtx);
        std::lock_guard<std::mutex> mg(mmtx);
        n_filled = 0;
        for (auto & h : mhave) {
            std::fill(h.begin(), h.end(), (uint8_t) 0);
        }
    }
};

llama_shadow_cpu::llama_shadow_cpu(std::unique_ptr<impl> ip) : p(std::move(ip)) {}
llama_shadow_cpu::~llama_shadow_cpu() = default;

std::unique_ptr<llama_shadow_cpu> llama_shadow_cpu::create(const llama_model_gptoss_shadow & model, uint32_t n_ctx, int32_t n_threads,
        ggml_type kv_type) {
#if SCPU_X86
    g_simd = ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c();
    if (const char * v = getenv("LLAMA_SHADOW_CPU_SIMD"); v && *v == '0') {
        g_simd = false;   // the plain loops, for checking the kernels against them
    }
#endif
    auto ip = std::make_unique<impl>();
    ip->load(model, n_ctx, n_threads, kv_type);
    return std::unique_ptr<llama_shadow_cpu>(new llama_shadow_cpu(std::move(ip)));
}

bool llama_shadow_cpu::eval(const llama_token * tokens, const llama_pos * pos, int32_t n_tokens, llama_shadow_output & out,
        const eval_opts & opts) {
    return p->eval(tokens, pos, n_tokens, out, opts);
}

void llama_shadow_cpu::clear_kv() { p->clear(); }

bool llama_shadow_cpu::mirror(const std::vector<llama_kvb_cache_state> & caches, llama_pos p_end) {
    // the link is set once, before the first eval; the rows read here are of positions no running eval is reading
    // from the device (it reads below its own positions, and those are mirrored first under mmtx)
    return p->link != nullptr && p->mirror_update(std::min<llama_pos>(p_end, p->n_ctx), caches, true);
}

bool llama_shadow_cpu::set_kv_borrow(const llama_kvb_link * link, std::string & err) { return p->set_link(link, err); }

size_t llama_shadow_cpu::host_bytes() const { return p->own_bytes; }

llama_shadow_cpu::counters llama_shadow_cpu::stats() const {
    std::lock_guard<std::mutex> g(p->mtx);
    std::lock_guard<std::mutex> mg(p->mmtx);
    return p->cnt;
}

std::string llama_shadow_cpu::describe() const { return p->desc; }
