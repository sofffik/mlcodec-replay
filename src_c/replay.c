/* mlreplay: reproducible replay of one optimizer step, bit-identical on any IEEE-754 CPU (x86-64 with FMA, ARM64).
 *
 * Used by mlcodec.replay: a per-step checkpoint stores the gradient and, for every state tensor, the correction between
 * this replay and the actual optimizer output. Restoring = this replay + the correction, bit for bit.
 *
 * Rules that make the result the same on every machine:
 *   - fixed operation order, no contraction by the compiler (built with -ffp-contract=off, never -ffast-math);
 *   - fused multiply-adds only where the reference kernel has them, written as __builtin_fma / __builtin_fmaf
 *     (correctly rounded by definition); sqrt and division are IEEE-exact operations;
 *   - every per-step scalar (bias corrections, step size) is computed once by the writer and passed in, so the reader
 *     never calls pow() or another library function whose last bit may differ between systems.
 *
 * Recipes, each matched against PyTorch's CUDA kernels on every value of GPU captures (RTX 4050, torch 2.5.1):
 *   adamw_fused    torch.optim.AdamW(fused=True)   moments in double with fma (the kernel's hyper-parameters are doubles)
 *   adamw_foreach  torch.optim.AdamW(foreach=True) float ops in the multi-tensor order, fma where CUDA contracts
 *   sgd_fused      torch.optim.SGD(fused=True)     double arithmetic with fma
 *   sgd_foreach    torch.optim.SGD(foreach=True)   float ops, fma where CUDA contracts (also nesterov=True)
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
#include <stddef.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
/* Every NaN the replay writes is the one canonical quiet NaN (0x7fc00000): which NaN bits an operation produces differs
   between x86 and ARM (and with the compiler's code path), so without this a state holding NaN would not restore bit for
   bit on another CPU. The GPU's own NaN bits are kept by the correction. */
static inline float canon(float x) { return x == x ? x : __builtin_nanf(""); }
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

/* Each Adam output is a fresh array, disjoint from all inputs and other outputs.
   This lets the compiler vectorize the independent updates without changing their order per element. */
/* sc (double): lr*wd, beta1, 1-beta1, beta2, 1-beta2, eps, bias_correction2_sqrt (a float value), step_size (a float value) */
API void mlr_adamw_fused(size_t n, const float *w, const float *m, const float *v, const float *g, const double *sc,
                         float *restrict wo, float *restrict mo, float *restrict vo)
{
    const double lw = sc[0], b1 = sc[1], c1 = sc[2], b2 = sc[3], c2 = sc[4], eps = sc[5];
    const float bc2s = (float)sc[6], ss = (float)sc[7];
    size_t i;
    for (i = 0; i < n; i++) {
        double p = (double)w[i], gd = (double)g[i];
        float p1 = (float)(p - lw * p);                                     /* param -= lr * weight_decay * param */
        float m1 = (float)__builtin_fma(b1, (double)m[i], c1 * gd);         /* beta1 * m + (1 - beta1) * g */
        float v1 = (float)__builtin_fma(b2, (double)v[i], (c2 * gd) * gd);  /* beta2 * v + (1 - beta2) * g * g */
        float den = (float)((double)(sqrtf(v1) / bc2s) + eps);              /* sqrt(v) / bc2_sqrt + eps */
        wo[i] = canon(p1 - (ss * m1) / den); mo[i] = canon(m1); vo[i] = canon(v1);   /* param -= step_size * m / denom */
    }
}

/* The fused kernel of newer PyTorch (seen on torch 2.14.1, CUDA 13.0, Tesla T4 and A100): everything in float, the
   hyper-parameters converted to float first.
   sf (float): lr*wd, beta1, 1-beta1, beta2, 1-beta2, eps, bias_correction2_sqrt, step_size = lr / bias_correction1 */
API void mlr_adamw_fused32(size_t n, const float *w, const float *m, const float *v, const float *g, const float *sf,
                           float *restrict wo, float *restrict mo, float *restrict vo)
{
    const float lw = sf[0], b1 = sf[1], c1 = sf[2], b2 = sf[3], c2 = sf[4], eps = sf[5], bc2s = sf[6], ss = sf[7];
    size_t i;
    for (i = 0; i < n; i++) {
        float p1 = __builtin_fmaf(-lw, w[i], w[i]);                         /* param -= lr * weight_decay * param */
        float m1 = __builtin_fmaf(b1, m[i], c1 * g[i]);                     /* beta1 * m + (1 - beta1) * g */
        float v1 = __builtin_fmaf(b2, v[i], c2 * (g[i] * g[i]));            /* beta2 * v + (1 - beta2) * (g * g) */
        float den = sqrtf(v1) / bc2s + eps;
        wo[i] = canon(p1 - (ss * m1) / den); mo[i] = canon(m1); vo[i] = canon(v1);
    }
}

/* sf (float): 1 - lr*wd, 1-beta1, beta2, 1-beta2, bias_correction2_sqrt, -(lr / bias_correction1), eps */
API void mlr_adamw_foreach(size_t n, const float *w, const float *m, const float *v, const float *g, const float *sf,
                           float *restrict wo, float *restrict mo, float *restrict vo)
{
    const float dec = sf[0], c1 = sf[1], b2 = sf[2], c2 = sf[3], bc2s = sf[4], step = sf[5], eps = sf[6];
    size_t i;
    for (i = 0; i < n; i++) {
        float p1 = w[i] * dec;                                              /* _foreach_mul_(params, 1 - lr * wd) */
        float m1 = __builtin_fmaf(c1, g[i] - m[i], m[i]);                   /* _foreach_lerp_(m, g, 1 - beta1), weight < 0.5 */
        float v1 = __builtin_fmaf(c2, g[i] * g[i], v[i] * b2);              /* mul_(beta2), addcmul_(g, g, 1 - beta2) */
        float den = sqrtf(v1) / bc2s + eps;                                 /* sqrt, div_(bc2_sqrt), add_(eps) */
        wo[i] = canon(__builtin_fmaf(step, m1 / den, p1)); mo[i] = canon(m1); vo[i] = canon(v1); /* addcdiv_(params, m, denom, step_size) */
    }
}

/* CPU AdamW uses lerp, a different product order in addcmul and separate
   rounding for the scaled first moment. Scalar layout as in adamw_foreach.
   This is a prediction only. The encoder compares all output bits. */
API void mlr_adamw_cpu(size_t n, const float *w, const float *m, const float *v, const float *g, const float *sf,
                       float *restrict wo, float *restrict mo, float *restrict vo)
{
    const float decay = sf[0], c1 = sf[1], b2 = sf[2], c2 = sf[3], bc2s = sf[4], step = sf[5], eps = sf[6];
    const int small = c1 < 0.5f;
    const float coef = small ? c1 : c1 - 1.0f;
    for (size_t i = 0; i < n; ++i) {
        float m1 = __builtin_fmaf(coef, g[i] - m[i], small ? m[i] : g[i]);
        float v1 = __builtin_fmaf(c2 * g[i], g[i], v[i] * b2);
        float den = sqrtf(v1) / bc2s + eps;
        wo[i] = canon(w[i] * decay + (step * m1) / den);
        mo[i] = canon(m1);
        vo[i] = canon(v1);
    }
}

/* Avoid a temporary one-byte-per-value comparison mask for large arrays. */
API int mlr_equal_bytes(const void *a, const void *b, size_t bytes)
{
    return memcmp(a, b, bytes) == 0;
}

/* Sparse gradient. Each literal is preceded by the number of +0 words
   skipped (canonical unsigned LEB128). Trailing zeros need no marker.
   Values are raw little-endian words, including -0 and NaN payloads.
   Return bytes used + 1, or zero to fall back to FDL4 on overflow. */
API size_t mlr_pack_sparse(const uint8_t *src, size_t n, size_t width, uint8_t *dst, size_t cap)
{
    if (width != 2 && width != 4) return 0;
    size_t pos = 0, prev = 0;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *item = src + i * width;
        /* Fast-forward zero spans. The adaptive path bounds this stream
           to about 2% literals. memcpy permits unaligned reads. */
        if (n - i >= 16) {
            uint64_t block[4];
            memcpy(block, item, sizeof(block));
            if (!(block[0] | block[1] | block[2] | block[3])) {
                i += width == 4 ? 7 : 15; /* loop increment completes the skip */
                continue;
            }
        }
        uint32_t bits = 0;
        if (width == 2) memcpy(&bits, item, 2);
        else memcpy(&bits, item, 4);
        if (!bits) continue;
        size_t gap = i - prev;
        while (gap >= 128) {
            if (pos == cap) return 0;
            dst[pos++] = (uint8_t)((gap & 127) | 128);
            gap >>= 7;
        }
        if (1 + width > cap - pos) return 0;
        dst[pos++] = (uint8_t)gap;
        if (width == 2) memcpy(dst + pos, item, 2);
        else memcpy(dst + pos, item, 4);
        pos += width;
        prev = i + 1;
    }
    return pos + 1;
}

/* The destination is zero-initialized by the caller. Reject incomplete
   entries, out-of-range positions and explicit +0 literals. */
API int mlr_unpack_sparse(const uint8_t *src, size_t bytes, uint8_t *dst, size_t n, size_t width)
{
    if (width != 2 && width != 4) return 1;
    size_t pos = 0, i = 0;
    while (pos < bytes) {
        unsigned byte, shift = 0;
        do {
            if (pos == bytes || shift >= 8 * sizeof(size_t)) return 1;
            byte = src[pos++];
            if ((byte & 127u) > ((n - i) >> shift)) return 1;
            i += (size_t)(byte & 127u) << shift;
            shift += 7;
        } while (byte & 128u);
        if ((shift > 7 && byte == 0) || i == n || width > bytes - pos) return 1;
        uint32_t word = 0;
        memcpy(&word, src + pos, width);
        if (!word) return 1;
        memcpy(dst + i * width, src + pos, width);
        pos += width;
        i++;
    }
    return 0;
}

/* sc (double): lr, momentum, 1-dampening, weight_decay, nesterov (0/1), first (1: no buffer yet, buffer = gradient).
   b may be NULL when momentum == 0 (then bo is not written). */
API void mlr_sgd_fused(size_t n, const float *w, const float *b, const float *g, const double *sc, float *wo, float *bo)
{
    const double lr = sc[0], mom = sc[1], c = sc[2], wd = sc[3]; const int nest = sc[4] != 0.0, first = sc[5] != 0.0;
    size_t i;
    for (i = 0; i < n; i++) {
        double p = (double)w[i];
        float gw = wd != 0.0 ? (float)__builtin_fma(wd, p, (double)g[i]) : g[i];   /* grad += weight_decay * param */
        float u = gw;
        if (mom != 0.0) {
            float b1 = first ? gw : (float)__builtin_fma(mom, (double)b[i], c * (double)gw);   /* buf = mom * buf + (1 - d) * grad */
            bo[i] = canon(b1); u = nest ? (float)__builtin_fma(mom, (double)b1, (double)gw) : b1;
        }
        wo[i] = canon((float)__builtin_fma(-lr, (double)u, p));                    /* param -= lr * grad */
    }
}

/* sf (float): lr, momentum, 1-dampening, weight_decay, nesterov (0/1), first (1: no buffer yet) */
API void mlr_sgd_foreach(size_t n, const float *w, const float *b, const float *g, const float *sf, float *wo, float *bo)
{
    const float lr = sf[0], mom = sf[1], c = sf[2], wd = sf[3]; const int nest = sf[4] != 0.0f, first = sf[5] != 0.0f;
    size_t i;
    for (i = 0; i < n; i++) {
        float gw = wd != 0.0f ? __builtin_fmaf(wd, w[i], g[i]) : g[i];     /* _foreach_add(grads, params, alpha=wd) */
        float u = gw;
        if (mom != 0.0f) {
            float b1 = first ? gw : __builtin_fmaf(c, gw, b[i] * mom);      /* mul_(momentum), add_(grads, alpha=1-d) */
            bo[i] = canon(b1); u = nest ? __builtin_fmaf(mom, b1, gw) : b1;        /* nesterov: add_(bufs, alpha=momentum) */
        }
        wo[i] = canon(__builtin_fmaf(-lr, u, w[i]));                               /* _foreach_add_(params, grads, alpha=-lr) */
    }
}

API int mlr_version(void) { return 2; }
