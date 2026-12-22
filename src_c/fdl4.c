/*
 * fdl4: lossless tensor coder for machine-learning data (weights, optimizer state, embeddings), library form of fastdelta4.
 * Lab prototype. Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
 *
 * Companion libraries built alongside: `fdli.c` (integer coder, `fdli`), `ggufq.c` (GGUF repo mode), `replay.c`.
 *
 *   size_t fdl4_bound (int W, size_t n);   (working room, not an output bound; `fdl4_trim` releases kept scratch)
 *   size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads);   0 = error
 *   size_t fdl4_encode2(..., int level);   size_t fdl4_encode3(..., int level, double kb);   profiles + `auto` (kb > 0)
 *   int    fdl4_decode(const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads);            0 = ok
 *   int    fdl4_decode2(int W, const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads);
 *   uint64_t fdl4_hash64(const void *, size_t);
 *   int    fdl4_predict(int kind, const void *ref, void *out, size_t n, double c, int steps, int has_floor, float floor);
 *   void   fdl4_trim(void);   int fdl4_cpu_level(void);
 *   (all of these plus fdl4_encode3 / fdl4_encode2 / fdl4_decode2 / fdl4_hash64 are exported).
 * W = 16 or 32 (bits per value, IEEE half / bfloat16 / float32 bit patterns). ref = the same tensor in an earlier version (previous
 * checkpoint, base model) or NULL. n = number of values. No global state: calls may run at the same time from different threads.
 *
 * Independent blocks of 2^20 values; each block picks DELTA (bit length of the ordered-number difference to ref, static rANS table per
 * exponent class of ref, low bits raw) or SINGLE (exponent field rANS-coded, sign + mantissa raw). 32-bit blocks whose values are all
 * 16-bit numbers (bfloat16 in the high half, or exact IEEE halves) are narrowed first. Whole-number arithmetic only: same bytes everywhere.
 *
 * Build: cc -O3 -pthread -shared -fPIC -o libfdl4.so fdl4.c        Windows: zig cc -O3 -shared -o fdl4.dll fdl4.c
 * Self-test program: cc -O3 -pthread -DFDL4_MAIN -o fdl4 fdl4.c     fdl4 <W> <target> <ref|-> [threads] [reps]
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define FDL4_API __declspec(dllexport)
#define FDL4_YIELD() SwitchToThread()
#else
#define _FILE_OFFSET_BITS 64
#include <pthread.h>
#include <sched.h>
#define FDL4_YIELD() sched_yield()
#include <time.h>
#define FDL4_API __attribute__((visibility("default")))
#endif
#include <stdio.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define PL_X86 1             /* AVX2 / BMI2 builds of a few loops, chosen at run time; FDL4_SCALAR=1 in the environment turns them off */
static int pl_cpu_state = -1;
/* AVX2 and BMI2 present, and the operating system saves the wide registers (CPUID directly: no run-time library needed) */
static int pl_detect(void)
{
    unsigned a, b, c, d, lo, hi;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27)) || !(c & (1u << 28))) return 0;      /* OSXSAVE, AVX */
    __asm__ volatile (".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));                      /* xgetbv */
    (void)hi; if ((lo & 6) != 6) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & (1u << 5)) && (b & (1u << 8));                                                      /* AVX2, BMI2 */
}
static int pl_cpu(void)
{
    int v = __atomic_load_n(&pl_cpu_state, __ATOMIC_RELAXED);
    if (v < 0) { v = pl_detect() && !getenv("FDL4_SCALAR"); __atomic_store_n(&pl_cpu_state, v, __ATOMIC_RELAXED); }
    return v;
}
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#define PL_SSE2 1
#elif defined(__aarch64__)
#include <arm_neon.h>
#define PL_NEON 1
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef NL
#define NL 8                 /* interleaved rANS states (must be 4 or 8; NL | NLF << 4 goes into the header) */
#endif
#ifndef MERGED
#define MERGED 1             /* one-load decode table in SINGLE mode */
#endif
#ifndef NLF
#define NLF 8                /* independent bit streams in the fast modes */
#endif
#define HMAXD 8              /* longest prefix code, DELTA (tables of 256 entries per class) */
#define HMAXS 11             /* longest prefix code, SINGLE (one table of 2048 entries) */
#define SCALE 11
#define TOT (1 << SCALE)
#define RL (1u << 15)
#define NS 256
#define NSD 64
#define NC 256
#define MAXOWN 63
#define BLK ((size_t)1 << 20)
#define PROF_T0
#define PROF_ADD(v)

typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
typedef struct { uint32_t fc[NS]; uint8_t slot[TOT]; } Dec;   /* fc = frequency | start << 16 */
typedef struct { uint32_t hx[2][NC][NS], hmx[MAXOWN + 1][NS]; uint32_t hd[4][NC][NSD], hs[4][64][NS], hm[MAXOWN + 1][NSD]; Enc enc[NC][NS]; Dec dec[NC]; uint32_t mt[TOT]; uint64_t t4[1 << HMAXS]; uint16_t hc[MAXOWN + 1][NS], htd[MAXOWN + 1][1 << HMAXD], ht0[1 << HMAXS]; int level; uint8_t *lane[NLF];
                 uint8_t *sym, *cx, *tmp; uint16_t *words; size_t wcap; uint16_t *n16t, *n16r;
                 uint8_t *mixA, *mixB, *bmA, *bmB;                 /* mix*, bm*: values and bitmaps of the zero / mixed-width wrappers */
                 uint8_t *ix, *dmap; uint32_t *dh; } Scratch;      /* ix: dictionary indices; dmap, dh: the encoder's map and histogram of low halves */

static int normalise(const uint32_t *h, int ns, uint16_t *f)
{
    uint64_t tot = 0; int s; long sum = 0;
    for (s = 0; s < ns; s++) tot += h[s];
    if (!tot) return 0;
    for (s = 0; s < ns; s++) { f[s] = 0; if (h[s]) { long v = (long)(((uint64_t)h[s] * TOT + tot / 2) / tot); if (v < 1) v = 1; f[s] = (uint16_t)v; sum += v; } }
    while (sum != TOT) {
        int best = -1;
        for (s = 0; s < ns; s++) if (f[s] > (sum > TOT ? 1 : 0) && (best < 0 || f[s] > f[best])) best = s;
        if (sum > TOT) { long d = sum - TOT; if (d > f[best] - 1) d = f[best] - 1; f[best] -= (uint16_t)d; sum -= d; }
        else { f[best] += (uint16_t)(TOT - sum); sum = TOT; }
    }
    return 1;
}
static void build_enc(Scratch *S, int c, const uint16_t *f, int ns)
{
    int s, cum = 0;
    for (s = 0; s < ns; s++) {
        Enc *e = &S->enc[c][s]; uint32_t fr = f[s];
        if (fr) {
            e->xmax = ((RL >> SCALE) << 16) * fr; e->cmpl = (uint16_t)(TOT - fr);
            if (fr < 2) { e->rcp = ~0u; e->shift = 0; e->bias = (uint32_t)cum + TOT - 1; }
            else { uint32_t sh = 0; while (fr > (1u << sh)) sh++; e->rcp = (uint32_t)(((1ull << (sh + 31)) + fr - 1) / fr); e->shift = (uint16_t)(sh - 1); e->bias = (uint32_t)cum; }
        }
        cum += (int)fr;
    }
}
/* rANS, 31-bit state, 16-bit renormalisation: at most one word per symbol, so no loop and no data-dependent branch */
static inline uint32_t put16(uint32_t v, uint16_t *restrict *p, const Enc *e)
{
    uint32_t m = v >= e->xmax, q;
    (*p)[-1] = (uint16_t)v; *p -= m; v >>= (m << 4);
    q = (uint32_t)(((uint64_t)v * e->rcp) >> 32) >> e->shift;
    return v + e->bias + q * e->cmpl;
}
static inline uint32_t get16(uint32_t v, const uint8_t **p, const Dec *t, uint8_t *sym)
{
    uint32_t m = v & (TOT - 1), s = t->slot[m], fc = t->fc[s], lt; uint16_t w;
    v = (fc & 0xFFFF) * (v >> SCALE) + m - (fc >> 16);
    memcpy(&w, *p, 2); lt = v < RL; v = (v << (lt << 4)) | (w & (0u - lt)); *p += 2 * lt; *sym = (uint8_t)s; return v;
}
/* SINGLE mode, one table: symbol | frequency << 8 | (slot - start) << 20 in one entry */
static inline uint32_t getm(uint32_t v, const uint8_t **p, const uint32_t *mt, uint8_t *sym)
{
    uint32_t e = mt[v & (TOT - 1)], lt; uint16_t w;
    v = ((e >> 8) & 0xFFF) * (v >> SCALE) + (e >> 20);
    memcpy(&w, *p, 2); lt = v < RL; v = (v << (lt << 4)) | (w & (0u - lt)); *p += 2 * lt; *sym = (uint8_t)e; return v;
}
/* log2 in 16.16 fixed point, whole-number arithmetic only, so the mode choice is identical on every machine */
static uint32_t ilog2q(uint32_t v)
{
    int e = 31 - __builtin_clz(v), b; uint64_t x = (uint64_t)v << (31 - e); uint32_t fr = 0;
    for (b = 0; b < 16; b++) { x = (x * x) >> 31; fr <<= 1; if (x >> 32) { fr |= 1; x >>= 1; } }
    return ((uint32_t)e << 16) | fr;
}
static uint64_t cost_row(const uint32_t *h, int ns)
{
    uint64_t t = 0, b = 0; uint32_t lt; int s;
    for (s = 0; s < ns; s++) t += h[s];
    if (!t) return 0;
    lt = ilog2q((uint32_t)t);
    for (s = 0; s < ns; s++) if (h[s]) b += (uint64_t)h[s] * (lt - ilog2q(h[s]));
    return b;
}

/* ---- prefix codes for the fast profile (whole-number arithmetic only) ----
 * lengths: optimal code lengths under the length limit by package-merge (Larmore & Hirschberg); ties broken by symbol
 * order, so every machine gets the same lengths. Returns the coded size in bits. */
typedef struct { uint64_t w; int16_t a, b; } PMItem;       /* b < 0: leaf with symbol a; otherwise a package of items a and b of the level below */
static void pm_count(PMItem lv[][2 * NS], int level, int idx, uint8_t *len)
{
    const PMItem *it = &lv[level][idx];
    if (it->b < 0) len[it->a]++; else { pm_count(lv, level - 1, it->a, len); pm_count(lv, level - 1, it->b, len); }
}
/* optimal code lengths under a length limit (package-merge, Larmore & Hirschberg). Whole numbers only; ties are broken by symbol
   order, so every machine gets the same lengths. Returns the coded size in bits. */
static uint64_t huff_lengths(const uint32_t *h, int ns, int maxlen, uint8_t *len)
{
    PMItem lv[HMAXS][2 * NS]; int cnt[HMAXS], leaf[NS], n = 0, s, i, j, L; uint64_t bits = 0;
    for (s = 0; s < ns; s++) { len[s] = 0; if (h[s]) leaf[n++] = s; }
    if (!n) return 0;
    if (n == 1) { len[leaf[0]] = 1; return h[leaf[0]]; }
    for (i = 1; i < n; i++) { int v = leaf[i]; for (j = i; j > 0 && h[leaf[j - 1]] > h[v]; j--) leaf[j] = leaf[j - 1]; leaf[j] = v; }      /* stable sort by count */
    for (L = 0; L < maxlen; L++) {
        int np = L ? cnt[L - 1] / 2 : 0, il = 0, ip = 0, k = 0;
        while (il < n || ip < np) {
            uint64_t wp = ip < np ? lv[L - 1][2 * ip].w + lv[L - 1][2 * ip + 1].w : 0;
            if (il < n && (ip >= np || h[leaf[il]] <= wp)) { lv[L][k].w = h[leaf[il]]; lv[L][k].a = (int16_t)leaf[il]; lv[L][k].b = -1; il++; }
            else { lv[L][k].w = wp; lv[L][k].a = (int16_t)(2 * ip); lv[L][k].b = (int16_t)(2 * ip + 1); ip++; }
            k++;
        }
        cnt[L] = k;
    }
    for (i = 0; i < 2 * n - 2; i++) pm_count(lv, maxlen - 1, i, len);
    for (s = 0; s < ns; s++) bits += (uint64_t)h[s] * len[s];
    return bits;
}
static inline uint32_t bitrev(uint32_t v, int n) { uint32_t r = 0; int i; for (i = 0; i < n; i++) { r = (r << 1) | (v & 1); v >>= 1; } return r; }
/* canonical codes in (length, symbol) order; stored bit-reversed (streams are read from the low bit) as code | length << 12 */
static void huff_codes(const uint8_t *len, int ns, uint16_t *hc)
{
    uint32_t code = 0; int l, s;
    for (s = 0; s < ns; s++) hc[s] = 0;
    for (l = 1; l <= 11; l++) { for (s = 0; s < ns; s++) if (len[s] == l) { hc[s] = (uint16_t)(bitrev(code, l) | (uint32_t)l << 12); code++; } code <<= 1; }
}
/* decode table with 2^maxlen entries: symbol | length << 8 */
static void huff_table(const uint8_t *len, int ns, int maxlen, uint16_t *ht)
{
    uint32_t code = 0, k; int l, s;
    memset(ht, 0, sizeof(uint16_t) << maxlen);
    for (l = 1; l <= maxlen; l++) { for (s = 0; s < ns; s++) if (len[s] == l) { uint32_t r = bitrev(code, l); for (k = r; k < (1u << maxlen); k += 1u << l) ht[k] = (uint16_t)(s | l << 8); code++; } code <<= 1; }
}
#define FD_W 16
#define NSDW 18
#include "fdl4_tpl.h"
#undef NSDW
#define NSDW 34
#define FD_W 32
#include "fdl4_tpl.h"

/* 32-bit values that are really 16-bit: bfloat16 in the high half (kind 1) or exact IEEE half floats (kind 2) */
static inline int f32_to_f16(uint32_t u, uint16_t *h)
{
    uint32_t s = u >> 31, e = (u >> 23) & 0xFF, m = u & 0x7FFFFF;
    if (e == 0) { if (m) return 0; *h = (uint16_t)(s << 15); return 1; }
    if (e == 255) { if (m & 0x1FFF) return 0; *h = (uint16_t)((s << 15) | 0x7C00 | (m >> 13)); return 1; }
    if (e >= 113 && e <= 142) { if (m & 0x1FFF) return 0; *h = (uint16_t)((s << 15) | ((e - 112) << 10) | (m >> 13)); return 1; }
    if (e >= 103 && e <= 112) { uint32_t sh = 126 - e, v = 0x800000u | m; if (v & ((1u << sh) - 1)) return 0; *h = (uint16_t)((s << 15) | (v >> sh)); return 1; }
    return 0;
}
static inline uint32_t f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15), e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) { int k = 0; if (!m) return s << 31; while (!(m & 0x400)) { m <<= 1; k++; } return (s << 31) | ((uint32_t)(113 - k) << 23) | ((m & 0x3FF) << 13); }
    if (e == 31) return (s << 31) | (0xFFu << 23) | (m << 13);
    return (s << 31) | ((e + 112) << 23) | (m << 13);
}

/* the first error wins; err is read and written by several threads, so only through these two */
#define ERR_GET(C) __atomic_load_n(&(C)->err, __ATOMIC_RELAXED)
#define ERR_SET(C, v) do { int z_ = 0; __atomic_compare_exchange_n(&(C)->err, &z_, (v), 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED); } while (0)
typedef struct {
    int W, decoding, level; int err; size_t N, B, nblocks; const uint8_t *tg, *rf; uint8_t *back;       /* back: decode output */
    uint8_t *out; size_t cap; volatile long long pos; uint8_t *index;                        /* encode: append area and block index */
    const uint8_t *in; size_t inlen; volatile long next; long commit; int idx, solo;                /* solo: one thread codes this tensor */
    double kb;                                                                                      /* profile 'auto': decode-thread nanoseconds that cost as much as storing one byte; 0 = off */                             /* idx: bytes per index entry */
} Ctx;
#define HDR 24
#define IDX0 12              /* index entry, format version 0: offset u64, length u32 */
#define IDX1 20              /* format version 1: + 64-bit checksum of the block's decoded values */
#define PADB 64              /* block decoders may look this many bytes past a block; work() makes sure they are readable */

/* 64-bit checksum of a block's values. Eight lanes; each step folds 16 input bytes into a lane with one 64x64->128-bit
   multiplication (high half xor low half), and the lane's previous state is part of the product, so the order of the data matters.
   Whole numbers only, little-endian reads: the same value on every machine. It detects damage; it is not cryptographic. */
static const uint64_t HXK[8] = { 0x9E3779B185EBCA87ULL, 0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL, 0x85EBCA77C2B2AE63ULL,
                                 0x27D4EB2F165667C5ULL, 0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL, 0x8EBC6AF09C88C6E3ULL };
static inline uint64_t hx_rd(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint64_t hx_fold(uint64_t a, uint64_t b) { __uint128_t x = (__uint128_t)a * b; return (uint64_t)x ^ (uint64_t)(x >> 64); }
static uint64_t hash64(const uint8_t *p, size_t len)
{
    uint64_t s[8], h; size_t left = len; int k;
    for (k = 0; k < 8; k++) s[k] = HXK[k] + (uint64_t)len * HXK[(k + 3) & 7];
    for (; left >= 128; p += 128, left -= 128)
        for (k = 0; k < 8; k++) s[k] = hx_fold(hx_rd(p + 16 * k) ^ HXK[k], hx_rd(p + 16 * k + 8) ^ s[k]);
    for (k = 0; left >= 16; p += 16, left -= 16, k = (k + 1) & 7) s[k] = hx_fold(hx_rd(p) ^ HXK[(k + 5) & 7], hx_rd(p + 8) ^ s[k]);
    if (left) { uint8_t t[16]; memset(t, 0, 16); memcpy(t, p, left); s[7] = hx_fold(hx_rd(t) ^ HXK[2] ^ (uint64_t)left, hx_rd(t + 8) ^ s[7]); }
    h = (uint64_t)len ^ HXK[6];
    for (k = 0; k < 8; k++) h = hx_fold(h ^ HXK[k], s[k] ^ HXK[(k + 1) & 7]) + s[k];
    h ^= h >> 32; h *= HXK[1]; h ^= h >> 29;
    return h;
}
/* room one block may need while it is being written: the coded values, the tables of up to three nested parts, two bitmaps */
static size_t blk_bound(int W, size_t n) { return (W == 32 ? n * 6 : n * 4) + n / 4 + 4 * 70064; }

/* 16-bit values stored as float32. kind 1: bfloat16 in the high half. kind 3: IEEE halves, normal numbers and zeros only
   (kind 2, with subnormals / infinities, uses the slow per-value functions above). Simple loops on restrict pointers: they vectorise. */
static uint32_t cv_lowor(const uint8_t *restrict s, size_t n) { uint32_t v = 0, u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); v |= u; } return v & 0xFFFFu; }
static uint32_t cv_bad(const uint8_t *restrict s, size_t n)
{
    uint32_t bad = 0, u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; bad |= (uint32_t)(a != 0) & ((uint32_t)(((a >> 23) - 113u) > 29u) | (uint32_t)((u & 0x1FFFu) != 0)); }
    return bad;
}
static void cv_hi(const uint8_t *restrict s, uint16_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { memcpy(&u, s + 4 * i, 4); d[i] = (uint16_t)(u >> 16); } }
static void cv_hcv(const uint8_t *restrict s, uint16_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t a, k; memcpy(&u, s + 4 * i, 4); a = u & 0x7FFFFFFFu; k = 0u - (uint32_t)(a != 0); d[i] = (uint16_t)(((u >> 16) & 0x8000u) | (((a >> 13) - 0x1C000u) & k)); }
}
static void cv_unhi(const uint16_t *restrict s, uint8_t *restrict d, size_t n) { uint32_t u; size_t i; for (i = 0; i < n; i++) { u = (uint32_t)s[i] << 16; memcpy(d + 4 * i, &u, 4); } }
static void cv_fcv(const uint16_t *restrict s, uint8_t *restrict d, size_t n)
{
    uint32_t u; size_t i;
    for (i = 0; i < n; i++) { uint32_t h = s[i], a = h & 0x7FFFu, k = 0u - (uint32_t)(a != 0); u = ((h & 0x8000u) << 16) | (((a + 0x1C000u) << 13) & k); memcpy(d + 4 * i, &u, 4); }
}
/* ---- blocks coded without a reference: zeros and mixed widths ----
   first byte 9:  zero wrapper. u32 count of non-zero values, a bitmap (1 = non-zero) as a codes section, then the non-zero
                  values as a block of their own.
   first byte 10: 32-bit block with two kinds of values. kind (1 = low 16 bits zero, 3 = exact IEEE half), u32 count of 16-bit
                  values, a bitmap (1 = 16-bit) as a codes section, u32 size of the 16-bit part, the 16-bit part, the 32-bit part.
   Each wrapper is used at most once on the way down, and only when it saves about 1.5% of the block or more. */
#define MIX_MIN 256
static inline uint32_t hok1(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu; return (uint32_t)(a == 0) | ((uint32_t)(((a >> 23) - 113u) <= 29u) & (uint32_t)((u & 0x1FFFu) == 0)); }
static inline uint16_t hcv1(uint32_t u) { uint32_t a = u & 0x7FFFFFFFu, k = 0u - (uint32_t)(a != 0); return (uint16_t)(((u >> 16) & 0x8000u) | (((a >> 13) - 0x1C000u) & k)); }
static inline uint32_t fcv1(uint32_t h) { uint32_t a = h & 0x7FFFu, k = 0u - (uint32_t)(a != 0); return ((h & 0x8000u) << 16) | (((a + 0x1C000u) << 13) & k); }
/* a byte array as a codes section: prefix codes over the bytes, or 'every byte is this one' */
static size_t put_bytes(Scratch *S, const uint8_t *restrict b, size_t n, uint8_t *restrict out)
{
    uint32_t h[NS]; uint8_t lens[NS]; size_t i, o = 0; int c, used = 0, na = 1;
    memset(h, 0, sizeof(h));
    for (i = 0; i < n; i++) h[b[i]]++;
    for (c = 0; c < NS; c++) if (h[c]) { used++; na = c + 1; }
    if (used > 1) { huff_lengths(h, NS, HMAXS, lens); huff_codes(lens, NS, S->hc[0]); out[o++] = 0; out[o++] = (uint8_t)(na - 1); memcpy(out + o, lens, (size_t)na); o += (size_t)na; o += pl_put_codes(b, n, S->hc[0], out + o); }
    else { out[o++] = 1; out[o++] = n ? b[0] : 0; }
    return o;
}
/* reads a bitmap of n bits and checks that exactly `ones` of them are set */
static int get_bitmap(Scratch *S, const uint8_t *in, size_t blen, size_t *used, uint8_t *restrict bm, size_t n, size_t ones)
{
    size_t nb = (n + 7) / 8, i, cnt = 0;
    if (pl_get_codes(S, in, blen, used, bm, nb)) return 1;
    if (n & 7) bm[nb - 1] &= (uint8_t)((1u << (n & 7)) - 1);
    for (i = 0; i < nb; i++) cnt += (size_t)__builtin_popcount(bm[i]);
    return cnt != ones;
}
/* non-zero values of s copied to d in order, bitmap filled; returns their count. d needs room for n values.
   Eight values at a time: a group that is all zero or all non-zero (whole rows usually are) costs one test. */
static size_t take_nz16(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint16_t v[8], w;
    for (g = 0; g < ng; g++, i += 8) {
        memcpy(v, s + 2 * i, 16); m = 0;
        for (j = 0; j < 8; j++) m |= (unsigned)(v[j] != 0) << j;
        bm[g] = (uint8_t)m;
        if (m == 0xFF) { memcpy(d + 2 * k, v, 16); k += 8; }
        else if (m) for (j = 0; j < 8; j++) { memcpy(d + 2 * k, &v[j], 2); k += (m >> j) & 1u; }
    }
    if (n & 7) { m = 0; for (j = 0; i < n; i++, j++) { memcpy(&w, s + 2 * i, 2); memcpy(d + 2 * k, &w, 2); m |= (unsigned)(w != 0) << j; k += (w != 0); } bm[ng] = (uint8_t)m; }
    return k;
}
static size_t take_nz32(const uint8_t *restrict s, size_t n, uint8_t *restrict bm, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint32_t v[8], w;
    for (g = 0; g < ng; g++, i += 8) {
        memcpy(v, s + 4 * i, 32); m = 0;
        for (j = 0; j < 8; j++) m |= (unsigned)(v[j] != 0) << j;
        bm[g] = (uint8_t)m;
        if (m == 0xFF) { memcpy(d + 4 * k, v, 32); k += 8; }
        else if (m) for (j = 0; j < 8; j++) { memcpy(d + 4 * k, &v[j], 4); k += (m >> j) & 1u; }
    }
    if (n & 7) { m = 0; for (j = 0; i < n; i++, j++) { memcpy(&w, s + 4 * i, 4); memcpy(d + 4 * k, &w, 4); m |= (unsigned)(w != 0) << j; k += (w != 0); } bm[ng] = (uint8_t)m; }
    return k;
}
/* the inverse: s holds the non-zero values (and one readable value after them) */
static void put_nz16(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint16_t v;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (m == 0xFF) { memcpy(d + 2 * i, s + 2 * k, 16); k += 8; }
        else if (!m) memset(d + 2 * i, 0, 16);
        else for (j = 0; j < 8; j++) { unsigned bit = (m >> j) & 1u; memcpy(&v, s + 2 * k, 2); v = (uint16_t)(v & (0u - bit)); memcpy(d + 2 * (i + j), &v, 2); k += bit; }
    }
    for (; i < n; i++) { unsigned bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 2 * k, 2); v = (uint16_t)(v & (0u - bit)); memcpy(d + 2 * i, &v, 2); k += bit; }
}
static void put_nz32(const uint8_t *restrict s, const uint8_t *restrict bm, size_t n, uint8_t *restrict d)
{
    size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; uint32_t v;
    for (g = 0; g < ng; g++, i += 8) {
        m = bm[g];
        if (m == 0xFF) { memcpy(d + 4 * i, s + 4 * k, 32); k += 8; }
        else if (!m) memset(d + 4 * i, 0, 32);
        else for (j = 0; j < 8; j++) { uint32_t bit = (m >> j) & 1u; memcpy(&v, s + 4 * k, 4); v &= 0u - bit; memcpy(d + 4 * (i + j), &v, 4); k += bit; }
    }
    for (; i < n; i++) { uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u; memcpy(&v, s + 4 * k, 4); v &= 0u - bit; memcpy(d + 4 * i, &v, 4); k += bit; }
}
/* A look at 64 values out of every 1024: is a count over the whole block worth its pass? The thresholds are half of
   those the count itself uses, so a block that would get a wrapper is practically never passed over; a block of fewer
   than SCAN_MIN values is always counted. */
#define SCAN_MIN 16384
static int scan16(const uint8_t *restrict V, size_t n)
{
    size_t z = 0, c = 0, b, i; uint16_t v;
    if (n < SCAN_MIN) return 1;
    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); } c += 64; }
    return z * 64 >= c;
}
static int scan32(const uint8_t *restrict V, size_t n)
{
    size_t z = 0, l = 0, h = 0, f = 0, c = 0, b, i; uint32_t u; uint16_t t;
    if (n < SCAN_MIN) return 1;
    for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); } c += 64; }
    if (l == c) return 2;                                                   /* every sampled value has a zero low half */
    if (h == c) return 3;                                                   /* every sampled value is an exact IEEE half */
    if (h * 8 >= c * 7) {                                                   /* nearly all are: are the rest 16-bit floats of the other kinds (subnormals)? */
        for (b = 0; b + 64 <= n; b += 1024) for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); f += (size_t)(f32_to_f16(u, &t) != 0); }
        if (f == c) return 4;                                               /* every sampled value is some 16-bit float */
    }
    return z * 96 >= c || (l >= h ? l : h) * 52 >= c;
}
/* ---- low halves from a dictionary (mixed-width wrapper, kind 4) ----
   Which low halves are common in this block? First a look at about 4096 values: do low halves repeat far more often
   than chance allows? Only then a histogram over the 64-of-1024 sample (every value of a small block). A low half
   enters the dictionary when it holds at least 1/2048 of the sample and six hits; the 255 most frequent are kept.
   Returns the number of entries (0: not worth it), D sorted ascending, S->dmap[low half] = index + 1 or 0, and the
   sample's size and the part of it the dictionary covers. */
#define DICT_MAX 255
#define DICT_CAND 4096
typedef struct { uint32_t cnt; uint16_t val; } DictCand;
static int dict_by_count(const void *a, const void *b)
{
    const DictCand *x = (const DictCand *)a, *y = (const DictCand *)b;
    if (x->cnt != y->cnt) return x->cnt < y->cnt ? 1 : -1;
    return x->val < y->val ? -1 : x->val > y->val;
}
static int dict_by_value(const void *a, const void *b) { const DictCand *x = (const DictCand *)a, *y = (const DictCand *)b; return x->val < y->val ? -1 : x->val > y->val; }
static int dict_build(Scratch *S, const uint8_t *restrict V, size_t n, uint16_t *D, size_t *cov, size_t *ns)
{
    uint32_t *restrict hg = S->dh, u, thr; uint8_t *restrict map = S->dmap; DictCand cand[DICT_CAND];
    size_t st = n / 4096 ? n / 4096 : 1, c = 0, dup = 0, tot = 0, sum = 0, b, i, lim; int nc = 0, nd, k;
    memset(map, 0, 65536);
    for (i = 0; i < n && c < 4096; i += st, c++) { memcpy(&u, V + 4 * i, 4); dup += map[u & 0xFFFFu]; map[u & 0xFFFFu] = 1; }
    if (dup < c / 32 + ((c * c) >> 16) + 4) return 0;                       /* chance alone gives about c*c/131072 repeats */
    memset(hg, 0, 65536 * sizeof(uint32_t));
    if (n < SCAN_MIN) { for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); hg[u & 0xFFFFu]++; } tot = n; }
    else for (b = 0; b + 64 <= n; b += 1024) { for (i = b; i < b + 64; i++) { memcpy(&u, V + 4 * i, 4); hg[u & 0xFFFFu]++; } tot += 64; }
    thr = (uint32_t)(tot >> 11); if (thr < 6) thr = 6;
    for (i = 0; i < 65536; i++) if (hg[i] >= thr && nc < DICT_CAND) { cand[nc].cnt = hg[i]; cand[nc].val = (uint16_t)i; nc++; }
    if (!nc) return 0;
    if (nc > DICT_MAX) qsort(cand, (size_t)nc, sizeof(DictCand), dict_by_count);
    nd = nc > DICT_MAX ? DICT_MAX : nc;
    qsort(cand, (size_t)nd, sizeof(DictCand), dict_by_value);
    memset(map, 0, 65536); lim = (size_t)nd;
    for (k = 0; (size_t)k < lim; k++) { D[k] = cand[k].val; map[cand[k].val] = (uint8_t)(k + 1); sum += cand[k].cnt; }
    *cov = sum; *ns = tot; return nd;
}
/* ---- 16-bit values whose low bits are not random (block form 14) ----
   The plain coder keeps the low plane (seven mantissa bits and the sign) as one raw byte a value. That is right for trained
   weights, whose low bits are noise, and wrong for values that were rounded to fewer bits before they were stored: an IEEE
   half that holds a bfloat16 number has three zero bits there, and so has every half-precision file converted from
   bfloat16 weights (the float file of most GGUF repositories). Form 14, kind 0, writes BOTH planes as byte sections with
   prefix codes: [14][0][low plane][high plane], the planes being those of pl_split16. It is taken when a sample says the low plane
   costs at most seven bits a value. */
static int skew16(Scratch *S, const uint8_t *restrict V, size_t n)
{
    uint32_t h[NS]; uint8_t lens[NS]; size_t b, i, c = 0, st; uint64_t bits; int used = 0, k;
    /* about 4096 values of a large block: enough to tell a five-bit plane from an eight-bit one, and under 1 % of the block's coding time
       (64 of every 1024, as the other scans take, cost the fast profile 12-14 % of its encode speed on ordinary weights) */
#if defined(FDL4_SKEW_DENSE)                                               /* measurement builds only */
    st = n < SCAN_MIN ? 64 : 1024;
#else
    st = n < SCAN_MIN ? 64 : (n / 64 > 1024 ? (n / 64) & ~(size_t)63 : 1024);
#endif
    memset(h, 0, sizeof(h));
    for (b = 0; b + 64 <= n; b += st) { for (i = b; i < b + 64; i++) { uint16_t t; memcpy(&t, V + 2 * i, 2); h[(uint8_t)((uint32_t)(t << 1) | (t >> 15))]++; } c += 64; }
    if (!c) return 0;
    for (k = 0; k < NS; k++) used += h[k] != 0;
    if (used < 2) return 1;
    bits = huff_lengths(h, NS, HMAXS, lens);
    (void)S;
    return bits <= 7 * (uint64_t)c;
}
static size_t enc_skew16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out)
{
    size_t o = 2;
    pl_split16(V, n, S->sym, S->tmp);                                     /* not S->ix: the dictionary wrapper keeps its indices there around this call */
    out[0] = 14; out[1] = 0; o += put_bytes(S, S->tmp, n, out + o); o += put_bytes(S, S->sym, n, out + o);
    memset(out + o, 0, 8); return o;
}
/* ---- form 14, kind 1: the top three mantissa bits coded together with the exponent (compact profile) ----
   In trained weights the mantissa is not uniform inside an exponent bin: the density of the values falls across the bin,
   more steeply for the large exponents. The plain coder codes the exponent byte and keeps seven mantissa bits and the
   sign raw. Here the symbol is (exponent, top three mantissa bits) for the frequent exponents and the exponent alone for
   the rare ones (splitting a rare exponent eight ways would waste table precision); four mantissa bits and the sign
   stay raw, five bits a value. Measured on a real bfloat16 model before it was built: 0.065-0.078 bit a value
   (research/codec_free/wctx_result.txt).
   Layout: [14][1][J][P][J + P exponent bytes][u32 count of values with a rare exponent][rANS section of the symbols]
           [three bits for each rare-exponent value, in order][five bits for every value]
   symbol s < 8J: exponent slot s >> 3, top bits s & 7;  8J <= s < 8J + P: rare exponent s - 8J, its top bits in the side stream. */
#define JMAXJ 24
/* one byte plane, one static rANS table: [k u16][k x (symbol, frequency u16)][NL states][length u32][16-bit words] */
static size_t rans_put(Scratch *S, const uint8_t *restrict sym, size_t n, const uint32_t *h, uint8_t *restrict out)
{
    uint16_t f[NS], k = 0; size_t o = 2, i; int s, q; uint16_t *restrict p = S->words + S->wcap; uint32_t len, x[NL]; const Enc *restrict en = S->enc[0];
    if (!normalise(h, NS, f)) return 0;
    build_enc(S, 0, f, NS);
    for (s = 0; s < NS; s++) if (f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &f[s], 2); o += 2; k++; }
    memcpy(out, &k, 2);
    for (q = 0; q < NL; q++) x[q] = RL;
    i = n;
    while (i & (NL - 1)) { i--; x[i & (NL - 1)] = put16(x[i & (NL - 1)], &p, &en[sym[i]]); }
    while (i) { i -= NL; for (q = NL; q-- > 0;) x[q] = put16(x[q], &p, &en[sym[i + q]]); }
    memcpy(out + o, x, 4 * NL); o += 4 * NL;
    len = (uint32_t)((S->words + S->wcap - p) * 2); memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    return o;
}
static int rans_get(Scratch *S, const uint8_t *in, size_t blen, size_t *used_out, uint8_t *restrict sym, size_t n)
{
    uint16_t k, fq[NS]; uint32_t cum = 0, tot = 0, len, x[NL], q; size_t o = 2, i; int s, j; const uint8_t *p, *pend; uint32_t *restrict mt = S->mt;
    if (blen < 2) return 1;
    memcpy(&k, in, 2);
    if (k < 1 || k > NS || blen < o + (size_t)k * 3 + 4 * NL + 4) return 1;
    memset(fq, 0, sizeof(fq));
    for (j = 0; j < k; j++) { s = in[o++]; memcpy(&fq[s], in + o, 2); o += 2; }
    for (s = 0; s < NS; s++) { if (fq[s] > TOT) return 1; tot += fq[s]; }
    if (tot != TOT) return 1;                                               /* the table must cover the whole range */
    for (s = 0; s < NS; s++) { for (q = 0; q < fq[s]; q++) mt[cum + q] = (uint32_t)s | ((uint32_t)fq[s] << 8) | (q << 20); cum += fq[s]; }
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4;
    if (len > blen - o) return 1;
    p = in + o; pend = p + len; i = 0;
    for (;;) { size_t g = (n - i) / NL, r2 = (size_t)(pend - p) / (2 * NL), kk; if (r2 < g) g = r2; if (g < 8) break; for (kk = 0; kk < g; kk++, i += NL) for (j = 0; j < NL; j++) x[j] = getm(x[j], &p, mt, &sym[i + j]); }
    for (; i + NL <= n; i += NL) { for (j = 0; j < NL; j++) x[j] = getm(x[j], &p, mt, &sym[i + j]); if (p > pend) return 1; }
    for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = getm(x[i & (NL - 1)], &p, mt, &sym[i]); }
    if (p > pend) return 1;
    *used_out = o + len; return 0;
}
static size_t enc_joint16(Scratch *S, const uint8_t *restrict V, size_t n, uint8_t *restrict out)
{
    uint32_t he[256], hj[2048], hx[NS], n32; uint8_t slot[256], ex[256]; int J = 0, P = 0, e, k, used = 0;
    size_t i, o = 0, np = 0, rl, sl; uint64_t old, neu, acc = 0, sacc = 0; unsigned nb = 0, snb = 0; size_t rp = 0, sp = 0;
    uint8_t *restrict sym = S->sym, *restrict r5 = S->tmp, *restrict side = S->tmp + (n * 5) / 8 + 16;
    memset(he, 0, sizeof(he)); memset(hj, 0, sizeof(hj));
    for (i = 0; i < n; i++) { uint16_t t; memcpy(&t, V + 2 * i, 2); hj[(t >> 4) & 2047u]++; }
    for (e = 0; e < 256; e++) for (k = 0; k < 8; k++) he[e] += hj[8 * e + k];
    memset(slot, 255, 256);
    for (;;) {                                                              /* the frequent exponents, most frequent first: a slot of eight symbols each */
        int best = -1;
        for (e = 0; e < 256; e++) if (slot[e] == 255 && (uint64_t)he[e] * 256 >= n && (best < 0 || he[e] > he[best])) best = e;
        if (best < 0 || J == JMAXJ) break;
        slot[best] = (uint8_t)J; ex[J++] = (uint8_t)best;
    }
    for (e = 0; e < 256; e++) if (he[e] && slot[e] == 255) { if (8 * J + P == 256) return 0; slot[e] = (uint8_t)(JMAXJ + 1); ex[J + P] = (uint8_t)e; P++; np += he[e]; }
    if (!J) return 0;
    memset(hx, 0, sizeof(hx));
    for (k = 0; k < J; k++) for (e = 0; e < 8; e++) hx[8 * k + e] = hj[8 * ex[k] + e];
    for (k = 0; k < P; k++) hx[8 * J + k] = he[ex[J + k]];
    for (k = 0; k < NS; k++) used += hx[k] != 0;
    if (used < 2) return 0;
    old = (cost_row(he, 256) >> 16) + 8 * (uint64_t)n; neu = (cost_row(hx, NS) >> 16) + 5 * (uint64_t)n + 3 * (uint64_t)np + 8 * (uint64_t)(3 * used + J + P + 64);
    if (neu + n / 50 >= old) return 0;                                      /* less than a fiftieth of a bit a value: not worth the slower decode */
    {   /* the rare exponents' symbol numbers: 8J + their place in the list */
        uint8_t pidx[256]; memset(pidx, 0, 256);
        for (k = 0; k < P; k++) pidx[ex[J + k]] = (uint8_t)(8 * J + k);
        for (i = 0; i < n; i++) {
            uint16_t t; unsigned m3, r; memcpy(&t, V + 2 * i, 2);
            e = (t >> 7) & 255; m3 = (t >> 4) & 7u; r = ((t & 15u) << 1) | (t >> 15);
            acc |= (uint64_t)r << nb; nb += 5; if (nb >= 32) { uint32_t w = (uint32_t)acc; memcpy(r5 + rp, &w, 4); rp += 4; acc >>= 32; nb -= 32; }
            if (slot[e] <= JMAXJ - 1) sym[i] = (uint8_t)(8 * slot[e] + m3);
            else { sym[i] = pidx[e]; sacc |= (uint64_t)m3 << snb; snb += 3; if (snb >= 32) { uint32_t w = (uint32_t)sacc; memcpy(side + sp, &w, 4); sp += 4; sacc >>= 32; snb -= 32; } }
        }
        memcpy(r5 + rp, &acc, 8); memcpy(side + sp, &sacc, 8);
    }
    rl = (n * 5 + 7) / 8; sl = (np * 3 + 7) / 8;
    out[o++] = 14; out[o++] = 1; out[o++] = (uint8_t)J; out[o++] = (uint8_t)P; memcpy(out + o, ex, (size_t)(J + P)); o += (size_t)(J + P);
    n32 = (uint32_t)np; memcpy(out + o, &n32, 4); o += 4;
    { size_t a = rans_put(S, sym, n, hx, out + o); if (!a) return 0; o += a; }
    memcpy(out + o, side, sl); o += sl; memcpy(out + o, r5, rl); o += rl;
    memset(out + o, 0, 8); return o;
}
static int dec_joint16(Scratch *S, const uint8_t *in, size_t blen, uint8_t *restrict T, size_t n)
{
    unsigned J, P, lim; uint32_t np; size_t o = 2, used, i, sbp = 0, rl, sl, left; const uint8_t *ex, *side, *r5; uint8_t *restrict sym = S->sym; uint16_t base[256];
    if (blen < 4) return 1;
    J = in[o++]; P = in[o++]; lim = 8 * J + P;
    if (!J || J > JMAXJ || lim > 256 || blen < o + J + P + 4) return 1;
    ex = in + o; o += J + P; memcpy(&np, in + o, 4); o += 4;
    if (np > n) return 1;
    if (rans_get(S, in + o, blen - o, &used, sym, n)) return 1;
    o += used; rl = (n * 5 + 7) / 8; sl = ((size_t)np * 3 + 7) / 8;
    if (blen - o < sl || blen - o - sl < rl) return 1;
    side = in + o; r5 = side + sl; left = np;
    for (i = 0; i < 8 * J; i++) base[i] = (uint16_t)(((unsigned)ex[i >> 3] << 7) | ((i & 7u) << 4));
    for (i = 8 * J; i < 256; i++) base[i] = (uint16_t)(i < lim ? (unsigned)ex[J + i - 8 * J] << 7 : 0);
    {   /* eight values a round: their forty raw bits are one load; a round with a rare exponent in it takes the slow path below */
        size_t g, ng = n / 8; unsigned j8 = 8 * J;
        for (g = 0; g < ng; g++) {
            uint64_t w; uint16_t t8[8]; const uint8_t *restrict sy = sym + 8 * g; unsigned k, any = 0;
            memcpy(&w, r5 + 5 * g, 8);
            for (k = 0; k < 8; k++) { unsigned sv = sy[k], r = (unsigned)(w >> (5 * k)) & 31u; any |= sv >= j8; t8[k] = (uint16_t)(base[sv] | ((r & 1u) << 15) | (r >> 1)); }
            if (any) for (k = 0; k < 8; k++) if (sy[k] >= j8) {              /* a rare exponent: its three bits come from the side stream */
                uint32_t v;
                if (sy[k] >= lim || !left) return 1;
                memcpy(&v, side + (sbp >> 3), 4); t8[k] |= (uint16_t)(((v >> (sbp & 7)) & 7u) << 4); sbp += 3; left--;
            }
            memcpy(T + 16 * g, t8, 16);
        }
        for (i = 8 * ng; i < n; i++) {
            unsigned sv = sym[i], r; uint64_t w; uint16_t t; size_t bp = i * 5;
            memcpy(&w, r5 + (bp >> 3), 8); r = (unsigned)(w >> (bp & 7)) & 31u;
            t = base[sv];
            if (sv >= j8) {
                uint32_t v;
                if (sv >= lim || !left) return 1;
                memcpy(&v, side + (sbp >> 3), 4); t |= (uint16_t)(((v >> (sbp & 7)) & 7u) << 4); sbp += 3; left--;
            }
            t |= (uint16_t)(((r & 1u) << 15) | (r >> 1)); memcpy(T + 2 * i, &t, 2);
        }
    }
    return left != 0;
}
static size_t enc_vals16(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)
{
    if (!zdone && n >= MIX_MIN && scan16(V, n)) {
        size_t z = 0, i; uint16_t v;
        for (i = 0; i < n; i++) { memcpy(&v, V + 2 * i, 2); z += (v == 0); }
        if (z * 32 >= n) {                                                  /* a zero costs about nine bits in the plain coder */
            size_t n1 = take_nz16(V, n, S->bmA, S->mixA), o = 0; uint32_t n32 = (uint32_t)n1;
            out[o++] = 9; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            if (n1) o += enc_vals16(S, S->mixA, n1, out + o, 1);
            memset(out + o, 0, 8); return o;
        }
    }
#if !defined(FDL4_NO_FORM14)                                               /* the switches are for measurement builds only */
    if (n >= MIX_MIN && skew16(S, V, n)) return enc_skew16(S, V, n, out);
#if !defined(FDL4_NO_JOINT)
    if (S->level == 1 && n >= 4096) { size_t j = enc_joint16(S, V, n, out); if (j) return j; }
#endif
#endif
    return enc_block16(S, V, NULL, n, out);
}
static size_t enc_vals32(Scratch *S, const uint8_t *V, size_t n, uint8_t *out, int zdone)
{
    size_t z = 0, l = 0, h = 0, i; uint32_t u; int kind = 0;
    int sc;
    if (n >= 64) {                                                          /* zero low halves at the start: most likely the whole block is of that kind */
        uint32_t lo = 0; for (i = 0; i < 64; i++) { memcpy(&u, V + 4 * i, 4); lo |= u; }
        if (!(lo & 0xFFFFu) && !cv_lowor(V, n)) { cv_hi(V, S->n16t, n); out[0] = 0x81; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    }
    sc = scan32(V, n);
    if (sc == 2 && !cv_lowor(V, n)) { cv_hi(V, S->n16t, n); out[0] = 0x81; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    if (sc == 3 && !cv_bad(V, n)) { cv_hcv(V, S->n16t, n); out[0] = 0x83; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    if (sc == 4) {                                                          /* the general conversion first: it stops at the first value that does not fit */
        for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) break; }
        if (i == n) { out[0] = 0x82; return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    }
    if (sc) for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); z += (u == 0); l += ((u & 0xFFFFu) == 0); h += hok1(u); }
    if (l == n) { kind = 1; cv_hi(V, S->n16t, n); }
    else if (h == n) { kind = 3; cv_hcv(V, S->n16t, n); }
    else { kind = 2; for (i = 0; i < n; i++) { memcpy(&u, V + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } } }
    if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_vals16(S, (const uint8_t *)S->n16t, n, out + 1, zdone); }
    if (n >= MIX_MIN) {
        size_t o = 0;
        if (!zdone && z * 48 >= n) {                                        /* a zero costs about 26 bits in the plain coder */
            size_t n1 = take_nz32(V, n, S->bmA, S->mixA); uint32_t n32 = (uint32_t)n1;
            out[o++] = 9; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            if (n1) o += enc_vals32(S, S->mixA, n1, out + o, 1);
            memset(out + o, 0, 8); return o;
        }
        {                                                                   /* low halves from a dictionary: when it covers clearly more than plain 16-bit values do */
            uint16_t D[DICT_MAX]; size_t cov = 0, ns = 1, lh = l >= h ? l : h; int nd = dict_build(S, V, n, D, &cov, &ns), k;
            if (nd && (uint64_t)cov * 26 >= ns && (uint64_t)cov * n * 4 > (uint64_t)lh * ns * 5) {
                size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB, *restrict ix = S->ix; uint16_t *restrict a16 = S->n16t;
                const uint8_t *restrict map = S->dmap;
                memset(bm, 0, (n + 7) / 8);
                for (i = 0; i < n; i++) {
                    uint32_t id, nar; memcpy(&u, V + 4 * i, 4); id = map[u & 0xFFFFu]; nar = (uint32_t)(id != 0);
                    a16[ka] = (uint16_t)(u >> 16); ix[ka] = (uint8_t)(id - 1u); memcpy(b32 + 4 * kb, &u, 4); bm[i >> 3] |= (uint8_t)(nar << (i & 7)); ka += nar; kb += !nar;
                }
                if (ka * 26 >= n) {                                         /* the whole block agrees with the sample */
                    n32 = (uint32_t)ka; out[o++] = 10; out[o++] = 4; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, bm, (n + 7) / 8, out + o);
                    out[o++] = (uint8_t)nd; for (k = 0; k < nd; k++) { out[o++] = (uint8_t)(D[k] & 0xFFu); out[o++] = (uint8_t)(D[k] >> 8); }
                    lp = o; o += 4; o += enc_vals16(S, (const uint8_t *)a16, ka, out + o, 1); l32 = (uint32_t)(o - lp - 4); memcpy(out + lp, &l32, 4);
                    o += put_bytes(S, ix, ka, out + o);
                    if (kb) o += enc_block32(S, b32, NULL, kb, out + o);
                    memset(out + o, 0, 8); return o;
                }
            }
        }
        kind = l >= h ? 1 : 3;
        if ((l >= h ? l : h) * 26 >= n) {                                   /* a 16-bit value coded as 32-bit wastes about 13 bits */
            size_t ka = 0, kb = 0, lp; uint32_t n32, l32; uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; uint16_t *restrict a16 = S->n16t;
            size_t g, ng = n / 8; unsigned j, m; uint32_t v[8];
            for (g = 0, i = 0; g < ng; g++, i += 8) {                       /* eight values at a time, as in take_nz32 */
                memcpy(v, V + 4 * i, 32); m = 0;
                if (kind == 1) for (j = 0; j < 8; j++) m |= (unsigned)((v[j] & 0xFFFFu) == 0) << j;
                else for (j = 0; j < 8; j++) m |= (unsigned)hok1(v[j]) << j;
                bm[g] = (uint8_t)m;
                if (m == 0xFF) { if (kind == 1) for (j = 0; j < 8; j++) a16[ka + j] = (uint16_t)(v[j] >> 16); else for (j = 0; j < 8; j++) a16[ka + j] = hcv1(v[j]); ka += 8; }
                else if (!m) { memcpy(b32 + 4 * kb, v, 32); kb += 8; }
                else for (j = 0; j < 8; j++) { uint32_t nar = (m >> j) & 1u; a16[ka] = kind == 1 ? (uint16_t)(v[j] >> 16) : hcv1(v[j]); memcpy(b32 + 4 * kb, &v[j], 4); ka += nar; kb += !nar; }
            }
            if (n & 7) {
                m = 0;
                for (j = 0; i < n; i++, j++) {
                    uint32_t nar; memcpy(&u, V + 4 * i, 4); nar = kind == 1 ? (uint32_t)((u & 0xFFFFu) == 0) : hok1(u);
                    a16[ka] = kind == 1 ? (uint16_t)(u >> 16) : hcv1(u); memcpy(b32 + 4 * kb, &u, 4); m |= (unsigned)nar << j; ka += nar; kb += !nar;
                }
                bm[ng] = (uint8_t)m;
            }
            n32 = (uint32_t)ka; out[o++] = 10; out[o++] = (uint8_t)kind; memcpy(out + o, &n32, 4); o += 4; o += put_bytes(S, bm, (n + 7) / 8, out + o);
            lp = o; o += 4; o += enc_vals16(S, (const uint8_t *)a16, ka, out + o, zdone); l32 = (uint32_t)(o - lp - 4); memcpy(out + lp, &l32, 4);
            o += enc_block32(S, b32, NULL, kb, out + o);
            memset(out + o, 0, 8); return o;
        }
    }
    return enc_block32(S, V, NULL, n, out);
}
static int dec_vals16(Scratch *S, const uint8_t *in, size_t blen, uint8_t *T, size_t n, int zdone)
{
    if (blen >= 1 && in[0] == 9) {
        uint32_t n1; size_t o = 5, used;
        if (zdone || blen < 5) return 1;
        memcpy(&n1, in + 1, 4); if (n1 > n) return 1;
        if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;
        o += used;
        if (n1 && dec_vals16(S, in + o, blen - o, S->mixA, n1, 1)) return 1;
        put_nz16(S->mixA, S->bmA, n, T); return 0;
    }
    if (blen >= 2 && in[0] == 14 && in[1] == 1) return dec_joint16(S, in, blen, T, n);
    if (blen >= 1 && in[0] == 14) {                                         /* kind 0: both planes as byte sections */
        size_t o = 2, used;
        if (blen < 2 || in[1] != 0) return 1;
        if (pl_get_codes(S, in + o, blen - o, &used, S->tmp, n)) return 1;
        o += used;
        if (pl_get_codes(S, in + o, blen - o, &used, S->sym, n)) return 1;
        pl_join16(S->sym, S->tmp, n, T); return 0;
    }
    return dec_block16(S, in, blen, NULL, T, n);
}
static int dec_vals32(Scratch *S, const uint8_t *in, size_t blen, uint8_t *T, size_t n, int zdone, int hdone)
{
    size_t i, o, used; uint32_t u;
    if (blen < 1) return 1;
    if (in[0] == 9) {
        uint32_t n1;
        if (zdone || blen < 5) return 1;
        memcpy(&n1, in + 1, 4); if (n1 > n) return 1;
        o = 5; if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1;
        o += used;
        if (n1 && dec_vals32(S, in + o, blen - o, S->mixA, n1, 1, hdone)) return 1;
        put_nz32(S->mixA, S->bmA, n, T); return 0;
    }
    if (in[0] == 10) {
        uint32_t na, l16; int kind; size_t ka = 0, kb = 0; const uint8_t *restrict bm = S->bmB, *restrict b32 = S->mixB; const uint16_t *restrict a16 = S->n16t;
        if (hdone || blen < 6) return 1;
        kind = in[1]; memcpy(&na, in + 2, 4);
        if (kind == 4) {                                                    /* low halves from a dictionary; every value may be of this kind */
            uint16_t D[256]; unsigned nd, k, bad = 0; const uint8_t *restrict ix = S->ix;
            if (na < 1 || na > n) return 1;
            o = 6; if (get_bitmap(S, in + o, blen - o, &used, S->bmB, n, na)) return 1;
            o += used; if (blen - o < 1) return 1;
            nd = in[o++]; if (nd < 1 || nd > DICT_MAX || blen - o < 2 * (size_t)nd + 4) return 1;
            for (k = 0; k < nd; k++) { D[k] = (uint16_t)(in[o] | (in[o + 1] << 8)); o += 2; }
            for (; k < 256; k++) D[k] = 0;
            memcpy(&l16, in + o, 4); o += 4; if (l16 > blen - o) return 1;
            if (dec_vals16(S, in + o, l16, (uint8_t *)S->n16t, na, 1)) return 1;
            o += l16;
            if (pl_get_codes(S, in + o, blen - o, &used, S->ix, na)) return 1;
            o += used;
            for (i = 0; i < na; i++) bad |= (unsigned)(ix[i] >= nd);
            if (bad) return 1;
            if (n - na) { if (dec_block32(S, in + o, blen - o, NULL, S->mixB, n - na)) return 1; }
            else memset(S->mixB, 0, 4);
            for (i = 0; i < n; i++) {                                       /* both parts have one readable value after their last */
                uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, w; memcpy(&w, b32 + 4 * kb, 4);
                u = ((((uint32_t)a16[ka] << 16) | D[ix[ka]]) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
            }
            return 0;
        }
        if ((kind != 1 && kind != 3) || na < 1 || na >= n) return 1;
        o = 6; if (get_bitmap(S, in + o, blen - o, &used, S->bmB, n, na)) return 1;
        o += used; if (blen - o < 4) return 1;
        memcpy(&l16, in + o, 4); o += 4; if (l16 > blen - o) return 1;
        if (dec_vals16(S, in + o, l16, (uint8_t *)S->n16t, na, zdone)) return 1;
        o += l16;
        if (dec_block32(S, in + o, blen - o, NULL, S->mixB, n - na)) return 1;
        {
            size_t g, ng = n / 8; unsigned j, m;
            for (g = 0, i = 0; g < ng; g++, i += 8) {                       /* the bitmap's count was checked, so neither part runs out */
                m = bm[g];
                if (m == 0xFF) {
                    if (kind == 1) for (j = 0; j < 8; j++) { u = (uint32_t)a16[ka + j] << 16; memcpy(T + 4 * (i + j), &u, 4); }
                    else for (j = 0; j < 8; j++) { u = fcv1(a16[ka + j]); memcpy(T + 4 * (i + j), &u, 4); }
                    ka += 8;
                }
                else if (!m) { memcpy(T + 4 * i, b32 + 4 * kb, 32); kb += 8; }
                else for (j = 0; j < 8; j++) {                              /* both parts have one readable value after their last */
                    uint32_t bit = (m >> j) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
                    u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * (i + j), &u, 4); ka += bit; kb += !bit;
                }
            }
        }
        for (; i < n; i++) {
            uint32_t bit = (bm[i >> 3] >> (i & 7)) & 1u, hh = a16[ka], w; memcpy(&w, b32 + 4 * kb, 4);
            u = ((kind == 1 ? hh << 16 : fcv1(hh)) & (0u - bit)) | (w & (bit - 1u)); memcpy(T + 4 * i, &u, 4); ka += bit; kb += !bit;
        }
        return 0;
    }
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F;
        if (kind < 1 || kind > 3) return 1;
        if (dec_vals16(S, in + 1, blen - 1, (uint8_t *)S->n16t, n, zdone)) return 1;
        if (kind == 1) cv_unhi(S->n16t, T, n);
        else if (kind == 3) cv_fcv(S->n16t, T, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(T + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, NULL, T, n);
}
/* a block against its reference, the way every version so far coded it */
static size_t enc_delta(Scratch *S, int W, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t i; int kind = 0; uint32_t u, r = 0;
    if (W == 16) return enc_block16(S, T, R, n, out);
    if (!(cv_lowor(T, n) | cv_lowor(R, n))) { kind = 1; cv_hi(T, S->n16t, n); cv_hi(R, S->n16r, n); }
    else if (!(cv_bad(T, n) | cv_bad(R, n))) { kind = 3; cv_hcv(T, S->n16t, n); cv_hcv(R, S->n16r, n); }
    else {
        kind = 2;
        for (i = 0; i < n; i++) { memcpy(&u, T + 4 * i, 4); if (!f32_to_f16(u, &S->n16t[i])) { kind = 0; break; } memcpy(&r, R + 4 * i, 4); if (!f32_to_f16(r, &S->n16r[i])) { kind = 0; break; } }
    }
    if (kind) { out[0] = (uint8_t)(0x80 | kind); return 1 + enc_block16(S, (const uint8_t *)S->n16t, (const uint8_t *)S->n16r, n, out + 1); }
    return enc_block32(S, T, R, n, out);
}
static int dec_delta(Scratch *S, int W, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *B, size_t n)
{
    if (blen < 1) return 1;
    if (W == 16) return dec_block16(S, in, blen, R, B, n);
    if (in[0] & 0x80) {
        int kind = in[0] & 0x7F; size_t i; uint32_t r, u;
        if (kind < 1 || kind > 3) return 1;
        if (kind == 1) cv_hi(R, S->n16r, n);
        else if (kind == 3) cv_hcv(R, S->n16r, n);
        else for (i = 0; i < n; i++) { memcpy(&r, R + 4 * i, 4); S->n16r[i] = 0; f32_to_f16(r, &S->n16r[i]); }
        if (dec_block16(S, in + 1, blen - 1, (const uint8_t *)S->n16r, (uint8_t *)S->n16t, n)) return 1;
        if (kind == 1) cv_unhi(S->n16t, B, n);
        else if (kind == 3) cv_fcv(S->n16t, B, n);
        else for (i = 0; i < n; i++) { u = f16_to_f32(S->n16t[i]); memcpy(B + 4 * i, &u, 4); }
        return 0;
    }
    return dec_block32(S, in, blen, R, B, n);
}
/* ---- unchanged values (block mode 11) ----
   wb = bytes per value (2 or 4). Eight values at a time; a group that is all changed or all unchanged costs one test. */
/* The three passes below exist for 2-byte and for 4-byte values. In a group that mixes both kinds every value is
   copied and the output position advances by the bit, so there is no branch to mispredict; the destination buffers
   have room for the one value written past the last kept one, and the sources one readable value past their end. */
#define CHANGED_PASSES(NAME, TYPE)                                                                                                 \
static size_t take_changed##NAME(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, uint8_t *restrict bm, uint8_t *restrict dt, uint8_t *restrict dr) \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; TYPE a[8], b[8];                            \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        memcpy(a, t + i * wb, 8 * wb); memcpy(b, r + i * wb, 8 * wb); m = 0;                                                       \
        for (j = 0; j < 8; j++) m |= (unsigned)(a[j] != b[j]) << j;                                                                \
        bm[g] = (uint8_t)m;                                                                                                        \
        if (m == 0xFF) { memcpy(dt + k * wb, a, 8 * wb); memcpy(dr + k * wb, b, 8 * wb); k += 8; }                                 \
        else if (m) for (j = 0; j < 8; j++) { memcpy(dt + k * wb, &a[j], wb); memcpy(dr + k * wb, &b[j], wb); k += (m >> j) & 1u; } \
    }                                                                                                                              \
    if (n & 7) {                                                                                                                   \
        m = 0;                                                                                                                     \
        for (j = 0; i < n; i++, j++) { unsigned d; memcpy(&a[0], t + i * wb, wb); memcpy(&b[0], r + i * wb, wb); d = (unsigned)(a[0] != b[0]); memcpy(dt + k * wb, &a[0], wb); memcpy(dr + k * wb, &b[0], wb); k += d; m |= d << j; } \
        bm[ng] = (uint8_t)m;                                                                                                       \
    }                                                                                                                              \
    return k;                                                                                                                      \
}                                                                                                                                  \
static void gather_marked##NAME(const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, uint8_t *restrict dr)             \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m;                                             \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        m = bm[g];                                                                                                                 \
        if (m == 0xFF) { memcpy(dr + k * wb, r + i * wb, 8 * wb); k += 8; }                                                        \
        else if (m) for (j = 0; j < 8; j++) { memcpy(dr + k * wb, r + (i + j) * wb, wb); k += (m >> j) & 1u; }                     \
    }                                                                                                                              \
    for (; i < n; i++) { memcpy(dr + k * wb, r + i * wb, wb); k += (bm[i >> 3] >> (i & 7)) & 1u; }                                 \
}                                                                                                                                  \
static void put_changed##NAME(const uint8_t *restrict c, const uint8_t *restrict r, const uint8_t *restrict bm, size_t n, uint8_t *restrict d) \
{                                                                                                                                  \
    const size_t wb = sizeof(TYPE); size_t k = 0, i = 0, g, ng = n / 8; unsigned j, m; TYPE x, y, bit;                             \
    for (g = 0; g < ng; g++, i += 8) {                                                                                             \
        m = bm[g];                                                                                                                 \
        if (!m) memcpy(d + i * wb, r + i * wb, 8 * wb);                                                                            \
        else if (m == 0xFF) { memcpy(d + i * wb, c + k * wb, 8 * wb); k += 8; }                                                    \
        else for (j = 0; j < 8; j++) { bit = (TYPE)((m >> j) & 1u); memcpy(&x, c + k * wb, wb); memcpy(&y, r + (i + j) * wb, wb); x = (TYPE)((x & (TYPE)(0u - bit)) | (y & (TYPE)(bit - 1u))); memcpy(d + (i + j) * wb, &x, wb); k += bit; } \
    }                                                                                                                              \
    for (; i < n; i++) { bit = (TYPE)((bm[i >> 3] >> (i & 7)) & 1u); memcpy(&x, c + k * wb, wb); memcpy(&y, r + i * wb, wb); x = (TYPE)((x & (TYPE)(0u - bit)) | (y & (TYPE)(bit - 1u))); memcpy(d + i * wb, &x, wb); k += bit; } \
}
CHANGED_PASSES(16, uint16_t)
CHANGED_PASSES(32, uint32_t)
static size_t take_changed(const uint8_t *t, const uint8_t *r, size_t n, size_t wb, uint8_t *bm, uint8_t *dt, uint8_t *dr) { return wb == 2 ? take_changed16(t, r, n, bm, dt, dr) : take_changed32(t, r, n, bm, dt, dr); }
static void gather_marked(const uint8_t *r, const uint8_t *bm, size_t n, size_t wb, uint8_t *dr) { if (wb == 2) gather_marked16(r, bm, n, dr); else gather_marked32(r, bm, n, dr); }
static void put_changed(const uint8_t *c, const uint8_t *r, const uint8_t *bm, size_t n, size_t wb, uint8_t *d) { if (wb == 2) put_changed16(c, r, bm, n, d); else put_changed32(c, r, bm, n, d); }
/* positions of the set bits as gaps (position minus the previous one minus one, 7 bits per byte, low bits first) */
static size_t put_gaps(const uint8_t *restrict bm, size_t n, uint8_t *restrict out)
{
    size_t nb = (n + 7) / 8, g, o = 0, prev = 0; int first = 1;
    for (g = 0; g < nb; g++) {
        unsigned m = bm[g];
        while (m) {
            unsigned j = (unsigned)__builtin_ctz(m); size_t pos = g * 8 + j, gap = first ? pos : pos - prev - 1;
            m &= m - 1; first = 0; prev = pos;
            while (gap >= 128) { out[o++] = (uint8_t)(gap | 128); gap >>= 7; }
            out[o++] = (uint8_t)gap;
        }
    }
    return o;
}
/* the inverse: exactly `ones` positions, increasing, all below n, using exactly len bytes; fills the bitmap */
static int get_gaps(const uint8_t *restrict in, size_t len, uint8_t *restrict bm, size_t n, size_t ones)
{
    size_t o = 0, k, pos = 0;
    memset(bm, 0, (n + 7) / 8);
    for (k = 0; k < ones; k++) {
        size_t gap = 0; unsigned sh = 0, b;
        do { if (o >= len || sh > 28) return 1; b = in[o++]; gap |= (size_t)(b & 127u) << sh; sh += 7; } while (b & 128u);
        if (gap >= n) return 1;
        pos = k ? pos + 1 + gap : gap;
        if (pos >= n) return 1;
        bm[pos >> 3] |= (uint8_t)(1u << (pos & 7));
    }
    return o != len;
}
/* does a sample of the block (64 values of every 1024; every value of a small block) hold at least a half of unchanged values? */
static int scan_same(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, size_t wb)
{
    size_t e = 0, c = 0, b, i, st = n < SCAN_MIN ? 64 : 1024;
    for (b = 0; b + 64 <= n; b += st) { for (i = b; i < b + 64; i++) e += (size_t)(memcmp(t + i * wb, r + i * wb, wb) == 0); c += 64; }
    return c && e * 2 >= c;
}
/* ---- small steps as bytes (inner mode 12, only inside mode 11) ----
   Floats are read as ordered integers (the magnitude bits of a negative number flipped), so 'one step' is the next
   representable value. z = zigzag(target - reference); z < 255 is the symbol, 255 sends the whole target value to a
   side list. Layout: [12][count of side-list values u32][symbols as a byte section][side list, values as stored]. */
#define SMALL_PASSES(W, UT, ST, MAG)                                                                                              \
static inline UT ord##W(UT u) { return (UT)(u ^ ((UT)(0u - (u >> (W - 1))) & (UT)MAG)); }                                          \
static size_t small_syms##W(const uint8_t *restrict t, const uint8_t *restrict r, size_t n, uint8_t *restrict sym, uint8_t *restrict esc) \
{                                                                                                                                  \
    size_t i, ne = 0; UT a, b, d, z;                                                                                               \
    for (i = 0; i < n; i++) {                                                                                                      \
        memcpy(&a, t + i * sizeof(UT), sizeof(UT)); memcpy(&b, r + i * sizeof(UT), sizeof(UT));                                    \
        d = (UT)(ord##W(a) - ord##W(b)); z = (UT)((UT)(d << 1) ^ (UT)(0u - (d >> (W - 1))));                                        \
        if (z < 255u) sym[i] = (uint8_t)z; else { sym[i] = 255; memcpy(esc + ne * sizeof(UT), &a, sizeof(UT)); ne++; }             \
    }                                                                                                                              \
    return ne;                                                                                                                     \
}                                                                                                                                  \
static void small_vals##W(const uint8_t *restrict sym, const uint8_t *restrict esc, const uint8_t *restrict r, size_t n, uint8_t *restrict t) \
{                                                                                                                                  \
    size_t i, ne = 0; UT a, b, d, z;                                                                                               \
    for (i = 0; i < n; i++) {                                                                                                      \
        z = sym[i]; memcpy(&b, r + i * sizeof(UT), sizeof(UT));                                                                    \
        d = (UT)((z >> 1) ^ (UT)(0u - (z & 1u))); a = ord##W((UT)(ord##W(b) + d));                                                  \
        if (z == 255u) { memcpy(&a, esc + ne * sizeof(UT), sizeof(UT)); ne++; }                                                    \
        memcpy(t + i * sizeof(UT), &a, sizeof(UT));                                                                                \
    }                                                                                                                              \
}
SMALL_PASSES(16, uint16_t, int16_t, 0x7FFFu)
SMALL_PASSES(32, uint32_t, int32_t, 0x7FFFFFFFu)
/* returns 0 when the block is not of this kind: more than 1 value in 64 moved far, or the symbols need more than maxbits bits each.
   The byte code knows nothing about the size of the number, and in real fine-tunes the step count depends on it (a small weight
   moves more steps for the same change), so above about two bits per value the coders that use the reference's exponent are
   smaller (round 40: 20.2 -> 24.3% on a real fine-tune when this form took whole blocks at up to 6 bits). The fast profile
   therefore passes 2; the compact profile passes 6 and keeps the result only if it is the smallest. */
static size_t enc_small(Scratch *S, int W, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out, unsigned maxbits)
{
    size_t wb = (size_t)W / 8, ne, o = 0, c; uint32_t h[NS], n32; uint8_t lens[NS]; uint8_t *esc = (uint8_t *)S->words; uint64_t bits = 0; int used = 0;
    if (n < 16) return 0;
    {                                                                       /* a look at every 16th value first: most blocks of other data stop here */
        size_t i, nfar = 0, seen = 0, wbb = (size_t)W / 8;
        for (i = 0; i < n; i += 16, seen++) {
            if (W == 16) { uint16_t a, b, d, z; memcpy(&a, T + 2 * i, 2); memcpy(&b, R + 2 * i, 2); d = (uint16_t)(ord16(a) - ord16(b)); z = (uint16_t)((uint16_t)(d << 1) ^ (uint16_t)(0u - (d >> 15))); nfar += (z >= 255u); }
            else { uint32_t a, b, d, z; memcpy(&a, T + 4 * i, 4); memcpy(&b, R + 4 * i, 4); d = ord32(a) - ord32(b); z = (d << 1) ^ (0u - (d >> 31)); nfar += (z >= 255u); }
        }
        (void)wbb;
        if (nfar * 32 > seen) return 0;
    }
    ne = W == 16 ? small_syms16(T, R, n, S->ix, esc) : 0;
    if (W == 32) {                                                          /* the side list must fit the scratch: look before copying */
        size_t i, nfar = 0; uint32_t a, b, d, z;
        for (i = 0; i < n && nfar * 64 <= n; i++) { memcpy(&a, T + 4 * i, 4); memcpy(&b, R + 4 * i, 4); d = ord32(a) - ord32(b); z = (d << 1) ^ (0u - (d >> 31)); nfar += (z >= 255u); }
        if (nfar * 64 > n) return 0;
        ne = small_syms32(T, R, n, S->ix, esc);
    }
    if (ne * 64 > n) return 0;
    memset(h, 0, sizeof(h));
    for (c = 0; c < n; c++) h[S->ix[c]]++;
    for (c = 0; c < NS; c++) used += h[c] != 0;
    if (used > 1) { huff_lengths(h, NS, HMAXS, lens); for (c = 0; c < NS; c++) bits += (uint64_t)h[c] * lens[c]; }
    if (bits > maxbits * (uint64_t)n) return 0;
    n32 = (uint32_t)ne; out[o++] = 12; memcpy(out + o, &n32, 4); o += 4;
    o += put_bytes(S, S->ix, n, out + o);
    memcpy(out + o, esc, ne * wb); o += ne * wb;
    return o;
}
static int dec_small(Scratch *S, int W, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *T, size_t n)
{
    size_t wb = (size_t)W / 8, o = 5, used, i, cnt = 0; uint32_t ne;
    if (blen < 5 || in[0] != 12) return 1;
    memcpy(&ne, in + 1, 4); if (ne > n) return 1;
    if (pl_get_codes(S, in + o, blen - o, &used, S->ix, n)) return 1;
    o += used;
    for (i = 0; i < n; i++) cnt += (S->ix[i] == 255);
    if (cnt != ne || blen - o < (size_t)ne * wb) return 1;
    if (W == 16) small_vals16(S->ix, in + o, R, n, T); else small_vals32(S->ix, in + o, R, n, T);
    return 0;
}
/* fast profile: the two byte forms, which do not go through the coder's contexts. Returns 0 when neither applies.
   (a) at least half of the values equal the reference: the changed ones are marked (mode 11) and coded as small steps or
       by the delta coder; (b) most values moved by a step or two (a light fine-tune): one byte code each (mode 12). */
static size_t enc_bytes(const Ctx *C, Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8, sm;
    if (scan_same(T, R, n, wb)) {                                                       /* do not send unchanged values through the coder */
        size_t n1 = take_changed(T, R, n, wb, S->bmA, S->mixA, S->mixB), o = 0; uint32_t n32 = (uint32_t)n1;
        if (n1 * 2 <= n) {                                                              /* the whole block agrees with the sample */
            out[o++] = 11; memcpy(out + o, &n32, 4); o += 4;
            if (n1 * 64 <= n) { uint32_t gl = (uint32_t)put_gaps(S->bmA, n, out + o + 5); out[o] = 2; memcpy(out + o + 1, &gl, 4); o += 5 + gl; }   /* few changes: their positions */
            else o += put_bytes(S, S->bmA, (n + 7) / 8, out + o);
            { size_t s2 = enc_small(S, C->W, S->mixA, S->mixB, n1, out + o, 2); o += s2 ? s2 : enc_delta(S, C->W, S->mixA, S->mixB, n1, out + o); }
            memset(out + o, 0, 8); return o;
        }
    }
    sm = enc_small(S, C->W, T, R, n, out, 2);                                           /* most values moved, but only by a step or two: one byte code each */
    if (sm) memset(out + sm, 0, 8);
    return sm;
}
static size_t enc_coded(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8; const uint8_t *T = C->tg + off * wb, *R;
    if (!C->rf) return C->W == 16 ? enc_vals16(S, T, n, out, 0) : enc_vals32(S, T, n, out, 0);
    R = C->rf + off * wb;
    if (!memcmp(T, R, n * wb)) { out[0] = 11; memset(out + 1, 0, 12); return 5; }      /* the block equals its reference */
#if !defined(FDL4_FAST_NOBYTES)                                                        /* the switches are for measurement builds only (research/finish) */
    if (S->level == 0 && n >= MIX_MIN) {
        size_t bf = enc_bytes(C, S, T, R, n, out);
#if defined(FDL4_FAST_TOL) || defined(FDL4_FAST_PICK)
        if (bf) {                                                                       /* compare with what the delta coder writes for the same block */
            uint8_t *keep = (uint8_t *)malloc(bf + 16); size_t L; unsigned f; int take;
            if (!keep) return bf;
            memcpy(keep, out, bf + 8); L = enc_delta(S, C->W, T, R, n, out); f = out[0]; if (f & 0x80u) f = out[1];
#if defined(FDL4_FAST_PICK)
            take = f == 0 || f == 1 || f == 13 || bf < L;                               /* the delta coder fell back to rANS (slow to decode), or the byte form is smaller */
#else
            take = bf * 100 <= L * (100 + (size_t)(FDL4_FAST_TOL));                     /* at most this many percent larger */
            (void)f;
#endif
            if (take) { memcpy(out, keep, bf + 8); L = bf; }
            free(keep); return L;
        }
#else
        if (bf) return bf;
#endif
    }
#endif
    {
        size_t L = enc_delta(S, C->W, T, R, n, out);
        if (S->level == 1 && n >= MIX_MIN) {                                            /* compact profile: the two small-step forms are tried too and the smallest result is kept */
            uint8_t *tb = S->tmp; size_t sm = enc_small(S, C->W, T, R, n, tb, 6);
            if (sm && sm < L) { memcpy(out, tb, sm); L = sm; }
            if (scan_same(T, R, n, wb)) {
                size_t n1 = take_changed(T, R, n, wb, S->bmA, S->mixA, S->mixB), o = 0; uint32_t n32 = (uint32_t)n1;
                if (n1 * 2 <= n) {
                    tb[o++] = 11; memcpy(tb + o, &n32, 4); o += 4;
                    if (n1 * 64 <= n) { uint32_t gl = (uint32_t)put_gaps(S->bmA, n, tb + o + 5); tb[o] = 2; memcpy(tb + o + 1, &gl, 4); o += 5 + gl; }
                    else o += put_bytes(S, S->bmA, (n + 7) / 8, tb + o);
                    sm = enc_small(S, C->W, S->mixA, S->mixB, n1, tb + o, 6);
                    if (sm && o + sm < L) { memcpy(out, tb, o + sm); L = o + sm; }
                }
            }
            memset(out + L, 0, 8);
        }
        return L;
    }
}
/* a block never takes more than its raw size plus one byte: if coding does not pay, the values are stored as they are (first byte 6) */
static size_t enc_one(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out)
{
    size_t wb = (size_t)C->W / 8, raw = n * wb, len = enc_coded(C, S, off, n, out);
    if (len > raw) { out[0] = 6; memcpy(out + 1, C->tg + off * wb, raw); memset(out + 1 + raw, 0, 8); return raw + 1; }
    return len;
}
/* Estimated decode work of a coded block, in nanoseconds of one decoding thread: a fixed cost per value for each block form.
   The constants are rounded single-thread figures of the Linux x86-64 runners (rounds 43-46); they only rank the two profiles
   against each other, and they are fixed numbers, so the bytes written do not depend on the machine that writes them. */
static double dec_ns(const uint8_t *b, size_t len, size_t n, int W)
{
    unsigned m = len ? b[0] : 6u;
    if (m & 0x80u) m = len > 1 ? b[1] : 6u;                     /* narrowed to 16 bits: the inner block's form */
    switch (m) {
    case 6: return 0.15 * (double)n;                             /* stored */
    case 7: case 8: return 0.8 * (double)n;                      /* 16-bit planes */
    case 2: case 3: return (W == 32 ? 2.0 : 1.2) * (double)n;    /* prefix codes */
    case 12: return 1.4 * (double)n;                             /* small steps as bytes */
    case 14: { size_t kk = (len && (b[0] & 0x80u)) ? 2 : 1; return (len > kk && b[kk] == 1 ? 7.0 : 1.6) * (double)n; }   /* two byte planes with prefix codes; joint symbol with rANS */
    case 13: return 5.0 * (double)n;                             /* compact delta, wide symbol */
    case 0: case 1: return 6.0 * (double)n;                      /* rANS */
    case 11: { uint32_t n1 = 0; if (len >= 5) memcpy(&n1, b + 1, 4); return 0.3 * (double)n + 4.0 * (double)n1; }   /* unchanged values marked */
    default: return 3.0 * (double)n;                             /* zero and mixed-width wrappers: depends on the inner block */
    }
}
static size_t enc_job(const Ctx *C, Scratch *S, size_t off, size_t n, uint8_t *out, uint8_t *alt)
{
    size_t lf, lc; double tf, tc;
    if (!(C->kb > 0) || !alt) return enc_one(C, S, off, n, out);
    S->level = 0; lf = enc_one(C, S, off, n, out);
    S->level = 1; lc = enc_one(C, S, off, n, alt);
    S->level = C->level;
    tf = (double)lf * C->kb + dec_ns(out, lf, n, C->W); tc = (double)lc * C->kb + dec_ns(alt, lc, n, C->W);
    if (tc < tf) { memcpy(out, alt, lc + 8); return lc; }
    return lf;
}
static int dec_job(const Ctx *C, Scratch *S, const uint8_t *in, size_t blen, size_t off, size_t n)
{
    size_t wb = (size_t)C->W / 8; uint8_t *B = C->back + off * wb;
    if (blen >= 1 && in[0] == 6) { size_t raw = n * wb; if (blen - 1 != raw) return 1; memcpy(B, in + 1, raw); return 0; }
    if (blen < 1) return 1;
    if (in[0] == 11) {                                                                  /* unchanged values marked; needs the reference */
        const uint8_t *R; uint32_t n1; size_t o = 5, used;
        if (!C->rf || blen < 5) return 1;
        R = C->rf + off * wb; memcpy(&n1, in + 1, 4);
        if (n1 > n) return 1;
        if (!n1) { memcpy(B, R, n * wb); return 0; }
        if (blen - o < 1) return 1;
        if (in[o] == 2) {                                                               /* a list of positions */
            uint32_t gl; if (blen - o < 5) return 1;
            memcpy(&gl, in + o + 1, 4); o += 5; if (gl > blen - o || get_gaps(in + o, gl, S->bmA, n, n1)) return 1;
            o += gl;
        } else { if (get_bitmap(S, in + o, blen - o, &used, S->bmA, n, n1)) return 1; o += used; }
        if (blen - o < 1 || in[o] == 11) return 1;
        gather_marked(R, S->bmA, n, wb, S->mixB);
        if (in[o] == 12 ? dec_small(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1) : dec_delta(S, C->W, in + o, blen - o, S->mixB, S->mixA, n1)) return 1;
        put_changed(S->mixA, R, S->bmA, n, wb, B); return 0;
    }
    if (in[0] == 12) return C->rf ? dec_small(S, C->W, in, blen, C->rf + off * wb, B, n) : 1;   /* small steps as bytes, the whole block */
    if (C->W == 16) return (!C->rf || in[0] == 9) ? dec_vals16(S, in, blen, B, n, 0) : dec_delta(S, 16, in, blen, C->rf + off * 2, B, n);
    if (!C->rf || in[0] == 9 || in[0] == 10 || ((in[0] & 0x80) && blen >= 2 && in[1] == 9)) return dec_vals32(S, in, blen, B, n, 0, 0);
    return dec_delta(S, 32, in, blen, C->rf + off * 4, B, n);
}
/* ---- working memory: one Res per running thread, kept in a pool between calls ----
   A checkpoint is hundreds of tensors, so hundreds of calls; allocating (and page-faulting) megabytes for each one costs more
   than coding a small tensor. fdl4_trim() releases everything the pool holds. */
typedef struct Res { struct Res *next; Scratch *S; uint8_t *buf, *pad, *alt; size_t B; int enc; } Res;
static Res *res_pool; static volatile char res_busy;
static void res_lock(void) { while (__atomic_test_and_set(&res_busy, __ATOMIC_ACQUIRE)) FDL4_YIELD(); }
static void res_unlock(void) { __atomic_clear(&res_busy, __ATOMIC_RELEASE); }
static void res_free(Res *r)
{
    int q; Scratch *S;
    if (!r) return;
    if ((S = r->S) != NULL) { free(S->sym); free(S->cx); free(S->tmp); free(S->words); free(S->n16t); free(S->n16r); free(S->mixA); free(S->mixB); free(S->bmA); free(S->bmB); free(S->ix); free(S->dmap); free(S->dh); for (q = 0; q < NLF; q++) free(S->lane[q]); free(S); }
    free(r->buf); free(r->pad); free(r->alt); free(r);
}
/* B = values per block the caller will code; enc = it will encode (needs more buffers than decoding) */
static Res *res_take(size_t B, int enc)
{
    Res *r, **pp, *small = NULL; Scratch *S; size_t c = (size_t)1 << 14; int q, ok;
    while (c < B) c <<= 1;                                                       /* a few size classes, so pooled memory gets reused */
    res_lock();
    for (pp = &res_pool; (r = *pp) != NULL; pp = &r->next) if (r->B >= c && (r->enc || !enc)) { *pp = r->next; break; }
    if (!r && res_pool) { small = res_pool; res_pool = small->next; }           /* nothing fits: replace one that is too small */
    res_unlock();
    if (r) return r;
    res_free(small);
    r = (Res *)calloc(1, sizeof(Res)); if (!r) return NULL;
    r->B = c; r->enc = enc; S = r->S = (Scratch *)malloc(sizeof(Scratch)); if (!S) { free(r); return NULL; }
    S->cx = NULL; S->words = NULL; for (q = 0; q < NLF; q++) S->lane[q] = NULL;
    S->sym = (uint8_t *)malloc(c + 16); S->n16t = (uint16_t *)malloc((c + 8) * 2); S->n16r = (uint16_t *)malloc((c + 8) * 2); S->wcap = c + 256;
    S->tmp = (uint8_t *)malloc(c * 5 + 256);                                    /* decoding 16-bit DELTA planes needs it too */
    S->mixA = (uint8_t *)malloc(c * 4 + 64); S->mixB = (uint8_t *)malloc(c * 4 + 64); S->bmA = (uint8_t *)malloc(c / 8 + 64); S->bmB = (uint8_t *)malloc(c / 8 + 64);
    S->ix = (uint8_t *)malloc(c + 64); S->dmap = NULL; S->dh = NULL;
    ok = S->sym && S->n16t && S->n16r && S->tmp && S->mixA && S->mixB && S->bmA && S->bmB && S->ix;
    if (enc) {
        S->cx = (uint8_t *)malloc(c + 16); S->words = (uint16_t *)malloc(S->wcap * 2); r->buf = (uint8_t *)malloc(blk_bound(32, c));
        S->dmap = (uint8_t *)malloc(65536); S->dh = (uint32_t *)malloc(65536 * sizeof(uint32_t));
        ok = ok && S->cx && S->words && r->buf && S->dmap && S->dh;
        for (q = 0; q < NLF; q++) { S->lane[q] = (uint8_t *)malloc((c / NLF + 2) * 6 + 64); ok = ok && S->lane[q]; }
    }
    if (!ok) { res_free(r); return NULL; }
    return r;
}
static void res_give(Res *r) { res_lock(); r->next = res_pool; res_pool = r; res_unlock(); }

static void *work(void *arg)
{
    Ctx *C = (Ctx *)arg; size_t B = C->B, bb = blk_bound(C->W, B), wb = (size_t)C->W / 8; Res *r = res_take(B, !C->decoding); Scratch *S; uint8_t *buf;
    if (!r) { ERR_SET(C, 1); return NULL; }
    S = r->S; buf = r->buf; S->level = C->level;
    if (C->kb > 0 && !C->decoding && !r->alt) r->alt = (uint8_t *)malloc(blk_bound(32, r->B) + 16);
    if (C->kb > 0 && !C->decoding && !r->alt) { res_give(r); ERR_SET(C, 1); return NULL; }
    while (!ERR_GET(C)) {
        size_t j = (size_t)__sync_fetch_and_add(&C->next, 1), off, n;
        if (j >= C->nblocks) break;
        off = j * B; n = off + B <= C->N ? B : C->N - off;
        if (!C->decoding) {
            size_t len; long long at; uint64_t a64, h64 = hash64(C->tg + off * wb, n * wb); uint32_t l32;
            if (C->solo && C->cap - (size_t)C->pos >= bb + 16) {                /* blocks come one after another: code straight into the output */
                at = C->pos; len = enc_job(C, S, off, n, C->out + at, r->alt); a64 = (uint64_t)at; l32 = (uint32_t)len; C->pos = at + (long long)len; C->commit = (long)j + 1;
                memcpy(C->index + j * IDX1, &a64, 8); memcpy(C->index + j * IDX1 + 8, &l32, 4); memcpy(C->index + j * IDX1 + 12, &h64, 8);
                continue;
            }
            len = enc_job(C, S, off, n, buf, r->alt); l32 = (uint32_t)len;
            /* blocks take their place in the output in block order, so the bytes written do not depend on thread count or timing */
            while (__atomic_load_n(&C->commit, __ATOMIC_ACQUIRE) != (long)j && !ERR_GET(C)) FDL4_YIELD();
            if (ERR_GET(C)) break;
            at = C->pos; a64 = (uint64_t)at;
            if ((size_t)at + len + 16 > C->cap) { ERR_SET(C, 2); break; }
            C->pos = at + (long long)len; __atomic_store_n(&C->commit, (long)j + 1, __ATOMIC_RELEASE);
            memcpy(C->out + at, buf, len); memcpy(C->index + j * IDX1, &a64, 8); memcpy(C->index + j * IDX1 + 8, &l32, 4); memcpy(C->index + j * IDX1 + 12, &h64, 8);
        } else {
            uint64_t a64, h64; uint32_t l32; const uint8_t *blk; memcpy(&a64, C->index + j * (size_t)C->idx, 8); memcpy(&l32, C->index + j * (size_t)C->idx + 8, 4);
            if (a64 > C->inlen || l32 > C->inlen - a64 || l32 > bb) { ERR_SET(C, 3); break; }
            blk = C->in + a64;
            if (C->inlen - a64 - l32 < PADB) {                  /* too close to the end of the input: decode from a padded copy */
                if (!r->pad) r->pad = (uint8_t *)malloc(blk_bound(32, r->B) + PADB);
                if (!r->pad) { ERR_SET(C, 1); break; }
                memcpy(r->pad, blk, l32); memset(r->pad + l32, 0, PADB); blk = r->pad;
            }
            if (dec_job(C, S, blk, l32, off, n)) { ERR_SET(C, 4); break; }
#if !defined(FDL4_NO_VERIFY)                                                 /* measurement builds only (research/decode_speed) */
            if (C->idx == IDX1) { memcpy(&h64, C->index + j * (size_t)C->idx + 12, 8); if (h64 != hash64(C->back + off * wb, n * wb)) { ERR_SET(C, 5); break; } }
#else
            (void)h64;
#endif
        }
    }
    res_give(r); return NULL;
}
#ifdef _WIN32
static DWORD WINAPI wthread(LPVOID a) { work(a); return 0; }
static void run(Ctx *C, int threads) { HANDLE h[256]; int i, k = 0; if (threads <= 1) { work(C); return; } for (i = 0; i < threads; i++) { h[k] = CreateThread(NULL, 0, wthread, C, 0, NULL); if (h[k]) k++; } if (!k) work(C); for (i = 0; i < k; i++) { WaitForSingleObject(h[i], INFINITE); CloseHandle(h[i]); } }
#else
static void run(Ctx *C, int threads) { pthread_t h[256]; int i, k = 0; if (threads <= 1) { work(C); return; } for (i = 0; i < threads; i++) if (!pthread_create(&h[k], NULL, work, C)) k++; if (!k) work(C); for (i = 0; i < k; i++) pthread_join(h[i], NULL); }
#endif
static int nthreads(int threads, size_t nblocks) { if (threads < 1) threads = 1; if (threads > 256) threads = 256; if ((size_t)threads > nblocks) threads = (int)nblocks; return threads < 1 ? 1 : threads; }

FDL4_API size_t fdl4_bound(int W, size_t n)
{
    size_t nb = (n + BLK - 1) / BLK; return HDR + nb * IDX1 + (W == 32 ? n * 6 : n * 4) + n / 4 + (nb ? nb : 1) * 4 * 70064 + 64;
}
/* level 0 = fast (prefix codes where they cost at most 3% more), 1 = compact (rANS everywhere), 2 = same as 0 (kept for
   callers); not quite identical: only level 0 tries block modes 11-12 against a reference (and mode 13 the compact
   profile), so with a reference level 2 can produce different bytes, and a block equal to its reference is always
   mode 11 count 0.
   fdl4_encode3 adds the profile 'auto': with kb > 0 every block is coded by both profiles and the one with the smaller estimated
   load time is kept; kb = decode-thread nanoseconds that cost as much as reading one stored byte
   (= decode threads x 1e9 / storage bytes per second). Any reader decodes the result; the bytes depend only on the input and kb. */
FDL4_API size_t fdl4_encode3(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level, double kb)
{
    Ctx C; uint8_t *o = (uint8_t *)out; uint64_t n64 = n; size_t B = n < BLK ? (n ? n : 1) : BLK;
    if ((W != 16 && W != 32) || !o || kb != kb || kb < 0) return 0;
    memset(&C, 0, sizeof(C)); C.W = W; C.N = n; C.B = B; C.nblocks = (n + B - 1) / B; C.tg = (const uint8_t *)target; C.rf = (const uint8_t *)ref; C.level = level; C.kb = kb;
    if ((n && !target) || cap < HDR + C.nblocks * IDX1 + 16) return 0;
    memcpy(o, "FDL4", 4); o[4] = (uint8_t)W; o[5] = (uint8_t)(NL | NLF << 4); o[6] = 1; o[7] = 0; memcpy(o + 8, &n64, 8); n64 = B; memcpy(o + 16, &n64, 8);   /* o[6]: format version */
    C.out = o; C.cap = cap; C.index = o + HDR; C.idx = IDX1; C.pos = (long long)(HDR + C.nblocks * IDX1);
    C.solo = nthreads(threads, C.nblocks) <= 1;
    run(&C, nthreads(threads, C.nblocks));
    return C.err ? 0 : (size_t)C.pos;
}
FDL4_API size_t fdl4_encode2(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads, int level) { return fdl4_encode3(W, target, ref, n, out, cap, threads, level, 0.0); }
FDL4_API size_t fdl4_encode(int W, const void *target, const void *ref, size_t n, void *out, size_t cap, int threads) { return fdl4_encode3(W, target, ref, n, out, cap, threads, 0, 0.0); }
/* Decode. W = 16 or 32: the width the caller's output buffer was sized for (0 = take it from the stream, for callers that checked it).
   Returns 0 = ok, 1 = not an fdl4 stream of a known version, 2 = value count / block size mismatch, 3 = width or index mismatch,
   4 = a block is damaged, 5 = a block decoded but its checksum does not match (damaged data, or the wrong reference).
   Safe on arbitrary input bytes: it does not read outside [in, in + inlen) or write outside the n output values. */
FDL4_API int fdl4_decode2(int W, const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads)
{
    Ctx C; const uint8_t *p = (const uint8_t *)in; uint64_t n64, b64;
    if (!p || inlen < HDR || memcmp(p, "FDL4", 4) || p[5] != (NL | NLF << 4) || p[6] > 1 || p[7]) return 1;
    memcpy(&n64, p + 8, 8); memcpy(&b64, p + 16, 8);
    if (n64 != n || !b64 || b64 > BLK || (n && b64 != (n < BLK ? n : BLK)) || (n && !out)) return 2;
    memset(&C, 0, sizeof(C)); C.W = p[4]; C.N = n; C.B = (size_t)b64; C.nblocks = (n + C.B - 1) / C.B; C.rf = (const uint8_t *)ref; C.back = (uint8_t *)out;
    C.idx = p[6] ? IDX1 : IDX0;
    if ((C.W != 16 && C.W != 32) || (W && W != C.W) || (inlen - HDR) / (size_t)C.idx < C.nblocks) return 3;
    C.in = p; C.inlen = inlen; C.index = (uint8_t *)p + HDR; C.decoding = 1;
    run(&C, nthreads(threads, C.nblocks));
    return C.err;
}
FDL4_API int fdl4_decode(const void *in, size_t inlen, const void *ref, void *out, size_t n, int threads) { return fdl4_decode2(0, in, inlen, ref, out, n, threads); }
FDL4_API uint64_t fdl4_hash64(const void *data, size_t len) { return hash64((const uint8_t *)data, len); }
/* ---- predicted references for checkpoint state (used by the Python package's checkpoint writer and reader) ----
   kind 0: out = (float)((double)ref * c)
   kind 1: ref multiplied `steps` times by (float)c, every product rounded to float
   kind 2: `steps` times x = (float)((double)x - c * (double)x); for a c that is a float value the product is exact in
           double, so the result does not depend on whether the compiler fuses the two operations; a NaN result
           (inf - inf, or a NaN going in) is stored as the one NaN 0x7FC00000, since machines differ in the bits they give
   then, with has_floor, values below `floor` are raised to it (a NaN stays a NaN).
   IEEE operations with a fixed order (a double intermediate, then one rounding to float; not every step is a single
   rounding), built with -ffp-contract=off, 4096 values at a time so the steps run in the cache: the same bits on
   every machine and for every split of the array into calls. Returns 0, or 1 for arguments that make no sense. */
FDL4_API int fdl4_predict(int kind, const void *ref, void *out, size_t n, double c, int steps, int has_floor, float floor)
{
    const float *restrict r = (const float *)ref; float *restrict o = (float *)out; const float cf = (float)c; size_t i, b, m; int s;
    const uint32_t qn = 0x7FC00000u; float canon;
    if (kind < 0 || kind > 2 || steps < 1 || (n && (!ref || !out))) return 1;
    memcpy(&canon, &qn, 4);
    for (b = 0; b < n; b += 4096) {
        m = n - b < 4096 ? n - b : 4096;
        if (kind == 0) for (i = 0; i < m; i++) o[b + i] = (float)((double)r[b + i] * c);
        else if (kind == 1) {
            for (i = 0; i < m; i++) o[b + i] = r[b + i] * cf;
            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = o[b + i] * cf;
        } else {
            for (i = 0; i < m; i++) o[b + i] = (float)((double)r[b + i] - c * (double)r[b + i]);
            for (s = 1; s < steps; s++) for (i = 0; i < m; i++) o[b + i] = (float)((double)o[b + i] - c * (double)o[b + i]);
            for (i = 0; i < m; i++) o[b + i] = o[b + i] != o[b + i] ? canon : o[b + i];   /* one NaN for all machines */
        }
        if (has_floor) for (i = 0; i < m; i++) o[b + i] = o[b + i] < floor ? floor : o[b + i];
    }
    return 0;
}
#if defined(PL_X86)
FDL4_API int fdl4_cpu_level(void) { return pl_cpu(); }       /* 1 = the AVX2 / BMI2 loops are in use */
#else
FDL4_API int fdl4_cpu_level(void) { return 0; }
#endif
/* release the working memory kept between calls (call it when a checkpoint has been written or read) */
FDL4_API void fdl4_trim(void) { Res *r, *n; res_lock(); r = res_pool; res_pool = NULL; res_unlock(); while (r) { n = r->next; res_free(r); r = n; } }

#ifdef FDL4_MAIN
#ifdef _WIN32
static double now(void) { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / (double)f.QuadPart; }
#define FSEEK _fseeki64
#define FTELL _ftelli64
#else
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
#define FSEEK fseeko
#define FTELL ftello
#endif
static uint8_t *slurp(const char *fn, size_t *n)
{
    FILE *f = fopen(fn, "rb"); uint8_t *b; long long sz;
    if (!f) return NULL;
    FSEEK(f, 0, SEEK_END); sz = FTELL(f); FSEEK(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)sz + 16); if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); b = NULL; }
    fclose(f); *n = (size_t)sz; return b;
}
static uint64_t code_hash(const uint8_t *p, size_t n)
{
    uint64_t h = 1469598103934665603ULL; size_t i;
    for (i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
int main(int argc, char **argv)
{
    size_t nb, rn = 0, n, cap, len = 0; int W, threads = 1, reps = 3, rep, level = 0; uint8_t *T, *R = NULL, *out, *back; double te = 1e9, td = 1e9, t0;
    if (argc < 4) { fprintf(stderr, "usage: fdl4 W target ref|- [threads] [reps] [level 0=fast 1=compact 2=turbo] [damaged-input trials]\n"); return 2; }
    { uint8_t kat[1000]; int i; for (i = 0; i < 1000; i++) kat[i] = (uint8_t)(i * 131 + 7);      /* known answer: the checksum must be the same on every machine */
      if (hash64(kat, 1000) != 0xe8cd8b73572c3842ULL || hash64(kat, 0) != 0xff078cf5247aa5ddULL || hash64(kat, 77) != 0x74c49c778fdb75fdULL) { printf("CHECKSUM SELF-CHECK FAILED %016llx %016llx %016llx\n", (unsigned long long)hash64(kat, 1000), (unsigned long long)hash64(kat, 0), (unsigned long long)hash64(kat, 77)); if (!getenv("FDL4_KAT")) return 3; } }
    W = atoi(argv[1]); T = slurp(argv[2], &nb); if (!T) return 1;
    if (strcmp(argv[3], "-")) { R = slurp(argv[3], &rn); if (!R || rn != nb) { fprintf(stderr, "bad reference\n"); return 1; } }
    if (argc > 4) threads = atoi(argv[4]);
    if (argc > 5) reps = atoi(argv[5]);
    if (argc > 6) level = atoi(argv[6]);
    n = nb / (size_t)(W / 8); cap = fdl4_bound(W, n); out = (uint8_t *)malloc(cap); back = (uint8_t *)malloc(nb + 16); memset(out, 1, cap); memset(back, 1, nb);
    for (rep = 0; rep < reps + 1; rep++) { t0 = now(); len = fdl4_encode2(W, T, R, n, out, cap, threads, level); t0 = now() - t0; if (rep && t0 < te) te = t0; if (!len) { printf("ENCODE FAILED\n"); return 3; } }
    for (rep = 0; rep < reps + 1; rep++) { t0 = now(); if (fdl4_decode2(W, out, len, R, back, n, threads)) { printf("DECODE FAILED\n"); return 3; } t0 = now() - t0; if (rep && t0 < td) td = t0; }
    if (memcmp(back, T, n * (size_t)(W / 8))) { printf("MISMATCH\n"); return 3; }
    printf("bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f threads=%d cpu=%d code_hash=%016llx BIT-EXACT\n",
           len, 100.0 * len / nb, nb / 1e6 / te, nb / 1e6 / td, threads, fdl4_cpu_level(),
           (unsigned long long)code_hash(out, len));
    if (argc > 7) {                 /* damaged-input test: every damaged copy must be rejected or decode to exactly the original */
        long trials = atol(argv[7]), t, rej = 0, same = 0, wrong = 0, codes[8] = { 0 }; uint64_t rs = 88172645463325252ULL;
#define RND() (rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17, rs)
        for (t = 0; t < trials; t++) {
            size_t l2 = len, k, nmut = 1 + (size_t)(RND() % 3), head = HDR + 96 < len ? HDR + 96 : len; uint8_t *cp; int rc;
            if (t % 8 == 7) l2 = (size_t)(RND() % len);                                      /* truncation */
            cp = (uint8_t *)malloc(l2 ? l2 : 1); memcpy(cp, out, l2);                        /* exact size, so a sanitizer sees any over-read */
            if (t % 8 != 7) for (k = 0; k < nmut; k++) { size_t pos = (size_t)(RND() % (t % 4 == 0 ? head : len)); cp[pos] ^= (uint8_t)(1 + RND() % 255); }
            memset(back, 0x5A, nb);
            rc = fdl4_decode2(W, cp, l2, R, back, n, threads); free(cp);
            if (rc) { rej++; codes[rc & 7]++; } else if (!memcmp(back, T, nb)) same++; else wrong++;
        }
        printf("damaged-input test: %ld trials, %ld rejected (codes 1..5: %ld %ld %ld %ld %ld), %ld harmless, %ld SILENTLY WRONG\n", trials, rej, codes[1], codes[2], codes[3], codes[4], codes[5], same, wrong);
        if (wrong) { fflush(stdout); return 4; }
    }
    fflush(stdout); free(T); free(R); free(out); free(back); fdl4_trim();        /* nothing may be left for a leak checker */
    return 0;
}
#endif
