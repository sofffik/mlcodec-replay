/* Reader and writer of the gradient stream (format: mlcodec_replay/_gpu/codec.h) for any CPU, and its Huffman tables.
 * Included by replay.c, so that the prediction is compiled with the same rules: no contraction, fixed order.
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md). */
#define HD static inline
#define CLZ64(x) __builtin_clzll(x)
#define CTZ32(x) __builtin_ctz(x)
#include "../mlcodec_replay/_gpu/codec.h"

/* A tensor: n values of width 2 (coded in the short form) or 4 in rows of cols. rank vectors: U[row * rank + r], V[r * cols + col] (bfloat16). */
typedef struct { u64 n, cols; int width, rank; const u16 *U, *V; } Shape;

static inline float wide(u16 h) { u32 b = (u32)h << 16; float x; memcpy(&x, &b, 4); return x; }

BODY void predict_(const Shape *s, u64 at, int count, u32 *restrict p)
{
    float t[CHUNK];
    while (count) {
        u64 row = at / s->cols, col = at % s->cols;
        int m = s->cols - col < (u64)count ? (int)(s->cols - col) : count;
        for (int j = 0; j < m; j++) t[j] = 0.0f;
        for (int r = 0; r < s->rank; r++) {
            const float u = wide(s->U[row * s->rank + r]);
            const u16 *restrict v = s->V + r * s->cols + col;
            for (int j = 0; j < m; j++) t[j] += u * wide(v[j]);
        }
        for (int j = 0; j < m; j++) { u32 b; memcpy(&b, t + j, 4); p[j] = settle(b); }
        p += m; at += m; count -= m;
    }
}

static void predict(const Shape *s, u64 at, int count, u32 *restrict p)
{
    const Mode old = plain_mode();
    predict_(s, at, count, p);
    set_mode(old);
}

/* One chunk: values y and coded words z. Returns 0 if all of them are zero. */
static int load(const Shape *s, const void *x, u64 at, int count, u32 *restrict y, u32 *restrict z, unsigned char *restrict raw)
{
    u32 any = 0;
    if (s->width == 2) for (int j = 0; j < count; j++) y[j] = (u32)((const u16 *)x)[at + j] << 16;
    else memcpy(y, (const u32 *)x + at, 4 * (size_t)count);
    if (s->rank) {
        u32 p[CHUNK];
        predict(s, at, count, p);
        for (int j = 0; j < count; j++) { int r; z[j] = delta(y[j], p[j], &r); raw[j] = (unsigned char)r; any |= z[j] | (u32)r; }
    } else {
        for (int j = 0; j < count; j++) any |= z[j] = y[j];
        memset(raw, 0, count);
    }
    return any != 0;
}

/* The scale of every part of a chunk. */
static void measure(const u32 *restrict z, const unsigned char *restrict raw, int count, u32 *scale)
{
    for (int q = 0; q < CHUNK / PART; q++) {
        u32 sum = 0, used = 0, some = 0;
        for (int j = q * PART; j < count && j < (q + 1) * PART; j++) {
            u32 e = raw[j] ? 0 : z[j] >> 23 & 255;
            sum += e; used += e != 0; some |= z[j] | raw[j];
        }
        scale[q] = scale_of(sum, used, some != 0);
    }
}

#define SHAPE const Shape s = {n, cols ? cols : n, width, rank, U, V}
#define ARGS const void *x, u64 n, u64 cols, int width, int rank, const u16 *U, const u16 *V

/* Symbol counts of every step-th chunk of [c0, c1). */
API void mls_count(ARGS, u64 c0, u64 c1, u64 step, u32 *hist)
{
    SHAPE;
    u32 y[CHUNK], z[CHUNK]; unsigned char raw[CHUNK];
    for (u64 c = c0; c < c1; c += step) {
        int m = n - c * CHUNK < CHUNK ? (int)(n - c * CHUNK) : CHUNK;
        if (!load(&s, x, c * CHUNK, m, y, z, raw)) continue;
        u32 scale[CHUNK / PART];
        measure(z, raw, m, scale);
        for (int j = 0; j < m; j++) {
            if (!scale[j / PART]) { j += PART - 1; continue; }
            int k = raw[j] ? 0 : symbol(z[j] >> 23 & 255, scale[j / PART]);
            hist[k > 0 ? k : 0]++;
            if (k > 0) hist[256 + zeros(z[j], rank != 0)]++;
        }
    }
}

/* Encode chunks [c0, c1). out has WORST words per chunk. words: length of every chunk. Returns the words written. */
API u64 mls_encode(ARGS, u64 c0, u64 c1, const u32 *table, u16 *words, u32 *out)
{
    SHAPE;
    u32 y[CHUNK], z[CHUNK]; unsigned char raw[CHUNK]; u32 *at = out;
    for (u64 c = c0; c < c1; c++) {
        int m = n - c * CHUNK < CHUNK ? (int)(n - c * CHUNK) : CHUNK;
        words[c] = 0;
        if (!load(&s, x, c * CHUNK, m, y, z, raw)) continue;
        Writer w = {0, 0, at};
        u32 scale[CHUNK / PART];
        measure(z, raw, m, scale);
        put(&w, scale[0] | scale[1] << 8 | scale[2] << 16 | scale[3] << 24, 32);
        for (int q = 0; q * PART < m; q++)
            for (int j = q * PART; scale[q] && j < m && j < (q + 1) * PART; j++)
                put_value(&w, z[j], y[j], scale[q], raw[j], rank != 0, width == 2, table);
        if (w.have) *w.to++ = (u32)w.acc;
        words[c] = (u16)(w.to - at);
        at = w.to;
    }
    return (u64)(at - out);
}

/* Decode chunks [c0, c1) of a stream of total words. ends: running sums of words. Returns 0, or 1 for damaged data. */
API int mls_decode(void *x, u64 n, u64 cols, int width, int rank, const u16 *U, const u16 *V,
                   u64 c0, u64 c1, const u32 *lookup, const u16 *words, const u64 *ends, const u32 *in, u64 total)
{
    SHAPE;
    for (u64 c = c0; c < c1; c++) {
        u64 at = c * CHUNK;
        int m = n - at < CHUNK ? (int)(n - at) : CHUNK;
        u32 p[CHUNK], v[CHUNK];
        if (ends[c] > total || words[c] > ends[c]) return 1;
        if (rank) predict(&s, at, m, p); else memset(p, 0, sizeof p);
        if (!words[c]) memcpy(v, p, 4 * (size_t)m);
        else {
            Reader r = {in + ends[c] - words[c], 0, words[c], 0, 0};
            need(&r, 32);
            u32 scales = take(&r, 32);
            for (int j = 0; j < m; j++) {
                u32 scale = scales >> 8 * (j / PART) & 255;
                if (!scale) { v[j] = p[j]; continue; }      /* p is 0 without vectors */
                int raw; u32 z = get_value(&r, scale, &raw, rank != 0, width == 2, lookup);
                v[j] = raw || !rank ? z : undelta(z, p[j]);
            }
            if (r.pos - r.have / 32 != r.end) return 1;
        }
        if (width == 4) memcpy((u32 *)x + at, v, 4 * (size_t)m);
        else {
            u32 low = 0;
            for (int j = 0; j < m; j++) { low |= v[j]; ((u16 *)x)[at + j] = (u16)(v[j] >> 16); }
            if (low & 0xffff) return 1;
        }
    }
    return 0;
}

/* The checksum over positions [i0, i1), so parts can be added. width 2: widened words. */
API u64 mls_hash(const void *x, u64 i0, u64 i1, int width)
{
    u64 s = 0;
    if (width == 2) for (u64 i = i0; i < i1; i++) s += (u64)((u32)((const u16 *)x)[i] << 16) * key(i);
    else for (u64 i = i0; i < i1; i++) s += (u64)((const u32 *)x)[i] * key(i);
    return s;
}

/* Code lengths of at most limit bits for the symbols that occur and for two symbols that are always there. 0: no code. */
static void lengths(const u32 *all, int symbols, int limit, int always, unsigned char *out)
{
    u32 count[256];
    int name[256], k = 0;
    unsigned char len[256];
    memset(out, 0, symbols);
    for (int i = 0; i < symbols; i++) if (all[i] || i == always || i == 1) { count[k] = all[i]; name[k++] = i; }
    u64 c[256], w[511];
    int id[256], up[511], depth[511];
    for (int i = 0; i < k; i++) c[i] = (u64)count[i] * 64 + 1;
    for (;;) {
        for (int i = 0; i < k; i++) { int j = i; for (; j && c[id[j - 1]] > c[i]; j--) id[j] = id[j - 1]; id[j] = i; }
        for (int i = 0; i < k; i++) w[i] = c[id[i]];
        int a = 0, b = k, e = k, max = 0;
        for (; e < 2 * k - 1; e++) {
            int p[2];
            for (int q = 0; q < 2; q++) p[q] = a < k && (b == e || w[a] <= w[b]) ? a++ : b++;
            w[e] = w[p[0]] + w[p[1]];
            up[p[0]] = up[p[1]] = e;
        }
        depth[2 * k - 2] = 0;
        for (int i = 2 * k - 3; i >= 0; i--) {
            depth[i] = depth[up[i]] + 1;
            if (i < k) { len[id[i]] = (unsigned char)(depth[i] > 255 ? 255 : depth[i]); if (depth[i] > max) max = depth[i]; }
        }
        if (max <= limit) break;
        for (int i = 0; i < k; i++) c[i] = (c[i] >> 1) + (w[2 * k - 2] >> (limit + 3)) + 1;
    }
    for (int i = 0; i < k; i++) out[name[i]] = len[i];
}

/* Canonical codes with reversed bits. enc: code | length << 16. dec: symbol | length << 8. 0: not a complete code. */
static int make_codes(const unsigned char *len, int k, int limit, u32 *enc, u32 *dec)
{
    u32 code = 0, filled = 0;
    for (int s = 0; s < k; s++) { if (len[s] > limit) return 0; if (enc) enc[s] = 0; }
    for (int n = 1; n <= limit; n++, code <<= 1)
        for (int s = 0; s < k; s++) if (len[s] == n) {
            u32 r = 0;
            for (int i = 0; i < n; i++) r |= (code >> i & 1) << (n - 1 - i);
            if (enc) enc[s] = r | (u32)n << 16;
            filled += 1u << (limit - n);
            if (filled > 1u << limit) return 0;
            if (dec) for (u32 j = r; j < 1u << limit; j += 1u << n) dec[j] = (u32)s | (u32)n << 8;
            code++;
        }
    return filled == 1u << limit;
}

/* hist given: build len from it. enc and dec may be NULL. Returns 0, or 1 if the lengths are not two complete codes. */
API int mls_tables(const u32 *hist, int tensors, unsigned char *len, u32 *enc, u32 *dec)
{
    for (int t = 0; t < tensors; t++) {
        unsigned char *l = len + (size_t)NSYM * t;
        u32 *e = enc ? enc + (size_t)NSYM * t : 0, *d = dec ? dec + (size_t)((1 << LE) + (1 << LT)) * t : 0;
        if (hist) { lengths(hist + (size_t)NSYM * t, 256, LE, 0, l); lengths(hist + (size_t)NSYM * t + 256, NT, LT, ZM, l + 256); }
        if (!make_codes(l, 256, LE, e, d) || !l[0] || !make_codes(l + 256, NT, LT, e ? e + 256 : 0, d ? d + (1 << LE) : 0)) return 1;
    }
    return 0;
}

/* out = A B, or A' B with turned. A: n x m, B has k columns. On the calling thread alone: the callers already run side by
 * side, and the threads of a BLAS library would only stand in their way. */
API void mls_matmul(const float *restrict A, u64 n, u64 m, const float *restrict B, u64 k, int turned, float *restrict out)
{
    memset(out, 0, sizeof(float) * (turned ? m : n) * k);
    for (u64 i = 0; i < n; i++) for (u64 j = 0; j < m; j++) {
        const float a = A[i * m + j], *restrict b = B + (turned ? i : j) * k;
        float *restrict to = out + (turned ? j : i) * k;
        for (u64 r = 0; r < k; r++) to[r] += a * b[r];
    }
}
