/* Recording and restoring one AdamW step on the GPU. Compiled at run time with contraction off, so results have the bits of src_c.
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
 *
 * All tensors go through one launch: block or thread c works on chunk c, owner[c] is its tensor. The passes of recording
 * read consecutive values with the threads of a warp. Decoding is serial per chunk, one thread each. */
#define HD __device__ __forceinline__
#define CLZ64(x) __clzll(x)
#define CTZ32(x) (__ffs(x) - 1)
#include "codec.h"
#define SPAN 4                 /* chunks per block in sums() */

typedef struct {
    const float *w, *m, *v;
    const u32 *g;              /* 0: no gradient, the tensor does not change */
    const u16 *U, *V;
    u64 n, cols, first;        /* first: number of the tensor's first chunk */
    u32 rank, form, group, every;
    float factor;
    u32 pad;
} Tensor;                      /* form 2: values are bfloat16, 3: bfloat16 times factor, 4: any */

HD u32 bits(float x) { return __float_as_uint(x); }
HD float real(u32 x) { return __uint_as_float(x); }
HD float canon(float x) { return x == x ? x : real(0x7fc00000u); }

/* The recipes adamw_fused (kind 0) and adamw_fused32 (kind 1) of src_c/replay.c. */
HD void update(int kind, float &w, float &m, float &v, float g, const double *s) {
    if (kind == 0) {
        double p = w, d = g;
        float bc = (float)s[6], ss = (float)s[7];
        float p1 = (float)(p - s[0] * p), m1 = (float)fma(s[1], (double)m, s[2] * d);
        float v1 = (float)fma(s[3], (double)v, (s[4] * d) * d);
        float den = (float)((double)(sqrtf(v1) / bc) + s[5]);
        w = canon(p1 - (ss * m1) / den); m = canon(m1); v = canon(v1);
    } else {
        float lw = (float)s[0], b1 = (float)s[1], c1 = (float)s[2], b2 = (float)s[3], c2 = (float)s[4], eps = (float)s[5];
        float bc = (float)s[6], ss = (float)s[7];
        float p1 = fmaf(-lw, w, w), m1 = fmaf(b1, m, c1 * g), v1 = fmaf(b2, v, c2 * (g * g));
        float den = sqrtf(v1) / bc + eps;
        w = canon(p1 - (ss * m1) / den); m = canon(m1); v = canon(v1);
    }
}

/* The coded word of a gradient value. *bad: the tensor does not have the assumed form. */
HD u32 word(const Tensor &t, u32 x, u32 *bad) {
    if (t.form == 4) return x;
    if (t.form == 2) { *bad |= x & 0xffffu; return x; }
    u32 b = bits(real(x) / t.factor);
    b = (b + 0x7fffu + (b >> 16 & 1u)) & 0xffff0000u;
    *bad |= bits(real(b) * t.factor) ^ x;
    return b;
}
HD u32 guess(const Tensor &t, u64 row, u64 col) {
    float p = 0.0f;
    for (u32 r = 0; r < t.rank; r++) p += real((u32)t.U[row * t.rank + r] << 16) * real((u32)t.V[r * t.cols + col] << 16);
    return settle(bits(p));
}
HD u64 total(u64 x) {
    for (int k = 16; k; k >>= 1) {
        u32 lo = __shfl_xor_sync(0xffffffffu, (u32)x, k), hi = __shfl_xor_sync(0xffffffffu, (u32)(x >> 32), k);
        x += (u64)hi << 32 | lo;
    }
    return x;
}
#define LAST_LANE ((threadIdx.x & 31) == 0)

/* One pass before the update. out[tensor][8]: checksums of w, m, v now and after the predicted update, checksum of the
 * gradient words, wrong form. words: length of every chunk for the given code table. scales: of its four parts, a byte
 * each. hist: symbols of sampled chunks. Needs blocks of PART threads: pass q of a block is part q. */
extern "C" __global__ void scan(const Tensor *tensors, const u32 *owner, const double *scalars, const u32 *table, u32 chunks,
                                int kind, u32 *words, u32 *scales, u32 *hist, u64 *out) {
    __shared__ u32 length, wrong, part[CHUNK / PART];
    u32 c = blockIdx.x;
    if (c >= chunks) return;
    u32 id = owner[c];
    const Tensor t = tensors[id];
    u64 at = (c - t.first) * CHUNK, a[7] = {0};
    u32 used = 0, bad = 0, z[CHUNK / PART] = {0}, raw = 0;
    if (!threadIdx.x) { length = 0; wrong = 0; for (int q = 0; q < CHUNK / PART; q++) part[q] = 0; }
    __syncthreads();
    double sc[8];
    for (int k = 0; k < 8; k++) sc[k] = scalars[t.group * 8 + k];
    const u32 *tab = table + (size_t)NSYM * id;
    const int brief = t.form != 4, pred = t.rank != 0, sample = (c - t.first) % t.every == 0;
    for (int q = 0; q < CHUNK / PART; q++) {
        u64 i = at + q * PART + threadIdx.x;
        u32 e = 0;
        if (i < t.n) {
            float w = t.w[i], m = t.m[i], v = t.v[i];
            u64 k = key(i);
            a[0] += bits(w) * k; a[1] += bits(m) * k; a[2] += bits(v) * k;
            if (t.g) {
                u32 x = t.g[i], y = word(t, x, &bad);
                int r = 0;
                update(kind, w, m, v, real(x), sc);
                a[3] += bits(w) * k; a[4] += bits(m) * k; a[5] += bits(v) * k; a[6] += y * k;
                z[q] = pred ? delta(y, guess(t, i / t.cols, i % t.cols), &r) : y;
                raw |= (u32)r << q;
                e = r ? 0 : z[q] >> 23 & 255;
            }
        }
        if (t.g) {                                          /* sum of fields | their number << 16 | warps with a value << 25 */
            u32 s = e | (u32)(e != 0) << 16;
            for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
            int some = __any_sync(0xffffffffu, z[q] | (raw >> q & 1));
            if (LAST_LANE) atomicAdd(part + q, s | (u32)(some != 0) << 25);
        }
    }
    int sums = t.g ? 7 : 3;
    for (int k = 0; k < sums; k++) { u64 s = total(a[k]); if (LAST_LANE) atomicAdd(out + 8 * id + k, s); }
    if (bad) wrong = 1;
    __syncthreads();
    u32 all = 0;
    if (t.g) for (int q = 0; q < CHUNK / PART; q++) {
        u32 scale = scale_of(part[q] & 0xffff, part[q] >> 16 & 511, part[q] >> 25 != 0);
        all |= scale << 8 * q;
        if (!scale || at + q * PART + threadIdx.x >= t.n) continue;
        int r = raw >> q & 1;
        used += value_bits(z[q], scale, r, pred, brief, tab);
        if (sample) {
            int k = r ? 0 : symbol(z[q] >> 23 & 255, scale);
            atomicAdd(hist + NSYM * id + (k > 0 ? k : 0), 1);
            if (k > 0) atomicAdd(hist + NSYM * id + 256 + zeros(z[q], pred), 1);
        }
    }
    atomicAdd(&length, used);
    __syncthreads();
    if (!threadIdx.x) {
        words[c] = all ? (length + 32 + 31) / 32 : 0;
        scales[c] = all;
        if (wrong) atomicAdd(out + 8 * id + 7, 1ull);
    }
}

/* Checksums of the state, out[tensor][3]. */
extern "C" __global__ void sums(const Tensor *tensors, const u32 *owner, u32 chunks, u64 *out) {
    u32 c = blockIdx.x * SPAN;
    u64 a[3] = {0};
    for (int s = 0; s < SPAN && c < chunks; s++, c++) {
        u32 id = owner[c];
        const Tensor t = tensors[id];
        u64 at = (c - t.first) * CHUNK;
        for (u64 i = at + threadIdx.x; i < t.n && i < at + CHUNK; i += blockDim.x) {
            u64 q = key(i);
            a[0] += bits(t.w[i]) * q; a[1] += bits(t.m[i]) * q; a[2] += bits(t.v[i]) * q;
        }
        if (s + 1 == SPAN || c + 1 == chunks || owner[c + 1] != id)
            for (int k = 0; k < 3; k++) { u64 x = total(a[k]); if (LAST_LANE) atomicAdd(out + 3 * id + k, x); a[k] = 0; }
    }
}

/* Write every chunk at its place. ends: running sums of words. A block of PART threads puts the bits of a chunk together
 * in shared memory and copies them in one piece: small caches cannot hold a place of its own for every thread. */
extern "C" __global__ void encode(const Tensor *tensors, const u32 *owner, const u32 *table, u32 chunks,
                                  const u32 *words, const u32 *scales, const long long *ends, u32 *out) {
    __shared__ u32 text[WORST], warps[PART / 32];
    u32 c = blockIdx.x, me = threadIdx.x;
    if (c >= chunks || !words[c]) return;
    u32 id = owner[c], size = words[c], all = scales[c], bad = 0;
    const Tensor t = tensors[id];
    const u32 *tab = table + (size_t)NSYM * id;
    const int brief = t.form != 4, pred = t.rank != 0;
    u64 at = (c - t.first) * CHUNK;
    for (u32 k = me; k < size; k += PART) text[k] = 0;
    __syncthreads();
    if (!me) text[0] = all;
    u32 base = 32;
    for (int q = 0; q < CHUNK / PART; q++) {
        u64 i = at + q * PART + me, v = 0;
        u32 scale = all >> 8 * q & 255, n = 0;
        if (scale && i < t.n) {
            int raw = 0;
            u32 y = word(t, t.g[i], &bad), z = pred ? delta(y, guess(t, i / t.cols, i % t.cols), &raw) : y;
            n = value_code(z, y, scale, raw, pred, brief, tab, &v);
        }
        u32 to = n;                                         /* bits up to and including this value */
        for (int k = 1; k < 32; k <<= 1) { u32 x = __shfl_up_sync(0xffffffffu, to, k); if ((me & 31) >= k) to += x; }
        __syncthreads();
        if ((me & 31) == 31) warps[me >> 5] = to;
        __syncthreads();
        to += base - n;
        for (u32 k = 0; k < PART / 32; k++) { if (k < me >> 5) to += warps[k]; base += warps[k]; }
        if (n) {
            u32 shift = to & 31, *p = text + (to >> 5);
            u64 low = v << shift;
            atomicOr(p, (u32)low);
            if (shift + n > 32) atomicOr(p + 1, (u32)(low >> 32));
            if (shift + n > 64) atomicOr(p + 2, (u32)(v >> (64 - shift)));
        }
        __syncthreads();
    }
    u32 *to = out + ends[c] - size;
    for (u32 k = me; k < size; k += PART) to[k] = text[k];
}

/* One recorded step forward, in place. Tensor: g is the plain gradient for form 5 or 0, every 0: not in this step, first
 * chunks of all tensors as in recording. in: the coded words of all tensors, ends: running sums of words, lookup: a table
 * per tensor. The arrays of the state are padded to whole chunks. out[tensor][8]: checksums of w, m, v and of the gradient words, damaged chunks, values
 * of w, m and v that are not finite. One thread per chunk. */
#define LOOKUP ((1 << LE) + (1 << LT))
#define UNIT 8
extern "C" __global__ void restore(const Tensor *tensors, const u32 *owner, const double *scalars, const u32 *lookup, u32 chunks,
                                   int kind, const u32 *words, const long long *ends, const u32 *in, u64 *out) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    u32 id = owner[c];
    const Tensor t = tensors[id];
    if (!t.every) return;
    const u32 *tab = lookup + (size_t)LOOKUP * id;
    const int plain = t.form == 5, brief = t.form < 4, pred = t.rank != 0;
    u64 at = (c - t.first) * CHUNK, row = 0, col = 0, a[4] = {0}, odd[3] = {0};
    if (pred) { row = at / t.cols; col = at % t.cols; }
    int count = t.n - at < CHUNK ? (int)(t.n - at) : CHUNK;
    u32 size = words[c], scales = 0, low = 0;
    double sc[8];
    for (int k = 0; k < 8; k++) sc[k] = scalars[t.group * 8 + k];
    Reader r = {in + ends[c] - size, 0, (int)size, 0, 0};
    if (size) { need(&r, 32); scales = take(&r, 32); }
    float *S[3] = {(float *)t.w + at, (float *)t.m + at, (float *)t.v + at};
    for (int j = 0; j < count; j += UNIT) {                 /* whole 32-byte sectors, or small caches read each one twice */
        __align__(16) float x[3][UNIT];
        for (int s = 0; s < 3; s++) {
            float4 lo = *(float4 *)(S[s] + j), hi = *(float4 *)(S[s] + j + 4);
            *(float4 *)x[s] = lo; *(float4 *)(x[s] + 4) = hi;
        }
        u32 scale = scales >> 8 * (j / PART) & 255;
        #pragma unroll
        for (int k = 0; k < UNIT; k++) {
            if (j + k >= count) break;
            u64 i = at + j + k;
            u32 y = plain ? t.g[i] : 0;
            if (!plain) {
                u32 p = pred ? guess(t, row, col) : 0;
                y = p;
                if (scale) {
                    int raw;
                    u32 z = get_value(&r, scale, &raw, pred, brief, tab);
                    y = raw || !pred ? z : undelta(z, p);
                }
                if (pred && ++col == t.cols) { col = 0; row++; }
                if (brief) low |= y;
            }
            update(kind, x[0][k], x[1][k], x[2][k], t.form == 3 ? real(y) * t.factor : real(y), sc);
            u64 q = key(i);
            a[0] += bits(x[0][k]) * q; a[1] += bits(x[1][k]) * q; a[2] += bits(x[2][k]) * q; a[3] += y * q;
            for (int s = 0; s < 3; s++) odd[s] += !isfinite(x[s][k]);
        }
        for (int s = 0; s < 3; s++) { *(float4 *)(S[s] + j) = *(float4 *)x[s]; *(float4 *)(S[s] + j + 4) = *(float4 *)(x[s] + 4); }
    }
    for (int k = 0; k < 4; k++) atomicAdd(out + 8 * id + k, a[k]);
    if ((size && r.pos - r.have / 32 != r.end) || (low & 0xffff)) atomicAdd(out + 8 * id + 4, 1ull);
    for (int s = 0; s < 3; s++) if (odd[s]) atomicAdd(out + 8 * id + 5 + s, odd[s]);
}
