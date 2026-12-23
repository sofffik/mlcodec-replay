/* The gradient stream, shared by the C library and the CUDA kernels (define HD first).
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0 (LICENSE.md).
 *
 * Values are float32 words; bfloat16 gradients are widened. A tensor may have a prediction from a few common vectors:
 * p = sum over r of U[row][r] * V[r][col], in this order, one rounding per operation. Then the coded number is the
 * distance of x from p in units in the last place, written in the same sign / exponent / mantissa form (delta()).
 * One value is: a code for the exponent field; for field 0 one flag bit (0: nothing more, 1: 32 raw bits of x follow);
 * a value whose exponent or trailing-zero symbol has no code (it was not in the sample) is written raw in the same way;
 * otherwise the sign, a code for the number of trailing zero mantissa bits, and the bits between the lowest set bit and
 * the leading one. So sums of bfloat16 values cost only the bits they use. If all values are bfloat16 (short form), there
 * is no trailing-zero code: the low 16 bits are known to be zero and the other mantissa bits follow as they are.
 * Rows and columns of a gradient differ in scale. So each PART of 256 values has a scale, the mean of its exponent fields, and
 * the code is for the distance of the exponent from it. A part of zeros has scale 0 and takes no more space.
 * A chunk holds CHUNK values and starts on a 32-bit word with its four scales. A chunk of zeros takes no space. Codes are
 * canonical Huffman codes, first bit in the lowest position. */
#define CHUNK 1024
#define PART 256
#define LE 11                  /* longest exponent code */
#define LT 8                   /* longest trailing-zero code */
#define NT 24
#define ZM 23                  /* symbol: the mantissa is zero */
#define NSYM (256 + NT)
#define WORST 1409             /* words of the largest possible chunk: its scales and 44 bits per value */
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

/* Checksum of an array of words: the sum of x[i] * key(i) mod 2^64, so parts add up in any order. A change of one word is
 * always found, random other damage with probability about 1 - 2^-32. Never found: an exchange of the words at two places with
 * the same key. Below 2^32 every place has exactly one such partner, because of the | 1. A new format version should use
 * 2 * mix(i) + 1 instead. Not a protection from forgery. */
HD u32 key(u64 i) {
    u32 k = (u32)i ^ (u32)(i >> 32) * 0x9e3779b1u;
    k = (k ^ k >> 16) * 0x85ebca6bu;
    k = (k ^ k >> 13) * 0xc2b2ae35u;
    return (k ^ k >> 16) | 1u;
}

/* The prediction as a word, rounded to bfloat16 so that the distance keeps the trailing zeros of x. Not finite or -0: +0. */
HD u32 settle(u32 b) {
    b = (b + 0x7fffu + (b >> 16 & 1u)) & 0xffff0000u;
    return (b & 0x7f800000u) == 0x7f800000u || !(b << 1) ? 0u : b;
}

HD long long ordered(u32 x) { return x >> 31 ? -(long long)(x & 0x7fffffffu) : (long long)x; }

/* x as its distance from p. *raw: the distance does not fit, store x itself. */
HD u32 delta(u32 x, u32 p, int *raw) {
    *raw = 0;
    if (x == p) return 0;
    if (x == 0x80000000u) { *raw = 1; return x; }
    long long d = ordered(x) - ordered(p);
    u32 s = d < 0;
    u64 a = s ? (u64)-d : (u64)d;
    int n = 64 - CLZ64(a);
    if (n <= 24) return s << 31 | (u32)n << 23 | ((u32)(a << (24 - n)) & 0x7fffffu);
    if (a & ((1ull << (n - 24)) - 1)) { *raw = 1; return x; }
    return s << 31 | (u32)n << 23 | ((u32)(a >> (n - 24)) & 0x7fffffu);
}
HD u32 undelta(u32 z, u32 p) {
    int n = z >> 23 & 255;
    u64 a = 0x800000u | (z & 0x7fffffu);
    if (!n) return p;
    a = n <= 24 ? a >> (24 - n) : n < 40 ? a << (n - 24) : 0;
    long long o = ordered(p) + (z >> 31 ? -(long long)a : (long long)a);
    return o < 0 ? 0x80000000u | (u32)-o : (u32)o;
}

/* The trailing-zero symbol. A distance below 2^24 has zeros by construction, which are not counted. */
HD int spare(u32 e, int pred) { return pred && e < 24 ? 24 - (int)e : 0; }
HD int zeros(u32 z, int pred) {
    u32 m = z & 0x7fffffu;
    return m ? CTZ32(m) - spare(z >> 23 & 255, pred) : ZM;
}

/* Short form: mantissa bits that are zero in every value (a distance is a multiple of 2^16). */
HD int fixed(u32 e, int pred) { return !pred ? 16 : e < 17 ? 23 : 40 - (int)e; }

/* The scale of a part, from the sum and the number of its nonzero exponent fields. some: it has a value that is not zero. */
HD u32 scale_of(u32 sum, u32 count, int some) { return count ? (2 * sum + count) / (2 * count) : some ? 255u : 0u; }
/* The symbol of an exponent field, or -1. */
HD int symbol(u32 e, u32 scale) {
    int k = (int)e - (int)scale + 128;
    return !e ? 0 : k < 1 || k > 255 ? -1 : k;
}

/* table entries: code | length << 16. k: symbol of z */
HD int is_raw(u32 z, int k, int raw, int pred, int brief, const u32 *t) {
    return raw || k < 0 || (k ? !t[k] || (!brief && !t[256 + zeros(z, pred)]) : z != 0);
}
HD int value_bits(u32 z, u32 scale, int raw, int pred, int brief, const u32 *t) {
    u32 e = z >> 23 & 255, m = z & 0x7fffffu;
    int k = symbol(e, scale);
    if (is_raw(z, k, raw, pred, brief, t)) return (int)(t[0] >> 16) + 33;
    if (!k) return (int)(t[0] >> 16) + 1;
    if (brief) return (int)(t[k] >> 16) + 1 + 23 - fixed(e, pred);
    return (int)(t[k] >> 16) + 1 + (int)(t[256 + zeros(z, pred)] >> 16) + (m ? 22 - CTZ32(m) : 0);
}

/* The bits of one value, at most 44, and their number. x: the value itself, z: x or its distance from the prediction. */
HD int value_code(u32 z, u32 x, u32 scale, int raw, int pred, int brief, const u32 *t, u64 *out) {
    u32 e = z >> 23 & 255, m = z & 0x7fffffu;
    int k = symbol(e, scale);
    raw = is_raw(z, k, raw, pred, brief, t);
    if (raw || !k) {
        int n = t[0] >> 16;
        u64 v = (t[0] & 0xffff) | (u32)raw << n++;
        *out = raw ? v | (u64)x << n : v;
        return raw ? n + 32 : n;
    }
    int n = t[k] >> 16;
    u64 v = (t[k] & 0xffff) | (z >> 31) << n++;
    if (brief) {
        int low = fixed(e, pred);
        *out = low < 23 ? v | (u64)(m >> low) << n : v;
        return n + 23 - low;
    }
    u32 c = t[256 + zeros(z, pred)];
    v |= (u64)(c & 0xffff) << n;
    n += (int)(c >> 16);
    if (m) { int tz = CTZ32(m); if (tz < 22) { v |= (u64)(m >> (tz + 1)) << n; n += 22 - tz; } }
    *out = v;
    return n;
}

typedef struct { u64 acc; int have; u32 *to; } Writer;
HD void put(Writer *w, u32 v, int k) {
    w->acc |= (u64)v << w->have;
    w->have += k;
    if (w->have >= 32) { *w->to++ = (u32)w->acc; w->acc >>= 32; w->have -= 32; }
}
HD void put_value(Writer *w, u32 z, u32 x, u32 scale, int raw, int pred, int brief, const u32 *t) {
    u64 v;
    int n = value_code(z, x, scale, raw, pred, brief, t, &v);
    put(w, (u32)v, n < 32 ? n : 32);
    if (n > 32) put(w, (u32)(v >> 32), n - 32);
}

/* Reading. Past the end the stream continues with zeros; the caller compares the position with the chunk's length.
   Lookup entries: symbol | length << 8, first 2^LE for exponents, then 2^LT for trailing zeros. */
typedef struct { const u32 *from; int pos, end, have; u64 acc; } Reader;
HD void need(Reader *r, int k) {
    if (r->have < k) { r->acc |= (u64)(r->pos < r->end ? r->from[r->pos] : 0u) << r->have; r->pos++; r->have += 32; }
}
HD u32 take(Reader *r, int k) {
    u32 v = (u32)(r->acc & ((1ull << k) - 1));
    r->acc >>= k;
    r->have -= k;
    return v;
}
HD u32 get_value(Reader *r, u32 scale, int *raw, int pred, int brief, const u32 *d) {
    *raw = 0;
    need(r, 32);
    u32 k = d[r->acc & ((1 << LE) - 1)], e = k & 255;
    take(r, k >> 8);
    if (!e) {
        if (!take(r, 1)) return 0;
        need(r, 32);
        *raw = 1;
        return take(r, 32);
    }
    e = (e + scale - 128) & 255;                            /* in range in undamaged data */
    u32 s = take(r, 1);
    if (brief) { int low = fixed(e, pred); return s << 31 | e << 23 | (low < 0 ? 0 : take(r, 23 - low) << low); }
    k = d[(1 << LE) + (r->acc & ((1 << LT) - 1))];
    take(r, k >> 8);
    u32 z = s << 31 | e << 23;
    if ((k & 255) == ZM) return z;
    int tz = (int)(k & 255) + spare(e, pred);
    if (tz > 22) return z;                                  /* only in damaged data */
    int n = 22 - tz;
    need(r, n);
    return z | (take(r, n) << 1 | 1) << tz;
}
