/* Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
/* fdl4 block coder, instantiated twice (FD_W = 16 and 32). Included by fdl4.c only.
 * Block modes:  0 = DELTA, rANS (compact)     1 = SINGLE, rANS (compact)
 *               2 = DELTA, prefix codes (fast) 3 = SINGLE, prefix codes (fast)
 * Fast modes: length-limited prefix code per class, code and raw bits of a value written together into one of NLF independent
 * bit streams (value i goes to stream i mod NLF), so decoding is one pass with NLF values in flight and no multiplication. */
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define FN(name) CAT(name, FD_W)
#if FD_W == 16
#define UT uint16_t
#define ST int16_t
#define MAGMASK 0x7FFFu
#define ESHIFT 7
#define RAWB 1
#else
#define UT uint32_t
#define ST int32_t
#define MAGMASK 0x7FFFFFFFu
#define ESHIFT 23
#define RAWB 3
#endif
#define EF(u) (((u) >> ESHIFT) & 0xFF)
#define SK (FD_W - 9)                     /* SINGLE: mantissa bits; raw field = SK + 1 bits (mantissa, sign) */

static inline uint32_t FN(rd)(const uint8_t *p, size_t i) { UT v; memcpy(&v, p + sizeof(UT) * i, sizeof(UT)); return v; }
static inline void FN(wr)(uint8_t *p, size_t i, uint32_t x) { UT v = (UT)x; memcpy(p + sizeof(UT) * i, &v, sizeof(UT)); }
/* sign-magnitude float bits <-> ordered whole number; written as a multiplication by the sign bit so that no branch can be generated */
static inline int64_t FN(ordv)(uint32_t u) { uint32_t v = u ^ (((u >> (FD_W - 1)) & 1u) * MAGMASK); return (int64_t)(ST)(UT)v; }
static inline uint32_t FN(unord)(int64_t o) { uint32_t v = (uint32_t)(UT)(ST)o; return (uint32_t)(UT)(v ^ (((v >> (FD_W - 1)) & 1u) * MAGMASK)); }

/* ---- fast profile: emit / read one block with prefix codes ---- */
static size_t FN(emit_fast)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out, size_t o, const uint8_t *map, int delta)
{
    size_t i, pos[NLF]; uint64_t acc[NLF]; unsigned nb[NLF]; int q; uint8_t *restrict ln[NLF]; const uint8_t *restrict sym = S->sym, *restrict cx = S->cx; const uint16_t (*restrict hc)[NS] = (const uint16_t (*)[NS])S->hc;
    for (q = 0; q < NLF; q++) { pos[q] = 0; acc[q] = 0; nb[q] = 0; ln[q] = S->lane[q]; }
#pragma clang loop vectorize(disable) interleave(disable)
    for (i = 0; i < n; i++) {
        unsigned L = delta ? sym[i] : EF(FN(rd)(T, i)), q2 = (unsigned)i & (NLF - 1);
        unsigned c = delta ? hc[map[cx[i]]][L] : hc[0][L], cl = c >> 12, rl; uint64_t rawv, fld;
        if (delta) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            rl = L - (L != 0); rawv = z & (((uint64_t)1 << rl) - 1);
        } else {
            uint32_t t = FN(rd)(T, i); rl = SK + 1; rawv = ((uint64_t)(t & ((1u << SK) - 1)) << 1) | (t >> (FD_W - 1));
        }
        fld = (uint64_t)(c & 0xFFF) | (rawv << cl);
        acc[q2] |= fld << nb[q2]; nb[q2] += cl + rl; memcpy(ln[q2] + pos[q2], &acc[q2], 8); pos[q2] += nb[q2] >> 3; acc[q2] >>= (nb[q2] & 56); nb[q2] &= 7;
    }
    for (q = 0; q < NLF; q++) { uint32_t l32; if (nb[q]) { memcpy(ln[q] + pos[q], &acc[q], 8); pos[q]++; } l32 = (uint32_t)pos[q]; memcpy(out + o + 4 * q, &l32, 4); }
    o += 4 * NLF;
    for (q = 0; q < NLF; q++) { memcpy(out + o, ln[q], pos[q]); o += pos[q]; }
    memset(out + o, 0, 8);
    return o;
}
#if FD_W == 32 && defined(PL_X86) && !defined(FDL4_NO_FX)
/* AVX2 build of read_fast's unchecked stretch for the 32-bit DELTA form (decode only, 2026-12-03; measured on servers in
   research/decode_speed: 1.11-1.29x on AMD Zen 4 / Zen 5; the same idea for the SINGLE form was slower there and is not
   used). The NLF = 8 streams of a group sit side by side, one 64-bit lane each in two registers (streams 0-3, 4-7); the
   group's eight values are consecutive, so they leave in one 32-byte store. Same arithmetic as the scalar loop, done
   modulo 2^32, which is what the scalar ordv / unord pair amounts to, so the same values. The code table is read with
   32-bit gathers at 2-byte steps and masked to 16 bits; its last entry reads 2 bytes past it, which stay inside Scratch. */
static const int FX_PERM[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
__attribute__((target("avx2,bmi2"))) static inline __m256i fx_lo32(__m256i a, __m256i b)            /* low halves of 2 x 4 64-bit lanes -> 8 x 32 */
{
    const __m256i p = _mm256_loadu_si256((const __m256i *)FX_PERM);
    return _mm256_permute2x128_si256(_mm256_permutevar8x32_epi32(a, p), _mm256_permutevar8x32_epi32(b, p), 0x20);
}
__attribute__((target("avx2,bmi2")))
static void fx_delta32(const uint8_t *const *lp, size_t *bp, const uint16_t *htd, const uint32_t *off, const uint8_t *R, uint8_t *restrict T, size_t g)
{
    const uint8_t *b0 = lp[0]; size_t k;
    const __m256i oA = _mm256_setr_epi64x((long long)(lp[0] - b0), (long long)(lp[1] - b0), (long long)(lp[2] - b0), (long long)(lp[3] - b0));
    const __m256i oB = _mm256_setr_epi64x((long long)(lp[4] - b0), (long long)(lp[5] - b0), (long long)(lp[6] - b0), (long long)(lp[7] - b0));
    const __m256i one = _mm256_set1_epi64x(1), seven = _mm256_set1_epi64x(7), zero = _mm256_setzero_si256();
    const __m256i k255 = _mm256_set1_epi32(255), k16 = _mm256_set1_epi32(0xFFFF), k1 = _mm256_set1_epi32(1), mag = _mm256_set1_epi32(0x7FFFFFFF), lowb = _mm256_set1_epi32((1 << HMAXD) - 1);
    __m256i pA = _mm256_loadu_si256((const __m256i *)bp), pB = _mm256_loadu_si256((const __m256i *)(bp + 4));
    for (k = 0; k < g; k++, T += 32, R += 32) {
        __m256i r = _mm256_loadu_si256((const __m256i *)R), base, wA, wB, e, cl, L, rl, cA, cB, rA, rB, nA, nB, zA, zB, dA, dB, o;
        base = _mm256_i32gather_epi32((const int *)off, _mm256_and_si256(_mm256_srli_epi32(r, ESHIFT), k255), 4);
        wA = _mm256_i64gather_epi64((const long long *)b0, _mm256_add_epi64(oA, _mm256_srli_epi64(pA, 3)), 1);
        wB = _mm256_i64gather_epi64((const long long *)b0, _mm256_add_epi64(oB, _mm256_srli_epi64(pB, 3)), 1);
        wA = _mm256_srlv_epi64(wA, _mm256_and_si256(pA, seven)); wB = _mm256_srlv_epi64(wB, _mm256_and_si256(pB, seven));
        e = _mm256_and_si256(_mm256_i32gather_epi32((const int *)htd, _mm256_add_epi32(base, _mm256_and_si256(fx_lo32(wA, wB), lowb)), 2), k16);
        cl = _mm256_srli_epi32(e, 8); L = _mm256_and_si256(e, k255); rl = _mm256_sub_epi32(L, _mm256_min_epu32(L, k1));
        cA = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(cl)); cB = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(cl, 1));
        rA = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(rl)); rB = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(rl, 1));
        nA = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(_mm256_min_epu32(L, k1))); nB = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(_mm256_min_epu32(L, k1), 1));
        zA = _mm256_or_si256(_mm256_sllv_epi64(nA, rA), _mm256_and_si256(_mm256_srlv_epi64(wA, cA), _mm256_sub_epi64(_mm256_sllv_epi64(one, rA), one)));
        zB = _mm256_or_si256(_mm256_sllv_epi64(nB, rB), _mm256_and_si256(_mm256_srlv_epi64(wB, cB), _mm256_sub_epi64(_mm256_sllv_epi64(one, rB), one)));
        pA = _mm256_add_epi64(pA, _mm256_add_epi64(cA, rA)); pB = _mm256_add_epi64(pB, _mm256_add_epi64(cB, rB));
        dA = _mm256_xor_si256(_mm256_srli_epi64(zA, 1), _mm256_sub_epi64(zero, _mm256_and_si256(zA, one)));
        dB = _mm256_xor_si256(_mm256_srli_epi64(zB, 1), _mm256_sub_epi64(zero, _mm256_and_si256(zB, one)));
        o = _mm256_xor_si256(r, _mm256_and_si256(_mm256_srai_epi32(r, 31), mag));                  /* ordv, modulo 2^32 */
        o = _mm256_add_epi32(o, fx_lo32(dA, dB));
        o = _mm256_xor_si256(o, _mm256_and_si256(_mm256_srai_epi32(o, 31), mag));                  /* unord */
        _mm256_storeu_si256((__m256i *)T, o);
    }
    _mm256_storeu_si256((__m256i *)bp, pA); _mm256_storeu_si256((__m256i *)(bp + 4), pB);
}
#endif
static int FN(read_fast)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, const uint8_t *map, int delta)
{
    size_t i, bp[NLF], lim[NLF], bad = 0, at = 4 * NLF; const uint8_t *lp[NLF]; int q; const uint16_t (*restrict ht)[1 << HMAXD] = (const uint16_t (*)[1 << HMAXD])S->htd; uint32_t l32;
    if (blen < at) return 1;
    for (q = 0; q < NLF; q++) { memcpy(&l32, in + 4 * q, 4); if (l32 > blen - at) return 1; lp[q] = in + at; at += l32; bp[q] = 0; lim[q] = (size_t)l32 * 8; }
#if FD_W == 32 && defined(PL_X86) && !defined(FDL4_NO_FX)
    int vx = delta && pl_cpu() && sizeof(size_t) == 8; uint32_t off[256];
    if (vx) for (q = 0; q < 256; q++) off[q] = (uint32_t)map[q] << HMAXD;
#endif
    /* positions are checked once per group of NLF values; a stream can run at most 5 bytes past its end before that,
       and the caller guarantees PADB readable bytes after every block */
    if (delta) {
        i = 0;
        for (;;) {                  /* unchecked stretch: a value takes at most HMAXD + FD_W bits */
            size_t g = (n - i) / NLF, k;
            for (q = 0; q < NLF; q++) { size_t rem = bp[q] < lim[q] ? (lim[q] - bp[q]) / (HMAXD + FD_W) : 0; if (rem < g) g = rem; }
            if (g < 8) break;
#if FD_W == 32 && defined(PL_X86) && !defined(FDL4_NO_FX)
            if (vx) { fx_delta32(lp, bp, (const uint16_t *)S->htd, off, R + 4 * i, T + 4 * i, g); i += g * NLF; continue; }
#endif
#pragma clang loop vectorize(disable) interleave(disable)
            for (k = 0; k < g; k++, i += NLF)
                for (q = 0; q < NLF; q++) {
                    uint32_t r = FN(rd)(R, i + q); uint64_t w, z; unsigned e, cl, L, nz, rl; int64_t d;
                    memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                    e = ht[map[EF(r)]][w & ((1u << HMAXD) - 1)]; cl = e >> 8; L = e & 255; nz = L != 0; rl = L - nz;
                    z = ((uint64_t)nz << rl) | ((w >> cl) & (((uint64_t)1 << rl) - 1)); bp[q] += cl + rl;
                    d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
                    FN(wr)(T, i + q, FN(unord)(FN(ordv)(r) + d));
                }
        }
#pragma clang loop vectorize(disable) interleave(disable)
        for (; i + NLF <= n; i += NLF) {
            for (q = 0; q < NLF; q++) {
                uint32_t r = FN(rd)(R, i + q); uint64_t w, z; unsigned e, cl, L, nz, rl; int64_t d;
                memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                e = ht[map[EF(r)]][w & ((1u << HMAXD) - 1)]; cl = e >> 8; L = e & 255; nz = L != 0; rl = L - nz;
                z = ((uint64_t)nz << rl) | ((w >> cl) & (((uint64_t)1 << rl) - 1)); bp[q] += cl + rl; bad |= (size_t)(bp[q] > lim[q]);
                d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
                FN(wr)(T, i + q, FN(unord)(FN(ordv)(r) + d));
            }
            if (bad) return 1;
        }
        for (; i < n; i++) {
            uint32_t r = FN(rd)(R, i); uint64_t w, z; unsigned e, cl, L, nz, rl; int64_t d; q = (int)(i & (NLF - 1));
            if (bp[q] > lim[q]) return 1;
            memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
            e = ht[map[EF(r)]][w & ((1u << HMAXD) - 1)]; cl = e >> 8; L = e & 255; nz = L != 0; rl = L - nz;
            z = ((uint64_t)nz << rl) | ((w >> cl) & (((uint64_t)1 << rl) - 1)); bp[q] += cl + rl;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        const uint16_t *restrict h0 = S->ht0;
        i = 0;
        for (;;) {                  /* unchecked stretch: a value takes at most HMAXS + SK + 1 bits */
            size_t g = (n - i) / NLF, k;
            for (q = 0; q < NLF; q++) { size_t rem = bp[q] < lim[q] ? (lim[q] - bp[q]) / (HMAXS + SK + 1) : 0; if (rem < g) g = rem; }
            if (g < 8) break;
#pragma clang loop vectorize(disable) interleave(disable)
            for (k = 0; k < g; k++, i += NLF)
                for (q = 0; q < NLF; q++) {
                    uint64_t w; unsigned e, cl; uint32_t v;
                    memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                    e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1;
                    FN(wr)(T, i + q, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
                }
        }
#pragma clang loop vectorize(disable) interleave(disable)
        for (; i + NLF <= n; i += NLF) {
            for (q = 0; q < NLF; q++) {
                uint64_t w; unsigned e, cl; uint32_t v;
                memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
                e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1; bad |= (size_t)(bp[q] > lim[q]);
                FN(wr)(T, i + q, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
            }
            if (bad) return 1;
        }
        for (; i < n; i++) {
            uint64_t w; unsigned e, cl; uint32_t v; q = (int)(i & (NLF - 1));
            if (bp[q] > lim[q]) return 1;
            memcpy(&w, lp[q] + (bp[q] >> 3), 8); w >>= (bp[q] & 7);
            e = h0[w & ((1u << HMAXS) - 1)]; cl = e >> 8; v = (uint32_t)(w >> cl) & ((1u << (SK + 1)) - 1); bp[q] += cl + SK + 1;
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | ((e & 255u) << SK) | (v >> 1));
        }
    }
    for (q = 0; q < NLF; q++) if (bp[q] > lim[q]) return 1;
    return 0;
}

#if FD_W == 16
/* ---- 16-bit planes (levels 0 and 2) ----
 * One prefix table (codes of at most HMAXS bits) codes one byte per value; everything else is raw.
 *   mode 7 (SINGLE): raw plane (n bytes: the low 7 bits and the sign of each value), then the codes of bits 7..14.
 *   mode 8 (DELTA):  z = zigzag(ord(t) - ord(r)); k = kt[class of r], class = bits 7..14 of r; coded byte = min(z >> k, PESC);
 *                    layout: kt[256], side count, raw length, raw plane (the low k bits of every z, packed), side list
 *                    (the whole z, 17 bits, of every value whose coded byte is PESC), then the codes.
 * The coded bytes are cut into PSEG runs of equal length, each with its own bit stream. The decoder handles four streams
 * at a time, writes each run front to back, and takes two symbols per table lookup when the codes are short enough. */
#define PSEG 8
#define PLM ((1u << HMAXS) - 1)
#define PESC 64
#define PCH 4096                /* DELTA works in chunks of this many values: its 32-bit scratch stays in the first-level cache */
static inline int32_t pl_ord(uint32_t u) { return (int32_t)(int16_t)(uint16_t)(u ^ ((0u - (u >> 15)) & 0x7FFFu)); }
static inline uint32_t pl_unord(uint32_t v) { v &= 0xFFFFu; return v ^ ((0u - (v >> 15)) & 0x7FFFu); }

/* The four plain loops of the planes coder. Each has an SSE2 and a NEON form and a scalar form for the tail and for other
   machines; all three give the same bytes (little-endian 16-bit lanes). */
/* SINGLE, encode: v = t rotated left by one; coded byte = high byte of v (bits 7..14 of t), raw byte = low byte of v */
static void pl_split16(const uint8_t *restrict T, size_t n, uint8_t *restrict sym, uint8_t *restrict raw)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i lo = _mm_set1_epi16(0x00FF);
    for (; i + 16 <= n; i += 16) {
        __m128i a = _mm_loadu_si128((const __m128i *)(T + 2 * i)), b = _mm_loadu_si128((const __m128i *)(T + 2 * i + 16));
        a = _mm_or_si128(_mm_slli_epi16(a, 1), _mm_srli_epi16(a, 15)); b = _mm_or_si128(_mm_slli_epi16(b, 1), _mm_srli_epi16(b, 15));
        _mm_storeu_si128((__m128i *)(raw + i), _mm_packus_epi16(_mm_and_si128(a, lo), _mm_and_si128(b, lo)));
        _mm_storeu_si128((__m128i *)(sym + i), _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8)));
    }
#elif defined(PL_NEON)
    for (; i + 16 <= n; i += 16) {
        uint16x8_t a = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i)), b = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i + 16));
        a = vsliq_n_u16(vshrq_n_u16(a, 15), a, 1); b = vsliq_n_u16(vshrq_n_u16(b, 15), b, 1);
        vst1q_u8(raw + i, vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
        vst1q_u8(sym + i, vuzp2q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)));
    }
#endif
    for (; i < n; i++) { uint32_t t = rd16(T, i); sym[i] = (uint8_t)(t >> 7); raw[i] = (uint8_t)((t << 1) | (t >> 15)); }
}
/* SINGLE, decode: the inverse */
static void pl_join16(const uint8_t *restrict sym, const uint8_t *restrict raw, size_t n, uint8_t *restrict T)
{
    size_t i = 0;
#if defined(PL_SSE2)
    for (; i + 16 <= n; i += 16) {
        __m128i s = _mm_loadu_si128((const __m128i *)(sym + i)), r = _mm_loadu_si128((const __m128i *)(raw + i));
        __m128i a = _mm_unpacklo_epi8(r, s), b = _mm_unpackhi_epi8(r, s);
        _mm_storeu_si128((__m128i *)(T + 2 * i), _mm_or_si128(_mm_srli_epi16(a, 1), _mm_slli_epi16(a, 15)));
        _mm_storeu_si128((__m128i *)(T + 2 * i + 16), _mm_or_si128(_mm_srli_epi16(b, 1), _mm_slli_epi16(b, 15)));
    }
#elif defined(PL_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s = vld1q_u8(sym + i), r = vld1q_u8(raw + i);
        uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(r, s)), b = vreinterpretq_u16_u8(vzip2q_u8(r, s));
        vst1q_u8(T + 2 * i, vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(a, 15), a, 1)));
        vst1q_u8(T + 2 * i + 16, vreinterpretq_u8_u16(vsriq_n_u16(vshlq_n_u16(b, 15), b, 1)));
    }
#endif
    for (; i < n; i++) { uint32_t b = raw[i]; wr16(T, i, ((b & 1u) << 15) | ((uint32_t)sym[i] << 7) | (b >> 1)); }
}
/* DELTA, encode: z = zigzag(ord(t) - ord(r)) and the class (bits 7..14 of r) of n values */
static void pl_diff16(const uint8_t *restrict T, const uint8_t *restrict R, size_t n, uint32_t *restrict z, uint8_t *restrict cls)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i m7 = _mm_set1_epi16(0x7FFF), lo = _mm_set1_epi16(0x00FF);
    for (; i + 8 <= n; i += 8) {
        __m128i t = _mm_loadu_si128((const __m128i *)(T + 2 * i)), r = _mm_loadu_si128((const __m128i *)(R + 2 * i));
        __m128i ot = _mm_xor_si128(t, _mm_and_si128(_mm_srai_epi16(t, 15), m7)), orr = _mm_xor_si128(r, _mm_and_si128(_mm_srai_epi16(r, 15), m7));
        __m128i dl = _mm_sub_epi32(_mm_srai_epi32(_mm_unpacklo_epi16(ot, ot), 16), _mm_srai_epi32(_mm_unpacklo_epi16(orr, orr), 16));
        __m128i dh = _mm_sub_epi32(_mm_srai_epi32(_mm_unpackhi_epi16(ot, ot), 16), _mm_srai_epi32(_mm_unpackhi_epi16(orr, orr), 16));
        _mm_storeu_si128((__m128i *)(z + i), _mm_xor_si128(_mm_slli_epi32(dl, 1), _mm_srai_epi32(dl, 31)));
        _mm_storeu_si128((__m128i *)(z + i + 4), _mm_xor_si128(_mm_slli_epi32(dh, 1), _mm_srai_epi32(dh, 31)));
        _mm_storel_epi64((__m128i *)(cls + i), _mm_packus_epi16(_mm_and_si128(_mm_srli_epi16(r, 7), lo), _mm_setzero_si128()));
    }
#elif defined(PL_NEON)
    const uint16x8_t m7 = vdupq_n_u16(0x7FFF);
    for (; i + 8 <= n; i += 8) {
        uint16x8_t t = vreinterpretq_u16_u8(vld1q_u8(T + 2 * i)), r = vreinterpretq_u16_u8(vld1q_u8(R + 2 * i));
        int16x8_t ot = vreinterpretq_s16_u16(veorq_u16(t, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(t), 15)), m7)));
        int16x8_t orr = vreinterpretq_s16_u16(veorq_u16(r, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(r), 15)), m7)));
        int32x4_t dl = vsubl_s16(vget_low_s16(ot), vget_low_s16(orr)), dh = vsubl_s16(vget_high_s16(ot), vget_high_s16(orr));
        vst1q_u32(z + i, vreinterpretq_u32_s32(veorq_s32(vshlq_n_s32(dl, 1), vshrq_n_s32(dl, 31))));
        vst1q_u32(z + i + 4, vreinterpretq_u32_s32(veorq_s32(vshlq_n_s32(dh, 1), vshrq_n_s32(dh, 31))));
        vst1_u8(cls + i, vmovn_u16(vshrq_n_u16(r, 7)));
    }
#endif
    for (; i < n; i++) { uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = pl_ord(t) - pl_ord(r); z[i] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); cls[i] = (uint8_t)(r >> 7); }
}
/* DELTA, decode: value = unord(ord(r) + unzigzag(z)), all modulo 2^16 */
static void pl_undiff16(const uint32_t *restrict z, const uint8_t *restrict R, size_t n, uint8_t *restrict T)
{
    size_t i = 0;
#if defined(PL_SSE2)
    const __m128i m7 = _mm_set1_epi16(0x7FFF), one = _mm_set1_epi32(1), zero = _mm_setzero_si128();
    for (; i + 8 <= n; i += 8) {
        __m128i zl = _mm_loadu_si128((const __m128i *)(z + i)), zh = _mm_loadu_si128((const __m128i *)(z + i + 4)), r = _mm_loadu_si128((const __m128i *)(R + 2 * i));
        __m128i dl = _mm_xor_si128(_mm_srli_epi32(zl, 1), _mm_sub_epi32(zero, _mm_and_si128(zl, one))), dh = _mm_xor_si128(_mm_srli_epi32(zh, 1), _mm_sub_epi32(zero, _mm_and_si128(zh, one)));
        __m128i d = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(dl, 16), 16), _mm_srai_epi32(_mm_slli_epi32(dh, 16), 16));       /* the low 16 bits of each difference */
        __m128i v = _mm_add_epi16(_mm_xor_si128(r, _mm_and_si128(_mm_srai_epi16(r, 15), m7)), d);
        _mm_storeu_si128((__m128i *)(T + 2 * i), _mm_xor_si128(v, _mm_and_si128(_mm_srai_epi16(v, 15), m7)));
    }
#elif defined(PL_NEON)
    const uint16x8_t m7 = vdupq_n_u16(0x7FFF); const uint32x4_t one = vdupq_n_u32(1);
    for (; i + 8 <= n; i += 8) {
        uint32x4_t zl = vld1q_u32(z + i), zh = vld1q_u32(z + i + 4); uint16x8_t r = vreinterpretq_u16_u8(vld1q_u8(R + 2 * i)), d, v;
        uint32x4_t dl = veorq_u32(vshrq_n_u32(zl, 1), vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(vandq_u32(zl, one)))));
        uint32x4_t dh = veorq_u32(vshrq_n_u32(zh, 1), vreinterpretq_u32_s32(vnegq_s32(vreinterpretq_s32_u32(vandq_u32(zh, one)))));
        d = vcombine_u16(vmovn_u32(dl), vmovn_u32(dh));
        v = vaddq_u16(veorq_u16(r, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(r), 15)), m7)), d);
        vst1q_u8(T + 2 * i, vreinterpretq_u8_u16(veorq_u16(v, vandq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(v), 15)), m7))));
    }
#endif
    for (; i < n; i++) { uint32_t zz = z[i], r = rd16(R, i), d = (zz >> 1) ^ (0u - (zz & 1)); wr16(T, i, pl_unord((uint32_t)pl_ord(r) + d)); }
}

/* DELTA, encode: coded byte (the quotient, or PESC when it is above qmax) and masked raw value of n values;
   kv = mask of k bits << 8 | k for each value */
static void pl_quot_c(const uint32_t *restrict z, const uint32_t *restrict kv, size_t i, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
    for (; i < n; i++) { uint32_t v = kv[i], q = z[i] >> (v & 255); sym[i] = (uint8_t)(q > qmax ? PESC : q); rawv[i] = z[i] & (v >> 8); }
}
#if defined(PL_X86)
__attribute__((target("avx2")))
static void pl_quot_avx2(const uint32_t *restrict z, const uint32_t *restrict kv, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
    size_t i = 0; const __m256i c255 = _mm256_set1_epi32(255), vq = _mm256_set1_epi32((int)qmax), ve = _mm256_set1_epi32(PESC);
    const __m256i pick = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    for (; i + 8 <= n; i += 8) {
        __m256i zz = _mm256_loadu_si256((const __m256i *)(z + i)), v = _mm256_loadu_si256((const __m256i *)(kv + i));
        __m256i q = _mm256_srlv_epi32(zz, _mm256_and_si256(v, c255)); uint32_t a, b;
        q = _mm256_shuffle_epi8(_mm256_blendv_epi8(q, ve, _mm256_cmpgt_epi32(q, vq)), pick);
        _mm256_storeu_si256((__m256i *)(rawv + i), _mm256_and_si256(zz, _mm256_srli_epi32(v, 8)));
        a = (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(q)); b = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(q, 1));
        memcpy(sym + i, &a, 4); memcpy(sym + i + 4, &b, 4);
    }
    pl_quot_c(z, kv, i, n, qmax, sym, rawv);
}
#endif
static void pl_quot(const uint32_t *restrict z, const uint32_t *restrict kv, size_t n, uint32_t qmax, uint8_t *restrict sym, uint32_t *restrict rawv)
{
#if defined(PL_X86)
    if (pl_cpu()) { pl_quot_avx2(z, kv, n, qmax, sym, rawv); return; }
    pl_quot_c(z, kv, 0, n, qmax, sym, rawv);
#elif defined(PL_NEON)
    size_t i = 0; const uint32x4_t c255 = vdupq_n_u32(255), vq = vdupq_n_u32(qmax), ve = vdupq_n_u32(PESC);
    for (; i + 4 <= n; i += 4) {
        uint32x4_t zz = vld1q_u32(z + i), v = vld1q_u32(kv + i);
        uint32x4_t q = vshlq_u32(zz, vnegq_s32(vreinterpretq_s32_u32(vandq_u32(v, c255)))); uint16x4_t q16;
        q = vbslq_u32(vcgtq_u32(q, vq), ve, q); q16 = vmovn_u32(q);
        vst1q_u32(rawv + i, vandq_u32(zz, vshrq_n_u32(v, 8)));
        vst1_lane_u32((uint32_t *)(void *)(sym + i), vreinterpret_u32_u8(vmovn_u16(vcombine_u16(q16, q16))), 0);
    }
    pl_quot_c(z, kv, i, n, qmax, sym, rawv);
#else
    pl_quot_c(z, kv, 0, n, qmax, sym, rawv);
#endif
}
/* DELTA, encode: the raw values of one chunk appended to the bit stream, three values per store. On x86 the same loop is
   also built with BMI2 (a shift by a variable count is then one micro-operation instead of three). */
typedef struct { uint64_t acc; unsigned nb; size_t pos; } PlBits;
#define PL_PACK_BODY \
    uint64_t acc = st->acc; unsigned nb = st->nb; size_t pos = st->pos, j; \
    for (j = 0; j + 3 <= n; j += 3) { \
        acc |= (uint64_t)rawv[j] << nb; nb += kv[j] & 255; acc |= (uint64_t)rawv[j + 1] << nb; nb += kv[j + 1] & 255; acc |= (uint64_t)rawv[j + 2] << nb; nb += kv[j + 2] & 255; \
        memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; } \
    for (; j < n; j++) { acc |= (uint64_t)rawv[j] << nb; nb += kv[j] & 255; memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; } \
    st->acc = acc; st->nb = nb; st->pos = pos;
static void pl_pack_c(const uint32_t *restrict rawv, const uint32_t *restrict kv, size_t n, uint8_t *restrict dst, PlBits *st) { PL_PACK_BODY }
#if defined(PL_X86)
__attribute__((target("bmi2"))) static void pl_pack_bmi2(const uint32_t *restrict rawv, const uint32_t *restrict kv, size_t n, uint8_t *restrict dst, PlBits *st) { PL_PACK_BODY }
#endif
/* DELTA, decode: z of one chunk from the coded bytes and the raw bits. k depends on the reference only, so the bit position
   does not wait for the code streams. A value takes at most 16 bits: unchecked stretches while that many are left, one checked
   value otherwise. Non-zero when the raw plane is too short. */
#define PL_RAWZ_BODY \
    size_t pos = *posp, j; \
    for (j = 0; j < n;) { \
        size_t g = (lim - pos) / 16, end; \
        if (g > n - j) g = n - j; \
        if (!g) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; if (pos + (v & 255) > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; j++; continue; } \
        for (end = j + g; j < end; j++) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; } \
    } \
    *posp = pos; return 0;
#if defined(FDL4_PROF)
#include <time.h>
#endif
#if defined(FDL4_PROF)                       /* measurement builds only (research/decode_speed): seconds in each pass of form 8, one thread */
double fdl4_prof[6]; static double prof_last;
static double prof_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
#define PROF_AT(k) do { double t_ = prof_now(); if ((k) >= 0) fdl4_prof[(k)] += t_ - prof_last; prof_last = t_; } while (0)
#define PROF_MISS (fdl4_prof[5] += 1)
#define PROF_GRP (fdl4_prof[4] += 1)
#else
#define PROF_AT(k) do { } while (0)
#define PROF_MISS ((void)0)
#define PROF_GRP ((void)0)
#endif
static inline __attribute__((always_inline)) int pl_rawz_c(const uint8_t *restrict Rc, const uint8_t *restrict sy, size_t n, const uint32_t *restrict km, const uint8_t *restrict raw, size_t lim, size_t *posp, uint32_t *restrict zc) { PL_RAWZ_BODY }
#if defined(PL_X86)
__attribute__((target("bmi2"))) static int pl_rawz_bmi2(const uint8_t *restrict Rc, const uint8_t *restrict sy, size_t n, const uint32_t *restrict km, const uint8_t *restrict raw, size_t lim, size_t *posp, uint32_t *restrict zc) { PL_RAWZ_BODY }
#if !defined(FDL4_NO_FX)
#ifndef FX_RAWZ
#define FX_RAWZ 3                 /* 1: both lookups by gathers; 2: raw words by byte shuffles; 3: also k by shuffles (measured, research/decode_speed) */
#endif
/* AVX2 form of the same loop (decode only, 2026-12-04): eight values at a time. k depends on the reference only, so the
   eight bit positions are the running position plus a prefix sum of the eight k. Default (FX_RAWZ 3): the raw words come
   from two 16-byte loads and a byte shuffle, k from two 16-byte shuffle tables; gathers only where an exponent is out of
   the table (gathers cost as much as the scalar loop on AMD Zen 3). Same values; the same unchecked stretches (16 bits a
   value), so the second load ends at most 8 bytes past the raw bits, inside the PADB bytes every block has. */
__attribute__((target("avx2,bmi2"))) static int pl_rawz_avx2(const uint8_t *restrict Rc, const uint8_t *restrict sy, size_t n, const uint32_t *restrict km, const uint8_t *restrict raw, size_t lim, size_t *posp, uint32_t *restrict zc)
{
    size_t pos = *posp, j;
    const __m256i k255 = _mm256_set1_epi32(255), k7 = _mm256_set1_epi32(7), hi = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1), b3 = _mm256_set1_epi32(3);
#if FX_RAWZ >= 2
    const __m256i bcast = _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12), seq = _mm256_set1_epi32(0x03020100), sel04 = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
#endif
#if FX_RAWZ >= 3
    /* k of the 32 exponents up to the chunk's largest one (a zero must not move the window): two 16-byte shuffles instead of a gather; a group of eight
       with an exponent outside that window takes the gather */
    uint8_t ktab[32]; unsigned emin = 0, q;
    {   __m256i m = _mm256_setzero_si256(); const __m256i ff = _mm256_set1_epi16(255);
        for (j = 0; j + 16 <= n; j += 16) m = _mm256_max_epu16(m, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)(Rc + 2 * j)), 7), ff));
        m = _mm256_max_epu16(m, _mm256_permute2x128_si256(m, m, 1)); m = _mm256_max_epu16(m, _mm256_srli_si256(m, 8));
        m = _mm256_max_epu16(m, _mm256_srli_si256(m, 4)); m = _mm256_max_epu16(m, _mm256_srli_si256(m, 2));
        emin = (unsigned)_mm256_extract_epi16(m, 0) & 255;
        for (; j < n; j++) { unsigned e1 = (rd16(Rc, j) >> 7) & 255; emin = e1 > emin ? e1 : emin; } emin = emin > 31 ? emin - 31 : 0; }
    for (q = 0; q < 32; q++) ktab[q] = (uint8_t)(emin + q < 256 ? km[emin + q] & 255 : 0);
    const __m256i tlo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ktab)), thi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(ktab + 16)));
    const __m256i vbase = _mm256_set1_epi32((int)emin), k15 = _mm256_set1_epi32(15), k16 = _mm256_set1_epi32(16), k31 = _mm256_set1_epi32(31), hiset = _mm256_set1_epi32((int)0xFFFFFF00u), one = _mm256_set1_epi32(1);
#endif
    for (j = 0; j < n;) {
        size_t g = (lim - pos) / 16, end;
        if (g > n - j) g = n - j;
        if (!g) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; if (pos + (v & 255) > lim) return 1; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; j++; continue; }
        end = j + g;
        for (; j + 8 <= end; j += 8) {
            __m256i e = _mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(Rc + 2 * j))), 7), k255);
            __m256i k, mk, x, p, w, s;
            PROF_GRP;
#if FX_RAWZ >= 3
            __m256i lo = _mm256_sub_epi32(e, vbase);
            if (!_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpgt_epi32(lo, k31), _mm256_cmpgt_epi32(_mm256_setzero_si256(), lo)))) {
                __m256i a = _mm256_andnot_si256(_mm256_cmpgt_epi32(lo, k15), _mm256_shuffle_epi8(tlo, _mm256_or_si256(lo, hiset)));
                __m256i b = _mm256_shuffle_epi8(thi, _mm256_or_si256(_mm256_sub_epi32(lo, k16), hiset));       /* lo < 16: byte 0 has bit 7 set, so 0 */
                k = _mm256_or_si256(a, b); mk = _mm256_sub_epi32(_mm256_sllv_epi32(one, k), one);
            } else
#endif
            { PROF_MISS; __m256i v = _mm256_i32gather_epi32((const int *)km, e, 4); k = _mm256_and_si256(v, k255); mk = _mm256_srli_epi32(v, 8); }
            x = _mm256_add_epi32(k, _mm256_slli_si256(k, 4)); x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));      /* prefix sums within each half */
            x = _mm256_add_epi32(x, _mm256_and_si256(_mm256_permutevar8x32_epi32(x, b3), hi));                        /* carry the low half's total */
            p = _mm256_add_epi32(_mm256_set1_epi32((int)pos), _mm256_sub_epi32(x, k));                                 /* bit position of each value */
#if FX_RAWZ >= 2
            {   /* the eight words lie in two windows of at most 12 bytes: values 0-3 from pos / 8, values 4-7 from the fifth position / 8 */
                size_t b0 = pos >> 3, b4 = (pos + (uint32_t)_mm256_extract_epi32(x, 3)) >> 3;
                __m256i win = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(raw + b0))), _mm_loadu_si128((const __m128i *)(raw + b4)), 1);
                __m256i pb = _mm256_srli_epi32(p, 3), off = _mm256_sub_epi32(pb, _mm256_permutevar8x32_epi32(pb, sel04));
                w = _mm256_shuffle_epi8(win, _mm256_add_epi32(_mm256_shuffle_epi8(off, bcast), seq));
            }
#else
            w = _mm256_i32gather_epi32((const int *)raw, _mm256_srli_epi32(p, 3), 1);
#endif
            w = _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_and_si256(p, k7)), mk);
            s = _mm256_sllv_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(sy + j))), k);              /* sy * (mk + 1) = sy << k */
            _mm256_storeu_si256((__m256i *)(zc + j), _mm256_add_epi32(s, w));
            pos += (uint32_t)_mm256_extract_epi32(x, 7);
        }
        for (; j < end; j++) { uint32_t v = km[(rd16(Rc, j) >> 7) & 255], mk = v >> 8, w; memcpy(&w, raw + (pos >> 3), 4); zc[j] = (uint32_t)sy[j] * (mk + 1) + ((w >> (pos & 7)) & mk); pos += v & 255; }
    }
    *posp = pos; return 0;
}
#endif
#endif

/* codes of n symbols: PSEG stream lengths (u32), then the streams. Four codes go into the bit buffer per store. */
static size_t pl_put_codes(const uint8_t *restrict sym, size_t n, const uint16_t *restrict hc, uint8_t *restrict out)
{
    size_t m = (n + PSEG - 1) / PSEG, o = 4 * PSEG; int s;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b, i, pos = 0; uint64_t acc = 0; unsigned nb = 0, c; uint8_t *restrict dst = out + o; uint32_t l32;
        if (a > n) a = n;
        b = a + m > n ? n : a + m;
        for (i = a; i + 4 <= b; i += 4) {
            c = hc[sym[i]];     acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 1]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 2]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            c = hc[sym[i + 3]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12;
            memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        for (; i < b; i++) { c = hc[sym[i]]; acc |= (uint64_t)(c & 0xFFF) << nb; nb += c >> 12; memcpy(dst + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7; }
        if (nb) { memcpy(dst + pos, &acc, 8); pos++; }
        l32 = (uint32_t)pos; memcpy(out + 4 * s, &l32, 4); o += pos;
    }
    return o;
}
/* Unchecked rounds for four streams. A round is five lookups per stream and takes at most 55 bits. With the multi-symbol
   table (t4: symbols in bytes 0..3, bits in byte 4, symbol count in byte 5) it gives at most 20 symbols and each lookup
   writes four bytes; with the one-symbol table (t1: symbol | bits << 8) it gives exactly 5. It stops when some stream is
   within two rounds of its end; the caller finishes each stream. */
static void pl_rounds4(const uint64_t *restrict t4, const uint16_t *restrict t1, int multi, const uint8_t **lp, const size_t *lim, size_t *bp, uint8_t **op, uint8_t **oe)
{
    for (;;) {
        size_t g = (size_t)-1, k; int s;
        for (s = 0; s < 4; s++) { size_t so = (size_t)(oe[s] - op[s]) / (multi ? 20 : 5), sb = bp[s] < lim[s] ? (lim[s] - bp[s]) / 55 : 0; if (so < g) g = so; if (sb < g) g = sb; }
        if (g < 2) return;
        {
            uint8_t *o0 = op[0], *o1 = op[1], *o2 = op[2], *o3 = op[3]; size_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
            const uint8_t *q0 = lp[0], *q1 = lp[1], *q2 = lp[2], *q3 = lp[3];
            for (k = 0; k < g; k++) {
                uint64_t w0, w1, w2, w3; unsigned u0 = 0, u1 = 0, u2 = 0, u3 = 0; int j;
                memcpy(&w0, q0 + (b0 >> 3), 8); w0 >>= (b0 & 7); memcpy(&w1, q1 + (b1 >> 3), 8); w1 >>= (b1 & 7);
                memcpy(&w2, q2 + (b2 >> 3), 8); w2 >>= (b2 & 7); memcpy(&w3, q3 + (b3 >> 3), 8); w3 >>= (b3 & 7);
                if (multi) {
                    uint64_t e;
                    for (j = 0; j < 5; j++) {
                        e = t4[w0 & PLM]; memcpy(o0, &e, 4); o0 += (e >> 40); w0 >>= (e >> 32) & 255; u0 += (unsigned)(e >> 32) & 255;
                        e = t4[w1 & PLM]; memcpy(o1, &e, 4); o1 += (e >> 40); w1 >>= (e >> 32) & 255; u1 += (unsigned)(e >> 32) & 255;
                        e = t4[w2 & PLM]; memcpy(o2, &e, 4); o2 += (e >> 40); w2 >>= (e >> 32) & 255; u2 += (unsigned)(e >> 32) & 255;
                        e = t4[w3 & PLM]; memcpy(o3, &e, 4); o3 += (e >> 40); w3 >>= (e >> 32) & 255; u3 += (unsigned)(e >> 32) & 255;
                    }
                } else {
                    uint32_t e;
                    for (j = 0; j < 5; j++) {
                        e = t1[w0 & PLM]; o0[j] = (uint8_t)e; w0 >>= e >> 8; u0 += e >> 8;
                        e = t1[w1 & PLM]; o1[j] = (uint8_t)e; w1 >>= e >> 8; u1 += e >> 8;
                        e = t1[w2 & PLM]; o2[j] = (uint8_t)e; w2 >>= e >> 8; u2 += e >> 8;
                        e = t1[w3 & PLM]; o3[j] = (uint8_t)e; w3 >>= e >> 8; u3 += e >> 8;
                    }
                    o0 += 5; o1 += 5; o2 += 5; o3 += 5;
                }
                b0 += u0; b1 += u1; b2 += u2; b3 += u3;
            }
            op[0] = o0; op[1] = o1; op[2] = o2; op[3] = o3; bp[0] = b0; bp[1] = b1; bp[2] = b2; bp[3] = b3;
        }
    }
}
/* Reads the codes section into sym[0..n). First byte: 1 = every symbol is the next byte; 0 = count of code lengths - 1,
   the lengths, PSEG stream sizes, the streams. *used_out = bytes consumed. Non-zero on a bad section. */
static int pl_get_codes(Scratch *S, const uint8_t *in, size_t blen, size_t *used_out, uint8_t *restrict sym, size_t n)
{
    uint64_t *restrict t4 = S->t4; const uint16_t *restrict t1 = S->ht0; const uint8_t *lp[PSEG]; uint8_t *op[PSEG], *oe[PSEG], lens[NS];
    size_t bp[PSEG], lim[PSEG], at, m = (n + PSEG - 1) / PSEG; uint32_t l32, x, total = 0; unsigned na; int s, multi = 0;
    if (blen < 1) return 1;
    if (in[0] == 1) { if (blen < 2) return 1; memset(sym, in[1], n); *used_out = 2; return 0; }
    if (in[0] != 0 || blen < 2) return 1;
    na = (unsigned)in[1] + 1;
    if (blen < 2 + (size_t)na + 4 * PSEG) return 1;
    memset(lens, 0, NS); memcpy(lens, in + 2, na);
    huff_table(lens, NS, HMAXS, S->ht0);
    if (n >= 32768) {                                                      /* the big table pays for itself only on a big block */
        for (x = 0; x <= PLM; x++) {
            uint64_t e = 0; unsigned bits = 0, cnt = 0;
            while (cnt < 4) {                                              /* a further code counts only if it lies wholly inside the index */
                uint32_t e1 = t1[x >> bits], l1 = e1 >> 8;
                if (!l1) { if (!cnt) { e = e1 & 255; cnt = 1; } break; }  /* no code here (damaged table): one symbol, no bits */
                if (bits + l1 > HMAXS) break;
                e |= (uint64_t)(e1 & 255) << (8 * cnt); bits += l1; cnt++;
            }
            t4[x] = e | (uint64_t)bits << 32 | (uint64_t)cnt << 40; total += cnt;
        }
        multi = total * 2 >= 3 * (PLM + 1);                                /* at least 1.5 symbols per lookup on average */
    }
    at = 2 + (size_t)na + 4 * PSEG;
    for (s = 0; s < PSEG; s++) {
        size_t a = (size_t)s * m, b; if (a > n) a = n;
        b = a + m > n ? n : a + m;
        memcpy(&l32, in + 2 + na + 4 * s, 4); if (l32 > blen - at) return 1;
        lp[s] = in + at; at += l32; lim[s] = (size_t)l32 * 8; bp[s] = 0; op[s] = sym + a; oe[s] = sym + b;
    }
    pl_rounds4(t4, t1, multi, lp, lim, bp, op, oe);
    pl_rounds4(t4, t1, multi, lp + 4, lim + 4, bp + 4, op + 4, oe + 4);
    /* what is left of each stream: checked. Rounds of five multi-symbol lookups while they fit, then one symbol at a time. */
    for (s = 0; s < PSEG; s++) {
        uint8_t *p = op[s]; size_t b = bp[s]; const uint8_t *q = lp[s];
        while (multi && (size_t)(oe[s] - p) >= 20 && b <= lim[s] && lim[s] - b >= 55) {
            uint64_t w, e; int j; unsigned u = 0;
            memcpy(&w, q + (b >> 3), 8); w >>= (b & 7);
            for (j = 0; j < 5; j++) { e = t4[w & PLM]; memcpy(p, &e, 4); p += (e >> 40); w >>= (e >> 32) & 255; u += (unsigned)(e >> 32) & 255; }
            b += u;
        }
        while (p < oe[s]) { uint64_t w; uint32_t e; if (b > lim[s]) return 1; memcpy(&w, q + (b >> 3), 8); w >>= (b & 7); e = t1[w & PLM]; *p++ = (uint8_t)e; b += e >> 8; }
        if (b > lim[s]) return 1;
    }
    *used_out = at; return 0;
}
/* one block in the planes layout; 0 = not used for this block (the compact coder takes it) */
static size_t enc_planes16(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    uint8_t *restrict sym = S->sym; uint32_t (*restrict hs)[64][NS] = S->hs; uint32_t h[NS], qmax = 0; uint8_t lens[NS], dlens[PESC + 1], kt[256];
    size_t i, o = 0, ne = 0; int delta = 0, c, used = 0, na = 1;
    if (R) {
        /* a sample, copied out so that the passes below run on a few kilobytes: choose k per class, and DELTA or SINGLE */
        uint32_t *restrict zs = (uint32_t *)S->lane[1], sumL[256], cnt[256], gs = 0, gk; uint8_t *restrict es = S->lane[2], *restrict xs = S->lane[3];
        size_t step = n / 1024, m = 0, j; uint64_t cd, ce, cs, rawbits = 0, nesc = 0; int it;
        step = step < 1 ? 1 : step > 32 ? 32 : step;
        for (i = 0; i < n; i += step, m++) {
            uint32_t t = rd16(T, i), r = rd16(R, i); int32_t d = pl_ord(t) - pl_ord(r);
            zs[m] = ((uint32_t)d << 1) ^ (uint32_t)(d >> 31); es[m] = (uint8_t)(r >> 7); xs[m] = (uint8_t)(t >> 7);
        }
        memset(sumL, 0, sizeof(sumL)); memset(cnt, 0, sizeof(cnt));
        for (j = 0; j < m; j++) { uint32_t z = zs[j]; unsigned L = (unsigned)(32 - __builtin_clz(z | 1)) - (unsigned)(z == 0); sumL[es[j]] += L; cnt[es[j]]++; gs += L; }
        gk = (2 * gs + (uint32_t)m) / (2 * (uint32_t)m); gk = gk > 1 ? gk - 1 : 0; gk = gk > 16 ? 16 : gk;
        for (c = 0; c < 256; c++) {                                             /* start: mean bit length of z in the class, minus one */
            uint32_t k = gk;
            if (cnt[c] >= 8) { k = (2 * sumL[c] + cnt[c]) / (2 * cnt[c]); k = k > 1 ? k - 1 : 0; }
            kt[c] = (uint8_t)(k > 16 ? 16 : k);
        }
        for (it = 0; it < 2; it++) {                                            /* fit: each class moves k by -1 / 0 / +1 to what is cheapest under the shared table */
            uint32_t cost[3][256]; uint8_t ln[PESC + 1];
            memset(h, 0, sizeof(h));
            for (j = 0; j < m; j++) { uint32_t q = zs[j] >> kt[es[j]]; h[q > PESC ? PESC : q]++; }
            huff_lengths(h, PESC + 1, HMAXS, lens);
            for (c = 0; c <= PESC; c++) ln[c] = (uint8_t)(lens[c] ? lens[c] : HMAXS + 1);
            memset(cost, 0, sizeof(cost));
            for (j = 0; j < m; j++) {
                unsigned e = es[j]; uint32_t z = zs[j]; int k0 = kt[e], dl;
                for (dl = 0; dl < 3; dl++) { int kc = k0 + dl - 1; uint32_t q; kc = kc < 0 ? 0 : kc > 16 ? 16 : kc; q = z >> kc; q = q > PESC ? PESC : q; cost[dl][e] += (uint32_t)kc + ln[q] + (q == PESC ? 17u : 0u); }
            }
            for (c = 0; c < 256; c++) if (cnt[c] >= 4) {
                int b = 1, kc; if (cost[0][c] < cost[b][c]) b = 0;
                if (cost[2][c] < cost[b][c]) b = 2;
                kc = (int)kt[c] + b - 1; kt[c] = (uint8_t)(kc < 0 ? 0 : kc > 16 ? 16 : kc);
            }
        }
        memset(h, 0, sizeof(h));
        for (j = 0; j < m; j++) { unsigned k = kt[es[j]]; uint32_t q = zs[j] >> k; q = q > PESC ? PESC : q; h[q]++; rawbits += k; nesc += q == PESC; }
        ce = (cost_row(h, PESC + 1) >> 16) + rawbits + 17 * nesc;
        {   /* the code table of the block comes from this sample: every quotient up to the largest one seen gets a code, the
               side-list symbol always has one, and the main pass sends anything above qmax to the side list */
            uint32_t hsm[PESC + 1];
            for (c = 0; c < PESC; c++) if (h[c]) qmax = (uint32_t)c;
            for (c = 0; c <= PESC; c++) hsm[c] = (uint32_t)c <= qmax ? (h[c] ? h[c] : 1) : 0;
            hsm[PESC] = h[PESC] + 1;
            huff_lengths(hsm, PESC + 1, HMAXS, dlens);
            cd = rawbits + 17 * nesc;
            for (c = 0; c <= PESC; c++) cd += (uint64_t)h[c] * dlens[c];
        }
        memset(h, 0, sizeof(h));
        for (j = 0; j < m; j++) h[xs[j]]++;
        cs = huff_lengths(h, NS, HMAXS, lens) + 8 * (uint64_t)m;
        if (cd <= cs) {
            if (cd * 100 > ce * 103 + m && cd > ce + m / 4) return 0;           /* prefix codes waste too much on this block: over 3% of its size and over a quarter bit per value */
            delta = 1;
        }
    }
    if (delta) {
        uint32_t km[256], zc[PCH], kvc[PCH], rawc[PCH], ne32, rl; uint8_t cc[PCH]; uint8_t *restrict rawd = out + 265, *restrict side = (uint8_t *)S->words;
        size_t emax = n / 64 + 16, spos = 0, i0; uint64_t sacc = 0; unsigned snb = 0; PlBits bits = { 0, 0, 0 };
        for (c = 0; c < 256; c++) km[c] = ((1u << kt[c]) - 1) << 8 | kt[c];     /* mask of k bits << 8 | k */
        for (i0 = 0; i0 < n; i0 += PCH) {
            size_t mm = n - i0 < PCH ? n - i0 : PCH, j; const uint8_t *restrict Tc = T + 2 * i0, *restrict Rc = R + 2 * i0; uint8_t *restrict sy = sym + i0, *p;
            pl_diff16(Tc, Rc, mm, zc, cc);
            for (j = 0; j < mm; j++) kvc[j] = km[cc[j]];
            pl_quot(zc, kvc, mm, qmax, sy, rawc);
            for (p = sy; (p = (uint8_t *)memchr(p, PESC, (size_t)(sy + mm - p))) != NULL; p++) {      /* the whole z of these values goes to the side list */
                if (ne == emax) return 0;
                sacc |= (uint64_t)zc[p - sy] << snb; snb += 17; memcpy(side + spos, &sacc, 8); spos += snb >> 3; sacc >>= (snb & 56); snb &= 7; ne++;
            }
#if defined(PL_X86)
            if (pl_cpu()) pl_pack_bmi2(rawc, kvc, mm, rawd, &bits); else
#endif
            pl_pack_c(rawc, kvc, mm, rawd, &bits);
        }
        if (bits.nb) { memcpy(rawd + bits.pos, &bits.acc, 8); bits.pos++; }
        if (snb) { memcpy(side + spos, &sacc, 8); spos++; }
        out[0] = 8; memcpy(out + 1, kt, 256); ne32 = (uint32_t)ne; memcpy(out + 257, &ne32, 4); rl = (uint32_t)bits.pos; memcpy(out + 261, &rl, 4);
        o = 265 + bits.pos; memcpy(out + o, side, spos); o += spos;
        memset(lens, 0, NS); memcpy(lens, dlens, PESC + 1); na = PESC + 1; used = 2;
    } else {
        uint8_t *restrict rawd = out + 1; uint32_t *restrict h0 = hs[0][0], *restrict h1 = hs[1][0], *restrict h2 = hs[2][0], *restrict h3 = hs[3][0];
        for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));
        pl_split16(T, n, sym, rawd);
        for (i = 0; i + 4 <= n; i += 4) { h0[sym[i]]++; h1[sym[i + 1]]++; h2[sym[i + 2]]++; h3[sym[i + 3]]++; }
        for (; i < n; i++) h0[sym[i]]++;
        out[0] = 7; o = 1 + n;
        for (c = 0; c < NS; c++) { h[c] = hs[0][0][c] + hs[1][0][c] + hs[2][0][c] + hs[3][0][c]; if (h[c]) { used++; na = c + 1; } }
        if (used > 1) {
            uint64_t hb = huff_lengths(h, NS, HMAXS, lens), rb = cost_row(h, NS) >> 16;
            if (hb * 100 > rb * 103 + n) return 0;                              /* same rule for SINGLE, on the whole block */
        }
    }
    if (used > 1) {
        huff_codes(lens, NS, S->hc[0]); out[o++] = 0; out[o++] = (uint8_t)(na - 1); memcpy(out + o, lens, (size_t)na); o += (size_t)na; o += pl_put_codes(sym, n, S->hc[0], out + o);
    } else { out[o++] = 1; out[o++] = sym[0]; }
    memset(out + o, 0, 8);
    return o;
}
static int dec_planes16(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n, int mode)
{
    size_t o, used; uint8_t *restrict sym = S->sym;
    if (mode == 7) {
        const uint8_t *restrict raw = in;
        if (blen < n || pl_get_codes(S, in + n, blen - n, &used, sym, n)) return 1;
        pl_join16(sym, raw, n, T);
        return 0;
    }
    {
        uint32_t km[256], zc[PCH], ne, rl, left; const uint8_t *kt, *raw, *side; size_t pos = 0, spos = 0, lim, i0; uint64_t sl; int c;
        if (!R || blen < 264) return 1;
        kt = in;
        for (c = 0; c < 256; c++) { if (kt[c] > 16) return 1; km[c] = ((1u << kt[c]) - 1) << 8 | kt[c]; }
        memcpy(&ne, in + 256, 4); memcpy(&rl, in + 260, 4); o = 264;
        if (rl > blen - o) return 1;
        raw = in + o; o += rl; lim = (size_t)rl * 8;
        sl = ((uint64_t)ne * 17 + 7) / 8; if (sl > blen - o) return 1;
        side = in + o; o += (size_t)sl; left = ne;
        PROF_AT(-1);
        if (pl_get_codes(S, in + o, blen - o, &used, sym, n)) return 1;
        PROF_AT(0);
        for (i0 = 0; i0 < n; i0 += PCH) {
            size_t mm = n - i0 < PCH ? n - i0 : PCH; const uint8_t *restrict Rc = R + 2 * i0, *restrict sy = sym + i0; uint8_t *restrict Tc = T + 2 * i0;
#if defined(PL_X86)
#if !defined(FDL4_NO_FX)
            if (pl_cpu() ? pl_rawz_avx2(Rc, sy, mm, km, raw, lim, &pos, zc) : pl_rawz_c(Rc, sy, mm, km, raw, lim, &pos, zc)) return 1;
#else
            if (pl_cpu() ? pl_rawz_bmi2(Rc, sy, mm, km, raw, lim, &pos, zc) : pl_rawz_c(Rc, sy, mm, km, raw, lim, &pos, zc)) return 1;
#endif
#else
            if (pl_rawz_c(Rc, sy, mm, km, raw, lim, &pos, zc)) return 1;
#endif
            PROF_AT(1);
            if (left) { const uint8_t *p = sy, *pe = sy + mm; while (left && (p = (const uint8_t *)memchr(p, PESC, (size_t)(pe - p))) != NULL) { uint32_t w; memcpy(&w, side + (spos >> 3), 4); zc[p - sy] = (w >> (spos & 7)) & 0x1FFFFu; spos += 17; left--; p++; } }
            PROF_AT(2);
            pl_undiff16(zc, Rc, mm, Tc);
            PROF_AT(3);
        }
        return 0;
    }
}
#endif

/* ---- mode 13: compact DELTA with a wider symbol ----
   One rANS symbol per value = (sign flipped?, bit length of z, the two bits below its leading one), in the context of the
   reference's exponent class, where z = zigzag(magnitude(target) - magnitude(reference)); the remaining low bits of z are raw.
   Against mode 0 (bit length of the ordered-integer difference only): the two extra bits are far from uniform, and a value
   whose sign changed (a small weight crossing zero) no longer looks like a jump across the whole number line.
   Tables per class: kind byte (0 = list of the symbols in use, 1 = bitmap), then 11-bit (frequency - 1) fields. */
#define XSH (FD_W == 16 ? 6 : 7)
#define XH (1u << XSH)
static size_t FN(enc_block_x)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
    size_t i, o = 0, rawlen, up; int c, s, j, ncls, k; uint8_t *restrict raw = S->tmp, *restrict sym = S->sym, *restrict cx = S->cx; uint16_t f[NS], used = 0;
    uint8_t map[256]; uint64_t cd = 0, cs, rawbits = 0, tot[NC]; int own[MAXOWN]; uint32_t (*restrict hx)[NC][NS] = S->hx;
    memset(S->hx, 0, sizeof(S->hx)); memset(S->hs[0], 0, sizeof(S->hs[0]));
#pragma clang loop vectorize(disable) interleave(disable)
    for (i = 0; i < n; i++) {
        uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i), fl = (t ^ r) >> (FD_W - 1);
        int64_t d = (int64_t)(t & MAGMASK) - (int64_t)(r & MAGMASK); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
        unsigned sh = (unsigned)(61 - __builtin_clzll(z | 4)), sv = (4 * sh + (unsigned)(z >> sh)) | (fl << XSH), e = EF(r);
        sym[i] = (uint8_t)sv; cx[i] = (uint8_t)e; hx[i & 1][e][sv]++;
    }
    for (i = 0; i < n; i += 16) S->hs[0][0][EF(FN(rd)(T, i))]++;
    for (c = 0; c < NC; c++) {
        for (s = 0; s < NS; s++) { uint32_t v = S->hx[0][c][s] += S->hx[1][c][s]; unsigned q = ((unsigned)s & (XH - 1)) >> 2; rawbits += (uint64_t)v * (q ? q - 1 : 0); }
        cd += cost_row(S->hx[0][c], NS);
    }
    cs = cost_row(S->hs[0][0], NS);
    if ((cd >> 16) + rawbits > 16 * (cs >> 16) + (uint64_t)n * (SK + 1)) return 0;        /* coding without the reference is smaller */
    for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NS; s++) tot[c] += S->hx[0][c][s]; }
    for (k = 0; k < MAXOWN; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
    ncls = k; memset(map, ncls, 256);
    for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
    memset(S->hmx, 0, sizeof(S->hmx));
    for (c = 0; c < NC; c++) for (s = 0; s < NS; s++) S->hmx[map[c]][s] += S->hx[0][c][s];
    {
        uint64_t acc = 0; unsigned nb = 0; size_t pos = 0;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = (int64_t)(t & MAGMASK) - (int64_t)(r & MAGMASK); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            unsigned q = ((unsigned)sym[i] & (XH - 1)) >> 2, len = q ? q - 1 : 0;
            acc |= (z & (((uint64_t)1 << len) - 1)) << nb; nb += len; memcpy(raw + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
        }
        if (nb) { memcpy(raw + pos, &acc, 8); pos++; }
        rawlen = pos;
    }
    out[o++] = 13; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
    up = o; o += 2;
    for (c = 0; c <= ncls; c++) {
        int kk = 0; uint64_t acc = 0; unsigned nb = 0;
        if (!normalise(S->hmx[c], NS, f)) continue;
        build_enc(S, c, f, NS); used++; out[o++] = (uint8_t)c;
        for (s = 0; s < NS; s++) kk += f[s] != 0;
        if (kk <= NS / 8) { out[o++] = 0; out[o++] = (uint8_t)(kk - 1); for (s = 0; s < NS; s++) if (f[s]) out[o++] = (uint8_t)s; }
        else { out[o++] = 1; memset(out + o, 0, NS / 8); for (s = 0; s < NS; s++) if (f[s]) out[o + (s >> 3)] |= (uint8_t)(1u << (s & 7)); o += NS / 8; }
        for (s = 0; s < NS; s++) if (f[s]) { acc |= (uint64_t)(f[s] - 1u) << nb; nb += 11; while (nb >= 8) { out[o++] = (uint8_t)acc; acc >>= 8; nb -= 8; } }
        if (nb) out[o++] = (uint8_t)acc;
    }
    memcpy(out + up, &used, 2);
    {
        uint16_t *restrict p = S->words + S->wcap; uint32_t len, x[NL]; const Enc (*restrict en)[NS] = (const Enc (*)[NS])S->enc; int q;
#define ENT(ii) (&en[map[cx[ii]]][sym[ii]])
        for (q = 0; q < NL; q++) x[q] = RL;
        i = n;
        while (i & (NL - 1)) { i--; x[i & (NL - 1)] = put16(x[i & (NL - 1)], &p, ENT(i)); }
        while (i) { i -= NL; for (q = NL; q-- > 0;) x[q] = put16(x[q], &p, ENT(i + q)); }
#undef ENT
        memcpy(out + o, x, 4 * NL); o += 4 * NL;
        len = (uint32_t)((S->words + S->wcap - p) * 2);
        memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    }
    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);
    return o;
}
static int FN(dec_block_x)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n)
{
    size_t i, o = 1, bp = 0, bits = 0; int c, s, j, u, q_, ncls; uint16_t used; uint32_t len, x[NL]; const uint8_t *p, *pend, *raw;
    uint8_t map[256], have[MAXOWN + 1]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;
    if (!R || blen < o + 1) return 1;
    memset(have, 0, sizeof(have));
    ncls = in[o++]; if (ncls > MAXOWN || blen < o + (size_t)ncls + 2) return 1;
    memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        Dec *d; uint32_t fq[NS], cum = 0, tot = 0; uint8_t list[NS]; int kind, k, q; uint64_t acc = 0; unsigned nb = 0;
        if (blen < o + 3) return 1;
        c = in[o++]; kind = in[o++]; if (c > ncls || kind > 1) return 1;
        memset(fq, 0, sizeof(fq));
        if (kind == 0) { k = in[o++] + 1; if (blen < o + (size_t)k) return 1; memcpy(list, in + o, (size_t)k); o += (size_t)k; }
        else { if (blen < o + NS / 8) return 1; k = 0; for (s = 0; s < NS; s++) if ((in[o + (s >> 3)] >> (s & 7)) & 1) list[k++] = (uint8_t)s; o += NS / 8; if (!k) return 1; }
        if (blen < o + ((size_t)k * 11 + 7) / 8) return 1;
        for (j = 0; j < k; j++) { while (nb < 11) { acc |= (uint64_t)in[o++] << nb; nb += 8; } fq[list[j]] += (uint32_t)(acc & 0x7FF) + 1; acc >>= 11; nb -= 11; }
        for (s = 0; s < NS; s++) tot += fq[s];
        if (tot != TOT) return 1;
        d = &S->dec[c];
        for (s = 0; s < NS; s++) { d->fc[s] = fq[s] | (cum << 16); for (q = 0; q < (int)fq[s]; q++) d->slot[cum + (uint32_t)q] = (uint8_t)s; cum += fq[s]; }
        have[c] = 1;
    }
    for (c = 0; c <= ncls; c++) if (!have[c]) { Dec *d = &S->dec[c]; memset(d->fc, 0, sizeof(d->fc)); d->fc[0] = TOT; memset(d->slot, 0, TOT); }
    if (blen < o + 4 * NL + 4) return 1;
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4;
    if (len > blen - o) return 1;
    p = in + o; pend = p + len; raw = pend;
#define TAB(ii) (&dt[map[EF(FN(rd)(R, ii))]])
    i = 0;
    for (;;) { size_t g = (n - i) / NL, r2 = (size_t)(pend - p) / (2 * NL), k; if (r2 < g) g = r2; if (g < 8) break; for (k = 0; k < g; k++, i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); }
    for (; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); if (p > pend) return 1; }
    for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]); }
#undef TAB
    if (p > pend) return 1;
    {   /* per symbol: how many raw bits follow, and the leading bits of z already shifted into place; the sign flip moved to the sign bit */
        uint8_t lt[256]; uint64_t ht[256]; uint32_t ft[256]; unsigned sv;
        for (sv = 0; sv < 256; sv++) {
            unsigned s2 = sv & (XH - 1), q = s2 >> 2, ln = q ? q - 1 : 0, hi = q ? (4u | (s2 & 3u)) : s2;
            lt[sv] = (uint8_t)ln; ht[sv] = (uint64_t)hi << ln; ft[sv] = ((sv >> XSH) & 1u) << (FD_W - 1);
        }
        for (i = 0; i < n; i++) bits += lt[sym[i]];              /* raw bits this block will read: they must be there */
        if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i); unsigned sv2 = sym[i], ln = lt[sv2]; uint64_t w, z; int64_t d;
            memcpy(&w, raw + (bp >> 3), 8); z = ht[sv2] | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, ((r ^ ft[sv2]) & (MAGMASK + 1u)) | ((uint32_t)((int64_t)(r & MAGMASK) + d) & MAGMASK));
        }
    }
    return 0;
}
#undef XSH
#undef XH

static size_t FN(enc_block)(Scratch *S, const uint8_t *T, const uint8_t *R, size_t n, uint8_t *out)
{
#if FD_W == 16
    if (S->level != 1) { size_t pl = enc_planes16(S, T, R, n, out); if (pl) return pl; }      /* 0: this block goes to the compact coder below */
#endif
    {
    size_t i, o = 0, rawlen = 0; int mode = 1, c, s, l, nctx, j, ncls = 0; uint8_t *restrict raw = S->tmp, *restrict sym = S->sym, *restrict cx = S->cx; uint16_t f[NS], used = 0; size_t up;
    uint8_t map[256]; uint64_t cd = 0, cs = 0, rawbits = 0; int fast = FD_W == 32 && S->level != 1;
    if (R && S->level == 1 && n >= 4096) { size_t xo = FN(enc_block_x)(S, T, R, n, out); if (xo) return xo; R = NULL; }   /* 0: coding without the reference is smaller; under 4096 values the tables of the wider symbol cost more than it saves */
    if (R) {
        uint32_t (*restrict hd)[NC][NSD] = S->hd;
        memset(S->hd, 0, sizeof(S->hd)); memset(S->hs[0], 0, sizeof(S->hs[0]));
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63);
            unsigned L = (unsigned)(64 - __builtin_clzll(z | 1)) - (unsigned)(z == 0), e = EF(r);
            sym[i] = (uint8_t)L; cx[i] = (uint8_t)e; hd[i & 3][e][L]++;
        }
        for (i = 0; i < n; i += 16) S->hs[0][0][EF(FN(rd)(T, i))]++;
        for (c = 0; c < NC; c++) {
            for (s = 0; s < NSD; s++) { S->hd[0][c][s] += S->hd[1][c][s] + S->hd[2][c][s] + S->hd[3][c][s]; rawbits += (uint64_t)S->hd[0][c][s] * (unsigned)(s - (s != 0)); }
            cd += cost_row(S->hd[0][c], NSD);
        }
        cs = cost_row(S->hs[0][0], NS);
        mode = (cd >> 16) + rawbits <= 16 * (cs >> 16) + (uint64_t)n * (SK + 1) ? 0 : 1;
    }
    if (mode == 0) {
        /* at most MAXOWN exponent classes get a table of their own (the most frequent); all others share one */
        uint64_t tot[NC]; int own[MAXOWN], k;
        for (c = 0; c < NC; c++) { tot[c] = 0; for (s = 0; s < NSD; s++) tot[c] += S->hd[0][c][s]; }
        for (k = 0; k < MAXOWN; k++) { int best = -1; for (c = 0; c < NC; c++) if (tot[c] && (best < 0 || tot[c] > tot[best])) best = c; if (best < 0) break; own[k] = best; tot[best] = 0; }
        ncls = k; memset(map, ncls, 256);
        for (j = 0; j < ncls; j++) map[own[j]] = (uint8_t)j;
        memset(S->hm, 0, sizeof(S->hm));
        for (c = 0; c < NC; c++) for (s = 0; s < NSD; s++) S->hm[map[c]][s] += S->hd[0][c][s];
        if (fast) {
            uint64_t hb = 0; uint8_t lens[MAXOWN + 1][NSD];
            for (c = 0; c <= ncls; c++) hb += huff_lengths(S->hm[c], NSD, HMAXD, lens[c]);
            if ((hb + rawbits) * 100 <= ((cd >> 16) + rawbits) * 103) {          /* prefix codes cost at most 3% more than the compact coder: take the fast mode */
                out[o++] = 2; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
                for (c = 0; c <= ncls; c++) { memcpy(out + o, lens[c], NSDW); o += NSDW; huff_codes(lens[c], NSD, S->hc[c]); }
                return FN(emit_fast)(S, T, R, n, out, o, map, 1);
            }
        }
        {   /* compact DELTA: raw bits now */
            uint64_t acc = 0; unsigned nb = 0; size_t pos = 0;
#pragma clang loop vectorize(disable) interleave(disable)
            for (i = 0; i < n; i++) {
                uint32_t t = FN(rd)(T, i), r = FN(rd)(R, i); int64_t d = FN(ordv)(t) - FN(ordv)(r); uint64_t z = ((uint64_t)d << 1) ^ (uint64_t)(d >> 63); unsigned L = sym[i], len = L - (L != 0);
                acc |= (z & (((uint64_t)1 << len) - 1)) << nb; nb += len; memcpy(raw + pos, &acc, 8); pos += nb >> 3; acc >>= (nb & 56); nb &= 7;
            }
            if (nb) { memcpy(raw + pos, &acc, 8); pos++; }
            rawlen = pos;
        }
        out[o++] = 0; out[o++] = (uint8_t)ncls; for (j = 0; j < ncls; j++) out[o++] = (uint8_t)own[j];
        nctx = ncls + 1; l = NSD;
    } else {
        uint32_t (*restrict hs)[64][NS] = S->hs;
        /* SINGLE uses only context 0. The fast path reads its exponent
           directly from T, so only materialize sym and cx for rANS. */
        for (c = 0; c < 4; c++) memset(hs[c][0], 0, sizeof(hs[c][0]));
        for (i = 0; i + 4 <= n; i += 4) {
            hs[0][0][EF(FN(rd)(T, i))]++;
            hs[1][0][EF(FN(rd)(T, i+1))]++;
            hs[2][0][EF(FN(rd)(T, i+2))]++;
            hs[3][0][EF(FN(rd)(T, i+3))]++;
        }
        for (; i < n; i++) hs[i & 3][0][EF(FN(rd)(T, i))]++;
        for (s = 0; s < NS; s++) hs[0][0][s] += hs[1][0][s] + hs[2][0][s] + hs[3][0][s];
        memset(map, 0, 256);
        if (fast) {
            uint8_t lens[NS]; uint64_t hb = huff_lengths(hs[0][0], NS, HMAXS, lens), rb = cost_row(hs[0][0], NS) >> 16;
            if (hb * 100 <= rb * 103 + (uint64_t)n) {                             /* within 3% of the compact coder (plus 1 bit per 100 values of slack) */
                out[o++] = 3; memcpy(out + o, lens, NS); o += NS; huff_codes(lens, NS, S->hc[0]);
                return FN(emit_fast)(S, T, NULL, n, out, o, map, 0);
            }
        }
        {
            uint32_t mm = (1u << SK) - 1;
            memset(cx, 0, n);
            for (i = 0; i < n; i++) {
                uint32_t t = FN(rd)(T, i), v = ((t & mm) << 1) | (t >> (FD_W - 1));
                sym[i] = (uint8_t)EF(t);
#if FD_W == 16
                raw[i] = (uint8_t)v;
#else
                memcpy(raw + 3 * i, &v, 4);
#endif
            }
            rawlen = n * RAWB;
        }
        out[o++] = 1; nctx = 1; l = NS;
    }
    up = o; o += 2;
    for (c = 0; c < nctx; c++) {
        uint16_t k = 0; size_t kp;
        if (!normalise(mode ? S->hs[0][c] : S->hm[c], l, f)) continue;
        build_enc(S, c, f, l); used++; out[o++] = (uint8_t)c; kp = o; o += 2;
        for (s = 0; s < l; s++) if (f[s]) { out[o++] = (uint8_t)s; memcpy(out + o, &f[s], 2); o += 2; k++; }
        memcpy(out + kp, &k, 2);
    }
    memcpy(out + up, &used, 2);
    {
        uint16_t *restrict p = S->words + S->wcap; uint32_t len, x[NL]; const Enc (*restrict en)[NS] = (const Enc (*)[NS])S->enc; int q;
#define ENT(ii) (&en[map[cx[ii]]][sym[ii]])
        for (q = 0; q < NL; q++) x[q] = RL;
        i = n;
        while (i & (NL - 1)) { i--; x[i & (NL - 1)] = put16(x[i & (NL - 1)], &p, ENT(i)); }
        while (i) { i -= NL; for (q = NL; q-- > 0;) x[q] = put16(x[q], &p, ENT(i + q)); }
#undef ENT
        memcpy(out + o, x, 4 * NL); o += 4 * NL;
        len = (uint32_t)((S->words + S->wcap - p) * 2);
        memcpy(out + o, &len, 4); o += 4; memcpy(out + o, p, len); o += len;
    }
    memcpy(out + o, raw, rawlen); o += rawlen; memset(out + o, 0, 8);
    return o;
    }
}

/* Decodes one block of blen bytes. Returns non-zero when the block is not a valid one; it never reads more than PADB bytes
   past the block (the caller guarantees those are readable) and never writes outside T[0..n). */
static int FN(dec_block)(Scratch *S, const uint8_t *in, size_t blen, const uint8_t *R, uint8_t *restrict T, size_t n)
{
    size_t i, o = 0; int mode, c, s, j, u, q_, one = -1, nclsd = 0; uint16_t used; uint32_t len, x[NL]; const uint8_t *p, *pend, *raw;
    uint8_t map[256], have[MAXOWN + 1]; uint8_t *restrict sym = S->sym; const Dec *restrict dt = S->dec;
    if (blen < 1) return 1;
    mode = in[o++]; memset(have, 0, sizeof(have));
    if (mode == 13) return FN(dec_block_x)(S, in, blen, R, T, n);
#if FD_W == 16
    if (mode == 7 || mode == 8) return dec_planes16(S, in + 1, blen - 1, R, T, n, mode);
    if (mode > 1) return 1;                                 /* 16-bit blocks are compact (0, 1) or planes (7, 8) */
#endif
    if (mode > 3 || ((mode == 0 || mode == 2) && !R)) return 1;
    if (mode == 0 || mode == 2) {
        int ncls; if (blen < o + 1) return 1;
        ncls = in[o++]; if (ncls > MAXOWN || blen < o + (size_t)ncls) return 1;
        memset(map, ncls, 256); for (j = 0; j < ncls; j++) map[in[o++]] = (uint8_t)j;
        nclsd = ncls;
        if (mode == 2) {
            if (blen < o + (size_t)(ncls + 1) * NSDW) return 1;
            for (c = 0; c <= ncls; c++) { huff_table(in + o, NSDW, HMAXD, S->htd[c]); o += NSDW; }
            return FN(read_fast)(S, in + o, blen - o, R, T, n, map, 1);
        }
    } else memset(map, 0, 256);
    if (mode == 3) { if (blen < o + NS) return 1; huff_table(in + o, NS, HMAXS, S->ht0); o += NS; return FN(read_fast)(S, in + o, blen - o, NULL, T, n, map, 0); }
    if (blen < o + 2) return 1;
    memcpy(&used, in + o, 2); o += 2;
    for (u = 0; u < used; u++) {
        uint16_t k; Dec *d; uint16_t fq[NS]; uint32_t cum = 0, tot = 0; int q;
        if (blen < o + 3) return 1;
        c = in[o++]; memcpy(&k, in + o, 2); o += 2;
        if (c > (mode ? 0 : nclsd) || k > NS || blen < o + (size_t)k * 3) return 1;
        d = &S->dec[c]; memset(fq, 0, sizeof(fq));
        for (j = 0; j < k; j++) { s = in[o++]; memcpy(&fq[s], in + o, 2); o += 2; if (!mode && s >= NSDW) return 1; }
        for (s = 0; s < NS; s++) tot += fq[s];
        if (tot != TOT) return 1;                               /* a table must cover the whole range */
        for (s = 0; s < NS; s++) { d->fc[s] = (uint32_t)fq[s] | (cum << 16); for (q = 0; q < fq[s]; q++) { d->slot[cum + q] = (uint8_t)s; if (MERGED && used == 1) S->mt[cum + q] = (uint32_t)s | ((uint32_t)fq[s] << 8) | ((uint32_t)q << 20); } cum += fq[s]; }
        one = c; have[c] = 1;
    }
    if (mode) { if (!(used == 1 && one == 0)) return 1; }
    else for (c = 0; c <= nclsd; c++) if (!have[c]) { Dec *d = &S->dec[c]; memset(d->fc, 0, sizeof(d->fc)); d->fc[0] = TOT; memset(d->slot, 0, TOT); }   /* class without a table: a harmless one */
    if (blen < o + 4 * NL + 4) return 1;
    memcpy(x, in + o, 4 * NL); o += 4 * NL; memcpy(&len, in + o, 4); o += 4;
    if (len > blen - o) return 1;
    p = in + o; pend = p + len; raw = pend;
#define TAB(ii) (&dt[map[mode ? 0u : EF(FN(rd)(R, ii))]])
    if (MERGED && mode == 1) {
        const uint32_t *restrict mt = S->mt;
        i = 0;
        for (;;) { size_t g = (n - i) / NL, r2 = (size_t)(pend - p) / (2 * NL), k; if (r2 < g) g = r2; if (g < 8) break; for (k = 0; k < g; k++, i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = getm(x[q_], &p, mt, &sym[i + q_]); }
        for (; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = getm(x[q_], &p, mt, &sym[i + q_]); if (p > pend) return 1; }
        for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = getm(x[i & (NL - 1)], &p, mt, &sym[i]); }
    } else {
        i = 0;
        for (;;) { size_t g = (n - i) / NL, r2 = (size_t)(pend - p) / (2 * NL), k; if (r2 < g) g = r2; if (g < 8) break; for (k = 0; k < g; k++, i += NL) for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); }
        for (; i + NL <= n; i += NL) { for (q_ = 0; q_ < NL; q_++) x[q_] = get16(x[q_], &p, TAB(i + q_), &sym[i + q_]); if (p > pend) return 1; }
        for (; i < n; i++) { if (p > pend) return 1; x[i & (NL - 1)] = get16(x[i & (NL - 1)], &p, TAB(i), &sym[i]); }
    }
#undef TAB
    if (p > pend) return 1;
    if (mode == 0) {
        size_t bp = 0, bits = 0;
        for (i = 0; i < n; i++) bits += (size_t)sym[i] - (size_t)(sym[i] != 0);      /* raw bits this block will read: they must be there */
        if ((bits + 7) / 8 > blen - (size_t)(raw - in)) return 1;
#pragma clang loop vectorize(disable) interleave(disable)
        for (i = 0; i < n; i++) {
            uint32_t r = FN(rd)(R, i); unsigned L = sym[i], nz = L != 0, ln = L - nz; uint64_t w, z; int64_t d;
            memcpy(&w, raw + (bp >> 3), 8); z = ((uint64_t)nz << ln) | ((w >> (bp & 7)) & (((uint64_t)1 << ln) - 1)); bp += ln;
            d = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            FN(wr)(T, i, FN(unord)(FN(ordv)(r) + d));
        }
    } else {
        if (blen - (size_t)(raw - in) < n * RAWB) return 1;
        for (i = 0; i < n; i++) {
            uint32_t e = sym[i], v;
#if FD_W == 16
            v = raw[i];
#else
            memcpy(&v, raw + 3 * i, 4); v &= 0xFFFFFFu;
#endif
            FN(wr)(T, i, ((v & 1u) << (FD_W - 1)) | (e << SK) | (v >> 1));
        }
    }
    return 0;
}
#undef UT
#undef ST
#undef MAGMASK
#undef ESHIFT
#undef RAWB
#undef EF
#undef SK
#undef FN
#undef CAT
#undef CAT_
#undef FD_W
