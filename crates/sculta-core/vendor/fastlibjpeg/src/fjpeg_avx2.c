#include "fjpeg_huff_inline.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>
#include <string.h>

/* ---------------- AVX2 64-Byte (2x-Unrolled) Speculative-Store 0xFF Byte-Stuffer ---------------- */

uint8_t *fjpeg_stuff_ff_avx2(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    const __m256i vff = _mm256_set1_epi8((char)0xFF);

    while (src + 64 <= end) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + 0));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + 32));
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vff));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vff));
        uint64_t mask = (uint64_t)m0 | ((uint64_t)m1 << 32);
        _mm256_storeu_si256((__m256i *)(dst + 0), v0);
        _mm256_storeu_si256((__m256i *)(dst + 32), v1);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 64;
            src += 64;
        } else {
            int k = __builtin_ctzll(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    while (src + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)src);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vff));
        _mm256_storeu_si256((__m256i *)dst, v);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 32;
            src += 32;
        } else {
            int k = __builtin_ctz(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    const __m128i vff16 = _mm256_castsi256_si128(vff);
    while (src + 16 <= end) {
        __m128i v = _mm_loadu_si128((const __m128i *)src);
        uint32_t mask = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, vff16));
        _mm_storeu_si128((__m128i *)dst, v);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 16;
            src += 16;
        } else {
            int k = __builtin_ctz(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    while (src < end) {
        uint8_t b = *src++;
        *dst++ = b;
        if (FJPEG_UNLIKELY(b == 0xFF)) *dst++ = 0x00;
    }
    return dst;
}

/* Fused AVX2 64-byte (2x-unrolled) bit-shifted 0xFF byte-stuffer (for zero-DRI multi-threaded stitching) */
uint8_t *fjpeg_stuff_ff_shifted_avx2(uint8_t *FJPEG_RESTRICT dst, const uint8_t **p_src,
                                     const uint8_t *end, uint32_t s) {
    const uint8_t *src = *p_src;
    const __m128i v_rsh = _mm_cvtsi32_si128((int)s);
    const __m128i v_lsh = _mm_cvtsi32_si128((int)(8u - s));
    const __m256i m_lo  = _mm256_set1_epi8((char)(0xFFu >> s));
    const __m256i m_hi  = _mm256_set1_epi8((char)((0xFFu << (8u - s)) & 0xFFu));
    const __m256i vff   = _mm256_set1_epi8((char)0xFF);

    while (src + 64 <= end) {
        __m256i c0 = _mm256_loadu_si256((const __m256i *)(src +  0));
        __m256i p0 = _mm256_loadu_si256((const __m256i *)(src -  1));
        __m256i c1 = _mm256_loadu_si256((const __m256i *)(src + 32));
        __m256i p1 = _mm256_loadu_si256((const __m256i *)(src + 31));
        __m256i o0 = _mm256_or_si256(_mm256_and_si256(_mm256_srl_epi16(c0, v_rsh), m_lo),
                                     _mm256_and_si256(_mm256_sll_epi16(p0, v_lsh), m_hi));
        __m256i o1 = _mm256_or_si256(_mm256_and_si256(_mm256_srl_epi16(c1, v_rsh), m_lo),
                                     _mm256_and_si256(_mm256_sll_epi16(p1, v_lsh), m_hi));
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(o0, vff));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(o1, vff));
        uint64_t mask = (uint64_t)m0 | ((uint64_t)m1 << 32);
        _mm256_storeu_si256((__m256i *)(dst +  0), o0);
        _mm256_storeu_si256((__m256i *)(dst + 32), o1);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 64;
            src += 64;
        } else {
            int k = __builtin_ctzll(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    while (src + 32 <= end) {
        __m256i cur  = _mm256_loadu_si256((const __m256i *)src);
        __m256i prev = _mm256_loadu_si256((const __m256i *)(src - 1));
        __m256i lo   = _mm256_and_si256(_mm256_srl_epi16(cur, v_rsh), m_lo);
        __m256i hi   = _mm256_and_si256(_mm256_sll_epi16(prev, v_lsh), m_hi);
        __m256i out  = _mm256_or_si256(lo, hi);
        uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(out, vff));
        _mm256_storeu_si256((__m256i *)dst, out);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 32;
            src += 32;
        } else {
            int k = __builtin_ctz(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    *p_src = src;
    return dst;
}

/* ---------------- AVX2 2-Block Parallel In-Lane 8x8 Transpose ---------------- */

#define AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    __m256i _t0 = _mm256_unpacklo_epi16(r0, r1); \
    __m256i _t1 = _mm256_unpackhi_epi16(r0, r1); \
    __m256i _t2 = _mm256_unpacklo_epi16(r2, r3); \
    __m256i _t3 = _mm256_unpackhi_epi16(r2, r3); \
    __m256i _t4 = _mm256_unpacklo_epi16(r4, r5); \
    __m256i _t5 = _mm256_unpackhi_epi16(r4, r5); \
    __m256i _t6 = _mm256_unpacklo_epi16(r6, r7); \
    __m256i _t7 = _mm256_unpackhi_epi16(r6, r7); \
    \
    __m256i _u0 = _mm256_unpacklo_epi32(_t0, _t2); \
    __m256i _u1 = _mm256_unpackhi_epi32(_t0, _t2); \
    __m256i _u2 = _mm256_unpacklo_epi32(_t1, _t3); \
    __m256i _u3 = _mm256_unpackhi_epi32(_t1, _t3); \
    __m256i _u4 = _mm256_unpacklo_epi32(_t4, _t6); \
    __m256i _u5 = _mm256_unpackhi_epi32(_t4, _t6); \
    __m256i _u6 = _mm256_unpacklo_epi32(_t5, _t7); \
    __m256i _u7 = _mm256_unpackhi_epi32(_t5, _t7); \
    \
    r0 = _mm256_unpacklo_epi64(_u0, _u4); \
    r1 = _mm256_unpackhi_epi64(_u0, _u4); \
    r2 = _mm256_unpacklo_epi64(_u1, _u5); \
    r3 = _mm256_unpackhi_epi64(_u1, _u5); \
    r4 = _mm256_unpacklo_epi64(_u2, _u6); \
    r5 = _mm256_unpackhi_epi64(_u2, _u6); \
    r6 = _mm256_unpacklo_epi64(_u3, _u7); \
    r7 = _mm256_unpackhi_epi64(_u3, _u7); \
} while (0)

/* ---------------- AVX2 2-Block Parallel 4x4 Direct vpmaddwd ISLOW 1D FDCT ---------------- */

#define PACK_S16_PAIR(lo16, hi16) \
    ((int)(((uint32_t)(uint16_t)(int16_t)(hi16) << 16) | (uint32_t)(uint16_t)(int16_t)(lo16)))

#define REP8_I32(x) { (x),(x),(x),(x),(x),(x),(x),(x) }
static FJPEG_ALIGN(32) const int32_t avx2_fdct_ce2[8] = REP8_I32(PACK_S16_PAIR(  4433, 10703));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_ce6[8] = REP8_I32(PACK_S16_PAIR(-10704,  4433));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c7a[8] = REP8_I32(PACK_S16_PAIR(-11363,  9633));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c7b[8] = REP8_I32(PACK_S16_PAIR( -6436,  2260));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c5a[8] = REP8_I32(PACK_S16_PAIR(  9633,  2261));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c5b[8] = REP8_I32(PACK_S16_PAIR(-11362,  6437));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c3a[8] = REP8_I32(PACK_S16_PAIR( -6436,-11362));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c3b[8] = REP8_I32(PACK_S16_PAIR( -2259,  9633));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c1a[8] = REP8_I32(PACK_S16_PAIR(  2260,  6437));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_c1b[8] = REP8_I32(PACK_S16_PAIR(  9633, 11363));
static FJPEG_ALIGN(32) const int32_t avx2_fdct_rnd11[8] = REP8_I32(1 << 10);
static FJPEG_ALIGN(32) const int32_t avx2_fdct_rnd15[8] = REP8_I32(1 << 14);

#define AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, SHIFT, IS_PASS1) do { \
    __m256i _t0 = _mm256_add_epi16(r0, r7); \
    __m256i _t7 = _mm256_sub_epi16(r0, r7); \
    __m256i _t1 = _mm256_add_epi16(r1, r6); \
    __m256i _t6 = _mm256_sub_epi16(r1, r6); \
    __m256i _t2 = _mm256_add_epi16(r2, r5); \
    __m256i _t5 = _mm256_sub_epi16(r2, r5); \
    __m256i _t3 = _mm256_add_epi16(r3, r4); \
    __m256i _t4 = _mm256_sub_epi16(r3, r4); \
    \
    __m256i _t10 = _mm256_add_epi16(_t0, _t3); \
    __m256i _t13 = _mm256_sub_epi16(_t0, _t3); \
    __m256i _t11 = _mm256_add_epi16(_t1, _t2); \
    __m256i _t12 = _mm256_sub_epi16(_t1, _t2); \
    \
    if (IS_PASS1) { \
        r0 = _mm256_slli_epi16(_mm256_add_epi16(_t10, _t11), 2); \
        r4 = _mm256_slli_epi16(_mm256_sub_epi16(_t10, _t11), 2); \
    } else { \
        __m256i _v2 = _mm256_set1_epi16(2); \
        r0 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(_t10, _t11), _v2), 2); \
        r4 = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_t10, _t11), _v2), 2); \
    } \
    \
    const __m256i *_prnd = (const __m256i *)((IS_PASS1) ? avx2_fdct_rnd11 : avx2_fdct_rnd15); \
    \
    /* Even part: r2 = (4433*t12 + 10703*t13 + rnd) >> SHIFT, r6 = (-10704*t12 + 4433*t13 + rnd) >> SHIFT */ \
    __m256i _e_lo = _mm256_unpacklo_epi16(_t12, _t13); \
    __m256i _e_hi = _mm256_unpackhi_epi16(_t12, _t13); \
    __m256i _e2l  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_e_lo, _mm256_load_si256((const __m256i *)avx2_fdct_ce2)), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _e2h  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_e_hi, _mm256_load_si256((const __m256i *)avx2_fdct_ce2)), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _e6l  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_e_lo, _mm256_load_si256((const __m256i *)avx2_fdct_ce6)), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _e6h  = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_e_hi, _mm256_load_si256((const __m256i *)avx2_fdct_ce6)), _mm256_load_si256(_prnd)), SHIFT); \
    r2 = _mm256_packs_epi32(_e2l, _e2h); \
    r6 = _mm256_packs_epi32(_e6l, _e6h); \
    \
    /* Odd part: exact 4x4 matrix via 2x vpmaddwd per output (memory-folded constants -> ZERO spills!) */ \
    __m256i _t45l = _mm256_unpacklo_epi16(_t4, _t5); \
    __m256i _t45h = _mm256_unpackhi_epi16(_t4, _t5); \
    __m256i _t67l = _mm256_unpacklo_epi16(_t6, _t7); \
    __m256i _t67h = _mm256_unpackhi_epi16(_t6, _t7); \
    \
    __m256i _o7l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45l, _mm256_load_si256((const __m256i *)avx2_fdct_c7a)), \
        _mm256_madd_epi16(_t67l, _mm256_load_si256((const __m256i *)avx2_fdct_c7b))), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _o7h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45h, _mm256_load_si256((const __m256i *)avx2_fdct_c7a)), \
        _mm256_madd_epi16(_t67h, _mm256_load_si256((const __m256i *)avx2_fdct_c7b))), _mm256_load_si256(_prnd)), SHIFT); \
    r7 = _mm256_packs_epi32(_o7l, _o7h); \
    \
    __m256i _o5l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45l, _mm256_load_si256((const __m256i *)avx2_fdct_c5a)), \
        _mm256_madd_epi16(_t67l, _mm256_load_si256((const __m256i *)avx2_fdct_c5b))), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _o5h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45h, _mm256_load_si256((const __m256i *)avx2_fdct_c5a)), \
        _mm256_madd_epi16(_t67h, _mm256_load_si256((const __m256i *)avx2_fdct_c5b))), _mm256_load_si256(_prnd)), SHIFT); \
    r5 = _mm256_packs_epi32(_o5l, _o5h); \
    \
    __m256i _o3l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45l, _mm256_load_si256((const __m256i *)avx2_fdct_c3a)), \
        _mm256_madd_epi16(_t67l, _mm256_load_si256((const __m256i *)avx2_fdct_c3b))), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _o3h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45h, _mm256_load_si256((const __m256i *)avx2_fdct_c3a)), \
        _mm256_madd_epi16(_t67h, _mm256_load_si256((const __m256i *)avx2_fdct_c3b))), _mm256_load_si256(_prnd)), SHIFT); \
    r3 = _mm256_packs_epi32(_o3l, _o3h); \
    \
    __m256i _o1l = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45l, _mm256_load_si256((const __m256i *)avx2_fdct_c1a)), \
        _mm256_madd_epi16(_t67l, _mm256_load_si256((const __m256i *)avx2_fdct_c1b))), _mm256_load_si256(_prnd)), SHIFT); \
    __m256i _o1h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32( \
        _mm256_madd_epi16(_t45h, _mm256_load_si256((const __m256i *)avx2_fdct_c1a)), \
        _mm256_madd_epi16(_t67h, _mm256_load_si256((const __m256i *)avx2_fdct_c1b))), _mm256_load_si256(_prnd)), SHIFT); \
    r1 = _mm256_packs_epi32(_o1l, _o1h); \
} while (0)

/* ---------------- AVX2 Double-vpmulhuw Quant + 10-vpshufb 2-Block Zigzag + nzmask ---------------- */

FJPEG_INLINE __m256i quant_row_avx2_m(__m256i c, const fjpeg_quant_t *qt, int row, __m256i *out_mag) {
    __m256i av   = _mm256_abs_epi16(c);
    __m256i sum  = _mm256_add_epi16(av, _mm256_load_si256((const __m256i *)qt->corr_256[row]));
    __m256i prod = _mm256_mulhi_epu16(sum, _mm256_load_si256((const __m256i *)qt->recip_256[row]));
    __m256i mag  = _mm256_mulhi_epu16(prod, _mm256_load_si256((const __m256i *)qt->scale_256[row]));
    *out_mag = mag;
    return _mm256_sign_epi16(mag, c);
}

#define SHUF16_256(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    _mm256_setr_epi8( \
        (char)(b0),(char)(b1),(char)(b2),(char)(b3),(char)(b4),(char)(b5),(char)(b6),(char)(b7), \
        (char)(b8),(char)(b9),(char)(b10),(char)(b11),(char)(b12),(char)(b13),(char)(b14),(char)(b15), \
        (char)(b0),(char)(b1),(char)(b2),(char)(b3),(char)(b4),(char)(b5),(char)(b6),(char)(b7), \
        (char)(b8),(char)(b9),(char)(b10),(char)(b11),(char)(b12),(char)(b13),(char)(b14),(char)(b15))

/* Verified 10-vpshufb 2-block in-lane zigzag + 64-bit LSB-first nzmask with bit 0 = val_ok (|AC| <= 63)!
 * Incremental _mo accumulation uses ONLY 1 YMM reg (saves 7 YMM regs vs holding _m0.._m7 -> ZERO spills!). */
#define AVX2_QUANT_ZZ_NZMASK_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt, dstA, dstB, nzA, nzB) do { \
    __m256i _mg, _mo; \
    r0 = quant_row_avx2_m(r0, qt, 0, &_mo); \
    _mo = _mm256_and_si256(_mo, _mm256_setr_epi16(0,-1,-1,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1,-1,-1,-1)); \
    r1 = quant_row_avx2_m(r1, qt, 1, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r2 = quant_row_avx2_m(r2, qt, 2, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r3 = quant_row_avx2_m(r3, qt, 3, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r4 = quant_row_avx2_m(r4, qt, 4, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r5 = quant_row_avx2_m(r5, qt, 5, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r6 = quant_row_avx2_m(r6, qt, 6, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    r7 = quant_row_avx2_m(r7, qt, 7, &_mg); _mo = _mm256_or_si256(_mo, _mg); \
    uint32_t _vok = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_set1_epi16(64), _mo)); \
    uint64_t _vokA = (uint64_t)((_vok & 0xFFFFu) == 0xFFFFu); \
    uint64_t _vokB = (uint64_t)((_vok >> 16) == 0xFFFFu); \
    \
    __m256i _vz = _mm256_setzero_si256(); \
    \
    /* z0: (0,0),(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2) */ \
    __m256i _z0a = _mm256_shuffle_epi8(r0, SHUF16_256( 0, 1, 2, 3,-1,-1,-1,-1,-1,-1, 4, 5, 6, 7,-1,-1)); \
    __m256i _z0b = _mm256_shuffle_epi8(r1, SHUF16_256(-1,-1,-1,-1, 0, 1,-1,-1, 2, 3,-1,-1,-1,-1, 4, 5)); \
    __m256i _z0  = _mm256_blend_epi16(_mm256_blend_epi16(_z0a, _z0b, 0x94), _mm256_slli_si256(r2, 6), 0x08); \
    \
    /* z1: (2,1),(3,0),(4,0),(3,1),(2,2),(1,3),(0,4),(0,5) */ \
    __m256i _t10 = _mm256_blend_epi16(_mm256_blend_epi16(r0, r1, 0x08), _mm256_blend_epi16(r2, r3, 0x01), 0x07); \
    __m256i _z1a = _mm256_shuffle_epi8(_t10, SHUF16_256( 2, 3, 0, 1,-1,-1,-1,-1, 4, 5, 6, 7, 8, 9,10,11)); \
    __m256i _z1b = _mm256_slli_si256(_mm256_blend_epi16(r4, r3, 0x02), 4); \
    __m256i _z1  = _mm256_blend_epi16(_z1a, _z1b, 0x0C); \
    _mm_store_si128((__m128i *)((dstA) +  0), _mm256_castsi256_si128(_z0)); \
    _mm_store_si128((__m128i *)((dstA) +  8), _mm256_castsi256_si128(_z1)); \
    _mm_store_si128((__m128i *)((dstB) +  0), _mm256_extracti128_si256(_z0, 1)); \
    _mm_store_si128((__m128i *)((dstB) +  8), _mm256_extracti128_si256(_z1, 1)); \
    uint32_t _b01 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_z0, _vz), _mm256_cmpeq_epi16(_z1, _vz))); \
    \
    /* z2: (1,4),(2,3),(3,2),(4,1),(5,0),(6,0),(5,1),(4,2) */ \
    __m256i _t20 = _mm256_blend_epi16(_mm256_blend_epi16(r5, r4, 0x02), \
                       _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x08), r1, 0x10), 0x1C); \
    __m256i _z2a = _mm256_shuffle_epi8(_t20, SHUF16_256( 8, 9, 6, 7, 4, 5, 2, 3, 0, 1,-1,-1,-1,-1,-1,-1)); \
    __m256i _z2b = _mm256_slli_si256(_mm256_blend_epi16(_mm256_blend_epi16(r6, r5, 0x02), r4, 0x04), 10); \
    __m256i _z2  = _mm256_blend_epi16(_z2a, _z2b, 0xE0); \
    \
    /* z3: (3,3),(2,4),(1,5),(0,6),(0,7),(1,6),(2,5),(3,4) — r0 dies after z3! */ \
    __m256i _t30 = _mm256_blend_epi16(_mm256_blend_epi16(r0, r1, 0x20), _mm256_blend_epi16(r2, r3, 0x08), 0x18); \
    __m256i _z3a = _mm256_srli_si256(_t30, 6); \
    __m256i _t31 = _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x20), r1, 0x40); \
    __m256i _z3b = _mm256_shuffle_epi8(_t31, SHUF16_256(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,12,13,10,11, 8, 9)); \
    __m256i _z3  = _mm256_blend_epi16(_z3a, _z3b, 0xE0); \
    _mm_store_si128((__m128i *)((dstA) + 16), _mm256_castsi256_si128(_z2)); \
    _mm_store_si128((__m128i *)((dstA) + 24), _mm256_castsi256_si128(_z3)); \
    _mm_store_si128((__m128i *)((dstB) + 16), _mm256_extracti128_si256(_z2, 1)); \
    _mm_store_si128((__m128i *)((dstB) + 24), _mm256_extracti128_si256(_z3, 1)); \
    uint32_t _b23 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_z2, _vz), _mm256_cmpeq_epi16(_z3, _vz))); \
    \
    /* z4: (4,3),(5,2),(6,1),(7,0),(7,1),(6,2),(5,3),(4,4) */ \
    __m256i _t40 = _mm256_blend_epi16(_mm256_blend_epi16(r7, r6, 0x02), _mm256_blend_epi16(r5, r4, 0x18), 0x1C); \
    __m256i _z4a = _mm256_shuffle_epi8(_t40, SHUF16_256( 6, 7, 4, 5, 2, 3, 0, 1,-1,-1,-1,-1,-1,-1, 8, 9)); \
    __m256i _z4b = _mm256_slli_si256(_mm256_blend_epi16(_mm256_blend_epi16(r7, r6, 0x04), r5, 0x08), 6); \
    __m256i _z4  = _mm256_blend_epi16(_z4a, _z4b, 0x70); \
    \
    /* z5: (3,5),(2,6),(1,7),(2,7),(3,6),(4,5),(5,4),(6,3) — r1, r2 die after z5! */ \
    __m256i _t50 = _mm256_blend_epi16(_mm256_blend_epi16(r6, r5, 0x10), \
                       _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x40), r1, 0x80), 0xE0); \
    __m256i _z5a = _mm256_shuffle_epi8(_t50, SHUF16_256(10,11,12,13,14,15,-1,-1,-1,-1,-1,-1, 8, 9, 6, 7)); \
    __m256i _t51 = _mm256_blend_epi16(_mm256_blend_epi16(r4, r3, 0x40), r2, 0x80); \
    __m256i _z5b = _mm256_shuffle_epi8(_t51, SHUF16_256(-1,-1,-1,-1,-1,-1,14,15,12,13,10,11,-1,-1,-1,-1)); \
    __m256i _z5  = _mm256_blend_epi16(_z5a, _z5b, 0x38); \
    _mm_store_si128((__m128i *)((dstA) + 32), _mm256_castsi256_si128(_z4)); \
    _mm_store_si128((__m128i *)((dstA) + 40), _mm256_castsi256_si128(_z5)); \
    _mm_store_si128((__m128i *)((dstB) + 32), _mm256_extracti128_si256(_z4, 1)); \
    _mm_store_si128((__m128i *)((dstB) + 40), _mm256_extracti128_si256(_z5, 1)); \
    uint32_t _b45 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_z4, _vz), _mm256_cmpeq_epi16(_z5, _vz))); \
    \
    /* z6: (7,2),(7,3),(6,4),(5,5),(4,6),(3,7),(4,7),(5,6) */ \
    __m256i _t60 = _mm256_blend_epi16(_mm256_blend_epi16(r7, r6, 0x10), \
                       _mm256_blend_epi16(_mm256_blend_epi16(r5, r4, 0x40), r3, 0x80), 0xE0); \
    __m256i _z6a = _mm256_srli_si256(_t60, 4); \
    __m256i _z6b = _mm256_shufflehi_epi16(_mm256_blend_epi16(r5, r4, 0x80), _MM_SHUFFLE(2, 3, 1, 0)); \
    __m256i _z6  = _mm256_blend_epi16(_z6a, _z6b, 0xC0); \
    \
    /* z7: (6,5),(7,4),(7,5),(6,6),(5,7),(6,7),(7,6),(7,7) */ \
    __m256i _t70 = _mm256_blend_epi16(_mm256_blend_epi16(r7, r6, 0x60), r5, 0x80); \
    __m256i _z7a = _mm256_shuffle_epi8(_t70, SHUF16_256(10,11, 8, 9,-1,-1,12,13,14,15,-1,-1,-1,-1,-1,-1)); \
    __m256i _t71 = _mm256_blend_epi16(r7, r6, 0x80); \
    __m256i _z7b = _mm256_shuffle_epi8(_t71, SHUF16_256(-1,-1,-1,-1,10,11,-1,-1,-1,-1,14,15,12,13,-1,-1)); \
    __m256i _z7  = _mm256_blend_epi16(_mm256_blend_epi16(_z7a, _z7b, 0x64), r7, 0x80); \
    _mm_store_si128((__m128i *)((dstA) + 48), _mm256_castsi256_si128(_z6)); \
    _mm_store_si128((__m128i *)((dstA) + 56), _mm256_castsi256_si128(_z7)); \
    _mm_store_si128((__m128i *)((dstB) + 48), _mm256_extracti128_si256(_z6, 1)); \
    _mm_store_si128((__m128i *)((dstB) + 56), _mm256_extracti128_si256(_z7, 1)); \
    uint32_t _b67 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(_z6, _vz), _mm256_cmpeq_epi16(_z7, _vz))); \
    \
    (nzA) = ((uint64_t)(_b01 & 0xFFFEu) | _vokA) | ((uint64_t)(_b23 & 0xFFFFu) << 16) \
          | ((uint64_t)(_b45 & 0xFFFFu) << 32) | ((uint64_t)(_b67 & 0xFFFFu) << 48); \
    (nzB) = ((uint64_t)((_b01 >> 16) & 0xFFFEu) | _vokB) | ((uint64_t)(_b23 >> 16) << 16) \
          | ((uint64_t)(_b45 >> 16) << 32) | ((uint64_t)(_b67 >> 16) << 48); \
} while (0)

/* ---------------- Micro-kernel B: 2-Block Parallel AVX2 FDCT + Quant + ZZ + nzmask ---------------- */

/* Input: `in_pairs[pair_idx][row * 16 + (0..7=BlockA, 8..15=BlockB)]` (32-byte aligned!) */
static FJPEG_NOINLINE void avx2_fdct_quant_zz_2blk_batch(
    const int16_t (*FJPEG_RESTRICT in_pairs)[128],
    int n_pairs,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    for (int i = 0; i < n_pairs; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_pairs[i];
        __m256i r0 = _mm256_load_si256((const __m256i *)(src +   0));
        __m256i r1 = _mm256_load_si256((const __m256i *)(src +  16));
        __m256i r2 = _mm256_load_si256((const __m256i *)(src +  32));
        __m256i r3 = _mm256_load_si256((const __m256i *)(src +  48));
        __m256i r4 = _mm256_load_si256((const __m256i *)(src +  64));
        __m256i r5 = _mm256_load_si256((const __m256i *)(src +  80));
        __m256i r6 = _mm256_load_si256((const __m256i *)(src +  96));
        __m256i r7 = _mm256_load_si256((const __m256i *)(src + 112));

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX2_QUANT_ZZ_NZMASK_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp,
                                     zz_out[2 * i + 0], zz_out[2 * i + 1],
                                     nz_out[2 * i + 0], nz_out[2 * i + 1]);
    }
}

/* Chroma-specialized 2-block parallel FDCT+Quant+ZZ with fast zero-bottom-half skip */
static FJPEG_NOINLINE void avx2_fdct_quant_zz_chroma_2blk_batch(
    const int16_t (*FJPEG_RESTRICT in_pairs)[128],
    int n_pairs,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m256i vmin_bot = _mm256_set1_epi16((int16_t)qt->min_bot_corr);

    for (int i = 0; i < n_pairs; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_pairs[i];
        __m256i r0 = _mm256_load_si256((const __m256i *)(src +   0));
        __m256i r1 = _mm256_load_si256((const __m256i *)(src +  16));
        __m256i r2 = _mm256_load_si256((const __m256i *)(src +  32));
        __m256i r3 = _mm256_load_si256((const __m256i *)(src +  48));
        __m256i r4 = _mm256_load_si256((const __m256i *)(src +  64));
        __m256i r5 = _mm256_load_si256((const __m256i *)(src +  80));
        __m256i r6 = _mm256_load_si256((const __m256i *)(src +  96));
        __m256i r7 = _mm256_load_si256((const __m256i *)(src + 112));

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        __m256i bot_max = _mm256_max_epi16(
            _mm256_max_epi16(_mm256_abs_epi16(r4), _mm256_abs_epi16(r5)),
            _mm256_max_epi16(_mm256_abs_epi16(r6), _mm256_abs_epi16(r7)));
        /* All 16 lanes < min_bot_corr iff vmin_bot > bot_max in every lane (movemask == -1) */
        if (FJPEG_LIKELY(_mm256_movemask_epi8(_mm256_cmpgt_epi16(vmin_bot, bot_max)) == -1)) {
            __m256i mg, mo;
            r0 = quant_row_avx2_m(r0, qtp, 0, &mo);
            mo = _mm256_and_si256(mo, _mm256_setr_epi16(0,-1,-1,-1,-1,-1,-1,-1, 0,-1,-1,-1,-1,-1,-1,-1));
            r1 = quant_row_avx2_m(r1, qtp, 1, &mg); mo = _mm256_or_si256(mo, mg);
            r2 = quant_row_avx2_m(r2, qtp, 2, &mg); mo = _mm256_or_si256(mo, mg);
            r3 = quant_row_avx2_m(r3, qtp, 3, &mg); mo = _mm256_or_si256(mo, mg);
            uint32_t vok = (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi16(_mm256_set1_epi16(64), mo));
            uint64_t vokA = (uint64_t)((vok & 0xFFFFu) == 0xFFFFu);
            uint64_t vokB = (uint64_t)((vok >> 16) == 0xFFFFu);

            __m256i z0a = _mm256_shuffle_epi8(r0, SHUF16_256( 0, 1, 2, 3,-1,-1,-1,-1,-1,-1, 4, 5, 6, 7,-1,-1));
            __m256i z0b = _mm256_shuffle_epi8(r1, SHUF16_256(-1,-1,-1,-1, 0, 1,-1,-1, 2, 3,-1,-1,-1,-1, 4, 5));
            __m256i z0  = _mm256_blend_epi16(_mm256_blend_epi16(z0a, z0b, 0x94), _mm256_slli_si256(r2, 6), 0x08);

            __m256i t10 = _mm256_blend_epi16(_mm256_blend_epi16(r0, r1, 0x08), _mm256_blend_epi16(r2, r3, 0x01), 0x07);
            __m256i z1a = _mm256_shuffle_epi8(t10, SHUF16_256( 2, 3, 0, 1,-1,-1,-1,-1, 4, 5, 6, 7, 8, 9,10,11));
            __m256i z1  = _mm256_blend_epi16(z1a, _mm256_slli_si256(r3, 4), 0x08);

            __m256i t20 = _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x08), r1, 0x10);
            __m256i z2  = _mm256_shuffle_epi8(t20, SHUF16_256( 8, 9, 6, 7, 4, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));

            __m256i t30 = _mm256_blend_epi16(_mm256_blend_epi16(r0, r1, 0x20), _mm256_blend_epi16(r2, r3, 0x08), 0x18);
            __m256i z3a = _mm256_srli_si256(t30, 6);
            __m256i t31 = _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x20), r1, 0x40);
            __m256i z3b = _mm256_shuffle_epi8(t31, SHUF16_256(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,12,13,10,11, 8, 9));
            __m256i z3  = _mm256_blend_epi16(z3a, z3b, 0xE0);

            __m256i t50 = _mm256_blend_epi16(_mm256_blend_epi16(r3, r2, 0x40), r1, 0x80);
            __m256i z5a = _mm256_shuffle_epi8(t50, SHUF16_256(10,11,12,13,14,15,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
            __m256i t51 = _mm256_blend_epi16(r3, r2, 0x80);
            __m256i z5b = _mm256_shuffle_epi8(t51, SHUF16_256(-1,-1,-1,-1,-1,-1,14,15,12,13,-1,-1,-1,-1,-1,-1));
            __m256i z5  = _mm256_blend_epi16(z5a, z5b, 0x18);

            int16_t *dstA = zz_out[2 * i + 0];
            int16_t *dstB = zz_out[2 * i + 1];
            _mm_store_si128((__m128i *)(dstA +  0), _mm256_castsi256_si128(z0));
            _mm_store_si128((__m128i *)(dstA +  8), _mm256_castsi256_si128(z1));
            _mm_store_si128((__m128i *)(dstA + 16), _mm256_castsi256_si128(z2));
            _mm_store_si128((__m128i *)(dstA + 24), _mm256_castsi256_si128(z3));
            _mm_store_si128((__m128i *)(dstA + 40), _mm256_castsi256_si128(z5));
            int16_t r3A7 = (int16_t)_mm_extract_epi16(_mm256_castsi256_si128(r3), 7);
            dstA[53] = r3A7;

            _mm_store_si128((__m128i *)(dstB +  0), _mm256_extracti128_si256(z0, 1));
            _mm_store_si128((__m128i *)(dstB +  8), _mm256_extracti128_si256(z1, 1));
            _mm_store_si128((__m128i *)(dstB + 16), _mm256_extracti128_si256(z2, 1));
            _mm_store_si128((__m128i *)(dstB + 24), _mm256_extracti128_si256(z3, 1));
            _mm_store_si128((__m128i *)(dstB + 40), _mm256_extracti128_si256(z5, 1));
            int16_t r3B7 = (int16_t)_mm_extract_epi16(_mm256_extracti128_si256(r3, 1), 7);
            dstB[53] = r3B7;

            __m256i vz = _mm256_setzero_si256();
            uint32_t b01 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(z0, vz), _mm256_cmpeq_epi16(z1, vz)));
            uint32_t b23 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_cmpeq_epi16(z2, vz), _mm256_cmpeq_epi16(z3, vz)));
            uint32_t b45 = ~(uint32_t)_mm256_movemask_epi8(_mm256_packs_epi16(_mm256_set1_epi16(-1), _mm256_cmpeq_epi16(z5, vz)));
            nz_out[2 * i + 0] = ((uint64_t)(b01 & 0xFFFEu) | vokA) | ((uint64_t)(b23 & 0xFFFFu) << 16)
                              | ((uint64_t)(b45 & 0xFFFFu) << 32) | ((uint64_t)(r3A7 != 0) << 53);
            nz_out[2 * i + 1] = ((uint64_t)((b01 >> 16) & 0xFFFEu) | vokB) | ((uint64_t)(b23 >> 16) << 16)
                              | ((uint64_t)(b45 >> 16) << 32) | ((uint64_t)(r3B7 != 0) << 53);
        } else {
            AVX2_QUANT_ZZ_NZMASK_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp,
                                         zz_out[2 * i + 0], zz_out[2 * i + 1],
                                         nz_out[2 * i + 0], nz_out[2 * i + 1]);
        }
    }
}

/* Grayscale fused load + level-shift + 2-block parallel FDCT + Quant + ZZ + nzmask */
static FJPEG_NOINLINE void avx2_gray_fdct_quant_zz_batch(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m256i v128 = _mm256_set1_epi16(128);
    int i = 0;
    for (; i + 1 < count; i += 2) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m256i r0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[0] + xoff))), v128);
        __m256i r1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[1] + xoff))), v128);
        __m256i r2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[2] + xoff))), v128);
        __m256i r3 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[3] + xoff))), v128);
        __m256i r4 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[4] + xoff))), v128);
        __m256i r5 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[5] + xoff))), v128);
        __m256i r6 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[6] + xoff))), v128);
        __m256i r7 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_ptrs[7] + xoff))), v128);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX2_QUANT_ZZ_NZMASK_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp,
                                     zz_out[i + 0], zz_out[i + 1],
                                     nz_out[i + 0], nz_out[i + 1]);
    }
    if (i < count) {
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m256i r0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[0] + xoff))), v128);
        __m256i r1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[1] + xoff))), v128);
        __m256i r2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[2] + xoff))), v128);
        __m256i r3 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[3] + xoff))), v128);
        __m256i r4 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[4] + xoff))), v128);
        __m256i r5 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[5] + xoff))), v128);
        __m256i r6 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[6] + xoff))), v128);
        __m256i r7 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row_ptrs[7] + xoff))), v128);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX2_TRANSPOSE_2X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX2_FDCT_1D_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        FJPEG_ALIGN(16) int16_t dummy_zz[64];
        uint64_t dummy_nz;
        AVX2_QUANT_ZZ_NZMASK_2X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt,
                                     zz_out[i], dummy_zz,
                                     nz_out[i], dummy_nz);
        (void)dummy_nz;
    }
}

/* ---------------- Micro-kernel A: 4-Mul vpmaddwd RGB24 -> (Y-128, -Cb, -Cr) ---------------- */

/*
 * Exact 16-pixel RGB24 (48 bytes) -> Y-128, -Cb, -Cr (each int16_t[16], lane0=px0..7, lane1=px8..15):
 *   - 2x vmovdqu + vpalignr + 2x vpblendd + 6x vpshufb + 3x vpor -> R, G, B directly as int16_t[16]!
 *   - Exact algebraic identities (proven 100% bit-exact over all 16,777,216 24-bit RGB triplets!):
 *       Y - 128 = ((19595*RG + 7471*BG + 32768) >> 16) + (G - 128)   [2x vpmaddwd]
 *       -Cb     = (mulhi_s16(RG, 22118) - BG + 1) >> 1                [1x vpmulhw! ZERO 32-bit!]
 *       -Cr     = (mulhi_s16(BG, 10658) - RG + 1) >> 1                [1x vpmulhw! ZERO 32-bit!]
 */
/* Memory-folded 32B shuffle masks -> eliminates 6 YMM constant spills in avx2_color_batch_*! */
#define REP2_16(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15
static FJPEG_ALIGN(32) const int8_t shuf256_rL[32] = { REP2_16( 0,-1, 3,-1, 6,-1, 9,-1,12,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_rR[32] = { REP2_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 7,-1,10,-1,13,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_gL[32] = { REP2_16( 1,-1, 4,-1, 7,-1,10,-1,13,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_gR[32] = { REP2_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 8,-1,11,-1,14,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_bL[32] = { REP2_16( 2,-1, 5,-1, 8,-1,11,-1,14,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_bR[32] = { REP2_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 9,-1,12,-1,15,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_rgba0[32] = { REP2_16( 0,-1, 4,-1, 8,-1,12,-1,-1,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_rgba1[32] = { REP2_16( 1,-1, 5,-1, 9,-1,13,-1,-1,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(32) const int8_t shuf256_rgba2[32] = { REP2_16( 2,-1, 6,-1,10,-1,14,-1,-1,-1,-1,-1,-1,-1,-1,-1) };

FJPEG_INLINE void avx2_rgb_math_4mul(
    __m256i R, __m256i G, __m256i B,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i RG = _mm256_sub_epi16(R, G);
    __m256i BG = _mm256_sub_epi16(B, G);

    /* Exact Y - 128 via 2x vpmaddwd */
    __m256i rg_bg_lo = _mm256_unpacklo_epi16(RG, BG);
    __m256i rg_bg_hi = _mm256_unpackhi_epi16(RG, BG);
    const __m256i v32768 = _mm256_set1_epi32(32768);
    const __m256i cy = _mm256_set1_epi32(PACK_S16_PAIR(19595, 7471));
    __m256i y_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_lo, cy), v32768), 16);
    __m256i y_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_hi, cy), v32768), 16);
    *out_y = _mm256_add_epi16(_mm256_packs_epi32(y_lo, y_hi), _mm256_sub_epi16(G, _mm256_set1_epi16(128)));

    /* Exact -Cb & -Cr in pure 16-bit (1x vpmulhw each, ZERO 32-bit packing!) */
    const __m256i v1 = _mm256_set1_epi16(1);
    *out_ncb = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(RG, _mm256_set1_epi16(22118)), BG), v1), 1);
    *out_ncr = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(BG, _mm256_set1_epi16(10658)), RG), v1), 1);
}

FJPEG_INLINE void avx2_rgb16_to_yncc_4mul(
    const uint8_t *s,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0)); /* [0..15  | 16..31] */
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 16)); /* [16..31 | 32..47] */
    __m256i m  = _mm256_alignr_epi8(b1, b0, 8);                 /* [8..23  | 24..39] */
    __m256i pL = _mm256_blend_epi32(b0, m, 0xF0);               /* [0..15  | 24..39] */
    __m256i pR = _mm256_blend_epi32(m, b1, 0xF0);               /* [8..23  | 32..47] */

    __m256i R = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_rL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_rR)));
    __m256i G = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_gL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_gR)));
    __m256i B = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_bL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_bR)));
    avx2_rgb_math_4mul(R, G, B, out_y, out_ncb, out_ncr);
}

FJPEG_INLINE void avx2_bgr16_to_yncc_4mul(
    const uint8_t *s,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 16));
    __m256i m  = _mm256_alignr_epi8(b1, b0, 8);
    __m256i pL = _mm256_blend_epi32(b0, m, 0xF0);
    __m256i pR = _mm256_blend_epi32(m, b1, 0xF0);

    __m256i B = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_rL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_rR)));
    __m256i G = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_gL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_gR)));
    __m256i R = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, _mm256_load_si256((const __m256i *)shuf256_bL)),
        _mm256_shuffle_epi8(pR, _mm256_load_si256((const __m256i *)shuf256_bR)));
    avx2_rgb_math_4mul(R, G, B, out_y, out_ncb, out_ncr);
}

FJPEG_INLINE void avx2_rgba16_to_yncc_4mul(
    const uint8_t *s,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 32));
    __m256i v0 = _mm256_permute2x128_si256(b0, b1, 0x20);
    __m256i v1 = _mm256_permute2x128_si256(b0, b1, 0x31);
    __m256i sr = _mm256_load_si256((const __m256i *)shuf256_rgba0);
    __m256i sg = _mm256_load_si256((const __m256i *)shuf256_rgba1);
    __m256i sb = _mm256_load_si256((const __m256i *)shuf256_rgba2);
    __m256i R = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sr), _mm256_shuffle_epi8(v1, sr));
    __m256i G = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sg), _mm256_shuffle_epi8(v1, sg));
    __m256i B = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sb), _mm256_shuffle_epi8(v1, sb));
    avx2_rgb_math_4mul(R, G, B, out_y, out_ncb, out_ncr);
}

FJPEG_INLINE void avx2_bgra16_to_yncc_4mul(
    const uint8_t *s,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 32));
    __m256i v0 = _mm256_permute2x128_si256(b0, b1, 0x20);
    __m256i v1 = _mm256_permute2x128_si256(b0, b1, 0x31);
    __m256i sb = _mm256_load_si256((const __m256i *)shuf256_rgba0);
    __m256i sg = _mm256_load_si256((const __m256i *)shuf256_rgba1);
    __m256i sr = _mm256_load_si256((const __m256i *)shuf256_rgba2);
    __m256i B = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sb), _mm256_shuffle_epi8(v1, sb));
    __m256i G = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sg), _mm256_shuffle_epi8(v1, sg));
    __m256i R = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, sr), _mm256_shuffle_epi8(v1, sr));
    avx2_rgb_math_4mul(R, G, B, out_y, out_ncb, out_ncr);
}

#define DEFINE_AVX2_COLOR_420(NAME, CONV_FN, XSTEP) \
static FJPEG_NOINLINE void NAME( \
    const uint8_t *row_ptrs[16], int mx_start, int count, \
    int16_t (*FJPEG_RESTRICT y_pairs)[128], \
    int16_t (*FJPEG_RESTRICT c_pairs)[128]) \
{ \
    const __m256i vones16    = _mm256_set1_epi16(1); \
    const __m256i vbias12_16 = _mm256_setr_epi16(1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2); \
    for (int m = 0; m < count; m++) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *yp01 = y_pairs[2 * m + 0]; \
        int16_t *yp23 = y_pairs[2 * m + 1]; \
        int16_t *cp   = c_pairs[m]; \
        for (int r = 0; r < 4; r++) { \
            __builtin_prefetch(row_ptrs[2 * r] + xoff + 256, 0, 1); \
            __builtin_prefetch(row_ptrs[2 * r + 1] + xoff + 256, 0, 1); \
            __m256i y0, ncb0, ncr0; \
            CONV_FN(row_ptrs[2 * r] + xoff, &y0, &ncb0, &ncr0); \
            _mm256_store_si256((__m256i *)(yp01 + (2 * r) * 16), y0); \
            __m256i nc0_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones16), \
                                               _mm256_madd_epi16(ncr0, vones16)); \
            __m256i y1, ncb1, ncr1; \
            CONV_FN(row_ptrs[2 * r + 1] + xoff, &y1, &ncb1, &ncr1); \
            _mm256_store_si256((__m256i *)(yp01 + (2 * r + 1) * 16), y1); \
            __m256i nc1_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb1, vones16), \
                                               _mm256_madd_epi16(ncr1, vones16)); \
            __m256i cc = _mm256_srai_epi16(_mm256_sub_epi16(vbias12_16, _mm256_add_epi16(nc0_h, nc1_h)), 2); \
            _mm256_store_si256((__m256i *)(cp + r * 16), _mm256_permute4x64_epi64(cc, 0xD8)); \
        } \
        for (int r = 0; r < 4; r++) { \
            __builtin_prefetch(row_ptrs[8 + 2 * r] + xoff + 256, 0, 1); \
            __builtin_prefetch(row_ptrs[8 + 2 * r + 1] + xoff + 256, 0, 1); \
            __m256i y0, ncb0, ncr0; \
            CONV_FN(row_ptrs[8 + 2 * r] + xoff, &y0, &ncb0, &ncr0); \
            _mm256_store_si256((__m256i *)(yp23 + (2 * r) * 16), y0); \
            __m256i nc0_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones16), \
                                               _mm256_madd_epi16(ncr0, vones16)); \
            __m256i y1, ncb1, ncr1; \
            CONV_FN(row_ptrs[8 + 2 * r + 1] + xoff, &y1, &ncb1, &ncr1); \
            _mm256_store_si256((__m256i *)(yp23 + (2 * r + 1) * 16), y1); \
            __m256i nc1_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb1, vones16), \
                                               _mm256_madd_epi16(ncr1, vones16)); \
            __m256i cc = _mm256_srai_epi16(_mm256_sub_epi16(vbias12_16, _mm256_add_epi16(nc0_h, nc1_h)), 2); \
            _mm256_store_si256((__m256i *)(cp + (4 + r) * 16), _mm256_permute4x64_epi64(cc, 0xD8)); \
        } \
    } \
}

DEFINE_AVX2_COLOR_420(avx2_color_batch_420,       avx2_rgb16_to_yncc_4mul,  48u)
DEFINE_AVX2_COLOR_420(avx2_color_batch_420_bgr24, avx2_bgr16_to_yncc_4mul,  48u)
DEFINE_AVX2_COLOR_420(avx2_color_batch_420_rgba,  avx2_rgba16_to_yncc_4mul, 64u)
DEFINE_AVX2_COLOR_420(avx2_color_batch_420_bgra,  avx2_bgra16_to_yncc_4mul, 64u)

#define DEFINE_AVX2_COLOR_422(NAME, CONV_FN, XSTEP) \
static FJPEG_NOINLINE void NAME( \
    const uint8_t *row_ptrs[8], int mx_start, int count, \
    int16_t (*FJPEG_RESTRICT y_pairs)[128], \
    int16_t (*FJPEG_RESTRICT c_pairs)[128]) \
{ \
    const __m256i vones16    = _mm256_set1_epi16(1); \
    const __m256i vbias01_16 = _mm256_setr_epi16(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1); \
    for (int m = 0; m < count; m++) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *yp = y_pairs[m]; \
        int16_t *cp = c_pairs[m]; \
        for (int r = 0; r < 8; r++) { \
            __builtin_prefetch(row_ptrs[r] + xoff + 256, 0, 1); \
            __m256i y0, ncb0, ncr0; \
            CONV_FN(row_ptrs[r] + xoff, &y0, &ncb0, &ncr0); \
            _mm256_store_si256((__m256i *)(yp + r * 16), y0); \
            __m256i nc_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones16), \
                                              _mm256_madd_epi16(ncr0, vones16)); \
            __m256i cc = _mm256_srai_epi16(_mm256_sub_epi16(vbias01_16, nc_h), 1); \
            _mm256_store_si256((__m256i *)(cp + r * 16), _mm256_permute4x64_epi64(cc, 0xD8)); \
        } \
    } \
}

DEFINE_AVX2_COLOR_422(avx2_color_batch_422,       avx2_rgb16_to_yncc_4mul,  48u)
DEFINE_AVX2_COLOR_422(avx2_color_batch_422_bgr24, avx2_bgr16_to_yncc_4mul,  48u)
DEFINE_AVX2_COLOR_422(avx2_color_batch_422_rgba,  avx2_rgba16_to_yncc_4mul, 64u)
DEFINE_AVX2_COLOR_422(avx2_color_batch_422_bgra,  avx2_bgra16_to_yncc_4mul, 64u)

#define DEFINE_AVX2_COLOR_444(NAME, CONV_FN, XSTEP, PIXFMT_ENUM) \
static FJPEG_NOINLINE void NAME( \
    const uint8_t *row_ptrs[8], int mx_start, int count, \
    int16_t (*FJPEG_RESTRICT y_pairs)[128], \
    int16_t (*FJPEG_RESTRICT c_pairs)[128]) \
{ \
    const __m256i vz = _mm256_setzero_si256(); \
    int m = 0; \
    for (; m + 1 < count; m += 2) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *yp  = y_pairs[m >> 1]; \
        int16_t *cp0 = c_pairs[m + 0]; \
        int16_t *cp1 = c_pairs[m + 1]; \
        for (int r = 0; r < 8; r++) { \
            __builtin_prefetch(row_ptrs[r] + xoff + 256, 0, 1); \
            __m256i y01, ncb01, ncr01; \
            CONV_FN(row_ptrs[r] + xoff, &y01, &ncb01, &ncr01); \
            __m256i cb01 = _mm256_sub_epi16(vz, ncb01); \
            __m256i cr01 = _mm256_sub_epi16(vz, ncr01); \
            _mm256_store_si256((__m256i *)(yp + r * 16), y01); \
            _mm_store_si128((__m128i *)(cp0 + r * 16 + 0), _mm256_castsi256_si128(cb01)); \
            _mm_store_si128((__m128i *)(cp0 + r * 16 + 8), _mm256_castsi256_si128(cr01)); \
            _mm_store_si128((__m128i *)(cp1 + r * 16 + 0), _mm256_extracti128_si256(cb01, 1)); \
            _mm_store_si128((__m128i *)(cp1 + r * 16 + 8), _mm256_extracti128_si256(cr01, 1)); \
        } \
    } \
    if (m < count) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *yp  = y_pairs[m >> 1]; \
        int16_t *cp0 = c_pairs[m]; \
        for (int r = 0; r < 8; r++) { \
            const uint8_t *s = row_ptrs[r] + xoff; \
            for (int c = 0; c < 8; c++) { \
                uint8_t pr, pg, pb; \
                fjpeg_load_rgb_px(s, c, (PIXFMT_ENUM), &pr, &pg, &pb); \
                int32_t R = pr, G = pg, B = pb; \
                int16_t y  = (int16_t)((( 19595*R + 38470*G +  7471*B + 32768) >> 16) - 128); \
                int16_t cb = (int16_t)(((-11059*R - 21709*G + 32768*B + 32767) >> 16)); \
                int16_t cr = (int16_t)((( 32768*R - 27439*G -  5329*B + 32767) >> 16)); \
                yp[r * 16 + c]     = y; \
                yp[r * 16 + c + 8] = 0; \
                cp0[r * 16 + c]     = cb; \
                cp0[r * 16 + c + 8] = cr; \
            } \
        } \
    } \
}

DEFINE_AVX2_COLOR_444(avx2_color_batch_444,       avx2_rgb16_to_yncc_4mul,  24u, FJPEG_PIXFMT_RGB24)
DEFINE_AVX2_COLOR_444(avx2_color_batch_444_bgr24, avx2_bgr16_to_yncc_4mul,  24u, FJPEG_PIXFMT_BGR24)
DEFINE_AVX2_COLOR_444(avx2_color_batch_444_rgba,  avx2_rgba16_to_yncc_4mul, 32u, FJPEG_PIXFMT_RGBA)
DEFINE_AVX2_COLOR_444(avx2_color_batch_444_bgra,  avx2_bgra16_to_yncc_4mul, 32u, FJPEG_PIXFMT_BGRA)

/* ---------------- Micro-kernel C: Compact Huffman Batch Encoders (BMI1 tzcnt/blsr) ---------------- */

static FJPEG_NOINLINE void huff_batch_ycc_avx2(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    const fjpeg_ctx_t *FJPEG_RESTRICT ctx,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y, int *FJPEG_RESTRICT p_dc_cb, int *FJPEG_RESTRICT p_dc_cr)
{
#if defined(__x86_64__) && !defined(_WIN32) && !defined(FJPEG_NO_X64_ASM)
    fjpeg_huff_batch_ycc_bmi2(zz_y, nz_y, zz_c, nz_c, count, y_per_mcu,
                              &ctx->h_dc_luma, &ctx->h_ac_luma,
                              &ctx->h_dc_chroma, &ctx->h_ac_chroma,
                              bw, p_dc_y, p_dc_cb, p_dc_cr);
#else
    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;
    const fjpeg_huff_t *hdc_y = &ctx->h_dc_luma;
    const fjpeg_huff_t *hac_y = &ctx->h_ac_luma;
    const fjpeg_huff_t *hdc_c = &ctx->h_dc_chroma;
    const fjpeg_huff_t *hac_c = &ctx->h_ac_chroma;
    int dc_y = *p_dc_y, dc_cb = *p_dc_cb, dc_cr = *p_dc_cr;

    __asm__ volatile("" : "+r"(y_per_mcu));
    for (int m = 0; m < count; m++) {
        const int y_base = m * y_per_mcu;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
        for (int b = 0; b < y_per_mcu; b++) {
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_y[y_base + b], nz_y[y_base + b],
                                           &dc_y, hdc_y, hac_y);
        }
        const int c_base = m * 2;
        int n_c = 2;
        __asm__ volatile("" : "+r"(n_c));
        int dc_c = dc_cb, dc_next = dc_cr;
        for (int b = 0; b < n_c; b++) {
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_c[c_base + b], nz_c[c_base + b],
                                           &dc_c, hdc_c, hac_c);
            int tmp = dc_c; dc_c = dc_next; dc_next = tmp;
        }
        dc_cb = dc_c; dc_cr = dc_next;
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    *p_dc_y = dc_y; *p_dc_cb = dc_cb; *p_dc_cr = dc_cr;
#endif
}

static FJPEG_NOINLINE void huff_batch_gray_avx2(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    int count,
    const fjpeg_huff_t *FJPEG_RESTRICT hdc_y, const fjpeg_huff_t *FJPEG_RESTRICT hac_y,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y)
{
#if defined(__x86_64__) && !defined(_WIN32) && !defined(FJPEG_NO_X64_ASM)
    fjpeg_huff_batch_gray_bmi2(zz_y, nz_y, count, hdc_y, hac_y, bw, p_dc_y);
#else
    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;
    int dc_y = *p_dc_y;

    for (int m = 0; m < count; m++) {
        fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                       zz_y[m], nz_y[m], &dc_y, hdc_y, hac_y);
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    *p_dc_y = dc_y;
#endif
}

static FJPEG_NOINLINE fjpeg_tok_t *record_batch_ycc_avx2(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    fjpeg_tok_t *FJPEG_RESTRICT tok_ptr,
    uint64_t freq_dc_y[257], uint64_t freq_ac_y[257],
    uint64_t freq_dc_c[257], uint64_t freq_ac_c[257],
    int *FJPEG_RESTRICT p_dc_y, int *FJPEG_RESTRICT p_dc_cb, int *FJPEG_RESTRICT p_dc_cr)
{
    int dc_y = *p_dc_y, dc_cb = *p_dc_cb, dc_cr = *p_dc_cr;
    for (int m = 0; m < count; m++) {
        const int y_base = m * y_per_mcu;
        for (int b = 0; b < y_per_mcu; b++) {
            tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_y[y_base + b], nz_y[y_base + b],
                                                       &dc_y, 0, freq_dc_y, freq_ac_y);
        }
        const int c_base = m * 2;
        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_c[c_base + 0], nz_c[c_base + 0],
                                                   &dc_cb, 1, freq_dc_c, freq_ac_c);
        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_c[c_base + 1], nz_c[c_base + 1],
                                                   &dc_cr, 1, freq_dc_c, freq_ac_c);
    }
    *p_dc_y = dc_y; *p_dc_cb = dc_cb; *p_dc_cr = dc_cr;
    return tok_ptr;
}

/* ---------------- Edge MCU Handler ---------------- */

static void rgb_to_ycc_px_avx2(uint8_t r, uint8_t g, uint8_t b, int16_t *y, int16_t *cb, int16_t *cr) {
    int32_t ri = r, gi = g, bi = b;
    *y  = (int16_t)((( 19595 * ri + 38470 * gi +  7471 * bi + 32768) >> 16) - 128);
    *cb = (int16_t)(((-11059 * ri - 21709 * gi + 32768 * bi + 32767) >> 16));
    *cr = (int16_t)((( 32768 * ri - 27439 * gi -  5329 * bi + 32767) >> 16));
}

static void encode_edge_mcu_avx2(
    fjpeg_scan_state_t *st, int mx, int my,
    int *last_dc_y, int *last_dc_cb, int *last_dc_cr,
    fjpeg_tok_t **tok_ptr)
{
    const int w = st->width, h = st->height, stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_pixfmt_t pixfmt = st->pixfmt;
    const fjpeg_quant_t *ql = &st->ctx->q_luma;
    const fjpeg_quant_t *qc = &st->ctx->q_chroma;
    const int mcu_w = (ss == FJPEG_SUBSAMP_420 || ss == FJPEG_SUBSAMP_422) ? 16 : 8;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int base_x = mx * mcu_w;
    const int base_y = my * mcu_h;
    const int y_wblocks = (w + 7) >> 3;
    const int y_hblocks = (h + 7) >> 3;

    FJPEG_ALIGN(32) int16_t y_pairs[2][128];
    FJPEG_ALIGN(32) int16_t c_pairs[1][128];
    FJPEG_ALIGN(32) int16_t zz_y[4][64], zz_c[2][64];
    uint64_t nz_y[4], nz_c[2];

    #define EMIT_EDGE(zzp, nzm, pdc, is_c) do { \
        if (!st->optimize_coding) { \
            fjpeg_huff_encode_block(st->bw, (zzp), (nzm), (pdc), \
                (is_c) ? &st->ctx->h_dc_chroma : &st->ctx->h_dc_luma, \
                (is_c) ? &st->ctx->h_ac_chroma : &st->ctx->h_ac_luma); \
        } else { \
            *tok_ptr = fjpeg_record_block_tokens_inline(*tok_ptr, (zzp), (nzm), (pdc), (is_c), \
                (is_c) ? st->freq_dc_c : st->freq_dc_y, \
                (is_c) ? st->freq_ac_c : st->freq_ac_y); \
        } \
    } while (0)

    if (ss == FJPEG_SUBSAMP_GRAY) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                y_pairs[0][r * 16 + c] = (int16_t)((int)row[sx] - 128);
                y_pairs[0][r * 16 + c + 8] = 0;
            }
        }
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, 1, ql, zz_y, nz_y);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
    } else if (ss == FJPEG_SUBSAMP_444) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                uint8_t pr, pg, pb;
                fjpeg_load_rgb_px(row, sx, pixfmt, &pr, &pg, &pb);
                rgb_to_ycc_px_avx2(pr, pg, pb,
                                   &y_pairs[0][r*16+c], &c_pairs[0][r*16+c], &c_pairs[0][r*16+c+8]);
                y_pairs[0][r*16+c+8] = 0;
            }
        }
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, 1, ql, zz_y, nz_y);
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])c_pairs, 1, qc, zz_c, nz_c);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    } else if (ss == FJPEG_SUBSAMP_422) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx0 = base_x + 2*c;     if (sx0 >= w) sx0 = w - 1;
                int sx1 = base_x + 2*c + 1; if (sx1 >= w) sx1 = w - 1;
                int16_t y0, cb0, cr0, y1, cb1, cr1;
                uint8_t r0, g0, b0, r1, g1, b1;
                fjpeg_load_rgb_px(row, sx0, pixfmt, &r0, &g0, &b0);
                fjpeg_load_rgb_px(row, sx1, pixfmt, &r1, &g1, &b1);
                rgb_to_ycc_px_avx2(r0, g0, b0, &y0, &cb0, &cr0);
                rgb_to_ycc_px_avx2(r1, g1, b1, &y1, &cb1, &cr1);
                y_pairs[0][r * 16 + 2*c]     = y0;
                y_pairs[0][r * 16 + 2*c + 1] = y1;
                int bias = c & 1;
                c_pairs[0][r * 16 + c]     = (int16_t)((cb0 + cb1 + bias) >> 1);
                c_pairs[0][r * 16 + c + 8] = (int16_t)((cr0 + cr1 + bias) >> 1);
            }
        }
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, 1, ql, zz_y, nz_y);
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])c_pairs, 1, qc, zz_c, nz_c);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
        if (mx * 2 + 1 >= y_wblocks) {
            zz_y[1][0] = (int16_t)*last_dc_y; EMIT_EDGE(zz_y[1], 0ULL, last_dc_y, 0);
        } else {
            EMIT_EDGE(zz_y[1], nz_y[1], last_dc_y, 0);
        }
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    } else {
        int valid_y = h - base_y; if (valid_y > 16) valid_y = 16;
        int valid_c = (valid_y + 1) >> 1;
        for (int r = 0; r < 8; r++) {
            int sy0 = base_y + 2*r;     if (sy0 >= h) sy0 = h - 1;
            int sy1 = base_y + 2*r + 1; if (sy1 >= h) sy1 = h - 1;
            const uint8_t *row0 = st->src + (size_t)sy0 * (size_t)stride;
            const uint8_t *row1 = st->src + (size_t)sy1 * (size_t)stride;
            int yp_i = (r < 4) ? 0 : 1;
            int y_r0 = (2 * r) & 7;
            int y_r1 = y_r0 + 1;
            for (int c = 0; c < 8; c++) {
                int sx0 = base_x + 2*c;     if (sx0 >= w) sx0 = w - 1;
                int sx1 = base_x + 2*c + 1; if (sx1 >= w) sx1 = w - 1;
                int16_t y00, cb00, cr00, y01, cb01, cr01, y10, cb10, cr10, y11, cb11, cr11;
                uint8_t r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
                fjpeg_load_rgb_px(row0, sx0, pixfmt, &r00, &g00, &b00);
                fjpeg_load_rgb_px(row0, sx1, pixfmt, &r01, &g01, &b01);
                fjpeg_load_rgb_px(row1, sx0, pixfmt, &r10, &g10, &b10);
                fjpeg_load_rgb_px(row1, sx1, pixfmt, &r11, &g11, &b11);
                rgb_to_ycc_px_avx2(r00, g00, b00, &y00, &cb00, &cr00);
                rgb_to_ycc_px_avx2(r01, g01, b01, &y01, &cb01, &cr01);
                rgb_to_ycc_px_avx2(r10, g10, b10, &y10, &cb10, &cr10);
                rgb_to_ycc_px_avx2(r11, g11, b11, &y11, &cb11, &cr11);
                y_pairs[yp_i][y_r0 * 16 + 2*c]     = y00;
                y_pairs[yp_i][y_r0 * 16 + 2*c + 1] = y01;
                y_pairs[yp_i][y_r1 * 16 + 2*c]     = y10;
                y_pairs[yp_i][y_r1 * 16 + 2*c + 1] = y11;
                if (r < valid_c) {
                    int bias = 1 + (c & 1);
                    c_pairs[0][r * 16 + c]     = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                    c_pairs[0][r * 16 + c + 8] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                } else {
                    c_pairs[0][r * 16 + c]     = c_pairs[0][(valid_c - 1) * 16 + c];
                    c_pairs[0][r * 16 + c + 8] = c_pairs[0][(valid_c - 1) * 16 + c + 8];
                }
            }
        }
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, 2, ql, zz_y, nz_y);
        avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])c_pairs, 1, qc, zz_c, nz_c);
        for (int b = 0; b < 4; b++) {
            int bx = mx * 2 + (b & 1);
            int by = my * 2 + (b >> 1);
            if (bx >= y_wblocks || by >= y_hblocks) {
                zz_y[b][0] = (int16_t)*last_dc_y; EMIT_EDGE(zz_y[b], 0ULL, last_dc_y, 0);
            } else {
                EMIT_EDGE(zz_y[b], nz_y[b], last_dc_y, 0);
            }
        }
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    }
    #undef EMIT_EDGE
}

/* ---------------- Main L1-Tiled 3-Stage AVX2 Scan Encoder ---------------- */

#ifndef AVX2_BATCH_MCUS
#define AVX2_BATCH_MCUS 8
#endif

static FJPEG_NOINLINE void emit_ycc_batch_rst_avx2(
    fjpeg_scan_state_t *st,
    const int16_t (*zz_y)[64], const uint64_t *nz_y,
    const int16_t (*zz_c)[64], const uint64_t *nz_c,
    int cnt, int y_per_mcu,
    uint64_t *cur_mcu, uint64_t total_mcus,
    int rst_mcu_interval, int *rst_mcu_rem, int *rst_num,
    int *last_dc_y, int *last_dc_cb, int *last_dc_cr,
    fjpeg_tok_t **tok_ptr)
{
    int done = 0;
    while (done < cnt) {
        int step = cnt - done;
        if (step > *rst_mcu_rem) step = *rst_mcu_rem;
        if (!st->optimize_coding) {
            if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
            huff_batch_ycc_avx2(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
                                zz_c + done * 2, nz_c + done * 2, step, y_per_mcu,
                                st->ctx, st->bw, last_dc_y, last_dc_cb, last_dc_cr);
        } else {
            *tok_ptr = record_batch_ycc_avx2(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
                                             zz_c + done * 2, nz_c + done * 2, step, y_per_mcu, *tok_ptr,
                                             st->freq_dc_y, st->freq_ac_y,
                                             st->freq_dc_c, st->freq_ac_c,
                                             last_dc_y, last_dc_cb, last_dc_cr);
        }
        done += step;
        *cur_mcu += (uint64_t)step;
        *rst_mcu_rem -= step;
        if (*rst_mcu_rem == 0) {
            *rst_mcu_rem = rst_mcu_interval;
            if (*cur_mcu < total_mcus) {
                *last_dc_y = 0; *last_dc_cb = 0; *last_dc_cr = 0;
                if (!st->optimize_coding) fjpeg_bw_emit_restart(st->bw, *rst_num);
                else *(*tok_ptr)++ = FJPEG_TOK_MAKE_RST(*rst_num);
                *rst_num = (*rst_num + 1) & 7;
            }
        }
    }
}

static FJPEG_NOINLINE void emit_gray_batch_rst_avx2(
    fjpeg_scan_state_t *st,
    const int16_t (*zz_y)[64], const uint64_t *nz_y,
    int cnt,
    uint64_t *cur_mcu, uint64_t total_mcus,
    int rst_mcu_interval, int *rst_mcu_rem, int *rst_num,
    int *last_dc_y,
    fjpeg_tok_t **tok_ptr)
{
    int done = 0;
    while (done < cnt) {
        int step = cnt - done;
        if (step > *rst_mcu_rem) step = *rst_mcu_rem;
        if (!st->optimize_coding) {
            if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
            huff_batch_gray_avx2(zz_y + done, nz_y + done, step,
                                 &st->ctx->h_dc_luma, &st->ctx->h_ac_luma,
                                 st->bw, last_dc_y);
        } else {
            for (int i = 0; i < step; i++) {
                *tok_ptr = fjpeg_record_block_tokens_inline(*tok_ptr, zz_y[done + i], nz_y[done + i],
                                                            last_dc_y, 0, st->freq_dc_y, st->freq_ac_y);
            }
        }
        done += step;
        *cur_mcu += (uint64_t)step;
        *rst_mcu_rem -= step;
        if (*rst_mcu_rem == 0) {
            *rst_mcu_rem = rst_mcu_interval;
            if (*cur_mcu < total_mcus) {
                *last_dc_y = 0;
                if (!st->optimize_coding) fjpeg_bw_emit_restart(st->bw, *rst_num);
                else *(*tok_ptr)++ = FJPEG_TOK_MAKE_RST(*rst_num);
                *rst_num = (*rst_num + 1) & 7;
            }
        }
    }
}

void fjpeg_encode_scan_avx2(fjpeg_scan_state_t *st) {
    const int w = st->width;
    const int h = st->height;
    const int stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_pixfmt_t pixfmt = st->pixfmt;
    const fjpeg_quant_t *ql = &st->ctx->q_luma;
    const fjpeg_quant_t *qc = &st->ctx->q_chroma;

    const int mcu_w = (ss == FJPEG_SUBSAMP_420 || ss == FJPEG_SUBSAMP_422) ? 16 : 8;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int mcus_x = (w + mcu_w - 1) / mcu_w;
    const int mcus_y = (h + mcu_h - 1) / mcu_h;
    const int full_x = w / mcu_w;
    const int full_y = h / mcu_h;

    const int row_start = st->row_start;
    const int row_end   = (st->row_end > 0 && st->row_end < mcus_y) ? st->row_end : mcus_y;
    int last_dc_y = 0, last_dc_cb = 0, last_dc_cr = 0;
    const int rst_rows = st->restart_in_rows;
    const int rst_mcu_interval = st->restart_mcu_interval;
    const uint64_t total_mcus = (uint64_t)mcus_x * (uint64_t)mcus_y;
    int rst_countdown = rst_rows;
    int rst_mcu_rem = rst_mcu_interval;
    int rst_num = st->rst_start & 7;
    fjpeg_tok_t *tok_ptr = st->optimize_coding ? st->tok_buf : NULL;

    FJPEG_ALIGN(64) int16_t y_pairs[AVX2_BATCH_MCUS * 2][128];
    FJPEG_ALIGN(64) int16_t c_pairs[AVX2_BATCH_MCUS][128];
    FJPEG_ALIGN(64) int16_t zz_y[AVX2_BATCH_MCUS * 4][64];
    FJPEG_ALIGN(64) int16_t zz_c[AVX2_BATCH_MCUS * 2][64];
    uint64_t nz_y[AVX2_BATCH_MCUS * 4];
    uint64_t nz_c[AVX2_BATCH_MCUS * 2];

    #define STEP_EDGE_RST_AVX2() do { \
        cur_mcu++; \
        if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) { \
            if (--rst_mcu_rem == 0) { \
                rst_mcu_rem = rst_mcu_interval; \
                if (cur_mcu < total_mcus) { \
                    last_dc_y = 0; last_dc_cb = 0; last_dc_cr = 0; \
                    if (!st->optimize_coding) fjpeg_bw_emit_restart(st->bw, rst_num); \
                    else *tok_ptr++ = FJPEG_TOK_MAKE_RST(rst_num); \
                    rst_num = (rst_num + 1) & 7; \
                } \
            } \
        } \
    } while (0)

    for (int my = row_start; my < row_end; my++) {
        if (st->optimize_coding) {
            size_t used = (size_t)(tok_ptr - st->tok_buf);
            size_t need = used + (size_t)mcus_x * (6u * 66u + 1u) + 16u;
            if (need > st->tok_cap) {
                if (FJPEG_UNLIKELY(fjpeg_scan_ensure_tok(st, need) != 0)) {
                    st->tok_oom = 1; /* realloc failed: stop before writing past tok_cap (F4) */
                    break;
                }
                tok_ptr = st->tok_buf + used;
            }
        }

        const int base_y = my * mcu_h;
        uint64_t cur_mcu = (uint64_t)my * (uint64_t)mcus_x;
        if (FJPEG_UNLIKELY(my >= full_y)) {
            for (int mx = 0; mx < mcus_x; mx++) {
                encode_edge_mcu_avx2(st, mx, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX2();
            }
        } else if (ss == FJPEG_SUBSAMP_420) {
            const uint8_t *row_ptrs[16];
            for (int i = 0; i < 16; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX2_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX2_BATCH_MCUS) cnt = AVX2_BATCH_MCUS;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    avx2_color_batch_420(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    avx2_color_batch_420_bgr24(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx2_color_batch_420_rgba(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else {
                    avx2_color_batch_420_bgra(row_ptrs, mx, cnt, y_pairs, c_pairs);
                }
                avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, cnt * 2, ql, zz_y, nz_y);
                avx2_fdct_quant_zz_chroma_2blk_batch((const int16_t (*)[128])c_pairs, cnt, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx2(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                        (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                        st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                                    (const int16_t (*)[64])zz_c, nz_c, cnt, 4, tok_ptr,
                                                    st->freq_dc_y, st->freq_ac_y,
                                                    st->freq_dc_c, st->freq_ac_c,
                                                    &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx2(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX2();
            }
        } else if (ss == FJPEG_SUBSAMP_422) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX2_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX2_BATCH_MCUS) cnt = AVX2_BATCH_MCUS;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    avx2_color_batch_422(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    avx2_color_batch_422_bgr24(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx2_color_batch_422_rgba(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else {
                    avx2_color_batch_422_bgra(row_ptrs, mx, cnt, y_pairs, c_pairs);
                }
                avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, cnt, ql, zz_y, nz_y);
                avx2_fdct_quant_zz_chroma_2blk_batch((const int16_t (*)[128])c_pairs, cnt, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx2(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                        (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                        st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                                    (const int16_t (*)[64])zz_c, nz_c, cnt, 2, tok_ptr,
                                                    st->freq_dc_y, st->freq_ac_y,
                                                    st->freq_dc_c, st->freq_ac_c,
                                                    &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx2(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX2();
            }
        } else if (ss == FJPEG_SUBSAMP_444) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX2_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX2_BATCH_MCUS) cnt = AVX2_BATCH_MCUS;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    avx2_color_batch_444(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    avx2_color_batch_444_bgr24(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx2_color_batch_444_rgba(row_ptrs, mx, cnt, y_pairs, c_pairs);
                } else {
                    avx2_color_batch_444_bgra(row_ptrs, mx, cnt, y_pairs, c_pairs);
                }
                avx2_fdct_quant_zz_2blk_batch((const int16_t (*)[128])y_pairs, (cnt + 1) >> 1, ql, zz_y, nz_y);
                avx2_fdct_quant_zz_chroma_2blk_batch((const int16_t (*)[128])c_pairs, cnt, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx2(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                        (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                        st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx2((const int16_t (*)[64])zz_y, nz_y,
                                                    (const int16_t (*)[64])zz_c, nz_c, cnt, 1, tok_ptr,
                                                    st->freq_dc_y, st->freq_ac_y,
                                                    st->freq_dc_c, st->freq_ac_c,
                                                    &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx2(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX2();
            }
        } else { /* GRAY */
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX2_BATCH_MCUS * 4) {
                int cnt = full_x - mx;
                if (cnt > AVX2_BATCH_MCUS * 4) cnt = AVX2_BATCH_MCUS * 4;
                avx2_gray_fdct_quant_zz_batch(row_ptrs, mx, cnt, ql, zz_y, nz_y);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_gray_batch_rst_avx2(st, (const int16_t (*)[64])zz_y, nz_y, cnt,
                                             &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                             &last_dc_y, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_gray_avx2((const int16_t (*)[64])zz_y, nz_y, cnt,
                                         &st->ctx->h_dc_luma, &st->ctx->h_ac_luma,
                                         st->bw, &last_dc_y);
                } else {
                    for (int i = 0; i < cnt; i++) {
                        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_y[i], nz_y[i],
                                                                   &last_dc_y, 0, st->freq_dc_y, st->freq_ac_y);
                    }
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx2(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX2();
            }
        }
    #undef STEP_EDGE_RST_AVX2

        if (rst_rows > 0 && my + 1 < mcus_y) {
            if (--rst_countdown == 0) {
                rst_countdown = rst_rows;
                last_dc_y = 0; last_dc_cb = 0; last_dc_cr = 0;
                if (!st->optimize_coding) {
                    fjpeg_bw_emit_restart(st->bw, rst_num);
                } else {
                    *tok_ptr++ = FJPEG_TOK_MAKE_RST(rst_num);
                }
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    st->last_dc_y = last_dc_y;
    st->last_dc_cb = last_dc_cb;
    st->last_dc_cr = last_dc_cr;
    if (st->optimize_coding) {
        st->n_toks = (size_t)(tok_ptr - st->tok_buf);
    }
}

#endif /* __x86_64__ */
