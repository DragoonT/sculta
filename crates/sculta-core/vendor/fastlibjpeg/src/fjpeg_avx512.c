#include "fjpeg_huff_inline.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>
#include <string.h>

/* ---------------- AVX-512 64-Byte Speculative-Store 0xFF Byte-Stuffer ---------------- */

uint8_t *fjpeg_stuff_ff_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    const __m512i vff = _mm512_set1_epi8((char)0xFF);

    while (src + 64 <= end) {
        __m512i v = _mm512_loadu_si512(src);
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vff);
        _mm512_storeu_si512(dst, v);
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
    const __m256i vff32 = _mm512_castsi512_si256(vff);
    while (src + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)src);
        uint32_t mask = (uint32_t)_mm256_cmpeq_epi8_mask(v, vff32);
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
    while (src < end) {
        uint8_t b = *src++;
        *dst++ = b;
        if (FJPEG_UNLIKELY(b == 0xFF)) *dst++ = 0x00;
    }
    return dst;
}

/* Fused AVX-512 64-byte bit-shifted 0xFF byte-stuffer (uses vpternlogd 0xE4 + 64-bit mask!) */
uint8_t *fjpeg_stuff_ff_shifted_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t **p_src,
                                       const uint8_t *end, uint32_t s) {
    const uint8_t *src = *p_src;
    const __m128i v_rsh = _mm_cvtsi32_si128((int)s);
    const __m128i v_lsh = _mm_cvtsi32_si128((int)(8u - s));
    const __m512i m_lo  = _mm512_set1_epi8((char)(0xFFu >> s));
    const __m512i vff   = _mm512_set1_epi8((char)0xFF);

    while (src + 64 <= end) {
        __m512i cur  = _mm512_loadu_si512(src);
        __m512i prev = _mm512_loadu_si512(src - 1);
        __m512i a    = _mm512_srl_epi16(cur, v_rsh);
        __m512i b    = _mm512_sll_epi16(prev, v_lsh);
        /* 0xE4 = (A & C) | (B & ~C): picks low (8-s) bits of cur>>s and high s bits of prev<<(8-s) */
        __m512i out  = _mm512_ternarylogic_epi32(a, b, m_lo, 0xE4);
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(out, vff);
        _mm512_storeu_si512(dst, out);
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
    const __m256i m_lo32 = _mm512_castsi512_si256(m_lo);
    const __m256i vff32  = _mm512_castsi512_si256(vff);
    while (src + 32 <= end) {
        __m256i cur  = _mm256_loadu_si256((const __m256i *)src);
        __m256i prev = _mm256_loadu_si256((const __m256i *)(src - 1));
        __m256i a    = _mm256_srl_epi16(cur, v_rsh);
        __m256i b    = _mm256_sll_epi16(prev, v_lsh);
        __m256i out  = _mm256_ternarylogic_epi32(a, b, m_lo32, 0xE4);
        uint32_t mask = (uint32_t)_mm256_cmpeq_epi8_mask(out, vff32);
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

/* ---------------- AVX-512 4-Block Parallel In-Lane 8x8 Transpose ---------------- */

#define AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    __m512i _t0 = _mm512_unpacklo_epi16(r0, r1); \
    __m512i _t1 = _mm512_unpackhi_epi16(r0, r1); \
    __m512i _t2 = _mm512_unpacklo_epi16(r2, r3); \
    __m512i _t3 = _mm512_unpackhi_epi16(r2, r3); \
    __m512i _t4 = _mm512_unpacklo_epi16(r4, r5); \
    __m512i _t5 = _mm512_unpackhi_epi16(r4, r5); \
    __m512i _t6 = _mm512_unpacklo_epi16(r6, r7); \
    __m512i _t7 = _mm512_unpackhi_epi16(r6, r7); \
    \
    __m512i _u0 = _mm512_unpacklo_epi32(_t0, _t2); \
    __m512i _u1 = _mm512_unpackhi_epi32(_t0, _t2); \
    __m512i _u2 = _mm512_unpacklo_epi32(_t1, _t3); \
    __m512i _u3 = _mm512_unpackhi_epi32(_t1, _t3); \
    __m512i _u4 = _mm512_unpacklo_epi32(_t4, _t6); \
    __m512i _u5 = _mm512_unpackhi_epi32(_t4, _t6); \
    __m512i _u6 = _mm512_unpacklo_epi32(_t5, _t7); \
    __m512i _u7 = _mm512_unpackhi_epi32(_t5, _t7); \
    \
    r0 = _mm512_unpacklo_epi64(_u0, _u4); \
    r1 = _mm512_unpackhi_epi64(_u0, _u4); \
    r2 = _mm512_unpacklo_epi64(_u1, _u5); \
    r3 = _mm512_unpackhi_epi64(_u1, _u5); \
    r4 = _mm512_unpacklo_epi64(_u2, _u6); \
    r5 = _mm512_unpackhi_epi64(_u2, _u6); \
    r6 = _mm512_unpacklo_epi64(_u3, _u7); \
    r7 = _mm512_unpackhi_epi64(_u3, _u7); \
} while (0)

/* ---------------- AVX-512 4-Block Parallel 4x4 Direct vpmaddwd ISLOW 1D FDCT ---------------- */

#define PACK_S16_PAIR_512(lo16, hi16) \
    ((int)(((uint32_t)(uint16_t)(int16_t)(hi16) << 16) | (uint32_t)(uint16_t)(int16_t)(lo16)))

#define AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, SHIFT, IS_PASS1) do { \
    __m512i _t0 = _mm512_add_epi16(r0, r7); \
    __m512i _t7 = _mm512_sub_epi16(r0, r7); \
    __m512i _t1 = _mm512_add_epi16(r1, r6); \
    __m512i _t6 = _mm512_sub_epi16(r1, r6); \
    __m512i _t2 = _mm512_add_epi16(r2, r5); \
    __m512i _t5 = _mm512_sub_epi16(r2, r5); \
    __m512i _t3 = _mm512_add_epi16(r3, r4); \
    __m512i _t4 = _mm512_sub_epi16(r3, r4); \
    \
    __m512i _t10 = _mm512_add_epi16(_t0, _t3); \
    __m512i _t13 = _mm512_sub_epi16(_t0, _t3); \
    __m512i _t11 = _mm512_add_epi16(_t1, _t2); \
    __m512i _t12 = _mm512_sub_epi16(_t1, _t2); \
    \
    if (IS_PASS1) { \
        r0 = _mm512_slli_epi16(_mm512_add_epi16(_t10, _t11), 2); \
        r4 = _mm512_slli_epi16(_mm512_sub_epi16(_t10, _t11), 2); \
    } else { \
        __m512i _v2 = _mm512_set1_epi16(2); \
        r0 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(_t10, _t11), _v2), 2); \
        r4 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_t10, _t11), _v2), 2); \
    } \
    \
    __m512i _vrnd = _mm512_set1_epi32(1 << ((SHIFT) - 1)); \
    \
    __m512i _e_lo = _mm512_unpacklo_epi16(_t12, _t13); \
    __m512i _e_hi = _mm512_unpackhi_epi16(_t12, _t13); \
    __m512i _ce2  = _mm512_set1_epi32(PACK_S16_PAIR_512(  4433, 10703)); \
    __m512i _ce6  = _mm512_set1_epi32(PACK_S16_PAIR_512(-10704,  4433)); \
    __m512i _e2l  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_lo, _ce2), _vrnd), SHIFT); \
    __m512i _e2h  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_hi, _ce2), _vrnd), SHIFT); \
    __m512i _e6l  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_lo, _ce6), _vrnd), SHIFT); \
    __m512i _e6h  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_hi, _ce6), _vrnd), SHIFT); \
    r2 = _mm512_packs_epi32(_e2l, _e2h); \
    r6 = _mm512_packs_epi32(_e6l, _e6h); \
    \
    __m512i _t45l = _mm512_unpacklo_epi16(_t4, _t5); \
    __m512i _t45h = _mm512_unpackhi_epi16(_t4, _t5); \
    __m512i _t67l = _mm512_unpacklo_epi16(_t6, _t7); \
    __m512i _t67h = _mm512_unpackhi_epi16(_t6, _t7); \
    \
    __m512i _c7a = _mm512_set1_epi32(PACK_S16_PAIR_512(-11363,  9633)); \
    __m512i _c7b = _mm512_set1_epi32(PACK_S16_PAIR_512( -6436,  2260)); \
    __m512i _o7l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c7a), _mm512_madd_epi16(_t67l, _c7b)), _vrnd), SHIFT); \
    __m512i _o7h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c7a), _mm512_madd_epi16(_t67h, _c7b)), _vrnd), SHIFT); \
    r7 = _mm512_packs_epi32(_o7l, _o7h); \
    \
    __m512i _c5a = _mm512_set1_epi32(PACK_S16_PAIR_512(  9633,  2261)); \
    __m512i _c5b = _mm512_set1_epi32(PACK_S16_PAIR_512(-11362,  6437)); \
    __m512i _o5l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c5a), _mm512_madd_epi16(_t67l, _c5b)), _vrnd), SHIFT); \
    __m512i _o5h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c5a), _mm512_madd_epi16(_t67h, _c5b)), _vrnd), SHIFT); \
    r5 = _mm512_packs_epi32(_o5l, _o5h); \
    \
    __m512i _c3a = _mm512_set1_epi32(PACK_S16_PAIR_512( -6436,-11362)); \
    __m512i _c3b = _mm512_set1_epi32(PACK_S16_PAIR_512( -2259,  9633)); \
    __m512i _o3l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c3a), _mm512_madd_epi16(_t67l, _c3b)), _vrnd), SHIFT); \
    __m512i _o3h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c3a), _mm512_madd_epi16(_t67h, _c3b)), _vrnd), SHIFT); \
    r3 = _mm512_packs_epi32(_o3l, _o3h); \
    \
    __m512i _c1a = _mm512_set1_epi32(PACK_S16_PAIR_512(  2260,  6437)); \
    __m512i _c1b = _mm512_set1_epi32(PACK_S16_PAIR_512(  9633, 11363)); \
    __m512i _o1l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c1a), _mm512_madd_epi16(_t67l, _c1b)), _vrnd), SHIFT); \
    __m512i _o1h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c1a), _mm512_madd_epi16(_t67h, _c1b)), _vrnd), SHIFT); \
    r1 = _mm512_packs_epi32(_o1l, _o1h); \
} while (0)

/* ---------------- AVX-512BW vpsrlvw Quant + 2-op vpermt2w Zigzag + 2-op nzmask ---------------- */

static FJPEG_ALIGN(64) const int16_t zz_idx_lo_512[32] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
};
static FJPEG_ALIGN(64) const int16_t zz_idx_hi_512[32] = {
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

#define AVX512_QUANT_ROW_M(c_var, qt, row, vzero, out_mag) do { \
    __mmask32 _neg = _mm512_movepi16_mask(c_var); \
    __m512i _av    = _mm512_abs_epi16(c_var); \
    __m512i _sum   = _mm512_add_epi16(_av, _mm512_load_si512((qt)->corr_512[row])); \
    __m512i _prod  = _mm512_mulhi_epu16(_sum, _mm512_load_si512((qt)->recip_512[row])); \
    __m512i _mag   = _mm512_srlv_epi16(_prod, _mm512_load_si512((qt)->shift_512[row])); \
    (out_mag) = _mag; \
    (c_var)   = _mm512_mask_sub_epi16(_mag, _neg, (vzero), _mag); \
} while (0)

/* Repack 4x128-bit lanes across 4 ZMMs: r0..r3 -> b0..b3 (each b_k = [r0_Lk, r1_Lk, r2_Lk, r3_Lk]) */
#define AVX512_REPACK_4LANES(r0, r1, r2, r3, b0, b1, b2, b3) do { \
    __m512i _p0 = _mm512_shuffle_i64x2(r0, r1, 0x44); \
    __m512i _p1 = _mm512_shuffle_i64x2(r0, r1, 0xEE); \
    __m512i _p2 = _mm512_shuffle_i64x2(r2, r3, 0x44); \
    __m512i _p3 = _mm512_shuffle_i64x2(r2, r3, 0xEE); \
    b0 = _mm512_shuffle_i64x2(_p0, _p2, 0x88); \
    b1 = _mm512_shuffle_i64x2(_p0, _p2, 0xDD); \
    b2 = _mm512_shuffle_i64x2(_p1, _p3, 0x88); \
    b3 = _mm512_shuffle_i64x2(_p1, _p3, 0xDD); \
} while (0)

#define AVX512_ZZ_STORE_1BLK(top, bot, idx_lo, idx_hi, dst, nz_dst, val_ok) do { \
    __m512i _zlo = _mm512_permutex2var_epi16((top), (idx_lo), (bot)); \
    __m512i _zhi = _mm512_permutex2var_epi16((top), (idx_hi), (bot)); \
    _mm512_store_si512((dst) +  0, _zlo); \
    _mm512_store_si512((dst) + 32, _zhi); \
    (nz_dst) = ((uint64_t)_mm512_mask_test_epi16_mask(0xFFFFFFFEu, _zlo, _zlo) | (uint64_t)(val_ok)) \
             | ((uint64_t)_mm512_test_epi16_mask(_zhi, _zhi) << 32); \
} while (0)

#define AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt, vzero, idx_lo, idx_hi, d0, d1, d2, d3, n0, n1, n2, n3) do { \
    __m512i _m0, _m1, _m2, _m3, _m4, _m5, _m6, _m7; \
    AVX512_QUANT_ROW_M(r0, qt, 0, vzero, _m0); \
    AVX512_QUANT_ROW_M(r1, qt, 1, vzero, _m1); \
    AVX512_QUANT_ROW_M(r2, qt, 2, vzero, _m2); \
    AVX512_QUANT_ROW_M(r3, qt, 3, vzero, _m3); \
    AVX512_QUANT_ROW_M(r4, qt, 4, vzero, _m4); \
    AVX512_QUANT_ROW_M(r5, qt, 5, vzero, _m5); \
    AVX512_QUANT_ROW_M(r6, qt, 6, vzero, _m6); \
    AVX512_QUANT_ROW_M(r7, qt, 7, vzero, _m7); \
    _m0 = _mm512_maskz_mov_epi16(0xFEFEFEFEu, _m0); \
    __m512i _mo = _mm512_or_si512( \
        _mm512_or_si512(_mm512_or_si512(_m0, _m1), _mm512_or_si512(_m2, _m3)), \
        _mm512_or_si512(_mm512_or_si512(_m4, _m5), _mm512_or_si512(_m6, _m7))); \
    uint32_t _vok = (uint32_t)_mm512_cmplt_epu16_mask(_mo, _mm512_set1_epi16(64)); \
    __m512i _t0, _t1, _t2, _t3, _b0, _b1, _b2, _b3; \
    AVX512_REPACK_4LANES(r0, r1, r2, r3, _t0, _t1, _t2, _t3); \
    AVX512_REPACK_4LANES(r4, r5, r6, r7, _b0, _b1, _b2, _b3); \
    AVX512_ZZ_STORE_1BLK(_t0, _b0, idx_lo, idx_hi, d0, n0, ((_vok & 0x000000FFu) == 0x000000FFu)); \
    AVX512_ZZ_STORE_1BLK(_t1, _b1, idx_lo, idx_hi, d1, n1, ((_vok & 0x0000FF00u) == 0x0000FF00u)); \
    AVX512_ZZ_STORE_1BLK(_t2, _b2, idx_lo, idx_hi, d2, n2, ((_vok & 0x00FF0000u) == 0x00FF0000u)); \
    AVX512_ZZ_STORE_1BLK(_t3, _b3, idx_lo, idx_hi, d3, n3, ((_vok & 0xFF000000u) == 0xFF000000u)); \
} while (0)

/* ---------------- Micro-kernel B: 4-Block Parallel AVX-512 FDCT + Quant + vpermt2w ZZ ---------------- */

/* Contiguous output: quad q -> zz_out[4*q + 0..3] */
static FJPEG_NOINLINE void avx512_fdct_quant_zz_4blk_batch(
    const int16_t (*FJPEG_RESTRICT in_quads)[256],
    int n_quads,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero  = _mm512_setzero_si512();
    const __m512i idx_lo = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi = _mm512_load_si512(zz_idx_hi_512);

    for (int i = 0; i < n_quads; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_quads[i];
        __m512i r0 = _mm512_load_si512(src +   0);
        __m512i r1 = _mm512_load_si512(src +  32);
        __m512i r2 = _mm512_load_si512(src +  64);
        __m512i r3 = _mm512_load_si512(src +  96);
        __m512i r4 = _mm512_load_si512(src + 128);
        __m512i r5 = _mm512_load_si512(src + 160);
        __m512i r6 = _mm512_load_si512(src + 192);
        __m512i r7 = _mm512_load_si512(src + 224);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                  zz_out[4 * i + 0], zz_out[4 * i + 1], zz_out[4 * i + 2], zz_out[4 * i + 3],
                                  nz_out[4 * i + 0], nz_out[4 * i + 1], nz_out[4 * i + 2], nz_out[4 * i + 3]);
    }
}

/* Chroma-specialized 4-block parallel FDCT+Quant+ZZ with ultra-clean zero-bottom skip */
static FJPEG_NOINLINE void avx512_fdct_quant_zz_chroma_4blk_batch(
    const int16_t (*FJPEG_RESTRICT in_quads)[256],
    int n_quads,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero    = _mm512_setzero_si512();
    const __m512i idx_lo   = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi   = _mm512_load_si512(zz_idx_hi_512);
    const __m512i vmin_bot = _mm512_set1_epi16((int16_t)qt->min_bot_corr);

    for (int i = 0; i < n_quads; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_quads[i];
        __m512i r0 = _mm512_load_si512(src +   0);
        __m512i r1 = _mm512_load_si512(src +  32);
        __m512i r2 = _mm512_load_si512(src +  64);
        __m512i r3 = _mm512_load_si512(src +  96);
        __m512i r4 = _mm512_load_si512(src + 128);
        __m512i r5 = _mm512_load_si512(src + 160);
        __m512i r6 = _mm512_load_si512(src + 192);
        __m512i r7 = _mm512_load_si512(src + 224);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        __m512i bot_max = _mm512_max_epi16(
            _mm512_max_epi16(_mm512_abs_epi16(r4), _mm512_abs_epi16(r5)),
            _mm512_max_epi16(_mm512_abs_epi16(r6), _mm512_abs_epi16(r7)));
        if (FJPEG_LIKELY(_mm512_cmpgt_epi16_mask(vmin_bot, bot_max) == 0xFFFFFFFFu)) {
            __m512i m0, m1, m2, m3;
            AVX512_QUANT_ROW_M(r0, qtp, 0, vzero, m0);
            AVX512_QUANT_ROW_M(r1, qtp, 1, vzero, m1);
            AVX512_QUANT_ROW_M(r2, qtp, 2, vzero, m2);
            AVX512_QUANT_ROW_M(r3, qtp, 3, vzero, m3);
            m0 = _mm512_maskz_mov_epi16(0xFEFEFEFEu, m0);
            __m512i mo = _mm512_or_si512(_mm512_or_si512(m0, m1), _mm512_or_si512(m2, m3));
            uint32_t vok = (uint32_t)_mm512_cmplt_epu16_mask(mo, _mm512_set1_epi16(64));
            __m512i t0, t1, t2, t3;
            AVX512_REPACK_4LANES(r0, r1, r2, r3, t0, t1, t2, t3);
            AVX512_ZZ_STORE_1BLK(t0, vzero, idx_lo, idx_hi, zz_out[4 * i + 0], nz_out[4 * i + 0], ((vok & 0x000000FFu) == 0x000000FFu));
            AVX512_ZZ_STORE_1BLK(t1, vzero, idx_lo, idx_hi, zz_out[4 * i + 1], nz_out[4 * i + 1], ((vok & 0x0000FF00u) == 0x0000FF00u));
            AVX512_ZZ_STORE_1BLK(t2, vzero, idx_lo, idx_hi, zz_out[4 * i + 2], nz_out[4 * i + 2], ((vok & 0x00FF0000u) == 0x00FF0000u));
            AVX512_ZZ_STORE_1BLK(t3, vzero, idx_lo, idx_hi, zz_out[4 * i + 3], nz_out[4 * i + 3], ((vok & 0xFF000000u) == 0xFF000000u));
        } else {
            AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                      zz_out[4 * i + 0], zz_out[4 * i + 1], zz_out[4 * i + 2], zz_out[4 * i + 3],
                                      nz_out[4 * i + 0], nz_out[4 * i + 1], nz_out[4 * i + 2], nz_out[4 * i + 3]);
        }
    }
}

/* Grayscale fused load + level-shift + 4-block parallel AVX-512 FDCT + Quant + vpermt2w ZZ */
static FJPEG_NOINLINE void avx512_gray_fdct_quant_zz_batch(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero  = _mm512_setzero_si512();
    const __m512i v128   = _mm512_set1_epi16(128);
    const __m512i idx_lo = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi = _mm512_load_si512(zz_idx_hi_512);

    int i = 0;
    for (; i + 3 < count; i += 4) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m512i r0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[0] + xoff))), v128);
        __m512i r1 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[1] + xoff))), v128);
        __m512i r2 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[2] + xoff))), v128);
        __m512i r3 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[3] + xoff))), v128);
        __m512i r4 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[4] + xoff))), v128);
        __m512i r5 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[5] + xoff))), v128);
        __m512i r6 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[6] + xoff))), v128);
        __m512i r7 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[7] + xoff))), v128);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                  zz_out[i + 0], zz_out[i + 1], zz_out[i + 2], zz_out[i + 3],
                                  nz_out[i + 0], nz_out[i + 1], nz_out[i + 2], nz_out[i + 3]);
    }
    if (i < count) {
        int rem = count - i; /* 1..3 */
        __mmask32 load_mask = (rem == 1) ? 0x000000FFu : ((rem == 2) ? 0x0000FFFFu : 0x00FFFFFFu);
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m512i r0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[0] + xoff)), v128);
        __m512i r1 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[1] + xoff)), v128);
        __m512i r2 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[2] + xoff)), v128);
        __m512i r3 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[3] + xoff)), v128);
        __m512i r4 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[4] + xoff)), v128);
        __m512i r5 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[5] + xoff)), v128);
        __m512i r6 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[6] + xoff)), v128);
        __m512i r7 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[7] + xoff)), v128);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        FJPEG_ALIGN(64) int16_t tmp_zz[4][64];
        uint64_t tmp_nz[4];
        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt, vzero, idx_lo, idx_hi,
                                  tmp_zz[0], tmp_zz[1], tmp_zz[2], tmp_zz[3],
                                  tmp_nz[0], tmp_nz[1], tmp_nz[2], tmp_nz[3]);
        for (int k = 0; k < rem; k++) {
            memcpy(zz_out[i + k], tmp_zz[k], 128);
            nz_out[i + k] = tmp_nz[k];
        }
    }
}

/* ---------------- Micro-kernel A: 32-Pixel 1-Mul vpmulhw RGB24 -> (Y-128, -Cb, -Cr) ---------------- */

#define REP4_16(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15

static FJPEG_ALIGN(64) const int8_t shuf512_rL[64] = { REP4_16( 0,-1, 3,-1, 6,-1, 9,-1,12,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_rR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 7,-1,10,-1,13,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_gL[64] = { REP4_16( 1,-1, 4,-1, 7,-1,10,-1,13,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_gR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 8,-1,11,-1,14,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_bL[64] = { REP4_16( 2,-1, 5,-1, 8,-1,11,-1,14,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_bR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 9,-1,12,-1,15,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_rgba0[64] = { REP4_16( 0,-1, 4,-1, 8,-1,12,-1,-1,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_rgba1[64] = { REP4_16( 1,-1, 5,-1, 9,-1,13,-1,-1,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_rgba2[64] = { REP4_16( 2,-1, 6,-1,10,-1,14,-1,-1,-1,-1,-1,-1,-1,-1,-1) };

#define SHUF16_256_512(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    _mm256_broadcastsi128_si256(_mm_setr_epi8( \
        (char)(b0),(char)(b1),(char)(b2),(char)(b3),(char)(b4),(char)(b5),(char)(b6),(char)(b7), \
        (char)(b8),(char)(b9),(char)(b10),(char)(b11),(char)(b12),(char)(b13),(char)(b14),(char)(b15)))

/* Runtime detection of AVX-512 VBMI (CPUID leaf 7, subleaf 0, ECX bit 1) */
static int avx512_has_vbmi(void) {
    static int cached = -1;
    if (FJPEG_UNLIKELY(cached < 0)) {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
        cached = (int)((ecx >> 1) & 1u);
    }
    return cached;
}

/* AVX-512 VBMI 32-pixel RGB24 -> int16_t[32] deinterleave indices for (b0=s[0..63], b1=s[32..95]) */
static FJPEG_ALIGN(64) const uint8_t vbmi_idx_r[64] = {
     0,0,  3,0,  6,0,  9,0, 12,0, 15,0, 18,0, 21,0,
    24,0, 27,0, 30,0, 33,0, 36,0, 39,0, 42,0, 45,0,
    48,0, 51,0, 54,0, 57,0, 60,0, 63,0, 98,0,101,0,
   104,0,107,0,110,0,113,0,116,0,119,0,122,0,125,0,
};
static FJPEG_ALIGN(64) const uint8_t vbmi_idx_g[64] = {
     1,0,  4,0,  7,0, 10,0, 13,0, 16,0, 19,0, 22,0,
    25,0, 28,0, 31,0, 34,0, 37,0, 40,0, 43,0, 46,0,
    49,0, 52,0, 55,0, 58,0, 61,0, 96,0, 99,0,102,0,
   105,0,108,0,111,0,114,0,117,0,120,0,123,0,126,0,
};
static FJPEG_ALIGN(64) const uint8_t vbmi_idx_b[64] = {
     2,0,  5,0,  8,0, 11,0, 14,0, 17,0, 20,0, 23,0,
    26,0, 29,0, 32,0, 35,0, 38,0, 41,0, 44,0, 47,0,
    50,0, 53,0, 56,0, 59,0, 62,0, 97,0,100,0,103,0,
   106,0,109,0,112,0,115,0,118,0,121,0,124,0,127,0,
};

#define AVX512_RGB_MATH_512(R, G, B, out_y, out_ncb, out_ncr) do { \
    __m512i _RG = _mm512_sub_epi16((R), (G)); \
    __m512i _BG = _mm512_sub_epi16((B), (G)); \
    __m512i _rg_bg_lo = _mm512_unpacklo_epi16(_RG, _BG); \
    __m512i _rg_bg_hi = _mm512_unpackhi_epi16(_RG, _BG); \
    const __m512i _v32768 = _mm512_set1_epi32(32768); \
    const __m512i _cy = _mm512_set1_epi32(PACK_S16_PAIR_512(19595, 7471)); \
    __m512i _y_lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_rg_bg_lo, _cy), _v32768), 16); \
    __m512i _y_hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_rg_bg_hi, _cy), _v32768), 16); \
    (out_y) = _mm512_add_epi16(_mm512_packs_epi32(_y_lo, _y_hi), _mm512_sub_epi16((G), _mm512_set1_epi16(128))); \
    const __m512i _v1 = _mm512_set1_epi16(1); \
    (out_ncb) = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_mulhi_epi16(_RG, _mm512_set1_epi16(22118)), _BG), _v1), 1); \
    (out_ncr) = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_mulhi_epi16(_BG, _mm512_set1_epi16(10658)), _RG), _v1), 1); \
} while (0)

/* Standard AVX-512BW RGB24 deinterleave (Skylake-SP compatible) */
#define AVX512_RGB32_TO_YNCC_BW(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 32); \
    const __m512i _idx_pL = _mm512_setr_epi64(0, 1, 3, 4, 6, 7, 13, 14); \
    const __m512i _idx_pR = _mm512_setr_epi64(1, 2, 4, 5, 7, 12, 14, 15); \
    __m512i _pL = _mm512_permutex2var_epi64(_b0, _idx_pL, _b1); \
    __m512i _pR = _mm512_permutex2var_epi64(_b0, _idx_pR, _b1); \
    __m512i _R = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_rL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_rR))); \
    __m512i _G = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_gL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_gR))); \
    __m512i _B = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_bL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_bR))); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

/* AVX-512 VBMI RGB24 deinterleave (3x vpermt2b replaces 11 shuffles/ORs on Ice Lake / Zen 4+!) */
#define AVX512_RGB32_TO_YNCC_VBMI(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 32); \
    const __mmask64 _keven = 0x5555555555555555ULL; \
    __m512i _R = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_r), _b1); \
    __m512i _G = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_g), _b1); \
    __m512i _B = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_b), _b1); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

#define AVX512_BGR32_TO_YNCC_BW(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 32); \
    const __m512i _idx_pL = _mm512_setr_epi64(0, 1, 3, 4, 6, 7, 13, 14); \
    const __m512i _idx_pR = _mm512_setr_epi64(1, 2, 4, 5, 7, 12, 14, 15); \
    __m512i _pL = _mm512_permutex2var_epi64(_b0, _idx_pL, _b1); \
    __m512i _pR = _mm512_permutex2var_epi64(_b0, _idx_pR, _b1); \
    __m512i _B = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_rL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_rR))); \
    __m512i _G = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_gL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_gR))); \
    __m512i _R = _mm512_or_si512( \
        _mm512_shuffle_epi8(_pL, _mm512_load_si512(shuf512_bL)), \
        _mm512_shuffle_epi8(_pR, _mm512_load_si512(shuf512_bR))); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

#define AVX512_BGR32_TO_YNCC_VBMI(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 32); \
    const __mmask64 _keven = 0x5555555555555555ULL; \
    __m512i _B = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_r), _b1); \
    __m512i _G = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_g), _b1); \
    __m512i _R = _mm512_maskz_permutex2var_epi8(_keven, _b0, _mm512_load_si512(vbmi_idx_b), _b1); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

/* Native 32-pixel (128-byte) RGBA / BGRA AVX-512BW deinterleave */
#define AVX512_RGBA32_TO_YNCC(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 64); \
    __m512i _v0 = _mm512_shuffle_i64x2(_b0, _b1, 0x88); \
    __m512i _v1 = _mm512_shuffle_i64x2(_b0, _b1, 0xDD); \
    __m512i _sr = _mm512_load_si512(shuf512_rgba0); \
    __m512i _sg = _mm512_load_si512(shuf512_rgba1); \
    __m512i _sb = _mm512_load_si512(shuf512_rgba2); \
    __m512i _R = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sr), _mm512_shuffle_epi8(_v1, _sr)); \
    __m512i _G = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sg), _mm512_shuffle_epi8(_v1, _sg)); \
    __m512i _B = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sb), _mm512_shuffle_epi8(_v1, _sb)); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

#define AVX512_BGRA32_TO_YNCC(s_ptr, out_y, out_ncb, out_ncr) do { \
    __m512i _b0 = _mm512_loadu_si512((s_ptr) +  0); \
    __m512i _b1 = _mm512_loadu_si512((s_ptr) + 64); \
    __m512i _v0 = _mm512_shuffle_i64x2(_b0, _b1, 0x88); \
    __m512i _v1 = _mm512_shuffle_i64x2(_b0, _b1, 0xDD); \
    __m512i _sb = _mm512_load_si512(shuf512_rgba0); \
    __m512i _sg = _mm512_load_si512(shuf512_rgba1); \
    __m512i _sr = _mm512_load_si512(shuf512_rgba2); \
    __m512i _B = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sb), _mm512_shuffle_epi8(_v1, _sb)); \
    __m512i _G = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sg), _mm512_shuffle_epi8(_v1, _sg)); \
    __m512i _R = _mm512_unpacklo_epi64(_mm512_shuffle_epi8(_v0, _sr), _mm512_shuffle_epi8(_v1, _sr)); \
    AVX512_RGB_MATH_512(_R, _G, _B, out_y, out_ncb, out_ncr); \
} while (0)

/* Safe 16-pixel helper for odd trailing MCUs (reads strictly 48 or 64 bytes!) */
static FJPEG_NOINLINE void avx512_px16_to_yncc_256(
    const uint8_t *s, fjpeg_pixfmt_t pixfmt,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i R, G, B;
    if (pixfmt == FJPEG_PIXFMT_RGBA || pixfmt == FJPEG_PIXFMT_BGRA) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 32));
        __m256i v0 = _mm256_permute2x128_si256(b0, b1, 0x20);
        __m256i v1 = _mm256_permute2x128_si256(b0, b1, 0x31);
        __m256i s0 = SHUF16_256_512( 0,-1, 4,-1, 8,-1,12,-1,-1,-1,-1,-1,-1,-1,-1,-1);
        __m256i s1 = SHUF16_256_512( 1,-1, 5,-1, 9,-1,13,-1,-1,-1,-1,-1,-1,-1,-1,-1);
        __m256i s2 = SHUF16_256_512( 2,-1, 6,-1,10,-1,14,-1,-1,-1,-1,-1,-1,-1,-1,-1);
        __m256i c0 = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, s0), _mm256_shuffle_epi8(v1, s0));
        G          = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, s1), _mm256_shuffle_epi8(v1, s1));
        __m256i c2 = _mm256_unpacklo_epi64(_mm256_shuffle_epi8(v0, s2), _mm256_shuffle_epi8(v1, s2));
        if (pixfmt == FJPEG_PIXFMT_RGBA) { R = c0; B = c2; } else { R = c2; B = c0; }
    } else {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 16));
        __m256i m  = _mm256_alignr_epi8(b1, b0, 8);
        __m256i pL = _mm256_blend_epi32(b0, m, 0xF0);
        __m256i pR = _mm256_blend_epi32(m, b1, 0xF0);
        __m256i c0 = _mm256_or_si256(
            _mm256_shuffle_epi8(pL, SHUF16_256_512( 0,-1, 3,-1, 6,-1, 9,-1,12,-1,-1,-1,-1,-1,-1,-1)),
            _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 7,-1,10,-1,13,-1)));
        G = _mm256_or_si256(
            _mm256_shuffle_epi8(pL, SHUF16_256_512( 1,-1, 4,-1, 7,-1,10,-1,13,-1,-1,-1,-1,-1,-1,-1)),
            _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 8,-1,11,-1,14,-1)));
        __m256i c2 = _mm256_or_si256(
            _mm256_shuffle_epi8(pL, SHUF16_256_512( 2,-1, 5,-1, 8,-1,11,-1,14,-1,-1,-1,-1,-1,-1,-1)),
            _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 9,-1,12,-1,15,-1)));
        if (pixfmt == FJPEG_PIXFMT_RGB24) { R = c0; B = c2; } else { R = c2; B = c0; }
    }

    __m256i RG = _mm256_sub_epi16(R, G);
    __m256i BG = _mm256_sub_epi16(B, G);
    __m256i rg_bg_lo = _mm256_unpacklo_epi16(RG, BG);
    __m256i rg_bg_hi = _mm256_unpackhi_epi16(RG, BG);
    const __m256i v32768 = _mm256_set1_epi32(32768);
    const __m256i cy = _mm256_set1_epi32(PACK_S16_PAIR_512(19595, 7471));
    __m256i y_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_lo, cy), v32768), 16);
    __m256i y_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_hi, cy), v32768), 16);
    *out_y = _mm256_add_epi16(_mm256_packs_epi32(y_lo, y_hi), _mm256_sub_epi16(G, _mm256_set1_epi16(128)));

    const __m256i v1 = _mm256_set1_epi16(1);
    *out_ncb = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(RG, _mm256_set1_epi16(22118)), BG), v1), 1);
    *out_ncr = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(BG, _mm256_set1_epi16(10658)), RG), v1), 1);
}

/* ---------------- Fused In-Register AVX-512 Color -> Y FDCT + Quant + ZZ ----------------
 * Eliminates 100% of `y_quads` stack stores & reloads (2,048 B/2-MCU in 4:2:0, 1,024 B/2-MCU
 * in 4:2:2): each 8-row Y quad stays in 8 ZMMs straight from RGB24 into 2D FDCT + Quant + ZZ!
 */
#define AVX512_FUSED_420_PAIR(rbase, pair_i, yr_even, yr_odd, RGB32_MAC) do { \
    const int _rr = (rbase) + 2 * (pair_i); \
    __builtin_prefetch(row_ptrs[_rr]     + xoff + 384, 0, 1); \
    __builtin_prefetch(row_ptrs[_rr + 1] + xoff + 384, 0, 1); \
    __m512i _ncb0, _ncr0, _ncb1, _ncr1; \
    RGB32_MAC(row_ptrs[_rr]     + xoff, (yr_even), _ncb0, _ncr0); \
    __m512i _nc0_h = _mm512_packs_epi32(_mm512_madd_epi16(_ncb0, vones16), \
                                        _mm512_madd_epi16(_ncr0, vones16)); \
    RGB32_MAC(row_ptrs[_rr + 1] + xoff, (yr_odd),  _ncb1, _ncr1); \
    __m512i _nc1_h = _mm512_packs_epi32(_mm512_madd_epi16(_ncb1, vones16), \
                                        _mm512_madd_epi16(_ncr1, vones16)); \
    __m512i _cc = _mm512_srai_epi16(_mm512_sub_epi16(vbias12_16, _mm512_add_epi16(_nc0_h, _nc1_h)), 2); \
    _mm512_store_si512(cq + (half * 4 + (pair_i)) * 32, _mm512_permutexvar_epi64(idx_cc, _cc)); \
} while (0)

static FJPEG_NOINLINE void avx512_fused_420_odd_tail(
    const uint8_t *row_ptrs[16], int mx_start, int m, fjpeg_pixfmt_t pixfmt,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    const __m512i vzero    = _mm512_setzero_si512();
    const __m512i idx_lo   = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi   = _mm512_load_si512(zz_idx_hi_512);
    const size_t xstep     = (pixfmt == FJPEG_PIXFMT_RGBA || pixfmt == FJPEG_PIXFMT_BGRA) ? 64u : 48u;
    const size_t xoff      = (size_t)(mx_start + m) * xstep;
    int16_t *cq            = c_quads[m >> 1];
    const __m256i vones256 = _mm256_set1_epi16(1);
    const __m256i vbias256 = _mm256_set1_epi32(PACK_S16_PAIR_512(1, 2));
    const __m256i vz256    = _mm256_setzero_si256();
    for (int half = 0; half < 2; half++) {
        const int rbase = half * 8;
        __m512i yv[8];
        for (int r = 0; r < 4; r++) {
            __m256i ya, ncb0, ncr0, yb, ncb1, ncr1;
            avx512_px16_to_yncc_256(row_ptrs[rbase + 2 * r]     + xoff, pixfmt, &ya, &ncb0, &ncr0);
            avx512_px16_to_yncc_256(row_ptrs[rbase + 2 * r + 1] + xoff, pixfmt, &yb, &ncb1, &ncr1);
            yv[2 * r]     = _mm512_zextsi256_si512(ya);
            yv[2 * r + 1] = _mm512_zextsi256_si512(yb);
            __m256i nc0 = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones256), _mm256_madd_epi16(ncr0, vones256));
            __m256i nc1 = _mm256_packs_epi32(_mm256_madd_epi16(ncb1, vones256), _mm256_madd_epi16(ncr1, vones256));
            __m256i cc  = _mm256_srai_epi16(_mm256_sub_epi16(vbias256, _mm256_add_epi16(nc0, nc1)), 2);
            _mm256_store_si256((__m256i *)(cq + (half * 4 + r) * 32 +  0), _mm256_permute4x64_epi64(cc, 0xD8));
            _mm256_store_si256((__m256i *)(cq + (half * 4 + r) * 32 + 16), vz256);
        }
        __m512i y0 = yv[0], y1 = yv[1], y2 = yv[2], y3 = yv[3];
        __m512i y4 = yv[4], y5 = yv[5], y6 = yv[6], y7 = yv[7];
        AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7);
        AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 11, 1);
        AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7);
        AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 15, 0);
        const int base = 4 * m + half * 2;
        AVX512_QUANT_ZZ_4BLK_BODY(y0, y1, y2, y3, y4, y5, y6, y7, ql, vzero, idx_lo, idx_hi,
                                  zz_y[base + 0], zz_y[base + 1], zz_y[base + 4], zz_y[base + 5],
                                  nz_y[base + 0], nz_y[base + 1], nz_y[base + 4], nz_y[base + 5]);
    }
}

#define AVX512_FUSED_420_BODY(RGB32_MAC, XSTEP, PIXFMT_ENUM) do { \
    const __m512i vzero      = _mm512_setzero_si512(); \
    const __m512i idx_lo     = _mm512_load_si512(zz_idx_lo_512); \
    const __m512i idx_hi     = _mm512_load_si512(zz_idx_hi_512); \
    const __m512i vones16    = _mm512_set1_epi16(1); \
    const __m512i vbias12_16 = _mm512_set1_epi32(PACK_S16_PAIR_512(1, 2)); \
    const __m512i idx_cc     = _mm512_setr_epi64(0, 2, 1, 3, 4, 6, 5, 7); \
    int m = 0; \
    for (; m + 1 < count; m += 2) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *cq = c_quads[m >> 1]; \
        for (int half = 0; half < 2; half++) { \
            const fjpeg_quant_t *qlp = ql; \
            __asm__ volatile("" : "+r"(qlp)); \
            const int rbase = half * 8; \
            __m512i y0, y1, y2, y3, y4, y5, y6, y7; \
            AVX512_FUSED_420_PAIR(rbase, 0, y0, y1, RGB32_MAC); \
            AVX512_FUSED_420_PAIR(rbase, 1, y2, y3, RGB32_MAC); \
            AVX512_FUSED_420_PAIR(rbase, 2, y4, y5, RGB32_MAC); \
            AVX512_FUSED_420_PAIR(rbase, 3, y6, y7, RGB32_MAC); \
            AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7); \
            AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 11, 1); \
            AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7); \
            AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 15, 0); \
            const int base = 4 * m + half * 2; \
            AVX512_QUANT_ZZ_4BLK_BODY(y0, y1, y2, y3, y4, y5, y6, y7, qlp, vzero, idx_lo, idx_hi, \
                                      zz_y[base + 0], zz_y[base + 1], zz_y[base + 4], zz_y[base + 5], \
                                      nz_y[base + 0], nz_y[base + 1], nz_y[base + 4], nz_y[base + 5]); \
        } \
    } \
    if (FJPEG_UNLIKELY(m < count)) { \
        avx512_fused_420_odd_tail(row_ptrs, mx_start, m, (PIXFMT_ENUM), ql, c_quads, zz_y, nz_y); \
    } \
} while (0)

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_420_batch(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_RGB32_TO_YNCC_BW, 48u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_fdct_quant_zz_420_batch_vbmi(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_RGB32_TO_YNCC_VBMI, 48u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_420_batch_bgr24(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_BGR32_TO_YNCC_BW, 48u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_fdct_quant_zz_420_batch_bgr24_vbmi(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_BGR32_TO_YNCC_VBMI, 48u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_420_batch_rgba(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_RGBA32_TO_YNCC, 64u, FJPEG_PIXFMT_RGBA);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_420_batch_bgra(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_420_BODY(AVX512_BGRA32_TO_YNCC, 64u, FJPEG_PIXFMT_BGRA);
}

static FJPEG_NOINLINE void avx512_fused_422_odd_tail(
    const uint8_t *row_ptrs[8], int mx_start, int m, fjpeg_pixfmt_t pixfmt,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    const __m512i vzero    = _mm512_setzero_si512();
    const __m512i idx_lo   = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi   = _mm512_load_si512(zz_idx_hi_512);
    const size_t xstep     = (pixfmt == FJPEG_PIXFMT_RGBA || pixfmt == FJPEG_PIXFMT_BGRA) ? 64u : 48u;
    const size_t xoff      = (size_t)(mx_start + m) * xstep;
    int16_t *cq            = c_quads[m >> 1];
    const __m256i vones256 = _mm256_set1_epi16(1);
    const __m256i vbias256 = _mm256_set1_epi32(PACK_S16_PAIR_512(0, 1));
    const __m256i vz256    = _mm256_setzero_si256();
    __m512i yv[8];
    for (int r = 0; r < 8; r++) {
        __m256i ya, ncb0, ncr0;
        avx512_px16_to_yncc_256(row_ptrs[r] + xoff, pixfmt, &ya, &ncb0, &ncr0);
        yv[r] = _mm512_zextsi256_si512(ya);
        __m256i nc_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones256), _mm256_madd_epi16(ncr0, vones256));
        __m256i cc   = _mm256_srai_epi16(_mm256_sub_epi16(vbias256, nc_h), 1);
        _mm256_store_si256((__m256i *)(cq + r * 32 +  0), _mm256_permute4x64_epi64(cc, 0xD8));
        _mm256_store_si256((__m256i *)(cq + r * 32 + 16), vz256);
    }
    __m512i y0 = yv[0], y1 = yv[1], y2 = yv[2], y3 = yv[3];
    __m512i y4 = yv[4], y5 = yv[5], y6 = yv[6], y7 = yv[7];
    AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7);
    AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 11, 1);
    AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7);
    AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 15, 0);
    const int base = 2 * m;
    AVX512_QUANT_ZZ_4BLK_BODY(y0, y1, y2, y3, y4, y5, y6, y7, ql, vzero, idx_lo, idx_hi,
                              zz_y[base + 0], zz_y[base + 1], zz_y[base + 2], zz_y[base + 3],
                              nz_y[base + 0], nz_y[base + 1], nz_y[base + 2], nz_y[base + 3]);
}

#define AVX512_FUSED_422_ROW(ri, yr_out, RGB32_MAC) do { \
    __builtin_prefetch(row_ptrs[ri] + xoff + 384, 0, 1); \
    __m512i _ncb0, _ncr0; \
    RGB32_MAC(row_ptrs[ri] + xoff, (yr_out), _ncb0, _ncr0); \
    __m512i _nc_h = _mm512_packs_epi32(_mm512_madd_epi16(_ncb0, vones16), \
                                       _mm512_madd_epi16(_ncr0, vones16)); \
    __m512i _cc = _mm512_srai_epi16(_mm512_sub_epi16(vbias01_16, _nc_h), 1); \
    _mm512_store_si512(cq + (ri) * 32, _mm512_permutexvar_epi64(idx_cc, _cc)); \
} while (0)

#define AVX512_FUSED_422_BODY(RGB32_MAC, XSTEP, PIXFMT_ENUM) do { \
    const __m512i vzero      = _mm512_setzero_si512(); \
    const __m512i idx_lo     = _mm512_load_si512(zz_idx_lo_512); \
    const __m512i idx_hi     = _mm512_load_si512(zz_idx_hi_512); \
    const __m512i vones16    = _mm512_set1_epi16(1); \
    const __m512i vbias01_16 = _mm512_set1_epi32(PACK_S16_PAIR_512(0, 1)); \
    const __m512i idx_cc     = _mm512_setr_epi64(0, 2, 1, 3, 4, 6, 5, 7); \
    int m = 0; \
    for (; m + 1 < count; m += 2) { \
        const fjpeg_quant_t *qlp = ql; \
        __asm__ volatile("" : "+r"(qlp)); \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *cq = c_quads[m >> 1]; \
        __m512i y0, y1, y2, y3, y4, y5, y6, y7; \
        AVX512_FUSED_422_ROW(0, y0, RGB32_MAC); \
        AVX512_FUSED_422_ROW(1, y1, RGB32_MAC); \
        AVX512_FUSED_422_ROW(2, y2, RGB32_MAC); \
        AVX512_FUSED_422_ROW(3, y3, RGB32_MAC); \
        AVX512_FUSED_422_ROW(4, y4, RGB32_MAC); \
        AVX512_FUSED_422_ROW(5, y5, RGB32_MAC); \
        AVX512_FUSED_422_ROW(6, y6, RGB32_MAC); \
        AVX512_FUSED_422_ROW(7, y7, RGB32_MAC); \
        AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7); \
        AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 11, 1); \
        AVX512_TRANSPOSE_4X_8X8_S16(y0, y1, y2, y3, y4, y5, y6, y7); \
        AVX512_FDCT_1D_4X_BODY(y0, y1, y2, y3, y4, y5, y6, y7, 15, 0); \
        const int base = 2 * m; \
        AVX512_QUANT_ZZ_4BLK_BODY(y0, y1, y2, y3, y4, y5, y6, y7, qlp, vzero, idx_lo, idx_hi, \
                                  zz_y[base + 0], zz_y[base + 1], zz_y[base + 2], zz_y[base + 3], \
                                  nz_y[base + 0], nz_y[base + 1], nz_y[base + 2], nz_y[base + 3]); \
    } \
    if (FJPEG_UNLIKELY(m < count)) { \
        avx512_fused_422_odd_tail(row_ptrs, mx_start, m, (PIXFMT_ENUM), ql, c_quads, zz_y, nz_y); \
    } \
} while (0)

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_422_batch(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_RGB32_TO_YNCC_BW, 48u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_fdct_quant_zz_422_batch_vbmi(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_RGB32_TO_YNCC_VBMI, 48u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_422_batch_bgr24(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_BGR32_TO_YNCC_BW, 48u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_fdct_quant_zz_422_batch_bgr24_vbmi(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_BGR32_TO_YNCC_VBMI, 48u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_422_batch_rgba(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_RGBA32_TO_YNCC, 64u, FJPEG_PIXFMT_RGBA);
}

static FJPEG_NOINLINE void avx512_color_fdct_quant_zz_422_batch_bgra(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT ql,
    int16_t (*FJPEG_RESTRICT c_quads)[256],
    int16_t (*FJPEG_RESTRICT zz_y)[64],
    uint64_t *FJPEG_RESTRICT nz_y)
{
    AVX512_FUSED_422_BODY(AVX512_BGRA32_TO_YNCC, 64u, FJPEG_PIXFMT_BGRA);
}

#define AVX512_COLOR_444_BODY(RGB32_MAC, XSTEP, PIXFMT_ENUM) do { \
    const __m512i vz = _mm512_setzero_si512(); \
    int m = 0; \
    for (; m + 3 < count; m += 4) { \
        const size_t xoff = (size_t)(mx_start + m) * (size_t)(XSTEP); \
        int16_t *yq  = y_quads[m >> 2]; \
        int16_t *cq0 = c_quads[(m >> 1) + 0]; \
        int16_t *cq1 = c_quads[(m >> 1) + 1]; \
        for (int r = 0; r < 8; r++) { \
            __builtin_prefetch(row_ptrs[r] + xoff + 384, 0, 1); \
            __m512i y03, ncb03, ncr03; \
            RGB32_MAC(row_ptrs[r] + xoff, y03, ncb03, ncr03); \
            __m512i cb03 = _mm512_sub_epi16(vz, ncb03); \
            __m512i cr03 = _mm512_sub_epi16(vz, ncr03); \
            _mm512_store_si512(yq + r * 32, y03); \
            __m512i c01 = _mm512_shuffle_i64x2(_mm512_shuffle_i64x2(cb03, cr03, 0x44), \
                                               _mm512_shuffle_i64x2(cb03, cr03, 0x44), 0xD8); \
            __m512i c23 = _mm512_shuffle_i64x2(_mm512_shuffle_i64x2(cb03, cr03, 0xEE), \
                                               _mm512_shuffle_i64x2(cb03, cr03, 0xEE), 0xD8); \
            _mm512_store_si512(cq0 + r * 32, c01); \
            _mm512_store_si512(cq1 + r * 32, c23); \
        } \
    } \
    if (m < count) { \
        int rem = count - m; \
        int16_t *yq  = y_quads[m >> 2]; \
        int16_t *cq0 = c_quads[(m >> 1) + 0]; \
        int16_t *cq1 = (rem > 2) ? c_quads[(m >> 1) + 1] : NULL; \
        memset(yq, 0, 512); \
        memset(cq0, 0, 512); \
        if (cq1) memset(cq1, 0, 512); \
        for (int k = 0; k < rem; k++) { \
            const size_t xoff = (size_t)(mx_start + m + k) * (size_t)(XSTEP); \
            int16_t *cqp = (k < 2) ? cq0 : cq1; \
            int cl = (k & 1) * 16; \
            for (int r = 0; r < 8; r++) { \
                const uint8_t *s = row_ptrs[r] + xoff; \
                for (int c = 0; c < 8; c++) { \
                    uint8_t pr, pg, pb; \
                    fjpeg_load_rgb_px(s, c, (PIXFMT_ENUM), &pr, &pg, &pb); \
                    int32_t R = pr, G = pg, B = pb; \
                    yq[r * 32 + k * 8 + c]   = (int16_t)((( 19595*R + 38470*G +  7471*B + 32768) >> 16) - 128); \
                    cqp[r * 32 + cl + c]     = (int16_t)(((-11059*R - 21709*G + 32768*B + 32767) >> 16)); \
                    cqp[r * 32 + cl + 8 + c] = (int16_t)((( 32768*R - 27439*G -  5329*B + 32767) >> 16)); \
                } \
            } \
        } \
    } \
} while (0)

static FJPEG_NOINLINE void avx512_color_batch_444(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_RGB32_TO_YNCC_BW, 24u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_batch_444_vbmi(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_RGB32_TO_YNCC_VBMI, 24u, FJPEG_PIXFMT_RGB24);
}

static FJPEG_NOINLINE void avx512_color_batch_444_bgr24(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_BGR32_TO_YNCC_BW, 24u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi")))
void avx512_color_batch_444_bgr24_vbmi(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_BGR32_TO_YNCC_VBMI, 24u, FJPEG_PIXFMT_BGR24);
}

static FJPEG_NOINLINE void avx512_color_batch_444_rgba(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_RGBA32_TO_YNCC, 32u, FJPEG_PIXFMT_RGBA);
}

static FJPEG_NOINLINE void avx512_color_batch_444_bgra(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    AVX512_COLOR_444_BODY(AVX512_BGRA32_TO_YNCC, 32u, FJPEG_PIXFMT_BGRA);
}

/* ---------------- Micro-kernel C: Compact Huffman Batch Encoders ---------------- */

static FJPEG_NOINLINE void huff_batch_ycc_avx512(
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

static FJPEG_NOINLINE void huff_batch_gray_avx512(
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

static FJPEG_NOINLINE fjpeg_tok_t *record_batch_ycc_avx512(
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

static void rgb_to_ycc_px_avx512(uint8_t r, uint8_t g, uint8_t b, int16_t *y, int16_t *cb, int16_t *cr) {
    int32_t ri = r, gi = g, bi = b;
    *y  = (int16_t)((( 19595 * ri + 38470 * gi +  7471 * bi + 32768) >> 16) - 128);
    *cb = (int16_t)(((-11059 * ri - 21709 * gi + 32768 * bi + 32767) >> 16));
    *cr = (int16_t)((( 32768 * ri - 27439 * gi -  5329 * bi + 32767) >> 16));
}

static void encode_edge_mcu_avx512(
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

    FJPEG_ALIGN(64) int16_t y_quad[1][256];
    FJPEG_ALIGN(64) int16_t c_quad[1][256];
    FJPEG_ALIGN(64) int16_t zz_y[4][64], zz_c[4][64];
    uint64_t nz_y[4], nz_c[4];
    memset(y_quad, 0, sizeof(y_quad));
    memset(c_quad, 0, sizeof(c_quad));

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
                y_quad[0][r * 32 + c] = (int16_t)((int)row[sx] - 128);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
    } else if (ss == FJPEG_SUBSAMP_444) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                uint8_t pr, pg, pb;
                fjpeg_load_rgb_px(row, sx, pixfmt, &pr, &pg, &pb);
                rgb_to_ycc_px_avx512(pr, pg, pb,
                                     &y_quad[0][r*32+c], &c_quad[0][r*32+c], &c_quad[0][r*32+c+8]);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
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
                rgb_to_ycc_px_avx512(r0, g0, b0, &y0, &cb0, &cr0);
                rgb_to_ycc_px_avx512(r1, g1, b1, &y1, &cb1, &cr1);
                y_quad[0][r * 32 + 2*c]     = y0;
                y_quad[0][r * 32 + 2*c + 1] = y1;
                int bias = c & 1;
                c_quad[0][r * 32 + c]     = (int16_t)((cb0 + cb1 + bias) >> 1);
                c_quad[0][r * 32 + c + 8] = (int16_t)((cr0 + cr1 + bias) >> 1);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
        if (mx * 2 + 1 >= y_wblocks) {
            zz_y[1][0] = (int16_t)*last_dc_y; EMIT_EDGE(zz_y[1], 0ULL, last_dc_y, 0);
        } else {
            EMIT_EDGE(zz_y[1], nz_y[1], last_dc_y, 0);
        }
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    } else {
        /* All 4 Y blocks [Y0, Y1, Y2, Y3] fit into ONE single AVX-512 quad! */
        int valid_y = h - base_y; if (valid_y > 16) valid_y = 16;
        int valid_c = (valid_y + 1) >> 1;
        for (int r = 0; r < 8; r++) {
            int sy0 = base_y + 2*r;     if (sy0 >= h) sy0 = h - 1;
            int sy1 = base_y + 2*r + 1; if (sy1 >= h) sy1 = h - 1;
            const uint8_t *row0 = st->src + (size_t)sy0 * (size_t)stride;
            const uint8_t *row1 = st->src + (size_t)sy1 * (size_t)stride;
            int lane_off = (r < 4) ? 0 : 16;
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
                rgb_to_ycc_px_avx512(r00, g00, b00, &y00, &cb00, &cr00);
                rgb_to_ycc_px_avx512(r01, g01, b01, &y01, &cb01, &cr01);
                rgb_to_ycc_px_avx512(r10, g10, b10, &y10, &cb10, &cr10);
                rgb_to_ycc_px_avx512(r11, g11, b11, &y11, &cb11, &cr11);
                y_quad[0][y_r0 * 32 + lane_off + 2*c]     = y00;
                y_quad[0][y_r0 * 32 + lane_off + 2*c + 1] = y01;
                y_quad[0][y_r1 * 32 + lane_off + 2*c]     = y10;
                y_quad[0][y_r1 * 32 + lane_off + 2*c + 1] = y11;
                if (r < valid_c) {
                    int bias = 1 + (c & 1);
                    c_quad[0][r * 32 + c]     = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                    c_quad[0][r * 32 + c + 8] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                } else {
                    c_quad[0][r * 32 + c]     = c_quad[0][(valid_c - 1) * 32 + c];
                    c_quad[0][r * 32 + c + 8] = c_quad[0][(valid_c - 1) * 32 + c + 8];
                }
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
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

/* ---------------- Main L1-Tiled 3-Stage AVX-512 Scan Encoder ---------------- */

#ifndef AVX512_BATCH_MCUS
#define AVX512_BATCH_MCUS 8
#endif

static FJPEG_NOINLINE void emit_ycc_batch_rst_avx512(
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
            huff_batch_ycc_avx512(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
                                  zz_c + done * 2, nz_c + done * 2, step, y_per_mcu,
                                  st->ctx, st->bw, last_dc_y, last_dc_cb, last_dc_cr);
        } else {
            *tok_ptr = record_batch_ycc_avx512(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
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

static FJPEG_NOINLINE void emit_gray_batch_rst_avx512(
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
            huff_batch_gray_avx512(zz_y + done, nz_y + done, step,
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

void fjpeg_encode_scan_avx512(fjpeg_scan_state_t *st) {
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

    /* Extra padding slots (+4) so odd-tail quad stores never overrun zz_y / zz_c! */
    FJPEG_ALIGN(64) int16_t y_quads[AVX512_BATCH_MCUS + 2][256];
    FJPEG_ALIGN(64) int16_t c_quads[(AVX512_BATCH_MCUS + 1) / 2 + 1][256];
    FJPEG_ALIGN(64) int16_t zz_y[AVX512_BATCH_MCUS * 4 + 8][64];
    FJPEG_ALIGN(64) int16_t zz_c[AVX512_BATCH_MCUS * 2 + 4][64];
    uint64_t nz_y[AVX512_BATCH_MCUS * 4 + 8];
    uint64_t nz_c[AVX512_BATCH_MCUS * 2 + 4];

    const int use_vbmi = avx512_has_vbmi();

    #define STEP_EDGE_RST_AVX512() do { \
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
                encode_edge_mcu_avx512(st, mx, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX512();
            }
        } else if (ss == FJPEG_SUBSAMP_420) {
            const uint8_t *row_ptrs[16];
            for (int i = 0; i < 16; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_cquads = (cnt + 1) >> 1;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    if (use_vbmi) avx512_color_fdct_quant_zz_420_batch_vbmi(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                    else          avx512_color_fdct_quant_zz_420_batch(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    if (use_vbmi) avx512_color_fdct_quant_zz_420_batch_bgr24_vbmi(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                    else          avx512_color_fdct_quant_zz_420_batch_bgr24(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx512_color_fdct_quant_zz_420_batch_rgba(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else {
                    avx512_color_fdct_quant_zz_420_batch_bgra(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                }
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_cquads, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx512(st, (const int16_t (*)[64])zz_y, nz_y,
                                              (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                              &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                              &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 4, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX512();
            }
        } else if (ss == FJPEG_SUBSAMP_422) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_quads = (cnt + 1) >> 1;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    if (use_vbmi) avx512_color_fdct_quant_zz_422_batch_vbmi(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                    else          avx512_color_fdct_quant_zz_422_batch(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    if (use_vbmi) avx512_color_fdct_quant_zz_422_batch_bgr24_vbmi(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                    else          avx512_color_fdct_quant_zz_422_batch_bgr24(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx512_color_fdct_quant_zz_422_batch_rgba(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                } else {
                    avx512_color_fdct_quant_zz_422_batch_bgra(row_ptrs, mx, cnt, ql, c_quads, zz_y, nz_y);
                }
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_quads, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx512(st, (const int16_t (*)[64])zz_y, nz_y,
                                              (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                              &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                              &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 2, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX512();
            }
        } else if (ss == FJPEG_SUBSAMP_444) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_yquads = (cnt + 3) >> 2;
                int n_cquads = (cnt + 1) >> 1;
                if (FJPEG_LIKELY(pixfmt == FJPEG_PIXFMT_RGB24)) {
                    if (use_vbmi) avx512_color_batch_444_vbmi(row_ptrs, mx, cnt, y_quads, c_quads);
                    else          avx512_color_batch_444(row_ptrs, mx, cnt, y_quads, c_quads);
                } else if (pixfmt == FJPEG_PIXFMT_BGR24) {
                    if (use_vbmi) avx512_color_batch_444_bgr24_vbmi(row_ptrs, mx, cnt, y_quads, c_quads);
                    else          avx512_color_batch_444_bgr24(row_ptrs, mx, cnt, y_quads, c_quads);
                } else if (pixfmt == FJPEG_PIXFMT_RGBA) {
                    avx512_color_batch_444_rgba(row_ptrs, mx, cnt, y_quads, c_quads);
                } else {
                    avx512_color_batch_444_bgra(row_ptrs, mx, cnt, y_quads, c_quads);
                }
                avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quads, n_yquads, ql, zz_y, nz_y);
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_cquads, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_avx512(st, (const int16_t (*)[64])zz_y, nz_y,
                                              (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                              &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                              &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 1, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX512();
            }
        } else { /* GRAY */
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS * 4) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS * 4) cnt = AVX512_BATCH_MCUS * 4;
                avx512_gray_fdct_quant_zz_batch(row_ptrs, mx, cnt, ql, zz_y, nz_y);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_gray_batch_rst_avx512(st, (const int16_t (*)[64])zz_y, nz_y, cnt,
                                               &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                               &last_dc_y, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_gray_avx512((const int16_t (*)[64])zz_y, nz_y, cnt,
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
                encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_AVX512();
            }
        }
    #undef STEP_EDGE_RST_AVX512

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
