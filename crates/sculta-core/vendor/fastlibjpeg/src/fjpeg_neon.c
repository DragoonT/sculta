#include "fjpeg_huff_inline.h"

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>
#include <string.h>

/* ---------------- NEON 8x8 Transpose ---------------- */

#define NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    int16x8_t _t0 = vtrn1q_s16(r0, r1); \
    int16x8_t _t1 = vtrn2q_s16(r0, r1); \
    int16x8_t _t2 = vtrn1q_s16(r2, r3); \
    int16x8_t _t3 = vtrn2q_s16(r2, r3); \
    int16x8_t _t4 = vtrn1q_s16(r4, r5); \
    int16x8_t _t5 = vtrn2q_s16(r4, r5); \
    int16x8_t _t6 = vtrn1q_s16(r6, r7); \
    int16x8_t _t7 = vtrn2q_s16(r6, r7); \
    int32x4_t _u0 = vtrn1q_s32(vreinterpretq_s32_s16(_t0), vreinterpretq_s32_s16(_t2)); \
    int32x4_t _u2 = vtrn2q_s32(vreinterpretq_s32_s16(_t0), vreinterpretq_s32_s16(_t2)); \
    int32x4_t _u1 = vtrn1q_s32(vreinterpretq_s32_s16(_t1), vreinterpretq_s32_s16(_t3)); \
    int32x4_t _u3 = vtrn2q_s32(vreinterpretq_s32_s16(_t1), vreinterpretq_s32_s16(_t3)); \
    int32x4_t _u4 = vtrn1q_s32(vreinterpretq_s32_s16(_t4), vreinterpretq_s32_s16(_t6)); \
    int32x4_t _u6 = vtrn2q_s32(vreinterpretq_s32_s16(_t4), vreinterpretq_s32_s16(_t6)); \
    int32x4_t _u5 = vtrn1q_s32(vreinterpretq_s32_s16(_t5), vreinterpretq_s32_s16(_t7)); \
    int32x4_t _u7 = vtrn2q_s32(vreinterpretq_s32_s16(_t5), vreinterpretq_s32_s16(_t7)); \
    r0 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(_u0), vreinterpretq_s64_s32(_u4))); \
    r4 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(_u0), vreinterpretq_s64_s32(_u4))); \
    r1 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(_u1), vreinterpretq_s64_s32(_u5))); \
    r5 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(_u1), vreinterpretq_s64_s32(_u5))); \
    r2 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(_u2), vreinterpretq_s64_s32(_u6))); \
    r6 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(_u2), vreinterpretq_s64_s32(_u6))); \
    r3 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(_u3), vreinterpretq_s64_s32(_u7))); \
    r7 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(_u3), vreinterpretq_s64_s32(_u7))); \
} while (0)

/* 4x4 Direct FMA ISLOW FDCT constants (zero z1..z5 intermediates, full 4-pipe ILP on M1!) */
static const int16_t dct_c0_arr[8] = {  4433,  10703, -10704,  9633, -11363,  -6436,   2260,   2261 };
static const int16_t dct_c1_arr[8] = { -11362,  6437,  -2259, 11363,      0,      0,      0,      0 };

#define NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, SHIFT, IS_PASS1, c0, c1) do { \
    int16x8_t _t0 = vaddq_s16(r0, r7); \
    int16x8_t _t7 = vsubq_s16(r0, r7); \
    int16x8_t _t1 = vaddq_s16(r1, r6); \
    int16x8_t _t6 = vsubq_s16(r1, r6); \
    int16x8_t _t2 = vaddq_s16(r2, r5); \
    int16x8_t _t5 = vsubq_s16(r2, r5); \
    int16x8_t _t3 = vaddq_s16(r3, r4); \
    int16x8_t _t4 = vsubq_s16(r3, r4); \
    \
    int16x8_t _t10 = vaddq_s16(_t0, _t3); \
    int16x8_t _t13 = vsubq_s16(_t0, _t3); \
    int16x8_t _t11 = vaddq_s16(_t1, _t2); \
    int16x8_t _t12 = vsubq_s16(_t1, _t2); \
    \
    if (IS_PASS1) { \
        r0 = vshlq_n_s16(vaddq_s16(_t10, _t11), 2); \
        r4 = vshlq_n_s16(vsubq_s16(_t10, _t11), 2); \
    } else { \
        r0 = vrshrq_n_s16(vaddq_s16(_t10, _t11), 2); \
        r4 = vrshrq_n_s16(vsubq_s16(_t10, _t11), 2); \
    } \
    \
    int32x4_t _e2_lo = vmlal_laneq_s16(vmull_laneq_s16(vget_low_s16(_t12), c0, 0), vget_low_s16(_t13), c0, 1); \
    int32x4_t _e2_hi = vmlal_high_laneq_s16(vmull_high_laneq_s16(_t12, c0, 0), _t13, c0, 1); \
    int32x4_t _e6_lo = vmlal_laneq_s16(vmull_laneq_s16(vget_low_s16(_t13), c0, 0), vget_low_s16(_t12), c0, 2); \
    int32x4_t _e6_hi = vmlal_high_laneq_s16(vmull_high_laneq_s16(_t13, c0, 0), _t12, c0, 2); \
    r2 = vrshrn_high_n_s32(vrshrn_n_s32(_e2_lo, SHIFT), _e2_hi, SHIFT); \
    r6 = vrshrn_high_n_s32(vrshrn_n_s32(_e6_lo, SHIFT), _e6_hi, SHIFT); \
    \
    int16x4_t _t4l = vget_low_s16(_t4), _t5l = vget_low_s16(_t5); \
    int16x4_t _t6l = vget_low_s16(_t6), _t7l = vget_low_s16(_t7); \
    \
    int32x4_t _o7_lo = vmull_laneq_s16(_t4l, c0, 4); \
    int32x4_t _o5_lo = vmull_laneq_s16(_t4l, c0, 3); \
    int32x4_t _o3_lo = vmull_laneq_s16(_t4l, c0, 5); \
    int32x4_t _o1_lo = vmull_laneq_s16(_t4l, c0, 6); \
    \
    int32x4_t _o7_hi = vmull_high_laneq_s16(_t4, c0, 4); \
    int32x4_t _o5_hi = vmull_high_laneq_s16(_t4, c0, 3); \
    int32x4_t _o3_hi = vmull_high_laneq_s16(_t4, c0, 5); \
    int32x4_t _o1_hi = vmull_high_laneq_s16(_t4, c0, 6); \
    \
    _o7_lo = vmlal_laneq_s16(_o7_lo, _t5l, c0, 3); \
    _o5_lo = vmlal_laneq_s16(_o5_lo, _t5l, c0, 7); \
    _o3_lo = vmlal_laneq_s16(_o3_lo, _t5l, c1, 0); \
    _o1_lo = vmlal_laneq_s16(_o1_lo, _t5l, c1, 1); \
    \
    _o7_hi = vmlal_high_laneq_s16(_o7_hi, _t5, c0, 3); \
    _o5_hi = vmlal_high_laneq_s16(_o5_hi, _t5, c0, 7); \
    _o3_hi = vmlal_high_laneq_s16(_o3_hi, _t5, c1, 0); \
    _o1_hi = vmlal_high_laneq_s16(_o1_hi, _t5, c1, 1); \
    \
    _o7_lo = vmlal_laneq_s16(_o7_lo, _t6l, c0, 5); \
    _o5_lo = vmlal_laneq_s16(_o5_lo, _t6l, c1, 0); \
    _o3_lo = vmlal_laneq_s16(_o3_lo, _t6l, c1, 2); \
    _o1_lo = vmlal_laneq_s16(_o1_lo, _t6l, c0, 3); \
    \
    _o7_hi = vmlal_high_laneq_s16(_o7_hi, _t6, c0, 5); \
    _o5_hi = vmlal_high_laneq_s16(_o5_hi, _t6, c1, 0); \
    _o3_hi = vmlal_high_laneq_s16(_o3_hi, _t6, c1, 2); \
    _o1_hi = vmlal_high_laneq_s16(_o1_hi, _t6, c0, 3); \
    \
    _o7_lo = vmlal_laneq_s16(_o7_lo, _t7l, c0, 6); \
    _o5_lo = vmlal_laneq_s16(_o5_lo, _t7l, c1, 1); \
    _o3_lo = vmlal_laneq_s16(_o3_lo, _t7l, c0, 3); \
    _o1_lo = vmlal_laneq_s16(_o1_lo, _t7l, c1, 3); \
    \
    _o7_hi = vmlal_high_laneq_s16(_o7_hi, _t7, c0, 6); \
    _o5_hi = vmlal_high_laneq_s16(_o5_hi, _t7, c1, 1); \
    _o3_hi = vmlal_high_laneq_s16(_o3_hi, _t7, c0, 3); \
    _o1_hi = vmlal_high_laneq_s16(_o1_hi, _t7, c1, 3); \
    \
    r7 = vrshrn_high_n_s32(vrshrn_n_s32(_o7_lo, SHIFT), _o7_hi, SHIFT); \
    r5 = vrshrn_high_n_s32(vrshrn_n_s32(_o5_lo, SHIFT), _o5_hi, SHIFT); \
    r3 = vrshrn_high_n_s32(vrshrn_n_s32(_o3_lo, SHIFT), _o3_hi, SHIFT); \
    r1 = vrshrn_high_n_s32(vrshrn_n_s32(_o1_lo, SHIFT), _o1_hi, SHIFT); \
} while (0)

/* 2-register TBL2 zigzag index table (2x higher throughput than 4-reg TBL4 on Apple Silicon!) */
static const uint8_t zz2_idx[14][16] = {
    {  0,  1,  2,  3, 16, 17,255,255, 18, 19,  4,  5,  6,  7, 20, 21 }, /*  0: z0 from (r0,r1) */
    {255,255,255,255,255,255,255,255,255,255, 22, 23,  8,  9, 10, 11 }, /*  1: z1 from (r0,r1) */
    {  2,  3, 16, 17,255,255, 18, 19,  4,  5,255,255,255,255,255,255 }, /*  2: z1 from (r2,r3) */
    {255,255,255,255,255,255,  2,  3, 16, 17,255,255, 18, 19,  4,  5 }, /*  3: z2 from (r4,r5) */
    {255,255,  6,  7, 20, 21,255,255,255,255,255,255,255,255,255,255 }, /*  4: z2 from (r2,r3) */
    {255,255,255,255, 26, 27, 12, 13, 14, 15, 28, 29,255,255,255,255 }, /*  5: z3 from (r0,r1) */
    { 22, 23,  8,  9,255,255,255,255,255,255,255,255, 10, 11, 24, 25 }, /*  6: z3 from (r2,r3) */
    {  6,  7, 20, 21,255,255,255,255,255,255,255,255, 22, 23,  8,  9 }, /*  7: z4 from (r4,r5) */
    {255,255,255,255,  2,  3, 16, 17, 18, 19,  4,  5,255,255,255,255 }, /*  8: z4 from (r6,r7) */
    { 26, 27, 12, 13,255,255, 14, 15, 28, 29,255,255,255,255,255,255 }, /*  9: z5 from (r2,r3) */
    {255,255,255,255,255,255,255,255,255,255, 10, 11, 24, 25,255,255 }, /* 10: z5 from (r4,r5) */
    { 20, 21, 22, 23,  8,  9,255,255,255,255,255,255,255,255,255,255 }, /* 11: z6 from (r6,r7) */
    {255,255,255,255,255,255, 26, 27, 12, 13,255,255, 14, 15, 28, 29 }, /* 12: z6 from (r4,r5) */
    { 10, 11, 24, 25, 26, 27, 12, 13,255,255, 14, 15, 28, 29, 30, 31 }, /* 13: z7 from (r6,r7) */
};

static const uint8_t nz_bit_weights_lsb[16] = {
    1, 2, 4, 8, 16, 32, 64, 128,
    1, 2, 4, 8, 16, 32, 64, 128
};

FJPEG_INLINE int16x8_t quant_row_neon_m(int16x8_t c, const fjpeg_quant_t *qt, int row_off, int16x8_t *out_mag) {
    int16x8_t sign = vshrq_n_s16(c, 15);
    int16x8_t av   = vabsq_s16(c);
    int16x8_t sum  = vaddq_s16(av, vreinterpretq_s16_u16(vld1q_u16(qt->corr + row_off)));
    int16x8_t prod = vqdmulhq_s16(sum, vld1q_s16(qt->s15_recip + row_off));
    int16x8_t mag  = vshlq_s16(prod, vld1q_s16(qt->s15_nshift + row_off));
    *out_mag = mag;
    return vsubq_s16(veorq_s16(mag, sign), sign);
}

/* 100% Branchless Quantize + 2-reg TBL2 Zigzag + LSB 64-bit nzmask with bit 0 = val_ok (|AC| <= 63)! */
#define NEON_QUANT_ZZ_NZMASK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, z2, vm, dst, nz_dst) do { \
    int16x8_t _m0, _m1, _m2, _m3, _m4, _m5, _m6, _m7; \
    r0 = quant_row_neon_m(r0, qtp,  0, &_m0); _m0 = vsetq_lane_s16(0, _m0, 0); \
    r1 = quant_row_neon_m(r1, qtp,  8, &_m1); \
    r2 = quant_row_neon_m(r2, qtp, 16, &_m2); \
    r3 = quant_row_neon_m(r3, qtp, 24, &_m3); \
    r4 = quant_row_neon_m(r4, qtp, 32, &_m4); \
    r5 = quant_row_neon_m(r5, qtp, 40, &_m5); \
    r6 = quant_row_neon_m(r6, qtp, 48, &_m6); \
    r7 = quant_row_neon_m(r7, qtp, 56, &_m7); \
    int16x8_t _mg_or = vorrq_s16(vorrq_s16(vorrq_s16(_m0, _m1), vorrq_s16(_m2, _m3)), \
                                 vorrq_s16(vorrq_s16(_m4, _m5), vorrq_s16(_m6, _m7))); \
    uint64_t _val_ok = (uint64_t)(vmaxvq_u16(vreinterpretq_u16_s16(_mg_or)) < 64u); \
    \
    uint8x16x2_t _p01 = {{ vreinterpretq_u8_s16(r0), vreinterpretq_u8_s16(r1) }}; \
    uint8x16x2_t _p23 = {{ vreinterpretq_u8_s16(r2), vreinterpretq_u8_s16(r3) }}; \
    uint8x16x2_t _p45 = {{ vreinterpretq_u8_s16(r4), vreinterpretq_u8_s16(r5) }}; \
    uint8x16x2_t _p67 = {{ vreinterpretq_u8_s16(r6), vreinterpretq_u8_s16(r7) }}; \
    int16x8_t _z0 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_p01, vld1q_u8(z2[0]))), 3, r2, 0); \
    int16x8_t _z1 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p01, vld1q_u8(z2[1])), \
                                                                     _p23, vld1q_u8(z2[2]))), 2, r4, 0); \
    int16x8_t _z2 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p45, vld1q_u8(z2[3])), \
                                                    _p23, vld1q_u8(z2[4]))); \
    _z2 = vcopyq_laneq_s16(vcopyq_laneq_s16(_z2, 0, r1, 4), 5, r6, 0); \
    int16x8_t _z3 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p01, vld1q_u8(z2[5])), \
                                                    _p23, vld1q_u8(z2[6]))); \
    int16x8_t _z4 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p45, vld1q_u8(z2[7])), \
                                                    _p67, vld1q_u8(z2[8]))); \
    int16x8_t _z5 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p23, vld1q_u8(z2[9])), \
                                                    _p45, vld1q_u8(z2[10]))); \
    _z5 = vcopyq_laneq_s16(vcopyq_laneq_s16(_z5, 2, r1, 7), 7, r6, 3); \
    int16x8_t _z6 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_p67, vld1q_u8(z2[11])), \
                                                                     _p45, vld1q_u8(z2[12]))), 5, r3, 7); \
    int16x8_t _z7 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_p67, vld1q_u8(z2[13]))), 4, r5, 7); \
    \
    vst1q_s16((dst) +  0, _z0); \
    vst1q_s16((dst) +  8, _z1); \
    vst1q_s16((dst) + 16, _z2); \
    vst1q_s16((dst) + 24, _z3); \
    vst1q_s16((dst) + 32, _z4); \
    vst1q_s16((dst) + 40, _z5); \
    vst1q_s16((dst) + 48, _z6); \
    vst1q_s16((dst) + 56, _z7); \
    \
    uint8x16_t _m01 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_z0, _z0)), \
                                         vreinterpretq_u8_u16(vtstq_s16(_z1, _z1))), vm); \
    uint8x16_t _m23 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_z2, _z2)), \
                                         vreinterpretq_u8_u16(vtstq_s16(_z3, _z3))), vm); \
    uint8x16_t _m45 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_z4, _z4)), \
                                         vreinterpretq_u8_u16(vtstq_s16(_z5, _z5))), vm); \
    uint8x16_t _m67 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_z6, _z6)), \
                                         vreinterpretq_u8_u16(vtstq_s16(_z7, _z7))), vm); \
    uint8x16_t _p0 = vpaddq_u8(_m01, _m23); \
    uint8x16_t _p1 = vpaddq_u8(_m45, _m67); \
    uint8x16_t _p2 = vpaddq_u8(_p0, _p1); \
    uint8x16_t _p3 = vpaddq_u8(_p2, _p2); \
    uint64_t _nz_raw = vgetq_lane_u64(vreinterpretq_u64_u8(_p3), 0); \
    (nz_dst) = (_nz_raw & ~1ULL) | _val_ok; \
} while (0)

/* 2-block interleaved Quant + 2-reg TBL2 Zigzag + paired nzmask (shares quant & zz2_idx loads -> 2x fewer loads!) */
#define NEON_Q2ROW(ra, rb, qtp, off, ma, mb) do { \
    int16x8_t _co = vreinterpretq_s16_u16(vld1q_u16((qtp)->corr + (off))); \
    int16x8_t _re = vld1q_s16((qtp)->s15_recip + (off)); \
    int16x8_t _ns = vld1q_s16((qtp)->s15_nshift + (off)); \
    int16x8_t _sa = vshrq_n_s16((ra), 15), _sb = vshrq_n_s16((rb), 15); \
    int16x8_t _aa = vaddq_s16(vabsq_s16(ra), _co), _ab = vaddq_s16(vabsq_s16(rb), _co); \
    int16x8_t _pa = vqdmulhq_s16(_aa, _re), _pb = vqdmulhq_s16(_ab, _re); \
    (ma) = vshlq_s16(_pa, _ns); (mb) = vshlq_s16(_pb, _ns); \
    (ra) = vsubq_s16(veorq_s16((ma), _sa), _sa); \
    (rb) = vsubq_s16(veorq_s16((mb), _sb), _sb); \
} while (0)

#define NEON_QUANT_ZZ_NZMASK_2BLK_BODY(a0,a1,a2,a3,a4,a5,a6,a7, b0,b1,b2,b3,b4,b5,b6,b7, qtp, z2, vm, dA, dB, nzA, nzB) do { \
    int16x8_t _ma, _mb, _moa, _mob; \
    NEON_Q2ROW(a0, b0, qtp,  0, _moa, _mob); \
    _moa = vsetq_lane_s16(0, _moa, 0); _mob = vsetq_lane_s16(0, _mob, 0); \
    NEON_Q2ROW(a1, b1, qtp,  8, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a2, b2, qtp, 16, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a3, b3, qtp, 24, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a4, b4, qtp, 32, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a5, b5, qtp, 40, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a6, b6, qtp, 48, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    NEON_Q2ROW(a7, b7, qtp, 56, _ma, _mb); _moa = vorrq_s16(_moa, _ma); _mob = vorrq_s16(_mob, _mb); \
    uint64_t _voka = (uint64_t)(vmaxvq_u16(vreinterpretq_u16_s16(_moa)) < 64u); \
    uint64_t _vokb = (uint64_t)(vmaxvq_u16(vreinterpretq_u16_s16(_mob)) < 64u); \
    \
    uint8x16x2_t _a01 = {{ vreinterpretq_u8_s16(a0), vreinterpretq_u8_s16(a1) }}; \
    uint8x16x2_t _a23 = {{ vreinterpretq_u8_s16(a2), vreinterpretq_u8_s16(a3) }}; \
    uint8x16x2_t _a45 = {{ vreinterpretq_u8_s16(a4), vreinterpretq_u8_s16(a5) }}; \
    uint8x16x2_t _a67 = {{ vreinterpretq_u8_s16(a6), vreinterpretq_u8_s16(a7) }}; \
    uint8x16x2_t _b01 = {{ vreinterpretq_u8_s16(b0), vreinterpretq_u8_s16(b1) }}; \
    uint8x16x2_t _b23 = {{ vreinterpretq_u8_s16(b2), vreinterpretq_u8_s16(b3) }}; \
    uint8x16x2_t _b45 = {{ vreinterpretq_u8_s16(b4), vreinterpretq_u8_s16(b5) }}; \
    uint8x16x2_t _b67 = {{ vreinterpretq_u8_s16(b6), vreinterpretq_u8_s16(b7) }}; \
    \
    uint8x16_t _k0 = vld1q_u8((z2)[0]); \
    int16x8_t _za0 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_a01, _k0)), 3, a2, 0); \
    int16x8_t _zb0 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_b01, _k0)), 3, b2, 0); \
    _k0 = vld1q_u8((z2)[1]); uint8x16_t _k1 = vld1q_u8((z2)[2]); \
    int16x8_t _za1 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a01, _k0), _a23, _k1)), 2, a4, 0); \
    int16x8_t _zb1 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b01, _k0), _b23, _k1)), 2, b4, 0); \
    vst1q_s16((dA) +  0, _za0); vst1q_s16((dA) +  8, _za1); \
    vst1q_s16((dB) +  0, _zb0); vst1q_s16((dB) +  8, _zb1); \
    uint8x16_t _am01 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_za0, _za0)), vreinterpretq_u8_u16(vtstq_s16(_za1, _za1))), vm); \
    uint8x16_t _bm01 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_zb0, _zb0)), vreinterpretq_u8_u16(vtstq_s16(_zb1, _zb1))), vm); \
    \
    _k0 = vld1q_u8((z2)[3]); _k1 = vld1q_u8((z2)[4]); \
    int16x8_t _za2 = vcopyq_laneq_s16(vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a45, _k0), _a23, _k1)), 0, a1, 4), 5, a6, 0); \
    int16x8_t _zb2 = vcopyq_laneq_s16(vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b45, _k0), _b23, _k1)), 0, b1, 4), 5, b6, 0); \
    _k0 = vld1q_u8((z2)[5]); _k1 = vld1q_u8((z2)[6]); \
    int16x8_t _za3 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a01, _k0), _a23, _k1)); \
    int16x8_t _zb3 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b01, _k0), _b23, _k1)); \
    vst1q_s16((dA) + 16, _za2); vst1q_s16((dA) + 24, _za3); \
    vst1q_s16((dB) + 16, _zb2); vst1q_s16((dB) + 24, _zb3); \
    uint8x16_t _am23 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_za2, _za2)), vreinterpretq_u8_u16(vtstq_s16(_za3, _za3))), vm); \
    uint8x16_t _bm23 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_zb2, _zb2)), vreinterpretq_u8_u16(vtstq_s16(_zb3, _zb3))), vm); \
    \
    _k0 = vld1q_u8((z2)[7]); _k1 = vld1q_u8((z2)[8]); \
    int16x8_t _za4 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a45, _k0), _a67, _k1)); \
    int16x8_t _zb4 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b45, _k0), _b67, _k1)); \
    _k0 = vld1q_u8((z2)[9]); _k1 = vld1q_u8((z2)[10]); \
    int16x8_t _za5 = vcopyq_laneq_s16(vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a23, _k0), _a45, _k1)), 2, a1, 7), 7, a6, 3); \
    int16x8_t _zb5 = vcopyq_laneq_s16(vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b23, _k0), _b45, _k1)), 2, b1, 7), 7, b6, 3); \
    vst1q_s16((dA) + 32, _za4); vst1q_s16((dA) + 40, _za5); \
    vst1q_s16((dB) + 32, _zb4); vst1q_s16((dB) + 40, _zb5); \
    uint8x16_t _am45 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_za4, _za4)), vreinterpretq_u8_u16(vtstq_s16(_za5, _za5))), vm); \
    uint8x16_t _bm45 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_zb4, _zb4)), vreinterpretq_u8_u16(vtstq_s16(_zb5, _zb5))), vm); \
    \
    _k0 = vld1q_u8((z2)[11]); _k1 = vld1q_u8((z2)[12]); \
    int16x8_t _za6 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_a67, _k0), _a45, _k1)), 5, a3, 7); \
    int16x8_t _zb6 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(_b67, _k0), _b45, _k1)), 5, b3, 7); \
    _k0 = vld1q_u8((z2)[13]); \
    int16x8_t _za7 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_a67, _k0)), 4, a5, 7); \
    int16x8_t _zb7 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(_b67, _k0)), 4, b5, 7); \
    vst1q_s16((dA) + 48, _za6); vst1q_s16((dA) + 56, _za7); \
    vst1q_s16((dB) + 48, _zb6); vst1q_s16((dB) + 56, _zb7); \
    uint8x16_t _am67 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_za6, _za6)), vreinterpretq_u8_u16(vtstq_s16(_za7, _za7))), vm); \
    uint8x16_t _bm67 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(_zb6, _zb6)), vreinterpretq_u8_u16(vtstq_s16(_zb7, _zb7))), vm); \
    \
    uint8x16_t _ap = vpaddq_u8(vpaddq_u8(_am01, _am23), vpaddq_u8(_am45, _am67)); \
    uint8x16_t _bp = vpaddq_u8(vpaddq_u8(_bm01, _bm23), vpaddq_u8(_bm45, _bm67)); \
    uint8x16_t _abp = vpaddq_u8(_ap, _bp); \
    (nzA) = (vgetq_lane_u64(vreinterpretq_u64_u8(_abp), 0) & ~1ULL) | _voka; \
    (nzB) = (vgetq_lane_u64(vreinterpretq_u64_u8(_abp), 1) & ~1ULL) | _vokb; \
} while (0)

/* ---------------- Micro-kernel B: 2-Block Interleaved 4x4-FMA FDCT + Shared Quant + ZZ + nzmask ---------------- */

static FJPEG_NOINLINE void neon_fdct_quant_zz_batch(
    const int16_t (*FJPEG_RESTRICT in_blks)[64],
    int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    int16x8_t c0 = vld1q_s16(dct_c0_arr);
    int16x8_t c1 = vld1q_s16(dct_c1_arr);
    uint8x16_t vm = vld1q_u8(nz_bit_weights_lsb);
    __asm__ volatile("" : "+w"(c0), "+w"(c1), "+w"(vm));

    int i = 0;
    for (; i + 1 < count; i += 2) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));

        const int16_t *sA = in_blks[i + 0];
        int16x8_t a0 = vld1q_s16(sA +  0), a1 = vld1q_s16(sA +  8);
        int16x8_t a2 = vld1q_s16(sA + 16), a3 = vld1q_s16(sA + 24);
        int16x8_t a4 = vld1q_s16(sA + 32), a5 = vld1q_s16(sA + 40);
        int16x8_t a6 = vld1q_s16(sA + 48), a7 = vld1q_s16(sA + 56);
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 15, 0, c0, c1);

        const int16_t *sB = in_blks[i + 1];
        int16x8_t b0 = vld1q_s16(sB +  0), b1 = vld1q_s16(sB +  8);
        int16x8_t b2 = vld1q_s16(sB + 16), b3 = vld1q_s16(sB + 24);
        int16x8_t b4 = vld1q_s16(sB + 32), b5 = vld1q_s16(sB + 40);
        int16x8_t b6 = vld1q_s16(sB + 48), b7 = vld1q_s16(sB + 56);
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 15, 0, c0, c1);

        NEON_QUANT_ZZ_NZMASK_2BLK_BODY(a0, a1, a2, a3, a4, a5, a6, a7,
                                       b0, b1, b2, b3, b4, b5, b6, b7,
                                       qtp, z2, vm,
                                       zz_out[i + 0], zz_out[i + 1],
                                       nz_out[i + 0], nz_out[i + 1]);
    }
    if (i < count) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));

        const int16_t *src = in_blks[i];
        int16x8_t r0 = vld1q_s16(src +  0), r1 = vld1q_s16(src +  8);
        int16x8_t r2 = vld1q_s16(src + 16), r3 = vld1q_s16(src + 24);
        int16x8_t r4 = vld1q_s16(src + 32), r5 = vld1q_s16(src + 40);
        int16x8_t r6 = vld1q_s16(src + 48), r7 = vld1q_s16(src + 56);

        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0, c0, c1);
        NEON_QUANT_ZZ_NZMASK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, z2, vm, zz_out[i], nz_out[i]);
    }
}

/* Chroma-specialized 2-block interleaved FDCT+Quant+ZZ+nzmask: exploits 84%..100% zero-bottom-half rate in Cb/Cr! */
static FJPEG_NOINLINE void neon_fdct_quant_zz_chroma_batch(
    const int16_t (*FJPEG_RESTRICT in_blks)[64],
    int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    int16x8_t c0 = vld1q_s16(dct_c0_arr);
    int16x8_t c1 = vld1q_s16(dct_c1_arr);
    uint8x16_t vm = vld1q_u8(nz_bit_weights_lsb);
    const uint16_t min_bot = qt->min_bot_corr;
    __asm__ volatile("" : "+w"(c0), "+w"(c1), "+w"(vm));

    int i = 0;
    for (; i + 1 < count; i += 2) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));

        const int16_t *sA = in_blks[i + 0];
        int16x8_t a0 = vld1q_s16(sA +  0), a1 = vld1q_s16(sA +  8);
        int16x8_t a2 = vld1q_s16(sA + 16), a3 = vld1q_s16(sA + 24);
        int16x8_t a4 = vld1q_s16(sA + 32), a5 = vld1q_s16(sA + 40);
        int16x8_t a6 = vld1q_s16(sA + 48), a7 = vld1q_s16(sA + 56);
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 15, 0, c0, c1);

        const int16_t *sB = in_blks[i + 1];
        int16x8_t b0 = vld1q_s16(sB +  0), b1 = vld1q_s16(sB +  8);
        int16x8_t b2 = vld1q_s16(sB + 16), b3 = vld1q_s16(sB + 24);
        int16x8_t b4 = vld1q_s16(sB + 32), b5 = vld1q_s16(sB + 40);
        int16x8_t b6 = vld1q_s16(sB + 48), b7 = vld1q_s16(sB + 56);
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 15, 0, c0, c1);

        /* Joint fast exact check across Cb & Cr: if max(|rows 4..7|) < min_bot_corr, all 64 bottom coeffs == 0! */
        int16x8_t bot_a = vmaxq_s16(vmaxq_s16(vabsq_s16(a4), vabsq_s16(a5)), vmaxq_s16(vabsq_s16(a6), vabsq_s16(a7)));
        int16x8_t bot_b = vmaxq_s16(vmaxq_s16(vabsq_s16(b4), vabsq_s16(b5)), vmaxq_s16(vabsq_s16(b6), vabsq_s16(b7)));
        if (FJPEG_LIKELY((uint16_t)vmaxvq_s16(vmaxq_s16(bot_a, bot_b)) < min_bot)) {
            int16x8_t ma0, ma1, ma2, ma3, mb0, mb1, mb2, mb3;
            NEON_Q2ROW(a0, b0, qtp,  0, ma0, mb0); ma0 = vsetq_lane_s16(0, ma0, 0); mb0 = vsetq_lane_s16(0, mb0, 0);
            NEON_Q2ROW(a1, b1, qtp,  8, ma1, mb1);
            NEON_Q2ROW(a2, b2, qtp, 16, ma2, mb2);
            NEON_Q2ROW(a3, b3, qtp, 24, ma3, mb3);
            uint64_t voka = (uint64_t)(vmaxvq_u16(vreinterpretq_u16_s16(vorrq_s16(vorrq_s16(ma0, ma1), vorrq_s16(ma2, ma3)))) < 64u);
            uint64_t vokb = (uint64_t)(vmaxvq_u16(vreinterpretq_u16_s16(vorrq_s16(vorrq_s16(mb0, mb1), vorrq_s16(mb2, mb3)))) < 64u);

            uint8x16x2_t a01 = {{ vreinterpretq_u8_s16(a0), vreinterpretq_u8_s16(a1) }};
            uint8x16x2_t a23 = {{ vreinterpretq_u8_s16(a2), vreinterpretq_u8_s16(a3) }};
            uint8x16x2_t b01 = {{ vreinterpretq_u8_s16(b0), vreinterpretq_u8_s16(b1) }};
            uint8x16x2_t b23 = {{ vreinterpretq_u8_s16(b2), vreinterpretq_u8_s16(b3) }};

            uint8x16_t k0 = vld1q_u8(z2[0]);
            int16x8_t za0 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(a01, k0)), 3, a2, 0);
            int16x8_t zb0 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(b01, k0)), 3, b2, 0);
            k0 = vld1q_u8(z2[1]); uint8x16_t k1 = vld1q_u8(z2[2]);
            int16x8_t za1 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(a01, k0), a23, k1));
            int16x8_t zb1 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(b01, k0), b23, k1));
            k0 = vld1q_u8(z2[4]);
            int16x8_t za2 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(a23, k0)), 0, a1, 4);
            int16x8_t zb2 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(b23, k0)), 0, b1, 4);
            k0 = vld1q_u8(z2[5]); k1 = vld1q_u8(z2[6]);
            int16x8_t za3 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(a01, k0), a23, k1));
            int16x8_t zb3 = vreinterpretq_s16_u8(vqtbx2q_u8(vqtbl2q_u8(b01, k0), b23, k1));
            k0 = vld1q_u8(z2[9]);
            int16x8_t za5 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(a23, k0)), 2, a1, 7);
            int16x8_t zb5 = vcopyq_laneq_s16(vreinterpretq_s16_u8(vqtbl2q_u8(b23, k0)), 2, b1, 7);
            int16_t a3_7 = vgetq_lane_s16(a3, 7), b3_7 = vgetq_lane_s16(b3, 7);

            int16_t *dA = zz_out[i + 0], *dB = zz_out[i + 1];
            vst1q_s16(dA +  0, za0); vst1q_s16(dA +  8, za1);
            vst1q_s16(dA + 16, za2); vst1q_s16(dA + 24, za3); vst1q_s16(dA + 40, za5); dA[53] = a3_7;
            vst1q_s16(dB +  0, zb0); vst1q_s16(dB +  8, zb1);
            vst1q_s16(dB + 16, zb2); vst1q_s16(dB + 24, zb3); vst1q_s16(dB + 40, zb5); dB[53] = b3_7;

            uint8x16_t am01 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(za0, za0)), vreinterpretq_u8_u16(vtstq_s16(za1, za1))), vm);
            uint8x16_t am23 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(za2, za2)), vreinterpretq_u8_u16(vtstq_s16(za3, za3))), vm);
            uint8x16_t bm01 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(zb0, zb0)), vreinterpretq_u8_u16(vtstq_s16(zb1, zb1))), vm);
            uint8x16_t bm23 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(zb2, zb2)), vreinterpretq_u8_u16(vtstq_s16(zb3, zb3))), vm);
            uint8x16_t m5ab = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(za5, za5)), vreinterpretq_u8_u16(vtstq_s16(zb5, zb5))), vm);
            uint8x16_t p0   = vpaddq_u8(vpaddq_u8(am01, am23), vpaddq_u8(bm01, bm23));
            uint8x16_t p1   = vpaddq_u8(p0, m5ab);
            uint64_t nz_loA = (uint64_t)vgetq_lane_u32(vreinterpretq_u32_u8(p1), 0);
            uint64_t nz_loB = (uint64_t)vgetq_lane_u32(vreinterpretq_u32_u8(p1), 1);
            uint8x8_t m5p   = vpadd_u8(vget_high_u8(p1), vget_high_u8(p1));
            uint8x8_t m5b   = vpadd_u8(m5p, m5p);
            uint64_t nzA = nz_loA | ((uint64_t)vget_lane_u8(m5b, 0) << 40) | ((uint64_t)(a3_7 != 0) << 53);
            uint64_t nzB = nz_loB | ((uint64_t)vget_lane_u8(m5b, 1) << 40) | ((uint64_t)(b3_7 != 0) << 53);
            nz_out[i + 0] = (nzA & ~1ULL) | voka;
            nz_out[i + 1] = (nzB & ~1ULL) | vokb;
        } else {
            NEON_QUANT_ZZ_NZMASK_2BLK_BODY(a0, a1, a2, a3, a4, a5, a6, a7,
                                           b0, b1, b2, b3, b4, b5, b6, b7,
                                           qtp, z2, vm,
                                           zz_out[i + 0], zz_out[i + 1],
                                           nz_out[i + 0], nz_out[i + 1]);
        }
    }
    if (i < count) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));
        const int16_t *src = in_blks[i];
        int16x8_t r0 = vld1q_s16(src +  0), r1 = vld1q_s16(src +  8);
        int16x8_t r2 = vld1q_s16(src + 16), r3 = vld1q_s16(src + 24);
        int16x8_t r4 = vld1q_s16(src + 32), r5 = vld1q_s16(src + 40);
        int16x8_t r6 = vld1q_s16(src + 48), r7 = vld1q_s16(src + 56);
        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0, c0, c1);
        NEON_QUANT_ZZ_NZMASK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, z2, vm, zz_out[i], nz_out[i]);
    }
}

/* Grayscale 2-block interleaved: 16B vld1q_u8 per row -> vsubl + vsubl_high + 2-blk FDCT + shared quant/ZZ! */
static FJPEG_NOINLINE void neon_gray_fdct_quant_zz_batch(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    int16x8_t c0 = vld1q_s16(dct_c0_arr);
    int16x8_t c1 = vld1q_s16(dct_c1_arr);
    uint8x16_t vm = vld1q_u8(nz_bit_weights_lsb);
    uint8x16_t u128q = vdupq_n_u8(128);
    __asm__ volatile("" : "+w"(c0), "+w"(c1), "+w"(vm), "+w"(u128q));

    int i = 0;
    for (; i + 1 < count; i += 2) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));

        const size_t xoff = (size_t)(mx_start + i) * 8u;
        uint8x8_t u128 = vget_low_u8(u128q);
        int16x8_t a0 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[0] + xoff), u128));
        int16x8_t a1 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[1] + xoff), u128));
        int16x8_t a2 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[2] + xoff), u128));
        int16x8_t a3 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[3] + xoff), u128));
        int16x8_t a4 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[4] + xoff), u128));
        int16x8_t a5 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[5] + xoff), u128));
        int16x8_t a6 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[6] + xoff), u128));
        int16x8_t a7 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[7] + xoff), u128));
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(a0, a1, a2, a3, a4, a5, a6, a7);
        NEON_FDCT_1D_BODY(a0, a1, a2, a3, a4, a5, a6, a7, 15, 0, c0, c1);

        int16x8_t b0 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[0] + xoff + 8), u128));
        int16x8_t b1 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[1] + xoff + 8), u128));
        int16x8_t b2 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[2] + xoff + 8), u128));
        int16x8_t b3 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[3] + xoff + 8), u128));
        int16x8_t b4 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[4] + xoff + 8), u128));
        int16x8_t b5 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[5] + xoff + 8), u128));
        int16x8_t b6 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[6] + xoff + 8), u128));
        int16x8_t b7 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[7] + xoff + 8), u128));
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(b0, b1, b2, b3, b4, b5, b6, b7);
        NEON_FDCT_1D_BODY(b0, b1, b2, b3, b4, b5, b6, b7, 15, 0, c0, c1);

        NEON_QUANT_ZZ_NZMASK_2BLK_BODY(a0, a1, a2, a3, a4, a5, a6, a7,
                                       b0, b1, b2, b3, b4, b5, b6, b7,
                                       qtp, z2, vm,
                                       zz_out[i + 0], zz_out[i + 1],
                                       nz_out[i + 0], nz_out[i + 1]);
    }
    if (i < count) {
        const fjpeg_quant_t *qtp = qt;
        const uint8_t (*z2)[16] = zz2_idx;
        __asm__ volatile("" : "+r"(qtp), "+r"(z2));
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        uint8x8_t u128 = vget_low_u8(u128q);
        int16x8_t r0 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[0] + xoff), u128));
        int16x8_t r1 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[1] + xoff), u128));
        int16x8_t r2 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[2] + xoff), u128));
        int16x8_t r3 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[3] + xoff), u128));
        int16x8_t r4 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[4] + xoff), u128));
        int16x8_t r5 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[5] + xoff), u128));
        int16x8_t r6 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[6] + xoff), u128));
        int16x8_t r7 = vreinterpretq_s16_u16(vsubl_u8(vld1_u8(row_ptrs[7] + xoff), u128));
        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1, c0, c1);
        NEON_TRANSPOSE_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        NEON_FDCT_1D_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0, c0, c1);
        NEON_QUANT_ZZ_NZMASK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, z2, vm, zz_out[i], nz_out[i]);
    }
}

/* ---------------- Micro-kernel A: 3xLDR + vqtbl3 + 4-Mul SQDMLAL RGB24 -> YCbCr (-128) ---------------- */

static const int16_t rgb_4mul_q[8] = { 19595, 7471, 11059, 5329, 16384, 0, 0, 0 };
static const uint8_t rgb_deint_r[16] = { 0, 3, 6, 9,12,15,18,21,24,27,30,33,36,39,42,45 };
static const uint8_t rgb_deint_g[16] = { 1, 4, 7,10,13,16,19,22,25,28,31,34,37,40,43,46 };
static const uint8_t rgb_deint_b[16] = { 2, 5, 8,11,14,17,20,23,26,29,32,35,38,41,44,47 };

/*
 * Exact 16-pixel RGB -> (Y - 128, -Cb, -Cr) using proven 16.7M-pixel exact identities:
 *   Y - 128 = ((19595*RG + 7471*BG + 32768) >> 16) + (G - 128)
 *   -Cb     = (sqdmulh(RG, 11059) - BG + 1) >> 1    [3 NEON ops for 8 px! ZERO 32-bit!]
 *   -Cr     = (sqdmulh(BG,  5329) - RG + 1) >> 1    [3 NEON ops for 8 px! ZERO 32-bit!]
 */
FJPEG_INLINE void neon_rgb16_to_yncc_4mul(
    uint8x16_t r16, uint8x16_t g16, uint8x16_t b16,
    int16x8_t vc, uint8x16_t u128q,
    int16x8_t *y_lo, int16x8_t *y_hi,
    int16x8_t *ncb_lo, int16x8_t *ncb_hi,
    int16x8_t *ncr_lo, int16x8_t *ncr_hi)
{
    {
        int16x8_t rg = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(r16), vget_low_u8(g16)));
        int16x8_t bg = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b16), vget_low_u8(g16)));
        int16x8_t gm = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(g16), vget_low_u8(u128q)));
        int16x4_t rgl = vget_low_s16(rg), bgl = vget_low_s16(bg);

        int32x4_t y0 = vmlal_laneq_s16(vmull_laneq_s16(rgl, vc, 0), bgl, vc, 1);
        int32x4_t y1 = vmlal_high_laneq_s16(vmull_high_laneq_s16(rg, vc, 0), bg, vc, 1);
        *y_lo   = vaddq_s16(vrshrn_high_n_s32(vrshrn_n_s32(y0, 16), y1, 16), gm);
        *ncb_lo = vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(rg, vc, 2), bg), 1);
        *ncr_lo = vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(bg, vc, 3), rg), 1);
    }
    {
        int16x8_t rg = vreinterpretq_s16_u16(vsubl_high_u8(r16, g16));
        int16x8_t bg = vreinterpretq_s16_u16(vsubl_high_u8(b16, g16));
        int16x8_t gm = vreinterpretq_s16_u16(vsubl_high_u8(g16, u128q));
        int16x4_t rgl = vget_low_s16(rg), bgl = vget_low_s16(bg);

        int32x4_t y0 = vmlal_laneq_s16(vmull_laneq_s16(rgl, vc, 0), bgl, vc, 1);
        int32x4_t y1 = vmlal_high_laneq_s16(vmull_high_laneq_s16(rg, vc, 0), bg, vc, 1);
        *y_hi   = vaddq_s16(vrshrn_high_n_s32(vrshrn_n_s32(y0, 16), y1, 16), gm);
        *ncb_hi = vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(rg, vc, 2), bg), 1);
        *ncr_hi = vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(bg, vc, 3), rg), 1);
    }
}

static FJPEG_NOINLINE void neon_color_batch_420(
    const uint8_t *row_ptrs[16], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    static const int16_t bias12_arr[8] = { 1, 2, 1, 2, 1, 2, 1, 2 };
    int16x8_t vbias12 = vld1q_s16(bias12_arr);
    uint8x16_t ir = vld1q_u8(is_bgr ? rgb_deint_b : rgb_deint_r);
    uint8x16_t ig = vld1q_u8(rgb_deint_g);
    uint8x16_t ib = vld1q_u8(is_bgr ? rgb_deint_r : rgb_deint_b);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q), "+w"(vbias12), "+w"(ir), "+w"(ig), "+w"(ib));

    for (int m = 0; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *y0 = y_blks[4 * m + 0];
        int16_t *y1 = y_blks[4 * m + 1];
        int16_t *y2 = y_blks[4 * m + 2];
        int16_t *y3 = y_blks[4 * m + 3];
        int16_t *cb = c_blks[2 * m + 0];
        int16_t *cr = c_blks[2 * m + 1];

        for (int r = 0; r < 4; r++) {
            const uint8_t *s0 = row_ptrs[2 * r]     + xoff;
            uint8x16x3_t t0 = {{ vld1q_u8(s0), vld1q_u8(s0 + 16), vld1q_u8(s0 + 32) }};
            int16x8_t ya, yb, ncb0l, ncb0h, ncr0l, ncr0h;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t0, ir), vqtbl3q_u8(t0, ig), vqtbl3q_u8(t0, ib), vc, u128q, &ya, &yb, &ncb0l, &ncb0h, &ncr0l, &ncr0h);
            vst1q_s16(y0 + (2 * r) * 8, ya);
            vst1q_s16(y1 + (2 * r) * 8, yb);
            int16x8_t ncb0 = vpaddq_s16(ncb0l, ncb0h);
            int16x8_t ncr0 = vpaddq_s16(ncr0l, ncr0h);

            const uint8_t *s1 = row_ptrs[2 * r + 1] + xoff;
            uint8x16x3_t t1 = {{ vld1q_u8(s1), vld1q_u8(s1 + 16), vld1q_u8(s1 + 32) }};
            int16x8_t yc, yd, ncb1l, ncb1h, ncr1l, ncr1h;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t1, ir), vqtbl3q_u8(t1, ig), vqtbl3q_u8(t1, ib), vc, u128q, &yc, &yd, &ncb1l, &ncb1h, &ncr1l, &ncr1h);
            vst1q_s16(y0 + (2 * r + 1) * 8, yc);
            vst1q_s16(y1 + (2 * r + 1) * 8, yd);
            vst1q_s16(cb + r * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncb0, vpaddq_s16(ncb1l, ncb1h))), 2));
            vst1q_s16(cr + r * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncr0, vpaddq_s16(ncr1l, ncr1h))), 2));
        }
        for (int r = 0; r < 4; r++) {
            const uint8_t *s0 = row_ptrs[8 + 2 * r] + xoff;
            uint8x16x3_t t0 = {{ vld1q_u8(s0), vld1q_u8(s0 + 16), vld1q_u8(s0 + 32) }};
            int16x8_t ya, yb, ncb0l, ncb0h, ncr0l, ncr0h;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t0, ir), vqtbl3q_u8(t0, ig), vqtbl3q_u8(t0, ib), vc, u128q, &ya, &yb, &ncb0l, &ncb0h, &ncr0l, &ncr0h);
            vst1q_s16(y2 + (2 * r) * 8, ya);
            vst1q_s16(y3 + (2 * r) * 8, yb);
            int16x8_t ncb0 = vpaddq_s16(ncb0l, ncb0h);
            int16x8_t ncr0 = vpaddq_s16(ncr0l, ncr0h);

            const uint8_t *s1 = row_ptrs[8 + 2 * r + 1] + xoff;
            uint8x16x3_t t1 = {{ vld1q_u8(s1), vld1q_u8(s1 + 16), vld1q_u8(s1 + 32) }};
            int16x8_t yc, yd, ncb1l, ncb1h, ncr1l, ncr1h;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t1, ir), vqtbl3q_u8(t1, ig), vqtbl3q_u8(t1, ib), vc, u128q, &yc, &yd, &ncb1l, &ncb1h, &ncr1l, &ncr1h);
            vst1q_s16(y2 + (2 * r + 1) * 8, yc);
            vst1q_s16(y3 + (2 * r + 1) * 8, yd);
            vst1q_s16(cb + (4 + r) * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncb0, vpaddq_s16(ncb1l, ncb1h))), 2));
            vst1q_s16(cr + (4 + r) * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncr0, vpaddq_s16(ncr1l, ncr1h))), 2));
        }
    }
}

static FJPEG_NOINLINE void neon_color_batch_422(
    const uint8_t *row_ptrs[8], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    static const int16_t bias01_arr[8] = { 0, 1, 0, 1, 0, 1, 0, 1 };
    int16x8_t vbias01 = vld1q_s16(bias01_arr);
    uint8x16_t ir = vld1q_u8(is_bgr ? rgb_deint_b : rgb_deint_r);
    uint8x16_t ig = vld1q_u8(rgb_deint_g);
    uint8x16_t ib = vld1q_u8(is_bgr ? rgb_deint_r : rgb_deint_b);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q), "+w"(vbias01), "+w"(ir), "+w"(ig), "+w"(ib));

    for (int m = 0; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *y0 = y_blks[2 * m + 0];
        int16_t *y1 = y_blks[2 * m + 1];
        int16_t *cb = c_blks[2 * m + 0];
        int16_t *cr = c_blks[2 * m + 1];
        for (int r = 0; r < 8; r++) {
            const uint8_t *s0 = row_ptrs[r] + xoff;
            uint8x16x3_t t0 = {{ vld1q_u8(s0), vld1q_u8(s0 + 16), vld1q_u8(s0 + 32) }};
            int16x8_t ya, yb, ncbl, ncbh, ncrl, ncrh;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t0, ir), vqtbl3q_u8(t0, ig), vqtbl3q_u8(t0, ib), vc, u128q, &ya, &yb, &ncbl, &ncbh, &ncrl, &ncrh);
            vst1q_s16(y0 + r * 8, ya);
            vst1q_s16(y1 + r * 8, yb);
            vst1q_s16(cb + r * 8, vshrq_n_s16(vsubq_s16(vbias01, vpaddq_s16(ncbl, ncbh)), 1));
            vst1q_s16(cr + r * 8, vshrq_n_s16(vsubq_s16(vbias01, vpaddq_s16(ncrl, ncrh)), 1));
        }
    }
}

static FJPEG_NOINLINE void neon_color_batch_444(
    const uint8_t *row_ptrs[8], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    uint8x16_t ir = vld1q_u8(is_bgr ? rgb_deint_b : rgb_deint_r);
    uint8x16_t ig = vld1q_u8(rgb_deint_g);
    uint8x16_t ib = vld1q_u8(is_bgr ? rgb_deint_r : rgb_deint_b);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q), "+w"(ir), "+w"(ig), "+w"(ib));

    int m = 0;
    for (; m + 1 < count; m += 2) {
        const size_t xoff = (size_t)(mx_start + m) * 24u;
        int16_t *y0  = y_blks[m + 0], *y1  = y_blks[m + 1];
        int16_t *cb0 = c_blks[2 * m + 0], *cr0 = c_blks[2 * m + 1];
        int16_t *cb1 = c_blks[2 * m + 2], *cr1 = c_blks[2 * m + 3];
        for (int r = 0; r < 8; r++) {
            const uint8_t *s0 = row_ptrs[r] + xoff;
            uint8x16x3_t t0 = {{ vld1q_u8(s0), vld1q_u8(s0 + 16), vld1q_u8(s0 + 32) }};
            int16x8_t ya, yb, ncba, ncbb, ncra, ncrb;
            neon_rgb16_to_yncc_4mul(vqtbl3q_u8(t0, ir), vqtbl3q_u8(t0, ig), vqtbl3q_u8(t0, ib), vc, u128q, &ya, &yb, &ncba, &ncbb, &ncra, &ncrb);
            vst1q_s16(y0  + r * 8, ya);             vst1q_s16(y1  + r * 8, yb);
            vst1q_s16(cb0 + r * 8, vnegq_s16(ncba)); vst1q_s16(cr0 + r * 8, vnegq_s16(ncra));
            vst1q_s16(cb1 + r * 8, vnegq_s16(ncbb)); vst1q_s16(cr1 + r * 8, vnegq_s16(ncrb));
        }
    }
    for (; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 24u;
        int16_t *y0  = y_blks[m];
        int16_t *cb0 = c_blks[2 * m + 0], *cr0 = c_blks[2 * m + 1];
        for (int r = 0; r < 8; r++) {
            uint8x8x3_t p = vld3_u8(row_ptrs[r] + xoff);
            uint8x8_t rv = is_bgr ? p.val[2] : p.val[0];
            uint8x8_t gv = p.val[1];
            uint8x8_t bv = is_bgr ? p.val[0] : p.val[2];
            int16x8_t rg = vreinterpretq_s16_u16(vsubl_u8(rv, gv));
            int16x8_t bg = vreinterpretq_s16_u16(vsubl_u8(bv, gv));
            int16x8_t gm = vreinterpretq_s16_u16(vsubl_u8(gv, vget_low_u8(u128q)));
            int16x4_t rgl = vget_low_s16(rg), bgl = vget_low_s16(bg);
            int32x4_t ylo = vmlal_laneq_s16(vmull_laneq_s16(rgl, vc, 0), bgl, vc, 1);
            int32x4_t yhi = vmlal_high_laneq_s16(vmull_high_laneq_s16(rg, vc, 0), bg, vc, 1);
            vst1q_s16(y0 + r * 8, vaddq_s16(vrshrn_high_n_s32(vrshrn_n_s32(ylo, 16), yhi, 16), gm));
            vst1q_s16(cb0 + r * 8, vnegq_s16(vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(rg, vc, 2), bg), 1)));
            vst1q_s16(cr0 + r * 8, vnegq_s16(vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(bg, vc, 3), rg), 1)));
        }
    }
}

/* Native 4-byte-per-pixel RGBA/BGRA NEON color loaders (single vld4q_u8 per 16 pixels!) */
static FJPEG_NOINLINE void neon_color_batch_420_rgba(
    const uint8_t *row_ptrs[16], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    static const int16_t bias12_arr[8] = { 1, 2, 1, 2, 1, 2, 1, 2 };
    int16x8_t vbias12 = vld1q_s16(bias12_arr);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q), "+w"(vbias12));

    for (int m = 0; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 64u;
        int16_t *y0 = y_blks[4 * m + 0];
        int16_t *y1 = y_blks[4 * m + 1];
        int16_t *y2 = y_blks[4 * m + 2];
        int16_t *y3 = y_blks[4 * m + 3];
        int16_t *cb = c_blks[2 * m + 0];
        int16_t *cr = c_blks[2 * m + 1];

        for (int r = 0; r < 4; r++) {
            uint8x16x4_t q0 = vld4q_u8(row_ptrs[2 * r] + xoff);
            int16x8_t ya, yb, ncb0l, ncb0h, ncr0l, ncr0h;
            neon_rgb16_to_yncc_4mul(is_bgr ? q0.val[2] : q0.val[0], q0.val[1], is_bgr ? q0.val[0] : q0.val[2],
                                    vc, u128q, &ya, &yb, &ncb0l, &ncb0h, &ncr0l, &ncr0h);
            vst1q_s16(y0 + (2 * r) * 8, ya);
            vst1q_s16(y1 + (2 * r) * 8, yb);
            int16x8_t ncb0 = vpaddq_s16(ncb0l, ncb0h);
            int16x8_t ncr0 = vpaddq_s16(ncr0l, ncr0h);

            uint8x16x4_t q1 = vld4q_u8(row_ptrs[2 * r + 1] + xoff);
            int16x8_t yc, yd, ncb1l, ncb1h, ncr1l, ncr1h;
            neon_rgb16_to_yncc_4mul(is_bgr ? q1.val[2] : q1.val[0], q1.val[1], is_bgr ? q1.val[0] : q1.val[2],
                                    vc, u128q, &yc, &yd, &ncb1l, &ncb1h, &ncr1l, &ncr1h);
            vst1q_s16(y0 + (2 * r + 1) * 8, yc);
            vst1q_s16(y1 + (2 * r + 1) * 8, yd);
            vst1q_s16(cb + r * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncb0, vpaddq_s16(ncb1l, ncb1h))), 2));
            vst1q_s16(cr + r * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncr0, vpaddq_s16(ncr1l, ncr1h))), 2));
        }
        for (int r = 0; r < 4; r++) {
            uint8x16x4_t q0 = vld4q_u8(row_ptrs[8 + 2 * r] + xoff);
            int16x8_t ya, yb, ncb0l, ncb0h, ncr0l, ncr0h;
            neon_rgb16_to_yncc_4mul(is_bgr ? q0.val[2] : q0.val[0], q0.val[1], is_bgr ? q0.val[0] : q0.val[2],
                                    vc, u128q, &ya, &yb, &ncb0l, &ncb0h, &ncr0l, &ncr0h);
            vst1q_s16(y2 + (2 * r) * 8, ya);
            vst1q_s16(y3 + (2 * r) * 8, yb);
            int16x8_t ncb0 = vpaddq_s16(ncb0l, ncb0h);
            int16x8_t ncr0 = vpaddq_s16(ncr0l, ncr0h);

            uint8x16x4_t q1 = vld4q_u8(row_ptrs[8 + 2 * r + 1] + xoff);
            int16x8_t yc, yd, ncb1l, ncb1h, ncr1l, ncr1h;
            neon_rgb16_to_yncc_4mul(is_bgr ? q1.val[2] : q1.val[0], q1.val[1], is_bgr ? q1.val[0] : q1.val[2],
                                    vc, u128q, &yc, &yd, &ncb1l, &ncb1h, &ncr1l, &ncr1h);
            vst1q_s16(y2 + (2 * r + 1) * 8, yc);
            vst1q_s16(y3 + (2 * r + 1) * 8, yd);
            vst1q_s16(cb + (4 + r) * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncb0, vpaddq_s16(ncb1l, ncb1h))), 2));
            vst1q_s16(cr + (4 + r) * 8, vshrq_n_s16(vsubq_s16(vbias12, vaddq_s16(ncr0, vpaddq_s16(ncr1l, ncr1h))), 2));
        }
    }
}

static FJPEG_NOINLINE void neon_color_batch_422_rgba(
    const uint8_t *row_ptrs[8], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    static const int16_t bias01_arr[8] = { 0, 1, 0, 1, 0, 1, 0, 1 };
    int16x8_t vbias01 = vld1q_s16(bias01_arr);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q), "+w"(vbias01));

    for (int m = 0; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 64u;
        int16_t *y0 = y_blks[2 * m + 0];
        int16_t *y1 = y_blks[2 * m + 1];
        int16_t *cb = c_blks[2 * m + 0];
        int16_t *cr = c_blks[2 * m + 1];
        for (int r = 0; r < 8; r++) {
            uint8x16x4_t q0 = vld4q_u8(row_ptrs[r] + xoff);
            int16x8_t ya, yb, ncbl, ncbh, ncrl, ncrh;
            neon_rgb16_to_yncc_4mul(is_bgr ? q0.val[2] : q0.val[0], q0.val[1], is_bgr ? q0.val[0] : q0.val[2],
                                    vc, u128q, &ya, &yb, &ncbl, &ncbh, &ncrl, &ncrh);
            vst1q_s16(y0 + r * 8, ya);
            vst1q_s16(y1 + r * 8, yb);
            vst1q_s16(cb + r * 8, vshrq_n_s16(vsubq_s16(vbias01, vpaddq_s16(ncbl, ncbh)), 1));
            vst1q_s16(cr + r * 8, vshrq_n_s16(vsubq_s16(vbias01, vpaddq_s16(ncrl, ncrh)), 1));
        }
    }
}

static FJPEG_NOINLINE void neon_color_batch_444_rgba(
    const uint8_t *row_ptrs[8], int mx_start, int count, int is_bgr,
    int16_t (*FJPEG_RESTRICT y_blks)[64],
    int16_t (*FJPEG_RESTRICT c_blks)[64])
{
    int16x8_t vc = vld1q_s16(rgb_4mul_q);
    uint8x16_t u128q = vdupq_n_u8(128);
    __asm__ volatile("" : "+w"(vc), "+w"(u128q));

    int m = 0;
    for (; m + 1 < count; m += 2) {
        const size_t xoff = (size_t)(mx_start + m) * 32u;
        int16_t *y0  = y_blks[m + 0], *y1  = y_blks[m + 1];
        int16_t *cb0 = c_blks[2 * m + 0], *cr0 = c_blks[2 * m + 1];
        int16_t *cb1 = c_blks[2 * m + 2], *cr1 = c_blks[2 * m + 3];
        for (int r = 0; r < 8; r++) {
            uint8x16x4_t q0 = vld4q_u8(row_ptrs[r] + xoff);
            int16x8_t ya, yb, ncba, ncbb, ncra, ncrb;
            neon_rgb16_to_yncc_4mul(is_bgr ? q0.val[2] : q0.val[0], q0.val[1], is_bgr ? q0.val[0] : q0.val[2],
                                    vc, u128q, &ya, &yb, &ncba, &ncbb, &ncra, &ncrb);
            vst1q_s16(y0  + r * 8, ya);             vst1q_s16(y1  + r * 8, yb);
            vst1q_s16(cb0 + r * 8, vnegq_s16(ncba)); vst1q_s16(cr0 + r * 8, vnegq_s16(ncra));
            vst1q_s16(cb1 + r * 8, vnegq_s16(ncbb)); vst1q_s16(cr1 + r * 8, vnegq_s16(ncrb));
        }
    }
    for (; m < count; m++) {
        const size_t xoff = (size_t)(mx_start + m) * 32u;
        int16_t *y0  = y_blks[m];
        int16_t *cb0 = c_blks[2 * m + 0], *cr0 = c_blks[2 * m + 1];
        for (int r = 0; r < 8; r++) {
            uint8x8x4_t p = vld4_u8(row_ptrs[r] + xoff);
            uint8x8_t rv = is_bgr ? p.val[2] : p.val[0];
            uint8x8_t gv = p.val[1];
            uint8x8_t bv = is_bgr ? p.val[0] : p.val[2];
            int16x8_t rg = vreinterpretq_s16_u16(vsubl_u8(rv, gv));
            int16x8_t bg = vreinterpretq_s16_u16(vsubl_u8(bv, gv));
            int16x8_t gm = vreinterpretq_s16_u16(vsubl_u8(gv, vget_low_u8(u128q)));
            int16x4_t rgl = vget_low_s16(rg), bgl = vget_low_s16(bg);
            int32x4_t ylo = vmlal_laneq_s16(vmull_laneq_s16(rgl, vc, 0), bgl, vc, 1);
            int32x4_t yhi = vmlal_high_laneq_s16(vmull_high_laneq_s16(rg, vc, 0), bg, vc, 1);
            vst1q_s16(y0 + r * 8, vaddq_s16(vrshrn_high_n_s32(vrshrn_n_s32(ylo, 16), yhi, 16), gm));
            vst1q_s16(cb0 + r * 8, vnegq_s16(vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(rg, vc, 2), bg), 1)));
            vst1q_s16(cr0 + r * 8, vnegq_s16(vrshrq_n_s16(vsubq_s16(vqdmulhq_laneq_s16(bg, vc, 3), rg), 1)));
        }
    }
}

/* ---------------- Micro-kernel C: Compact Zero-Spill Huffman Batch Encoders ---------------- */

static FJPEG_NOINLINE void huff_batch_ycc(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    const fjpeg_ctx_t *FJPEG_RESTRICT ctx,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y, int *FJPEG_RESTRICT p_dc_cb, int *FJPEG_RESTRICT p_dc_cr)
{
#if defined(__aarch64__) && !defined(_WIN32) && !defined(FJPEG_NO_ARM64_ASM)
    fjpeg_huff_batch_ycc_arm64(zz_y, nz_y, zz_c, nz_c, count, y_per_mcu,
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

    for (int m = 0; m < count; m++) {
        const int y_base = m * y_per_mcu;
        for (int b = 0; b < y_per_mcu; b++) {
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_y[y_base + b], nz_y[y_base + b],
                                           &dc_y, hdc_y, hac_y);
        }
        const int c_base = m * 2;
        int dc_c = dc_cb;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int b = 0; b < 2; b++) {
            if (b) { dc_cb = dc_c; dc_c = dc_cr; }
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_c[c_base + b], nz_c[c_base + b],
                                           &dc_c, hdc_c, hac_c);
        }
        dc_cr = dc_c;
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    *p_dc_y = dc_y; *p_dc_cb = dc_cb; *p_dc_cr = dc_cr;
#endif
}

static FJPEG_NOINLINE void huff_batch_gray(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    int count,
    const fjpeg_huff_t *FJPEG_RESTRICT hdc_y, const fjpeg_huff_t *FJPEG_RESTRICT hac_y,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y)
{
#if defined(__aarch64__) && !defined(_WIN32) && !defined(FJPEG_NO_ARM64_ASM)
    fjpeg_huff_batch_gray_arm64(zz_y, nz_y, count, hdc_y, hac_y, bw, p_dc_y);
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

static FJPEG_NOINLINE fjpeg_tok_t *record_batch_ycc(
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

static void rgb_to_ycc_px_s(uint8_t r, uint8_t g, uint8_t b, int16_t *y, int16_t *cb, int16_t *cr) {
    int32_t ri = r, gi = g, bi = b;
    *y  = (int16_t)((( 19595 * ri + 38470 * gi +  7471 * bi + 32768) >> 16) - 128);
    *cb = (int16_t)(((-11059 * ri - 21709 * gi + 32768 * bi + 32767) >> 16));
    *cr = (int16_t)((( 32768 * ri - 27439 * gi -  5329 * bi + 32767) >> 16));
}

static void encode_edge_mcu_neon(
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

    FJPEG_ALIGN(16) int16_t y_blk[4][64];
    FJPEG_ALIGN(16) int16_t c_blk[2][64];
    FJPEG_ALIGN(16) int16_t zz_y[4][64], zz_c[2][64];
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
                y_blk[0][r * 8 + c] = (int16_t)((int)row[sx] - 128);
            }
        }
        neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blk, 1, ql, zz_y, nz_y);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
    } else if (ss == FJPEG_SUBSAMP_444) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                uint8_t pr, pg, pb;
                fjpeg_load_rgb_px(row, sx, pixfmt, &pr, &pg, &pb);
                rgb_to_ycc_px_s(pr, pg, pb,
                                &y_blk[0][r*8+c], &c_blk[0][r*8+c], &c_blk[1][r*8+c]);
            }
        }
        neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blk, 1, ql, zz_y, nz_y);
        neon_fdct_quant_zz_batch((const int16_t (*)[64])c_blk, 2, qc, zz_c, nz_c);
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
                rgb_to_ycc_px_s(r0, g0, b0, &y0, &cb0, &cr0);
                rgb_to_ycc_px_s(r1, g1, b1, &y1, &cb1, &cr1);
                int bx = 2 * c;
                if (bx < 8) { y_blk[0][r*8+bx] = y0; y_blk[0][r*8+bx+1] = y1; }
                else        { y_blk[1][r*8+bx-8] = y0; y_blk[1][r*8+bx-7] = y1; }
                int bias = c & 1;
                c_blk[0][r*8+c] = (int16_t)((cb0 + cb1 + bias) >> 1);
                c_blk[1][r*8+c] = (int16_t)((cr0 + cr1 + bias) >> 1);
            }
        }
        neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blk, 2, ql, zz_y, nz_y);
        neon_fdct_quant_zz_batch((const int16_t (*)[64])c_blk, 2, qc, zz_c, nz_c);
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
            int y_bi = (r < 4) ? 0 : 2;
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
                rgb_to_ycc_px_s(r00, g00, b00, &y00, &cb00, &cr00);
                rgb_to_ycc_px_s(r01, g01, b01, &y01, &cb01, &cr01);
                rgb_to_ycc_px_s(r10, g10, b10, &y10, &cb10, &cr10);
                rgb_to_ycc_px_s(r11, g11, b11, &y11, &cb11, &cr11);
                int bx = 2 * c;
                int bi = y_bi + (bx >= 8 ? 1 : 0);
                int bc = bx & 7;
                y_blk[bi][y_r0*8+bc] = y00; y_blk[bi][y_r0*8+bc+1] = y01;
                y_blk[bi][y_r1*8+bc] = y10; y_blk[bi][y_r1*8+bc+1] = y11;
                if (r < valid_c) {
                    int bias = 1 + (c & 1);
                    c_blk[0][r*8+c] = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                    c_blk[1][r*8+c] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                } else {
                    c_blk[0][r*8+c] = c_blk[0][(valid_c - 1)*8+c];
                    c_blk[1][r*8+c] = c_blk[1][(valid_c - 1)*8+c];
                }
            }
        }
        neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blk, 4, ql, zz_y, nz_y);
        neon_fdct_quant_zz_batch((const int16_t (*)[64])c_blk, 2, qc, zz_c, nz_c);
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

/* ---------------- Main L1-Tiled 3-Stage NEON Scan Encoder ---------------- */

#define NEON_BATCH_MCUS 8

static FJPEG_NOINLINE void emit_ycc_batch_rst_neon(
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
            huff_batch_ycc(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
                           zz_c + done * 2, nz_c + done * 2, step, y_per_mcu,
                           st->ctx, st->bw, last_dc_y, last_dc_cb, last_dc_cr);
        } else {
            *tok_ptr = record_batch_ycc(zz_y + done * y_per_mcu, nz_y + done * y_per_mcu,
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
                if (!st->optimize_coding) {
                    fjpeg_bw_emit_restart(st->bw, *rst_num);
                } else {
                    *(*tok_ptr)++ = FJPEG_TOK_MAKE_RST(*rst_num);
                }
                *rst_num = (*rst_num + 1) & 7;
            }
        }
    }
}

static FJPEG_NOINLINE void emit_gray_batch_rst_neon(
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
            huff_batch_gray(zz_y + done, nz_y + done, step,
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
                if (!st->optimize_coding) {
                    fjpeg_bw_emit_restart(st->bw, *rst_num);
                } else {
                    *(*tok_ptr)++ = FJPEG_TOK_MAKE_RST(*rst_num);
                }
                *rst_num = (*rst_num + 1) & 7;
            }
        }
    }
}

void fjpeg_encode_scan_neon(fjpeg_scan_state_t *st) {
    const int w = st->width;
    const int h = st->height;
    const int stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_pixfmt_t pixfmt = st->pixfmt;
    const int is_rgba = (pixfmt == FJPEG_PIXFMT_RGBA || pixfmt == FJPEG_PIXFMT_BGRA);
    const int is_bgr  = (pixfmt == FJPEG_PIXFMT_BGR24 || pixfmt == FJPEG_PIXFMT_BGRA);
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

    FJPEG_ALIGN(64) int16_t y_blks[NEON_BATCH_MCUS * 4][64];
    FJPEG_ALIGN(64) int16_t c_blks[NEON_BATCH_MCUS * 2][64];
    FJPEG_ALIGN(64) int16_t zz_y[NEON_BATCH_MCUS * 4][64];
    FJPEG_ALIGN(64) int16_t zz_c[NEON_BATCH_MCUS * 2][64];
    uint64_t nz_y[NEON_BATCH_MCUS * 4];
    uint64_t nz_c[NEON_BATCH_MCUS * 2];

    #define STEP_EDGE_RST_NEON() do { \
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
                encode_edge_mcu_neon(st, mx, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_NEON();
            }
        } else if (ss == FJPEG_SUBSAMP_420) {
            const uint8_t *row_ptrs[16];
            for (int i = 0; i < 16; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += NEON_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > NEON_BATCH_MCUS) cnt = NEON_BATCH_MCUS;
                if (FJPEG_UNLIKELY(is_rgba)) {
                    neon_color_batch_420_rgba(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                } else {
                    neon_color_batch_420(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                }
                neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blks, cnt * 4, ql, zz_y, nz_y);
                neon_fdct_quant_zz_chroma_batch((const int16_t (*)[64])c_blks, cnt * 2, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_neon(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                   (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                   st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                               (const int16_t (*)[64])zz_c, nz_c, cnt, 4, tok_ptr,
                                               st->freq_dc_y, st->freq_ac_y,
                                               st->freq_dc_c, st->freq_ac_c,
                                               &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_neon(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_NEON();
            }
        } else if (ss == FJPEG_SUBSAMP_422) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += NEON_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > NEON_BATCH_MCUS) cnt = NEON_BATCH_MCUS;
                if (FJPEG_UNLIKELY(is_rgba)) {
                    neon_color_batch_422_rgba(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                } else {
                    neon_color_batch_422(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                }
                neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blks, cnt * 2, ql, zz_y, nz_y);
                neon_fdct_quant_zz_chroma_batch((const int16_t (*)[64])c_blks, cnt * 2, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_neon(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                   (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                   st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                               (const int16_t (*)[64])zz_c, nz_c, cnt, 2, tok_ptr,
                                               st->freq_dc_y, st->freq_ac_y,
                                               st->freq_dc_c, st->freq_ac_c,
                                               &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_neon(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_NEON();
            }
        } else if (ss == FJPEG_SUBSAMP_444) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += NEON_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > NEON_BATCH_MCUS) cnt = NEON_BATCH_MCUS;
                if (FJPEG_UNLIKELY(is_rgba)) {
                    neon_color_batch_444_rgba(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                } else {
                    neon_color_batch_444(row_ptrs, mx, cnt, is_bgr, y_blks, c_blks);
                }
                neon_fdct_quant_zz_batch((const int16_t (*)[64])y_blks, cnt,     ql, zz_y, nz_y);
                neon_fdct_quant_zz_chroma_batch((const int16_t (*)[64])c_blks, cnt * 2, qc, zz_c, nz_c);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_ycc_batch_rst_neon(st, (const int16_t (*)[64])zz_y, nz_y,
                                            (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                            &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                            &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                   (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                   st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc((const int16_t (*)[64])zz_y, nz_y,
                                               (const int16_t (*)[64])zz_c, nz_c, cnt, 1, tok_ptr,
                                               st->freq_dc_y, st->freq_ac_y,
                                               st->freq_dc_c, st->freq_ac_c,
                                               &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) {
                encode_edge_mcu_neon(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_NEON();
            }
        } else { /* GRAY */
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += NEON_BATCH_MCUS * 4) {
                int cnt = full_x - mx;
                if (cnt > NEON_BATCH_MCUS * 4) cnt = NEON_BATCH_MCUS * 4;
                neon_gray_fdct_quant_zz_batch(row_ptrs, mx, cnt, ql, zz_y, nz_y);
                if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                    emit_gray_batch_rst_neon(st, (const int16_t (*)[64])zz_y, nz_y, cnt,
                                             &cur_mcu, total_mcus, rst_mcu_interval, &rst_mcu_rem, &rst_num,
                                             &last_dc_y, &tok_ptr);
                } else if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_gray((const int16_t (*)[64])zz_y, nz_y, cnt,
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
                encode_edge_mcu_neon(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
                STEP_EDGE_RST_NEON();
            }
        }
    #undef STEP_EDGE_RST_NEON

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

#endif /* __aarch64__ */
