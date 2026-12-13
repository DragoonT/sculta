#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "fjpeg_internal.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define FJPEG_CPU_PAUSE() __asm__ volatile("pause" ::: "memory")
#elif defined(__aarch64__) || defined(_M_ARM64)
#define FJPEG_CPU_PAUSE() __asm__ volatile("yield" ::: "memory")
#else
#define FJPEG_CPU_PAUSE() ((void)0)
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

/* Natural-order index for each zigzag position k (0..63) */
const uint8_t fjpeg_zigzag_to_natural[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

/* Zigzag position for each natural-order index i (0..63) */
const uint8_t fjpeg_natural_to_zigzag[64] = {
     0,  1,  5,  6, 14, 15, 27, 28,
     2,  4,  7, 13, 16, 26, 29, 42,
     3,  8, 12, 17, 25, 30, 41, 43,
     9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
};

/* Standard JPEG Annex K quantization tables (natural order) */
const uint8_t fjpeg_std_luma_quant[64] = {
    16,  11,  10,  16,  24,  40,  51,  61,
    12,  12,  14,  19,  26,  58,  60,  55,
    14,  13,  16,  24,  40,  57,  69,  56,
    14,  17,  22,  29,  51,  87,  80,  62,
    18,  22,  37,  56,  68, 109, 103,  77,
    24,  35,  55,  64,  81, 104, 113,  92,
    49,  64,  78,  87, 103, 121, 120, 101,
    72,  92,  95,  98, 112, 100, 103,  99
};

const uint8_t fjpeg_std_chroma_quant[64] = {
    17,  18,  24,  47,  99,  99,  99,  99,
    18,  21,  26,  66,  99,  99,  99,  99,
    24,  26,  56,  99,  99,  99,  99,  99,
    47,  66,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99,
    99,  99,  99,  99,  99,  99,  99,  99
};

/* Standard JPEG Annex K Huffman tables */
const uint8_t fjpeg_bits_dc_luma[17] = {
    0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0
};
const uint8_t fjpeg_val_dc_luma[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

const uint8_t fjpeg_bits_dc_chroma[17] = {
    0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0
};
const uint8_t fjpeg_val_dc_chroma[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

const uint8_t fjpeg_bits_ac_luma[17] = {
    0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d
};
const uint8_t fjpeg_val_ac_luma[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

const uint8_t fjpeg_bits_ac_chroma[17] = {
    0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77
};
const uint8_t fjpeg_val_ac_chroma[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

/* ---------------- Runtime ISA detection ---------------- */

#if defined(__x86_64__) || defined(_M_X64)
static int cpu_has_avx2(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    /* OSXSAVE (27) + AVX (28) + FMA (12) + MOVBE (22) */
    uint32_t need1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22);
    if ((ecx & need1) != need1) return 0;
    unsigned int xcr0_lo, xcr0_hi;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    /* AVX2 (bit 5) + BMI1 (bit 3) + BMI2 (bit 8) */
    uint32_t need7 = (1u << 5) | (1u << 3) | (1u << 8);
    return (ebx & need7) == need7;
}

static int cpu_has_avx512(void) {
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
    uint32_t need1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22);
    if ((ecx & need1) != need1) return 0;
    unsigned int xcr0_lo, xcr0_hi;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    /* XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM */
    if ((xcr0_lo & 0xE6u) != 0xE6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    /* AVX512F (16) + AVX512BW (30) + AVX512VL (31) + BMI1 (3) + BMI2 (8) */
    uint32_t need7 = (1u << 16) | (1u << 30) | (1u << 31) | (1u << 3) | (1u << 8);
    return (ebx & need7) == need7;
}
#endif

int fjpeg_isa_supported(fjpeg_isa_t isa) {
    switch (isa) {
        case FJPEG_ISA_AUTO:
        case FJPEG_ISA_SCALAR:
            return 1;
        case FJPEG_ISA_NEON:
#if defined(__aarch64__) || defined(_M_ARM64)
            return 1;
#else
            return 0;
#endif
        case FJPEG_ISA_AVX2:
#if defined(__x86_64__) || defined(_M_X64)
            return cpu_has_avx2();
#else
            return 0;
#endif
        case FJPEG_ISA_AVX512:
#if defined(__x86_64__) || defined(_M_X64)
            return cpu_has_avx512();
#else
            return 0;
#endif
    }
    return 0;
}

fjpeg_isa_t fjpeg_best_isa(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return FJPEG_ISA_NEON;
#elif defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx512()) return FJPEG_ISA_AVX512;
    if (cpu_has_avx2()) return FJPEG_ISA_AVX2;
    return FJPEG_ISA_SCALAR;
#else
    return FJPEG_ISA_SCALAR;
#endif
}

const char *fjpeg_isa_name(fjpeg_isa_t isa) {
    switch (isa) {
        case FJPEG_ISA_AUTO:   return "AUTO";
        case FJPEG_ISA_SCALAR: return "SCALAR";
        case FJPEG_ISA_NEON:   return "NEON";
        case FJPEG_ISA_AVX2:   return "AVX2";
        case FJPEG_ISA_AVX512: return "AVX-512";
    }
    return "UNKNOWN";
}

/* ---------------- Quantization tables (IJG exact) ---------------- */

static int ijg_quality_scaling(int quality) {
    if (quality <= 0) quality = 1;
    if (quality > 100) quality = 100;
    if (quality < 50) return 5000 / quality;
    return 200 - quality * 2;
}

void fjpeg_init_quant_raw(fjpeg_quant_t *qt, const uint8_t raw[64]) {
    for (int i = 0; i < 64; i++) {
        uint16_t q = (uint16_t)(raw[i] ? raw[i] : 1u);
        qt->qval[i] = q;

        /* Divisor for ISLOW FDCT output is d = 8 * q (range 8..2040).
         * Exact unsigned division of x = abs(coef) + 4*q (max 16384 + 1020 = 17404 < 32768)
         * by d = 8*q:
         * Find smallest b >= 1 such that (1 << b) >= d, i.e., ceil(log2(d)).
         * Actually follow libjpeg-turbo jcdctmgr.c compute_reciprocal exact algorithm!
         * Note: d = 8 * q >= 8, so b >= 3.
         * Let b = floor(log2(d)) + 1 (so 2^(b-1) <= d < 2^b; wait: if d is power of 2,
         * 2^(b-1) == d -> we handle power-of-2 cleanly with recip = 0x8000, shift = b - 2!).
         * Let's compute exact (recip, shift) for u16 multiply-high:
         *   prod = (uint32_t)(x * recip) >> 16
         *   res  = prod >> shift
         * Wait: if d is a power of 2, say d = 2^p (p in 3..10):
         *   Choose recip = 32768 (0x8000), shift = p - 1 -> (x * 32768 >> 16) >> (p-1) = x >> p!
         *   Wait: for s15 (vqdmulhq_s16 = (2*x*r)>>16): r = 16384, s15_shift = p - 1 -> (x*32768>>16)>>(p-1) = x>>p!
         * If d is NOT a power of 2:
         *   Let p = floor(log2(d)) + 1, so 2^(p-1) < d < 2^p (p in 4..11).
         *   Let r = ceil(2^(16 + p - 1) / d) = (1ULL << (15 + p)) / d + 1.
         *   Since 2^(p-1) < d < 2^p, 2^15 < r < 2^16, so r fits in uint16_t [32769..65535]!
         *   And r / 2^(15+p) = 1/d + eps where 0 < eps < 1 / 2^(15+p).
         *   For x <= 17404 < 2^15, x * eps < 2^15 / 2^(15+p) = 1 / 2^p < 1/d!
         *   Therefore floor((x * r) / 2^(15+p)) == floor(x / d) is 100% EXACT for ALL x in [0..32767]!
         *   And (x * r) >> (15 + p) == ((x * r) >> 16) >> (p - 1)!
         *   Wait: what about NEON signed vqdmulhq_s16 (computes (2 * x * r_s15) >> 16)?
         *   If we want 15-bit signed r_s15 in [16385..32767]:
         *   Let r_s15 = (1ULL << (14 + p)) / d + 1 -> fits in int16_t [16385..32767]!
         *   Error eps < 1 / 2^(14+p). For x <= 17404, need x * eps < 1/d -> need d * x < 2^(14+p).
         *   Since d < 2^p, d * x < 2^p * 17404, while 2^(14+p) = 2^p * 16384!
         *   CAREFUL!! For x in [16384..17404], 15-bit r_s15 could be off by 1 if x > 16384!
         *   Wait: max |FDCT_ISLOW coef| is 8192 (DC for all +127/-128 is 8192; AC max is < 6500),
         *   so max x = 8192 + 4*255 = 9212 << 16384!!
         *   Even better: let's verify BOTH u16 recip and s15 recip over ALL x in [0..16384] in unit tests!
         */
        uint32_t d = (uint32_t)q << 3; /* 8 * q */
        qt->corr[i] = (uint16_t)(d >> 1); /* 4 * q */

        uint32_t recip_u16, sh;
        int32_t recip_s15, sh_s15;
        if ((d & (d - 1u)) == 0u) {
            /* Power of 2: d = 1 << p, p >= 3 */
            uint32_t p = (uint32_t)__builtin_ctz(d);
            recip_u16 = 32768u;
            sh = p - 1u;
            recip_s15 = 16384;
            sh_s15 = (int32_t)(p - 1u);
        } else {
            uint32_t p = 32u - (uint32_t)__builtin_clz(d); /* ceil(log2(d)), 2^(p-1) < d < 2^p */
            uint32_t num = 1u << (15u + p);
            recip_u16 = (num + d - 1u) / d;
            /* Check if num % d == 0 shouldn't happen since d is not pow2, +d-1 gives exact ceil */
            sh = p - 1u;
            uint32_t num15 = 1u << (14u + p);
            recip_s15 = (int32_t)((num15 + d - 1u) / d);
            sh_s15 = (int32_t)(p - 1u);
        }
        qt->recip[i]      = (uint16_t)recip_u16;
        qt->shift[i]      = (uint16_t)sh;
        qt->scale[i]      = (uint16_t)(1u << (16u - sh));
        qt->neg_shift[i]  = (int16_t)(-(int)sh);
        qt->s15_recip[i]  = (int16_t)recip_s15;
        qt->s15_nshift[i] = (int16_t)(-sh_s15);
    }
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            uint16_t co = qt->corr[r * 8 + c];
            uint16_t re = qt->recip[r * 8 + c];
            uint16_t sc = qt->scale[r * 8 + c];
            uint16_t sh = qt->shift[r * 8 + c];
            qt->corr_256[r][c]      = co; qt->corr_256[r][c + 8]  = co;
            qt->recip_256[r][c]     = re; qt->recip_256[r][c + 8] = re;
            qt->scale_256[r][c]     = sc; qt->scale_256[r][c + 8] = sc;
            for (int l = 0; l < 4; l++) {
                qt->corr_512[r][l * 8 + c]  = co;
                qt->recip_512[r][l * 8 + c] = re;
                qt->shift_512[r][l * 8 + c] = sh;
            }
        }
    }
    uint16_t min_bot = 65535;
    for (int k = 32; k < 64; k++) {
        if (qt->corr[k] < min_bot) min_bot = qt->corr[k];
    }
    qt->min_bot_corr = min_bot;
    for (int k = 0; k < 64; k++) {
        int ni = fjpeg_zigzag_to_natural[k];
        qt->qval_zz[k]      = qt->qval[ni];
        qt->corr_zz[k]      = qt->corr[ni];
        qt->recip_zz[k]     = qt->recip[ni];
        qt->shift_zz[k]     = qt->shift[ni];
        qt->scale_zz[k]     = qt->scale[ni];
        qt->neg_shift_zz[k] = qt->neg_shift[ni];
    }
}

static void init_one_quant(fjpeg_quant_t *qt, const uint8_t basic[64], int scale_factor) {
    uint8_t scaled[64];
    for (int i = 0; i < 64; i++) {
        long temp = ((long)basic[i] * scale_factor + 50L) / 100L;
        if (temp <= 0L) temp = 1L;
        if (temp > 255L) temp = 255L;
        scaled[i] = (uint8_t)temp;
    }
    fjpeg_init_quant_raw(qt, scaled);
}

void fjpeg_init_quant_tables(fjpeg_quant_t *ql, fjpeg_quant_t *qc, int quality) {
    int sf = ijg_quality_scaling(quality);
    init_one_quant(ql, fjpeg_std_luma_quant, sf);
    init_one_quant(qc, fjpeg_std_chroma_quant, sf);
}

/* ---------------- Huffman table builder & optimal canonical generator ---------------- */

void fjpeg_build_huff_table(fjpeg_huff_t *ht, const uint8_t bits[17], const uint8_t *huffval) {
    memcpy(ht->bits, bits, 17);
    int total = 0;
    for (int l = 1; l <= 16; l++) total += bits[l];
    ht->num_syms = total;
    if (total > 0) memcpy(ht->huffval, huffval, (size_t)total);

    memset(ht->ehufco, 0, sizeof(ht->ehufco));
    memset(ht->ehufsi, 0, sizeof(ht->ehufsi));

    uint32_t code = 0;
    int p = 0;
    for (int l = 1; l <= 16; l++) {
        for (int i = 0; i < bits[l]; i++) {
            uint8_t sym = huffval[p++];
            ht->ehufco[sym] = code;
            ht->ehufsi[sym] = (uint8_t)l;
            code++;
        }
        code <<= 1;
    }

    ht->eob_packed = (ht->ehufco[0x00] << 6) | ht->ehufsi[0x00];
    ht->zrl_packed = (ht->ehufco[0xF0] << 6) | ht->ehufsi[0xF0];

    /* Populate DC fast LUT for diff in [-255..+255] (index = diff + 256, packed (code<<6)|len) */
    memset(ht->dc_lut, 0, sizeof(ht->dc_lut));
    ht->dc_lut[256] = (ht->ehufco[0] << 6) | ht->ehufsi[0];
    for (int diff = -255; diff <= 255; diff++) {
        if (diff == 0) continue;
        int av = diff < 0 ? -diff : diff;
        int nbits = fjpeg_nbits_nonzero((uint32_t)av);
        uint32_t extra = (uint32_t)(diff < 0 ? (diff - 1) : diff) & ((1u << nbits) - 1u);
        uint32_t hlen = ht->ehufsi[nbits];
        if (hlen > 0) {
            uint32_t combined = (ht->ehufco[nbits] << nbits) | extra;
            ht->dc_lut[diff + 256] = (combined << 6) | (hlen + (uint32_t)nbits);
        }
    }

    /* Populate value-major AC fast LUT: ((val + 64) << 4) | run, packed (code<<6)|len */
    memset(ht->ac_lut, 0, sizeof(ht->ac_lut));
    for (int run = 0; run < 16; run++) {
        for (int val = -64; val <= 63; val++) {
            if (val == 0) continue;
            int av = val < 0 ? -val : val;
            int nbits = fjpeg_nbits_nonzero((uint32_t)av);
            uint32_t extra = (uint32_t)(val < 0 ? (val - 1) : val) & ((1u << nbits) - 1u);
            int sym = (run << 4) | nbits;
            uint32_t hlen = ht->ehufsi[sym];
            if (hlen > 0) {
                uint32_t combined = (ht->ehufco[sym] << nbits) | extra;
                ht->ac_lut[((val + 64) << 4) | run] = (combined << 6) | (hlen + (uint32_t)nbits);
            }
        }
    }
}

/* IJG jpeg_gen_optimal_table algorithm (Annex K Section K.2)
 * Guarantees max code length <= 16 and avoids all-ones code via dummy symbol 256.
 *
 * Annex K's length-limiting step (Fig. K.3) is only valid when every code length is
 * <= 32. A deeper tree needs >= 33 used symbols whose counts grow roughly like the
 * Fibonacci numbers (~15M tokens in one table), which pixel content can produce.
 * IJG aborts in that case; here the histogram is flattened (halved, keeping every used
 * symbol non-zero) and the tree is rebuilt until it fits. This only changes the output
 * for inputs where libjpeg would refuse to encode.
 */
void fjpeg_gen_optimal_huff(fjpeg_huff_t *ht, const uint64_t freq_in[257]) {
    uint64_t base[257];
    memcpy(base, freq_in, sizeof(base));
    base[256] = 1; /* Reserve all-1s codepoint per JPEG spec */

    int codesize[257];
    int others[257];
    for (;;) {
        uint64_t freq[257];
        memcpy(freq, base, sizeof(freq));
        for (int i = 0; i < 257; i++) {
            codesize[i] = 0;
            others[i] = -1;
        }

        for (;;) {
            int c1 = -1, c2 = -1;
            uint64_t v1 = UINT64_MAX, v2 = UINT64_MAX;
            for (int i = 0; i <= 256; i++) {
                if (freq[i] && freq[i] <= v1) {
                    v1 = freq[i];
                    c1 = i;
                }
            }
            for (int i = 0; i <= 256; i++) {
                if (freq[i] && freq[i] <= v2 && i != c1) {
                    v2 = freq[i];
                    c2 = i;
                }
            }
            if (c2 < 0) break;

            freq[c1] += freq[c2];
            freq[c2] = 0;

            codesize[c1]++;
            while (others[c1] >= 0) {
                c1 = others[c1];
                codesize[c1]++;
            }
            others[c1] = c2;
            codesize[c2]++;
            while (others[c2] >= 0) {
                c2 = others[c2];
                codesize[c2]++;
            }
        }

        int max_cs = 0;
        for (int i = 0; i <= 256; i++) {
            if (codesize[i] > max_cs) max_cs = codesize[i];
        }
        if (max_cs <= 32) break;

        /* Too deep: halve every count (rounding up so used symbols stay used) and rebuild.
         * Each round shrinks the max/min count ratio; after at most 64 rounds all counts
         * are 1 and the tree is balanced (depth <= 9). */
        for (int i = 0; i < 256; i++) {
            if (base[i]) base[i] = (base[i] >> 1) + (base[i] & 1u);
        }
    }

    int bits_all[33];
    memset(bits_all, 0, sizeof(bits_all));
    for (int i = 0; i <= 256; i++) {
        if (codesize[i] > 0) bits_all[codesize[i]]++;
    }

    /* Limit code lengths to 16 bits (Annex K Fig K.3). With all lengths <= 32 the
     * deepest populated level always holds an even count and a shorter populated level
     * always exists; the `j > 0` bound is defensive only. */
    for (int i = 32; i > 16; i--) {
        while (bits_all[i] > 0) {
            int j = i - 2;
            while (j > 0 && bits_all[j] == 0) j--;
            if (j == 0) break;
            bits_all[i] -= 2;
            bits_all[i - 1]++;
            bits_all[j + 1] += 2;
            bits_all[j]--;
        }
    }
    int i = 16;
    while (i > 0 && bits_all[i] == 0) i--;
    if (i > 0) bits_all[i]--; /* Remove dummy symbol 256 */

    uint8_t bits[17];
    bits[0] = 0;
    for (int l = 1; l <= 16; l++) bits[l] = (uint8_t)bits_all[l];

    uint8_t huffval[256];
    int p = 0;
    for (int l = 1; l <= 32; l++) {
        for (int s = 0; s <= 255; s++) {
            if (codesize[s] == l) {
                huffval[p++] = (uint8_t)s;
            }
        }
    }

    fjpeg_build_huff_table(ht, bits, huffval);
}

/* ---------------- Context management ---------------- */

void fjpeg_default_params(fjpeg_params_t *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->quality = 85;
    p->subsamp = FJPEG_SUBSAMP_420;
    p->optimize_coding = 0;
    p->restart_in_rows = 0;
    p->threads = 1;
    p->isa = FJPEG_ISA_AUTO;
    p->pixfmt = FJPEG_PIXFMT_AUTO;
}

fjpeg_ctx_t *fjpeg_ctx_create(void) {
    fjpeg_ctx_t *ctx = NULL;
    if (posix_memalign((void **)&ctx, 64, sizeof(fjpeg_ctx_t)) != 0 || !ctx) return NULL;
    memset(ctx, 0, sizeof(fjpeg_ctx_t));
    /* 24 KB raw scratch: 12 KB active L1D window + 12 KB worst-case batch slack (pure leaf Huffman!) */
    ctx->raw_cap = 32768;
    if (posix_memalign((void **)&ctx->raw_buf, 64, ctx->raw_cap + 64) != 0) {
        free(ctx);
        return NULL;
    }
    ctx->cached_quality = -1;
    ctx->std_huff_init = 0;
    return ctx;
}

static void fjpeg_mt_pool_destroy(struct fjpeg_mt_pool *pool);

void fjpeg_ctx_destroy(fjpeg_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->mt_pool) fjpeg_mt_pool_destroy(ctx->mt_pool);
    free(ctx->raw_buf);
    free(ctx->tok_buf);
    free(ctx->edge_buf);
    free(ctx);
}

int fjpeg_ensure_tok_cap(fjpeg_ctx_t *ctx, size_t need) {
    if (ctx->tok_cap >= need) return 0;
    size_t ncap = ctx->tok_cap ? ctx->tok_cap : (1u << 20);
    while (ncap < need) ncap *= 2;
    fjpeg_tok_t *nb = (fjpeg_tok_t *)realloc(ctx->tok_buf, ncap * sizeof(fjpeg_tok_t));
    if (!nb) return -1;
    ctx->tok_buf = nb;
    ctx->tok_cap = ncap;
    return 0;
}

int fjpeg_scan_ensure_tok(fjpeg_scan_state_t *st, size_t need) {
    if (st->tok_cap >= need) return 0;
    size_t ncap = st->tok_cap ? st->tok_cap : (1u << 18);
    while (ncap < need) ncap *= 2;
    fjpeg_tok_t *nb = (fjpeg_tok_t *)realloc(st->tok_buf, ncap * sizeof(fjpeg_tok_t));
    if (!nb) return -1;
    st->tok_buf = nb;
    st->tok_cap = ncap;
    return 0;
}

size_t fjpeg_max_output_size(int width, int height, fjpeg_subsamp_t subsamp) {
    if (width <= 0 || width > FJPEG_MAX_DIMENSION ||
        height <= 0 || height > FJPEG_MAX_DIMENSION) {
        return 0;
    }
    if (subsamp < FJPEG_SUBSAMP_420 || subsamp > FJPEG_SUBSAMP_GRAY) {
        return 0;
    }
    /* Per 8x8 block, over MCU-padded dimensions:
     *   - Unstuffed Huffman data is energy-limited. The FDCT is orthonormal, so the
     *     squared AC coefficients of one block sum to at most 64 * 128^2 = 2^20; the
     *     costliest mix that fits is 63 size-8 coefficients (Annex K: 10-bit code +
     *     8 extra bits) plus a 20-bit DC, about 145 bytes. Quantisers are >= 1 and
     *     optimal tables never cost more than the Annex K ones for the same data.
     *   - 0xFF byte stuffing can add up to one byte per output byte.
     * 192 bytes/block (3 bytes per pixel per component) covers the energy limit plus a
     * 32% stuffing allowance; measured worst cases (noise, hill-climbed tiles) stay
     * below 2 bytes per pixel per component. Content that defeats this still fails
     * safely with -4. */
    int mcu_w, mcu_h, blocks_per_mcu;
    switch (subsamp) {
        case FJPEG_SUBSAMP_420: mcu_w = 16; mcu_h = 16; blocks_per_mcu = 6; break;
        case FJPEG_SUBSAMP_422: mcu_w = 16; mcu_h = 8;  blocks_per_mcu = 4; break;
        case FJPEG_SUBSAMP_444: mcu_w = 8;  mcu_h = 8;  blocks_per_mcu = 3; break;
        default:                mcu_w = 8;  mcu_h = 8;  blocks_per_mcu = 1; break;
    }
    size_t mcus_x = ((size_t)width + (size_t)mcu_w - 1u) / (size_t)mcu_w;
    size_t mcus_y = ((size_t)height + (size_t)mcu_h - 1u) / (size_t)mcu_h;
    size_t blocks = mcus_x * mcus_y * (size_t)blocks_per_mcu; /* <= 4096*8192*6, fits 32-bit */
    const size_t bytes_per_block = 192u;
    if (blocks > (SIZE_MAX - 65536u) / bytes_per_block) return 0;
    return blocks * bytes_per_block + 65536u;
}

void fjpeg_get_last_profile(const fjpeg_ctx_t *ctx, fjpeg_profile_t *prof) {
    if (ctx && prof) *prof = ctx->last_prof;
}

/* ---------------- JPEG Marker / Header Writers (IJG exact order) ---------------- */

static uint8_t *put_be16(uint8_t *p, uint16_t v) {
    *p++ = (uint8_t)(v >> 8);
    *p++ = (uint8_t)(v & 0xFF);
    return p;
}

static uint8_t *write_app0_jfif(uint8_t *p) {
    static const uint8_t jfif[18] = {
        0xFF, 0xE0, 0x00, 0x10,
        'J', 'F', 'I', 'F', 0x00,
        1, 1, /* version 1.01 */
        0,    /* density units = 0 */
        0, 1, /* Xdensity = 1 */
        0, 1, /* Ydensity = 1 */
        0, 0  /* thumbnail 0x0 */
    };
    memcpy(p, jfif, sizeof(jfif));
    return p + sizeof(jfif);
}

static uint8_t *write_custom_marker(uint8_t *p, const fjpeg_marker_t *mk) {
    *p++ = 0xFF;
    *p++ = mk->marker;
    p = put_be16(p, (uint16_t)(mk->length + 2u));
    if (mk->length > 0) {
        memcpy(p, mk->data, mk->length);
        p += mk->length;
    }
    return p;
}

static uint8_t *write_dqt(uint8_t *p, int tbl_id, const fjpeg_quant_t *qt) {
    *p++ = 0xFF; *p++ = 0xDB;
    p = put_be16(p, 67);
    *p++ = (uint8_t)tbl_id; /* 8-bit precision (0 << 4) | tbl_id */
    for (int k = 0; k < 64; k++) {
        *p++ = (uint8_t)qt->qval_zz[k];
    }
    return p;
}

static uint8_t *write_sof0(uint8_t *p, int width, int height, fjpeg_subsamp_t subsamp) {
    int ncomp = (subsamp == FJPEG_SUBSAMP_GRAY) ? 1 : 3;
    *p++ = 0xFF; *p++ = 0xC0;
    p = put_be16(p, (uint16_t)(8 + 3 * ncomp));
    *p++ = 8; /* precision */
    p = put_be16(p, (uint16_t)height);
    p = put_be16(p, (uint16_t)width);
    *p++ = (uint8_t)ncomp;
    if (ncomp == 1) {
        *p++ = 1; *p++ = 0x11; *p++ = 0;
    } else {
        uint8_t y_hv = (subsamp == FJPEG_SUBSAMP_420) ? 0x22 :
                       (subsamp == FJPEG_SUBSAMP_422) ? 0x21 : 0x11;
        *p++ = 1; *p++ = y_hv; *p++ = 0;
        *p++ = 2; *p++ = 0x11; *p++ = 1;
        *p++ = 3; *p++ = 0x11; *p++ = 1;
    }
    return p;
}

static uint8_t *write_dri(uint8_t *p, uint16_t restart_interval) {
    *p++ = 0xFF; *p++ = 0xDD;
    p = put_be16(p, 4);
    p = put_be16(p, restart_interval);
    return p;
}

static uint8_t *write_dht(uint8_t *p, int tc_th, const fjpeg_huff_t *ht) {
    *p++ = 0xFF; *p++ = 0xC4;
    p = put_be16(p, (uint16_t)(2 + 1 + 16 + ht->num_syms));
    *p++ = (uint8_t)tc_th;
    memcpy(p, ht->bits + 1, 16);
    p += 16;
    if (ht->num_syms > 0) {
        memcpy(p, ht->huffval, (size_t)ht->num_syms);
        p += ht->num_syms;
    }
    return p;
}

static uint8_t *write_sos(uint8_t *p, fjpeg_subsamp_t subsamp) {
    int ncomp = (subsamp == FJPEG_SUBSAMP_GRAY) ? 1 : 3;
    *p++ = 0xFF; *p++ = 0xDA;
    p = put_be16(p, (uint16_t)(6 + 2 * ncomp));
    *p++ = (uint8_t)ncomp;
    if (ncomp == 1) {
        *p++ = 1; *p++ = 0x00;
    } else {
        *p++ = 1; *p++ = 0x00;
        *p++ = 2; *p++ = 0x11;
        *p++ = 3; *p++ = 0x11;
    }
    *p++ = 0;    /* Ss */
    *p++ = 63;   /* Se */
    *p++ = 0;    /* Ah/Al */
    return p;
}

/* ---------------- Scalar Reference Backend (100% Bit-Exact Oracle) ---------------- */

#define DESCALE_SCALAR(x, n) (((x) + (1 << ((n) - 1))) >> (n))

static void fdct_islow_quant_zz_scalar(
    const int16_t in[64],
    const fjpeg_quant_t *qt,
    int16_t zz_out[64],
    uint64_t *nzmask_out)
{
    int32_t ws[64];

    /* Pass 1: rows */
    for (int r = 0; r < 8; r++) {
        const int16_t *row = in + r * 8;
        int32_t tmp0 = row[0] + row[7];
        int32_t tmp7 = row[0] - row[7];
        int32_t tmp1 = row[1] + row[6];
        int32_t tmp6 = row[1] - row[6];
        int32_t tmp2 = row[2] + row[5];
        int32_t tmp5 = row[2] - row[5];
        int32_t tmp3 = row[3] + row[4];
        int32_t tmp4 = row[3] - row[4];

        int32_t tmp10 = tmp0 + tmp3;
        int32_t tmp13 = tmp0 - tmp3;
        int32_t tmp11 = tmp1 + tmp2;
        int32_t tmp12 = tmp1 - tmp2;

        ws[r * 8 + 0] = (tmp10 + tmp11) << 2;
        ws[r * 8 + 4] = (tmp10 - tmp11) << 2;

        int32_t z1 = (tmp12 + tmp13) * 4433;
        ws[r * 8 + 2] = DESCALE_SCALAR(z1 + tmp13 * 6270, 11);
        ws[r * 8 + 6] = DESCALE_SCALAR(z1 + tmp12 * (-15137), 11);

        int32_t z1o = tmp4 + tmp7;
        int32_t z2o = tmp5 + tmp6;
        int32_t z3o = tmp4 + tmp6;
        int32_t z4o = tmp5 + tmp7;
        int32_t z5o = (z3o + z4o) * 9633;

        tmp4 *= 2446;
        tmp5 *= 16819;
        tmp6 *= 25172;
        tmp7 *= 12299;
        z1o  *= -7373;
        z2o  *= -20995;
        z3o  *= -16069;
        z4o  *= -3196;

        z3o += z5o;
        z4o += z5o;

        ws[r * 8 + 7] = DESCALE_SCALAR(tmp4 + z1o + z3o, 11);
        ws[r * 8 + 5] = DESCALE_SCALAR(tmp5 + z2o + z4o, 11);
        ws[r * 8 + 3] = DESCALE_SCALAR(tmp6 + z2o + z3o, 11);
        ws[r * 8 + 1] = DESCALE_SCALAR(tmp7 + z1o + z4o, 11);
    }

    /* Pass 2: columns + quantize + zigzag */
    int16_t nat[64];
    for (int c = 0; c < 8; c++) {
        int32_t tmp0 = ws[0 * 8 + c] + ws[7 * 8 + c];
        int32_t tmp7 = ws[0 * 8 + c] - ws[7 * 8 + c];
        int32_t tmp1 = ws[1 * 8 + c] + ws[6 * 8 + c];
        int32_t tmp6 = ws[1 * 8 + c] - ws[6 * 8 + c];
        int32_t tmp2 = ws[2 * 8 + c] + ws[5 * 8 + c];
        int32_t tmp5 = ws[2 * 8 + c] - ws[5 * 8 + c];
        int32_t tmp3 = ws[3 * 8 + c] + ws[4 * 8 + c];
        int32_t tmp4 = ws[3 * 8 + c] - ws[4 * 8 + c];

        int32_t tmp10 = tmp0 + tmp3;
        int32_t tmp13 = tmp0 - tmp3;
        int32_t tmp11 = tmp1 + tmp2;
        int32_t tmp12 = tmp1 - tmp2;

        nat[0 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp10 + tmp11, 2);
        nat[4 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp10 - tmp11, 2);

        int32_t z1 = (tmp12 + tmp13) * 4433;
        nat[2 * 8 + c] = (int16_t)DESCALE_SCALAR(z1 + tmp13 * 6270, 15);
        nat[6 * 8 + c] = (int16_t)DESCALE_SCALAR(z1 + tmp12 * (-15137), 15);

        int32_t z1o = tmp4 + tmp7;
        int32_t z2o = tmp5 + tmp6;
        int32_t z3o = tmp4 + tmp6;
        int32_t z4o = tmp5 + tmp7;
        int32_t z5o = (z3o + z4o) * 9633;

        tmp4 *= 2446;
        tmp5 *= 16819;
        tmp6 *= 25172;
        tmp7 *= 12299;
        z1o  *= -7373;
        z2o  *= -20995;
        z3o  *= -16069;
        z4o  *= -3196;

        z3o += z5o;
        z4o += z5o;

        nat[7 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp4 + z1o + z3o, 15);
        nat[5 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp5 + z2o + z4o, 15);
        nat[3 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp6 + z2o + z3o, 15);
        nat[1 * 8 + c] = (int16_t)DESCALE_SCALAR(tmp7 + z1o + z4o, 15);
    }

    uint64_t nz = 0;
    for (int k = 0; k < 64; k++) {
        int ni = fjpeg_zigzag_to_natural[k];
        int32_t v = nat[ni];
        int32_t d = (int32_t)qt->qval[ni] << 3;
        int32_t q;
        if (v < 0) {
            int32_t av = -v + (d >> 1);
            q = (av >= d) ? -(av / d) : 0;
        } else {
            int32_t av = v + (d >> 1);
            q = (av >= d) ? (av / d) : 0;
        }
        zz_out[k] = (int16_t)q;
        if (k > 0 && q != 0) nz |= (1ULL << k);
    }
    *nzmask_out = nz;
}

static inline void rgb_to_ycc_pixel(uint8_t r, uint8_t g, uint8_t b,
                                    int16_t *y_s16, int16_t *cb_s16, int16_t *cr_s16) {
    int32_t ri = r, gi = g, bi = b;
    *y_s16  = (int16_t)((( 19595 * ri + 38470 * gi +  7471 * bi + 32768) >> 16) - 128);
    *cb_s16 = (int16_t)(((-11059 * ri - 21709 * gi + 32768 * bi + 32767) >> 16));
    *cr_s16 = (int16_t)((( 32768 * ri - 27439 * gi -  5329 * bi + 32767) >> 16));
}

static inline void emit_or_record_block(
    fjpeg_scan_state_t *st,
    const int16_t zz[64],
    uint64_t nzmask,
    int *last_dc,
    int is_chroma,
    fjpeg_tok_t **tok_ptr)
{
    if (!st->optimize_coding) {
        const fjpeg_huff_t *hdc = is_chroma ? &st->ctx->h_dc_chroma : &st->ctx->h_dc_luma;
        const fjpeg_huff_t *hac = is_chroma ? &st->ctx->h_ac_chroma : &st->ctx->h_ac_luma;
        fjpeg_huff_encode_block(st->bw, zz, nzmask, last_dc, hdc, hac);
    } else {
        uint64_t *fdc = is_chroma ? st->freq_dc_c : st->freq_dc_y;
        uint64_t *fac = is_chroma ? st->freq_ac_c : st->freq_ac_y;
        *tok_ptr = fjpeg_record_block_tokens(*tok_ptr, zz, nzmask, last_dc, is_chroma, fdc, fac);
    }
}

void fjpeg_encode_scan_scalar(fjpeg_scan_state_t *st) {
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

    int16_t y_blk[4][64];
    int16_t cb_blk[64], cr_blk[64];
    int16_t zz[64];
    uint64_t nz;

    for (int my = row_start; my < row_end; my++) {
        if (st->optimize_coding) {
            size_t used = (size_t)(tok_ptr - st->tok_buf);
            /* Worst case per MCU row: mcus_x * (6 blocks * 65 tokens + 1 restart) */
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
        for (int mx = 0; mx < mcus_x; mx++) {
            const int base_x = mx * mcu_w;
            if (ss == FJPEG_SUBSAMP_GRAY) {
                for (int r = 0; r < 8; r++) {
                    int sy = base_y + r; if (sy >= h) sy = h - 1;
                    const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
                    for (int c = 0; c < 8; c++) {
                        int sx = base_x + c; if (sx >= w) sx = w - 1;
                        y_blk[0][r * 8 + c] = (int16_t)((int)row[sx] - 128);
                    }
                }
                fdct_islow_quant_zz_scalar(y_blk[0], ql, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_y, 0, &tok_ptr);
            } else if (ss == FJPEG_SUBSAMP_444) {
                for (int r = 0; r < 8; r++) {
                    int sy = base_y + r; if (sy >= h) sy = h - 1;
                    const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
                    for (int c = 0; c < 8; c++) {
                        int sx = base_x + c; if (sx >= w) sx = w - 1;
                        uint8_t pr, pg, pb;
                        fjpeg_load_rgb_px(row, sx, pixfmt, &pr, &pg, &pb);
                        rgb_to_ycc_pixel(pr, pg, pb,
                                         &y_blk[0][r * 8 + c], &cb_blk[r * 8 + c], &cr_blk[r * 8 + c]);
                    }
                }
                fdct_islow_quant_zz_scalar(y_blk[0], ql, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_y, 0, &tok_ptr);
                fdct_islow_quant_zz_scalar(cb_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cb, 1, &tok_ptr);
                fdct_islow_quant_zz_scalar(cr_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cr, 1, &tok_ptr);
            } else if (ss == FJPEG_SUBSAMP_422) {
                for (int r = 0; r < 8; r++) {
                    int sy = base_y + r; if (sy >= h) sy = h - 1;
                    const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
                    for (int c = 0; c < 8; c++) {
                        int sx0 = base_x + 2 * c;     if (sx0 >= w) sx0 = w - 1;
                        int sx1 = base_x + 2 * c + 1; if (sx1 >= w) sx1 = w - 1;
                        int16_t y0, cb0, cr0, y1, cb1, cr1;
                        uint8_t r0, g0, b0, r1, g1, b1;
                        fjpeg_load_rgb_px(row, sx0, pixfmt, &r0, &g0, &b0);
                        fjpeg_load_rgb_px(row, sx1, pixfmt, &r1, &g1, &b1);
                        rgb_to_ycc_pixel(r0, g0, b0, &y0, &cb0, &cr0);
                        rgb_to_ycc_pixel(r1, g1, b1, &y1, &cb1, &cr1);
                        int bx = 2 * c;
                        if (bx < 8) {
                            y_blk[0][r * 8 + bx]     = y0;
                            y_blk[0][r * 8 + bx + 1] = y1;
                        } else {
                            y_blk[1][r * 8 + bx - 8]     = y0;
                            y_blk[1][r * 8 + bx - 8 + 1] = y1;
                        }
                        int bias = c & 1; /* alternating 0, 1 matching libjpeg h2v1_downsample */
                        cb_blk[r * 8 + c] = (int16_t)((cb0 + cb1 + bias) >> 1);
                        cr_blk[r * 8 + c] = (int16_t)((cr0 + cr1 + bias) >> 1);
                    }
                }
                int y_wblocks = (w + 7) >> 3;
                fdct_islow_quant_zz_scalar(y_blk[0], ql, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_y, 0, &tok_ptr);
                if (mx * 2 + 1 >= y_wblocks) {
                    zz[0] = (int16_t)last_dc_y;
                    emit_or_record_block(st, zz, 0ULL, &last_dc_y, 0, &tok_ptr);
                } else {
                    fdct_islow_quant_zz_scalar(y_blk[1], ql, zz, &nz);
                    emit_or_record_block(st, zz, nz, &last_dc_y, 0, &tok_ptr);
                }
                fdct_islow_quant_zz_scalar(cb_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cb, 1, &tok_ptr);
                fdct_islow_quant_zz_scalar(cr_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cr, 1, &tok_ptr);
            } else { /* FJPEG_SUBSAMP_420 */
                int valid_y = h - base_y;
                if (valid_y > 16) valid_y = 16;
                int valid_c = (valid_y + 1) >> 1; /* 1..8 downsampled chroma rows */
                for (int r = 0; r < 8; r++) {
                    int sy0 = base_y + 2 * r;     if (sy0 >= h) sy0 = h - 1;
                    int sy1 = base_y + 2 * r + 1; if (sy1 >= h) sy1 = h - 1;
                    const uint8_t *row0 = st->src + (size_t)sy0 * (size_t)stride;
                    const uint8_t *row1 = st->src + (size_t)sy1 * (size_t)stride;
                    int y_bi = (r < 4) ? 0 : 2;
                    int y_r0 = (2 * r) & 7;
                    int y_r1 = y_r0 + 1;
                    for (int c = 0; c < 8; c++) {
                        int sx0 = base_x + 2 * c;     if (sx0 >= w) sx0 = w - 1;
                        int sx1 = base_x + 2 * c + 1; if (sx1 >= w) sx1 = w - 1;
                        int16_t y00, cb00, cr00, y01, cb01, cr01;
                        int16_t y10, cb10, cr10, y11, cb11, cr11;
                        uint8_t r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
                        fjpeg_load_rgb_px(row0, sx0, pixfmt, &r00, &g00, &b00);
                        fjpeg_load_rgb_px(row0, sx1, pixfmt, &r01, &g01, &b01);
                        fjpeg_load_rgb_px(row1, sx0, pixfmt, &r10, &g10, &b10);
                        fjpeg_load_rgb_px(row1, sx1, pixfmt, &r11, &g11, &b11);
                        rgb_to_ycc_pixel(r00, g00, b00, &y00, &cb00, &cr00);
                        rgb_to_ycc_pixel(r01, g01, b01, &y01, &cb01, &cr01);
                        rgb_to_ycc_pixel(r10, g10, b10, &y10, &cb10, &cr10);
                        rgb_to_ycc_pixel(r11, g11, b11, &y11, &cb11, &cr11);
                        int bx = 2 * c;
                        int bi = y_bi + (bx >= 8 ? 1 : 0);
                        int bc = bx & 7;
                        y_blk[bi][y_r0 * 8 + bc]     = y00;
                        y_blk[bi][y_r0 * 8 + bc + 1] = y01;
                        y_blk[bi][y_r1 * 8 + bc]     = y10;
                        y_blk[bi][y_r1 * 8 + bc + 1] = y11;
                        if (r < valid_c) {
                            int bias = 1 + (c & 1); /* alternating 1, 2 matching libjpeg h2v2_downsample */
                            cb_blk[r * 8 + c] = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                            cr_blk[r * 8 + c] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                        } else {
                            cb_blk[r * 8 + c] = cb_blk[(valid_c - 1) * 8 + c];
                            cr_blk[r * 8 + c] = cr_blk[(valid_c - 1) * 8 + c];
                        }
                    }
                }
                int y_wblocks = (w + 7) >> 3;
                int y_hblocks = (h + 7) >> 3;
                for (int b = 0; b < 4; b++) {
                    int bx = mx * 2 + (b & 1);
                    int by = my * 2 + (b >> 1);
                    if (bx >= y_wblocks || by >= y_hblocks) {
                        /* Dummy block outside image blocks: match libjpeg jccoefct (zero AC, DC = last_dc_y) */
                        zz[0] = (int16_t)last_dc_y;
                        emit_or_record_block(st, zz, 0ULL, &last_dc_y, 0, &tok_ptr);
                    } else {
                        fdct_islow_quant_zz_scalar(y_blk[b], ql, zz, &nz);
                        emit_or_record_block(st, zz, nz, &last_dc_y, 0, &tok_ptr);
                    }
                }
                fdct_islow_quant_zz_scalar(cb_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cb, 1, &tok_ptr);
                fdct_islow_quant_zz_scalar(cr_blk, qc, zz, &nz);
                emit_or_record_block(st, zz, nz, &last_dc_cr, 1, &tok_ptr);
            }

            cur_mcu++;
            if (FJPEG_UNLIKELY(rst_mcu_interval > 0)) {
                if (--rst_mcu_rem == 0) {
                    rst_mcu_rem = rst_mcu_interval;
                    if (cur_mcu < total_mcus) {
                        last_dc_y = 0;
                        last_dc_cb = 0;
                        last_dc_cr = 0;
                        if (!st->optimize_coding) {
                            fjpeg_bw_emit_restart(st->bw, rst_num);
                        } else {
                            *tok_ptr++ = FJPEG_TOK_MAKE_RST(rst_num);
                        }
                        rst_num = (rst_num + 1) & 7;
                    }
                }
            }
        }

        /* Restart marker at end of MCU row if enabled and not final MCU row */
        if (rst_rows > 0 && my + 1 < mcus_y) {
            if (--rst_countdown == 0) {
                rst_countdown = rst_rows;
                last_dc_y = 0;
                last_dc_cb = 0;
                last_dc_cr = 0;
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

/* ---------------- Hybrid Atomic Spin-Wait Worker Pool & MT Optimal Huffman ---------------- */

#define FJPEG_MAX_MT_THREADS 64
#define FJPEG_SPIN_ITERS     64

typedef enum {
    MT_JOB_SCAN_DIRECT     = 0,
    MT_JOB_SCAN_DIRECT_RAW = 1,
    MT_JOB_OPT_PASS1       = 2,
    MT_JOB_OPT_PASS2       = 3,
    MT_JOB_OPT_PASS2_RAW   = 4
} fjpeg_mt_job_t;

static void run_scan_isa(fjpeg_isa_t isa, fjpeg_scan_state_t *st) {
    switch (isa) {
#if defined(__aarch64__) || defined(_M_ARM64)
        case FJPEG_ISA_NEON:
            fjpeg_encode_scan_neon(st);
            break;
#endif
#if defined(__x86_64__) || defined(_M_X64)
        case FJPEG_ISA_AVX512:
            fjpeg_encode_scan_avx512(st);
            break;
        case FJPEG_ISA_AVX2:
            fjpeg_encode_scan_avx2(st);
            break;
#endif
        default:
            fjpeg_encode_scan_scalar(st);
            break;
    }
}

typedef struct fjpeg_mt_worker {
    pthread_t th;
    struct fjpeg_mt_pool *pool;
    int tid;
    uint64_t init_gen;
    uint8_t *raw_buf;
    size_t raw_cap;
    uint8_t *out_buf;
    size_t out_cap;
    fjpeg_tok_t *tok_buf;
    size_t tok_cap;
    fjpeg_bitwriter_t bw;
    fjpeg_scan_state_t st;
    /* Saved first MCU of slice for zero-DRI (rst=0) single-pass parallel stitch */
    int16_t first_zz[6][64];
    uint64_t first_nz[6];
    uint8_t first_cid[6];
    int first_nb;
    size_t skip_bits;
} fjpeg_mt_worker_t;

typedef struct fjpeg_mt_pool {
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int n_bg;
    int active_threads;
    fjpeg_isa_t isa;
    fjpeg_mt_job_t job_mode;
    const fjpeg_huff_t *opt_dc_y;
    const fjpeg_huff_t *opt_ac_y;
    const fjpeg_huff_t *opt_dc_c;
    const fjpeg_huff_t *opt_ac_c;
    FJPEG_ALIGN(64) _Atomic uint64_t gen;
    FJPEG_ALIGN(64) _Atomic int done_count;
    FJPEG_ALIGN(64) _Atomic int sleeping;
    FJPEG_ALIGN(64) _Atomic int caller_sleeping;
    FJPEG_ALIGN(64) _Atomic int shutdown;
    fjpeg_mt_worker_t workers[FJPEG_MAX_MT_THREADS];
} fjpeg_mt_pool_t;

static void quant_first_mcu_and_measure(fjpeg_mt_worker_t *w) {
    const fjpeg_scan_state_t *st = &w->st;
    const fjpeg_ctx_t *ctx = st->ctx;
    const int width = st->width, height = st->height, stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_pixfmt_t pixfmt = st->pixfmt;
    const fjpeg_quant_t *ql = &ctx->q_luma;
    const fjpeg_quant_t *qc = &ctx->q_chroma;
    const int my = st->row_start;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int base_y = my * mcu_h;

    int16_t y_blk[4][64];
    int16_t cb_blk[64], cr_blk[64];
    int nb = 0;

    if (ss == FJPEG_SUBSAMP_GRAY) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= height) sy = height - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = c; if (sx >= width) sx = width - 1;
                y_blk[0][r * 8 + c] = (int16_t)((int)row[sx] - 128);
            }
        }
        fdct_islow_quant_zz_scalar(y_blk[0], ql, w->first_zz[0], &w->first_nz[0]);
        w->first_cid[0] = 0;
        nb = 1;
    } else if (ss == FJPEG_SUBSAMP_444) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= height) sy = height - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = c; if (sx >= width) sx = width - 1;
                uint8_t pr, pg, pb;
                fjpeg_load_rgb_px(row, sx, pixfmt, &pr, &pg, &pb);
                rgb_to_ycc_pixel(pr, pg, pb,
                                 &y_blk[0][r * 8 + c], &cb_blk[r * 8 + c], &cr_blk[r * 8 + c]);
            }
        }
        fdct_islow_quant_zz_scalar(y_blk[0], ql, w->first_zz[0], &w->first_nz[0]);
        fdct_islow_quant_zz_scalar(cb_blk,   qc, w->first_zz[1], &w->first_nz[1]);
        fdct_islow_quant_zz_scalar(cr_blk,   qc, w->first_zz[2], &w->first_nz[2]);
        w->first_cid[0] = 0; w->first_cid[1] = 1; w->first_cid[2] = 2;
        nb = 3;
    } else if (ss == FJPEG_SUBSAMP_422) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= height) sy = height - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx0 = 2 * c;     if (sx0 >= width) sx0 = width - 1;
                int sx1 = 2 * c + 1; if (sx1 >= width) sx1 = width - 1;
                int16_t y0, cb0, cr0, y1, cb1, cr1;
                uint8_t r0, g0, b0, r1, g1, b1;
                fjpeg_load_rgb_px(row, sx0, pixfmt, &r0, &g0, &b0);
                fjpeg_load_rgb_px(row, sx1, pixfmt, &r1, &g1, &b1);
                rgb_to_ycc_pixel(r0, g0, b0, &y0, &cb0, &cr0);
                rgb_to_ycc_pixel(r1, g1, b1, &y1, &cb1, &cr1);
                int bx = 2 * c;
                if (bx < 8) {
                    y_blk[0][r * 8 + bx]     = y0;
                    y_blk[0][r * 8 + bx + 1] = y1;
                } else {
                    y_blk[1][r * 8 + bx - 8]     = y0;
                    y_blk[1][r * 8 + bx - 8 + 1] = y1;
                }
                int bias = c & 1;
                cb_blk[r * 8 + c] = (int16_t)((cb0 + cb1 + bias) >> 1);
                cr_blk[r * 8 + c] = (int16_t)((cr0 + cr1 + bias) >> 1);
            }
        }
        int y_wblocks = (width + 7) >> 3;
        fdct_islow_quant_zz_scalar(y_blk[0], ql, w->first_zz[0], &w->first_nz[0]);
        if (1 >= y_wblocks) {
            w->first_zz[1][0] = w->first_zz[0][0];
            w->first_nz[1] = 0ULL;
        } else {
            fdct_islow_quant_zz_scalar(y_blk[1], ql, w->first_zz[1], &w->first_nz[1]);
        }
        fdct_islow_quant_zz_scalar(cb_blk, qc, w->first_zz[2], &w->first_nz[2]);
        fdct_islow_quant_zz_scalar(cr_blk, qc, w->first_zz[3], &w->first_nz[3]);
        w->first_cid[0] = 0; w->first_cid[1] = 0; w->first_cid[2] = 1; w->first_cid[3] = 2;
        nb = 4;
    } else { /* 4:2:0 */
        int valid_y = height - base_y;
        if (valid_y > 16) valid_y = 16;
        int valid_c = (valid_y + 1) >> 1;
        for (int r = 0; r < 8; r++) {
            int sy0 = base_y + 2 * r;     if (sy0 >= height) sy0 = height - 1;
            int sy1 = base_y + 2 * r + 1; if (sy1 >= height) sy1 = height - 1;
            const uint8_t *row0 = st->src + (size_t)sy0 * (size_t)stride;
            const uint8_t *row1 = st->src + (size_t)sy1 * (size_t)stride;
            int y_bi = (r < 4) ? 0 : 2;
            int y_r0 = (2 * r) & 7;
            int y_r1 = y_r0 + 1;
            for (int c = 0; c < 8; c++) {
                int sx0 = 2 * c;     if (sx0 >= width) sx0 = width - 1;
                int sx1 = 2 * c + 1; if (sx1 >= width) sx1 = width - 1;
                int16_t y00, cb00, cr00, y01, cb01, cr01;
                int16_t y10, cb10, cr10, y11, cb11, cr11;
                uint8_t r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
                fjpeg_load_rgb_px(row0, sx0, pixfmt, &r00, &g00, &b00);
                fjpeg_load_rgb_px(row0, sx1, pixfmt, &r01, &g01, &b01);
                fjpeg_load_rgb_px(row1, sx0, pixfmt, &r10, &g10, &b10);
                fjpeg_load_rgb_px(row1, sx1, pixfmt, &r11, &g11, &b11);
                rgb_to_ycc_pixel(r00, g00, b00, &y00, &cb00, &cr00);
                rgb_to_ycc_pixel(r01, g01, b01, &y01, &cb01, &cr01);
                rgb_to_ycc_pixel(r10, g10, b10, &y10, &cb10, &cr10);
                rgb_to_ycc_pixel(r11, g11, b11, &y11, &cb11, &cr11);
                int bx = 2 * c;
                int bi = y_bi + (bx >= 8 ? 1 : 0);
                int bc = bx & 7;
                y_blk[bi][y_r0 * 8 + bc]     = y00;
                y_blk[bi][y_r0 * 8 + bc + 1] = y01;
                y_blk[bi][y_r1 * 8 + bc]     = y10;
                y_blk[bi][y_r1 * 8 + bc + 1] = y11;
                if (r < valid_c) {
                    int bias = 1 + (c & 1);
                    cb_blk[r * 8 + c] = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                    cr_blk[r * 8 + c] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                } else {
                    cb_blk[r * 8 + c] = cb_blk[(valid_c - 1) * 8 + c];
                    cr_blk[r * 8 + c] = cr_blk[(valid_c - 1) * 8 + c];
                }
            }
        }
        int y_wblocks = (width + 7) >> 3;
        int y_hblocks = (height + 7) >> 3;
        int cur_y_dc = 0;
        for (int b = 0; b < 4; b++) {
            int bx = (b & 1);
            int by = my * 2 + (b >> 1);
            if (bx >= y_wblocks || by >= y_hblocks) {
                w->first_zz[b][0] = (int16_t)cur_y_dc;
                w->first_nz[b] = 0ULL;
            } else {
                fdct_islow_quant_zz_scalar(y_blk[b], ql, w->first_zz[b], &w->first_nz[b]);
                cur_y_dc = w->first_zz[b][0];
            }
            w->first_cid[b] = 0;
        }
        fdct_islow_quant_zz_scalar(cb_blk, qc, w->first_zz[4], &w->first_nz[4]);
        fdct_islow_quant_zz_scalar(cr_blk, qc, w->first_zz[5], &w->first_nz[5]);
        w->first_cid[4] = 1; w->first_cid[5] = 2;
        nb = 6;
    }
    w->first_nb = nb;

    /* Measure exact bit length of MCU 0 when encoded starting from last_dc = {0, 0, 0} */
    uint8_t dummy_raw[1536];
    fjpeg_bitwriter_t dbw;
    dbw.bitbuf = 0;
    dbw.bits = 0;
    dbw.raw_base = dummy_raw;
    dbw.raw_ptr = dummy_raw;
    dbw.raw_flush_limit = dummy_raw + sizeof(dummy_raw) - 64;
    dbw.out_ptr = NULL;
    dbw.out_end = NULL;
    dbw.overflow = 0;
    dbw.isa = FJPEG_ISA_SCALAR;
    int zdc[3] = { 0, 0, 0 };
    for (int b = 0; b < nb; b++) {
        int cid = w->first_cid[b];
        const fjpeg_huff_t *hdc = cid ? &ctx->h_dc_chroma : &ctx->h_dc_luma;
        const fjpeg_huff_t *hac = cid ? &ctx->h_ac_chroma : &ctx->h_ac_luma;
        fjpeg_huff_encode_block(&dbw, w->first_zz[b], w->first_nz[b], &zdc[cid], hdc, hac);
    }
    w->skip_bits = (size_t)(dbw.raw_ptr - dummy_raw) * 8u + (size_t)dbw.bits;
}

static void *mt_worker_main(void *arg) {
    fjpeg_mt_worker_t *w = (fjpeg_mt_worker_t *)arg;
    fjpeg_mt_pool_t *pool = w->pool;
    uint64_t seen_gen = w->init_gen;
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    for (;;) {
        int woke = 0;
        for (int spin = 0; spin < FJPEG_SPIN_ITERS; spin++) {
            if (atomic_load_explicit(&pool->gen, memory_order_acquire) != seen_gen) {
                woke = 1;
                break;
            }
            if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) return NULL;
            FJPEG_CPU_PAUSE();
        }
        if (!woke) {
            pthread_mutex_lock(&pool->mu);
            atomic_fetch_add_explicit(&pool->sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&pool->gen, memory_order_seq_cst) == seen_gen &&
                   !atomic_load_explicit(&pool->shutdown, memory_order_seq_cst)) {
                pthread_cond_wait(&pool->cv_start, &pool->mu);
            }
            atomic_fetch_sub_explicit(&pool->sleeping, 1, memory_order_relaxed);
            pthread_mutex_unlock(&pool->mu);
            if (atomic_load_explicit(&pool->shutdown, memory_order_acquire)) return NULL;
        }
        seen_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);

        if (w->tid < pool->active_threads) {
            fjpeg_mt_job_t mode = pool->job_mode;
            if (mode == MT_JOB_SCAN_DIRECT) {
                run_scan_isa(pool->isa, &w->st);
                fjpeg_bw_pad_and_flush(&w->bw);
            } else if (mode == MT_JOB_SCAN_DIRECT_RAW) {
                quant_first_mcu_and_measure(w);
                run_scan_isa(pool->isa, &w->st);
                fjpeg_bw_flush_complete_bytes(&w->bw);
            } else if (mode == MT_JOB_OPT_PASS1) {
                run_scan_isa(pool->isa, &w->st);
                w->tok_buf = w->st.tok_buf;
                w->tok_cap = w->st.tok_cap;
            } else if (mode == MT_JOB_OPT_PASS2) {
                fjpeg_huff_emit_tokens(&w->bw, w->st.tok_buf, w->st.n_toks,
                                       pool->opt_dc_y, pool->opt_ac_y,
                                       pool->opt_dc_c, pool->opt_ac_c);
                fjpeg_bw_pad_and_flush(&w->bw);
            } else { /* MT_JOB_OPT_PASS2_RAW: unstuffed raw slice for rst=0 parallel Pass 2 */
                fjpeg_huff_emit_tokens(&w->bw, w->st.tok_buf, w->st.n_toks,
                                       pool->opt_dc_y, pool->opt_ac_y,
                                       pool->opt_dc_c, pool->opt_ac_c);
                fjpeg_bw_flush_complete_bytes(&w->bw);
            }
        }

        int prev = atomic_fetch_add_explicit(&pool->done_count, 1, memory_order_seq_cst);
        if (prev + 1 == pool->n_bg &&
            atomic_load_explicit(&pool->caller_sleeping, memory_order_seq_cst) > 0) {
            pthread_mutex_lock(&pool->mu);
            pthread_cond_signal(&pool->cv_done);
            pthread_mutex_unlock(&pool->mu);
        }
    }
}

static void mt_pool_dispatch(fjpeg_mt_pool_t *pool, int active_threads, fjpeg_isa_t isa, fjpeg_mt_job_t mode) {
    pool->active_threads = active_threads;
    pool->isa = isa;
    pool->job_mode = mode;
    atomic_store_explicit(&pool->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->cv_start);
        pthread_mutex_unlock(&pool->mu);
    }
}

static void mt_pool_join(fjpeg_mt_pool_t *pool) {
    for (int spin = 0; spin < FJPEG_SPIN_ITERS; spin++) {
        if (atomic_load_explicit(&pool->done_count, memory_order_acquire) >= pool->n_bg) return;
        FJPEG_CPU_PAUSE();
    }
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->caller_sleeping, 1, memory_order_seq_cst);
    while (atomic_load_explicit(&pool->done_count, memory_order_seq_cst) < pool->n_bg) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    atomic_store_explicit(&pool->caller_sleeping, 0, memory_order_relaxed);
    pthread_mutex_unlock(&pool->mu);
}

static void fjpeg_mt_pool_destroy(fjpeg_mt_pool_t *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->shutdown, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->cv_start);
    pthread_mutex_unlock(&pool->mu);
    for (int t = 1; t <= pool->n_bg; t++) {
        pthread_join(pool->workers[t].th, NULL);
        free(pool->workers[t].raw_buf);
        free(pool->workers[t].out_buf);
        free(pool->workers[t].tok_buf);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_start);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

static fjpeg_mt_pool_t *mt_pool_ensure(fjpeg_ctx_t *ctx, int nthreads) {
    if (nthreads <= 1) return NULL;
    if (nthreads > FJPEG_MAX_MT_THREADS) nthreads = FJPEG_MAX_MT_THREADS;
    fjpeg_mt_pool_t *pool = ctx->mt_pool;
    if (!pool) {
        if (posix_memalign((void **)&pool, 64, sizeof(*pool)) != 0) return NULL;
        memset(pool, 0, sizeof(*pool));
        pthread_mutex_init(&pool->mu, NULL);
        pthread_cond_init(&pool->cv_start, NULL);
        pthread_cond_init(&pool->cv_done, NULL);
        atomic_init(&pool->gen, 0);
        atomic_init(&pool->done_count, 0);
        atomic_init(&pool->sleeping, 0);
        atomic_init(&pool->caller_sleeping, 0);
        atomic_init(&pool->shutdown, 0);
        ctx->mt_pool = pool;
    }
    int need_bg = nthreads - 1;
    if (pool->n_bg < need_bg) {
        uint64_t cur_gen = atomic_load_explicit(&pool->gen, memory_order_acquire);
        for (int t = pool->n_bg + 1; t <= need_bg; t++) {
            fjpeg_mt_worker_t *w = &pool->workers[t];
            w->pool = pool;
            w->tid = t;
            w->init_gen = cur_gen;
            w->raw_cap = 32768;
            if (posix_memalign((void **)&w->raw_buf, 64, w->raw_cap + 64) != 0) {
                w->raw_buf = NULL;
                break;
            }
            if (pthread_create(&w->th, NULL, mt_worker_main, w) != 0) {
                free(w->raw_buf);
                w->raw_buf = NULL;
                break;
            }
            pool->n_bg = t;
        }
    }
    return (pool->n_bg >= need_bg) ? pool : NULL;
}

static int decode_dc_tok(fjpeg_tok_t tok) {
    int nbits = (int)(tok & 15u);
    if (nbits == 0) return 0;
    int extra = (int)(tok >> 16);
    int half = 1 << (nbits - 1);
    return (extra < half) ? (extra - ((1 << nbits) - 1)) : extra;
}

static void fixup_dc_tok(fjpeg_tok_t *tok_slot, uint64_t freq_dc[257], int prev_dc, uint32_t tbl_id) {
    fjpeg_tok_t old_tok = *tok_slot;
    int first_dc = decode_dc_tok(old_tok);
    int old_nbits = (int)(old_tok & 15u);
    int diff = first_dc - prev_dc;
    uint32_t new_nbits = 0, new_extra = 0;
    if (diff != 0) {
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        new_nbits = (uint32_t)(32 - __builtin_clz(av));
        new_extra = (uint32_t)(diff + m) & ((1u << new_nbits) - 1u);
    }
    freq_dc[old_nbits]--;
    freq_dc[new_nbits]++;
    *tok_slot = FJPEG_TOK_MAKE(tbl_id, new_nbits, new_extra);
}

static int gcd_int(int a, int b) {
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* ---------------- Public Encode Entrypoint ---------------- */

int fjpeg_encode(
    fjpeg_ctx_t *ctx,
    const uint8_t *src,
    int width,
    int height,
    int stride,
    const fjpeg_params_t *params,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_size)
{
    if (!ctx || !src || !params || !out_buf || !out_size) {
        return -1;
    }
    if (width <= 0 || width > FJPEG_MAX_DIMENSION ||
        height <= 0 || height > FJPEG_MAX_DIMENSION) {
        return -1;
    }

    const fjpeg_subsamp_t ss = params->subsamp;
    if (ss < FJPEG_SUBSAMP_420 || ss > FJPEG_SUBSAMP_GRAY) {
        return -1;
    }

    fjpeg_pixfmt_t pixfmt = params->pixfmt;
    if (pixfmt == FJPEG_PIXFMT_AUTO) {
        pixfmt = (ss == FJPEG_SUBSAMP_GRAY) ? FJPEG_PIXFMT_GRAY8 : FJPEG_PIXFMT_RGB24;
    }
    if (ss == FJPEG_SUBSAMP_GRAY) {
        if (pixfmt != FJPEG_PIXFMT_GRAY8) return -1;
    } else {
        if (pixfmt != FJPEG_PIXFMT_RGB24 && pixfmt != FJPEG_PIXFMT_BGR24 &&
            pixfmt != FJPEG_PIXFMT_RGBA  && pixfmt != FJPEG_PIXFMT_BGRA) {
            return -1;
        }
    }
    const int bpp = (pixfmt == FJPEG_PIXFMT_GRAY8) ? 1 :
                    (pixfmt == FJPEG_PIXFMT_RGBA || pixfmt == FJPEG_PIXFMT_BGRA) ? 4 : 3;

    if (stride < 0) return -1;
    const int min_stride = width * bpp;
    if (stride == 0) {
        stride = min_stride;
    } else if (stride < min_stride) {
        return -1;
    }

    if (params->isa < FJPEG_ISA_AUTO || params->isa > FJPEG_ISA_AVX512) return -1;
    if (params->threads < 0) return -1;
    if (params->restart_in_rows < 0 || params->restart_interval < 0) return -1;
    if (params->restart_in_rows > 0 && params->restart_interval > 0) return -1;
    if (params->restart_interval > FJPEG_MAX_RESTART_INTERVAL) return -1;

    if (params->custom_qtable_luma) {
        for (int i = 0; i < 64; i++) {
            if (params->custom_qtable_luma[i] == 0) return -1;
        }
    }
    if (params->custom_qtable_chroma) {
        for (int i = 0; i < 64; i++) {
            if (params->custom_qtable_chroma[i] == 0) return -1;
        }
    }

    if (params->num_markers > 0 && !params->markers) return -1;
    size_t markers_bytes = 0;
    for (size_t i = 0; i < params->num_markers; i++) {
        const fjpeg_marker_t *mk = &params->markers[i];
        if (!((mk->marker >= 0xE0 && mk->marker <= 0xEF) || mk->marker == 0xFE)) return -1;
        if (mk->length > 65533u) return -1;
        if (mk->length > 0 && !mk->data) return -1;
        size_t seg = 4u + mk->length;
        if (seg > SIZE_MAX - markers_bytes) return -2;
        markers_bytes += seg;
    }
    if (markers_bytes > SIZE_MAX - 1024u || out_cap < 1024u + markers_bytes) return -2;

    const int mcu_w = (ss == FJPEG_SUBSAMP_420 || ss == FJPEG_SUBSAMP_422) ? 16 : 8;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int mcus_x = (width + mcu_w - 1) / mcu_w;
    const int mcus_y = (height + mcu_h - 1) / mcu_h;

    int rst_interval = 0;
    if (params->restart_interval > 0) {
        rst_interval = params->restart_interval;
    } else if (params->restart_in_rows > 0) {
        uint64_t ri64 = (uint64_t)params->restart_in_rows * (uint64_t)mcus_x;
        if (ri64 > (uint64_t)FJPEG_MAX_RESTART_INTERVAL) return -1;
        rst_interval = (int)ri64;
    }
    const int rst_rows         = (rst_interval > 0 && (rst_interval % mcus_x) == 0) ? (rst_interval / mcus_x) : 0;
    const int rst_mcu_interval = (rst_interval > 0 && (rst_interval % mcus_x) != 0) ? rst_interval : 0;

    int quality = params->quality;
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    if (!params->custom_qtable_luma && !params->custom_qtable_chroma) {
        if (ctx->cached_custom_luma || ctx->cached_custom_chroma || ctx->cached_quality != quality) {
            fjpeg_init_quant_tables(&ctx->q_luma, &ctx->q_chroma, quality);
            ctx->cached_quality = quality;
            ctx->cached_custom_luma = 0;
            ctx->cached_custom_chroma = 0;
        }
    } else {
        int sf = ijg_quality_scaling(quality);
        if (params->custom_qtable_luma) {
            if (!ctx->cached_custom_luma ||
                memcmp(ctx->cached_q_luma_raw, params->custom_qtable_luma, 64) != 0) {
                fjpeg_init_quant_raw(&ctx->q_luma, params->custom_qtable_luma);
                memcpy(ctx->cached_q_luma_raw, params->custom_qtable_luma, 64);
                ctx->cached_custom_luma = 1;
            }
        } else if (ctx->cached_custom_luma || ctx->cached_quality != quality) {
            init_one_quant(&ctx->q_luma, fjpeg_std_luma_quant, sf);
            ctx->cached_custom_luma = 0;
        }

        if (params->custom_qtable_chroma) {
            if (!ctx->cached_custom_chroma ||
                memcmp(ctx->cached_q_chroma_raw, params->custom_qtable_chroma, 64) != 0) {
                fjpeg_init_quant_raw(&ctx->q_chroma, params->custom_qtable_chroma);
                memcpy(ctx->cached_q_chroma_raw, params->custom_qtable_chroma, 64);
                ctx->cached_custom_chroma = 1;
            }
        } else if (ctx->cached_custom_chroma || ctx->cached_quality != quality) {
            init_one_quant(&ctx->q_chroma, fjpeg_std_chroma_quant, sf);
            ctx->cached_custom_chroma = 0;
        }
        ctx->cached_quality = quality;
    }

    fjpeg_isa_t isa = params->isa;
    if (isa == FJPEG_ISA_AUTO) isa = fjpeg_best_isa();
    if (!fjpeg_isa_supported(isa)) isa = FJPEG_ISA_SCALAR;

    uint8_t *p = out_buf;
    /* SOI + optional APP0 JFIF + optional custom APP/COM markers */
    *p++ = 0xFF; *p++ = 0xD8;
    if (!params->omit_jfif) {
        p = write_app0_jfif(p);
    }
    for (size_t i = 0; i < params->num_markers; i++) {
        p = write_custom_marker(p, &params->markers[i]);
    }

    /* DQT */
    p = write_dqt(p, 0, &ctx->q_luma);
    if (ss != FJPEG_SUBSAMP_GRAY) {
        p = write_dqt(p, 1, &ctx->q_chroma);
    }

    /* SOF0 */
    p = write_sof0(p, width, height, ss);

    fjpeg_scan_state_t st;
    memset(&st, 0, sizeof(st));
    st.ctx = ctx;
    st.src = src;
    st.width = width;
    st.height = height;
    st.stride = stride;
    st.subsamp = ss;
    st.pixfmt = pixfmt;
    st.optimize_coding = params->optimize_coding ? 1 : 0;
    st.restart_in_rows = rst_rows;
    st.restart_mcu_interval = rst_mcu_interval;

    /* Row period where MCU row boundaries align exactly with restart markers (1 when no DRI) */
    const int mt_r_step = (rst_interval > 0) ? (rst_interval / gcd_int(rst_interval, mcus_x)) : 1;

    fjpeg_bitwriter_t bw;
    if (!st.optimize_coding) {
        if (!ctx->std_huff_init) {
            fjpeg_build_huff_table(&ctx->h_dc_luma,   fjpeg_bits_dc_luma,   fjpeg_val_dc_luma);
            fjpeg_build_huff_table(&ctx->h_ac_luma,   fjpeg_bits_ac_luma,   fjpeg_val_ac_luma);
            fjpeg_build_huff_table(&ctx->h_dc_chroma, fjpeg_bits_dc_chroma, fjpeg_val_dc_chroma);
            fjpeg_build_huff_table(&ctx->h_ac_chroma, fjpeg_bits_ac_chroma, fjpeg_val_ac_chroma);
            ctx->std_huff_init = 1;
        }
        p = write_dht(p, 0x00, &ctx->h_dc_luma);
        p = write_dht(p, 0x10, &ctx->h_ac_luma);
        if (ss != FJPEG_SUBSAMP_GRAY) {
            p = write_dht(p, 0x01, &ctx->h_dc_chroma);
            p = write_dht(p, 0x11, &ctx->h_ac_chroma);
        }
        if (rst_interval > 0) {
            p = write_dri(p, (uint16_t)rst_interval);
        }
        p = write_sos(p, ss);

        /* Multi-threaded byte-identical standard Huffman dispatch (BOTH rst_interval > 0 AND rst_interval == 0!) */
        if (params->threads > 1) {
            int units = (rst_interval > 0) ? ((mcus_y + mt_r_step - 1) / mt_r_step) : mcus_y;
            int nthreads = params->threads;
            if (nthreads > FJPEG_MAX_MT_THREADS) nthreads = FJPEG_MAX_MT_THREADS;
            if (nthreads > units) nthreads = units;
            if (nthreads > 1) {
                fjpeg_mt_pool_t *pool = mt_pool_ensure(ctx, nthreads);
                if (pool) {
                    int alloc_ok = 1;
                    int r_step = mt_r_step;
                    for (int t = 1; t < nthreads; t++) {
                        fjpeg_mt_worker_t *w = &pool->workers[t];
                        int u0 = (t * units) / nthreads;
                        int u1 = ((t + 1) * units) / nthreads;
                        int r0 = u0 * r_step;
                        int r1 = u1 * r_step;
                        if (r1 > mcus_y) r1 = mcus_y;
                        int slice_h = (r1 - r0) * mcu_h;
                        if (slice_h > height) slice_h = height;
                        size_t need_cap = fjpeg_max_output_size(width, slice_h, ss) + FJPEG_RAW_SLACK;
                        if (w->out_cap < need_cap) {
                            uint8_t *nb = (uint8_t *)realloc(w->out_buf, need_cap);
                            if (!nb) { alloc_ok = 0; break; }
                            w->out_buf = nb;
                            w->out_cap = need_cap;
                        }
                        w->st = st;
                        w->st.row_start = r0;
                        w->st.row_end = r1;
                        w->st.rst_start = (rst_interval > 0)
                            ? (int)((((uint64_t)r0 * (uint64_t)mcus_x) / (uint64_t)rst_interval) & 7u)
                            : 0;
                        if (rst_interval > 0) {
                            fjpeg_bw_init(&w->bw, w->raw_buf, w->raw_cap, w->out_buf, w->out_cap - 4, (int)isa);
                        } else {
                            w->bw.bitbuf = 0;
                            w->bw.bits = 0;
                            w->bw.raw_base = w->out_buf;
                            w->bw.raw_ptr = w->out_buf;
                            w->bw.raw_flush_limit = w->out_buf + w->out_cap - FJPEG_RAW_SLACK;
                            w->bw.out_ptr = NULL;
                            w->bw.out_end = NULL;
                            w->bw.overflow = 0;
                            w->bw.isa = (int)isa;
                        }
                        w->st.bw = &w->bw;
                    }
                    if (alloc_ok) {
                        int r1_0 = (units / nthreads) * r_step;
                        if (r1_0 > mcus_y) r1_0 = mcus_y;
                        st.row_start = 0;
                        st.row_end = r1_0;
                        st.rst_start = 0;
                        fjpeg_bw_init(&bw, ctx->raw_buf, ctx->raw_cap, p, (size_t)(out_buf + out_cap - p - 4), (int)isa);
                        st.bw = &bw;

                        if (rst_interval > 0) {
                            mt_pool_dispatch(pool, nthreads, isa, MT_JOB_SCAN_DIRECT);
                            run_scan_isa(isa, &st);
                            fjpeg_bw_pad_and_flush(&bw);
                            mt_pool_join(pool);

                            int overflow = bw.overflow;
                            uint8_t *dst = bw.out_ptr;
                            uint8_t *out_limit = out_buf + out_cap - 2;
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                if (w->bw.overflow) { overflow = 1; break; }
                                size_t slen = (size_t)(w->bw.out_ptr - w->out_buf);
                                if (dst + slen > out_limit) { overflow = 1; break; }
                                memcpy(dst, w->out_buf, slen);
                                dst += slen;
                            }
                            if (overflow) return -4;
                            *dst++ = 0xFF; *dst++ = 0xD9; /* EOI */
                            *out_size = (size_t)(dst - out_buf);
                            return 0;
                        } else {
                            mt_pool_dispatch(pool, nthreads, isa, MT_JOB_SCAN_DIRECT_RAW);
                            run_scan_isa(isa, &st);
                            fjpeg_bw_flush_complete_bytes(&bw);
                            fjpeg_bw_flush_raw(&bw);
                            mt_pool_join(pool);

                            int prev_dc[3] = { st.last_dc_y, st.last_dc_cb, st.last_dc_cr };
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                if (w->bw.overflow) { bw.overflow = 1; break; }
                                for (int b = 0; b < w->first_nb; b++) {
                                    int cid = w->first_cid[b];
                                    const fjpeg_huff_t *hdc = cid ? &ctx->h_dc_chroma : &ctx->h_dc_luma;
                                    const fjpeg_huff_t *hac = cid ? &ctx->h_ac_chroma : &ctx->h_ac_luma;
                                    fjpeg_huff_encode_block(&bw, w->first_zz[b], w->first_nz[b], &prev_dc[cid], hdc, hac);
                                }
                                fjpeg_bw_flush_complete_bytes(&bw);
                                fjpeg_bw_flush_raw(&bw);

                                size_t rlen = (size_t)(w->bw.raw_ptr - w->out_buf);
                                size_t byte_skip = w->skip_bits >> 3;
                                uint32_t bit_skip = (uint32_t)(w->skip_bits & 7u);
                                if (byte_skip >= rlen) {
                                    uint32_t rem = (w->bw.bits > bit_skip) ? (w->bw.bits - bit_skip) : 0u;
                                    if (rem > 0u) {
                                        fjpeg_bw_append_raw_shifted(&bw, NULL, 0, w->bw.bitbuf, rem);
                                    }
                                } else {
                                    if (bit_skip > 0u) {
                                        uint32_t k = 8u - bit_skip;
                                        fjpeg_bw_append_raw_shifted(&bw, NULL, 0, (uint64_t)w->out_buf[byte_skip], k);
                                        byte_skip++;
                                    }
                                    fjpeg_bw_append_raw_shifted(&bw, w->out_buf + byte_skip, rlen - byte_skip,
                                                                w->bw.bitbuf, w->bw.bits);
                                }
                                prev_dc[0] = w->st.last_dc_y;
                                prev_dc[1] = w->st.last_dc_cb;
                                prev_dc[2] = w->st.last_dc_cr;
                            }
                            fjpeg_bw_pad_and_flush(&bw);
                            if (bw.overflow) return -4;
                            p = bw.out_ptr;
                            *p++ = 0xFF; *p++ = 0xD9; /* EOI */
                            *out_size = (size_t)(p - out_buf);
                            return 0;
                        }
                    }
                }
            }
        }

        fjpeg_bw_init(&bw, ctx->raw_buf, ctx->raw_cap, p, (size_t)(out_buf + out_cap - p - 4), (int)isa);
        st.bw = &bw;
        run_scan_isa(isa, &st);
    } else {
        /* Multi-threaded 2-pass optimal Huffman (works BOTH with and without DRI!) */
        if (params->threads > 1) {
            int units = (rst_interval > 0) ? ((mcus_y + mt_r_step - 1) / mt_r_step) : mcus_y;
            int nthreads = params->threads;
            if (nthreads > FJPEG_MAX_MT_THREADS) nthreads = FJPEG_MAX_MT_THREADS;
            if (nthreads > units) nthreads = units;
            if (nthreads > 1) {
                fjpeg_mt_pool_t *pool = mt_pool_ensure(ctx, nthreads);
                if (pool) {
                    int alloc_ok = 1;
                    int r_step = mt_r_step;
                    size_t est_per_row = (size_t)mcus_x * 6u * 20u + 4096u;
                    for (int t = 1; t < nthreads; t++) {
                        fjpeg_mt_worker_t *w = &pool->workers[t];
                        int u0 = (t * units) / nthreads;
                        int u1 = ((t + 1) * units) / nthreads;
                        int r0 = u0 * r_step;
                        int r1 = u1 * r_step;
                        if (r1 > mcus_y) r1 = mcus_y;
                        size_t est_tok = (size_t)(r1 - r0) * est_per_row + 16384u;
                        if (w->tok_cap < est_tok) {
                            fjpeg_tok_t *ntb = (fjpeg_tok_t *)realloc(w->tok_buf, est_tok * sizeof(fjpeg_tok_t));
                            if (!ntb) { alloc_ok = 0; break; }
                            w->tok_buf = ntb;
                            w->tok_cap = est_tok;
                        }
                        int slice_h = (r1 - r0) * mcu_h;
                        if (slice_h > height) slice_h = height;
                        size_t need_cap = fjpeg_max_output_size(width, slice_h, ss) + FJPEG_RAW_SLACK;
                        if (w->out_cap < need_cap) {
                            uint8_t *nb = (uint8_t *)realloc(w->out_buf, need_cap);
                            if (!nb) { alloc_ok = 0; break; }
                            w->out_buf = nb;
                            w->out_cap = need_cap;
                        }
                        w->st = st;
                        w->st.row_start = r0;
                        w->st.row_end = r1;
                        w->st.rst_start = (rst_interval > 0)
                            ? (int)((((uint64_t)r0 * (uint64_t)mcus_x) / (uint64_t)rst_interval) & 7u)
                            : 0;
                        w->st.tok_buf = w->tok_buf;
                        w->st.tok_cap = w->tok_cap;
                    }
                    int r1_0 = (units / nthreads) * r_step;
                    if (r1_0 > mcus_y) r1_0 = mcus_y;
                    if (alloc_ok && fjpeg_ensure_tok_cap(ctx, (size_t)r1_0 * est_per_row + 16384u) == 0) {
                        st.row_start = 0;
                        st.row_end = r1_0;
                        st.rst_start = 0;
                        st.tok_buf = ctx->tok_buf;
                        st.tok_cap = ctx->tok_cap;

                        /* Pass 1 in parallel: Color + FDCT + Quant + Token Recording + Local Histograms */
                        mt_pool_dispatch(pool, nthreads, isa, MT_JOB_OPT_PASS1);
                        run_scan_isa(isa, &st);
                        ctx->tok_buf = st.tok_buf;
                        ctx->tok_cap = st.tok_cap;
                        mt_pool_join(pool);

                        if (st.tok_oom) return -3;
                        for (int t = 1; t < nthreads; t++) {
                            if (pool->workers[t].st.tok_oom) return -3;
                        }

                        /* When rst_interval == 0, fix up the 1..3 boundary DC tokens at each slice start! */
                        if (rst_interval == 0) {
                            int prev_y = st.last_dc_y, prev_cb = st.last_dc_cb, prev_cr = st.last_dc_cr;
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                fjpeg_tok_t *toks = w->st.tok_buf;
                                size_t nt = w->st.n_toks;
                                if (nt > 0) {
                                    fixup_dc_tok(&toks[0], w->st.freq_dc_y, prev_y, 0u);
                                    if (ss != FJPEG_SUBSAMP_GRAY) {
                                        int c_found = 0;
                                        for (size_t k = 1; k < nt; k++) {
                                            if (!(toks[k] & FJPEG_TOK_RST_FLAG) && (((toks[k] >> 8) & 3u) == 2u)) {
                                                fixup_dc_tok(&toks[k], w->st.freq_dc_c,
                                                             (c_found == 0) ? prev_cb : prev_cr, 2u);
                                                if (++c_found == 2) break;
                                            }
                                        }
                                    }
                                }
                                prev_y = w->st.last_dc_y;
                                prev_cb = w->st.last_dc_cb;
                                prev_cr = w->st.last_dc_cr;
                            }
                        }

                        /* Merge per-worker frequency histograms */
                        for (int t = 1; t < nthreads; t++) {
                            const fjpeg_scan_state_t *ws = &pool->workers[t].st;
                            for (int s = 0; s < 257; s++) {
                                st.freq_dc_y[s] += ws->freq_dc_y[s];
                                st.freq_ac_y[s] += ws->freq_ac_y[s];
                            }
                            if (ss != FJPEG_SUBSAMP_GRAY) {
                                for (int s = 0; s < 257; s++) {
                                    st.freq_dc_c[s] += ws->freq_dc_c[s];
                                    st.freq_ac_c[s] += ws->freq_ac_c[s];
                                }
                            }
                        }

                        /* Build exact canonical optimal Huffman tables & write headers */
                        fjpeg_huff_t opt_dc_y, opt_ac_y, opt_dc_c, opt_ac_c;
                        fjpeg_gen_optimal_huff(&opt_dc_y, st.freq_dc_y);
                        fjpeg_gen_optimal_huff(&opt_ac_y, st.freq_ac_y);
                        p = write_dht(p, 0x00, &opt_dc_y);
                        p = write_dht(p, 0x10, &opt_ac_y);
                        if (ss != FJPEG_SUBSAMP_GRAY) {
                            fjpeg_gen_optimal_huff(&opt_dc_c, st.freq_dc_c);
                            fjpeg_gen_optimal_huff(&opt_ac_c, st.freq_ac_c);
                            p = write_dht(p, 0x01, &opt_dc_c);
                            p = write_dht(p, 0x11, &opt_ac_c);
                        } else {
                            memset(&opt_dc_c, 0, sizeof(opt_dc_c));
                            memset(&opt_ac_c, 0, sizeof(opt_ac_c));
                        }
                        if (rst_interval > 0) {
                            p = write_dri(p, (uint16_t)rst_interval);
                        }
                        p = write_sos(p, ss);

                        fjpeg_bw_init(&bw, ctx->raw_buf, ctx->raw_cap, p, (size_t)(out_buf + out_cap - p - 4), (int)isa);
                        if (rst_interval > 0) {
                            /* Pass 2 ALSO in parallel when restart markers are active! */
                            pool->opt_dc_y = &opt_dc_y;
                            pool->opt_ac_y = &opt_ac_y;
                            pool->opt_dc_c = &opt_dc_c;
                            pool->opt_ac_c = &opt_ac_c;
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                fjpeg_bw_init(&w->bw, w->raw_buf, w->raw_cap, w->out_buf, w->out_cap - 4, (int)isa);
                            }
                            mt_pool_dispatch(pool, nthreads, isa, MT_JOB_OPT_PASS2);
                            fjpeg_huff_emit_tokens(&bw, st.tok_buf, st.n_toks,
                                                   &opt_dc_y, &opt_ac_y, &opt_dc_c, &opt_ac_c);
                            fjpeg_bw_pad_and_flush(&bw);
                            mt_pool_join(pool);

                            int overflow = bw.overflow;
                            uint8_t *dst = bw.out_ptr;
                            uint8_t *out_limit = out_buf + out_cap - 2;
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                if (w->bw.overflow) { overflow = 1; break; }
                                size_t slen = (size_t)(w->bw.out_ptr - w->out_buf);
                                if (dst + slen > out_limit) { overflow = 1; break; }
                                memcpy(dst, w->out_buf, slen);
                                dst += slen;
                            }
                            if (overflow) return -4;
                            *dst++ = 0xFF; *dst++ = 0xD9; /* EOI */
                            *out_size = (size_t)(dst - out_buf);
                            return 0;
                        } else {
                            /* Pass 2 ALSO in parallel when rst_rows == 0!
                             * Workers 1..N-1 emit unstuffed raw bytes in parallel, then we stitch
                             * with our 64-bit bit-shifted 0xFF-stuffing pass (~0.03 ms for 1080p)! */
                            pool->opt_dc_y = &opt_dc_y;
                            pool->opt_ac_y = &opt_ac_y;
                            pool->opt_dc_c = &opt_dc_c;
                            pool->opt_ac_c = &opt_ac_c;
                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                w->bw.bitbuf = 0;
                                w->bw.bits = 0;
                                w->bw.raw_base = w->out_buf;
                                w->bw.raw_ptr = w->out_buf;
                                w->bw.raw_flush_limit = w->out_buf + w->out_cap - FJPEG_RAW_SLACK;
                                w->bw.out_ptr = NULL;
                                w->bw.out_end = NULL;
                                w->bw.overflow = 0;
                                w->bw.isa = (int)isa;
                            }
                            mt_pool_dispatch(pool, nthreads, isa, MT_JOB_OPT_PASS2_RAW);
                            fjpeg_huff_emit_tokens(&bw, st.tok_buf, st.n_toks,
                                                   &opt_dc_y, &opt_ac_y, &opt_dc_c, &opt_ac_c);
                            fjpeg_bw_flush_complete_bytes(&bw);
                            fjpeg_bw_flush_raw(&bw);
                            mt_pool_join(pool);

                            for (int t = 1; t < nthreads; t++) {
                                fjpeg_mt_worker_t *w = &pool->workers[t];
                                if (w->bw.overflow) { bw.overflow = 1; break; }
                                size_t rlen = (size_t)(w->bw.raw_ptr - w->out_buf);
                                fjpeg_bw_append_raw_shifted(&bw, w->out_buf, rlen, w->bw.bitbuf, w->bw.bits);
                            }
                            fjpeg_bw_pad_and_flush(&bw);
                            if (bw.overflow) return -4;
                            p = bw.out_ptr;
                            *p++ = 0xFF; *p++ = 0xD9; /* EOI */
                            *out_size = (size_t)(p - out_buf);
                            return 0;
                        }
                    }
                }
            }
        }

        /* Single-threaded 2-pass optimal Huffman */
        size_t est_toks = (size_t)width * (size_t)height / 3u + 65536u;
        if (fjpeg_ensure_tok_cap(ctx, est_toks) != 0) return -3;
        st.tok_buf = ctx->tok_buf;
        st.tok_cap = ctx->tok_cap;
        run_scan_isa(isa, &st);
        ctx->tok_buf = st.tok_buf;
        ctx->tok_cap = st.tok_cap;
        if (st.tok_oom) return -3;

        fjpeg_huff_t opt_dc_y, opt_ac_y, opt_dc_c, opt_ac_c;
        fjpeg_gen_optimal_huff(&opt_dc_y, st.freq_dc_y);
        fjpeg_gen_optimal_huff(&opt_ac_y, st.freq_ac_y);
        p = write_dht(p, 0x00, &opt_dc_y);
        p = write_dht(p, 0x10, &opt_ac_y);
        if (ss != FJPEG_SUBSAMP_GRAY) {
            fjpeg_gen_optimal_huff(&opt_dc_c, st.freq_dc_c);
            fjpeg_gen_optimal_huff(&opt_ac_c, st.freq_ac_c);
            p = write_dht(p, 0x01, &opt_dc_c);
            p = write_dht(p, 0x11, &opt_ac_c);
        } else {
            memset(&opt_dc_c, 0, sizeof(opt_dc_c));
            memset(&opt_ac_c, 0, sizeof(opt_ac_c));
        }
        if (rst_interval > 0) {
            p = write_dri(p, (uint16_t)rst_interval);
        }
        p = write_sos(p, ss);

        fjpeg_bw_init(&bw, ctx->raw_buf, ctx->raw_cap, p, (size_t)(out_buf + out_cap - p - 4), (int)isa);
        fjpeg_huff_emit_tokens(&bw, ctx->tok_buf, st.n_toks,
                               &opt_dc_y, &opt_ac_y, &opt_dc_c, &opt_ac_c);
    }

    fjpeg_bw_pad_and_flush(&bw);
    if (bw.overflow) return -4;

    p = bw.out_ptr;
    *p++ = 0xFF; *p++ = 0xD9; /* EOI */
    *out_size = (size_t)(p - out_buf);
    return 0;
}
