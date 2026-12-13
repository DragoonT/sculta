#ifndef FJPEG_INTERNAL_H
#define FJPEG_INTERNAL_H

#include "fjpeg.h"
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define FJPEG_INLINE static inline __attribute__((always_inline))
#define FJPEG_NOINLINE __attribute__((noinline))
#define FJPEG_LIKELY(x) __builtin_expect(!!(x), 1)
#define FJPEG_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define FJPEG_ALIGN(n) __attribute__((aligned(n)))
#define FJPEG_RESTRICT __restrict__
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64)) && defined(__has_attribute)
#if __has_attribute(preserve_most)
#define FJPEG_COLD_PM __attribute__((noinline, cold, preserve_most))
#else
#define FJPEG_COLD_PM __attribute__((noinline, cold))
#endif
#else
#define FJPEG_COLD_PM __attribute__((noinline, cold))
#endif
#else
#define FJPEG_INLINE static inline
#define FJPEG_NOINLINE
#define FJPEG_COLD_PM
#define FJPEG_LIKELY(x) (x)
#define FJPEG_UNLIKELY(x) (x)
#define FJPEG_ALIGN(n)
#define FJPEG_RESTRICT
#endif

/* Natural-order -> zigzag-order index mapping and inverse. */
extern const uint8_t fjpeg_zigzag_to_natural[64];
extern const uint8_t fjpeg_natural_to_zigzag[64];

/* Standard Annex K quantization tables (natural order). */
extern const uint8_t fjpeg_std_luma_quant[64];
extern const uint8_t fjpeg_std_chroma_quant[64];

/* Standard Annex K Huffman specs. */
extern const uint8_t fjpeg_bits_dc_luma[17];
extern const uint8_t fjpeg_val_dc_luma[12];
extern const uint8_t fjpeg_bits_dc_chroma[17];
extern const uint8_t fjpeg_val_dc_chroma[12];
extern const uint8_t fjpeg_bits_ac_luma[17];
extern const uint8_t fjpeg_val_ac_luma[162];
extern const uint8_t fjpeg_bits_ac_chroma[17];
extern const uint8_t fjpeg_val_ac_chroma[162];

/* Quantization table precomputed in BOTH natural order and zigzag order. */
typedef struct {
    /* Hot NEON arrays first (offsets 0x000, 0x080, 0x100 -> 384B total, all ARM64 ldp-addressable!) */
    FJPEG_ALIGN(64) uint16_t corr[64];      /* 4 * qval (natural order) */
    FJPEG_ALIGN(64) int16_t  s15_recip[64]; /* signed Q15 recip for NEON vqdmulhq_s16 (natural) */
    FJPEG_ALIGN(64) int16_t  s15_nshift[64];/* -(shift + 1) for NEON vqdmulhq_s16 (natural) */
    /* Pre-duplicated 256-bit & 512-bit rows for zero-spill AVX2 (2-blk) & AVX-512 (4-blk) quant */
    FJPEG_ALIGN(64) uint16_t corr_256[8][16];
    FJPEG_ALIGN(64) uint16_t recip_256[8][16];
    FJPEG_ALIGN(64) uint16_t scale_256[8][16];
    FJPEG_ALIGN(64) uint16_t corr_512[8][32];
    FJPEG_ALIGN(64) uint16_t recip_512[8][32];
    FJPEG_ALIGN(64) uint16_t shift_512[8][32];
    /* Scalar / reference & header arrays */
    FJPEG_ALIGN(64) uint16_t qval[64];      /* raw 1..255 quant values (natural order) */
    FJPEG_ALIGN(64) uint16_t qval_zz[64];   /* raw 1..255 quant values (zigzag order) */
    FJPEG_ALIGN(64) uint16_t recip[64];     /* u16 reciprocal (natural order) */
    FJPEG_ALIGN(64) uint16_t shift[64];     /* right shift after >>16 (natural order) */
    FJPEG_ALIGN(64) uint16_t scale[64];     /* 1 << (16 - shift) for AVX2 (natural order) */
    FJPEG_ALIGN(64) int16_t  neg_shift[64]; /* -(int16_t)shift for NEON vshlq_u16 (natural order) */
    /* Zigzag-ordered variants for kernels that permute before quant or quant directly */
    FJPEG_ALIGN(64) uint16_t corr_zz[64];
    FJPEG_ALIGN(64) uint16_t recip_zz[64];
    FJPEG_ALIGN(64) uint16_t shift_zz[64];
    FJPEG_ALIGN(64) uint16_t scale_zz[64];
    FJPEG_ALIGN(64) int16_t  neg_shift_zz[64];
    /* Minimum corr (= 4*q) across rows 4..7 (indices 32..63):
     * If max(|r4..r7|) < min_bot_corr, all 32 coeffs in rows 4..7 quantize to exact 0!
     */
    uint16_t min_bot_corr;
} fjpeg_quant_t;

/*
 * Fast Huffman table with packed L1-resident direct LUTs:
 *
 * Packing of uint32_t fast entry:
 *   bits [5:0]   = total_len (1..24; <= 24 < 64)
 *   bits [31:6]  = (huff_code << nbits) | extra_bits  (right-aligned in bits [31:6],
 *                  i.e., entry >> 6 is the combined code+extra value of length `entry & 63`!)
 *   - 6-bit length field enables hardware shift-mask elision on BMI2 (`shlx`) & ARM64 (`lsl`)
 *     and carry-free pair length addition `(e0 + e1) & 63u == l0 + l1` (since l0+l1 <= 44 < 64)!
 *
 * AC fast LUT (value-major for 21x smaller L1D footprint):
 *   ac_lut[((val + 64) << 4) | run] for val in -64..+63 (nonzero), run in 0..15.
 *   All 16 runs for a given coefficient value sit in ONE 64-byte cache line (|val|<=3 = 384 B)!
 *   Indexed via `ac_mid = ac_lut + 1024` as `ac_mid[((intptr_t)val << 4) + (intptr_t)run]`.
 *
 * DC fast LUT:
 *   dc_lut[diff + 256] for diff in -255..+255.
 *   Size = 512 * 4 = 2048 bytes (2 KB).
 *   Index check: ((uint32_t)(diff + 255) < 511u).
 */
typedef struct {
    uint8_t  bits[17];        /* Annex C BITS (1..16) */
    uint8_t  huffval[256];    /* Annex C HUFFVAL */
    int      num_syms;
    uint32_t ehufco[256];     /* code per symbol */
    uint8_t  ehufsi[256];     /* length per symbol */
    /* Packed (code << 6) | len for EOB (0x00) and ZRL (0xF0) */
    uint32_t eob_packed;
    uint32_t zrl_packed;
    /* Direct combined LUTs */
    FJPEG_ALIGN(64) uint32_t dc_lut[512];        /* for DC diff in [-255..+255], offset +256 */
    FJPEG_ALIGN(64) uint32_t ac_lut[128 * 16];   /* value-major: ((val+64)<<4)|run, mid = +1024 */
} fjpeg_huff_t;

/*
 * Branchless 64-bit bitbuffer writing to a raw (unstuffed) L1 scratch buffer.
 * Invariant:
 *   - `bitbuf` holds `bits` valid bits in its MOST-SIGNIFICANT positions
 *     (bits [63 .. 64-bits], lower bits are 0).
 *   - After flush, `0 <= bits <= 7`.
 *   - Caller ensures at least 16 bytes of slack in `raw_ptr` before flushing chunk.
 */
typedef struct {
    uint64_t bitbuf;
    uint32_t bits;
    uint8_t *raw_ptr;
    uint8_t *raw_base;
    uint8_t *raw_flush_limit;
    uint8_t *out_ptr;
    uint8_t *out_end;
    int      overflow;
    int      isa; /* for choosing SIMD 0xFF stuffer */
} fjpeg_bitwriter_t;

/* Worst-case unstuffed Huffman bytes for one 8x8 block: DC (16-bit code + 11 extra bits)
 * plus 63 AC coefficients (16-bit code + 10 extra bits each) = 1665 bits -> 209 bytes. */
#define FJPEG_MAX_BLOCK_RAW_BYTES 209u
/* Most blocks any backend encodes between two `raw_ptr >= raw_flush_limit` checks:
 * one batch of 8 colour MCUs (<= 6 blocks each) or 32 grayscale blocks. */
#define FJPEG_MAX_BLOCKS_PER_FLUSH_CHECK 48u
/* Bytes reserved past `raw_flush_limit` in every raw (unstuffed) worker buffer. */
#define FJPEG_RAW_SLACK 16384u
_Static_assert(FJPEG_RAW_SLACK >= FJPEG_MAX_BLOCKS_PER_FLUSH_CHECK * FJPEG_MAX_BLOCK_RAW_BYTES + 64u,
               "raw-mode slack must cover one full batch between flush checks");

/* Compact token for 2-pass optimal Huffman encoding:
 * Each token is a uint32_t:
 *   bits [7:0]   = sym (0..255: DC cat, (run<<4)|cat, EOB=0x00, or ZRL=0xF0)
 *   bits [9:8]   = table_id (0=DC_Y, 1=AC_Y, 2=DC_C, 3=AC_C)
 *                  -> flat 1024-entry table index is a SINGLE `tok & 0x3FFu`!
 *   bit  14      = 1 if restart marker (bits [2:0] = rst_num)
 *   bits [31:16] = extra_bits (right-aligned, 0 when xlen==0)
 * Note: extra_len is always `sym & 15`, so Pass 2 pre-shifts `ehufco[s] << (s & 15)`
 * and pre-adds `ehufsi[s] + (s & 15)` into `flat[1024]`, eliminating ALL per-token
 * extra_len extraction and variable shifts!
 */
typedef uint32_t fjpeg_tok_t;

#define FJPEG_TOK_RST_FLAG (1u << 14)
#define FJPEG_TOK_MAKE(tbl, sym, xbits) \
    ((uint32_t)(sym) | ((uint32_t)(tbl) << 8) | ((uint32_t)(xbits) << 16))
#define FJPEG_TOK_MAKE_RST(rst_num) \
    (FJPEG_TOK_RST_FLAG | ((uint32_t)(rst_num) & 7u))

/* Encoder reusable context */
struct fjpeg_ctx {
    /* Raw unstuffed scratch buffer (L1/L2 resident, flushed periodically with SIMD 0xFF stuffer) */
    uint8_t *raw_buf;
    size_t   raw_cap;

    /* Scratch for 2-pass optimal Huffman token stream */
    fjpeg_tok_t *tok_buf;
    size_t       tok_cap;

    /* Scratch row buffer for edge-padded partial MCU rows (max width * 3 * 16) */
    uint8_t *edge_buf;
    size_t   edge_cap;

    /* Quantization & Huffman tables */
    fjpeg_quant_t q_luma;
    fjpeg_quant_t q_chroma;
    fjpeg_huff_t  h_dc_luma;
    fjpeg_huff_t  h_dc_chroma;
    fjpeg_huff_t  h_ac_luma;
    fjpeg_huff_t  h_ac_chroma;
    int           cached_quality;
    int           cached_custom_luma;
    int           cached_custom_chroma;
    uint8_t       cached_q_luma_raw[64];
    uint8_t       cached_q_chroma_raw[64];
    int           std_huff_init;

    /* Profiling counters */
    fjpeg_profile_t last_prof;

    /* Lazily-allocated persistent thread pool for params->threads > 1 */
    struct fjpeg_mt_pool *mt_pool;
};

/* Core helpers */
void fjpeg_init_quant_raw(fjpeg_quant_t *qt, const uint8_t raw[64]);
void fjpeg_init_quant_tables(fjpeg_quant_t *ql, fjpeg_quant_t *qc, int quality);
void fjpeg_build_huff_table(fjpeg_huff_t *ht, const uint8_t bits[17], const uint8_t *huffval);
void fjpeg_gen_optimal_huff(fjpeg_huff_t *ht, const uint64_t freq[257]);
int  fjpeg_ensure_tok_cap(fjpeg_ctx_t *ctx, size_t need);

/* Bitwriter & SIMD 0xFF byte-stuffing */
void fjpeg_bw_init(fjpeg_bitwriter_t *bw, uint8_t *raw_buf, size_t raw_cap,
                   uint8_t *out_buf, size_t out_cap, int isa);
void fjpeg_bw_flush_raw(fjpeg_bitwriter_t *bw);
void fjpeg_bw_pad_and_flush(fjpeg_bitwriter_t *bw);
void fjpeg_bw_emit_restart(fjpeg_bitwriter_t *bw, int rst_num);

/* SIMD 0xFF byte-stuffers: return pointer past written bytes in `dst` */
uint8_t *fjpeg_stuff_ff_scalar(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len);
#if defined(__aarch64__) || defined(_M_ARM64)
uint8_t *fjpeg_stuff_ff_neon(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len);
void fjpeg_huff_batch_ycc_arm64(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    const fjpeg_huff_t *hdc_y, const fjpeg_huff_t *hac_y,
    const fjpeg_huff_t *hdc_c, const fjpeg_huff_t *hac_c,
    fjpeg_bitwriter_t *bw,
    int *p_dc_y, int *p_dc_cb, int *p_dc_cr);
void fjpeg_huff_batch_gray_arm64(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    int count,
    const fjpeg_huff_t *hdc_y, const fjpeg_huff_t *hac_y,
    fjpeg_bitwriter_t *bw,
    int *p_dc_y);
size_t fjpeg_huff_emit_tokens_fast_arm64(
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_quads,
    const uint64_t flat[1024],
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw);
#endif
#if defined(__x86_64__) || defined(_M_X64)
uint8_t *fjpeg_stuff_ff_avx2(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len);
uint8_t *fjpeg_stuff_ff_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len);
uint8_t *fjpeg_stuff_ff_shifted_avx2(uint8_t *FJPEG_RESTRICT dst, const uint8_t **p_src, const uint8_t *end, uint32_t s);
uint8_t *fjpeg_stuff_ff_shifted_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t **p_src, const uint8_t *end, uint32_t s);
#if defined(__x86_64__) && !defined(_WIN32)
void fjpeg_huff_batch_ycc_bmi2(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    const fjpeg_huff_t *hdc_y, const fjpeg_huff_t *hac_y,
    const fjpeg_huff_t *hdc_c, const fjpeg_huff_t *hac_c,
    fjpeg_bitwriter_t *bw,
    int *p_dc_y, int *p_dc_cb, int *p_dc_cr);
void fjpeg_huff_batch_gray_bmi2(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    int count,
    const fjpeg_huff_t *hdc_y, const fjpeg_huff_t *hac_y,
    fjpeg_bitwriter_t *bw,
    int *p_dc_y);
size_t fjpeg_huff_emit_tokens_fast_bmi2(
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_quads,
    const uint64_t flat[1024],
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw);
#endif
#endif

/* Lightweight value-copied state for cold slow-block fallback (keeps hot bitbuf/bits/raw_ptr in SSA regs!) */
typedef struct {
    uint64_t bitbuf;
    uint32_t bits;
    uint8_t *raw_ptr;
} fjpeg_bw_state_t;

FJPEG_COLD_PM void fjpeg_huff_encode_dc_slow(
    fjpeg_bw_state_t *FJPEG_RESTRICT st,
    int diff,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc);

FJPEG_COLD_PM void fjpeg_huff_encode_ac_slow_tail(
    fjpeg_bw_state_t *FJPEG_RESTRICT st,
    const int16_t *FJPEG_RESTRICT ac_zz,
    uint64_t ac_mask,
    int next_exp,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac);

FJPEG_INLINE void fjpeg_huff_encode_ac_slow_block(
    fjpeg_bw_state_t *FJPEG_RESTRICT st,
    const int16_t *FJPEG_RESTRICT ac_zz,
    uint64_t ac_mask,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    fjpeg_huff_encode_ac_slow_tail(st, ac_zz, ac_mask, 0, h_ac);
}

/* Huffman single-block encoders (from zigzag-ordered int16_t[64] + 64-bit nzmask) */
void fjpeg_huff_encode_block(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac);

/* Token recorder for 2-pass optimal Huffman */
fjpeg_tok_t *fjpeg_record_block_tokens(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257]);

/* Pass 2 optimal Huffman encoder from recorded token stream */
void fjpeg_huff_emit_tokens(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_toks,
    const fjpeg_huff_t *h_dc_y,
    const fjpeg_huff_t *h_ac_y,
    const fjpeg_huff_t *h_dc_c,
    const fjpeg_huff_t *h_ac_c);

void fjpeg_bw_flush_complete_bytes(fjpeg_bitwriter_t *bw);
void fjpeg_bw_append_raw_shifted(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const uint8_t *FJPEG_RESTRICT src,
    size_t len,
    uint64_t tail_buf,
    uint32_t tail_bits);

/* Backend scan encoders (encode all MCU rows; either directly to `bw` or into `tok_buf` for opt) */
typedef struct {
    fjpeg_ctx_t *ctx;
    const uint8_t *src;
    int width;
    int height;
    int stride;
    fjpeg_subsamp_t subsamp;
    fjpeg_pixfmt_t pixfmt;
    int optimize_coding;
    int restart_in_rows;      /* MCU-row-aligned restart period (>0) or 0 */
    int restart_mcu_interval; /* Non-row-aligned arbitrary MCU restart period (>0) or 0 */
    int row_start;   /* Inclusive starting MCU row (0 for full frame) */
    int row_end;     /* Exclusive ending MCU row (0 = full mcus_y) */
    int rst_start;   /* Starting RST marker index (0..7) for this slice */
    fjpeg_bitwriter_t *bw;
    /* For 2-pass optimal Huffman (per-slice or ctx->tok_buf): */
    fjpeg_tok_t *tok_buf;
    size_t tok_cap;
    size_t n_toks;
    int tok_oom;     /* Set when token-buffer growth failed; scan stopped early */
    int last_dc_y;
    int last_dc_cb;
    int last_dc_cr;
    uint64_t freq_dc_y[257];
    uint64_t freq_ac_y[257];
    uint64_t freq_dc_c[257];
    uint64_t freq_ac_c[257];
} fjpeg_scan_state_t;

int fjpeg_scan_ensure_tok(fjpeg_scan_state_t *st, size_t need);

void fjpeg_encode_scan_scalar(fjpeg_scan_state_t *st);

#if defined(__aarch64__) || defined(_M_ARM64)
void fjpeg_encode_scan_neon(fjpeg_scan_state_t *st);
#endif

#if defined(__x86_64__) || defined(_M_X64)
void fjpeg_encode_scan_avx2(fjpeg_scan_state_t *st);
void fjpeg_encode_scan_avx512(fjpeg_scan_state_t *st);
#endif

/* Bit-manipulation inline helpers */
FJPEG_INLINE uint32_t fjpeg_bswap64_u64(uint64_t x) {
    (void)x;
    return 0;
}
#define FJPEG_BSWAP64(x) __builtin_bswap64(x)

FJPEG_INLINE int fjpeg_ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

FJPEG_INLINE int fjpeg_clz32(uint32_t x) {
    return __builtin_clz(x);
}

/* 5-op O(1) certificate: returns 1 iff ac_mask (bits 0..62) has ZERO runs of >= 16 zeros */
FJPEG_INLINE uint64_t fjpeg_no_zrl64(uint64_t ac_mask) {
    uint64_t s = (ac_mask << 1) | 1ULL;
    s |= s << 1;
    s |= s << 2;
    s |= s << 4;
    s |= s << 8;
    return (uint64_t)((s & (s + 1ULL)) == 0ULL);
}

/* Compute JPEG category (nbits = 1..11) for nonzero abs value `av` */
FJPEG_INLINE int fjpeg_nbits_nonzero(uint32_t av) {
    return 32 - __builtin_clz(av);
}

/* Load one RGB pixel from packed RGB24, BGR24, RGBA/RGBX, or BGRA/BGRX row */
FJPEG_INLINE void fjpeg_load_rgb_px(
    const uint8_t *row, int x, fjpeg_pixfmt_t fmt,
    uint8_t *r, uint8_t *g, uint8_t *b)
{
    if (fmt == FJPEG_PIXFMT_RGB24) {
        const uint8_t *p = row + (size_t)x * 3u;
        *r = p[0]; *g = p[1]; *b = p[2];
    } else if (fmt == FJPEG_PIXFMT_BGR24) {
        const uint8_t *p = row + (size_t)x * 3u;
        *r = p[2]; *g = p[1]; *b = p[0];
    } else if (fmt == FJPEG_PIXFMT_RGBA) {
        const uint8_t *p = row + (size_t)x * 4u;
        *r = p[0]; *g = p[1]; *b = p[2];
    } else { /* FJPEG_PIXFMT_BGRA */
        const uint8_t *p = row + (size_t)x * 4u;
        *r = p[2]; *g = p[1]; *b = p[0];
    }
}

#endif /* FJPEG_INTERNAL_H */
