#ifndef FJPEG_H
#define FJPEG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FJPEG_MAX_DIMENSION        65535
#define FJPEG_MAX_RESTART_INTERVAL 65535

typedef enum {
    FJPEG_SUBSAMP_420  = 0,
    FJPEG_SUBSAMP_422  = 1,
    FJPEG_SUBSAMP_444  = 2,
    FJPEG_SUBSAMP_GRAY = 3
} fjpeg_subsamp_t;

typedef enum {
    FJPEG_PIXFMT_AUTO  = 0, /* GRAY8 when subsamp == GRAY, else RGB24 */
    FJPEG_PIXFMT_RGB24 = 1, /* 3 bytes/pixel: R, G, B */
    FJPEG_PIXFMT_BGR24 = 2, /* 3 bytes/pixel: B, G, R */
    FJPEG_PIXFMT_RGBA  = 3, /* 4 bytes/pixel: R, G, B, A/X (4th byte ignored) */
    FJPEG_PIXFMT_BGRA  = 4, /* 4 bytes/pixel: B, G, R, A/X (4th byte ignored) */
    FJPEG_PIXFMT_GRAY8 = 5  /* 1 byte/pixel (for FJPEG_SUBSAMP_GRAY) */
} fjpeg_pixfmt_t;

typedef enum {
    FJPEG_ISA_AUTO   = 0,
    FJPEG_ISA_SCALAR = 1,
    FJPEG_ISA_NEON   = 2,
    FJPEG_ISA_AVX2   = 3,
    FJPEG_ISA_AVX512 = 4
} fjpeg_isa_t;

typedef struct {
    uint8_t marker;      /* Marker code: 0xE0..0xEF (APP0..APP15) or 0xFE (COM) */
    const uint8_t *data; /* Payload bytes (excluding 2-byte marker and 2-byte length) */
    size_t length;       /* Payload length: 0..65533 (segment length written = length + 2) */
} fjpeg_marker_t;

typedef struct {
    int quality;                         /* 1..100 (default 85; clamped to 1..100) */
    fjpeg_subsamp_t subsamp;             /* 420, 422, 444, or GRAY */
    int optimize_coding;                 /* 0 = Annex K single-pass, 1 = 2-pass optimal Huffman */
    int restart_in_rows;                 /* 0 = none, >0 = DRI every N MCU rows (interval must be <= 65535; mutually exclusive with restart_interval) */
    int threads;                         /* 0 or 1 = single-thread (default), >1 = byte-identical MT */
    fjpeg_isa_t isa;                     /* AUTO or explicit backend */
    fjpeg_pixfmt_t pixfmt;               /* AUTO (default), RGB24, BGR24, RGBA, BGRA, or GRAY8 */
    int restart_interval;                /* 0 = none, 1..65535 = DRI every N MCUs (mutually exclusive with restart_in_rows) */
    const uint8_t *custom_qtable_luma;   /* Optional 64-byte natural-order (row-major) quant table, values 1..255 */
    const uint8_t *custom_qtable_chroma; /* Optional 64-byte natural-order (row-major) quant table, values 1..255 */
    const fjpeg_marker_t *markers;       /* Optional APP0..APP15 / COM markers inserted after APP0 JFIF */
    size_t num_markers;                  /* Number of entries in `markers` */
    int omit_jfif;                       /* 0 = emit default JFIF 1.01 APP0 (default), 1 = omit default APP0 */
} fjpeg_params_t;

typedef struct fjpeg_ctx fjpeg_ctx_t;

typedef struct {
    double color_ms;
    double dct_quant_ms;
    double huff_ms;
    double stuff_ms;
    double opt_pass2_ms;
    double total_ms;
} fjpeg_profile_t;

/* Initialize default parameters (quality=85, 420, non-opt, no restart, 1 thread, AUTO ISA/pixfmt). */
void fjpeg_default_params(fjpeg_params_t *p);

/* Create/destroy reusable encoder context (holds scratch buffers, zero per-frame malloc). */
fjpeg_ctx_t *fjpeg_ctx_create(void);
void fjpeg_ctx_destroy(fjpeg_ctx_t *ctx);

/* Query runtime-supported best ISA and human-readable name. */
fjpeg_isa_t fjpeg_best_isa(void);
int fjpeg_isa_supported(fjpeg_isa_t isa);
const char *fjpeg_isa_name(fjpeg_isa_t isa);

/*
 * Recommended output capacity for pre-allocation: 3 bytes per pixel per component
 * over MCU-padded dimensions plus 64 KiB (about 9 B/px for 4:4:4, 6 for 4:2:2,
 * 4.5 for 4:2:0, 3 for gray). This exceeds the largest unstuffed Huffman stream
 * any 8-bit image can produce plus a 32% allowance for 0xFF byte stuffing, but it is
 * not a proof: pathological content could still need more. fjpeg_encode() then
 * returns -4 without writing past out_cap; retry with a larger buffer or reject.
 * Returns 0 if width/height are outside 1..65535 or subsamp is invalid.
 * When injecting custom markers, add `sum(marker.length + 4)` to the capacity.
 */
size_t fjpeg_max_output_size(int width, int height, fjpeg_subsamp_t subsamp);

/*
 * Encode packed 8-bit pixels (RGB24, BGR24, RGBA/RGBX, BGRA/BGRX, or GRAY8)
 * into caller-provided `out_buf` of capacity `out_cap`.
 * `width` and `height` must be in 1..65535 (ISO/IEC 10918-1 SOF0 limit).
 * `stride` is row stride in bytes (0 defaults to width * bpp; must be >= width * bpp if non-zero).
 * On success returns 0 and sets `*out_size` to exact JPEG byte length.
 * On error returns negative error code (-1 invalid params, -2 out_cap too small for headers,
 * -3 allocation failure, -4 output buffer overflow).
 */
int fjpeg_encode(
    fjpeg_ctx_t *ctx,
    const uint8_t *src,
    int width,
    int height,
    int stride,
    const fjpeg_params_t *params,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_size);

/* Retrieve last encode phase timings (populated if compiled with -DFJPEG_ENABLE_PROFILE). */
void fjpeg_get_last_profile(const fjpeg_ctx_t *ctx, fjpeg_profile_t *prof);

#ifdef __cplusplus
}
#endif

#endif /* FJPEG_H */
