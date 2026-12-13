/*
 * Hand-tuned ARM64 (AArch64) Zero-Spill, Zero-Call Huffman Batch Encoder for fjpeg.
 *
 * Key optimizations over compiler-generated C:
 *   1. Pure-leaf inlined Y / Cb / Cr / Gray loops:
 *      - ZERO `bl`/`ret` per block, ZERO stack spills inside the block loops.
 *      - Separate branch-predictor histories for Y (dense) vs Cb/Cr (sparse/0-AC).
 *      - Pre-offset `dc_mid` and `ac_mid`, with `eob_packed`/`zrl_packed` pinned in registers.
 *   2. Tight 2-symbol AC loop (inline `(r0|r1)<16` check — zero pre-loop mispredicts on M1):
 *      - Single pre-loop `bits <= 19` guard proves `bits + l01 <= 63` on every iteration.
 *      - Single-instruction `add x, r, v, lsl #4` LUT indexing and `add raw, raw, bits, lsr #3`.
 *   3. Lazy inter-block EOB flushing (`bits <= 23` invariant) skips redundant flushes on
 *      0-AC and even-AC blocks.
 *
 * AAPCS64 / Apple ARM64 ABI (never touches reserved x18).
 */
#if defined(__aarch64__) || defined(_M_ARM64)

#if defined(__APPLE__)
#define SYM(name) _##name
#define FUNC_TYPE(name)
#define FUNC_SIZE(name)
#define CALL_EXT(name) bl _##name
#else
#define SYM(name) name
#define FUNC_TYPE(name) .type name, %function
#define FUNC_SIZE(name) .size name, .-name
#define CALL_EXT(name) bl name
#endif

.text

/* Struct offsets (verified at compile time by _Static_assert in src/fjpeg_huff.c) */
.equ OFF_BW_BITBUF,     0
.equ OFF_BW_BITS,       8
.equ OFF_BW_RAWPTR,    16

.equ OFF_HUFF_EHUFCO,  280
.equ OFF_HUFF_EHUFSI, 1304
.equ OFF_HUFF_EOB,    1560
.equ OFF_HUFF_ZRL,    1564
.equ OFF_HUFF_DCMID,  2624
.equ OFF_HUFF_ACMID,  7744

.macro FLUSH_X9_X10
    neg     w9, w20
    lsl     x10, x19, x9
    rev     x10, x10
    str     x10, [x21]
    add     x21, x21, x20, lsr #3
    and     w20, w20, #7
.endm

/* ============================================================================
 * Inlined single-block hot encoder macro (unique label prefix `pfx`).
 *
 * Inputs:
 *   x0  = zz (int16_t[64])
 *   x1  = nzmask
 *   \dcreg = last_dc (updated IN-PLACE to zz[0]!)
 *   \dcmid = h_dc + OFF_HUFF_DCMID (pre-offset!)
 *   x4  = ac_mid (h_ac + OFF_HUFF_ACMID)
 *   w5  = eob_packed
 *   w6  = zrl_packed
 *   x19 = bitbuf, w20 = bits (<= 23), x21 = raw_ptr
 *
 * Preserves: x4, w5, w6, x16, x17, x19..x30 (except \dcreg updated to new DC)
 * Clobbers:  x0, x1, x2, x3, x7..x15
 * ============================================================================ */
.macro ENCODE_BLOCK_ARM64 pfx, dcreg, dcmid
    /* 1. DC differential encoding (bits <= 23 + 27 = 50 < 64) */
    ldrsh   w15, [x0]                       /* w15 = dc = zz[0] */
    sub     w7, w15, \dcreg                 /* w7 = diff */
    mov     \dcreg, w15                     /* update last_dc immediately! */
    add     w8, w7, #255
    cmp     w8, #511
    b.hs    \pfx\()_dc_slow

    ldr     w7, [\dcmid, w7, sxtw #2]       /* dc_mid[diff] (0 extra add!) */
    lsl     x19, x19, x7
    and     w8, w7, #63
    orr     x19, x19, x7, lsr #6
    add     w20, w20, w8

\pfx\()_after_dc:
    /* 2. AC dispatch */
    lsr     x7, x1, #1
    cbz     x7, \pfx\()_zero_ac
    tbz     w1, #0, \pfx\()_slow_ac

    mov     x1, x7                          /* ac_mask (nonzero) */
    add     x0, x0, #2                      /* ac_zz = zz + 1 */
    mov     w2, #0                          /* next_exp = 0 */

    sub     x7, x1, #1
    ands    x7, x1, x7                      /* m1 */
    b.eq    \pfx\()_single_ac

    /* Ensure bits <= 19 ONCE before pair loop -> 19 + 44 = 63 < 64 (ZERO per-pair overflow check!) */
    cmp     w20, #19
    b.hi    \pfx\()_flush_pre

.p2align 4
\pfx\()_pair_loop:
    rbit    x10, x1
    rbit    x11, x7
    sub     x1, x7, #1
    and     x1, x7, x1                      /* ac_mask_next */
    clz     x10, x10                        /* i0 */
    clz     x11, x11                        /* i1 */

    sub     x3, x10, x2                     /* r0 */
    mvn     w8, w10
    add     w8, w8, w11                     /* r1 = i1 - i0 - 1 (2 insns, zero-ext in x8!) */
    orr     w9, w3, w8
    cmp     w9, #16
    b.hs    \pfx\()_pair_zrl
    add     w2, w11, #1                     /* next_exp = i1 + 1 */

    ldrsh   x10, [x0, x10, lsl #1]          /* v0 */
    ldrsh   x11, [x0, x11, lsl #1]          /* v1 */
    add     x3, x3, x10, lsl #4
    add     x8, x8, x11, lsl #4
    ldr     w10, [x4, x3, lsl #2]           /* e0 */
    ldr     w11, [x4, x8, lsl #2]           /* e1 */

    lsr     w14, w10, #6
    add     w3, w10, w11
    lsl     x14, x14, x11
    and     w3, w3, #63
    orr     x14, x14, x11, lsr #6           /* c01 */

    lsl     x19, x19, x3
    orr     x19, x19, x14
    add     w20, w20, w3

    neg     w9, w20
    lsl     x10, x19, x9
    rev     x10, x10
    str     x10, [x21]
    add     x21, x21, x20, lsr #3
    and     w20, w20, #7

    sub     x7, x1, #1
    ands    x7, x1, x7
    b.ne    \pfx\()_pair_loop
    cbz     x1, \pfx\()_even_eob

    /* Odd tail (bits <= 7 guaranteed!) */
    rbit    x10, x1
    clz     x10, x10
    sub     x3, x10, x2
    cmp     w3, #16
    b.hs    \pfx\()_odd_zrl
    ldrsh   x11, [x0, x10, lsl #1]
    add     x3, x3, x11, lsl #4
    ldr     w11, [x4, x3, lsl #2]
    cmp     w10, #62
    csel    w12, w5, wzr, lo
    lsr     w14, w11, #6
    add     w3, w11, w12
    lsl     x14, x14, x12
    and     w3, w3, #63
    orr     x14, x14, x12, lsr #6
    lsl     x19, x19, x3
    orr     x19, x19, x14
    add     w20, w20, w3
    FLUSH_X9_X10
    b       \pfx\()_done

\pfx\()_even_eob:
    cmp     w2, #63
    b.hs    \pfx\()_done
    lsl     x19, x19, x5
    and     w8, w5, #63
    orr     x19, x19, x5, lsr #6
    add     w20, w20, w8
    b       \pfx\()_done

\pfx\()_zero_ac:
    cmp     w20, #47
    b.ls    \pfx\()_zero_put
    FLUSH_X9_X10
\pfx\()_zero_put:
    lsl     x19, x19, x5
    and     w8, w5, #63
    orr     x19, x19, x5, lsr #6
    add     w20, w20, w8
    cmp     w20, #23
    b.ls    \pfx\()_done
    FLUSH_X9_X10
    b       \pfx\()_done

\pfx\()_single_ac:
    cmp     w20, #25
    b.ls    \pfx\()_s1_chk
    FLUSH_X9_X10
\pfx\()_s1_chk:
    rbit    x10, x1
    clz     x10, x10
    mov     w3, w10
    cmp     w3, #16
    b.hs    \pfx\()_odd_zrl
    ldrsh   x11, [x0, x10, lsl #1]
    add     x3, x10, x11, lsl #4
    ldr     w11, [x4, x3, lsl #2]
    cmp     w10, #62
    csel    w12, w5, wzr, lo
    lsr     w14, w11, #6
    add     w3, w11, w12
    lsl     x14, x14, x12
    and     w3, w3, #63
    orr     x14, x14, x12, lsr #6
    lsl     x19, x19, x3
    orr     x19, x19, x14
    add     w20, w20, w3
    FLUSH_X9_X10
    b       \pfx\()_done

\pfx\()_flush_pre:
    FLUSH_X9_X10
    b       \pfx\()_pair_loop

\pfx\()_pair_zrl:
    /* x10=i0, x11=i1, x3=r0, x8=r1, x1=ac_mask_next -> emit pair via cold helper & resume 2-sym loop! */
    bl      Larm64_pair_zrl_helper
    sub     x7, x1, #1
    ands    x7, x1, x7
    b.ne    \pfx\()_pair_loop
    cbz     x1, \pfx\()_even_eob
    b       \pfx\()_odd_after_zrl

\pfx\()_odd_after_zrl:
    rbit    x10, x1
    clz     x10, x10
    sub     x3, x10, x2
\pfx\()_odd_zrl:
    /* x10=i0, x3=r0 (may be <16 or >=16) */
    bl      Larm64_odd_zrl_helper
    b       \pfx\()_done

\pfx\()_dc_slow:
    mov     x3, \dcmid
    bl      Larm64_dc_slow_helper
    b       \pfx\()_after_dc

\pfx\()_slow_ac:
    bl      Larm64_slow_ac_helper

\pfx\()_done:
.endm

/* ============================================================================
 * Shared Cold Out-of-Line Helpers (keep hot inlined loops tiny in L1i!)
 * ============================================================================ */
.p2align 4
Larm64_dc_slow_helper:
    /* w7 = diff, x3 = dc_mid (h_dc + 2624). Preserves x0, x1, x4..x6, x16..x30 */
    cmp     w20, #7
    b.ls    1f
    FLUSH_X9_X10
1:
    asr     w8, w7, #31
    eor     w9, w7, w8
    sub     w9, w9, w8
    clz     w10, w9
    mov     w11, #32
    sub     w10, w11, w10                   /* nbits = 9..11 */
    add     w7, w7, w8
    mov     w11, #1
    lsl     w11, w11, w10
    sub     w11, w11, #1
    and     w7, w7, w11                     /* extra */
    sub     x12, x3, #(OFF_HUFF_DCMID - OFF_HUFF_EHUFSI)
    ldrb    w12, [x12, x10]                 /* hlen */
    sub     x13, x3, #(OFF_HUFF_DCMID - OFF_HUFF_EHUFCO)
    ldr     w13, [x13, x10, lsl #2]         /* hcode */
    lsl     x13, x13, x10
    orr     x13, x13, x7
    add     w12, w12, w10
    lsl     x19, x19, x12
    orr     x19, x19, x13
    add     w20, w20, w12
    ret

.p2align 4
Larm64_pair_zrl_helper:
    /* x0=ac_zz, x1=ac_mask_next, x10=i0, x11=i1, x3=r0, x8=r1, x4=ac_mid, w6=zrl */
    mov     x12, x10                        /* save i0 (safe across FLUSH_X9_X10) */
    mov     x13, x11                        /* save i1 */
    cmp     w20, #7
    b.ls    1f
    FLUSH_X9_X10
1:
    cmp     w3, #16
    b.lo    3f
2:
    lsl     x19, x19, x6
    and     w14, w6, #63
    orr     x19, x19, x6, lsr #6
    add     w20, w20, w14
    FLUSH_X9_X10
    sub     w3, w3, #16
    cmp     w3, #16
    b.hs    2b
3:
    ldrsh   x14, [x0, x12, lsl #1]
    add     x3, x3, x14, lsl #4
    ldr     w14, [x4, x3, lsl #2]
    lsl     x19, x19, x14
    and     w15, w14, #63
    orr     x19, x19, x14, lsr #6
    add     w20, w20, w15
    FLUSH_X9_X10

    cmp     w8, #16
    b.lo    5f
4:
    lsl     x19, x19, x6
    and     w14, w6, #63
    orr     x19, x19, x6, lsr #6
    add     w20, w20, w14
    FLUSH_X9_X10
    sub     w8, w8, #16
    cmp     w8, #16
    b.hs    4b
5:
    ldrsh   x14, [x0, x13, lsl #1]
    add     x8, x8, x14, lsl #4
    ldr     w14, [x4, x8, lsl #2]
    lsl     x19, x19, x14
    and     w15, w14, #63
    orr     x19, x19, x14, lsr #6
    add     w20, w20, w15
    FLUSH_X9_X10
    add     w2, w13, #1                     /* next_exp = i1 + 1 */
    ret

.p2align 4
Larm64_odd_zrl_helper:
    /* x0=ac_zz, x10=i0, x3=r0, x4=ac_mid, w5=eob, w6=zrl */
    mov     x12, x10
    cmp     w20, #7
    b.ls    1f
    FLUSH_X9_X10
1:
    cmp     w3, #16
    b.lo    3f
2:
    lsl     x19, x19, x6
    and     w14, w6, #63
    orr     x19, x19, x6, lsr #6
    add     w20, w20, w14
    FLUSH_X9_X10
    sub     w3, w3, #16
    cmp     w3, #16
    b.hs    2b
3:
    ldrsh   x14, [x0, x12, lsl #1]
    add     x3, x3, x14, lsl #4
    ldr     w14, [x4, x3, lsl #2]
    lsl     x19, x19, x14
    and     w15, w14, #63
    orr     x19, x19, x14, lsr #6
    add     w20, w20, w15
    FLUSH_X9_X10
    cmp     w12, #62
    b.hs    4f
    lsl     x19, x19, x5
    and     w14, w5, #63
    orr     x19, x19, x5, lsr #6
    add     w20, w20, w14
4:
    ret

.p2align 4
Larm64_slow_ac_helper:
    /* x0=zz, x7=ac_mask, x4=ac_mid. Preserves x4, w5, w6, x16, x17, x19..x30! */
    sub     sp, sp, #80
    stp     x30, x4, [sp, #24]
    stp     x5, x6, [sp, #40]
    stp     x16, x17, [sp, #56]
    str     x19, [sp, #0]
    str     w20, [sp, #8]
    str     x21, [sp, #16]
    mov     x2, x7
    add     x1, x0, #2
    mov     x0, sp
    mov     w3, #0
    sub     x4, x4, #4096
    sub     x4, x4, #3648
    CALL_EXT(fjpeg_huff_encode_ac_slow_tail)
    ldr     x19, [sp, #0]
    ldr     w20, [sp, #8]
    ldr     x21, [sp, #16]
    ldp     x30, x4, [sp, #24]
    ldp     x5, x6, [sp, #40]
    ldp     x16, x17, [sp, #56]
    add     sp, sp, #80
    ret

/* ============================================================================
 * Public: fjpeg_huff_batch_ycc_arm64
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_ycc_arm64)
FUNC_TYPE(fjpeg_huff_batch_ycc_arm64)
.p2align 4
SYM(fjpeg_huff_batch_ycc_arm64):
    cmp     w4, #0
    b.le    Lycc_empty

    sub     sp, sp, #160
    stp     x29, x30, [sp, #64]
    stp     x19, x20, [sp, #80]
    stp     x21, x22, [sp, #96]
    stp     x23, x24, [sp, #112]
    stp     x25, x26, [sp, #128]
    stp     x27, x28, [sp, #144]

    mov     x22, x0                         /* zz_y */
    mov     x23, x1                         /* nz_y */
    mov     x24, x2                         /* zz_c */
    mov     x25, x3                         /* nz_c */
    add     x26, x6, #OFF_HUFF_DCMID        /* dc_mid_y */
    add     x27, x7, #4096
    add     x27, x27, #3648                 /* ac_mid_y */
    mov     w28, w4                         /* count */
    str     w5,  [sp, #0]                   /* y_per_mcu */

    ldr     w8, [x7, #OFF_HUFF_EOB]
    ldr     w9, [x7, #OFF_HUFF_ZRL]
    stp     w8, w9, [sp, #4]

    ldr     x10, [sp, #160]                 /* hdc_c */
    add     x10, x10, #OFF_HUFF_DCMID
    str     x10, [sp, #48]                  /* dc_mid_c */

    ldr     x10, [sp, #168]                 /* hac_c */
    add     x11, x10, #4096
    add     x11, x11, #3648
    str     x11, [sp, #16]                  /* ac_mid_c */
    ldr     w8, [x10, #OFF_HUFF_EOB]
    ldr     w9, [x10, #OFF_HUFF_ZRL]
    stp     w8, w9, [sp, #24]

    ldr     x10, [sp, #184]                 /* p_dc_y */
    ldr     w29, [x10]                      /* dc_y pinned in w29! */
    ldr     x10, [sp, #192]                 /* p_dc_cb */
    ldr     w8,  [x10]
    ldr     x10, [sp, #200]                 /* p_dc_cr */
    ldr     w9,  [x10]
    stp     w8, w9, [sp, #32]               /* [32]=dc_cb, [36]=dc_cr */

    ldr     x10, [sp, #176]                 /* bw */
    ldr     x19, [x10, #OFF_BW_BITBUF]
    ldr     w20, [x10, #OFF_BW_BITS]
    ldr     x21, [x10, #OFF_BW_RAWPTR]

.p2align 4
Lycc_mcu_loop:
    /* ---- Y blocks (inlined, ZERO bl/ret, ZERO stack traffic!) ---- */
    ldr     w16, [sp, #0]                   /* y_rem pinned in w16! */
    mov     x4, x27                         /* ac_mid_y */
    ldp     w5, w6, [sp, #4]                /* eob_y, zrl_y */

.p2align 4
Lycc_y_loop:
    mov     x0, x22
    ldr     x1, [x23], #8
    add     x22, x22, #128
    ENCODE_BLOCK_ARM64 Ly, w29, x26
    subs    w16, w16, #1
    b.ne    Lycc_y_loop

    /* ---- Cb & Cr blocks (separate Chroma branch predictor!) ---- */
    ldr     x4,  [sp, #16]                  /* ac_mid_c */
    ldp     w5, w6, [sp, #24]               /* eob_c, zrl_c */
    ldr     x17, [sp, #48]                  /* dc_mid_c pinned in x17! */
    ldr     w16, [sp, #32]                  /* dc_cb in w16 */
    mov     x0, x24
    ldr     x1, [x25], #8
    add     x24, x24, #128
    ENCODE_BLOCK_ARM64 Lcb, w16, x17
    str     w16, [sp, #32]

    ldr     w16, [sp, #36]                  /* dc_cr in w16 */
    mov     x0, x24
    ldr     x1, [x25], #8
    add     x24, x24, #128
    ENCODE_BLOCK_ARM64 Lcr, w16, x17
    str     w16, [sp, #36]

    subs    w28, w28, #1
    b.ne    Lycc_mcu_loop

    cmp     w20, #7
    b.ls    Lycc_store_bw
    FLUSH_X9_X10
Lycc_store_bw:
    ldr     x10, [sp, #176]
    str     x19, [x10, #OFF_BW_BITBUF]
    str     w20, [x10, #OFF_BW_BITS]
    str     x21, [x10, #OFF_BW_RAWPTR]

    ldr     x10, [sp, #184]
    str     w29, [x10]
    ldp     w8, w9, [sp, #32]
    ldr     x10, [sp, #192]
    str     w8,  [x10]
    ldr     x10, [sp, #200]
    str     w9,  [x10]

    ldp     x29, x30, [sp, #64]
    ldp     x19, x20, [sp, #80]
    ldp     x21, x22, [sp, #96]
    ldp     x23, x24, [sp, #112]
    ldp     x25, x26, [sp, #128]
    ldp     x27, x28, [sp, #144]
    add     sp, sp, #160
Lycc_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_ycc_arm64)

/* ============================================================================
 * Public: fjpeg_huff_batch_gray_arm64
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_gray_arm64)
FUNC_TYPE(fjpeg_huff_batch_gray_arm64)
.p2align 4
SYM(fjpeg_huff_batch_gray_arm64):
    cmp     w2, #0
    b.le    Lgray_empty

    sub     sp, sp, #96
    stp     x29, x30, [sp, #0]
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    mov     x22, x0
    mov     x23, x1
    mov     w28, w2
    add     x24, x3, #OFF_HUFF_DCMID        /* dc_mid_y */
    mov     x25, x5                         /* bw */
    mov     x26, x6                         /* p_dc_y */

    ldr     w5,  [x4, #OFF_HUFF_EOB]
    ldr     w6,  [x4, #OFF_HUFF_ZRL]
    add     x4,  x4, #4096
    add     x4,  x4, #3648

    ldr     x19, [x25, #OFF_BW_BITBUF]
    ldr     w20, [x25, #OFF_BW_BITS]
    ldr     x21, [x25, #OFF_BW_RAWPTR]
    ldr     w29, [x26]                      /* dc_y pinned in w29! */

.p2align 4
Lgray_loop:
    mov     x0, x22
    ldr     x1, [x23], #8
    add     x22, x22, #128
    ENCODE_BLOCK_ARM64 Lg, w29, x24
    subs    w28, w28, #1
    b.ne    Lgray_loop

    cmp     w20, #7
    b.ls    Lgray_store_bw
    FLUSH_X9_X10
Lgray_store_bw:
    str     x19, [x25, #OFF_BW_BITBUF]
    str     w20, [x25, #OFF_BW_BITS]
    str     x21, [x25, #OFF_BW_RAWPTR]
    str     w29, [x26]

    ldp     x29, x30, [sp, #0]
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    add     sp, sp, #96
Lgray_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_gray_arm64)

/* ============================================================================
 * Public: fjpeg_huff_emit_tokens_fast_arm64
 *
 * size_t fjpeg_huff_emit_tokens_fast_arm64(
 *     const fjpeg_tok_t *toks,    // x0
 *     size_t n_quads,             // x1
 *     const uint64_t flat[1024],  // x2  (pre-shifted: (ehufco<<xlen)<<6 | (hlen+xlen))
 *     fjpeg_bitwriter_t *bw)      // x3  (caller guarantees bw->bits <= 7 and 16B/quad slack)
 * ============================================================================ */
.globl SYM(fjpeg_huff_emit_tokens_fast_arm64)
FUNC_TYPE(fjpeg_huff_emit_tokens_fast_arm64)
.p2align 4
SYM(fjpeg_huff_emit_tokens_fast_arm64):
    cbz     x1, Ltok_empty

    sub     sp, sp, #32
    stp     x19, x20, [sp, #0]
    str     x21, [sp, #16]

    mov     x16, x1                         /* orig_n_quads */
    mov     x17, x3                         /* bw */
    ldr     x19, [x17, #OFF_BW_BITBUF]
    ldr     w20, [x17, #OFF_BW_BITS]
    ldr     x21, [x17, #OFF_BW_RAWPTR]

.p2align 4
Ltok_loop:
    ldp     x4, x5, [x0], #16               /* t0|t1 in x4, t2|t3 in x5 */
    orr     x6, x4, x5
    orr     x7, x6, x6, lsr #32
    tbnz    w7, #14, Ltok_done              /* FJPEG_TOK_RST_FLAG in any of 4 tokens -> stop! */

    ubfx    x8,  x4, #0,  #10               /* idx0 = t0 & 0x3FF */
    ubfx    x9,  x4, #32, #10               /* idx1 = t1 & 0x3FF */
    ubfx    x10, x5, #0,  #10               /* idx2 = t2 & 0x3FF */
    ubfx    x11, x5, #32, #10               /* idx3 = t3 & 0x3FF */

    ldr     x12, [x2, x8,  lsl #3]          /* e0 */
    ldr     x13, [x2, x9,  lsl #3]          /* e1 */
    ldr     x14, [x2, x10, lsl #3]          /* e2 */
    ldr     x15, [x2, x11, lsl #3]          /* e3 */

    ubfx    x8,  x4, #16, #16               /* xb0 = t0 >> 16 */
    lsr     x9,  x4, #48                    /* xb1 = t1 >> 16 */
    ubfx    x10, x5, #16, #16               /* xb2 = t2 >> 16 */
    lsr     x11, x5, #48                    /* xb3 = t3 >> 16 */

    orr     x8,  x8,  x12, lsr #6           /* c0 */
    orr     x9,  x9,  x13, lsr #6           /* c1 */
    orr     x10, x10, x14, lsr #6           /* c2 */
    orr     x11, x11, x15, lsr #6           /* c3 */

    add     w6,  w12, w13
    lsl     x8,  x8,  x13                   /* c0 << l1 */
    and     w6,  w6,  #63                   /* l01 */
    orr     x8,  x8,  x9                    /* c01 */

    add     w7,  w14, w15
    lsl     x10, x10, x15                   /* c2 << l3 */
    and     w7,  w7,  #63                   /* l23 */
    orr     x10, x10, x11                   /* c23 */

    add     w9,  w6,  w7                    /* l0123 */
    cmp     w9,  #56
    b.hi    Ltok_split

    lsl     x8,  x8,  x7                    /* c01 << l23 */
    orr     x8,  x8,  x10                   /* c0123 */
    lsl     x19, x19, x9
    orr     x19, x19, x8
    add     w20, w20, w9
    FLUSH_X9_X10                            /* ONE rev+str flush per 4 tokens! */

    subs    x1,  x1,  #1
    b.ne    Ltok_loop

Ltok_done:
    str     x19, [x17, #OFF_BW_BITBUF]
    str     w20, [x17, #OFF_BW_BITS]
    str     x21, [x17, #OFF_BW_RAWPTR]

    sub     x0,  x16, x1
    lsl     x0,  x0,  #2                    /* return 4 * quads_done */

    ldp     x19, x20, [sp, #0]
    ldr     x21, [sp, #16]
    add     sp,  sp,  #32
    ret

Ltok_split:
    mov     x11, x10                        /* save c23 across FLUSH_X9_X10 */
    lsl     x19, x19, x6
    orr     x19, x19, x8
    add     w20, w20, w6
    FLUSH_X9_X10
    lsl     x19, x19, x7
    orr     x19, x19, x11
    add     w20, w20, w7
    FLUSH_X9_X10
    subs    x1,  x1,  #1
    b.ne    Ltok_loop
    b       Ltok_done

Ltok_empty:
    mov     x0, #0
    ret
FUNC_SIZE(fjpeg_huff_emit_tokens_fast_arm64)

#if !defined(__APPLE__)
.section .note.GNU-stack,"",@progbits
#endif
#endif
