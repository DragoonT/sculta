/*
 * Hand-tuned x86_64 BMI2 / MOVBE Huffman Batch Encoder & Pass-2 Token Emitter for fjpeg.
 *
 * Key optimizations over compiler-generated C:
 *   1. Zero-call inlined Y / Chroma / Gray batch loops:
 *      - ZERO `call`/`ret` per block, ZERO inner-loop stack spills.
 *      - Separate branch-predictor histories for Y (dense) vs Chroma (sparse/0-AC).
 *      - `dc_y` / `dc_c` pinned in `r11d` across entire loops (zero DC stack RMWs).
 *   2. Tight 2-symbol BMI2 AC loop:
 *      - Single pre-loop `bits <= 19` guard proves `bits + l01 <= 63` on EVERY iteration.
 *      - Inline `(r0 | r1) < 16` check avoids pre-loop ZRL overhead on Q50/Q85/Q95.
 *      - Uses BLSR's ZF & CF flags directly for loop exit + even/odd dispatch (zero `test`).
 *      - Schedules `shlx bitbuf, bitbuf, r8` in parallel with `and r8d, 63`.
 *   3. Lazy inter-block EOB flushing (`bits <= 23` block-entry invariant).
 *   4. Pass-2 Optimal Huffman 4-Token BMI2 Emitter (`fjpeg_huff_emit_tokens_fast_bmi2`):
 *      - Compact `tok & 0x3FF` index into pre-shifted `uint64_t flat[1024]`.
 *      - Zero `raw_ptr >= limit` check in inner loop, 1 `movbe` flush per 4 tokens.
 *
 * System V AMD64 ABI (Linux / BSD / macOS x86_64).
 */
#if defined(__x86_64__) && !defined(_WIN32)

#if defined(__APPLE__)
#define SYM(name) _##name
#define FUNC_TYPE(name)
#define FUNC_SIZE(name)
#define CALL_EXT(name) call _##name
#else
#define SYM(name) name
#define FUNC_TYPE(name) .type name, @function
#define FUNC_SIZE(name) .size name, .-name
#define CALL_EXT(name) call name@PLT
#endif

.intel_syntax noprefix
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
.equ OFF_ACMID_EOB,  -6184   /* 1560 - 7744 */
.equ OFF_ACMID_ZRL,  -6180   /* 1564 - 7744 */

/* Flush complete bytes from (r12=bitbuf, r13d=bits) -> [r14=raw_ptr],
 * clobbering ONLY r9 and r10. Leaves 0 <= r13d <= 7. */
.macro FLUSH_R9_R10
    mov     r9d, r13d
    neg     r9d
    shlx    r10, r12, r9
    movbe   qword ptr [r14], r10
    mov     r9d, r13d
    shr     r9d, 3
    add     r14, r9
    and     r13d, 7
.endm

/* ============================================================================
 * Shared Cold Out-of-Line Helpers (ALL preserve r11, rsi, r12, r13, r14!)
 * ============================================================================ */

.p2align 4
.Lx64_dc_slow:
    /* eax = diff, r10 = h_dc; preserves rdi, rbx, rsi, r11, r12, r13, r14 */
    cmp     r13d, 7
    jbe     .Lx64_dc_slow_go
    mov     r9d, r13d
    neg     r9d
    shlx    r8, r12, r9
    movbe   qword ptr [r14], r8
    mov     r9d, r13d
    shr     r9d, 3
    add     r14, r9
    and     r13d, 7
.Lx64_dc_slow_go:
    mov     edx, eax
    sar     edx, 31
    mov     ecx, eax
    xor     ecx, edx
    sub     ecx, edx
    bsr     r9d, ecx
    inc     r9d
    add     eax, edx
    bzhi    eax, eax, r9d
    movzx   ecx, byte ptr [r10 + OFF_HUFF_EHUFSI + r9]
    mov     edx, dword ptr [r10 + OFF_HUFF_EHUFCO + r9*4]
    shlx    rdx, rdx, r9
    or      rdx, rax
    add     ecx, r9d
    shlx    r12, r12, rcx
    or      r12, rdx
    add     r13d, ecx
    ret

/* Emit one ZRL-containing pair (i0=eax, i1=ecx, r0=edx, r1=r8d), update r15d=i1+1, return!
 * Preserves rdi, rsi, rbx, r11, r12, r13, r14. */
.p2align 4
.Lx64_emit_pair_zrl_one:
    cmp     r13d, 7
    jbe     .Lz1_r0_chk
    FLUSH_R9_R10
.Lz1_r0_chk:
    cmp     edx, 16
    jb      .Lz1_emit_v0
.Lz1_r0_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     edx, 16
    cmp     edx, 16
    jae     .Lz1_r0_loop
.Lz1_emit_v0:
    movsx   rax, word ptr [rdi + rax*2]
    shl     rax, 4
    add     rax, rdx
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10

    cmp     r8d, 16
    jb      .Lz1_emit_v1
.Lz1_r1_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     r8d, 16
    cmp     r8d, 16
    jae     .Lz1_r1_loop
.Lz1_emit_v1:
    movsx   rax, word ptr [rdi + rcx*2]
    shl     rax, 4
    add     rax, r8
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    lea     r15d, [rcx + 1]
    ret

.p2align 4
.Lx64_odd_zrl:
    /* eax = i0, edx = r0 (>= 16), rdi = ac_zz, rsi = ac_mid; preserves rsi, r11, r12, r13, r14 */
    mov     r15d, eax
    cmp     r13d, 7
    jbe     .Lx64_odd_zrl_loop
    FLUSH_R9_R10
.Lx64_odd_zrl_loop:
    mov     r10d, dword ptr [rsi + OFF_ACMID_ZRL]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10
    sub     edx, 16
    cmp     edx, 16
    jae     .Lx64_odd_zrl_loop

    movsx   rax, word ptr [rdi + r15*2]
    shl     rax, 4
    add     rax, rdx
    mov     r10d, dword ptr [rsi + rax*4]
    mov     r9d, r10d
    and     r9d, 63
    shlx    r12, r12, r10
    shr     r10d, 6
    or      r12, r10
    add     r13d, r9d
    FLUSH_R9_R10

    cmp     r15d, 62
    jae     .Lx64_odd_zrl_done
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
.Lx64_odd_zrl_done:
    ret

.p2align 4
.Lx64_slow_ac:
    /* Caller has rsp 16-byte aligned before `call .Lx64_slow_ac` -> 8 mod 16 on entry.
     * Push r11 + rsi (16B) -> 8 mod 16, sub rsp 40 -> 0 mod 16 before external call! */
    push    r11
    push    rsi
    sub     rsp, 40
    mov     qword ptr [rsp + 0], r12
    mov     dword ptr [rsp + 8], r13d
    mov     qword ptr [rsp + 16], r14
    lea     r8, [rsi - OFF_HUFF_ACMID]
    lea     rsi, [rdi + 2]
    mov     rdi, rsp
    mov     rdx, rbx
    xor     ecx, ecx
    CALL_EXT(fjpeg_huff_encode_ac_slow_tail)
    mov     r12, qword ptr [rsp + 0]
    mov     r13d, dword ptr [rsp + 8]
    mov     r14, qword ptr [rsp + 16]
    add     rsp, 40
    pop     rsi
    pop     r11
    ret

/* ============================================================================
 * Inlined Zero-Spill Single-Block Macro (v4):
 *   - `r11d` holds `last_dc` IN A REGISTER (updated in-place to `zz[0]`!)
 *   - Separate instantiations for Y, Chroma, Gray -> zero branch-predictor aliasing
 *   - ZERO `call`/`ret` on hot path, ZERO `bits+l01>63` checks in AC pair loop
 * ============================================================================ */
.macro ENCODE_BLOCK_X64 pfx
    /* 1. DC differential encoding (bits <= 23 + 27 = 50 < 64) */
    movsx   eax, word ptr [rdi]             /* dc = zz[0] */
    mov     edx, eax
    sub     eax, r11d                       /* diff = dc - last_dc */
    mov     r11d, edx                       /* update pinned last_dc in register! */
    lea     edx, [rax + 255]
    cmp     edx, 511
    jae     \pfx\()_dc_slow

    movsxd  rax, eax
    mov     eax, dword ptr [r10 + OFF_HUFF_DCMID + rax*4]
    shlx    r12, r12, rax
    mov     edx, eax
    and     edx, 63
    shr     eax, 6
    add     r13d, edx
    or      r12, rax

\pfx\()_after_dc:
    /* 2. AC dispatch */
    shr     rbx, 1
    jz      \pfx\()_zero_ac
    jnc     \pfx\()_slow_ac

    add     rdi, 2                          /* ac_zz = zz + 1 */
    xor     r15d, r15d                      /* next_exp = 0 */
    blsr    rbp, rbx                        /* m1 = ac_mask & (ac_mask - 1) */
    jz      \pfx\()_single_ac

    /* Ensure bits <= 19 ONCE before pair loop -> 19 + 44 = 63 < 64! */
    cmp     r13d, 19
    ja      \pfx\()_flush_pre_pair

.p2align 4
\pfx\()_pair_loop:
    tzcnt   rax, rbx
    tzcnt   rcx, rbp
    blsr    rbx, rbp

    mov     edx, eax
    sub     edx, r15d
    lea     r8d, [rcx - 1]
    sub     r8d, eax
    mov     r9d, edx
    or      r9d, r8d
    cmp     r9d, 16
    jae     \pfx\()_pair_zrl

    movsx   rax, word ptr [rdi + rax*2]
    movsx   r10, word ptr [rdi + rcx*2]
    lea     r15d, [rcx + 1]
    shl     rax, 4
    shl     r10, 4
    add     rax, rdx
    add     r10, r8
    mov     eax, dword ptr [rsi + rax*4]
    mov     r10d, dword ptr [rsi + r10*4]

    lea     r8d, [rax + r10]
    shr     eax, 6
    shlx    rax, rax, r10
    shr     r10d, 6
    or      rax, r10

    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, rax
    add     r13d, r8d

    mov     ecx, r13d
    neg     ecx
    shlx    rax, r12, rcx
    movbe   qword ptr [r14], rax
    mov     ecx, r13d
    shr     ecx, 3
    add     r14, rcx
    and     r13d, 7

    blsr    rbp, rbx
    jnz     \pfx\()_pair_loop
    jc      \pfx\()_even_eob

\pfx\()_odd_tail:
    tzcnt   rax, rbx
    mov     edx, eax
    sub     edx, r15d
    cmp     edx, 16
    jae     \pfx\()_odd_zrl
    movsx   r9, word ptr [rdi + rax*2]
    shl     r9, 4
    add     r9, rdx
    mov     r9d, dword ptr [rsi + r9*4]

    xor     ecx, ecx
    cmp     eax, 62
    cmovb   ecx, dword ptr [rsi + OFF_ACMID_EOB]

    lea     r8d, [r9 + rcx]
    shr     r9d, 6
    shlx    r9, r9, rcx
    shr     ecx, 6
    or      r9, rcx

    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, r9
    add     r13d, r8d
    FLUSH_R9_R10
    jmp     \pfx\()_done

\pfx\()_even_eob:
    cmp     r15d, 63
    jae     \pfx\()_done
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
    jmp     \pfx\()_done

\pfx\()_zero_ac:
    cmp     r13d, 47
    jbe     \pfx\()_zero_put
    FLUSH_R9_R10
\pfx\()_zero_put:
    mov     eax, dword ptr [rsi + OFF_ACMID_EOB]
    mov     edx, eax
    and     edx, 63
    shlx    r12, r12, rax
    shr     eax, 6
    add     r13d, edx
    or      r12, rax
    cmp     r13d, 23
    jbe     \pfx\()_done
    FLUSH_R9_R10
    jmp     \pfx\()_done

\pfx\()_single_ac:
    cmp     r13d, 25
    jbe     \pfx\()_single_go
    FLUSH_R9_R10
\pfx\()_single_go:
    tzcnt   rax, rbx
    mov     edx, eax
    cmp     edx, 16
    jae     \pfx\()_odd_zrl
    movsx   r9, word ptr [rdi + rax*2]
    shl     r9, 4
    add     r9, rdx
    mov     r9d, dword ptr [rsi + r9*4]
    xor     ecx, ecx
    cmp     eax, 62
    cmovb   ecx, dword ptr [rsi + OFF_ACMID_EOB]
    lea     r8d, [r9 + rcx]
    shr     r9d, 6
    shlx    r9, r9, rcx
    shr     ecx, 6
    or      r9, rcx
    shlx    r12, r12, r8
    and     r8d, 63
    or      r12, r9
    add     r13d, r8d
    FLUSH_R9_R10
    jmp     \pfx\()_done

\pfx\()_flush_pre_pair:
    FLUSH_R9_R10
    jmp     \pfx\()_pair_loop

\pfx\()_pair_zrl:
    call    .Lx64_emit_pair_zrl_one
    blsr    rbp, rbx
    jnz     \pfx\()_pair_loop
    jc      \pfx\()_even_eob
    jmp     \pfx\()_odd_tail

\pfx\()_odd_zrl:
    call    .Lx64_odd_zrl
    jmp     \pfx\()_done

\pfx\()_dc_slow:
    call    .Lx64_dc_slow
    jmp     \pfx\()_after_dc

\pfx\()_slow_ac:
    call    .Lx64_slow_ac

\pfx\()_done:
.endm

/* ============================================================================
 * Public: fjpeg_huff_batch_ycc_bmi2 (v4: inlined Y/Chroma + pinned r11d=dc!)
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_ycc_bmi2)
FUNC_TYPE(fjpeg_huff_batch_ycc_bmi2)
.p2align 4
SYM(fjpeg_huff_batch_ycc_bmi2):
    test    r8d, r8d
    jle     .Lycc_empty

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                        /* rsp is 16-byte aligned! */

    mov     qword ptr [rsp +  0], rdi       /* zz_y */
    mov     qword ptr [rsp +  8], rsi       /* nz_y */
    mov     qword ptr [rsp + 16], rdx       /* zz_c */
    mov     qword ptr [rsp + 24], rcx       /* nz_c */
    mov     dword ptr [rsp + 48], r8d       /* count */
    mov     dword ptr [rsp + 52], r9d       /* y_per_mcu */

    mov     rax, qword ptr [rsp + 184]      /* hac_y */
    add     rax, OFF_HUFF_ACMID
    mov     qword ptr [rsp + 32], rax

    mov     rax, qword ptr [rsp + 200]      /* hac_c */
    add     rax, OFF_HUFF_ACMID
    mov     qword ptr [rsp + 40], rax

    mov     rax, qword ptr [rsp + 216]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 60], eax       /* dc_y */

    mov     rax, qword ptr [rsp + 224]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 64], eax       /* dc_cb */

    mov     rax, qword ptr [rsp + 232]
    mov     eax, dword ptr [rax]
    mov     dword ptr [rsp + 68], eax       /* dc_cr */

    mov     rax, qword ptr [rsp + 208]      /* bw */
    mov     r12, qword ptr [rax + OFF_BW_BITBUF]
    mov     r13d, dword ptr [rax + OFF_BW_BITS]
    mov     r14, qword ptr [rax + OFF_BW_RAWPTR]

.p2align 4
.Lycc_mcu_loop:
    /* ---- Y blocks (inlined, pinned r11d = dc_y, separate branch history!) ---- */
    mov     eax, dword ptr [rsp + 52]
    mov     dword ptr [rsp + 56], eax       /* y_rem */
    mov     r11d, dword ptr [rsp + 60]      /* dc_y pinned in r11d! */
    mov     rsi, qword ptr [rsp + 32]       /* ac_mid_y */

.p2align 4
.Lycc_y_loop:
    mov     rdi, qword ptr [rsp +  0]
    mov     rax, qword ptr [rsp +  8]
    mov     rbx, qword ptr [rax]
    lea     rdx, [rdi + 128]
    lea     r8,  [rax + 8]
    mov     qword ptr [rsp +  0], rdx
    mov     qword ptr [rsp +  8], r8
    mov     r10, qword ptr [rsp + 176]      /* hdc_y */
    ENCODE_BLOCK_X64 .Ly
    dec     dword ptr [rsp + 56]
    jnz     .Lycc_y_loop
    mov     dword ptr [rsp + 60], r11d      /* save dc_y once per MCU */

    /* ---- Cb & Cr blocks (compact 2-iter Chroma predictor, zero Y aliasing!) ---- */
    mov     rsi, qword ptr [rsp + 40]       /* ac_mid_c */
    mov     r11d, dword ptr [rsp + 64]      /* dc_cb pinned in r11d */
    mov     dword ptr [rsp + 76], 2

.p2align 4
.Lycc_c_loop:
    mov     rdi, qword ptr [rsp + 16]
    mov     rax, qword ptr [rsp + 24]
    mov     rbx, qword ptr [rax]
    lea     rdx, [rdi + 128]
    lea     r8,  [rax + 8]
    mov     qword ptr [rsp + 16], rdx
    mov     qword ptr [rsp + 24], r8
    mov     r10, qword ptr [rsp + 192]      /* hdc_c */
    ENCODE_BLOCK_X64 .Lc
    cmp     dword ptr [rsp + 76], 2
    jne     .Lycc_cr_done
    mov     dword ptr [rsp + 64], r11d      /* save dc_cb */
    mov     r11d, dword ptr [rsp + 68]      /* load dc_cr */
    mov     dword ptr [rsp + 76], 1
    jmp     .Lycc_c_loop
.Lycc_cr_done:
    mov     dword ptr [rsp + 68], r11d      /* save dc_cr */

    dec     dword ptr [rsp + 48]
    jnz     .Lycc_mcu_loop

    cmp     r13d, 7
    jbe     .Lycc_store_bw
    FLUSH_R9_R10
.Lycc_store_bw:
    mov     rax, qword ptr [rsp + 208]
    mov     qword ptr [rax + OFF_BW_BITBUF], r12
    mov     dword ptr [rax + OFF_BW_BITS], r13d
    mov     qword ptr [rax + OFF_BW_RAWPTR], r14

    mov     rax, qword ptr [rsp + 216]
    mov     edx, dword ptr [rsp + 60]
    mov     dword ptr [rax], edx
    mov     rax, qword ptr [rsp + 224]
    mov     edx, dword ptr [rsp + 64]
    mov     dword ptr [rax], edx
    mov     rax, qword ptr [rsp + 232]
    mov     edx, dword ptr [rsp + 68]
    mov     dword ptr [rax], edx

    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.Lycc_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_ycc_bmi2)

/* ============================================================================
 * Public: fjpeg_huff_batch_gray_bmi2 (v4: inlined zero-call, pinned r11d=dc_y!)
 * ============================================================================ */
.globl SYM(fjpeg_huff_batch_gray_bmi2)
FUNC_TYPE(fjpeg_huff_batch_gray_bmi2)
.p2align 4
SYM(fjpeg_huff_batch_gray_bmi2):
    test    edx, edx
    jle     .Lgray_empty

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                         /* rsp is 16-byte aligned! */

    /* Original [rsp + 8] (p_dc_y) is now at [rsp + 128] */
    mov     qword ptr [rsp +  0], rdi       /* zz_y */
    mov     qword ptr [rsp +  8], rsi       /* nz_y */
    mov     dword ptr [rsp + 16], edx       /* count */
    mov     qword ptr [rsp + 24], rcx       /* hdc_y */
    lea     rsi, [r8 + OFF_HUFF_ACMID]      /* ac_mid_y */
    mov     qword ptr [rsp + 32], r9        /* bw */

    mov     r12, qword ptr [r9 + OFF_BW_BITBUF]
    mov     r13d, dword ptr [r9 + OFF_BW_BITS]
    mov     r14, qword ptr [r9 + OFF_BW_RAWPTR]

    mov     rax, qword ptr [rsp + 128]
    mov     r11d, dword ptr [rax]           /* dc_y pinned in r11d across ALL blocks! */

.p2align 4
.Lgray_loop:
    mov     rdi, qword ptr [rsp +  0]
    mov     rax, qword ptr [rsp +  8]
    mov     rbx, qword ptr [rax]
    lea     rdx, [rdi + 128]
    lea     r8,  [rax + 8]
    mov     qword ptr [rsp +  0], rdx
    mov     qword ptr [rsp +  8], r8
    mov     r10, qword ptr [rsp + 24]
    ENCODE_BLOCK_X64 .Lg
    dec     dword ptr [rsp + 16]
    jnz     .Lgray_loop

    cmp     r13d, 7
    jbe     .Lgray_store_bw
    FLUSH_R9_R10
.Lgray_store_bw:
    mov     rax, qword ptr [rsp + 32]
    mov     qword ptr [rax + OFF_BW_BITBUF], r12
    mov     dword ptr [rax + OFF_BW_BITS], r13d
    mov     qword ptr [rax + OFF_BW_RAWPTR], r14

    mov     rax, qword ptr [rsp + 128]
    mov     dword ptr [rax], r11d

    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.Lgray_empty:
    ret
FUNC_SIZE(fjpeg_huff_batch_gray_bmi2)

/* ============================================================================
 * Public: fjpeg_huff_emit_tokens_fast_bmi2
 *
 * size_t fjpeg_huff_emit_tokens_fast_bmi2(
 *     const fjpeg_tok_t *toks,    // rdi
 *     size_t n_quads,             // rsi
 *     const uint64_t flat[1024],  // rdx  (pre-shifted: (ehufco<<xlen)<<6 | (hlen+xlen))
 *     fjpeg_bitwriter_t *bw)      // rcx  (caller guarantees bw->bits <= 7 and 16B/quad slack)
 * ============================================================================ */
.globl SYM(fjpeg_huff_emit_tokens_fast_bmi2)
FUNC_TYPE(fjpeg_huff_emit_tokens_fast_bmi2)
.p2align 4
SYM(fjpeg_huff_emit_tokens_fast_bmi2):
    test    rsi, rsi
    jz      .Ltok_empty

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    push    rsi                             /* orig_n_quads */
    push    rcx                             /* bw */

    mov     rbx, rsi                        /* rem_quads */
    mov     r15, rdx                        /* flat */
    mov     r12, qword ptr [rcx + OFF_BW_BITBUF]
    mov     r13d, dword ptr [rcx + OFF_BW_BITS]
    mov     r14, qword ptr [rcx + OFF_BW_RAWPTR]

.p2align 4
.Ltok_loop:
    mov     eax, dword ptr [rdi]            /* t0 */
    mov     ecx, dword ptr [rdi + 4]        /* t1 */
    mov     edx, dword ptr [rdi + 8]        /* t2 */
    mov     r8d, dword ptr [rdi + 12]       /* t3 */
    mov     r9d, eax
    or      r9d, ecx
    or      r9d, edx
    or      r9d, r8d
    test    r9d, 0x4000                     /* FJPEG_TOK_RST_FLAG */
    jnz     .Ltok_done

    /* Pair 0+1 -> rax = c01, ebp = l01 */
    mov     r9d, eax
    and     r9d, 0x3FF
    mov     r10, qword ptr [r15 + r9*8]     /* e0 */
    mov     r9d, ecx
    and     r9d, 0x3FF
    mov     r11, qword ptr [r15 + r9*8]     /* e1 */
    shr     eax, 16                         /* xb0 */
    shr     ecx, 16                         /* xb1 */
    lea     ebp, [r10 + r11]                /* low 6 bits = l01 (<= 54 < 64) */
    shr     r10, 6
    or      rax, r10                        /* c0 */
    shlx    rax, rax, r11                   /* c0 << (e1 & 63) */
    shr     r11, 6
    or      rcx, r11                        /* c1 */
    and     ebp, 63                         /* ebp = l01 */
    or      rax, rcx                        /* rax = c01 */

    /* Pair 2+3 -> rdx = c23, ecx = l23 */
    mov     r9d, edx
    and     r9d, 0x3FF
    mov     r10, qword ptr [r15 + r9*8]     /* e2 */
    mov     r9d, r8d
    and     r9d, 0x3FF
    mov     r11, qword ptr [r15 + r9*8]     /* e3 */
    shr     edx, 16                         /* xb2 */
    shr     r8d, 16                         /* xb3 */
    lea     ecx, [r10 + r11]                /* low 6 bits = l23 */
    shr     r10, 6
    or      rdx, r10                        /* c2 */
    shlx    rdx, rdx, r11                   /* c2 << (e3 & 63) */
    shr     r11, 6
    or      r8, r11                         /* c3 */
    and     ecx, 63                         /* ecx = l23 */
    or      rdx, r8                         /* rdx = c23 */

    /* Combine 4 tokens -> ONE movbe flush (99.9%+ hit!) */
    lea     r8d, [rbp + rcx]                /* r8d = l0123 */
    cmp     r8d, 56
    ja      .Ltok_split

    shlx    rax, rax, rcx                   /* c01 << l23 */
    or      rax, rdx                        /* c0123 */
    shlx    r12, r12, r8
    or      r12, rax
    add     r13d, r8d
    FLUSH_R9_R10

    add     rdi, 16
    dec     rbx
    jnz     .Ltok_loop

.Ltok_done:
    pop     rcx                             /* bw */
    pop     rsi                             /* orig_n_quads */
    mov     qword ptr [rcx + OFF_BW_BITBUF], r12
    mov     dword ptr [rcx + OFF_BW_BITS], r13d
    mov     qword ptr [rcx + OFF_BW_RAWPTR], r14

    mov     rax, rsi
    sub     rax, rbx
    shl     rax, 2                          /* return 4 * quads_done */

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.Ltok_split:
    shlx    r12, r12, rbp
    or      r12, rax
    add     r13d, ebp
    FLUSH_R9_R10                            /* preserves rdx (c23) & rcx (l23)! */
    shlx    r12, r12, rcx
    or      r12, rdx
    add     r13d, ecx
    FLUSH_R9_R10
    add     rdi, 16
    dec     rbx
    jnz     .Ltok_loop
    jmp     .Ltok_done

.Ltok_empty:
    xor     eax, eax
    ret
FUNC_SIZE(fjpeg_huff_emit_tokens_fast_bmi2)

#if !defined(__APPLE__)
.section .note.GNU-stack,"",@progbits
#endif
#endif
