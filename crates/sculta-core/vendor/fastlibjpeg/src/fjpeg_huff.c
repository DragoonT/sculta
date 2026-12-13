#include "fjpeg_huff_inline.h"

#include <stddef.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__aarch64__)) && !defined(_WIN32)
/* Compile-time ABI offset checks matching src/fjpeg_huff_x64.S and src/fjpeg_huff_arm64.S */
_Static_assert(offsetof(fjpeg_bitwriter_t, bitbuf)  == 0,    "OFF_BW_BITBUF");
_Static_assert(offsetof(fjpeg_bitwriter_t, bits)    == 8,    "OFF_BW_BITS");
_Static_assert(offsetof(fjpeg_bitwriter_t, raw_ptr) == 16,   "OFF_BW_RAWPTR");
_Static_assert(offsetof(fjpeg_huff_t, ehufco)       == 280,  "OFF_HUFF_EHUFCO");
_Static_assert(offsetof(fjpeg_huff_t, ehufsi)       == 1304, "OFF_HUFF_EHUFSI");
_Static_assert(offsetof(fjpeg_huff_t, eob_packed)   == 1560, "OFF_HUFF_EOB");
_Static_assert(offsetof(fjpeg_huff_t, zrl_packed)   == 1564, "OFF_HUFF_ZRL");
_Static_assert(offsetof(fjpeg_huff_t, dc_lut) + 256 * sizeof(uint32_t) == 2624, "OFF_HUFF_DCMID");
_Static_assert(offsetof(fjpeg_huff_t, ac_lut) + 1024 * sizeof(uint32_t) == 7744, "OFF_HUFF_ACMID");
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

/* ---------------- 0xFF Byte-Stuffers ---------------- */

uint8_t *fjpeg_stuff_ff_scalar(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    while (src + 8 <= end) {
        uint64_t w;
        memcpy(&w, src, 8);
        uint64_t has_ff = ((w & 0x7F7F7F7F7F7F7F7FULL) + 0x0101010101010101ULL) & w & 0x8080808080808080ULL;
        memcpy(dst, &w, 8);
        if (FJPEG_LIKELY(has_ff == 0)) {
            dst += 8;
            src += 8;
        } else {
            int k = __builtin_ctzll(has_ff) >> 3;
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

#if defined(__aarch64__) || defined(_M_ARM64)
uint8_t *fjpeg_stuff_ff_neon(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    const uint8x16_t vff = vdupq_n_u8(0xFF);

    /* 32-byte 2x-unrolled loop: 1 vmaxvq_u8 across 32B (88%+ no-0xFF fast path) */
    while (src + 32 <= end) {
        uint8x16_t v0 = vld1q_u8(src);
        uint8x16_t v1 = vld1q_u8(src + 16);
        vst1q_u8(dst, v0);
        vst1q_u8(dst + 16, v1);
        if (FJPEG_LIKELY(vmaxvq_u8(vmaxq_u8(v0, v1)) != 0xFF)) {
            dst += 32;
            src += 32;
        } else {
            uint64_t m0 = vget_lane_u64(
                vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(v0, vff)), 4)), 0);
            int k;
            if (m0 != 0) {
                k = __builtin_ctzll(m0) >> 2;
            } else {
                uint64_t m1 = vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(v1, vff)), 4)), 0);
                k = 16 + (__builtin_ctzll(m1) >> 2);
            }
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    while (src + 16 <= end) {
        uint8x16_t v0 = vld1q_u8(src);
        vst1q_u8(dst, v0);
        if (FJPEG_LIKELY(vmaxvq_u8(v0) != 0xFF)) {
            dst += 16;
            src += 16;
        } else {
            uint64_t m0 = vget_lane_u64(
                vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(v0, vff)), 4)), 0);
            int k = __builtin_ctzll(m0) >> 2;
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
#endif

/* ---------------- Bitwriter lifecycle (Bottom-aligned invariant) ---------------- */

void fjpeg_bw_init(fjpeg_bitwriter_t *bw, uint8_t *raw_buf, size_t raw_cap,
                   uint8_t *out_buf, size_t out_cap, int isa)
{
    bw->bitbuf = 0;
    bw->bits = 0;
    bw->raw_base = raw_buf;
    bw->raw_ptr = raw_buf;
    bw->raw_flush_limit = raw_buf + (raw_cap >= 32768 ? raw_cap - 16384 : (raw_cap >= 24576 ? raw_cap - 12288 : (raw_cap > 2048 ? raw_cap - 1536 : raw_cap / 2)));
    bw->out_ptr = out_buf;
    bw->out_end = out_buf + out_cap;
    bw->overflow = 0;
    bw->isa = isa;
}

void fjpeg_bw_flush_raw(fjpeg_bitwriter_t *bw) {
    size_t len = (size_t)(bw->raw_ptr - bw->raw_base);
    if (len == 0) return;
    if (FJPEG_UNLIKELY(bw->overflow || !bw->out_ptr || bw->out_ptr + 2 * len + 64 > bw->out_end)) {
        bw->overflow = 1;
        bw->raw_ptr = bw->raw_base;
        return;
    }
    switch (bw->isa) {
#if defined(__aarch64__) || defined(_M_ARM64)
        case FJPEG_ISA_NEON:
            bw->out_ptr = fjpeg_stuff_ff_neon(bw->out_ptr, bw->raw_base, len);
            break;
#endif
#if defined(__x86_64__) || defined(_M_X64)
        case FJPEG_ISA_AVX512:
            bw->out_ptr = fjpeg_stuff_ff_avx512(bw->out_ptr, bw->raw_base, len);
            break;
        case FJPEG_ISA_AVX2:
            bw->out_ptr = fjpeg_stuff_ff_avx2(bw->out_ptr, bw->raw_base, len);
            break;
#endif
        default:
            bw->out_ptr = fjpeg_stuff_ff_scalar(bw->out_ptr, bw->raw_base, len);
            break;
    }
    bw->raw_ptr = bw->raw_base;
}

void fjpeg_bw_flush_complete_bytes(fjpeg_bitwriter_t *bw) {
    if (bw->bits >= 8u) {
        uint64_t top = bw->bitbuf << (64u - bw->bits);
        uint64_t be = FJPEG_BSWAP64(top);
        memcpy(bw->raw_ptr, &be, 8);
        bw->raw_ptr += (bw->bits >> 3);
        bw->bits &= 7u;
    }
}

void fjpeg_bw_append_raw_shifted(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const uint8_t *FJPEG_RESTRICT src,
    size_t len,
    uint64_t tail_buf,
    uint32_t tail_bits)
{
    if (FJPEG_UNLIKELY(bw->overflow || bw->out_ptr + 2 * len + 64 > bw->out_end)) {
        bw->overflow = 1;
        return;
    }
    uint32_t s = bw->bits;
    if (s == 0u) {
        if (len > 0) {
            switch (bw->isa) {
#if defined(__aarch64__) || defined(_M_ARM64)
                case FJPEG_ISA_NEON:
                    bw->out_ptr = fjpeg_stuff_ff_neon(bw->out_ptr, src, len);
                    break;
#endif
#if defined(__x86_64__) || defined(_M_X64)
                case FJPEG_ISA_AVX512:
                    bw->out_ptr = fjpeg_stuff_ff_avx512(bw->out_ptr, src, len);
                    break;
                case FJPEG_ISA_AVX2:
                    bw->out_ptr = fjpeg_stuff_ff_avx2(bw->out_ptr, src, len);
                    break;
#endif
                default:
                    bw->out_ptr = fjpeg_stuff_ff_scalar(bw->out_ptr, src, len);
                    break;
            }
        }
        bw->bitbuf = tail_bits ? (tail_buf & ((1ULL << tail_bits) - 1ULL)) : 0ULL;
        bw->bits = tail_bits;
        return;
    }

    uint8_t *dst = bw->out_ptr;
    const uint32_t rs = 64u - s;
    const uint8_t *end = src + len;
    uint64_t bitbuf = bw->bitbuf & ((1ULL << s) - 1ULL);
    uint32_t bits = s;

#if defined(__aarch64__) || defined(_M_ARM64)
    if (bw->isa == FJPEG_ISA_NEON && len >= 33u) {
        /* Emit byte 0 so src[-1] is always valid for 32-byte/16-byte SIMD shifted stuffing */
        uint8_t b0 = (uint8_t)((bitbuf << (8u - s)) | ((uint64_t)src[0] >> s));
        *dst++ = b0;
        if (FJPEG_UNLIKELY(b0 == 0xFF)) *dst++ = 0x00;
        src++;
        const int8x16_t v_rsh = vdupq_n_s8(-(int8_t)s);
        const int8x16_t v_lsh = vdupq_n_s8((int8_t)(8u - s));
        const uint8x16_t vff  = vdupq_n_u8(0xFF);
        while (src + 32 <= end) {
            uint8x16_t c0 = vld1q_u8(src),      p0 = vld1q_u8(src - 1);
            uint8x16_t c1 = vld1q_u8(src + 16), p1 = vld1q_u8(src + 15);
            uint8x16_t o0 = vorrq_u8(vshlq_u8(c0, v_rsh), vshlq_u8(p0, v_lsh));
            uint8x16_t o1 = vorrq_u8(vshlq_u8(c1, v_rsh), vshlq_u8(p1, v_lsh));
            vst1q_u8(dst, o0);
            vst1q_u8(dst + 16, o1);
            if (FJPEG_LIKELY(vmaxvq_u8(vmaxq_u8(o0, o1)) != 0xFF)) {
                dst += 32;
                src += 32;
            } else {
                uint64_t m0 = vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(o0, vff)), 4)), 0);
                int k;
                if (m0 != 0) {
                    k = __builtin_ctzll(m0) >> 2;
                } else {
                    uint64_t m1 = vget_lane_u64(
                        vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(o1, vff)), 4)), 0);
                    k = 16 + (__builtin_ctzll(m1) >> 2);
                }
                dst[k + 1] = 0x00;
                dst += k + 2;
                src += k + 1;
            }
        }
        while (src + 16 <= end) {
            uint8x16_t cur  = vld1q_u8(src);
            uint8x16_t prev = vld1q_u8(src - 1);
            uint8x16_t out  = vorrq_u8(vshlq_u8(cur, v_rsh), vshlq_u8(prev, v_lsh));
            vst1q_u8(dst, out);
            if (FJPEG_LIKELY(vmaxvq_u8(out) != 0xFF)) {
                dst += 16;
                src += 16;
            } else {
                uint64_t m0 = vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(out, vff)), 4)), 0);
                int k = __builtin_ctzll(m0) >> 2;
                dst[k + 1] = 0x00;
                dst += k + 2;
                src += k + 1;
            }
        }
        bitbuf = (uint64_t)src[-1];
    } else
#elif defined(__x86_64__) || defined(_M_X64)
    if (bw->isa == FJPEG_ISA_AVX512 && len >= 65u) {
        uint8_t b0 = (uint8_t)((bitbuf << (8u - s)) | ((uint64_t)src[0] >> s));
        *dst++ = b0;
        if (FJPEG_UNLIKELY(b0 == 0xFF)) *dst++ = 0x00;
        const uint8_t *sp = src + 1;
        dst = fjpeg_stuff_ff_shifted_avx512(dst, &sp, end, s);
        src = sp;
        bitbuf = (uint64_t)src[-1];
    } else if (bw->isa == FJPEG_ISA_AVX2 && len >= 65u) {
        uint8_t b0 = (uint8_t)((bitbuf << (8u - s)) | ((uint64_t)src[0] >> s));
        *dst++ = b0;
        if (FJPEG_UNLIKELY(b0 == 0xFF)) *dst++ = 0x00;
        const uint8_t *sp = src + 1;
        dst = fjpeg_stuff_ff_shifted_avx2(dst, &sp, end, s);
        src = sp;
        bitbuf = (uint64_t)src[-1];
    } else
#endif
    {
        uint64_t carry = bitbuf << rs;
        while (src + 8 <= end) {
            uint64_t raw;
            memcpy(&raw, src, 8);
            uint64_t w = FJPEG_BSWAP64(raw);
            uint64_t out_be = carry | (w >> s);
            carry = w << rs;
            uint64_t out_le = FJPEG_BSWAP64(out_be);
            uint64_t has_ff = ((out_le & 0x7F7F7F7F7F7F7F7FULL) + 0x0101010101010101ULL) & out_le & 0x8080808080808080ULL;
            memcpy(dst, &out_le, 8);
            if (FJPEG_LIKELY(has_ff == 0)) {
                dst += 8;
            } else {
                for (int b = 7; b >= 0; b--) {
                    uint8_t byte = (uint8_t)(out_be >> (b * 8));
                    *dst++ = byte;
                    if (FJPEG_UNLIKELY(byte == 0xFF)) *dst++ = 0x00;
                }
            }
            src += 8;
        }
        bitbuf = carry >> rs;
    }
    while (src < end) {
        bitbuf = (bitbuf << 8) | (uint64_t)(*src++);
        uint8_t byte = (uint8_t)(bitbuf >> s);
        *dst++ = byte;
        if (FJPEG_UNLIKELY(byte == 0xFF)) *dst++ = 0x00;
    }
    if (tail_bits > 0u) {
        bitbuf = (bitbuf << tail_bits) | (tail_buf & ((1ULL << tail_bits) - 1ULL));
        bits += tail_bits;
        if (bits >= 8u) {
            bits -= 8u;
            uint8_t byte = (uint8_t)(bitbuf >> bits);
            *dst++ = byte;
            if (FJPEG_UNLIKELY(byte == 0xFF)) *dst++ = 0x00;
        }
    }
    bw->bitbuf = bitbuf;
    bw->bits = bits;
    bw->out_ptr = dst;
}

void fjpeg_bw_pad_and_flush(fjpeg_bitwriter_t *bw) {
    if (bw->bits >= 8) {
        uint64_t top = bw->bitbuf << (64u - bw->bits);
        uint64_t be = FJPEG_BSWAP64(top);
        memcpy(bw->raw_ptr, &be, 8);
        bw->raw_ptr += (bw->bits >> 3);
        bw->bits &= 7u;
    }
    if (bw->bits > 0) {
        uint32_t pad = 8u - bw->bits;
        uint8_t last_byte = (uint8_t)((bw->bitbuf << pad) | ((1u << pad) - 1u));
        *bw->raw_ptr++ = last_byte;
        bw->bitbuf = 0;
        bw->bits = 0;
    }
    fjpeg_bw_flush_raw(bw);
}

void fjpeg_bw_emit_restart(fjpeg_bitwriter_t *bw, int rst_num) {
    fjpeg_bw_pad_and_flush(bw);
    if (FJPEG_UNLIKELY(bw->overflow || !bw->out_ptr || bw->out_ptr + 2 > bw->out_end)) {
        bw->overflow = 1;
        return;
    }
    *bw->out_ptr++ = 0xFF;
    *bw->out_ptr++ = (uint8_t)(0xD0 + (rst_num & 7));
}

/* ---------------- Cold Slow-Block AC Encoder (handles ZRL run>=16 or |val|>63) ---------------- */

FJPEG_COLD_PM void fjpeg_huff_encode_dc_slow(
    fjpeg_bw_state_t *FJPEG_RESTRICT st,
    int diff,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc)
{
    uint64_t bitbuf = st->bitbuf;
    uint32_t bits = st->bits;
    int32_t m = diff >> 31;
    uint32_t av = (uint32_t)((diff ^ m) - m);
    uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
    uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
    uint32_t hlen = h_dc->ehufsi[nbits];
    uint32_t comb = (h_dc->ehufco[nbits] << nbits) | extra;
    BWB_PUT(bitbuf, bits, comb, hlen + nbits);
    st->bitbuf = bitbuf;
    st->bits = bits;
}

FJPEG_COLD_PM void fjpeg_huff_encode_ac_slow_tail(
    fjpeg_bw_state_t *FJPEG_RESTRICT st,
    const int16_t *FJPEG_RESTRICT ac_zz,
    uint64_t ac_mask,
    int next_exp,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    uint64_t bitbuf = st->bitbuf;
    uint32_t bits = st->bits;
    uint8_t *raw_ptr = st->raw_ptr;
    const uint32_t *FJPEG_RESTRICT ac_lut = h_ac->ac_lut;

    if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }

    do {
        int i0 = __builtin_ctzll(ac_mask);
        ac_mask &= ac_mask - 1;
        uint32_t r0 = (uint32_t)(i0 - next_exp);
        next_exp = i0 + 1;
        uint32_t vo0 = (uint32_t)(ac_zz[i0] + 64);
        if (FJPEG_LIKELY(((r0 >> 4) | (vo0 >> 7)) == 0)) {
            BWB_PUT_PACKED(bitbuf, bits, ac_lut[(vo0 << 4) | r0]);
            BWB_FLUSH(bitbuf, bits, raw_ptr);
        } else {
            BWB_EMIT_AC_SLOW(bitbuf, bits, raw_ptr, (int)r0, (int)vo0 - 64, h_ac);
        }
    } while (ac_mask);

    if (next_exp < 63) {
        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BWB_FLUSH(bitbuf, bits, raw_ptr);
    }

    st->bitbuf = bitbuf;
    st->bits = bits;
    st->raw_ptr = raw_ptr;
}

/* ---------------- External Wrappers (used by scalar fallback) ---------------- */

void fjpeg_huff_encode_block(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) {
        fjpeg_bw_flush_raw(bw);
    }
    fjpeg_huff_encode_block_inline(&bw->bitbuf, &bw->bits, &bw->raw_ptr,
                                   zz, nzmask, last_dc, h_dc, h_ac);
}

fjpeg_tok_t *fjpeg_record_block_tokens(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t zz[64],
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257])
{
    return fjpeg_record_block_tokens_inline(dst, zz, nzmask, last_dc, is_chroma, freq_dc, freq_ac);
}

/* ---------------- Fast Bottom-Aligned Pass-2 Token Emitter ---------------- */

void fjpeg_huff_emit_tokens(
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    const fjpeg_tok_t *FJPEG_RESTRICT toks,
    size_t n_toks,
    const fjpeg_huff_t *h_dc_y,
    const fjpeg_huff_t *h_ac_y,
    const fjpeg_huff_t *h_dc_c,
    const fjpeg_huff_t *h_ac_c)
{
    /* Pre-shifted 64-bit flat LUT:
     *   bits [5:0]  = ehufsi[s] + xlen  (1..27; pair sum <= 54 < 64!)
     *   bits [63:6] = ehufco[s] << xlen (low xlen bits are 0 -> OR directly with extra_bits!)
     * Eliminates ALL per-token extra_len extraction, shift-by-xlen, and hlen+xlen addition!
     */
    FJPEG_ALIGN(64) uint64_t flat[1024];
    const fjpeg_huff_t *tbls[4] = { h_dc_y, h_ac_y, h_dc_c, h_ac_c };
    for (int t = 0; t < 4; t++) {
        for (int s = 0; s < 256; s++) {
            uint32_t hlen = tbls[t]->ehufsi[s];
            uint32_t xlen = (uint32_t)(s & 15);
            uint64_t pre  = (uint64_t)tbls[t]->ehufco[s] << xlen;
            flat[(t << 8) + s] = (pre << 6) | (uint64_t)(hlen + xlen);
        }
    }

    fjpeg_bw_flush_complete_bytes(bw);

    size_t i = 0;
    while (i + 3 < n_toks) {
        if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) {
            fjpeg_bw_flush_raw(bw);
        }
        size_t avail_bytes = (bw->raw_ptr < bw->raw_flush_limit)
                               ? (size_t)(bw->raw_flush_limit - bw->raw_ptr)
                               : 0u;
        size_t max_quads = avail_bytes >> 4; /* <= 16 bytes emitted per 4 tokens */
        size_t rem_quads = (n_toks - i) >> 2;
        if (max_quads > rem_quads) max_quads = rem_quads;

        if (FJPEG_LIKELY(max_quads > 0u)) {
            size_t done = 0;
#if defined(__aarch64__) && !defined(_WIN32) && !defined(FJPEG_NO_ARM64_ASM)
            if (bw->isa == FJPEG_ISA_NEON) {
                done = fjpeg_huff_emit_tokens_fast_arm64(toks + i, max_quads, flat, bw);
            } else
#elif defined(__x86_64__) && !defined(_WIN32) && !defined(FJPEG_NO_X64_ASM)
            if (bw->isa == FJPEG_ISA_AVX2 || bw->isa == FJPEG_ISA_AVX512) {
                done = fjpeg_huff_emit_tokens_fast_bmi2(toks + i, max_quads, flat, bw);
            } else
#endif
            {
                uint64_t bitbuf = bw->bitbuf;
                uint32_t bits = bw->bits;
                uint8_t *raw_ptr = bw->raw_ptr;
                const fjpeg_tok_t *p = toks + i;
                for (size_t q = 0; q < max_quads; q++) {
                    uint32_t t0 = p[0], t1 = p[1], t2 = p[2], t3 = p[3];
                    if (FJPEG_UNLIKELY((t0 | t1 | t2 | t3) & FJPEG_TOK_RST_FLAG)) break;
                    uint64_t e0 = flat[t0 & 0x3FFu];
                    uint64_t e1 = flat[t1 & 0x3FFu];
                    uint64_t e2 = flat[t2 & 0x3FFu];
                    uint64_t e3 = flat[t3 & 0x3FFu];
                    uint64_t c0 = (e0 >> 6) | (uint64_t)(t0 >> 16);
                    uint64_t c1 = (e1 >> 6) | (uint64_t)(t1 >> 16);
                    uint64_t c2 = (e2 >> 6) | (uint64_t)(t2 >> 16);
                    uint64_t c3 = (e3 >> 6) | (uint64_t)(t3 >> 16);
                    uint64_t c01 = (c0 << (e1 & 63u)) | c1;
                    uint32_t l01 = (uint32_t)((e0 + e1) & 63u);
                    uint64_t c23 = (c2 << (e3 & 63u)) | c3;
                    uint32_t l23 = (uint32_t)((e2 + e3) & 63u);
                    uint32_t l0123 = l01 + l23;
                    if (FJPEG_LIKELY(l0123 <= 56u)) {
                        uint64_t c0123 = (c01 << l23) | c23;
                        bitbuf = (bitbuf << l0123) | c0123;
                        bits += l0123;
                        BWB_FLUSH(bitbuf, bits, raw_ptr);
                    } else {
                        bitbuf = (bitbuf << l01) | c01;
                        bits += l01;
                        BWB_FLUSH(bitbuf, bits, raw_ptr);
                        bitbuf = (bitbuf << l23) | c23;
                        bits += l23;
                        BWB_FLUSH(bitbuf, bits, raw_ptr);
                    }
                    p += 4;
                    done += 4;
                }
                bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
            }
            i += done;
            if (done == max_quads * 4u) continue;
        }

        /* Stopped on a restart marker within the next 4 tokens (or tiny raw buffer) */
        for (int k = 0; k < 4 && i < n_toks; k++) {
            if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) fjpeg_bw_flush_raw(bw);
            uint32_t tk = toks[i++];
            if (tk & FJPEG_TOK_RST_FLAG) {
                fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
            } else {
                uint64_t e = flat[tk & 0x3FFu];
                uint32_t len = (uint32_t)(e & 63u);
                uint64_t comb = (e >> 6) | (uint64_t)(tk >> 16);
                BWB_PUT(bw->bitbuf, bw->bits, comb, len);
                BWB_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
            }
        }
    }

    while (i < n_toks) {
        if (FJPEG_UNLIKELY(bw->raw_ptr >= bw->raw_flush_limit)) fjpeg_bw_flush_raw(bw);
        uint32_t tk = toks[i++];
        if (tk & FJPEG_TOK_RST_FLAG) {
            fjpeg_bw_emit_restart(bw, (int)(tk & 7u));
        } else {
            uint64_t e = flat[tk & 0x3FFu];
            uint32_t len = (uint32_t)(e & 63u);
            uint64_t comb = (e >> 6) | (uint64_t)(tk >> 16);
            BWB_PUT(bw->bitbuf, bw->bits, comb, len);
            BWB_FLUSH(bw->bitbuf, bw->bits, bw->raw_ptr);
        }
    }
}
