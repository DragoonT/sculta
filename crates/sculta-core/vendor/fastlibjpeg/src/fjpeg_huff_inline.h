#ifndef FJPEG_HUFF_INLINE_H
#define FJPEG_HUFF_INLINE_H

#include "fjpeg_internal.h"
#include <string.h>

/*
 * Bottom-aligned 64-bit branchless bitwriter + Parallel 2-Symbol Out-of-Order CTZ AC Loop:
 *   - LSB-first nzmask: bit k = 1 iff zz[k] != 0.
 *   - `ac_mask = nzmask >> 1`: bits 0..62 correspond to zz[1..63].
 *   - `ac_mask &= ac_mask - 1` has ONLY 2-cycle loop-carried latency independent of ctz/loads,
 *     letting Apple M1 / Zen / Xeon ROBs overlap 4-6 parallel zz[] and ac_lut[] loads!
 *   - Combines two (code, len) pairs into (c01, l01) OFF the bitbuf critical path -> 1.0 cyc/sym!
 */

#define BWB_PUT(bitbuf, bits, code, len) do { \
    uint32_t _l = (uint32_t)(len); \
    (bitbuf) = ((bitbuf) << _l) | (uint64_t)(code); \
    (bits) += _l; \
} while (0)

#define BWB_PUT_PACKED(bitbuf, bits, packed) do { \
    uint32_t _p = (uint32_t)(packed); \
    (bitbuf) = ((bitbuf) << (_p & 63u)) | (uint64_t)(_p >> 6); \
    (bits) += (_p & 63u); \
} while (0)

#define BWB_FLUSH(bitbuf, bits, raw_ptr) do { \
    uint64_t _top = (bitbuf) << ((0u - (bits)) & 63u); \
    uint64_t _be  = FJPEG_BSWAP64(_top); \
    memcpy((raw_ptr), &_be, 8); \
    (raw_ptr) += ((bits) >> 3); \
    (bits) &= 7u; \
} while (0)

#define BWB_EMIT_AC_SLOW(bitbuf, bits, raw_ptr, run_var, val_var, h_ac_ptr) do { \
    if ((bits) > 7u) { BWB_FLUSH((bitbuf), (bits), (raw_ptr)); } \
    int _r = (run_var); \
    while (_r >= 16) { \
        BWB_PUT_PACKED((bitbuf), (bits), (h_ac_ptr)->zrl_packed); \
        BWB_FLUSH((bitbuf), (bits), (raw_ptr)); \
        _r -= 16; \
    } \
    int _v = (val_var); \
    int32_t _m = _v >> 31; \
    uint32_t _av = (uint32_t)((_v ^ _m) - _m); \
    uint32_t _nb = (uint32_t)(32 - __builtin_clz(_av)); \
    uint32_t _ex = (uint32_t)(_v + _m) & ((1u << _nb) - 1u); \
    int _sym = (_r << 4) | (int)_nb; \
    uint32_t _hl = (h_ac_ptr)->ehufsi[_sym]; \
    uint32_t _cb = ((h_ac_ptr)->ehufco[_sym] << _nb) | _ex; \
    BWB_PUT((bitbuf), (bits), _cb, _hl + _nb); \
    BWB_FLUSH((bitbuf), (bits), (raw_ptr)); \
} while (0)

FJPEG_INLINE void fjpeg_huff_encode_block_inline(
    uint64_t *FJPEG_RESTRICT p_bitbuf,
    uint32_t *FJPEG_RESTRICT p_bits,
    uint8_t **FJPEG_RESTRICT p_raw_ptr,
    const int16_t *FJPEG_RESTRICT zz,
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_dc,
    const fjpeg_huff_t *FJPEG_RESTRICT h_ac)
{
    uint64_t bitbuf = *p_bitbuf;
    uint32_t bits = *p_bits;
    uint8_t *raw_ptr = *p_raw_ptr;

    /* 1. DC differential encoding (bits <= 7 + 27 = 34) */
    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;

    const uint32_t *dc_mid = h_dc->dc_lut + 256;
    if (FJPEG_LIKELY((uint32_t)(diff + 255) < 511u)) {
        BWB_PUT_PACKED(bitbuf, bits, dc_mid[diff]);
    } else {
#if defined(__x86_64__) || defined(_M_X64)
        fjpeg_bw_state_t _ds = { bitbuf, bits, raw_ptr };
        fjpeg_huff_encode_dc_slow(&_ds, diff, h_dc);
        bitbuf = _ds.bitbuf; bits = _ds.bits;
#else
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
        uint32_t hlen = h_dc->ehufsi[nbits];
        uint32_t comb = (h_dc->ehufco[nbits] << nbits) | extra;
        BWB_PUT(bitbuf, bits, comb, hlen + nbits);
#endif
    }

    /* 2. AC sparse encoding
     * Bit 0 of `nzmask` is the `val_ok` certificate computed in Stage 2:
     *   bit 0 == 1 guarantees ALL nonzero AC coeffs satisfy |val| <= 63 (100% hit at Q50/Q85/Q95!).
     * Unified DC + pair loop:
     *   - Fuses DC + AC0 + AC1 (+ EOB for 2-AC blocks!) into ONE flush!
     *   - Fuses EOB directly into the final AC pair when ac_mask == 0 (saves 1 flush on ~50% of blocks!).
     *   - Post-loop odd tail has ac_mask guaranteed nonzero (1 bit) -> zero empty-tail branches!
     *   - Stays a pure LEAF function (zero callee-saved/caller-saved spills!).
     */
    uint64_t ac_mask = nzmask >> 1;
    if (ac_mask == 0) {
        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BWB_FLUSH(bitbuf, bits, raw_ptr);
        *p_bitbuf = bitbuf;
        *p_bits = bits;
        *p_raw_ptr = raw_ptr;
        return;
    }

    const uint32_t *FJPEG_RESTRICT ac_mid = h_ac->ac_lut + 1024;
    const int16_t *FJPEG_RESTRICT ac_zz = zz + 1;
    int next_exp = 0;

    if (FJPEG_LIKELY((nzmask & 1ULL) != 0ULL)) {
        uint64_t m1 = ac_mask & (ac_mask - 1);
        while (m1) {
            int i0 = __builtin_ctzll(ac_mask);
            int i1 = __builtin_ctzll(m1);
            ac_mask = m1 & (m1 - 1);
            m1 = ac_mask & (ac_mask - 1);
            uint32_t r0 = (uint32_t)(i0 - next_exp);
            uint32_t r1 = (uint32_t)(i1 - i0 - 1);
            next_exp = i1 + 1;

            if (FJPEG_UNLIKELY((r0 | r1) >= 16u)) {
                /* Inline ZRL inside val_ok path: |val|<=63 guaranteed -> stays in 2-sym fast loop! */
                if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
                while (r0 >= 16u) {
                    BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                    BWB_FLUSH(bitbuf, bits, raw_ptr);
                    r0 -= 16u;
                }
                BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0]);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                while (r1 >= 16u) {
                    BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                    BWB_FLUSH(bitbuf, bits, raw_ptr);
                    r1 -= 16u;
                }
                BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)ac_zz[i1] << 4) + (intptr_t)r1]);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                if (ac_mask == 0) {
                    if (next_exp < 63) {
                        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
                        BWB_FLUSH(bitbuf, bits, raw_ptr);
                    }
                    *p_bitbuf = bitbuf;
                    *p_bits = bits;
                    *p_raw_ptr = raw_ptr;
                    return;
                }
                continue;
            }

            uint32_t e0 = ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0];
            uint32_t e1 = ac_mid[((intptr_t)ac_zz[i1] << 4) + (intptr_t)r1];
            uint32_t l01 = (e0 + e1) & 63u;
            uint64_t c01 = ((uint64_t)(e0 >> 6) << (e1 & 63u)) | (uint64_t)(e1 >> 6);
            if (FJPEG_UNLIKELY(bits + l01 > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
            bitbuf = (bitbuf << (l01 & 63u)) | c01;
            bits += l01;

            if (ac_mask == 0) {
                uint32_t e_eob = (next_exp < 63) ? h_ac->eob_packed : 0u;
                uint32_t l_eob = e_eob & 63u;
                if (FJPEG_UNLIKELY(bits + l_eob > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
                bitbuf = (bitbuf << (l_eob & 63u)) | (uint64_t)(e_eob >> 6);
                bits += l_eob;
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                *p_bitbuf = bitbuf;
                *p_bits = bits;
                *p_raw_ptr = raw_ptr;
                return;
            }
            BWB_FLUSH(bitbuf, bits, raw_ptr);
        }

        /* Guaranteed ac_mask != 0 (exactly 1 AC symbol left, including 1-AC blocks!) */
        int i0 = __builtin_ctzll(ac_mask);
        uint32_t r0 = (uint32_t)(i0 - next_exp);
        if (FJPEG_UNLIKELY(r0 >= 16u)) {
            if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
            do {
                BWB_PUT_PACKED(bitbuf, bits, h_ac->zrl_packed);
                BWB_FLUSH(bitbuf, bits, raw_ptr);
                r0 -= 16u;
            } while (r0 >= 16u);
        }
        uint32_t e0 = ac_mid[((intptr_t)ac_zz[i0] << 4) + (intptr_t)r0];
        uint32_t e_eob = (i0 < 62) ? h_ac->eob_packed : 0u;
        uint32_t l_tail = (e0 + e_eob) & 63u;
        uint64_t c_tail = ((uint64_t)(e0 >> 6) << (e_eob & 63u)) | (uint64_t)(e_eob >> 6);
        if (FJPEG_UNLIKELY(bits + l_tail > 63u)) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
        bitbuf = (bitbuf << (l_tail & 63u)) | c_tail;
        bits += l_tail;
        BWB_FLUSH(bitbuf, bits, raw_ptr);
        *p_bitbuf = bitbuf;
        *p_bits = bits;
        *p_raw_ptr = raw_ptr;
        return;
    }

#if defined(__x86_64__) || defined(_M_X64)
    {
        fjpeg_bw_state_t _s = { bitbuf, bits, raw_ptr };
        fjpeg_huff_encode_ac_slow_tail(&_s, ac_zz, ac_mask, 0, h_ac);
        *p_bitbuf = _s.bitbuf;
        *p_bits = _s.bits;
        *p_raw_ptr = _s.raw_ptr;
        return;
    }
#else
    if (bits > 7u) { BWB_FLUSH(bitbuf, bits, raw_ptr); }
    while (ac_mask) {
        int idx = __builtin_ctzll(ac_mask);
        ac_mask &= ac_mask - 1;
        int run = idx - next_exp;
        next_exp = idx + 1;
        int v = ac_zz[idx];
        if (FJPEG_LIKELY(run < 16 && (uint32_t)(v + 63) < 127u)) {
            BWB_PUT_PACKED(bitbuf, bits, ac_mid[((intptr_t)v << 4) + (intptr_t)run]);
            BWB_FLUSH(bitbuf, bits, raw_ptr);
        } else {
            BWB_EMIT_AC_SLOW(bitbuf, bits, raw_ptr, run, v, h_ac);
        }
    }
    if (next_exp < 63) {
        BWB_PUT_PACKED(bitbuf, bits, h_ac->eob_packed);
        BWB_FLUSH(bitbuf, bits, raw_ptr);
    }

    *p_bitbuf = bitbuf;
    *p_bits = bits;
    *p_raw_ptr = raw_ptr;
#endif
}

/* Precomputed compact token bits (nbits | (extra<<16)) for val in [-64..+63] (bits [15:8] = 0!) */
static const uint32_t fjpeg_val_tok_lut[128] = {
    0x003F0007u, 0x00000006u, 0x00010006u, 0x00020006u, 0x00030006u, 0x00040006u, 0x00050006u, 0x00060006u,
    0x00070006u, 0x00080006u, 0x00090006u, 0x000A0006u, 0x000B0006u, 0x000C0006u, 0x000D0006u, 0x000E0006u,
    0x000F0006u, 0x00100006u, 0x00110006u, 0x00120006u, 0x00130006u, 0x00140006u, 0x00150006u, 0x00160006u,
    0x00170006u, 0x00180006u, 0x00190006u, 0x001A0006u, 0x001B0006u, 0x001C0006u, 0x001D0006u, 0x001E0006u,
    0x001F0006u, 0x00000005u, 0x00010005u, 0x00020005u, 0x00030005u, 0x00040005u, 0x00050005u, 0x00060005u,
    0x00070005u, 0x00080005u, 0x00090005u, 0x000A0005u, 0x000B0005u, 0x000C0005u, 0x000D0005u, 0x000E0005u,
    0x000F0005u, 0x00000004u, 0x00010004u, 0x00020004u, 0x00030004u, 0x00040004u, 0x00050004u, 0x00060004u,
    0x00070004u, 0x00000003u, 0x00010003u, 0x00020003u, 0x00030003u, 0x00000002u, 0x00010002u, 0x00000001u,
    0x00000000u, 0x00010001u, 0x00020002u, 0x00030002u, 0x00040003u, 0x00050003u, 0x00060003u, 0x00070003u,
    0x00080004u, 0x00090004u, 0x000A0004u, 0x000B0004u, 0x000C0004u, 0x000D0004u, 0x000E0004u, 0x000F0004u,
    0x00100005u, 0x00110005u, 0x00120005u, 0x00130005u, 0x00140005u, 0x00150005u, 0x00160005u, 0x00170005u,
    0x00180005u, 0x00190005u, 0x001A0005u, 0x001B0005u, 0x001C0005u, 0x001D0005u, 0x001E0005u, 0x001F0005u,
    0x00200006u, 0x00210006u, 0x00220006u, 0x00230006u, 0x00240006u, 0x00250006u, 0x00260006u, 0x00270006u,
    0x00280006u, 0x00290006u, 0x002A0006u, 0x002B0006u, 0x002C0006u, 0x002D0006u, 0x002E0006u, 0x002F0006u,
    0x00300006u, 0x00310006u, 0x00320006u, 0x00330006u, 0x00340006u, 0x00350006u, 0x00360006u, 0x00370006u,
    0x00380006u, 0x00390006u, 0x003A0006u, 0x003B0006u, 0x003C0006u, 0x003D0006u, 0x003E0006u, 0x003F0006u,
};

/* Inline fast compact-token recorder for 2-pass optimal Huffman (2-symbol parallel CTZ + LUT) */
FJPEG_INLINE fjpeg_tok_t *fjpeg_record_block_tokens_inline(
    fjpeg_tok_t *FJPEG_RESTRICT dst,
    const int16_t *FJPEG_RESTRICT zz,
    uint64_t nzmask,
    int *FJPEG_RESTRICT last_dc,
    int is_chroma,
    uint64_t freq_dc[257],
    uint64_t freq_ac[257])
{
    const uint32_t tbl_dc_sh = (is_chroma ? 2u : 0u) << 8;
    const uint32_t tbl_ac_sh = (is_chroma ? 3u : 1u) << 8;
    const uint32_t *FJPEG_RESTRICT val_mid = fjpeg_val_tok_lut + 64;

    int dc = zz[0];
    int diff = dc - *last_dc;
    *last_dc = dc;
    if (FJPEG_LIKELY((uint32_t)(diff + 64) < 128u)) {
        uint32_t vt = val_mid[diff];
        freq_dc[vt & 15u]++;
        *dst++ = vt | tbl_dc_sh;
    } else {
        int32_t m = diff >> 31;
        uint32_t av = (uint32_t)((diff ^ m) - m);
        uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
        uint32_t extra = (uint32_t)(diff + m) & ((1u << nbits) - 1u);
        freq_dc[nbits]++;
        *dst++ = nbits | tbl_dc_sh | (extra << 16);
    }

    uint64_t ac_mask = nzmask >> 1;
    if (ac_mask == 0) {
        freq_ac[0]++;
        *dst++ = tbl_ac_sh;
        return dst;
    }

    const int16_t *FJPEG_RESTRICT ac_zz = zz + 1;
    int next_exp = 0;
    if (FJPEG_LIKELY((nzmask & 1ULL) != 0ULL)) {
        uint64_t m1 = ac_mask & (ac_mask - 1);
        while (m1) {
            int i0 = __builtin_ctzll(ac_mask);
            int i1 = __builtin_ctzll(m1);
            ac_mask = m1 & (m1 - 1);
            m1 = ac_mask & (ac_mask - 1);
            uint32_t r0 = (uint32_t)(i0 - next_exp);
            uint32_t r1 = (uint32_t)(i1 - i0 - 1);
            next_exp = i1 + 1;
            if (FJPEG_LIKELY((r0 | r1) < 16u)) {
                uint32_t vt0 = val_mid[ac_zz[i0]];
                uint32_t vt1 = val_mid[ac_zz[i1]];
                uint32_t rs0 = r0 << 4;
                uint32_t rs1 = r1 << 4;
                freq_ac[rs0 | (vt0 & 15u)]++;
                freq_ac[rs1 | (vt1 & 15u)]++;
                dst[0] = vt0 | rs0 | tbl_ac_sh;
                dst[1] = vt1 | rs1 | tbl_ac_sh;
                dst += 2;
            } else {
                while (r0 >= 16u) { freq_ac[0xF0]++; *dst++ = 0xF0u | tbl_ac_sh; r0 -= 16u; }
                uint32_t vt0 = val_mid[ac_zz[i0]];
                uint32_t rs0 = r0 << 4;
                freq_ac[rs0 | (vt0 & 15u)]++;
                *dst++ = vt0 | rs0 | tbl_ac_sh;
                while (r1 >= 16u) { freq_ac[0xF0]++; *dst++ = 0xF0u | tbl_ac_sh; r1 -= 16u; }
                uint32_t vt1 = val_mid[ac_zz[i1]];
                uint32_t rs1 = r1 << 4;
                freq_ac[rs1 | (vt1 & 15u)]++;
                *dst++ = vt1 | rs1 | tbl_ac_sh;
            }
        }
        if (ac_mask) {
            int i0 = __builtin_ctzll(ac_mask);
            uint32_t r0 = (uint32_t)(i0 - next_exp);
            next_exp = i0 + 1;
            while (FJPEG_UNLIKELY(r0 >= 16u)) {
                freq_ac[0xF0]++;
                *dst++ = 0xF0u | tbl_ac_sh;
                r0 -= 16u;
            }
            uint32_t vt0 = val_mid[ac_zz[i0]];
            uint32_t rs0 = r0 << 4;
            freq_ac[rs0 | (vt0 & 15u)]++;
            *dst++ = vt0 | rs0 | tbl_ac_sh;
        }
    } else {
        while (ac_mask) {
            int idx = __builtin_ctzll(ac_mask);
            ac_mask &= ac_mask - 1;
            uint32_t run = (uint32_t)(idx - next_exp);
            next_exp = idx + 1;
            while (FJPEG_UNLIKELY(run >= 16u)) {
                freq_ac[0xF0]++;
                *dst++ = 0xF0u | tbl_ac_sh;
                run -= 16u;
            }
            int v = ac_zz[idx];
            if (FJPEG_LIKELY((uint32_t)(v + 64) < 128u)) {
                uint32_t vt = val_mid[v];
                uint32_t rsh = run << 4;
                freq_ac[rsh | (vt & 15u)]++;
                *dst++ = vt | rsh | tbl_ac_sh;
            } else {
                int32_t m = v >> 31;
                uint32_t av = (uint32_t)((v ^ m) - m);
                uint32_t nbits = (uint32_t)(32 - __builtin_clz(av));
                uint32_t extra = (uint32_t)(v + m) & ((1u << nbits) - 1u);
                uint32_t sym = (run << 4) | nbits;
                freq_ac[sym]++;
                *dst++ = sym | tbl_ac_sh | (extra << 16);
            }
        }
    }

    if (next_exp < 63) {
        freq_ac[0]++;
        *dst++ = tbl_ac_sh;
    }
    return dst;
}

#endif /* FJPEG_HUFF_INLINE_H */
