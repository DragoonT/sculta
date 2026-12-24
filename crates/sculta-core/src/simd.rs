//! Zero-dependency, stable-Rust 128-bit 4-lane `f32` SIMD abstraction (`F32x4` + `Mask32x4`)
//! backed by `aarch64` NEON, `wasm32` `simd128`, `x86_64` SSE2, or an aligned scalar fallback.

use std::ops::{Add, Mul, Sub};

// ============================================================================
// Backend 1: Apple Silicon / ARM64 NEON (mandatory baseline on aarch64)
// ============================================================================
#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::{
        float32x4_t, uint32x4_t, vaddq_f32, vaddvq_u32, vandq_u32, vbicq_u8, vbslq_f32, vceqzq_u8,
        vcgeq_f32, vcgtq_f32, vcltq_f32, vcombine_u8, vcvtq_f32_u32, vcvtq_u32_f32, vdup_n_u32,
        vdupq_n_f32, vdupq_n_u8, vextq_u8, vget_lane_u64, vget_low_u8, vgetq_lane_u32, vld1_u8,
        vld1q_f32, vld1q_u32, vld1q_u8, vld3q_u8, vmaxq_f32, vmaxvq_u32, vminq_f32, vmulq_f32,
        vorrq_u32, vqtbl1q_u8, vreinterpret_u64_u16, vreinterpret_u8_u32, vreinterpretq_f32_u32,
        vreinterpretq_u16_u32, vreinterpretq_u16_u8, vreinterpretq_u32_f32, vreinterpretq_u32_u8,
        vreinterpretq_u8_u16, vreinterpretq_u8_u32, vshrn_n_u32, vsliq_n_u32, vst1_u8, vst1q_f32,
        vst1q_u8, vsubq_f32, vsubq_u8, vuzp1q_u16, vuzp1q_u8, vzip1q_u16, vzip1q_u8, vzip2q_u16,
        vzip2q_u8,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) float32x4_t);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) uint32x4_t);

    /// Compact 4-lane mask backed by narrowed 16-bit lane words (`0x0000` / `0xFFFF`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct LaneMask(u64);

    impl LaneMask {
        #[inline]
        pub fn is_empty(self) -> bool {
            self.0 == 0
        }

        #[inline]
        pub fn is_all(self) -> bool {
            self.0 == u64::MAX
        }

        #[inline]
        pub fn lane(self, i: usize) -> bool {
            (self.0 & (1u64 << (i * 16))) != 0
        }

        #[inline]
        pub fn and_not(self, other: Self) -> Self {
            Self(self.0 & !other.0)
        }
    }

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            // SAFETY: `vdupq_n_f32` is an unconditional baseline aarch64 NEON register broadcast.
            Self(unsafe { vdupq_n_f32(v) })
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            let arr = [a, b, c, d];
            // SAFETY: `arr` holds 4 initialized contiguous `f32` elements on the stack.
            Self(unsafe { vld1q_f32(arr.as_ptr()) })
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 4 initialized contiguous `f32` values at `s.as_ptr()`.
            Self(unsafe { vld1q_f32(s.as_ptr()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 4 writable `f32` slots at `dst.as_mut_ptr()`.
            unsafe { vst1q_f32(dst.as_mut_ptr(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` has 4 writable `f32` slots on the stack.
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector addition.
            Self(unsafe { vaddq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector subtraction.
            Self(unsafe { vsubq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON vector multiplication.
            Self(unsafe { vmulq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON lane-wise minimum.
            Self(unsafe { vminq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON lane-wise maximum.
            Self(unsafe { vmaxq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `>=` comparison.
            Mask32x4(unsafe { vcgeq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `>` comparison.
            Mask32x4(unsafe { vcgtq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline aarch64 NEON `<` comparison.
            Mask32x4(unsafe { vcltq_f32(self.0, rhs.0) })
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise lane select.
            Self(unsafe { vbslq_f32(mask.0, if_true.0, if_false.0) })
        }

        #[inline]
        pub fn and_mask(self, mask: Mask32x4) -> Self {
            // SAFETY: baseline aarch64 NEON register reinterpret from `f32x4` to `u32x4`.
            let bits = unsafe { vreinterpretq_u32_f32(self.0) };
            // SAFETY: baseline aarch64 NEON bitwise AND masking false lanes to `+0.0`.
            let masked = unsafe { vandq_u32(bits, mask.0) };
            // SAFETY: baseline aarch64 NEON register reinterpret from `u32x4` to `f32x4`.
            Self(unsafe { vreinterpretq_f32_u32(masked) })
        }

        /// Clamp four RGB pixels to `[0, 255]`, truncate toward zero, and write 12 interleaved RGB bytes.
        #[inline]
        pub fn store_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self, dst: &mut [u8]) {
            assert!(
                dst.len() >= 12,
                "F32x4::store_rgb4 requires >= 12 bytes, got {}",
                dst.len()
            );
            const SHUF: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0];
            let rc = r.max(zero).min(c255);
            let gc = g.max(zero).min(c255);
            let bc = b.max(zero).min(c255);
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let ru = unsafe { vcvtq_u32_f32(rc.0) };
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let gu = unsafe { vcvtq_u32_f32(gc.0) };
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let bu = unsafe { vcvtq_u32_f32(bc.0) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing `G` into bits `8..16`.
            let rg = unsafe { vsliq_n_u32::<8>(ru, gu) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing `B` into bits `16..24`.
            let rgb = unsafe { vsliq_n_u32::<16>(rg, bu) };
            // SAFETY: `SHUF` holds 16 initialized bytes.
            let idx = unsafe { vld1q_u8(SHUF.as_ptr()) };
            // SAFETY: baseline aarch64 NEON register reinterpret from `u32x4` to `u8x16`.
            let bytes = unsafe { vreinterpretq_u8_u32(rgb) };
            // SAFETY: baseline aarch64 NEON 16-byte table lookup packing 4 RGB triplets into bytes `0..12`.
            let packed = unsafe { vqtbl1q_u8(bytes, idx) };
            // SAFETY: baseline aarch64 NEON low 8-byte extract.
            let lo8 = unsafe { vget_low_u8(packed) };
            // SAFETY: `dst.len() >= 12` guarantees 8 writable bytes at `dst.as_mut_ptr()`.
            unsafe { vst1_u8(dst.as_mut_ptr(), lo8) };
            // SAFETY: baseline aarch64 NEON register reinterpret from `u8x16` to `u32x4`.
            let words = unsafe { vreinterpretq_u32_u8(packed) };
            // SAFETY: baseline aarch64 NEON lane-2 extract holding bytes `8..12`.
            let hi4 = unsafe { vgetq_lane_u32::<2>(words) };
            dst[8..12].copy_from_slice(&hi4.to_ne_bytes());
        }

        /// Clamp four RGB pixels to `[0, 255]`, truncate toward zero, and interleave into 12 RGB bytes.
        #[inline]
        pub fn pack_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self) -> [u8; 12] {
            const SHUF: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0];
            let rc = r.max(zero).min(c255);
            let gc = g.max(zero).min(c255);
            let bc = b.max(zero).min(c255);
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let ru = unsafe { vcvtq_u32_f32(rc.0) };
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let gu = unsafe { vcvtq_u32_f32(gc.0) };
            // SAFETY: baseline aarch64 NEON float-to-u32 truncation on values in `[0, 255]` (NaN -> 0).
            let bu = unsafe { vcvtq_u32_f32(bc.0) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing `G` into bits `8..16`.
            let rg = unsafe { vsliq_n_u32::<8>(ru, gu) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing `B` into bits `16..24`.
            let rgb = unsafe { vsliq_n_u32::<16>(rg, bu) };
            // SAFETY: `SHUF` holds 16 initialized bytes.
            let idx = unsafe { vld1q_u8(SHUF.as_ptr()) };
            // SAFETY: baseline aarch64 NEON register reinterpret from `u32x4` to `u8x16`.
            let bytes = unsafe { vreinterpretq_u8_u32(rgb) };
            // SAFETY: baseline aarch64 NEON 16-byte table lookup packing 4 RGB triplets into bytes `0..12`.
            let packed = unsafe { vqtbl1q_u8(bytes, idx) };
            let mut tmp = [0u8; 16];
            // SAFETY: `tmp` has 16 writable bytes on the stack.
            unsafe { vst1q_u8(tmp.as_mut_ptr(), packed) };
            [
                tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7], tmp[8], tmp[9],
                tmp[10], tmp[11],
            ]
        }

        /// Multiply 4 interleaved RGB pixels in-place by per-pixel factors in `[0.0, 1.0]`,
        /// matching `px[c] = (px[c] as f32 * factor) as u8` bit-for-bit.
        #[inline]
        pub fn scale_rgb4(self, dst: &mut [u8]) {
            const R_IDX: [u8; 16] = [0, 255, 255, 255, 3, 255, 255, 255, 6, 255, 255, 255, 9, 255, 255, 255];
            const G_IDX: [u8; 16] = [1, 255, 255, 255, 4, 255, 255, 255, 7, 255, 255, 255, 10, 255, 255, 255];
            const B_IDX: [u8; 16] = [2, 255, 255, 255, 5, 255, 255, 255, 8, 255, 255, 255, 11, 255, 255, 255];
            const PACK: [u8; 16] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0];
            assert!(dst.len() >= 12);
            let tail4 = u32::from_ne_bytes([dst[8], dst[9], dst[10], dst[11]]);
            // SAFETY: `dst.len() >= 12` guarantees 8 readable bytes at `dst.as_ptr()`.
            let lo = unsafe { vld1_u8(dst.as_ptr()) };
            // SAFETY: baseline aarch64 NEON dup of 4 tail bytes into u32x2.
            let hi_u32 = unsafe { vdup_n_u32(tail4) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u32x2 -> u8x8`.
            let hi = unsafe { vreinterpret_u8_u32(hi_u32) };
            // SAFETY: baseline aarch64 NEON combine into `u8x16` holding bytes `0..12`.
            let src = unsafe { vcombine_u8(lo, hi) };
            // SAFETY: `R_IDX` holds 16 initialized bytes.
            let ri = unsafe { vld1q_u8(R_IDX.as_ptr()) };
            // SAFETY: `G_IDX` holds 16 initialized bytes.
            let gi = unsafe { vld1q_u8(G_IDX.as_ptr()) };
            // SAFETY: `B_IDX` holds 16 initialized bytes.
            let bi = unsafe { vld1q_u8(B_IDX.as_ptr()) };
            // SAFETY: baseline aarch64 NEON table lookup zero-extending R bytes to u32 lanes.
            let rb = unsafe { vqtbl1q_u8(src, ri) };
            // SAFETY: baseline aarch64 NEON table lookup zero-extending G bytes to u32 lanes.
            let gb = unsafe { vqtbl1q_u8(src, gi) };
            // SAFETY: baseline aarch64 NEON table lookup zero-extending B bytes to u32 lanes.
            let bb = unsafe { vqtbl1q_u8(src, bi) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u8x16 -> u32x4`.
            let ru0 = unsafe { vreinterpretq_u32_u8(rb) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u8x16 -> u32x4`.
            let gu0 = unsafe { vreinterpretq_u32_u8(gb) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u8x16 -> u32x4`.
            let bu0 = unsafe { vreinterpretq_u32_u8(bb) };
            // SAFETY: baseline aarch64 NEON exact u32->f32 conversion for `0..=255`.
            let rf = unsafe { vcvtq_f32_u32(ru0) };
            // SAFETY: baseline aarch64 NEON exact u32->f32 conversion for `0..=255`.
            let gf = unsafe { vcvtq_f32_u32(gu0) };
            // SAFETY: baseline aarch64 NEON exact u32->f32 conversion for `0..=255`.
            let bf = unsafe { vcvtq_f32_u32(bu0) };
            // SAFETY: baseline aarch64 NEON IEEE-754 f32 multiply.
            let r_scaled = unsafe { vmulq_f32(rf, self.0) };
            // SAFETY: baseline aarch64 NEON IEEE-754 f32 multiply.
            let g_scaled = unsafe { vmulq_f32(gf, self.0) };
            // SAFETY: baseline aarch64 NEON IEEE-754 f32 multiply.
            let b_scaled = unsafe { vmulq_f32(bf, self.0) };
            // SAFETY: baseline aarch64 NEON f32->u32 truncation on `[0, 255]`.
            let ru = unsafe { vcvtq_u32_f32(r_scaled) };
            // SAFETY: baseline aarch64 NEON f32->u32 truncation on `[0, 255]`.
            let gu = unsafe { vcvtq_u32_f32(g_scaled) };
            // SAFETY: baseline aarch64 NEON f32->u32 truncation on `[0, 255]`.
            let bu = unsafe { vcvtq_u32_f32(b_scaled) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing G into bits 8..16.
            let rg = unsafe { vsliq_n_u32::<8>(ru, gu) };
            // SAFETY: baseline aarch64 NEON shift-left-and-insert packing B into bits 16..24.
            let rgb = unsafe { vsliq_n_u32::<16>(rg, bu) };
            // SAFETY: `PACK` holds 16 initialized bytes.
            let pk = unsafe { vld1q_u8(PACK.as_ptr()) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u32x4 -> u8x16`.
            let bytes = unsafe { vreinterpretq_u8_u32(rgb) };
            // SAFETY: baseline aarch64 NEON table lookup packing 4 RGB triplets into bytes `0..12`.
            let packed = unsafe { vqtbl1q_u8(bytes, pk) };
            // SAFETY: baseline aarch64 NEON low 8-byte extract.
            let lo8 = unsafe { vget_low_u8(packed) };
            // SAFETY: `dst.len() >= 12` guarantees 8 writable bytes at `dst.as_mut_ptr()`.
            unsafe { vst1_u8(dst.as_mut_ptr(), lo8) };
            // SAFETY: baseline aarch64 NEON register reinterpret `u8x16 -> u32x4`.
            let words = unsafe { vreinterpretq_u32_u8(packed) };
            // SAFETY: baseline aarch64 NEON lane-2 extract holding bytes `8..12`.
            let hi4 = unsafe { vgetq_lane_u32::<2>(words) };
            dst[8..12].copy_from_slice(&hi4.to_ne_bytes());
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise AND.
            Self(unsafe { vandq_u32(self.0, rhs.0) })
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            // SAFETY: baseline aarch64 NEON bitwise OR.
            Self(unsafe { vorrq_u32(self.0, rhs.0) })
        }

        #[inline]
        pub fn any(self) -> bool {
            // SAFETY: baseline aarch64 NEON horizontal max across 4 u32 mask lanes.
            (unsafe { vmaxvq_u32(self.0) }) != 0
        }

        #[inline]
        pub fn lane_mask(self) -> LaneMask {
            // SAFETY: baseline aarch64 NEON narrowing shift right turning each `0`/`0xFFFF_FFFF` lane into `0`/`0xFFFF`.
            let narrow = unsafe { vshrn_n_u32::<16>(self.0) };
            // SAFETY: baseline aarch64 NEON register reinterpret from `u16x4` to `u64x1`.
            let bits = unsafe { vreinterpret_u64_u16(narrow) };
            // SAFETY: baseline aarch64 NEON single-lane extract to GPR (`fmov`).
            LaneMask(unsafe { vget_lane_u64::<0>(bits) })
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            const WEIGHTS: [u32; 4] = [1, 2, 4, 8];
            // SAFETY: `WEIGHTS` holds 4 initialized contiguous `u32` values.
            let w = unsafe { vld1q_u32(WEIGHTS.as_ptr()) };
            // SAFETY: baseline aarch64 NEON bitwise AND of `0`/`0xFFFF_FFFF` lanes with `[1, 2, 4, 8]`.
            let masked = unsafe { vandq_u32(self.0, w) };
            // SAFETY: baseline aarch64 NEON horizontal u32 sum producing a 4-bit mask in `0..=15`.
            (unsafe { vaddvq_u32(masked) }) as u8
        }
    }

    #[inline]
    pub fn sub_filter_rgb_row(rgb: &[u8], dst: &mut [u8]) {
        let len = rgb.len();
        assert_eq!(dst.len(), len);
        if len < 3 {
            dst.copy_from_slice(rgb);
            return;
        }
        dst[..3].copy_from_slice(&rgb[..3]);
        let mut i = 3usize;
        while i + 32 <= len {
            let c0_p = rgb[i..].as_ptr();
            let l0_p = rgb[i - 3..].as_ptr();
            let c1_p = rgb[i + 16..].as_ptr();
            let l1_p = rgb[i + 13..].as_ptr();
            // SAFETY: `i + 32 <= len` ensures 16 readable bytes at `i`.
            let c0 = unsafe { vld1q_u8(c0_p) };
            // SAFETY: `i >= 3` and `i + 32 <= len` ensures 16 readable bytes at `i - 3`.
            let l0 = unsafe { vld1q_u8(l0_p) };
            // SAFETY: `i + 32 <= len` ensures 16 readable bytes at `i + 16`.
            let c1 = unsafe { vld1q_u8(c1_p) };
            // SAFETY: `i + 32 <= len` ensures 16 readable bytes at `i + 13`.
            let l1 = unsafe { vld1q_u8(l1_p) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d0 = unsafe { vsubq_u8(c0, l0) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d1 = unsafe { vsubq_u8(c1, l1) };
            let o0_p = dst[i..].as_mut_ptr();
            // SAFETY: `i + 32 <= len == dst.len()` ensures 16 writable bytes at `i`.
            unsafe { vst1q_u8(o0_p, d0) };
            let o1_p = dst[i + 16..].as_mut_ptr();
            // SAFETY: `i + 32 <= len == dst.len()` ensures 16 writable bytes at `i + 16`.
            unsafe { vst1q_u8(o1_p, d1) };
            i += 32;
        }
        while i + 16 <= len {
            let c0_p = rgb[i..].as_ptr();
            let l0_p = rgb[i - 3..].as_ptr();
            // SAFETY: `i + 16 <= len` ensures 16 readable bytes at `i`.
            let c0 = unsafe { vld1q_u8(c0_p) };
            // SAFETY: `i >= 3` and `i + 16 <= len` ensures 16 readable bytes at `i - 3`.
            let l0 = unsafe { vld1q_u8(l0_p) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d0 = unsafe { vsubq_u8(c0, l0) };
            let o0_p = dst[i..].as_mut_ptr();
            // SAFETY: `i + 16 <= len == dst.len()` ensures 16 writable bytes at `i`.
            unsafe { vst1q_u8(o0_p, d0) };
            i += 16;
        }
        while i < len {
            dst[i] = rgb[i].wrapping_sub(rgb[i - 3]);
            i += 1;
        }
    }

    #[inline]
    pub fn sub_filter_rgba_row(rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
        let w = alpha.len();
        assert_eq!(rgb.len(), w * 3);
        assert_eq!(dst.len(), w * 4);
        // SAFETY: baseline aarch64 NEON zero broadcast.
        let mut prev = unsafe { vdupq_n_u8(0) };
        let mut x = 0usize;
        while x + 16 <= w {
            let rp = rgb[x * 3..].as_ptr();
            let ap = alpha[x..].as_ptr();
            // SAFETY: `x + 16 <= w` guarantees `48` readable RGB bytes at `x * 3`.
            let channels = unsafe { vld3q_u8(rp) };
            // SAFETY: `x + 16 <= w` guarantees `16` readable alpha bytes at `x`.
            let a = unsafe { vld1q_u8(ap) };
            // SAFETY: baseline aarch64 NEON zero test (`0xFF` where `a == 0`).
            let zero_a = unsafe { vceqzq_u8(a) };
            // SAFETY: baseline aarch64 NEON bit-clear zeroing R where `a == 0`.
            let r = unsafe { vbicq_u8(channels.0, zero_a) };
            // SAFETY: baseline aarch64 NEON bit-clear zeroing G where `a == 0`.
            let g = unsafe { vbicq_u8(channels.1, zero_a) };
            // SAFETY: baseline aarch64 NEON bit-clear zeroing B where `a == 0`.
            let b = unsafe { vbicq_u8(channels.2, zero_a) };
            // SAFETY: baseline aarch64 NEON interleave low R/G bytes.
            let rg_lo = unsafe { vzip1q_u8(r, g) };
            // SAFETY: baseline aarch64 NEON interleave high R/G bytes.
            let rg_hi = unsafe { vzip2q_u8(r, g) };
            // SAFETY: baseline aarch64 NEON interleave low B/A bytes.
            let ba_lo = unsafe { vzip1q_u8(b, a) };
            // SAFETY: baseline aarch64 NEON interleave high B/A bytes.
            let ba_hi = unsafe { vzip2q_u8(b, a) };
            // SAFETY: baseline aarch64 NEON reinterpret u8x16 -> u16x8.
            let rg_lo16 = unsafe { vreinterpretq_u16_u8(rg_lo) };
            // SAFETY: baseline aarch64 NEON reinterpret u8x16 -> u16x8.
            let rg_hi16 = unsafe { vreinterpretq_u16_u8(rg_hi) };
            // SAFETY: baseline aarch64 NEON reinterpret u8x16 -> u16x8.
            let ba_lo16 = unsafe { vreinterpretq_u16_u8(ba_lo) };
            // SAFETY: baseline aarch64 NEON reinterpret u8x16 -> u16x8.
            let ba_hi16 = unsafe { vreinterpretq_u16_u8(ba_hi) };
            // SAFETY: baseline aarch64 NEON interleave RGBA pixels 0..4.
            let p0_16 = unsafe { vzip1q_u16(rg_lo16, ba_lo16) };
            // SAFETY: baseline aarch64 NEON interleave RGBA pixels 4..8.
            let p1_16 = unsafe { vzip2q_u16(rg_lo16, ba_lo16) };
            // SAFETY: baseline aarch64 NEON interleave RGBA pixels 8..12.
            let p2_16 = unsafe { vzip1q_u16(rg_hi16, ba_hi16) };
            // SAFETY: baseline aarch64 NEON interleave RGBA pixels 12..16.
            let p3_16 = unsafe { vzip2q_u16(rg_hi16, ba_hi16) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let p0 = unsafe { vreinterpretq_u8_u16(p0_16) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let p1 = unsafe { vreinterpretq_u8_u16(p1_16) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let p2 = unsafe { vreinterpretq_u8_u16(p2_16) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let p3 = unsafe { vreinterpretq_u8_u16(p3_16) };
            // SAFETY: baseline aarch64 NEON shift right by 4 bytes (left pixel neighbor).
            let l0 = unsafe { vextq_u8::<12>(prev, p0) };
            // SAFETY: baseline aarch64 NEON shift right by 4 bytes (left pixel neighbor).
            let l1 = unsafe { vextq_u8::<12>(p0, p1) };
            // SAFETY: baseline aarch64 NEON shift right by 4 bytes (left pixel neighbor).
            let l2 = unsafe { vextq_u8::<12>(p1, p2) };
            // SAFETY: baseline aarch64 NEON shift right by 4 bytes (left pixel neighbor).
            let l3 = unsafe { vextq_u8::<12>(p2, p3) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d0 = unsafe { vsubq_u8(p0, l0) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d1 = unsafe { vsubq_u8(p1, l1) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d2 = unsafe { vsubq_u8(p2, l2) };
            // SAFETY: baseline aarch64 NEON wrapping u8 subtraction.
            let d3 = unsafe { vsubq_u8(p3, l3) };
            let out = &mut dst[x * 4..x * 4 + 64];
            // SAFETY: `out` has 64 writable bytes; store bytes `0..16`.
            unsafe { vst1q_u8(out.as_mut_ptr(), d0) };
            // SAFETY: `out` has 64 writable bytes; store bytes `16..32`.
            unsafe { vst1q_u8(out[16..].as_mut_ptr(), d1) };
            // SAFETY: `out` has 64 writable bytes; store bytes `32..48`.
            unsafe { vst1q_u8(out[32..].as_mut_ptr(), d2) };
            // SAFETY: `out` has 64 writable bytes; store bytes `48..64`.
            unsafe { vst1q_u8(out[48..].as_mut_ptr(), d3) };
            prev = p3;
            x += 16;
        }
        if x < w {
            // SAFETY: baseline aarch64 NEON reinterpret u8x16 -> u32x4.
            let prev_words = unsafe { vreinterpretq_u32_u8(prev) };
            // SAFETY: baseline aarch64 NEON extract lane 3 (last 4-byte pixel).
            let last_u32 = unsafe { vgetq_lane_u32::<3>(prev_words) };
            let mut left = last_u32.to_ne_bytes();
            for (d, (color, &a)) in dst[x * 4..]
                .chunks_exact_mut(4)
                .zip(rgb[x * 3..].chunks_exact(3).zip(&alpha[x..]))
            {
                let pixel = if a == 0 { [0; 4] } else { [color[0], color[1], color[2], a] };
                d[0] = pixel[0].wrapping_sub(left[0]);
                d[1] = pixel[1].wrapping_sub(left[1]);
                d[2] = pixel[2].wrapping_sub(left[2]);
                d[3] = pixel[3].wrapping_sub(left[3]);
                left = pixel;
            }
        }
    }

    #[inline]
    pub fn zbuf_to_alpha_mask(zbuf: &[f32], alpha: &mut [u8]) {
        let len = zbuf.len();
        assert_eq!(alpha.len(), len);
        // SAFETY: baseline aarch64 NEON float broadcast.
        let v2 = unsafe { vdupq_n_f32(2.0) };
        let mut i = 0usize;
        while i + 16 <= len {
            let zs = &zbuf[i..i + 16];
            // SAFETY: `zs` has 16 readable `f32` values; load `0..4`.
            let z0 = unsafe { vld1q_f32(zs.as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `4..8`.
            let z1 = unsafe { vld1q_f32(zs[4..].as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `8..12`.
            let z2 = unsafe { vld1q_f32(zs[8..].as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `12..16`.
            let z3 = unsafe { vld1q_f32(zs[12..].as_ptr()) };
            // SAFETY: baseline aarch64 NEON `<` comparison (`0xFFFF_FFFF` when `z < 2.0`).
            let m0 = unsafe { vcltq_f32(z0, v2) };
            // SAFETY: baseline aarch64 NEON `<` comparison.
            let m1 = unsafe { vcltq_f32(z1, v2) };
            // SAFETY: baseline aarch64 NEON `<` comparison.
            let m2 = unsafe { vcltq_f32(z2, v2) };
            // SAFETY: baseline aarch64 NEON `<` comparison.
            let m3 = unsafe { vcltq_f32(z3, v2) };
            // SAFETY: baseline aarch64 NEON reinterpret u32x4 -> u16x8.
            let h0 = unsafe { vreinterpretq_u16_u32(m0) };
            // SAFETY: baseline aarch64 NEON reinterpret u32x4 -> u16x8.
            let h1 = unsafe { vreinterpretq_u16_u32(m1) };
            // SAFETY: baseline aarch64 NEON reinterpret u32x4 -> u16x8.
            let h2 = unsafe { vreinterpretq_u16_u32(m2) };
            // SAFETY: baseline aarch64 NEON reinterpret u32x4 -> u16x8.
            let h3 = unsafe { vreinterpretq_u16_u32(m3) };
            // SAFETY: baseline aarch64 NEON unzip narrowing 8 mask lanes to u16x8.
            let p01 = unsafe { vuzp1q_u16(h0, h1) };
            // SAFETY: baseline aarch64 NEON unzip narrowing 8 mask lanes to u16x8.
            let p23 = unsafe { vuzp1q_u16(h2, h3) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let b01 = unsafe { vreinterpretq_u8_u16(p01) };
            // SAFETY: baseline aarch64 NEON reinterpret u16x8 -> u8x16.
            let b23 = unsafe { vreinterpretq_u8_u16(p23) };
            // SAFETY: baseline aarch64 NEON unzip narrowing 16 mask lanes to u8x16 (`0` or `255`).
            let packed = unsafe { vuzp1q_u8(b01, b23) };
            let ap = alpha[i..].as_mut_ptr();
            // SAFETY: `i + 16 <= len == alpha.len()` guarantees 16 writable bytes at `i`.
            unsafe { vst1q_u8(ap, packed) };
            i += 16;
        }
        while i < len {
            alpha[i] = if zbuf[i] < 2.0 { 255 } else { 0 };
            i += 1;
        }
    }
}

// ============================================================================
// Backend 2: WebAssembly 128-bit SIMD (`target_feature = "simd128"`)
// ============================================================================
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::{
        f32x4, f32x4_add, f32x4_ge, f32x4_gt, f32x4_lt, f32x4_mul, f32x4_pmax, f32x4_pmin,
        f32x4_splat, f32x4_sub, i16x8_narrow_i32x4, i32x4_bitmask, i32x4_shl, i8x16,
        i8x16_narrow_i16x8, i8x16_sub, i8x16_swizzle, u32x4_trunc_sat_f32x4, v128, v128_and,
        v128_any_true, v128_bitselect, v128_load, v128_or, v128_store,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) v128);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) v128);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct LaneMask(u8);

    impl LaneMask {
        #[inline]
        pub fn is_empty(self) -> bool {
            self.0 == 0
        }

        #[inline]
        pub fn is_all(self) -> bool {
            self.0 == 0xF
        }

        #[inline]
        pub fn lane(self, i: usize) -> bool {
            (self.0 & (1u8 << i)) != 0
        }

        #[inline]
        pub fn and_not(self, other: Self) -> Self {
            Self(self.0 & !other.0)
        }
    }

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            Self(f32x4_splat(v))
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self(f32x4(a, b, c, d))
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 16 readable bytes at `s.as_ptr()`, and `v128_load` supports unaligned addresses.
            Self(unsafe { v128_load(s.as_ptr().cast::<v128>()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 16 writable bytes at `dst.as_mut_ptr()`, and `v128_store` supports unaligned addresses.
            unsafe { v128_store(dst.as_mut_ptr().cast::<v128>(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` is a 16-byte stack array of 4 `f32` slots.
            unsafe { v128_store(out.as_mut_ptr().cast::<v128>(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            Self(f32x4_add(self.0, rhs.0))
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            Self(f32x4_sub(self.0, rhs.0))
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            Self(f32x4_mul(self.0, rhs.0))
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            Self(f32x4_pmin(self.0, rhs.0))
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            Self(f32x4_pmax(self.0, rhs.0))
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_ge(self.0, rhs.0))
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_gt(self.0, rhs.0))
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            Mask32x4(f32x4_lt(self.0, rhs.0))
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            Self(v128_bitselect(if_true.0, if_false.0, mask.0))
        }

        #[inline]
        pub fn and_mask(self, mask: Mask32x4) -> Self {
            Self(v128_and(self.0, mask.0))
        }

        #[inline]
        pub fn store_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self, dst: &mut [u8]) {
            let packed = Self::pack_rgb4(r, g, b, zero, c255);
            dst[..12].copy_from_slice(&packed);
        }

        #[inline]
        pub fn pack_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self) -> [u8; 12] {
            let ru = u32x4_trunc_sat_f32x4(r.max(zero).min(c255).0);
            let gu = u32x4_trunc_sat_f32x4(g.max(zero).min(c255).0);
            let bu = u32x4_trunc_sat_f32x4(b.max(zero).min(c255).0);
            let rgb = v128_or(ru, v128_or(i32x4_shl(gu, 8), i32x4_shl(bu, 16)));
            let packed = i8x16_swizzle(rgb, i8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0));
            let mut tmp = [0u8; 16];
            // SAFETY: `tmp` is a 16-byte stack array.
            unsafe { v128_store(tmp.as_mut_ptr().cast::<v128>(), packed) };
            [
                tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5], tmp[6], tmp[7], tmp[8], tmp[9],
                tmp[10], tmp[11],
            ]
        }

        #[inline]
        pub fn scale_rgb4(self, dst: &mut [u8]) {
            let factors = self.to_array();
            for (lane, &factor) in factors.iter().enumerate() {
                let o = lane * 3;
                dst[o] = (dst[o] as f32 * factor) as u8;
                dst[o + 1] = (dst[o + 1] as f32 * factor) as u8;
                dst[o + 2] = (dst[o + 2] as f32 * factor) as u8;
            }
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            Self(v128_and(self.0, rhs.0))
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            Self(v128_or(self.0, rhs.0))
        }

        #[inline]
        pub fn any(self) -> bool {
            v128_any_true(self.0)
        }

        #[inline]
        pub fn lane_mask(self) -> LaneMask {
            LaneMask(i32x4_bitmask(self.0))
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            i32x4_bitmask(self.0)
        }
    }

    #[inline]
    pub fn sub_filter_rgb_row(rgb: &[u8], dst: &mut [u8]) {
        let len = rgb.len();
        assert_eq!(dst.len(), len);
        if len < 3 {
            dst.copy_from_slice(rgb);
            return;
        }
        dst[..3].copy_from_slice(&rgb[..3]);
        let mut i = 3usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len` guarantees 16 readable bytes at `i`.
            let c = unsafe { v128_load(rgb[i..].as_ptr().cast::<v128>()) };
            // SAFETY: `i >= 3` and `i + 16 <= len` guarantees 16 readable bytes at `i - 3`.
            let l = unsafe { v128_load(rgb[i - 3..].as_ptr().cast::<v128>()) };
            let d = i8x16_sub(c, l);
            // SAFETY: `i + 16 <= len == dst.len()` guarantees 16 writable bytes at `i`.
            unsafe { v128_store(dst[i..].as_mut_ptr().cast::<v128>(), d) };
            i += 16;
        }
        while i < len {
            dst[i] = rgb[i].wrapping_sub(rgb[i - 3]);
            i += 1;
        }
    }

    #[inline]
    pub fn sub_filter_rgba_row(rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
        super::sub_filter_rgba_scalar(rgb, alpha, dst);
    }

    #[inline]
    pub fn zbuf_to_alpha_mask(zbuf: &[f32], alpha: &mut [u8]) {
        let len = zbuf.len();
        assert_eq!(alpha.len(), len);
        let v2 = f32x4_splat(2.0);
        let mut i = 0usize;
        while i + 16 <= len {
            let zs = &zbuf[i..i + 16];
            // SAFETY: `zs` has 16 readable `f32` values; load `0..4`.
            let z0 = unsafe { v128_load(zs.as_ptr().cast::<v128>()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `4..8`.
            let z1 = unsafe { v128_load(zs[4..].as_ptr().cast::<v128>()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `8..12`.
            let z2 = unsafe { v128_load(zs[8..].as_ptr().cast::<v128>()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `12..16`.
            let z3 = unsafe { v128_load(zs[12..].as_ptr().cast::<v128>()) };
            let p01 = i16x8_narrow_i32x4(f32x4_lt(z0, v2), f32x4_lt(z1, v2));
            let p23 = i16x8_narrow_i32x4(f32x4_lt(z2, v2), f32x4_lt(z3, v2));
            let packed = i8x16_narrow_i16x8(p01, p23);
            // SAFETY: `i + 16 <= len == alpha.len()` guarantees 16 writable bytes at `i`.
            unsafe { v128_store(alpha[i..].as_mut_ptr().cast::<v128>(), packed) };
            i += 16;
        }
        while i < len {
            alpha[i] = if zbuf[i] < 2.0 { 255 } else { 0 };
            i += 1;
        }
    }
}

// ============================================================================
// Backend 3: x86_64 SSE2 (mandatory baseline on x86_64)
// ============================================================================
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod imp {
    use core::arch::x86_64::{
        __m128, __m128i, _mm_add_ps, _mm_and_ps, _mm_andnot_ps, _mm_castps_si128, _mm_cmpge_ps,
        _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cvttps_epi32, _mm_loadu_ps, _mm_loadu_si128, _mm_max_ps,
        _mm_min_ps, _mm_movemask_ps, _mm_mul_ps, _mm_or_ps, _mm_or_si128, _mm_packs_epi16,
        _mm_packs_epi32, _mm_set1_ps, _mm_set_ps, _mm_slli_epi32, _mm_storeu_ps, _mm_storeu_si128,
        _mm_sub_epi8, _mm_sub_ps,
    };

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) __m128);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) __m128);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct LaneMask(u8);

    impl LaneMask {
        #[inline]
        pub fn is_empty(self) -> bool {
            self.0 == 0
        }

        #[inline]
        pub fn is_all(self) -> bool {
            self.0 == 0xF
        }

        #[inline]
        pub fn lane(self, i: usize) -> bool {
            (self.0 & (1u8 << i)) != 0
        }

        #[inline]
        pub fn and_not(self, other: Self) -> Self {
            Self(self.0 & !other.0)
        }
    }

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            // SAFETY: baseline x86_64 SSE register broadcast.
            Self(unsafe { _mm_set1_ps(v) })
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            // SAFETY: baseline x86_64 SSE lane pack (`_mm_set_ps` takes lanes in `(e3, e2, e1, e0)` order).
            Self(unsafe { _mm_set_ps(d, c, b, a) })
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            assert!(
                s.len() >= 4,
                "F32x4::load_slice requires >= 4 elements, got {}",
                s.len()
            );
            // SAFETY: `s.len() >= 4` guarantees 4 readable `f32` values at `s.as_ptr()`, and `_mm_loadu_ps` is unaligned.
            Self(unsafe { _mm_loadu_ps(s.as_ptr()) })
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            assert!(
                dst.len() >= 4,
                "F32x4::store_slice requires >= 4 elements, got {}",
                dst.len()
            );
            // SAFETY: `dst.len() >= 4` guarantees 4 writable `f32` slots at `dst.as_mut_ptr()`, and `_mm_storeu_ps` is unaligned.
            unsafe { _mm_storeu_ps(dst.as_mut_ptr(), self.0) };
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0f32; 4];
            // SAFETY: `out` holds 4 writable `f32` slots on the stack.
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector addition.
            Self(unsafe { _mm_add_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector subtraction.
            Self(unsafe { _mm_sub_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE vector multiplication.
            Self(unsafe { _mm_mul_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE lane-wise minimum.
            Self(unsafe { _mm_min_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE lane-wise maximum.
            Self(unsafe { _mm_max_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `>=` comparison.
            Mask32x4(unsafe { _mm_cmpge_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `>` comparison.
            Mask32x4(unsafe { _mm_cmpgt_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            // SAFETY: baseline x86_64 SSE `<` comparison.
            Mask32x4(unsafe { _mm_cmplt_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise AND for true branch.
            let t = unsafe { _mm_and_ps(mask.0, if_true.0) };
            // SAFETY: baseline x86_64 SSE bitwise AND-NOT for false branch.
            let f = unsafe { _mm_andnot_ps(mask.0, if_false.0) };
            // SAFETY: baseline x86_64 SSE bitwise OR combining selected lanes.
            Self(unsafe { _mm_or_ps(t, f) })
        }

        #[inline]
        pub fn and_mask(self, mask: Mask32x4) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise AND masking false lanes to `+0.0`.
            Self(unsafe { _mm_and_ps(self.0, mask.0) })
        }

        #[inline]
        pub fn store_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self, dst: &mut [u8]) {
            let packed = Self::pack_rgb4(r, g, b, zero, c255);
            dst[..12].copy_from_slice(&packed);
        }

        #[inline]
        pub fn pack_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self) -> [u8; 12] {
            let rc = r.max(zero).min(c255);
            let gc = g.max(zero).min(c255);
            let bc = b.max(zero).min(c255);
            // SAFETY: baseline x86_64 SSE2 float-to-i32 truncation on values clamped to `[0, 255]`.
            let ru = unsafe { _mm_cvttps_epi32(rc.0) };
            // SAFETY: baseline x86_64 SSE2 float-to-i32 truncation on values clamped to `[0, 255]`.
            let gu = unsafe { _mm_cvttps_epi32(gc.0) };
            // SAFETY: baseline x86_64 SSE2 float-to-i32 truncation on values clamped to `[0, 255]`.
            let bu = unsafe { _mm_cvttps_epi32(bc.0) };
            // SAFETY: baseline x86_64 SSE2 shift left by 8 bits.
            let gs = unsafe { _mm_slli_epi32::<8>(gu) };
            // SAFETY: baseline x86_64 SSE2 shift left by 16 bits.
            let bs = unsafe { _mm_slli_epi32::<16>(bu) };
            // SAFETY: baseline x86_64 SSE2 bitwise OR.
            let rg = unsafe { _mm_or_si128(ru, gs) };
            // SAFETY: baseline x86_64 SSE2 bitwise OR.
            let rgb = unsafe { _mm_or_si128(rg, bs) };
            let mut tmp = [0u8; 16];
            // SAFETY: `tmp` holds 16 writable bytes and `_mm_storeu_si128` supports unaligned stores.
            unsafe { _mm_storeu_si128(tmp.as_mut_ptr().cast::<__m128i>(), rgb) };
            [
                tmp[0], tmp[1], tmp[2], tmp[4], tmp[5], tmp[6], tmp[8], tmp[9], tmp[10], tmp[12],
                tmp[13], tmp[14],
            ]
        }

        #[inline]
        pub fn scale_rgb4(self, dst: &mut [u8]) {
            let factors = self.to_array();
            for (lane, &factor) in factors.iter().enumerate() {
                let o = lane * 3;
                dst[o] = (dst[o] as f32 * factor) as u8;
                dst[o + 1] = (dst[o + 1] as f32 * factor) as u8;
                dst[o + 2] = (dst[o + 2] as f32 * factor) as u8;
            }
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise AND.
            Self(unsafe { _mm_and_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            // SAFETY: baseline x86_64 SSE bitwise OR.
            Self(unsafe { _mm_or_ps(self.0, rhs.0) })
        }

        #[inline]
        pub fn any(self) -> bool {
            // SAFETY: baseline x86_64 SSE sign-bit extraction.
            (unsafe { _mm_movemask_ps(self.0) }) != 0
        }

        #[inline]
        pub fn lane_mask(self) -> LaneMask {
            // SAFETY: baseline x86_64 SSE 4-bit lane mask extraction.
            LaneMask((unsafe { _mm_movemask_ps(self.0) }) as u8)
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            // SAFETY: baseline x86_64 SSE 4-bit lane mask extraction.
            (unsafe { _mm_movemask_ps(self.0) }) as u8
        }
    }

    #[inline]
    pub fn sub_filter_rgb_row(rgb: &[u8], dst: &mut [u8]) {
        let len = rgb.len();
        assert_eq!(dst.len(), len);
        if len < 3 {
            dst.copy_from_slice(rgb);
            return;
        }
        dst[..3].copy_from_slice(&rgb[..3]);
        let mut i = 3usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len` guarantees 16 readable bytes at `i`.
            let c = unsafe { _mm_loadu_si128(rgb[i..].as_ptr().cast::<__m128i>()) };
            // SAFETY: `i >= 3` and `i + 16 <= len` guarantees 16 readable bytes at `i - 3`.
            let l = unsafe { _mm_loadu_si128(rgb[i - 3..].as_ptr().cast::<__m128i>()) };
            // SAFETY: baseline x86_64 SSE2 wrapping byte subtraction.
            let d = unsafe { _mm_sub_epi8(c, l) };
            // SAFETY: `i + 16 <= len == dst.len()` guarantees 16 writable bytes at `i`.
            unsafe { _mm_storeu_si128(dst[i..].as_mut_ptr().cast::<__m128i>(), d) };
            i += 16;
        }
        while i < len {
            dst[i] = rgb[i].wrapping_sub(rgb[i - 3]);
            i += 1;
        }
    }

    #[inline]
    pub fn sub_filter_rgba_row(rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
        super::sub_filter_rgba_scalar(rgb, alpha, dst);
    }

    #[inline]
    pub fn zbuf_to_alpha_mask(zbuf: &[f32], alpha: &mut [u8]) {
        let len = zbuf.len();
        assert_eq!(alpha.len(), len);
        // SAFETY: baseline x86_64 SSE broadcast.
        let v2 = unsafe { _mm_set1_ps(2.0) };
        let mut i = 0usize;
        while i + 16 <= len {
            let zs = &zbuf[i..i + 16];
            // SAFETY: `zs` has 16 readable `f32` values; load `0..4`.
            let z0 = unsafe { _mm_loadu_ps(zs.as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `4..8`.
            let z1 = unsafe { _mm_loadu_ps(zs[4..].as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `8..12`.
            let z2 = unsafe { _mm_loadu_ps(zs[8..].as_ptr()) };
            // SAFETY: `zs` has 16 readable `f32` values; load `12..16`.
            let z3 = unsafe { _mm_loadu_ps(zs[12..].as_ptr()) };
            // SAFETY: baseline x86_64 SSE `<` comparison (`0xFFFF_FFFF` when `z < 2.0`).
            let m0 = unsafe { _mm_cmplt_ps(z0, v2) };
            // SAFETY: baseline x86_64 SSE `<` comparison.
            let m1 = unsafe { _mm_cmplt_ps(z1, v2) };
            // SAFETY: baseline x86_64 SSE `<` comparison.
            let m2 = unsafe { _mm_cmplt_ps(z2, v2) };
            // SAFETY: baseline x86_64 SSE `<` comparison.
            let m3 = unsafe { _mm_cmplt_ps(z3, v2) };
            // SAFETY: baseline x86_64 SSE2 zero-cost register cast.
            let i0 = unsafe { _mm_castps_si128(m0) };
            // SAFETY: baseline x86_64 SSE2 zero-cost register cast.
            let i1 = unsafe { _mm_castps_si128(m1) };
            // SAFETY: baseline x86_64 SSE2 zero-cost register cast.
            let i2 = unsafe { _mm_castps_si128(m2) };
            // SAFETY: baseline x86_64 SSE2 zero-cost register cast.
            let i3 = unsafe { _mm_castps_si128(m3) };
            // SAFETY: baseline x86_64 SSE2 saturating pack of `0`/`-1` i32 lanes to i16.
            let p01 = unsafe { _mm_packs_epi32(i0, i1) };
            // SAFETY: baseline x86_64 SSE2 saturating pack of `0`/`-1` i32 lanes to i16.
            let p23 = unsafe { _mm_packs_epi32(i2, i3) };
            // SAFETY: baseline x86_64 SSE2 saturating pack of `0`/`-1` i16 lanes to `0x00`/`0xFF` bytes.
            let packed = unsafe { _mm_packs_epi16(p01, p23) };
            // SAFETY: `i + 16 <= len == alpha.len()` guarantees 16 writable bytes at `i`.
            unsafe { _mm_storeu_si128(alpha[i..].as_mut_ptr().cast::<__m128i>(), packed) };
            i += 16;
        }
        while i < len {
            alpha[i] = if zbuf[i] < 2.0 { 255 } else { 0 };
            i += 1;
        }
    }
}

// ============================================================================
// Backend 4: Aligned Scalar Fallback (any other target, or wasm32 without simd128)
// ============================================================================
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "sse2")
)))]
mod imp {
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct F32x4(pub(super) [f32; 4]);

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Mask32x4(pub(super) [bool; 4]);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct LaneMask(u8);

    impl LaneMask {
        #[inline]
        pub fn is_empty(self) -> bool {
            self.0 == 0
        }

        #[inline]
        pub fn is_all(self) -> bool {
            self.0 == 0xF
        }

        #[inline]
        pub fn lane(self, i: usize) -> bool {
            (self.0 & (1u8 << i)) != 0
        }

        #[inline]
        pub fn and_not(self, other: Self) -> Self {
            Self(self.0 & !other.0)
        }
    }

    impl F32x4 {
        #[inline]
        pub fn splat(v: f32) -> Self {
            Self([v; 4])
        }

        #[inline]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self([a, b, c, d])
        }

        #[inline]
        pub fn load_slice(s: &[f32]) -> Self {
            Self([s[0], s[1], s[2], s[3]])
        }

        #[inline]
        pub fn store_slice(self, dst: &mut [f32]) {
            dst[..4].copy_from_slice(&self.0);
        }

        #[inline]
        pub fn to_array(self) -> [f32; 4] {
            self.0
        }

        #[inline]
        pub fn add_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] + rhs.0[0],
                self.0[1] + rhs.0[1],
                self.0[2] + rhs.0[2],
                self.0[3] + rhs.0[3],
            ])
        }

        #[inline]
        pub fn sub_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] - rhs.0[0],
                self.0[1] - rhs.0[1],
                self.0[2] - rhs.0[2],
                self.0[3] - rhs.0[3],
            ])
        }

        #[inline]
        pub fn mul_v(self, rhs: Self) -> Self {
            Self([
                self.0[0] * rhs.0[0],
                self.0[1] * rhs.0[1],
                self.0[2] * rhs.0[2],
                self.0[3] * rhs.0[3],
            ])
        }

        #[inline]
        pub fn min(self, rhs: Self) -> Self {
            Self([
                self.0[0].min(rhs.0[0]),
                self.0[1].min(rhs.0[1]),
                self.0[2].min(rhs.0[2]),
                self.0[3].min(rhs.0[3]),
            ])
        }

        #[inline]
        pub fn max(self, rhs: Self) -> Self {
            Self([
                self.0[0].max(rhs.0[0]),
                self.0[1].max(rhs.0[1]),
                self.0[2].max(rhs.0[2]),
                self.0[3].max(rhs.0[3]),
            ])
        }

        #[inline]
        pub fn ge(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] >= rhs.0[0],
                self.0[1] >= rhs.0[1],
                self.0[2] >= rhs.0[2],
                self.0[3] >= rhs.0[3],
            ])
        }

        #[inline]
        pub fn gt(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] > rhs.0[0],
                self.0[1] > rhs.0[1],
                self.0[2] > rhs.0[2],
                self.0[3] > rhs.0[3],
            ])
        }

        #[inline]
        pub fn lt(self, rhs: Self) -> Mask32x4 {
            Mask32x4([
                self.0[0] < rhs.0[0],
                self.0[1] < rhs.0[1],
                self.0[2] < rhs.0[2],
                self.0[3] < rhs.0[3],
            ])
        }

        #[inline]
        pub fn select(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
            Self([
                if mask.0[0] {
                    if_true.0[0]
                } else {
                    if_false.0[0]
                },
                if mask.0[1] {
                    if_true.0[1]
                } else {
                    if_false.0[1]
                },
                if mask.0[2] {
                    if_true.0[2]
                } else {
                    if_false.0[2]
                },
                if mask.0[3] {
                    if_true.0[3]
                } else {
                    if_false.0[3]
                },
            ])
        }

        #[inline]
        pub fn and_mask(self, mask: Mask32x4) -> Self {
            Self([
                if mask.0[0] { self.0[0] } else { 0.0 },
                if mask.0[1] { self.0[1] } else { 0.0 },
                if mask.0[2] { self.0[2] } else { 0.0 },
                if mask.0[3] { self.0[3] } else { 0.0 },
            ])
        }

        #[inline]
        pub fn store_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self, dst: &mut [u8]) {
            let packed = Self::pack_rgb4(r, g, b, zero, c255);
            dst[..12].copy_from_slice(&packed);
        }

        #[inline]
        pub fn pack_rgb4(r: Self, g: Self, b: Self, zero: Self, c255: Self) -> [u8; 12] {
            let ra = r.max(zero).min(c255).0;
            let ga = g.max(zero).min(c255).0;
            let ba = b.max(zero).min(c255).0;
            [
                ra[0] as u8, ga[0] as u8, ba[0] as u8,
                ra[1] as u8, ga[1] as u8, ba[1] as u8,
                ra[2] as u8, ga[2] as u8, ba[2] as u8,
                ra[3] as u8, ga[3] as u8, ba[3] as u8,
            ]
        }

        #[inline]
        pub fn scale_rgb4(self, dst: &mut [u8]) {
            for (lane, &factor) in self.0.iter().enumerate() {
                let o = lane * 3;
                dst[o] = (dst[o] as f32 * factor) as u8;
                dst[o + 1] = (dst[o + 1] as f32 * factor) as u8;
                dst[o + 2] = (dst[o + 2] as f32 * factor) as u8;
            }
        }
    }

    impl Mask32x4 {
        #[inline]
        pub fn and(self, rhs: Self) -> Self {
            Self([
                self.0[0] && rhs.0[0],
                self.0[1] && rhs.0[1],
                self.0[2] && rhs.0[2],
                self.0[3] && rhs.0[3],
            ])
        }

        #[inline]
        pub fn or(self, rhs: Self) -> Self {
            Self([
                self.0[0] || rhs.0[0],
                self.0[1] || rhs.0[1],
                self.0[2] || rhs.0[2],
                self.0[3] || rhs.0[3],
            ])
        }

        #[inline]
        pub fn any(self) -> bool {
            self.0[0] || self.0[1] || self.0[2] || self.0[3]
        }

        #[inline]
        pub fn lane_mask(self) -> LaneMask {
            LaneMask(self.bitmask())
        }

        #[inline]
        pub fn bitmask(self) -> u8 {
            (self.0[0] as u8)
                | ((self.0[1] as u8) << 1)
                | ((self.0[2] as u8) << 2)
                | ((self.0[3] as u8) << 3)
        }
    }

    #[inline]
    pub fn sub_filter_rgb_row(rgb: &[u8], dst: &mut [u8]) {
        assert_eq!(dst.len(), rgb.len());
        if rgb.len() < 3 {
            dst.copy_from_slice(rgb);
            return;
        }
        dst[..3].copy_from_slice(&rgb[..3]);
        for ((d, &cur), &left) in dst[3..].iter_mut().zip(&rgb[3..]).zip(rgb) {
            *d = cur.wrapping_sub(left);
        }
    }

    #[inline]
    pub fn sub_filter_rgba_row(rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
        super::sub_filter_rgba_scalar(rgb, alpha, dst);
    }

    #[inline]
    pub fn zbuf_to_alpha_mask(zbuf: &[f32], alpha: &mut [u8]) {
        assert_eq!(alpha.len(), zbuf.len());
        for (a, &z) in alpha.iter_mut().zip(zbuf) {
            *a = if z < 2.0 { 255 } else { 0 };
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn sub_filter_rgba_scalar(rgb: &[u8], alpha: &[u8], dst: &mut [u8]) {
    assert_eq!(rgb.len(), alpha.len() * 3);
    assert_eq!(dst.len(), alpha.len() * 4);
    let mut left = [0u8; 4];
    for (d, (color, &a)) in dst
        .chunks_exact_mut(4)
        .zip(rgb.chunks_exact(3).zip(alpha))
    {
        let pixel = if a == 0 { [0; 4] } else { [color[0], color[1], color[2], a] };
        d[0] = pixel[0].wrapping_sub(left[0]);
        d[1] = pixel[1].wrapping_sub(left[1]);
        d[2] = pixel[2].wrapping_sub(left[2]);
        d[3] = pixel[3].wrapping_sub(left[3]);
        left = pixel;
    }
}

/// Count leading zero bytes using 16-byte dual-`u64` loads.
#[inline]
pub(crate) fn count_zero_bytes(bytes: &[u8]) -> usize {
    let mut i = 0usize;
    let len = bytes.len();
    while i + 16 <= len {
        let w0 = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("eight-byte chunk"));
        let w1 = u64::from_le_bytes(bytes[i + 8..i + 16].try_into().expect("eight-byte chunk"));
        if (w0 | w1) != 0 {
            return if w0 != 0 {
                i + (w0.trailing_zeros() / 8) as usize
            } else {
                i + 8 + (w1.trailing_zeros() / 8) as usize
            };
        }
        i += 16;
    }
    if i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("eight-byte chunk"));
        if w != 0 {
            return i + (w.trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    while i < len && bytes[i] == 0 {
        i += 1;
    }
    i
}

/// Count leading occurrences of `byte` using single-load `u64` XOR checks.
#[inline]
pub(crate) fn count_byte_run(bytes: &[u8], byte: u8) -> usize {
    let splat = u64::from_ne_bytes([byte; 8]);
    let mut i = 0usize;
    let len = bytes.len();
    while i + 8 <= len {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().expect("eight-byte chunk"));
        let diff = w ^ splat;
        if diff != 0 {
            return i + (diff.trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    while i < len && bytes[i] == byte {
        i += 1;
    }
    i
}

/// Fill an RGB pixel span with repeating `(r, g, b)` triplets (16 pixels = 48 B per NEON group).
#[inline]
pub(crate) fn fill_rgb_span(span: &mut [u8], r: u8, g: u8, b: u8) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u8, vst1q_u8};
        let len = span.len();
        if len >= 48 {
            let p0_arr = [r, g, b, r, g, b, r, g, b, r, g, b, r, g, b, r];
            let p1_arr = [g, b, r, g, b, r, g, b, r, g, b, r, g, b, r, g];
            let p2_arr = [b, r, g, b, r, g, b, r, g, b, r, g, b, r, g, b];
            // SAFETY: each pattern array has 16 initialized bytes on the stack.
            let p0 = unsafe { vld1q_u8(p0_arr.as_ptr()) };
            // SAFETY: each pattern array has 16 initialized bytes on the stack.
            let p1 = unsafe { vld1q_u8(p1_arr.as_ptr()) };
            // SAFETY: each pattern array has 16 initialized bytes on the stack.
            let p2 = unsafe { vld1q_u8(p2_arr.as_ptr()) };
            let ptr = span.as_mut_ptr();
            let mut off = 0usize;
            while off + 96 <= len {
                // SAFETY: `off + 96 <= len` guarantees 96 writable bytes from `ptr.add(off)`.
                let d0 = unsafe { ptr.add(off) };
                // SAFETY: 16 writable bytes at `d0`.
                unsafe { vst1q_u8(d0, p0) };
                // SAFETY: `off + 96 <= len` guarantees 16 writable bytes at `off + 16`.
                let d1 = unsafe { ptr.add(off + 16) };
                // SAFETY: 16 writable bytes at `d1`.
                unsafe { vst1q_u8(d1, p1) };
                // SAFETY: `off + 96 <= len` guarantees 16 writable bytes at `off + 32`.
                let d2 = unsafe { ptr.add(off + 32) };
                // SAFETY: 16 writable bytes at `d2`.
                unsafe { vst1q_u8(d2, p2) };
                // SAFETY: `off + 96 <= len` guarantees 16 writable bytes at `off + 48`.
                let d3 = unsafe { ptr.add(off + 48) };
                // SAFETY: 16 writable bytes at `d3`.
                unsafe { vst1q_u8(d3, p0) };
                // SAFETY: `off + 96 <= len` guarantees 16 writable bytes at `off + 64`.
                let d4 = unsafe { ptr.add(off + 64) };
                // SAFETY: 16 writable bytes at `d4`.
                unsafe { vst1q_u8(d4, p1) };
                // SAFETY: `off + 96 <= len` guarantees 16 writable bytes at `off + 80`.
                let d5 = unsafe { ptr.add(off + 80) };
                // SAFETY: 16 writable bytes at `d5`.
                unsafe { vst1q_u8(d5, p2) };
                off += 96;
            }
            if off + 48 <= len {
                // SAFETY: `off + 48 <= len` guarantees 16 writable bytes at `off`.
                let d0 = unsafe { ptr.add(off) };
                // SAFETY: 16 writable bytes at `d0`.
                unsafe { vst1q_u8(d0, p0) };
                // SAFETY: `off + 48 <= len` guarantees 16 writable bytes at `off + 16`.
                let d1 = unsafe { ptr.add(off + 16) };
                // SAFETY: 16 writable bytes at `d1`.
                unsafe { vst1q_u8(d1, p1) };
                // SAFETY: `off + 48 <= len` guarantees 16 writable bytes at `off + 32`.
                let d2 = unsafe { ptr.add(off + 32) };
                // SAFETY: 16 writable bytes at `d2`.
                unsafe { vst1q_u8(d2, p2) };
                off += 48;
            }
            for dst in span[off..].chunks_exact_mut(3) {
                dst[0] = r;
                dst[1] = g;
                dst[2] = b;
            }
            return;
        }
        for dst in span.chunks_exact_mut(3) {
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let pat = [
            r, g, b, r, g, b, r, g, b, r, g, b,
            r, g, b, r, g, b, r, g, b, r, g, b,
            r, g, b, r, g, b, r, g, b, r, g, b,
            r, g, b, r, g, b, r, g, b, r, g, b,
        ];
        let mut chunks = span.chunks_exact_mut(48);
        for dst in &mut chunks {
            dst.copy_from_slice(&pat);
        }
        for dst in chunks.into_remainder().chunks_exact_mut(3) {
            dst[0] = r;
            dst[1] = g;
            dst[2] = b;
        }
    }
}

pub(crate) use imp::{
    sub_filter_rgb_row, sub_filter_rgba_row, zbuf_to_alpha_mask, F32x4, Mask32x4,
};

impl F32x4 {
    /// `[base, base + step, base + 2*step, base + 3*step]`.
    #[inline]
    pub fn step_from(base: f32, step: f32) -> Self {
        Self::new(base, base + step, base + step * 2.0, base + step * 3.0)
    }

    #[inline]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }
}

impl Add for F32x4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_v(rhs)
    }
}

impl Sub for F32x4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_v(rhs)
    }
}

impl Mul for F32x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_v(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32x4_ops_and_masks_match_scalar() {
        let a = F32x4::new(1.5, -2.0, 4.0, 0.25);
        let b = F32x4::new(0.5, 3.0, 4.0, -1.0);
        assert_eq!((a + b).to_array(), [2.0, 1.0, 8.0, -0.75]);
        assert_eq!((a - b).to_array(), [1.0, -5.0, 0.0, 1.25]);
        assert_eq!((a * b).to_array(), [0.75, -6.0, 16.0, -0.25]);
        assert_eq!(a.min(b).to_array(), [0.5, -2.0, 4.0, -1.0]);
        assert_eq!(a.max(b).to_array(), [1.5, 3.0, 4.0, 0.25]);

        let m_ge = a.ge(b);
        assert_eq!(m_ge.bitmask(), 0b1101);
        assert!(m_ge.any());

        let m_gt = a.gt(b);
        assert_eq!(m_gt.bitmask(), 0b1001);

        let m_lt = a.lt(b);
        assert_eq!(m_lt.bitmask(), 0b0010);

        let sel = F32x4::select(m_gt, F32x4::splat(10.0), F32x4::splat(-10.0));
        assert_eq!(sel.to_array(), [10.0, -10.0, -10.0, 10.0]);

        let mut buf = [0.0f32; 6];
        F32x4::step_from(2.0, 1.5).store_slice(&mut buf[1..5]);
        assert_eq!(buf, [0.0, 2.0, 3.5, 5.0, 6.5, 0.0]);
        assert_eq!(
            F32x4::load_slice(&buf[1..5]).to_array(),
            [2.0, 3.5, 5.0, 6.5]
        );
    }

    #[test]
    fn lane_mask_and_store_rgb4_match_scalar() {
        for bits in 0u8..16 {
            let a = F32x4::new(
                if (bits & 1) != 0 { 0.0 } else { 2.0 },
                if (bits & 2) != 0 { 0.0 } else { 2.0 },
                if (bits & 4) != 0 { 0.0 } else { 2.0 },
                if (bits & 8) != 0 { 0.0 } else { 2.0 },
            );
            let m = a.lt(F32x4::splat(1.0)).lane_mask();
            assert_eq!(m.is_empty(), bits == 0, "bits={bits}");
            assert_eq!(m.is_all(), bits == 0xF, "bits={bits}");
            for lane in 0..4 {
                assert_eq!(m.lane(lane), (bits & (1 << lane)) != 0, "bits={bits} lane={lane}");
            }
        }
        let zero = F32x4::splat(0.0);
        let c255 = F32x4::splat(255.0);
        let cases = [
            (
                [-10.0, 0.0, 127.9, 255.0],
                [-0.0, 0.5, 254.99, 300.0],
                [f32::NEG_INFINITY, f32::NAN, 42.1, f32::INFINITY],
            ),
            (
                [1.0, 2.0, 3.0, 4.0],
                [10.0, 20.0, 30.0, 40.0],
                [100.0, 150.0, 200.0, 250.0],
            ),
        ];
        for (ra, ga, ba) in cases {
            let r = F32x4::new(ra[0], ra[1], ra[2], ra[3]);
            let g = F32x4::new(ga[0], ga[1], ga[2], ga[3]);
            let b = F32x4::new(ba[0], ba[1], ba[2], ba[3]);
            let expected: [u8; 12] = std::array::from_fn(|k| {
                let lane = k / 3;
                let v = match k % 3 {
                    0 => ra[lane],
                    1 => ga[lane],
                    _ => ba[lane],
                };
                let c = if v.is_nan() { 0.0 } else { v.clamp(0.0, 255.0) };
                c as u8
            });
            assert_eq!(F32x4::pack_rgb4(r, g, b, zero, c255), expected);
            let mut dst = [0xAAu8; 16];
            F32x4::store_rgb4(r, g, b, zero, c255, &mut dst[2..14]);
            assert_eq!(&dst[2..14], &expected);
            assert_eq!(dst[0], 0xAA);
            assert_eq!(dst[1], 0xAA);
            assert_eq!(dst[14], 0xAA);
            assert_eq!(dst[15], 0xAA);
        }

        // Verify `scale_rgb4` matches scalar `(px as f32 * factor) as u8` bit-for-bit.
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        for _ in 0..1_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut src = [0xAAu8; 16];
            for b in &mut src[2..14] {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (rng >> 56) as u8;
            }
            let factors: [f32; 4] = std::array::from_fn(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                0.68 + 0.32 * ((rng >> 40) as f32 / ((1u32 << 24) as f32))
            });
            let mut expected = src;
            for (lane, &f) in factors.iter().enumerate() {
                let o = 2 + lane * 3;
                expected[o] = (expected[o] as f32 * f) as u8;
                expected[o + 1] = (expected[o + 1] as f32 * f) as u8;
                expected[o + 2] = (expected[o + 2] as f32 * f) as u8;
            }
            let fv = F32x4::new(factors[0], factors[1], factors[2], factors[3]);
            fv.scale_rgb4(&mut src[2..14]);
            assert_eq!(src, expected);
        }
    }

    #[test]
    fn png_filters_alpha_mask_and_run_scanners_match_scalar() {
        // Test RGB and RGBA Sub-filters across all lengths 0..=67 pixels.
        for w in 0..=67usize {
            let rgb: Vec<u8> = (0..w * 3).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let alpha: Vec<u8> = (0..w)
                .map(|i| if i % 5 == 0 || i % 7 == 1 { 0 } else { ((i * 41 + 1) & 0xFF).max(1) as u8 })
                .collect();

            let mut got_rgb = vec![0xCCu8; w * 3];
            sub_filter_rgb_row(&rgb, &mut got_rgb);
            let mut exp_rgb = vec![0u8; w * 3];
            if w > 0 {
                exp_rgb[..3].copy_from_slice(&rgb[..3]);
                for i in 3..w * 3 {
                    exp_rgb[i] = rgb[i].wrapping_sub(rgb[i - 3]);
                }
            }
            assert_eq!(got_rgb, exp_rgb, "rgb sub filter mismatch w={w}");

            let mut got_rgba = vec![0xCCu8; w * 4];
            sub_filter_rgba_row(&rgb, &alpha, &mut got_rgba);
            let mut exp_rgba = vec![0u8; w * 4];
            let mut left = [0u8; 4];
            for x in 0..w {
                let a = alpha[x];
                let px = if a == 0 {
                    [0; 4]
                } else {
                    [rgb[x * 3], rgb[x * 3 + 1], rgb[x * 3 + 2], a]
                };
                for c in 0..4 {
                    exp_rgba[x * 4 + c] = px[c].wrapping_sub(left[c]);
                }
                left = px;
            }
            assert_eq!(got_rgba, exp_rgba, "rgba sub filter mismatch w={w}");

            // Depth-to-alpha mask across boundary values including NaN and 2.0.
            let zvals = [-1.0f32, 0.0, 0.5, 1.9999, 2.0, 2.0001, 10.0, f32::NAN];
            let zbuf: Vec<f32> = (0..w).map(|i| zvals[(i * 3 + w) % zvals.len()]).collect();
            let mut got_a = vec![0xAAu8; w];
            zbuf_to_alpha_mask(&zbuf, &mut got_a);
            let exp_a: Vec<u8> = zbuf.iter().map(|&z| if z < 2.0 { 255 } else { 0 }).collect();
            assert_eq!(got_a, exp_a, "zbuf_to_alpha_mask mismatch w={w}");
        }

        // Test count_zero_bytes and count_byte_run at every position and length.
        for len in 0..=40usize {
            let zeros = vec![0u8; len];
            assert_eq!(count_zero_bytes(&zeros), len);
            assert_eq!(count_byte_run(&zeros, 0), len);
            let fill = vec![0x5Au8; len];
            assert_eq!(count_byte_run(&fill, 0x5A), len);
            for pos in 0..len {
                let mut z = vec![0u8; len];
                z[pos] = 1;
                assert_eq!(count_zero_bytes(&z), pos);
                let mut f = vec![0x5Au8; len];
                f[pos] = 0x5B;
                assert_eq!(count_byte_run(&f, 0x5A), pos);
            }
        }

        // Test LaneMask::and_not and F32x4::and_mask.
        let v = F32x4::new(1.5, -2.5, 3.0, 4.25);
        let m1 = v.gt(F32x4::splat(0.0));
        let m2 = v.gt(F32x4::splat(2.0));
        let diff = m1.lane_mask().and_not(m2.lane_mask());
        assert!(diff.lane(0) && !diff.lane(1) && !diff.lane(2) && !diff.lane(3));
        assert_eq!(v.and_mask(m1).to_array(), [1.5, 0.0, 3.0, 4.25]);
    }

    #[test]
    fn fill_rgb_span_matches_scalar_all_lengths() {
        for px in 0..=80usize {
            let mut got = vec![0xEEu8; px * 3];
            fill_rgb_span(&mut got, 0x12, 0x34, 0x56);
            let mut exp = vec![0u8; px * 3];
            for c in exp.chunks_exact_mut(3) {
                c[0] = 0x12;
                c[1] = 0x34;
                c[2] = 0x56;
            }
            assert_eq!(got, exp, "fill_rgb_span mismatch px={px}");
        }
    }
}
