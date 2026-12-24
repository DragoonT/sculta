//! PNG checksums. Keep native acceleration conditional on the compilation target.

/// Update both sums over a filtered row, carrying the previous row's checksum.
#[inline]
pub(super) fn adler32(previous: u32, row: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = previous & 0xffff;
    let mut s2 = previous >> 16;
    // Largest block for which even all 0xff bytes keep both sums within u32.
    for chunk in row.chunks(5552) {
        let (sum, weighted, tail) = block_sums(chunk);
        s2 += (chunk.len() - tail.len()) as u32 * s1 + weighted;
        s1 += sum;
        for &byte in tail {
            s1 += u32::from(byte);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "dotprod",
    target_feature = "neon",
    not(miri)
)))]
#[inline]
fn block_sums(chunk: &[u8]) -> (u32, u32, &[u8]) {
    let (mut s1, mut s2) = (0, 0);
    let mut iter = chunk.chunks_exact(8);
    for c in &mut iter {
        let b0 = c[0] as u32;
        let b1 = c[1] as u32;
        let b2 = c[2] as u32;
        let b3 = c[3] as u32;
        let b4 = c[4] as u32;
        let b5 = c[5] as u32;
        let b6 = c[6] as u32;
        let b7 = c[7] as u32;
        s2 += s1 * 8 + b0 * 8 + b1 * 7 + b2 * 6 + b3 * 5 + b4 * 4 + b5 * 3 + b6 * 2 + b7;
        s1 += b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
    }
    (s1, s2, iter.remainder())
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "dotprod",
    target_feature = "neon",
    not(miri)
))]
#[inline]
fn block_sums(chunk: &[u8]) -> (u32, u32, &[u8]) {
    use core::arch::aarch64::{vaddq_u32, vaddvq_u32, vdupq_n_u32, vdupq_n_u8, vld1q_u8};
    // Unrolled 32-byte blocks break the 3-cycle `udot` latency chain across two independent streams.
    const W_HI: [u8; 16] = [32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17];
    const W_LO: [u8; 16] = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    // SAFETY: NEON is enabled and W_HI contains 16 initialized bytes.
    let w_hi = unsafe { vld1q_u8(W_HI.as_ptr()) };
    // SAFETY: NEON is enabled and W_LO contains 16 initialized bytes.
    let w_lo = unsafe { vld1q_u8(W_LO.as_ptr()) };
    // SAFETY: NEON is enabled for this target.
    let ones = unsafe { vdupq_n_u8(1) };
    // SAFETY: NEON is enabled for this target.
    let zero = unsafe { vdupq_n_u32(0) };
    let mut sum0 = zero;
    let mut sum1 = zero;
    let mut weighted0 = zero;
    let mut weighted1 = zero;
    let mut previous = zero;
    let mut blocks = chunk.chunks_exact(32);
    for block in &mut blocks {
        // SAFETY: each complete block contains 32 readable bytes; load low 16.
        let d0 = unsafe { vld1q_u8(block.as_ptr()) };
        // SAFETY: each complete block contains 32 readable bytes; load high 16.
        let d1 = unsafe { vld1q_u8(block[16..].as_ptr()) };
        // vdotq_u32 requires Rust 1.98. Use the instructions directly on our MSRV.
        // SAFETY: NEON and dotprod are enabled. Only the declared registers are modified.
        unsafe {
            core::arch::asm!(
                "add {previous:v}.4s, {previous:v}.4s, {sum0:v}.4s",
                "add {previous:v}.4s, {previous:v}.4s, {sum1:v}.4s",
                "udot {sum0:v}.4s, {d0:v}.16b, {ones:v}.16b",
                "udot {sum1:v}.4s, {d1:v}.16b, {ones:v}.16b",
                "udot {weighted0:v}.4s, {d0:v}.16b, {w_hi:v}.16b",
                "udot {weighted1:v}.4s, {d1:v}.16b, {w_lo:v}.16b",
                previous = inout(vreg) previous,
                sum0 = inout(vreg) sum0,
                sum1 = inout(vreg) sum1,
                weighted0 = inout(vreg) weighted0,
                weighted1 = inout(vreg) weighted1,
                d0 = in(vreg) d0,
                d1 = in(vreg) d1,
                ones = in(vreg) ones,
                w_hi = in(vreg) w_hi,
                w_lo = in(vreg) w_lo,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
    }
    // SAFETY: NEON is enabled for vector additions.
    let sum_v = unsafe { vaddq_u32(sum0, sum1) };
    // SAFETY: NEON is enabled for vector additions.
    let weighted_v = unsafe { vaddq_u32(weighted0, weighted1) };
    // SAFETY: NEON is enabled for these horizontal sums.
    let reduce = |v| unsafe { vaddvq_u32(v) };
    let mut s1 = reduce(sum_v);
    let mut s2 = reduce(weighted_v) + 32 * reduce(previous);
    let mut rem = blocks.remainder();
    if rem.len() >= 16 {
        // SAFETY: `rem.len() >= 16` guarantees 16 readable bytes at `rem.as_ptr()`.
        let d = unsafe { vld1q_u8(rem.as_ptr()) };
        let mut bs = zero;
        let mut bw = zero;
        // SAFETY: NEON and dotprod are enabled. Only the declared registers are modified.
        unsafe {
            core::arch::asm!(
                "udot {bs:v}.4s, {d:v}.16b, {ones:v}.16b",
                "udot {bw:v}.4s, {d:v}.16b, {w_lo:v}.16b",
                bs = inout(vreg) bs,
                bw = inout(vreg) bw,
                d = in(vreg) d,
                ones = in(vreg) ones,
                w_lo = in(vreg) w_lo,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        s2 += 16 * s1 + reduce(bw);
        s1 += reduce(bs);
        rem = &rem[16..];
    }
    (s1, s2, rem)
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc", not(miri)))]
#[inline]
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32b, __crc32d};
    let mut words = data.chunks_exact(8);
    for word in &mut words {
        let value = u64::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
        ]);
        // SAFETY: the target enables CRC.
        crc = unsafe { __crc32d(crc, value) };
    }
    for &byte in words.remainder() {
        // SAFETY: the target enables CRC.
        crc = unsafe { __crc32b(crc, byte) };
    }
    crc
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc", not(miri)))]
#[inline]
pub(super) fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    use core::arch::aarch64::__crc32w;
    // SAFETY: the target enables CRC. PNG uses IEEE CRC-32, not CRC-32C.
    let crc = unsafe { __crc32w(u32::MAX, u32::from_le_bytes(*tag)) };
    !crc32_update(crc, data)
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc", not(miri)))]
#[inline]
pub(crate) fn crc32_bytes(data: &[u8]) -> u32 {
    !crc32_update(u32::MAX, data)
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
const CRC32_TABLE: [u32; 256] = make_crc32_table();

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
#[inline]
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
pub(super) fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let crc = crc32_update(0xFFFF_FFFFu32, tag);
    !crc32_update(crc, data)
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
#[inline]
pub(crate) fn crc32_bytes(data: &[u8]) -> u32 {
    !crc32_update(0xFFFF_FFFFu32, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adler_matches_bytewise_updates_across_rows_and_block_boundaries() {
        let mut a = 1u32;
        let mut b = 0u32;
        let mut checksum = 1;
        let bytes: Vec<u8> = (0..12000).map(|i| (i * 71 + i / 13) as u8).collect();
        for n in (0..=33).chain([511, 5551, 5552, 5553, 11107]) {
            let row = &bytes[1..=n];
            for &byte in row {
                a = (a + u32::from(byte)) % 65521;
                b = (b + a) % 65521;
            }
            checksum = adler32(checksum, row);
            assert_eq!(checksum, (b << 16) | a, "row length {n}");
        }
        // Worst case for both u32 accumulators at the reduction boundary.
        let max = (65520 << 16) | 65520;
        let row = [255; 5552];
        assert_eq!(
            adler32(max, &row),
            adler32(adler32(max, &row[..1]), &row[1..])
        );
    }

    #[test]
    fn png_crc_includes_tag_and_all_tail_bytes() {
        assert_eq!(crc32(b"IEND", &[]), 0xae42_6082);
        assert_eq!(crc32(b"1234", b"56789"), 0xcbf4_3926);
        let bytes: Vec<u8> = (0..=255).collect();
        for n in 0..=31 {
            let data = &bytes[3..3 + n];
            let mut crc = u32::MAX;
            for &byte in b"IDAT".iter().chain(data) {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
                }
            }
            assert_eq!(crc32(b"IDAT", data), !crc, "data length {n}");
        }
    }

    #[test]
    fn crc32_bytes_matches_bitwise_ieee() {
        assert_eq!(crc32_bytes(&[]), 0x0000_0000);
        assert_eq!(crc32_bytes(b"123456789"), 0xcbf4_3926);
        let bytes: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(53).wrapping_add(7)).collect();
        for n in 0..=40 {
            let data = &bytes[..n];
            let mut crc = u32::MAX;
            for &byte in data {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { 0xedb8_8320 };
                }
            }
            assert_eq!(crc32_bytes(data), !crc, "len {n}");
        }
    }
}
