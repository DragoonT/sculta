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
    use core::arch::aarch64::{vaddvq_u32, vdupq_n_u32, vdupq_n_u8, vld1q_u8};
    // Each byte contributes to its own prefix sum and every later one in the block.
    const WEIGHTS: [u8; 16] = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1];
    // SAFETY: NEON is enabled and WEIGHTS contains 16 initialized bytes.
    let weights = unsafe { vld1q_u8(WEIGHTS.as_ptr()) };
    // SAFETY: NEON is enabled for this target.
    let ones = unsafe { vdupq_n_u8(1) };
    // SAFETY: NEON is enabled for this target.
    let mut sum = unsafe { vdupq_n_u32(0) };
    let mut weighted = sum;
    let mut previous = sum;
    let mut blocks = chunk.chunks_exact(16);
    for block in &mut blocks {
        // SAFETY: each complete block contains 16 readable bytes, with no alignment requirement.
        let data = unsafe { vld1q_u8(block.as_ptr()) };
        // vdotq_u32 requires Rust 1.98. Use the instructions directly on our MSRV.
        // SAFETY: NEON and dotprod are enabled. Only the declared registers are modified.
        unsafe {
            core::arch::asm!(
                "add {previous:v}.4s, {previous:v}.4s, {sum:v}.4s",
                "udot {sum:v}.4s, {data:v}.16b, {ones:v}.16b",
                "udot {weighted:v}.4s, {data:v}.16b, {weights:v}.16b",
                previous = inout(vreg) previous,
                sum = inout(vreg) sum,
                weighted = inout(vreg) weighted,
                data = in(vreg) data,
                ones = in(vreg) ones,
                weights = in(vreg) weights,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
    }
    // Each preceding block's sum contributes to all 16 prefixes of the next block.
    // SAFETY: NEON is enabled for these horizontal sums.
    let reduce = |v| unsafe { vaddvq_u32(v) };
    (
        reduce(sum),
        reduce(weighted) + 16 * reduce(previous),
        blocks.remainder(),
    )
}

#[cfg(all(target_arch = "aarch64", target_feature = "crc", not(miri)))]
#[inline]
pub(super) fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32b, __crc32d, __crc32w};
    // SAFETY: the target enables CRC. PNG uses IEEE CRC-32, not CRC-32C.
    let mut crc = unsafe { __crc32w(u32::MAX, u32::from_le_bytes(*tag)) };
    let mut words = data.chunks_exact(8);
    for word in &mut words {
        let value = u64::from_le_bytes(word.try_into().expect("eight-byte chunk"));
        // SAFETY: the target enables CRC.
        crc = unsafe { __crc32d(crc, value) };
    }
    for &byte in words.remainder() {
        // SAFETY: the target enables CRC.
        crc = unsafe { __crc32b(crc, byte) };
    }
    !crc
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "crc", not(miri))))]
pub(super) fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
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

    const CRC32_TABLE: [u32; 256] = make_crc32_table();

    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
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
}
