//! Pure-Rust, zero-dependency binary codecs used by importers and exporters:
//! - RFC 4648 Base64 encoding and decoding (for `.gltf` embedded buffers and images)
//! - RFC 1951 raw DEFLATE decompression (for compressed `.3mf` ZIP archives)
//! - Minimal ZIP archive reader (Stored + DEFLATE, with CRC-32 verification and zip-bomb caps)

const BASE64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode bytes as standard RFC 4648 Base64 with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    let cap = input.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(cap);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(BASE64_TABLE[(n & 0x3F) as usize] as char);
    }
    match chunks.remainder() {
        [a] => {
            let n = u32::from(*a) << 16;
            out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [a, b] => {
            let n = (u32::from(*a) << 16) | (u32::from(*b) << 8);
            out.push(BASE64_TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(BASE64_TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Decode standard (or URL-safe) Base64 text, skipping ASCII whitespace, up to `max_output` bytes.
pub(crate) fn base64_decode(input: &str, max_output: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() / 4).saturating_mul(3).min(max_output));
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut saw_pad = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            saw_pad = true;
            quad[qlen] = 0xFF;
            qlen += 1;
        } else {
            if saw_pad {
                return Err("invalid base64: data after padding".into());
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return Err(format!("invalid base64 byte 0x{b:02X}")),
            };
            quad[qlen] = val;
            qlen += 1;
        }
        if qlen == 4 {
            emit_base64_quad(quad, &mut out, max_output)?;
            qlen = 0;
        }
    }

    match qlen {
        0 => Ok(out),
        2 if !saw_pad => {
            // Accept unpadded 2-char tail (1 byte).
            emit_base64_quad([quad[0], quad[1], 0xFF, 0xFF], &mut out, max_output)?;
            Ok(out)
        }
        3 if !saw_pad => {
            // Accept unpadded 3-char tail (2 bytes).
            emit_base64_quad([quad[0], quad[1], quad[2], 0xFF], &mut out, max_output)?;
            Ok(out)
        }
        _ => Err("invalid base64: truncated final quantum".into()),
    }
}

fn emit_base64_quad(quad: [u8; 4], out: &mut Vec<u8>, max_output: usize) -> Result<(), String> {
    if quad[0] == 0xFF || quad[1] == 0xFF {
        return Err("invalid base64: unexpected padding".into());
    }
    let add = if quad[2] == 0xFF {
        if quad[3] != 0xFF {
            return Err("invalid base64: malformed padding".into());
        }
        1
    } else if quad[3] == 0xFF {
        2
    } else {
        3
    };
    if out.len().saturating_add(add) > max_output {
        return Err(format!(
            "base64 payload exceeds max size ({max_output} bytes)"
        ));
    }
    out.push((quad[0] << 2) | (quad[1] >> 4));
    if add >= 2 {
        out.push((quad[1] << 4) | (quad[2] >> 2));
    }
    if add == 3 {
        out.push((quad[2] << 6) | quad[3]);
    }
    Ok(())
}

/// Compute IEEE 802.3 CRC-32 (used by ZIP and PNG).
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

// ---------------------------------------------------------------------------
// RFC 1951 raw DEFLATE decompressor (pure Rust, bounded memory)
// ---------------------------------------------------------------------------

const MAX_HUFF_BITS: usize = 15;

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn refill(&mut self) {
        while self.bit_count <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_count < n {
            self.refill();
        }
        if self.bit_count < n {
            return Err("unexpected end of DEFLATE stream".into());
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let discard = self.bit_count % 8;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
    }

    fn read_exact_bytes(&mut self, len: usize) -> Result<Vec<u8>, String> {
        self.align_byte();
        let mut out = Vec::with_capacity(len);
        while out.len() < len && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
        let rem = len - out.len();
        let end = self
            .byte_pos
            .checked_add(rem)
            .ok_or_else(|| "DEFLATE stored block length overflow".to_string())?;
        if end > self.data.len() {
            return Err("truncated DEFLATE stored block".into());
        }
        out.extend_from_slice(&self.data[self.byte_pos..end]);
        self.byte_pos = end;
        Ok(out)
    }
}

struct HuffmanTree {
    counts: [u16; MAX_HUFF_BITS + 1],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; MAX_HUFF_BITS + 1];
        let mut max_bits = 0usize;
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFF_BITS {
                return Err("DEFLATE Huffman code length exceeds 15 bits".into());
            }
            if l > 0 {
                counts[l] = counts[l]
                    .checked_add(1)
                    .ok_or_else(|| "DEFLATE Huffman count overflow".to_string())?;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                counts,
                symbols: Vec::new(),
                max_bits: 0,
            });
        }
        // Check over-subscribed code space (RFC 1951 §3.2.2).
        let mut left: i32 = 1;
        for &c in &counts[1..=max_bits] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err("over-subscribed DEFLATE Huffman tree".into());
            }
        }
        let mut offsets = [0usize; MAX_HUFF_BITS + 1];
        let mut total = 0usize;
        for bits in 1..=max_bits {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        if self.max_bits == 0 {
            return Err("empty DEFLATE Huffman tree".into());
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or_else(|| "DEFLATE Huffman symbol out of bounds".into());
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid DEFLATE Huffman code".into())
    }
}

fn fixed_trees() -> Result<(HuffmanTree, HuffmanTree), String> {
    let mut lit_lengths = [0u8; 288];
    lit_lengths[0..144].fill(8);
    lit_lengths[144..256].fill(9);
    lit_lengths[256..280].fill(7);
    lit_lengths[280..288].fill(8);
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit_lengths)?,
        HuffmanTree::from_lengths(&dist_lengths)?,
    ))
}

fn read_dynamic_trees(br: &mut BitReader<'_>) -> Result<(HuffmanTree, HuffmanTree), String> {
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return Err("DEFLATE dynamic Huffman header out of range".into());
    }
    let mut cl_lengths = [0u8; 19];
    for &idx in &CL_ORDER[..hclen] {
        cl_lengths[idx] = br.read_bits(3)? as u8;
    }
    let cl_tree = HuffmanTree::from_lengths(&cl_lengths)?;
    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_tree.decode(br)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    return Err("DEFLATE repeat code 16 with no previous length".into());
                };
                let repeat = br.read_bits(2)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE code length repeat overflow".into());
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = br.read_bits(3)? as usize + 3;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE zero length repeat overflow".into());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = br.read_bits(7)? as usize + 11;
                if lengths.len() + repeat > total {
                    return Err("DEFLATE long zero length repeat overflow".into());
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            _ => return Err("invalid DEFLATE code-length symbol".into()),
        }
    }
    let lit_tree = HuffmanTree::from_lengths(&lengths[..hlit])?;
    let dist_tree = HuffmanTree::from_lengths(&lengths[hlit..])?;
    Ok((lit_tree, dist_tree))
}

/// Decompress a raw RFC 1951 DEFLATE stream (as stored in ZIP method 8), enforcing `max_output`.
pub(crate) fn inflate_raw(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::with_capacity(data.len().saturating_mul(2).min(max_output));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_exact_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("DEFLATE stored block length complement mismatch".into());
                }
                if out.len().saturating_add(len) > max_output {
                    return Err(format!(
                        "DEFLATE output exceeds max size ({max_output} bytes)"
                    ));
                }
                let raw = br.read_exact_bytes(len)?;
                out.extend_from_slice(&raw);
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    fixed_trees()?
                } else {
                    read_dynamic_trees(&mut br)?
                };
                loop {
                    let sym = lit_tree.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_output {
                            return Err(format!(
                                "DEFLATE output exceeds max size ({max_output} bytes)"
                            ));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let len_idx = usize::from(sym - 257);
                        if len_idx >= LEN_BASE.len() {
                            return Err(format!("invalid DEFLATE length symbol {sym}"));
                        }
                        let length = LEN_BASE[len_idx] + br.read_bits(LEN_EXTRA[len_idx])? as usize;
                        let dist_sym = usize::from(dist_tree.decode(&mut br)?);
                        if dist_sym >= DIST_BASE.len() {
                            return Err(format!("invalid DEFLATE distance symbol {dist_sym}"));
                        }
                        let dist =
                            DIST_BASE[dist_sym] + br.read_bits(DIST_EXTRA[dist_sym])? as usize;
                        if dist > out.len() {
                            return Err("DEFLATE back-reference before start of output".into());
                        }
                        if out.len().saturating_add(length) > max_output {
                            return Err(format!(
                                "DEFLATE output exceeds max size ({max_output} bytes)"
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust ZIP reader (Stored + DEFLATE)
// ---------------------------------------------------------------------------

const ZIP_LOCAL_SIG: u32 = 0x0403_4B50;
const ZIP_CENTRAL_SIG: u32 = 0x0201_4B50;
const ZIP_EOCD_SIG: u32 = 0x0605_4B50;

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, String> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Extract all regular file entries from a ZIP archive (supporting Stored and DEFLATE).
///
/// Enforces `max_total_bytes` across all extracted entries to prevent zip bombs.
pub(crate) fn read_zip_entries(
    bytes: &[u8],
    max_total_bytes: usize,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    if bytes.len() < 22 {
        return Err("ZIP archive too short".into());
    }
    // Locate End of Central Directory (EOCD) scanning backward up to 64 KiB + 22 bytes.
    let min_eocd = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    let mut pos = bytes.len() - 22;
    loop {
        if read_u32_le(bytes, pos)? == ZIP_EOCD_SIG {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20)?);
            if pos + 22 + comment_len == bytes.len() {
                eocd_off = Some(pos);
                break;
            }
        }
        if pos == min_eocd {
            break;
        }
        pos -= 1;
    }
    let eocd = eocd_off.ok_or_else(|| "ZIP missing End of Central Directory record".to_string())?;
    let entry_count = usize::from(read_u16_le(bytes, eocd + 10)?);
    let cd_size = read_u32_le(bytes, eocd + 12)? as usize;
    let cd_off = read_u32_le(bytes, eocd + 16)? as usize;
    let cd_end = cd_off
        .checked_add(cd_size)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| "ZIP central directory out of bounds".to_string())?;

    let mut entries = Vec::with_capacity(entry_count.min(256));
    let mut total_uncompressed = 0usize;
    let mut cur = cd_off;

    for _ in 0..entry_count {
        if cur + 46 > cd_end || read_u32_le(bytes, cur)? != ZIP_CENTRAL_SIG {
            return Err("ZIP corrupt central directory entry".into());
        }
        let method = read_u16_le(bytes, cur + 10)?;
        let expected_crc = read_u32_le(bytes, cur + 16)?;
        let comp_size = read_u32_le(bytes, cur + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cur + 24)? as usize;
        let name_len = usize::from(read_u16_le(bytes, cur + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, cur + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, cur + 32)?);
        let local_off = read_u32_le(bytes, cur + 42)? as usize;

        let name_end = cur + 46 + name_len;
        if name_end > cd_end {
            return Err("ZIP entry filename out of bounds".into());
        }
        let name = std::str::from_utf8(&bytes[cur + 46..name_end])
            .map_err(|e| format!("ZIP filename invalid UTF-8: {e}"))?
            .to_string();
        cur = name_end + extra_len + comment_len;

        if name.ends_with('/') {
            continue;
        }
        let remaining_budget = max_total_bytes.saturating_sub(total_uncompressed);
        if uncomp_size > remaining_budget {
            return Err(format!(
                "ZIP entry '{name}' exceeds decompressed size budget ({max_total_bytes} bytes)"
            ));
        }

        if local_off + 30 > bytes.len() || read_u32_le(bytes, local_off)? != ZIP_LOCAL_SIG {
            return Err(format!("ZIP corrupt local header for '{name}'"));
        }
        let local_name_len = usize::from(read_u16_le(bytes, local_off + 26)?);
        let local_extra_len = usize::from(read_u16_le(bytes, local_off + 28)?);
        let data_start = local_off
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(|| "ZIP data offset overflow".to_string())?;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| format!("ZIP data slice out of bounds for '{name}'"))?;
        let comp_data = &bytes[data_start..data_end];

        let data = match method {
            0 => comp_data.to_vec(),
            8 => inflate_raw(comp_data, remaining_budget)?,
            other => {
                return Err(format!(
                    "ZIP entry '{name}' uses unsupported compression method {other} (supported: Store=0, Deflate=8)"
                ));
            }
        };
        if data.len() != uncomp_size {
            return Err(format!(
                "ZIP entry '{name}' size mismatch: expected {uncomp_size}, got {}",
                data.len()
            ));
        }
        let actual_crc = crc32(&data);
        if actual_crc != expected_crc {
            return Err(format!(
                "ZIP entry '{name}' CRC-32 mismatch (expected 0x{expected_crc:08X}, got 0x{actual_crc:08X})"
            ));
        }
        total_uncompressed += data.len();
        entries.push((name, data));
    }

    Ok(entries)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

/// Decompress a zlib-wrapped (RFC 1950) DEFLATE stream, enforcing `max_output` and Adler-32 integrity.
pub(crate) fn inflate_zlib(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    if data.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return Err(format!(
            "unsupported zlib compression method {}",
            cmf & 0x0F
        ));
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("invalid zlib header checksum".into());
    }
    let has_dict = (flg & 0x20) != 0;
    let start = if has_dict { 6 } else { 2 };
    if data.len() < start + 4 {
        return Err("truncated zlib stream".into());
    }
    let out = inflate_raw(&data[start..data.len() - 4], max_output)?;
    let expected = u32::from_be_bytes([
        data[data.len() - 4],
        data[data.len() - 3],
        data[data.len() - 2],
        data[data.len() - 1],
    ]);
    let actual = adler32(&out);
    if actual != expected {
        return Err(format!(
            "zlib Adler-32 mismatch (expected 0x{expected:08X}, got 0x{actual:08X})"
        ));
    }
    Ok(out)
}

/// Write an uncompressed (Stored, method 0) ZIP archive where each file's data payload starts
/// on an `align`-byte boundary (e.g. `align = 64` for Apple USDZ compliance).
pub(crate) fn write_zip_aligned_stored(entries: &[(&str, &[u8])], align: usize) -> Vec<u8> {
    let est: usize = entries
        .iter()
        .map(|(n, d)| n.len() * 2 + d.len() + 128)
        .sum();
    let mut zip = Vec::with_capacity(est + 64);
    let mut central = Vec::with_capacity(entries.len() * 64);

    for &(name, data) in entries {
        let off = zip.len() as u32;
        let crc = crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();

        // Compute optional local extra-field padding so data payload starts on `align` boundary.
        let mut extra_len = 0usize;
        if align > 1 {
            let unaligned = zip.len() + 30 + nb.len();
            let rem = unaligned % align;
            if rem != 0 {
                let needed = align - rem;
                // ZIP extra field uses 4-byte header (id=0x1986 for USDZ, size=needed-4);
                // if needed < 4, pad an extra `align` bytes so the extra record is well-formed.
                extra_len = if needed >= 4 { needed } else { needed + align };
            }
        }

        zip.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(extra_len as u16).to_le_bytes());
        zip.extend_from_slice(nb);
        if extra_len >= 4 {
            // USDZ alignment extra field header (0x1986) + payload length + zero padding.
            zip.extend_from_slice(&0x1986u16.to_le_bytes());
            zip.extend_from_slice(&((extra_len - 4) as u16).to_le_bytes());
            zip.resize(zip.len() + extra_len - 4, 0);
        }
        zip.extend_from_slice(data);

        central.extend_from_slice(&ZIP_CENTRAL_SIG.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }

    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

#[cfg(test)]
mod tests {
    use super::{
        adler32, base64_decode, base64_encode, crc32, inflate_raw, inflate_zlib, read_zip_entries,
        write_zip_aligned_stored,
    };

    #[test]
    fn base64_round_trip_various_lengths() {
        for len in [0usize, 1, 2, 3, 4, 5, 17, 64, 255] {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let enc = base64_encode(&data);
            let dec = base64_decode(&enc, 1024).expect("valid base64");
            assert_eq!(dec, data, "length {len}");
        }
        let with_ws = "SGVs\r\nbG8g\nV29y bGQh";
        assert_eq!(
            base64_decode(with_ws, 64).expect("ws base64"),
            b"Hello World!"
        );
        assert!(base64_decode("SGVsbG8=", 2).is_err(), "budget cap enforced");
        assert!(base64_decode("@@@@", 64).is_err(), "invalid char rejected");
    }

    #[test]
    fn inflate_stored_fixed_and_dynamic_blocks() {
        // 1. Stored block (BFINAL=1, BTYPE=00): "hello"
        let stored = [0x01u8, 0x05, 0x00, 0xFA, 0xFF, b'h', b'e', b'l', b'l', b'o'];
        assert_eq!(inflate_raw(&stored, 64).expect("stored"), b"hello");

        // 2. Fixed Huffman (zlib/python raw deflate of "Hello, Sculta! Hello, Sculta!")
        // Verified raw RFC 1951 bytes for b"Hello, Sculta! Hello, Sculta!" (fixed Huffman, method 8):
        // Generated via standard deflate:
        // "aaaaa" in fixed Huffman: literal 'a' (97 -> 8-bit code 0x91 rev = 0b10001001), len=4 (sym 258 -> 7-bit 0b0000010), dist=1 (5-bit 0b00000), EOB (sym 256 -> 7-bit 0b0000000)
        // Let's also verify a known RFC 1951 fixed-Huffman stream for "hello":
        // Python zlib.compressobj(wbits=-15).compress(b"hello") + flush():
        let fixed_hello = [0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x07, 0x00];
        assert_eq!(
            inflate_raw(&fixed_hello, 64).expect("fixed hello"),
            b"hello"
        );

        // 3. Repeated string with LZ77 back-reference (fixed Huffman, zlib wbits=-15):
        let rep_hello = [203, 72, 205, 201, 201, 87, 200, 64, 144, 0];
        assert_eq!(
            inflate_raw(&rep_hello, 64).expect("lz77 repeat"),
            b"hello hello hello"
        );

        // 4. Dynamic Huffman (BTYPE=2) compressed 3MF-style vertex XML (zlib level=9, wbits=-15):
        let dynamic_xml_deflate: &[u8] = &[
            109, 213, 91, 110, 194, 48, 16, 133, 225, 247, 174, 2, 177, 128, 83, 207, 197, 151,
            145, 160, 187, 97, 3, 85, 85, 209, 174, 190, 208, 56, 49, 178, 207, 91, 30, 62, 156,
            17, 227, 95, 185, 124, 223, 62, 191, 110, 247, 211, 253, 122, 78, 72, 41, 157, 79, 63,
            199, 211, 239, 254, 244, 254, 241, 118, 25, 78, 160, 182, 185, 122, 56, 49, 2, 21, 94,
            54, 40, 126, 72, 6, 13, 37, 54, 168, 227, 196, 66, 160, 35, 116, 131, 113, 64, 230, 10,
            36, 247, 55, 151, 113, 98, 16, 89, 97, 109, 147, 99, 68, 230, 26, 138, 244, 19, 229,
            128, 170, 68, 6, 154, 119, 217, 198, 187, 153, 124, 158, 84, 55, 58, 166, 164, 80, 97,
            125, 53, 253, 143, 254, 63, 51, 51, 106, 200, 125, 59, 99, 78, 10, 29, 181, 111, 231,
            101, 204, 198, 100, 70, 244, 245, 244, 87, 62, 41, 149, 21, 218, 247, 51, 198, 84, 97,
            178, 193, 247, 13, 141, 219, 38, 148, 6, 74, 95, 145, 188, 92, 56, 118, 223, 18, 162,
            47, 105, 204, 217, 175, 222, 36, 21, 178, 47, 105, 92, 57, 42, 13, 86, 231, 42, 250,
            28, 147, 116, 148, 52, 119, 65, 97, 70, 179, 165, 11, 101, 169, 233, 227, 247, 101, 41,
            131, 202, 6, 141, 57, 13, 10, 3, 89, 215, 54, 104, 150, 9, 53, 207, 113, 80, 40, 136,
            182, 212, 65, 11, 54, 131, 202, 146, 7, 149, 14, 247, 185, 14, 218, 176, 101, 148, 186,
            228, 65, 101, 65, 164, 185, 14, 90, 177, 53, 136, 45, 121, 80, 25, 176, 178, 228, 193,
            164, 39, 228, 152, 243, 160, 21, 187, 160, 233, 146, 7, 149, 143, 147, 242, 90, 7, 171,
            211, 29, 218, 230, 60, 40, 204, 200, 178, 212, 65, 59, 246, 130, 234, 75, 30, 84, 86,
            68, 93, 62, 27, 59, 252, 3,
        ];
        assert_eq!(
            (dynamic_xml_deflate[0] >> 1) & 3,
            2,
            "must be BTYPE=2 dynamic Huffman"
        );
        let expected_xml: String = (0..40)
            .map(|i| {
                format!(
                    "<vertex x=\"{:.3}\" y=\"{:.3}\" z=\"{:.3}\"/>\n",
                    f64::from(i) * 1.23,
                    f64::from((i * 7) % 19),
                    f64::from((i * 13) % 23)
                )
            })
            .collect();
        assert_eq!(
            inflate_raw(dynamic_xml_deflate, 4096).expect("dynamic Huffman inflate"),
            expected_xml.as_bytes()
        );

        // Zip-bomb cap check
        assert!(inflate_raw(&rep_hello, 8).is_err());
    }

    #[test]
    fn zip_reader_handles_stored_and_deflated_entries() {
        // Build a valid 2-entry ZIP with one Stored entry and one DEFLATE entry ("hello").
        let raw_a = b"stored content";
        let raw_b = b"hello";
        let defl_b: &[u8] = &[0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x07, 0x00];

        let mut zip = Vec::new();
        let mut cd = Vec::new();
        let items: [(&str, u16, &[u8], &[u8]); 2] =
            [("a.txt", 0, raw_a, raw_a), ("dir/b.txt", 8, raw_b, defl_b)];
        for (name, method, uncomp, comp) in items {
            let off = zip.len() as u32;
            let crc = crc32(uncomp);
            let nb = name.as_bytes();
            zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&method.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(uncomp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(nb);
            zip.extend_from_slice(comp);

            cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(uncomp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = zip.len() as u32;
        let cd_len = cd.len() as u32;
        zip.extend_from_slice(&cd);
        zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&2u16.to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        let parsed = read_zip_entries(&zip, 1024).expect("valid zip");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].0, "a.txt");
        assert_eq!(parsed[0].1, raw_a);
        assert_eq!(parsed[1].0, "dir/b.txt");
        assert_eq!(parsed[1].1, raw_b);
    }

    #[test]
    fn inflate_zlib_verifies_header_and_adler32_and_aligned_zip_handles_all_remainders() {
        // Valid RFC 1950 zlib stream wrapping fixed-Huffman "hello"
        let mut z = vec![0x78u8, 0x9C];
        z.extend_from_slice(&[0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x07, 0x00]);
        z.extend_from_slice(&adler32(b"hello").to_be_bytes());
        assert_eq!(inflate_zlib(&z, 64).expect("valid zlib"), b"hello");

        // Corrupted Adler-32 trailer must fail cleanly
        let mut bad = z.clone();
        *bad.last_mut().unwrap() ^= 0xFF;
        assert!(inflate_zlib(&bad, 64).is_err());

        // Test 64-byte aligned ZIP across filename lengths covering every remainder 0..64
        for name_len in 1usize..=68 {
            let name = "a".repeat(name_len);
            let payload = b"usdz-test-payload";
            let zip = write_zip_aligned_stored(&[(&name, payload), ("second.usda", b"ok")], 64);
            // Verify first entry's payload offset is 64-byte aligned
            let nl = u16::from_le_bytes([zip[26], zip[27]]) as usize;
            let el = u16::from_le_bytes([zip[28], zip[29]]) as usize;
            assert_eq!((30 + nl + el) % 64, 0, "name_len={name_len}");
            // Verify second entry's payload offset is also 64-byte aligned
            let off2 = 30 + nl + el + payload.len();
            assert_eq!(&zip[off2..off2 + 4], b"PK\x03\x04");
            let nl2 = u16::from_le_bytes([zip[off2 + 26], zip[off2 + 27]]) as usize;
            let el2 = u16::from_le_bytes([zip[off2 + 28], zip[off2 + 29]]) as usize;
            assert_eq!(
                (off2 + 30 + nl2 + el2) % 64,
                0,
                "entry2 name_len={name_len}"
            );
            // And verify our ZIP reader extracts both entries cleanly with CRC-32 check
            let entries = read_zip_entries(&zip, 4096).expect("read aligned zip");
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0].1, payload);
            assert_eq!(entries[1].1, b"ok");
        }
    }
}
