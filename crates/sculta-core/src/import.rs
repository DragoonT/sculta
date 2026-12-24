//! Pure-Rust, zero-external-crate 3D & 2D asset importers (`.glb`, `.gltf`, `.obj`, `.stl`,
//! `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`,
//! `.dxf`, `.svg`).
//! Designed for fast, deterministic headless processing & CAD round-tripping.

use crate::math::{Aabb, Vec3};
use crate::mesh::{Material, PolyMesh, Tag, Texture};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub const DEFAULT_MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_MAX_IMPORT_FACES: usize = 200_000;

static MAX_IMPORT_BYTES_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
static MAX_IMPORT_FACES_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Active byte budget for untrusted/local mesh imports (defaults to 32 MiB; override via
/// [`set_import_limits`] or `SCULTA_MAX_IMPORT_BYTES` in CLI/MCP).
pub fn max_import_bytes() -> usize {
    let v = MAX_IMPORT_BYTES_OVERRIDE.load(Ordering::Relaxed);
    if v == 0 { DEFAULT_MAX_IMPORT_BYTES } else { v }
}

/// Active face budget for mesh imports and default per-part scene cap (defaults to 200,000;
/// override via [`set_import_limits`] or `SCULTA_MAX_FACES` in CLI/MCP).
pub fn max_import_faces() -> usize {
    let v = MAX_IMPORT_FACES_OVERRIDE.load(Ordering::Relaxed);
    if v == 0 { DEFAULT_MAX_IMPORT_FACES } else { v }
}

/// Override process-wide import byte and/or face budgets (intended for local CLI / MCP startup
/// flags such as `--max-faces` / `--max-import-bytes`; `sculta-server` keeps defaults).
pub fn set_import_limits(max_bytes: Option<usize>, max_faces: Option<usize>) {
    if let Some(b) = max_bytes {
        MAX_IMPORT_BYTES_OVERRIDE.store(b, Ordering::Relaxed);
    }
    if let Some(f) = max_faces {
        MAX_IMPORT_FACES_OVERRIDE.store(f, Ordering::Relaxed);
    }
}

/// Apply `SCULTA_MAX_IMPORT_BYTES` and `SCULTA_MAX_FACES` environment overrides if present.
pub fn apply_env_import_limits() {
    if let Ok(raw) = std::env::var("SCULTA_MAX_IMPORT_BYTES") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v > 0 {
                MAX_IMPORT_BYTES_OVERRIDE.store(v, Ordering::Relaxed);
            }
        }
    }
    if let Ok(raw) = std::env::var("SCULTA_MAX_FACES") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            if v > 0 {
                MAX_IMPORT_FACES_OVERRIDE.store(v, Ordering::Relaxed);
            }
        }
    }
}

/// Fast 3-word position key mixer for open-addressed vertex welding.
#[inline]
pub(crate) fn pos_key_hash(x: u64, y: u64, z: u64) -> u64 {
    let mut h = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= y.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= z.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^ (h >> 31)
}

/// Flat open-addressed hash table mapping 3-word exact or quantized position keys to vertex IDs.
struct PosWeldTable {
    /// Stores `entry_idx + 1` (`0` = empty slot).
    slots: Vec<u32>,
    entries: Vec<([u64; 3], u32)>,
    mask: usize,
}

impl PosWeldTable {
    fn with_capacity(expected_verts: usize) -> Self {
        let cap = (expected_verts.saturating_mul(2)).max(64).next_power_of_two();
        Self {
            slots: vec![0u32; cap],
            entries: Vec::with_capacity(expected_verts),
            mask: cap - 1,
        }
    }

    fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.slots.fill(0);
            self.entries.clear();
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(64);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![0u32; new_cap];
        for (ei, &(key, _)) in self.entries.iter().enumerate() {
            let mut idx = (pos_key_hash(key[0], key[1], key[2]) as usize) & new_mask;
            while new_slots[idx] != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = (ei + 1) as u32;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert(&mut self, key: [u64; 3], add_vert: impl FnOnce() -> usize) -> usize {
        if self.entries.len() * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mask = self.mask;
        let mut idx = (pos_key_hash(key[0], key[1], key[2]) as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == 0 {
                let vi = add_vert();
                let ei = self.entries.len();
                self.entries.push((key, vi as u32));
                self.slots[idx] = (ei + 1) as u32;
                return vi;
            }
            let entry = &self.entries[(slot - 1) as usize];
            if entry.0 == key {
                return entry.1 as usize;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Fast exact check matching `MeshInvariants::compute`: only flips when `boundary_edges == 0`
/// and `signed_volume < 0.0`, short-circuiting the edge pass whenever `signed_volume >= 0.0`.
fn ensure_outward_winding_if_closed(mesh: &mut PolyMesh) {
    let verts = mesh.verts.len();
    if verts == 0 || mesh.faces.is_empty() {
        return;
    }
    let mut bb = Aabb::empty();
    for &v in &mesh.verts {
        bb.include(v);
    }
    let vol_origin = if bb.is_valid() && bb.center().is_finite() {
        bb.center()
    } else {
        Vec3::ZERO
    };
    let mut vol6 = 0.0f64;
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        let n = fv.len();
        if n < 3 || fv.iter().any(|&vi| vi >= verts) {
            continue;
        }
        if n == 3 {
            let a = mesh.verts[fv[0]] - vol_origin;
            let b = mesh.verts[fv[1]] - vol_origin;
            let c = mesh.verts[fv[2]] - vol_origin;
            vol6 += a.dot(b.cross(c));
        } else {
            for [ia, ib, ic] in mesh.triangulate_face(fi) {
                let a = mesh.verts[ia] - vol_origin;
                let b = mesh.verts[ib] - vol_origin;
                let c = mesh.verts[ic] - vol_origin;
                vol6 += a.dot(b.cross(c));
            }
        }
    }
    if vol6 >= 0.0 || vol6.is_nan() {
        return;
    }
    if has_zero_boundary_edges(mesh) {
        mesh.flip_winding();
    }
}

/// Exact `boundary_edges == 0` check via `O(V + E)` counting-bucket edge grouping.
fn has_zero_boundary_edges(mesh: &PolyMesh) -> bool {
    let verts = mesh.verts.len();
    let mut counts = vec![0u32; verts + 1];
    for f in &mesh.faces {
        let fv = &f.verts;
        let n = fv.len();
        if fv.iter().any(|&vi| vi >= verts) {
            continue;
        }
        for i in 0..n {
            let u = fv[i];
            let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
            if u != v {
                counts[u.min(v) + 1] += 1;
            }
        }
    }
    let mut total = 0u32;
    for c in &mut counts[1..] {
        let sz = *c;
        *c = total;
        total += sz;
    }
    if total == 0 {
        return true;
    }
    let mut buckets = vec![0u32; total as usize];
    for f in &mesh.faces {
        let fv = &f.verts;
        let n = fv.len();
        if fv.iter().any(|&vi| vi >= verts) {
            continue;
        }
        for i in 0..n {
            let u = fv[i];
            let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
            if u != v {
                let (lo, hi) = if u < v { (u, v as u32) } else { (v, u as u32) };
                let slot = counts[lo + 1] as usize;
                counts[lo + 1] = (slot + 1) as u32;
                buckets[slot] = hi;
            }
        }
    }
    for lo in 0..verts {
        let start = counts[lo] as usize;
        let end = counts[lo + 1] as usize;
        let len = end - start;
        if len == 0 {
            continue;
        }
        if len == 1 {
            return false;
        }
        let slice = &mut buckets[start..end];
        if len <= 16 {
            for i in 1..len {
                let cur = slice[i];
                let mut j = i;
                while j > 0 && slice[j - 1] > cur {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = cur;
            }
        } else {
            slice.sort_unstable();
        }
        let mut i = 0;
        while i < len {
            let hi = slice[i];
            let mut j = i + 1;
            while j < len && slice[j] == hi {
                j += 1;
            }
            if j - i == 1 {
                return false;
            }
            i = j;
        }
    }
    true
}

/// Compute a scale-adaptive quantization multiplier from mesh bounds so micro-scale (`um`) imports
/// never collapse vertices while normal/large meshes keep the `1e5` quantization grid.
fn weld_quant_from_aabb(bb: &Aabb) -> f64 {
    if !bb.is_valid() {
        return 1e5;
    }
    let extent = bb.size().len();
    if !extent.is_finite() || extent <= 0.0 {
        return 1e5;
    }
    let scale = extent.clamp(1e-12, 1.0);
    (1e5 / scale).min(1e12)
}

fn weld_key_q(v: Vec3, quant: f64) -> [u64; 3] {
    [
        ((v.x * quant).round() as i64) as u64,
        ((v.y * quant).round() as i64) as u64,
        ((v.z * quant).round() as i64) as u64,
    ]
}

// OBJ and STL contain explicit coordinates. Weld coincident positions without
// snapping distinct vertices to the GLB import grid.
#[inline]
fn exact_position_key(v: Vec3) -> [u64; 3] {
    let bits = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
    [bits(v.x), bits(v.y), bits(v.z)]
}

/// Fast ASCII decimal integer parser for OBJ face indices, falling back to `str::parse`
/// on edge cases so error diagnostics stay identical.
#[inline]
fn parse_obj_index(idx_str: &str, tok: &str) -> Result<isize, String> {
    let bytes = idx_str.as_bytes();
    if !bytes.is_empty() && bytes.len() <= 15 {
        let (neg, start) = if bytes[0] == b'-' {
            (true, 1usize)
        } else {
            (false, 0usize)
        };
        if start < bytes.len() {
            let mut acc = 0isize;
            let mut ok = true;
            for &b in &bytes[start..] {
                let d = b.wrapping_sub(b'0');
                if d > 9 {
                    ok = false;
                    break;
                }
                acc = acc * 10 + (d as isize);
            }
            if ok {
                return Ok(if neg { -acc } else { acc });
            }
        }
    }
    idx_str.parse().map_err(|e| format!("OBJ face index '{tok}': {e}"))
}

/// Iterate Wavefront OBJ physical lines separated by `\r\n`, `\n`, or standalone `\r` (#845).
pub(crate) fn obj_lines(text: &str) -> impl Iterator<Item = &str> {
    struct ObjLines<'a>(&'a str);
    impl<'a> Iterator for ObjLines<'a> {
        type Item = &'a str;
        fn next(&mut self) -> Option<&'a str> {
            if self.0.is_empty() {
                return None;
            }
            let bytes = self.0.as_bytes();
            for (i, &b) in bytes.iter().enumerate() {
                if b == b'\n' || b == b'\r' {
                    let line = &self.0[..i];
                    let skip = if b == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                        2
                    } else {
                        1
                    };
                    self.0 = &self.0[i + skip..];
                    return Some(line);
                }
            }
            let line = self.0;
            self.0 = "";
            Some(line)
        }
    }
    ObjLines(text)
}

/// Detect an explicit `# up: Y` or `# up: Z` comment directive in Wavefront OBJ text.
pub(crate) fn detect_obj_yup_header(text: &str) -> Option<bool> {
    for line in obj_lines(text).take(32) {
        let trimmed = line.trim();
        let Some(comment) = trimmed.strip_prefix('#') else {
            if !trimmed.is_empty() {
                break;
            }
            continue;
        };
        let lower = comment.trim().to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("up:") {
            match rest.trim() {
                "y" | "+y" | "y-up" | "yup" => return Some(true),
                "z" | "+z" | "z-up" | "zup" => return Some(false),
                _ => {}
            }
        }
    }
    None
}

/// Import a Wavefront `.obj` mesh from bytes (supports `v`, `f`, `v/vt/vn`, negative indices, n-gons).
pub fn read_obj_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_obj_bytes_with_opts(bytes, None)
}

/// Import a Wavefront `.obj` mesh from bytes with an optional `yup` axis override.
///
/// Defaults to Z-up (`false`) unless `# up: Y` appears in the header comments or `yup = Some(true)`.
/// When Y-up conversion is active, coordinates are mapped `(x, y, z) -> (x, -z, y)` to match GLB import.
pub fn read_obj_bytes_with_opts(bytes: &[u8], yup: Option<bool>) -> Result<PolyMesh, String> {
    let max_bytes = max_import_bytes();
    let max_faces = max_import_faces();
    if bytes.len() > max_bytes {
        return Err(format!("OBJ exceeds max size ({max_bytes} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let convert_yup = yup
        .or_else(|| detect_obj_yup_header(text))
        .unwrap_or(false);
    let est_verts = (bytes.len() / 64).min(max_faces);
    let mut raw_verts: Vec<Vec3> = Vec::with_capacity(est_verts);
    let mut raw_to_welded: Vec<u32> = Vec::with_capacity(est_verts);
    let mut mesh = PolyMesh::new();
    mesh.verts.reserve(est_verts);
    mesh.faces.reserve(est_verts);
    let mut weld = PosWeldTable::with_capacity(est_verts);
    let imported_tag = Tag::from("imported");

    let mut face_count = 0;
    let mut lines = obj_lines(text);
    let mut continued = String::new();
    while let Some(line) = lines.next() {
        // OBJ records can span physical lines. Only copy records that actually wrap.
        let mut l = obj_line(line);
        continued.clear();
        while let Some(prefix) = l.strip_suffix('\\') {
            continued.push_str(prefix);
            continued.push(' ');
            l = obj_line(lines.next().ok_or("OBJ unfinished line continuation")?);
        }
        if !continued.is_empty() {
            continued.push_str(l);
            l = &continued;
        }
        if l.is_empty() {
            continue;
        }
        if l.is_ascii() {
            let mut parts = l.split_ascii_whitespace();
            let Some(tag) = parts.next() else { continue };
            if tag == "v" {
                let x: f64 = parts.next().ok_or("OBJ v missing x")?.parse().map_err(|e| format!("OBJ v x: {e}"))?;
                let y: f64 = parts.next().ok_or("OBJ v missing y")?.parse().map_err(|e| format!("OBJ v y: {e}"))?;
                let z: f64 = parts.next().ok_or("OBJ v missing z")?.parse().map_err(|e| format!("OBJ v z: {e}"))?;
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err("OBJ contains non-finite vertex coordinate".into());
                }
                let p = if convert_yup {
                    Vec3::new(x, -z, y)
                } else {
                    Vec3::new(x, y, z)
                };
                raw_verts.push(p);
                raw_to_welded.push(u32::MAX);
            } else if tag == "f" {
                if face_count >= max_faces {
                    return Err(format!("OBJ exceeds max face budget ({max_faces})"));
                }
                let mut raw_face: SmallVec<[usize; 4]> = SmallVec::new();
                for tok in parts {
                    let idx_str = match tok.as_bytes().iter().position(|&b| b == b'/') {
                        Some(p) => &tok[..p],
                        None => tok,
                    };
                    if idx_str.is_empty() {
                        continue;
                    }
                    let raw_idx = parse_obj_index(idx_str, tok)?;
                    let vi = if raw_idx > 0 {
                        (raw_idx - 1) as usize
                    } else if raw_idx < 0 {
                        let abs = raw_idx.unsigned_abs();
                        if abs > raw_verts.len() {
                            return Err(format!("OBJ negative vertex index {raw_idx} out of range"));
                        }
                        raw_verts.len() - abs
                    } else {
                        return Err("OBJ vertex index 0 is invalid".into());
                    };
                    if vi >= raw_verts.len() {
                        return Err(format!("OBJ vertex index {raw_idx} out of range"));
                    }
                    raw_face.push(vi);
                }
                if raw_face.len() < 3 {
                    continue;
                }
                face_count += 1;
                let mut face_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(raw_face.len());
                for vi in raw_face {
                    let cached = raw_to_welded[vi];
                    let mapped = if cached != u32::MAX {
                        cached as usize
                    } else {
                        let p = raw_verts[vi];
                        let id = weld.get_or_insert(exact_position_key(p), || mesh.add_vert(p));
                        raw_to_welded[vi] = id as u32;
                        id
                    };
                    if face_verts.last().copied() != Some(mapped) {
                        face_verts.push(mapped);
                    }
                }
                if face_verts.len() >= 3 && face_verts.first() == face_verts.last() {
                    face_verts.pop();
                }
                if face_verts.len() >= 3 {
                    mesh.add_face_with_tag(face_verts, 0, Some(&imported_tag));
                }
            }
            continue;
        }
        let mut parts = l.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        if tag == "v" {
            let x: f64 = parts
                .next()
                .ok_or("OBJ v missing x")?
                .parse()
                .map_err(|e| format!("OBJ v x: {e}"))?;
            let y: f64 = parts
                .next()
                .ok_or("OBJ v missing y")?
                .parse()
                .map_err(|e| format!("OBJ v y: {e}"))?;
            let z: f64 = parts
                .next()
                .ok_or("OBJ v missing z")?
                .parse()
                .map_err(|e| format!("OBJ v z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("OBJ contains non-finite vertex coordinate".into());
            }
            let p = if convert_yup {
                Vec3::new(x, -z, y)
            } else {
                Vec3::new(x, y, z)
            };
            raw_verts.push(p);
            raw_to_welded.push(u32::MAX);
        } else if tag == "f" {
            if face_count >= max_faces {
                return Err(format!("OBJ exceeds max face budget ({max_faces})"));
            }
            let mut raw_face: SmallVec<[usize; 4]> = SmallVec::new();
            for tok in parts {
                let idx_str = tok.split('/').next().unwrap_or("");
                if idx_str.is_empty() {
                    continue;
                }
                let raw_idx: isize = idx_str
                    .parse()
                    .map_err(|e| format!("OBJ face index '{tok}': {e}"))?;
                let vi = if raw_idx > 0 {
                    (raw_idx - 1) as usize
                } else if raw_idx < 0 {
                    let abs = raw_idx.unsigned_abs();
                    if abs > raw_verts.len() {
                        return Err(format!("OBJ negative vertex index {raw_idx} out of range"));
                    }
                    raw_verts.len() - abs
                } else {
                    return Err("OBJ vertex index 0 is invalid".into());
                };
                if vi >= raw_verts.len() {
                    return Err(format!("OBJ vertex index {raw_idx} out of range"));
                }
                raw_face.push(vi);
            }
            if raw_face.len() < 3 {
                continue;
            }
            face_count += 1;
            let mut face_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(raw_face.len());
            for vi in raw_face {
                let cached = raw_to_welded[vi];
                let mapped = if cached != u32::MAX {
                    cached as usize
                } else {
                    let p = raw_verts[vi];
                    let id = weld.get_or_insert(exact_position_key(p), || mesh.add_vert(p));
                    raw_to_welded[vi] = id as u32;
                    id
                };
                if face_verts.last().copied() != Some(mapped) {
                    face_verts.push(mapped);
                }
            }
            if face_verts.len() >= 3 && face_verts.first() == face_verts.last() {
                face_verts.pop();
            }
            if face_verts.len() >= 3 {
                mesh.add_face_with_tag(face_verts, 0, Some(&imported_tag));
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("OBJ contained no valid faces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

#[inline]
fn obj_line(line: &str) -> &str {
    let head = match line.as_bytes().iter().position(|&b| b == b'#') {
        Some(pos) => &line[..pos],
        None => line,
    };
    if head.is_ascii() {
        head.trim_ascii_end()
    } else {
        head.trim_end()
    }
}

/// Import a binary or ASCII `.stl` mesh from bytes with automatic vertex welding.
pub fn read_stl_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let max_bytes = max_import_bytes();
    let max_faces = max_import_faces();
    if bytes.len() > max_bytes {
        return Err(format!("STL exceeds max size ({max_bytes} bytes)"));
    }
    let imported_tag = Tag::from("imported");
    // Check binary STL exact length match
    if bytes.len() >= 84 {
        let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        // A header count can overflow a 32-bit byte length. Verify the exact
        // binary layout before reporting the face limit or allocating a mesh.
        if n_tris > 0 && 84 + (n_tris as u64) * 50 == bytes.len() as u64 {
            if n_tris > max_faces {
                return Err(format!(
                    "STL exceeds max face budget ({max_faces}). Got {n_tris} triangles"
                ));
            }
            // Binary STL fast path (#826): weld directly on canonical f32 bits (12-byte key),
            // front-load a 4,096-entry direct-mapped cache for shared neighbor vertices, and
            // right-size reservations (`count / 2` verts/map, `count` faces).
            const CACHE_LEN: usize = 4096;
            const CACHE_MASK: usize = CACHE_LEN - 1;
            #[inline]
            fn f32_canon_bits(v: f32) -> u32 {
                if v == 0.0 { 0 } else { v.to_bits() }
            }
            #[inline]
            fn hash_f32_key(k: [u32; 3]) -> usize {
                let h = k[0]
                    .wrapping_mul(0x9E37_79B1)
                    ^ k[1].wrapping_mul(0x85EB_CA77)
                    ^ k[2].wrapping_mul(0xC2B2_AE3D);
                ((h ^ (h >> 16)) as usize) & CACHE_MASK
            }

            let est_verts = n_tris / 2 + 16;
            let mut mesh = PolyMesh::new();
            mesh.verts.reserve(est_verts);
            mesh.faces.reserve(n_tris);
            let mut weld = PosWeldTable::with_capacity(est_verts);
            let mut cache: Vec<([u32; 3], u32)> = vec![([0, 0, 0], u32::MAX); CACHE_LEN];
            for rec in bytes[84..].chunks_exact(50) {
                let mut tri = [0usize; 3];
                for (k, slot) in tri.iter_mut().enumerate() {
                    let off = 12 + k * 12;
                    let xf = f32::from_le_bytes([
                        rec[off],
                        rec[off + 1],
                        rec[off + 2],
                        rec[off + 3],
                    ]);
                    let yf = f32::from_le_bytes([
                        rec[off + 4],
                        rec[off + 5],
                        rec[off + 6],
                        rec[off + 7],
                    ]);
                    let zf = f32::from_le_bytes([
                        rec[off + 8],
                        rec[off + 9],
                        rec[off + 10],
                        rec[off + 11],
                    ]);
                    if !xf.is_finite() || !yf.is_finite() || !zf.is_finite() {
                        return Err("STL contains non-finite vertex".into());
                    }
                    let key = [f32_canon_bits(xf), f32_canon_bits(yf), f32_canon_bits(zf)];
                    let ci = hash_f32_key(key);
                    let cached = cache[ci];
                    if cached.1 != u32::MAX && cached.0 == key {
                        *slot = cached.1 as usize;
                    } else {
                        let idx = weld.get_or_insert(
                            [key[0] as u64, key[1] as u64, key[2] as u64],
                            || mesh.add_vert(Vec3::new(xf as f64, yf as f64, zf as f64)),
                        );
                        cache[ci] = (key, idx as u32);
                        *slot = idx;
                    }
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    mesh.add_face_with_tag(SmallVec::from_slice(&tri), 0, Some(&imported_tag));
                }
            }
            if mesh.faces.is_empty() {
                return Err("binary STL contained no valid triangles".into());
            }
            ensure_outward_winding_if_closed(&mut mesh);
            return Ok(mesh);
        }
    }

    // Fallback: ASCII STL (#827: byte-level record fast path + repeated vertex-line cache +
    // recent-vertex weld cache, falling back to `split_whitespace` for exotic whitespace/lines).
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "STL is neither valid binary nor UTF-8 ASCII".to_string())?;
    const CACHE_LEN: usize = 4096;
    const CACHE_MASK: usize = CACHE_LEN - 1;
    #[inline]
    fn hash_f64_key(k: [u64; 3]) -> usize {
        let h = k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ k[1].wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ k[2].wrapping_mul(0x94D0_49BB_1331_11EB);
        ((h ^ (h >> 32)) as usize) & CACHE_MASK
    }
    #[inline]
    fn hash_bytes(s: &[u8]) -> usize {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in s {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        ((h ^ (h >> 32)) as usize) & CACHE_MASK
    }
    #[inline]
    fn ascii_space_or_tab(b: u8) -> bool {
        b == b' ' || b == b'\t'
    }
    #[inline]
    fn starts_with_kw(line: &[u8], kw: &[u8]) -> Option<usize> {
        if line.len() < kw.len() || !line[..kw.len()].eq_ignore_ascii_case(kw) {
            return None;
        }
        if line.len() == kw.len() || ascii_space_or_tab(line[kw.len()]) {
            Some(kw.len())
        } else {
            None
        }
    }
    #[inline]
    fn parse_ascii_vertex_coords(rest: &[u8]) -> Option<Result<Vec3, String>> {
        // Only handle pure printable ASCII + spaces/tabs on the fast path; anything else
        // (vertical tab, form feed, Unicode whitespace) falls back to `split_whitespace`.
        if rest.iter().any(|&b| b >= 0x80 || (b < 0x20 && b != b'\t')) {
            return None;
        }
        let mut i = 0;
        let len = rest.len();
        let mut next_tok = || -> Option<&str> {
            while i < len && ascii_space_or_tab(rest[i]) {
                i += 1;
            }
            if i >= len {
                return None;
            }
            let s = i;
            while i < len && !ascii_space_or_tab(rest[i]) {
                i += 1;
            }
            // SAFETY: checked `rest` is pure ASCII above.
            std::str::from_utf8(&rest[s..i]).ok()
        };
        let sx = match next_tok() {
            Some(t) => t,
            None => return Some(Err("ASCII STL vertex x".into())),
        };
        let x: f64 = match sx.parse() {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("STL x: {e}"))),
        };
        let sy = match next_tok() {
            Some(t) => t,
            None => return Some(Err("ASCII STL vertex y".into())),
        };
        let y: f64 = match sy.parse() {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("STL y: {e}"))),
        };
        let sz = match next_tok() {
            Some(t) => t,
            None => return Some(Err("ASCII STL vertex z".into())),
        };
        let z: f64 = match sz.parse() {
            Ok(v) => v,
            Err(e) => return Some(Err(format!("STL z: {e}"))),
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Some(Err("ASCII STL contains non-finite vertex".into()));
        }
        Some(Ok(Vec3::new(x, y, z)))
    }

    let mut mesh = PolyMesh::new();
    let mut weld = PosWeldTable::with_capacity(64);
    let mut weld_cache: Vec<([u64; 3], u32)> = vec![([0, 0, 0], u32::MAX); CACHE_LEN];
    // Cache parsed Vec3 by raw coordinate slice `(start, end)` in `bytes`.
    let mut line_cache: Vec<(usize, usize, Vec3)> = vec![(0, 0, Vec3::ZERO); CACHE_LEN];
    // Defer welding until a complete facet closes. Never borrow vertices
    // from the next facet to complete a truncated triangle.
    let mut facet: Option<SmallVec<[Vec3; 3]>> = None;
    let mut face_count = 0usize;
    let tb = text.as_bytes();
    let mut pos = 0usize;
    while pos < tb.len() {
        let line_start = pos;
        let line_end = match tb[pos..].iter().position(|&b| b == b'\n') {
            Some(rel) => {
                pos = line_start + rel + 1;
                if rel > 0 && tb[line_start + rel - 1] == b'\r' {
                    line_start + rel - 1
                } else {
                    line_start + rel
                }
            }
            None => {
                pos = tb.len();
                tb.len()
            }
        };
        let mut s = line_start;
        while s < line_end && ascii_space_or_tab(tb[s]) {
            s += 1;
        }
        if s == line_end {
            continue;
        }
        let trimmed = &tb[s..line_end];
        let b0 = trimmed[0];
        // Fast ASCII dispatch on the 5 hot STL keywords; anything non-ASCII or unusual falls
        // through to the exact `split_whitespace` grammar.
        let handled = if b0 == b'v' || b0 == b'V' {
            if let Some(kw_end) = starts_with_kw(trimmed, b"vertex") {
                let mut cs = s + kw_end;
                let mut ce = line_end;
                while cs < ce && ascii_space_or_tab(tb[cs]) {
                    cs += 1;
                }
                while ce > cs && ascii_space_or_tab(tb[ce - 1]) {
                    ce -= 1;
                }
                let coords_slice = &tb[cs..ce];
                let h = hash_bytes(coords_slice);
                let (ls, le, lp) = line_cache[h];
                let pt_opt = if le > ls && &tb[ls..le] == coords_slice {
                    Some(Ok(lp))
                } else {
                    parse_ascii_vertex_coords(coords_slice)
                };
                if let Some(pt_res) = pt_opt {
                    let vertices = facet.as_mut().ok_or("ASCII STL vertex outside facet")?;
                    if vertices.len() == 3 {
                        return Err("ASCII STL facet must contain three vertices".into());
                    }
                    let pt = pt_res?;
                    if !coords_slice.is_empty() {
                        line_cache[h] = (cs, ce, pt);
                    }
                    vertices.push(pt);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else if b0 == b'f' || b0 == b'F' {
            if starts_with_kw(trimmed, b"facet").is_some() {
                if facet.is_some() {
                    return Err("ASCII STL facet is missing endfacet".into());
                }
                facet = Some(SmallVec::new());
                true
            } else {
                false
            }
        } else if b0 == b'e' || b0 == b'E' {
            if starts_with_kw(trimmed, b"endfacet").is_some() {
                let vertices = facet.take().ok_or("ASCII STL endfacet without facet")?;
                if vertices.len() != 3 {
                    return Err("ASCII STL facet must contain three vertices".into());
                }
                if face_count >= max_import_faces() {
                    return Err(format!("STL exceeds max face budget ({})", max_import_faces()));
                }
                face_count += 1;
                let mut tri = [0usize; 3];
                for (slot, &p) in tri.iter_mut().zip(&vertices) {
                    let key = exact_position_key(p);
                    let ci = hash_f64_key(key);
                    let cached = weld_cache[ci];
                    if cached.1 != u32::MAX && cached.0 == key {
                        *slot = cached.1 as usize;
                    } else {
                        let idx = weld.get_or_insert(key, || mesh.add_vert(p));
                        weld_cache[ci] = (key, idx as u32);
                        *slot = idx;
                    }
                }
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    mesh.add_face_with_tag(SmallVec::from_slice(&tri), 0, Some(&imported_tag));
                }
                true
            } else if starts_with_kw(trimmed, b"endloop").is_some() {
                true
            } else if starts_with_kw(trimmed, b"endsolid").is_some() {
                if facet.is_some() {
                    return Err("ASCII STL facet is missing endfacet".into());
                }
                true
            } else {
                false
            }
        } else if b0 == b'o' || b0 == b'O' {
            starts_with_kw(trimmed, b"outer").is_some()
        } else if b0 == b's' || b0 == b'S' {
            if starts_with_kw(trimmed, b"solid").is_some() {
                if facet.is_some() {
                    return Err("ASCII STL facet is missing endfacet".into());
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if handled {
            continue;
        }

        // Exact fallback grammar for non-ASCII whitespace, vertical tabs, or uncommon lines.
        let line = &text[line_start..line_end];
        let mut nums = line.split_whitespace();
        let Some(keyword) = nums.next() else { continue };
        if keyword.eq_ignore_ascii_case("facet") {
            if facet.is_some() {
                return Err("ASCII STL facet is missing endfacet".into());
            }
            facet = Some(SmallVec::new());
        } else if keyword.eq_ignore_ascii_case("vertex") {
            let vertices = facet.as_mut().ok_or("ASCII STL vertex outside facet")?;
            if vertices.len() == 3 {
                return Err("ASCII STL facet must contain three vertices".into());
            }
            let x: f64 = nums
                .next()
                .ok_or("ASCII STL vertex x")?
                .parse()
                .map_err(|e| format!("STL x: {e}"))?;
            let y: f64 = nums
                .next()
                .ok_or("ASCII STL vertex y")?
                .parse()
                .map_err(|e| format!("STL y: {e}"))?;
            let z: f64 = nums
                .next()
                .ok_or("ASCII STL vertex z")?
                .parse()
                .map_err(|e| format!("STL z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("ASCII STL contains non-finite vertex".into());
            }
            vertices.push(Vec3::new(x, y, z));
        } else if keyword.eq_ignore_ascii_case("endfacet") {
            let vertices = facet.take().ok_or("ASCII STL endfacet without facet")?;
            if vertices.len() != 3 {
                return Err("ASCII STL facet must contain three vertices".into());
            }
            if face_count >= max_import_faces() {
                return Err(format!("STL exceeds max face budget ({})", max_import_faces()));
            }
            face_count += 1;
            let mut tri = [0usize; 3];
            for (slot, &p) in tri.iter_mut().zip(&vertices) {
                let key = exact_position_key(p);
                let ci = hash_f64_key(key);
                let cached = weld_cache[ci];
                if cached.1 != u32::MAX && cached.0 == key {
                    *slot = cached.1 as usize;
                } else {
                    let idx = weld.get_or_insert(key, || mesh.add_vert(p));
                    weld_cache[ci] = (key, idx as u32);
                    *slot = idx;
                }
            }
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                mesh.add_face_with_tag(SmallVec::from_slice(&tri), 0, Some(&imported_tag));
            }
        } else if facet.is_some()
            && (keyword.eq_ignore_ascii_case("solid") || keyword.eq_ignore_ascii_case("endsolid"))
        {
            return Err("ASCII STL facet is missing endfacet".into());
        }
    }
    if facet.is_some() {
        return Err("ASCII STL facet is missing endfacet".into());
    }
    if mesh.faces.is_empty() {
        return Err("STL contained no valid triangles".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

fn mat4_identity() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

fn mat4_transform_pt(m: &[[f64; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

fn mat4_transform_dir(m: &[[f64; 4]; 4], d: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * d.x + m[0][1] * d.y + m[0][2] * d.z,
        m[1][0] * d.x + m[1][1] * d.y + m[1][2] * d.z,
        m[2][0] * d.x + m[2][1] * d.y + m[2][2] * d.z,
    )
}

fn parse_glb_vec3(v: Option<&Value>) -> Option<Vec3> {
    let arr = v?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let x = arr[0].as_f64()?;
    let y = arr[1].as_f64()?;
    let z = arr[2].as_f64()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some(Vec3::new(x, y, z))
    } else {
        None
    }
}

fn parse_glb_sculta_surfaces(
    mobj: &Value,
    world_m: &[[f64; 4]; 4],
    convert_yup: bool,
) -> Vec<Option<crate::analytic::AnalyticSurface>> {
    use crate::analytic::{ortho_ref_dir, AnalyticSurface};

    let Some(arr) = mobj
        .get("extras")
        .and_then(|e| e.get("sculta_surfaces"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };

    let to_zup = |v: Vec3| -> Vec3 {
        if convert_yup {
            Vec3::new(v.x, -v.z, v.y)
        } else {
            v
        }
    };

    let c0 = Vec3::new(world_m[0][0], world_m[1][0], world_m[2][0]);
    let c1 = Vec3::new(world_m[0][1], world_m[1][1], world_m[2][1]);
    let c2 = Vec3::new(world_m[0][2], world_m[1][2], world_m[2][2]);
    let s0 = c0.len();
    let s1 = c1.len();
    let s2 = c2.len();
    let det3 = mat4_det3(world_m);
    let is_invertible = det3.abs() > 1e-18;
    let is_uniform_ortho = is_invertible
        && s0 > 1e-9
        && (s1 - s0).abs() <= 1e-4 * s0
        && (s2 - s0).abs() <= 1e-4 * s0
        && c0.dot(c1).abs() <= 1e-4 * s0 * s1
        && c0.dot(c2).abs() <= 1e-4 * s0 * s2
        && c1.dot(c2).abs() <= 1e-4 * s1 * s2;
    let uniform_scale = (s0 + s1 + s2) / 3.0;
    let det_sign = if det3 < 0.0 { -1.0 } else { 1.0 };

    let cof = [
        [
            world_m[1][1] * world_m[2][2] - world_m[1][2] * world_m[2][1],
            world_m[1][2] * world_m[2][0] - world_m[1][0] * world_m[2][2],
            world_m[1][0] * world_m[2][1] - world_m[1][1] * world_m[2][0],
        ],
        [
            world_m[0][2] * world_m[2][1] - world_m[0][1] * world_m[2][2],
            world_m[0][0] * world_m[2][2] - world_m[0][2] * world_m[2][0],
            world_m[0][1] * world_m[2][0] - world_m[0][0] * world_m[2][1],
        ],
        [
            world_m[0][1] * world_m[1][2] - world_m[0][2] * world_m[1][1],
            world_m[0][2] * world_m[1][0] - world_m[0][0] * world_m[1][2],
            world_m[0][0] * world_m[1][1] - world_m[0][1] * world_m[1][0],
        ],
    ];

    let xform_pt = |p: Vec3| -> Vec3 { to_zup(mat4_transform_pt(world_m, p)) };
    let xform_dir = |d: Vec3| -> Option<Vec3> {
        let w = to_zup(mat4_transform_dir(world_m, d));
        if w.len_sq() > 1e-18 {
            Some(w.normalized())
        } else {
            None
        }
    };

    arr.iter()
        .take(65_536)
        .map(|item| {
            if !is_invertible {
                return None;
            }
            let kind = item.get("k")?.as_str()?;
            let surf = match kind {
                "plane" => {
                    let o = xform_pt(parse_glb_vec3(item.get("o"))?);
                    let nl = parse_glb_vec3(item.get("n"))?;
                    let nw = Vec3::new(
                        cof[0][0] * nl.x + cof[0][1] * nl.y + cof[0][2] * nl.z,
                        cof[1][0] * nl.x + cof[1][1] * nl.y + cof[1][2] * nl.z,
                        cof[2][0] * nl.x + cof[2][1] * nl.y + cof[2][2] * nl.z,
                    ) * det_sign;
                    let nz = to_zup(nw);
                    if nz.len_sq() <= 1e-18 {
                        return None;
                    }
                    let n = nz.normalized();
                    let rx = parse_glb_vec3(item.get("x")).and_then(xform_dir);
                    AnalyticSurface::Plane {
                        origin: o,
                        normal: n,
                        ref_dir: ortho_ref_dir(n, rx),
                    }
                }
                "cyl" if is_uniform_ortho => {
                    let o = xform_pt(parse_glb_vec3(item.get("o"))?);
                    let a = xform_dir(parse_glb_vec3(item.get("a"))?)?;
                    let rx = parse_glb_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * uniform_scale;
                    AnalyticSurface::Cylinder {
                        origin: o,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        radius: r,
                    }
                }
                "cone" if is_uniform_ortho => {
                    let o = xform_pt(parse_glb_vec3(item.get("o"))?);
                    let a = xform_dir(parse_glb_vec3(item.get("a"))?)?;
                    let rx = parse_glb_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * uniform_scale;
                    let sa = item.get("sa")?.as_f64()?;
                    AnalyticSurface::Cone {
                        origin: o,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        base_radius: r,
                        semi_angle: sa,
                    }
                }
                "sphere" if is_uniform_ortho => {
                    let c = xform_pt(parse_glb_vec3(item.get("c"))?);
                    let a = parse_glb_vec3(item.get("a"))
                        .and_then(xform_dir)
                        .unwrap_or(Vec3::Z);
                    let rx = parse_glb_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * uniform_scale;
                    AnalyticSurface::Sphere {
                        center: c,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        radius: r,
                    }
                }
                "torus" if is_uniform_ortho => {
                    let c = xform_pt(parse_glb_vec3(item.get("c"))?);
                    let a = xform_dir(parse_glb_vec3(item.get("a"))?)?;
                    let rx = parse_glb_vec3(item.get("x")).and_then(xform_dir);
                    let r = item.get("r")?.as_f64()? * uniform_scale;
                    let r2 = item.get("r2")?.as_f64()? * uniform_scale;
                    AnalyticSurface::Torus {
                        center: c,
                        axis: a,
                        ref_dir: ortho_ref_dir(a, rx),
                        major_radius: r,
                        minor_radius: r2,
                    }
                }
                _ => return None,
            };
            surf.is_valid().then_some(surf)
        })
        .collect()
}

pub(crate) fn merge_glb_quad_tris(
    verts: &[Vec3],
    local_uvs: Option<&[[f32; 2]]>,
    t0: [usize; 3],
    c0: [usize; 3],
    t1: [usize; 3],
    c1: [usize; 3],
) -> Option<([usize; 4], [usize; 4])> {
    for k0 in 0..3 {
        let a = t0[k0];
        let b = t0[(k0 + 1) % 3];
        let c = t0[(k0 + 2) % 3];
        for k1 in 0..3 {
            if t1[k1] == b && t1[(k1 + 1) % 3] == a {
                let d = t1[(k1 + 2) % 3];
                if c == d || a == b || a == c || b == c || a == d || b == d {
                    return None;
                }
                if let Some(uvs) = local_uvs {
                    let uva0 = uvs[c0[k0]];
                    let uva1 = uvs[c1[(k1 + 1) % 3]];
                    let uvb0 = uvs[c0[(k0 + 1) % 3]];
                    let uvb1 = uvs[c1[k1]];
                    if (uva0[0] - uva1[0]).abs() > 1e-6
                        || (uva0[1] - uva1[1]).abs() > 1e-6
                        || (uvb0[0] - uvb1[0]).abs() > 1e-6
                        || (uvb0[1] - uvb1[1]).abs() > 1e-6
                    {
                        return None;
                    }
                }
                let pa = verts[a];
                let pb = verts[b];
                let pc = verts[c];
                let pd = verts[d];
                let n0 = (pb - pa).cross(pc - pa);
                let n1 = (pa - pb).cross(pd - pb);
                let nq = n0 + n1;
                if n0.len_sq() <= 1e-24 || n1.len_sq() <= 1e-24 || nq.len_sq() <= 1e-24 {
                    return None;
                }
                let alt0 = (pd - pa).cross(pc - pa);
                let alt1 = (pc - pb).cross(pd - pb);
                if alt0.dot(nq) <= 0.0 || alt1.dot(nq) <= 0.0 {
                    return None;
                }
                let qv = [a, d, b, c];
                let qc = [c0[k0], c1[(k1 + 2) % 3], c0[(k0 + 1) % 3], c0[(k0 + 2) % 3]];
                return Some((qv, qc));
            }
        }
    }
    None
}

fn mat4_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn node_local_matrix(node: &Value) -> [[f64; 4]; 4] {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            // glTF column-major matrix
            let mut m = mat4_identity();
            for c in 0..4 {
                for r in 0..4 {
                    m[r][c] = arr[c * 4 + r]
                        .as_f64()
                        .unwrap_or(if r == c { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([1.0, 1.0, 1.0]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    trs_matrix(t, q, s)
}

fn trs_matrix(t: [f64; 3], q: [f64; 4], s: [f64; 3]) -> [[f64; 4]; 4] {
    let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (qx, qy, qz, qw) = if qlen > 1e-12 {
        (q[0] / qlen, q[1] / qlen, q[2] / qlen, q[3] / qlen)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
    let r01 = 2.0 * (qx * qy - qz * qw);
    let r02 = 2.0 * (qx * qz + qy * qw);
    let r10 = 2.0 * (qx * qy + qz * qw);
    let r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
    let r12 = 2.0 * (qy * qz - qx * qw);
    let r20 = 2.0 * (qx * qz - qy * qw);
    let r21 = 2.0 * (qy * qz + qx * qw);
    let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);
    [
        [r00 * s[0], r01 * s[1], r02 * s[2], t[0]],
        [r10 * s[0], r11 * s[1], r12 * s[2], t[1]],
        [r20 * s[0], r21 * s[1], r22 * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Expand a GPU batch before the ordinary world-space mesh import and welding steps.
fn gpu_instance_matrices(
    extension: &Value,
    accessors: &[Value],
    views: &[Value],
    buffers: &[&[u8]],
    remaining: usize,
) -> Result<Vec<[[f64; 4]; 4]>, String> {
    let attrs = extension["attributes"]
        .as_object()
        .ok_or("missing GPU instance attributes")?;
    let mut transforms = Vec::new();
    for (semantic, index) in attrs {
        let index = index
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("invalid instance accessor")?;
        let acc = accessors.get(index).ok_or("missing instance accessor")?;
        let count = acc["count"]
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or("invalid instance count")?;
        if count == 0 || count > remaining {
            return Err("GLB instance count outside import budget".into());
        }
        if transforms.is_empty() {
            transforms.resize(count, ([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        } else if transforms.len() != count {
            return Err("inconsistent GPU instance counts".into());
        }
        let rotation = semantic == "ROTATION";
        if !rotation && semantic != "TRANSLATION" && semantic != "SCALE" {
            continue; // Custom attributes still determine the batch count.
        }
        let component = acc["componentType"]
            .as_u64()
            .ok_or("missing instance component type")?;
        let width = match component {
            5126 => 4,
            5120 if rotation && acc["normalized"] == true => 1,
            5122 if rotation && acc["normalized"] == true => 2,
            _ => return Err(format!("unsupported {semantic} component type")),
        };
        let lanes = if rotation { 4 } else { 3 };
        if acc["type"] != (if rotation { "VEC4" } else { "VEC3" }) || acc.get("sparse").is_some() {
            return Err(format!("unsupported {semantic} accessor layout"));
        }
        let number = |v: &Value| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid instance accessor offset")
        };
        let view = views
            .get(number(&acc["bufferView"])?)
            .ok_or("missing instance buffer view")?;
        let bin = buffer_slice(view, buffers)?;
        let start = view.get("byteOffset").map(number).transpose()?.unwrap_or(0);
        let length = number(&view["byteLength"])?;
        let bytes = start
            .checked_add(length)
            .and_then(|end| bin.get(start..end))
            .ok_or("instance buffer view out of bounds")?;
        let stride = view
            .get("byteStride")
            .map(number)
            .transpose()?
            .unwrap_or(lanes * width);
        let offset = acc.get("byteOffset").map(number).transpose()?.unwrap_or(0);
        let span = (count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(lanes * width));
        if stride < lanes * width
            || span
                .and_then(|n| n.checked_add(offset))
                .is_none_or(|end| end > bytes.len())
        {
            return Err("instance accessor out of bounds".into());
        }
        for (i, (translation, quaternion, scale)) in transforms.iter_mut().enumerate() {
            let values: &mut [f64] = match semantic.as_str() {
                "TRANSLATION" => translation,
                "ROTATION" => quaternion,
                _ => scale,
            };
            let row = &bytes[offset + i * stride..];
            for (value, raw) in values.iter_mut().zip(row.chunks_exact(width)) {
                *value = match component {
                    5120 => (f64::from(raw[0] as i8) / 127.0).max(-1.0),
                    5122 => (f64::from(i16::from_le_bytes([raw[0], raw[1]])) / 32767.0).max(-1.0),
                    _ => f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
                };
                if !value.is_finite() {
                    return Err("non-finite GPU instance transform".into());
                }
            }
        }
    }
    if transforms.is_empty() {
        return Err("empty GPU instance attributes".into());
    }
    Ok(transforms
        .into_iter()
        .map(|(t, q, s)| trs_matrix(t, q, s))
        .collect())
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes (positions, triangle indices, node transforms, PBR materials).
/// By default (`yup_override = None`), converts glTF 2.0 Y-up coordinates into Sculta's Z-up convention
/// `(x, y, z) -> (x, -z, y)`, while auto-detecting legacy `sculta-core 0.2`/`0.4` Z-up exports.
pub fn read_glb_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_glb_bytes_with_opts(bytes, None)
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes with an optional explicit `yup` axis override.
pub fn read_glb_bytes_with_opts(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<PolyMesh, String> {
    read_glb_with_warnings(bytes, yup_override, &mut GlbImportWarnings::default())
}

pub(crate) fn read_glb_with_warnings(
    bytes: &[u8],
    yup_override: Option<bool>,
    warnings: &mut GlbImportWarnings,
) -> Result<PolyMesh, String> {
    read_glb_geometry(bytes, yup_override, false, None, warnings)?
        .pop()
        .map(|(_, _, mesh)| mesh)
        .ok_or_else(|| "GLB contained no triangle meshes".into())
}

/// Read the active glTF scene as named static geometry in world coordinates.
/// Collision and lower-detail nodes are excluded from the CAD view.
pub fn read_glb_parts(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<Vec<(String, PolyMesh)>, String> {
    Ok(read_glb_parts_with_groups(bytes, yup_override)?
        .into_iter()
        .map(|(name, _, mesh)| (name, mesh))
        .collect())
}

/// Like [`read_glb_parts`], but skips quad reconstruction so emitted triangle boundaries
/// from the GLB primitives are preserved.
pub fn read_glb_triangle_parts(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<Vec<(String, PolyMesh)>, String> {
    Ok(read_glb_geometry_with_quads(
        bytes,
        yup_override,
        true,
        None,
        &mut GlbImportWarnings::default(),
        false,
    )?
    .into_iter()
    .map(|(name, _, mesh)| (name, mesh))
    .collect())
}

/// Like [`read_glb_parts`], plus each part's group path: the names of its ancestor nodes joined
/// with `/` (empty at the scene root; unnamed ancestors are skipped), as `Scene::set_part_group` takes it.
pub fn read_glb_parts_with_groups(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    read_glb_geometry(
        bytes,
        yup_override,
        true,
        None,
        &mut GlbImportWarnings::default(),
    )
}

fn is_helper_node(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    name.starts_with("UCX_")
        || name.rsplit('_').next().is_some_and(|suffix| {
            suffix
                .strip_prefix("LOD")
                .and_then(|level| level.parse::<u32>().ok())
                .is_some_and(|level| level > 0)
        })
}

/// Rows of a 2D affine UV transform: `u' = r[0]*u + r[1]*v + r[2]` for each row `r`.
type UvTransform = [[f64; 3]; 2];

/// `KHR_texture_transform` on a glTF `textureInfo` as `offset * rotation * scale` in the file's
/// UV space (V down); the identity without the extension.
fn texture_transform(info: Option<&Value>) -> UvTransform {
    let ext = info.map_or(&Value::Null, |i| &i["extensions"]["KHR_texture_transform"]);
    let pair =
        |key: &str, default: f64| [0usize, 1].map(|i| ext[key][i].as_f64().unwrap_or(default));
    let (offset, scale) = (pair("offset", 0.0), pair("scale", 1.0));
    let (sin, cos) = ext["rotation"].as_f64().unwrap_or(0.0).sin_cos();
    [
        [cos * scale[0], sin * scale[1], offset[0]],
        [-sin * scale[0], cos * scale[1], offset[1]],
    ]
}

/// Optional per-vertex `TEXCOORD_0` (glTF 2.0 "Vertex Attributes": VEC2 as float32, unorm8 or unorm16),
/// moved by `xf` (the `KHR_texture_transform` the material's images sample it through) and
/// flipped to Sculta's V-up convention so the GLB writer's `1 - v` gives back the transformed values.
/// A layout this reader does not handle (another type, a count that is not POSITION's, no bufferView) drops the UVs.
fn read_texcoord0(
    prim: &Value,
    accessors: &[Value],
    buffer_views: &[Value],
    buffers: &[&[u8]],
    pos_count: usize,
    xf: &UvTransform,
) -> Result<Option<Vec<[f32; 2]>>, String> {
    let Some(acc_i) = prim
        .get("attributes")
        .and_then(|a| a.get("TEXCOORD_0"))
        .and_then(|v| v.as_u64())
    else {
        return Ok(None);
    };
    let acc = accessors
        .get(acc_i as usize)
        .ok_or("GLB TEXCOORD_0 accessor OOB")?;
    // No bufferView means zeros or sparse data (glTF 2.0 "Accessors"): nothing worth keeping.
    let Some(bv_i) = acc.get("bufferView").and_then(|v| v.as_u64()) else {
        return Ok(None);
    };
    let bv = buffer_views
        .get(bv_i as usize)
        .ok_or("GLB TEXCOORD_0 bufferView OOB")?;
    let bin = buffer_slice(bv, buffers)?;
    let count = usize::try_from(acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
        .map_err(|_| "GLB TEXCOORD_0 count overflow")?;
    let normalized = acc
        .get("normalized")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let comp_sz: usize = match (
        acc.get("componentType").and_then(|v| v.as_u64()),
        normalized,
    ) {
        (Some(5126), _) => 4,
        (Some(5121), true) => 1,
        (Some(5123), true) => 2,
        _ => return Ok(None),
    };
    if count != pos_count || acc.get("type").and_then(|v| v.as_str()) != Some("VEC2") {
        return Ok(None);
    }
    let elem_sz = 2 * comp_sz;
    let bv_off = usize::try_from(bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
        .map_err(|_| "GLB TEXCOORD_0 bufferView offset overflow")?;
    let acc_off = usize::try_from(acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
        .map_err(|_| "GLB TEXCOORD_0 accessor offset overflow")?;
    let off = bv_off
        .checked_add(acc_off)
        .ok_or("GLB TEXCOORD_0 offset overflow")?;
    let stride = usize::try_from(
        bv.get("byteStride")
            .and_then(|v| v.as_u64())
            .unwrap_or(elem_sz as u64),
    )
    .map_err(|_| "GLB TEXCOORD_0 stride overflow")?;
    let end = count
        .checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|span| off.checked_add(span))
        .and_then(|e| e.checked_add(elem_sz));
    if stride < elem_sz || end.is_none_or(|e| e > bin.len()) {
        return Ok(None);
    }
    let comp = |o: usize| -> f32 {
        match comp_sz {
            1 => bin[o] as f32 / 255.0,
            2 => u16::from_le_bytes([bin[o], bin[o + 1]]) as f32 / 65535.0,
            _ => {
                let v = f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]);
                if v.is_finite() {
                    v
                } else {
                    0.0
                }
            }
        }
    };
    Ok(Some(
        (0..count)
            .map(|i| {
                let base = off + i * stride;
                let (u, v) = (f64::from(comp(base)), f64::from(comp(base + comp_sz)));
                let [u, v] = xf.map(|r| {
                    let t = (r[0] * u + r[1] * v + r[2]) as f32;
                    if t.is_finite() {
                        t
                    } else {
                        0.0
                    }
                });
                [u, 1.0 - v]
            })
            .collect(),
    ))
}

/// An image's media type and encoded bytes.
type ImageBytes = (&'static str, Arc<[u8]>);

/// The glTF images read so far (media type and bytes, or None when one cannot be kept), and
/// how many more image bytes may be copied: never more than the binary chunk holds, however
/// many images point at the same bytes.
struct ImageCache {
    images: HashMap<usize, Option<ImageBytes>>,
    budget: usize,
}

// An extension can override the UV set on the textureInfo.
fn texture_uv_set(info: &Value) -> u64 {
    info["extensions"]["KHR_texture_transform"]
        .get("texCoord")
        .or_else(|| info.get("texCoord"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

/// The image a glTF `textureInfo` points at, kept as its PNG or JPEG bytes with its sampler.
/// Dropped (None) when it samples another UV set than `TEXCOORD_0`, lives outside the GLB
/// binary chunk, or is not PNG or JPEG. `images` keeps one shared copy per glTF image.
fn read_texture(
    info: Option<&Value>,
    gltf: &Value,
    buffer_views: &[Value],
    buffers: &[&[u8]],
    base_dir: Option<&Path>,
    cache: &mut ImageCache,
) -> Option<Texture> {
    let info = info?;
    if texture_uv_set(info) != 0 {
        return None;
    }
    let tex = gltf
        .get("textures")?
        .get(usize::try_from(info.get("index")?.as_u64()?).ok()?)?;
    let src = usize::try_from(tex.get("source")?.as_u64()?).ok()?;
    let img = gltf.get("images")?.get(src)?;
    let budget = &mut cache.budget;
    let (mime, data) = cache
        .images
        .entry(src)
        .or_insert_with(|| {
            let owned: Vec<u8>;
            let bytes: &[u8] = if let Some(bv_idx) = img.get("bufferView").and_then(Value::as_u64) {
                let bv = buffer_views.get(usize::try_from(bv_idx).ok()?)?;
                let bin = buffer_slice(bv, buffers).ok()?;
                let off =
                    usize::try_from(bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0))
                        .ok()?;
                let len = usize::try_from(bv.get("byteLength")?.as_u64()?).ok()?;
                bin.get(off..off.checked_add(len)?)?
            } else {
                let uri = img.get("uri").and_then(Value::as_str)?;
                owned = resolve_gltf_uri_bytes(uri, base_dir, *budget).ok()?;
                &owned
            };
            // glTF 2.0 "Images": the first bytes identify the format.
            let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                "image/png"
            } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
                "image/jpeg"
            } else {
                return None;
            };
            *budget = budget.checked_sub(bytes.len())?;
            Some((mime, Arc::from(bytes)))
        })
        .clone()?;
    let sampler = tex
        .get("sampler")
        .and_then(Value::as_u64)
        .and_then(|i| gltf.get("samplers")?.get(usize::try_from(i).ok()?))
        .map(|s| {
            ["magFilter", "minFilter", "wrapS", "wrapT"].map(|k| {
                s.get(k)
                    .and_then(Value::as_u64)
                    .and_then(|v| u16::try_from(v).ok())
                    .unwrap_or(0)
            })
        })
        .unwrap_or([0; 4]);
    let name = img
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Some(Texture {
        name,
        mime,
        data,
        sampler,
    })
}

pub(crate) type GroupFrames = std::collections::BTreeMap<String, crate::instancing::Trs>;

fn rigid_frame(m: [[f64; 4]; 4], yup: bool) -> Option<crate::instancing::Trs> {
    if m[3] != [0., 0., 0., 1.] {
        return None;
    }
    let linear = std::array::from_fn(|i| [m[i][0], m[i][1], m[i][2]]);
    let t = Vec3::new(m[0][3], m[1][3], m[2][3]);
    let mut frame = crate::instancing::Trs::from_mat3_translation(linear, t)?;
    // Check the original columns before accepting the orthonormalized rotation.
    if linear
        .iter()
        .flatten()
        .zip(frame.rotation_mat3().iter().flatten())
        .any(|(a, b)| (a - b).abs() > 1e-6)
    {
        return None;
    }
    frame.scale = [1.; 3];
    if yup {
        // Inverse of Trs::to_gltf_space, including the quaternion vector part.
        let [x, y, z, w] = frame.rotation;
        frame.rotation = [x, -z, y, w];
        frame.translation = [t.x, -t.z, t.y];
    }
    Some(frame)
}

/// Distinct texture losses from the primitives actually loaded, in encounter order.
#[derive(Default)]
pub struct GlbImportWarnings(Vec<&'static str>);

impl GlbImportWarnings {
    fn record(&mut self, kind: &'static str) {
        if !self.0.contains(&kind) {
            self.0.push(kind);
        }
    }

    fn material(&mut self, mat: &Value) {
        if mat.get("normalTexture").is_some() {
            self.record("normal maps");
        }
        if mat.get("occlusionTexture").is_some() {
            self.record("occlusion maps");
        }
        if mat["pbrMetallicRoughness"]
            .get("metallicRoughnessTexture")
            .is_some()
        {
            self.record("metallic-roughness maps");
        }
    }

    fn dropped_image(&mut self, info: &Value, kind: &'static str) {
        if texture_uv_set(info) != 0 {
            self.record("textures sampled from TEXCOORD_1+");
        } else {
            self.record(kind);
        }
    }

    /// Format one diagnostic after a successful import.
    pub fn message(&self) -> Option<String> {
        (!self.0.is_empty())
            .then(|| format!("GLB features not kept on import: {}", self.0.join(", ")))
    }
}

fn buffer_slice<'a>(bv: &Value, buffers: &'a [&'a [u8]]) -> Result<&'a [u8], String> {
    let idx = bv
        .get("buffer")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    buffers
        .get(idx)
        .copied()
        .ok_or_else(|| format!("glTF bufferView references missing buffer {idx}"))
}

fn resolve_gltf_uri_bytes(
    uri: &str,
    base_dir: Option<&Path>,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let Some((_, payload)) = rest.split_once(";base64,") else {
            return Err("glTF data URI must use base64 encoding".into());
        };
        return crate::codecs::base64_decode(payload, max_bytes);
    }
    let Some(dir) = base_dir else {
        return Err(format!(
            "glTF external URI '{uri}' cannot be loaded from raw bytes; embed as a data URI or load from a file path"
        ));
    };
    let rel = Path::new(uri);
    if rel.is_absolute()
        || !rel.components().all(|c| {
            matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        })
    {
        return Err(format!(
            "glTF external URI '{uri}' must be a safe relative path"
        ));
    }
    let full = dir.join(rel);
    use std::io::Read;
    let file = std::fs::File::open(&full)
        .map_err(|e| format!("read glTF buffer '{}': {e}", full.display()))?;
    let mut out = Vec::new();
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut out)
        .map_err(|e| format!("read glTF buffer '{}': {e}", full.display()))?;
    if out.len() > max_bytes {
        return Err(format!(
            "glTF external buffer '{uri}' exceeds max import size ({max_bytes} bytes)"
        ));
    }
    Ok(out)
}

struct GltfSources<'a> {
    buffers: &'a [&'a [u8]],
    base_dir: Option<&'a Path>,
    image_budget: usize,
    restore_quads: bool,
}

pub(crate) fn read_glb_geometry(
    bytes: &[u8],
    yup_override: Option<bool>,
    separate_parts: bool,
    frames: Option<&mut GroupFrames>,
    warnings: &mut GlbImportWarnings,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    read_glb_geometry_with_quads(bytes, yup_override, separate_parts, frames, warnings, true)
}

fn read_glb_geometry_with_quads(
    bytes: &[u8],
    yup_override: Option<bool>,
    separate_parts: bool,
    frames: Option<&mut GroupFrames>,
    warnings: &mut GlbImportWarnings,
    restore_quads: bool,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".into());
    }
    let max_bytes = max_import_bytes();
    if bytes.len() > max_bytes {
        return Err(format!("GLB exceeds max size ({max_bytes} bytes)"));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != 0x4654_6C67 {
        return Err("GLB invalid magic header (expected 'glTF')".into());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(format!("unsupported GLB version {version} (expected 2)"));
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while bytes.len().saturating_sub(off) >= 8 {
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let ctype = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
        off += 8;
        let end = off.checked_add(clen).ok_or("GLB chunk length overflow")?;
        if end > bytes.len() {
            return Err("GLB chunk length out of bounds".into());
        }
        let chunk = &bytes[off..end];
        if ctype == 0x4E4F_534A {
            json_slice = Some(chunk);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(chunk);
        }
        off = end;
    }
    let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
    let bin = bin_slice.ok_or("GLB missing BIN chunk")?;
    let gltf: Value =
        serde_json::from_slice(json_bytes).map_err(|e| format!("GLB JSON parse: {e}"))?;
    let buffers = [bin];
    let sources = GltfSources {
        buffers: &buffers,
        base_dir: None,
        image_budget: bin.len(),
        restore_quads,
    };
    read_gltf_document(
        &gltf,
        &sources,
        yup_override,
        separate_parts,
        frames,
        warnings,
    )
}

pub(crate) fn read_gltf_geometry(
    bytes: &[u8],
    base_dir: Option<&Path>,
    yup_override: Option<bool>,
    separate_parts: bool,
    frames: Option<&mut GroupFrames>,
    warnings: &mut GlbImportWarnings,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    let max_bytes = max_import_bytes();
    if bytes.len() > max_bytes.saturating_mul(2) {
        return Err(format!(
            "glTF JSON exceeds max size ({} bytes)",
            max_bytes.saturating_mul(2)
        ));
    }
    let gltf: Value = serde_json::from_slice(bytes).map_err(|e| format!("glTF JSON parse: {e}"))?;
    let mut owned_buffers: Vec<Vec<u8>> = Vec::new();
    let mut remaining = max_bytes;
    if let Some(buf_arr) = gltf.get("buffers").and_then(Value::as_array) {
        for (i, buf) in buf_arr.iter().enumerate() {
            let uri = buf
                .get("uri")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("glTF buffer[{i}] missing 'uri'"))?;
            let decoded = resolve_gltf_uri_bytes(uri, base_dir, remaining)?;
            remaining = remaining.saturating_sub(decoded.len());
            owned_buffers.push(decoded);
        }
    }
    let refs: Vec<&[u8]> = owned_buffers.iter().map(Vec::as_slice).collect();
    let total_bufs: usize = refs.iter().map(|b| b.len()).sum();
    let sources = GltfSources {
        buffers: &refs,
        base_dir,
        image_budget: total_bufs.max(bytes.len()).min(max_bytes),
        restore_quads: true,
    };
    read_gltf_document(
        &gltf,
        &sources,
        yup_override,
        separate_parts,
        frames,
        warnings,
    )
}

fn read_gltf_document(
    gltf: &Value,
    sources: &GltfSources<'_>,
    yup_override: Option<bool>,
    separate_parts: bool,
    mut frames: Option<&mut GroupFrames>,
    warnings: &mut GlbImportWarnings,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    let buffers = sources.buffers;
    let base_dir = sources.base_dir;
    let image_budget = sources.image_budget;
    // Optional compression can coexist with uncompressed fallback data.
    if let Some(required) = gltf.get("extensionsRequired").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            let hint = match name {
                "KHR_draco_mesh_compression" | "EXT_meshopt_compression" => {
                    "Write an uncompressed copy first with `gltf-transform copy in.glb out.glb`."
                }
                "KHR_meshopt_compression" => {
                    "Write an uncompressed, optimized copy with `gltfpack -i in.glb -o out.glb -noq`."
                }
                _ => continue,
            };
            return Err(format!(
                "GLB requires glTF extension '{name}', which this importer cannot decode. {hint}"
            ));
        }
    }

    // Determine whether to convert glTF Y-up -> Sculta Z-up: (x, y, z) -> (x, -z, y).
    // Standard glTF 2.0 is strictly Y-up; legacy sculta-core 0.2/0.4 GLBs without `asset.extras.sculta_yup`
    // were emitted Z-up and are preserved transparently for backwards compatibility.
    let convert_yup = if let Some(explicit) = yup_override {
        explicit
    } else if let Some(flag) = gltf
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("sculta_yup"))
        .and_then(|v| v.as_bool())
    {
        flag
    } else {
        let gen = gltf
            .get("asset")
            .and_then(|a| a.get("generator"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        !(gen.starts_with("sculta-core 0.2") || gen.starts_with("sculta-core 0.4"))
    };

    let accessors = gltf
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or("GLB missing accessors")?;
    let buffer_views = gltf
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or("GLB missing bufferViews")?;
    let meshes_arr = gltf
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or("GLB missing meshes")?;
    let mats_arr = gltf.get("materials").and_then(|v| v.as_array());

    // Build node world transforms -> (mesh_idx, world_matrix) starting from active scene roots
    let mut mesh_instances = Vec::new();
    // Share parent links across siblings and GPU instances. Only build a path
    // string when we actually return a named part.
    let mut ancestors: Vec<(&str, Option<usize>)> = Vec::new();
    // Indexed by the same parent links as ancestors, allocated only on opt-in.
    let mut frame_paths: Vec<String> = Vec::new();
    let mut path_budget = max_import_bytes();
    let active_scene_idx = gltf.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let active_scene = gltf
        .get("scenes")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.get(active_scene_idx).or_else(|| arr.first()));
    if let Some(nodes) = gltf.get("nodes").and_then(|v| v.as_array()) {
        // (node, parent world matrix, depth, nearest named ancestor)
        let mut stack = Vec::new();
        if let Some(root_nodes) = active_scene
            .and_then(|sc| sc.get("nodes"))
            .and_then(|v| v.as_array())
        {
            for rn in root_nodes.iter().rev() {
                if let Some(ri) = rn.as_u64().map(|x| x as usize) {
                    if ri < nodes.len() {
                        stack.push((ri, mat4_identity(), 0, None));
                    }
                }
            }
        }
        if active_scene.is_none() {
            let mut has_parent = vec![false; nodes.len()];
            for n in nodes {
                if let Some(ch) = n.get("children").and_then(|v| v.as_array()) {
                    for c in ch {
                        if let Some(ci) = c.as_u64().map(|x| x as usize) {
                            if ci < has_parent.len() {
                                has_parent[ci] = true;
                            }
                        }
                    }
                }
            }
            for (i, &hp) in has_parent.iter().enumerate() {
                if !hp {
                    stack.push((i, mat4_identity(), 0, None));
                }
            }
        }
        const MAX_GLB_NODE_VISITS: usize = 16_384;
        const MAX_GLB_MESH_INSTANCES: usize = 4_096;
        let mut visits = 0usize;
        while let Some((ni, parent_m, depth, group)) = stack.pop() {
            if frames.is_some() && depth > 64 {
                return Err("group frame nesting exceeds 64".into());
            }
            if depth > 64 || ni >= nodes.len() {
                continue;
            }
            visits += 1;
            if visits > MAX_GLB_NODE_VISITS {
                return Err(format!(
                    "GLB node hierarchy exceeds max traversal budget ({MAX_GLB_NODE_VISITS}; possible cycle or DAG blowup)"
                ));
            }
            if frames.is_some()
                && nodes[ni]["extensions"]
                    .get("EXT_mesh_gpu_instancing")
                    .is_some()
            {
                return Err("frames=true does not support GPU instancing".into());
            }
            let local = node_local_matrix(&nodes[ni]);
            let world = mat4_mul(&parent_m, &local);
            if let Some(mi) = nodes[ni].get("mesh").and_then(|v| v.as_u64()) {
                if mesh_instances.len() >= MAX_GLB_MESH_INSTANCES {
                    return Err(format!(
                        "GLB exceeds max mesh instance budget ({MAX_GLB_MESH_INSTANCES})"
                    ));
                }
                let mesh_idx = mi as usize;
                let name = nodes[ni]
                    .get("name")
                    .and_then(Value::as_str)
                    .or_else(|| meshes_arr.get(mesh_idx)?.get("name")?.as_str());
                if let Some(ext) = nodes[ni]["extensions"].get("EXT_mesh_gpu_instancing") {
                    let remaining = MAX_GLB_MESH_INSTANCES - mesh_instances.len();
                    for transform in
                        gpu_instance_matrices(ext, accessors, buffer_views, buffers, remaining)?
                    {
                        mesh_instances.push((mesh_idx, mat4_mul(&world, &transform), name, group));
                    }
                } else {
                    mesh_instances.push((mesh_idx, world, name, group));
                }
            }
            if let Some(ch) = nodes[ni].get("children").and_then(|v| v.as_array()) {
                if ch.is_empty() {
                    continue;
                }
                if let Some(map) = frames.as_deref_mut() {
                    let segment = nodes[ni]["name"]
                        .as_str()
                        .map(str::trim)
                        .filter(|n| !n.is_empty() && !n.contains('/'))
                        .ok_or("frames=true needs named parents without '/'")?;
                    if nodes[ni].get("mesh").is_some() {
                        return Err("frames=true needs mesh-free parents".into());
                    }
                    let prefix = group.map_or("", |i: usize| frame_paths[i].as_str());
                    path_budget = path_budget
                        .checked_sub(prefix.len() + 1 + segment.len())
                        .ok_or("GLB group frames exceed the import size budget")?;
                    let path = if prefix.is_empty() {
                        segment.to_owned()
                    } else {
                        format!("{prefix}/{segment}")
                    };
                    let frame = rigid_frame(world, convert_yup).ok_or_else(|| {
                        format!("frames=true requires a rigid transform on '{path}'")
                    })?;
                    if map.insert(path.clone(), frame).is_some() {
                        return Err(format!("ambiguous group frame '{path}'"));
                    }
                    frame_paths.push(path);
                }
                let child_group = match nodes[ni].get("name").and_then(Value::as_str).map(str::trim)
                {
                    Some(own) if separate_parts && !own.is_empty() => {
                        ancestors.push((own, group));
                        Some(ancestors.len() - 1)
                    }
                    _ => group,
                };
                for c in ch {
                    if let Some(ci) = c.as_u64() {
                        if let Ok(ci_usize) = usize::try_from(ci) {
                            stack.push((ci_usize, world, depth + 1, child_group));
                        }
                    }
                }
            }
        }
    }
    if mesh_instances.is_empty() {
        if active_scene.is_some() {
            return Err("selected GLB scene contains no triangle meshes".into());
        }
        for (i, mesh) in meshes_arr.iter().enumerate() {
            mesh_instances.push((
                i,
                mat4_identity(),
                mesh.get("name").and_then(Value::as_str),
                None,
            ));
        }
    }

    let mut out = PolyMesh::new();
    let mut weld = PosWeldTable::with_capacity(64);
    let imported_tag = Tag::from("imported");
    let mut weld_quant: Option<f64> = None;
    let mut mat_map: HashMap<usize, (u16, UvTransform)> = HashMap::new();
    let mut images = ImageCache {
        images: HashMap::new(),
        budget: image_budget,
    };

    let mut parts = Vec::new();
    let mut names = HashSet::new();
    let mut face_count = 0;
    let mut vertex_count = 0;
    for (mesh_idx, world_m, name, group) in mesh_instances {
        if separate_parts && name.is_some_and(is_helper_node) {
            continue;
        }
        let Some(mobj) = meshes_arr.get(mesh_idx) else {
            continue;
        };
        let Some(prims) = mobj.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        let flip_winding = mat4_det3(&world_m) < 0.0;
        let parsed_surfs = parse_glb_sculta_surfaces(mobj, &world_m, convert_yup);
        let mut surf_id_map: Vec<Option<u32>> = vec![None; parsed_surfs.len()];
        for prim in prims {
            // TRIANGLES (default) or TRIANGLE_STRIP.
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if !matches!(mode, 4 | 5) {
                continue;
            }
            let Some(pos_acc_i) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
            else {
                continue;
            };
            let pos_acc = accessors
                .get(pos_acc_i as usize)
                .ok_or("GLB POSITION accessor OOB")?;
            let pos_bv_i = pos_acc
                .get("bufferView")
                .and_then(|v| v.as_u64())
                .ok_or("GLB POSITION missing bufferView")? as usize;
            let pos_bv = buffer_views
                .get(pos_bv_i)
                .ok_or("GLB POSITION bufferView OOB")?;
            let pos_bin = buffer_slice(pos_bv, buffers)?;
            let pos_count =
                usize::try_from(pos_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "GLB POSITION count overflow")?;
            let pos_bv_off = usize::try_from(
                pos_bv
                    .get("byteOffset")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
            )
            .map_err(|_| "GLB POSITION bufferView offset overflow")?;
            let pos_acc_off = usize::try_from(
                pos_acc
                    .get("byteOffset")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
            )
            .map_err(|_| "GLB POSITION accessor offset overflow")?;
            let pos_off = pos_bv_off
                .checked_add(pos_acc_off)
                .ok_or("GLB POSITION offset overflow")?;
            // KHR_mesh_quantization stores positions as (normalized) 8- or 16-bit integers.
            let pos_ctype = pos_acc
                .get("componentType")
                .and_then(|v| v.as_u64())
                .unwrap_or(5126);
            let pos_normalized = pos_acc
                .get("normalized")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let pos_comp = match pos_ctype {
                5126 => 4usize,
                5122 | 5123 => 2,
                5120 | 5121 => 1,
                other => return Err(format!("GLB unsupported POSITION componentType {other}")),
            };
            let pos_elem = 3 * pos_comp;
            let pos_stride = usize::try_from(
                pos_bv
                    .get("byteStride")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(pos_elem as u64),
            )
            .map_err(|_| "GLB POSITION stride overflow")?;
            let pos_end = pos_count
                .checked_sub(1)
                .and_then(|last| last.checked_mul(pos_stride))
                .and_then(|span| pos_off.checked_add(span))
                .and_then(|end| end.checked_add(pos_elem));
            if pos_stride < pos_elem
                || pos_count == 0
                || pos_end.is_none_or(|end| end > pos_bin.len())
            {
                return Err("GLB POSITION buffer slice out of bounds".into());
            }
            let max_faces = max_import_faces();
            let max_verts = max_faces.saturating_mul(3);
            if pos_count > max_verts {
                return Err(format!(
                    "GLB POSITION vertex count ({pos_count}) exceeds vertex budget ({max_verts}, derived from max face budget {max_faces}; raise with --max-faces or SCULTA_MAX_FACES)"
                ));
            }

            if separate_parts {
                vertex_count += pos_count;
                if vertex_count > max_verts {
                    return Err(format!(
                        "GLB scene exceeds total position budget ({max_verts} vertices from max face budget {max_faces}; raise with --max-faces or SCULTA_MAX_FACES)"
                    ));
                }
            }

            let mut world_pts: Vec<Vec3> = Vec::with_capacity(pos_count);
            let mut prim_bb = Aabb::empty();
            if pos_ctype == 5126 {
                for i in 0..pos_count {
                    let p_off = pos_off + i * pos_stride;
                    let raw = &pos_bin[p_off..p_off + 12];
                    let x = f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
                    let y = f64::from(f32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]));
                    let z = f64::from(f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]));
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("GLB contains non-finite vertex".into());
                    }
                    let wp_raw = mat4_transform_pt(&world_m, Vec3::new(x, y, z));
                    let wp = if convert_yup {
                        Vec3::new(wp_raw.x, -wp_raw.z, wp_raw.y)
                    } else {
                        wp_raw
                    };
                    prim_bb.include(wp);
                    world_pts.push(wp);
                }
            } else {
                for i in 0..pos_count {
                    let p_off = pos_off + i * pos_stride;
                    let [x, y, z] = [0, 1, 2].map(|k| {
                        let raw = &pos_bin[p_off + k * pos_comp..];
                        // Normalized integers decode per the glTF 2.0 accessor rules.
                        let (value, max) = match pos_ctype {
                            5120 => (f64::from(raw[0] as i8), 127.0),
                            5121 => (f64::from(raw[0]), 255.0),
                            5122 => (f64::from(i16::from_le_bytes([raw[0], raw[1]])), 32767.0),
                            _ => (f64::from(u16::from_le_bytes([raw[0], raw[1]])), 65535.0),
                        };
                        if pos_normalized { (value / max).max(-1.0) } else { value }
                    });
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("GLB contains non-finite vertex".into());
                    }
                    let wp_raw = mat4_transform_pt(&world_m, Vec3::new(x, y, z));
                    let wp = if convert_yup {
                        Vec3::new(wp_raw.x, -wp_raw.z, wp_raw.y)
                    } else {
                        wp_raw
                    };
                    prim_bb.include(wp);
                    world_pts.push(wp);
                }
            }
            let quant = *weld_quant.get_or_insert_with(|| weld_quant_from_aabb(&prim_bb));
            out.verts.reserve(pos_count / 2);
            let mut local_v: Vec<usize> = Vec::with_capacity(pos_count);
            for wp in world_pts {
                let vi = weld.get_or_insert(weld_key_q(wp, quant), || out.add_vert(wp));
                local_v.push(vi);
            }

            // Optional per-vertex COLOR_0 (glTF 2.0 linear VEC3/VEC4 in FLOAT/UNSIGNED_SHORT/UNSIGNED_BYTE)
            let local_colors: Option<Vec<[f32; 4]>> = if let Some(col_acc_i) = prim
                .get("attributes")
                .and_then(|a| a.get("COLOR_0"))
                .and_then(|v| v.as_u64())
            {
                let col_acc = accessors
                    .get(col_acc_i as usize)
                    .ok_or("GLB COLOR_0 accessor OOB")?;
                let col_bv_i = col_acc
                    .get("bufferView")
                    .and_then(|v| v.as_u64())
                    .ok_or("GLB COLOR_0 missing bufferView")?
                    as usize;
                let col_bv = buffer_views
                    .get(col_bv_i)
                    .ok_or("GLB COLOR_0 bufferView OOB")?;
                let col_bin = buffer_slice(col_bv, buffers)?;
                let col_count =
                    usize::try_from(col_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                        .map_err(|_| "GLB COLOR_0 count overflow")?;
                let ctype = col_acc
                    .get("componentType")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(5126);
                let num_comps: usize = match col_acc.get("type").and_then(|v| v.as_str()) {
                    Some("VEC3") => 3,
                    Some("VEC4") => 4,
                    _ => 0,
                };
                let comp_sz: usize = match ctype {
                    5121 => 1,
                    5123 => 2,
                    5126 => 4,
                    _ => 0,
                };
                if col_count == pos_count && num_comps >= 3 && comp_sz > 0 {
                    let elem_sz = num_comps * comp_sz;
                    let bv_off = usize::try_from(
                        col_bv
                            .get("byteOffset")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                    )
                    .map_err(|_| "GLB COLOR_0 bufferView offset overflow")?;
                    let acc_off = usize::try_from(
                        col_acc
                            .get("byteOffset")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                    )
                    .map_err(|_| "GLB COLOR_0 accessor offset overflow")?;
                    let off = bv_off
                        .checked_add(acc_off)
                        .ok_or("GLB COLOR_0 offset overflow")?;
                    let stride = usize::try_from(
                        col_bv
                            .get("byteStride")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(elem_sz as u64),
                    )
                    .map_err(|_| "GLB COLOR_0 stride overflow")?;
                    let end_opt = col_count
                        .checked_sub(1)
                        .and_then(|last| last.checked_mul(stride))
                        .and_then(|span| off.checked_add(span))
                        .and_then(|e| e.checked_add(elem_sz));
                    if stride >= elem_sz && end_opt.is_some_and(|e| e <= col_bin.len()) {
                        let mut cols = Vec::with_capacity(col_count);
                        for i in 0..col_count {
                            let base = off + i * stride;
                            let mut lin = [1.0f32; 4];
                            for (k, ch) in lin.iter_mut().enumerate().take(num_comps) {
                                let o = base + k * comp_sz;
                                *ch = match ctype {
                                    5121 => col_bin[o] as f32 / 255.0,
                                    5123 => {
                                        u16::from_le_bytes([col_bin[o], col_bin[o + 1]]) as f32
                                            / 65535.0
                                    }
                                    5126 => {
                                        let v = f32::from_le_bytes([
                                            col_bin[o],
                                            col_bin[o + 1],
                                            col_bin[o + 2],
                                            col_bin[o + 3],
                                        ]);
                                        if v.is_finite() {
                                            v.clamp(0.0, 1.0)
                                        } else {
                                            1.0
                                        }
                                    }
                                    _ => 1.0,
                                };
                            }
                            cols.push(crate::export::linear_rgba_to_srgb(lin));
                        }
                        Some(cols)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // Optional PBR material, with the UV transform its images sample TEXCOORD_0 through
            let mat: Option<(u16, UvTransform)> = prim
                .get("material")
                .and_then(|v| v.as_u64())
                .map(|mi| mi as usize)
                .and_then(|mi| {
                    if let Some(&cached) = mat_map.get(&mi) {
                        return Some(cached);
                    }
                    let mval = mats_arr?.get(mi)?;
                    let pbr = mval.get("pbrMetallicRoughness");
                    // glTF 2.0: alpha is ignored unless alphaMode is BLEND or MASK (default OPAQUE).
                    let uses_alpha = matches!(
                        mval.get("alphaMode").and_then(|v| v.as_str()),
                        Some("BLEND" | "MASK")
                    );
                    let col = pbr
                        .and_then(|p| p.get("baseColorFactor"))
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| {
                            crate::export::linear_rgba_to_srgb([
                                a[0].as_f64().unwrap_or(0.7) as f32,
                                a[1].as_f64().unwrap_or(0.7) as f32,
                                a[2].as_f64().unwrap_or(0.7) as f32,
                                a.get(3)
                                    .and_then(|x| x.as_f64())
                                    .filter(|_| uses_alpha)
                                    .unwrap_or(1.0) as f32,
                            ])
                        })
                        .unwrap_or([1.0; 4]);
                    let metallic = pbr
                        .and_then(|p| p.get("metallicFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let roughness = pbr
                        .and_then(|p| p.get("roughnessFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let emissive = mval
                        .get("emissiveFactor")
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| {
                            [
                                crate::export::linear_to_srgb(a[0].as_f64().unwrap_or(0.0) as f32),
                                crate::export::linear_to_srgb(a[1].as_f64().unwrap_or(0.0) as f32),
                                crate::export::linear_to_srgb(a[2].as_f64().unwrap_or(0.0) as f32),
                            ]
                        })
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let exts = mval.get("extensions");
                    let emissive_strength = exts
                        .and_then(|e| e.get("KHR_materials_emissive_strength"))
                        .and_then(|e| e.get("emissiveStrength"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0) as f32;
                    let transmission = exts
                        .and_then(|e| e.get("KHR_materials_transmission"))
                        .and_then(|e| e.get("transmissionFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0) as f32;
                    let ior = exts
                        .and_then(|e| e.get("KHR_materials_ior"))
                        .and_then(|e| e.get("ior"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.5) as f32;
                    let double_sided = mval
                        .get("doubleSided")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let name = mval
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("imported_mat")
                        .to_string();
                    // Slot 0 stays the default material so primitives without one keep it (#187).
                    if out.materials.is_empty() {
                        out.materials.push(Material::default());
                    }
                    warnings.material(mval);
                    let base_info = pbr.and_then(|p| p.get("baseColorTexture"));
                    let emissive_info = mval.get("emissiveTexture");
                    let base_color_tex = read_texture(
                        base_info,
                        gltf,
                        buffer_views,
                        buffers,
                        base_dir,
                        &mut images,
                    );
                    // Faces hold one UV set, so it takes the transform of the first image kept;
                    // an emissive image that needs a different one is dropped.
                    let base_xf = base_color_tex
                        .as_ref()
                        .map(|_| texture_transform(base_info));
                    let emissive_xf = texture_transform(emissive_info);
                    let emissive_tex = if base_xf.is_none_or(|xf| xf == emissive_xf) {
                        read_texture(
                            emissive_info,
                            gltf,
                            buffer_views,
                            buffers,
                            base_dir,
                            &mut images,
                        )
                    } else {
                        None
                    };
                    if let Some(info) = base_info.filter(|_| base_color_tex.is_none()) {
                        warnings.dropped_image(info, "base-color images");
                    }
                    if let Some(info) = emissive_info.filter(|_| emissive_tex.is_none()) {
                        warnings.dropped_image(info, "emissive images");
                    }
                    let uv_xf = base_xf
                        .or_else(|| emissive_tex.as_ref().map(|_| emissive_xf))
                        .unwrap_or_else(|| texture_transform(None));
                    let slot = out.materials.len() as u16;
                    out.materials.push(Material {
                        name,
                        color: col,
                        metallic,
                        roughness,
                        emissive,
                        emissive_strength,
                        transmission,
                        ior,
                        double_sided,
                        base_color_tex,
                        emissive_tex,
                    });
                    mat_map.insert(mi, (slot, uv_xf));
                    Some((slot, uv_xf))
                });
            let mat_slot = mat.map(|(slot, _)| slot);
            let uv_xf = mat.map_or(texture_transform(None), |(_, xf)| xf);
            if prim["attributes"].as_object().is_some_and(|attrs| {
                attrs
                    .keys()
                    .any(|key| key.starts_with("TEXCOORD_") && key != "TEXCOORD_0")
            }) {
                warnings.record("extra UV sets TEXCOORD_1+");
            }
            let local_uvs =
                read_texcoord0(prim, accessors, buffer_views, buffers, pos_count, &uv_xf)?;

            // Read triangle local indices (0..pos_count) so both vertices and COLOR_0 align.
            let local_indices: Vec<usize> = if let Some(idx_acc_i) =
                prim.get("indices").and_then(|v| v.as_u64())
            {
                let idx_acc = accessors
                    .get(idx_acc_i as usize)
                    .ok_or("GLB indices accessor OOB")?;
                let idx_bv_i = idx_acc
                    .get("bufferView")
                    .and_then(|v| v.as_u64())
                    .ok_or("GLB indices missing bufferView")?
                    as usize;
                let idx_bv = buffer_views
                    .get(idx_bv_i)
                    .ok_or("GLB indices bufferView OOB")?;
                let idx_bin = buffer_slice(idx_bv, buffers)?;
                let count =
                    usize::try_from(idx_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                        .map_err(|_| "GLB indices count overflow")?;
                let ctype = idx_acc
                    .get("componentType")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(5123);
                let idx_bv_off = usize::try_from(
                    idx_bv
                        .get("byteOffset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                )
                .map_err(|_| "GLB indices bufferView offset overflow")?;
                let idx_acc_off = usize::try_from(
                    idx_acc
                        .get("byteOffset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                )
                .map_err(|_| "GLB indices accessor offset overflow")?;
                let ioff = idx_bv_off
                    .checked_add(idx_acc_off)
                    .ok_or("GLB indices offset overflow")?;
                let elem_sz = match ctype {
                    5121 => 1usize,
                    5123 => 2usize,
                    5125 => 4usize,
                    other => return Err(format!("GLB unsupported index componentType {other}")),
                };
                let iend = count.checked_mul(elem_sz).and_then(|n| ioff.checked_add(n));
                if iend.is_none_or(|end| end > idx_bin.len()) {
                    return Err("GLB indices buffer out of bounds".into());
                }
                if count > max_faces.saturating_mul(3).saturating_add(3) {
                    return Err(format!("GLB exceeds max face budget ({max_faces})"));
                }
                let mut v = Vec::with_capacity(count);
                let lv_len = local_v.len();
                let raw_idx = &idx_bin[ioff..ioff + count * elem_sz];
                match ctype {
                    5121 => {
                        for &b in raw_idx {
                            let ix = b as usize;
                            if ix >= lv_len {
                                return Err("GLB index exceeds POSITION count".into());
                            }
                            v.push(ix);
                        }
                    }
                    5123 => {
                        for c in raw_idx.chunks_exact(2) {
                            let ix = u16::from_le_bytes([c[0], c[1]]) as usize;
                            if ix >= lv_len {
                                return Err("GLB index exceeds POSITION count".into());
                            }
                            v.push(ix);
                        }
                    }
                    5125 => {
                        for c in raw_idx.chunks_exact(4) {
                            let ix = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
                            if ix >= lv_len {
                                return Err("GLB index exceeds POSITION count".into());
                            }
                            v.push(ix);
                        }
                    }
                    _ => {}
                }
                v
            } else {
                (0..local_v.len()).collect()
            };

            // Strip parity advances even across degenerate connector triangles.
            let stride = if mode == 5 { 1 } else { 3 };
            let num_raw_tris = if mode == 5 {
                local_indices.len().saturating_sub(2)
            } else {
                local_indices.len() / 3
            };
            out.faces.reserve(num_raw_tris);
            let prim_extras = prim.get("extras");
            let mut tri_surfs: Vec<Option<crate::analytic::SurfaceRef>> = Vec::new();
            if mode == 4 && !parsed_surfs.is_empty() {
                if let Some(rle_arr) = prim_extras
                    .and_then(|e| e.get("sculta_tri_surfaces"))
                    .and_then(Value::as_array)
                {
                    tri_surfs.reserve(num_raw_tris);
                    for pair in rle_arr {
                        if tri_surfs.len() >= num_raw_tris {
                            break;
                        }
                        let Some(pair_arr) = pair.as_array().filter(|a| a.len() >= 2) else {
                            continue;
                        };
                        let run = pair_arr[0]
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .unwrap_or(0)
                            .min(num_raw_tris - tri_surfs.len());
                        let code = pair_arr[1].as_i64().unwrap_or(0);
                        let sr_opt = if code != 0 {
                            let same_sense = code > 0;
                            let idx = (code.unsigned_abs() as usize).saturating_sub(1);
                            if idx < parsed_surfs.len() {
                                let sid = match surf_id_map[idx] {
                                    Some(existing) => Some(existing),
                                    None => parsed_surfs[idx].map(|s| {
                                        let id = out.add_surface(s);
                                        surf_id_map[idx] = Some(id);
                                        id
                                    }),
                                };
                                sid.map(|id| crate::analytic::SurfaceRef::new(id, same_sense))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        tri_surfs.extend(std::iter::repeat_n(sr_opt, run));
                    }
                }
            }

            let mut quad_partner: Vec<usize> = Vec::new();
            if sources.restore_quads && mode == 4 {
                if let Some(qruns) = prim_extras
                    .and_then(|e| e.get("quad_tris"))
                    .and_then(Value::as_array)
                {
                    quad_partner.resize(num_raw_tris, usize::MAX);
                    for run in qruns {
                        let Some(ra) = run.as_array().filter(|a| a.len() >= 2) else {
                            continue;
                        };
                        let Some(start) = ra[0].as_u64().and_then(|n| usize::try_from(n).ok())
                        else {
                            continue;
                        };
                        let Some(cnt) = ra[1].as_u64().and_then(|n| usize::try_from(n).ok()) else {
                            continue;
                        };
                        for q in 0..cnt {
                            let Some(t0) = start.checked_add(q.saturating_mul(2)) else {
                                break;
                            };
                            let t1 = t0 + 1;
                            if t1 >= num_raw_tris {
                                break;
                            }
                            if quad_partner[t0] == usize::MAX && quad_partner[t1] == usize::MAX {
                                quad_partner[t0] = t1;
                                quad_partner[t1] = t0;
                            }
                        }
                    }
                }
                if let Some(qpairs) = prim_extras
                    .and_then(|e| e.get("quad_pairs"))
                    .and_then(Value::as_array)
                {
                    if quad_partner.is_empty() {
                        quad_partner.resize(num_raw_tris, usize::MAX);
                    }
                    for pair in qpairs {
                        let Some(pa) = pair.as_array().filter(|a| a.len() >= 2) else {
                            continue;
                        };
                        let Some(t0) = pa[0].as_u64().and_then(|n| usize::try_from(n).ok()) else {
                            continue;
                        };
                        let Some(t1) = pa[1].as_u64().and_then(|n| usize::try_from(n).ok()) else {
                            continue;
                        };
                        if t0 < num_raw_tris
                            && t1 < num_raw_tris
                            && t0 != t1
                            && quad_partner[t0] == usize::MAX
                            && quad_partner[t1] == usize::MAX
                        {
                            quad_partner[t0] = t1;
                            quad_partner[t1] = t0;
                        }
                    }
                }
            }

            if quad_partner.is_empty() {
                for (i, tri_local) in local_indices.windows(3).step_by(stride).enumerate() {
                    if face_count >= max_faces {
                        return Err(format!("GLB exceeds max face budget ({max_faces})"));
                    }
                    let tri = [
                        local_v[tri_local[0]],
                        local_v[tri_local[1]],
                        local_v[tri_local[2]],
                    ];
                    if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                        let (ordered, col_ord) = if flip_winding ^ (mode == 5 && i % 2 != 0) {
                            (
                                [tri[0], tri[2], tri[1]],
                                [tri_local[0], tri_local[2], tri_local[1]],
                            )
                        } else {
                            (
                                [tri[0], tri[1], tri[2]],
                                [tri_local[0], tri_local[1], tri_local[2]],
                            )
                        };
                        face_count += 1;
                        let fi = out.add_face_with_tag(
                            SmallVec::from_slice(&ordered),
                            0,
                            Some(&imported_tag),
                        );
                        if let Some(slot) = mat_slot {
                            out.faces[fi].mat_id = slot;
                        }
                        if let Some(sr) = tri_surfs.get(i).copied().flatten() {
                            out.faces[fi].surface = Some(sr);
                        }
                        if let Some(ref cols) = local_colors {
                            out.faces[fi].colors =
                                vec![cols[col_ord[0]], cols[col_ord[1]], cols[col_ord[2]]];
                        }
                        if let Some(ref uvs) = local_uvs {
                            out.faces[fi].uvs =
                                vec![uvs[col_ord[0]], uvs[col_ord[1]], uvs[col_ord[2]]];
                        }
                    }
                }
            } else {
                let mut raw_tris: Vec<Option<([usize; 3], [usize; 3])>> =
                    Vec::with_capacity(num_raw_tris);
                for tri_local in local_indices.chunks_exact(3) {
                    let tri = [
                        local_v[tri_local[0]],
                        local_v[tri_local[1]],
                        local_v[tri_local[2]],
                    ];
                    if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                        let (ordered, col_ord) = if flip_winding {
                            (
                                [tri[0], tri[2], tri[1]],
                                [tri_local[0], tri_local[2], tri_local[1]],
                            )
                        } else {
                            (
                                [tri[0], tri[1], tri[2]],
                                [tri_local[0], tri_local[1], tri_local[2]],
                            )
                        };
                        raw_tris.push(Some((ordered, col_ord)));
                    } else {
                        raw_tris.push(None);
                    }
                }
                let mut consumed = vec![false; num_raw_tris];
                for ti in 0..num_raw_tris {
                    if consumed[ti] {
                        continue;
                    }
                    let Some((t0, c0)) = raw_tris[ti] else {
                        continue;
                    };
                    if face_count >= max_faces {
                        return Err(format!("GLB exceeds max face budget ({max_faces})"));
                    }
                    let s0 = tri_surfs.get(ti).copied().flatten();
                    let partner = quad_partner[ti];
                    if partner > ti && partner < num_raw_tris && !consumed[partner] {
                        let s1 = tri_surfs.get(partner).copied().flatten();
                        if s0 == s1 {
                            if let Some((t1, c1)) = raw_tris[partner] {
                                if let Some((qv, qc)) = merge_glb_quad_tris(
                                    &out.verts,
                                    local_uvs.as_deref(),
                                    t0,
                                    c0,
                                    t1,
                                    c1,
                                ) {
                                    consumed[partner] = true;
                                    face_count += 1;
                                    let fi = out.add_face_with_tag(
                                        SmallVec::from_slice(&qv),
                                        0,
                                        Some(&imported_tag),
                                    );
                                    if let Some(slot) = mat_slot {
                                        out.faces[fi].mat_id = slot;
                                    }
                                    out.faces[fi].surface = s0;
                                    if let Some(ref cols) = local_colors {
                                        out.faces[fi].colors = vec![
                                            cols[qc[0]],
                                            cols[qc[1]],
                                            cols[qc[2]],
                                            cols[qc[3]],
                                        ];
                                    }
                                    if let Some(ref uvs) = local_uvs {
                                        out.faces[fi].uvs =
                                            vec![uvs[qc[0]], uvs[qc[1]], uvs[qc[2]], uvs[qc[3]]];
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    face_count += 1;
                    let fi = out.add_face_with_tag(
                        SmallVec::from_slice(&t0),
                        0,
                        Some(&imported_tag),
                    );
                    if let Some(slot) = mat_slot {
                        out.faces[fi].mat_id = slot;
                    }
                    out.faces[fi].surface = s0;
                    if let Some(ref cols) = local_colors {
                        out.faces[fi].colors = vec![cols[c0[0]], cols[c0[1]], cols[c0[2]]];
                    }
                    if let Some(ref uvs) = local_uvs {
                        out.faces[fi].uvs = vec![uvs[c0[0]], uvs[c0[1]], uvs[c0[2]]];
                    }
                }
            }
        }
        if separate_parts {
            if !out.faces.is_empty() {
                let fallback = format!("part_{}", parts.len() + 1);
                let base = name.filter(|name| !name.is_empty()).unwrap_or(&fallback);
                let mut unique = base.to_owned();
                let mut suffix = 2;
                while !names.insert(unique.clone()) {
                    unique = format!("{base}_{suffix}");
                    suffix += 1;
                }
                drop_unused_default_slot(&mut out);
                ensure_outward_winding_if_closed(&mut out);
                let mut segments = Vec::new();
                let mut parent = group;
                while let Some(i) = parent {
                    let (segment, next) = ancestors[i];
                    path_budget = path_budget
                        .checked_sub(segment.len() + 1)
                        .ok_or("GLB group paths exceed the import size budget")?;
                    segments.push(segment);
                    parent = next;
                }
                segments.reverse();
                parts.push((unique, segments.join("/"), std::mem::take(&mut out)));
            } else {
                out = PolyMesh::new();
            }
            weld.clear();
            weld_quant = None;
            mat_map.clear();
        }
    }
    if !separate_parts && !out.faces.is_empty() {
        drop_unused_default_slot(&mut out);
        ensure_outward_winding_if_closed(&mut out);
        parts.push((String::new(), String::new(), out));
    }
    if parts.is_empty() {
        return Err(if separate_parts {
            "GLB contained no visual triangle meshes"
        } else {
            "GLB contained no triangle meshes"
        }
        .into());
    }
    Ok(parts)
}

/// Drop the reserved default material slot (#187) when every face has a real material.
fn drop_unused_default_slot(out: &mut PolyMesh) {
    if !out.materials.is_empty() && out.faces.iter().all(|f| f.mat_id != 0) {
        out.materials.remove(0);
        for f in &mut out.faces {
            f.mat_id -= 1;
        }
    }
}

/// Load the active scene as named CAD parts from a binary glTF file.
pub fn read_glb_parts_file(
    path: &Path,
    yup: Option<bool>,
) -> Result<Vec<(String, PolyMesh)>, String> {
    Ok(read_glb_parts_with_groups_file(path, yup)?
        .into_iter()
        .map(|(name, _, mesh)| (name, mesh))
        .collect())
}

/// File form of [`read_glb_parts_with_groups`], with the same bounded read as single-part imports.
pub fn read_glb_parts_with_groups_file(
    path: &Path,
    yup: Option<bool>,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    read_glb_parts_with_groups(&read_glb_file(path)?, yup)
}

pub(crate) fn read_glb_file(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(max_import_bytes() as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(bytes)
}

/// Convert named static geometry into the explicit boolean union of its solids.
/// Verified multi-shell parts (including cavities) can be used as a single operand.
pub fn union_glb_parts(parts: Vec<(String, PolyMesh)>) -> Result<PolyMesh, String> {
    use crate::boolean::{boolean_op, check_overlapping_components, BoolOp, OverlapCheck};
    use crate::invariants::MeshInvariants;

    const MAX_OPERANDS: usize = 128;
    let mut operands = Vec::new();
    for (name, mesh) in parts {
        match check_overlapping_components(&mesh) {
            OverlapCheck::Clear => operands.push(mesh),
            OverlapCheck::Unverified => return Err(format!("cannot verify shells in '{name}'")),
            OverlapCheck::Overlap => {
                let groups = crate::boolean::connected_face_groups(&mesh);
                if operands.len() + groups.len() > MAX_OPERANDS {
                    return Err(format!("solid conversion exceeds {MAX_OPERANDS} operands"));
                }
                let imported_tag = [crate::mesh::Tag::from("imported")];
                for group in groups {
                    let mut shell = PolyMesh::new();
                    let mut indices = HashMap::new();
                    for fi in group {
                        let src = &mesh.faces[fi];
                        let ring = src
                            .verts
                            .iter()
                            .map(|&v| {
                                *indices
                                    .entry(v)
                                    .or_insert_with(|| shell.add_vert(mesh.verts[v]))
                            })
                            .collect::<SmallVec<[usize; 4]>>();
                        let fi = shell.add_face_with_tags(ring, src.op_id, None, &imported_tag);
                        shell.faces[fi].mat_id = src.mat_id;
                    }
                    if shell.signed_volume() <= 0.0 {
                        return Err(format!(
                            "cannot union inward or volume-less shell in '{name}'"
                        ));
                    }
                    shell.materials.clone_from(&mesh.materials);
                    operands.push(shell);
                }
            }
        }
        if operands.len() > MAX_OPERANDS {
            return Err(format!("solid conversion exceeds {MAX_OPERANDS} operands"));
        }
    }
    for operand in &operands {
        let inv = MeshInvariants::compute(operand);
        if !inv.watertight || !inv.consistent_winding || inv.has_negligible_volume() {
            return Err("solid conversion requires closed, consistently wound operands".into());
        }
    }
    let mut operands = operands.into_iter();
    let first = operands.next().ok_or("no visual solids to union")?;
    operands.try_fold(first, |out, shell| {
        boolean_op(&out, &shell, BoolOp::Union, None, 0)
    })
}

pub(crate) fn step_import_hint(ext: &str) -> Option<String> {
    let ext = ext.to_ascii_lowercase();
    matches!(ext.as_str(), "step" | "stp").then(|| {
        format!(
            "Convert STEP with the optional CLI `sculta-cad import-step part.{ext} --out part.glb`"
        )
    })
}

/// Import a glTF 2.0 JSON (`.gltf`) mesh from bytes (with embedded `data:` URIs).
pub fn read_gltf_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_gltf_bytes_with_opts(bytes, None)
}

/// Import a glTF 2.0 JSON (`.gltf`) mesh from bytes with an optional explicit `yup` axis override.
pub fn read_gltf_bytes_with_opts(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<PolyMesh, String> {
    read_gltf_with_warnings(bytes, None, yup_override, &mut GlbImportWarnings::default())
}

pub(crate) fn read_gltf_with_warnings(
    bytes: &[u8],
    base_dir: Option<&Path>,
    yup_override: Option<bool>,
    warnings: &mut GlbImportWarnings,
) -> Result<PolyMesh, String> {
    read_gltf_geometry(bytes, base_dir, yup_override, false, None, warnings)?
        .pop()
        .map(|(_, _, mesh)| mesh)
        .ok_or_else(|| "glTF contained no triangle meshes".into())
}

/// Read a glTF 2.0 JSON (`.gltf`) scene as named parts with ancestor group paths.
pub fn read_gltf_parts_with_groups(
    bytes: &[u8],
    base_dir: Option<&Path>,
    yup_override: Option<bool>,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    read_gltf_geometry(
        bytes,
        base_dir,
        yup_override,
        true,
        None,
        &mut GlbImportWarnings::default(),
    )
}

/// Read a glTF 2.0 JSON (`.gltf`) file from disk as named parts with ancestor group paths,
/// resolving external relative `.bin` buffers and images against the `.gltf` file's parent directory.
pub fn read_gltf_parts_with_groups_file(
    path: &Path,
    yup_override: Option<bool>,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    read_gltf_parts_with_groups(&bytes, path.parent(), yup_override)
}

pub use crate::formats::{
    read_3mf_bytes, read_3mf_parts, read_amf_bytes, read_amf_parts, read_dae_bytes, read_dae_parts,
    read_dxf_extruded, read_fbx_bytes, read_fbx_parts, read_obj_parts, read_obj_parts_with_opts,
    read_off_bytes,
    read_ply_bytes, read_svg_extruded, read_usda_bytes, read_usda_parts, read_usdz_bytes,
    read_usdz_parts, read_vox_bytes, read_vox_parts, read_wrl_bytes, read_wrl_parts,
    read_x3d_bytes, read_x3d_parts,
};

/// Import mesh bytes by format extension (`glb`, `gltf`, `obj`, `stl`, `3mf`, `ply`, `off`,
/// `usda`, `usdz`, `dae`, `amf`, `x3d`, `wrl`, `fbx`, `vox`, `dxf`, `svg`)
/// with optional `yup` override for `.glb`/`.gltf`/`.x3d`/`.wrl`.
pub fn import_mesh_bytes_with_opts(
    bytes: &[u8],
    ext: &str,
    yup: Option<bool>,
) -> Result<PolyMesh, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => read_glb_bytes_with_opts(bytes, yup),
        "gltf" => read_gltf_bytes_with_opts(bytes, yup),
        "obj" => read_obj_bytes_with_opts(bytes, yup),
        "stl" => read_stl_bytes(bytes),
        "3mf" => read_3mf_bytes(bytes),
        "ply" => read_ply_bytes(bytes),
        "off" => read_off_bytes(bytes),
        "usda" => read_usda_bytes(bytes),
        "usdz" => read_usdz_bytes(bytes),
        "dae" => read_dae_bytes(bytes),
        "amf" => read_amf_bytes(bytes),
        "x3d" => {
            let parts = read_x3d_parts(bytes, yup.unwrap_or(true))?;
            let mut iter = parts.into_iter();
            let (_, mut merged) = iter.next().ok_or("X3D contained no valid meshes")?;
            for (_, p) in iter {
                merged.append_mesh(&p);
            }
            Ok(merged)
        }
        "wrl" | "vrml" => {
            let parts = read_wrl_parts(bytes, yup.unwrap_or(true))?;
            let mut iter = parts.into_iter();
            let (_, mut merged) = iter.next().ok_or("VRML contained no valid meshes")?;
            for (_, p) in iter {
                merged.append_mesh(&p);
            }
            Ok(merged)
        }
        "fbx" => read_fbx_bytes(bytes),
        "vox" => read_vox_bytes(bytes),
        "dxf" => read_dxf_extruded(bytes, 1.0),
        "svg" => read_svg_extruded(bytes, 1.0),
        other => {
            let mut error = format!(
                "unsupported import extension '.{other}' (supported: .glb, .gltf, .obj, .stl, .3mf, .ply, .off, .usda, .usdz, .dae, .amf, .x3d, .wrl, .fbx, .vox, .dxf, .svg)"
            );
            if let Some(hint) = step_import_hint(other) {
                error.push_str(&format!(". {hint}, then use load(\"part.glb\")"));
            }
            Err(error)
        }
    }
}

/// Import mesh bytes by any supported format extension (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`,
/// `.ply`, `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf`, `.svg`).
pub fn import_mesh_bytes(bytes: &[u8], ext: &str) -> Result<PolyMesh, String> {
    import_mesh_bytes_with_opts(bytes, ext, None)
}

/// Import mesh file from disk by any supported extension with optional `yup` override
/// for `.glb`/`.gltf`/`.x3d`/`.wrl`.
pub fn import_mesh_with_opts(path: &Path, yup: Option<bool>) -> Result<PolyMesh, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if ext.eq_ignore_ascii_case("gltf") {
        return read_gltf_with_warnings(
            &bytes,
            path.parent(),
            yup,
            &mut GlbImportWarnings::default(),
        );
    }
    import_mesh_bytes_with_opts(&bytes, ext, yup)
}

/// Import mesh file from disk by any supported format extension.
pub fn import_mesh(path: &Path) -> Result<PolyMesh, String> {
    import_mesh_with_opts(path, None)
}

#[cfg(test)]
mod p24_import_tests {
    use super::*;
    use crate::export::{write_glb_bytes, write_obj_bytes, write_stl_binary_bytes};
    use crate::invariants::MeshInvariants;
    use crate::primitives::make_box;

    #[test]
    fn pos_weld_table_growth_clear_and_neg_zero() {
        let mut tbl = PosWeldTable::with_capacity(8);
        let mut next_id = 0usize;
        for i in 0..256 {
            let p = Vec3::new(i as f64, (i * 3) as f64 * 0.25, -(i as f64) * 0.5);
            let id = tbl.get_or_insert(exact_position_key(p), || {
                let id = next_id;
                next_id += 1;
                id
            });
            assert_eq!(id, i);
        }
        // Negative zero must weld identically to positive zero.
        let id_neg0 = tbl.get_or_insert(exact_position_key(Vec3::new(-0.0, -0.0, -0.0)), || 9999);
        assert_eq!(id_neg0, 0);
        // Clear reuses backing buffers cleanly.
        tbl.clear();
        let id_after = tbl.get_or_insert(exact_position_key(Vec3::new(1.0, 2.0, 3.0)), || 42);
        assert_eq!(id_after, 42);
        assert_eq!(parse_obj_index("123", "123/1/2").unwrap(), 123);
        assert_eq!(parse_obj_index("-4", "-4").unwrap(), -4);
        assert!(parse_obj_index("abc", "abc").is_err());
    }

    #[test]
    fn outward_winding_check_flips_closed_inverted_and_preserves_open_shell() {
        // Outward closed box: stays positive.
        let mut ok_box = make_box(2.0, 2.0, 2.0, 1);
        ensure_outward_winding_if_closed(&mut ok_box);
        assert!(MeshInvariants::compute(&ok_box).signed_volume > 7.9);

        // Inverted closed box: must flip back to positive volume.
        let mut inv_box = make_box(2.0, 2.0, 2.0, 1);
        inv_box.flip_winding();
        assert!(MeshInvariants::compute(&inv_box).signed_volume < -7.9);
        ensure_outward_winding_if_closed(&mut inv_box);
        assert!(MeshInvariants::compute(&inv_box).signed_volume > 7.9);

        // Open inverted shell (missing top face): has boundary edges, so must NOT flip.
        let mut open_inv = make_box(2.0, 2.0, 2.0, 1);
        open_inv.flip_winding();
        open_inv.faces.pop();
        let vol_before = MeshInvariants::compute(&open_inv).signed_volume;
        assert!(vol_before < 0.0);
        ensure_outward_winding_if_closed(&mut open_inv);
        assert_eq!(MeshInvariants::compute(&open_inv).signed_volume, vol_before);

        // Round-trip inverted closed solid through OBJ, STL, and GLB importers.
        let mut src = make_box(1.5, 2.0, 0.8, 1);
        src.flip_winding();
        for imported in [
            read_obj_bytes(&write_obj_bytes(&src).unwrap()).unwrap(),
            read_stl_bytes(&write_stl_binary_bytes(&src).unwrap()).unwrap(),
            read_glb_bytes(&write_glb_bytes(&src, true).unwrap()).unwrap(),
        ] {
            let inv = MeshInvariants::compute(&imported);
            assert!(inv.watertight && inv.signed_volume > 2.3);
        }
    }
}
