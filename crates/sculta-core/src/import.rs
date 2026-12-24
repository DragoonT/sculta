//! Pure-Rust, zero-external-crate 3D asset importers (`.glb`, `.obj`, `.stl`).
//! Designed for fast, deterministic headless server item processing & CAD round-tripping.

use crate::math::{Aabb, Vec3};
use crate::mesh::{Material, PolyMesh, Tag, Texture};
use serde_json::Value;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

const MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
const MAX_IMPORT_FACES: usize = 200_000;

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

/// Import a Wavefront `.obj` mesh from bytes (supports `v`, `f`, `v/vt/vn`, negative indices, n-gons).
pub fn read_obj_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("OBJ exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let est_verts = (bytes.len() / 64).min(MAX_IMPORT_FACES);
    let mut raw_verts: Vec<Vec3> = Vec::with_capacity(est_verts);
    let mut raw_to_welded: Vec<u32> = Vec::with_capacity(est_verts);
    let mut mesh = PolyMesh::new();
    mesh.verts.reserve(est_verts);
    mesh.faces.reserve(est_verts);
    let mut weld = PosWeldTable::with_capacity(est_verts);
    let imported_tag = Tag::from("imported");

    let mut face_count = 0;
    let mut lines = text.lines();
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
                raw_verts.push(Vec3::new(x, y, z));
                raw_to_welded.push(u32::MAX);
            } else if tag == "f" {
                if face_count >= MAX_IMPORT_FACES {
                    return Err(format!("OBJ exceeds max face budget ({MAX_IMPORT_FACES})"));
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
            let x: f64 = parts.next().ok_or("OBJ v missing x")?.parse().map_err(|e| format!("OBJ v x: {e}"))?;
            let y: f64 = parts.next().ok_or("OBJ v missing y")?.parse().map_err(|e| format!("OBJ v y: {e}"))?;
            let z: f64 = parts.next().ok_or("OBJ v missing z")?.parse().map_err(|e| format!("OBJ v z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("OBJ contains non-finite vertex coordinate".into());
            }
            raw_verts.push(Vec3::new(x, y, z));
            raw_to_welded.push(u32::MAX);
        } else if tag == "f" {
            if face_count >= MAX_IMPORT_FACES {
                return Err(format!("OBJ exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            let mut raw_face: SmallVec<[usize; 4]> = SmallVec::new();
            for tok in parts {
                let idx_str = tok.split('/').next().unwrap_or("");
                if idx_str.is_empty() {
                    continue;
                }
                let raw_idx: isize = idx_str.parse().map_err(|e| format!("OBJ face index '{tok}': {e}"))?;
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
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("STL exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let imported_tag = Tag::from("imported");
    // Check binary STL exact length match
    if bytes.len() >= 84 {
        let n_tris = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        // A header count can overflow a 32-bit byte length. Verify the exact
        // binary layout before reporting the face limit or allocating a mesh.
        if n_tris > 0 && 84 + (n_tris as u64) * 50 == bytes.len() as u64 {
            if n_tris > MAX_IMPORT_FACES {
                return Err(format!(
                    "STL exceeds max face budget ({MAX_IMPORT_FACES}). Got {n_tris} triangles"
                ));
            }
            let mut mesh = PolyMesh::new();
            let est_verts = n_tris / 2 + 16;
            mesh.verts.reserve(est_verts);
            mesh.faces.reserve(n_tris);
            let mut weld = PosWeldTable::with_capacity(est_verts);
            for rec in bytes[84..].chunks_exact(50) {
                let mut tri = [0usize; 3];
                for (k, slot) in tri.iter_mut().enumerate() {
                    let off = 12 + k * 12;
                    let x = f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]]) as f64;
                    let y = f32::from_le_bytes([rec[off + 4], rec[off + 5], rec[off + 6], rec[off + 7]]) as f64;
                    let z = f32::from_le_bytes([rec[off + 8], rec[off + 9], rec[off + 10], rec[off + 11]]) as f64;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("STL contains non-finite vertex".into());
                    }
                    let p = Vec3::new(x, y, z);
                    *slot = weld.get_or_insert(exact_position_key(p), || mesh.add_vert(p));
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

    // Fallback: ASCII STL
    let text = std::str::from_utf8(bytes).map_err(|_| "STL is neither valid binary nor UTF-8 ASCII".to_string())?;
    let mut mesh = PolyMesh::new();
    let mut weld = PosWeldTable::with_capacity(64);
    // Defer welding until a complete facet closes. Never borrow vertices
    // from the next facet to complete a truncated triangle.
    let mut facet: Option<SmallVec<[Vec3; 3]>> = None;
    let mut face_count = 0;
    for line in text.lines() {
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
            let x: f64 = nums.next().ok_or("ASCII STL vertex x")?.parse().map_err(|e| format!("STL x: {e}"))?;
            let y: f64 = nums.next().ok_or("ASCII STL vertex y")?.parse().map_err(|e| format!("STL y: {e}"))?;
            let z: f64 = nums.next().ok_or("ASCII STL vertex z")?.parse().map_err(|e| format!("STL z: {e}"))?;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err("ASCII STL contains non-finite vertex".into());
            }
            vertices.push(Vec3::new(x, y, z));
        } else if keyword.eq_ignore_ascii_case("endfacet") {
            let vertices = facet.take().ok_or("ASCII STL endfacet without facet")?;
            if vertices.len() != 3 {
                return Err("ASCII STL facet must contain three vertices".into());
            }
            if face_count >= MAX_IMPORT_FACES {
                return Err(format!("STL exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            face_count += 1;
            let mut tri = [0usize; 3];
            for (slot, &p) in tri.iter_mut().zip(&vertices) {
                *slot = weld.get_or_insert(exact_position_key(p), || mesh.add_vert(p));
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
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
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
                    m[r][c] = arr[c * 4 + r].as_f64().unwrap_or(if r == c { 1.0 } else { 0.0 });
                }
            }
            return m;
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0)])
        .unwrap_or([0.0, 0.0, 0.0]);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| [a[0].as_f64().unwrap_or(1.0), a[1].as_f64().unwrap_or(1.0), a[2].as_f64().unwrap_or(1.0)])
        .unwrap_or([1.0, 1.0, 1.0]);
    let q = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0), a[3].as_f64().unwrap_or(1.0)])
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
    bin: &[u8],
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
        let component = acc["componentType"].as_u64().ok_or("missing instance component type")?;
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
        if view["buffer"] != 0 {
            return Err("external instance buffer is unsupported".into());
        }
        let start = view.get("byteOffset").map(number).transpose()?.unwrap_or(0);
        let length = number(&view["byteLength"])?;
        let bytes = start
            .checked_add(length)
            .and_then(|end| bin.get(start..end))
            .ok_or("instance buffer view out of bounds")?;
        let stride = view.get("byteStride").map(number).transpose()?.unwrap_or(lanes * width);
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
    Ok(transforms.into_iter().map(|(t, q, s)| trs_matrix(t, q, s)).collect())
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes (positions, triangle indices, node transforms, PBR materials).
/// By default (`yup_override = None`), converts glTF 2.0 Y-up coordinates into Sculta's Z-up convention
/// `(x, y, z) -> (x, -z, y)`, while auto-detecting legacy `sculta-core 0.2`/`0.4` Z-up exports.
pub fn read_glb_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    read_glb_bytes_with_opts(bytes, None)
}

/// Import a glTF 2.0 binary `.glb` mesh from bytes with an optional explicit `yup` axis override.
pub fn read_glb_bytes_with_opts(bytes: &[u8], yup_override: Option<bool>) -> Result<PolyMesh, String> {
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
pub fn read_glb_parts(bytes: &[u8], yup_override: Option<bool>) -> Result<Vec<(String, PolyMesh)>, String> {
    Ok(read_glb_parts_with_groups(bytes, yup_override)?.into_iter().map(|(name, _, mesh)| (name, mesh)).collect())
}

/// Like [`read_glb_parts`], plus each part's group path: the names of its ancestor nodes joined
/// with `/` (empty at the scene root; unnamed ancestors are skipped), as `Scene::set_part_group` takes it.
pub fn read_glb_parts_with_groups(
    bytes: &[u8],
    yup_override: Option<bool>,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    read_glb_geometry(bytes, yup_override, true, None, &mut GlbImportWarnings::default())
}

fn is_helper_node(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    name.starts_with("UCX_") || name.rsplit('_').next().is_some_and(|suffix| {
        suffix.strip_prefix("LOD").and_then(|level| level.parse::<u32>().ok()).is_some_and(|level| level > 0)
    })
}

/// Rows of a 2D affine UV transform: `u' = r[0]*u + r[1]*v + r[2]` for each row `r`.
type UvTransform = [[f64; 3]; 2];

/// `KHR_texture_transform` on a glTF `textureInfo` as `offset * rotation * scale` in the file's
/// UV space (V down); the identity without the extension.
fn texture_transform(info: Option<&Value>) -> UvTransform {
    let ext = info.map_or(&Value::Null, |i| &i["extensions"]["KHR_texture_transform"]);
    let pair = |key: &str, default: f64| [0usize, 1].map(|i| ext[key][i].as_f64().unwrap_or(default));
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
    bin: &[u8],
    pos_count: usize,
    xf: &UvTransform,
) -> Result<Option<Vec<[f32; 2]>>, String> {
    let Some(acc_i) = prim.get("attributes").and_then(|a| a.get("TEXCOORD_0")).and_then(|v| v.as_u64()) else {
        return Ok(None);
    };
    let acc = accessors.get(acc_i as usize).ok_or("GLB TEXCOORD_0 accessor OOB")?;
    // No bufferView means zeros or sparse data (glTF 2.0 "Accessors"): nothing worth keeping.
    let Some(bv_i) = acc.get("bufferView").and_then(|v| v.as_u64()) else {
        return Ok(None);
    };
    let bv = buffer_views.get(bv_i as usize).ok_or("GLB TEXCOORD_0 bufferView OOB")?;
    let count = usize::try_from(acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
        .map_err(|_| "GLB TEXCOORD_0 count overflow")?;
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let comp_sz: usize = match (acc.get("componentType").and_then(|v| v.as_u64()), normalized) {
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
    let off = bv_off.checked_add(acc_off).ok_or("GLB TEXCOORD_0 offset overflow")?;
    let stride = usize::try_from(bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(elem_sz as u64))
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
                if v.is_finite() { v } else { 0.0 }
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
                    if t.is_finite() { t } else { 0.0 }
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
    info["extensions"]["KHR_texture_transform"].get("texCoord")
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
    bin: &[u8],
    cache: &mut ImageCache,
) -> Option<Texture> {
    let info = info?;
    if texture_uv_set(info) != 0 {
        return None;
    }
    let tex = gltf.get("textures")?.get(usize::try_from(info.get("index")?.as_u64()?).ok()?)?;
    let src = usize::try_from(tex.get("source")?.as_u64()?).ok()?;
    let img = gltf.get("images")?.get(src)?;
    let budget = &mut cache.budget;
    let (mime, data) = cache
        .images
        .entry(src)
        .or_insert_with(|| {
            let bv = buffer_views.get(usize::try_from(img.get("bufferView")?.as_u64()?).ok()?)?;
            let off = usize::try_from(bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0)).ok()?;
            let len = usize::try_from(bv.get("byteLength")?.as_u64()?).ok()?;
            let bytes = bin.get(off..off.checked_add(len)?)?;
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
            ["magFilter", "minFilter", "wrapS", "wrapT"]
                .map(|k| s.get(k).and_then(Value::as_u64).and_then(|v| u16::try_from(v).ok()).unwrap_or(0))
        })
        .unwrap_or([0; 4]);
    let name = img.get("name").and_then(Value::as_str).unwrap_or("").to_string();
    Some(Texture { name, mime, data, sampler })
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
    if linear.iter().flatten().zip(frame.rotation_mat3().iter().flatten())
        .any(|(a, b)| (a - b).abs() > 1e-6) {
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
        if mat["pbrMetallicRoughness"].get("metallicRoughnessTexture").is_some() {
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
        (!self.0.is_empty()).then(|| format!("GLB features not kept on import: {}", self.0.join(", ")))
    }
}

pub(crate) fn read_glb_geometry(
    bytes: &[u8],
    yup_override: Option<bool>,
    separate_parts: bool,
    mut frames: Option<&mut GroupFrames>,
    warnings: &mut GlbImportWarnings,
) -> Result<Vec<(String, String, PolyMesh)>, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".into());
    }
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("GLB exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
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
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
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
    let gltf: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("GLB JSON parse: {e}"))?;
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

    let accessors = gltf.get("accessors").and_then(|v| v.as_array()).ok_or("GLB missing accessors")?;
    let buffer_views = gltf.get("bufferViews").and_then(|v| v.as_array()).ok_or("GLB missing bufferViews")?;
    let meshes_arr = gltf.get("meshes").and_then(|v| v.as_array()).ok_or("GLB missing meshes")?;
    let mats_arr = gltf.get("materials").and_then(|v| v.as_array());

    // Build node world transforms -> (mesh_idx, world_matrix) starting from active scene roots
    let mut mesh_instances = Vec::new();
    // Share parent links across siblings and GPU instances. Only build a path
    // string when we actually return a named part.
    let mut ancestors: Vec<(&str, Option<usize>)> = Vec::new();
    // Indexed by the same parent links as ancestors, allocated only on opt-in.
    let mut frame_paths: Vec<String> = Vec::new();
    let mut path_budget = MAX_IMPORT_BYTES;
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
            if frames.is_some() && nodes[ni]["extensions"].get("EXT_mesh_gpu_instancing").is_some() {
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
                let name = nodes[ni].get("name").and_then(Value::as_str)
                    .or_else(|| meshes_arr.get(mesh_idx)?.get("name")?.as_str());
                if let Some(ext) = nodes[ni]["extensions"].get("EXT_mesh_gpu_instancing") {
                    let remaining = MAX_GLB_MESH_INSTANCES - mesh_instances.len();
                    for transform in gpu_instance_matrices(ext, accessors, buffer_views, bin, remaining)? {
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
                    let segment = nodes[ni]["name"].as_str().map(str::trim)
                        .filter(|n| !n.is_empty() && !n.contains('/'))
                        .ok_or("frames=true needs named parents without '/'")?;
                    if nodes[ni].get("mesh").is_some() {
                        return Err("frames=true needs mesh-free parents".into());
                    }
                    let prefix = group.map_or("", |i: usize| frame_paths[i].as_str());
                    path_budget = path_budget.checked_sub(prefix.len() + 1 + segment.len())
                        .ok_or("GLB group frames exceed the import size budget")?;
                    let path = if prefix.is_empty() { segment.to_owned() } else { format!("{prefix}/{segment}") };
                    let frame = rigid_frame(world, convert_yup)
                        .ok_or_else(|| format!("frames=true requires a rigid transform on '{path}'"))?;
                    if map.insert(path.clone(), frame).is_some() {
                        return Err(format!("ambiguous group frame '{path}'"));
                    }
                    frame_paths.push(path);
                }
                let child_group = match nodes[ni].get("name").and_then(Value::as_str).map(str::trim) {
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
            mesh_instances.push((i, mat4_identity(), mesh.get("name").and_then(Value::as_str), None));
        }
    }

    let mut out = PolyMesh::new();
    let mut weld = PosWeldTable::with_capacity(64);
    let imported_tag = Tag::from("imported");
    let mut weld_quant: Option<f64> = None;
    let mut mat_map: HashMap<usize, (u16, UvTransform)> = HashMap::new();
    let mut images = ImageCache { images: HashMap::new(), budget: bin.len() };

    let mut parts = Vec::new();
    let mut names = HashSet::new();
    let mut face_count = 0;
    let mut vertex_count = 0;
    for (mesh_idx, world_m, name, group) in mesh_instances {
        if separate_parts && name.is_some_and(is_helper_node) {
            continue;
        }
        let Some(mobj) = meshes_arr.get(mesh_idx) else { continue };
        let Some(prims) = mobj.get("primitives").and_then(|v| v.as_array()) else { continue };
        let flip_winding = mat4_det3(&world_m) < 0.0;
        for prim in prims {
            // TRIANGLES (default) or TRIANGLE_STRIP.
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if !matches!(mode, 4 | 5) {
                continue;
            }
            let Some(pos_acc_i) = prim.get("attributes").and_then(|a| a.get("POSITION")).and_then(|v| v.as_u64()) else {
                continue;
            };
            let pos_acc = accessors.get(pos_acc_i as usize).ok_or("GLB POSITION accessor OOB")?;
            let pos_bv_i = pos_acc.get("bufferView").and_then(|v| v.as_u64()).ok_or("GLB POSITION missing bufferView")? as usize;
            let pos_bv = buffer_views.get(pos_bv_i).ok_or("GLB POSITION bufferView OOB")?;
            let pos_count = usize::try_from(pos_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "GLB POSITION count overflow")?;
            let pos_bv_off = usize::try_from(pos_bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "GLB POSITION bufferView offset overflow")?;
            let pos_acc_off = usize::try_from(pos_acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                .map_err(|_| "GLB POSITION accessor offset overflow")?;
            let pos_off = pos_bv_off.checked_add(pos_acc_off).ok_or("GLB POSITION offset overflow")?;
            // KHR_mesh_quantization stores positions as (normalized) 8- or 16-bit integers.
            let pos_ctype = pos_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
            let pos_normalized = pos_acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
            let pos_comp = match pos_ctype {
                5126 => 4usize,
                5122 | 5123 => 2,
                5120 | 5121 => 1,
                other => return Err(format!("GLB unsupported POSITION componentType {other}")),
            };
            let pos_elem = 3 * pos_comp;
            let pos_stride = usize::try_from(pos_bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(pos_elem as u64))
                .map_err(|_| "GLB POSITION stride overflow")?;
            let pos_end = pos_count
                .checked_sub(1)
                .and_then(|last| last.checked_mul(pos_stride))
                .and_then(|span| pos_off.checked_add(span))
                .and_then(|end| end.checked_add(pos_elem));
            if pos_stride < pos_elem || pos_count == 0 || pos_end.is_none_or(|end| end > bin.len()) {
                return Err("GLB POSITION buffer slice out of bounds".into());
            }
            if pos_count > MAX_IMPORT_FACES * 3 {
                return Err(format!("GLB POSITION vertex count ({pos_count}) exceeds budget"));
            }

            if separate_parts {
                vertex_count += pos_count;
                if vertex_count > MAX_IMPORT_FACES * 3 {
                    return Err("GLB scene exceeds total position budget".into());
                }
            }

            let mut world_pts: Vec<Vec3> = Vec::with_capacity(pos_count);
            let mut prim_bb = Aabb::empty();
            if pos_ctype == 5126 {
                for i in 0..pos_count {
                    let p_off = pos_off + i * pos_stride;
                    let raw = &bin[p_off..p_off + 12];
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
                        let raw = &bin[p_off + k * pos_comp..];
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
            let local_colors: Option<Vec<[f32; 4]>> = if let Some(col_acc_i) =
                prim.get("attributes").and_then(|a| a.get("COLOR_0")).and_then(|v| v.as_u64())
            {
                let col_acc = accessors.get(col_acc_i as usize).ok_or("GLB COLOR_0 accessor OOB")?;
                let col_bv_i = col_acc
                    .get("bufferView")
                    .and_then(|v| v.as_u64())
                    .ok_or("GLB COLOR_0 missing bufferView")? as usize;
                let col_bv = buffer_views.get(col_bv_i).ok_or("GLB COLOR_0 bufferView OOB")?;
                let col_count = usize::try_from(col_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "GLB COLOR_0 count overflow")?;
                let ctype = col_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5126);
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
                    let bv_off = usize::try_from(col_bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                        .map_err(|_| "GLB COLOR_0 bufferView offset overflow")?;
                    let acc_off = usize::try_from(col_acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                        .map_err(|_| "GLB COLOR_0 accessor offset overflow")?;
                    let off = bv_off.checked_add(acc_off).ok_or("GLB COLOR_0 offset overflow")?;
                    let stride = usize::try_from(col_bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(elem_sz as u64))
                        .map_err(|_| "GLB COLOR_0 stride overflow")?;
                    let end_opt = col_count
                        .checked_sub(1)
                        .and_then(|last| last.checked_mul(stride))
                        .and_then(|span| off.checked_add(span))
                        .and_then(|e| e.checked_add(elem_sz));
                    if stride >= elem_sz && end_opt.is_some_and(|e| e <= bin.len()) {
                        let mut cols = Vec::with_capacity(col_count);
                        for i in 0..col_count {
                            let base = off + i * stride;
                            let mut lin = [1.0f32; 4];
                            for (k, ch) in lin.iter_mut().enumerate().take(num_comps) {
                                let o = base + k * comp_sz;
                                *ch = match ctype {
                                    5121 => bin[o] as f32 / 255.0,
                                    5123 => u16::from_le_bytes([bin[o], bin[o + 1]]) as f32 / 65535.0,
                                    5126 => {
                                        let v = f32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]);
                                        if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 }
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
                    let uses_alpha = matches!(mval.get("alphaMode").and_then(|v| v.as_str()), Some("BLEND" | "MASK"));
                    let col = pbr
                        .and_then(|p| p.get("baseColorFactor"))
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| {
                            crate::export::linear_rgba_to_srgb([
                                a[0].as_f64().unwrap_or(0.7) as f32,
                                a[1].as_f64().unwrap_or(0.7) as f32,
                                a[2].as_f64().unwrap_or(0.7) as f32,
                                a.get(3).and_then(|x| x.as_f64()).filter(|_| uses_alpha).unwrap_or(1.0) as f32,
                            ])
                        })
                        .unwrap_or([1.0; 4]);
                    let metallic = pbr.and_then(|p| p.get("metallicFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                    let roughness = pbr.and_then(|p| p.get("roughnessFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                    let emissive = mval
                        .get("emissiveFactor")
                        .and_then(|v| v.as_array())
                        .filter(|a| a.len() >= 3)
                        .map(|a| [
                            crate::export::linear_to_srgb(a[0].as_f64().unwrap_or(0.0) as f32),
                            crate::export::linear_to_srgb(a[1].as_f64().unwrap_or(0.0) as f32),
                            crate::export::linear_to_srgb(a[2].as_f64().unwrap_or(0.0) as f32),
                        ])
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
                    let name = mval.get("name").and_then(|v| v.as_str()).unwrap_or("imported_mat").to_string();
                    // Slot 0 stays the default material so primitives without one keep it (#187).
                    if out.materials.is_empty() {
                        out.materials.push(Material::default());
                    }
                    warnings.material(mval);
                    let base_info = pbr.and_then(|p| p.get("baseColorTexture"));
                    let emissive_info = mval.get("emissiveTexture");
                    let base_color_tex = read_texture(base_info, &gltf, buffer_views, bin, &mut images);
                    // Faces hold one UV set, so it takes the transform of the first image kept;
                    // an emissive image that needs a different one is dropped.
                    let base_xf = base_color_tex.as_ref().map(|_| texture_transform(base_info));
                    let emissive_xf = texture_transform(emissive_info);
                    let emissive_tex = if base_xf.is_none_or(|xf| xf == emissive_xf) {
                        read_texture(emissive_info, &gltf, buffer_views, bin, &mut images)
                    } else {
                        None
                    };
                    if let Some(info) = base_info.filter(|_| base_color_tex.is_none()) {
                        warnings.dropped_image(info, "base-color images");
                    }
                    if let Some(info) = emissive_info.filter(|_| emissive_tex.is_none()) {
                        warnings.dropped_image(info, "emissive images");
                    }
                    let uv_xf = base_xf.or_else(|| emissive_tex.as_ref().map(|_| emissive_xf))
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
                attrs.keys().any(|key| key.starts_with("TEXCOORD_") && key != "TEXCOORD_0")
            }) {
                warnings.record("extra UV sets TEXCOORD_1+");
            }
            let local_uvs = read_texcoord0(prim, accessors, buffer_views, bin, pos_count, &uv_xf)?;

            // Read triangle local indices (0..pos_count) so both vertices and COLOR_0 align.
            let local_indices: Vec<usize> = if let Some(idx_acc_i) = prim.get("indices").and_then(|v| v.as_u64()) {
                let idx_acc = accessors.get(idx_acc_i as usize).ok_or("GLB indices accessor OOB")?;
                let idx_bv_i = idx_acc.get("bufferView").and_then(|v| v.as_u64()).ok_or("GLB indices missing bufferView")? as usize;
                let idx_bv = buffer_views.get(idx_bv_i).ok_or("GLB indices bufferView OOB")?;
                let count = usize::try_from(idx_acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "GLB indices count overflow")?;
                let ctype = idx_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5123);
                let idx_bv_off = usize::try_from(idx_bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "GLB indices bufferView offset overflow")?;
                let idx_acc_off = usize::try_from(idx_acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0))
                    .map_err(|_| "GLB indices accessor offset overflow")?;
                let ioff = idx_bv_off.checked_add(idx_acc_off).ok_or("GLB indices offset overflow")?;
                let elem_sz = match ctype {
                    5121 => 1usize,
                    5123 => 2usize,
                    5125 => 4usize,
                    other => return Err(format!("GLB unsupported index componentType {other}")),
                };
                let iend = count.checked_mul(elem_sz).and_then(|n| ioff.checked_add(n));
                if iend.is_none_or(|end| end > bin.len()) {
                    return Err("GLB indices buffer out of bounds".into());
                }
                if count > MAX_IMPORT_FACES * 3 + 3 {
                    return Err(format!("GLB exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let mut v = Vec::with_capacity(count);
                let lv_len = local_v.len();
                let raw_idx = &bin[ioff..ioff + count * elem_sz];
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
            out.faces.reserve(local_indices.len() / stride);
            for (i, tri_local) in local_indices.windows(3).step_by(stride).enumerate() {
                if face_count >= MAX_IMPORT_FACES {
                    return Err(format!("GLB exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let tri = [local_v[tri_local[0]], local_v[tri_local[1]], local_v[tri_local[2]]];
                if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                    let (ordered, col_ord) = if flip_winding ^ (mode == 5 && i % 2 != 0) {
                        ([tri[0], tri[2], tri[1]], [tri_local[0], tri_local[2], tri_local[1]])
                    } else {
                        ([tri[0], tri[1], tri[2]], [tri_local[0], tri_local[1], tri_local[2]])
                    };
                    face_count += 1;
                    let fi = out.add_face_with_tag(SmallVec::from_slice(&ordered), 0, Some(&imported_tag));
                    if let Some(slot) = mat_slot {
                        out.faces[fi].mat_id = slot;
                    }
                    if let Some(ref cols) = local_colors {
                        out.faces[fi].colors = vec![cols[col_ord[0]], cols[col_ord[1]], cols[col_ord[2]]];
                    }
                    if let Some(ref uvs) = local_uvs {
                        out.faces[fi].uvs = vec![uvs[col_ord[0]], uvs[col_ord[1]], uvs[col_ord[2]]];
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
                    path_budget = path_budget.checked_sub(segment.len() + 1)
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
        return Err(if separate_parts { "GLB contained no visual triangle meshes" } else { "GLB contained no triangle meshes" }.into());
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
pub fn read_glb_parts_file(path: &Path, yup: Option<bool>) -> Result<Vec<(String, PolyMesh)>, String> {
    Ok(read_glb_parts_with_groups_file(path, yup)?.into_iter().map(|(name, _, mesh)| (name, mesh)).collect())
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
    file.take(MAX_IMPORT_BYTES as u64 + 1).read_to_end(&mut bytes)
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
                for group in groups {
                    let mut shell = PolyMesh::new();
                    let mut indices = HashMap::new();
                    for fi in group {
                        let src = &mesh.faces[fi];
                        let ring = src.verts.iter().map(|&v| {
                            *indices.entry(v).or_insert_with(|| shell.add_vert(mesh.verts[v]))
                        }).collect::<SmallVec<[usize; 4]>>();
                        let fi = shell.add_face(ring, src.op_id, Some("imported"));
                        shell.faces[fi].mat_id = src.mat_id;
                    }
                    if shell.signed_volume() <= 0.0 {
                        return Err(format!("cannot union inward or volume-less shell in '{name}'"));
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
    operands.try_fold(first, |out, shell| boolean_op(&out, &shell, BoolOp::Union, None, 0))
}

pub(crate) fn step_import_hint(ext: &str) -> Option<String> {
    let ext = ext.to_ascii_lowercase();
    matches!(ext.as_str(), "step" | "stp").then(|| format!(
        "Convert STEP with the optional CLI `sculta-cad import-step part.{ext} --out part.glb`"
    ))
}

/// Import mesh bytes by format extension (`glb`, `obj`, `stl`) with optional `yup` override for `.glb`.
pub fn import_mesh_bytes_with_opts(bytes: &[u8], ext: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => read_glb_bytes_with_opts(bytes, yup),
        "obj" => read_obj_bytes(bytes),
        "stl" => read_stl_bytes(bytes),
        other => {
            let mut error = format!("unsupported import extension '.{other}' (supported: .glb, .obj, .stl)");
            if other == "3mf" {
                error.push_str(". 3MF is export-only. To reload at the same scale, export .glb from the original model and use the same scene unit.");
            } else if let Some(hint) = step_import_hint(other) {
                error.push_str(&format!(". {hint}, then use load(\"part.glb\")"));
            }
            Err(error)
        }
    }
}

/// Import mesh bytes by format extension (`glb`, `obj`, `stl`).
pub fn import_mesh_bytes(bytes: &[u8], ext: &str) -> Result<PolyMesh, String> {
    import_mesh_bytes_with_opts(bytes, ext, None)
}

/// Import mesh file from disk by extension (`.glb`, `.obj`, `.stl`) with optional `yup` override for `.glb`.
pub fn import_mesh_with_opts(path: &Path, yup: Option<bool>) -> Result<PolyMesh, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    import_mesh_bytes_with_opts(&bytes, ext, yup)
}

/// Import mesh file from disk by extension (`.glb`, `.obj`, `.stl`).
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
