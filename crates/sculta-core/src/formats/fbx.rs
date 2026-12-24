//! Pure-Rust Autodesk FBX (Binary v7.1–7.7 & ASCII) mesh importer.
//!
//! Extracts `Geometry` meshes (`Vertices` + `PolygonVertexIndex` preserving quads and n-gons),
//! `Model` transforms (`Lcl Translation`/`Rotation`/`Scaling`), `Connections` (`OO` links),
//! and `GlobalSettings` (`UnitScaleFactor`, `UpAxis`) without external dependencies or Blender.

use super::{
    ensure_outward_winding_if_closed, exact_position_key, mat4_apply, mat4_det3,
    mat4_from_axis_angle, mat4_identity, mat4_mul, push_unique_name, unit_from_meters,
    MAX_IMPORT_BYTES, MAX_IMPORT_FACES, MAX_IMPORT_VERTS,
};
use crate::codecs::inflate_zlib;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::units::Unit;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

const FBX_BIN_MAGIC: &[u8; 21] = b"Kaydara FBX Binary  \0";

#[derive(Debug, Clone)]
enum FbxProp {
    I64(i64),
    F64(f64),
    Str(String),
    F64Arr(Vec<f64>),
    I32Arr(Vec<i32>),
    Other,
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }

    fn prop_i64(&self, idx: usize) -> Option<i64> {
        match self.props.get(idx) {
            Some(FbxProp::I64(v)) => Some(*v),
            Some(FbxProp::F64(v)) if v.is_finite() => Some(*v as i64),
            _ => None,
        }
    }

    fn prop_f64(&self, idx: usize) -> Option<f64> {
        match self.props.get(idx) {
            Some(FbxProp::F64(v)) if v.is_finite() => Some(*v),
            Some(FbxProp::I64(v)) => Some(*v as f64),
            _ => None,
        }
    }

    fn prop_str(&self, idx: usize) -> Option<&str> {
        match self.props.get(idx) {
            Some(FbxProp::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn clean_fbx_name(raw: &str) -> String {
    // Binary FBX encodes names as "Name\0\x01Class"; ASCII uses "Class::Name".
    let before_nul = raw.split('\0').next().unwrap_or(raw);
    let after_ns = before_nul.rsplit("::").next().unwrap_or(before_nul).trim();
    if after_ns.is_empty() {
        "mesh".to_string()
    } else {
        after_ns.to_string()
    }
}

// ---------------------------------------------------------------------------
// Binary FBX parser (v7100..v7700+)
// ---------------------------------------------------------------------------

struct BinCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| "truncated binary FBX".to_string())?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn read_bin_array_bytes<'a>(
    cur: &mut BinCursor<'a>,
    elem_size: usize,
) -> Result<(usize, Vec<u8>), String> {
    let arr_len = cur.u32()? as usize;
    let encoding = cur.u32()?;
    let comp_len = cur.u32()? as usize;
    let max_bytes = MAX_IMPORT_BYTES.saturating_mul(2);
    let expected = arr_len
        .checked_mul(elem_size)
        .filter(|&sz| sz <= max_bytes)
        .ok_or_else(|| "binary FBX array exceeds size budget".to_string())?;
    let raw = cur.take(comp_len)?;
    let decoded = match encoding {
        0 => raw.to_vec(),
        1 => inflate_zlib(raw, max_bytes)?,
        other => return Err(format!("unsupported binary FBX array encoding {other}")),
    };
    if decoded.len() < expected {
        return Err("truncated binary FBX array data".into());
    }
    Ok((arr_len, decoded))
}

fn read_bin_prop(cur: &mut BinCursor<'_>, keep_arrays: bool) -> Result<FbxProp, String> {
    let ty = cur.u8()?;
    match ty {
        b'Y' => Ok(FbxProp::I64(i64::from(cur.i16()?))),
        b'C' => Ok(FbxProp::I64(i64::from(cur.u8()?))),
        b'I' => Ok(FbxProp::I64(i64::from(cur.i32()?))),
        b'F' => Ok(FbxProp::F64(f64::from(cur.f32()?))),
        b'D' => Ok(FbxProp::F64(cur.f64()?)),
        b'L' => Ok(FbxProp::I64(cur.i64()?)),
        b'S' => {
            let len = cur.u32()? as usize;
            if len > MAX_IMPORT_BYTES {
                return Err("binary FBX string exceeds size budget".into());
            }
            let raw = cur.take(len)?;
            Ok(FbxProp::Str(String::from_utf8_lossy(raw).into_owned()))
        }
        b'R' => {
            let len = cur.u32()? as usize;
            if len > MAX_IMPORT_BYTES {
                return Err("binary FBX raw data exceeds size budget".into());
            }
            let _ = cur.take(len)?;
            Ok(FbxProp::Other)
        }
        b'd' => {
            if !keep_arrays {
                let _ = cur.u32()?;
                let _ = cur.u32()?;
                let clen = cur.u32()? as usize;
                let _ = cur.take(clen)?;
                return Ok(FbxProp::Other);
            }
            let (n, data) = read_bin_array_bytes(cur, 8)?;
            let mut out = Vec::with_capacity(n);
            for chunk in data[..n * 8].chunks_exact(8) {
                let v = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if !v.is_finite() {
                    return Err("FBX contains non-finite vertex coordinate".into());
                }
                out.push(v);
            }
            Ok(FbxProp::F64Arr(out))
        }
        b'f' => {
            if !keep_arrays {
                let _ = cur.u32()?;
                let _ = cur.u32()?;
                let clen = cur.u32()? as usize;
                let _ = cur.take(clen)?;
                return Ok(FbxProp::Other);
            }
            let (n, data) = read_bin_array_bytes(cur, 4)?;
            let mut out = Vec::with_capacity(n);
            for chunk in data[..n * 4].chunks_exact(4) {
                let v = f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                if !v.is_finite() {
                    return Err("FBX contains non-finite vertex coordinate".into());
                }
                out.push(v);
            }
            Ok(FbxProp::F64Arr(out))
        }
        b'i' => {
            if !keep_arrays {
                let _ = cur.u32()?;
                let _ = cur.u32()?;
                let clen = cur.u32()? as usize;
                let _ = cur.take(clen)?;
                return Ok(FbxProp::Other);
            }
            let (n, data) = read_bin_array_bytes(cur, 4)?;
            let mut out = Vec::with_capacity(n);
            for chunk in data[..n * 4].chunks_exact(4) {
                out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(FbxProp::I32Arr(out))
        }
        b'l' => {
            let _ = cur.u32()?;
            let _ = cur.u32()?;
            let clen = cur.u32()? as usize;
            let _ = cur.take(clen)?;
            Ok(FbxProp::Other)
        }
        b'b' => {
            let _ = cur.u32()?;
            let _ = cur.u32()?;
            let clen = cur.u32()? as usize;
            let _ = cur.take(clen)?;
            Ok(FbxProp::Other)
        }
        other => Err(format!(
            "unsupported binary FBX property type 0x{other:02X}"
        )),
    }
}

fn read_bin_node(
    cur: &mut BinCursor<'_>,
    wide: bool,
    depth: usize,
) -> Result<Option<FbxNode>, String> {
    if depth > 64 {
        return Err("binary FBX node hierarchy exceeds max nesting depth".into());
    }
    let sentinel_len = if wide { 25 } else { 13 };
    if cur.pos + sentinel_len > cur.data.len() {
        return Ok(None);
    }
    let (end_offset, num_props, _prop_list_len) = if wide {
        (
            cur.u64()? as usize,
            cur.u64()? as usize,
            cur.u64()? as usize,
        )
    } else {
        (
            cur.u32()? as usize,
            cur.u32()? as usize,
            cur.u32()? as usize,
        )
    };
    let name_len = usize::from(cur.u8()?);
    if end_offset == 0 && num_props == 0 && name_len == 0 {
        return Ok(None);
    }
    if end_offset > cur.data.len() || end_offset < cur.pos + name_len {
        return Err("binary FBX node end offset out of bounds".into());
    }
    let name = String::from_utf8_lossy(cur.take(name_len)?).into_owned();
    let keep_arrays = matches!(name.as_str(), "Vertices" | "PolygonVertexIndex");

    if num_props > 1024 {
        return Err("binary FBX node has too many properties".into());
    }
    let mut props = Vec::with_capacity(num_props.min(16));
    for _ in 0..num_props {
        props.push(read_bin_prop(cur, keep_arrays)?);
    }

    let mut children = Vec::new();
    while cur.pos + sentinel_len <= end_offset {
        let Some(child) = read_bin_node(cur, wide, depth + 1)? else {
            break;
        };
        children.push(child);
    }
    cur.pos = end_offset;
    Ok(Some(FbxNode {
        name,
        props,
        children,
    }))
}

fn parse_fbx_binary(bytes: &[u8]) -> Result<Vec<FbxNode>, String> {
    if bytes.len() < 27 {
        return Err("binary FBX header too short".into());
    }
    let version = u32::from_le_bytes([bytes[23], bytes[24], bytes[25], bytes[26]]);
    let wide = version >= 7500;
    let mut cur = BinCursor {
        data: bytes,
        pos: 27,
    };
    let mut roots = Vec::new();
    while let Some(node) = read_bin_node(&mut cur, wide, 0)? {
        roots.push(node);
    }
    Ok(roots)
}

// ---------------------------------------------------------------------------
// ASCII FBX parser (minimal clean tree parser)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum AsciiTok {
    LBrace,
    RBrace,
    Colon,
    Comma,
    Str(String),
    Word(String),
}

fn tokenize_fbx_ascii(src: &str) -> Vec<AsciiTok> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'{' => {
                out.push(AsciiTok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(AsciiTok::RBrace);
                i += 1;
            }
            b':' => {
                out.push(AsciiTok::Colon);
                i += 1;
            }
            b',' => {
                out.push(AsciiTok::Comma);
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                out.push(AsciiTok::Str(src[start..i].to_string()));
                if i < bytes.len() {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(bytes[i], b'{' | b'}' | b':' | b',' | b';' | b'"')
                {
                    i += 1;
                }
                out.push(AsciiTok::Word(src[start..i].to_string()));
            }
        }
    }
    out
}

fn parse_ascii_nodes(
    toks: &[AsciiTok],
    pos: &mut usize,
    depth: usize,
) -> Result<Vec<FbxNode>, String> {
    if depth > 64 {
        return Err("ASCII FBX hierarchy exceeds max nesting depth".into());
    }
    let mut nodes = Vec::new();
    while *pos < toks.len() {
        if toks[*pos] == AsciiTok::RBrace {
            *pos += 1;
            break;
        }
        let AsciiTok::Word(name) = toks[*pos].clone() else {
            *pos += 1;
            continue;
        };
        *pos += 1;
        if toks.get(*pos) != Some(&AsciiTok::Colon) {
            continue;
        }
        *pos += 1;

        let mut props = Vec::new();
        let mut children = Vec::new();

        // Parse comma-separated properties until next `Name:` or `{` or `}`.
        while *pos < toks.len() {
            match &toks[*pos] {
                AsciiTok::LBrace => {
                    *pos += 1;
                    // Special case: `Vertices: *N { a: ... }` / `PolygonVertexIndex: *N { a: ... }`
                    if matches!(name.as_str(), "Vertices" | "PolygonVertexIndex") {
                        let inner = parse_ascii_nodes(toks, pos, depth + 1)?;
                        if let Some(a_node) = inner.iter().find(|c| c.name == "a") {
                            if name == "Vertices" {
                                let mut arr = Vec::with_capacity(a_node.props.len());
                                for p in &a_node.props {
                                    match p {
                                        FbxProp::F64(v) if v.is_finite() => arr.push(*v),
                                        FbxProp::I64(v) => arr.push(*v as f64),
                                        _ => {}
                                    }
                                }
                                props = vec![FbxProp::F64Arr(arr)];
                            } else {
                                let mut arr = Vec::with_capacity(a_node.props.len());
                                for p in &a_node.props {
                                    match p {
                                        FbxProp::I64(v) => arr.push(*v as i32),
                                        FbxProp::F64(v) if v.is_finite() => arr.push(*v as i32),
                                        _ => {}
                                    }
                                }
                                props = vec![FbxProp::I32Arr(arr)];
                            }
                        } else {
                            children = inner;
                        }
                    } else {
                        children = parse_ascii_nodes(toks, pos, depth + 1)?;
                    }
                    break;
                }
                AsciiTok::RBrace => break,
                AsciiTok::Comma => {
                    *pos += 1;
                }
                AsciiTok::Str(s) => {
                    props.push(FbxProp::Str(s.clone()));
                    *pos += 1;
                }
                AsciiTok::Word(w) => {
                    // Check if this word starts the next sibling `Word:` node!
                    if toks.get(*pos + 1) == Some(&AsciiTok::Colon) {
                        break;
                    }
                    if let Ok(iv) = w.parse::<i64>() {
                        props.push(FbxProp::I64(iv));
                    } else if let Ok(fv) = w.parse::<f64>() {
                        if !fv.is_finite() {
                            return Err("ASCII FBX contains non-finite number".into());
                        }
                        props.push(FbxProp::F64(fv));
                    } else {
                        props.push(FbxProp::Str(w.clone()));
                    }
                    *pos += 1;
                }
                AsciiTok::Colon => {
                    *pos += 1;
                }
            }
        }

        nodes.push(FbxNode {
            name,
            props,
            children,
        });
    }
    Ok(nodes)
}

fn parse_fbx_ascii(bytes: &[u8]) -> Result<Vec<FbxNode>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("ASCII FBX invalid UTF-8: {e}"))?;
    let toks = tokenize_fbx_ascii(text);
    let mut pos = 0usize;
    parse_ascii_nodes(&toks, &mut pos, 0)
}

// ---------------------------------------------------------------------------
// Scene extraction from parsed FBX node tree
// ---------------------------------------------------------------------------

struct FbxModel {
    name: String,
    local_xf: [[f64; 4]; 4],
}

fn parse_model_local_xf(node: &FbxNode) -> [[f64; 4]; 4] {
    let mut trans = [0.0f64; 3];
    let mut pre_rot = [0.0f64; 3];
    let mut rot = [0.0f64; 3];
    let mut scale = [1.0f64; 3];

    if let Some(p70) = node
        .child("Properties70")
        .or_else(|| node.child("Properties60"))
    {
        for p in &p70.children {
            if p.name != "P" && p.name != "Property" {
                continue;
            }
            let Some(pname) = p.prop_str(0) else { continue };
            let (Some(x), Some(y), Some(z)) = (p.prop_f64(4), p.prop_f64(5), p.prop_f64(6)) else {
                continue;
            };
            match pname {
                "Lcl Translation" => trans = [x, y, z],
                "PreRotation" => pre_rot = [x, y, z],
                "Lcl Rotation" => rot = [x, y, z],
                "Lcl Scaling" => scale = [x, y, z],
                _ => {}
            }
        }
    }

    let euler_xyz = |deg: [f64; 3]| -> [[f64; 4]; 4] {
        let rx = mat4_from_axis_angle(Vec3::X, deg[0].to_radians());
        let ry = mat4_from_axis_angle(Vec3::Y, deg[1].to_radians());
        let rz = mat4_from_axis_angle(Vec3::Z, deg[2].to_radians());
        mat4_mul(rz, mat4_mul(ry, rx))
    };

    let mut tr = mat4_identity();
    tr[0][3] = trans[0];
    tr[1][3] = trans[1];
    tr[2][3] = trans[2];
    let r_pre = euler_xyz(pre_rot);
    let r_lcl = euler_xyz(rot);
    let mut sc = mat4_identity();
    sc[0][0] = scale[0];
    sc[1][1] = scale[1];
    sc[2][2] = scale[2];
    mat4_mul(tr, mat4_mul(r_pre, mat4_mul(r_lcl, sc)))
}

fn parse_fbx_material_color(node: &FbxNode) -> Option<[f32; 4]> {
    let p70 = node
        .child("Properties70")
        .or_else(|| node.child("Properties60"))?;
    let mut rgb: Option<[f32; 3]> = None;
    let mut alpha = 1.0f32;
    for p in &p70.children {
        if p.name != "P" && p.name != "Property" {
            continue;
        }
        match p.prop_str(0) {
            Some("DiffuseColor" | "Diffuse") => {
                if let (Some(r), Some(g), Some(b)) = (p.prop_f64(4), p.prop_f64(5), p.prop_f64(6)) {
                    rgb = Some([
                        (r as f32).clamp(0.0, 1.0),
                        (g as f32).clamp(0.0, 1.0),
                        (b as f32).clamp(0.0, 1.0),
                    ]);
                }
            }
            Some("Opacity") => {
                if let Some(v) = p.prop_f64(4) {
                    alpha = (v as f32).clamp(0.0, 1.0);
                }
            }
            Some("TransparencyFactor") => {
                if let Some(v) = p.prop_f64(4) {
                    alpha = (1.0 - v as f32).clamp(0.0, 1.0);
                }
            }
            _ => {}
        }
    }
    rgb.map(|c| [c[0], c[1], c[2], alpha])
}

fn parse_global_settings(roots: &[FbxNode]) -> (Unit, i64) {
    // FBX default: UnitScaleFactor = 1.0 (1 cm = 0.01 m), UpAxis = 1 (Y-up).
    let mut unit_scale_cm = 1.0f64;
    let mut up_axis = 1i64;
    if let Some(gs) = roots.iter().find(|n| n.name == "GlobalSettings") {
        if let Some(p70) = gs
            .child("Properties70")
            .or_else(|| gs.child("Properties60"))
        {
            for p in &p70.children {
                if p.name != "P" && p.name != "Property" {
                    continue;
                }
                match p.prop_str(0) {
                    Some("UnitScaleFactor") => {
                        if let Some(v) = p.prop_f64(4) {
                            if v > 0.0 {
                                unit_scale_cm = v;
                            }
                        }
                    }
                    Some("UpAxis") => {
                        if let Some(v) = p.prop_i64(4) {
                            up_axis = v;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    (unit_from_meters(unit_scale_cm * 0.01), up_axis)
}

/// Import an Autodesk `.fbx` file (Binary v7.1–7.7 or ASCII) as `(Unit, is_yup, Vec<(String, PolyMesh)>)`.
///
/// Coordinates are normalized to Sculta's Z-up convention in the file's declared unit.
pub fn read_fbx_parts(bytes: &[u8]) -> Result<(Unit, bool, super::NamedParts), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("FBX exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let roots =
        if bytes.len() >= FBX_BIN_MAGIC.len() && &bytes[..FBX_BIN_MAGIC.len()] == FBX_BIN_MAGIC {
            parse_fbx_binary(bytes)?
        } else {
            parse_fbx_ascii(bytes)?
        };

    let (unit, up_axis) = parse_global_settings(&roots);
    let is_yup = up_axis == 1;
    let is_xup = up_axis == 0;

    let mut geom_map: HashMap<i64, (String, Vec<f64>, Vec<i32>)> = HashMap::new();
    let mut geom_order: Vec<i64> = Vec::new();
    let mut models: HashMap<i64, FbxModel> = HashMap::new();
    let mut materials: HashMap<i64, (String, [f32; 4])> = HashMap::new();
    let mut geom_to_models: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut model_to_mat: HashMap<i64, i64> = HashMap::new();
    let mut model_parent: HashMap<i64, i64> = HashMap::new();

    if let Some(objs) = roots.iter().find(|n| n.name == "Objects") {
        let mut synthetic_id = -1i64;
        for child in &objs.children {
            if child.name == "Geometry" {
                let (id, name_idx) = match child.prop_i64(0) {
                    Some(id) => (id, 1),
                    None => {
                        let s = synthetic_id;
                        synthetic_id -= 1;
                        (s, 0)
                    }
                };
                let name = child
                    .prop_str(name_idx)
                    .map(clean_fbx_name)
                    .unwrap_or_else(|| "mesh".into());
                let verts = child
                    .child("Vertices")
                    .and_then(|v| v.props.first())
                    .and_then(|p| match p {
                        FbxProp::F64Arr(a) => Some(a.clone()),
                        _ => None,
                    });
                let indices = child
                    .child("PolygonVertexIndex")
                    .and_then(|v| v.props.first())
                    .and_then(|p| match p {
                        FbxProp::I32Arr(a) => Some(a.clone()),
                        _ => None,
                    });
                if let (Some(v), Some(idx)) = (verts, indices) {
                    if v.len() / 3 > MAX_IMPORT_VERTS {
                        return Err(format!(
                            "FBX exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                        ));
                    }
                    geom_map.insert(id, (name, v, idx));
                    geom_order.push(id);
                }
            } else if child.name == "Model" {
                if let Some(id) = child.prop_i64(0) {
                    let name = child
                        .prop_str(1)
                        .map(clean_fbx_name)
                        .unwrap_or_else(|| format!("model_{id}"));
                    let local_xf = parse_model_local_xf(child);
                    models.insert(id, FbxModel { name, local_xf });
                }
            } else if child.name == "Material" {
                if let Some(id) = child.prop_i64(0) {
                    if let Some(rgba) = parse_fbx_material_color(child) {
                        let name = child
                            .prop_str(1)
                            .map(clean_fbx_name)
                            .unwrap_or_else(|| format!("fbx_mat_{id}"));
                        materials.insert(id, (name, rgba));
                    }
                }
            }
        }
    }

    if let Some(conns) = roots.iter().find(|n| n.name == "Connections") {
        for c in &conns.children {
            if c.name != "C" && c.name != "Connect" {
                continue;
            }
            if c.prop_str(0) != Some("OO") {
                continue;
            }
            let (Some(src), Some(dst)) = (c.prop_i64(1), c.prop_i64(2)) else {
                continue;
            };
            if geom_map.contains_key(&src) && models.contains_key(&dst) {
                geom_to_models.entry(src).or_default().push(dst);
            } else if materials.contains_key(&src) && models.contains_key(&dst) {
                model_to_mat.entry(dst).or_insert(src);
            } else if models.contains_key(&src) && models.contains_key(&dst) {
                model_parent.insert(src, dst);
            }
        }
    }

    let world_xf_of = |model_id: i64| -> [[f64; 4]; 4] {
        let mut chain = Vec::new();
        let mut cur = model_id;
        let mut seen = HashSet::new();
        while seen.insert(cur) && chain.len() < 64 {
            if let Some(m) = models.get(&cur) {
                chain.push(m.local_xf);
            }
            let Some(&p) = model_parent.get(&cur) else {
                break;
            };
            cur = p;
        }
        let mut xf = mat4_identity();
        for m in chain.into_iter().rev() {
            xf = mat4_mul(xf, m);
        }
        xf
    };

    let mut parts = Vec::new();
    let mut used = HashSet::new();
    let mut total_faces = 0usize;

    for gid in geom_order {
        let Some((gname, verts, pvi)) = geom_map.get(&gid) else {
            continue;
        };
        struct FbxPlacement {
            name: String,
            xf: [[f64; 4]; 4],
            mat: Option<(String, [f32; 4])>,
        }
        let placements: Vec<FbxPlacement> = match geom_to_models.get(&gid) {
            Some(mids) if !mids.is_empty() => mids
                .iter()
                .map(|&mid| {
                    let name = models
                        .get(&mid)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| gname.clone());
                    let mat = model_to_mat
                        .get(&mid)
                        .and_then(|mat_id| materials.get(mat_id))
                        .cloned();
                    FbxPlacement {
                        name,
                        xf: world_xf_of(mid),
                        mat,
                    }
                })
                .collect(),
            _ => vec![FbxPlacement {
                name: gname.clone(),
                xf: mat4_identity(),
                mat: None,
            }],
        };

        let raw_pts: Vec<Vec3> = verts
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0], c[1], c[2]))
            .collect();

        for FbxPlacement {
            name: pname,
            xf,
            mat: mat_info,
        } in placements
        {
            let flip = mat4_det3(&xf) < 0.0;
            let mut mesh = PolyMesh::new();
            if let Some((mname, color)) = mat_info {
                mesh.materials.push(Material {
                    name: mname,
                    color,
                    ..Default::default()
                });
            }
            let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
            let imported_tag = [crate::mesh::Tag::from("imported")];
            let mut ring: SmallVec<[usize; 4]> = SmallVec::new();

            for &raw_idx in pvi {
                let is_end = raw_idx < 0;
                let vi_raw = if is_end {
                    (!raw_idx) as usize
                } else {
                    raw_idx as usize
                };
                let Some(&p0) = raw_pts.get(vi_raw) else {
                    return Err("FBX PolygonVertexIndex out of bounds".into());
                };
                let wp = mat4_apply(&xf, p0);
                let zp = if is_yup {
                    Vec3::new(wp.x, -wp.z, wp.y)
                } else if is_xup {
                    Vec3::new(-wp.z, wp.y, wp.x)
                } else {
                    wp
                };
                let vi = *weld
                    .entry(exact_position_key(zp))
                    .or_insert_with(|| mesh.add_vert(zp));
                if ring.last() != Some(&vi) {
                    ring.push(vi);
                }
                if is_end {
                    if total_faces >= MAX_IMPORT_FACES {
                        return Err(format!("FBX exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    if ring.len() >= 3 && ring.first() == ring.last() {
                        ring.pop();
                    }
                    if flip {
                        ring.reverse();
                    }
                    if ring.len() >= 3 {
                        mesh.add_face_with_tags(std::mem::take(&mut ring), 0, None, &imported_tag);
                        total_faces += 1;
                    } else {
                        ring.clear();
                    }
                }
            }

            if !mesh.faces.is_empty() {
                ensure_outward_winding_if_closed(&mut mesh);
                let unique = push_unique_name(&pname, &mut used);
                parts.push((unique, mesh));
            }
        }
    }

    if parts.is_empty() {
        return Err("FBX contained no valid polygon meshes".into());
    }
    Ok((unit, is_yup, parts))
}

/// Import an Autodesk `.fbx` file merged into a single `PolyMesh`.
pub fn read_fbx_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let (_, _, parts) = read_fbx_parts(bytes)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "FBX contained no valid polygon meshes".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}
