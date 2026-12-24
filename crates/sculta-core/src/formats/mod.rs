//! Pure-Rust, zero-external-crate codecs for additional 3D formats:
//! - 3MF (`.3mf`) import (OPC ZIP with Store/DEFLATE, `<model>` units, meshes, components, transforms, materials/colors)
//! - Stanford PLY (`.ply`) import (ASCII, binary LE, binary BE) and export (binary LE & ASCII)
//! - Geomview OFF (`.off`) import (`OFF`/`COFF`/`NOFF`/`4OFF`) and export
//! - Multi-object Wavefront OBJ (`.obj`) part splitter (`o` / `g` groups)
//! - glTF 2.0 JSON (`.gltf`) conversion from GLB bytes (embedded base64 data URI)

mod cad2d;
mod fbx;
mod usd;
mod vox;
mod wrl;
mod xml_formats;

pub use cad2d::{
    read_dxf_extruded, read_svg_extruded, write_dxf_mesh_bytes, write_dxf_section_bytes,
    write_stl_ascii_bytes, write_svg_section_bytes,
};
pub use fbx::{read_fbx_bytes, read_fbx_parts};
pub use usd::{
    read_usda_bytes, read_usda_parts, read_usdz_bytes, read_usdz_parts,
    write_scene_usda_bytes_with_unit, write_scene_usdz_bytes_with_unit, write_usda_bytes_with_unit,
    write_usdz_bytes_with_unit,
};
pub use vox::{read_vox_bytes, read_vox_parts, write_vox_bytes};
pub use wrl::{read_wrl_bytes, read_wrl_parts, write_scene_wrl_bytes, write_wrl_bytes};
pub use xml_formats::{
    read_amf_bytes, read_amf_parts, read_dae_bytes, read_dae_parts, read_x3d_bytes, read_x3d_parts,
    write_amf_bytes_with_unit, write_dae_bytes_with_unit, write_scene_amf_bytes_with_unit,
    write_scene_dae_bytes_with_unit, write_scene_x3d_bytes, write_x3d_bytes,
};

use crate::codecs::{base64_encode, read_zip_entries};
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::units::Unit;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::io::Write;

pub(crate) const MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
pub(crate) const MAX_IMPORT_FACES: usize = 200_000;
pub(crate) const MAX_IMPORT_VERTS: usize = MAX_IMPORT_FACES * 3;
const MAX_3MF_DEPTH: usize = 32;

/// Named multi-part mesh list returned by scene-capable importers.
pub type NamedParts = Vec<(String, PolyMesh)>;

pub(crate) fn ensure_outward_winding_if_closed(mesh: &mut PolyMesh) {
    let inv = MeshInvariants::compute(mesh);
    if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
        mesh.flip_winding();
    }
}

pub(crate) fn exact_position_key(v: Vec3) -> (u64, u64, u64) {
    let bits = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
    (bits(v.x), bits(v.y), bits(v.z))
}

pub(crate) fn push_unique_name(base: &str, used: &mut HashSet<String>) -> String {
    let cleaned = base.trim();
    let root = if cleaned.is_empty() { "part" } else { cleaned };
    if used.insert(root.to_string()) {
        return root.to_string();
    }
    let mut suffix = 2usize;
    loop {
        let candidate = format!("{root}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

pub(crate) fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

pub(crate) fn mat4_identity() -> [[f64; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub(crate) fn mat4_mul(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] =
                a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

pub(crate) fn mat4_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(crate) fn mat4_apply(m: &[[f64; 4]; 4], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

pub(crate) fn mat4_from_axis_angle(axis: Vec3, rad: f64) -> [[f64; 4]; 4] {
    let len = axis.len();
    if len <= 1e-12 {
        return mat4_identity();
    }
    let u = axis * (1.0 / len);
    let (s, c) = rad.sin_cos();
    let t = 1.0 - c;
    [
        [
            t * u.x * u.x + c,
            t * u.x * u.y - s * u.z,
            t * u.x * u.z + s * u.y,
            0.0,
        ],
        [
            t * u.x * u.y + s * u.z,
            t * u.y * u.y + c,
            t * u.y * u.z - s * u.x,
            0.0,
        ],
        [
            t * u.x * u.z - s * u.y,
            t * u.y * u.z + s * u.x,
            t * u.z * u.z + c,
            0.0,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

pub(crate) fn unit_from_meters(meters_per_unit: f64) -> Unit {
    const ALL: [Unit; 6] = [
        Unit::Micrometer,
        Unit::Millimeter,
        Unit::Centimeter,
        Unit::Meter,
        Unit::Inch,
        Unit::Foot,
    ];
    let mut best = Unit::Meter;
    let mut best_err = f64::INFINITY;
    for u in ALL {
        let rel = ((meters_per_unit - u.meters_per_unit()) / u.meters_per_unit()).abs();
        if rel < best_err {
            best_err = rel;
            best = u;
        }
    }
    best
}

pub(crate) fn representative_color(mesh: &PolyMesh) -> [f32; 4] {
    if let Some(m) = mesh.materials.first() {
        return m.color;
    }
    if let Some(c) = mesh.faces.first().and_then(|f| f.colors.first()) {
        return *c;
    }
    Material::default().color
}

// ===========================================================================
// 1. glTF 2.0 JSON (.gltf) export from GLB bytes
// ===========================================================================

/// Convert valid binary glTF 2.0 (`.glb`) bytes into a self-contained `.gltf` JSON document
/// with the binary buffer embedded as a `data:application/octet-stream;base64,...` URI.
pub fn glb_to_gltf_bytes(glb: &[u8]) -> Result<Vec<u8>, String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" {
        return Err("invalid GLB header while building .gltf".into());
    }
    let mut off = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;
    while glb.len().saturating_sub(off) >= 8 {
        let clen =
            u32::from_le_bytes([glb[off], glb[off + 1], glb[off + 2], glb[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([glb[off + 4], glb[off + 5], glb[off + 6], glb[off + 7]]);
        off += 8;
        let end = off
            .checked_add(clen)
            .filter(|&e| e <= glb.len())
            .ok_or_else(|| "truncated GLB chunk while building .gltf".to_string())?;
        if ctype == 0x4E4F_534A {
            json_slice = Some(&glb[off..end]);
        } else if ctype == 0x004E_4942 {
            bin_slice = Some(&glb[off..end]);
        }
        off = end;
    }
    let json_bytes = json_slice.ok_or_else(|| "GLB missing JSON chunk".to_string())?;
    let mut root: serde_json::Value =
        serde_json::from_slice(json_bytes).map_err(|e| format!("glTF JSON parse: {e}"))?;

    if let Some(bin) = bin_slice {
        if !bin.is_empty() {
            let mut uri = String::with_capacity(37 + bin.len().div_ceil(3) * 4);
            uri.push_str("data:application/octet-stream;base64,");
            uri.push_str(&base64_encode(bin));
            if let Some(bufs) = root
                .get_mut("buffers")
                .and_then(serde_json::Value::as_array_mut)
            {
                if let Some(first) = bufs.first_mut().and_then(serde_json::Value::as_object_mut) {
                    first.insert("uri".into(), serde_json::Value::String(uri));
                    first.insert(
                        "byteLength".into(),
                        serde_json::Value::Number(serde_json::Number::from(bin.len())),
                    );
                }
            }
        }
    }
    serde_json::to_vec(&root).map_err(|e| format!("glTF JSON serialize: {e}"))
}

// ===========================================================================
// 2. Multi-object Wavefront OBJ (.obj) part reader
// ===========================================================================

fn obj_line_strip_comment(line: &str) -> &str {
    line.split('#').next().unwrap_or("").trim()
}

/// Import a Wavefront `.obj` file as separate named parts split by `o <name>` (or `g <name>`).
///
/// Global vertex indices (including negative relative indices) are resolved across the entire
/// file as required by the Wavefront OBJ specification.
pub fn read_obj_parts(bytes: &[u8]) -> Result<Vec<(String, PolyMesh)>, String> {
    read_obj_parts_with_opts(bytes, None)
}

/// Import a Wavefront `.obj` file as separate named parts with an optional `yup` axis override.
pub fn read_obj_parts_with_opts(
    bytes: &[u8],
    yup: Option<bool>,
) -> Result<Vec<(String, PolyMesh)>, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("OBJ exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OBJ invalid UTF-8: {e}"))?;
    let convert_yup = yup
        .or_else(|| crate::import::detect_obj_yup_header(text))
        .unwrap_or(false);

    let mut raw_verts: Vec<Vec3> = Vec::new();
    let mut parts_raw: Vec<(String, Vec<SmallVec<[usize; 4]>>)> = Vec::new();
    let mut current_name: Option<String> = None;
    let mut saw_o_tag = false;
    let mut current_faces: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let mut total_faces = 0usize;

    let mut lines = crate::import::obj_lines(text);
    let mut continued = String::new();
    while let Some(line) = lines.next() {
        let mut l = obj_line_strip_comment(line);
        continued.clear();
        while let Some(prefix) = l.strip_suffix('\\') {
            continued.push_str(prefix);
            continued.push(' ');
            l = obj_line_strip_comment(
                lines
                    .next()
                    .ok_or_else(|| "OBJ unfinished line continuation".to_string())?,
            );
        }
        if !continued.is_empty() {
            continued.push_str(l);
            l = &continued;
        }
        let mut tokens = l.split_whitespace();
        let Some(tag) = tokens.next() else {
            continue;
        };
        match tag {
            "v" => {
                if raw_verts.len() >= MAX_IMPORT_VERTS {
                    return Err(format!(
                        "OBJ exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                    ));
                }
                let x: f64 = tokens
                    .next()
                    .ok_or("OBJ v missing x")?
                    .parse()
                    .map_err(|e| format!("OBJ v x: {e}"))?;
                let y: f64 = tokens
                    .next()
                    .ok_or("OBJ v missing y")?
                    .parse()
                    .map_err(|e| format!("OBJ v y: {e}"))?;
                let z: f64 = tokens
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
            }
            "o" => {
                saw_o_tag = true;
                if !current_faces.is_empty() {
                    let prev_name = current_name.take().unwrap_or_else(|| "mesh".to_string());
                    parts_raw.push((prev_name, std::mem::take(&mut current_faces)));
                }
                let name = tokens.collect::<Vec<_>>().join("_");
                current_name = Some(if name.is_empty() {
                    "mesh".to_string()
                } else {
                    name
                });
            }
            "g" if !saw_o_tag => {
                if !current_faces.is_empty() {
                    let prev_name = current_name.take().unwrap_or_else(|| "mesh".to_string());
                    parts_raw.push((prev_name, std::mem::take(&mut current_faces)));
                }
                let name = tokens.collect::<Vec<_>>().join("_");
                if !name.is_empty() {
                    current_name = Some(name);
                }
            }
            "f" => {
                if total_faces >= MAX_IMPORT_FACES {
                    return Err(format!("OBJ exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
                for tok in tokens {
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
                        let back = (-raw_idx) as usize;
                        raw_verts
                            .len()
                            .checked_sub(back)
                            .ok_or("OBJ negative vertex index out of range")?
                    } else {
                        return Err("OBJ 0 vertex index is invalid".into());
                    };
                    if vi >= raw_verts.len() {
                        return Err(format!(
                            "OBJ vertex index {raw_idx} out of bounds ({})",
                            raw_verts.len()
                        ));
                    }
                    ring.push(vi);
                }
                if ring.len() >= 3 {
                    current_faces.push(ring);
                    total_faces += 1;
                }
            }
            _ => {}
        }
    }
    if !current_faces.is_empty() {
        let name = current_name.unwrap_or_else(|| "mesh".to_string());
        parts_raw.push((name, current_faces));
    }
    if parts_raw.is_empty() {
        return Err("OBJ contained no valid faces".into());
    }

    let mut used_names = HashSet::new();
    let mut parts = Vec::with_capacity(parts_raw.len());
    let imported_tag = [crate::mesh::Tag::from("imported")];
    for (raw_name, faces) in parts_raw {
        let mut mesh = PolyMesh::new();
        let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
        for ring in faces {
            let mut mapped: SmallVec<[usize; 4]> = SmallVec::new();
            for raw_vi in ring {
                let p = raw_verts[raw_vi];
                let vi = *weld
                    .entry(exact_position_key(p))
                    .or_insert_with(|| mesh.add_vert(p));
                if mapped.last() != Some(&vi) {
                    mapped.push(vi);
                }
            }
            if mapped.len() >= 3 && mapped.first() == mapped.last() {
                mapped.pop();
            }
            if mapped.len() >= 3 {
                mesh.add_face_with_tags(mapped, 0, None, &imported_tag);
            }
        }
        if !mesh.faces.is_empty() {
            ensure_outward_winding_if_closed(&mut mesh);
            let unique = push_unique_name(&raw_name, &mut used_names);
            parts.push((unique, mesh));
        }
    }
    if parts.is_empty() {
        return Err("OBJ contained no valid faces".into());
    }
    Ok(parts)
}

// ===========================================================================
// 3. 3D Manufacturing Format (.3mf) pure-Rust importer
// ===========================================================================

#[derive(Debug, Clone)]
pub(crate) struct XmlTag {
    pub(crate) name: String,
    pub(crate) attrs: Vec<(String, String)>,
    pub(crate) is_end: bool,
    pub(crate) is_self_closing: bool,
}

impl XmlTag {
    pub(crate) fn local_name(&self) -> &str {
        self.name.rsplit(':').next().unwrap_or(&self.name)
    }

    pub(crate) fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| {
                k.eq_ignore_ascii_case(key)
                    || k.rsplit(':')
                        .next()
                        .is_some_and(|local| local.eq_ignore_ascii_case(key))
            })
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone)]
pub(crate) enum XmlEvent {
    Tag(XmlTag),
    Text(String),
}

pub(crate) fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if ch != '&' {
            out.push(ch);
            continue;
        }
        let rest = &s[i + 1..];
        let Some(semi) = rest.find(';') else {
            out.push('&');
            continue;
        };
        let entity = &rest[..semi];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
                .ok()
                .and_then(char::from_u32),
            e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        };
        if let Some(c) = decoded {
            out.push(c);
            let skip_to = i + 1 + semi + 1;
            while chars.peek().is_some_and(|&(idx, _)| idx < skip_to) {
                chars.next();
            }
        } else {
            out.push('&');
        }
    }
    out
}

pub(crate) fn scan_xml_events(xml: &str) -> Result<Vec<XmlEvent>, String> {
    let bytes = xml.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut events = Vec::new();

    while i < len {
        let Some(rel_lt) = xml[i..].find('<') else {
            let tail = xml[i..].trim();
            if !tail.is_empty() {
                events.push(XmlEvent::Text(xml_unescape(tail)));
            }
            break;
        };
        if rel_lt > 0 {
            let text = xml[i..i + rel_lt].trim();
            if !text.is_empty() {
                events.push(XmlEvent::Text(xml_unescape(text)));
            }
        }
        i += rel_lt + 1;
        if i >= len {
            break;
        }
        if xml[i..].starts_with("!--") {
            let end = xml[i + 3..]
                .find("-->")
                .ok_or_else(|| "unterminated XML comment".to_string())?;
            i += 3 + end + 3;
            continue;
        }
        if xml[i..].starts_with("![CDATA[") {
            let end = xml[i + 8..]
                .find("]]>")
                .ok_or_else(|| "unterminated XML CDATA".to_string())?;
            let text = xml[i + 8..i + 8 + end].trim();
            if !text.is_empty() {
                events.push(XmlEvent::Text(text.to_string()));
            }
            i += 8 + end + 3;
            continue;
        }
        if bytes[i] == b'?' {
            let end = xml[i + 1..]
                .find("?>")
                .ok_or_else(|| "unterminated XML processing instruction".to_string())?;
            i += 1 + end + 2;
            continue;
        }
        if bytes[i] == b'!' {
            let end = xml[i + 1..]
                .find('>')
                .ok_or_else(|| "unterminated XML declaration".to_string())?;
            i += 1 + end + 1;
            continue;
        }

        let is_end = bytes[i] == b'/';
        if is_end {
            i += 1;
        }
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/' {
            i += 1;
        }
        let name = xml[name_start..i].to_string();
        if name.is_empty() {
            return Err("malformed XML tag with empty name".into());
        }

        let mut attrs = Vec::new();
        let mut is_self_closing = false;
        loop {
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len {
                return Err(format!("unterminated XML tag '<{name}'"));
            }
            if bytes[i] == b'>' {
                i += 1;
                break;
            }
            if bytes[i] == b'/' {
                is_self_closing = true;
                i += 1;
                while i < len && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= len || bytes[i] != b'>' {
                    return Err(format!("malformed self-closing XML tag '<{name}'"));
                }
                i += 1;
                break;
            }
            let key_start = i;
            while i < len
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'='
                && bytes[i] != b'>'
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let key = xml[key_start..i].to_string();
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len || bytes[i] != b'=' {
                return Err(format!("XML attribute '{key}' missing '=' in '<{name}>'"));
            }
            i += 1;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len || (bytes[i] != b'"' && bytes[i] != b'\'') {
                return Err(format!("XML attribute '{key}' missing quote in '<{name}>'"));
            }
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < len && bytes[i] != quote {
                i += 1;
            }
            if i >= len {
                return Err(format!("unterminated XML attribute '{key}' in '<{name}>'"));
            }
            let val = xml_unescape(&xml[val_start..i]);
            i += 1;
            attrs.push((key, val));
        }

        events.push(XmlEvent::Tag(XmlTag {
            name,
            attrs,
            is_end,
            is_self_closing,
        }));
    }
    Ok(events)
}

fn scan_xml_tags(xml: &str) -> Result<Vec<XmlTag>, String> {
    Ok(scan_xml_events(xml)?
        .into_iter()
        .filter_map(|ev| match ev {
            XmlEvent::Tag(t) => Some(t),
            XmlEvent::Text(_) => None,
        })
        .collect())
}

/// 3MF 4x3 affine matrix `[m00, m01, m02, m10, m11, m12, m20, m21, m22, m30, m31, m32]`
/// applied as row vector `[x, y, z, 1] * M`.
#[derive(Debug, Clone, Copy)]
struct ThreeMfTransform([f64; 12]);

impl ThreeMfTransform {
    const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, // row 0
        0.0, 1.0, 0.0, // row 1
        0.0, 0.0, 1.0, // row 2
        0.0, 0.0, 0.0, // translation
    ]);

    fn parse(s: &str) -> Result<Self, String> {
        let mut m = [0.0f64; 12];
        let mut count = 0usize;
        for tok in s.split_whitespace() {
            if count >= 12 {
                return Err("3MF transform has more than 12 numbers".into());
            }
            let v: f64 = tok
                .parse()
                .map_err(|e| format!("invalid 3MF transform number '{tok}': {e}"))?;
            if !v.is_finite() {
                return Err("3MF transform contains non-finite number".into());
            }
            m[count] = v;
            count += 1;
        }
        if count != 12 {
            return Err(format!("3MF transform expected 12 numbers, got {count}"));
        }
        Ok(Self(m))
    }

    /// Compose `self` (child) followed by `parent`: `(p * self) * parent`.
    fn then(self, parent: Self) -> Self {
        let a = self.0;
        let b = parent.0;
        let mut out = [0.0f64; 12];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] =
                    a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
        for c in 0..3 {
            out[9 + c] = a[9] * b[c] + a[10] * b[3 + c] + a[11] * b[6 + c] + b[9 + c];
        }
        Self(out)
    }

    fn apply(self, p: Vec3) -> Vec3 {
        let m = self.0;
        Vec3::new(
            p.x * m[0] + p.y * m[3] + p.z * m[6] + m[9],
            p.x * m[1] + p.y * m[4] + p.z * m[7] + m[10],
            p.x * m[2] + p.y * m[5] + p.z * m[8] + m[11],
        )
    }

    fn det3(self) -> f64 {
        let m = self.0;
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }
}

fn parse_3mf_hex_color(s: &str) -> Option<[f32; 4]> {
    let hex = s.trim().strip_prefix('#')?;
    match hex.len() {
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some([
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
                1.0,
            ])
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some([
                f32::from(r) / 255.0,
                f32::from(g) / 255.0,
                f32::from(b) / 255.0,
                f32::from(a) / 255.0,
            ])
        }
        _ => None,
    }
}

struct ThreeMfTriangle {
    verts: [usize; 3],
    pid: Option<u32>,
    p1: Option<usize>,
}

struct ThreeMfComponent {
    object_id: u32,
    path: Option<String>,
    transform: ThreeMfTransform,
}

struct ThreeMfObject {
    name: Option<String>,
    pid: Option<u32>,
    pindex: Option<usize>,
    verts: Vec<Vec3>,
    tris: Vec<ThreeMfTriangle>,
    components: Vec<ThreeMfComponent>,
}

struct ThreeMfBuildItem {
    object_id: u32,
    transform: ThreeMfTransform,
    part_number: Option<String>,
}

struct ThreeMfModel {
    unit: Unit,
    materials: HashMap<u32, Vec<(String, [f32; 4])>>,
    objects: HashMap<u32, ThreeMfObject>,
    object_order: Vec<u32>,
    build_items: Vec<ThreeMfBuildItem>,
}

fn parse_3mf_unit(s: &str) -> Unit {
    match s.trim().to_ascii_lowercase().as_str() {
        "micron" | "um" => Unit::Micrometer,
        "millimeter" | "mm" => Unit::Millimeter,
        "centimeter" | "cm" => Unit::Centimeter,
        "meter" | "m" => Unit::Meter,
        "inch" | "in" => Unit::Inch,
        "foot" | "ft" => Unit::Foot,
        _ => Unit::Millimeter,
    }
}

fn parse_3mf_model_xml(xml: &str) -> Result<ThreeMfModel, String> {
    let tags = scan_xml_tags(xml)?;
    let mut unit = Unit::Millimeter;
    let mut materials: HashMap<u32, Vec<(String, [f32; 4])>> = HashMap::new();
    let mut objects: HashMap<u32, ThreeMfObject> = HashMap::new();
    let mut object_order: Vec<u32> = Vec::new();
    let mut build_items: Vec<ThreeMfBuildItem> = Vec::new();

    let mut active_mat_group: Option<u32> = None;
    let mut active_object: Option<(u32, ThreeMfObject)> = None;
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;

    for tag in &tags {
        let local = tag.local_name();
        if tag.is_end {
            match local {
                "basematerials" | "colorgroup" => active_mat_group = None,
                "object" => {
                    if let Some((id, obj)) = active_object.take() {
                        objects.insert(id, obj);
                        object_order.push(id);
                    }
                }
                _ => {}
            }
            continue;
        }
        match local {
            "model" => {
                if let Some(u) = tag.attr("unit") {
                    unit = parse_3mf_unit(u);
                }
            }
            "basematerials" | "colorgroup" => {
                if let Some(id) = tag.attr("id").and_then(|v| v.parse::<u32>().ok()) {
                    materials.entry(id).or_default();
                    if !tag.is_self_closing {
                        active_mat_group = Some(id);
                    }
                }
            }
            "base" => {
                if let Some(gid) = active_mat_group {
                    let name = tag.attr("name").unwrap_or("material").to_string();
                    let rgba = tag
                        .attr("displaycolor")
                        .and_then(parse_3mf_hex_color)
                        .unwrap_or([0.75, 0.78, 0.82, 1.0]);
                    if let Some(list) = materials.get_mut(&gid) {
                        list.push((name, rgba));
                    }
                }
            }
            "color" => {
                if let Some(gid) = active_mat_group {
                    let rgba = tag
                        .attr("color")
                        .and_then(parse_3mf_hex_color)
                        .unwrap_or([0.75, 0.78, 0.82, 1.0]);
                    if let Some(list) = materials.get_mut(&gid) {
                        let idx = list.len();
                        list.push((format!("color_{idx}"), rgba));
                    }
                }
            }
            "object" => {
                let id = tag
                    .attr("id")
                    .ok_or("3MF <object> missing id")?
                    .parse::<u32>()
                    .map_err(|e| format!("3MF <object> invalid id: {e}"))?;
                let obj = ThreeMfObject {
                    name: tag.attr("name").map(str::to_string),
                    pid: tag.attr("pid").and_then(|v| v.parse::<u32>().ok()),
                    pindex: tag.attr("pindex").and_then(|v| v.parse::<usize>().ok()),
                    verts: Vec::new(),
                    tris: Vec::new(),
                    components: Vec::new(),
                };
                if tag.is_self_closing {
                    objects.insert(id, obj);
                    object_order.push(id);
                } else {
                    active_object = Some((id, obj));
                }
            }
            "vertex" => {
                if let Some((_, ref mut obj)) = active_object {
                    if total_verts >= MAX_IMPORT_VERTS {
                        return Err(format!(
                            "3MF exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                        ));
                    }
                    let x: f64 = tag
                        .attr("x")
                        .ok_or("3MF <vertex> missing x")?
                        .parse()
                        .map_err(|e| format!("3MF vertex x: {e}"))?;
                    let y: f64 = tag
                        .attr("y")
                        .ok_or("3MF <vertex> missing y")?
                        .parse()
                        .map_err(|e| format!("3MF vertex y: {e}"))?;
                    let z: f64 = tag
                        .attr("z")
                        .ok_or("3MF <vertex> missing z")?
                        .parse()
                        .map_err(|e| format!("3MF vertex z: {e}"))?;
                    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                        return Err("3MF contains non-finite vertex coordinate".into());
                    }
                    obj.verts.push(Vec3::new(x, y, z));
                    total_verts += 1;
                }
            }
            "triangle" => {
                if let Some((_, ref mut obj)) = active_object {
                    if total_tris >= MAX_IMPORT_FACES {
                        return Err(format!("3MF exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    let v1: usize = tag
                        .attr("v1")
                        .ok_or("3MF <triangle> missing v1")?
                        .parse()
                        .map_err(|e| format!("3MF triangle v1: {e}"))?;
                    let v2: usize = tag
                        .attr("v2")
                        .ok_or("3MF <triangle> missing v2")?
                        .parse()
                        .map_err(|e| format!("3MF triangle v2: {e}"))?;
                    let v3: usize = tag
                        .attr("v3")
                        .ok_or("3MF <triangle> missing v3")?
                        .parse()
                        .map_err(|e| format!("3MF triangle v3: {e}"))?;
                    let pid = tag.attr("pid").and_then(|v| v.parse::<u32>().ok());
                    let p1 = tag.attr("p1").and_then(|v| v.parse::<usize>().ok());
                    obj.tris.push(ThreeMfTriangle {
                        verts: [v1, v2, v3],
                        pid,
                        p1,
                    });
                    total_tris += 1;
                }
            }
            "component" => {
                if let Some((_, ref mut obj)) = active_object {
                    let object_id = tag
                        .attr("objectid")
                        .ok_or("3MF <component> missing objectid")?
                        .parse::<u32>()
                        .map_err(|e| format!("3MF component objectid: {e}"))?;
                    let transform = match tag.attr("transform") {
                        Some(t) => ThreeMfTransform::parse(t)?,
                        None => ThreeMfTransform::IDENTITY,
                    };
                    let path = tag
                        .attr("path")
                        .map(|p| p.trim_start_matches('/').to_string());
                    obj.components.push(ThreeMfComponent {
                        object_id,
                        path,
                        transform,
                    });
                }
            }
            "item" => {
                let object_id = tag
                    .attr("objectid")
                    .ok_or("3MF <item> missing objectid")?
                    .parse::<u32>()
                    .map_err(|e| format!("3MF build item objectid: {e}"))?;
                let transform = match tag.attr("transform") {
                    Some(t) => ThreeMfTransform::parse(t)?,
                    None => ThreeMfTransform::IDENTITY,
                };
                build_items.push(ThreeMfBuildItem {
                    object_id,
                    transform,
                    part_number: tag.attr("partnumber").map(str::to_string),
                });
            }
            _ => {}
        }
    }

    Ok(ThreeMfModel {
        unit,
        materials,
        objects,
        object_order,
        build_items,
    })
}

struct ThreeMfEmitter<'a> {
    models: &'a HashMap<String, ThreeMfModel>,
    out: PolyMesh,
    weld: HashMap<(u64, u64, u64), usize>,
    mat_slots: HashMap<(String, u32, usize), u16>,
    face_count: usize,
    imported_tag: [crate::mesh::Tag; 1],
}

impl<'a> ThreeMfEmitter<'a> {
    fn new(models: &'a HashMap<String, ThreeMfModel>) -> Self {
        Self {
            models,
            out: PolyMesh::new(),
            weld: HashMap::new(),
            mat_slots: HashMap::new(),
            face_count: 0,
            imported_tag: [crate::mesh::Tag::from("imported")],
        }
    }

    fn resolve_mat_slot(
        &mut self,
        model_key: &str,
        model: &ThreeMfModel,
        pid: Option<u32>,
        pindex: Option<usize>,
    ) -> Option<u16> {
        let pid = pid?;
        let idx = pindex.unwrap_or(0);
        let key = (model_key.to_string(), pid, idx);
        if let Some(&slot) = self.mat_slots.get(&key) {
            return Some(slot);
        }
        let (name, rgba) = model.materials.get(&pid)?.get(idx)?;
        if self.out.materials.is_empty() {
            self.out.materials.push(Material::default());
        }
        let slot = self.out.materials.len() as u16;
        let mat = Material {
            name: name.clone(),
            color: *rgba,
            ..Default::default()
        };
        self.out.materials.push(mat);
        self.mat_slots.insert(key, slot);
        Some(slot)
    }

    fn emit_object(
        &mut self,
        model_key: &str,
        object_id: u32,
        xf: ThreeMfTransform,
        depth: usize,
    ) -> Result<(), String> {
        if depth > MAX_3MF_DEPTH {
            return Err("3MF component hierarchy exceeds maximum nesting depth".into());
        }
        let Some(model) = self.models.get(model_key) else {
            return Err(format!(
                "3MF referenced model '{model_key}' not found in archive"
            ));
        };
        let Some(obj) = model.objects.get(&object_id) else {
            return Err(format!(
                "3MF object id {object_id} not found in '{model_key}'"
            ));
        };

        let flip = xf.det3() < 0.0;
        let mut local_v: Vec<usize> = Vec::with_capacity(obj.verts.len());
        for &v in &obj.verts {
            let wp = xf.apply(v);
            let vi = *self
                .weld
                .entry(exact_position_key(wp))
                .or_insert_with(|| self.out.add_vert(wp));
            local_v.push(vi);
        }
        for tri in &obj.tris {
            if self.face_count >= MAX_IMPORT_FACES {
                return Err(format!("3MF exceeds max face budget ({MAX_IMPORT_FACES})"));
            }
            let [i0, i1, i2] = tri.verts;
            if i0 >= local_v.len() || i1 >= local_v.len() || i2 >= local_v.len() {
                return Err("3MF triangle vertex index out of bounds".into());
            }
            let (a, b, c) = if flip {
                (local_v[i0], local_v[i2], local_v[i1])
            } else {
                (local_v[i0], local_v[i1], local_v[i2])
            };
            if a == b || b == c || c == a {
                continue;
            }
            let fi = self.out.add_face_with_tags(
                SmallVec::from_slice(&[a, b, c]),
                0,
                None,
                &self.imported_tag,
            );
            self.face_count += 1;
            let pid = tri.pid.or(obj.pid);
            let pindex = tri.p1.or(obj.pindex);
            if let Some(slot) = self.resolve_mat_slot(model_key, model, pid, pindex) {
                self.out.faces[fi].mat_id = slot;
            }
        }
        for comp in &obj.components {
            let target_key = comp
                .path
                .as_deref()
                .map(|p| p.to_ascii_lowercase())
                .unwrap_or_else(|| model_key.to_string());
            let combined = comp.transform.then(xf);
            self.emit_object(&target_key, comp.object_id, combined, depth + 1)?;
        }
        Ok(())
    }

    fn finish(mut self) -> PolyMesh {
        if !self.out.materials.is_empty() && self.out.faces.iter().all(|f| f.mat_id != 0) {
            self.out.materials.remove(0);
            for f in &mut self.out.faces {
                f.mat_id -= 1;
            }
        }
        ensure_outward_winding_if_closed(&mut self.out);
        self.out
    }
}

fn find_3mf_primary_model_path(entries: &[(String, Vec<u8>)]) -> Option<String> {
    if let Some((_, rels_bytes)) = entries
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("_rels/.rels"))
    {
        if let Ok(rels_xml) = std::str::from_utf8(rels_bytes) {
            if let Ok(tags) = scan_xml_tags(rels_xml) {
                for tag in tags {
                    if !tag.is_end && tag.local_name().eq_ignore_ascii_case("Relationship") {
                        let is_3dmodel = tag
                            .attr("Type")
                            .is_some_and(|t| t.to_ascii_lowercase().ends_with("/3dmodel"));
                        if is_3dmodel {
                            if let Some(target) = tag.attr("Target") {
                                let clean = target.trim_start_matches('/').to_ascii_lowercase();
                                if entries.iter().any(|(n, _)| n.eq_ignore_ascii_case(&clean)) {
                                    return Some(clean);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some((n, _)) = entries
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("3D/3dmodel.model"))
    {
        return Some(n.to_ascii_lowercase());
    }
    entries
        .iter()
        .find(|(n, _)| n.to_ascii_lowercase().ends_with(".model"))
        .map(|(n, _)| n.to_ascii_lowercase())
}

/// Import a `.3mf` archive as `(declared_unit, Vec<(part_name, PolyMesh)>)`.
///
/// Coordinates are returned in the 3MF archive's declared unit (default `Unit::Millimeter`).
pub fn read_3mf_parts(bytes: &[u8]) -> Result<(Unit, Vec<(String, PolyMesh)>), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("3MF exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let entries = read_zip_entries(bytes, MAX_IMPORT_BYTES.saturating_mul(2))?;
    let primary_key = find_3mf_primary_model_path(&entries)
        .ok_or_else(|| "3MF archive does not contain a .model file".to_string())?;

    let mut models: HashMap<String, ThreeMfModel> = HashMap::new();
    for (name, data) in &entries {
        let lower = name.trim_start_matches('/').to_ascii_lowercase();
        if lower.ends_with(".model") || lower == primary_key {
            let xml = std::str::from_utf8(data)
                .map_err(|e| format!("3MF model '{name}' invalid UTF-8: {e}"))?;
            models.insert(lower, parse_3mf_model_xml(xml)?);
        }
    }

    let primary = models
        .get(&primary_key)
        .ok_or_else(|| "3MF primary model could not be loaded".to_string())?;
    let unit = primary.unit;

    let mut parts = Vec::new();
    let mut used_names = HashSet::new();

    if !primary.build_items.is_empty() {
        for (idx, item) in primary.build_items.iter().enumerate() {
            let mut emitter = ThreeMfEmitter::new(&models);
            emitter.emit_object(&primary_key, item.object_id, item.transform, 0)?;
            let mesh = emitter.finish();
            if !mesh.faces.is_empty() {
                let raw_name = item
                    .part_number
                    .as_deref()
                    .or_else(|| {
                        primary
                            .objects
                            .get(&item.object_id)
                            .and_then(|o| o.name.as_deref())
                    })
                    .filter(|n| !n.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("object_{}", idx + 1));
                let name = push_unique_name(&raw_name, &mut used_names);
                parts.push((name, mesh));
            }
        }
    } else {
        for &oid in &primary.object_order {
            let Some(obj) = primary.objects.get(&oid) else {
                continue;
            };
            if obj.tris.is_empty() && obj.components.is_empty() {
                continue;
            }
            let mut emitter = ThreeMfEmitter::new(&models);
            emitter.emit_object(&primary_key, oid, ThreeMfTransform::IDENTITY, 0)?;
            let mesh = emitter.finish();
            if !mesh.faces.is_empty() {
                let raw_name = obj
                    .name
                    .as_deref()
                    .filter(|n| !n.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("object_{oid}"));
                let name = push_unique_name(&raw_name, &mut used_names);
                parts.push((name, mesh));
            }
        }
    }

    if parts.is_empty() {
        return Err("3MF archive contained no valid triangle meshes".into());
    }
    Ok((unit, parts))
}

/// Import a `.3mf` archive merged into a single `PolyMesh` in the archive's declared unit.
pub fn read_3mf_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let (_, parts) = read_3mf_parts(bytes)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "3MF archive contained no valid triangle meshes".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}

// ===========================================================================
// 4. Stanford PLY (.ply) pure-Rust importer and exporter
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            other => Err(format!("unsupported PLY property type '{other}'")),
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    fn read_bin(self, data: &[u8], off: &mut usize, le: bool) -> Result<f64, String> {
        let take = |n: usize, off: &mut usize| -> Result<&[u8], String> {
            let end = off
                .checked_add(n)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| "truncated binary PLY payload".to_string())?;
            let slice = &data[*off..end];
            *off = end;
            Ok(slice)
        };
        Ok(match self {
            Self::I8 => f64::from(take(1, off)?[0] as i8),
            Self::U8 => f64::from(take(1, off)?[0]),
            Self::I16 => {
                let b = take(2, off)?;
                let v = if le {
                    i16::from_le_bytes([b[0], b[1]])
                } else {
                    i16::from_be_bytes([b[0], b[1]])
                };
                f64::from(v)
            }
            Self::U16 => {
                let b = take(2, off)?;
                let v = if le {
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    u16::from_be_bytes([b[0], b[1]])
                };
                f64::from(v)
            }
            Self::I32 => {
                let b = take(4, off)?;
                let v = if le {
                    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
                } else {
                    i32::from_be_bytes([b[0], b[1], b[2], b[3]])
                };
                f64::from(v)
            }
            Self::U32 => {
                let b = take(4, off)?;
                let v = if le {
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                } else {
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                };
                f64::from(v)
            }
            Self::F32 => {
                let b = take(4, off)?;
                let v = if le {
                    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                } else {
                    f32::from_be_bytes([b[0], b[1], b[2], b[3]])
                };
                f64::from(v)
            }
            Self::F64 => {
                let b = take(8, off)?;
                if le {
                    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                } else {
                    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                }
            }
        })
    }

    fn read_bin_usize(self, data: &[u8], off: &mut usize, le: bool) -> Result<usize, String> {
        let v = self.read_bin(data, off, le)?;
        if !v.is_finite() || v < 0.0 || v > usize::MAX as f64 {
            return Err("invalid negative or out-of-range PLY index/count".into());
        }
        Ok(v as usize)
    }
}

#[derive(Debug, Clone)]
enum PlyPropKind {
    Scalar(PlyType),
    List { count: PlyType, item: PlyType },
}

#[derive(Debug, Clone)]
struct PlyProp {
    name: String,
    kind: PlyPropKind,
}

#[derive(Debug, Clone)]
struct PlyElement {
    name: String,
    count: usize,
    props: Vec<PlyProp>,
}

fn find_ply_header_end(bytes: &[u8]) -> Option<(usize, usize)> {
    // Scan line by line for exact "end_header".
    let mut start = 0usize;
    while start < bytes.len() {
        let end = bytes[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|p| start + p)
            .unwrap_or(bytes.len());
        let line = &bytes[start..end];
        let trimmed = line.strip_suffix(b"\r").unwrap_or(line);
        if trimmed == b"end_header" {
            let body_start = if end < bytes.len() { end + 1 } else { end };
            return Some((start, body_start));
        }
        if end >= bytes.len() {
            break;
        }
        start = end + 1;
    }
    None
}

fn normalize_ply_color(val: f64, ty: PlyType) -> f32 {
    if !val.is_finite() {
        return 1.0;
    }
    if ty.is_float() {
        (val as f32).clamp(0.0, 1.0)
    } else {
        ((val / 255.0) as f32).clamp(0.0, 1.0)
    }
}

/// Import a Stanford `.ply` mesh (ASCII, binary little-endian, or binary big-endian).
///
/// Supports arbitrary vertex/face property layouts, n-gon faces, and optional vertex/face colors.
pub fn read_ply_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("PLY exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let (hdr_end, body_start) =
        find_ply_header_end(bytes).ok_or_else(|| "PLY missing 'end_header'".to_string())?;
    let header = std::str::from_utf8(&bytes[..hdr_end])
        .map_err(|e| format!("PLY header invalid UTF-8: {e}"))?;

    let mut lines = header.lines().map(str::trim).filter(|l| !l.is_empty());
    if lines.next() != Some("ply") {
        return Err("PLY file must start with 'ply'".into());
    }
    let mut format: Option<PlyFormat> = None;
    let mut elements: Vec<PlyElement> = Vec::new();

    for line in lines {
        let mut tok = line.split_whitespace();
        let Some(kw) = tok.next() else {
            continue;
        };
        match kw {
            "comment" | "obj_info" => {}
            "format" => {
                let kind = tok.next().ok_or("PLY format missing kind")?;
                format = Some(match kind {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLittleEndian,
                    "binary_big_endian" => PlyFormat::BinaryBigEndian,
                    other => return Err(format!("unsupported PLY format '{other}'")),
                });
            }
            "element" => {
                let name = tok.next().ok_or("PLY element missing name")?.to_string();
                let count: usize = tok
                    .next()
                    .ok_or("PLY element missing count")?
                    .parse()
                    .map_err(|e| format!("PLY element count: {e}"))?;
                elements.push(PlyElement {
                    name,
                    count,
                    props: Vec::new(),
                });
            }
            "property" => {
                let elem = elements
                    .last_mut()
                    .ok_or("PLY property before element declaration")?;
                let first = tok.next().ok_or("PLY property missing type")?;
                if first == "list" {
                    let c_ty = PlyType::parse(tok.next().ok_or("PLY list missing count type")?)?;
                    let i_ty = PlyType::parse(tok.next().ok_or("PLY list missing item type")?)?;
                    let name = tok.next().ok_or("PLY list missing name")?.to_string();
                    elem.props.push(PlyProp {
                        name,
                        kind: PlyPropKind::List {
                            count: c_ty,
                            item: i_ty,
                        },
                    });
                } else {
                    let s_ty = PlyType::parse(first)?;
                    let name = tok.next().ok_or("PLY property missing name")?.to_string();
                    elem.props.push(PlyProp {
                        name,
                        kind: PlyPropKind::Scalar(s_ty),
                    });
                }
            }
            _ => {}
        }
    }

    let fmt = format.ok_or("PLY missing format declaration")?;
    let mut raw_verts: Vec<Vec3> = Vec::new();
    let mut vert_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_vert_colors = false;
    type RawPlyFace = (SmallVec<[usize; 4]>, Option<[f32; 4]>);
    let mut raw_faces: Vec<RawPlyFace> = Vec::new();

    match fmt {
        PlyFormat::Ascii => {
            let body = std::str::from_utf8(&bytes[body_start..])
                .map_err(|e| format!("ASCII PLY body invalid UTF-8: {e}"))?;
            let mut body_lines = body.lines().map(str::trim).filter(|l| !l.is_empty());

            for elem in &elements {
                if elem.name == "vertex" {
                    if elem.count > MAX_IMPORT_VERTS {
                        return Err(format!(
                            "PLY exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                        ));
                    }
                    let color_present = elem.props.iter().any(|p| {
                        matches!(p.name.as_str(), "red" | "r" | "green" | "g" | "blue" | "b")
                    });
                    has_vert_colors = color_present;
                    raw_verts.reserve(elem.count);
                    if color_present {
                        vert_colors.reserve(elem.count);
                    }
                    for _ in 0..elem.count {
                        let line = body_lines.next().ok_or("truncated ASCII PLY vertex data")?;
                        let mut toks = line.split_whitespace();
                        let (mut x, mut y, mut z) = (0.0f64, 0.0f64, 0.0f64);
                        let mut col = [1.0f32; 4];
                        for prop in &elem.props {
                            match prop.kind {
                                PlyPropKind::Scalar(ty) => {
                                    let val: f64 = toks
                                        .next()
                                        .ok_or("truncated ASCII PLY vertex property")?
                                        .parse()
                                        .map_err(|e| format!("PLY vertex value: {e}"))?;
                                    match prop.name.as_str() {
                                        "x" => x = val,
                                        "y" => y = val,
                                        "z" => z = val,
                                        "red" | "r" => col[0] = normalize_ply_color(val, ty),
                                        "green" | "g" => col[1] = normalize_ply_color(val, ty),
                                        "blue" | "b" => col[2] = normalize_ply_color(val, ty),
                                        "alpha" | "a" => col[3] = normalize_ply_color(val, ty),
                                        _ => {}
                                    }
                                }
                                PlyPropKind::List { .. } => {
                                    let n: usize = toks
                                        .next()
                                        .ok_or("truncated ASCII PLY list count")?
                                        .parse()
                                        .map_err(|e| format!("PLY list count: {e}"))?;
                                    for _ in 0..n {
                                        toks.next().ok_or("truncated ASCII PLY list item")?;
                                    }
                                }
                            }
                        }
                        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                            return Err("PLY contains non-finite vertex coordinate".into());
                        }
                        raw_verts.push(Vec3::new(x, y, z));
                        if color_present {
                            vert_colors.push(col);
                        }
                    }
                } else if elem.name == "face" {
                    if elem.count > MAX_IMPORT_FACES {
                        return Err(format!("PLY exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    let face_has_color = elem.props.iter().any(|p| {
                        matches!(p.name.as_str(), "red" | "r" | "green" | "g" | "blue" | "b")
                    });
                    raw_faces.reserve(elem.count);
                    for _ in 0..elem.count {
                        let line = body_lines.next().ok_or("truncated ASCII PLY face data")?;
                        let mut toks = line.split_whitespace();
                        let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
                        let mut fcol = [1.0f32; 4];
                        for prop in &elem.props {
                            match prop.kind {
                                PlyPropKind::List { .. } => {
                                    let n: usize = toks
                                        .next()
                                        .ok_or("truncated ASCII PLY face count")?
                                        .parse()
                                        .map_err(|e| format!("PLY face count: {e}"))?;
                                    let is_idx = matches!(
                                        prop.name.as_str(),
                                        "vertex_indices" | "vertex_index"
                                    ) || ring.is_empty();
                                    for _ in 0..n {
                                        let tok =
                                            toks.next().ok_or("truncated ASCII PLY face index")?;
                                        if is_idx {
                                            let vi: usize = tok
                                                .parse()
                                                .map_err(|e| format!("PLY face index: {e}"))?;
                                            if vi >= raw_verts.len() {
                                                return Err(
                                                    "PLY face vertex index out of bounds".into()
                                                );
                                            }
                                            ring.push(vi);
                                        }
                                    }
                                }
                                PlyPropKind::Scalar(ty) => {
                                    let val: f64 = toks
                                        .next()
                                        .ok_or("truncated ASCII PLY face property")?
                                        .parse()
                                        .map_err(|e| format!("PLY face value: {e}"))?;
                                    match prop.name.as_str() {
                                        "red" | "r" => fcol[0] = normalize_ply_color(val, ty),
                                        "green" | "g" => fcol[1] = normalize_ply_color(val, ty),
                                        "blue" | "b" => fcol[2] = normalize_ply_color(val, ty),
                                        "alpha" | "a" => fcol[3] = normalize_ply_color(val, ty),
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if ring.len() >= 3 {
                            raw_faces.push((ring, face_has_color.then_some(fcol)));
                        }
                    }
                } else {
                    for _ in 0..elem.count {
                        body_lines.next();
                    }
                }
            }
        }
        PlyFormat::BinaryLittleEndian | PlyFormat::BinaryBigEndian => {
            let le = fmt == PlyFormat::BinaryLittleEndian;
            let body = &bytes[body_start..];
            let mut off = 0usize;

            for elem in &elements {
                if elem.name == "vertex" {
                    if elem.count > MAX_IMPORT_VERTS {
                        return Err(format!(
                            "PLY exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                        ));
                    }
                    let color_present = elem.props.iter().any(|p| {
                        matches!(p.name.as_str(), "red" | "r" | "green" | "g" | "blue" | "b")
                    });
                    has_vert_colors = color_present;
                    raw_verts.reserve(elem.count);
                    if color_present {
                        vert_colors.reserve(elem.count);
                    }
                    for _ in 0..elem.count {
                        let (mut x, mut y, mut z) = (0.0f64, 0.0f64, 0.0f64);
                        let mut col = [1.0f32; 4];
                        for prop in &elem.props {
                            match prop.kind {
                                PlyPropKind::Scalar(ty) => {
                                    let val = ty.read_bin(body, &mut off, le)?;
                                    match prop.name.as_str() {
                                        "x" => x = val,
                                        "y" => y = val,
                                        "z" => z = val,
                                        "red" | "r" => col[0] = normalize_ply_color(val, ty),
                                        "green" | "g" => col[1] = normalize_ply_color(val, ty),
                                        "blue" | "b" => col[2] = normalize_ply_color(val, ty),
                                        "alpha" | "a" => col[3] = normalize_ply_color(val, ty),
                                        _ => {}
                                    }
                                }
                                PlyPropKind::List { count, item } => {
                                    let n = count.read_bin_usize(body, &mut off, le)?;
                                    for _ in 0..n {
                                        let _ = item.read_bin(body, &mut off, le)?;
                                    }
                                }
                            }
                        }
                        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                            return Err("PLY contains non-finite vertex coordinate".into());
                        }
                        raw_verts.push(Vec3::new(x, y, z));
                        if color_present {
                            vert_colors.push(col);
                        }
                    }
                } else if elem.name == "face" {
                    if elem.count > MAX_IMPORT_FACES {
                        return Err(format!("PLY exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    let face_has_color = elem.props.iter().any(|p| {
                        matches!(p.name.as_str(), "red" | "r" | "green" | "g" | "blue" | "b")
                    });
                    raw_faces.reserve(elem.count);
                    for _ in 0..elem.count {
                        let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
                        let mut fcol = [1.0f32; 4];
                        for prop in &elem.props {
                            match prop.kind {
                                PlyPropKind::List { count, item } => {
                                    let n = count.read_bin_usize(body, &mut off, le)?;
                                    let is_idx = matches!(
                                        prop.name.as_str(),
                                        "vertex_indices" | "vertex_index"
                                    ) || ring.is_empty();
                                    for _ in 0..n {
                                        if is_idx {
                                            let vi = item.read_bin_usize(body, &mut off, le)?;
                                            if vi >= raw_verts.len() {
                                                return Err(
                                                    "PLY face vertex index out of bounds".into()
                                                );
                                            }
                                            ring.push(vi);
                                        } else {
                                            let _ = item.read_bin(body, &mut off, le)?;
                                        }
                                    }
                                }
                                PlyPropKind::Scalar(ty) => {
                                    let val = ty.read_bin(body, &mut off, le)?;
                                    match prop.name.as_str() {
                                        "red" | "r" => fcol[0] = normalize_ply_color(val, ty),
                                        "green" | "g" => fcol[1] = normalize_ply_color(val, ty),
                                        "blue" | "b" => fcol[2] = normalize_ply_color(val, ty),
                                        "alpha" | "a" => fcol[3] = normalize_ply_color(val, ty),
                                        _ => {}
                                    }
                                }
                            }
                        }
                        if ring.len() >= 3 {
                            raw_faces.push((ring, face_has_color.then_some(fcol)));
                        }
                    }
                } else {
                    for _ in 0..elem.count {
                        for prop in &elem.props {
                            match prop.kind {
                                PlyPropKind::Scalar(ty) => {
                                    let _ = ty.read_bin(body, &mut off, le)?;
                                }
                                PlyPropKind::List { count, item } => {
                                    let n = count.read_bin_usize(body, &mut off, le)?;
                                    for _ in 0..n {
                                        let _ = item.read_bin(body, &mut off, le)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if raw_faces.is_empty() {
        return Err("PLY contained no valid faces".into());
    }

    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let imported_tag = [crate::mesh::Tag::from("imported")];
    for (ring, fcol) in raw_faces {
        let mut mapped: SmallVec<[usize; 4]> = SmallVec::new();
        let mut corner_cols: Vec<[f32; 4]> = Vec::new();
        for raw_vi in ring {
            let p = raw_verts[raw_vi];
            let vi = *weld
                .entry(exact_position_key(p))
                .or_insert_with(|| mesh.add_vert(p));
            if mapped.last() != Some(&vi) {
                mapped.push(vi);
                if has_vert_colors {
                    corner_cols.push(vert_colors[raw_vi]);
                } else if let Some(c) = fcol {
                    corner_cols.push(c);
                }
            }
        }
        if mapped.len() >= 3 && mapped.first() == mapped.last() {
            mapped.pop();
            if !corner_cols.is_empty() {
                corner_cols.pop();
            }
        }
        if mapped.len() >= 3 {
            let fi = mesh.add_face_with_tags(mapped, 0, None, &imported_tag);
            if corner_cols.len() == mesh.faces[fi].verts.len() {
                mesh.faces[fi].colors = corner_cols;
            }
        }
    }
    if mesh.faces.is_empty() {
        return Err("PLY contained no valid faces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

fn collect_export_vertex_colors(mesh: &PolyMesh) -> Option<Vec<[u8; 4]>> {
    let has_vc = mesh.faces.iter().any(|f| !f.colors.is_empty());
    let default_col = Material::default().color;
    let has_custom_mat = mesh
        .materials
        .iter()
        .any(|m| (0..4).any(|i| (m.color[i] - default_col[i]).abs() > 1e-4));
    if !has_vc && !has_custom_mat {
        return None;
    }
    let mut sums = vec![[0.0f64; 4]; mesh.verts.len()];
    let mut counts = vec![0usize; mesh.verts.len()];
    for f in &mesh.faces {
        let mat_col = mesh
            .materials
            .get(usize::from(f.mat_id))
            .map(|m| m.color)
            .unwrap_or(default_col);
        for (ci, &vi) in f.verts.iter().enumerate() {
            let col = f.colors.get(ci).copied().unwrap_or(mat_col);
            for k in 0..4 {
                sums[vi][k] += f64::from(col[k]);
            }
            counts[vi] += 1;
        }
    }
    let mut out = Vec::with_capacity(mesh.verts.len());
    for (sum, count) in sums.into_iter().zip(counts) {
        if count == 0 {
            out.push([191, 199, 209, 255]);
        } else {
            let inv = 1.0 / (count as f64);
            out.push([
                ((sum[0] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((sum[1] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((sum[2] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((sum[3] * inv).clamp(0.0, 1.0) * 255.0).round() as u8,
            ]);
        }
    }
    Some(out)
}

fn collect_ply_faces(mesh: &PolyMesh) -> Vec<SmallVec<[u32; 4]>> {
    let mut faces = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() <= 255 {
            faces.push(f.verts.iter().map(|&v| v as u32).collect());
        } else {
            for [a, b, c] in mesh.triangulate_face(fi) {
                faces.push(SmallVec::from_slice(&[a as u32, b as u32, c as u32]));
            }
        }
    }
    faces
}

/// Export a `PolyMesh` to binary little-endian Stanford `.ply` bytes.
pub fn write_ply_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot export empty mesh to PLY".into());
    }
    let colors = collect_export_vertex_colors(mesh);
    let faces = collect_ply_faces(mesh);
    let mut out = Vec::with_capacity(256 + mesh.verts.len() * 16 + faces.len() * 17);
    writeln!(out, "ply").map_err(|e| e.to_string())?;
    writeln!(out, "format binary_little_endian 1.0").map_err(|e| e.to_string())?;
    writeln!(
        out,
        "comment Exported by sculta-core {}",
        env!("CARGO_PKG_VERSION")
    )
    .map_err(|e| e.to_string())?;
    writeln!(out, "element vertex {}", mesh.verts.len()).map_err(|e| e.to_string())?;
    writeln!(out, "property float x").map_err(|e| e.to_string())?;
    writeln!(out, "property float y").map_err(|e| e.to_string())?;
    writeln!(out, "property float z").map_err(|e| e.to_string())?;
    if colors.is_some() {
        writeln!(out, "property uchar red").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar green").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar blue").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar alpha").map_err(|e| e.to_string())?;
    }
    writeln!(out, "element face {}", faces.len()).map_err(|e| e.to_string())?;
    writeln!(out, "property list uchar int vertex_indices").map_err(|e| e.to_string())?;
    writeln!(out, "end_header").map_err(|e| e.to_string())?;

    for (vi, v) in mesh.verts.iter().enumerate() {
        out.extend_from_slice(&(v.x as f32).to_le_bytes());
        out.extend_from_slice(&(v.y as f32).to_le_bytes());
        out.extend_from_slice(&(v.z as f32).to_le_bytes());
        if let Some(ref cols) = colors {
            out.extend_from_slice(&cols[vi]);
        }
    }
    for ring in &faces {
        out.push(ring.len() as u8);
        for &vi in ring {
            out.extend_from_slice(&(vi as i32).to_le_bytes());
        }
    }
    Ok(out)
}

pub(crate) fn fmt_coord(v: f64) -> String {
    if v == 0.0 {
        "0.000000".to_string()
    } else if v.abs() < 1e-2 || v.abs() >= 1e7 {
        format!("{v:.9}")
    } else {
        format!("{v:.6}")
    }
}

/// Export a `PolyMesh` to ASCII Stanford `.ply` bytes.
pub fn write_ply_ascii_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot export empty mesh to PLY".into());
    }
    let colors = collect_export_vertex_colors(mesh);
    let faces = collect_ply_faces(mesh);
    let mut out = Vec::with_capacity(256 + mesh.verts.len() * 40 + faces.len() * 24);
    writeln!(out, "ply").map_err(|e| e.to_string())?;
    writeln!(out, "format ascii 1.0").map_err(|e| e.to_string())?;
    writeln!(
        out,
        "comment Exported by sculta-core {}",
        env!("CARGO_PKG_VERSION")
    )
    .map_err(|e| e.to_string())?;
    writeln!(out, "element vertex {}", mesh.verts.len()).map_err(|e| e.to_string())?;
    writeln!(out, "property float x").map_err(|e| e.to_string())?;
    writeln!(out, "property float y").map_err(|e| e.to_string())?;
    writeln!(out, "property float z").map_err(|e| e.to_string())?;
    if colors.is_some() {
        writeln!(out, "property uchar red").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar green").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar blue").map_err(|e| e.to_string())?;
        writeln!(out, "property uchar alpha").map_err(|e| e.to_string())?;
    }
    writeln!(out, "element face {}", faces.len()).map_err(|e| e.to_string())?;
    writeln!(out, "property list uchar int vertex_indices").map_err(|e| e.to_string())?;
    writeln!(out, "end_header").map_err(|e| e.to_string())?;

    for (vi, v) in mesh.verts.iter().enumerate() {
        let (x, y, z) = (fmt_coord(v.x), fmt_coord(v.y), fmt_coord(v.z));
        if let Some(ref cols) = colors {
            let [r, g, b, a] = cols[vi];
            writeln!(out, "{x} {y} {z} {r} {g} {b} {a}").map_err(|e| e.to_string())?;
        } else {
            writeln!(out, "{x} {y} {z}").map_err(|e| e.to_string())?;
        }
    }
    for ring in &faces {
        write!(out, "{}", ring.len()).map_err(|e| e.to_string())?;
        for &vi in ring {
            write!(out, " {vi}").map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

// ===========================================================================
// 5. Geomview OFF (.off) pure-Rust importer and exporter
// ===========================================================================

fn parse_off_color(tokens: &[&str]) -> Option<[f32; 4]> {
    if tokens.len() < 3 {
        return None;
    }
    let r: f64 = tokens[0].parse().ok()?;
    let g: f64 = tokens[1].parse().ok()?;
    let b: f64 = tokens[2].parse().ok()?;
    let a: f64 = tokens.get(3).and_then(|s| s.parse().ok()).unwrap_or(-1.0);
    if !r.is_finite() || !g.is_finite() || !b.is_finite() {
        return None;
    }
    let is_byte = r > 1.0 || g > 1.0 || b > 1.0 || a > 1.0;
    let scale = if is_byte { 1.0 / 255.0 } else { 1.0 };
    let alpha = if a < 0.0 || !a.is_finite() {
        1.0
    } else {
        (a * scale) as f32
    };
    Some([
        ((r * scale) as f32).clamp(0.0, 1.0),
        ((g * scale) as f32).clamp(0.0, 1.0),
        ((b * scale) as f32).clamp(0.0, 1.0),
        alpha.clamp(0.0, 1.0),
    ])
}

/// Import a Geomview `.off` mesh (`OFF`, `COFF`, `NOFF`, `CNOFF`, `STOFF`, `4OFF`).
pub fn read_off_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("OFF exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OFF invalid UTF-8: {e}"))?;
    let mut lines = text
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty());

    let first = lines.next().ok_or("OFF file is empty")?;
    let mut has_colors = false;
    let mut has_normals = false;
    let mut is_4d = false;

    let mut first_tokens = first.split_whitespace();
    let header_tok = first_tokens.next().ok_or("OFF header is empty")?;
    let count_line_tokens: Vec<&str> = if header_tok.ends_with("OFF") {
        let prefix = header_tok.strip_suffix("OFF").unwrap_or("");
        has_colors = prefix.contains('C');
        has_normals = prefix.contains('N');
        is_4d = prefix.contains('4');
        let rest: Vec<&str> = first_tokens.collect();
        if rest.len() >= 2 {
            rest
        } else {
            lines
                .next()
                .ok_or("OFF missing vertex/face count line")?
                .split_whitespace()
                .collect()
        }
    } else {
        // Headless OFF starting directly with counts
        std::iter::once(header_tok).chain(first_tokens).collect()
    };

    if count_line_tokens.len() < 2 {
        return Err("OFF count line must contain vertex and face counts".into());
    }
    let num_verts: usize = count_line_tokens[0]
        .parse()
        .map_err(|e| format!("OFF vertex count: {e}"))?;
    let num_faces: usize = count_line_tokens[1]
        .parse()
        .map_err(|e| format!("OFF face count: {e}"))?;
    if num_verts > MAX_IMPORT_VERTS {
        return Err(format!(
            "OFF exceeds max vertex budget ({MAX_IMPORT_VERTS})"
        ));
    }
    if num_faces > MAX_IMPORT_FACES {
        return Err(format!("OFF exceeds max face budget ({MAX_IMPORT_FACES})"));
    }

    let mut raw_verts = Vec::with_capacity(num_verts);
    let mut vert_colors: Vec<Option<[f32; 4]>> =
        Vec::with_capacity(if has_colors { num_verts } else { 0 });

    for _ in 0..num_verts {
        let line = lines.next().ok_or("truncated OFF vertex list")?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        let min_coords = if is_4d { 4 } else { 3 };
        if toks.len() < min_coords {
            return Err("OFF vertex line has fewer than 3 coordinates".into());
        }
        let mut x: f64 = toks[0].parse().map_err(|e| format!("OFF vertex x: {e}"))?;
        let mut y: f64 = toks[1].parse().map_err(|e| format!("OFF vertex y: {e}"))?;
        let mut z: f64 = toks[2].parse().map_err(|e| format!("OFF vertex z: {e}"))?;
        if is_4d {
            let w: f64 = toks[3].parse().map_err(|e| format!("OFF vertex w: {e}"))?;
            if w.is_finite() && w.abs() > 1e-12 {
                x /= w;
                y /= w;
                z /= w;
            }
        }
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err("OFF contains non-finite vertex coordinate".into());
        }
        raw_verts.push(Vec3::new(x, y, z));
        if has_colors {
            let mut c_off = min_coords;
            if has_normals {
                c_off += 3;
            }
            let col = toks.get(c_off..).and_then(parse_off_color);
            vert_colors.push(col);
        }
    }

    let mut mesh = PolyMesh::new();
    let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
    let imported_tag = [crate::mesh::Tag::from("imported")];
    for _ in 0..num_faces {
        let line = lines.next().ok_or("truncated OFF face list")?;
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let k: usize = toks[0]
            .parse()
            .map_err(|e| format!("OFF face vertex count: {e}"))?;
        if toks.len() < 1 + k {
            return Err("OFF face line missing vertex indices".into());
        }
        let fcol = if toks.len() >= 1 + k + 3 {
            parse_off_color(&toks[1 + k..])
        } else {
            None
        };
        let mut mapped: SmallVec<[usize; 4]> = SmallVec::new();
        let mut corner_cols: Vec<[f32; 4]> = Vec::new();
        for tok in &toks[1..1 + k] {
            let raw_vi: usize = tok.parse().map_err(|e| format!("OFF face index: {e}"))?;
            if raw_vi >= raw_verts.len() {
                return Err("OFF face vertex index out of bounds".into());
            }
            let p = raw_verts[raw_vi];
            let vi = *weld
                .entry(exact_position_key(p))
                .or_insert_with(|| mesh.add_vert(p));
            if mapped.last() != Some(&vi) {
                mapped.push(vi);
                if has_colors {
                    if let Some(c) = vert_colors[raw_vi] {
                        corner_cols.push(c);
                    }
                } else if let Some(c) = fcol {
                    corner_cols.push(c);
                }
            }
        }
        if mapped.len() >= 3 && mapped.first() == mapped.last() {
            mapped.pop();
            if !corner_cols.is_empty() {
                corner_cols.pop();
            }
        }
        if mapped.len() >= 3 {
            let fi = mesh.add_face_with_tags(mapped, 0, None, &imported_tag);
            if corner_cols.len() == mesh.faces[fi].verts.len() {
                mesh.faces[fi].colors = corner_cols;
            }
        }
    }

    if mesh.faces.is_empty() {
        return Err("OFF contained no valid faces".into());
    }
    ensure_outward_winding_if_closed(&mut mesh);
    Ok(mesh)
}

/// Export a `PolyMesh` to Geomview `.off` bytes (`COFF` when colored, `OFF` otherwise).
pub fn write_off_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot export empty mesh to OFF".into());
    }
    let colors = collect_export_vertex_colors(mesh);
    let mut out = Vec::with_capacity(64 + mesh.verts.len() * 36 + mesh.faces.len() * 24);
    if colors.is_some() {
        writeln!(out, "COFF").map_err(|e| e.to_string())?;
    } else {
        writeln!(out, "OFF").map_err(|e| e.to_string())?;
    }
    writeln!(out, "{} {} 0", mesh.verts.len(), mesh.faces.len()).map_err(|e| e.to_string())?;
    for (vi, v) in mesh.verts.iter().enumerate() {
        let (x, y, z) = (fmt_coord(v.x), fmt_coord(v.y), fmt_coord(v.z));
        if let Some(ref cols) = colors {
            let [r, g, b, a] = cols[vi];
            writeln!(out, "{x} {y} {z} {r} {g} {b} {a}").map_err(|e| e.to_string())?;
        } else {
            writeln!(out, "{x} {y} {z}").map_err(|e| e.to_string())?;
        }
    }
    for f in &mesh.faces {
        write!(out, "{}", f.verts.len()).map_err(|e| e.to_string())?;
        for &vi in &f.verts {
            write!(out, " {vi}").map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}
