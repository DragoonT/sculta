//! Pure-Rust VRML 2.0 / VRML97 (`.wrl`) importer & exporter.

use super::{
    ensure_outward_winding_if_closed, exact_position_key, fmt_coord, mat4_apply, mat4_det3,
    mat4_from_axis_angle, mat4_identity, mat4_mul, push_unique_name, representative_color,
    MAX_IMPORT_BYTES, MAX_IMPORT_FACES, MAX_IMPORT_VERTS,
};
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Export a multi-part scene to VRML 2.0 (`.wrl`) bytes.
pub fn write_scene_wrl_bytes(parts: &[(&str, &PolyMesh)], yup: bool) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to VRML".into());
    }
    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "#VRML V2.0 utf8");
    let _ = writeln!(
        out,
        "# Exported by sculta-core {}",
        env!("CARGO_PKG_VERSION")
    );

    let mut used = HashSet::new();
    for &(name, mesh) in &non_empty {
        let mut clean = String::new();
        for (i, ch) in name.chars().enumerate() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                if i == 0 && ch.is_ascii_digit() {
                    clean.push('_');
                }
                clean.push(ch);
            } else {
                clean.push('_');
            }
        }
        let def_name = push_unique_name(&clean, &mut used);
        let col = representative_color(mesh);
        let _ = writeln!(out, "DEF {def_name} Shape {{");
        let _ = writeln!(out, "  appearance Appearance {{");
        let _ = writeln!(
            out,
            "    material Material {{ diffuseColor {:.5} {:.5} {:.5} transparency {:.5} }}",
            col[0],
            col[1],
            col[2],
            (1.0 - col[3]).clamp(0.0, 1.0)
        );
        let _ = writeln!(out, "  }}");
        let _ = writeln!(out, "  geometry IndexedFaceSet {{");
        let _ = writeln!(out, "    solid TRUE");
        let _ = writeln!(out, "    coord Coordinate {{");
        let _ = write!(out, "      point [ ");
        for (vi, v) in mesh.verts.iter().enumerate() {
            if vi > 0 {
                out.push_str(", ");
            }
            let p = if yup { Vec3::new(v.x, v.z, -v.y) } else { *v };
            let _ = write!(
                out,
                "{} {} {}",
                fmt_coord(p.x),
                fmt_coord(p.y),
                fmt_coord(p.z)
            );
        }
        let _ = writeln!(out, " ]");
        let _ = writeln!(out, "    }}");
        let _ = write!(out, "    coordIndex [ ");
        let mut first = true;
        for f in &mesh.faces {
            for &vi in &f.verts {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                let _ = write!(out, "{vi}");
            }
            out.push_str(", -1");
        }
        let _ = writeln!(out, " ]");
        let _ = writeln!(out, "  }}");
        let _ = writeln!(out, "}}");
    }

    Ok(out.into_bytes())
}

/// Export a single `PolyMesh` to VRML 2.0 (`.wrl`) bytes.
pub fn write_wrl_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_scene_wrl_bytes(&[("mesh", mesh)], yup)
}

// ---------------------------------------------------------------------------
// VRML 2.0 / VRML97 lexer & recursive-descent geometry parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum WrlTok {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Word(String),
}

fn tokenize_wrl(src: &str) -> Vec<WrlTok> {
    let mut toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            toks.push(WrlTok::Word(src[start..i].to_string()));
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        match b {
            b'{' => {
                toks.push(WrlTok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(WrlTok::RBrace);
                i += 1;
            }
            b'[' => {
                toks.push(WrlTok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(WrlTok::RBracket);
                i += 1;
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(bytes[i], b'{' | b'}' | b'[' | b']' | b',' | b'#' | b'"')
                {
                    i += 1;
                }
                toks.push(WrlTok::Word(src[start..i].to_string()));
            }
        }
    }
    toks
}

struct WrlParser {
    toks: Vec<WrlTok>,
    pos: usize,
    convert_yup: bool,
    parts: Vec<(String, PolyMesh)>,
    used: HashSet<String>,
    total_faces: usize,
}

impl WrlParser {
    fn peek(&self) -> Option<&WrlTok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<WrlTok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn next_f64(&mut self) -> Option<f64> {
        match self.peek() {
            Some(WrlTok::Word(w)) => {
                let v = w.parse::<f64>().ok().filter(|x| x.is_finite())?;
                self.pos += 1;
                Some(v)
            }
            _ => None,
        }
    }

    fn skip_balanced(&mut self, open: WrlTok, close: WrlTok) {
        if self.peek() != Some(&open) {
            return;
        }
        self.pos += 1;
        let mut depth = 1usize;
        while let Some(tok) = self.next() {
            if tok == open {
                depth += 1;
            } else if tok == close {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
    }

    fn parse_f64_array(&mut self) -> Vec<f64> {
        let mut out = Vec::new();
        if self.peek() == Some(&WrlTok::LBracket) {
            self.pos += 1;
            while let Some(tok) = self.peek() {
                if tok == &WrlTok::RBracket {
                    self.pos += 1;
                    break;
                }
                if let WrlTok::Word(w) = tok {
                    if let Ok(v) = w.parse::<f64>() {
                        if v.is_finite() {
                            out.push(v);
                        }
                    }
                }
                self.pos += 1;
            }
        }
        out
    }

    fn parse_isize_array(&mut self) -> Vec<isize> {
        let mut out = Vec::new();
        if self.peek() == Some(&WrlTok::LBracket) {
            self.pos += 1;
            while let Some(tok) = self.peek() {
                if tok == &WrlTok::RBracket {
                    self.pos += 1;
                    break;
                }
                if let WrlTok::Word(w) = tok {
                    if let Ok(v) = w.parse::<isize>() {
                        out.push(v);
                    }
                }
                self.pos += 1;
            }
        }
        out
    }

    fn parse_nodes(&mut self, xf: [[f64; 4]; 4], depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("VRML scene exceeds max nesting depth".into());
        }
        let mut pending_def: Option<String> = None;
        while let Some(tok) = self.next() {
            match tok {
                WrlTok::RBrace | WrlTok::RBracket => break,
                WrlTok::LBrace => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBrace, WrlTok::RBrace);
                }
                WrlTok::LBracket => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBracket, WrlTok::RBracket);
                }
                WrlTok::Word(w) => match w.as_str() {
                    "DEF" => {
                        if let Some(WrlTok::Word(name)) = self.next() {
                            pending_def = Some(name);
                        }
                    }
                    "Transform" => {
                        let _ = pending_def.take();
                        if self.peek() == Some(&WrlTok::LBrace) {
                            self.parse_transform(xf, depth + 1)?;
                        }
                    }
                    "Group" => {
                        let _ = pending_def.take();
                        if self.peek() == Some(&WrlTok::LBrace) {
                            self.parse_transform(xf, depth + 1)?;
                        }
                    }
                    "Shape" => {
                        let name = pending_def.take().unwrap_or_else(|| "shape".into());
                        if self.peek() == Some(&WrlTok::LBrace) {
                            self.parse_shape(&name, xf)?;
                        }
                    }
                    "IndexedFaceSet" => {
                        let name = pending_def.take().unwrap_or_else(|| "mesh".into());
                        if self.peek() == Some(&WrlTok::LBrace) {
                            self.parse_ifs(&name, xf, None)?;
                        }
                    }
                    _ => {
                        pending_def = None;
                    }
                },
            }
        }
        Ok(())
    }

    fn parse_transform(&mut self, parent_xf: [[f64; 4]; 4], depth: usize) -> Result<(), String> {
        self.pos += 1; // '{'
        let mut trans = [0.0f64; 3];
        let mut rot = [0.0f64, 0.0, 1.0, 0.0];
        let mut scale = [1.0f64; 3];
        let mut child_starts: Vec<usize> = Vec::new();

        while let Some(tok) = self.next() {
            match tok {
                WrlTok::RBrace => break,
                WrlTok::Word(w) => match w.as_str() {
                    "translation" => {
                        if let (Some(x), Some(y), Some(z)) =
                            (self.next_f64(), self.next_f64(), self.next_f64())
                        {
                            trans = [x, y, z];
                        }
                    }
                    "rotation" => {
                        if let (Some(x), Some(y), Some(z), Some(a)) = (
                            self.next_f64(),
                            self.next_f64(),
                            self.next_f64(),
                            self.next_f64(),
                        ) {
                            rot = [x, y, z, a];
                        }
                    }
                    "scale" => {
                        if let (Some(x), Some(y), Some(z)) =
                            (self.next_f64(), self.next_f64(), self.next_f64())
                        {
                            scale = [x, y, z];
                        }
                    }
                    "children" => {
                        if self.peek() == Some(&WrlTok::LBracket) {
                            child_starts.push(self.pos + 1);
                            self.skip_balanced(WrlTok::LBracket, WrlTok::RBracket);
                        } else if matches!(self.peek(), Some(WrlTok::Word(_))) {
                            // Single unbracketed child node: `children Shape { ... }` or `children DEF X Shape { ... }`
                            child_starts.push(self.pos);
                            // Advance past optional `DEF <name>` + node type + `{ ... }`
                            if matches!(self.peek(), Some(WrlTok::Word(s)) if s == "DEF") {
                                self.pos += 2;
                            }
                            if matches!(self.peek(), Some(WrlTok::Word(_))) {
                                self.pos += 1;
                            }
                            if self.peek() == Some(&WrlTok::LBrace) {
                                self.skip_balanced(WrlTok::LBrace, WrlTok::RBrace);
                            }
                        }
                    }
                    _ => {}
                },
                WrlTok::LBrace => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBrace, WrlTok::RBrace);
                }
                WrlTok::LBracket => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBracket, WrlTok::RBracket);
                }
                WrlTok::RBracket => {}
            }
        }
        let end_pos = self.pos;

        let mut tr = mat4_identity();
        tr[0][3] = trans[0];
        tr[1][3] = trans[1];
        tr[2][3] = trans[2];
        let rmat = mat4_from_axis_angle(Vec3::new(rot[0], rot[1], rot[2]), rot[3]);
        let mut sc = mat4_identity();
        sc[0][0] = scale[0];
        sc[1][1] = scale[1];
        sc[2][2] = scale[2];
        let world_xf = mat4_mul(parent_xf, mat4_mul(tr, mat4_mul(rmat, sc)));

        for start in child_starts {
            self.pos = start;
            self.parse_nodes(world_xf, depth + 1)?;
        }
        self.pos = end_pos;
        Ok(())
    }

    fn parse_shape(&mut self, name: &str, xf: [[f64; 4]; 4]) -> Result<(), String> {
        self.pos += 1; // '{'
        let mut color: Option<[f32; 4]> = None;
        let mut ifs_pos: Option<usize> = None;
        let mut depth = 1usize;

        while let Some(tok) = self.next() {
            match tok {
                WrlTok::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                WrlTok::Word(w) => match w.as_str() {
                    "Material" if self.peek() == Some(&WrlTok::LBrace) => {
                        self.pos += 1;
                        let mut c = [0.75f32, 0.78, 0.82, 1.0];
                        let mut got = false;
                        while let Some(mt) = self.next() {
                            match mt {
                                WrlTok::RBrace => break,
                                WrlTok::Word(kw) if kw == "diffuseColor" => {
                                    if let (Some(r), Some(g), Some(b)) =
                                        (self.next_f64(), self.next_f64(), self.next_f64())
                                    {
                                        c[0] = (r as f32).clamp(0.0, 1.0);
                                        c[1] = (g as f32).clamp(0.0, 1.0);
                                        c[2] = (b as f32).clamp(0.0, 1.0);
                                        got = true;
                                    }
                                }
                                WrlTok::Word(kw) if kw == "transparency" => {
                                    if let Some(t) = self.next_f64() {
                                        c[3] = (1.0 - t as f32).clamp(0.0, 1.0);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if got {
                            color = Some(c);
                        }
                    }
                    "IndexedFaceSet" if self.peek() == Some(&WrlTok::LBrace) => {
                        ifs_pos = Some(self.pos);
                        self.skip_balanced(WrlTok::LBrace, WrlTok::RBrace);
                    }
                    _ => {}
                },
                WrlTok::LBrace => {
                    // Enter Appearance (or other nested node) transparently while tracking brace depth.
                    depth += 1;
                }
                WrlTok::LBracket => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBracket, WrlTok::RBracket);
                }
                WrlTok::RBracket => {}
            }
        }
        let end_pos = self.pos;
        if let Some(pos) = ifs_pos {
            self.pos = pos;
            self.parse_ifs(name, xf, color)?;
        }
        self.pos = end_pos;
        Ok(())
    }

    fn parse_ifs(
        &mut self,
        name: &str,
        xf: [[f64; 4]; 4],
        color: Option<[f32; 4]>,
    ) -> Result<(), String> {
        self.pos += 1; // '{'
        let mut pts: Vec<Vec3> = Vec::new();
        let mut coord_idx: Vec<isize> = Vec::new();
        let mut depth = 1usize;

        while let Some(tok) = self.next() {
            match tok {
                WrlTok::LBrace => depth += 1,
                WrlTok::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                WrlTok::Word(w) => match w.as_str() {
                    "point" => {
                        let nums = self.parse_f64_array();
                        if nums.len() / 3 > MAX_IMPORT_VERTS {
                            return Err(format!(
                                "VRML exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                            ));
                        }
                        pts = nums
                            .chunks_exact(3)
                            .map(|c| Vec3::new(c[0], c[1], c[2]))
                            .collect();
                    }
                    "coordIndex" => {
                        coord_idx = self.parse_isize_array();
                    }
                    _ => {}
                },
                WrlTok::LBracket => {
                    self.pos -= 1;
                    self.skip_balanced(WrlTok::LBracket, WrlTok::RBracket);
                }
                WrlTok::RBracket => {}
            }
        }

        if pts.is_empty() || coord_idx.is_empty() {
            return Ok(());
        }
        let flip = mat4_det3(&xf) < 0.0;
        let mut mesh = PolyMesh::new();
        if let Some(rgba) = color {
            mesh.materials.push(Material {
                name: name.to_string(),
                color: rgba,
                ..Default::default()
            });
        }
        let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
        let imported_tag = [crate::mesh::Tag::from("imported")];
        let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
        for idx in coord_idx.into_iter().chain(std::iter::once(-1)) {
            if idx < 0 {
                if ring.len() >= 3 {
                    if self.total_faces >= MAX_IMPORT_FACES {
                        return Err(format!("VRML exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    if ring.first() == ring.last() {
                        ring.pop();
                    }
                    if flip {
                        ring.reverse();
                    }
                    if ring.len() >= 3 {
                        mesh.add_face_with_tags(std::mem::take(&mut ring), 0, None, &imported_tag);
                        self.total_faces += 1;
                    }
                }
                ring.clear();
            } else {
                let Some(&p0) = pts.get(idx as usize) else {
                    return Err("VRML coordIndex out of bounds".into());
                };
                let wp = mat4_apply(&xf, p0);
                let zp = if self.convert_yup {
                    Vec3::new(wp.x, -wp.z, wp.y)
                } else {
                    wp
                };
                let vi = *weld
                    .entry(exact_position_key(zp))
                    .or_insert_with(|| mesh.add_vert(zp));
                if ring.last() != Some(&vi) {
                    ring.push(vi);
                }
            }
        }
        if !mesh.faces.is_empty() {
            ensure_outward_winding_if_closed(&mut mesh);
            let unique = push_unique_name(name, &mut self.used);
            self.parts.push((unique, mesh));
        }
        Ok(())
    }
}

/// Import a VRML 2.0 (`.wrl`) file as named parts.
pub fn read_wrl_parts(bytes: &[u8], convert_yup: bool) -> Result<Vec<(String, PolyMesh)>, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("VRML exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("VRML invalid UTF-8: {e}"))?;
    let mut parser = WrlParser {
        toks: tokenize_wrl(text),
        pos: 0,
        convert_yup,
        parts: Vec::new(),
        used: HashSet::new(),
        total_faces: 0,
    };
    parser.parse_nodes(mat4_identity(), 0)?;
    if parser.parts.is_empty() {
        return Err("VRML contained no valid IndexedFaceSet geometry".into());
    }
    Ok(parser.parts)
}

/// Import a VRML 2.0 (`.wrl`) file merged into a single `PolyMesh`.
pub fn read_wrl_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let parts = read_wrl_parts(bytes, true)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "VRML contained no valid geometry".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}
