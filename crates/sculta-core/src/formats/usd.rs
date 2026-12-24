//! Pure-Rust OpenUSD ASCII (`.usda`) and Apple USDZ (`.usdz`) importer & exporter.

use super::{
    ensure_outward_winding_if_closed, exact_position_key, fmt_coord, mat4_apply, mat4_det3,
    mat4_from_axis_angle, mat4_identity, mat4_mul, push_unique_name, representative_color,
    unit_from_meters, MAX_IMPORT_BYTES, MAX_IMPORT_FACES, MAX_IMPORT_VERTS,
};
use crate::codecs::{read_zip_entries, write_zip_aligned_stored};
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh};
use crate::units::Unit;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

fn usd_ident(raw: &str, used: &mut HashSet<String>) -> String {
    let mut out = String::with_capacity(raw.len().max(4));
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("Mesh");
    }
    push_unique_name(&out, used)
}

/// Export a multi-part scene to OpenUSD ASCII (`.usda`) bytes.
///
/// `yup`: when `true`, converts Z-up vertices to Y-up `(x, z, -y)` and declares `upAxis = "Y"`.
pub fn write_scene_usda_bytes_with_unit(
    parts: &[(&str, &PolyMesh)],
    unit: Unit,
    yup: bool,
) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to USDA".into());
    }

    let up_axis = if yup { "Y" } else { "Z" };
    let mpu = unit.meters_per_unit();
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "#usda 1.0");
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    defaultPrim = \"ScultaScene\"");
    let _ = writeln!(
        out,
        "    doc = \"Exported by sculta-core {}\"",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "    metersPerUnit = {mpu}");
    let _ = writeln!(out, "    upAxis = \"{up_axis}\"");
    let _ = writeln!(out, ")");
    let _ = writeln!(out);
    let _ = writeln!(out, "def Xform \"ScultaScene\"");
    let _ = writeln!(out, "{{");

    // Emit UsdPreviewSurface materials scope.
    let mut used_names = HashSet::new();
    let mut part_idents = Vec::with_capacity(non_empty.len());
    for &(name, _) in &non_empty {
        part_idents.push(usd_ident(name, &mut used_names));
    }

    let _ = writeln!(out, "    def Scope \"Materials\"");
    let _ = writeln!(out, "    {{");
    for (idx, &(_, mesh)) in non_empty.iter().enumerate() {
        let mat = mesh.materials.first().cloned().unwrap_or_else(|| {
            let col = representative_color(mesh);
            Material {
                color: col,
                ..Default::default()
            }
        });
        let r = crate::export::srgb_to_linear(mat.color[0]);
        let g = crate::export::srgb_to_linear(mat.color[1]);
        let b = crate::export::srgb_to_linear(mat.color[2]);
        let a = mat.color[3].clamp(0.0, 1.0);
        let er = crate::export::srgb_to_linear(mat.emissive[0]);
        let eg = crate::export::srgb_to_linear(mat.emissive[1]);
        let eb = crate::export::srgb_to_linear(mat.emissive[2]);
        let mat_name = format!("Mat_{idx}");
        let _ = writeln!(out, "        def Material \"{mat_name}\"");
        let _ = writeln!(out, "        {{");
        let _ = writeln!(
            out,
            "            token outputs:surface.connect = </ScultaScene/Materials/{mat_name}/Shader.outputs:surface>"
        );
        let _ = writeln!(out, "            def Shader \"Shader\"");
        let _ = writeln!(out, "            {{");
        let _ = writeln!(
            out,
            "                uniform token info:id = \"UsdPreviewSurface\""
        );
        let _ = writeln!(
            out,
            "                color3f inputs:diffuseColor = ({r:.5}, {g:.5}, {b:.5})"
        );
        let _ = writeln!(
            out,
            "                color3f inputs:emissiveColor = ({er:.5}, {eg:.5}, {eb:.5})"
        );
        let _ = writeln!(
            out,
            "                float inputs:metallic = {:.5}",
            mat.metallic.clamp(0.0, 1.0)
        );
        let _ = writeln!(
            out,
            "                float inputs:roughness = {:.5}",
            mat.roughness.clamp(0.0, 1.0)
        );
        let _ = writeln!(out, "                float inputs:opacity = {a:.5}");
        let _ = writeln!(out, "                float inputs:ior = {:.5}", mat.ior);
        let _ = writeln!(out, "                token outputs:surface");
        let _ = writeln!(out, "            }}");
        let _ = writeln!(out, "        }}");
    }
    let _ = writeln!(out, "    }}");

    for (idx, (&(_, mesh), ident)) in non_empty.iter().zip(&part_idents).enumerate() {
        let col = representative_color(mesh);
        let _ = writeln!(out, "    def Mesh \"{ident}\" (");
        let _ = writeln!(out, "        prepend apiSchemas = [\"MaterialBindingAPI\"]");
        let _ = writeln!(out, "    )");
        let _ = writeln!(out, "    {{");
        let _ = writeln!(out, "        uniform token subdivisionScheme = \"none\"");
        let _ = writeln!(
            out,
            "        rel material:binding = </ScultaScene/Materials/Mat_{idx}>"
        );
        let _ = writeln!(
            out,
            "        color3f[] primvars:displayColor = [({:.5}, {:.5}, {:.5})]",
            crate::export::srgb_to_linear(col[0]),
            crate::export::srgb_to_linear(col[1]),
            crate::export::srgb_to_linear(col[2])
        );

        let _ = write!(out, "        int[] faceVertexCounts = [");
        for (fi, f) in mesh.faces.iter().enumerate() {
            if fi > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{}", f.verts.len());
        }
        let _ = writeln!(out, "]");

        let _ = write!(out, "        int[] faceVertexIndices = [");
        let mut first = true;
        for f in &mesh.faces {
            for &vi in &f.verts {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                let _ = write!(out, "{vi}");
            }
        }
        let _ = writeln!(out, "]");

        let _ = write!(out, "        point3f[] points = [");
        for (vi, v) in mesh.verts.iter().enumerate() {
            if vi > 0 {
                out.push_str(", ");
            }
            let p = if yup { Vec3::new(v.x, v.z, -v.y) } else { *v };
            let _ = write!(
                out,
                "({}, {}, {})",
                fmt_coord(p.x),
                fmt_coord(p.y),
                fmt_coord(p.z)
            );
        }
        let _ = writeln!(out, "]");
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "}}");
    Ok(out.into_bytes())
}

/// Export a single `PolyMesh` to OpenUSD ASCII (`.usda`) bytes.
pub fn write_usda_bytes_with_unit(
    mesh: &PolyMesh,
    unit: Unit,
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_usda_bytes_with_unit(&[("mesh", mesh)], unit, yup)
}

/// Export a multi-part scene to an uncompressed 64-byte-aligned Apple `.usdz` archive.
pub fn write_scene_usdz_bytes_with_unit(
    parts: &[(&str, &PolyMesh)],
    unit: Unit,
    yup: bool,
) -> Result<Vec<u8>, String> {
    let usda = write_scene_usda_bytes_with_unit(parts, unit, yup)?;
    Ok(write_zip_aligned_stored(&[("scene.usda", &usda)], 64))
}

/// Export a single `PolyMesh` to an uncompressed 64-byte-aligned Apple `.usdz` archive.
pub fn write_usdz_bytes_with_unit(
    mesh: &PolyMesh,
    unit: Unit,
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_usdz_bytes_with_unit(&[("mesh", mesh)], unit, yup)
}

// ---------------------------------------------------------------------------
// OpenUSD ASCII (.usda) & USDZ (.usdz) importer
// ---------------------------------------------------------------------------

fn strip_usda_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut in_str = false;
    let mut escaped = false;
    let mut in_comment = false;
    for ch in src.chars() {
        if in_comment {
            if ch == '\n' {
                in_comment = false;
                out.push('\n');
            }
            continue;
        }
        if in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
        } else if ch == '#' {
            in_comment = true;
        } else {
            out.push(ch);
        }
    }
    out
}

fn find_matching_delim(s: &str, open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn parse_numbers(s: &str) -> Vec<f64> {
    s.split(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .filter(|tok| !tok.is_empty())
        .filter_map(|tok| tok.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

fn extract_bracket_attr<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    // Match `key = [...]` avoiding nested prim blocks by searching direct lines/segments.
    let mut search_from = 0usize;
    while let Some(rel) = body[search_from..].find(key) {
        let pos = search_from + rel;
        let before_ok = pos == 0
            || body.as_bytes()[pos - 1].is_ascii_whitespace()
            || matches!(body.as_bytes()[pos - 1], b':' | b';');
        let after = pos + key.len();
        if before_ok {
            let rest = &body[after..];
            let trimmed = rest.trim_start();
            if let Some(after_eq) = trimmed.strip_prefix('=') {
                let after_eq_trim = after_eq.trim_start();
                if after_eq_trim.starts_with('[') {
                    let lb = body.len() - after_eq_trim.len();
                    if let Some(rb) = find_matching_delim(body, lb, b'[', b']') {
                        return Some(&body[lb + 1..rb]);
                    }
                }
            }
        }
        search_from = after;
    }
    None
}

fn extract_paren_attr<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let mut search_from = 0usize;
    while let Some(rel) = body[search_from..].find(key) {
        let pos = search_from + rel;
        let before_ok = pos == 0
            || body.as_bytes()[pos - 1].is_ascii_whitespace()
            || matches!(body.as_bytes()[pos - 1], b':' | b';');
        let after = pos + key.len();
        if before_ok {
            let rest = body[after..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let val = after_eq.trim_start();
                if val.starts_with('(') {
                    let lp = body.len() - val.len();
                    if let Some(rp) = find_matching_delim(body, lp, b'(', b')') {
                        return Some(&body[lp + 1..rp]);
                    }
                }
            }
        }
        search_from = after;
    }
    None
}

fn extract_scalar_attr(body: &str, key: &str) -> Option<f64> {
    let mut search_from = 0usize;
    while let Some(rel) = body[search_from..].find(key) {
        let pos = search_from + rel;
        let before_ok = pos == 0
            || body.as_bytes()[pos - 1].is_ascii_whitespace()
            || matches!(body.as_bytes()[pos - 1], b':' | b';');
        let after = pos + key.len();
        if before_ok {
            let rest = body[after..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let val_tok = after_eq
                    .trim_start()
                    .split(|c: char| c.is_ascii_whitespace() || matches!(c, ';' | ',' | ')'))
                    .next()
                    .unwrap_or("");
                if let Ok(v) = val_tok.parse::<f64>() {
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
        }
        search_from = after;
    }
    None
}

fn eval_usd_xform_op(own_body: &str, op: &str) -> Option<[[f64; 4]; 4]> {
    if op == "xformOp:transform" || op.starts_with("xformOp:transform:") {
        let tx = extract_paren_attr(own_body, op)?;
        let nums = parse_numbers(tx);
        if nums.len() == 16 {
            let mut mat = [[0.0f64; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    mat[c][r] = nums[r * 4 + c];
                }
            }
            return Some(mat);
        }
    } else if op == "xformOp:translate" || op.starts_with("xformOp:translate:") {
        let t = extract_paren_attr(own_body, op)?;
        let nums = parse_numbers(t);
        if nums.len() >= 3 {
            let mut tr = mat4_identity();
            tr[0][3] = nums[0];
            tr[1][3] = nums[1];
            tr[2][3] = nums[2];
            return Some(tr);
        }
    } else if op == "xformOp:rotateXYZ" || op.starts_with("xformOp:rotateXYZ:") {
        let r = extract_paren_attr(own_body, op)?;
        let nums = parse_numbers(r);
        if nums.len() >= 3 {
            let rx = mat4_from_axis_angle(Vec3::X, nums[0].to_radians());
            let ry = mat4_from_axis_angle(Vec3::Y, nums[1].to_radians());
            let rz = mat4_from_axis_angle(Vec3::Z, nums[2].to_radians());
            return Some(mat4_mul(rz, mat4_mul(ry, rx)));
        }
    } else if op == "xformOp:rotateX" || op.starts_with("xformOp:rotateX:") {
        let deg = extract_scalar_attr(own_body, op)?;
        return Some(mat4_from_axis_angle(Vec3::X, deg.to_radians()));
    } else if op == "xformOp:rotateY" || op.starts_with("xformOp:rotateY:") {
        let deg = extract_scalar_attr(own_body, op)?;
        return Some(mat4_from_axis_angle(Vec3::Y, deg.to_radians()));
    } else if op == "xformOp:rotateZ" || op.starts_with("xformOp:rotateZ:") {
        let deg = extract_scalar_attr(own_body, op)?;
        return Some(mat4_from_axis_angle(Vec3::Z, deg.to_radians()));
    } else if op == "xformOp:scale" || op.starts_with("xformOp:scale:") {
        let s = extract_paren_attr(own_body, op)?;
        let nums = parse_numbers(s);
        if nums.len() >= 3 {
            let mut sc = mat4_identity();
            sc[0][0] = nums[0];
            sc[1][1] = nums[1];
            sc[2][2] = nums[2];
            return Some(sc);
        }
    }
    None
}

fn parse_prim_local_xform(own_body: &str) -> [[f64; 4]; 4] {
    if let Some(order_str) = extract_bracket_attr(own_body, "xformOpOrder") {
        let mut m = mat4_identity();
        let mut cursor = order_str;
        while let Some(q1) = cursor.find('"') {
            let rest = &cursor[q1 + 1..];
            let Some(q2) = rest.find('"') else { break };
            let op = rest[..q2].trim();
            if let Some(op_mat) = eval_usd_xform_op(own_body, op) {
                m = mat4_mul(m, op_mat);
            }
            cursor = &rest[q2 + 1..];
        }
        return m;
    }

    if let Some(mat) = eval_usd_xform_op(own_body, "xformOp:transform") {
        return mat;
    }
    let mut m = mat4_identity();
    for op in [
        "xformOp:translate",
        "xformOp:rotateXYZ",
        "xformOp:rotateZ",
        "xformOp:rotateY",
        "xformOp:rotateX",
        "xformOp:scale",
    ] {
        if let Some(op_mat) = eval_usd_xform_op(own_body, op) {
            m = mat4_mul(m, op_mat);
        }
    }
    m
}

fn split_own_and_children(body: &str) -> (String, Vec<(&str, &str, &str)>) {
    let mut own_text = String::new();
    let mut children: Vec<(&str, &str, &str)> = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let is_kw = (body[i..].starts_with("def ") || body[i..].starts_with("over "))
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b';');
        if is_kw {
            if let Some(brace_rel) = body[i..].find('{') {
                let brace_pos = i + brace_rel;
                if let Some(close_pos) = find_matching_delim(body, brace_pos, b'{', b'}') {
                    let header = body[i..brace_pos].trim();
                    let child_body = &body[brace_pos + 1..close_pos];
                    let mut kind = "";
                    let mut name = "";
                    if let Some(q1) = header.find('"') {
                        if let Some(q2) = header[q1 + 1..].find('"') {
                            name = &header[q1 + 1..q1 + 1 + q2];
                        }
                        let before_q = header[..q1].trim();
                        let mut toks = before_q.split_whitespace();
                        let _ = toks.next(); // def / over
                        if let Some(t) = toks.next() {
                            kind = t;
                        }
                    }
                    children.push((kind, name, child_body));
                    i = close_pos + 1;
                    continue;
                }
            }
        }
        let ch = body[i..].chars().next().unwrap_or(' ');
        own_text.push(ch);
        i += ch.len_utf8();
    }
    (own_text, children)
}

struct UsdParseCtx {
    is_yup: bool,
    parts: Vec<(String, PolyMesh)>,
    used_names: HashSet<String>,
    total_faces: usize,
}

fn parse_usda_block(
    body: &str,
    parent_xf: [[f64; 4]; 4],
    depth: usize,
    ctx: &mut UsdParseCtx,
) -> Result<(), String> {
    if depth > 64 {
        return Err("USDA prim hierarchy exceeds max nesting depth".into());
    }
    // Separate direct statements from child `def` / `over` blocks so parent attributes don't match children.
    let (own_text, children) = split_own_and_children(body);

    let local_xf = parse_prim_local_xform(&own_text);
    let world_xf = mat4_mul(parent_xf, local_xf);

    for (kind, name, child_body) in children {
        if kind == "Mesh" {
            let (mesh_own, _) = split_own_and_children(child_body);
            let child_xf = mat4_mul(world_xf, parse_prim_local_xform(&mesh_own));
            let pts_str = extract_bracket_attr(&mesh_own, "points");
            let counts_str = extract_bracket_attr(&mesh_own, "faceVertexCounts");
            let indices_str = extract_bracket_attr(&mesh_own, "faceVertexIndices");
            if let (Some(ps), Some(cs), Some(is)) = (pts_str, counts_str, indices_str) {
                let pnums = parse_numbers(ps);
                let cnums = parse_numbers(cs);
                let inums = parse_numbers(is);
                if pnums.len() / 3 > MAX_IMPORT_VERTS {
                    return Err(format!(
                        "USDA exceeds max vertex budget ({MAX_IMPORT_VERTS})"
                    ));
                }
                let flip = mat4_det3(&child_xf) < 0.0;
                let mut raw_pts = Vec::with_capacity(pnums.len() / 3);
                for chunk in pnums.chunks_exact(3) {
                    let wp = mat4_apply(&child_xf, Vec3::new(chunk[0], chunk[1], chunk[2]));
                    let zp = if ctx.is_yup {
                        Vec3::new(wp.x, -wp.z, wp.y)
                    } else {
                        wp
                    };
                    raw_pts.push(zp);
                }

                let mut mesh = PolyMesh::new();
                if let Some(dcol) = extract_bracket_attr(&mesh_own, "primvars:displayColor") {
                    let cvals = parse_numbers(dcol);
                    if cvals.len() >= 3 {
                        let alpha = extract_bracket_attr(&mesh_own, "primvars:displayOpacity")
                            .and_then(|s| parse_numbers(s).first().copied())
                            .map(|v| (v as f32).clamp(0.0, 1.0))
                            .unwrap_or(1.0);
                        mesh.materials.push(Material {
                            name: if name.is_empty() {
                                "usd_mat".to_string()
                            } else {
                                name.to_string()
                            },
                            color: crate::export::linear_rgba_to_srgb([
                                cvals[0] as f32,
                                cvals[1] as f32,
                                cvals[2] as f32,
                                alpha,
                            ]),
                            ..Default::default()
                        });
                    }
                }
                let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();
                let imported_tag = [crate::mesh::Tag::from("imported")];
                let mut cursor = 0usize;
                for &cf in &cnums {
                    if cf < 3.0 {
                        cursor = cursor.saturating_add(cf.max(0.0) as usize);
                        continue;
                    }
                    let cnt = cf as usize;
                    if cursor + cnt > inums.len() {
                        return Err("USDA faceVertexIndices truncated".into());
                    }
                    if ctx.total_faces >= MAX_IMPORT_FACES {
                        return Err(format!("USDA exceeds max face budget ({MAX_IMPORT_FACES})"));
                    }
                    let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
                    for &idx_f in &inums[cursor..cursor + cnt] {
                        if idx_f < 0.0 {
                            return Err("USDA negative face vertex index".into());
                        }
                        let raw_vi = idx_f as usize;
                        let Some(&p) = raw_pts.get(raw_vi) else {
                            return Err("USDA face vertex index out of bounds".into());
                        };
                        let vi = *weld
                            .entry(exact_position_key(p))
                            .or_insert_with(|| mesh.add_vert(p));
                        if ring.last() != Some(&vi) {
                            ring.push(vi);
                        }
                    }
                    cursor += cnt;
                    if ring.len() >= 3 && ring.first() == ring.last() {
                        ring.pop();
                    }
                    if flip {
                        ring.reverse();
                    }
                    if ring.len() >= 3 {
                        mesh.add_face_with_tags(ring, 0, None, &imported_tag);
                        ctx.total_faces += 1;
                    }
                }
                if !mesh.faces.is_empty() {
                    ensure_outward_winding_if_closed(&mut mesh);
                    let unique = push_unique_name(name, &mut ctx.used_names);
                    ctx.parts.push((unique, mesh));
                }
            }
            // Recurse into any nested child prims, inheriting this Mesh's transform without re-applying it.
            let (_, mesh_children) = split_own_and_children(child_body);
            for (ckind, cname, cbody) in mesh_children {
                if !matches!(ckind, "Material" | "Shader") {
                    if ckind == "Mesh" {
                        let wrapped = format!("def Mesh \"{cname}\" {{ {cbody} }}");
                        parse_usda_block(&wrapped, child_xf, depth + 1, ctx)?;
                    } else {
                        parse_usda_block(cbody, child_xf, depth + 1, ctx)?;
                    }
                }
            }
        } else if !matches!(kind, "Material" | "Shader") {
            parse_usda_block(child_body, world_xf, depth + 1, ctx)?;
        }
    }
    Ok(())
}

/// Import an OpenUSD ASCII (`.usda`) file as `(declared_unit, is_yup, Vec<(part_name, PolyMesh)>)`.
///
/// Returned geometry is normalized to Sculta's Z-up convention in the file's declared unit.
pub fn read_usda_parts(bytes: &[u8]) -> Result<(Unit, bool, super::NamedParts), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("USDA exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let raw = std::str::from_utf8(bytes).map_err(|e| format!("USDA invalid UTF-8: {e}"))?;
    let trimmed = raw.trim_start_matches('\u{FEFF}').trim_start();
    if !trimmed.starts_with("#usda") {
        return Err("USDA file must start with '#usda'".into());
    }
    let clean = strip_usda_comments(trimmed);

    // Parse layer metadata header `(...)` before first `def` if present.
    let mut unit = Unit::Centimeter; // OpenUSD default metersPerUnit = 0.01 (cm)
    let mut is_yup = true; // OpenUSD default upAxis = "Y"
    let first_def = clean.find("def ").unwrap_or(clean.len());
    if let Some(lp) = clean[..first_def].find('(') {
        if let Some(rp) = find_matching_delim(&clean, lp, b'(', b')') {
            let meta = &clean[lp + 1..rp];
            if let Some(pos) = meta.find("metersPerUnit") {
                if let Some(eq) = meta[pos..].find('=') {
                    let nums = parse_numbers(&meta[pos + eq + 1..]);
                    if let Some(&mpu) = nums.first() {
                        if mpu > 0.0 {
                            unit = unit_from_meters(mpu);
                        }
                    }
                }
            }
            if let Some(pos) = meta.find("upAxis") {
                if let Some(q1) = meta[pos..].find('"') {
                    let rest = &meta[pos + q1 + 1..];
                    if let Some(q2) = rest.find('"') {
                        is_yup = !rest[..q2].eq_ignore_ascii_case("Z");
                    }
                }
            }
        }
    }

    let mut ctx = UsdParseCtx {
        is_yup,
        parts: Vec::new(),
        used_names: HashSet::new(),
        total_faces: 0,
    };
    parse_usda_block(&clean, mat4_identity(), 0, &mut ctx)?;
    if ctx.parts.is_empty() {
        return Err("USDA contained no valid Mesh prims".into());
    }
    Ok((unit, is_yup, ctx.parts))
}

/// Import an OpenUSD ASCII (`.usda`) file merged into a single `PolyMesh`.
pub fn read_usda_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let (_, _, parts) = read_usda_parts(bytes)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "USDA contained no valid Mesh prims".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}

/// Import an Apple `.usdz` archive containing a `.usda` layer.
pub fn read_usdz_parts(bytes: &[u8]) -> Result<(Unit, bool, super::NamedParts), String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("USDZ exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let entries = read_zip_entries(bytes, MAX_IMPORT_BYTES.saturating_mul(2))?;
    if let Some((_, data)) = entries
        .iter()
        .find(|(n, _)| n.to_ascii_lowercase().ends_with(".usda"))
    {
        return read_usda_parts(data);
    }
    if entries.iter().any(|(n, _)| {
        n.to_ascii_lowercase().ends_with(".usdc") || n.to_ascii_lowercase().ends_with(".usd")
    }) {
        return Err(
            "USDZ contains a binary Crate (.usdc) layer; convert it to ASCII first with `usdcat in.usdz -o out.usda`"
                .into(),
        );
    }
    Err("USDZ archive does not contain a .usda layer".into())
}

/// Import an Apple `.usdz` archive merged into a single `PolyMesh`.
pub fn read_usdz_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let (_, _, parts) = read_usdz_parts(bytes)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "USDZ contained no valid Mesh prims".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}
