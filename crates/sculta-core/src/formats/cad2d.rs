//! Pure-Rust 2D ↔ 3D CAD codecs and ASCII STL writer:
//! - ASCII `.stl` writer (`write_stl_ascii_bytes`)
//! - 3D `.dxf` (`3DFACE`) writer (`write_dxf_mesh_bytes`)
//! - 3D → 2D cross-section slicer to `.dxf` (`LWPOLYLINE`) and `.svg` cut paths
//! - 2D `.dxf` (`LINE`, `LWPOLYLINE`, `POLYLINE`, `CIRCLE`, `ARC`) → 3D watertight extrude
//! - 2D `.svg` (`<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, `<polyline>`, `<path>`) → 3D watertight extrude

use super::{fmt_coord, scan_xml_events, XmlEvent, MAX_IMPORT_BYTES};
use crate::curves::make_extrude_2d_with_holes;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::primitives::make_extrude_2d;
use std::f64::consts::PI;
use std::fmt::Write;

// ===========================================================================
// 1. ASCII STL writer
// ===========================================================================

/// Export a `PolyMesh` to standard ASCII `.stl` bytes.
pub fn write_stl_ascii_bytes(mesh: &PolyMesh, name: &str) -> Result<Vec<u8>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot export empty mesh to ASCII STL".into());
    }
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let solid_name = if clean.is_empty() { "sculta" } else { &clean };
    let mut out = String::with_capacity(mesh.faces.len() * 200 + 64);
    let _ = writeln!(out, "solid {solid_name}");
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi);
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let a = mesh.verts[ia];
            let b = mesh.verts[ib];
            let c = mesh.verts[ic];
            let _ = writeln!(out, "  facet normal {:.6} {:.6} {:.6}", n.x, n.y, n.z);
            let _ = writeln!(out, "    outer loop");
            let _ = writeln!(
                out,
                "      vertex {} {} {}",
                fmt_coord(a.x),
                fmt_coord(a.y),
                fmt_coord(a.z)
            );
            let _ = writeln!(
                out,
                "      vertex {} {} {}",
                fmt_coord(b.x),
                fmt_coord(b.y),
                fmt_coord(b.z)
            );
            let _ = writeln!(
                out,
                "      vertex {} {} {}",
                fmt_coord(c.x),
                fmt_coord(c.y),
                fmt_coord(c.z)
            );
            let _ = writeln!(out, "    endloop");
            let _ = writeln!(out, "  endfacet");
        }
    }
    let _ = writeln!(out, "endsolid {solid_name}");
    Ok(out.into_bytes())
}

// ===========================================================================
// 2. 3D DXF (3DFACE) and 3D -> 2D Cross-Section DXF / SVG
// ===========================================================================

/// Export a multi-part 3D scene to ASCII R12 `.dxf` using `3DFACE` entities (one layer per part).
pub fn write_dxf_mesh_bytes(parts: &[(&str, &PolyMesh)]) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to DXF".into());
    }
    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC"
    );
    let _ = writeln!(out, "0\nSECTION\n2\nENTITIES");
    for &(name, mesh) in &non_empty {
        let layer: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let layer = if layer.is_empty() { "0" } else { &layer };
        for fi in 0..mesh.faces.len() {
            let f = &mesh.faces[fi];
            if f.verts.len() == 4 {
                let p = [
                    mesh.verts[f.verts[0]],
                    mesh.verts[f.verts[1]],
                    mesh.verts[f.verts[2]],
                    mesh.verts[f.verts[3]],
                ];
                emit_dxf_3dface(&mut out, layer, p);
            } else {
                for [ia, ib, ic] in mesh.triangulate_face(fi) {
                    let a = mesh.verts[ia];
                    let b = mesh.verts[ib];
                    let c = mesh.verts[ic];
                    emit_dxf_3dface(&mut out, layer, [a, b, c, c]);
                }
            }
        }
    }
    let _ = writeln!(out, "0\nENDSEC\n0\nEOF");
    Ok(out.into_bytes())
}

fn emit_dxf_3dface(out: &mut String, layer: &str, p: [Vec3; 4]) {
    let _ = writeln!(out, "0\n3DFACE\n8\n{layer}");
    for (idx, v) in p.iter().enumerate() {
        let _ = writeln!(
            out,
            "{}\n{}\n{}\n{}\n{}\n{}",
            10 + idx,
            fmt_coord(v.x),
            20 + idx,
            fmt_coord(v.y),
            30 + idx,
            fmt_coord(v.z)
        );
    }
}

/// Extract ordered closed 2D cross-section loops at elevation `Z = z` from `mesh`.
fn extract_section_loops(mesh: &PolyMesh, z: f64) -> Vec<Vec<(f64, f64)>> {
    let mesh_bb = mesh.aabb();
    let mesh_scale = if mesh_bb.is_valid() {
        (mesh_bb.max.x - mesh_bb.min.x)
            .hypot(mesh_bb.max.y - mesh_bb.min.y)
            .max(1e-12)
    } else {
        1.0
    };
    let min_seg_len = (mesh_scale * 1e-9).max(f64::EPSILON * 1e3);
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts = [(0.0, 0.0); 2];
            let mut k = 0usize;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 && (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1) > min_seg_len {
                let n = (v[1] - v[0]).cross(v[2] - v[0]);
                let dx = pts[1].0 - pts[0].0;
                let dy = pts[1].1 - pts[0].1;
                let oriented = if dy * n.x - dx * n.y >= 0.0 {
                    (pts[0], pts[1])
                } else {
                    (pts[1], pts[0])
                };
                for &(x, y) in &[oriented.0, oriented.1] {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
                segs.push(oriented);
            }
        }
    }

    if segs.is_empty() {
        return Vec::new();
    }
    let diag = (max_x - min_x).hypot(max_y - min_y).max(mesh_scale);
    let min_len = segs
        .iter()
        .map(|&(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .fold(f64::INFINITY, f64::min);
    let close_tol = (diag * 1e-5).min(min_len * 0.25).max(diag * 1e-9);
    let tol2 = close_tol * close_tol;
    let match_tol = (diag * 1e-4).max(close_tol * 4.0);
    let match_tol2 = match_tol * match_tol;

    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut pts = vec![segs[start].0, segs[start].1];
        let origin = segs[start].0;
        let mut cur = segs[start].1;
        for _ in 0..segs.len() {
            if pts.len() >= 3 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                pts.pop(); // close back to origin without duplicating endpoint
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = match_tol2;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
                pts.push(cur);
            } else {
                break;
            }
        }
        if pts.len() >= 3 {
            loops.push(pts);
        }
    }
    loops
}

/// Slice a 3D `PolyMesh` at `Z = z` and export closed 2D `LWPOLYLINE` contours to `.dxf`.
pub fn write_dxf_section_bytes(mesh: &PolyMesh, z: f64) -> Result<Vec<u8>, String> {
    if !z.is_finite() {
        return Err("section elevation z must be finite".into());
    }
    let loops = extract_section_loops(mesh, z);
    if loops.is_empty() {
        return Err(format!("no 2D cross-section loops found at z={z}"));
    }
    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1015\n0\nENDSEC"
    );
    let _ = writeln!(out, "0\nSECTION\n2\nENTITIES");
    for lp in &loops {
        let _ = writeln!(out, "0\nLWPOLYLINE\n8\nSECTION\n90\n{}\n70\n1", lp.len());
        for &(x, y) in lp {
            let _ = writeln!(out, "10\n{}\n20\n{}", fmt_coord(x), fmt_coord(y));
        }
    }
    let _ = writeln!(out, "0\nENDSEC\n0\nEOF");
    Ok(out.into_bytes())
}

/// Slice a 3D `PolyMesh` at `Z = z` and export a 2D cut-path `.svg` (Y flipped for SVG viewBox).
pub fn write_svg_section_bytes(mesh: &PolyMesh, z: f64) -> Result<Vec<u8>, String> {
    if !z.is_finite() {
        return Err("section elevation z must be finite".into());
    }
    let loops = extract_section_loops(mesh, z);
    if loops.is_empty() {
        return Err(format!("no 2D cross-section loops found at z={z}"));
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for lp in &loops {
        for &(x, y) in lp {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    let w = (max_x - min_x).max(1e-6);
    let h = (max_y - min_y).max(1e-6);
    let pad = w.max(h) * 0.05;
    let stroke = w.max(h) * 0.004;

    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{} {} {} {}">"#,
        fmt_coord(min_x - pad),
        fmt_coord(-(max_y + pad)),
        fmt_coord(w + 2.0 * pad),
        fmt_coord(h + 2.0 * pad),
    );
    let _ = writeln!(
        out,
        r#"  <g fill="none" stroke="black" stroke-width="{stroke:.6}">"#
    );
    for lp in &loops {
        let _ = write!(out, "    <path d=\"");
        for (i, &(x, y)) in lp.iter().enumerate() {
            let cmd = if i == 0 { "M" } else { "L" };
            let _ = write!(out, "{cmd}{} {} ", fmt_coord(x), fmt_coord(-y));
        }
        let _ = writeln!(out, "Z\"/>");
    }
    let _ = writeln!(out, "  </g>");
    let _ = writeln!(out, "</svg>");
    Ok(out.into_bytes())
}

// ===========================================================================
// 3. Shared 2D loops -> watertight 3D extrusion with automatic hole nesting
// ===========================================================================

fn signed_area_2d(poly: &[(f64, f64)]) -> f64 {
    let mut a2 = 0.0;
    for i in 0..poly.len() {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % poly.len()];
        a2 += x0 * y1 - x1 * y0;
    }
    0.5 * a2
}

fn point_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let mut j = poly.len().saturating_sub(1);
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let crosses = (yi > p.1) != (yj > p.1);
        if crosses {
            let x_int = (xj - xi) * (p.1 - yi) / (yj - yi) + xi;
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn dedup_loop(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if let Some(&(px, py)) = out.last() {
            if (x - px).hypot(y - py) < 1e-9 {
                continue;
            }
        }
        out.push((x, y));
    }
    while out.len() >= 2 {
        let a = out[0];
        let b = out[out.len() - 1];
        if (a.0 - b.0).hypot(a.1 - b.1) < 1e-9 {
            out.pop();
        } else {
            break;
        }
    }
    out
}

fn extrude_2d_loops(loops: Vec<Vec<(f64, f64)>>, depth: f64) -> Result<PolyMesh, String> {
    if !depth.is_finite() || depth.abs() <= 1e-9 {
        return Err(format!(
            "extrude depth must be non-zero finite (got {depth})"
        ));
    }
    let clean: Vec<Vec<(f64, f64)>> = loops
        .into_iter()
        .map(|l| dedup_loop(&l))
        .filter(|l| l.len() >= 3 && signed_area_2d(l).abs() > 1e-10)
        .collect();
    if clean.is_empty() {
        return Err("no closed non-degenerate 2D contours found to extrude".into());
    }

    // Determine containment depth of each loop so even-depth loops are outer shells
    // and immediate odd-depth children are their holes!
    let n = clean.len();
    let areas: Vec<f64> = clean.iter().map(|l| signed_area_2d(l).abs()).collect();
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let probe = clean[i][0];
        let mut best_p = None;
        let mut best_area = f64::INFINITY;
        for j in 0..n {
            if i != j
                && areas[j] > areas[i]
                && areas[j] < best_area
                && point_in_poly_2d(probe, &clean[j])
            {
                best_area = areas[j];
                best_p = Some(j);
            }
        }
        parent[i] = best_p;
    }

    let mut depth_of = vec![0usize; n];
    for i in 0..n {
        let mut d = 0usize;
        let mut cur = parent[i];
        while let Some(p) = cur {
            d += 1;
            if d > n {
                break;
            }
            cur = parent[p];
        }
        depth_of[i] = d;
    }

    let (z0, z1) = if depth > 0.0 {
        (0.0, depth)
    } else {
        (depth, 0.0)
    };
    let mut merged: Option<PolyMesh> = None;

    for i in 0..n {
        if depth_of[i] % 2 != 0 {
            continue; // hole loop; extruded with its outer parent
        }
        let mut outer = clean[i].clone();
        if signed_area_2d(&outer) < 0.0 {
            outer.reverse();
        }
        let holes: Vec<Vec<(f64, f64)>> = (0..n)
            .filter(|&j| parent[j] == Some(i))
            .map(|j| {
                let mut h = clean[j].clone();
                if signed_area_2d(&h) > 0.0 {
                    h.reverse();
                }
                h
            })
            .collect();
        let solid = if holes.is_empty() {
            make_extrude_2d(&outer, z0, z1, (i + 1) as u32)?
        } else {
            make_extrude_2d_with_holes(&outer, &holes, z0, z1, (i + 1) as u32)?
        };
        match &mut merged {
            None => merged = Some(solid),
            Some(acc) => acc.append_mesh(&solid),
        }
    }

    merged.ok_or_else(|| "no valid outer 2D contours found to extrude".into())
}

fn append_dxf_bulge_segment(out: &mut Vec<(f64, f64)>, p0: (f64, f64), p1: (f64, f64), bulge: f64) {
    if !bulge.is_finite() || bulge.abs() < 1e-6 {
        out.push(p1);
        return;
    }
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let chord = dx.hypot(dy);
    if chord < 1e-12 {
        return;
    }
    let theta = 4.0 * bulge.atan();
    let r = chord * (1.0 + bulge * bulge) / (4.0 * bulge.abs());
    let d = chord * (1.0 - bulge * bulge) / (4.0 * bulge);
    let mx = 0.5 * (p0.0 + p1.0);
    let my = 0.5 * (p0.1 + p1.1);
    let nx = -dy / chord;
    let ny = dx / chord;
    let cx = mx + nx * d;
    let cy = my + ny * d;
    let a0 = (p0.1 - cy).atan2(p0.0 - cx);
    let steps = ((theta.abs().to_degrees() / 10.0).ceil() as usize).clamp(2, 48);
    for k in 1..steps {
        let a = a0 + theta * (k as f64) / (steps as f64);
        out.push((cx + r * a.cos(), cy + r * a.sin()));
    }
    out.push(p1);
}

fn expand_bulge_polyline(verts: &[((f64, f64), f64)], closed: bool) -> Vec<(f64, f64)> {
    if verts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(verts.len() * 2);
    out.push(verts[0].0);
    for i in 0..verts.len() - 1 {
        append_dxf_bulge_segment(&mut out, verts[i].0, verts[i + 1].0, verts[i].1);
    }
    if closed && verts.len() >= 2 {
        let last = verts[verts.len() - 1];
        append_dxf_bulge_segment(&mut out, last.0, verts[0].0, last.1);
    }
    out
}

type Seg2 = ((f64, f64), (f64, f64));

fn chain_segments_into_loops(segs: &[Seg2]) -> Vec<Vec<(f64, f64)>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let tol = 1e-4;
    let tol2 = tol * tol;
    let mut used = vec![false; segs.len()];
    let mut loops = Vec::new();

    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut pts = vec![segs[start].0, segs[start].1];
        let origin = segs[start].0;
        let mut cur = segs[start].1;
        for _ in 0..segs.len() {
            if pts.len() >= 3 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) <= tol2 {
                pts.pop();
                loops.push(pts);
                break;
            }
            let mut found = None;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let (a, b) = segs[j];
                if (a.0 - cur.0).powi(2) + (a.1 - cur.1).powi(2) <= tol2 {
                    found = Some((j, b));
                    break;
                }
                if (b.0 - cur.0).powi(2) + (b.1 - cur.1).powi(2) <= tol2 {
                    found = Some((j, a));
                    break;
                }
            }
            if let Some((ni, next_pt)) = found {
                used[ni] = true;
                cur = next_pt;
                pts.push(cur);
            } else {
                break;
            }
        }
    }
    loops
}

// ===========================================================================
// 4. 2D DXF importer -> 3D extruded solid
// ===========================================================================

/// Import 2D contours from an ASCII `.dxf` (`LINE`, `LWPOLYLINE`, `POLYLINE`, `CIRCLE`, `ARC`)
/// and extrude them along Z by `depth` into a watertight 3D `PolyMesh`.
pub fn read_dxf_extruded(bytes: &[u8], depth: f64) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("DXF exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let text = std::str::from_utf8(bytes).map_err(|e| format!("DXF invalid UTF-8: {e}"))?;
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut pairs: Vec<(i32, &str)> = Vec::with_capacity(lines.len() / 2);
    let mut i = 0usize;
    while i + 1 < lines.len() {
        if let Ok(code) = lines[i].parse::<i32>() {
            pairs.push((code, lines[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let mut loops: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut open_segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut in_entities = false;
    let mut idx = 0usize;

    while idx < pairs.len() {
        let (code, val) = pairs[idx];
        if code == 2 && val.eq_ignore_ascii_case("ENTITIES") {
            in_entities = true;
            idx += 1;
            continue;
        }
        if code == 0 && val.eq_ignore_ascii_case("ENDSEC") {
            in_entities = false;
            idx += 1;
            continue;
        }
        if !in_entities || code != 0 {
            idx += 1;
            continue;
        }

        let entity = val.to_ascii_uppercase();
        idx += 1;
        let start = idx;
        while idx < pairs.len() && pairs[idx].0 != 0 {
            idx += 1;
        }
        let body = &pairs[start..idx];

        match entity.as_str() {
            "LINE" => {
                let (mut x0, mut y0, mut x1, mut y1) = (0.0, 0.0, 0.0, 0.0);
                for &(c, v) in body {
                    if let Ok(f) = v.parse::<f64>() {
                        match c {
                            10 => x0 = f,
                            20 => y0 = f,
                            11 => x1 = f,
                            21 => y1 = f,
                            _ => {}
                        }
                    }
                }
                open_segs.push(((x0, y0), (x1, y1)));
            }
            "LWPOLYLINE" => {
                let mut raw_verts: Vec<((f64, f64), f64)> = Vec::new();
                let mut pending_x: Option<f64> = None;
                let mut closed = false;
                for &(c, v) in body {
                    match c {
                        70 => {
                            if let Ok(flags) = v.parse::<i32>() {
                                closed = (flags & 1) != 0;
                            }
                        }
                        10 => {
                            if let Ok(x) = v.parse::<f64>() {
                                pending_x = Some(x);
                            }
                        }
                        20 => {
                            if let (Some(x), Ok(y)) = (pending_x.take(), v.parse::<f64>()) {
                                raw_verts.push(((x, y), 0.0));
                            }
                        }
                        42 => {
                            if let (Some(last), Ok(b)) = (raw_verts.last_mut(), v.parse::<f64>()) {
                                if b.is_finite() {
                                    last.1 = b;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let is_ring = closed
                    || (raw_verts.len() >= 4
                        && (raw_verts[0].0 .0 - raw_verts[raw_verts.len() - 1].0 .0)
                            .hypot(raw_verts[0].0 .1 - raw_verts[raw_verts.len() - 1].0 .1)
                            < 1e-4);
                let pts = expand_bulge_polyline(&raw_verts, closed);
                if is_ring && pts.len() >= 3 {
                    loops.push(pts);
                } else {
                    for w in pts.windows(2) {
                        open_segs.push((w[0], w[1]));
                    }
                }
            }
            "POLYLINE" => {
                let mut closed = false;
                for &(c, v) in body {
                    if c == 70 {
                        if let Ok(flags) = v.parse::<i32>() {
                            closed = (flags & 1) != 0;
                        }
                    }
                }
                let mut raw_verts: Vec<((f64, f64), f64)> = Vec::new();
                while idx < pairs.len() {
                    if pairs[idx].0 == 0 && pairs[idx].1.eq_ignore_ascii_case("VERTEX") {
                        idx += 1;
                        let (mut x, mut y, mut bulge) = (0.0, 0.0, 0.0);
                        while idx < pairs.len() && pairs[idx].0 != 0 {
                            if let Ok(f) = pairs[idx].1.parse::<f64>() {
                                match pairs[idx].0 {
                                    10 => x = f,
                                    20 => y = f,
                                    42 if f.is_finite() => bulge = f,
                                    _ => {}
                                }
                            }
                            idx += 1;
                        }
                        raw_verts.push(((x, y), bulge));
                    } else if pairs[idx].0 == 0 && pairs[idx].1.eq_ignore_ascii_case("SEQEND") {
                        idx += 1;
                        break;
                    } else {
                        break;
                    }
                }
                let pts = expand_bulge_polyline(&raw_verts, closed);
                if closed && pts.len() >= 3 {
                    loops.push(pts);
                } else {
                    for w in pts.windows(2) {
                        open_segs.push((w[0], w[1]));
                    }
                }
            }
            "CIRCLE" => {
                let (mut cx, mut cy, mut r) = (0.0, 0.0, 0.0);
                for &(c, v) in body {
                    if let Ok(f) = v.parse::<f64>() {
                        match c {
                            10 => cx = f,
                            20 => cy = f,
                            40 => r = f,
                            _ => {}
                        }
                    }
                }
                if r.is_finite() && r > 1e-9 {
                    let segs = 32usize;
                    let pts: Vec<(f64, f64)> = (0..segs)
                        .map(|k| {
                            let a = 2.0 * PI * (k as f64) / (segs as f64);
                            (cx + r * a.cos(), cy + r * a.sin())
                        })
                        .collect();
                    loops.push(pts);
                }
            }
            "ARC" => {
                let (mut cx, mut cy, mut r, mut a0, mut a1) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for &(c, v) in body {
                    if let Ok(f) = v.parse::<f64>() {
                        match c {
                            10 => cx = f,
                            20 => cy = f,
                            40 => r = f,
                            50 => a0 = f,
                            51 => a1 = f,
                            _ => {}
                        }
                    }
                }
                if r.is_finite() && r > 1e-9 {
                    let mut span = a1 - a0;
                    if span <= 0.0 {
                        span += 360.0;
                    }
                    let steps = ((span / 10.0).ceil() as usize).clamp(4, 64);
                    let mut prev = (
                        cx + r * a0.to_radians().cos(),
                        cy + r * a0.to_radians().sin(),
                    );
                    for k in 1..=steps {
                        let ang = (a0 + span * (k as f64) / (steps as f64)).to_radians();
                        let next = (cx + r * ang.cos(), cy + r * ang.sin());
                        open_segs.push((prev, next));
                        prev = next;
                    }
                }
            }
            _ => {}
        }
    }

    loops.extend(chain_segments_into_loops(&open_segs));
    extrude_2d_loops(loops, depth)
}

// ===========================================================================
// 5. 2D SVG importer -> 3D extruded solid
// ===========================================================================

fn parse_svg_f64_list(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let mut saw_dot = false;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !saw_dot)) {
            if bytes[i] == b'.' {
                saw_dot = true;
            }
            i += 1;
        }
        if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
            i += 1;
            if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i > start {
            if let Ok(v) = s[start..i].parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

/// 2D SVG affine transform `[a, b, c, d, e, f]`:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
type SvgXf = [f64; 6];

const SVG_XF_ID: SvgXf = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

fn svg_xf_mul(m1: SvgXf, m2: SvgXf) -> SvgXf {
    [
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    ]
}

fn svg_xf_apply(m: SvgXf, x: f64, y: f64) -> (f64, f64) {
    let sx = m[0] * x + m[2] * y + m[4];
    let sy = m[1] * x + m[3] * y + m[5];
    // Flip SVG Y-down to CAD Y-up at final output.
    (sx, -sy)
}

fn parse_svg_transform(attr: &str) -> SvgXf {
    let mut xf = SVG_XF_ID;
    let mut rest = attr;
    while let Some(lp) = rest.find('(') {
        let Some(rp) = rest[lp + 1..].find(')') else {
            break;
        };
        let name = rest[..lp]
            .trim()
            .trim_start_matches(',')
            .trim()
            .to_ascii_lowercase();
        let args = parse_svg_f64_list(&rest[lp + 1..lp + 1 + rp]);
        let step = match name.as_str() {
            "translate" if !args.is_empty() => {
                let tx = args[0];
                let ty = args.get(1).copied().unwrap_or(0.0);
                [1.0, 0.0, 0.0, 1.0, tx, ty]
            }
            "scale" if !args.is_empty() => {
                let sx = args[0];
                let sy = args.get(1).copied().unwrap_or(sx);
                [sx, 0.0, 0.0, sy, 0.0, 0.0]
            }
            "rotate" if !args.is_empty() => {
                let a = args[0].to_radians();
                let (s, c) = a.sin_cos();
                let rot = [c, s, -s, c, 0.0, 0.0];
                if args.len() >= 3 {
                    let (cx, cy) = (args[1], args[2]);
                    svg_xf_mul(
                        [1.0, 0.0, 0.0, 1.0, cx, cy],
                        svg_xf_mul(rot, [1.0, 0.0, 0.0, 1.0, -cx, -cy]),
                    )
                } else {
                    rot
                }
            }
            "matrix" if args.len() >= 6 => [args[0], args[1], args[2], args[3], args[4], args[5]],
            _ => SVG_XF_ID,
        };
        xf = svg_xf_mul(xf, step);
        rest = &rest[lp + 1 + rp + 1..];
    }
    xf
}

struct SvgArcParams {
    rx: f64,
    ry: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
}

fn sample_svg_arc(
    p0: (f64, f64),
    p1: (f64, f64),
    arc: SvgArcParams,
    xf: SvgXf,
    out: &mut Vec<(f64, f64)>,
) {
    let mut rx = arc.rx.abs();
    let mut ry = arc.ry.abs();
    if rx < 1e-9 || ry < 1e-9 || (p1.0 - p0.0).hypot(p1.1 - p0.1) < 1e-9 {
        out.push(svg_xf_apply(xf, p1.0, p1.1));
        return;
    }
    let phi = arc.x_rot_deg.to_radians();
    let (sin_p, cos_p) = phi.sin_cos();
    let dx2 = 0.5 * (p0.0 - p1.0);
    let dy2 = 0.5 * (p0.1 - p1.1);
    let x1p = cos_p * dx2 + sin_p * dy2;
    let y1p = -sin_p * dx2 + cos_p * dy2;

    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = (rx2 * y1p2 + ry2 * x1p2).max(1e-18);
    let sign = if arc.large_arc == arc.sweep {
        -1.0
    } else {
        1.0
    };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);
    let cx = cos_p * cxp - sin_p * cyp + 0.5 * (p0.0 + p1.0);
    let cy = sin_p * cxp + cos_p * cyp + 0.5 * (p0.1 + p1.1);

    let vec_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
        if len < 1e-18 {
            return 0.0;
        }
        let ang = (dot / len).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            -ang
        } else {
            ang
        }
    };
    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;
    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !arc.sweep && dtheta > 0.0 {
        dtheta -= 2.0 * PI;
    } else if arc.sweep && dtheta < 0.0 {
        dtheta += 2.0 * PI;
    }

    let steps = ((dtheta.abs().to_degrees() / 10.0).ceil() as usize).clamp(4, 64);
    for k in 1..=steps {
        let t = theta1 + dtheta * (k as f64) / (steps as f64);
        let (st, ct) = t.sin_cos();
        let px = cos_p * rx * ct - sin_p * ry * st + cx;
        let py = sin_p * rx * ct + cos_p * ry * st + cy;
        out.push(svg_xf_apply(xf, px, py));
    }
}

fn parse_svg_path(d: &str, xf: SvgXf) -> Vec<Vec<(f64, f64)>> {
    let mut loops = Vec::new();
    let mut cur_loop: Vec<(f64, f64)> = Vec::new();
    let mut cur = (0.0f64, 0.0f64);
    let mut start_pt = (0.0f64, 0.0f64);
    let mut prev_cubic_ctrl: Option<(f64, f64)> = None;
    let mut prev_quad_ctrl: Option<(f64, f64)> = None;

    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut cmd = b'M';

    let next_num = |i: &mut usize| -> Option<f64> {
        while *i < bytes.len() && (bytes[*i].is_ascii_whitespace() || bytes[*i] == b',') {
            *i += 1;
        }
        if *i >= bytes.len() || bytes[*i].is_ascii_alphabetic() {
            return None;
        }
        let start = *i;
        if matches!(bytes[*i], b'+' | b'-') {
            *i += 1;
        }
        let mut dot = false;
        while *i < bytes.len() && (bytes[*i].is_ascii_digit() || (bytes[*i] == b'.' && !dot)) {
            if bytes[*i] == b'.' {
                dot = true;
            }
            *i += 1;
        }
        if *i < bytes.len() && matches!(bytes[*i], b'e' | b'E') {
            *i += 1;
            if *i < bytes.len() && matches!(bytes[*i], b'+' | b'-') {
                *i += 1;
            }
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
        if *i == start {
            return None;
        }
        d[start..*i].parse::<f64>().ok().filter(|v| v.is_finite())
    };

    let next_flag = |i: &mut usize| -> Option<bool> {
        while *i < bytes.len() && (bytes[*i].is_ascii_whitespace() || bytes[*i] == b',') {
            *i += 1;
        }
        if *i >= bytes.len() {
            return None;
        }
        match bytes[*i] {
            b'0' => {
                *i += 1;
                Some(false)
            }
            b'1' => {
                *i += 1;
                Some(true)
            }
            _ => None,
        }
    };

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
        }
        match cmd {
            b'M' | b'm' => {
                if let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) {
                    if cur_loop.len() >= 3 {
                        loops.push(std::mem::take(&mut cur_loop));
                    } else {
                        cur_loop.clear();
                    }
                    cur = if cmd == b'm' {
                        (cur.0 + x, cur.1 + y)
                    } else {
                        (x, y)
                    };
                    start_pt = cur;
                    prev_cubic_ctrl = None;
                    prev_quad_ctrl = None;
                    cur_loop.push(svg_xf_apply(xf, cur.0, cur.1));
                    // Subsequent pairs after M/m are implicit L/l.
                    cmd = if cmd == b'm' { b'l' } else { b'L' };
                } else {
                    break;
                }
            }
            b'L' | b'l' => {
                if let (Some(x), Some(y)) = (next_num(&mut i), next_num(&mut i)) {
                    cur = if cmd == b'l' {
                        (cur.0 + x, cur.1 + y)
                    } else {
                        (x, y)
                    };
                    prev_cubic_ctrl = None;
                    prev_quad_ctrl = None;
                    cur_loop.push(svg_xf_apply(xf, cur.0, cur.1));
                } else {
                    break;
                }
            }
            b'H' | b'h' => {
                if let Some(x) = next_num(&mut i) {
                    cur.0 = if cmd == b'h' { cur.0 + x } else { x };
                    prev_cubic_ctrl = None;
                    prev_quad_ctrl = None;
                    cur_loop.push(svg_xf_apply(xf, cur.0, cur.1));
                } else {
                    break;
                }
            }
            b'V' | b'v' => {
                if let Some(y) = next_num(&mut i) {
                    cur.1 = if cmd == b'v' { cur.1 + y } else { y };
                    prev_cubic_ctrl = None;
                    prev_quad_ctrl = None;
                    cur_loop.push(svg_xf_apply(xf, cur.0, cur.1));
                } else {
                    break;
                }
            }
            b'C' | b'c' => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) {
                    let p0 = cur;
                    let (p1, p2, p3) = if cmd == b'c' {
                        (
                            (cur.0 + x1, cur.1 + y1),
                            (cur.0 + x2, cur.1 + y2),
                            (cur.0 + x3, cur.1 + y3),
                        )
                    } else {
                        ((x1, y1), (x2, y2), (x3, y3))
                    };
                    const STEPS: usize = 12;
                    for s in 1..=STEPS {
                        let t = (s as f64) / (STEPS as f64);
                        let u = 1.0 - t;
                        let x = u * u * u * p0.0
                            + 3.0 * u * u * t * p1.0
                            + 3.0 * u * t * t * p2.0
                            + t * t * t * p3.0;
                        let y = u * u * u * p0.1
                            + 3.0 * u * u * t * p1.1
                            + 3.0 * u * t * t * p2.1
                            + t * t * t * p3.1;
                        cur_loop.push(svg_xf_apply(xf, x, y));
                    }
                    prev_cubic_ctrl = Some(p2);
                    prev_quad_ctrl = None;
                    cur = p3;
                } else {
                    break;
                }
            }
            b'S' | b's' => {
                if let (Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) {
                    let p0 = cur;
                    let p1 = match prev_cubic_ctrl {
                        Some(c) => (2.0 * p0.0 - c.0, 2.0 * p0.1 - c.1),
                        None => p0,
                    };
                    let (p2, p3) = if cmd == b's' {
                        ((cur.0 + x2, cur.1 + y2), (cur.0 + x3, cur.1 + y3))
                    } else {
                        ((x2, y2), (x3, y3))
                    };
                    const STEPS: usize = 12;
                    for s in 1..=STEPS {
                        let t = (s as f64) / (STEPS as f64);
                        let u = 1.0 - t;
                        let x = u * u * u * p0.0
                            + 3.0 * u * u * t * p1.0
                            + 3.0 * u * t * t * p2.0
                            + t * t * t * p3.0;
                        let y = u * u * u * p0.1
                            + 3.0 * u * u * t * p1.1
                            + 3.0 * u * t * t * p2.1
                            + t * t * t * p3.1;
                        cur_loop.push(svg_xf_apply(xf, x, y));
                    }
                    prev_cubic_ctrl = Some(p2);
                    prev_quad_ctrl = None;
                    cur = p3;
                } else {
                    break;
                }
            }
            b'Q' | b'q' => {
                if let (Some(x1), Some(y1), Some(x2), Some(y2)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) {
                    let p0 = cur;
                    let (p1, p2) = if cmd == b'q' {
                        ((cur.0 + x1, cur.1 + y1), (cur.0 + x2, cur.1 + y2))
                    } else {
                        ((x1, y1), (x2, y2))
                    };
                    const STEPS: usize = 10;
                    for s in 1..=STEPS {
                        let t = (s as f64) / (STEPS as f64);
                        let u = 1.0 - t;
                        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
                        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
                        cur_loop.push(svg_xf_apply(xf, x, y));
                    }
                    prev_quad_ctrl = Some(p1);
                    prev_cubic_ctrl = None;
                    cur = p2;
                } else {
                    break;
                }
            }
            b'T' | b't' => {
                if let (Some(x2), Some(y2)) = (next_num(&mut i), next_num(&mut i)) {
                    let p0 = cur;
                    let p1 = match prev_quad_ctrl {
                        Some(c) => (2.0 * p0.0 - c.0, 2.0 * p0.1 - c.1),
                        None => p0,
                    };
                    let p2 = if cmd == b't' {
                        (cur.0 + x2, cur.1 + y2)
                    } else {
                        (x2, y2)
                    };
                    const STEPS: usize = 10;
                    for s in 1..=STEPS {
                        let t = (s as f64) / (STEPS as f64);
                        let u = 1.0 - t;
                        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
                        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
                        cur_loop.push(svg_xf_apply(xf, x, y));
                    }
                    prev_quad_ctrl = Some(p1);
                    prev_cubic_ctrl = None;
                    cur = p2;
                } else {
                    break;
                }
            }
            b'A' | b'a' => {
                if let (Some(rx), Some(ry), Some(rot), Some(la), Some(sw), Some(x), Some(y)) = (
                    next_num(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                    next_flag(&mut i),
                    next_flag(&mut i),
                    next_num(&mut i),
                    next_num(&mut i),
                ) {
                    let p1 = if cmd == b'a' {
                        (cur.0 + x, cur.1 + y)
                    } else {
                        (x, y)
                    };
                    sample_svg_arc(
                        cur,
                        p1,
                        SvgArcParams {
                            rx,
                            ry,
                            x_rot_deg: rot,
                            large_arc: la,
                            sweep: sw,
                        },
                        xf,
                        &mut cur_loop,
                    );
                    prev_cubic_ctrl = None;
                    prev_quad_ctrl = None;
                    cur = p1;
                } else {
                    break;
                }
            }
            b'Z' | b'z' => {
                cur = start_pt;
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
                if cur_loop.len() >= 3 {
                    loops.push(std::mem::take(&mut cur_loop));
                } else {
                    cur_loop.clear();
                }
            }
            _ => {
                while i < bytes.len() && !bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
        }
    }
    if cur_loop.len() >= 3 {
        loops.push(cur_loop);
    }
    loops
}

/// Import 2D shapes from an `.svg` (`<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, `<polyline>`, `<path>`,
/// including `<g transform="...">` hierarchies and `A`/`S`/`T` path commands) and extrude them along Z
/// by `depth` into a watertight 3D `PolyMesh`.
pub fn read_svg_extruded(bytes: &[u8], depth: f64) -> Result<PolyMesh, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("SVG exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    let xml = std::str::from_utf8(bytes).map_err(|e| format!("SVG invalid UTF-8: {e}"))?;
    let events = scan_xml_events(xml)?;

    let mut xf_stack: Vec<SvgXf> = vec![SVG_XF_ID];
    let mut loops: Vec<Vec<(f64, f64)>> = Vec::new();
    for ev in events {
        let XmlEvent::Tag(tag) = ev else { continue };
        let local = tag.local_name();
        if tag.is_end {
            if matches!(local, "g" | "svg") && xf_stack.len() > 1 {
                xf_stack.pop();
            }
            continue;
        }
        let parent_xf = *xf_stack.last().unwrap_or(&SVG_XF_ID);
        let local_xf = tag
            .attr("transform")
            .map(parse_svg_transform)
            .unwrap_or(SVG_XF_ID);
        let cur_xf = svg_xf_mul(parent_xf, local_xf);

        match local {
            "g" | "svg" => {
                if !tag.is_self_closing {
                    xf_stack.push(cur_xf);
                }
            }
            "rect" => {
                let x = tag
                    .attr("x")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let y = tag
                    .attr("y")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let w = tag
                    .attr("width")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let h = tag
                    .attr("height")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                if w > 1e-9 && h > 1e-9 && x.is_finite() && y.is_finite() {
                    loops.push(vec![
                        svg_xf_apply(cur_xf, x, y + h),
                        svg_xf_apply(cur_xf, x + w, y + h),
                        svg_xf_apply(cur_xf, x + w, y),
                        svg_xf_apply(cur_xf, x, y),
                    ]);
                }
            }
            "circle" => {
                let cx = tag
                    .attr("cx")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let cy = tag
                    .attr("cy")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let r = tag
                    .attr("r")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                if r > 1e-9 && cx.is_finite() && cy.is_finite() {
                    let segs = 32usize;
                    loops.push(
                        (0..segs)
                            .map(|k| {
                                let a = 2.0 * PI * (k as f64) / (segs as f64);
                                svg_xf_apply(cur_xf, cx + r * a.cos(), cy - r * a.sin())
                            })
                            .collect(),
                    );
                }
            }
            "ellipse" => {
                let cx = tag
                    .attr("cx")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let cy = tag
                    .attr("cy")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let rx = tag
                    .attr("rx")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let ry = tag
                    .attr("ry")
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(0.0);
                if rx > 1e-9 && ry > 1e-9 && cx.is_finite() && cy.is_finite() {
                    let segs = 32usize;
                    loops.push(
                        (0..segs)
                            .map(|k| {
                                let a = 2.0 * PI * (k as f64) / (segs as f64);
                                svg_xf_apply(cur_xf, cx + rx * a.cos(), cy - ry * a.sin())
                            })
                            .collect(),
                    );
                }
            }
            "polygon" | "polyline" => {
                if let Some(pts_attr) = tag.attr("points") {
                    let nums = parse_svg_f64_list(pts_attr);
                    let pts: Vec<(f64, f64)> = nums
                        .chunks_exact(2)
                        .map(|c| svg_xf_apply(cur_xf, c[0], c[1]))
                        .collect();
                    if pts.len() >= 3 {
                        loops.push(pts);
                    }
                }
            }
            "path" => {
                if let Some(d) = tag.attr("d") {
                    loops.extend(parse_svg_path(d, cur_xf));
                }
            }
            _ => {}
        }
    }
    extrude_2d_loops(loops, depth)
}
