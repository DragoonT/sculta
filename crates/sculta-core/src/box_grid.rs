//! Axis-aligned box topology helpers: solid edge frames (#889) and sharp box quad grids (#856).

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use smallvec::SmallVec;
use std::collections::HashMap;

/// Closed solid frame along the 12 edges of an axis-aligned box with per-quad source panel index.
#[derive(Debug, Clone)]
pub struct BoxFrame {
    /// Watertight 40-vertex, 48-quad frame mesh.
    pub mesh: PolyMesh,
    /// Original input face index (`0..6`) that generated each quad in `mesh.faces`.
    pub source_faces: Vec<usize>,
}

/// Surface quad grid for an axis-aligned rectangular box with per-quad source panel index (#856).
#[derive(Debug, Clone)]
pub struct SharpBoxGrid {
    /// Watertight axis-aligned box surface grid with shared vertices across adjacent panels.
    pub mesh: PolyMesh,
    /// Original input face index (`0..6`) that generated each quad in `mesh.faces`.
    pub source_faces: Vec<usize>,
}

struct ValidBox {
    bb: Aabb,
    vert_corner: [usize; 8],
    /// Panel normal for each source face index `0..6`.
    panel_normals: [Vec3; 6],
    /// Source face index for each panel id `0..6` (`0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z`).
    panel_source: [usize; 6],
}

fn validate_axis_aligned_box(mesh: &PolyMesh, caller: &str) -> Result<ValidBox, String> {
    if mesh.verts.len() != 8 || mesh.faces.len() != 6 {
        return Err(format!(
            "{caller}: expected an 8-vertex, 6-face axis-aligned box (got V={}, F={})",
            mesh.verts.len(),
            mesh.faces.len()
        ));
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let min_side = sz.x.min(sz.y).min(sz.z);
    if !sz.is_finite() || min_side <= 1e-12 {
        return Err(format!("{caller}: degenerate box extents"));
    }
    let tol = (sz.len() * 1e-7).max(1e-10);

    let mut vert_corner = [0usize; 8];
    let mut corner_seen = [false; 8];
    for (vi, &p) in mesh.verts.iter().enumerate() {
        let bx = if (p.x - bb.min.x).abs() <= tol {
            0
        } else if (p.x - bb.max.x).abs() <= tol {
            1
        } else {
            return Err(format!(
                "{caller}: vertex does not lie on axis-aligned box corners"
            ));
        };
        let by = if (p.y - bb.min.y).abs() <= tol {
            0
        } else if (p.y - bb.max.y).abs() <= tol {
            2
        } else {
            return Err(format!(
                "{caller}: vertex does not lie on axis-aligned box corners"
            ));
        };
        let bz = if (p.z - bb.min.z).abs() <= tol {
            0
        } else if (p.z - bb.max.z).abs() <= tol {
            4
        } else {
            return Err(format!(
                "{caller}: vertex does not lie on axis-aligned box corners"
            ));
        };
        let mask = bx | by | bz;
        if corner_seen[mask] {
            return Err(format!("{caller}: duplicate box corner vertex"));
        }
        corner_seen[mask] = true;
        vert_corner[vi] = mask;
    }

    let mut panel_seen = [false; 6];
    let mut panel_normals = [Vec3::ZERO; 6];
    let mut panel_source = [0usize; 6];
    let center = bb.center();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 4 {
            return Err(format!("{caller}: face {fi} is not a quad"));
        }
        let masks = [
            vert_corner[f.verts[0]],
            vert_corner[f.verts[1]],
            vert_corner[f.verts[2]],
            vert_corner[f.verts[3]],
        ];
        let all_and = masks[0] & masks[1] & masks[2] & masks[3];
        let all_or = masks[0] | masks[1] | masks[2] | masks[3];
        let mut axis_hit = None;
        for bit_idx in 0..3 {
            let bit = 1usize << bit_idx;
            if (all_and & bit) != 0 {
                axis_hit = Some((bit_idx * 2 + 1, bit_idx, 1.0));
                break;
            }
            if (all_or & bit) == 0 {
                axis_hit = Some((bit_idx * 2, bit_idx, -1.0));
                break;
            }
        }
        let Some((panel_id, axis_idx, sign)) = axis_hit else {
            return Err(format!("{caller}: face {fi} is not aligned with a box face"));
        };
        if panel_seen[panel_id] {
            return Err(format!("{caller}: duplicate box panel"));
        }
        panel_seen[panel_id] = true;
        panel_source[panel_id] = fi;

        let expected_n = match axis_idx {
            0 => Vec3::new(sign, 0.0, 0.0),
            1 => Vec3::new(0.0, sign, 0.0),
            _ => Vec3::new(0.0, 0.0, sign),
        };
        let fnrm = mesh.face_normal(fi);
        if fnrm.len_sq() <= 1e-12 || fnrm.normalized().dot(expected_n) < 1.0 - 1e-6 {
            return Err(format!(
                "{caller}: face {fi} is not an outward-oriented box panel"
            ));
        }
        for k in 0..4 {
            if (masks[k] ^ masks[(k + 1) % 4]).count_ones() != 1 {
                return Err(format!(
                    "{caller}: face {fi} has non-perimeter corner order"
                ));
            }
        }
        let fcenter = (mesh.verts[f.verts[0]]
            + mesh.verts[f.verts[1]]
            + mesh.verts[f.verts[2]]
            + mesh.verts[f.verts[3]])
            * 0.25;
        if (fcenter - center).dot(expected_n) <= 0.0 {
            return Err(format!("{caller}: face {fi} faces inward"));
        }
        panel_normals[fi] = expected_n;
    }

    Ok(ValidBox {
        bb,
        vert_corner,
        panel_normals,
        panel_source,
    })
}

/// Build a closed solid frame along all twelve edges of an axis-aligned rectangular box (#889).
///
/// The input must be an axis-aligned rectangular box with 8 corner vertices and 6 outward-oriented
/// quad faces (in any face order and vertex rotation). Each directed edge of each panel produces
/// an outer and inner quad (`8` quads per panel, `48` quads and `40` vertices total), with
/// corner ridge vertices lying along the body diagonal at `±width / 2` from each box corner.
pub fn box_frame(mesh: &PolyMesh, width: f64, op_id: u32) -> Result<BoxFrame, String> {
    if !width.is_finite() || width <= 0.0 {
        return Err("box_frame: width must be finite and positive".into());
    }
    let vbox = validate_axis_aligned_box(mesh, "box_frame")?;
    let bb = vbox.bb;
    let sz = bb.size();
    let min_side = sz.x.min(sz.y).min(sz.z);
    if width >= min_side - 1e-12 {
        return Err(format!(
            "box_frame: width ({width}) must be strictly smaller than shortest side ({min_side})"
        ));
    }
    let vert_corner = vbox.vert_corner;
    let panel_normals = vbox.panel_normals;

    let half = width * 0.5;
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();

    // 16 corner ridge vertices: 8 outer + 8 inner on the body diagonal ±half from each corner.
    let mut outer_corner_vid = [0usize; 8];
    let mut inner_corner_vid = [0usize; 8];
    for mask in 0..8usize {
        let sx = if (mask & 1) != 0 { 1.0 } else { -1.0 };
        let sy = if (mask & 2) != 0 { 1.0 } else { -1.0 };
        let sz_s = if (mask & 4) != 0 { 1.0 } else { -1.0 };
        let corner = Vec3::new(
            if (mask & 1) != 0 { bb.max.x } else { bb.min.x },
            if (mask & 2) != 0 { bb.max.y } else { bb.min.y },
            if (mask & 4) != 0 { bb.max.z } else { bb.min.z },
        );
        let diag = Vec3::new(sx, sy, sz_s);
        outer_corner_vid[mask] = out.add_vert(corner + diag * half);
        inner_corner_vid[mask] = out.add_vert(corner - diag * half);
    }

    // For each source panel, add 4 inset opening vertices (24 total -> 16 + 24 = 40 vertices)
    // and emit 2 quads (outer + inner) per directed edge (8 quads per panel -> 48 quads).
    let mut source_faces = Vec::with_capacity(48);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = panel_normals[fi];
        let mut open_vids = [0usize; 4];
        let mut masks = [0usize; 4];
        for k in 0..4 {
            let vi = f.verts[k];
            let mask = vert_corner[vi];
            masks[k] = mask;
            let diag = Vec3::new(
                if (mask & 1) != 0 { 1.0 } else { -1.0 },
                if (mask & 2) != 0 { 1.0 } else { -1.0 },
                if (mask & 4) != 0 { 1.0 } else { -1.0 },
            );
            let tangent_out = diag - n * diag.dot(n);
            open_vids[k] = out.add_vert(mesh.verts[vi] - tangent_out * half);
        }
        for k in 0..4 {
            let kn = (k + 1) % 4;
            let m0 = masks[k];
            let m1 = masks[kn];
            let r_out0 = outer_corner_vid[m0];
            let r_out1 = outer_corner_vid[m1];
            let r_in0 = inner_corner_vid[m0];
            let r_in1 = inner_corner_vid[m1];
            let o0 = open_vids[k];
            let o1 = open_vids[kn];

            let fo = out.add_face(SmallVec::from_slice(&[r_out0, r_out1, o1, o0]), op_id, None);
            out.faces[fo].mat_id = f.mat_id;
            source_faces.push(fi);

            let fi_in = out.add_face(SmallVec::from_slice(&[o0, o1, r_in1, r_in0]), op_id, None);
            out.faces[fi_in].mat_id = f.mat_id;
            source_faces.push(fi);
        }
    }

    Ok(BoxFrame {
        mesh: out,
        source_faces,
    })
}

/// Build an axis-aligned surface quad grid over a 6-panel rectangular box with exact hard edges,
/// centered dual-lattice subdivisions, and per-quad source panel indices (#856).
///
/// `depth` must be in `1..=7` and `fill` strictly in `(0.0, 1.0)`. Free coordinates lie at
/// centered lattice cell midpoints while panel coordinates remain exact on the original box faces.
/// Returns an error if the input is not an outward 6-panel axis-aligned box or if any box face
/// plane lands on an integer lattice sample (e.g. `fill = 0.5`).
pub fn sharp_box_grid(
    mesh: &PolyMesh,
    depth: u32,
    fill: f64,
    op_id: u32,
) -> Result<SharpBoxGrid, String> {
    if !(1..=7).contains(&depth) {
        return Err(format!(
            "sharp_box_grid: depth must be in 1..=7 (got {depth})"
        ));
    }
    if !fill.is_finite() || fill <= 0.0 || fill >= 1.0 {
        return Err(format!(
            "sharp_box_grid: fill must be finite and strictly between 0 and 1 (got {fill})"
        ));
    }
    let vbox = validate_axis_aligned_box(mesh, "sharp_box_grid")?;
    let bb = vbox.bb;
    let sz = bb.size();
    let center = bb.center();
    let max_dim = sz.x.max(sz.y).max(sz.z);
    let n_cells = (1u32 << depth) as f64;
    let h = max_dim / (fill * n_cells);

    let axis_stops = |c: f64, extent: f64, label: &str| -> Result<Vec<f64>, String> {
        let half = extent * 0.5;
        let ratio = half / h;
        let nearest = ratio.round();
        if (ratio - nearest).abs() <= 1e-9 {
            return Err(format!(
                "sharp_box_grid: {label} box boundary lies on a lattice sample (fill={fill})"
            ));
        }
        let m = ratio.floor() as usize;
        let count = 2 * m + 2;
        let mut stops = Vec::with_capacity(count);
        stops.push(c - half);
        for i in 1..=2 * m {
            let offset = (i as f64 - m as f64) - 0.5;
            stops.push(c + offset * h);
        }
        stops.push(c + half);
        Ok(stops)
    };

    let xs = axis_stops(center.x, sz.x, "X")?;
    let ys = axis_stops(center.y, sz.y, "Y")?;
    let zs = axis_stops(center.z, sz.z, "Z")?;
    let (nx, ny, nz) = (xs.len() - 1, ys.len() - 1, zs.len() - 1);

    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    let mut vid_map: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let get_vid = |out: &mut PolyMesh,
                   vid_map: &mut HashMap<(usize, usize, usize), usize>,
                   ix: usize,
                   iy: usize,
                   iz: usize|
     -> usize {
        if let Some(&vid) = vid_map.get(&(ix, iy, iz)) {
            return vid;
        }
        let vid = out.add_vert(Vec3::new(xs[ix], ys[iy], zs[iz]));
        vid_map.insert((ix, iy, iz), vid);
        vid
    };

    let total_faces = 2 * (nx * ny + nx * nz + ny * nz);
    let mut source_faces = Vec::with_capacity(total_faces);

    let mut emit_panel_quad = |coords: [(usize, usize, usize); 4], panel_id: usize| {
        let q = [
            get_vid(&mut out, &mut vid_map, coords[0].0, coords[0].1, coords[0].2),
            get_vid(&mut out, &mut vid_map, coords[1].0, coords[1].1, coords[1].2),
            get_vid(&mut out, &mut vid_map, coords[2].0, coords[2].1, coords[2].2),
            get_vid(&mut out, &mut vid_map, coords[3].0, coords[3].1, coords[3].2),
        ];
        let src_fi = vbox.panel_source[panel_id];
        let fi = out.add_face(SmallVec::from_slice(&q), op_id, None);
        out.faces[fi].mat_id = mesh.faces[src_fi].mat_id;
        source_faces.push(src_fi);
    };

    // Panel 0 (-X): ix = 0, outward normal (-1, 0, 0)
    for iy in 0..ny {
        for iz in 0..nz {
            emit_panel_quad([(0, iy, iz), (0, iy, iz + 1), (0, iy + 1, iz + 1), (0, iy + 1, iz)], 0);
        }
    }
    // Panel 1 (+X): ix = nx, outward normal (+1, 0, 0)
    for iy in 0..ny {
        for iz in 0..nz {
            emit_panel_quad([(nx, iy, iz), (nx, iy + 1, iz), (nx, iy + 1, iz + 1), (nx, iy, iz + 1)], 1);
        }
    }
    // Panel 2 (-Y): iy = 0, outward normal (0, -1, 0)
    for ix in 0..nx {
        for iz in 0..nz {
            emit_panel_quad([(ix, 0, iz), (ix + 1, 0, iz), (ix + 1, 0, iz + 1), (ix, 0, iz + 1)], 2);
        }
    }
    // Panel 3 (+Y): iy = ny, outward normal (0, +1, 0)
    for ix in 0..nx {
        for iz in 0..nz {
            emit_panel_quad([(ix, ny, iz), (ix, ny, iz + 1), (ix + 1, ny, iz + 1), (ix + 1, ny, iz)], 3);
        }
    }
    // Panel 4 (-Z): iz = 0, outward normal (0, 0, -1)
    for ix in 0..nx {
        for iy in 0..ny {
            emit_panel_quad([(ix, iy, 0), (ix, iy + 1, 0), (ix + 1, iy + 1, 0), (ix + 1, iy, 0)], 4);
        }
    }
    // Panel 5 (+Z): iz = nz, outward normal (0, 0, +1)
    for ix in 0..nx {
        for iy in 0..ny {
            emit_panel_quad([(ix, iy, nz), (ix + 1, iy, nz), (ix + 1, iy + 1, nz), (ix, iy + 1, nz)], 5);
        }
    }

    Ok(SharpBoxGrid {
        mesh: out,
        source_faces,
    })
}
