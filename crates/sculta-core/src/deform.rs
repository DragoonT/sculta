//! Pure-Rust Mesh Modifiers:
//! - True normal-offset `solidify_mesh` (angle-weighted vertex pseudonormals + miter clamping)
//! - Non-linear deformers: `deform_simple` (bend, twist, taper), `deform_curve`, `deform_lattice`
//!   with automatic edge pre-subdivision so coarse primitives deform smoothly!

use crate::sorting::SharedSort as _;
use crate::analytic::SurfaceRef;
use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::{smallvec, SmallVec};
use std::collections::HashMap;

fn triangulate_for_deform(mesh: &PolyMesh, op_id: u32) -> PolyMesh {
    let mut cur = PolyMesh::new();
    cur.verts = mesh.verts.clone();
    cur.materials = mesh.materials.clone();
    cur.smooth_angle_deg = mesh.smooth_angle_deg;
    cur.weighted_normals = mesh.weighted_normals;
    cur.pivot = mesh.pivot;
    for (fi, f) in mesh.faces.iter().enumerate() {
        for tri in mesh.triangulate_face(fi) {
            let nf = cur.add_face(SmallVec::from_slice(&tri), op_id, None);
            cur.faces[nf].mat_id = f.mat_id;
            cur.faces[nf].tags = f.tags.clone();
        }
    }
    cur
}

/// Subdivide edges longer than `max_edge_len` via midpoint triangle splitting (preserving watertightness).
pub fn subdivide_for_deform(mesh: &PolyMesh, axis: char, steps: usize, op_id: u32) -> PolyMesh {
    let steps = steps.clamp(1, 24);
    let bb = mesh.aabb();
    let sz = bb.size();
    let axis_len = match axis {
        'x' | 'X' => sz.x,
        'y' | 'Y' => sz.y,
        _ => sz.z,
    };
    let target_len = (axis_len / (steps as f64)).max(1e-4);

    // Triangulate first so midpoint splits never create T-junctions across shared edges
    let mut cur = triangulate_for_deform(mesh, op_id);

    // Up to 4 uniform midpoint-refinement passes until longest edge <= target_len (capped at 40k tris)
    for _pass in 0..4 {
        let mut max_e = 0.0f64;
        for f in &cur.faces {
            if f.verts.len() != 3 { continue; }
            for &(a, b) in &[(f.verts[0], f.verts[1]), (f.verts[1], f.verts[2]), (f.verts[2], f.verts[0])] {
                max_e = max_e.max((cur.verts[a] - cur.verts[b]).len());
            }
        }
        if max_e <= target_len * 1.15 || cur.faces.len() * 4 > 40_000 {
            break;
        }
        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        next.pivot = cur.pivot;
        let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::with_capacity(cur.faces.len() * 2);
        let mut get_mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(a, b);
            *mid_cache.entry(k).or_insert_with(|| {
                let p = (verts[a] + verts[b]) * 0.5;
                let id = verts.len();
                verts.push(p);
                id
            })
        };
        for f in &cur.faces {
            if f.verts.len() != 3 { continue; }
            let (a, b, c) = (f.verts[0], f.verts[1], f.verts[2]);
            let ab = get_mid(a, b, &mut next.verts);
            let bc = get_mid(b, c, &mut next.verts);
            let ca = get_mid(c, a, &mut next.verts);
            for t in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                let nf = next.add_face(SmallVec::from_slice(&t), op_id, None);
                next.faces[nf].mat_id = f.mat_id;
                next.faces[nf].tags = f.tags.clone();
            }
        }
        cur = next;
    }
    cur
}

/// Refinement for deforms that move each slice across `axis` as one affine piece (twist, bend,
/// taper, curve): a straight edge inside one slice stays straight, so the part only needs cuts at
/// `steps - 1` evenly spaced planes across `axis`. A triangle that crosses planes is cut into
/// convex pieces there, and a shared edge gets the same cut points from both sides, so the mesh
/// stays watertight. A face inside one slab (a gear's end face) is left as it is. Fewer planes are
/// used when the cuts would pass 40,000 triangles.
fn subdivide_across_axis(mesh: &PolyMesh, axis: char, steps: usize, op_id: u32) -> PolyMesh {
    let ax = match axis {
        'x' | 'X' => 0,
        'y' | 'Y' => 1,
        _ => 2,
    };
    let coord = |v: Vec3| [v.x, v.y, v.z][ax];
    let bb = mesh.aabb();
    let (lo, len) = (coord(bb.min), coord(bb.size()));
    let cur = triangulate_for_deform(mesh, op_id);
    let eps = 1e-9 * len.abs().max(1e-9);
    let between = |planes: &[f64], ta: f64, tb: f64| {
        let start = planes.partition_point(|&q| q <= ta.min(tb) + eps);
        let end = planes.partition_point(|&q| q < ta.max(tb) - eps);
        start..end.max(start)
    };
    let span = |m: &PolyMesh, f: &[usize]| {
        let t = [coord(m.verts[f[0]]), coord(m.verts[f[1]]), coord(m.verts[f[2]])];
        (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))
    };
    let mut planes: Vec<f64> = Vec::new();
    for slabs in (1..=steps.clamp(1, 24)).rev() {
        planes = (1..slabs).map(|k| lo + len * k as f64 / slabs as f64).collect();
        let tris: usize = cur
            .faces
            .iter()
            .map(|f| {
                let (t0, t1) = span(&cur, &f.verts);
                2 * between(&planes, t0, t1).len() + 1
            })
            .sum();
        if tris <= 40_000 {
            break;
        }
    }
    subdivide_triangulated_at_planes(cur, axis, &planes, eps, op_id)
}

/// Cut an already-triangulated mesh at explicit strictly-increasing axis coordinates `planes`.
fn subdivide_triangulated_at_planes(
    cur: PolyMesh,
    axis: char,
    planes: &[f64],
    eps: f64,
    op_id: u32,
) -> PolyMesh {
    if planes.is_empty() {
        return cur;
    }
    let ax = match axis {
        'x' | 'X' => 0,
        'y' | 'Y' => 1,
        _ => 2,
    };
    let coord = |v: Vec3| [v.x, v.y, v.z][ax];
    let between = |planes: &[f64], ta: f64, tb: f64| {
        let start = planes.partition_point(|&q| q <= ta.min(tb) + eps);
        let end = planes.partition_point(|&q| q < ta.max(tb) - eps);
        start..end.max(start)
    };
    let span = |m: &PolyMesh, f: &[usize]| {
        let t = [coord(m.verts[f[0]]), coord(m.verts[f[1]]), coord(m.verts[f[2]])];
        (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))
    };

    let mut out = PolyMesh::new();
    out.verts = cur.verts.clone();
    out.materials = cur.materials.clone();
    out.smooth_angle_deg = cur.smooth_angle_deg;
    out.weighted_normals = cur.weighted_normals;
    out.pivot = cur.pivot;
    // The cut points of an edge are consecutive vertices, in rising axis coordinate; keep the first.
    let mut first_cut: HashMap<(usize, usize), usize> = HashMap::new();
    let mut ring: Vec<(usize, f64)> = Vec::new();
    let mut bounds: Vec<f64> = Vec::new();
    let mut piece: Vec<usize> = Vec::new();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for f in &cur.faces {
        let v = [f.verts[0], f.verts[1], f.verts[2]];
        let (t0, t1) = span(&cur, &f.verts);
        let crossed = between(planes, t0, t1);
        tris.clear();
        if crossed.is_empty() {
            tris.push(v);
        } else {
            // The triangle's boundary with its cut points, each with its axis coordinate.
            ring.clear();
            for k in 0..3 {
                let (a, b) = (v[k], v[(k + 1) % 3]);
                let (ta, tb) = (coord(cur.verts[a]), coord(cur.verts[b]));
                ring.push((a, ta));
                let cut = between(planes, ta, tb);
                if cut.is_empty() {
                    continue;
                }
                let first = *first_cut.entry(edge_key(a, b)).or_insert_with(|| {
                    let (lo_p, hi_p, lo_t, hi_t) = if ta <= tb {
                        (cur.verts[a], cur.verts[b], ta, tb)
                    } else {
                        (cur.verts[b], cur.verts[a], tb, ta)
                    };
                    let first = out.verts.len();
                    for &q in &planes[cut.clone()] {
                        out.verts.push(lo_p + (hi_p - lo_p) * ((q - lo_t) / (hi_t - lo_t)));
                    }
                    first
                });
                let ids = (first..first + cut.len()).zip(planes[cut].iter().copied());
                if ta <= tb {
                    ring.extend(ids);
                } else {
                    ring.extend(ids.rev());
                }
            }
            // Each slab holds the ring points within it, in ring order: a convex polygon to fan.
            bounds.clear();
            bounds.push(t0);
            bounds.extend_from_slice(&planes[crossed]);
            bounds.push(t1);
            for w in bounds.windows(2) {
                piece.clear();
                piece.extend(ring.iter().filter(|&&(_, t)| t >= w[0] - eps && t <= w[1] + eps).map(|&(id, _)| id));
                for i in 1..piece.len().saturating_sub(1) {
                    tris.push([piece[0], piece[i], piece[i + 1]]);
                }
            }
        }
        for t in &tris {
            let nf = out.add_face(SmallVec::from_slice(t), op_id, None);
            out.faces[nf].mat_id = f.mat_id;
            out.faces[nf].tags = f.tags.clone();
        }
    }
    out
}

/// True normal-offset Solidify modifier (angle-weighted vertex pseudonormals + miter clamping).
/// Works cleanly on concave L-shapes, curved vaults, and open shells without AABB distortion!
/// When `open_top == true` on a closed solid, removes top faces (`normal.z > 0.85` at `z_max`) first,
/// then offsets the remaining shell along exact vertex pseudonormals and bridges the rim cleanly.
pub fn solidify_mesh(
    mesh: &PolyMesh,
    thickness: f64,
    offset: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if thickness.abs() < 1e-9 {
        return Err("solidify thickness must be non-zero".into());
    }
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("solidify: empty mesh".into());
    }

    let bb = mesh.aabb();
    let z_tol = (1e-4 * bb.size().z).max(1e-9);
    let mut keep_faces: Vec<usize> = Vec::with_capacity(mesh.faces.len());
    let mut skipped_top = 0usize;
    for (fi, f) in mesh.faces.iter().enumerate() {
        if open_top {
            let n = mesh.face_normal(fi);
            let z_avg = f.verts.iter().map(|&vi| mesh.verts[vi].z).sum::<f64>() / (f.verts.len().max(1) as f64);
            let all_at_top = f.verts.iter().all(|&vi| (mesh.verts[vi].z - bb.max.z).abs() < z_tol);
            if (n.z > 0.85 && (z_avg - bb.max.z).abs() < z_tol) || (n.len_sq() < 1e-12 && all_at_top) {
                skipped_top += 1;
                continue;
            }
        }
        keep_faces.push(fi);
    }
    if open_top && skipped_top == 0 {
        return Err("open_top=true found no flat top face to open (cut a flat top first or pass open_top=false)".into());
    }
    if keep_faces.is_empty() {
        return Err("solidify: no faces left after removing top".into());
    }

    // Compute angle-weighted vertex pseudonormals & even-thickness miter scale factor
    let nv = mesh.verts.len();
    let mut v_norm = vec![Vec3::ZERO; nv];
    let mut v_face_normals: Vec<SmallVec<[Vec3; 6]>> = vec![SmallVec::new(); nv];
    let mut keep_normals: Vec<Vec3> = Vec::with_capacity(keep_faces.len());

    for &fi in &keep_faces {
        let f = &mesh.faces[fi];
        let fnrm = mesh.face_normal(fi);
        keep_normals.push(fnrm);
        if fnrm.len_sq() < 1e-12 { continue; }
        let k = f.verts.len();
        if k >= 3 {
            let mut e1 = (mesh.verts[f.verts[k - 1]] - mesh.verts[f.verts[0]]).normalized();
            for ci in 0..k {
                let vi = f.verts[ci];
                let p = mesh.verts[vi];
                let next = mesh.verts[f.verts[if ci + 1 < k { ci + 1 } else { 0 }]];
                let e2 = (next - p).normalized();
                let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
                v_norm[vi] += fnrm * ang;
                v_face_normals[vi].push(fnrm);
                e1 = -e2;
            }
        }
    }

    // Even-thickness offset: d_v = thickness / mean(dot(n_v, n_f)), miter-clamped to [1.0, 2.2]
    let mut v_disp = vec![Vec3::ZERO; nv];
    for vi in 0..nv {
        let n = v_norm[vi].normalized();
        if n.len_sq() < 1e-12 {
            continue;
        }
        let mut min_dot = 1.0f64;
        for &fnrm in &v_face_normals[vi] {
            let d = n.dot(fnrm);
            if d > 0.1 {
                min_dot = min_dot.min(d);
            }
        }
        let miter = (1.0 / min_dot.max(0.45)).clamp(1.0, 2.2);
        v_disp[vi] = n * (thickness * miter);
    }

    // offset in [-1.0, +1.0]: -1.0 = inward only, 0.0 = centered, +1.0 = outward only
    let off = offset.clamp(-1.0, 1.0);
    let outer_fac = (off + 1.0) * 0.5;
    let inner_fac = (off - 1.0) * 0.5;

    let mut out = PolyMesh::new();
    out.verts.reserve(nv * 2);
    out.faces.reserve(keep_faces.len() * 2 + 16);
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;

    // Precompute exact offset analytic surfaces for outer (`outer_fac`) and inner (`inner_fac`) shells.
    let mut outer_surf_map: Vec<Option<u32>> = vec![None; mesh.surfaces.len()];
    let mut inner_surf_map: Vec<Option<u32>> = vec![None; mesh.surfaces.len()];
    let mut outer_surf_neg_map: Vec<Option<u32>> = vec![None; mesh.surfaces.len()];
    let mut inner_surf_neg_map: Vec<Option<u32>> = vec![None; mesh.surfaces.len()];
    if !mesh.surfaces.is_empty() {
        for (idx, s) in mesh.surfaces.iter().enumerate() {
            if let Some(os) = s.offset(thickness * outer_fac) {
                outer_surf_map[idx] = Some(out.add_surface(os));
            }
            if let Some(is) = s.offset(thickness * inner_fac) {
                inner_surf_map[idx] = Some(out.add_surface(is));
            }
            if let Some(os_n) = s.offset(-thickness * outer_fac) {
                outer_surf_neg_map[idx] = Some(out.add_surface(os_n));
            }
            if let Some(is_n) = s.offset(-thickness * inner_fac) {
                inner_surf_neg_map[idx] = Some(out.add_surface(is_n));
            }
        }
    }

    let mut outer_map: Vec<Option<usize>> = vec![None; nv];
    let mut inner_map: Vec<Option<usize>> = vec![None; nv];

    for &fi in &keep_faces {
        for &vi in &mesh.faces[fi].verts {
            if outer_map[vi].is_none() {
                let p_out = mesh.verts[vi] + v_disp[vi] * outer_fac;
                let p_in = mesh.verts[vi] + v_disp[vi] * inner_fac;
                outer_map[vi] = Some(out.add_vert(p_out));
                inner_map[vi] = Some(out.add_vert(p_in));
            }
        }
    }

    // Track directed boundary edges of the kept face set via O(V + E) counting buckets (zero BTreeMap).
    let outer_tag = crate::mesh::Tag::from("outer");
    let cavity_tag = crate::mesh::Tag::from("cavity");
    let rim_tag = crate::mesh::Tag::from("rim");
    let mut edge_counts = vec![0u32; nv];
    let mut total_he = 0usize;
    let mut has_pinched_face = false;
    let mut turned_inside_out = false;
    for (kfi, &fi) in keep_faces.iter().enumerate() {
        let f = &mesh.faces[fi];
        let k = f.verts.len();
        // Outer shell face (original winding)
        let mut ov: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
        let mut iv: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
        for &vi in &f.verts {
            ov.push(outer_map[vi].expect("kept-face vertex mapped to outer shell"));
            iv.push(inner_map[vi].expect("kept-face vertex mapped to inner shell"));
        }
        let ofi = out.add_face_with_tag(ov, op_id, Some(&outer_tag));
        out.faces[ofi].mat_id = f.mat_id;
        for t in &f.tags { out.faces[ofi].add_tag(t.clone()); }
        if let Some(sr) = f.surface {
            let oid = if sr.same_sense {
                outer_surf_map.get(sr.id as usize).copied().flatten()
            } else {
                outer_surf_neg_map.get(sr.id as usize).copied().flatten()
            };
            if let Some(id) = oid {
                out.faces[ofi].surface = Some(SurfaceRef::new(id, sr.same_sense));
            }
        }

        // Inner shell face (reversed winding)
        iv.reverse();
        let ifi = out.add_face_with_tag(iv, op_id, Some(&cavity_tag));
        out.faces[ifi].mat_id = f.mat_id;
        if let Some(sr) = f.surface {
            let iid = if sr.same_sense {
                inner_surf_map.get(sr.id as usize).copied().flatten()
            } else {
                inner_surf_neg_map.get(sr.id as usize).copied().flatten()
            };
            if let Some(id) = iid {
                out.faces[ifi].surface = Some(SurfaceRef::new(id, !sr.same_sense));
            }
        }

        // Guard against excessive thickness folding/inverting outer or inner offset faces
        let orig_n = keep_normals[kfi];
        if orig_n.len_sq() > 1e-12 {
            let out_n = out.face_normal(ofi);
            let in_n = out.face_normal(ifi);
            if out_n.dot(orig_n) <= 1e-4 {
                return Err(format!(
                    "solidify thickness ({thickness}) inverts outer offset faces / self-intersects; reduce thickness"
                ));
            }
            if in_n.len_sq() < 1e-12 {
                has_pinched_face = true;
            } else if (-in_n).dot(orig_n) <= 1e-4 {
                // On densely sampled solids with flat Z caps (e.g. smooth lofts/revolves where
                // vertical ring spacing <= wall thickness), 1-to-1 vertex-miter offset pushes the
                // bottom/top cap rim past the adjacent side ring even though the surface curvature
                // easily accommodates `thickness`. Fall back to offsetting the side walls with
                // side-only normals and trimming/capping the inner cavity at the exact offset Z plane(s).
                if thickness > 0.0 && inner_fac < -1e-9 {
                    if let Some(trimmed) = solidify_trimmed_z_caps(
                        mesh,
                        &keep_faces,
                        &v_disp,
                        thickness,
                        outer_fac,
                        inner_fac,
                        open_top,
                        op_id,
                    ) {
                        return Ok(trimmed);
                    }
                }
                return Err(format!(
                    "solidify thickness ({thickness}) inverts offset faces / self-intersects; reduce thickness"
                ));
            }
        }

        for ci in 0..k {
            let a = f.verts[ci];
            let b = f.verts[if ci + 1 < k { ci + 1 } else { 0 }];
            edge_counts[a.min(b)] += 1;
            total_he += 1;

            // A rim can fold past the axis without flipping a face normal or
            // producing a detectable intersection. Check before welding changes
            // vertex IDs, but preserve the existing intersection error below.
            if !turned_inside_out && inner_fac != 0.0 {
                let orig = mesh.verts[b] - mesh.verts[a];
                let len_sq = orig.len_sq();
                let ia = inner_map[a].expect("kept-face vertex mapped to inner shell");
                let ib = inner_map[b].expect("kept-face vertex mapped to inner shell");
                turned_inside_out = len_sq >= 1e-18
                    && (out.verts[ib] - out.verts[ia]).dot(orig) < -1e-9 * len_sq;
            }
        }
    }

    // Bridge every naked boundary half-edge (a -> b used once where b -> a is absent) in ascending (a, b) order.
    let mut fill = vec![0u32; nv];
    let mut acc = 0u32;
    for u in 0..nv {
        fill[u] = acc;
        acc += edge_counts[u];
    }
    let mut grouped: Vec<(u32, u8)> = vec![(0, 0); total_he];
    for &fi in &keep_faces {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for ci in 0..k {
            let a = fv[ci];
            let b = fv[if ci + 1 < k { ci + 1 } else { 0 }];
            let (u, v, dir_bit) = if a <= b { (a, b, 1u8) } else { (b, a, 2u8) };
            let pos = fill[u] as usize;
            fill[u] = (pos + 1) as u32;
            grouped[pos] = (v as u32, dir_bit);
        }
    }
    let mut rim_edges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    for (u, &end_u32) in fill.iter().enumerate() {
        let end = end_u32 as usize;
        let bucket = &mut grouped[start..end];
        start = end;
        if bucket.is_empty() {
            continue;
        }
        if bucket.len() <= 16 {
            for idx in 1..bucket.len() {
                let cur = bucket[idx];
                let mut j = idx;
                while j > 0 && bucket[j - 1].0 > cur.0 {
                    bucket[j] = bucket[j - 1];
                    j -= 1;
                }
                bucket[j] = cur;
            }
        } else {
            bucket.sort_unstable_by_key(|&(v, _)| v);
        }
        let mut i = 0;
        let len = bucket.len();
        while i < len {
            let v = bucket[i].0 as usize;
            let mut fwd = 0u32;
            let mut rev = 0u32;
            let mut j = i;
            while j < len && bucket[j].0 as usize == v {
                if bucket[j].1 == 1 {
                    fwd += 1;
                } else {
                    rev += 1;
                }
                j += 1;
            }
            if u != v {
                if fwd == 1 && rev == 0 {
                    rim_edges.push((u, v));
                } else if rev == 1 && fwd == 0 {
                    rim_edges.push((v, u));
                }
            }
            i = j;
        }
    }
    rim_edges.sort_unstable();
    for (a, b) in rim_edges {
        let oa = outer_map[a].expect("boundary vertex mapped to outer shell");
        let ob = outer_map[b].expect("boundary vertex mapped to outer shell");
        let ib = inner_map[b].expect("boundary vertex mapped to inner shell");
        let ia = inner_map[a].expect("boundary vertex mapped to inner shell");
        // Outer face uses (oa -> ob), inner reversed face uses (ib -> ia), so rim uses (ob -> oa -> ia -> ib)
        out.add_face_with_tag(smallvec![ob, oa, ia, ib], op_id, Some(&rim_tag));
    }

    if has_pinched_face {
        let tol = (bb.size().len() * 1e-7).clamp(1e-9, 1e-6);
        out.weld_and_clean(tol);
    }

    out.ensure_outward_winding();
    if out.faces.len() <= 8_000 {
        if crate::boolean::has_self_intersections(&out) {
            return Err(format!(
                "solidify thickness ({thickness}) produces a self-intersecting shell; reduce thickness"
            ));
        }
        out.add_certificates(true, false);
    }
    if turned_inside_out {
        return Err(format!(
            "solidify thickness ({thickness}) turns the inner wall inside out. Reduce the thickness"
        ));
    }
    Ok(out)
}

/// Check whether two 2D segments `(a, b)` and `(c, d)` properly cross.
#[inline]
fn segs_intersect_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let orient = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| -> f64 {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

/// Returns `true` if a closed 2D polygon loop has any non-adjacent self-intersecting edges.
fn loop_self_intersects_2d(pts: &[(f64, f64)]) -> bool {
    let n = pts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if segs_intersect_2d(a, b, c, d) {
                return true;
            }
        }
    }
    false
}

/// Clip an open triangle mesh (with original face normals) against half-space `dir · p <= d_plane`
/// (with `dir = ±Z`), cap the resulting open loop(s) on `z = z_plane` with outward normal `+dir`,
/// and preserve the vertex-index map for untouched vertices (e.g. open-top rim vertices).
fn clip_and_cap_wall_z(
    wall: &PolyMesh,
    orig_normals: &[Vec3],
    orig_to_wall: &mut [Option<usize>],
    z_plane: f64,
    keep_above: bool,
    cap_mat_id: u16,
    op_id: u32,
) -> Option<(PolyMesh, Vec<Vec3>)> {
    let bb = wall.aabb();
    if !bb.is_valid() {
        return None;
    }
    let eps = (1e-6 * bb.size().len()).max(1e-10);
    let dir = if keep_above { -Vec3::Z } else { Vec3::Z };
    let sd: Vec<f64> = wall
        .verts
        .iter()
        .map(|v| if keep_above { z_plane - v.z } else { v.z - z_plane })
        .collect();

    let mut out = PolyMesh::new();
    out.materials = wall.materials.clone();
    let mut out_normals: Vec<Vec3> = Vec::with_capacity(wall.faces.len());
    let mut vert_map: Vec<Option<usize>> = vec![None; wall.verts.len()];
    let mut edge_cut: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();

    let get_kept_v = |vi: usize, vert_map: &mut [Option<usize>], out: &mut PolyMesh| -> usize {
        if let Some(id) = vert_map[vi] {
            return id;
        }
        let mut p = wall.verts[vi];
        if sd[vi].abs() <= eps {
            p.z = z_plane;
        }
        let id = out.add_vert(p);
        vert_map[vi] = Some(id);
        id
    };
    let get_cut_v = |u: usize,
                     v: usize,
                     edge_cut: &mut std::collections::BTreeMap<(usize, usize), usize>,
                     vert_map: &mut [Option<usize>],
                     out: &mut PolyMesh| -> usize {
        if sd[u].abs() <= eps {
            return get_kept_v(u, vert_map, out);
        }
        if sd[v].abs() <= eps {
            return get_kept_v(v, vert_map, out);
        }
        let key = edge_key(u, v);
        if let Some(&id) = edge_cut.get(&key) {
            return id;
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        let t = (sd[a] / (sd[a] - sd[b])).clamp(0.0, 1.0);
        let mut p = wall.verts[a].lerp(wall.verts[b], t);
        p.z = z_plane;
        let id = out.add_vert(p);
        edge_cut.insert(key, id);
        id
    };

    for (fi, f) in wall.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            continue;
        }
        let tri = [f.verts[0], f.verts[1], f.verts[2]];
        let orig_n = orig_normals[fi];
        let mat_id = f.mat_id;
        let emit = |out: &mut PolyMesh, out_normals: &mut Vec<Vec3>, a: usize, b: usize, c: usize| -> bool {
            if a == b || b == c || c == a {
                return true;
            }
            let n = (out.verts[b] - out.verts[a]).cross(out.verts[c] - out.verts[a]);
            let nl = n.len();
            if nl > 1e-14 && orig_n.len_sq() > 1e-12 && (n / nl).dot(orig_n) <= 1e-4 {
                return false;
            }
            let id = out.add_face(smallvec![a, b, c], op_id, None);
            out.faces[id].mat_id = mat_id;
            out_normals.push(orig_n);
            true
        };

        let kept = [sd[tri[0]] <= eps, sd[tri[1]] <= eps, sd[tri[2]] <= eps];
        let n_kept = kept.iter().filter(|&&k| k).count();
        match n_kept {
            0 => {}
            3 => {
                if sd[tri[0]] < -eps || sd[tri[1]] < -eps || sd[tri[2]] < -eps {
                    let a = get_kept_v(tri[0], &mut vert_map, &mut out);
                    let b = get_kept_v(tri[1], &mut vert_map, &mut out);
                    let c = get_kept_v(tri[2], &mut vert_map, &mut out);
                    if !emit(&mut out, &mut out_normals, a, b, c) {
                        return None;
                    }
                }
            }
            1 => {
                let k = if kept[0] { 0 } else if kept[1] { 1 } else { 2 };
                let a_orig = tri[k];
                let b_orig = tri[(k + 1) % 3];
                let c_orig = tri[(k + 2) % 3];
                if sd[a_orig] < -eps {
                    let a = get_kept_v(a_orig, &mut vert_map, &mut out);
                    let p_ab = get_cut_v(a_orig, b_orig, &mut edge_cut, &mut vert_map, &mut out);
                    let p_ac = get_cut_v(a_orig, c_orig, &mut edge_cut, &mut vert_map, &mut out);
                    if !emit(&mut out, &mut out_normals, a, p_ab, p_ac) {
                        return None;
                    }
                }
            }
            2 => {
                let c_pos = if !kept[0] { 0 } else if !kept[1] { 1 } else { 2 };
                let a_orig = tri[(c_pos + 1) % 3];
                let b_orig = tri[(c_pos + 2) % 3];
                let c_orig = tri[c_pos];
                if sd[a_orig].abs() <= eps && sd[b_orig].abs() <= eps {
                    continue;
                }
                let a = get_kept_v(a_orig, &mut vert_map, &mut out);
                let b = get_kept_v(b_orig, &mut vert_map, &mut out);
                let p_bc = get_cut_v(b_orig, c_orig, &mut edge_cut, &mut vert_map, &mut out);
                let p_ac = get_cut_v(a_orig, c_orig, &mut edge_cut, &mut vert_map, &mut out);
                if !emit(&mut out, &mut out_normals, a, b, p_bc) {
                    return None;
                }
                if !emit(&mut out, &mut out_normals, a, p_bc, p_ac) {
                    return None;
                }
            }
            _ => unreachable!(),
        }
    }

    if out.faces.is_empty() {
        return None;
    }

    for slot in orig_to_wall.iter_mut() {
        *slot = slot.and_then(|old_vi| vert_map[old_vi]);
    }

    let plane_tol = (2.0 * eps).max(1e-9);
    let mut directed: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for f in &out.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            *directed.entry((u, v)).or_insert(0) += 1;
        }
    }
    let mut next_map: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    let mut boundary_count = 0usize;
    for (&(u, v), &cnt) in &directed {
        let rev_cnt = directed.get(&(v, u)).copied().unwrap_or(0);
        if cnt > rev_cnt
            && (out.verts[u].z - z_plane).abs() <= plane_tol
            && (out.verts[v].z - z_plane).abs() <= plane_tol
        {
            if cnt - rev_cnt != 1 {
                return None;
            }
            next_map.entry(v).or_default().push(u);
            boundary_count += 1;
        }
    }
    if boundary_count < 3 {
        return None;
    }

    let bu = Vec3::X;
    let bv = dir.cross(bu);
    let proj2d = |vi: usize| -> (f64, f64) { (out.verts[vi].dot(bu), out.verts[vi].dot(bv)) };

    let mut loops: Vec<Vec<usize>> = Vec::new();
    while let Some((&start, nexts)) = next_map.iter().find(|(_, vs)| !vs.is_empty()) {
        let first_next = nexts[0];
        let mut loop_v = vec![start];
        if let Some(vs) = next_map.get_mut(&start) {
            vs.remove(0);
        }
        let mut prev = start;
        let mut cur = first_next;
        let mut guard = boundary_count + 2;
        while cur != start && guard > 0 {
            guard -= 1;
            loop_v.push(cur);
            let cands = next_map.get_mut(&cur)?;
            if cands.is_empty() {
                return None;
            }
            let pick = if cands.len() == 1 {
                0
            } else {
                let p_prev = proj2d(prev);
                let p_cur = proj2d(cur);
                let in_ang = (p_prev.1 - p_cur.1).atan2(p_prev.0 - p_cur.0);
                let mut best_i = 0usize;
                let mut best_ang = f64::INFINITY;
                for (ci, &nv) in cands.iter().enumerate() {
                    let pn = proj2d(nv);
                    let ang = (pn.1 - p_cur.1).atan2(pn.0 - p_cur.0);
                    let mut diff = ang - in_ang;
                    while diff <= 0.0 {
                        diff += std::f64::consts::TAU;
                    }
                    if diff < best_ang {
                        best_ang = diff;
                        best_i = ci;
                    }
                }
                best_i
            };
            let nxt = cands.remove(pick);
            prev = cur;
            cur = nxt;
        }
        if cur != start || loop_v.len() < 3 {
            return None;
        }
        loops.push(loop_v);
    }

    type OuterLoop2d = (Vec<(f64, f64)>, Vec<usize>, f64);
    let mut outers: Vec<OuterLoop2d> = Vec::new();
    let mut holes: Vec<crate::curves::HoleLoop2d> = Vec::new();
    for lv in loops {
        let pts: Vec<(f64, f64)> = lv.iter().map(|&vi| proj2d(vi)).collect();
        if loop_self_intersects_2d(&pts) {
            return None;
        }
        let area = crate::curves::poly_area_2d(&pts);
        if area > 1e-12 {
            outers.push((pts, lv, area));
        } else if area < -1e-12 {
            holes.push((pts, lv));
        }
    }
    if outers.is_empty() {
        return None;
    }

    let mut assigned_holes: Vec<Vec<crate::curves::HoleLoop2d>> = vec![Vec::new(); outers.len()];
    for (h_pts, h_idx) in holes {
        let probe = h_pts[0];
        let mut best_outer: Option<(usize, f64)> = None;
        for (oi, (o_pts, _, o_area)) in outers.iter().enumerate() {
            if crate::curves::pt_in_poly_2d(probe, o_pts)
                && best_outer.is_none_or(|(_, ba)| *o_area < ba)
            {
                best_outer = Some((oi, *o_area));
            }
        }
        let oi = best_outer?.0;
        assigned_holes[oi].push((h_pts, h_idx));
    }

    for ((o_pts, o_idx, _), o_holes) in outers.into_iter().zip(assigned_holes) {
        let cap_tris = crate::curves::triangulate_polygon_with_holes_2d(&o_pts, &o_idx, &o_holes);
        if cap_tris.is_empty() {
            return None;
        }
        for [a, b, c] in cap_tris {
            let fi = out.add_face(smallvec![a, b, c], op_id, None);
            out.faces[fi].mat_id = cap_mat_id;
            out_normals.push(dir);
        }
    }

    Some((out, out_normals))
}

/// Planar-trimmed cavity fallback for `solidify_mesh` on solids with flat Z bottom/top caps
/// meeting densely spaced side rings (where 1-to-1 vertex-miter offset folds the cap rim past
/// the adjacent side ring). Offsets side faces along side-only pseudonormals and trims/caps the
/// inner cavity at exact offset Z planes (`z_min + inward` / `z_max - inward`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal solidify cap-trimming helper taking precomputed shell offsets"
)]
fn solidify_trimmed_z_caps(
    mesh: &PolyMesh,
    keep_faces: &[usize],
    outer_v_disp: &[Vec3],
    thickness: f64,
    outer_fac: f64,
    inner_fac: f64,
    open_top: bool,
    op_id: u32,
) -> Option<PolyMesh> {
    let bb = mesh.aabb();
    let z_tol = (1e-4 * bb.size().z).max(1e-9);
    let inward = thickness * (-inner_fac);
    if inward <= 1e-12 || inward >= bb.size().z - 2.0 * z_tol {
        return None;
    }

    let mut bot_faces: Vec<usize> = Vec::new();
    let mut top_faces: Vec<usize> = Vec::new();
    let mut side_faces: Vec<usize> = Vec::with_capacity(keep_faces.len());
    for &fi in keep_faces {
        let f = &mesh.faces[fi];
        let n = mesh.face_normal(fi);
        let z_avg = f.verts.iter().map(|&vi| mesh.verts[vi].z).sum::<f64>() / (f.verts.len().max(1) as f64);
        let all_bot = f.verts.iter().all(|&vi| (mesh.verts[vi].z - bb.min.z).abs() < z_tol);
        let all_top = f.verts.iter().all(|&vi| (mesh.verts[vi].z - bb.max.z).abs() < z_tol);
        if (n.z < -0.85 && (z_avg - bb.min.z).abs() < z_tol) || (n.len_sq() < 1e-12 && all_bot) {
            bot_faces.push(fi);
        } else if !open_top
            && ((n.z > 0.85 && (z_avg - bb.max.z).abs() < z_tol) || (n.len_sq() < 1e-12 && all_top))
        {
            top_faces.push(fi);
        } else {
            side_faces.push(fi);
        }
    }
    if side_faces.is_empty() || (bot_faces.is_empty() && top_faces.is_empty()) {
        return None;
    }

    let z_floor = if !bot_faces.is_empty() { Some(bb.min.z + inward) } else { None };
    let z_ceil = if !top_faces.is_empty() { Some(bb.max.z - inward) } else { None };
    if let (Some(zf), Some(zc)) = (z_floor, z_ceil) {
        if zf >= zc - 2.0 * z_tol {
            return None;
        }
    }

    let nv = mesh.verts.len();
    let mut v_norm = vec![Vec3::ZERO; nv];
    let mut v_face_normals: Vec<Vec<Vec3>> = vec![Vec::new(); nv];
    for &fi in &side_faces {
        let f = &mesh.faces[fi];
        let fnrm = mesh.face_normal(fi);
        if fnrm.len_sq() < 1e-12 {
            continue;
        }
        let k = f.verts.len();
        for ci in 0..k {
            let vi = f.verts[ci];
            let p = mesh.verts[vi];
            let prev = mesh.verts[f.verts[(ci + k - 1) % k]];
            let next = mesh.verts[f.verts[(ci + 1) % k]];
            let e1 = (prev - p).normalized();
            let e2 = (next - p).normalized();
            let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
            v_norm[vi] += fnrm * ang;
            v_face_normals[vi].push(fnrm);
        }
    }
    let mut v_disp_side = vec![Vec3::ZERO; nv];
    for vi in 0..nv {
        let n = v_norm[vi].normalized();
        if n.len_sq() < 1e-12 {
            continue;
        }
        let mut min_dot = 1.0f64;
        for &fnrm in &v_face_normals[vi] {
            let d = n.dot(fnrm);
            if d > 0.1 {
                min_dot = min_dot.min(d);
            }
        }
        let miter = (1.0 / min_dot.max(0.45)).clamp(1.0, 2.2);
        v_disp_side[vi] = n * (thickness * miter);
    }

    let mut wall = PolyMesh::new();
    wall.materials = mesh.materials.clone();
    let mut orig_to_wall: Vec<Option<usize>> = vec![None; nv];
    let mut wall_orig_normals: Vec<Vec3> = Vec::with_capacity(side_faces.len() * 2);
    for &fi in &side_faces {
        let f = &mesh.faces[fi];
        let mat_id = f.mat_id;
        for [a, b, c] in mesh.triangulate_face(fi) {
            let orig_n = (mesh.verts[b] - mesh.verts[a])
                .cross(mesh.verts[c] - mesh.verts[a])
                .normalized();
            let mut tv = [0usize; 3];
            for (slot, &vi) in [a, b, c].iter().enumerate() {
                tv[slot] = match orig_to_wall[vi] {
                    Some(id) => id,
                    None => {
                        let p_in = mesh.verts[vi] + v_disp_side[vi] * inner_fac;
                        let id = wall.add_vert(p_in);
                        orig_to_wall[vi] = Some(id);
                        id
                    }
                };
            }
            let nfi = wall.add_face(smallvec![tv[0], tv[1], tv[2]], op_id, None);
            wall.faces[nfi].mat_id = mat_id;
            wall_orig_normals.push(orig_n);
        }
    }

    if let Some(zf) = z_floor {
        let bot_mat = mesh.faces[bot_faces[0]].mat_id;
        let (clipped, normals) =
            clip_and_cap_wall_z(&wall, &wall_orig_normals, &mut orig_to_wall, zf, true, bot_mat, op_id)?;
        wall = clipped;
        wall_orig_normals = normals;
    }
    if let Some(zc) = z_ceil {
        let top_mat = mesh.faces[top_faces[0]].mat_id;
        let (clipped, normals) =
            clip_and_cap_wall_z(&wall, &wall_orig_normals, &mut orig_to_wall, zc, false, top_mat, op_id)?;
        wall = clipped;
        let _ = normals;
    }

    let mut out = PolyMesh::new();
    out.verts.reserve(nv * 2);
    out.faces.reserve(keep_faces.len() * 2 + 16);
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;

    let mut outer_map: Vec<Option<usize>> = vec![None; nv];
    let mut dir_count: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for &fi in keep_faces {
        let f = &mesh.faces[fi];
        let k = f.verts.len();
        let mut ov: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
        for &vi in &f.verts {
            let oid = match outer_map[vi] {
                Some(id) => id,
                None => {
                    let p_out = mesh.verts[vi] + outer_v_disp[vi] * outer_fac;
                    let id = out.add_vert(p_out);
                    outer_map[vi] = Some(id);
                    id
                }
            };
            ov.push(oid);
        }
        let ofi = out.add_face(ov, op_id, Some("outer"));
        out.faces[ofi].mat_id = f.mat_id;
        for t in &f.tags {
            out.faces[ofi].add_tag(t.clone());
        }
        let orig_n = mesh.face_normal(fi);
        if orig_n.len_sq() > 1e-12 && out.face_normal(ofi).dot(orig_n) <= 1e-4 {
            return None;
        }
        for ci in 0..k {
            let a = f.verts[ci];
            let b = f.verts[(ci + 1) % k];
            *dir_count.entry((a, b)).or_insert(0) += 1;
        }
    }

    let inner_base = out.verts.len();
    for &v in &wall.verts {
        out.add_vert(v);
    }
    for f in &wall.faces {
        let mut iv: SmallVec<[usize; 4]> = f.verts.iter().map(|&vi| inner_base + vi).collect();
        iv.reverse();
        let ifi = out.add_face(iv, op_id, Some("cavity"));
        out.faces[ifi].mat_id = f.mat_id;
    }

    for (&(a, b), &cnt) in &dir_count {
        if cnt == 1 && !dir_count.contains_key(&(b, a)) {
            let oa = outer_map[a]?;
            let ob = outer_map[b]?;
            let ia = inner_base + orig_to_wall[a]?;
            let ib = inner_base + orig_to_wall[b]?;
            out.add_face(smallvec![ob, oa, ia, ib], op_id, Some("rim"));
        }
    }

    out.ensure_outward_winding();
    let inv = crate::MeshInvariants::compute(&out);
    if !inv.watertight
        || !inv.consistent_winding
        || inv.non_manifold_edges != 0
        || inv.boundary_edges != 0
        || inv.signed_volume <= 0.0
    {
        return None;
    }
    if crate::boolean::check_self_intersections(&out, 4_000_000) == crate::boolean::OverlapCheck::Overlap {
        return None;
    }
    Some(out)
}

/// x, y or z in either case, as mirror and align take it. Any other letter used to mean z.
fn check_axis(axis: char) -> Result<(), String> {
    match axis.to_ascii_lowercase() {
        'x' | 'y' | 'z' => Ok(()),
        _ => Err(format!("invalid deform axis '{axis}' (use x, y, z)")),
    }
}

/// Compute connected face groups and their signed volumes before a vertex-moving deform.
fn capture_shell_signs(mesh: &PolyMesh) -> Vec<(Vec<usize>, f64)> {
    crate::boolean::connected_face_groups(mesh)
        .into_iter()
        .map(|faces| {
            let vol = component_signed_volume(mesh, &faces);
            (faces, vol)
        })
        .collect()
}

fn component_signed_volume(mesh: &PolyMesh, faces: &[usize]) -> f64 {
    let mut bb = crate::math::Aabb::empty();
    for &fi in faces {
        for &vi in &mesh.faces[fi].verts {
            bb.include(mesh.verts[vi]);
        }
    }
    if !bb.is_valid() {
        return 0.0;
    }
    let orig = bb.min;
    let mut vol6 = 0.0;
    for &fi in faces {
        for [a, b, c] in mesh.triangulate_face(fi) {
            let va = mesh.verts[a] - orig;
            let vb = mesh.verts[b] - orig;
            let vc = mesh.verts[c] - orig;
            vol6 += va.dot(vb.cross(vc));
        }
    }
    vol6 / 6.0
}

/// Flip any deformed component whose signed volume reversed sign relative to its pre-deform
/// orientation (e.g. when `bend` pushes a shell past the bend center into negative radius),
/// while preserving legitimate inward cavities that started with negative signed volume.
fn restore_deformed_shell_winding(mesh: &mut PolyMesh, pre_shells: &[(Vec<usize>, f64)]) {
    if pre_shells.len() <= 1 {
        mesh.ensure_outward_winding();
        return;
    }
    for (faces, orig_vol) in pre_shells {
        if orig_vol.abs() <= 1e-18 {
            continue;
        }
        let new_vol = component_signed_volume(mesh, faces);
        if (*orig_vol > 0.0 && new_vol < 0.0) || (*orig_vol < 0.0 && new_vol > 0.0) {
            for &fi in faces {
                mesh.faces[fi].verts.reverse();
                if !mesh.faces[fi].uvs.is_empty() {
                    mesh.faces[fi].uvs.reverse();
                }
                if !mesh.faces[fi].colors.is_empty() {
                    mesh.faces[fi].colors.reverse();
                }
            }
        }
    }
}

/// Linear affine shear along `axis`, displacing vertices along `dir` by `(coord(axis) - min_axis) * factor`.
/// Keeps the `min_axis` face planted while leaning the part along `dir`, preserving volume and watertightness.
pub fn deform_shear(
    mesh: &PolyMesh,
    axis: char,
    dir: char,
    factor: f64,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    check_axis(axis)?;
    check_axis(dir)?;
    let ax = axis.to_ascii_lowercase();
    let dr = dir.to_ascii_lowercase();
    if ax == dr {
        return Err(format!(
            "deform('shear'): shear direction '{dir}' must differ from axis '{axis}'"
        ));
    }
    if !factor.is_finite() {
        return Err(format!(
            "deform('shear'): factor must be finite (got {factor})"
        ));
    }
    if mesh.faces.is_empty() {
        return Err("deform: empty mesh".into());
    }
    let mut out = if subdivs > 0 {
        subdivide_across_axis(mesh, axis, subdivs.clamp(2, 24), op_id)
    } else {
        let mut cloned = mesh.clone();
        cloned.clear_surfaces();
        cloned
    };
    let pre_shells = capture_shell_signs(&out);
    let bb = out.aabb();
    let min_t = match ax {
        'x' => bb.min.x,
        'y' => bb.min.y,
        _ => bb.min.z,
    };
    for v in &mut out.verts {
        let t = match ax {
            'x' => v.x,
            'y' => v.y,
            _ => v.z,
        };
        let shift = (t - min_t) * factor;
        match dr {
            'x' => v.x += shift,
            'y' => v.y += shift,
            _ => v.z += shift,
        }
    }
    restore_deformed_shell_winding(&mut out, &pre_shells);
    Ok(out)
}

/// Non-linear Simple Deform modifiers (`bend`, `twist`, `taper`, `shear`) matching Blender's SimpleDeform math.
pub fn deform_simple(
    mesh: &PolyMesh,
    mode: &str,
    axis: char,
    angle_deg: f64,
    factor: f64,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mode.eq_ignore_ascii_case("shear") {
        let default_dir = match axis.to_ascii_lowercase() {
            'x' | 'y' => 'z',
            _ => 'x',
        };
        return deform_shear(mesh, axis, default_dir, factor, subdivs, op_id);
    }
    check_axis(axis)?;
    if mesh.faces.is_empty() {
        return Err("deform: empty mesh".into());
    }
    let m_low = mode.to_lowercase();
    let auto_steps = if subdivs > 0 {
        subdivs.clamp(2, 24)
    } else if m_low == "taper" {
        8
    } else {
        ((angle_deg.abs() / 12.0).ceil() as usize).clamp(8, 24)
    };

    // Subdivide along longitudinal axis for smooth curvature
    let mut out = subdivide_across_axis(mesh, axis, auto_steps, op_id);
    let pre_shells = capture_shell_signs(&out);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    match m_low.as_str() {
        "twist" => {
            let total_rad = angle_deg.to_radians();
            for v in &mut out.verts {
                let rel = *v - c;
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t - 0.5,
                    'y' | 'Y' => (v.y - min_t) / span_t - 0.5,
                    _ => (v.z - min_t) / span_t - 0.5,
                };
                let (s, cs) = (u * total_rad).sin_cos();
                *v = match axis {
                    'x' | 'X' => Vec3::new(v.x, c.y + rel.y * cs - rel.z * s, c.z + rel.y * s + rel.z * cs),
                    'y' | 'Y' => Vec3::new(c.x + rel.x * cs + rel.z * s, v.y, c.z - rel.x * s + rel.z * cs),
                    _ => Vec3::new(c.x + rel.x * cs - rel.y * s, c.y + rel.x * s + rel.y * cs, v.z),
                };
            }
        }
        "taper" => {
            let k = factor.clamp(-0.95, 4.0);
            for v in &mut out.verts {
                let u = match axis {
                    'x' | 'X' => (v.x - min_t) / span_t,
                    'y' | 'Y' => (v.y - min_t) / span_t,
                    _ => (v.z - min_t) / span_t,
                };
                let sc = (1.0 + k * u).max(0.05);
                *v = taper_point_about(*v, c, axis, sc);
            }
        }
        "bend" => {
            let total_rad = angle_deg.to_radians();
            if total_rad.abs() > 1e-5 {
                // Arc radius R = L / theta so arc length along neutral center axis is preserved!
                let radius = span_t / total_rad;
                for v in &mut out.verts {
                    let rel = *v - c;
                    match axis {
                        // Bend along X (curving toward +Z)
                        'x' | 'X' => {
                            let theta = rel.x / radius;
                            let r = radius - rel.z;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(c.x + r * s, v.y, c.z + radius - r * cs);
                        }
                        // Bend along Y (curving toward +Z)
                        'y' | 'Y' => {
                            let theta = rel.y / radius;
                            let r = radius - rel.z;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(v.x, c.y + r * s, c.z + radius - r * cs);
                        }
                        // Bend along Z (curving toward +X)
                        _ => {
                            let theta = rel.z / radius;
                            let r = radius - rel.x;
                            let (s, cs) = theta.sin_cos();
                            *v = Vec3::new(c.x + radius - r * cs, v.y, c.z + r * s);
                        }
                    }
                }
            }
        }
        other => return Err(format!("deform: unknown mode '{other}' (expected bend|twist|taper|shear|curve|lattice)")),
    }

    restore_deformed_shell_winding(&mut out, &pre_shells);
    Ok(out)
}

/// Deform a mesh smoothly along a 3D polyline/curve using twist-free parallel transport frames.
pub fn deform_curve(
    mesh: &PolyMesh,
    path: &[Vec3],
    axis: char,
    op_id: u32,
) -> Result<PolyMesh, String> {
    deform_curve_subdivs(mesh, path, axis, 1, op_id)
}

/// Like [`deform_curve`], slicing across `axis` at every interior path vertex's arc-length
/// position plus `subdivs - 1` extra subdivisions per path segment so flat faces fold cleanly
/// along straight rows without diagonal creasing (#896).
pub fn deform_curve_subdivs(
    mesh: &PolyMesh,
    path: &[Vec3],
    axis: char,
    subdivs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    check_axis(axis)?;
    if path.len() < 2 {
        return Err("deform_curve requires at least 2 path points".into());
    }
    if path.len() > 256 {
        return Err("deform_curve exceeds 256 path points".into());
    }
    if subdivs == 0 {
        return Err("deform_curve requires subdivs >= 1".into());
    }

    // Arc-length parameterization of path computed first so cut planes align with path stations.
    let mut cum = vec![0.0f64; path.len()];
    for i in 1..path.len() {
        cum[i] = cum[i - 1] + (path[i] - path[i - 1]).len();
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len < 1e-6 {
        return Err("deform_curve path has zero length".into());
    }

    let bb0 = mesh.aabb();
    let sz0 = bb0.size();
    let (lo0, span0) = match axis {
        'x' | 'X' => (bb0.min.x, sz0.x.max(1e-6)),
        'y' | 'Y' => (bb0.min.y, sz0.y.max(1e-6)),
        _ => (bb0.min.z, sz0.z.max(1e-6)),
    };
    let eps = 1e-9 * span0.abs().max(1e-9);
    let sub = subdivs.clamp(1, 16);

    // Build candidate cut planes at each interior path vertex arc-length plus `sub` subdivisions
    // per segment (when `sub > 1`). Respect the 40k-triangle budget by reducing `sub` or thinning.
    let cur = triangulate_for_deform(mesh, op_id);
    let ax_i = match axis {
        'x' | 'X' => 0,
        'y' | 'Y' => 1,
        _ => 2,
    };
    let coord_v = |v: Vec3| [v.x, v.y, v.z][ax_i];
    let build_planes = |k_sub: usize| -> Vec<f64> {
        let mut ps = Vec::with_capacity(path.len() * k_sub);
        for i in 0..(path.len() - 1) {
            let s0 = cum[i];
            let s1 = cum[i + 1];
            if s1 - s0 <= 1e-12 {
                continue;
            }
            if i > 0 {
                let q = lo0 + (s0 / total_len) * span0;
                if q > lo0 + eps && q < lo0 + span0 - eps {
                    ps.push(q);
                }
            }
            for step in 1..k_sub {
                let s = s0 + (s1 - s0) * (step as f64) / (k_sub as f64);
                let q = lo0 + (s / total_len) * span0;
                if q > lo0 + eps && q < lo0 + span0 - eps {
                    ps.push(q);
                }
            }
        }
        ps.sort_shared_by(f64::total_cmp);
        let dedup_tol = 1e-7 * span0;
        let mut deduped: Vec<f64> = Vec::with_capacity(ps.len());
        for q in ps {
            if deduped.last().is_none_or(|&prev| q - prev > dedup_tol) {
                deduped.push(q);
            }
        }
        deduped
    };
    let est_tris = |planes: &[f64]| -> usize {
        cur.faces
            .iter()
            .map(|f| {
                let t0 = coord_v(cur.verts[f.verts[0]])
                    .min(coord_v(cur.verts[f.verts[1]]))
                    .min(coord_v(cur.verts[f.verts[2]]));
                let t1 = coord_v(cur.verts[f.verts[0]])
                    .max(coord_v(cur.verts[f.verts[1]]))
                    .max(coord_v(cur.verts[f.verts[2]]));
                let start = planes.partition_point(|&q| q <= t0 + eps);
                let end = planes.partition_point(|&q| q < t1 - eps);
                2 * end.saturating_sub(start) + 1
            })
            .sum()
    };

    let mut planes = build_planes(sub);
    if est_tris(&planes) > 40_000 {
        let mut k_try = sub;
        while k_try > 1 && est_tris(&planes) > 40_000 {
            k_try -= 1;
            planes = build_planes(k_try);
        }
        while planes.len() > 2 && est_tris(&planes) > 40_000 {
            planes = planes.into_iter().step_by(2).collect();
        }
    }

    let mut out = subdivide_triangulated_at_planes(cur, axis, &planes, eps, op_id);
    let pre_shells = capture_shell_signs(&out);
    let bb = out.aabb();
    let c = bb.center();
    let sz = bb.size();

    // Build parallel-transport frames (T, N, B) along path
    let n = path.len();
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let t = if i == 0 {
            path[1] - path[0]
        } else if i == n - 1 {
            path[n - 1] - path[n - 2]
        } else {
            path[i + 1] - path[i - 1]
        };
        tangents.push(t.normalized());
    }
    let mut normals = Vec::with_capacity(n);
    let mut binormals = Vec::with_capacity(n);
    let mut cur_n = if tangents[0].z.abs() < 0.9 {
        tangents[0].cross(Vec3::Z).normalized()
    } else {
        tangents[0].cross(Vec3::Y).normalized()
    };
    let mut cur_b = tangents[0].cross(cur_n).normalized();
    normals.push(cur_n);
    binormals.push(cur_b);
    for i in 1..n {
        let ax = tangents[i - 1].cross(tangents[i]);
        let sa = ax.len();
        if sa > 1e-9 {
            let k = ax / sa;
            let ang = sa.atan2(tangents[i - 1].dot(tangents[i]).clamp(-1.0, 1.0));
            let (s, cs) = ang.sin_cos();
            cur_n = (cur_n * cs + k.cross(cur_n) * s + k * (k.dot(cur_n) * (1.0 - cs))).normalized();
            cur_b = tangents[i].cross(cur_n).normalized();
        }
        normals.push(cur_n);
        binormals.push(cur_b);
    }

    let (min_t, span_t) = match axis {
        'x' | 'X' => (bb.min.x, sz.x.max(1e-6)),
        'y' | 'Y' => (bb.min.y, sz.y.max(1e-6)),
        _ => (bb.min.z, sz.z.max(1e-6)),
    };

    for v in &mut out.verts {
        let (u, lx, ly) = match axis {
            'x' | 'X' => ((v.x - min_t) / span_t, v.y - c.y, v.z - c.z),
            'y' | 'Y' => ((v.y - min_t) / span_t, v.x - c.x, v.z - c.z),
            _ => ((v.z - min_t) / span_t, v.x - c.x, v.y - c.y),
        };
        let target_s = u.clamp(0.0, 1.0) * total_len;
        let idx = cum.partition_point(|&s| s < target_s).saturating_sub(1).min(n - 2);
        let seg_l = (cum[idx + 1] - cum[idx]).max(1e-9);
        let frac = ((target_s - cum[idx]) / seg_l).clamp(0.0, 1.0);
        let p = path[idx] * (1.0 - frac) + path[idx + 1] * frac;
        let nn = (normals[idx] * (1.0 - frac) + normals[idx + 1] * frac).normalized();
        let nb = (binormals[idx] * (1.0 - frac) + binormals[idx + 1] * frac).normalized();
        *v = p + nn * lx + nb * ly;
    }

    restore_deformed_shell_winding(&mut out, &pre_shells);
    Ok(out)
}

/// Trilinear 3D Free-Form Deformation (FFD Lattice) mapping the mesh AABB into 8 deformed corner points:
/// order: `[000, 100, 010, 110, 001, 101, 011, 111]` in `(x, y, z)` bit order.
pub fn deform_lattice(mesh: &PolyMesh, corners: &[Vec3; 8], op_id: u32) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() {
        return Err("lattice: empty mesh".into());
    }
    let mut out = subdivide_for_deform(mesh, 'z', 6, op_id);
    let pre_shells = capture_shell_signs(&out);
    let bb = out.aabb();
    let sz = bb.size();
    let sx = sz.x.max(1e-6);
    let sy = sz.y.max(1e-6);
    let sz_l = sz.z.max(1e-6);

    for v in &mut out.verts {
        let u = ((v.x - bb.min.x) / sx).clamp(0.0, 1.0);
        let w = ((v.y - bb.min.y) / sy).clamp(0.0, 1.0);
        let t = ((v.z - bb.min.z) / sz_l).clamp(0.0, 1.0);
        let c00 = corners[0] * (1.0 - u) + corners[1] * u;
        let c10 = corners[2] * (1.0 - u) + corners[3] * u;
        let c01 = corners[4] * (1.0 - u) + corners[5] * u;
        let c11 = corners[6] * (1.0 - u) + corners[7] * u;
        let c0 = c00 * (1.0 - w) + c10 * w;
        let c1 = c01 * (1.0 - w) + c11 * w;
        *v = c0 * (1.0 - t) + c1 * t;
    }
    restore_deformed_shell_winding(&mut out, &pre_shells);
    Ok(out)
}

#[inline]
fn taper_point_about(p: Vec3, origin: Vec3, axis: char, scale: f64) -> Vec3 {
    let rel = p - origin;
    match axis {
        'x' | 'X' => Vec3::new(p.x, origin.y + rel.y * scale, origin.z + rel.z * scale),
        'y' | 'Y' => Vec3::new(origin.x + rel.x * scale, p.y, origin.z + rel.z * scale),
        _ => Vec3::new(origin.x + rel.x * scale, origin.y + rel.y * scale, p.z),
    }
}

/// Sample full-range tapered vertex positions about the local origin (`0, 0, 0`) in original
/// vertex order without mutating topology (#894).
///
/// Follows Blender `MOD_simpledeform.cc` (`simpleDeform_taper`, GPL-2.0-or-later): transverse
/// coordinates scale linearly with `scale = 1.0 + factor * (coord / span)` so unit scale occurs
/// at axial coordinate zero. Rejects invalid axes, non-finite factors, zero axial span, and any
/// vertex whose transverse scale becomes non-positive (`<= 0`).
pub fn taper_positions(mesh: &PolyMesh, axis: char, factor: f64) -> Result<Vec<Vec3>, String> {
    check_axis(axis)?;
    if !factor.is_finite() {
        return Err("taper_positions: factor must be finite".into());
    }
    if mesh.verts.is_empty() {
        return Err("taper_positions: empty mesh".into());
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let span = match axis {
        'x' | 'X' => sz.x,
        'y' | 'Y' => sz.y,
        _ => sz.z,
    };
    if !span.is_finite() || span <= 1e-12 {
        return Err(format!(
            "taper_positions: mesh has zero extent along axis '{axis}'"
        ));
    }
    let mut out = Vec::with_capacity(mesh.verts.len());
    for &p in &mesh.verts {
        let coord = match axis {
            'x' | 'X' => p.x,
            'y' | 'Y' => p.y,
            _ => p.z,
        };
        let scale = 1.0 + factor * (coord / span);
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "taper_positions: factor {factor} reverses or collapses section (scale={scale})"
            ));
        }
        out.push(taper_point_about(p, Vec3::ZERO, axis, scale));
    }
    Ok(out)
}

/// Propagation axes for [`wave_heights`] (#893).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveMotion {
    /// Planar wave travelling along X (`|p.x - origin.x|`).
    X,
    /// Planar wave travelling along Y (`|p.y - origin.y|`).
    Y,
    /// Circular/radial wave expanding from `origin` in the XY plane.
    XY,
}

/// Sample signed single-precision truncated-Gaussian wave heights at `points` without modifying
/// mesh topology (#893).
///
/// Uses the truncated Gaussian pulse from Blender `MOD_wave.cc` (`waveModifier_do`,
/// GPL-2.0-or-later) with narrowness `1.5`, shifted by `offset` and zeroed at `|d| >= width`.
/// When `repeat` is `true`, distances wrap symmetrically with period `2 * width`.
pub fn wave_heights(
    points: &[Vec3],
    motion: WaveMotion,
    origin: Vec3,
    offset: f64,
    width: f64,
    height: f64,
    repeat: bool,
) -> Result<Vec<f32>, String> {
    if !origin.is_finite() || !offset.is_finite() || !width.is_finite() || !height.is_finite() {
        return Err("wave_heights: parameters must be finite".into());
    }
    let w = width as f32;
    if w <= 0.0 {
        return Err("wave_heights: width must be positive".into());
    }
    const NARROWNESS: f32 = 1.5;
    let nw = NARROWNESS * w;
    let edge_val = (-(nw * nw)).exp();
    let h = height as f32;
    let off = offset as f32;
    let period = 2.0 * w;

    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        if !p.is_finite() {
            return Err("wave_heights: input point is non-finite".into());
        }
        let dx = (p.x - origin.x) as f32;
        let dy = (p.y - origin.y) as f32;
        let dist = match motion {
            WaveMotion::X => dx.abs(),
            WaveMotion::Y => dy.abs(),
            WaveMotion::XY => dx.hypot(dy),
        };
        let mut x = dist - off;
        if repeat {
            // Wrap symmetrically into [-w, w] with period 2*w.
            let m = (x + w).rem_euclid(period) - w;
            x = m;
        }
        if x.abs() >= w {
            out.push(0.0);
        } else {
            let nx = NARROWNESS * x;
            let pulse = (-(nx * nx)).exp() - edge_val;
            out.push(h * pulse);
        }
    }
    Ok(out)
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn noise_grad3(ix: i64, iy: i64, iz: i64, seed: u64, dx: f64, dy: f64, dz: f64) -> f64 {
    // Hash integer lattice corner with SplitMix64 (pure integer ops -> identical bits native & WASM).
    let mut h = seed ^ 0x243F_6A88_85A3_08D3;
    h = splitmix64(h ^ (ix as u64));
    h = splitmix64(h ^ (iy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    h = splitmix64(h ^ (iz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    // Ken Perlin's 12 improved 3D cube-edge gradient directions.
    match (h & 15) as u8 {
        0 | 12 => dx + dy,
        1 | 13 => -dx + dy,
        2 => dx - dy,
        3 => -dx - dy,
        4 => dx + dz,
        5 => -dx + dz,
        6 => dx - dz,
        7 => -dx - dz,
        8 => dy + dz,
        9 | 14 => -dy + dz,
        10 => dy - dz,
        _ => -dy - dz,
    }
}

#[inline]
fn perlin_fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Deterministic improved Perlin 3D gradient noise in `[0.0, 1.0]` using SplitMix64 lattice hashing (#463).
///
/// Uses only `+`, `-`, `*`, and `floor` so native and WASM builds return identical bits. A fixed
/// irrational offset keeps whole-number grid coordinates `(i, j, 0)` off the zero-crossing lattice.
pub fn noise3(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    // Fixed irrational offset so integer grids do not collapse to 0.5.
    let px = x + 0.314_159_265_358_979_3;
    let py = y + 0.271_828_182_845_904_5;
    let pz = z + 0.161_803_398_874_989_5;

    let xi = px.floor() as i64;
    let yi = py.floor() as i64;
    let zi = pz.floor() as i64;
    let xf = px - (xi as f64);
    let yf = py - (yi as f64);
    let zf = pz - (zi as f64);

    let u = perlin_fade(xf);
    let v = perlin_fade(yf);
    let w = perlin_fade(zf);

    let n000 = noise_grad3(xi, yi, zi, seed, xf, yf, zf);
    let n100 = noise_grad3(xi + 1, yi, zi, seed, xf - 1.0, yf, zf);
    let n010 = noise_grad3(xi, yi + 1, zi, seed, xf, yf - 1.0, zf);
    let n110 = noise_grad3(xi + 1, yi + 1, zi, seed, xf - 1.0, yf - 1.0, zf);
    let n001 = noise_grad3(xi, yi, zi + 1, seed, xf, yf, zf - 1.0);
    let n101 = noise_grad3(xi + 1, yi, zi + 1, seed, xf - 1.0, yf, zf - 1.0);
    let n011 = noise_grad3(xi, yi + 1, zi + 1, seed, xf, yf - 1.0, zf - 1.0);
    let n111 = noise_grad3(xi + 1, yi + 1, zi + 1, seed, xf - 1.0, yf - 1.0, zf - 1.0);

    let x00 = n000 + u * (n100 - n000);
    let x10 = n010 + u * (n110 - n010);
    let x01 = n001 + u * (n101 - n001);
    let x11 = n011 + u * (n111 - n011);
    let y0 = x00 + v * (x10 - x00);
    let y1 = x01 + v * (x11 - x01);
    let val = y0 + w * (y1 - y0);
    (0.5 + 0.5 * val).clamp(0.0, 1.0)
}

/// Zero-centered multi-octave fractal Brownian motion in `[-1.0, 1.0]` (#771, #463).
pub fn fbm3(p: Vec3, octaves: usize, seed: u64) -> f64 {
    let octs = octaves.clamp(1, 12);
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut norm = 0.0;
    for oct in 0..octs {
        let s = splitmix64(seed.wrapping_add((oct as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let n = 2.0 * noise3(p.x * freq, p.y * freq, p.z * freq, s) - 1.0;
        sum += amp * n;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 {
        (sum / norm).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Displace every shared vertex along its area-weighted outward normal by
/// `amount * fbm3(p * scale, octaves, seed)` (#771, #463).
pub fn deform_noise(
    mesh: &PolyMesh,
    amount: f64,
    scale: f64,
    octaves: usize,
    seed: u64,
    _op_id: u32,
) -> Result<PolyMesh, String> {
    if !amount.is_finite() {
        return Err(format!("deform('noise'): amount must be finite (got {amount})"));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("deform('noise'): scale must be finite and > 0 (got {scale})"));
    }
    if !(1..=12).contains(&octaves) {
        return Err(format!(
            "deform('noise'): octaves must be in 1..=12 (got {octaves})"
        ));
    }
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("deform('noise'): empty mesh".into());
    }

    let mut acc = vec![Vec3::ZERO; mesh.verts.len()];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = mesh.face_normal(fi);
        let a = mesh.face_area(fi);
        if n.len_sq() <= 1e-24 || !a.is_finite() || a <= 0.0 {
            continue;
        }
        let w = n.normalized() * a;
        for &vi in &f.verts {
            if vi < acc.len() {
                acc[vi] += w;
            }
        }
    }

    let shells = capture_shell_signs(mesh);
    let mut out = mesh.clone();
    out.surfaces.clear();
    for f in &mut out.faces {
        f.surface = None;
    }
    for (vi, v) in out.verts.iter_mut().enumerate() {
        let n_len = acc[vi].len();
        if n_len > 1e-12 {
            let n = acc[vi] / n_len;
            let disp = amount * fbm3(*v * scale, octaves, seed);
            *v += n * disp;
        }
    }
    restore_deformed_shell_winding(&mut out, &shells);
    out.clear_certs();
    Ok(out)
}

/// How a detail mesh is mapped onto a target surface in [`map_surface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceMapMode {
    /// Orthographic ray projection onto `target` from outward direction `dir`.
    #[default]
    Project,
    /// Cylindrical radial-inward wrap around `axis` (maps detail X->angle, Y->axial, Z->normal height).
    Wrap,
    /// Spherical radial projection toward `target`'s bounding-box center.
    Radial,
}

impl SurfaceMapMode {
    /// Parse a surface-map mode (`"project"`, `"wrap"`, or `"radial"`, case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "project" | "planar" | "ortho" => Ok(Self::Project),
            "wrap" | "cyl" | "cylindrical" => Ok(Self::Wrap),
            "radial" | "sphere" | "spherical" => Ok(Self::Radial),
            other => Err(format!(
                "map_surface: unknown mode '{other}' (expected \"project\", \"wrap\", or \"radial\")"
            )),
        }
    }
}

/// Which height plane of the detail mesh sits at `surface + normal * offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceAnchor {
    /// Minimum height of the detail sits on the surface (protrudes outward).
    #[default]
    Base,
    /// Mid-height of the detail straddles the surface.
    Center,
    /// Maximum height of the detail sits flush with the surface (recesses inward).
    Top,
}

impl SurfaceAnchor {
    /// Parse an anchor name (`"base"`, `"center"`, or `"top"`, case-insensitive).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "base" | "min" | "bottom" => Ok(Self::Base),
            "center" | "mid" | "middle" => Ok(Self::Center),
            "top" | "max" => Ok(Self::Top),
            other => Err(format!(
                "map_surface: unknown anchor '{other}' (expected \"base\", \"center\", or \"top\")"
            )),
        }
    }
}

/// Parameters controlling [`map_surface`].
#[derive(Debug, Clone, Copy)]
pub struct MapSurfaceParams {
    pub mode: SurfaceMapMode,
    /// Outward side direction for [`SurfaceMapMode::Project`] (default `+Z`).
    pub dir: Vec3,
    /// Revolution/wrap axis (`'x'`, `'y'`, or `'z'`) for [`SurfaceMapMode::Wrap`].
    pub axis: char,
    /// Extra signed displacement along the target's outward surface normal.
    pub offset: f64,
    /// Height reference plane on the detail mesh.
    pub anchor: SurfaceAnchor,
    /// Center azimuth angle (degrees) for [`SurfaceMapMode::Wrap`].
    pub angle_deg: f64,
    /// Optional angular span (degrees) for [`SurfaceMapMode::Wrap`]; `0.0` preserves 1:1 arc length.
    pub span_deg: f64,
    /// Subdivision passes (`0` = auto edge-length refinement relative to target size, `1..=4` explicit).
    pub subdivs: usize,
}

impl Default for MapSurfaceParams {
    fn default() -> Self {
        Self {
            mode: SurfaceMapMode::Project,
            dir: Vec3::Z,
            axis: 'z',
            offset: 0.0,
            anchor: SurfaceAnchor::Base,
            angle_deg: 0.0,
            span_deg: 0.0,
            subdivs: 0,
        }
    }
}

struct SurfTri {
    v: [Vec3; 3],
    vn: [Vec3; 3],
    fnrm: Vec3,
    aabb: crate::math::Aabb,
}

struct SurfaceQuery {
    tris: Vec<SurfTri>,
    bvh: crate::bvh4::Bvh4,
}

impl SurfaceQuery {
    fn build(mesh: &PolyMesh) -> Result<Self, String> {
        use crate::math::Aabb;
        let mut raw_tris: Vec<([usize; 3], Vec3, f64)> = Vec::with_capacity(mesh.faces.len() * 2);
        let mut vert_tris: Vec<SmallVec<[usize; 8]>> = vec![SmallVec::new(); mesh.verts.len()];
        for fi in 0..mesh.faces.len() {
            for tri in mesh.triangulate_face(fi) {
                let a = mesh.verts[tri[0]];
                let b = mesh.verts[tri[1]];
                let c = mesh.verts[tri[2]];
                let cr = (b - a).cross(c - a);
                let area2 = cr.len();
                if area2 <= 1e-18 {
                    continue;
                }
                let ti = raw_tris.len();
                raw_tris.push((tri, cr / area2, area2));
                for &vi in &tri {
                    vert_tris[vi].push(ti);
                }
            }
        }
        if raw_tris.is_empty() {
            return Err("map_surface: target mesh has no valid triangles".into());
        }
        // Crease-aware area-weighted vertex normals (exclude faces > 60 deg away so flat caps
        // never tilt smooth cylindrical/lofted side normals).
        let mut tris = Vec::with_capacity(raw_tris.len());
        for (idx, &(vidx, fnrm, _)) in raw_tris.iter().enumerate() {
            let mut vn = [fnrm; 3];
            for (k, &vi) in vidx.iter().enumerate() {
                let mut acc = Vec3::ZERO;
                for &tj in &vert_tris[vi] {
                    let (_, n2, area2) = raw_tris[tj];
                    if tj == idx || n2.dot(fnrm) > 0.5 {
                        acc += n2 * area2;
                    }
                }
                if acc.len_sq() > 1e-18 {
                    vn[k] = acc.normalized();
                }
            }
            let v = [mesh.verts[vidx[0]], mesh.verts[vidx[1]], mesh.verts[vidx[2]]];
            let mut aabb = Aabb::empty();
            aabb.include(v[0]);
            aabb.include(v[1]);
            aabb.include(v[2]);
            tris.push(SurfTri { v, vn, fnrm, aabb });
        }
        let bvh = crate::bvh4::Bvh4::build(
            tris.len(),
            |i| tris[i].aabb,
            |i| tris[i].aabb.center(),
        );
        Ok(Self { tris, bvh })
    }

    /// Nearest ray hit (`t >= 0`) returning `(t, hit_point, smooth_outward_normal)`.
    fn raycast(&self, origin: Vec3, dir: Vec3) -> Option<(f64, Vec3, Vec3)> {
        let mut best_t = f64::INFINITY;
        let mut best_hit: Option<(Vec3, Vec3)> = None;
        self.bvh
            .traverse_ray_ordered(origin, dir, 1e-7, &mut best_t, |leaf, cur_best| {
                for &idx in leaf {
                    let tri = &self.tris[idx as usize];
                    if let Some((t, u, v)) = ray_tri_mt(origin, dir, tri.v) {
                        if t >= 0.0 && t < *cur_best {
                            *cur_best = t;
                            let w = (1.0 - u - v).clamp(0.0, 1.0);
                            let u_c = u.clamp(0.0, 1.0);
                            let v_c = v.clamp(0.0, 1.0);
                            let n_raw = tri.vn[0] * w + tri.vn[1] * u_c + tri.vn[2] * v_c;
                            let n = if n_raw.len_sq() > 1e-18 {
                                n_raw.normalized()
                            } else {
                                tri.fnrm
                            };
                            best_hit = Some((origin + dir * t, n));
                        }
                    }
                }
            });
        best_hit.map(|(p, n)| (best_t, p, n))
    }

    /// Closest surface point to `p`, returning `(point, smooth_outward_normal)`.
    fn closest_point(&self, p: Vec3) -> (Vec3, Vec3) {
        let query = crate::math::Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        let mut best_pn = (self.tris[0].v[0], self.tris[0].fnrm);
        self.bvh
            .traverse_closest(&query, &mut best_d2, false, |leaf, cur_d2| {
                for &idx in leaf {
                    let tri = &self.tris[idx as usize];
                    let (q, [w0, w1, w2]) = closest_pt_on_tri_bary(p, tri.v[0], tri.v[1], tri.v[2]);
                    let d2 = (p - q).len_sq();
                    if d2 < *cur_d2 {
                        *cur_d2 = d2;
                        let n_raw = tri.vn[0] * w0 + tri.vn[1] * w1 + tri.vn[2] * w2;
                        let n = if n_raw.len_sq() > 1e-18 {
                            n_raw.normalized()
                        } else {
                            tri.fnrm
                        };
                        best_pn = (q, n);
                        if d2 == 0.0 {
                            return true;
                        }
                    }
                }
                false
            });
        best_pn
    }
}

fn ray_tri_mt(origin: Vec3, dir: Vec3, v: [Vec3; 3]) -> Option<(f64, f64, f64)> {
    const EDGE_EPS: f64 = 1e-7;
    let e1 = v[1] - v[0];
    let e2 = v[2] - v[0];
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() <= 1e-14 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v[0];
    let u = tvec.dot(pvec) * inv_det;
    if !(-EDGE_EPS..=1.0 + EDGE_EPS).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let bv = dir.dot(qvec) * inv_det;
    if bv < -EDGE_EPS || u + bv > 1.0 + EDGE_EPS {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t >= -1e-9 {
        Some((t.max(0.0), u, bv))
    } else {
        None
    }
}

/// Closest point on triangle `(a, b, c)` together with barycentric weights `[wa, wb, wc]`.
fn closest_pt_on_tri_bary(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w])
}

/// Uniform T-junction-free 1-to-4 triangle refinement until longest edge `<= target_len`
/// (or explicit `forced_passes` when `> 0`), capped at 40,000 triangles.
fn subdivide_for_surface_map(
    mesh: &PolyMesh,
    target_len: f64,
    forced_passes: usize,
    op_id: u32,
) -> PolyMesh {
    let mut cur = triangulate_for_deform(mesh, op_id);
    let max_passes = if forced_passes > 0 {
        forced_passes.clamp(1, 4)
    } else {
        3
    };
    for _pass in 0..max_passes {
        if cur.faces.len() * 4 > 40_000 {
            break;
        }
        if forced_passes == 0 {
            let mut max_e = 0.0f64;
            for f in &cur.faces {
                if f.verts.len() != 3 {
                    continue;
                }
                for &(a, b) in &[
                    (f.verts[0], f.verts[1]),
                    (f.verts[1], f.verts[2]),
                    (f.verts[2], f.verts[0]),
                ] {
                    max_e = max_e.max((cur.verts[a] - cur.verts[b]).len());
                }
            }
            if max_e <= target_len * 1.15 {
                break;
            }
        }
        let mut next = PolyMesh::new();
        next.verts = cur.verts.clone();
        next.materials = cur.materials.clone();
        next.smooth_angle_deg = cur.smooth_angle_deg;
        next.weighted_normals = cur.weighted_normals;
        next.pivot = cur.pivot;
        let mut mid_cache: HashMap<(usize, usize), usize> =
            HashMap::with_capacity(cur.faces.len() * 2);
        let mut get_mid = |a: usize, b: usize, verts: &mut Vec<Vec3>| -> usize {
            let k = edge_key(a, b);
            *mid_cache.entry(k).or_insert_with(|| {
                let p = (verts[a] + verts[b]) * 0.5;
                let id = verts.len();
                verts.push(p);
                id
            })
        };
        for f in &cur.faces {
            if f.verts.len() != 3 {
                continue;
            }
            let (a, b, c) = (f.verts[0], f.verts[1], f.verts[2]);
            let ab = get_mid(a, b, &mut next.verts);
            let bc = get_mid(b, c, &mut next.verts);
            let ca = get_mid(c, a, &mut next.verts);
            for t in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                let nf = next.add_face(SmallVec::from_slice(&t), op_id, None);
                next.faces[nf].mat_id = f.mat_id;
                next.faces[nf].tags = f.tags.clone();
            }
        }
        cur = next;
    }
    cur
}

/// Conformally wrap or project a detail mesh onto a curved `target` surface along its smooth
/// outward normals, preserving watertight manifold topology.
pub fn map_surface(
    detail: &PolyMesh,
    target: &PolyMesh,
    params: &MapSurfaceParams,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if detail.faces.is_empty() {
        return Err("map_surface: detail mesh is empty".into());
    }
    if target.faces.is_empty() {
        return Err("map_surface: target mesh is empty".into());
    }
    if !params.offset.is_finite() || !params.angle_deg.is_finite() || !params.span_deg.is_finite() {
        return Err("map_surface: offset, angle, and span must be finite numbers".into());
    }
    if params.span_deg < 0.0 {
        return Err(format!(
            "map_surface: span must be >= 0 (got {})",
            params.span_deg
        ));
    }
    if params.mode == SurfaceMapMode::Wrap {
        check_axis(params.axis)?;
    }

    let surf = SurfaceQuery::build(target)?;
    let tbb = target.aabb();
    let tdiag = tbb.size().len().max(1e-6);

    // Estimate wrap reference radius before subdivision so auto edge length matches curvature.
    let (u_ax, v_ax, a_ax) = match params.axis {
        'x' | 'X' => (Vec3::Y, Vec3::Z, Vec3::X),
        'y' | 'Y' => (Vec3::Z, Vec3::X, Vec3::Y),
        _ => (Vec3::X, Vec3::Y, Vec3::Z),
    };
    let tc = tbb.center();
    let tc_a = tc.dot(a_ax);
    let tc_uv = tc - a_ax * tc_a;
    let dbb_init = detail.aabb();
    let y_mid_init = 0.5 * (dbb_init.min.y + dbb_init.max.y);
    let r_ref = if params.mode == SurfaceMapMode::Wrap {
        let mut radii = Vec::with_capacity(16);
        let probe_a = tc_a + y_mid_init;
        let axis_pt = tc_uv + a_ax * probe_a;
        let probe_r = tdiag + 1.0;
        for k in 0..16 {
            let th = (k as f64) * (2.0 * std::f64::consts::PI / 16.0);
            let (st, ct) = th.sin_cos();
            let r_dir = u_ax * ct + v_ax * st;
            if let Some((_, hit_p, _)) = surf.raycast(axis_pt + r_dir * probe_r, -r_dir) {
                let hr = (hit_p - axis_pt).len();
                if hr > 1e-6 {
                    radii.push(hr);
                }
            }
        }
        if !radii.is_empty() {
            radii.sort_by(|a, b| a.total_cmp(b));
            radii[radii.len() / 2]
        } else {
            let ru = tbb.size().dot(u_ax).abs() * 0.5;
            let rv = tbb.size().dot(v_ax).abs() * 0.5;
            (0.5 * (ru + rv)).max(1e-4)
        }
    } else {
        tdiag * 0.5
    };

    let auto_len = if matches!(params.mode, SurfaceMapMode::Wrap | SurfaceMapMode::Radial) {
        (tdiag / 20.0)
            .min(r_ref * (std::f64::consts::PI / 16.0))
            .max(1e-4)
    } else {
        (tdiag / 20.0).max(1e-4)
    };
    let mut out = subdivide_for_surface_map(detail, auto_len, params.subdivs, op_id);
    out.surfaces.clear();
    for f in &mut out.faces {
        f.surface = None;
    }

    match params.mode {
        SurfaceMapMode::Project => {
            if params.dir.len_sq() <= 1e-18 {
                return Err("map_surface: projection dir must be non-zero".into());
            }
            let d = params.dir.normalized();
            let mut h_min = f64::INFINITY;
            let mut h_max = f64::NEG_INFINITY;
            for &v in &out.verts {
                let h = v.dot(d);
                h_min = h_min.min(h);
                h_max = h_max.max(h);
            }
            let h_ref = match params.anchor {
                SurfaceAnchor::Base => h_min,
                SurfaceAnchor::Center => 0.5 * (h_min + h_max),
                SurfaceAnchor::Top => h_max,
            };
            let t_max = tbb.min.dot(d).max(tbb.max.dot(d)) + tdiag + 1.0;
            for v in &mut out.verts {
                let proj = v.dot(d);
                let h = proj - h_ref;
                let origin = *v + d * (t_max - proj);
                if let Some((_, hit_p, hit_n)) = surf.raycast(origin, -d) {
                    let n = if hit_n.dot(d) > 0.05 { hit_n } else { d };
                    *v = hit_p + n * (h + params.offset);
                } else {
                    let (cp, cn) = surf.closest_point(*v);
                    // Preserve tangential overhang at the nearest boundary depth so oversized cutters never collapse.
                    let p_extrap = *v + d * (cp - *v).dot(d);
                    let n = if cn.dot(d) > 0.05 { cn } else { d };
                    *v = p_extrap + n * (h + params.offset);
                }
            }
        }
        SurfaceMapMode::Wrap => {
            let dbb = out.aabb();
            let x_mid = 0.5 * (dbb.min.x + dbb.max.x);
            let x_span = (dbb.max.x - dbb.min.x).max(1e-6);
            let h_ref = match params.anchor {
                SurfaceAnchor::Base => dbb.min.z,
                SurfaceAnchor::Center => 0.5 * (dbb.min.z + dbb.max.z),
                SurfaceAnchor::Top => dbb.max.z,
            };
            let angle_rad = params.angle_deg.to_radians();
            let span_rad = params.span_deg.to_radians();
            let max_r = tdiag + 1.0;
            for v in &mut out.verts {
                let theta = if params.span_deg > 0.0 {
                    angle_rad + ((v.x - x_mid) / x_span) * span_rad
                } else {
                    angle_rad + v.x / r_ref
                };
                let axial = tc_a + v.y;
                let h = v.z - h_ref;
                let (st, ct) = theta.sin_cos();
                let r_dir = u_ax * ct + v_ax * st;
                let axis_pt = tc_uv + a_ax * axial;
                let origin = axis_pt + r_dir * max_r;
                if let Some((_, hit_p, hit_n)) = surf.raycast(origin, -r_dir) {
                    let n = if hit_n.dot(r_dir) > 0.05 { hit_n } else { r_dir };
                    *v = hit_p + n * (h + params.offset);
                } else {
                    let (cp, cn) = surf.closest_point(axis_pt + r_dir * r_ref);
                    let r_c = (cp - (tc_uv + a_ax * cp.dot(a_ax))).len().max(1e-4);
                    let n = if cn.dot(r_dir) > 0.05 { cn } else { r_dir };
                    *v = axis_pt + r_dir * r_c + n * (h + params.offset);
                }
            }
        }
        SurfaceMapMode::Radial => {
            if params.dir.len_sq() <= 1e-18 {
                return Err("map_surface: radial pole dir must be non-zero".into());
            }
            let pole = params.dir.normalized();
            // Right-handed tangent basis (u_tan, v_tan, pole) at the pole.
            let ref_up = if pole.z.abs() < 0.9 { Vec3::Z } else { Vec3::Y };
            let u_tan = ref_up.cross(pole).normalized();
            let v_tan = pole.cross(u_tan).normalized();
            let dbb = out.aabb();
            let h_ref = match params.anchor {
                SurfaceAnchor::Base => dbb.min.z,
                SurfaceAnchor::Center => 0.5 * (dbb.min.z + dbb.max.z),
                SurfaceAnchor::Top => dbb.max.z,
            };
            // Measure reference dome radius along the pole (falling back to bbox half-diagonal).
            let max_r = tdiag + 1.0;
            let dome_r = surf
                .raycast(tc + pole * max_r, -pole)
                .map(|(_, p, _)| (p - tc).len())
                .filter(|&r| r > 1e-6)
                .unwrap_or(r_ref)
                .max(1e-4);
            let angle_rad = params.angle_deg.to_radians();
            for v in &mut out.verts {
                let rho = v.x.hypot(v.y);
                let phi = (rho / dome_r).min(std::f64::consts::PI * 0.99);
                let theta = v.y.atan2(v.x) + angle_rad;
                let (sp, cp) = phi.sin_cos();
                let (st, ct) = theta.sin_cos();
                let r_dir = pole * cp + (u_tan * ct + v_tan * st) * sp;
                let h = v.z - h_ref;
                let origin = tc + r_dir * max_r;
                if let Some((_, hit_p, hit_n)) = surf.raycast(origin, -r_dir) {
                    let n = if hit_n.dot(r_dir) > 0.05 { hit_n } else { r_dir };
                    *v = hit_p + n * (h + params.offset);
                } else {
                    let (cp_pt, cn) = surf.closest_point(tc + r_dir * dome_r);
                    let n = if cn.dot(r_dir) > 0.05 { cn } else { r_dir };
                    *v = cp_pt + n * (h + params.offset);
                }
            }
        }
    }

    out.ensure_outward_winding();
    Ok(out)
}
