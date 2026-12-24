//! Directed quad-ring loop cuts with face ancestry and per-corner attribute interpolation (#868).

use crate::invariants::MeshInvariants;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

/// Result of [`cut_quad_ring`]: subdivided mesh, per-output-face source face index, and newly
/// inserted cross edges in loop order.
#[derive(Debug, Clone)]
pub struct QuadRingCut {
    pub mesh: PolyMesh,
    /// Input face index that originated each face in [`Self::mesh`].
    pub source_faces: Vec<usize>,
    /// Newly created cross-ring edges `[u, v]` (one per `(fraction, ring_quad)`).
    pub edges: Vec<[usize; 2]>,
}

const MAX_GENERATED_VERTS: usize = 1_000_000;

fn lerp_f32_arr<const N: usize>(a: [f32; N], b: [f32; N], t: f64) -> [f32; N] {
    let mut out = [0.0f32; N];
    let s = 1.0 - t;
    for i in 0..N {
        out[i] = (f64::from(a[i]) * s + f64::from(b[i]) * t) as f32;
    }
    out
}

fn is_convex_planar_quad(mesh: &PolyMesh, fi: usize, plane_tol: f64) -> bool {
    let f = &mesh.faces[fi];
    if f.verts.len() != 4 {
        return false;
    }
    let p = [
        mesh.verts[f.verts[0]],
        mesh.verts[f.verts[1]],
        mesh.verts[f.verts[2]],
        mesh.verts[f.verts[3]],
    ];
    let n = mesh.face_normal(fi);
    let nl = n.len();
    if !nl.is_finite() || nl <= 1e-12 {
        return false;
    }
    let unit_n = n / nl;
    let c = (p[0] + p[1] + p[2] + p[3]) * 0.25;
    for &pt in &p {
        if (pt - c).dot(unit_n).abs() > plane_tol {
            return false;
        }
    }
    for i in 0..4 {
        let e1 = p[(i + 1) % 4] - p[i];
        let e2 = p[(i + 2) % 4] - p[(i + 1) % 4];
        if e1.cross(e2).dot(unit_n) <= 1e-12 {
            return false;
        }
    }
    true
}

/// Insert directed linear loop cuts along the closed quad ring crossing directed edge `[a, b]`
/// at strictly increasing `fractions` in `(0.0, 1.0)` (#868).
///
/// Fractions run from `edge[0]` toward `edge[1]` and propagate consistently around the quad ring.
/// Adjacent quads share newly inserted vertex positions while sampling their own `uvs` and
/// `colors` corner layers. Rejects open/non-manifold inputs, non-edge/diagonal seeds, non-quad
/// or non-convex/warped ring faces, invalid/unsorted fractions, samples leaving a referenced
/// analytic surface, and cuts exceeding `1_000_000` generated vertices.
pub fn cut_quad_ring(
    mesh: &PolyMesh,
    edge: [usize; 2],
    fractions: &[f64],
    op_id: u32,
) -> Result<QuadRingCut, String> {
    if fractions.is_empty() {
        return Err("cut_quad_ring: fractions must not be empty".into());
    }
    let mut prev_t = 0.0f64;
    for &t in fractions {
        if !t.is_finite() || t <= 0.0 || t >= 1.0 || t <= prev_t {
            return Err(format!(
                "cut_quad_ring: fractions must be finite, strictly in (0, 1), and strictly increasing (bad value {t})"
            ));
        }
        prev_t = t;
    }
    let nv = mesh.verts.len();
    let [seed_a, seed_b] = edge;
    if seed_a == seed_b || seed_a >= nv || seed_b >= nv {
        return Err(format!(
            "cut_quad_ring: invalid seed edge [{seed_a}, {seed_b}]"
        ));
    }
    let inv = MeshInvariants::compute(mesh);
    if !inv.watertight
        || !inv.consistent_winding
        || inv.boundary_edges > 0
        || inv.non_manifold_edges > 0
        || inv.non_manifold_verts > 0
    {
        return Err("cut_quad_ring: input mesh must be a closed oriented solid".into());
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !f.uvs.is_empty() && f.uvs.len() != f.verts.len() {
            return Err(format!(
                "cut_quad_ring: incomplete UV array on face {fi}"
            ));
        }
        if !f.colors.is_empty() && f.colors.len() != f.verts.len() {
            return Err(format!(
                "cut_quad_ring: incomplete color array on face {fi}"
            ));
        }
    }

    // Build directed half-edge -> (face_idx, corner_idx).
    let mut he_map: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for ci in 0..n {
            let u = f.verts[ci];
            let v = f.verts[(ci + 1) % n];
            if he_map.insert((u, v), (fi, ci)).is_some() {
                return Err(format!("cut_quad_ring: duplicate directed edge ({u}, {v})"));
            }
        }
    }
    if !he_map.contains_key(&(seed_a, seed_b)) || !he_map.contains_key(&(seed_b, seed_a)) {
        return Err(format!(
            "cut_quad_ring: [{seed_a}, {seed_b}] is not a mesh edge"
        ));
    }

    let char_len = mesh.aabb().size().len().max(1.0);
    let plane_tol = 1e-5 * char_len;
    let surf_tol = 1e-4 * char_len;

    // Walk the closed quad ring starting from directed edge `seed_a -> seed_b` (walking into the
    // face containing half-edge `seed_a -> seed_b`).
    // In a quad `[a, b, c, d]` where edge `a -> b` runs from `t=0` to `t=1`:
    // the opposite edge in the same quad is `c -> d`, which runs from `t=1` (`c`) to `t=0` (`d`),
    // so directed from `t=0` to `t=1` it is `d -> c`!
    // The next quad across edge `(c, d)` contains the opposite half-edge `(d, c)`!
    let mut ring_edges: Vec<[usize; 2]> = Vec::new();
    let mut ring_quads: Vec<(usize, usize)> = Vec::new(); // (face_idx, corner_of_a)
    let mut visited_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut visited_faces: HashSet<usize> = HashSet::new();

    let mut cur_a = seed_a;
    let mut cur_b = seed_b;
    loop {
        if !visited_edges.insert(edge_key(cur_a, cur_b)) {
            return Err("cut_quad_ring: ring revisited an edge without closing cleanly".into());
        }
        ring_edges.push([cur_a, cur_b]);
        let &(fi, ci_a) = he_map
            .get(&(cur_a, cur_b))
            .ok_or_else(|| "cut_quad_ring: broken half-edge adjacency".to_string())?;
        if !visited_faces.insert(fi) {
            return Err("cut_quad_ring: quad ring self-intersects".into());
        }
        if !is_convex_planar_quad(mesh, fi, plane_tol) {
            return Err(format!(
                "cut_quad_ring: face {fi} is not a convex planar quad"
            ));
        }
        ring_quads.push((fi, ci_a));

        let fv = &mesh.faces[fi].verts;
        let next_b = fv[(ci_a + 2) % 4]; // c (t=1 side)
        let next_a = fv[(ci_a + 3) % 4]; // d (t=0 side)
        if next_a == seed_a && next_b == seed_b {
            break;
        }
        if next_a == seed_b && next_b == seed_a {
            return Err("cut_quad_ring: Mobius/reversed orientation around quad ring".into());
        }
        cur_a = next_a;
        cur_b = next_b;
    }

    // Reject repeated endpoints across ring edges.
    let mut used_verts: HashSet<usize> = HashSet::with_capacity(ring_edges.len() * 2);
    for &[a, b] in &ring_edges {
        if !used_verts.insert(a) || !used_verts.insert(b) {
            return Err("cut_quad_ring: ring edges share a repeated endpoint".into());
        }
    }

    let k = fractions.len();
    let n_ring = ring_edges.len();
    let new_vert_count = n_ring.saturating_mul(k);
    if new_vert_count > MAX_GENERATED_VERTS {
        return Err(format!(
            "cut_quad_ring: generated vertex count ({new_vert_count}) exceeds limit ({MAX_GENERATED_VERTS})"
        ));
    }

    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.surfaces = mesh.surfaces.clone();

    // Create `k` new vertices along each ring edge in ring order, verifying analytic surfaces.
    let mut edge_samples: Vec<Vec<usize>> = Vec::with_capacity(n_ring);
    for (ei, &[a, b]) in ring_edges.iter().enumerate() {
        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let f_left = ring_quads[ei].0;
        let f_right = ring_quads[(ei + n_ring - 1) % n_ring].0;
        let mut vids = Vec::with_capacity(k);
        for &t in fractions {
            let p = pa.lerp(pb, t);
            for fi in [f_left, f_right] {
                if let Some(sr) = mesh.faces[fi].surface {
                    if let Some(surf) = mesh.surfaces.get(sr.id as usize) {
                        if surf.signed_distance(p).abs() > surf_tol {
                            return Err(format!(
                                "cut_quad_ring: sample on face {fi} departs from analytic surface"
                            ));
                        }
                    }
                }
            }
            vids.push(out.add_vert(p));
        }
        edge_samples.push(vids);
    }

    let ring_face_pos: HashMap<usize, usize> = ring_quads
        .iter()
        .enumerate()
        .map(|(pos, &(fi, _))| (fi, pos))
        .collect();

    let mut source_faces = Vec::with_capacity(mesh.faces.len() + n_ring * k);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let Some(&pos) = ring_face_pos.get(&fi) else {
            out.faces.push(f.clone());
            source_faces.push(fi);
            continue;
        };
        let ci_a = ring_quads[pos].1;
        let ci_b = (ci_a + 1) % 4;
        let ci_c = (ci_a + 2) % 4;
        let ci_d = (ci_a + 3) % 4;

        let va = f.verts[ci_a];
        let vb = f.verts[ci_b];
        let vc = f.verts[ci_c];
        let vd = f.verts[ci_d];

        let left_v = &edge_samples[pos];
        let right_v = &edge_samples[(pos + 1) % n_ring];

        let mut left_chain = Vec::with_capacity(k + 2);
        left_chain.push((va, 0.0f64));
        for (j, &t) in fractions.iter().enumerate() {
            left_chain.push((left_v[j], t));
        }
        left_chain.push((vb, 1.0f64));

        let mut right_chain = Vec::with_capacity(k + 2);
        right_chain.push((vd, 0.0f64));
        for (j, &t) in fractions.iter().enumerate() {
            right_chain.push((right_v[j], t));
        }
        right_chain.push((vc, 1.0f64));

        for band in 0..=k {
            let (v0, t0) = left_chain[band];
            let (v1, t1) = left_chain[band + 1];
            let (v2, _) = right_chain[band + 1];
            let (v3, _) = right_chain[band];

            let mut nf = f.clone();
            nf.verts = SmallVec::from_slice(&[v0, v1, v2, v3]);
            nf.op_id = op_id;
            if !f.uvs.is_empty() {
                let u_a = f.uvs[ci_a];
                let u_b = f.uvs[ci_b];
                let u_c = f.uvs[ci_c];
                let u_d = f.uvs[ci_d];
                nf.uvs = vec![
                    lerp_f32_arr(u_a, u_b, t0),
                    lerp_f32_arr(u_a, u_b, t1),
                    lerp_f32_arr(u_d, u_c, t1),
                    lerp_f32_arr(u_d, u_c, t0),
                ];
            }
            if !f.colors.is_empty() {
                let c_a = f.colors[ci_a];
                let c_b = f.colors[ci_b];
                let c_c = f.colors[ci_c];
                let c_d = f.colors[ci_d];
                nf.colors = vec![
                    lerp_f32_arr(c_a, c_b, t0),
                    lerp_f32_arr(c_a, c_b, t1),
                    lerp_f32_arr(c_d, c_c, t1),
                    lerp_f32_arr(c_d, c_c, t0),
                ];
            }
            out.faces.push(nf);
            source_faces.push(fi);
        }
    }

    let mut edges = Vec::with_capacity(n_ring * k);
    for j in 0..k {
        for pos in 0..n_ring {
            let u = edge_samples[pos][j];
            let v = edge_samples[(pos + 1) % n_ring][j];
            edges.push([u, v]);
        }
    }

    out.clear_certs();
    Ok(QuadRingCut {
        mesh: out,
        source_faces,
        edges,
    })
}
