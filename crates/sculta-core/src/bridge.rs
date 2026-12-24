//! Ordered edge-loop bridging with explicit twist and neighbor corner UVs/colors (#869).

use crate::boolean::{check_self_intersections, OverlapCheck};
use crate::invariants::MeshInvariants;
use crate::mesh::{DirectedFaceIndex, PolyMesh};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

/// Result of [`bridge_loops`]: bridged watertight mesh and rail edges `[a_i, b_j]` connecting
/// corresponding vertices of the two loops.
#[derive(Debug, Clone)]
pub struct BridgeResult {
    pub mesh: PolyMesh,
    /// Rail edges connecting `loop_a[i]` to `loop_b[(twist - i) mod n]`.
    pub rails: Vec<[usize; 2]>,
}

/// Bridge two equal-sized, disjoint ordered edge loops with explicit `twist`, removing both
/// facing caps if present and transferring per-corner UVs and colors from the retained neighbors (#869).
///
/// `loop_a` and `loop_b` are vertex cycles without repeating the starting vertex. Index `i` of
/// `loop_a` joins index `(twist - i) mod n` of `loop_b`. Retained input faces stay in their
/// original order, followed by one new quad per loop edge (inheriting material from `loop_a`'s
/// retained neighbor). Both facing caps must either be present (and removed) or both absent
/// (already open rims); removing only one cap returns an error. The resulting mesh must close to
/// a valid solid and pass the bounded self-intersection check.
pub fn bridge_loops(
    mesh: &PolyMesh,
    loop_a: &[usize],
    loop_b: &[usize],
    twist: usize,
    op_id: u32,
) -> Result<BridgeResult, String> {
    let n = loop_a.len();
    if n < 3 || loop_b.len() != n {
        return Err(format!(
            "bridge_loops: loops must have equal length >= 3 (got {} and {})",
            loop_a.len(),
            loop_b.len()
        ));
    }
    let nv = mesh.verts.len();
    let mut seen: HashSet<usize> = HashSet::with_capacity(n * 2);
    for &v in loop_a.iter().chain(loop_b.iter()) {
        if v >= nv {
            return Err(format!(
                "bridge_loops: vertex index {v} out of range (verts={nv})"
            ));
        }
        if !seen.insert(v) {
            return Err(format!(
                "bridge_loops: loops must be simple and disjoint (repeated vertex {v})"
            ));
        }
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !f.uvs.is_empty() && f.uvs.len() != f.verts.len() {
            return Err(format!("bridge_loops: incomplete UV array on face {fi}"));
        }
        if !f.colors.is_empty() && f.colors.len() != f.verts.len() {
            return Err(format!("bridge_loops: incomplete color array on face {fi}"));
        }
    }

    // Check whether both facing caps are present in `mesh` (or both absent).
    let mut face_index =
        DirectedFaceIndex::new(mesh.faces.iter().map(|f| f.verts.as_slice()));
    let cap_a = face_index.take(loop_a).map(|(fi, _)| fi);
    let cap_b = face_index.take(loop_b).map(|(fi, _)| fi);
    if cap_a.is_some() != cap_b.is_some() {
        return Err(
            "bridge_loops: only one facing cap is present (both caps must be present or both open)"
                .into(),
        );
    }

    // Build half-edge lookup over retained faces (excluding the two removed caps, if present).
    let mut retained_he: HashMap<(usize, usize), (usize, usize, usize)> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if Some(fi) == cap_a || Some(fi) == cap_b {
            continue;
        }
        let m = f.verts.len();
        for ci in 0..m {
            let u = f.verts[ci];
            let v = f.verts[(ci + 1) % m];
            let next_ci = (ci + 1) % m;
            if retained_he.insert((u, v), (fi, ci, next_ci)).is_some() {
                return Err(format!(
                    "bridge_loops: duplicate retained half-edge ({u}, {v})"
                ));
            }
        }
    }

    // Compute rails: index i joins (twist - i) mod n.
    let twist_mod = twist % n;
    let mut rails = Vec::with_capacity(n);
    for (i, &a) in loop_a.iter().enumerate() {
        let j = (twist_mod + n - i) % n;
        rails.push([a, loop_b[j]]);
    }

    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.surfaces = mesh.surfaces.clone();

    for (fi, f) in mesh.faces.iter().enumerate() {
        if Some(fi) == cap_a || Some(fi) == cap_b {
            continue;
        }
        out.faces.push(f.clone());
    }

    for i in 0..n {
        let inx = (i + 1) % n;
        let a0 = rails[i][0];
        let a1 = rails[inx][0];
        let b0 = rails[i][1];
        let b1 = rails[inx][1];

        // Wall quad is [a0, a1, b1, b0].
        // Retained neighbor on side A must carry opposite half-edge (a1 -> a0).
        // Retained neighbor on side B must carry opposite half-edge (b0 -> b1).
        let &(fa, ca_1, ca_0) = retained_he.get(&(a1, a0)).ok_or_else(|| {
            format!("bridge_loops: missing retained neighbor across side-A edge ({a1}, {a0})")
        })?;
        let &(fb, cb_0, cb_1) = retained_he.get(&(b0, b1)).ok_or_else(|| {
            format!("bridge_loops: missing retained neighbor across side-B edge ({b0}, {b1})")
        })?;
        // Neither half-edge (a0, a1) nor (b1, b0) may already be occupied by a retained face.
        if retained_he.contains_key(&(a0, a1)) || retained_he.contains_key(&(b1, b0)) {
            return Err("bridge_loops: bridge edge already occupied by retained face".into());
        }

        let face_a = &mesh.faces[fa];
        let face_b = &mesh.faces[fb];
        let wall_fi = out.add_face(SmallVec::from_slice(&[a0, a1, b1, b0]), op_id, Some("bridge"));
        out.faces[wall_fi].mat_id = face_a.mat_id;
        if !face_a.uvs.is_empty() && !face_b.uvs.is_empty() {
            out.faces[wall_fi].uvs = vec![
                face_a.uvs[ca_0],
                face_a.uvs[ca_1],
                face_b.uvs[cb_1],
                face_b.uvs[cb_0],
            ];
        }
        if !face_a.colors.is_empty() && !face_b.colors.is_empty() {
            out.faces[wall_fi].colors = vec![
                face_a.colors[ca_0],
                face_a.colors[ca_1],
                face_b.colors[cb_1],
                face_b.colors[cb_0],
            ];
        }
    }

    let inv = MeshInvariants::compute(&out);
    if !inv.is_valid_solid() {
        return Err(format!(
            "bridge_loops: result is not a valid closed solid (WT={}, B={}, NM={}, vol={:.4})",
            inv.watertight, inv.boundary_edges, inv.non_manifold_edges, inv.signed_volume
        ));
    }
    match check_self_intersections(&out, 200_000) {
        OverlapCheck::Clear => {}
        OverlapCheck::Overlap => {
            return Err("bridge_loops: bridged solid self-intersects".into());
        }
        OverlapCheck::Unverified => {
            return Err(
                "bridge_loops: bounded self-intersection check exceeded verification budget".into(),
            );
        }
    }

    Ok(BridgeResult { mesh: out, rails })
}
