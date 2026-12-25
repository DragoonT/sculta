//! Automatic post-operation topological & geometric invariant checker.

use crate::sorting::SharedSort as _;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::fmt;

/// Smallest `volume / surface_area^1.5` a solid may have; see [`MeshInvariants::compactness`].
pub(crate) const MIN_COMPACTNESS: f64 = 1e-9;

#[inline]
pub(crate) fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
pub(crate) fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        parent[rb as usize] = ra;
    }
}

// A root always points to itself, even before path compression.
fn dsu_root_count(parent: &[u32]) -> usize {
    parent.iter().enumerate().filter(|&(i, &p)| p as usize == i).count()
}

// Convert bucket sizes to write cursors. After filling, each cursor is its bucket's end.
fn bucket_starts(counts: &mut [u32]) -> usize {
    let mut total = 0;
    for count in counts {
        let size = *count;
        *count = total;
        total += size;
    }
    total as usize
}

pub struct DisplayVolume(pub f64);

impl fmt::Display for DisplayVolume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = self.0;
        if f.sign_plus() && value.is_sign_positive() {
            f.write_str("+")?;
        }
        if value != 0.0 && value.abs() < 0.001 {
            write!(f, "{value:.2e}")
        } else if value != 0.0 && value.abs() < 0.01 {
            write!(f, "{value:.5}")
        } else {
            write!(f, "{value:.3}")
        }
    }
}

/// Fast byte-identical append for `DisplayVolume(value)` without invoking Dragonbox on ordinary volumes.
#[inline]
pub(crate) fn push_display_volume(out: &mut String, value: f64) {
    push_display_volume_impl(out, value, false);
}

/// Fast byte-identical append for `{:+}` formatting of `DisplayVolume(value)`.
#[inline]
pub(crate) fn push_display_volume_signed(out: &mut String, value: f64) {
    push_display_volume_impl(out, value, true);
}

#[inline]
fn push_display_volume_impl(out: &mut String, value: f64, sign_plus: bool) {
    use std::fmt::Write as _;
    let av = value.abs();
    if (value == 0.0 || av >= 0.01) && av < 1_000_000.0 {
        let scaled = av * 1000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-4 {
            let n = scaled.round() as u64;
            let int_part = (n / 1000) as usize;
            let frac_part = (n % 1000) as usize;
            if value.is_sign_negative() {
                out.push('-');
            } else if sign_plus {
                out.push('+');
            }
            crate::export::push_usize_str(out, int_part);
            let d0 = b'0' + (frac_part / 100) as u8;
            let rem = frac_part % 100;
            let d1 = b'0' + (rem / 10) as u8;
            let d2 = b'0' + (rem % 10) as u8;
            let buf = [b'.', d0, d1, d2];
            // SAFETY: `buf` is 4 ASCII bytes ('.' and '0'..='9').
            unsafe { out.as_mut_vec().extend_from_slice(&buf) };
            return;
        }
    }
    if sign_plus {
        let _ = write!(out, "{:+}", DisplayVolume(value));
    } else {
        let _ = write!(out, "{}", DisplayVolume(value));
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInvariants {
    pub verts: usize,
    pub edges: usize,
    pub faces: usize,
    pub tris: usize,
    pub euler: i64,
    pub genus: i64,
    pub watertight: bool,
    pub consistent_winding: bool,
    pub non_manifold_edges: usize,
    #[serde(default)]
    pub non_manifold_verts: usize,
    pub boundary_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub components: usize,
    pub signed_volume: f64,
    pub volume: f64,
    #[serde(default)]
    pub surface_area: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub tags: BTreeMap<String, usize>,
}

thread_local! {
    static CERT_DSU_SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct CertDsuGuard<'a>(std::cell::RefMut<'a, Vec<u32>>);

impl Drop for CertDsuGuard<'_> {
    fn drop(&mut self) {
        self.0.clear();
        if self.0.capacity() > 65_536 {
            *self.0 = Vec::new();
        }
    }
}

impl MeshInvariants {
    /// Sort-based, zero-HashMap invariant computation with Union-Find component counting.
    ///
    /// A mesh certified closed-manifold ([`PolyMesh::manifold_certified`], e.g. by the boolean
    /// that produced it) skips the edge grouping and vertex-fan passes: on such a mesh they can
    /// only find what the certificate states, and every other field is computed the same way.
    pub fn compute(mesh: &PolyMesh) -> Self {
        Self::compute_known(mesh, mesh.manifold_certified())
    }

    /// [`Self::compute`] when the caller already checked [`PolyMesh::manifold_certified`].
    pub(crate) fn compute_known(mesh: &PolyMesh, manifold_certified: bool) -> Self {
        if manifold_certified {
            if let Some(inv) = Self::compute_impl(mesh, true) {
                return inv;
            }
        }
        Self::compute_impl(mesh, false).unwrap_or_else(|| unreachable!("full pass always returns"))
    }

    /// Lightweight topology-only manifoldness check returning `(watertight, boundary_edges,
    /// non_manifold_edges)`. Matches [`Self::compute`]'s exact `watertight`, `boundary_edges`,
    /// and `non_manifold_edges` values without computing AABB, volume/triangulation, surface area,
    /// connected components, or tag histograms.
    pub(crate) fn check_manifold_closure(mesh: &PolyMesh) -> (bool, usize, usize) {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        if faces == 0 {
            return (false, 0, 0);
        }
        if mesh.manifold_certified() && mesh.verts.iter().all(|v| v.is_finite()) {
            let mut valid = true;
            let mut half_edge_total = 0usize;
            for f in &mesh.faces {
                let fv = &f.verts;
                let n = fv.len();
                if n < 3 || fv.iter().any(|&vi| vi >= verts) {
                    valid = false;
                    break;
                }
                if n == 3 {
                    if (fv[0] == fv[1]) | (fv[1] == fv[2]) | (fv[2] == fv[0]) {
                        valid = false;
                        break;
                    }
                    half_edge_total += 3;
                } else {
                    let mut fe = 0usize;
                    let mut prev = fv[n - 1];
                    for &v in fv {
                        if prev != v {
                            fe += 1;
                        }
                        prev = v;
                    }
                    if fe < 3 {
                        valid = false;
                        break;
                    }
                    half_edge_total += fe;
                }
            }
            if valid && half_edge_total % 2 == 0 {
                return (true, 0, 0);
            }
        }

        let nan_verts = mesh.verts.iter().any(|v| !v.is_finite());
        let mut fill: Vec<u32> = vec![0; verts];
        let mut corner_count: Vec<u32> = vec![0; verts];
        let mut topo_invalid_faces = 0usize;
        let mut consistent_winding = true;

        // Pass 1: count outgoing bucket sizes `fill[min(u, v)]` and per-vertex corner counts directly
        // without allocating an intermediate 16 B/edge `half_edges` staging buffer.
        for f in &mesh.faces {
            let fv = f.verts.as_slice();
            let n = fv.len();
            if let &[a, b, c] = fv {
                if a >= verts || b >= verts || c >= verts {
                    topo_invalid_faces += 1;
                    consistent_winding = false;
                    continue;
                }
                if a != b && b != c && c != a {
                    fill[a.min(b)] += 1;
                    fill[b.min(c)] += 1;
                    fill[c.min(a)] += 1;
                    corner_count[a] += 1;
                    corner_count[b] += 1;
                    corner_count[c] += 1;
                    continue;
                }
            }
            if fv.iter().any(|&vi| vi >= verts) {
                topo_invalid_faces += 1;
                consistent_winding = false;
                continue;
            }
            if n < 3 {
                topo_invalid_faces += 1;
            }
            let mut face_edges = 0usize;
            for i in 0..n {
                let u = fv[i];
                let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
                if u == v {
                    continue;
                }
                face_edges += 1;
                fill[u.min(v)] += 1;
            }
            if n >= 3 {
                if face_edges < 3 {
                    topo_invalid_faces += 1;
                } else if face_edges == n {
                    for &vi in fv {
                        corner_count[vi] += 1;
                    }
                } else {
                    for i in 0..n {
                        let next = if i + 1 < n { fv[i + 1] } else { fv[0] };
                        if fv[i] != next {
                            corner_count[fv[i]] += 1;
                        }
                    }
                }
            }
        }

        // Pass 2: scatter packed 8-byte `(v_dir, fi)` entries (`(v << 1) | dir_bit`) directly into buckets.
        let total_he = bucket_starts(&mut fill);
        let mut grouped: Vec<(u32, u32)> = Vec::with_capacity(total_he);
        {
            let spare = grouped.spare_capacity_mut();
            for (fi, f) in mesh.faces.iter().enumerate() {
                let fv = f.verts.as_slice();
                let fi32 = fi as u32;
                if let &[a, b, c] = fv {
                    if a >= verts || b >= verts || c >= verts {
                        continue;
                    }
                    for (u, v) in [(a, b), (b, c), (c, a)] {
                        if u == v {
                            continue;
                        }
                        let (lo, v_dir) = if u < v {
                            (u, ((v as u32) << 1) | 1)
                        } else {
                            (v, (u as u32) << 1)
                        };
                        let slot = &mut fill[lo];
                        spare[*slot as usize].write((v_dir, fi32));
                        *slot += 1;
                    }
                    continue;
                }
                let n = fv.len();
                if fv.iter().any(|&vi| vi >= verts) {
                    continue;
                }
                for i in 0..n {
                    let u = fv[i];
                    let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
                    if u == v {
                        continue;
                    }
                    let (lo, v_dir) = if u < v {
                        (u, ((v as u32) << 1) | 1)
                    } else {
                        (v, (u as u32) << 1)
                    };
                    let slot = &mut fill[lo];
                    spare[*slot as usize].write((v_dir, fi32));
                    *slot += 1;
                }
            }
        }
        // SAFETY: Pass 1 and Pass 2 visit the exact same non-degenerate edges, advancing each
        // bucket cursor across `0..total_he` exactly once.
        unsafe { grouped.set_len(total_he) };

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut start = 0usize;
        for end in fill {
            let end = end as usize;
            let bucket = &mut grouped[start..end];
            start = end;
            let blen = bucket.len();
            if blen == 0 {
                continue;
            }
            if blen <= 16 {
                for idx in 1..blen {
                    let cur = bucket[idx];
                    let cur_v = cur.0 >> 1;
                    let mut j = idx;
                    while j > 0 && (bucket[j - 1].0 >> 1) > cur_v {
                        bucket[j] = bucket[j - 1];
                        j -= 1;
                    }
                    bucket[j] = cur;
                }
            } else {
                bucket.sort_unstable_by_key(|&(vd, _)| vd >> 1);
            }
            let mut i = 0usize;
            while i < blen {
                let v = bucket[i].0 >> 1;
                let mut j = i + 1;
                while j < blen && (bucket[j].0 >> 1) == v {
                    j += 1;
                }
                let run = j - i;
                if run == 2 {
                    let e0 = bucket[i];
                    let e1 = bucket[i + 1];
                    if e0.1 == e1.1 {
                        // Intra-face self-pair `(u, v)` appearing twice on the same face.
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    } else if ((e0.0 ^ e1.0) & 1) == 0 {
                        // Both half-edges have the same orientation.
                        consistent_winding = false;
                    }
                } else if run == 1 {
                    boundary_edges += 1;
                } else {
                    non_manifold_edges += 1;
                    consistent_winding = false;
                }
                i = j;
            }
        }

        // Skip the vertex-star fan pass if edge/face checks already ruled out watertightness.
        if topo_invalid_faces > 0
            || boundary_edges > 0
            || non_manifold_edges > 0
            || nan_verts
            || !consistent_winding
        {
            return (false, boundary_edges, non_manifold_edges);
        }

        let mut cursor = corner_count;
        let total = bucket_starts(&mut cursor);
        let mut corners = vec![(0u32, 0u32); total];
        let mut dedup_buf: SmallVec<[usize; 8]> = SmallVec::new();
        for f in &mesh.faces {
            let fv = &f.verts;
            let n = fv.len();
            if n < 3 || fv.iter().any(|&vi| vi >= verts) {
                continue;
            }
            let has_consec_dup = (0..n).any(|k| {
                let next = if k + 1 < n { fv[k + 1] } else { fv[0] };
                fv[k] == next
            });
            if !has_consec_dup {
                for k in 0..n {
                    let prev = fv[if k == 0 { n - 1 } else { k - 1 }] as u32;
                    let v = fv[k];
                    let next = fv[if k + 1 == n { 0 } else { k + 1 }] as u32;
                    let pos = cursor[v] as usize;
                    cursor[v] += 1;
                    corners[pos] = (prev, next);
                }
            } else {
                dedup_buf.clear();
                for k in 0..n {
                    let next = if k + 1 < n { fv[k + 1] } else { fv[0] };
                    if fv[k] != next {
                        dedup_buf.push(fv[k]);
                    }
                }
                let dn = dedup_buf.len();
                if dn >= 3 {
                    for k in 0..dn {
                        let prev = dedup_buf[if k == 0 { dn - 1 } else { k - 1 }] as u32;
                        let v = dedup_buf[k];
                        let next = dedup_buf[if k + 1 == dn { 0 } else { k + 1 }] as u32;
                        let pos = cursor[v] as usize;
                        cursor[v] += 1;
                        corners[pos] = (prev, next);
                    }
                }
            }
        }

        let mut first_corner = vec![0u32; verts];
        let mut v_parent: Vec<u32> = Vec::with_capacity(32);
        let mut end = 0;
        for next in cursor {
            let start = end;
            end = next as usize;
            let deg = end - start;
            if deg <= 1 {
                continue;
            }
            let slice = &corners[start..end];
            if deg == 2 {
                let (a0, b0) = slice[0];
                let (a1, b1) = slice[1];
                if a0 != a1 && a0 != b1 && b0 != a1 && b0 != b1 {
                    return (false, boundary_edges, non_manifold_edges);
                }
                continue;
            }
            v_parent.clear();
            v_parent.extend(0..deg as u32);
            for (ci, &(a, b)) in slice.iter().enumerate() {
                let ci32 = ci as u32;
                for nbr in [a, b] {
                    let first = &mut first_corner[nbr as usize];
                    if *first <= start as u32 {
                        *first = start as u32 + ci32 + 1;
                    } else {
                        dsu_union(&mut v_parent, *first - start as u32 - 1, ci32);
                    }
                }
            }
            let r0 = dsu_find(&mut v_parent, 0);
            if (1..deg).any(|ci| dsu_find(&mut v_parent, ci as u32) != r0) {
                return (false, boundary_edges, non_manifold_edges);
            }
        }

        (true, 0, 0)
    }

    fn compute_impl(mesh: &PolyMesh, certified: bool) -> Option<Self> {
        let verts = mesh.verts.len();
        if !certified {
            Self::compute_impl_with_dsu(mesh, false, &mut [])
        } else if verts <= 64 {
            let mut stack_parent = [u32::MAX; 64];
            Self::compute_impl_with_dsu(mesh, true, &mut stack_parent[..verts])
        } else {
            CERT_DSU_SCRATCH.with(|cell| {
                let mut g = CertDsuGuard(cell.borrow_mut());
                g.0.clear();
                g.0.resize(verts, u32::MAX);
                Self::compute_impl_with_dsu(mesh, true, g.0.as_mut_slice())
            })
        }
    }

    fn compute_impl_with_dsu(
        mesh: &PolyMesh,
        certified: bool,
        cert_p: &mut [u32],
    ) -> Option<Self> {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        let mut nan_verts = 0usize;
        let mut bb = Aabb::empty();
        for &v in &mesh.verts {
            if !v.is_finite() {
                nan_verts += 1;
            }
            bb.include(v);
        }

        let vol_origin = if bb.is_valid() && bb.center().is_finite() {
            bb.center()
        } else {
            Vec3::ZERO
        };

        // Single-pass area/tri/volume + per-bucket half-edge counts (or fused certified DSU, #818).
        let mut bucket_start: Vec<u32> = if certified {
            Vec::new()
        } else {
            vec![0; verts + 1]
        };
        let mut all_valid_tris = !certified
            && (verts as u64) < (1u64 << 32)
            && (faces as u64).saturating_mul(3) < (1u64 << 31);
        let mut half_edge_total = 0usize;
        let mut degenerate_faces = 0usize;
        let mut topo_invalid_faces = 0usize;
        let mut consistent_winding = true;
        let mut tris = 0usize;
        let mut vol6 = 0.0f64;
        let mut surface_area = 0.0f64;

        #[inline(always)]
        fn dsu_activate_root(parent: &mut [u32], v: usize) -> u32 {
            let p = parent[v];
            if p == u32::MAX {
                parent[v] = v as u32;
                v as u32
            } else if p == v as u32 || parent[p as usize] == p {
                p
            } else {
                dsu_find(parent, p)
            }
        }
        #[inline(always)]
        fn dsu_link_vert(parent: &mut [u32], vi: usize, root: u32) {
            let p = parent[vi];
            if p == root {
                return;
            }
            if p == u32::MAX {
                parent[vi] = root;
            } else {
                let other = if parent[p as usize] == p { p } else { dsu_find(parent, p) };
                if other != root {
                    parent[other as usize] = root;
                }
            }
        }

        for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            if n == 3 {
                let (i0, i1, i2) = (fv[0], fv[1], fv[2]);
                if (i0 >= verts) | (i1 >= verts) | (i2 >= verts) {
                    degenerate_faces += 1;
                    topo_invalid_faces += 1;
                    consistent_winding = false;
                    all_valid_tris = false;
                    continue;
                }
                tris += 1;
                let v0 = mesh.verts[i0];
                let v1 = mesh.verts[i1];
                let v2 = mesh.verts[i2];
                let area_vec = (v1 - v0).cross(v2 - v0);
                // `(v0 - O) . ((v1 - v0) x (v2 - v0)) == (v0 - O) . ((v1 - O) x (v2 - O))` (1 cross vs 2).
                vol6 += (v0 - vol_origin).dot(area_vec);
                let f_area = 0.5 * area_vec.len();
                surface_area += f_area;
                if f_area < 1e-12 {
                    degenerate_faces += 1;
                }
                if certified {
                    if (i0 == i1) | (i1 == i2) | (i2 == i0) {
                        return None;
                    }
                    half_edge_total += 3;
                    let root = dsu_activate_root(cert_p, i0);
                    dsu_link_vert(cert_p, i1, root);
                    dsu_link_vert(cert_p, i2, root);
                    continue;
                }
            } else if n == 4 {
                all_valid_tris = false;
                let (i0, i1, i2, i3) = (fv[0], fv[1], fv[2], fv[3]);
                if (i0 >= verts) | (i1 >= verts) | (i2 >= verts) | (i3 >= verts) {
                    degenerate_faces += 1;
                    topo_invalid_faces += 1;
                    consistent_winding = false;
                    continue;
                }
                tris += 2;
                let v0 = mesh.verts[i0];
                let v1 = mesh.verts[i1];
                let v2 = mesh.verts[i2];
                let v3 = mesh.verts[i3];
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let e3 = v3 - v0;
                let c012 = e1.cross(e2);
                let c023 = e2.cross(e3);
                let area_vec = c012 + c023;
                // Reuse `c012`/`c023` + algebraic identities `c130 = e1 x e3`,
                // `c123 = area_vec - c130`, `c023.area_vec = area_sq - c012.area_vec`,
                // and `a.(b x c) + a.(c x d) = a.area_vec` (branchless across all quads).
                let area_sq = area_vec.len_sq();
                let margin = 1e-9 * area_sq;
                let c012_dot = c012.dot(area_vec);
                let c023_dot = area_sq - c012_dot;
                let c130 = e1.cross(e3);
                let c130_dot = c130.dot(area_vec);
                let c123_dot = area_sq - c130_dot;
                if area_sq > 1e-24
                    && c012_dot > margin
                    && c023_dot > margin
                    && c123_dot > margin
                    && c130_dot > margin
                {
                    if e2.len_sq() <= (e1 - e3).len_sq() {
                        vol6 += (v0 - vol_origin).dot(area_vec);
                    } else {
                        vol6 += (v1 - vol_origin).dot(area_vec);
                    }
                } else {
                    for [ia, ib, ic] in mesh.triangulate_face(fi) {
                        let pa = mesh.verts[ia] - vol_origin;
                        let pb = mesh.verts[ib] - vol_origin;
                        let pc = mesh.verts[ic] - vol_origin;
                        vol6 += pa.dot(pb.cross(pc));
                    }
                }
                let f_area = 0.5 * area_sq.sqrt();
                surface_area += f_area;
                if f_area < 1e-12 {
                    degenerate_faces += 1;
                }
                if certified && (i0 != i1) && (i1 != i2) && (i2 != i3) && (i3 != i0) {
                    half_edge_total += 4;
                    let root = dsu_activate_root(cert_p, i0);
                    dsu_link_vert(cert_p, i1, root);
                    dsu_link_vert(cert_p, i2, root);
                    dsu_link_vert(cert_p, i3, root);
                    continue;
                }
            } else {
                all_valid_tris = false;
                if fv.iter().any(|&vi| vi >= verts) {
                    degenerate_faces += 1;
                    topo_invalid_faces += 1;
                    consistent_winding = false;
                    continue;
                }
                if n >= 3 {
                    tris += n - 2;
                    let v0 = mesh.verts[fv[0]];
                    let mut area_vec = Vec3::ZERO;
                    let mut prev_e = mesh.verts[fv[1]] - v0;
                    for &vi in &fv[2..] {
                        let next_e = mesh.verts[vi] - v0;
                        area_vec += prev_e.cross(next_e);
                        prev_e = next_e;
                    }
                    let area_sq = area_vec.len_sq();
                    // Planar n-gons (e.g. cylinder/cone/prism caps) have identical signed volume
                    // `(v0 - O) . area_vec` under every triangulation, avoiding ear-clipping.
                    let is_planar = area_sq > 1e-24
                        && fv[1..].iter().all(|&vi| {
                            let e = mesh.verts[vi] - v0;
                            let d = e.dot(area_vec);
                            d == 0.0 || d * d <= 1e-24 * area_sq * e.len_sq()
                        });
                    if is_planar {
                        vol6 += (v0 - vol_origin).dot(area_vec);
                    } else {
                        for [ia, ib, ic] in mesh.triangulate_face(fi) {
                            let a = mesh.verts[ia] - vol_origin;
                            let b = mesh.verts[ib] - vol_origin;
                            let c = mesh.verts[ic] - vol_origin;
                            vol6 += a.dot(b.cross(c));
                        }
                    }
                    let f_area = 0.5 * area_sq.sqrt();
                    surface_area += f_area;
                    if f_area < 1e-12 {
                        degenerate_faces += 1;
                    }
                    if certified {
                        let mut face_edges = 0usize;
                        let mut prev = fv[n - 1];
                        let root = dsu_activate_root(cert_p, fv[0]);
                        for &v in fv {
                            if prev != v {
                                face_edges += 1;
                            }
                            prev = v;
                            dsu_link_vert(cert_p, v, root);
                        }
                        half_edge_total += face_edges;
                        if face_edges < 3 {
                            topo_invalid_faces += 1;
                        }
                        continue;
                    }
                } else {
                    degenerate_faces += 1;
                    topo_invalid_faces += 1;
                }
            }
            let mut face_edges = 0usize;
            for i in 0..n {
                let u = fv[i];
                let v = fv[(i + 1) % n];
                if u == v {
                    all_valid_tris = false;
                    continue;
                }
                face_edges += 1;
                if !certified {
                    let lo = u.min(v);
                    bucket_start[lo + 1] += 1;
                }
            }
            half_edge_total += face_edges;
            if certified {
                if n >= 3 {
                    if face_edges < 3 {
                        topo_invalid_faces += 1;
                    } else {
                        let root = dsu_activate_root(cert_p, fv[0]);
                        for &vi in &fv[1..] {
                            dsu_link_vert(cert_p, vi, root);
                        }
                    }
                }
                continue;
            }
            if n >= 3 && face_edges < 3 {
                topo_invalid_faces += 1;
                all_valid_tris = false;
            }
        }

        let (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components) = if certified {
            // Edge-manifold and closed: each undirected edge is exactly two of the half-edges.
            // Pinch-free: faces sharing a vertex are edge-connected through its single fan, so
            // vertex connectivity (already fused into the single face pass above) gives components.
            if topo_invalid_faces > 0 || nan_verts > 0 || half_edge_total % 2 != 0 {
                return None;
            }
            let n_comp = dsu_root_count(cert_p);
            (half_edge_total / 2, 0, 0, 0, n_comp)
        } else if all_valid_tris {
            // Triangle-only single-buffer path (#818): pack each half-edge into one u64
            // `(hi << 32) | ((3*fi + e) << 1) | fwd`, scatter straight into its `lo` bucket,
            // and compute edge counts, winding, components, and vertex-star manifoldness in one walk.
            for k in 0..verts {
                bucket_start[k + 1] += bucket_start[k];
            }
            let total_he = bucket_start[verts] as usize;
            let mut grouped: Vec<u64> = vec![0; total_he];
            {
                let mut fill = bucket_start[..verts].to_vec();
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let fv = &f.verts;
                    let base_c = (fi * 3) as u64;
                    for e in 0..3usize {
                        let u = fv[e];
                        let v = fv[(e + 1) % 3];
                        let (lo, hi, fwd) = if u < v { (u, v, 1u64) } else { (v, u, 0u64) };
                        let slot = fill[lo] as usize;
                        fill[lo] += 1;
                        grouped[slot] = ((hi as u64) << 32) | ((base_c + e as u64) << 1) | fwd;
                    }
                }
            }

            let mut face_parent: Vec<u32> = (0..faces as u32).collect();
            let mut corner_parent: Vec<u32> = (0..(faces * 3) as u32).collect();
            let mut edges = 0usize;
            let mut boundary_edges = 0usize;
            let mut non_manifold_edges = 0usize;

            #[inline]
            fn edge_corners(packed: u64) -> (u32, u32, u32) {
                let c = ((packed >> 1) & 0x7FFF_FFFF) as u32;
                let fwd = (packed & 1) != 0;
                let fi = c / 3;
                let e = c % 3;
                let c_next = fi * 3 + if e == 2 { 0 } else { e + 1 };
                if fwd {
                    (fi, c, c_next)
                } else {
                    (fi, c_next, c)
                }
            }

            for k in 0..verts {
                let s = bucket_start[k] as usize;
                let e = bucket_start[k + 1] as usize;
                if s == e {
                    continue;
                }
                let bucket = &mut grouped[s..e];
                if bucket.len() > 1 {
                    bucket.sort_unstable();
                }
                let mut i = 0;
                let blen = bucket.len();
                while i < blen {
                    let hi0 = bucket[i] >> 32;
                    let (f0, lo_c0, hi_c0) = edge_corners(bucket[i]);
                    let mut dir_sum: i32 = if (bucket[i] & 1) != 0 { 1 } else { -1 };
                    let mut intra_face_self_pair = false;
                    let mut j = i + 1;
                    while j < blen && (bucket[j] >> 32) == hi0 {
                        let (fj, lo_cj, hi_cj) = edge_corners(bucket[j]);
                        dir_sum += if (bucket[j] & 1) != 0 { 1 } else { -1 };
                        if fj == f0 {
                            intra_face_self_pair = true;
                        }
                        dsu_union(&mut face_parent, f0, fj);
                        dsu_union(&mut corner_parent, lo_c0, lo_cj);
                        dsu_union(&mut corner_parent, hi_c0, hi_cj);
                        j += 1;
                    }
                    edges += 1;
                    let run = j - i;
                    if intra_face_self_pair {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    } else if run == 1 {
                        boundary_edges += 1;
                    } else if run == 2 {
                        if dir_sum != 0 {
                            consistent_winding = false;
                        }
                    } else {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    }
                    i = j;
                }
            }
            drop(grouped);

            // Reuse `bucket_start` as per-vertex first corner-fan root (`u32::MAX` = unseen,
            // `u32::MAX - 1` = already counted as non-manifold vertex).
            const UNSEEN: u32 = u32::MAX;
            const MARKED_NM: u32 = u32::MAX - 1;
            bucket_start.truncate(verts);
            bucket_start.fill(UNSEEN);
            let mut non_manifold_verts = 0usize;
            for (fi, f) in mesh.faces.iter().enumerate() {
                let base_c = (fi * 3) as u32;
                for (e, &vi) in f.verts.iter().enumerate() {
                    let r = dsu_find(&mut corner_parent, base_c + e as u32);
                    let slot = &mut bucket_start[vi];
                    if *slot == UNSEEN {
                        *slot = r;
                    } else if *slot != MARKED_NM && *slot != r {
                        *slot = MARKED_NM;
                        non_manifold_verts += 1;
                    }
                }
            }

            let mut components = 0usize;
            for fi in 0..faces as u32 {
                if dsu_find(&mut face_parent, fi) == fi {
                    components += 1;
                }
            }
            (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components)
        } else {
            // General polygon / invalid-face path: single bucketed edge buffer (no duplicate copy, #818).
            for k in 0..verts {
                bucket_start[k + 1] += bucket_start[k];
            }
            let total_he = bucket_start[verts] as usize;
            let mut grouped: Vec<(u32, u32, i8)> = vec![(0, 0, 0); total_he];
            let mut corner_count: Vec<u32> = vec![0; verts];
            {
                let mut fill = bucket_start[..verts].to_vec();
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let fv = &f.verts;
                    let n = fv.len();
                    if fv.iter().any(|&vi| vi >= verts) {
                        continue;
                    }
                    let fi32 = fi as u32;
                    let mut face_edges = 0usize;
                    for i in 0..n {
                        let u = fv[i];
                        let v = fv[(i + 1) % n];
                        if u == v {
                            continue;
                        }
                        face_edges += 1;
                        let (lo, hi, dir) = if u < v { (u, v, 1i8) } else { (v, u, -1i8) };
                        let slot = fill[lo] as usize;
                        fill[lo] += 1;
                        grouped[slot] = (hi as u32, fi32, dir);
                    }
                    if n >= 3 && face_edges >= 3 {
                        if face_edges == n {
                            for &vi in fv {
                                corner_count[vi] += 1;
                            }
                        } else {
                            for i in 0..n {
                                if fv[i] != fv[(i + 1) % n] {
                                    corner_count[fv[i]] += 1;
                                }
                            }
                        }
                    }
                }
            }

            let mut parent: Vec<u32> = (0..faces as u32).collect();
            let mut edges = 0usize;
            let mut boundary_edges = 0usize;
            let mut non_manifold_edges = 0usize;

            for k in 0..verts {
                let s = bucket_start[k] as usize;
                let e = bucket_start[k + 1] as usize;
                if s == e {
                    continue;
                }
                let bucket = &mut grouped[s..e];
                if bucket.len() > 1 {
                    bucket.sort_unstable();
                }
                let mut i = 0;
                let blen = bucket.len();
                while i < blen {
                    let v = bucket[i].0;
                    let f0 = bucket[i].1;
                    let mut j = i + 1;
                    let mut dir_sum = bucket[i].2 as i32;
                    let mut intra_face_self_pair = false;
                    while j < blen && bucket[j].0 == v {
                        dir_sum += bucket[j].2 as i32;
                        if bucket[j].1 == f0 {
                            intra_face_self_pair = true;
                        }
                        dsu_union(&mut parent, f0, bucket[j].1);
                        j += 1;
                    }
                    edges += 1;
                    let run = j - i;
                    if intra_face_self_pair {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    } else if run == 1 {
                        boundary_edges += 1;
                    } else if run == 2 {
                        if dir_sum != 0 {
                            consistent_winding = false;
                        }
                    } else {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    }
                    i = j;
                }
            }
            drop(grouped);

            // O(V + F) flat-array vertex-star (link) manifoldness check:
            // every vertex used by >= 2 faces must have all incident corners in one edge-connected fan.
            let mut cursor = corner_count;
            let total = bucket_starts(&mut cursor);
            let mut corners = vec![(0u32, 0u32); total];
            let mut dedup_buf: SmallVec<[usize; 8]> = SmallVec::new();
            for f in &mesh.faces {
                let fv = &f.verts;
                let n = fv.len();
                if n < 3 || fv.iter().any(|&vi| vi >= verts) {
                    continue;
                }
                let has_consec_dup = (0..n).any(|k| fv[k] == fv[(k + 1) % n]);
                if !has_consec_dup {
                    for k in 0..n {
                        let prev = fv[if k == 0 { n - 1 } else { k - 1 }] as u32;
                        let v = fv[k];
                        let next = fv[if k + 1 == n { 0 } else { k + 1 }] as u32;
                        let pos = cursor[v] as usize;
                        cursor[v] += 1;
                        corners[pos] = (prev, next);
                    }
                } else {
                    dedup_buf.clear();
                    for k in 0..n {
                        if fv[k] != fv[(k + 1) % n] {
                            dedup_buf.push(fv[k]);
                        }
                    }
                    let dn = dedup_buf.len();
                    if dn >= 3 {
                        for k in 0..dn {
                            let prev = dedup_buf[if k == 0 { dn - 1 } else { k - 1 }] as u32;
                            let v = dedup_buf[k];
                            let next = dedup_buf[if k + 1 == dn { 0 } else { k + 1 }] as u32;
                            let pos = cursor[v] as usize;
                            cursor[v] += 1;
                            corners[pos] = (prev, next);
                        }
                    }
                }
            }

            let mut non_manifold_verts = 0usize;
            // One-based positions distinguish this fan from earlier fans without clearing slots.
            let mut first_corner = vec![0u32; verts];
            let mut v_parent: Vec<u32> = Vec::with_capacity(32);
            let mut end = 0;
            for next in cursor {
                let start = end;
                end = next as usize;
                let deg = end - start;
                if deg <= 1 {
                    continue;
                }
                let slice = &corners[start..end];
                if deg == 2 {
                    let (a0, b0) = slice[0];
                    let (a1, b1) = slice[1];
                    if a0 != a1 && a0 != b1 && b0 != a1 && b0 != b1 {
                        non_manifold_verts += 1;
                    }
                    continue;
                }
                v_parent.clear();
                v_parent.extend(0..deg as u32);
                for (ci, &(a, b)) in slice.iter().enumerate() {
                    let ci32 = ci as u32;
                    for nbr in [a, b] {
                        let first = &mut first_corner[nbr as usize];
                        if *first <= start as u32 {
                            *first = start as u32 + ci32 + 1;
                        } else {
                            dsu_union(&mut v_parent, *first - start as u32 - 1, ci32);
                        }
                    }
                }
                let r0 = dsu_find(&mut v_parent, 0);
                if (1..deg).any(|ci| dsu_find(&mut v_parent, ci as u32) != r0) {
                    non_manifold_verts += 1;
                }
            }

            let components = dsu_root_count(&parent);
            (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components)
        };

        let euler = (verts as i64) - (edges as i64) + (faces as i64);
        let signed_volume = vol6 / 6.0;
        let watertight = faces > 0
            && topo_invalid_faces == 0
            && boundary_edges == 0
            && non_manifold_edges == 0
            && non_manifold_verts == 0
            && nan_verts == 0
            && consistent_winding;
        let genus = if watertight {
            ((2 * (components as i64) - euler) / 2).max(0)
        } else {
            0
        };
        let (bmin, bmax, sz) = if bb.is_valid() {
            (bb.min.to_array(), bb.max.to_array(), bb.size().to_array())
        } else {
            (Vec3::ZERO.to_array(), Vec3::ZERO.to_array(), Vec3::ZERO.to_array())
        };

        Some(Self {
            verts,
            edges,
            faces,
            tris,
            euler,
            genus,
            watertight,
            consistent_winding,
            non_manifold_edges,
            non_manifold_verts,
            boundary_edges,
            degenerate_faces,
            nan_verts,
            components,
            signed_volume,
            volume: signed_volume.abs(),
            surface_area,
            bbox_min: bmin,
            bbox_max: bmax,
            size: sz,
            tags: mesh.tag_histogram(),
        })
    }

    /// Single-pass blueprint summary + feature/smooth edge extraction.
    /// Produces the exact same `(size, volume, genus, watertight_and_nm0)` as [`Self::compute`]
    /// while extracting `face_normals`, `feature_edges`, and `smooth_edges` in ascending `(u, v)`
    /// order using one edge-grouping pass instead of two, and skipping tag histograms.
    pub(crate) fn compute_for_blueprint(
        mesh: &PolyMesh,
        cos_thresh: f64,
    ) -> BlueprintMeshData {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        let mut nan_verts = 0usize;
        let mut bb = Aabb::empty();
        for &v in &mesh.verts {
            if !v.is_finite() {
                nan_verts += 1;
            }
            bb.include(v);
        }
        let sz = if bb.is_valid() { bb.size() } else { Vec3::ZERO };
        let vol_origin = if bb.is_valid() && bb.center().is_finite() {
            bb.center()
        } else {
            Vec3::ZERO
        };

        let mut face_normals: Vec<Vec3> = Vec::with_capacity(faces);
        let mut half_edges: Vec<(u32, u32, u32, i8)> = Vec::with_capacity(faces * 4);
        let mut corner_count: Vec<u32> = vec![0; verts];
        let mut topo_invalid_faces = 0usize;
        let mut consistent_winding = true;
        let mut vol6 = 0.0f64;

        for (fi, f) in mesh.faces.iter().enumerate() {
            face_normals.push(mesh.face_normal(fi));
            let fv = &f.verts;
            let n = fv.len();
            if fv.iter().any(|&vi| vi >= verts) {
                topo_invalid_faces += 1;
                consistent_winding = false;
                continue;
            }
            if n == 3 {
                let v0 = mesh.verts[fv[0]];
                let v1 = mesh.verts[fv[1]];
                let v2 = mesh.verts[fv[2]];
                let area_vec = (v1 - v0).cross(v2 - v0);
                vol6 += (v0 - vol_origin).dot(area_vec);
            } else if n == 4 {
                let v0 = mesh.verts[fv[0]];
                let v1 = mesh.verts[fv[1]];
                let v2 = mesh.verts[fv[2]];
                let v3 = mesh.verts[fv[3]];
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let e3 = v3 - v0;
                let c012 = e1.cross(e2);
                let c023 = e2.cross(e3);
                let area_vec = c012 + c023;
                let area_sq = area_vec.len_sq();
                let margin = 1e-9 * area_sq;
                let c130 = e1.cross(e3);
                let c130_dot = c130.dot(area_vec);
                let c123_dot = area_sq - c130_dot;
                if area_sq > 1e-24
                    && c012.dot(area_vec) > margin
                    && c023.dot(area_vec) > margin
                    && c123_dot > margin
                    && c130_dot > margin
                {
                    if e2.len_sq() <= (e1 - e3).len_sq() {
                        vol6 += (v0 - vol_origin).dot(area_vec);
                    } else {
                        vol6 += (v1 - vol_origin).dot(area_vec);
                    }
                } else {
                    for [ia, ib, ic] in mesh.triangulate_face(fi) {
                        let a = mesh.verts[ia] - vol_origin;
                        let b = mesh.verts[ib] - vol_origin;
                        let c = mesh.verts[ic] - vol_origin;
                        vol6 += a.dot(b.cross(c));
                    }
                }
            } else if n >= 5 {
                let v0 = mesh.verts[fv[0]];
                let mut area_vec = Vec3::ZERO;
                for k in 1..(n - 1) {
                    let e1 = mesh.verts[fv[k]] - v0;
                    let e2 = mesh.verts[fv[k + 1]] - v0;
                    area_vec += e1.cross(e2);
                }
                let area_sq = area_vec.len_sq();
                let is_planar = area_sq > 1e-24
                    && fv[1..].iter().all(|&vi| {
                        let e = mesh.verts[vi] - v0;
                        let d = e.dot(area_vec);
                        d * d <= 1e-24 * area_sq * e.len_sq()
                    });
                if is_planar {
                    vol6 += (v0 - vol_origin).dot(area_vec);
                } else {
                    for [ia, ib, ic] in mesh.triangulate_face(fi) {
                        let a = mesh.verts[ia] - vol_origin;
                        let b = mesh.verts[ib] - vol_origin;
                        let c = mesh.verts[ic] - vol_origin;
                        vol6 += a.dot(b.cross(c));
                    }
                }
            } else {
                topo_invalid_faces += 1;
            }
            let fi32 = fi as u32;
            let mut face_edges = 0usize;
            for i in 0..n {
                let u = fv[i];
                let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
                if u == v {
                    continue;
                }
                face_edges += 1;
                if u < v {
                    half_edges.push((u as u32, v as u32, fi32, 1));
                } else {
                    half_edges.push((v as u32, u as u32, fi32, -1));
                }
            }
            if n >= 3 {
                if face_edges < 3 {
                    topo_invalid_faces += 1;
                } else if face_edges == n {
                    for &vi in fv {
                        corner_count[vi] += 1;
                    }
                } else {
                    for i in 0..n {
                        let next = if i + 1 < n { fv[i + 1] } else { fv[0] };
                        if fv[i] != next {
                            corner_count[fv[i]] += 1;
                        }
                    }
                }
            }
        }

        let mut fill = vec![0u32; verts];
        for &(u, ..) in &half_edges {
            fill[u as usize] += 1;
        }
        bucket_starts(&mut fill);
        let mut grouped: Vec<(u32, u32, u32, i8)> = vec![(0, 0, 0, 0); half_edges.len()];
        for &he in &half_edges {
            let slot = &mut fill[he.0 as usize];
            grouped[*slot as usize] = he;
            *slot += 1;
        }
        let mut start = 0;
        for end in fill {
            let bucket = &mut grouped[start..end as usize];
            start = end as usize;
            let blen = bucket.len();
            if blen > 1 && blen <= 16 {
                for i in 1..blen {
                    let cur = bucket[i];
                    let cur_key = (cur.1, cur.2, cur.3);
                    let mut j = i;
                    while j > 0 && (bucket[j - 1].1, bucket[j - 1].2, bucket[j - 1].3) > cur_key {
                        bucket[j] = bucket[j - 1];
                        j -= 1;
                    }
                    bucket[j] = cur;
                }
            } else if blen > 16 {
                bucket.sort_unstable_by_key(|&(_, v, f, d)| (v, f, d));
            }
        }

        let mut parent: Vec<u32> = (0..faces as u32).collect();
        let mut edges = 0usize;
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut feature_edges: Vec<(u32, u32)> = Vec::new();
        let mut smooth_edges: Vec<(u32, u32, u32, u32)> = Vec::new();

        let mut i = 0;
        let m = grouped.len();
        while i < m {
            let u = grouped[i].0;
            let v = grouped[i].1;
            let f0 = grouped[i].2;
            let mut j = i + 1;
            let mut dir_sum = grouped[i].3 as i32;
            let mut intra_face_self_pair = false;
            while j < m && grouped[j].0 == u && grouped[j].1 == v {
                dir_sum += grouped[j].3 as i32;
                if grouped[j].2 == f0 {
                    intra_face_self_pair = true;
                }
                dsu_union(&mut parent, f0, grouped[j].2);
                j += 1;
            }
            edges += 1;
            let run = j - i;
            if run == 2 {
                let f1 = grouped[i + 1].2;
                if face_normals[f0 as usize].dot(face_normals[f1 as usize]) < cos_thresh {
                    feature_edges.push((u, v));
                } else {
                    smooth_edges.push((u, v, f0, f1));
                }
            } else {
                feature_edges.push((u, v));
            }
            if intra_face_self_pair {
                non_manifold_edges += 1;
                consistent_winding = false;
            } else if run == 1 {
                boundary_edges += 1;
            } else if run == 2 {
                if dir_sum != 0 {
                    consistent_winding = false;
                }
            } else {
                non_manifold_edges += 1;
                consistent_winding = false;
            }
            i = j;
        }

        let mut has_nm_vert = false;
        let edge_ok = faces > 0
            && topo_invalid_faces == 0
            && boundary_edges == 0
            && non_manifold_edges == 0
            && nan_verts == 0
            && consistent_winding;
        if edge_ok && !mesh.manifold_certified() {
            let mut cursor = corner_count;
            let total = bucket_starts(&mut cursor);
            let mut corners = vec![(0u32, 0u32); total];
            let mut dedup_buf: SmallVec<[usize; 8]> = SmallVec::new();
            for f in &mesh.faces {
                let fv = &f.verts;
                let n = fv.len();
                if n < 3 || fv.iter().any(|&vi| vi >= verts) {
                    continue;
                }
                let has_consec_dup = (0..n).any(|k| {
                    let next = if k + 1 < n { fv[k + 1] } else { fv[0] };
                    fv[k] == next
                });
                if !has_consec_dup {
                    for k in 0..n {
                        let prev = fv[if k == 0 { n - 1 } else { k - 1 }] as u32;
                        let v = fv[k];
                        let next = fv[if k + 1 == n { 0 } else { k + 1 }] as u32;
                        let pos = cursor[v] as usize;
                        cursor[v] += 1;
                        corners[pos] = (prev, next);
                    }
                } else {
                    dedup_buf.clear();
                    for k in 0..n {
                        let next = if k + 1 < n { fv[k + 1] } else { fv[0] };
                        if fv[k] != next {
                            dedup_buf.push(fv[k]);
                        }
                    }
                    let dn = dedup_buf.len();
                    if dn >= 3 {
                        for k in 0..dn {
                            let prev = dedup_buf[if k == 0 { dn - 1 } else { k - 1 }] as u32;
                            let v = dedup_buf[k];
                            let next = dedup_buf[if k + 1 == dn { 0 } else { k + 1 }] as u32;
                            let pos = cursor[v] as usize;
                            cursor[v] += 1;
                            corners[pos] = (prev, next);
                        }
                    }
                }
            }
            let mut first_corner = vec![0u32; verts];
            let mut v_parent: Vec<u32> = Vec::with_capacity(32);
            let mut end = 0;
            for next in cursor {
                let start = end;
                end = next as usize;
                let deg = end - start;
                if deg <= 1 {
                    continue;
                }
                let slice = &corners[start..end];
                if deg == 2 {
                    let (a0, b0) = slice[0];
                    let (a1, b1) = slice[1];
                    if a0 != a1 && a0 != b1 && b0 != a1 && b0 != b1 {
                        has_nm_vert = true;
                        break;
                    }
                    continue;
                }
                v_parent.clear();
                v_parent.extend(0..deg as u32);
                for (ci, &(a, b)) in slice.iter().enumerate() {
                    let ci32 = ci as u32;
                    for nbr in [a, b] {
                        let first = &mut first_corner[nbr as usize];
                        if *first <= start as u32 {
                            *first = start as u32 + ci32 + 1;
                        } else {
                            dsu_union(&mut v_parent, *first - start as u32 - 1, ci32);
                        }
                    }
                }
                let r0 = dsu_find(&mut v_parent, 0);
                if (1..deg).any(|ci| dsu_find(&mut v_parent, ci as u32) != r0) {
                    has_nm_vert = true;
                    break;
                }
            }
        }

        let watertight = edge_ok && !has_nm_vert;
        let genus = if watertight {
            let euler = (verts as i64) - (edges as i64) + (faces as i64);
            let components = dsu_root_count(&parent);
            ((2 * (components as i64) - euler) / 2).max(0)
        } else {
            0
        };
        let volume = (vol6 / 6.0).abs();
        BlueprintMeshData {
            size: sz,
            volume,
            genus,
            watertight,
            face_normals,
            feature_edges,
            smooth_edges,
        }
    }
}

/// Compact output of [`MeshInvariants::compute_for_blueprint`].
pub(crate) struct BlueprintMeshData {
    pub size: Vec3,
    pub volume: f64,
    pub genus: i64,
    pub watertight: bool,
    pub face_normals: Vec<Vec3>,
    pub feature_edges: Vec<(u32, u32)>,
    pub smooth_edges: Vec<(u32, u32, u32, u32)>,
}

impl MeshInvariants {

    /// `volume / surface_area^1.5`, a number with no unit: 0.068 for a cube, 0.094 for a sphere and
    /// about `thickness / (2.8 * width)` for a sheet. It does not change when the part is scaled, until a
    /// face area stops fitting in an f64 at sizes around 1e77.
    pub(crate) fn compactness(&self) -> f64 {
        self.signed_volume / (self.surface_area * self.surface_area.sqrt())
    }

    /// True for a part with negligible solid volume: empty, inverted, or a sheet thinner than
    /// `MIN_COMPACTNESS` (`signed_volume / surface_area^1.5`). Using dimensionless compactness
    /// makes the check scale-invariant across model sizes (from sub-millimetre parts to multi-metre
    /// assemblies and thin beams).
    pub fn has_negligible_volume(&self) -> bool {
        let c = self.compactness();
        !(self.signed_volume.is_finite()
            && self.surface_area.is_finite()
            && self.surface_area > 0.0
            && c.is_finite()
            && c > MIN_COMPACTNESS)
    }

    pub fn is_valid_solid(&self) -> bool {
        self.watertight
            && self.consistent_winding
            && self.non_manifold_edges == 0
            && self.non_manifold_verts == 0
            && self.nan_verts == 0
            && !self.has_negligible_volume()
    }

    pub fn summary_line(&self, name: &str) -> String {
        let mut s = String::with_capacity(160 + name.len());
        self.push_summary_line(&mut s, name);
        s
    }

    pub(crate) fn push_summary_line(&self, s: &mut String, name: &str) {
        use std::fmt::Write as _;
        let ok = self.watertight && self.consistent_winding;
        s.push_str("- ");
        s.push_str(name);
        s.push_str(": V=");
        crate::export::push_usize_str(s, self.verts);
        s.push_str(" F=");
        crate::export::push_usize_str(s, self.faces);
        s.push_str(if ok { " WT=ok NM=" } else { " WT=BAD NM=" });
        crate::export::push_usize_str(s, self.non_manifold_edges);
        s.push_str(" B=");
        crate::export::push_usize_str(s, self.boundary_edges);
        // `NM` and `B` are always shown; on a bad line, also the other reasons a mesh is not watertight.
        if !ok {
            if self.non_manifold_verts > 0 {
                s.push_str(" NMV=");
                crate::export::push_usize_str(s, self.non_manifold_verts);
            }
            if !self.consistent_winding {
                s.push_str(" CW=BAD");
            }
            if self.nan_verts > 0 {
                s.push_str(" NaN=");
                crate::export::push_usize_str(s, self.nan_verts);
            }
        }
        s.push_str(" g=");
        if self.genus >= 0 {
            crate::export::push_usize_str(s, self.genus as usize);
        } else {
            let _ = write!(s, "{}", self.genus);
        }
        s.push_str(" vol=");
        push_display_volume(s, self.volume);
        s.push_str(" bbox=[");
        crate::export::push_fixed2_str(s, self.bbox_min[0]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.bbox_min[1]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.bbox_min[2]);
        s.push_str("]..[");
        crate::export::push_fixed2_str(s, self.bbox_max[0]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.bbox_max[1]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.bbox_max[2]);
        s.push_str("] size=[");
        crate::export::push_fixed2_str(s, self.size[0]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.size[1]);
        s.push(',');
        crate::export::push_fixed2_str(s, self.size[2]);
        s.push(']');
        if !self.tags.is_empty() {
            s.push_str("\n  tags:");
            for (k, &v) in self.tags.iter().take(8) {
                s.push(' ');
                s.push_str(k);
                s.push('(');
                crate::export::push_usize_str(s, v);
                s.push(')');
            }
        }
    }
}

/// Severity of a deterministic Layer A craftsmanship lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintSeverity {
    Warn,
    Info,
}

impl LintSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warn => "WARN",
            Self::Info => "INFO",
        }
    }
}

/// Domain-specific threshold presets for deterministic craftsmanship lint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintProfile {
    /// Balanced general-purpose CAD preset (0%-FPR on plates, PCBs, beams, gears, and text3d).
    #[default]
    General,
    /// Tighter tolerances for precision mechanical assemblies (narrow clearances & slenderness).
    Mechanical,
    /// Stricter wall/aspect guardrails aligned with 3D-printable solid guidelines.
    Print,
    /// Hero prop / visual asset preset: keeps contact graph intact while allowing small seated
    /// hardware/fastener overlaps (pins, screws, sights, inlays) without blocking warnings.
    Visual,
}

impl LintProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "general" | "default" => Ok(Self::General),
            "mechanical" | "mech" => Ok(Self::Mechanical),
            "print" | "dfm" => Ok(Self::Print),
            "visual" | "prop" | "asset" => Ok(Self::Visual),
            other => Err(format!(
                "unknown lint profile '{other}' (valid: general, mechanical, print, visual)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Mechanical => "mechanical",
            Self::Print => "print",
            Self::Visual => "visual",
        }
    }
}

fn default_sheet_aspect_max() -> f64 {
    200.0
}

/// Configuration for deterministic Layer A craftsmanship lint (`sculta lint` / `--critique`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LintOptions {
    /// Minimum `(2 * vol / area) / bbox_diag` ratio before flagging paper-thin walls (default `0.005`).
    pub wall_proxy_min: f64,
    /// Maximum `max_dim / min_dim` ratio for 1D rods/needles (`mid_dim < 3 * min_dim`, default `45.0`).
    pub aspect_max: f64,
    /// Maximum `max_dim / min_dim` ratio for 2D flat sheets/panels/PCBs (`mid_dim >= 3 * min_dim`, default `200.0`).
    #[serde(default = "default_sheet_aspect_max")]
    pub sheet_aspect_max: f64,
    /// Maximum `degenerate_faces / faces` ratio before flagging sliver faces (default `0.005`).
    pub degen_ratio_max: f64,
    /// Scale-relative grazing gap ceiling `0 < clearance < grazing_ratio * pair_diag` (default `3e-4`).
    pub grazing_ratio: f64,
    /// Absolute `NEAR_GAP` window in model units, overriding `grazing_ratio * pair_diag` when set
    /// (default `None`). Useful on `mm`/`in` parts where the physical clearance of interest is a
    /// fixed fraction of a millimetre.
    pub contact_tolerance: Option<f64>,
    /// Emit `DISJOINT` pairs in the contact graph (default `false`: only mating/interfering pairs
    /// are listed).
    pub report_disjoint: bool,
    /// Opt-in advisory lint for raw un-beveled single 6-face boxes (default `false` in `--critique`, `true` when requested).
    pub include_raw_box: bool,
    /// When `false` (default), intermediate parts consumed as boolean or in-place refinement operands
    /// are excluded from craftsmanship lint and pairwise contact checks so helper bindings do not cause false positives.
    #[serde(default)]
    pub include_consumed_helpers: bool,
    /// Allow small seated hardware/fastener overlaps (`min_vol < 0.15 * max_vol`) without emitting
    /// blocking `PART_INTERSECTION` warnings (enabled by `LintProfile::Visual`).
    #[serde(default)]
    pub allow_seated_hardware_overlaps: bool,
}

impl LintOptions {
    /// Construct calibrated lint thresholds for a named domain profile.
    pub fn for_profile(profile: LintProfile) -> Self {
        match profile {
            LintProfile::General => Self::default(),
            LintProfile::Mechanical => Self {
                wall_proxy_min: 0.005,
                aspect_max: 25.0,
                sheet_aspect_max: 100.0,
                degen_ratio_max: 0.005,
                grazing_ratio: 5e-4,
                contact_tolerance: None,
                report_disjoint: false,
                include_raw_box: false,
                include_consumed_helpers: false,
                allow_seated_hardware_overlaps: false,
            },
            LintProfile::Print => Self {
                wall_proxy_min: 0.01,
                aspect_max: 20.0,
                sheet_aspect_max: 80.0,
                degen_ratio_max: 0.005,
                grazing_ratio: 5e-4,
                contact_tolerance: None,
                report_disjoint: false,
                include_raw_box: false,
                include_consumed_helpers: false,
                allow_seated_hardware_overlaps: false,
            },
            LintProfile::Visual => Self {
                wall_proxy_min: 0.003,
                aspect_max: 80.0,
                sheet_aspect_max: 300.0,
                degen_ratio_max: 0.005,
                grazing_ratio: 3e-4,
                contact_tolerance: None,
                report_disjoint: false,
                include_raw_box: false,
                include_consumed_helpers: false,
                allow_seated_hardware_overlaps: true,
            },
        }
    }
}

impl Default for LintOptions {
    fn default() -> Self {
        Self {
            wall_proxy_min: 0.005,
            aspect_max: 45.0,
            sheet_aspect_max: default_sheet_aspect_max(),
            degen_ratio_max: 0.005,
            grazing_ratio: 3e-4,
            contact_tolerance: None,
            report_disjoint: false,
            include_raw_box: false,
            include_consumed_helpers: false,
            allow_seated_hardware_overlaps: false,
        }
    }
}

/// A single deterministic craftsmanship lint finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintFinding {
    pub severity: LintSeverity,
    pub code: String,
    pub part: String,
    pub message: String,
}

/// Deterministic Layer A geometric critique & pairwise assembly contact report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintReport {
    pub clean: bool,
    pub findings: Vec<LintFinding>,
    pub contacts: Vec<crate::spatial::PartContact>,
}

impl LintReport {
    /// True if any finding has `Warn` severity (excludes advisory `Info` notices).
    pub fn has_warnings(&self) -> bool {
        self.findings.iter().any(|f| f.severity == LintSeverity::Warn)
    }

    /// Compact critique string for `--critique` / `eval` output: returns `None` (0 tokens!) when clean.
    /// `EMPTY_SCENE` is left out: the eval observation already says `parts=0`.
    pub fn critique_text(&self) -> Option<String> {
        let mut lines = Vec::with_capacity(self.findings.len());
        for f in self.findings.iter().filter(|f| f.code != "EMPTY_SCENE") {
            lines.push(format!(
                "lint[{}|{}]: {}: {}",
                f.severity.as_str(),
                f.code,
                f.part,
                f.message
            ));
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    /// Full formatted report for explicit `sculta lint` / MCP `inspect(lint=true)` calls.
    pub fn full_text(&self) -> String {
        let mut lines = Vec::new();
        if self.findings.is_empty() {
            lines.push("OK lint: 0 findings".to_string());
        } else {
            lines.push(format!("LINT: {} finding(s)", self.findings.len()));
            for f in &self.findings {
                lines.push(format!(
                    "- [{}|{}] {}: {}",
                    f.severity.as_str(),
                    f.code,
                    f.part,
                    f.message
                ));
            }
        }
        if !self.contacts.is_empty() {
            let summary: Vec<String> = self
                .contacts
                .iter()
                .map(|c| {
                    if c.min_distance > 0.0 {
                        format!("{}<->{}={}({:.4})", c.a, c.b, c.kind.as_str(), c.min_distance)
                    } else {
                        format!("{}<->{}={}", c.a, c.b, c.kind.as_str())
                    }
                })
                .collect();
            lines.push(format!("contacts: {}", summary.join(", ")));
        }
        lines.join("\n")
    }
}

/// Evaluate per-part deterministic craftsmanship checks (zero ML weights, <1 ms).
///
/// Every shell counts as a body here; `Scene::lint` also leaves out sealed cavities, which
/// needs the mesh.
pub fn lint_part_invariants(
    name: &str,
    inv: &MeshInvariants,
    total_parts: usize,
    opts: LintOptions,
    out: &mut Vec<LintFinding>,
) {
    let no_intents = std::collections::BTreeSet::new();
    lint_part(name, inv, 1, &no_intents, || 0, total_parts, opts, out);
}

/// [`lint_part_invariants`], where `sealed_cavities` of `inv.components` are the inner boundary
/// of a void sealed inside the part's own material and so are not floating shells.
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-part linter receives name, invariants, placement count, intents, cavity callback, total parts, options, and output findings"
)]
pub(crate) fn lint_part(
    name: &str,
    inv: &MeshInvariants,
    placement_count: usize,
    intents: &std::collections::BTreeSet<String>,
    sealed_cavities: impl FnOnce() -> usize,
    total_parts: usize,
    opts: LintOptions,
    out: &mut Vec<LintFinding>,
) {
    if !inv.is_valid_solid() {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "INVALID_SOLID".into(),
            part: name.into(),
            message: format!(
                "non-manifold/open solid (WT={} CW={} NM={} NMV={} B={})",
                inv.watertight,
                inv.consistent_winding,
                inv.non_manifold_edges,
                inv.non_manifold_verts,
                inv.boundary_edges
            ),
        });
        return;
    }
    let is_pure_text = inv.faces > 0 && inv.tags.get("text").copied() == Some(inv.faces);
    // One body per requested placement is expected. Still report extra
    // disconnected bodies and keep every other geometry check active.
    let expected = placement_count.max(1);
    let bodies = if inv.components > expected && !is_pure_text {
        inv.components.saturating_sub(sealed_cavities())
    } else {
        inv.components
    };
    if bodies > expected && !is_pure_text {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "FLOATING_SHELL".into(),
            part: name.into(),
            message: format!(
                "{bodies} disconnected shells in one part (overlap/union or split into named parts)"
            ),
        });
    }
    let degen_ratio = inv.degenerate_faces as f64 / inv.faces.max(1) as f64;
    if degen_ratio > opts.degen_ratio_max {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "DEGENERATE_FACES".into(),
            part: name.into(),
            message: format!(
                "{}/{} micro-sliver faces ({:.2}% > {:.2}%)",
                inv.degenerate_faces,
                inv.faces,
                degen_ratio * 100.0,
                opts.degen_ratio_max * 100.0
            ),
        });
    }
    let mut dims = inv.size;
    dims.sort_shared_by(|a, b| a.total_cmp(b));
    let diag = (dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2]).sqrt();
    if diag > 1e-12 && inv.surface_area > 1e-18 {
        let wall_proxy = (2.0 * inv.volume / inv.surface_area) / diag;
        if wall_proxy < opts.wall_proxy_min {
            let thin_intent = if intents.contains("display") {
                Some("display")
            } else if intents.contains("sheet") {
                Some("sheet")
            } else {
                None
            };
            if let Some(tag) = thin_intent {
                out.push(LintFinding {
                    severity: LintSeverity::Info,
                    code: "THIN_WALL".into(),
                    part: name.into(),
                    message: format!(
                        "paper-thin geometry (wall_proxy={wall_proxy:.4} < {:.4}; intended: {tag})",
                        opts.wall_proxy_min
                    ),
                });
            } else {
                out.push(LintFinding {
                    severity: LintSeverity::Warn,
                    code: "THIN_WALL".into(),
                    part: name.into(),
                    message: format!(
                        "paper-thin geometry (wall_proxy={wall_proxy:.4} < {:.4})",
                        opts.wall_proxy_min
                    ),
                });
            }
        }
    }
    if dims[0] > 1e-12 {
        let aspect = dims[2] / dims[0];
        let is_flat_sheet = dims[1] >= 3.0 * dims[0];
        let limit = if is_flat_sheet {
            opts.sheet_aspect_max
        } else {
            opts.aspect_max
        };
        if aspect > limit {
            if intents.contains("display") {
                out.push(LintFinding {
                    severity: LintSeverity::Info,
                    code: "EXTREME_ASPECT".into(),
                    part: name.into(),
                    message: format!(
                        "extreme aspect ratio ({aspect:.1}:1 > {limit:.1}:1; intended: display)"
                    ),
                });
            } else {
                out.push(LintFinding {
                    severity: LintSeverity::Warn,
                    code: "EXTREME_ASPECT".into(),
                    part: name.into(),
                    message: format!("extreme aspect ratio ({aspect:.1}:1 > {limit:.1}:1)"),
                });
            }
        }
    }
    if opts.include_raw_box && total_parts == 1 && inv.faces == 6 && inv.verts == 8 {
        out.push(LintFinding {
            severity: LintSeverity::Info,
            code: "RAW_BOX".into(),
            part: name.into(),
            message: "un-beveled raw 6-face CAD box (consider bevel() or feature detail)".into(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Face, Tag};
    use crate::primitives::make_box;

    #[test]
    fn certified_components_ignore_unused_vertices_and_merge_late_connections() {
        let mut mesh = PolyMesh::new();
        mesh.verts.push(Vec3::ZERO);
        for count in 0..=2 {
            if count > 0 {
                // Opposite caps come first, so the side faces must join existing roots.
                let cube = make_box(1.0, 1.0, 1.0, 1);
                let offset = mesh.verts.len();
                mesh.verts.extend(
                    cube.verts
                        .iter()
                        .map(|&v| v + Vec3::new(3.0 * count as f64, 0.0, 0.0)),
                );
                for f in cube.faces {
                    let v: Vec<_> = f.verts.iter().map(|i| i + offset).collect();
                    if count == 1 {
                        mesh.faces.push(Face::new(v, 0, 0));
                    } else {
                        for tri in [[v[0], v[1], v[2]], [v[0], v[2], v[3]]] {
                            mesh.faces.push(Face::new(tri.to_vec(), 0, 0));
                        }
                    }
                }
            }
            let fast = MeshInvariants::compute_impl(&mesh, true).unwrap();
            let full = MeshInvariants::compute_impl(&mesh, false).unwrap();
            assert_eq!(fast.components, count);
            assert_eq!(
                serde_json::to_vec(&fast).unwrap(),
                serde_json::to_vec(&full).unwrap()
            );
        }
    }

    #[test]
    fn repeated_triangle_index_forces_full_validation() {
        for indices in [[0, 0, 1], [0, 1, 1], [0, 1, 0]] {
            let mut mesh = make_box(1.0, 1.0, 1.0, 1);
            mesh.faces.push(Face::new(indices.to_vec(), 0, 0));
            assert!(MeshInvariants::compute_impl(&mesh, true).is_none());
            let inv = MeshInvariants::compute_known(&mesh, true);
            assert!(!inv.watertight);
            assert_eq!(inv.non_manifold_edges, 1);
        }
    }

    #[test]
    fn tag_counts_merge_shared_and_separate_allocations_across_cache_limit() {
        let mut mesh = make_box(1.0, 1.0, 1.0, 1);
        let shared = Tag::from("shared");
        let mut expected = BTreeMap::new();
        for face in &mut mesh.faces {
            face.tags.clear();
            face.tags.push(shared.clone());
            face.tags
                .extend((0..40).map(|i| Tag::from(format!("tag{i}"))));
            face.tags.push(Tag::from("shared"));
            for t in &face.tags {
                *expected.entry(t.as_str().to_owned()).or_insert(0) += 1;
            }
        }
        assert_eq!(mesh.tag_histogram(), expected);
    }

    #[test]
    fn check_manifold_closure_matches_compute() {
        let mut cases = Vec::new();
        // Empty mesh
        cases.push(PolyMesh::new());
        // Closed manifold box (uncertified and certified)
        let b = make_box(2.0, 1.0, 0.5, 1);
        cases.push(b.clone());
        let mut b_cert = b.clone();
        b_cert.add_certificates(false, true);
        cases.push(b_cert);
        // Open box (missing 1 face)
        let mut open = b.clone();
        open.faces.pop();
        cases.push(open);
        // Non-manifold (duplicate face)
        let mut nm = b.clone();
        nm.faces.push(nm.faces[0].clone());
        cases.push(nm);
        // NaN vertex
        let mut nan_m = b.clone();
        nan_m.verts[0].x = f64::NAN;
        cases.push(nan_m);
        // Pinched vertex (two cubes sharing one vertex)
        let mut pinch = b;
        let b2 = make_box(2.0, 1.0, 0.5, 2);
        let off = pinch.verts.len();
        for (i, &v) in b2.verts.iter().enumerate() {
            if i > 0 {
                pinch.verts.push(v + Vec3::new(2.0, 1.0, 0.5));
            }
        }
        for f in &b2.faces {
            let fv: smallvec::SmallVec<[usize; 4]> = f
                .verts
                .iter()
                .map(|&vi| if vi == 0 { 0 } else { off + vi - 1 })
                .collect();
            pinch.faces.push(Face::new(fv, 0, 2));
        }
        cases.push(pinch);

        for (idx, m) in cases.iter().enumerate() {
            let full = MeshInvariants::compute(m);
            let got = MeshInvariants::check_manifold_closure(m);
            assert_eq!(
                got,
                (full.watertight, full.boundary_edges, full.non_manifold_edges),
                "check_manifold_closure mismatch on case {idx}"
            );
        }

        // Intra-face self-pair `(0, 1)` appearing twice in the same face must report non-manifold.
        let mut self_pair = make_box(2.0, 1.0, 0.5, 3);
        self_pair.faces.push(Face::new(smallvec::smallvec![0, 1, 2, 1, 0, 3], 0, 3));
        let full_sp = MeshInvariants::compute(&self_pair);
        assert_eq!(
            MeshInvariants::check_manifold_closure(&self_pair),
            (full_sp.watertight, full_sp.boundary_edges, full_sp.non_manifold_edges)
        );
        assert!(!full_sp.watertight && full_sp.non_manifold_edges > 0);
    }

    #[test]
    fn summary_line_fast_formatter_matches_std_format_exact() {
        fn ref_summary(inv: &MeshInvariants, name: &str) -> String {
            let ok = inv.watertight && inv.consistent_winding;
            let wt = if ok { "ok" } else { "BAD" };
            let mut why = String::new();
            if !ok {
                if inv.non_manifold_verts > 0 {
                    why.push_str(&format!(" NMV={}", inv.non_manifold_verts));
                }
                if !inv.consistent_winding {
                    why.push_str(" CW=BAD");
                }
                if inv.nan_verts > 0 {
                    why.push_str(&format!(" NaN={}", inv.nan_verts));
                }
            }
            let mut s = format!(
                "- {name}: V={} F={} WT={wt} NM={} B={}{why} g={} vol={} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}] size=[{:.2},{:.2},{:.2}]",
                inv.verts,
                inv.faces,
                inv.non_manifold_edges,
                inv.boundary_edges,
                inv.genus,
                DisplayVolume(inv.volume),
                inv.bbox_min[0],
                inv.bbox_min[1],
                inv.bbox_min[2],
                inv.bbox_max[0],
                inv.bbox_max[1],
                inv.bbox_max[2],
                inv.size[0],
                inv.size[1],
                inv.size[2],
            );
            if !inv.tags.is_empty() {
                let tag_str: Vec<String> = inv
                    .tags
                    .iter()
                    .take(8)
                    .map(|(k, v)| format!("{k}({v})"))
                    .collect();
                s.push_str(&format!("\n  tags: {}", tag_str.join(" ")));
            }
            s
        }

        let cyl = crate::primitives::make_cylinder(3.0, 8.0, 24, 1);
        let inv_cyl = MeshInvariants::compute(&cyl);
        assert_eq!(inv_cyl.summary_line("peg_0"), ref_summary(&inv_cyl, "peg_0"));

        // Exercise bad flags, negative genus, edge volumes (0, -0.0, tiny < 1e-3, < 1e-2, half-tie, large), and >8 tags.
        let vols = [0.0, -0.0, 1.23e-5, 0.00456, 0.01, 1.5705, 1.571, 999999.999, 2.5e7];
        for (idx, &vol) in vols.iter().enumerate() {
            let mut inv = inv_cyl.clone();
            inv.watertight = idx % 2 == 0;
            inv.consistent_winding = idx % 3 != 0;
            inv.non_manifold_verts = if idx % 2 == 1 { 2 } else { 0 };
            inv.nan_verts = if idx % 4 == 3 { 1 } else { 0 };
            inv.genus = if idx == 0 { -1 } else { idx as i64 };
            inv.volume = vol;
            inv.bbox_min = [-0.0, -12.345, 0.005];
            inv.bbox_max = [1234.56, 1e8, 9.995];
            inv.tags.clear();
            for t in 0..(idx + 3) {
                inv.tags.insert(format!("t{t:02}"), t * 11 + 1);
            }
            assert_eq!(
                inv.summary_line("part"),
                ref_summary(&inv, "part"),
                "summary_line mismatch at case {idx} vol={vol}"
            );
        }
    }

    #[test]
    fn algebraic_quad_volume_and_fused_certified_dsu_match_uncertified() {
        for mesh in [
            crate::primitives::make_box(3.0, 4.0, 5.0, 1),
            crate::primitives::make_cylinder(1.5, 4.0, 24, 2),
            crate::primitives::make_sphere(1.25, 24, 16, 3),
        ] {
            assert!(mesh.manifold_certified());
            let cert = MeshInvariants::compute_known(&mesh, true);
            let full = MeshInvariants::compute_known(&mesh, false);
            assert_eq!(cert.verts, full.verts);
            assert_eq!(cert.faces, full.faces);
            assert_eq!(cert.edges, full.edges);
            assert_eq!(cert.components, full.components);
            assert_eq!(cert.watertight, full.watertight);
            assert!((cert.signed_volume - full.signed_volume).abs() < 1e-12);
            assert!((cert.surface_area - full.surface_area).abs() < 1e-12);
        }
        // Two disjoint certified spheres -> fused DSU must report 2 components.
        let mut two = crate::primitives::make_sphere(0.8, 16, 12, 4);
        let mut second = crate::primitives::make_sphere(0.8, 16, 12, 5);
        second.translate(Vec3::new(5.0, 0.0, 0.0));
        two.append_mesh(&second);
        two.add_certificates(true, true);
        let inv2 = MeshInvariants::compute(&two);
        assert_eq!(inv2.components, 2);
        assert!(inv2.watertight);
    }

    #[test]
    fn planar_ngon_fast_path_matches_blueprint_and_analytic_volume() {
        let mut cyl = crate::primitives::make_cylinder(2.0, 5.0, 24, 1);
        cyl.rotate_deg(17.0, -29.0, 41.0);
        cyl.translate(Vec3::new(10.0, -4.0, 3.0));
        let inv = MeshInvariants::compute(&cyl);
        let bp = MeshInvariants::compute_for_blueprint(&cyl, 22.0f64.to_radians().cos());
        assert_eq!(inv.volume.to_bits(), bp.volume.to_bits());
        assert_eq!(inv.components, 1);
        assert!(inv.watertight);
        let expected_polygon_vol = 0.5 * 24.0 * 4.0 * (std::f64::consts::TAU / 24.0).sin() * 5.0;
        assert!((inv.volume - expected_polygon_vol).abs() < 1e-9);
    }

    #[test]
    fn signed_display_volume_and_compactness_match_reference() {
        let vals = [
            0.0,
            -0.0,
            1e-6,
            -1e-6,
            0.00456,
            -0.00456,
            0.01,
            -0.01,
            1.5705,
            -1.5705,
            12.345,
            -12.345,
            999_999.999,
            -999_999.999,
            2.5e7,
            -2.5e7,
        ];
        for &v in &vals {
            let mut fast = String::new();
            push_display_volume_signed(&mut fast, v);
            let expected = format!("{:+}", DisplayVolume(v));
            assert_eq!(fast, expected, "signed display volume mismatch for {v}");
        }

        for mesh in [
            crate::primitives::make_box(2.0, 3.0, 4.0, 1),
            crate::primitives::make_box(100.0, 100.0, 0.01, 2),
            crate::primitives::make_sphere(0.75, 24, 16, 3),
        ] {
            let inv = MeshInvariants::compute(&mesh);
            let ref_c = inv.signed_volume / inv.surface_area.powf(1.5);
            assert!((inv.compactness() - ref_c).abs() <= ref_c.abs() * 1e-14 + 1e-15);
            assert!(!inv.has_negligible_volume());
        }
    }
}
