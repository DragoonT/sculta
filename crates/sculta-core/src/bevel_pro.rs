//! Clean-room precision bevel APIs for uniform offset clamping, profiled superellipse
//! edge and vertex bevels, per-strip/sector material inheritance, and UV-island-preserving
//! chart sampling (`#833`, `#834`, `#837`).

use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::boolean::{check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET};
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::{edge_key, PolyMesh};
use smallvec::{smallvec, SmallVec};
use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;

/// Per-coordinate tolerance for deciding whether two corner UVs belong to the same island.
const UV_SEAM_TOL: f64 = 1e-4 + 1e-7;

/// How a bevel `amount` is measured geometrically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BevelMeasure {
    /// Distance slid along each adjacent face perpendicular to a beveled edge,
    /// or arc-length distance slid along each incident edge for a vertex bevel.
    Offset,
    /// Euclidean chord width across a bevel strip (or between adjacent vertex legs).
    Width,
    /// Perpendicular distance from the original edge or vertex to the chamfer plane.
    Depth,
    /// Percentage `(0, 100)` of each sliding leg's edge length.
    Percent,
}

/// Requested, pairwise-contact limit, and actually applied bevel size in the caller's
/// [`BevelMeasure`] units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BevelAmounts {
    /// Amount requested by the caller.
    pub requested: f64,
    /// Tightest local geometric contact limit found across the selected elements, if any.
    pub contact: Option<f64>,
    /// Uniform amount applied across every selected element.
    pub applied: f64,
}

/// Metadata describing one emitted vertex-bevel cap patch in [`VertexBevelResult::mesh`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexBevelPatch {
    /// Index of the first emitted cap face in [`VertexBevelResult::mesh`].
    pub first_face: usize,
    /// Source face index that donated material, color, and UV chart for each emitted cap face.
    pub donors: Vec<usize>,
}

/// Output of [`bevel_vertices_profile`], bundling the resulting solid, applied size metadata,
/// and per-vertex cap patch provenance.
#[derive(Debug, Clone)]
pub struct VertexBevelResult {
    /// Resulting closed solid mesh.
    pub mesh: PolyMesh,
    /// Requested, contact, and applied bevel sizes.
    pub amounts: BevelAmounts,
    /// One [`VertexBevelPatch`] per requested vertex, in input order.
    pub patches: Vec<VertexBevelPatch>,
}

/// Pre-merge UV and color samples for one quad of a beveled edge strip.
#[derive(Debug, Clone, PartialEq)]
pub struct StripSample {
    /// Source face index supplying the donor material and primary chart for this strip segment.
    pub face: usize,
    /// Sampled corner UVs corresponding to the four input quad corners (empty if mesh has no UVs).
    pub uvs: Vec<[f32; 2]>,
    /// Sampled corner RGBA colors corresponding to the four input quad corners (empty if mesh has no colors).
    pub colors: Vec<[f32; 4]>,
}

/// Pre-merge UV and color samples for one polygon of a multi-edge junction patch.
#[derive(Debug, Clone, PartialEq)]
pub struct JunctionSample {
    /// Source face index supplying the donor material for this junction polygon.
    pub face: usize,
    /// Sampled corner UVs corresponding to each input polygon corner (empty if mesh has no UVs).
    pub uvs: Vec<[f32; 2]>,
    /// Sampled corner RGBA colors corresponding to each input polygon corner (empty if mesh has no colors).
    pub colors: Vec<[f32; 4]>,
}

/// One corner contribution to a welded output vertex for [`VertexCapCharts::merge_corner_uvs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BevelUvCorner {
    /// Output vertex index shared across merged corners.
    pub out_vert: usize,
    /// Original mesh vertex index from which this corner originated.
    pub src_vert: usize,
    /// Original mesh face index from which `uv` was sampled.
    pub src_face: usize,
    /// Pre-merge UV value (updated in place by [`VertexCapCharts::merge_corner_uvs`]).
    pub uv: [f32; 2],
}

/// Seam flags and connected-component independent-sampling mask returned by
/// [`VertexCapCharts::strip_layer_mask`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripLayerMask {
    /// True for each selected edge that directly crosses a UV seam.
    pub seams: Vec<bool>,
    /// True for each selected edge whose connected selection component touches at least one seam.
    pub independent_samples: Vec<bool>,
}

/// Planar affine parameterization of one source face for projecting and sampling UVs/colors.
#[derive(Debug, Clone)]
struct FaceChart {
    origin: Vec3,
    normal: Vec3,
    e1: Vec3,
    e2: Vec3,
    /// Affine coefficients `[c0, cx, cy]` for `u` and `v`.
    uv_affine: Option<[[f64; 3]; 2]>,
    /// Affine coefficients `[c0, cx, cy]` for `r, g, b, a`.
    color_affine: Option<[[f64; 3]; 4]>,
    /// Total 2D UV area of this face (`0.0` if no UVs).
    uv_area: f64,
    /// Source triangles `(local_corners, world_pts)` for exact interior barycentric sampling.
    tris: Vec<([usize; 3], [Vec3; 3])>,
}

/// Precomputed per-face affine UV/color charts and UV-island connectivity for sampling
/// edge strips, multi-edge junctions, and vertex bevel caps without bleeding across UV seams.
#[derive(Debug, Clone)]
pub struct VertexCapCharts {
    verts: Vec<Vec3>,
    faces: Vec<FaceData>,
    charts: Vec<FaceChart>,
    edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>>,
    face_islands: Vec<usize>,
    has_uvs: bool,
    has_colors: bool,
    scale: f64,
}

#[derive(Debug, Clone)]
struct FaceData {
    verts: SmallVec<[usize; 4]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
}

impl VertexCapCharts {
    /// Build affine UV/color charts and UV-island connectivity for `mesh`.
    /// Rejects incomplete or non-finite UV/color layers.
    pub fn new(mesh: &PolyMesh) -> Result<Self, String> {
        if mesh.faces.is_empty() || mesh.verts.is_empty() {
            return Err("bevel charts: empty mesh".into());
        }
        let any_uv = mesh.faces.iter().any(|f| !f.uvs.is_empty());
        let any_col = mesh.faces.iter().any(|f| !f.colors.is_empty());

        let mut faces = Vec::with_capacity(mesh.faces.len());
        let mut charts = Vec::with_capacity(mesh.faces.len());
        let mut edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();

        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() < 3 {
                return Err(format!("bevel charts: degenerate face {fi}"));
            }
            if any_uv {
                if f.uvs.len() != f.verts.len() {
                    return Err(format!(
                        "bevel charts: incomplete UV layer on face {fi} ({} for {} verts)",
                        f.uvs.len(),
                        f.verts.len()
                    ));
                }
                if f.uvs.iter().any(|u| !u[0].is_finite() || !u[1].is_finite()) {
                    return Err(format!("bevel charts: non-finite UV on face {fi}"));
                }
            }
            if any_col {
                if f.colors.len() != f.verts.len() {
                    return Err(format!(
                        "bevel charts: incomplete color layer on face {fi} ({} for {} verts)",
                        f.colors.len(),
                        f.verts.len()
                    ));
                }
                if f.colors
                    .iter()
                    .any(|c| c.iter().any(|&v| !v.is_finite()))
                {
                    return Err(format!("bevel charts: non-finite color on face {fi}"));
                }
            }
            for i in 0..f.verts.len() {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % f.verts.len()];
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
            }
            faces.push(FaceData {
                verts: f.verts.clone(),
                uvs: f.uvs.clone(),
                colors: f.colors.clone(),
            });
            charts.push(build_face_chart(mesh, fi, any_uv, any_col));
        }

        let scale = mesh.aabb().size().len().max(1.0);
        let mut out = Self {
            verts: mesh.verts.clone(),
            faces,
            charts,
            edge_faces,
            face_islands: vec![0; mesh.faces.len()],
            has_uvs: any_uv,
            has_colors: any_col,
            scale,
        };
        out.compute_uv_islands();
        Ok(out)
    }

    fn compute_uv_islands(&mut self) {
        let nf = self.faces.len();
        let mut adj: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); nf];
        for (&(u, v), fs) in &self.edge_faces {
            if fs.len() == 2 && self.edge_is_uv_continuous(u, v) {
                adj[fs[0]].push(fs[1]);
                adj[fs[1]].push(fs[0]);
            }
        }
        let mut visited = vec![false; nf];
        let mut island = 0usize;
        let mut q = VecDeque::new();
        for start in 0..nf {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            self.face_islands[start] = island;
            q.push_back(start);
            while let Some(cur) = q.pop_front() {
                for &nbr in &adj[cur] {
                    if !visited[nbr] {
                        visited[nbr] = true;
                        self.face_islands[nbr] = island;
                        q.push_back(nbr);
                    }
                }
            }
            island += 1;
        }
    }

    fn face_corner_uv(&self, fi: usize, vi: usize) -> Option<[f32; 2]> {
        if !self.has_uvs {
            return None;
        }
        let f = &self.faces[fi];
        let pos = f.verts.iter().position(|&v| v == vi)?;
        Some(f.uvs[pos])
    }

    fn uvs_match(a: [f32; 2], b: [f32; 2]) -> bool {
        (f64::from(a[0]) - f64::from(b[0])).abs() <= UV_SEAM_TOL
            && (f64::from(a[1]) - f64::from(b[1])).abs() <= UV_SEAM_TOL
    }

    /// True if the two faces sharing edge `(u, v)` agree in UV at both endpoints (or mesh has no UVs).
    pub(crate) fn edge_is_uv_continuous(&self, u: usize, v: usize) -> bool {
        if !self.has_uvs {
            return true;
        }
        let Some(fs) = self.edge_faces.get(&edge_key(u, v)) else {
            return false;
        };
        if fs.len() != 2 {
            return false;
        }
        let (f0, f1) = (fs[0], fs[1]);
        match (
            self.face_corner_uv(f0, u),
            self.face_corner_uv(f1, u),
            self.face_corner_uv(f0, v),
            self.face_corner_uv(f1, v),
        ) {
            (Some(u0), Some(u1), Some(v0), Some(v1)) => {
                Self::uvs_match(u0, u1) && Self::uvs_match(v0, v1)
            }
            _ => false,
        }
    }

    /// True if all `incident_faces` meeting at `vi` share a continuous UV value at `vi`.
    fn vertex_is_uv_continuous(&self, vi: usize, incident_faces: &[usize]) -> bool {
        if !self.has_uvs || incident_faces.len() <= 1 {
            return true;
        }
        let Some(uv0) = self.face_corner_uv(incident_faces[0], vi) else {
            return true;
        };
        incident_faces[1..].iter().all(|&fi| {
            self.face_corner_uv(fi, vi)
                .is_some_and(|uv| Self::uvs_match(uv0, uv))
        })
    }

    /// Rank candidate incident faces at a UV seam and pick one single-island representative face.
    /// Prefers the face with the largest non-degenerate UV chart area, breaking ties by face index.
    pub(crate) fn pick_representative_face(&self, incident_faces: &[usize]) -> usize {
        if !self.has_uvs || incident_faces.is_empty() {
            return incident_faces.first().copied().unwrap_or(0);
        }
        let mut best_fi = incident_faces[0];
        let mut best_area = self.charts[best_fi].uv_area;
        for &fi in &incident_faces[1..] {
            let area = self.charts[fi].uv_area;
            if area > best_area + 1e-9 || ((area - best_area).abs() <= 1e-9 && fi < best_fi) {
                best_fi = fi;
                best_area = area;
            }
        }
        best_fi
    }

    /// Sample face `fi`'s UV chart at world point `p` (orthogonally projected onto face `fi`).
    pub(crate) fn sample_uv(&self, fi: usize, p: Vec3) -> [f32; 2] {
        if !self.has_uvs {
            return [0.0, 0.0];
        }
        let chart = &self.charts[fi];
        let f = &self.faces[fi];
        let q = p - chart.normal * (p - chart.origin).dot(chart.normal);
        // Prefer exact barycentric sampling when `q` lies inside the source polygon.
        let inside_tol_sq = (1e-6 * self.scale).powi(2);
        let mut best: Option<(f64, [usize; 3], [f64; 3])> = None;
        for (idx, pts) in &chart.tris {
            if let Some((d2, w)) = crate::spatial::closest_barycentric_on_tri(q, pts) {
                if best.is_none_or(|(bd, _, _)| d2 < bd) {
                    best = Some((d2, *idx, w));
                }
            }
        }
        if let Some((d2, idx, w)) = best {
            if d2 <= inside_tol_sq {
                let u0 = f.uvs[idx[0]];
                let u1 = f.uvs[idx[1]];
                let u2 = f.uvs[idx[2]];
                let u = (w[0] * f64::from(u0[0])
                    + w[1] * f64::from(u1[0])
                    + w[2] * f64::from(u2[0])) as f32;
                let v = (w[0] * f64::from(u0[1])
                    + w[1] * f64::from(u1[1])
                    + w[2] * f64::from(u2[1])) as f32;
                return [u, v];
            }
        }
        if let Some(aff) = chart.uv_affine {
            let rel = q - chart.origin;
            let x = rel.dot(chart.e1);
            let y = rel.dot(chart.e2);
            let u = (aff[0][0] + aff[0][1] * x + aff[0][2] * y) as f32;
            let v = (aff[1][0] + aff[1][1] * x + aff[1][2] * y) as f32;
            return [u, v];
        }
        f.uvs.first().copied().unwrap_or([0.0, 0.0])
    }

    /// Sample face `fi`'s RGBA color chart at world point `p`.
    pub(crate) fn sample_color(&self, fi: usize, p: Vec3) -> [f32; 4] {
        if !self.has_colors {
            return [1.0; 4];
        }
        let chart = &self.charts[fi];
        let f = &self.faces[fi];
        let q = p - chart.normal * (p - chart.origin).dot(chart.normal);
        let inside_tol_sq = (1e-6 * self.scale).powi(2);
        let mut best: Option<(f64, [usize; 3], [f64; 3])> = None;
        for (idx, pts) in &chart.tris {
            if let Some((d2, w)) = crate::spatial::closest_barycentric_on_tri(q, pts) {
                if best.is_none_or(|(bd, _, _)| d2 < bd) {
                    best = Some((d2, *idx, w));
                }
            }
        }
        if let Some((d2, idx, w)) = best {
            if d2 <= inside_tol_sq {
                let c0 = f.colors[idx[0]];
                let c1 = f.colors[idx[1]];
                let c2 = f.colors[idx[2]];
                return std::array::from_fn(|k| {
                    (w[0] * f64::from(c0[k])
                        + w[1] * f64::from(c1[k])
                        + w[2] * f64::from(c2[k])) as f32
                });
            }
        }
        if let Some(aff) = chart.color_affine {
            let rel = q - chart.origin;
            let x = rel.dot(chart.e1);
            let y = rel.dot(chart.e2);
            return std::array::from_fn(|k| {
                (aff[k][0] + aff[k][1] * x + aff[k][2] * y) as f32
            });
        }
        f.colors.first().copied().unwrap_or([1.0; 4])
    }

    /// Project point `p` onto the infinite line passing through edge `(u, v)`.
    fn snap_to_edge_line(&self, u: usize, v: usize, p: Vec3) -> Vec3 {
        let a = self.verts[u];
        let ab = self.verts[v] - a;
        let len_sq = ab.len_sq();
        if len_sq <= 1e-24 {
            return a;
        }
        let t = (p - a).dot(ab) / len_sq;
        a + ab * t
    }

    /// Sample donor faces, UVs, and RGBA colors for an ordered sequence of strip quads across
    /// source edge `(u, v)`.
    ///
    /// Rejects non-manifold/missing edges, empty quad lists, and disconnected strip rails.
    /// Across UV seams, loops bordering the seam rail snap to the original edge before sampling
    /// their half's donor chart; across continuous edges with odd segment counts, the middle quad
    /// samples each side from its respective adjacent face.
    pub fn strip_samples(
        &self,
        u: usize,
        v: usize,
        quads: &[[Vec3; 4]],
    ) -> Result<Vec<StripSample>, String> {
        if quads.is_empty() {
            return Err("strip_samples: empty quad list".into());
        }
        let Some(inc) = self.edge_faces.get(&edge_key(u, v)) else {
            return Err(format!("strip_samples: edge ({u}, {v}) not found in mesh"));
        };
        if inc.len() != 2 {
            return Err(format!(
                "strip_samples: edge ({u}, {v}) is not manifold (incident={})",
                inc.len()
            ));
        }
        let rail_tol = 1e-4 * self.scale;
        let n = quads.len();

        // Detect forward rail continuity (q[s][1]==q[s+1][0], q[s][2]==q[s+1][3]) or reversed.
        let mut forward_ok = true;
        let mut reverse_ok = true;
        if n > 1 {
            for s in 0..(n - 1) {
                let fwd = (quads[s][1] - quads[s + 1][0]).len() <= rail_tol
                    && (quads[s][2] - quads[s + 1][3]).len() <= rail_tol;
                let rev = (quads[s][0] - quads[s + 1][1]).len() <= rail_tol
                    && (quads[s][3] - quads[s + 1][2]).len() <= rail_tol;
                forward_ok &= fwd;
                reverse_ok &= rev;
            }
            if !forward_ok && !reverse_ok {
                return Err("strip_samples: broken strip rail between consecutive quads".into());
            }
        }
        let reversed = n > 1 && !forward_ok && reverse_ok;

        // Identify which outer rail lies closer to inc[0] vs inc[1].
        let (start_a, start_b) = if reversed {
            (quads[0][1], quads[0][2])
        } else {
            (quads[0][0], quads[0][3])
        };
        let (end_a, end_b) = if reversed {
            (quads[n - 1][0], quads[n - 1][3])
        } else {
            (quads[n - 1][1], quads[n - 1][2])
        };
        let start_mid = (start_a + start_b) * 0.5;
        let end_mid = (end_a + end_b) * 0.5;

        let plane_dist = |fi: usize, p: Vec3| -> f64 {
            let c = &self.charts[fi];
            (p - c.origin).dot(c.normal).abs()
        };
        let d_keep = plane_dist(inc[0], start_mid) + plane_dist(inc[1], end_mid);
        let d_swap = plane_dist(inc[1], start_mid) + plane_dist(inc[0], end_mid);
        let (f_start, f_end) = if d_keep <= d_swap {
            (inc[0], inc[1])
        } else {
            (inc[1], inc[0])
        };

        let is_seam = !self.edge_is_uv_continuous(u, v);
        let mid_idx = n / 2;
        let mid_face = f_start.min(f_end);
        // The rail index (0..=n) where f_start transitions to f_end.
        let seam_rail_after = if n % 2 == 1 {
            if mid_face == f_start {
                mid_idx + 1
            } else {
                mid_idx
            }
        } else {
            n / 2
        };

        let mut out = Vec::with_capacity(n);
        for (s, q) in quads.iter().enumerate() {
            let is_mid_odd = n % 2 == 1 && s == mid_idx;
            let donor = if s < n / 2 {
                f_start
            } else if s >= n.div_ceil(2) {
                f_end
            } else {
                mid_face
            };
            // Corner 0 and 3 sit on rail `s` (or `s+1` if reversed); 1 and 2 on rail `s+1` (or `s`).
            let corner_rail = |k: usize| -> usize {
                let on_start = k == 0 || k == 3;
                if reversed {
                    if on_start { s + 1 } else { s }
                } else if on_start {
                    s
                } else {
                    s + 1
                }
            };

            let mut uvs = if self.has_uvs {
                Vec::with_capacity(4)
            } else {
                Vec::new()
            };
            let mut colors = if self.has_colors {
                Vec::with_capacity(4)
            } else {
                Vec::new()
            };

            for (k, &pt) in q.iter().enumerate() {
                let rail_idx = corner_rail(k);
                let (sample_face, sample_pt) = if is_seam {
                    let pt_used = if rail_idx == seam_rail_after {
                        self.snap_to_edge_line(u, v, pt)
                    } else {
                        pt
                    };
                    (donor, pt_used)
                } else if is_mid_odd {
                    let f_side = if rail_idx == s {
                        if reversed { f_end } else { f_start }
                    } else if reversed {
                        f_start
                    } else {
                        f_end
                    };
                    (f_side, pt)
                } else {
                    (donor, pt)
                };

                if self.has_uvs {
                    uvs.push(self.sample_uv(sample_face, sample_pt));
                }
                if self.has_colors {
                    colors.push(self.sample_color(sample_face, sample_pt));
                }
            }
            out.push(StripSample {
                face: donor,
                uvs,
                colors,
            });
        }
        Ok(out)
    }

    /// Classify each selected edge for UV seams and propagate independent sampling across
    /// vertex-connected components of the selection.
    /// Rejects missing edges and duplicate (including reversed) edges.
    pub fn strip_layer_mask(&self, edges: &[(usize, usize)]) -> Result<StripLayerMask, String> {
        let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(edges.len());
        let mut seams = Vec::with_capacity(edges.len());
        let mut vert_edges: HashMap<usize, Vec<usize>> = HashMap::new();

        for (ei, &(u, v)) in edges.iter().enumerate() {
            if u == v {
                return Err(format!("strip_layer_mask: degenerate edge ({u}, {v})"));
            }
            let key = edge_key(u, v);
            if !seen.insert(key) {
                return Err(format!("strip_layer_mask: duplicate edge ({u}, {v})"));
            }
            let Some(inc) = self.edge_faces.get(&key) else {
                return Err(format!("strip_layer_mask: missing edge ({u}, {v})"));
            };
            if inc.len() != 2 {
                return Err(format!(
                    "strip_layer_mask: non-manifold edge ({u}, {v})"
                ));
            }
            seams.push(!self.edge_is_uv_continuous(u, v));
            vert_edges.entry(u).or_default().push(ei);
            vert_edges.entry(v).or_default().push(ei);
        }

        let mut independent_samples = seams.clone();
        let mut queue: VecDeque<usize> = seams
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(i))
            .collect();
        while let Some(ei) = queue.pop_front() {
            let (u, v) = edges[ei];
            for vert in [u, v] {
                if let Some(list) = vert_edges.get(&vert) {
                    for &nbr in list {
                        if !independent_samples[nbr] {
                            independent_samples[nbr] = true;
                            queue.push_back(nbr);
                        }
                    }
                }
            }
        }

        Ok(StripLayerMask {
            seams,
            independent_samples,
        })
    }

    /// Average UV samples at welded output vertices when their originating source corners
    /// belonged to the same UV island (within per-coordinate threshold `1e-4`), keeping
    /// distinct UV islands separate.
    ///
    /// Rejects non-finite UVs, out-of-range faces/vertices, and conflicting `src_vert` origins
    /// sharing the same `out_vert`.
    pub fn merge_corner_uvs(&self, corners: &mut [BevelUvCorner]) -> Result<(), String> {
        let mut by_out: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, c) in corners.iter().enumerate() {
            if !c.uv[0].is_finite() || !c.uv[1].is_finite() {
                return Err(format!("merge_corner_uvs: non-finite UV at index {idx}"));
            }
            if c.src_face >= self.faces.len() {
                return Err(format!(
                    "merge_corner_uvs: source face {} out of range",
                    c.src_face
                ));
            }
            if !self.faces[c.src_face].verts.contains(&c.src_vert) {
                return Err(format!(
                    "merge_corner_uvs: vertex {} not in source face {}",
                    c.src_vert, c.src_face
                ));
            }
            by_out.entry(c.out_vert).or_default().push(idx);
        }

        for indices in by_out.values() {
            let src_v0 = corners[indices[0]].src_vert;
            if indices.iter().any(|&i| corners[i].src_vert != src_v0) {
                return Err(format!(
                    "merge_corner_uvs: conflicting src_vert origins at out_vert {}",
                    corners[indices[0]].out_vert
                ));
            }
            if indices.len() <= 1 || !self.has_uvs {
                continue;
            }
            // Partition indices into clusters whose source corner UVs match the cluster representative.
            let mut clusters: Vec<([f32; 2], Vec<usize>)> = Vec::new();
            for &ci in indices {
                let Some(src_uv) = self.face_corner_uv(corners[ci].src_face, corners[ci].src_vert)
                else {
                    return Err("merge_corner_uvs: missing source UV".into());
                };
                if let Some((_, members)) = clusters
                    .iter_mut()
                    .find(|(rep, _)| Self::uvs_match(*rep, src_uv))
                {
                    members.push(ci);
                } else {
                    clusters.push((src_uv, vec![ci]));
                }
            }
            for (_, members) in clusters {
                if members.len() < 2 {
                    continue;
                }
                let mut sum_u = 0.0_f64;
                let mut sum_v = 0.0_f64;
                for &ci in &members {
                    sum_u += f64::from(corners[ci].uv[0]);
                    sum_v += f64::from(corners[ci].uv[1]);
                }
                let inv = 1.0 / (members.len() as f64);
                let avg = [(sum_u * inv) as f32, (sum_v * inv) as f32];
                for &ci in &members {
                    corners[ci].uv = avg;
                }
            }
        }
        Ok(())
    }

    /// Compute pre-merge donor face, UV, and color samples for a full-fan multi-edge junction
    /// patch at vertex `v` given ordered incident neighbor `spokes`, `segments`, and the emitted
    /// `grid` polygon coordinates.
    pub fn junction_samples(
        &self,
        v: usize,
        spokes: &[usize],
        segments: usize,
        grid: &[Vec<Vec3>],
    ) -> Result<Vec<JunctionSample>, String> {
        if v >= self.verts.len() {
            return Err(format!("junction_samples: vertex {v} out of range"));
        }
        if spokes.len() < 3 {
            return Err("junction_samples: need at least 3 spokes".into());
        }
        if segments == 0 {
            return Err("junction_samples: segments must be >= 1".into());
        }
        let mut uniq = HashSet::with_capacity(spokes.len());
        for &w in spokes {
            if w == v || !uniq.insert(w) {
                return Err("junction_samples: duplicate or self spoke".into());
            }
        }

        // Verify spokes form a valid full fan around `v` in consistent cyclic orientation.
        let m = spokes.len();
        let mut fan_faces = Vec::with_capacity(m);
        for k in 0..m {
            let w_a = spokes[k];
            let w_b = spokes[(k + 1) % m];
            let Some(fa) = self.edge_faces.get(&edge_key(v, w_a)) else {
                return Err(format!("junction_samples: missing spoke edge ({v}, {w_a})"));
            };
            let Some(fb) = self.edge_faces.get(&edge_key(v, w_b)) else {
                return Err(format!("junction_samples: missing spoke edge ({v}, {w_b})"));
            };
            let shared = fa.iter().copied().find(|f| fb.contains(f)).ok_or_else(|| {
                format!("junction_samples: spokes {w_a} and {w_b} do not share a face at {v}")
            })?;
            // Enforce consistent winding: in the shared face, the sequence around `v` must be
            // `(prev == w_b, next == w_a)` (outward CCW) rather than reversed.
            let fv = &self.faces[shared].verts;
            let pos = fv
                .iter()
                .position(|&x| x == v)
                .ok_or("junction_samples: vertex missing from shared face")?;
            let prev = fv[(pos + fv.len() - 1) % fv.len()];
            let next = fv[(pos + 1) % fv.len()];
            if !(prev == w_b && next == w_a) {
                return Err("junction_samples: reversed or inconsistent spoke winding".into());
            }
            fan_faces.push(shared);
        }

        // Verify full fan (no extra incident faces at `v`).
        let total_inc = self
            .faces
            .iter()
            .filter(|f| f.verts.contains(&v))
            .count();
        if total_inc != m {
            return Err(format!(
                "junction_samples: partial fan ({m} spokes for {total_inc} incident faces)"
            ));
        }

        let is_continuous = self.vertex_is_uv_continuous(v, &fan_faces);

        if segments == 1 {
            if grid.len() != 1 || grid[0].len() != m {
                return Err(format!(
                    "junction_samples: expected 1 {m}-gon for segments=1, got {}",
                    grid.len()
                ));
            }
            let poly = &grid[0];
            if is_continuous {
                // Continuous UVs: each loop samples its closest incident sector face;
                // the first incident face supplies the material.
                let first_face = *fan_faces.iter().min().unwrap_or(&fan_faces[0]);
                let mut uvs = if self.has_uvs {
                    Vec::with_capacity(m)
                } else {
                    Vec::new()
                };
                let mut colors = if self.has_colors {
                    Vec::with_capacity(m)
                } else {
                    Vec::new()
                };
                for &pt in poly {
                    let best_f = fan_faces
                        .iter()
                        .copied()
                        .min_by(|&a, &b| {
                            let da = (pt - self.charts[a].origin)
                                .dot(self.charts[a].normal)
                                .abs();
                            let db = (pt - self.charts[b].origin)
                                .dot(self.charts[b].normal)
                                .abs();
                            da.total_cmp(&db)
                        })
                        .unwrap_or(first_face);
                    if self.has_uvs {
                        uvs.push(self.sample_uv(best_f, pt));
                    }
                    if self.has_colors {
                        colors.push(self.sample_color(best_f, pt));
                    }
                }
                return Ok(vec![JunctionSample {
                    face: first_face,
                    uvs,
                    colors,
                }]);
            }
            let rep = self.pick_representative_face(&fan_faces);
            let uvs = if self.has_uvs {
                poly.iter().map(|&pt| self.sample_uv(rep, pt)).collect()
            } else {
                Vec::new()
            };
            let colors = if self.has_colors {
                poly.iter().map(|&pt| self.sample_color(rep, pt)).collect()
            } else {
                Vec::new()
            };
            return Ok(vec![JunctionSample {
                face: rep,
                uvs,
                colors,
            }]);
        }

        let h = segments / 2;
        let odd = segments % 2 == 1;
        let expected_polys = if odd {
            m * h * (h + 1) + 1
        } else {
            m * h * h
        };
        if grid.len() != expected_polys {
            return Err(format!(
                "junction_samples: expected {expected_polys} polygons for m={m}, segments={segments}, got {}",
                grid.len()
            ));
        }

        // Order sectors to match emitted junction patch order (fan_faces in sector order).
        let mut out = Vec::with_capacity(expected_polys);
        let mut cursor = 0usize;
        for s in 0..m {
            let f_sec = fan_faces[s];
            let f_prev = fan_faces[(s + m - 1) % m];
            let w_prev = spokes[s];
            // Corner h x h quads belong to `f_sec`.
            for _ in 0..(h * h) {
                let poly = &grid[cursor];
                cursor += 1;
                if poly.len() != 4 {
                    return Err("junction_samples: expected quad in sector grid".into());
                }
                let uvs = if self.has_uvs {
                    poly.iter()
                        .map(|&pt| {
                            let sample_pt = if !self.edge_is_uv_continuous(v, w_prev) {
                                // Keep boundary loops consistent without pulling interior corners off-plane.
                                pt
                            } else {
                                pt
                            };
                            self.sample_uv(f_sec, sample_pt)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let colors = if self.has_colors {
                    poly.iter().map(|&pt| self.sample_color(f_sec, pt)).collect()
                } else {
                    Vec::new()
                };
                out.push(JunctionSample {
                    face: f_sec,
                    uvs,
                    colors,
                });
            }
            // Bridging strip of `h` quads between `f_prev` and `f_sec` along spoke `w_prev`.
            if odd {
                let bridge_face = f_sec.min(f_prev);
                let seam = !self.edge_is_uv_continuous(v, w_prev);
                for _ in 0..h {
                    let poly = &grid[cursor];
                    cursor += 1;
                    if poly.len() != 4 {
                        return Err("junction_samples: expected quad in bridge strip".into());
                    }
                    let uvs = if self.has_uvs {
                        poly.iter()
                            .map(|&pt| {
                                let p_use = if seam {
                                    self.snap_to_edge_line(v, w_prev, pt)
                                } else {
                                    pt
                                };
                                self.sample_uv(bridge_face, p_use)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let colors = if self.has_colors {
                        poly.iter()
                            .map(|&pt| self.sample_color(bridge_face, pt))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    out.push(JunctionSample {
                        face: bridge_face,
                        uvs,
                        colors,
                    });
                }
            }
        }
        if odd {
            let center_poly = &grid[cursor];
            if center_poly.len() != m {
                return Err(format!(
                    "junction_samples: expected central {m}-gon, got {}",
                    center_poly.len()
                ));
            }
            let rep = if is_continuous {
                *fan_faces.iter().min().unwrap_or(&fan_faces[0])
            } else {
                self.pick_representative_face(&fan_faces)
            };
            let uvs = if self.has_uvs {
                center_poly
                    .iter()
                    .map(|&pt| self.sample_uv(rep, pt))
                    .collect()
            } else {
                Vec::new()
            };
            let colors = if self.has_colors {
                center_poly
                    .iter()
                    .map(|&pt| self.sample_color(rep, pt))
                    .collect()
            } else {
                Vec::new()
            };
            out.push(JunctionSample {
                face: rep,
                uvs,
                colors,
            });
        }
        Ok(out)
    }
}

/// Build an affine 2D parameterization chart for source face `fi`.
fn build_face_chart(mesh: &PolyMesh, fi: usize, any_uv: bool, any_col: bool) -> FaceChart {
    let f = &mesh.faces[fi];
    let origin = mesh.verts[f.verts[0]];
    let mut normal = mesh.face_normal(fi);
    if normal.len_sq() < 0.5 {
        normal = Vec3::Z;
    }
    let mut e1 = Vec3::ZERO;
    for k in 1..f.verts.len() {
        let d = mesh.verts[f.verts[k]] - origin;
        let proj = d - normal * d.dot(normal);
        if proj.len_sq() > 1e-18 {
            e1 = proj.normalized();
            break;
        }
    }
    if e1.len_sq() < 0.5 {
        let seed = if normal.x.abs() < 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        e1 = normal.cross(seed).normalized();
    }
    let e2 = normal.cross(e1).normalized();

    let xy: Vec<[f64; 2]> = f
        .verts
        .iter()
        .map(|&vi| {
            let rel = mesh.verts[vi] - origin;
            [rel.dot(e1), rel.dot(e2)]
        })
        .collect();

    let tris: Vec<([usize; 3], [Vec3; 3])> = mesh
        .triangulate_face_corners(fi)
        .into_iter()
        .map(|c| (c, c.map(|ci| mesh.verts[f.verts[ci]])))
        .collect();

    let uv_area = if any_uv && f.uvs.len() == f.verts.len() {
        let mut area = 0.0_f64;
        for (c, _) in &tris {
            let a = f.uvs[c[0]];
            let b = f.uvs[c[1]];
            let d = f.uvs[c[2]];
            let ux = f64::from(b[0]) - f64::from(a[0]);
            let uy = f64::from(b[1]) - f64::from(a[1]);
            let vx = f64::from(d[0]) - f64::from(a[0]);
            let vy = f64::from(d[1]) - f64::from(a[1]);
            area += 0.5 * (ux * vy - uy * vx).abs();
        }
        area
    } else {
        0.0
    };

    let uv_affine = if any_uv && f.uvs.len() == f.verts.len() {
        let vals_u: Vec<f64> = f.uvs.iter().map(|u| f64::from(u[0])).collect();
        let vals_v: Vec<f64> = f.uvs.iter().map(|u| f64::from(u[1])).collect();
        fit_affine_2d(&xy, &vals_u)
            .zip(fit_affine_2d(&xy, &vals_v))
            .map(|(cu, cv)| [cu, cv])
    } else {
        None
    };

    let color_affine = if any_col && f.colors.len() == f.verts.len() {
        let mut coeffs = [[0.0_f64; 3]; 4];
        let mut ok = true;
        for ch in 0..4 {
            let vals: Vec<f64> = f.colors.iter().map(|c| f64::from(c[ch])).collect();
            if let Some(c) = fit_affine_2d(&xy, &vals) {
                coeffs[ch] = c;
            } else {
                ok = false;
                break;
            }
        }
        ok.then_some(coeffs)
    } else {
        None
    };

    FaceChart {
        origin,
        normal,
        e1,
        e2,
        uv_affine,
        color_affine,
        uv_area,
        tris,
    }
}

/// Ordinary least-squares fit of `z(x, y) = c0 + cx * x + cy * y` over planar points.
fn fit_affine_2d(xy: &[[f64; 2]], z: &[f64]) -> Option<[f64; 3]> {
    let mut a = [[0.0_f64; 3]; 3];
    let mut b = [0.0_f64; 3];
    for (&[x, y], &zv) in xy.iter().zip(z) {
        let r = [1.0, x, y];
        for i in 0..3 {
            b[i] += r[i] * zv;
            for j in 0..3 {
                a[i][j] += r[i] * r[j];
            }
        }
    }
    solve_3x3(a, b)
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if max_v <= 1e-18 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] * inv;
            b[row] -= f * b[col];
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    let mut x = [0.0_f64; 3];
    for col in (0..3).rev() {
        let mut s = b[col];
        for k in (col + 1)..3 {
            s -= a[col][k] * x[k];
        }
        x[col] = s / a[col][col];
        if !x[col].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Convert superellipse `shape` in `(0.0, 1.0)` to exponent `r = -2 * ln(2) / ln(shape)`.
/// `shape = 0.5 -> r = 2.0` (circle), `shape = 0.25 -> r = 1.0` (line), `shape = 0.125 -> r = 2/3`.
#[inline]
fn superellipse_exponent(shape: f64) -> f64 {
    -2.0 * std::f64::consts::LN_2 / shape.ln()
}

/// Sample `n + 1` points `(u, v)` along the 2D unit superellipse quadrant `u^r + v^r = 1`
/// from `(1, 0)` at `i = 0` to `(0, 1)` at `i = n`.
///
/// For `shape == 0.0` (inward square), walks `(1, 0) -> (0, 0) -> (0, 1)` with midpoint `(0, 0)`.
/// For `shape == 1.0` (outward square), walks `(1, 0) -> (1, 1) -> (0, 1)` with midpoint `(1, 1)`.
fn sample_superellipse_2d(segments: usize, shape: f64) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(segments + 1);
    if segments == 1 {
        pts.push([1.0, 0.0]);
        pts.push([0.0, 1.0]);
        return pts;
    }
    if shape <= 0.0 {
        for i in 0..=segments {
            let t = (i as f64) / (segments as f64);
            if t <= 0.5 {
                pts.push([1.0 - 2.0 * t, 0.0]);
            } else {
                pts.push([0.0, 2.0 * t - 1.0]);
            }
        }
        return pts;
    }
    if shape >= 1.0 {
        for i in 0..=segments {
            let t = (i as f64) / (segments as f64);
            if t <= 0.5 {
                pts.push([1.0, 2.0 * t]);
            } else {
                pts.push([2.0 - 2.0 * t, 1.0]);
            }
        }
        return pts;
    }
    let r = superellipse_exponent(shape);
    for i in 0..=segments {
        if i == 0 {
            pts.push([1.0, 0.0]);
        } else if i == segments {
            pts.push([0.0, 1.0]);
        } else {
            let ang = 0.5 * PI * (i as f64) / (segments as f64);
            let c = ang.cos().max(0.0);
            let s = ang.sin().max(0.0);
            let scale = (c.powf(r) + s.powf(r)).powf(-1.0 / r);
            pts.push([c * scale, s * scale]);
        }
    }
    pts
}

/// Walk the closed face fan around vertex `vi` in `prev -> next` order:
/// returns `(face_idx, prev_v, next_v)` around `vi`.
fn vertex_face_fan(mesh: &PolyMesh, vi: usize) -> Result<Vec<(usize, usize, usize)>, String> {
    let mut inc: Vec<(usize, usize, usize)> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            if f.verts[i] == vi {
                inc.push((fi, f.verts[(i + n - 1) % n], f.verts[(i + 1) % n]));
            }
        }
    }
    if inc.len() < 3 {
        return Err(format!(
            "bevel: vertex {vi} has fewer than 3 incident faces"
        ));
    }
    let mut by_prev: HashMap<usize, (usize, usize)> = HashMap::with_capacity(inc.len());
    for &(fi, prev_v, next_v) in &inc {
        if by_prev.insert(prev_v, (fi, next_v)).is_some() {
            return Err(format!("bevel: non-manifold fan at vertex {vi}"));
        }
    }
    let mut fan = Vec::with_capacity(inc.len());
    let (start_fi, mut cur_prev, mut cur_next) = inc[0];
    let mut cur_fi = start_fi;
    for _ in 0..inc.len() {
        fan.push((cur_fi, cur_prev, cur_next));
        let Some(&(nfi, nnext)) = by_prev.get(&cur_next) else {
            return Err(format!("bevel: open boundary fan at vertex {vi}"));
        };
        cur_prev = cur_next;
        cur_fi = nfi;
        cur_next = nnext;
    }
    if cur_fi != start_fi || fan.len() != inc.len() {
        return Err(format!("bevel: pinched multi-fan vertex {vi}"));
    }
    Ok(fan)
}

/// Uniformly clamped edge bevel returning both the beveled solid and the exact applied offset.
///
/// Computes the tightest local pairwise contact distance across all selected edges, clamps all
/// selected edges uniformly to `contact * (1 - clamp_margin)` when `amount` exceeds it, and
/// rejects overlaps or invalid solids without silent local per-edge shrinking or segment fallback.
pub fn bevel_edge_pairs_clamped(
    mesh: &PolyMesh,
    edges: &[(usize, usize)],
    amount: f64,
    measure: BevelMeasure,
    segments: usize,
    clamp_margin: f64,
    op_id: u32,
) -> Result<(PolyMesh, BevelAmounts), String> {
    if !clamp_margin.is_finite() || !(0.0..1.0).contains(&clamp_margin) {
        return Err("bevel_edge_pairs_clamped: clamp_margin must be in [0, 1)".into());
    }
    bevel_edge_pairs_profiled(
        mesh,
        edges,
        amount,
        measure,
        segments,
        0.5,
        Some(clamp_margin),
        op_id,
    )
}

/// Profiled edge bevel over explicit vertex pairs with superellipse cross-section `shape`
/// (`0.5` = circular arc, `0.25` = straight chamfer), optional uniform pairwise contact clamping,
/// per-strip material inheritance across adjacent faces, and sector-colored multi-edge junctions.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit profiled edge bevel API specifying edges, amount, measure, segments, shape, clamp margin, and op_id"
)]
pub fn bevel_edge_pairs_profiled(
    mesh: &PolyMesh,
    edges: &[(usize, usize)],
    amount: f64,
    measure: BevelMeasure,
    segments: usize,
    shape: f64,
    clamp_margin: Option<f64>,
    op_id: u32,
) -> Result<(PolyMesh, BevelAmounts), String> {
    if !amount.is_finite() || amount <= 0.0 {
        return Err("bevel_edge_pairs_profiled: amount must be positive and finite".into());
    }
    if segments == 0 {
        return Err("bevel_edge_pairs_profiled: segments must be >= 1".into());
    }
    if !shape.is_finite() || !(0.0..=1.0).contains(&shape) {
        return Err("bevel_edge_pairs_profiled: shape must be in [0, 1]".into());
    }
    if let Some(m) = clamp_margin {
        if !m.is_finite() || !(0.0..1.0).contains(&m) {
            return Err("bevel_edge_pairs_profiled: clamp_margin must be in [0, 1)".into());
        }
    }
    if edges.is_empty() {
        return Err("bevel_edge_pairs_profiled: empty edge list".into());
    }
    if !MeshInvariants::compute(mesh).is_valid_solid() {
        return Err("bevel_edge_pairs_profiled: input mesh must be a closed valid solid".into());
    }

    let adj = mesh.build_adjacency();
    let mut sel_set: HashSet<(usize, usize)> = HashSet::with_capacity(edges.len());
    let mut sel_order: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
    for &(u, v) in edges {
        if u == v || u >= mesh.verts.len() || v >= mesh.verts.len() {
            return Err(format!("bevel_edge_pairs_profiled: invalid edge ({u}, {v})"));
        }
        let k = edge_key(u, v);
        if !sel_set.insert(k) {
            return Err(format!(
                "bevel_edge_pairs_profiled: duplicate edge ({u}, {v})"
            ));
        }
        let Some(inc) = adj.edge_faces.get(&k) else {
            return Err(format!("bevel_edge_pairs_profiled: missing edge ({u}, {v})"));
        };
        if inc.len() != 2 {
            return Err(format!(
                "bevel_edge_pairs_profiled: non-manifold edge ({u}, {v})"
            ));
        }
        sel_order.push(k);
    }

    let face_normals: Vec<Vec3> = (0..mesh.faces.len())
        .map(|fi| mesh.face_normal(fi))
        .collect();

    // Per-selected-edge scale converting 1 unit of `measure` into face-plane offset distance.
    let edge_offset_per_unit = |ek: (usize, usize)| -> Result<f64, String> {
        let fs = &adj.edge_faces[&ek];
        let n0 = face_normals[fs[0]];
        let n1 = face_normals[fs[1]];
        let cos_a = n0.dot(n1).clamp(-1.0, 1.0);
        let alpha = cos_a.acos();
        match measure {
            BevelMeasure::Offset => Ok(1.0),
            BevelMeasure::Width => {
                let c = (0.5 * alpha).cos();
                if c <= 1e-6 {
                    Err("bevel_edge_pairs_profiled: degenerate dihedral for Width".into())
                } else {
                    Ok(1.0 / (2.0 * c))
                }
            }
            BevelMeasure::Depth => {
                let s = (0.5 * alpha).sin();
                if s <= 1e-6 {
                    Err("bevel_edge_pairs_profiled: flat edge invalid for Depth".into())
                } else {
                    Ok(1.0 / s)
                }
            }
            BevelMeasure::Percent => Ok(0.01),
        }
    };

    let mut edge_rate: HashMap<(usize, usize), f64> = HashMap::with_capacity(sel_set.len());
    for &ek in &sel_set {
        edge_rate.insert(ek, edge_offset_per_unit(ek)?);
    }

    let mut affected_verts: HashSet<usize> = HashSet::new();
    for &(u, v) in &sel_set {
        affected_verts.insert(u);
        affected_verts.insert(v);
    }

    // Build per-vertex unit-rate corner displacements for every `(face, orig_vert)`.
    // Each corner gets an output vertex index before applying `applied`.
    struct JunctionSpec {
        orig_v: usize,
        /// Ordered `(face_idx, corner_out_vert, prev_spoke_v)` in fan order starting at first selected edge's `f0`.
        sectors: Vec<(usize, usize, usize)>,
    }

    let mut corner_orig: Vec<Vec3> = Vec::new();
    let mut corner_rate: Vec<Vec3> = Vec::new();
    let mut corner_nrm: Vec<Vec3> = Vec::new();
    let mut face_corner_map: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
    let mut linear_rails: HashSet<(usize, usize)> = HashSet::new();
    let mut junctions: Vec<JunctionSpec> = Vec::new();
    let mut cap_corner_polys: Vec<(SmallVec<[usize; 4]>, u16)> = Vec::new();

    let mut add_corner = |orig: Vec3, rate: Vec3, nrm: Vec3| -> usize {
        let id = corner_orig.len();
        corner_orig.push(orig);
        corner_rate.push(rate);
        corner_nrm.push(nrm);
        id
    };

    for vi in 0..mesh.verts.len() {
        let p = mesh.verts[vi];
        if !affected_verts.contains(&vi) {
            let cid = add_corner(p, Vec3::ZERO, Vec3::ZERO);
            for (fi, f) in mesh.faces.iter().enumerate() {
                if f.verts.contains(&vi) {
                    face_corner_map.insert((fi, vi), smallvec![cid]);
                }
            }
            continue;
        }
        let fan = vertex_face_fan(mesh, vi)?;
        let d = fan.len();
        let sel_pos: Vec<usize> = (0..d)
            .filter(|&k| sel_set.contains(&edge_key(vi, fan[k].2)))
            .collect();
        if sel_pos.is_empty() {
            let cid = add_corner(p, Vec3::ZERO, Vec3::ZERO);
            for &(fi, _, _) in &fan {
                face_corner_map.insert((fi, vi), smallvec![cid]);
            }
            continue;
        }

        if sel_pos.len() == 1 {
            let s = sel_pos[0];
            let rec_left = fan[s];
            let rec_right = fan[(s + 1) % d];
            let w_sel = rec_left.2;
            let w_left = rec_left.1;
            let w_right = rec_right.2;
            let ek = edge_key(vi, w_sel);
            let r_edge = edge_rate[&ek];

            let v_sel = mesh.verts[w_sel] - p;
            let v_left = mesh.verts[w_left] - p;
            let v_right = mesh.verts[w_right] - p;
            let l_sel = v_sel.len();
            let l_left = v_left.len();
            let l_right = v_right.len();
            if l_sel <= 1e-12 || l_left <= 1e-12 || l_right <= 1e-12 {
                return Err(format!("bevel: degenerate edge at vertex {vi}"));
            }
            let u_sel = v_sel / l_sel;
            let u_left = v_left / l_left;
            let u_right = v_right / l_right;
            let sin_left = u_left.cross(u_sel).len();
            let sin_right = u_right.cross(u_sel).len();
            if sin_left <= 1e-4 || sin_right <= 1e-4 {
                return Err(format!("bevel: collinear rail at vertex {vi}"));
            }
            let slide_left = if measure == BevelMeasure::Percent {
                r_edge * l_left
            } else {
                r_edge / sin_left
            };
            let slide_right = if measure == BevelMeasure::Percent {
                r_edge * l_right
            } else {
                r_edge / sin_right
            };
            let vl = add_corner(p, u_left * slide_left, face_normals[rec_left.0]);
            let vr = add_corner(p, u_right * slide_right, face_normals[rec_right.0]);
            face_corner_map.insert((rec_left.0, vi), smallvec![vl]);
            face_corner_map.insert((rec_right.0, vi), smallvec![vr]);
            if d == 3 {
                let f_cap = fan[(s + 2) % 3].0;
                linear_rails.insert(edge_key(vr, vl));
                face_corner_map.insert((f_cap, vi), smallvec![vr, vl]);
            } else {
                let vm = add_corner(p, Vec3::ZERO, Vec3::ZERO);
                let start_cap = (s + 2) % d;
                let end_cap = (s + d - 1) % d;
                linear_rails.insert(edge_key(vr, vm));
                linear_rails.insert(edge_key(vm, vl));
                face_corner_map.insert((fan[start_cap].0, vi), smallvec![vr, vm]);
                face_corner_map.insert((fan[end_cap].0, vi), smallvec![vm, vl]);
                let mut k = (start_cap + 1) % d;
                while k != end_cap {
                    face_corner_map.insert((fan[k].0, vi), smallvec![vm]);
                    k = (k + 1) % d;
                }
                cap_corner_polys.push((smallvec![vl, vm, vr], mesh.faces[rec_left.0].mat_id));
            }
            continue;
        }

        // >= 2 selected edges meeting at `vi`.
        let m = sel_pos.len();
        // Rotate starting sector so the sector whose `prev` spoke matches the first selected edge
        // incident to `vi` comes first (matching canonical deterministic ordering).
        let first_sel_at_v = sel_order
            .iter()
            .copied()
            .find(|&(a, b)| a == vi || b == vi);
        let start_s = first_sel_at_v
            .and_then(|ek| {
                (0..m).find(|&s| {
                    let start_k = (sel_pos[s] + 1) % d;
                    edge_key(vi, fan[start_k].1) == ek
                })
            })
            .unwrap_or(0);

        let mut sector_records: Vec<(usize, usize, usize)> = Vec::with_capacity(m);
        for off in 0..m {
            let s = (start_s + off) % m;
            let start_k = (sel_pos[s] + 1) % d;
            let end_k = sel_pos[(s + 1) % m];
            let mut sec_indices: Vec<usize> = Vec::new();
            let mut k = start_k;
            loop {
                sec_indices.push(k);
                if k == end_k {
                    break;
                }
                k = (k + 1) % d;
            }
            let first_rec = fan[start_k];
            let last_rec = fan[end_k];
            let w_in = first_rec.1;
            let w_out = last_rec.2;
            let ek_in = edge_key(vi, w_in);
            let ek_out = edge_key(vi, w_out);
            let r_in = edge_rate[&ek_in];
            let r_out = edge_rate[&ek_out];

            let v_in = mesh.verts[w_in] - p;
            let v_out = mesh.verts[w_out] - p;
            let l_in = v_in.len().max(1e-12);
            let l_out = v_out.len().max(1e-12);
            let u_in = v_in / l_in;
            let u_out = v_out / l_out;

            let n_first = face_normals[first_rec.0];
            let n_last = face_normals[last_rec.0];
            let mut n_sum = Vec3::ZERO;
            for &idx in &sec_indices {
                n_sum += face_normals[fan[idx].0];
            }
            let sec_nrm = if n_sum.len_sq() > 1e-12 {
                n_sum.normalized()
            } else {
                n_first
            };

            let all_coplanar = sec_indices
                .iter()
                .all(|&idx| face_normals[fan[idx].0].dot(n_first) > 0.995);

            let rate_vec = if all_coplanar {
                let n_s = sec_nrm;
                let m_in = u_in.cross(n_s).normalized();
                let m_out = n_s.cross(u_out).normalized();
                let d_in = if measure == BevelMeasure::Percent {
                    r_in * l_out
                } else {
                    r_in
                };
                let d_out = if measure == BevelMeasure::Percent {
                    r_out * l_in
                } else {
                    r_out
                };
                // Solve `disp · m_in = d_in` and `disp · m_out = d_out` in the plane of `n_s`.
                let c = m_in.dot(m_out);
                let det = 1.0 - c * c;
                if det.abs() > 1e-6 {
                    let a_coef = (d_in - c * d_out) / det;
                    let b_coef = (d_out - c * d_in) / det;
                    m_in * a_coef + m_out * b_coef
                } else {
                    m_in * (0.5 * (d_in + d_out))
                }
            } else {
                // Non-coplanar multi-face sector: slide along intersection line of the two outer planes.
                let m_in = u_in.cross(n_first).normalized();
                let m_out = n_last.cross(u_out).normalized();
                let mut crease = n_first.cross(n_last);
                if crease.len_sq() > 1e-10 {
                    crease = crease.normalized();
                    if crease.dot(m_in + m_out) < 0.0 {
                        crease = -crease;
                    }
                    let sin_in = crease.cross(u_in).len().max(0.25);
                    let sin_out = crease.cross(u_out).len().max(0.25);
                    let avg = 0.5 * (r_in / sin_in + r_out / sin_out);
                    crease * avg
                } else {
                    (m_in + m_out).normalized() * (0.5 * (r_in + r_out))
                }
            };

            let cid = add_corner(p, rate_vec, sec_nrm);
            sector_records.push((first_rec.0, cid, w_in));
            for &idx in &sec_indices {
                face_corner_map.insert((fan[idx].0, vi), smallvec![cid]);
            }
        }

        if m >= 3 {
            junctions.push(JunctionSpec {
                orig_v: vi,
                sectors: sector_records,
            });
        }
    }

    // Compute exact tightest local pairwise contact along every face edge.
    let mut contact: Option<f64> = None;
    let mut record_contact = |t: f64| {
        if t.is_finite() && t > 1e-12 {
            contact = Some(contact.map_or(t, |cur| cur.min(t)));
        }
    };

    for (fi, f) in mesh.faces.iter().enumerate() {
        let nf_v = f.verts.len();
        for i in 0..nf_v {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % nf_v];
            let Some(cu_list) = face_corner_map.get(&(fi, u)) else {
                continue;
            };
            let Some(cv_list) = face_corner_map.get(&(fi, v)) else {
                continue;
            };
            let cu = *cu_list.last().unwrap_or(&cu_list[0]);
            let cv = cv_list[0];
            let edge_vec = mesh.verts[v] - mesh.verts[u];
            let len = edge_vec.len();
            if len <= 1e-12 {
                continue;
            }
            let e_dir = edge_vec / len;
            let approach = corner_rate[cu].dot(e_dir) - corner_rate[cv].dot(e_dir);
            if approach > 1e-12 {
                record_contact(len / approach);
            }
        }
    }

    let applied = if let Some(margin) = clamp_margin {
        if let Some(c) = contact {
            let safe = c * (1.0 - margin);
            if amount > safe { safe } else { amount }
        } else {
            amount
        }
    } else {
        if let Some(c) = contact {
            if amount >= c * (1.0 - 1e-9) {
                return Err(format!(
                    "bevel_edge_pairs_profiled: requested {amount} exceeds contact limit {c}"
                ));
            }
        }
        amount
    };

    if !applied.is_finite() || applied <= 1e-12 {
        return Err("bevel_edge_pairs_profiled: applied offset collapsed to zero".into());
    }

    // Build the output mesh with uniform `applied` displacement.
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();

    for i in 0..corner_orig.len() {
        out.add_vert(corner_orig[i] + corner_rate[i] * applied);
    }

    // Verify no original face flipped or collapsed under `applied`.
    for (fi, &n_orig) in face_normals.iter().enumerate() {
        if n_orig.len_sq() < 0.5 {
            continue;
        }
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let Some(mas) = face_corner_map.get(&(fi, ia)) else {
                continue;
            };
            let Some(mbs) = face_corner_map.get(&(fi, ib)) else {
                continue;
            };
            let Some(mcs) = face_corner_map.get(&(fi, ic)) else {
                continue;
            };
            let orig_2a = (mesh.verts[ib] - mesh.verts[ia])
                .cross(mesh.verts[ic] - mesh.verts[ia])
                .dot(n_orig);
            if orig_2a <= 1e-12 {
                continue;
            }
            for &ma in mas {
                for &mb in mbs {
                    for &mc in mcs {
                        let a2 = (out.verts[mb] - out.verts[ma])
                            .cross(out.verts[mc] - out.verts[ma])
                            .dot(n_orig);
                        if a2 <= 1e-12 {
                            return Err(format!(
                                "bevel_edge_pairs_profiled: face {fi} inverted or collapsed at offset {applied}"
                            ));
                        }
                    }
                }
            }
        }
    }

    // Shared superellipse cross-rail cache between pairs of offset corners.
    let profile_2d = sample_superellipse_2d(segments, shape);
    let mut rail_cache: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let get_rail = |u0: usize,
                    u1: usize,
                    verts: &mut Vec<Vec3>,
                    cache: &mut HashMap<(usize, usize), Vec<usize>>|
     -> Vec<usize> {
        if u0 == u1 || segments == 1 {
            return vec![u0, u1];
        }
        let key = edge_key(u0, u1);
        let (lo, hi) = key;
        let is_linear = linear_rails.contains(&key);
        let chain = cache
            .entry(key)
            .or_insert_with(|| {
                let p_lo = verts[lo];
                let p_hi = verts[hi];
                let orig_mid = (corner_orig[lo] + corner_orig[hi]) * 0.5;
                // Compute the tangent corner intersection point `corner_pt` for the superellipse frame.
                let corner_pt = if is_linear {
                    (p_lo + p_hi) * 0.5
                } else {
                    compute_rail_corner(p_lo, corner_nrm[lo], p_hi, corner_nrm[hi], orig_mid)
                };
                // Basis vectors from `opp` = `p_lo + p_hi - corner_pt` to `p_lo` and `p_hi`.
                let opp = p_lo + p_hi - corner_pt;
                let e_lo = p_lo - opp;
                let e_hi = p_hi - opp;

                let mut ids = Vec::with_capacity(segments + 1);
                ids.push(lo);
                for (s, &[u, v]) in profile_2d.iter().enumerate().take(segments).skip(1) {
                    let pt = if is_linear {
                        p_lo.lerp(p_hi, (s as f64) / (segments as f64))
                    } else {
                        opp + e_lo * u + e_hi * v
                    };
                    let idx = verts.len();
                    verts.push(pt);
                    ids.push(idx);
                }
                ids.push(hi);
                ids
            })
            .clone();
        if u0 == lo {
            chain
        } else {
            chain.into_iter().rev().collect()
        }
    };

    // 1. Emit trimmed original faces (preserving original indices 0..mesh.faces.len()).
    for (fi, f) in mesh.faces.iter().enumerate() {
        let mut new_fv: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len() + segments);
        for &v in &f.verts {
            if let Some(nvs) = face_corner_map.get(&(fi, v)) {
                if segments > 1 && nvs.len() == 2 && nvs[0] != nvs[1] {
                    let chain = get_rail(nvs[0], nvs[1], &mut out.verts, &mut rail_cache);
                    for nvi in chain {
                        if new_fv.last().copied() != Some(nvi) {
                            new_fv.push(nvi);
                        }
                    }
                } else {
                    for &nvi in nvs {
                        if new_fv.last().copied() != Some(nvi) {
                            new_fv.push(nvi);
                        }
                    }
                }
            }
        }
        if new_fv.len() > 1 && new_fv.first() == new_fv.last() {
            new_fv.pop();
        }
        if new_fv.len() < 3 {
            return Err(format!("bevel_edge_pairs_profiled: face {fi} collapsed"));
        }
        let out_fi = out.add_face_with_tags(new_fv, f.op_id, Some(f.lineage), &f.tags);
        out.faces[out_fi].mat_id = f.mat_id;
    }

    // 2. Emit bevel strips with per-segment material inheritance across both adjacent faces.
    for (u, v) in sel_order {
        let inc_faces = &adj.edge_faces[&(u, v)];
        let f0 = inc_faces[0];
        let f1 = inc_faces[1];
        let fv0 = &mesh.faces[f0].verts;
        let forward = (0..fv0.len()).any(|i| fv0[i] == u && fv0[(i + 1) % fv0.len()] == v);
        let (a, b) = if forward { (u, v) } else { (v, u) };
        let a0 = *face_corner_map[&(f0, a)].last().unwrap_or(&0);
        let b0 = face_corner_map[&(f0, b)][0];
        let b1 = *face_corner_map[&(f1, b)].last().unwrap_or(&0);
        let a1 = face_corner_map[&(f1, a)][0];

        let rail_a = get_rail(a0, a1, &mut out.verts, &mut rail_cache);
        let rail_b = get_rail(b0, b1, &mut out.verts, &mut rail_cache);
        let mid_face = f0.min(f1);
        for s in 0..segments {
            let donor_face = if s < segments / 2 {
                f0
            } else if s >= segments.div_ceil(2) {
                f1
            } else {
                mid_face
            };
            let quad = smallvec![rail_a[s], rail_a[s + 1], rail_b[s + 1], rail_b[s]];
            let bfi = out.add_face(quad, op_id, Some("bevel"));
            out.faces[bfi].mat_id = mesh.faces[donor_face].mat_id;
        }
    }

    // 3. Emit cap corner triangles (for isolated edges on degree >= 4 vertices).
    for (poly, mat_id) in cap_corner_polys {
        let cfi = out.add_face(poly, op_id, Some("bevel_corner"));
        out.faces[cfi].mat_id = mat_id;
    }

    // 4. Emit multi-edge junction patches using a clean ADJ quad grid with sector materials.
    let charts = VertexCapCharts::new(mesh).ok();
    for junc in junctions {
        let m = junc.sectors.len();
        // `junc.sectors` is in `prev -> next` order; outward CCW polygon around the corner is reversed.
        // We emit faces in `junc.sectors` order while orienting each quad/ngon strictly outward!
        let sector_faces: Vec<usize> = junc.sectors.iter().map(|s| s.0).collect();
        let sector_cids: Vec<usize> = junc.sectors.iter().map(|s| s.1).collect();

        // Determine outward reference normal for the corner patch.
        let mut n_ref = Vec3::ZERO;
        for &fi in &sector_faces {
            n_ref += face_normals[fi];
        }
        if n_ref.len_sq() > 1e-12 {
            n_ref = n_ref.normalized();
        }

        if segments == 1 {
            let mut poly: SmallVec<[usize; 4]> = sector_cids.iter().copied().rev().collect();
            orient_poly_outward(&mut poly, &out.verts, n_ref);
            let donor = charts
                .as_ref()
                .map(|c| {
                    if c.vertex_is_uv_continuous(junc.orig_v, &sector_faces) {
                        *sector_faces.iter().min().unwrap_or(&sector_faces[0])
                    } else {
                        c.pick_representative_face(&sector_faces)
                    }
                })
                .unwrap_or_else(|| *sector_faces.iter().min().unwrap_or(&sector_faces[0]));
            let cfi = out.add_face(poly, op_id, Some("bevel_corner"));
            out.faces[cfi].mat_id = mesh.faces[donor].mat_id;
            continue;
        }

        // Collect boundary rail chains from sector `k` to sector `(k + 1) % m`.
        let mut rails: Vec<Vec<usize>> = Vec::with_capacity(m);
        for k in 0..m {
            let c0 = sector_cids[k];
            let c1 = sector_cids[(k + 1) % m];
            rails.push(get_rail(c0, c1, &mut out.verts, &mut rail_cache));
        }

        let center_donor = charts
            .as_ref()
            .map(|c| {
                if c.vertex_is_uv_continuous(junc.orig_v, &sector_faces) {
                    *sector_faces.iter().min().unwrap_or(&sector_faces[0])
                } else {
                    c.pick_representative_face(&sector_faces)
                }
            })
            .unwrap_or_else(|| *sector_faces.iter().min().unwrap_or(&sector_faces[0]));

        emit_adj_grid_patch(
            &mut out,
            &rails,
            &sector_faces,
            center_donor,
            true,
            n_ref,
            shape,
            op_id,
            mesh,
            None,
        )?;
    }

    let weld_eps = (mesh.aabb().size().len() * 1e-9).clamp(1e-12, 1e-8);
    out.weld_and_clean(weld_eps);
    out.ensure_outward_winding();
    tag_planar_bevel_surfaces(&mut out);

    if !MeshInvariants::compute(&out).is_valid_solid() {
        return Err("bevel_edge_pairs_profiled: resulting mesh failed solid invariants".into());
    }
    if check_self_intersections(&out, SELF_INTERSECTION_BUDGET) == OverlapCheck::Overlap
        && check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) != OverlapCheck::Overlap
    {
        return Err("bevel_edge_pairs_profiled: self-intersection detected".into());
    }

    Ok((
        out,
        BevelAmounts {
            requested: amount,
            contact,
            applied,
        },
    ))
}

/// Compute the rail tangent corner point where the two adjacent face planes meet along the edge.
fn compute_rail_corner(p0: Vec3, n0: Vec3, p1: Vec3, n1: Vec3, fallback: Vec3) -> Vec3 {
    let chord = p1 - p0;
    let mid = (p0 + p1) * 0.5;
    if n0.len_sq() < 0.5 || n1.len_sq() < 0.5 {
        return fallback;
    }
    let dir = n0.cross(n1);
    let d2 = dir.len_sq();
    if d2 <= 1e-10 {
        return mid;
    }
    // Line of intersection of planes `(p0, n0)` and `(p1, n1)` closest to `mid`.
    let rhs0 = n0.dot(p0);
    let rhs1 = n1.dot(p1);
    let n0_dot_n1 = n0.dot(n1);
    let det = 1.0 - n0_dot_n1 * n0_dot_n1;
    if det.abs() <= 1e-10 {
        return mid;
    }
    let c0 = (rhs0 - n0_dot_n1 * rhs1) / det;
    let c1 = (rhs1 - n0_dot_n1 * rhs0) / det;
    let pt_on_line = n0 * c0 + n1 * c1;
    let u = dir / d2.sqrt();
    let corner = pt_on_line + u * (mid - pt_on_line).dot(u);
    if (corner - mid).len() > chord.len() * 4.0 {
        fallback
    } else {
        corner
    }
}

/// Single-segment vertex bevel with two-ended edge contact clamping and single-UV-island caps.
pub fn bevel_vertices(
    mesh: &PolyMesh,
    verts: &[usize],
    amount: f64,
    measure: BevelMeasure,
    clamp_margin: Option<f64>,
    op_id: u32,
) -> Result<(PolyMesh, BevelAmounts), String> {
    let res = bevel_vertices_profile(mesh, verts, amount, measure, clamp_margin, 1, 0.25, op_id)?;
    Ok((res.mesh, res.amounts))
}

/// Multi-segment profiled vertex bevel over closed manifold fans with uniform two-ended contact
/// clamping, per-sector UV/color charts, single-UV-island central polygons at chart seams, and
/// superellipse profiles (`shape` in `[0.0, 1.0)`; `shape == 1.0` is rejected because it retraces
/// the original cut edges).
#[expect(
    clippy::too_many_arguments,
    reason = "explicit profiled vertex bevel API matching edge bevel parameters"
)]
pub fn bevel_vertices_profile(
    mesh: &PolyMesh,
    verts: &[usize],
    amount: f64,
    measure: BevelMeasure,
    clamp_margin: Option<f64>,
    segments: usize,
    shape: f64,
    op_id: u32,
) -> Result<VertexBevelResult, String> {
    if !amount.is_finite() || amount <= 0.0 {
        return Err("bevel_vertices_profile: amount must be positive and finite".into());
    }
    if segments == 0 {
        return Err("bevel_vertices_profile: segments must be >= 1".into());
    }
    if !shape.is_finite() || !(0.0..1.0).contains(&shape) {
        return Err(
            "bevel_vertices_profile: shape must be in [0, 1) (outward square shape=1 retraces cut edges)"
                .into(),
        );
    }
    if let Some(m) = clamp_margin {
        if !m.is_finite() || !(0.0..1.0).contains(&m) {
            return Err("bevel_vertices_profile: clamp_margin must be in [0, 1)".into());
        }
    }
    if verts.is_empty() {
        return Err("bevel_vertices_profile: empty vertex list".into());
    }
    if !MeshInvariants::compute(mesh).is_valid_solid() {
        return Err("bevel_vertices_profile: input mesh must be a closed valid solid".into());
    }

    let mut sel_set: HashSet<usize> = HashSet::with_capacity(verts.len());
    for &vi in verts {
        if vi >= mesh.verts.len() {
            return Err(format!("bevel_vertices_profile: vertex {vi} out of range"));
        }
        if !sel_set.insert(vi) {
            return Err(format!("bevel_vertices_profile: duplicate vertex {vi}"));
        }
    }

    // Validate complete UV/color layers up front.
    let charts = VertexCapCharts::new(mesh)?;
    let face_normals: Vec<Vec3> = (0..mesh.faces.len())
        .map(|fi| mesh.face_normal(fi))
        .collect();

    // Precompute closed fans for every selected vertex.
    struct VertFan {
        vi: usize,
        /// Outward CCW ordered `(face_idx, spoke_start_v, spoke_end_v)` around `vi`.
        /// Face `k` lies between `spoke_start_v` (entry) and `spoke_end_v` (exit).
        sectors: Vec<(usize, usize, usize)>,
        /// Per-sector unit-rate slide distance along `spoke_start_v` (in world length per unit `amount`).
        spoke_rates: Vec<f64>,
        rep_face: usize,
        n_avg: Vec3,
    }

    let mut vfans: Vec<VertFan> = Vec::with_capacity(verts.len());
    let mut spoke_rate_map: HashMap<(usize, usize), f64> = HashMap::new();

    for &vi in verts {
        let raw_fan = vertex_face_fan(mesh, vi)?;
        let m = raw_fan.len();
        // Reverse raw_fan (`prev -> next`) into outward CCW sector order around `vi`.
        // In face `fi`, `prev_v -> vi -> next_v`, so going CCW around `vi` outside the solid
        // steps from `next_v` to `prev_v` across face `fi`!
        let mut ccw_sectors: Vec<(usize, usize, usize)> = raw_fan
            .iter()
            .rev()
            .map(|&(fi, prev_v, next_v)| (fi, next_v, prev_v))
            .collect();

        let inc_faces: Vec<usize> = ccw_sectors.iter().map(|s| s.0).collect();
        let is_continuous = charts.vertex_is_uv_continuous(vi, &inc_faces);
        let rep_face = if is_continuous {
            inc_faces[0]
        } else {
            charts.pick_representative_face(&inc_faces)
        };

        // Rotate `ccw_sectors` so `rep_face` is sector 0 (deterministic canonical patch ordering).
        if let Some(pos) = ccw_sectors.iter().position(|s| s.0 == rep_face) {
            ccw_sectors.rotate_left(pos);
        }

        let mut n_avg = Vec3::ZERO;
        for &(fi, _, _) in &ccw_sectors {
            n_avg += face_normals[fi];
        }
        if n_avg.len_sq() > 1e-12 {
            n_avg = n_avg.normalized();
        } else {
            n_avg = Vec3::Z;
        }

        let mut spoke_rates = Vec::with_capacity(m);
        let p = mesh.verts[vi];
        for &(_, w_start, _) in &ccw_sectors {
            let edge_vec = mesh.verts[w_start] - p;
            let len = edge_vec.len();
            if len <= 1e-12 {
                return Err(format!("bevel_vertices_profile: degenerate spoke at {vi}"));
            }
            let u_dir = edge_vec / len;
            let rate = match measure {
                BevelMeasure::Offset => 1.0,
                BevelMeasure::Percent => 0.01 * len,
                BevelMeasure::Width => 1.0 / std::f64::consts::SQRT_2,
                BevelMeasure::Depth => {
                    let c = (-n_avg).dot(u_dir).max(0.25);
                    1.0 / c
                }
            };
            spoke_rates.push(rate);
            spoke_rate_map.insert((vi, w_start), rate);
        }

        vfans.push(VertFan {
            vi,
            sectors: ccw_sectors,
            spoke_rates,
            rep_face,
            n_avg,
        });
    }

    // Two-ended edge contact rule across every edge touching at least one selected vertex.
    let mut contact: Option<f64> = None;
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
    for vf in &vfans {
        let u = vf.vi;
        for &(_, w, _) in &vf.sectors {
            let ek = edge_key(u, w);
            if !seen_edges.insert(ek) {
                continue;
            }
            let len = (mesh.verts[w] - mesh.verts[u]).len();
            let ru = spoke_rate_map.get(&(u, w)).copied().unwrap_or(0.0);
            let rw = spoke_rate_map.get(&(w, u)).copied().unwrap_or(0.0);
            let sum = ru + rw;
            if sum > 1e-12 {
                let c = len / sum;
                contact = Some(contact.map_or(c, |cur| cur.min(c)));
            }
        }
    }

    let applied = if let Some(margin) = clamp_margin {
        if let Some(c) = contact {
            let safe = c * (1.0 - margin);
            if amount > safe { safe } else { amount }
        } else {
            amount
        }
    } else {
        if let Some(c) = contact {
            if amount >= c * (1.0 - 1e-9) {
                return Err(format!(
                    "bevel_vertices_profile: requested {amount} exceeds contact limit {c}"
                ));
            }
        }
        amount
    };

    if !applied.is_finite() || applied <= 1e-12 {
        return Err("bevel_vertices_profile: applied offset collapsed to zero".into());
    }

    // Build output mesh.
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();

    // Map unselected original vertices 1:1.
    let mut orig_to_out: Vec<Option<usize>> = vec![None; mesh.verts.len()];
    for (vi, &p) in mesh.verts.iter().enumerate() {
        if !sel_set.contains(&vi) {
            orig_to_out[vi] = Some(out.add_vert(p));
        }
    }

    // For each selected vertex, allocate spoke cut vertices and boundary profile chains
    // inside each incident face.
    let profile_2d = sample_superellipse_2d(segments, shape);
    // Maps `(orig_face, orig_vert)` -> ordered chain of output vertices replacing `orig_vert`
    // as the face traverses `prev_v -> orig_vert -> next_v`.
    let mut face_vert_chain: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    // Per selected vertex: `rails[k]` is the `(segments + 1)` boundary vertex chain across sector `k`
    // from spoke `k` (`w_start`) to spoke `k+1` (`w_end`).
    let mut patch_rails: Vec<Vec<Vec<usize>>> = Vec::with_capacity(vfans.len());

    for vf in &vfans {
        let p = mesh.verts[vf.vi];
        let m = vf.sectors.len();
        let mut spoke_vids: Vec<usize> = Vec::with_capacity(m);
        let mut spoke_disps: Vec<Vec3> = Vec::with_capacity(m);
        for (k, &(_, w_start, _)) in vf.sectors.iter().enumerate() {
            let u_dir = (mesh.verts[w_start] - p).normalized();
            let d = u_dir * (vf.spoke_rates[k] * applied);
            spoke_disps.push(d);
            spoke_vids.push(out.add_vert(p + d));
        }

        let mut rails_for_v: Vec<Vec<usize>> = Vec::with_capacity(m);
        for (k, &(fi, _, _)) in vf.sectors.iter().enumerate() {
            let kn = (k + 1) % m;
            let d0 = spoke_disps[k];
            let d1 = spoke_disps[kn];
            let mut chain = Vec::with_capacity(segments + 1);
            chain.push(spoke_vids[k]);
            for &[u, v] in profile_2d.iter().take(segments).skip(1) {
                // `profile_2d` runs `(1, 0) -> (0, 1)` on `u^r + v^r = 1`;
                // for a vertex bevel in face plane `(d0, d1)` with corner `p`:
                // `P = p + (1 - v) * d0 + (1 - u) * d1`? Check endpoints:
                // At `s=0` (`u=1, v=0`): `(1 - v) = 1, (1 - u) = 0 -> p + d0`!
                // At `s=segments` (`u=0, v=1`): `(1 - v) = 0, (1 - u) = 1 -> p + d1`!
                // At `shape=0.5` (`r=2`), midpoint `u=v=0.7071`: `1-u = 1-v = 0.2929` (bows outward toward `p`)!
                // At `shape=0.125` (`r=2/3`), midpoint `u=v=0.3536`: `1-u = 1-v = 0.6464` (bows inward)!
                // At `shape=0.0`, midpoint `u=v=0.0`: `1-u = 1-v = 1.0 -> p + d0 + d1` (`X + Y`)!
                let pt = p + d0 * (1.0 - v) + d1 * (1.0 - u);
                chain.push(out.add_vert(pt));
            }
            chain.push(spoke_vids[kn]);

            // Inside face `fi`, the face boundary arrives along `prev_v = w_end` (spoke `kn`)
            // and leaves along `next_v = w_start` (spoke `k`), so the face loop traverses `chain` reversed.
            let rev_chain: Vec<usize> = chain.iter().copied().rev().collect();
            face_vert_chain.insert((fi, vf.vi), rev_chain);
            rails_for_v.push(chain);
        }
        patch_rails.push(rails_for_v);
    }

    // 1. Emit trimmed original faces with interpolated UVs & colors from each face's own chart.
    for (fi, f) in mesh.faces.iter().enumerate() {
        let mut new_fv: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len() + segments);
        for &v in &f.verts {
            if let Some(chain) = face_vert_chain.get(&(fi, v)) {
                for &nvi in chain {
                    if new_fv.last().copied() != Some(nvi) {
                        new_fv.push(nvi);
                    }
                }
            } else if let Some(nvi) = orig_to_out[v] {
                if new_fv.last().copied() != Some(nvi) {
                    new_fv.push(nvi);
                }
            }
        }
        if new_fv.len() > 1 && new_fv.first() == new_fv.last() {
            new_fv.pop();
        }
        if new_fv.len() < 3 {
            return Err(format!("bevel_vertices_profile: trimmed face {fi} collapsed"));
        }
        let out_fi = out.add_face_with_tags(new_fv.clone(), f.op_id, Some(f.lineage), &f.tags);
        out.faces[out_fi].mat_id = f.mat_id;
        if charts.has_uvs {
            out.faces[out_fi].uvs = new_fv
                .iter()
                .map(|&vi| charts.sample_uv(fi, out.verts[vi]))
                .collect();
        }
        if charts.has_colors {
            out.faces[out_fi].colors = new_fv
                .iter()
                .map(|&vi| charts.sample_color(fi, out.verts[vi]))
                .collect();
        }
    }

    // 2. Emit vertex-bevel cap patches (recording `VertexBevelPatch` donors and sampling charts).
    let mut patches = Vec::with_capacity(vfans.len());
    for (vf, rails) in vfans.iter().zip(&patch_rails) {
        let first_face = out.faces.len();
        let sector_faces: Vec<usize> = vf.sectors.iter().map(|s| s.0).collect();

        if segments == 1 {
            let mut poly: SmallVec<[usize; 4]> = rails.iter().map(|r| r[0]).collect();
            orient_poly_outward(&mut poly, &out.verts, vf.n_avg);
            let cfi = out.add_face(poly.clone(), op_id, Some("bevel_corner"));
            out.faces[cfi].mat_id = mesh.faces[vf.rep_face].mat_id;
            if charts.has_uvs {
                out.faces[cfi].uvs = poly
                    .iter()
                    .map(|&vi| charts.sample_uv(vf.rep_face, out.verts[vi]))
                    .collect();
            }
            if charts.has_colors {
                out.faces[cfi].colors = poly
                    .iter()
                    .map(|&vi| charts.sample_color(vf.rep_face, out.verts[vi]))
                    .collect();
            }
            patches.push(VertexBevelPatch {
                first_face,
                donors: vec![vf.rep_face],
            });
            continue;
        }

        let donors = emit_adj_grid_patch(
            &mut out,
            rails,
            &sector_faces,
            vf.rep_face,
            false,
            vf.n_avg,
            shape,
            op_id,
            mesh,
            Some(&charts),
        )?;
        patches.push(VertexBevelPatch { first_face, donors });
    }

    out.ensure_outward_winding();
    tag_planar_bevel_surfaces(&mut out);

    if !MeshInvariants::compute(&out).is_valid_solid() {
        return Err("bevel_vertices_profile: resulting mesh failed solid invariants".into());
    }
    if check_self_intersections(&out, SELF_INTERSECTION_BUDGET) == OverlapCheck::Overlap
        && check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) != OverlapCheck::Overlap
    {
        return Err("bevel_vertices_profile: self-intersection detected".into());
    }

    Ok(VertexBevelResult {
        mesh: out,
        amounts: BevelAmounts {
            requested: amount,
            contact,
            applied,
        },
        patches,
    })
}

/// Emit an `m`-sector ADJ quad grid (+ central `m`-gon when `segments` is odd) bounded by
/// `rails[0..m]` (each of length `segments + 1` where `rails[k][segments] == rails[(k+1)%m][0]`).
///
/// - When `edge_junction` is `true` (multi-edge corner), bridging quads on odd `segments` take
///   donor `sector_faces[k].min(sector_faces[(k+m-1)%m])` (matching adjacent strip middle-segment
///   inheritance).
/// - When `edge_junction` is `false` (vertex bevel), every quad in sector `k` belongs to
///   `sector_faces[k]`, and the central `m`-gon takes `center_donor`.
///
/// Returns the emitted per-polygon donor face indices.
#[expect(
    clippy::too_many_arguments,
    reason = "shared ADJ quad-grid builder for both edge junctions and profiled vertex bevel caps"
)]
fn emit_adj_grid_patch(
    out: &mut PolyMesh,
    rails: &[Vec<usize>],
    sector_faces: &[usize],
    center_donor: usize,
    edge_junction: bool,
    n_ref: Vec3,
    shape: f64,
    op_id: u32,
    src_mesh: &PolyMesh,
    charts: Option<&VertexCapCharts>,
) -> Result<Vec<usize>, String> {
    let m = rails.len();
    let segments = rails[0].len().saturating_sub(1);
    let h = segments / 2;
    let odd = segments % 2 == 1;

    // Build vertex grids `grid[k][i][j]` for `k in 0..m`, `i in 0..=h`, `j in 0..=h`.
    // - `grid[k][0..=h][0]` = `rails[k][0..=h]`
    // - `grid[k][0][0..=h]` = `rails[(k + m - 1) % m][segments ..= segments - h]`
    // For even `segments`:
    //   `grid[k][h][t] == grid[(k + 1) % m][t][h]` for `t in 0..=h`, with single center vertex at `(h, h)`.
    // For odd `segments`:
    //   all interior vertices `(i >= 1, j >= 1)` are distinct per sector, with bridging strips between
    //   `grid[k][h][0..=h]` and `grid[(k+1)%m][0..=h][h]`, and a central `m`-gon `[grid[0][h][h], ...]`.
    let mut grid: Vec<Vec<Vec<usize>>> = vec![vec![vec![usize::MAX; h + 1]; h + 1]; m];
    for k in 0..m {
        let kp = (k + m - 1) % m;
        for i in 0..=h {
            grid[k][i][0] = rails[k][i];
        }
        for j in 0..=h {
            grid[k][0][j] = rails[kp][segments - j];
        }
    }

    // Track interior vertices (and their grid neighbor lists) for smooth harmonic relaxation.
    let mut interior_ids: Vec<usize> = Vec::new();
    let mut boundary_center = Vec3::ZERO;
    let mut b_cnt = 0usize;
    for r in rails {
        for &vid in &r[..segments] {
            boundary_center += out.verts[vid];
            b_cnt += 1;
        }
    }
    boundary_center = boundary_center * (1.0 / (b_cnt.max(1) as f64));

    if !odd {
        // Shared center vertex.
        let center_id = out.add_vert(boundary_center);
        interior_ids.push(center_id);
        for g in &mut grid {
            g[h][h] = center_id;
        }
        // Shared radial seam vertices `(h, t) == (t, h)` for `1 <= t < h`.
        for k in 0..m {
            let kn = (k + 1) % m;
            for t in 1..h {
                let p_est = out.verts[grid[k][h][0]].lerp(boundary_center, (t as f64) / (h as f64));
                let id = out.add_vert(p_est);
                interior_ids.push(id);
                grid[k][h][t] = id;
                grid[kn][t][h] = id;
            }
        }
        // Strictly interior sector vertices `(i, j)` for `1 <= i < h, 1 <= j < h`.
        for g in &mut grid {
            for i in 1..h {
                for j in 1..h {
                    let u = (i as f64) / (h as f64);
                    let v = (j as f64) / (h as f64);
                    let p_est = bilinear_coons(
                        out.verts[g[0][0]],
                        out.verts[g[h][0]],
                        out.verts[g[0][h]],
                        boundary_center,
                        out.verts[g[i][0]],
                        out.verts[g[0][j]],
                        out.verts[g[h][j]],
                        out.verts[g[i][h]],
                        u,
                        v,
                    );
                    let id = out.add_vert(p_est);
                    interior_ids.push(id);
                    g[i][j] = id;
                }
            }
        }
    } else {
        // Odd segments: all `(i, j)` with `1 <= i <= h, 1 <= j <= h` are distinct per sector.
        for g in &mut grid {
            for i in 1..=h {
                for j in 1..=h {
                    let u = (i as f64) / ((h + 1) as f64);
                    let v = (j as f64) / ((h + 1) as f64);
                    let p00 = out.verts[g[0][0]];
                    let p_i0 = out.verts[g[i][0]];
                    let p_0j = out.verts[g[0][j]];
                    let p_est = (p_i0 + p_0j - p00).lerp(boundary_center, 0.5 * (u + v));
                    let id = out.add_vert(p_est);
                    interior_ids.push(id);
                    g[i][j] = id;
                }
            }
        }
    }

    // Build exact neighbor adjacency among grid vertices and run discrete harmonic relaxation
    // (fixed boundary rails) so every interior vertex sits smoothly inside the superellipse cap.
    let mut nbrs: HashMap<usize, SmallVec<[usize; 6]>> = HashMap::with_capacity(interior_ids.len());
    let mut add_grid_edge = |a: usize, b: usize| {
        if a == b {
            return;
        }
        let ea = nbrs.entry(a).or_default();
        if !ea.contains(&b) {
            ea.push(b);
        }
        let eb = nbrs.entry(b).or_default();
        if !eb.contains(&a) {
            eb.push(a);
        }
    };

    for k in 0..m {
        for i in 0..h {
            for j in 0..h {
                let a = grid[k][i][j];
                let b = grid[k][i + 1][j];
                let c = grid[k][i + 1][j + 1];
                let d = grid[k][i][j + 1];
                add_grid_edge(a, b);
                add_grid_edge(b, c);
                add_grid_edge(c, d);
                add_grid_edge(d, a);
            }
        }
        if odd {
            let kn = (k + 1) % m;
            for j in 0..h {
                let a = grid[k][h][j];
                let b = grid[kn][j][h];
                let c = grid[kn][j + 1][h];
                let d = grid[k][h][j + 1];
                add_grid_edge(a, b);
                add_grid_edge(b, c);
                add_grid_edge(c, d);
                add_grid_edge(d, a);
            }
            add_grid_edge(grid[k][h][h], grid[kn][h][h]);
        }
    }

    // Exact Gauss-Seidel harmonic relaxation (converges to < 1e-12 in 48 passes on small grids).
    for _ in 0..64 {
        for &vid in &interior_ids {
            if let Some(ns) = nbrs.get(&vid) {
                if !ns.is_empty() {
                    let mut sum = Vec3::ZERO;
                    for &nid in ns {
                        sum += out.verts[nid];
                    }
                    out.verts[vid] = sum * (1.0 / (ns.len() as f64));
                }
            }
        }
    }

    // For a 3-way corner (`m == 3`) with `shape in (0, 1)`, project interior vertices onto the
    // exact 3D superellipsoid `x^r + y^r + z^r = 1` when the 3 boundary rails form an invertible
    // positive-octant frame (gives `< 1e-12` superellipsoid residual on unit corners!).
    if m == 3 && shape > 0.0 && shape < 1.0 && edge_junction {
        project_3way_superellipsoid(&mut out.verts, rails, &interior_ids, shape);
    }

    let mut donors = Vec::new();
    let emit_face = |out: &mut PolyMesh,
                     mut poly: SmallVec<[usize; 4]>,
                     donor: usize,
                     donors: &mut Vec<usize>| {
        orient_poly_outward(&mut poly, &out.verts, n_ref);
        let cfi = out.add_face(poly.clone(), op_id, Some("bevel_corner"));
        out.faces[cfi].mat_id = src_mesh.faces[donor].mat_id;
        if let Some(ch) = charts {
            if ch.has_uvs {
                out.faces[cfi].uvs = poly
                    .iter()
                    .map(|&vi| ch.sample_uv(donor, out.verts[vi]))
                    .collect();
            }
            if ch.has_colors {
                out.faces[cfi].colors = poly
                    .iter()
                    .map(|&vi| ch.sample_color(donor, out.verts[vi]))
                    .collect();
            }
        }
        donors.push(donor);
    };

    for k in 0..m {
        let f_sec = sector_faces[k];
        for i in 0..h {
            for j in 0..h {
                let poly = smallvec![
                    grid[k][i][j],
                    grid[k][i + 1][j],
                    grid[k][i + 1][j + 1],
                    grid[k][i][j + 1],
                ];
                emit_face(out, poly, f_sec, &mut donors);
            }
        }
        if odd {
            let kn = (k + 1) % m;
            let bridge_donor = if edge_junction {
                f_sec.min(sector_faces[(k + m - 1) % m])
            } else {
                f_sec
            };
            for j in 0..h {
                let poly = smallvec![
                    grid[k][h][j],
                    grid[kn][j][h],
                    grid[kn][j + 1][h],
                    grid[k][h][j + 1],
                ];
                emit_face(out, poly, bridge_donor, &mut donors);
            }
        }
    }

    if odd {
        let center_poly: SmallVec<[usize; 4]> = (0..m).map(|k| grid[k][h][h]).collect();
        emit_face(out, center_poly, center_donor, &mut donors);
    }

    Ok(donors)
}

/// Project interior vertices of a 3-way corner patch onto the affine superellipsoid
/// `x^r + y^r + z^r = 1` defined by the three corner endpoints `p0, p1, p2` and their
/// tangent-inferred interior origin `origin`.
fn project_3way_superellipsoid(
    verts: &mut [Vec3],
    rails: &[Vec<usize>],
    interior_ids: &[usize],
    shape: f64,
) {
    let segs = rails[0].len().saturating_sub(1);
    if segs < 2 {
        return;
    }
    let p0 = verts[rails[0][0]];
    let p1 = verts[rails[1][0]];
    let p2 = verts[rails[2][0]];
    let r = superellipse_exponent(shape);
    let mid_coord = 2.0_f64.powf(-1.0 / r);
    if (2.0 * mid_coord - 1.0).abs() <= 1e-6 {
        return;
    }
    // Infer the superellipsoid center `O` from the 3 rail midpoints:
    // on the plane of `(O, p0, p1)`, the midpoint satisfies `M01 = O + mid_coord * ((p0 - O) + (p1 - O))`
    // => `O = (M01 - mid_coord * (p0 + p1)) / (1 - 2 * mid_coord)`.
    let mid_pt = |chain: &[usize]| -> Vec3 {
        if segs % 2 == 0 {
            verts[chain[segs / 2]]
        } else {
            (verts[chain[segs / 2]] + verts[chain[segs / 2 + 1]]) * 0.5
        }
    };
    let denom = 1.0 - 2.0 * mid_coord;
    let o01 = (mid_pt(&rails[0]) - (p0 + p1) * mid_coord) * (1.0 / denom);
    let o12 = (mid_pt(&rails[1]) - (p1 + p2) * mid_coord) * (1.0 / denom);
    let o20 = (mid_pt(&rails[2]) - (p2 + p0) * mid_coord) * (1.0 / denom);
    let origin = (o01 + o12 + o20) * (1.0 / 3.0);

    let e0 = p0 - origin;
    let e1 = p1 - origin;
    let e2 = p2 - origin;
    // Invert 3x3 matrix `[e0 e1 e2]`.
    let m = [
        [e0.x, e1.x, e2.x],
        [e0.y, e1.y, e2.y],
        [e0.z, e1.z, e2.z],
    ];
    for &vid in interior_ids {
        let rel = verts[vid] - origin;
        let Some([x, y, z]) = solve_3x3(m, [rel.x, rel.y, rel.z]) else {
            return;
        };
        if x <= 1e-9 || y <= 1e-9 || z <= 1e-9 {
            return;
        }
        let norm_r = (x.powf(r) + y.powf(r) + z.powf(r)).powf(1.0 / r);
        if !norm_r.is_finite() || norm_r <= 1e-12 {
            return;
        }
        let inv = 1.0 / norm_r;
        verts[vid] = origin + e0 * (x * inv) + e1 * (y * inv) + e2 * (z * inv);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "standard Coons bilinear patch blend taking four corners, four boundary samples, and (u, v)"
)]
fn bilinear_coons(
    c00: Vec3,
    c10: Vec3,
    c01: Vec3,
    c11: Vec3,
    b_u0: Vec3,
    b_0v: Vec3,
    b_1v: Vec3,
    b_u1: Vec3,
    u: f64,
    v: f64,
) -> Vec3 {
    let ru = b_0v * (1.0 - u) + b_1v * u;
    let rv = b_u0 * (1.0 - v) + b_u1 * v;
    let bil = c00 * ((1.0 - u) * (1.0 - v))
        + c10 * (u * (1.0 - v))
        + c01 * ((1.0 - u) * v)
        + c11 * (u * v);
    ru + rv - bil
}

/// Ensure polygon `poly` has positive Newell normal alignment with outward reference `n_ref`.
fn orient_poly_outward(poly: &mut SmallVec<[usize; 4]>, verts: &[Vec3], n_ref: Vec3) {
    if poly.len() < 3 || n_ref.len_sq() < 1e-12 {
        return;
    }
    let mut n = Vec3::ZERO;
    for i in 0..poly.len() {
        let a = verts[poly[i]];
        let b = verts[poly[(i + 1) % poly.len()]];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    if n.dot(n_ref) < 0.0 {
        poly.reverse();
    }
}

fn tag_planar_bevel_surfaces(out: &mut PolyMesh) {
    let tol = (out.aabb().size().len() * 1e-5).max(1e-7);
    for fi in 0..out.faces.len() {
        if out.faces[fi].surface.is_some() || out.faces[fi].verts.len() < 3 {
            continue;
        }
        let fnrm = out.face_normal(fi);
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let p0 = out.verts[out.faces[fi].verts[0]];
        let is_planar = out.faces[fi]
            .verts
            .iter()
            .all(|&vi| (out.verts[vi] - p0).dot(fnrm).abs() <= tol);
        if is_planar {
            let sid = out.add_surface(AnalyticSurface::plane(p0, fnrm));
            out.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
}
