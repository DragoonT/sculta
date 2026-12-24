//! Polyhedral-witnessed implicit lifting for pure-Rust analytic B-Rep STEP (ISO 10303-21 AP214).
//!
//! Sculta's watertight [`PolyMesh`] serves as a certified topological homotopy witness:
//! 1. Each mesh face carries an optional [`SurfaceRef`] into [`PolyMesh::surfaces`].
//! 2. Faces are validated geometrically against their analytic surface and clustered across
//!    manifold edges into topological B-Rep face regions (untagged faces stay planar facets).
//! 3. Boundary half-edges between distinct regions form maximal chains whose corner vertices are
//!    snapped via 3×3 Newton-Raphson (`f_a = f_b = f_c = 0`) and whose edges lift to closed-form
//!    `LINE`, `CIRCLE`, `ELLIPSE`, or C1 Hermite cubic `B_SPLINE_CURVE_WITH_KNOTS` projected onto
//!    `{f_a = 0, f_b = 0}` via Levenberg-Marquardt damped 2×3 Gauss-Newton.
//! 4. Every `EDGE_CURVE` is shared by exactly two `ORIENTED_EDGE`s with opposite senses (`.T.` /
//!    `.F.`), guaranteeing a watertight `CLOSED_SHELL` / `MANIFOLD_SOLID_BREP` with zero external
//!    CAD kernel dependencies.

use crate::analytic::{
    intersection_tangent, ortho_ref_dir, project_2_surfaces, snap_3_surfaces, AnalyticSurface,
    SurfaceRef,
};
use crate::export::{push_fixed10_str, push_fixed8_str, push_usize_str};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::SmallVec;
use std::collections::BTreeMap;

/// Metadata returned when emitting one `MANIFOLD_SOLID_BREP` solid into STEP.
pub(crate) struct StepSolidInfo {
    pub msb_id: usize,
    /// `(advanced_face_entity_id, mesh_mat_id)` for every emitted `ADVANCED_FACE`.
    pub face_mats: Vec<(usize, u16)>,
}

/// Work triangle extracted from `PolyMesh`, carrying validated canonical surface assignment.
/// Compact 24-byte layout (`[u32; 3]` indices) improves L1/L2 cache density across half-edge
/// construction, region BFS, and fan stepping.
struct WorkTri {
    v: [u32; 3],
    surf: Option<SurfaceRef>,
    mat_id: u16,
    /// Non-zero for zero-depth imprinted/split planar regions so coplanar split faces stay
    /// distinct `ADVANCED_FACE`s in STEP instead of merging back across imprinted curves (#793).
    split_id: u32,
}

/// Connected component of triangles sharing one canonical analytic surface (or one untagged facet).
/// Triangle indices live in a flat `StepScratch::region_tris` buffer (`[tri_start..tri_start+tri_len]`).
#[derive(Clone, Copy)]
struct BRepRegion {
    surf: Option<SurfaceRef>,
    tri_start: u32,
    tri_len: u32,
}

/// Directed maximal boundary chain along a region's perimeter.
/// Vertex indices live in `StepScratch::chain_verts` (`[v_start..v_start+v_len]`).
#[derive(Clone, Copy)]
struct DirChain {
    v_start: u32,
    v_len: u32,
    /// First and last directed boundary half-edge indices (`ti * 3 + k`) along this chain.
    first_he: u32,
    last_he: u32,
    is_closed: bool,
    reg_left: u32,
    reg_right: u32,
}

/// Deduplicated undirected B-Rep edge linking two regions.
struct BRepEdge {
    /// Range in `StepScratch::chain_verts` holding canonical vertex polyline `[v_0, ..., v_m]`.
    v_start: u32,
    v_len: u32,
    is_closed: bool,
    reg_a: usize,
    reg_b: usize,
    step_edge_curve_id: usize,
    /// True when the emitted STEP edge curve is a straight `LINE` (ignoring interior mesh vertices).
    is_line: bool,
}

type OrientedChain = (usize, bool, usize, usize);

/// Closed sequence of oriented B-Rep edge indices forming one face bound.
struct BRepLoop {
    /// `(edge_idx, same_sense_vs_canonical_edge)`
    edges: SmallVec<[(usize, bool); 4]>,
    /// Range in `StepScratch::loop_pts` holding representative snapped vertices for outer-vs-hole check.
    pts_start: u32,
    pts_len: u32,
}

struct StepWriter<'a> {
    out: &'a mut String,
    next_id: &'a mut usize,
}

impl<'a> StepWriter<'a> {
    #[inline]
    fn alloc(&mut self) -> usize {
        let id = *self.next_id;
        *self.next_id += 1;
        id
    }

    fn point(&mut self, p: Vec3) -> usize {
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=CARTESIAN_POINT('',(");
        push_fixed8_str(self.out, clean_zero(p.x));
        self.out.push(',');
        push_fixed8_str(self.out, clean_zero(p.y));
        self.out.push(',');
        push_fixed8_str(self.out, clean_zero(p.z));
        self.out.push_str("));\n");
        id
    }

    fn direction(&mut self, d: Vec3) -> usize {
        let u = if d.len_sq() > 1e-24 {
            d.normalized()
        } else {
            Vec3::X
        };
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=DIRECTION('',(");
        push_fixed8_str(self.out, clean_zero(u.x));
        self.out.push(',');
        push_fixed8_str(self.out, clean_zero(u.y));
        self.out.push(',');
        push_fixed8_str(self.out, clean_zero(u.z));
        self.out.push_str("));\n");
        id
    }

    fn axis2(&mut self, origin: Vec3, axis: Vec3, ref_dir: Vec3) -> usize {
        let a = if axis.len_sq() > 1e-24 {
            axis.normalized()
        } else {
            Vec3::Z
        };
        let r = ortho_ref_dir(a, Some(ref_dir));
        let p_id = self.point(origin);
        let a_id = self.direction(a);
        let r_id = self.direction(r);
        let ax_id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, ax_id);
        self.out.push_str("=AXIS2_PLACEMENT_3D('',#");
        push_usize_str(self.out, p_id);
        self.out.push_str(",#");
        push_usize_str(self.out, a_id);
        self.out.push_str(",#");
        push_usize_str(self.out, r_id);
        self.out.push_str(");\n");
        ax_id
    }

    fn vertex_point(&mut self, p: Vec3) -> (usize, usize) {
        let cp_id = self.point(p);
        let vp_id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, vp_id);
        self.out.push_str("=VERTEX_POINT('',#");
        push_usize_str(self.out, cp_id);
        self.out.push_str(");\n");
        (cp_id, vp_id)
    }

    fn surface(&mut self, surf: &AnalyticSurface) -> usize {
        match *surf {
            AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                let ax = self.axis2(origin, normal, ref_dir);
                let id = self.alloc();
                self.out.push('#');
                push_usize_str(self.out, id);
                self.out.push_str("=PLANE('',#");
                push_usize_str(self.out, ax);
                self.out.push_str(");\n");
                id
            }
            AnalyticSurface::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let ax = self.axis2(origin, axis, ref_dir);
                let id = self.alloc();
                self.out.push('#');
                push_usize_str(self.out, id);
                self.out.push_str("=CYLINDRICAL_SURFACE('',#");
                push_usize_str(self.out, ax);
                self.out.push(',');
                push_fixed10_str(self.out, radius);
                self.out.push_str(");\n");
                id
            }
            AnalyticSurface::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                let ax = self.axis2(origin, axis, ref_dir);
                let id = self.alloc();
                self.out.push('#');
                push_usize_str(self.out, id);
                self.out.push_str("=CONICAL_SURFACE('',#");
                push_usize_str(self.out, ax);
                self.out.push(',');
                push_fixed10_str(self.out, base_radius);
                self.out.push(',');
                push_fixed10_str(self.out, semi_angle);
                self.out.push_str(");\n");
                id
            }
            AnalyticSurface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let ax = self.axis2(center, axis, ref_dir);
                let id = self.alloc();
                self.out.push('#');
                push_usize_str(self.out, id);
                self.out.push_str("=SPHERICAL_SURFACE('',#");
                push_usize_str(self.out, ax);
                self.out.push(',');
                push_fixed10_str(self.out, radius);
                self.out.push_str(");\n");
                id
            }
            AnalyticSurface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let ax = self.axis2(center, axis, ref_dir);
                let id = self.alloc();
                self.out.push('#');
                push_usize_str(self.out, id);
                self.out.push_str("=TOROIDAL_SURFACE('',#");
                push_usize_str(self.out, ax);
                self.out.push(',');
                push_fixed10_str(self.out, major_radius);
                self.out.push(',');
                push_fixed10_str(self.out, minor_radius);
                self.out.push_str(");\n");
                id
            }
        }
    }

    fn line_curve(&mut self, cp_start: usize, p_start: Vec3, p_end: Vec3) -> usize {
        let diff = p_end - p_start;
        let dir_id = self.direction(diff);
        let vec_id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, vec_id);
        self.out.push_str("=VECTOR('',#");
        push_usize_str(self.out, dir_id);
        self.out.push_str(",1.0);\n");
        let line_id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, line_id);
        self.out.push_str("=LINE('',#");
        push_usize_str(self.out, cp_start);
        self.out.push_str(",#");
        push_usize_str(self.out, vec_id);
        self.out.push_str(");\n");
        line_id
    }

    fn circle_curve(&mut self, center: Vec3, axis: Vec3, ref_dir: Vec3, radius: f64) -> usize {
        let ax = self.axis2(center, axis, ref_dir);
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=CIRCLE('',#");
        push_usize_str(self.out, ax);
        self.out.push(',');
        push_fixed10_str(self.out, radius);
        self.out.push_str(");\n");
        id
    }

    fn ellipse_curve(
        &mut self,
        center: Vec3,
        axis: Vec3,
        major_dir: Vec3,
        semi_major: f64,
        semi_minor: f64,
    ) -> usize {
        let ax = self.axis2(center, axis, major_dir);
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=ELLIPSE('',#");
        push_usize_str(self.out, ax);
        self.out.push(',');
        push_fixed10_str(self.out, semi_major);
        self.out.push(',');
        push_fixed10_str(self.out, semi_minor);
        self.out.push_str(");\n");
        id
    }

    fn bspline_cubic_curve(
        &mut self,
        ctrl_pts: &[Vec3],
        knots: &[f64],
        mults: &[usize],
        closed: bool,
    ) -> usize {
        let mut cp_ids: SmallVec<[usize; 16]> = SmallVec::with_capacity(ctrl_pts.len());
        for &p in ctrl_pts {
            cp_ids.push(self.point(p));
        }
        let closed_flag = if closed { ".T." } else { ".F." };
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=B_SPLINE_CURVE_WITH_KNOTS('',3,(");
        for (i, &cp) in cp_ids.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            self.out.push('#');
            push_usize_str(self.out, cp);
        }
        self.out.push_str("),.UNSPECIFIED.,");
        self.out.push_str(closed_flag);
        self.out.push_str(",.F.,(");
        for (i, &m) in mults.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            push_usize_str(self.out, m);
        }
        self.out.push_str("),(");
        for (i, &u) in knots.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            push_fixed10_str(self.out, u);
        }
        self.out.push_str("),.UNSPECIFIED.);\n");
        id
    }

    fn edge_curve(&mut self, vp_start: usize, vp_end: usize, curve_id: usize) -> usize {
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=EDGE_CURVE('',#");
        push_usize_str(self.out, vp_start);
        self.out.push_str(",#");
        push_usize_str(self.out, vp_end);
        self.out.push_str(",#");
        push_usize_str(self.out, curve_id);
        self.out.push_str(",.T.);\n");
        id
    }

    fn oriented_edge(&mut self, ec_id: usize, same_sense: bool) -> usize {
        let id = self.alloc();
        let ss = if same_sense { ".T." } else { ".F." };
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=ORIENTED_EDGE('',*,*,#");
        push_usize_str(self.out, ec_id);
        self.out.push(',');
        self.out.push_str(ss);
        self.out.push_str(");\n");
        id
    }

    fn edge_loop(&mut self, oe_ids: &[usize]) -> usize {
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=EDGE_LOOP('',(");
        for (idx, &e) in oe_ids.iter().enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            self.out.push('#');
            push_usize_str(self.out, e);
        }
        self.out.push_str("));\n");
        id
    }

    fn vertex_loop(&mut self, vp_id: usize) -> usize {
        let id = self.alloc();
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=VERTEX_LOOP('',#");
        push_usize_str(self.out, vp_id);
        self.out.push_str(");\n");
        id
    }

    fn face_bound(&mut self, loop_id: usize, outer: bool) -> usize {
        let id = self.alloc();
        let kw = if outer {
            "=FACE_OUTER_BOUND('',#"
        } else {
            "=FACE_BOUND('',#"
        };
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str(kw);
        push_usize_str(self.out, loop_id);
        self.out.push_str(",.T.);\n");
        id
    }

    fn advanced_face(&mut self, bound_ids: &[usize], surf_id: usize, same_sense: bool) -> usize {
        let id = self.alloc();
        let ss = if same_sense { ".T." } else { ".F." };
        self.out.push('#');
        push_usize_str(self.out, id);
        self.out.push_str("=ADVANCED_FACE('',(");
        for (idx, &b) in bound_ids.iter().enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            self.out.push('#');
            push_usize_str(self.out, b);
        }
        self.out.push_str("),#");
        push_usize_str(self.out, surf_id);
        self.out.push(',');
        self.out.push_str(ss);
        self.out.push_str(");\n");
        id
    }
}

#[inline]
fn clean_zero(x: f64) -> f64 {
    if x.abs() < 1e-13 { 0.0 } else { x }
}

#[inline]
fn push_step_escaped_str(out: &mut String, s: &str) {
    if s.is_ascii() && !s.bytes().any(|b| b == b'\'' || b < 0x20 || b == 0x7f) {
        out.push_str(s);
        return;
    }
    for c in s.chars() {
        out.push(if c == '\'' || c.is_control() { '_' } else { c });
    }
}

/// Maximum legitimate chord sagitta for a `segs >= 16` polyhedral mesh face split by CSG.
fn surface_validation_tol(surf: &AnalyticSurface, char_len: f64) -> (f64, f64) {
    let base = 1e-4 * char_len;
    // Chord sagitta of an inscribed 16-gon is R * (1 - cos(pi/16)) ~= 0.0192 * R.
    // A CSG split point on a chord face can sit inward by up to ~0.025 * R (negative signed dist)
    // and outward by at most `base`.
    match *surf {
        AnalyticSurface::Plane { .. } => (base, base),
        AnalyticSurface::Cylinder { radius, .. } | AnalyticSurface::Sphere { radius, .. } => {
            (base.max(0.036 * radius), base)
        }
        AnalyticSurface::Cone {
            base_radius,
            semi_angle,
            ..
        } => {
            let eff_r = base_radius.max(char_len * 0.25 * semi_angle.sin());
            (base.max(0.036 * eff_r), base)
        }
        AnalyticSurface::Torus {
            major_radius,
            minor_radius,
            ..
        } => (base.max(0.036 * (major_radius + minor_radius)), base),
    }
}

/// Attempt to lift `mesh` into a watertight analytic B-Rep STEP solid (`MANIFOLD_SOLID_BREP`).
///
/// Returns `Some(msb_entity_id)` when the mesh is closed, manifold, and carries at least one
/// Flat O(V + E) intrusive directed half-edge table mapping `(u, v)` -> directed half-edge `h`
/// (`ti * 3 + k`) and storing each half-edge's pre-paired exact twin bitpacked as
/// `(twin_ti << 2) | twin_k` (`u32::MAX` sentinel) so `twin_of` and fan stepping execute with
/// zero integer divisions by 3.
struct HalfEdgeView<'a> {
    #[cfg(test)]
    head: &'a [u32],
    /// Packed `[key, next_edge_slot, packed_he]` for each unique undirected edge (1 entry per twin pair).
    #[cfg(test)]
    edges: &'a [[u32; 3]],
    /// Bitpacked twin half-edge `((twin_ti as u32) << 2) | (twin_k as u32)` for each half-edge.
    twin_he: &'a [u32],
}

#[inline(always)]
fn unpack_he_idx(packed: u32) -> usize {
    (((packed >> 2) * 3) + (packed & 3)) as usize
}

impl<'a> HalfEdgeView<'a> {
    #[inline(always)]
    fn twin_of(&self, ti: usize, k: usize) -> usize {
        (self.twin_he[ti * 3 + k] >> 2) as usize
    }

    #[inline(always)]
    fn twin_he_of(&self, h: usize) -> usize {
        unpack_he_idx(self.twin_he[h])
    }

    #[cfg(test)]
    #[inline]
    fn get_he(&self, u: usize, v: usize) -> Option<usize> {
        let (lo, key) = if u < v {
            (u, (v as u32) << 1)
        } else {
            (v, ((u as u32) << 1) | 1)
        };
        let twin_key = key ^ 1;
        let mut cur = *self.head.get(lo)?;
        while cur != u32::MAX {
            let e = self.edges[cur as usize];
            if e[0] == key {
                return Some(unpack_he_idx(e[2] & !HALF_EDGE_PAIRED_BIT));
            }
            if e[0] == twin_key {
                let orig_h = unpack_he_idx(e[2] & !HALF_EDGE_PAIRED_BIT);
                let th = self.twin_he[orig_h];
                return (th != u32::MAX).then_some(unpack_he_idx(th));
            }
            cur = e[1];
        }
        None
    }
}

/// Reusable thread-local buffers for [`append_analytic_step_solid_inner`] to avoid repeated
/// multi-kilobyte allocations/zeros across multi-part STEP scenes.
///
/// Invariant: whenever stored in TLS, every element of `head` is `u32::MAX`.
#[derive(Clone, Copy)]
struct BoundaryHe {
    u: u32,
    v: u32,
    rl: u32,
    rr: u32,
    h: u32,
}

struct StepScratch {
    tris: Vec<WorkTri>,
    /// Per-vertex `(ok_bits, fail_bits)` band-test cache for canonical surfaces `sid < 64`.
    band_mask: Vec<(u64, u64)>,
    head: Vec<u32>,
    edges: Vec<[u32; 3]>,
    twin_he: Vec<u32>,
    tri_region: Vec<u32>,
    region_tris: Vec<usize>,
    chain_verts: Vec<usize>,
    loop_pts: Vec<Vec3>,
    stage: String,
    boundary_hes: Vec<BoundaryHe>,
    bhe_sorted: Vec<BoundaryHe>,
    bhe_counts: Vec<u32>,
    vert_regions: Vec<SmallVec<[u32; 4]>>,
    vert_undir_deg: Vec<u32>,
    vert_nbrs: Vec<[u32; 2]>,
    is_brep_vert: Vec<bool>,
    brep_verts: Vec<u32>,
    visited_he: Vec<bool>,
    /// Flat half-edge lookup table (`u32::MAX` invariant when stored in TLS), replacing SipHash maps.
    he_map: Vec<u32>,
    he_map_touched: Vec<u32>,
    snapped_verts: Vec<Vec3>,
    vert_step_ids: Vec<(usize, usize)>,
    edge_poly: Vec<Vec3>,
    edge_use_counts: Vec<(u8, u8)>,
    canon_map: Vec<Option<SurfaceRef>>,
    canon_surfs: Vec<AnalyticSurface>,
    surf_tols: Vec<(f64, f64)>,
    regions: Vec<BRepRegion>,
    reg_dir_chains: Vec<SmallVec<[DirChain; 4]>>,
    brep_edges: Vec<BRepEdge>,
    reg_oriented_chains: Vec<SmallVec<[OrientedChain; 4]>>,
    canon_surf_step_id: Vec<Option<usize>>,
    face_ids: Vec<usize>,
    loops_buf: Vec<BRepLoop>,
    bound_ids: Vec<usize>,
    oe_ids: Vec<usize>,
}

impl StepScratch {
    const fn new() -> Self {
        Self {
            tris: Vec::new(),
            band_mask: Vec::new(),
            head: Vec::new(),
            edges: Vec::new(),
            twin_he: Vec::new(),
            tri_region: Vec::new(),
            region_tris: Vec::new(),
            chain_verts: Vec::new(),
            loop_pts: Vec::new(),
            stage: String::new(),
            boundary_hes: Vec::new(),
            bhe_sorted: Vec::new(),
            bhe_counts: Vec::new(),
            vert_regions: Vec::new(),
            vert_undir_deg: Vec::new(),
            vert_nbrs: Vec::new(),
            is_brep_vert: Vec::new(),
            brep_verts: Vec::new(),
            visited_he: Vec::new(),
            he_map: Vec::new(),
            he_map_touched: Vec::new(),
            snapped_verts: Vec::new(),
            vert_step_ids: Vec::new(),
            edge_poly: Vec::new(),
            edge_use_counts: Vec::new(),
            canon_map: Vec::new(),
            canon_surfs: Vec::new(),
            surf_tols: Vec::new(),
            regions: Vec::new(),
            reg_dir_chains: Vec::new(),
            brep_edges: Vec::new(),
            reg_oriented_chains: Vec::new(),
            canon_surf_step_id: Vec::new(),
            face_ids: Vec::new(),
            loops_buf: Vec::new(),
            bound_ids: Vec::new(),
            oe_ids: Vec::new(),
        }
    }
}

thread_local! {
    static STEP_SCRATCH: std::cell::RefCell<StepScratch> =
        const { std::cell::RefCell::new(StepScratch::new()) };
}

struct StepScratchGuard<'a> {
    scratch: std::cell::RefMut<'a, StepScratch>,
    dirty_head_len: usize,
    dirty_vr_len: usize,
    dirty_reg_len: usize,
}

impl<'a> StepScratchGuard<'a> {
    fn new(scratch: std::cell::RefMut<'a, StepScratch>) -> Self {
        Self {
            scratch,
            dirty_head_len: 0,
            dirty_vr_len: 0,
            dirty_reg_len: 0,
        }
    }
}

impl Drop for StepScratchGuard<'_> {
    fn drop(&mut self) {
        const MAX_CAP: usize = 65_536;
        let s = &mut *self.scratch;
        let dirty = self.dirty_head_len.min(s.head.len());
        if s.head.capacity() > MAX_CAP {
            s.head = Vec::new();
        } else if dirty > 0 {
            s.head[..dirty].fill(u32::MAX);
        }
        s.tris.clear();
        if s.tris.capacity() > MAX_CAP {
            s.tris = Vec::new();
        }
        s.band_mask.clear();
        if s.band_mask.capacity() > MAX_CAP {
            s.band_mask = Vec::new();
        }
        if s.edges.capacity() > MAX_CAP * 3 {
            s.edges = Vec::new();
        }
        s.twin_he.clear();
        if s.twin_he.capacity() > MAX_CAP * 3 {
            s.twin_he = Vec::new();
        }
        s.tri_region.clear();
        if s.tri_region.capacity() > MAX_CAP {
            s.tri_region = Vec::new();
        }
        s.region_tris.clear();
        if s.region_tris.capacity() > MAX_CAP {
            s.region_tris = Vec::new();
        }
        s.canon_map.clear();
        if s.canon_map.capacity() > MAX_CAP {
            s.canon_map = Vec::new();
        }
        s.canon_surfs.clear();
        if s.canon_surfs.capacity() > MAX_CAP {
            s.canon_surfs = Vec::new();
        }
        s.surf_tols.clear();
        if s.surf_tols.capacity() > MAX_CAP {
            s.surf_tols = Vec::new();
        }
        s.regions.clear();
        if s.regions.capacity() > MAX_CAP {
            s.regions = Vec::new();
        }
        // Steps 5..=12 only execute once `dirty_vr_len > 0` (single-region periodic solids
        // like spheres and tori return after Step 4 without touching any boundary buffers).
        if self.dirty_vr_len > 0 {
            s.chain_verts.clear();
            if s.chain_verts.capacity() > MAX_CAP {
                s.chain_verts = Vec::new();
            }
            s.loop_pts.clear();
            if s.loop_pts.capacity() > MAX_CAP {
                s.loop_pts = Vec::new();
            }
            s.stage.clear();
            if s.stage.capacity() > 512 * 1024 {
                s.stage = String::new();
            }
            s.boundary_hes.clear();
            if s.boundary_hes.capacity() > MAX_CAP {
                s.boundary_hes = Vec::new();
            }
            s.bhe_sorted.clear();
            if s.bhe_sorted.capacity() > MAX_CAP {
                s.bhe_sorted = Vec::new();
            }
            s.bhe_counts.clear();
            if s.bhe_counts.capacity() > MAX_CAP {
                s.bhe_counts = Vec::new();
            }
            if s.vert_regions.capacity() > MAX_CAP {
                s.vert_regions = Vec::new();
            } else {
                let dirty_vr = self.dirty_vr_len.min(s.vert_regions.len());
                for r in &mut s.vert_regions[..dirty_vr] {
                    r.clear();
                }
            }
            s.vert_undir_deg.clear();
            if s.vert_undir_deg.capacity() > MAX_CAP {
                s.vert_undir_deg = Vec::new();
            }
            s.vert_nbrs.clear();
            if s.vert_nbrs.capacity() > MAX_CAP {
                s.vert_nbrs = Vec::new();
            }
            s.is_brep_vert.clear();
            if s.is_brep_vert.capacity() > MAX_CAP {
                s.is_brep_vert = Vec::new();
            }
            s.brep_verts.clear();
            if s.brep_verts.capacity() > MAX_CAP {
                s.brep_verts = Vec::new();
            }
            s.visited_he.clear();
            if s.visited_he.capacity() > MAX_CAP * 3 {
                s.visited_he = Vec::new();
            }
            if s.he_map.capacity() > MAX_CAP * 3 {
                s.he_map = Vec::new();
            } else {
                for &idx in &s.he_map_touched {
                    if let Some(slot) = s.he_map.get_mut(idx as usize) {
                        *slot = u32::MAX;
                    }
                }
            }
            s.he_map_touched.clear();
            if s.he_map_touched.capacity() > MAX_CAP {
                s.he_map_touched = Vec::new();
            }
            if s.snapped_verts.capacity() > MAX_CAP {
                s.snapped_verts = Vec::new();
            }
            if s.vert_step_ids.capacity() > MAX_CAP {
                s.vert_step_ids = Vec::new();
            }
            s.edge_poly.clear();
            if s.edge_poly.capacity() > MAX_CAP {
                s.edge_poly = Vec::new();
            }
            s.edge_use_counts.clear();
            if s.edge_use_counts.capacity() > MAX_CAP {
                s.edge_use_counts = Vec::new();
            }
            if s.reg_dir_chains.capacity() > MAX_CAP {
                s.reg_dir_chains = Vec::new();
            } else {
                let dirty_reg = self.dirty_reg_len.min(s.reg_dir_chains.len());
                for r in &mut s.reg_dir_chains[..dirty_reg] {
                    r.clear();
                }
            }
            s.brep_edges.clear();
            if s.brep_edges.capacity() > MAX_CAP {
                s.brep_edges = Vec::new();
            }
            if s.reg_oriented_chains.capacity() > MAX_CAP {
                s.reg_oriented_chains = Vec::new();
            } else {
                let dirty_reg = self.dirty_reg_len.min(s.reg_oriented_chains.len());
                for r in &mut s.reg_oriented_chains[..dirty_reg] {
                    r.clear();
                }
            }
            s.canon_surf_step_id.clear();
            if s.canon_surf_step_id.capacity() > MAX_CAP {
                s.canon_surf_step_id = Vec::new();
            }
            s.face_ids.clear();
            if s.face_ids.capacity() > MAX_CAP {
                s.face_ids = Vec::new();
            }
            s.loops_buf.clear();
            if s.loops_buf.capacity() > MAX_CAP {
                s.loops_buf = Vec::new();
            }
            s.bound_ids.clear();
            if s.bound_ids.capacity() > MAX_CAP {
                s.bound_ids = Vec::new();
            }
            s.oe_ids.clear();
            if s.oe_ids.capacity() > MAX_CAP {
                s.oe_ids = Vec::new();
            }
        }
    }
}

/// High bit stamped onto `edges[cur][2]` once a half-edge has been paired with its opposite twin,
/// avoiding both a `twin_he` pre-fill memset and a random `twin_he[orig_h]` read on every match.
const HALF_EDGE_PAIRED_BIT: u32 = 1u32 << 31;

/// Populate `head`, `edges`, and `twin_he` in-place for a closed manifold triangle mesh.
/// Buckets directed half-edges by `lo = min(u, v)` with key `(hi << 1) | u32::from(u > v)`
/// so both duplicate-edge detection and twin pairing finish in a single short chain walk.
/// Assumes `head[..nv]` is all `u32::MAX` on entry; caller must reset `head[..nv]` on exit.
fn build_half_edges_into(
    nv: usize,
    tris: &[WorkTri],
    head: &mut Vec<u32>,
    edges: &mut Vec<[u32; 3]>,
    twin_he: &mut Vec<u32>,
) -> bool {
    let Some(n_he) = tris.len().checked_mul(3) else {
        return false;
    };
    if (n_he & 1) != 0 || nv >= (1usize << 31) || tris.len() >= (1usize << 29) {
        return false;
    }
    let max_edges = n_he / 2;
    if head.len() < nv {
        head.resize(nv, u32::MAX);
    }
    if edges.len() < max_edges {
        edges.resize(max_edges, [0; 3]);
    }
    twin_he.clear();
    twin_he.reserve(n_he);
    let mut matched = 0usize;
    let mut n_edges = 0usize;
    let head_s = &mut head[..nv];
    let edges_s = &mut edges[..max_edges];
    let twin_s = &mut twin_he.spare_capacity_mut()[..n_he];
    for (ti, t) in tris.iter().enumerate() {
        let [v0, v1, v2] = t.v;
        let base = ti * 3;
        let ti_shift = (ti as u32) << 2;
        for (k, (u, v)) in [(0usize, (v0, v1)), (1, (v1, v2)), (2, (v2, v0))] {
            let (lo, key) = if u < v {
                (u as usize, v << 1)
            } else {
                (v as usize, (u << 1) | 1)
            };
            let h = base + k;
            let packed_h = ti_shift | (k as u32);
            let mut cur = head_s[lo];
            let mut paired = false;
            while cur != u32::MAX {
                let e = edges_s[cur as usize];
                let diff = e[0] ^ key;
                if diff <= 1 {
                    if diff == 0 {
                        return false;
                    }
                    let orig_p = e[2];
                    // If the twin was already paired, `(u, v)` is a duplicate directed half-edge.
                    if (orig_p & HALF_EDGE_PAIRED_BIT) != 0 {
                        return false;
                    }
                    edges_s[cur as usize][2] = orig_p | HALF_EDGE_PAIRED_BIT;
                    let orig_h = unpack_he_idx(orig_p);
                    twin_s[h].write(orig_p);
                    twin_s[orig_h].write(packed_h);
                    matched += 1;
                    paired = true;
                    break;
                }
                cur = e[1];
            }
            if !paired {
                // A closed manifold mesh has at most `n_he / 2` unique undirected edges.
                if n_edges == max_edges {
                    return false;
                }
                let prev = head_s[lo];
                edges_s[n_edges] = [key, prev, packed_h];
                head_s[lo] = n_edges as u32;
                n_edges += 1;
            }
        }
    }
    #[cfg(test)]
    edges.truncate(n_edges);
    if matched == max_edges {
        // SAFETY: Each of the `max_edges = n_he / 2` matches writes two distinct never-before-
        // paired half-edge indices (`h` strictly increasing and `orig_h < h` marked with
        // `HALF_EDGE_PAIRED_BIT`), so every slot in `0..n_he` was initialized exactly once.
        unsafe { twin_he.set_len(n_he) };
        true
    } else {
        false
    }
}

#[inline]
fn in_surface_band(s: &AnalyticSurface, p: Vec3, in_tol: f64, out_tol: f64) -> bool {
    match *s {
        AnalyticSurface::Plane { origin, normal, .. } => {
            let d = (p - origin).dot(normal);
            d >= -in_tol && d <= out_tol
        }
        AnalyticSurface::Sphere { center, radius, .. } => {
            let d_sq = (p - center).len_sq();
            let r_lo = (radius - in_tol).max(0.0);
            let r_hi = radius + out_tol;
            let lo_sq = r_lo * r_lo;
            let hi_sq = r_hi * r_hi;
            if d_sq >= lo_sq * (1.0 + 1e-12) && d_sq <= hi_sq * (1.0 - 1e-12) {
                return true;
            }
            if d_sq < lo_sq * (1.0 - 1e-12) || d_sq > hi_sq * (1.0 + 1e-12) {
                return false;
            }
            let d = d_sq.sqrt() - radius;
            d >= -in_tol && d <= out_tol
        }
        AnalyticSurface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } => {
            let v = p - origin;
            let radial_sq = (v - axis * v.dot(axis)).len_sq();
            let r_lo = (radius - in_tol).max(0.0);
            let r_hi = radius + out_tol;
            let lo_sq = r_lo * r_lo;
            let hi_sq = r_hi * r_hi;
            if radial_sq >= lo_sq * (1.0 + 1e-12) && radial_sq <= hi_sq * (1.0 - 1e-12) {
                return true;
            }
            if radial_sq < lo_sq * (1.0 - 1e-12) || radial_sq > hi_sq * (1.0 + 1e-12) {
                return false;
            }
            let d = radial_sq.sqrt() - radius;
            d >= -in_tol && d <= out_tol
        }
        _ => {
            let d = s.signed_distance(p);
            d >= -in_tol && d <= out_tol
        }
    }
}

/// Check `(cross / |cross|).dot(s.oriented_normal(centroid, same_sense)) > 0.65` using a
/// sqrt-free conservative fast path (`0.65^2 = 0.4225`, safe accept `> 0.43`, safe reject `< 0.415`)
/// with exact fallback near the boundary.
#[inline]
fn tri_normal_aligned(
    s: &AnalyticSurface,
    same_sense: bool,
    cross: Vec3,
    cl_sq: f64,
    pa: Vec3,
    pb: Vec3,
    pc: Vec3,
) -> bool {
    match *s {
        AnalyticSurface::Plane { normal, .. } => {
            let raw = cross.dot(normal);
            let s_dot = if same_sense { raw } else { -raw };
            if s_dot <= 0.0 {
                return false;
            }
            let sq = s_dot * s_dot;
            if sq > 0.43 * cl_sq {
                return true;
            }
            if sq < 0.415 * cl_sq {
                return false;
            }
            s_dot / cl_sq.sqrt() > 0.65
        }
        AnalyticSurface::Sphere { center, .. } => {
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let u = centroid - center;
            let u_sq = u.len_sq();
            if u_sq > 1e-24 {
                let raw = cross.dot(u);
                let s_dot = if same_sense { raw } else { -raw };
                if s_dot <= 0.0 {
                    return false;
                }
                let sq = s_dot * s_dot;
                let prod = cl_sq * u_sq;
                if sq > 0.43 * prod {
                    return true;
                }
                if sq < 0.415 * prod {
                    return false;
                }
            }
            let n_tri = cross / cl_sq.sqrt();
            n_tri.dot(s.oriented_normal(centroid, same_sense)) > 0.65
        }
        AnalyticSurface::Cylinder { origin, axis, .. } => {
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let d = centroid - origin;
            let u = d - axis * d.dot(axis);
            let u_sq = u.len_sq();
            if u_sq > 1e-24 {
                let raw = cross.dot(u);
                let s_dot = if same_sense { raw } else { -raw };
                if s_dot <= 0.0 {
                    return false;
                }
                let sq = s_dot * s_dot;
                let prod = cl_sq * u_sq;
                if sq > 0.43 * prod {
                    return true;
                }
                if sq < 0.415 * prod {
                    return false;
                }
            }
            let n_tri = cross / cl_sq.sqrt();
            n_tri.dot(s.oriented_normal(centroid, same_sense)) > 0.65
        }
        _ => {
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let n_tri = cross / cl_sq.sqrt();
            n_tri.dot(s.oriented_normal(centroid, same_sense)) > 0.65
        }
    }
}

#[inline]
fn insert_sorted_pair_u32(v: &mut SmallVec<[u32; 4]>, a: u32, b: u32) {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let len = v.len();
    if len == 0 {
        v.push(lo);
        v.push(hi);
        return;
    }
    if len == 2 && v[0] == lo && v[1] == hi {
        return;
    }
    insert_sorted_u32(v, lo);
    insert_sorted_u32(v, hi);
}

#[inline]
fn insert_sorted_u32(v: &mut SmallVec<[u32; 4]>, x: u32) {
    let mut i = 0usize;
    while i < v.len() {
        let cur = v[i];
        if cur == x {
            return;
        }
        if cur > x {
            v.insert(i, x);
            return;
        }
        i += 1;
    }
    v.push(x);
}

/// Lift a single-shell, positive-volume mesh directly without calling `connected_face_groups`
/// or `StepShell::new` first. Returns `None` without mutating `out` or `next_id` if the mesh
/// has degenerate/skipped faces, multiple shells, non-positive volume, or cannot be lifted,
/// allowing callers to fall back to the full multi-shell / faceted path.
pub(crate) fn append_single_analytic_step_solid(
    mesh: &PolyMesh,
    solid_name: &str,
    out: &mut String,
    next_id: &mut usize,
) -> Option<StepSolidInfo> {
    append_analytic_step_solid_inner(mesh, solid_name, out, next_id, true)
}

/// Lift a pre-validated single positive-volume shell into an analytic B-Rep STEP solid.
/// Returns `None` without mutating `out` or `next_id` if the mesh has no analytic surfaces,
/// is non-manifold/open, or fails geometric lifting verification.
pub(crate) fn append_analytic_step_solid(
    mesh: &PolyMesh,
    solid_name: &str,
    out: &mut String,
    next_id: &mut usize,
) -> Option<StepSolidInfo> {
    append_analytic_step_solid_inner(mesh, solid_name, out, next_id, false)
}

fn append_analytic_step_solid_inner(
    mesh: &PolyMesh,
    solid_name: &str,
    out: &mut String,
    next_id: &mut usize,
    require_single_positive: bool,
) -> Option<StepSolidInfo> {
    if mesh.verts.is_empty()
        || mesh.verts.len() > u32::MAX as usize
        || mesh.faces.is_empty()
        || mesh.surfaces.is_empty()
        || !mesh.faces.iter().any(|f| f.surface.is_some())
    {
        return None;
    }

    let bb = mesh.aabb();
    if !bb.is_valid() {
        return None;
    }
    let char_len = bb.size().len().max(1.0);
    let merge_tol = 1e-6 * char_len;

    STEP_SCRATCH.with(|cell| {
        let mut guard = StepScratchGuard::new(cell.borrow_mut());

        // 1. Canonicalize equivalent oriented surfaces (merges coplanar planes & coincident quadrics
        //    from distinct CSG operands into single B-Rep faces), reusing `StepScratch`.
        let StepScratch {
            tris,
            band_mask,
            canon_map,
            canon_surfs,
            surf_tols,
            ..
        } = &mut *guard.scratch;
    canon_surfs.clear();
    surf_tols.clear();
    canon_map.clear();
    canon_map.resize(mesh.surfaces.len() * 2, None);
    let (mut canon_planes, mut canon_quadrics): (SmallVec<[u32; 32]>, SmallVec<[u32; 32]>) =
        (SmallVec::new(), SmallVec::new());
    let mut canonicalize = |sr: SurfaceRef,
                            canon_surfs: &mut Vec<AnalyticSurface>,
                            surf_tols: &mut Vec<(f64, f64)>|
     -> Option<SurfaceRef> {
        let slot = (sr.id as usize) * 2 + usize::from(sr.same_sense);
        if let Some(mapped) = canon_map.get(slot).copied().flatten() {
            return Some(mapped);
        }
        let s = *mesh.surfaces.get(sr.id as usize)?;
        if !s.is_valid() {
            return None;
        }
        // A plane only ever matches a plane and a quadric a quadric, so search one list.
        let is_plane = matches!(s, AnalyticSurface::Plane { .. });
        let same_kind = if is_plane {
            &mut canon_planes
        } else {
            &mut canon_quadrics
        };
        let found = same_kind.iter().copied().find(|&idx| {
            let existing = &canon_surfs[idx as usize];
            if is_plane {
                existing.same_oriented_plane(true, &s, sr.same_sense, merge_tol)
            } else {
                existing.same_oriented_quadric(true, &s, true, merge_tol)
            }
        });
        if let Some(idx) = found {
            let mapped = SurfaceRef::new(idx, is_plane || sr.same_sense);
            canon_map[slot] = Some(mapped);
            return Some(mapped);
        }
        // Normalize Plane so stored normal matches its effective outward orientation (`same_sense = true`).
        let (stored, sense) = match s {
            AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } if !sr.same_sense => {
                let n = -normal;
                (
                    AnalyticSurface::Plane {
                        origin,
                        normal: n,
                        ref_dir: ortho_ref_dir(n, Some(ref_dir)),
                    },
                    true,
                )
            }
            _ => (s, sr.same_sense),
        };
        let new_id = canon_surfs.len() as u32;
        same_kind.push(new_id);
        surf_tols.push(surface_validation_tol(&stored, char_len));
        canon_surfs.push(stored);
        let mapped = SurfaceRef::new(new_id, sense);
        canon_map[slot] = Some(mapped);
        Some(mapped)
    };

    // 2. Canonicalize surfaces inline, triangulate, and validate every triangle against its tagged
    //    AnalyticSurface in a single pass. `band_mask` caches vertex band-tests for canonical
    //    surfaces `sid < 64` regardless of raw `mesh.surfaces.len()`.
    tris.clear();
    tris.reserve(mesh.faces.len() * 2);
    let mut any_valid_analytic = false;
    let mut skipped_any = false;
    let mut skipped_face = false;
    let vol_origin = mesh
        .faces
        .iter()
        .find_map(|f| f.verts.first())
        .map_or(Vec3::ZERO, |&vi| mesh.verts[vi]);
    let mut signed_vol6 = 0.0f64;
    band_mask.clear();
    band_mask.resize(mesh.verts.len(), (0u64, 0u64));
    let mut push_tri_with_cross = |a: usize,
                                   b: usize,
                                   c: usize,
                                   pa: Vec3,
                                   pb: Vec3,
                                   pc: Vec3,
                                   cross: Vec3,
                                   canon_sr: Option<SurfaceRef>,
                                   mat_id: u16,
                                   split_id: u32,
                                   canon_surfs: &[AnalyticSurface],
                                   surf_tols: &[(f64, f64)]| {
        if a == b || b == c || c == a {
            skipped_any = true;
            return;
        }
        let cl_sq = cross.len_sq();
        if !cl_sq.is_finite() || cl_sq <= 1e-48 {
            skipped_any = true;
            return;
        }
        if require_single_positive {
            signed_vol6 += (pa - vol_origin).dot(cross);
        }
        let validated = canon_sr.filter(|sr| {
            let sid = sr.id as usize;
            let s = &canon_surfs[sid];
            let (in_tol, out_tol) = surf_tols[sid];
            let d_ok = if sid < 64 {
                let bit = 1u64 << sid;
                let mut check_v = |vi: usize, p: Vec3| -> bool {
                    let entry = &mut band_mask[vi];
                    if (entry.0 & bit) != 0 {
                        return true;
                    }
                    if (entry.1 & bit) != 0 {
                        return false;
                    }
                    let ok = in_surface_band(s, p, in_tol, out_tol);
                    if ok {
                        entry.0 |= bit;
                    } else {
                        entry.1 |= bit;
                    }
                    ok
                };
                check_v(a, pa) && check_v(b, pb) && check_v(c, pc)
            } else {
                in_surface_band(s, pa, in_tol, out_tol)
                    && in_surface_band(s, pb, in_tol, out_tol)
                    && in_surface_band(s, pc, in_tol, out_tol)
            };
            d_ok && tri_normal_aligned(s, sr.same_sense, cross, cl_sq, pa, pb, pc)
        });
        if validated.is_some() {
            any_valid_analytic = true;
        }
        tris.push(WorkTri {
            v: [a as u32, b as u32, c as u32],
            surf: validated,
            mat_id,
            split_id,
        });
    };
    for (fi, face) in mesh.faces.iter().enumerate() {
        let canon_sr = face
            .surface
            .and_then(|sr| canonicalize(sr, canon_surfs, surf_tols));
        let split_id = if face.has_tag("imprint") || face.has_tag("imprint_split") {
            face.surface.map_or(0, |sr| sr.id + 1)
        } else {
            0
        };
        let fv = &face.verts;
        let len = fv.len();
        let mat_id = face.mat_id;
        if len == 3 {
            let (a, b, c) = (fv[0], fv[1], fv[2]);
            let (pa, pb, pc) = (mesh.verts[a], mesh.verts[b], mesh.verts[c]);
            let cross = (pb - pa).cross(pc - pa);
            push_tri_with_cross(
                a,
                b,
                c,
                pa,
                pb,
                pc,
                cross,
                canon_sr,
                mat_id,
                split_id,
                canon_surfs,
                surf_tols,
            );
        } else if len == 4 {
            let (i0, i1, i2, i3) = (fv[0], fv[1], fv[2], fv[3]);
            let v0 = mesh.verts[i0];
            let v1 = mesh.verts[i1];
            let v2 = mesh.verts[i2];
            let v3 = mesh.verts[i3];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            let c012 = e1.cross(e2);
            let c023 = e2.cross(e3);
            let n_approx = c012 + c023;
            let n_sq = n_approx.len_sq();
            let c130 = e1.cross(e3);
            let d0 = c012.dot(n_approx);
            let d1 = n_sq - d0;
            let d3 = c130.dot(n_approx);
            let d2 = n_sq - d3;
            let eps = 1e-12 * n_sq;
            let (split02_ok, split13_ok) = if n_sq > 1e-24
                && d0.abs() > eps
                && d1.abs() > eps
                && d2.abs() > eps
                && d3.abs() > eps
            {
                (d0 >= 0.0 && d1 >= 0.0, d2 >= 0.0 && d3 >= 0.0)
            } else {
                let normal = mesh.face_normal(fi);
                let c123 = (v2 - v1).cross(v3 - v1);
                (
                    c012.dot(normal) >= 0.0 && c023.dot(normal) >= 0.0,
                    c123.dot(normal) >= 0.0 && c130.dot(normal) >= 0.0,
                )
            };
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => e2.len_sq() <= (e1 - e3).len_sq(),
            };
            if use_02 {
                push_tri_with_cross(
                    i0,
                    i1,
                    i2,
                    v0,
                    v1,
                    v2,
                    c012,
                    canon_sr,
                    mat_id,
                    split_id,
                    canon_surfs,
                    surf_tols,
                );
                push_tri_with_cross(
                    i0,
                    i2,
                    i3,
                    v0,
                    v2,
                    v3,
                    c023,
                    canon_sr,
                    mat_id,
                    split_id,
                    canon_surfs,
                    surf_tols,
                );
            } else {
                let c123 = n_approx - c130;
                push_tri_with_cross(
                    i1,
                    i2,
                    i3,
                    v1,
                    v2,
                    v3,
                    c123,
                    canon_sr,
                    mat_id,
                    split_id,
                    canon_surfs,
                    surf_tols,
                );
                push_tri_with_cross(
                    i1,
                    i3,
                    i0,
                    v1,
                    v3,
                    v0,
                    c130,
                    canon_sr,
                    mat_id,
                    split_id,
                    canon_surfs,
                    surf_tols,
                );
            }
        } else if len > 4 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let (pa, pb, pc) = (mesh.verts[a], mesh.verts[b], mesh.verts[c]);
                let cross = (pb - pa).cross(pc - pa);
                push_tri_with_cross(
                    a,
                    b,
                    c,
                    pa,
                    pb,
                    pc,
                    cross,
                    canon_sr,
                    mat_id,
                    split_id,
                    canon_surfs,
                    surf_tols,
                );
            }
        } else {
            skipped_face = true;
        }
    }
    drop(push_tri_with_cross);
    if !any_valid_analytic
        || tris.len() < 4
        || (require_single_positive && (skipped_any || skipped_face || signed_vol6 <= 0.0))
    {
        return None;
    }

    // 3. Build manifold half-edge table: every directed edge `(u, v)` must appear once with a
    //    unique opposite twin `(v, u)`. Non-manifold/open meshes fall back to faceted STEP.
    let nv = mesh.verts.len();
    guard.dirty_head_len = nv;
    let StepScratch {
        tris,
        head,
        edges,
        twin_he,
        tri_region,
        region_tris,
        chain_verts,
        loop_pts,
        stage,
        boundary_hes,
        bhe_sorted,
        bhe_counts,
        vert_regions,
        vert_undir_deg,
        vert_nbrs,
        is_brep_vert,
        brep_verts,
        visited_he,
        he_map,
        he_map_touched,
        snapped_verts,
        vert_step_ids,
        edge_poly,
        edge_use_counts,
        canon_surfs,
        regions,
        reg_dir_chains,
        brep_edges,
        reg_oriented_chains,
        canon_surf_step_id,
        face_ids,
        loops_buf,
        bound_ids,
        oe_ids,
        ..
    } = &mut *guard.scratch;
    if !build_half_edges_into(nv, tris, head, edges, twin_he) {
        return None;
    }
    let half_edge_tri = HalfEdgeView {
        #[cfg(test)]
        head: &head[..nv],
        #[cfg(test)]
        edges: &edges[..],
        twin_he: &twin_he[..],
    };

    // 4. Cluster connected manifold triangles sharing the same validated `SurfaceRef` into
    //    B-Rep face regions stored in flat `region_tris`, while fusing single-shell connectivity
    //    verification via a tiny region-level DSU (eliminating a separate second full-mesh BFS).
    tri_region.clear();
    tri_region.resize(tris.len(), u32::MAX);
    region_tris.clear();
    region_tris.reserve(tris.len());
    regions.clear();
    let mut reg_parent: SmallVec<[u32; 64]> = SmallVec::new();
    let mut reg_components = 0usize;
    for start in 0..tris.len() {
        if tri_region[start] != u32::MAX {
            continue;
        }
        let reg_id = regions.len() as u32;
        if require_single_positive {
            reg_parent.push(reg_id);
            reg_components += 1;
        }
        let surf = tris[start].surf;
        let split_id = tris[start].split_id;
        let tri_start = region_tris.len() as u32;
        if surf.is_none() {
            tri_region[start] = reg_id;
            if require_single_positive {
                for k in 0..3 {
                    let nbr_reg = tri_region[half_edge_tri.twin_of(start, k)];
                    if nbr_reg != u32::MAX && nbr_reg != reg_id {
                        let ra = crate::invariants::dsu_find(&mut reg_parent, reg_id);
                        let rb = crate::invariants::dsu_find(&mut reg_parent, nbr_reg);
                        if ra != rb {
                            reg_parent[rb as usize] = ra;
                            reg_components -= 1;
                        }
                    }
                }
            }
            region_tris.push(start);
            regions.push(BRepRegion {
                surf: None,
                tri_start,
                tri_len: 1,
            });
            continue;
        }
        tri_region[start] = reg_id;
        // Use `region_tris` itself as the flat BFS queue (exact FIFO order, zero `VecDeque` traffic).
        let mut q_cur = region_tris.len();
        region_tris.push(start);
        while q_cur < region_tris.len() {
            let ti = region_tris[q_cur];
            q_cur += 1;
            for k in 0..3 {
                let nbr = half_edge_tri.twin_of(ti, k);
                let nbr_reg = tri_region[nbr];
                if nbr_reg == u32::MAX {
                    if tris[nbr].surf == surf && tris[nbr].split_id == split_id {
                        tri_region[nbr] = reg_id;
                        region_tris.push(nbr);
                    }
                } else if require_single_positive && nbr_reg != reg_id {
                    let ra = crate::invariants::dsu_find(&mut reg_parent, reg_id);
                    let rb = crate::invariants::dsu_find(&mut reg_parent, nbr_reg);
                    if ra != rb {
                        reg_parent[rb as usize] = ra;
                        reg_components -= 1;
                    }
                }
            }
        }
        let tri_len = (region_tris.len() as u32) - tri_start;
        regions.push(BRepRegion {
            surf,
            tri_start,
            tri_len,
        });
    }

    if require_single_positive && reg_components != 1 {
        return None;
    }

    // Special case: closed periodic solid with zero boundary edges (complete Sphere or Torus).
    // These emitters are infallible once matched, so emit directly into `out` without a 4 KB staging buffer.
    if regions.len() == 1 {
        if let Some(sr) = regions[0].surf {
            let default_mat = mesh.faces[0].mat_id;
            match canon_surfs[sr.id as usize] {
                AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                } => {
                    let mut w = StepWriter { out, next_id };
                    return Some(emit_full_sphere_solid(
                        &mut w,
                        solid_name,
                        center,
                        axis,
                        ref_dir,
                        radius,
                        sr.same_sense,
                        default_mat,
                    ));
                }
                AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                } => {
                    let mut w = StepWriter { out, next_id };
                    return Some(emit_full_torus_solid(
                        &mut w,
                        solid_name,
                        center,
                        axis,
                        ref_dir,
                        major_radius,
                        minor_radius,
                        sr.same_sense,
                        default_mat,
                    ));
                }
                _ => {}
            }
        }
        return None;
    }

    // Reuse thread-local staging string so any abort leaves caller's `out` and `next_id` untouched.
    guard.dirty_vr_len = nv;
    let stage_cap = regions.len() * 1400 + 2048;
    stage.clear();
    if stage.capacity() < stage_cap {
        stage.reserve(stage_cap - stage.capacity());
    }
    let mut stage_id = *next_id;

    // 5. Extract all B-Rep boundary half-edges `(u -> v)` where `reg_left != reg_right`.
    //    Use flat reusable scratch arrays and O(V + B) counting-bucket sort on `e.u` + tiny
    //    per-bucket sort on `e.v` to match exact deterministic `(u, v)` order.
    boundary_hes.clear();
    if vert_regions.len() < nv {
        vert_regions.resize_with(nv, SmallVec::new);
    }
    vert_undir_deg.clear();
    vert_undir_deg.resize(nv, 0);
    vert_nbrs.clear();
    vert_nbrs.resize(nv, [u32::MAX; 2]);
    bhe_counts.clear();
    bhe_counts.resize(nv, 0);

    for (ti_l, t) in tris.iter().enumerate() {
        let rl32 = tri_region[ti_l];
        let base = ti_l * 3;
        let rr0 = tri_region[half_edge_tri.twin_of(ti_l, 0)];
        let rr1 = tri_region[half_edge_tri.twin_of(ti_l, 1)];
        let rr2 = tri_region[half_edge_tri.twin_of(ti_l, 2)];
        if rl32 == rr0 && rl32 == rr1 && rl32 == rr2 {
            continue;
        }
        let [v0, v1, v2] = t.v;
        for (k, u32_u, u32_v, rr32) in [
            (0usize, v0, v1, rr0),
            (1, v1, v2, rr1),
            (2, v2, v0, rr2),
        ] {
            if rl32 != rr32 {
                let u = u32_u as usize;
                let v = u32_v as usize;
                boundary_hes.push(BoundaryHe {
                    u: u32_u,
                    v: u32_v,
                    rl: rl32,
                    rr: rr32,
                    h: (base + k) as u32,
                });
                bhe_counts[u] += 1;
                // Each twin half-edge `(v -> u)` is also visited in this loop, so updating only `u`
                // records every incident region on both endpoints with half the insertions.
                insert_sorted_pair_u32(&mut vert_regions[u], rl32, rr32);
                if u32_u < u32_v {
                    vert_undir_deg[u] += 1;
                    vert_undir_deg[v] += 1;
                }
                let nbr = &mut vert_nbrs[u];
                if nbr[0] == u32::MAX {
                    nbr[0] = u32_v;
                } else if nbr[0] != u32_v && nbr[1] == u32::MAX {
                    nbr[1] = u32_v;
                }
            }
        }
    }
    if boundary_hes.is_empty() {
        return None;
    }
    // O(V + B) counting-bucket sort on `u` + per-bucket insertion sort on `v` (each bucket
    // typically has len 1..2 because manifold boundary vertices have degree 2).
    let mut bhe_acc = 0u32;
    for slot in &mut bhe_counts[..nv] {
        let cnt = *slot;
        *slot = bhe_acc;
        bhe_acc += cnt;
    }
    let n_bhe = boundary_hes.len();
    bhe_sorted.clear();
    bhe_sorted.reserve(n_bhe);
    {
        let spare = bhe_sorted.spare_capacity_mut();
        for &e in boundary_hes.iter() {
            let pos = bhe_counts[e.u as usize] as usize;
            bhe_counts[e.u as usize] = (pos + 1) as u32;
            spare[pos].write(e);
        }
    }
    // SAFETY: `bhe_counts` prefix sums partition `0..n_bhe` across `e.u`, so each slot is
    // written exactly once by the scatter loop above.
    unsafe { bhe_sorted.set_len(n_bhe) };
    let mut b_start = 0usize;
    for &b_end_u32 in &bhe_counts[..nv] {
        let b_end = b_end_u32 as usize;
        if b_end - b_start > 1 {
            let bucket = &mut bhe_sorted[b_start..b_end];
            if bucket.len() <= 16 {
                for idx in 1..bucket.len() {
                    let cur = bucket[idx];
                    let mut j = idx;
                    while j > 0 && bucket[j - 1].v > cur.v {
                        bucket[j] = bucket[j - 1];
                        j -= 1;
                    }
                    bucket[j] = cur;
                }
            } else {
                bucket.sort_unstable_by_key(|e| e.v);
            }
        }
        b_start = b_end;
    }
    let boundary_hes = &bhe_sorted[..];

    // 6. Identify true B-Rep topological corner vertices:
    //    - incident to >= 3 distinct regions, OR
    //    - undirected boundary degree != 2 (pinch / saddle vertex), OR
    //    - sharp tangent kink (> ~45 deg) between the two incident boundary chords.
    is_brep_vert.clear();
    is_brep_vert.resize(nv, false);
    brep_verts.clear();
    for vi in 0..nv {
        let deg = vert_undir_deg[vi];
        if deg == 0 {
            continue;
        }
        if vert_regions[vi].len() >= 3 || deg != 2 {
            is_brep_vert[vi] = true;
            brep_verts.push(vi as u32);
            continue;
        }
        // Check turning angle across degree-2 boundary vertex (symmetric in `(nbr[0], nbr[1])`)
        // using squared-dot guard to skip two `sqrt` + division normalizations on clear cases.
        let nbr = vert_nbrs[vi];
        if nbr[0] != u32::MAX && nbr[1] != u32::MAX {
            let p_vi = mesh.verts[vi];
            let v0 = p_vi - mesh.verts[nbr[0] as usize];
            let v1 = mesh.verts[nbr[1] as usize] - p_vi;
            let l0_sq = v0.len_sq();
            let l1_sq = v1.len_sq();
            let sharp = if l0_sq > 1e-30 && l1_sq > 1e-30 {
                let dot = v0.dot(v1);
                if dot <= 0.0 {
                    true
                } else {
                    let dot_sq = dot * dot;
                    let prod = l0_sq * l1_sq;
                    dot_sq < 0.4899 * prod
                        || (dot_sq <= 0.4901 * prod
                            && (v0 / l0_sq.sqrt()).dot(v1 / l1_sq.sqrt()) < 0.70)
                }
            } else {
                let d0 = v0.normalized();
                let d1 = v1.normalized();
                d0.dot(d1) < 0.70
            };
            if sharp {
                is_brep_vert[vi] = true;
                brep_verts.push(vi as u32);
            }
        }
    }

    // 7. Trace maximal directed boundary chains for every region into flat `chain_verts`,
    //    preserving exact manifold loop ordering around pinch vertices via O(1) twin-half-edge
    //    triangle-fan stepping with zero per-chain heap allocations.
    let n_reg = regions.len();
    guard.dirty_reg_len = n_reg;
    visited_he.clear();
    visited_he.resize(tris.len() * 3, false);
    chain_verts.clear();
    chain_verts.reserve(boundary_hes.len() + n_reg * 4);
    if reg_dir_chains.len() < n_reg {
        reg_dir_chains.resize_with(n_reg, SmallVec::new);
    }

    // 7a. First trace all open chains starting from B-Rep corner vertices.
    for bhe in boundary_hes {
        let u0 = bhe.u as usize;
        let h0 = bhe.h as usize;
        if !is_brep_vert[u0] || visited_he[h0] {
            continue;
        }
        let v0 = bhe.v as usize;
        let rl = bhe.rl as usize;
        let rr = bhe.rr as usize;
        let v_start = chain_verts.len() as u32;
        chain_verts.push(u0);
        chain_verts.push(v0);
        visited_he[h0] = true;
        let mut curr = v0;
        let mut curr_h = h0;
        let mut curr_ti = (h0 as u32 / 3) as usize;
        let mut curr_k = h0 - curr_ti * 3;
        let mut is_closed = false;
        while !is_brep_vert[curr] {
            let (next, next_ti, next_k, twin_ti) =
                trace_fan_next_he_tik(tris, &half_edge_tri, tri_region, rl as u32, curr_ti, curr_k)?;
            let next_h = next_ti * 3 + next_k;
            if tri_region[twin_ti] != rr as u32 || visited_he[next_h] {
                return None;
            }
            visited_he[next_h] = true;
            chain_verts.push(next);
            curr = next;
            curr_h = next_h;
            curr_ti = next_ti;
            curr_k = next_k;
            if curr == u0 {
                is_closed = true;
                break;
            }
        }
        if curr == u0 {
            is_closed = true;
        }
        let v_len = (chain_verts.len() as u32) - v_start;
        reg_dir_chains[rl].push(DirChain {
            v_start,
            v_len,
            first_he: h0 as u32,
            last_he: curr_h as u32,
            is_closed,
            reg_left: rl as u32,
            reg_right: rr as u32,
        });
    }

    // 7b. Next trace any remaining closed loops with zero B-Rep corner vertices (e.g., full 360°
    //     cylinder cap circles, through-hole circles, or closed cross-drill SSI loops), tracking
    //     the minimum vertex index on the fly and rotating in-place inside `chain_verts`.
    let mut brep_verts_unsorted = false;
    for bhe in boundary_hes {
        let h0 = bhe.h as usize;
        if visited_he[h0] {
            continue;
        }
        let u0 = bhe.u as usize;
        let v0 = bhe.v as usize;
        let rl = bhe.rl as usize;
        let rr = bhe.rr as usize;
        let v_start = chain_verts.len();
        chain_verts.push(u0);
        chain_verts.push(v0);
        visited_he[h0] = true;
        let mut curr = v0;
        let mut curr_h = h0;
        let mut curr_ti = (h0 as u32 / 3) as usize;
        let mut curr_k = h0 - curr_ti * 3;
        let mut min_vi = u0;
        let mut min_pos = 0usize;
        let mut first_he = h0 as u32;
        let mut last_he = 0u32;
        while curr != u0 {
            let (next, next_ti, next_k, twin_ti) =
                trace_fan_next_he_tik(tris, &half_edge_tri, tri_region, rl as u32, curr_ti, curr_k)?;
            let next_h = next_ti * 3 + next_k;
            if tri_region[twin_ti] != rr as u32 || visited_he[next_h] {
                return None;
            }
            visited_he[next_h] = true;
            if curr < min_vi {
                min_vi = curr;
                min_pos = chain_verts.len() - v_start - 1;
                first_he = next_h as u32;
                last_he = curr_h as u32;
            }
            if next != u0 {
                chain_verts.push(next);
            }
            curr = next;
            curr_h = next_h;
            curr_ti = next_ti;
            curr_k = next_k;
        }
        if min_pos == 0 {
            last_he = curr_h as u32;
        }
        // Canonicalize closed loop start to its minimum mesh vertex index so twin loops on
        // `rl` and `rr` share the exact same single `VERTEX_POINT`!
        chain_verts[v_start..].rotate_left(min_pos);
        chain_verts.push(min_vi);
        if !is_brep_vert[min_vi] {
            is_brep_vert[min_vi] = true;
            brep_verts.push(min_vi as u32);
            brep_verts_unsorted = true;
        }
        let v_len = (chain_verts.len() - v_start) as u32;
        reg_dir_chains[rl].push(DirChain {
            v_start: v_start as u32,
            v_len,
            first_he,
            last_he,
            is_closed: true,
            reg_left: rl as u32,
            reg_right: rr as u32,
        });
    }

    // 8. Deduplicate directed chains into canonical undirected B-Rep edges shared by twin regions.
    //    Key a directed chain directly by its `first_he` index in flat scratch `he_map` and match
    //    against its exact reverse twin `twin_he_of(last_he)` in O(1) without SipHash.
    let n_he = tris.len() * 3;
    if he_map.len() < n_he {
        he_map.resize(n_he, u32::MAX);
    }
    brep_edges.clear();
    if reg_oriented_chains.len() < n_reg {
        reg_oriented_chains.resize_with(n_reg, SmallVec::new);
    }

    for rl in 0..n_reg {
        for ch in &reg_dir_chains[rl] {
            if ch.v_len < 2 {
                return None;
            }
            let ch_verts = &chain_verts[ch.v_start as usize..(ch.v_start + ch.v_len) as usize];
            let first_h = ch.first_he as usize;
            let rev_first_h = half_edge_tri.twin_he_of(ch.last_he as usize);
            let existing = he_map[rev_first_h];
            let (e_idx, same_sense) = if existing != u32::MAX {
                let idx = existing as usize;
                // Verify twin matches exact reversed vertex sequence.
                let edge_ref = &brep_edges[idx];
                let canonical =
                    &chain_verts[edge_ref.v_start as usize..(edge_ref.v_start + edge_ref.v_len) as usize];
                if canonical.len() != ch_verts.len()
                    || !canonical
                        .iter()
                        .rev()
                        .zip(ch_verts.iter())
                        .all(|(a, b)| a == b)
                {
                    return None;
                }
                if he_map[first_h] == u32::MAX {
                    he_map_touched.push(ch.first_he);
                }
                he_map[first_h] = idx as u32;
                (idx, false)
            } else {
                let idx = brep_edges.len();
                brep_edges.push(BRepEdge {
                    v_start: ch.v_start,
                    v_len: ch.v_len,
                    is_closed: ch.is_closed,
                    reg_a: ch.reg_left as usize,
                    reg_b: ch.reg_right as usize,
                    step_edge_curve_id: 0,
                    is_line: false,
                });
                if he_map[first_h] == u32::MAX {
                    he_map_touched.push(ch.first_he);
                }
                he_map[first_h] = idx as u32;
                (idx, true)
            };
            let v_start = ch_verts[0];
            let v_end = ch_verts[ch_verts.len() - 1];
            reg_oriented_chains[rl].push((e_idx, same_sense, v_start, v_end));
        }
    }
    // Reset `he_map` to all-`u32::MAX` so `assemble_region_loops` can reuse it directly.
    for &idx in he_map_touched.iter() {
        he_map[idx as usize] = u32::MAX;
    }
    he_map_touched.clear();

    // Verify every single B-Rep edge has exact twin usage (1 `.T.` + 1 `.F.`).
    edge_use_counts.clear();
    edge_use_counts.resize(brep_edges.len(), (0u8, 0u8));
    for chains in &reg_oriented_chains[..n_reg] {
        for &(e_idx, ss, _, _) in chains {
            if ss {
                edge_use_counts[e_idx].0 += 1;
            } else {
                edge_use_counts[e_idx].1 += 1;
            }
        }
    }
    if edge_use_counts.iter().any(|&(t, f)| t != 1 || f != 1) {
        return None;
    }

    // 9 & 10. Snap every B-Rep corner vertex onto its exact analytic surface intersection and
    //         immediately emit its STEP `VERTEX_POINT` in deterministic vertex-index order,
    //         avoiding an O(nv) full-mesh `snapped_verts` copy (interior chain vertices read
    //         `mesh.verts` directly).
    if brep_verts_unsorted {
        brep_verts.sort_unstable();
    }
    if snapped_verts.len() < nv {
        snapped_verts.resize(nv, Vec3::ZERO);
    }
    if vert_step_ids.len() < nv {
        vert_step_ids.resize(nv, (0, 0));
    }
    let mut w = StepWriter {
        out: stage,
        next_id: &mut stage_id,
    };
    let max_snap = 0.03 * char_len;
    for &vi32 in brep_verts.iter() {
        let vi = vi32 as usize;
        let seed = mesh.verts[vi];
        // If this vertex touches ANY untagged planar facet, keep its exact polyhedral position so
        // adjacent planar facets never tilt out of plane.
        let touches_untagged = vert_regions[vi]
            .iter()
            .any(|&ri| regions[ri as usize].surf.is_none());
        let p_final = if touches_untagged {
            seed
        } else {
            // Collect unique analytic surfaces incident to `vi` (in ascending `ri` order).
            let mut inc_surfs: SmallVec<[AnalyticSurface; 4]> = SmallVec::new();
            let mut seen_ids: SmallVec<[u32; 4]> = SmallVec::new();
            for &ri in &vert_regions[vi] {
                if let Some(sr) = regions[ri as usize].surf {
                    if !seen_ids.contains(&sr.id) {
                        seen_ids.push(sr.id);
                        inc_surfs.push(canon_surfs[sr.id as usize]);
                    }
                }
            }
            if inc_surfs.len() >= 3 {
                // Pick the 3 best-conditioned incident surfaces maximizing |det([g0, g1, g2])|.
                let mut best_triple: Option<(usize, usize, usize, f64)> = None;
                let k = inc_surfs.len().min(8);
                for a in 0..k {
                    let ga = inc_surfs[a].unit_normal(seed);
                    for b in (a + 1)..k {
                        let gb = inc_surfs[b].unit_normal(seed);
                        let ab = ga.cross(gb);
                        for (off, sc) in inc_surfs[(b + 1)..k].iter().enumerate() {
                            let c = b + 1 + off;
                            let det = ab.dot(sc.unit_normal(seed)).abs();
                            if best_triple.is_none_or(|bt| det > bt.3) {
                                best_triple = Some((a, b, c, det));
                            }
                        }
                    }
                }
                if let Some((ia, ib, ic, _)) = best_triple.filter(|bt| bt.3 > 1e-4) {
                    snap_3_surfaces(
                        &inc_surfs[ia],
                        &inc_surfs[ib],
                        &inc_surfs[ic],
                        seed,
                        max_snap,
                    )
                    .filter(|&p| {
                        inc_surfs
                            .iter()
                            .all(|s| s.signed_distance(p).abs() <= 1e-6 * char_len)
                    })
                    .unwrap_or(seed)
                } else {
                    project_2_surfaces(&inc_surfs[0], &inc_surfs[1], seed, max_snap)
                }
            } else if inc_surfs.len() == 2 {
                project_2_surfaces(&inc_surfs[0], &inc_surfs[1], seed, max_snap)
            } else if inc_surfs.len() == 1 {
                let proj = inc_surfs[0].project_point(seed);
                if (proj - seed).len() <= max_snap {
                    proj
                } else {
                    seed
                }
            } else {
                seed
            }
        };
        snapped_verts[vi] = p_final;
        vert_step_ids[vi] = w.vertex_point(p_final);
    }

    // 11. Emit STEP EDGE_CURVE entities for every canonical B-Rep edge (LINE / CIRCLE / ELLIPSE /
    //     C1 Hermite cubic B_SPLINE_CURVE_WITH_KNOTS).
    let curve_tol = 2e-4 * char_len;
    let region_plane = |ri: usize| -> Option<AnalyticSurface> {
        let reg = regions[ri];
        if reg.tri_len == 0 {
            return None;
        }
        let t = &tris[region_tris[reg.tri_start as usize]];
        let p0 = mesh.verts[t.v[0] as usize];
        let p1 = mesh.verts[t.v[1] as usize];
        let p2 = mesh.verts[t.v[2] as usize];
        let n = (p1 - p0).cross(p2 - p0).normalized();
        (n.len_sq() >= 0.5).then(|| AnalyticSurface::Plane {
            origin: p0,
            normal: n,
            ref_dir: ortho_ref_dir(n, Some(p1 - p0)),
        })
    };
    for edge in brep_edges.iter_mut() {
        let edge_verts = &chain_verts[edge.v_start as usize..(edge.v_start + edge.v_len) as usize];
        let v_start = edge_verts[0];
        let v_end = edge_verts[edge_verts.len() - 1];
        let (cp_start, vp_start) = vert_step_ids[v_start];
        let (_, vp_end) = vert_step_ids[v_end];
        let p_start = snapped_verts[v_start];
        let p_end = snapped_verts[v_end];
        // Guard against collapsed zero-length open edges after surface snapping (#358).
        if !edge.is_closed && (p_start - p_end).len() <= 1e-7 * char_len {
            return None;
        }

        let surf_a = regions[edge.reg_a]
            .surf
            .map(|sr| canon_surfs[sr.id as usize]);
        let surf_b = regions[edge.reg_b]
            .surf
            .map(|sr| canon_surfs[sr.id as usize]);

        // When an untagged planar facet borders a curved analytic surface, pass its exact facet
        // Plane so the seam edge lifts to an exact Plane∩Quadric CIRCLE/ELLIPSE arc (zero sagitta!).
        let eff_a = surf_a.or_else(|| surf_b.and_then(|_| region_plane(edge.reg_a)));
        let eff_b = surf_b.or_else(|| surf_a.and_then(|_| region_plane(edge.reg_b)));

        let (curve_id, is_line) = lift_edge_curve(
            &mut w,
            mesh,
            edge_verts,
            edge.is_closed,
            cp_start,
            p_start,
            p_end,
            eff_a.as_ref(),
            eff_b.as_ref(),
            surf_a.is_none() || surf_b.is_none(),
            char_len,
            curve_tol,
            edge_poly,
        )?;
        edge.is_line = is_line;
        edge.step_edge_curve_id = w.edge_curve(vp_start, vp_end, curve_id);
    }

    // 12. Emit STEP surfaces and ADVANCED_FACEs for every B-Rep region.
    canon_surf_step_id.clear();
    canon_surf_step_id.resize(canon_surfs.len(), None);
    face_ids.clear();
    let mut face_mats: Vec<(usize, u16)> = Vec::with_capacity(n_reg);

    for (ri, &region) in regions.iter().enumerate() {
        let reg_tris = &region_tris[region.tri_start as usize..(region.tri_start + region.tri_len) as usize];
        // Assemble directed B-Rep chains of `ri` into closed `EDGE_LOOP`s using exact manifold
        // triangle-fan pairing at any pinch vertex.
        if !assemble_region_loops(
            ri,
            &reg_dir_chains[ri],
            &reg_oriented_chains[ri],
            chain_verts,
            &mesh.verts,
            snapped_verts,
            is_brep_vert,
            tris,
            &half_edge_tri,
            tri_region,
            he_map,
            he_map_touched,
            loops_buf,
            loop_pts,
        ) {
            return None;
        }
        if loops_buf.is_empty() {
            return None;
        }

        // Determine surface entity and outer-bound index, rejecting degenerate/inverted snapped
        // planar faces and rotating partial cylindrical/conical ref_dir into their angular gap
        // so the periodic UV seam never cuts through an open patch (#358).
        let min_face_area = 1e-10 * char_len * char_len;
        let (surf_step_id, same_sense, outer_idx) = if let Some(sr) = region.surf {
            let base_surf = &canon_surfs[sr.id as usize];
            if let AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } = *base_surf
            {
                if !validate_snapped_plane_loops(
                    origin,
                    normal,
                    ref_dir,
                    sr.same_sense,
                    loops_buf,
                    brep_edges,
                    chain_verts,
                    snapped_verts,
                    is_brep_vert,
                    mesh,
                    min_face_area,
                ) {
                    return None;
                }
            }
            let sid = if let Some(rotated) =
                seam_free_surface_for_region(base_surf, reg_tris, tris, mesh)
            {
                w.surface(&rotated)
            } else {
                match canon_surf_step_id[sr.id as usize] {
                    Some(id) => id,
                    None => {
                        let id = w.surface(base_surf);
                        canon_surf_step_id[sr.id as usize] = Some(id);
                        id
                    }
                }
            };
            let outer_i = pick_outer_loop_index(base_surf, sr.same_sense, loops_buf, loop_pts);
            (sid, sr.same_sense, outer_i)
        } else {
            // Untagged single triangle facet -> exact PLANE using snapped vertices (#358).
            let t = &tris[reg_tris[0]];
            let v0 = t.v[0] as usize;
            let v1 = t.v[1] as usize;
            let v2 = t.v[2] as usize;
            let p0 = if is_brep_vert[v0] { snapped_verts[v0] } else { mesh.verts[v0] };
            let p1 = if is_brep_vert[v1] { snapped_verts[v1] } else { mesh.verts[v1] };
            let p2 = if is_brep_vert[v2] { snapped_verts[v2] } else { mesh.verts[v2] };
            let cross = (p1 - p0).cross(p2 - p0);
            let area2 = cross.len();
            if !area2.is_finite() || 0.5 * area2 <= min_face_area {
                return None;
            }
            let n = cross / area2;
            // Reject facets whose orientation inverted after snapping.
            let orig_n = (mesh.verts[v1] - mesh.verts[v0])
                .cross(mesh.verts[v2] - mesh.verts[v0]);
            if orig_n.dot(cross) <= 0.0 {
                return None;
            }
            let pl = AnalyticSurface::Plane {
                origin: p0,
                normal: n,
                ref_dir: ortho_ref_dir(n, Some(p1 - p0)),
            };
            (w.surface(&pl), true, Some(0))
        };

        bound_ids.clear();
        for (li, lp) in loops_buf.iter().enumerate() {
            oe_ids.clear();
            for &(e_idx, ss) in &lp.edges {
                oe_ids.push(w.oriented_edge(brep_edges[e_idx].step_edge_curve_id, ss));
            }
            let el_id = w.edge_loop(oe_ids);
            let is_outer = outer_idx == Some(li);
            bound_ids.push(w.face_bound(el_id, is_outer));
        }

        // Conical apex / spherical pole interior singular vertex -> ISO 10303-21 VERTEX_LOOP.
        if let Some(sr) = region.surf {
            if let Some(apex_pt) = find_interior_singular_apex(
                &canon_surfs[sr.id as usize],
                reg_tris,
                tris,
                mesh,
                is_brep_vert,
                char_len,
            ) {
                let (_, vp_apex) = w.vertex_point(apex_pt);
                let vl_id = w.vertex_loop(vp_apex);
                bound_ids.push(w.face_bound(vl_id, false));
            }
        }

        let af_id = w.advanced_face(bound_ids, surf_step_id, same_sense);
        face_ids.push(af_id);
        let dominant_mat = dominant_region_mat(reg_tris, tris);
        face_mats.push((af_id, dominant_mat));
    }

    if face_ids.is_empty() {
        return None;
    }

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    w.out.push('#');
    push_usize_str(w.out, sh_id);
    w.out.push_str("=CLOSED_SHELL('',(");
    for (idx, &id) in face_ids.iter().enumerate() {
        if idx > 0 {
            w.out.push(',');
        }
        w.out.push('#');
        push_usize_str(w.out, id);
    }
    w.out.push_str("));\n#");
    push_usize_str(w.out, msb_id);
    w.out.push_str("=MANIFOLD_SOLID_BREP('");
    push_step_escaped_str(w.out, solid_name);
    w.out.push_str("',#");
    push_usize_str(w.out, sh_id);
    w.out.push_str(");\n");

    out.push_str(stage);
    *next_id = stage_id;
    Some(StepSolidInfo { msb_id, face_mats })
    })
}

fn dominant_region_mat(region_tris: &[usize], tris: &[WorkTri]) -> u16 {
    let first = region_tris.first().map(|&ti| tris[ti].mat_id).unwrap_or(0);
    if region_tris.iter().all(|&ti| tris[ti].mat_id == first) {
        return first;
    }
    let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
    for &ti in region_tris {
        *counts.entry(tris[ti].mat_id).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(m, _)| m)
        .unwrap_or(first)
}

/// Walk the manifold triangle fan of `rl` around the target vertex of directed half-edge
/// `(ti, k)`, stepping via O(1) `twin_he` links until hitting the outgoing boundary half-edge
/// `(v -> x)` of `rl` without any `/ 3` division.
/// Returns `(x, next_ti, next_k, twin_ti)`.
#[inline]
fn trace_fan_next_he_tik(
    tris: &[WorkTri],
    half_edge_tri: &HalfEdgeView<'_>,
    tri_region: &[u32],
    rl: u32,
    mut ti: usize,
    mut k: usize,
) -> Option<(usize, usize, usize, usize)> {
    if tri_region[ti] != rl {
        return None;
    }
    for _ in 0..256 {
        let next_k = if k == 2 { 0 } else { k + 1 };
        let h_vx = ti * 3 + next_k;
        let twin_packed = half_edge_tri.twin_he[h_vx];
        let twin_ti = (twin_packed >> 2) as usize;
        if tri_region[twin_ti] != rl {
            let prev_k = if k == 0 { 2 } else { k - 1 };
            let x = tris[ti].v[prev_k] as usize;
            return Some((x, ti, next_k, twin_ti));
        }
        ti = twin_ti;
        k = (twin_packed & 3) as usize;
    }
    None
}

/// Convenience wrapper unpacking linear half-edge `h` once before delegating to [`trace_fan_next_he_tik`].
#[inline]
fn trace_fan_next_he(
    tris: &[WorkTri],
    half_edge_tri: &HalfEdgeView<'_>,
    tri_region: &[u32],
    rl: u32,
    h: usize,
) -> Option<(usize, usize, usize)> {
    let h32 = h as u32;
    let ti = (h32 / 3) as usize;
    let k = (h32 - (ti as u32) * 3) as usize;
    let (x, next_ti, next_k, twin_ti) =
        trace_fan_next_he_tik(tris, half_edge_tri, tri_region, rl, ti, k)?;
    Some((x, next_ti * 3 + next_k, twin_ti))
}

/// Assemble a region's directed B-Rep edge chains into disjoint closed `BRepLoop`s inside
/// reusable scratch buffers `loops_out` and `loop_pts`.
#[expect(
    clippy::too_many_arguments,
    reason = "borrows reusable StepScratch slices without allocating per-region maps or loop buffers"
)]
fn assemble_region_loops(
    rl: usize,
    dir_chains: &[DirChain],
    oriented_chains: &[(usize, bool, usize, usize)],
    chain_verts: &[usize],
    mesh_verts: &[Vec3],
    snapped_verts: &[Vec3],
    is_brep_vert: &[bool],
    tris: &[WorkTri],
    half_edge_tri: &HalfEdgeView<'_>,
    tri_region: &[u32],
    he_map: &mut [u32],
    he_map_touched: &mut Vec<u32>,
    loops_out: &mut Vec<BRepLoop>,
    loop_pts: &mut Vec<Vec3>,
) -> bool {
    loops_out.clear();
    loop_pts.clear();
    let n = dir_chains.len();
    let mut used: SmallVec<[bool; 32]> = smallvec::smallvec![false; n];
    let use_map = n > 12;
    if use_map {
        for (ci, ch) in dir_chains.iter().enumerate() {
            let fh = ch.first_he as usize;
            if he_map[fh] == u32::MAX {
                he_map_touched.push(ch.first_he);
            }
            he_map[fh] = ci as u32;
        }
    }

    // A single-chain region can only produce 1 loop, so `pick_outer_loop_index` never reads `loop_pts`.
    let collect_pts = n > 1;
    let mut ok = true;
    'outer: for start_ci in 0..n {
        if used[start_ci] {
            continue;
        }
        let mut loop_edges: SmallVec<[(usize, bool); 4]> = SmallVec::new();
        let pts_start = loop_pts.len() as u32;
        let start_v = oriented_chains[start_ci].2;
        let mut ci = start_ci;
        loop {
            if used[ci] {
                ok = false;
                break 'outer;
            }
            used[ci] = true;
            let (e_idx, ss, _, v_end) = oriented_chains[ci];
            loop_edges.push((e_idx, ss));
            if collect_pts {
                let ch = &dir_chains[ci];
                let cv = &chain_verts[ch.v_start as usize..(ch.v_start + ch.v_len) as usize];
                if let Some((&first_vi, rest)) = cv[..cv.len().saturating_sub(1)].split_first() {
                    loop_pts.push(snapped_verts[first_vi]);
                    for &vi in rest {
                        loop_pts.push(if is_brep_vert[vi] {
                            snapped_verts[vi]
                        } else {
                            mesh_verts[vi]
                        });
                    }
                }
            }
            if v_end == start_v {
                break;
            }
            // Find the exact next outgoing half-edge at `v_end` by fanning across `rl`'s triangles.
            let h_in = dir_chains[ci].last_he as usize;
            let Some((_, next_h, _)) =
                trace_fan_next_he(tris, half_edge_tri, tri_region, rl as u32, h_in)
            else {
                ok = false;
                break 'outer;
            };
            let next_ci = if use_map {
                let v = he_map[next_h];
                if v == u32::MAX {
                    ok = false;
                    break 'outer;
                }
                v as usize
            } else if let Some(pos) = dir_chains.iter().position(|c| c.first_he as usize == next_h) {
                pos
            } else {
                ok = false;
                break 'outer;
            };
            ci = next_ci;
        }
        let pts_len = (loop_pts.len() as u32) - pts_start;
        loops_out.push(BRepLoop {
            edges: loop_edges,
            pts_start,
            pts_len,
        });
    }
    if use_map {
        for &idx in he_map_touched.iter() {
            he_map[idx as usize] = u32::MAX;
        }
        he_map_touched.clear();
    }
    ok
}

/// Choose which loop on an `ADVANCED_FACE` should be marked `FACE_OUTER_BOUND`.
///
/// For planes, computes 2D signed area around the face's outward normal: the positive-area (CCW)
/// loop with largest area is the outer boundary, while negative-area (CW) loops are inner holes.
/// For curved surfaces, picks the loop with the largest 3D bounding extent.
fn pick_outer_loop_index(
    surf: &AnalyticSurface,
    same_sense: bool,
    loops: &[BRepLoop],
    loop_pts: &[Vec3],
) -> Option<usize> {
    if loops.len() == 1 {
        return Some(0);
    }
    if let AnalyticSurface::Plane {
        origin,
        normal,
        ref_dir,
    } = *surf
    {
        let n = if same_sense { normal } else { -normal };
        let u_ax = ortho_ref_dir(n, Some(ref_dir));
        let v_ax = n.cross(u_ax).normalized();
        let mut best_pos: Option<(usize, f64)> = None;
        for (li, lp) in loops.iter().enumerate() {
            let pts = &loop_pts[lp.pts_start as usize..(lp.pts_start + lp.pts_len) as usize];
            let m = pts.len();
            if m < 3 {
                continue;
            }
            let p0 = pts[0] - origin;
            let (x0, y0) = (p0.dot(u_ax), p0.dot(v_ax));
            let (mut ax, mut ay) = (x0, y0);
            let mut area2 = 0.0;
            for &pt in &pts[1..] {
                let b = pt - origin;
                let (bx, by) = (b.dot(u_ax), b.dot(v_ax));
                area2 += ax * by - ay * bx;
                ax = bx;
                ay = by;
            }
            area2 += ax * y0 - ay * x0;
            if area2 > 0.0 && best_pos.is_none_or(|bp| area2 > bp.1) {
                best_pos = Some((li, area2));
            }
        }
        return best_pos.map(|(idx, _)| idx).or(Some(0));
    }

    // Periodic surfaces (cylinders/cones) with >= 2 loops that each wrap around the axis have no
    // single enclosing outer boundary; emit all bounds as `FACE_BOUND` per ISO 10303-42 (#358).
    if let AnalyticSurface::Cylinder { origin, axis, .. } | AnalyticSurface::Cone { origin, axis, .. } =
        *surf
    {
        let u_ax = ortho_ref_dir(axis, None);
        let v_ax = axis.cross(u_ax).normalized();
        let full_rings = loops
            .iter()
            .filter(|lp| {
                let pts = &loop_pts[lp.pts_start as usize..(lp.pts_start + lp.pts_len) as usize];
                if pts.is_empty() {
                    return false;
                }
                let mut total = 0.0;
                for i in 0..pts.len() {
                    let a = pts[i] - origin;
                    let b = pts[(i + 1) % pts.len()] - origin;
                    let ang0 = a.dot(v_ax).atan2(a.dot(u_ax));
                    let ang1 = b.dot(v_ax).atan2(b.dot(u_ax));
                    let mut d = ang1 - ang0;
                    if d > std::f64::consts::PI {
                        d -= std::f64::consts::TAU;
                    } else if d < -std::f64::consts::PI {
                        d += std::f64::consts::TAU;
                    }
                    total += d;
                }
                total.abs() > 1.5 * std::f64::consts::PI
            })
            .count();
        if full_rings >= 2 {
            return None;
        }
    }

    // Curved surfaces with a single outer trim loop: pick largest spatial span.
    let mut best_i = 0usize;
    let mut best_span = -1.0_f64;
    for (li, lp) in loops.iter().enumerate() {
        let pts = &loop_pts[lp.pts_start as usize..(lp.pts_start + lp.pts_len) as usize];
        let mut bb = crate::math::Aabb::empty();
        for &p in pts {
            bb.include(p);
        }
        let span = if bb.is_valid() { bb.size().len() } else { 0.0 };
        if span > best_span {
            best_span = span;
            best_i = li;
        }
    }
    Some(best_i)
}

/// Validate that a snapped planar B-Rep face has a strictly positive outer loop, strictly negative
/// inner hole loops, and positive net area using the *actual lifted edge geometry* (for `LINE`
/// edges, only corner vertices count, catching 2-`LINE` digons and zero-area slivers so they fall
/// back cleanly to faceted STEP, #358).
#[expect(
    clippy::too_many_arguments,
    reason = "planar loop validator needs plane frame, loops, lifted edges, snapped vertices, mesh, and min area"
)]
fn validate_snapped_plane_loops(
    origin: Vec3,
    normal: Vec3,
    ref_dir: Vec3,
    same_sense: bool,
    loops: &[BRepLoop],
    brep_edges: &[BRepEdge],
    chain_verts: &[usize],
    snapped_verts: &[Vec3],
    is_brep_vert: &[bool],
    mesh: &PolyMesh,
    min_area: f64,
) -> bool {
    let n = if same_sense { normal } else { -normal };
    let u_ax = ortho_ref_dir(n, Some(ref_dir));
    let v_ax = n.cross(u_ax).normalized();
    let mut pos_count = 0usize;
    let mut net_area = 0.0;
    let mut pts = Vec::new();
    for lp in loops {
        pts.clear();
        for &(e_idx, ss) in &lp.edges {
            let e = &brep_edges[e_idx];
            let ev = &chain_verts[e.v_start as usize..(e.v_start + e.v_len) as usize];
            if e.is_line {
                let vi = if ss {
                    ev[0]
                } else {
                    let Some(&last) = ev.last() else {
                        return false;
                    };
                    last
                };
                pts.push(if is_brep_vert[vi] {
                    snapped_verts[vi]
                } else {
                    mesh.verts[vi]
                });
            } else if ss {
                for &vi in &ev[..ev.len() - 1] {
                    pts.push(if is_brep_vert[vi] {
                        snapped_verts[vi]
                    } else {
                        mesh.verts[vi]
                    });
                }
            } else {
                for &vi in ev[1..].iter().rev() {
                    pts.push(if is_brep_vert[vi] {
                        snapped_verts[vi]
                    } else {
                        mesh.verts[vi]
                    });
                }
            }
        }
        let m = pts.len();
        if m < 3 {
            return false;
        }
        let mut area2 = 0.0;
        for i in 0..m {
            let a = pts[i] - origin;
            let b = pts[(i + 1) % m] - origin;
            area2 += a.dot(u_ax) * b.dot(v_ax) - a.dot(v_ax) * b.dot(u_ax);
        }
        let area = 0.5 * area2;
        if !area.is_finite() || area.abs() <= min_area {
            return false;
        }
        if area > 0.0 {
            pos_count += 1;
        }
        net_area += area;
    }
    pos_count >= 1 && net_area > min_area
}

/// For partial-angle `Cylinder` or `Cone` regions (angular gap > 0.25 rad), rotate `ref_dir`
/// to point into the midpoint of the largest angular gap so the STEP periodic UV seam (`u = 0`)
/// never bisects the face interior (#358).
fn seam_free_surface_for_region(
    surf: &AnalyticSurface,
    region_tris: &[usize],
    tris: &[WorkTri],
    mesh: &PolyMesh,
) -> Option<AnalyticSurface> {
    let (origin, axis) = match *surf {
        AnalyticSurface::Cylinder { origin, axis, .. }
        | AnalyticSurface::Cone { origin, axis, .. } => (origin, axis.normalized()),
        _ => return None,
    };
    let u = ortho_ref_dir(axis, None);
    let v = axis.cross(u).normalized();
    let mut angles = Vec::with_capacity(region_tris.len() * 3);
    for &ti in region_tris {
        for &vi in &tris[ti].v {
            let d = mesh.verts[vi as usize] - origin;
            let rad = d - axis * d.dot(axis);
            if rad.len_sq() > 1e-18 {
                angles.push(rad.dot(v).atan2(rad.dot(u)));
            }
        }
    }
    if angles.len() < 3 {
        return None;
    }
    angles.sort_by(|a, b| a.total_cmp(b));
    let mut max_gap = 0.0_f64;
    let mut gap_mid = 0.0_f64;
    for i in 0..angles.len() {
        let a0 = angles[i];
        let (a1, gap) = if i + 1 < angles.len() {
            (angles[i + 1], angles[i + 1] - a0)
        } else {
            let g = std::f64::consts::TAU + angles[0] - a0;
            (a0 + g, g)
        };
        if gap > max_gap {
            max_gap = gap;
            gap_mid = 0.5 * (a0 + a1);
        }
    }
    if max_gap <= 0.25 {
        return None;
    }
    let (sm, cm) = gap_mid.sin_cos();
    let new_ref = (u * cm + v * sm).normalized();
    match *surf {
        AnalyticSurface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } => Some(AnalyticSurface::Cylinder {
            origin,
            axis,
            ref_dir: new_ref,
            radius,
        }),
        AnalyticSurface::Cone {
            origin,
            axis,
            base_radius,
            semi_angle,
            ..
        } => Some(AnalyticSurface::Cone {
            origin,
            axis,
            ref_dir: new_ref,
            base_radius,
            semi_angle,
        }),
        _ => None,
    }
}

/// Detect an interior singular cone apex (radius == 0) not lying on any boundary edge so it can be
/// emitted as an ISO 10303-21 `VERTEX_LOOP`.
fn find_interior_singular_apex(
    surf: &AnalyticSurface,
    region_tris: &[usize],
    tris: &[WorkTri],
    mesh: &PolyMesh,
    is_brep_vert: &[bool],
    char_len: f64,
) -> Option<Vec3> {
    let AnalyticSurface::Cone {
        origin,
        axis,
        base_radius,
        semi_angle,
        ..
    } = *surf
    else {
        return None;
    };
    let apex = origin - axis * (base_radius / semi_angle.tan());
    let tol = 1e-4 * char_len;
    for &ti in region_tris {
        for &vi32 in &tris[ti].v {
            let vi = vi32 as usize;
            if !is_brep_vert[vi] && (mesh.verts[vi] - apex).len() <= tol {
                return Some(apex);
            }
        }
    }
    None
}

/// Lift one B-Rep edge chain onto the exact geometric curve entity (`LINE`, `CIRCLE`, `ELLIPSE`,
/// or C1 Hermite cubic `B_SPLINE_CURVE_WITH_KNOTS`).
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn lift_edge_curve(
    w: &mut StepWriter<'_>,
    mesh: &PolyMesh,
    verts: &[usize],
    is_closed: bool,
    cp_start: usize,
    p_start: Vec3,
    p_end: Vec3,
    surf_a: Option<&AnalyticSurface>,
    surf_b: Option<&AnalyticSurface>,
    has_untagged_side: bool,
    char_len: f64,
    curve_tol: f64,
    poly: &mut Vec<Vec3>,
) -> Option<(usize, bool)> {
    // Both sides untagged -> straight LINE segment (every untagged triangle edge has len 2).
    let (Some(sa), Some(sb)) = (surf_a, surf_b) else {
        if is_closed || verts.len() > 2 {
            return None;
        }
        return Some((w.line_curve(cp_start, p_start, p_end), true));
    };

    // Build polyline with snapped endpoints and original interior witnesses inside reusable scratch.
    poly.clear();
    poly.reserve(verts.len());
    for (k, &vi) in verts.iter().enumerate() {
        if k == 0 {
            poly.push(p_start);
        } else if k + 1 == verts.len() {
            poly.push(p_end);
        } else {
            poly.push(mesh.verts[vi]);
        }
    }

    // 1. Plane ∩ Plane -> LINE (if collinear).
    if matches!(sa, AnalyticSurface::Plane { .. }) && matches!(sb, AnalyticSurface::Plane { .. }) {
        if !is_closed && is_polyline_collinear(poly, curve_tol) {
            return Some((w.line_curve(cp_start, p_start, p_end), true));
        }
        return None;
    }

    // 2. Closed-form analytic intersection (LINE / CIRCLE / ELLIPSE) for Plane∩Quadric,
    //    equal-radius intersecting cylinders, and coaxial quadric pairs.
    if let Some(res) = try_closed_form_curve(w, sa, sb, poly, is_closed, cp_start, curve_tol) {
        return Some(res);
    }

    // 2b. Tangent/ruling straight-line intersection between curved surfaces -> exact LINE.
    if !is_closed && is_polyline_collinear(poly, curve_tol) {
        let mid = (p_start + p_end) * 0.5;
        if sa.signed_distance(mid).abs() <= curve_tol && sb.signed_distance(mid).abs() <= curve_tol {
            return Some((w.line_curve(cp_start, p_start, p_end), true));
        }
    }

    // 3. General curved-curved SSI (e.g. cyl∩cyl, cyl∩cone, cone∩plane oblique, torus∩cyl):
    //    Project witness polyline onto {f_a = 0, f_b = 0} with adaptive midpoint bisection and
    //    emit a C1 piecewise cubic Hermite B_SPLINE_CURVE_WITH_KNOTS.
    if let Some(curve_id) =
        lift_implicit_hermite_bspline(w, sa, sb, poly, is_closed, char_len, curve_tol)
    {
        return Some((curve_id, false));
    }

    // Fallback for short straight edges on mixed untagged-facet seams where exact endpoints sit
    // slightly off the quadric due to upstream polyhedral chord sagitta.
    if has_untagged_side && !is_closed && verts.len() == 2 {
        return Some((w.line_curve(cp_start, p_start, p_end), true));
    }
    None
}

fn is_polyline_collinear(poly: &[Vec3], tol: f64) -> bool {
    if poly.len() <= 2 {
        return true;
    }
    let a = poly[0];
    let b = poly[poly.len() - 1];
    let ab = b - a;
    let len = ab.len();
    if len <= 1e-12 {
        return false;
    }
    let dir = ab / len;
    poly[1..poly.len() - 1].iter().all(|&p| {
        let d = p - a;
        let perp = d - dir * d.dot(dir);
        perp.len() <= tol
    })
}

/// Orient a circle/ellipse plane normal `axis` so that `poly` progresses CCW around `axis`.
fn orient_ccw_axis(center: Vec3, axis: Vec3, poly: &[Vec3]) -> Vec3 {
    let a = axis.normalized();
    let mut signed_sweep = 0.0;
    for seg in poly.windows(2) {
        let r0 = seg[0] - center;
        let r1 = seg[1] - center;
        signed_sweep += r0.cross(r1).dot(a);
    }
    if signed_sweep < 0.0 { -a } else { a }
}

/// Verify all points in `poly` lie on a circle `(center, axis, radius)` within `tol`.
fn verify_circle_poly(center: Vec3, axis: Vec3, radius: f64, poly: &[Vec3], tol: f64) -> bool {
    if !radius.is_finite() || radius <= 1e-9 {
        return false;
    }
    let a = axis.normalized();
    poly.iter().all(|&p| {
        let d = p - center;
        let z = d.dot(a);
        let r = (d - a * z).len();
        z.abs() <= tol && (r - radius).abs() <= tol
    })
}

/// Verify all points in `poly` lie on an ellipse `(center, axis, major_dir, a, b)` within `tol`.
fn verify_ellipse_poly(
    center: Vec3,
    axis: Vec3,
    major_dir: Vec3,
    semi_major: f64,
    semi_minor: f64,
    poly: &[Vec3],
    tol: f64,
) -> bool {
    if !semi_major.is_finite()
        || !semi_minor.is_finite()
        || semi_minor <= 1e-9
        || semi_major < semi_minor - 1e-12
    {
        return false;
    }
    let z_ax = axis.normalized();
    let x_ax = major_dir.normalized();
    let y_ax = z_ax.cross(x_ax).normalized();
    poly.iter().all(|&p| {
        let d = p - center;
        let z = d.dot(z_ax);
        if z.abs() > tol {
            return false;
        }
        let u = d.dot(x_ax);
        let v = d.dot(y_ax);
        let q = (u / semi_major).hypot(v / semi_minor);
        // Approximate Euclidean radial distance to ellipse: |q - 1| * semi_minor
        ((q - 1.0).abs() * semi_minor) <= tol * 2.0
    })
}

/// Verify that an open or closed conic arc (`CIRCLE` or `ELLIPSE`) progresses monotonically CCW
/// around `axis` through all points of `poly`, and that its geometric midpoint lies on both
/// intersecting surfaces (preventing wrong-bisector or complementary-arc orientation flips in OCCT, #358).
#[expect(
    clippy::too_many_arguments,
    reason = "ellipse arc verifier takes ellipse frame, radii, polyline, intersecting surfaces, and tolerance"
)]
fn verify_ellipse_arc_monotonic(
    center: Vec3,
    axis: Vec3,
    major_dir: Vec3,
    semi_major: f64,
    semi_minor: f64,
    poly: &[Vec3],
    is_closed: bool,
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    tol: f64,
) -> bool {
    if poly.len() < 2 {
        return false;
    }
    let z_ax = axis.normalized();
    let x_ax = major_dir.normalized();
    let y_ax = z_ax.cross(x_ax).normalized();
    let param = |p: Vec3| -> f64 {
        let d = p - center;
        (d.dot(y_ax) / semi_minor).atan2(d.dot(x_ax) / semi_major)
    };
    let t0 = param(poly[0]);
    let mut prev = 0.0_f64;
    for &p in &poly[1..] {
        let mut dt = param(p) - t0 - prev;
        while dt < -1e-6 {
            dt += std::f64::consts::TAU;
        }
        while dt >= std::f64::consts::TAU - 1e-6 {
            dt -= std::f64::consts::TAU;
        }
        if dt <= 1e-6 || dt >= std::f64::consts::PI - 1e-3 {
            return false;
        }
        prev += dt;
    }
    if is_closed {
        if (prev - std::f64::consts::TAU).abs() > 0.1 {
            return false;
        }
    } else {
        if prev <= 1e-4 || prev >= std::f64::consts::TAU - 1e-3 {
            return false;
        }
        // Check that the CCW midpoint of the conic arc actually lies on both intersecting surfaces.
        let t_mid = t0 + 0.5 * prev;
        let (sm, cm) = t_mid.sin_cos();
        let p_mid = center + x_ax * (semi_major * cm) + y_ax * (semi_minor * sm);
        if sa.signed_distance(p_mid).abs() > tol * 2.0
            || sb.signed_distance(p_mid).abs() > tol * 2.0
        {
            return false;
        }
    }
    true
}

/// Try exact closed-form `LINE`, `CIRCLE`, or `ELLIPSE` lifting for `sa ∩ sb`.
fn try_closed_form_curve(
    w: &mut StepWriter<'_>,
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    poly: &[Vec3],
    is_closed: bool,
    cp_start: usize,
    tol: f64,
) -> Option<(usize, bool)> {
    let p_start = poly[0];
    let p_end = *poly.last()?;

    // Normalize Plane-first ordering when one operand is a Plane.
    let (s0, s1) = match (sa, sb) {
        (_, AnalyticSurface::Plane { .. }) if !matches!(sa, AnalyticSurface::Plane { .. }) => {
            (sb, sa)
        }
        _ => (sa, sb),
    };

    match (*s0, *s1) {
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Cylinder {
                origin: co,
                axis: ca,
                radius: r,
                ..
            },
        ) => {
            let denom = ca.dot(pn);
            if denom.abs() < 1e-8 {
                // Plane parallel to cylinder axis -> generator LINE.
                if !is_closed && is_polyline_collinear(poly, tol) {
                    return Some((w.line_curve(cp_start, p_start, p_end), true));
                }
                return None;
            }
            let t = (po - co).dot(pn) / denom;
            let center = co + ca * t;
            if denom.abs() > 1.0 - 1e-8 {
                // Plane perpendicular to cylinder axis -> exact CIRCLE.
                if verify_circle_poly(center, ca, r, poly, tol) {
                    let axis = orient_ccw_axis(center, ca, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some((w.circle_curve(center, axis, ref_dir, r), false));
                }
            } else {
                // Oblique plane ∩ cylinder -> exact ELLIPSE!
                let minor_dir = pn.cross(ca).normalized();
                let major_dir = pn.cross(minor_dir).normalized();
                let semi_minor = r;
                let semi_major = r / denom.abs();
                let axis = orient_ccw_axis(center, pn, poly);
                if verify_ellipse_poly(center, axis, major_dir, semi_major, semi_minor, poly, tol) {
                    return Some((
                        w.ellipse_curve(center, axis, major_dir, semi_major, semi_minor),
                        false,
                    ));
                }
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Cone {
                origin: co,
                axis: ca,
                base_radius,
                semi_angle,
                ..
            },
        ) => {
            let denom = ca.dot(pn);
            if denom.abs() > 1.0 - 1e-8 {
                let z = (po - co).dot(pn) / denom;
                let center = co + ca * z;
                let r = base_radius + z * semi_angle.tan();
                if r > 1e-9 && verify_circle_poly(center, ca, r, poly, tol) {
                    let axis = orient_ccw_axis(center, ca, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some((w.circle_curve(center, axis, ref_dir, r), false));
                }
            } else if !is_closed && is_polyline_collinear(poly, tol) {
                return Some((w.line_curve(cp_start, p_start, p_end), true));
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Sphere {
                center: sc,
                radius: r,
                ..
            },
        ) => {
            let d = (po - sc).dot(pn);
            let r2 = r * r - d * d;
            if r2 > 1e-18 {
                let cr = r2.sqrt();
                let center = sc + pn * d;
                if verify_circle_poly(center, pn, cr, poly, tol) {
                    let axis = orient_ccw_axis(center, pn, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some((w.circle_curve(center, axis, ref_dir, cr), false));
                }
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Torus {
                center: tc,
                axis: ta,
                major_radius,
                minor_radius,
                ..
            },
        ) => {
            if ta.dot(pn).abs() > 1.0 - 1e-8 {
                let z = (po - tc).dot(ta);
                let rem = minor_radius * minor_radius - z * z;
                if rem >= -1e-12 {
                    let dr = rem.max(0.0).sqrt();
                    let center = tc + ta * z;
                    let r_sample = ((p_start - center) - ta * (p_start - center).dot(ta)).len();
                    let r_outer = major_radius + dr;
                    let r_inner = major_radius - dr;
                    let cr = if (r_sample - r_outer).abs() <= (r_sample - r_inner).abs() {
                        r_outer
                    } else {
                        r_inner
                    };
                    if verify_circle_poly(center, ta, cr, poly, tol) {
                        let axis = orient_ccw_axis(center, ta, poly);
                        let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                        return Some((w.circle_curve(center, axis, ref_dir, cr), false));
                    }
                }
            } else if ta.dot(pn).abs() < 1e-8 && (po - tc).dot(pn).abs() <= tol {
                // Meridian plane containing the torus axis -> exact meridian CIRCLE of radius `minor_radius`.
                let rad_dir = pn.cross(ta).normalized();
                let side = if (p_start - tc).dot(rad_dir) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let center = tc + rad_dir * (side * major_radius);
                if verify_circle_poly(center, pn, minor_radius, poly, tol) {
                    let axis = orient_ccw_axis(center, pn, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some((w.circle_curve(center, axis, ref_dir, minor_radius), false));
                }
            }
            None
        }
        // Intersecting equal-radius cylinders -> exact planar ELLIPSE in one of the two bisector planes!
        (
            AnalyticSurface::Cylinder {
                origin: oa,
                axis: aa,
                radius: ra,
                ..
            },
            AnalyticSurface::Cylinder {
                origin: ob,
                axis: ab,
                radius: rb,
                ..
            },
        ) if (ra - rb).abs() <= tol && aa.cross(ab).len() > 1e-6 => {
            // Check whether the two cylinder axes intersect (minimum skew distance <= tol).
            let cross = aa.cross(ab);
            let denom = cross.len_sq();
            let diff = ob - oa;
            let skew = diff.dot(cross).abs() / denom.sqrt();
            if skew <= tol {
                let t_a = diff.cross(ab).dot(cross) / denom;
                let center = oa + aa * t_a;
                let minor_dir = cross.normalized();
                // Try both bisector planes (aa + ab) and (aa - ab).
                for bis_raw in [aa + ab, aa - ab] {
                    if bis_raw.len_sq() < 1e-12 {
                        continue;
                    }
                    let pn = bis_raw.normalized();
                    let cos_ang = aa.dot(pn).abs();
                    if cos_ang <= 1e-6 {
                        continue;
                    }
                    let semi_minor = 0.5 * (ra + rb);
                    let semi_major = semi_minor / cos_ang;
                    let major_dir = pn.cross(minor_dir).normalized();
                    let axis = orient_ccw_axis(center, pn, poly);
                    if verify_ellipse_poly(center, axis, major_dir, semi_major, semi_minor, poly, tol)
                        && verify_ellipse_arc_monotonic(
                            center,
                            axis,
                            major_dir,
                            semi_major,
                            semi_minor,
                            poly,
                            is_closed,
                            s0,
                            s1,
                            tol,
                        )
                    {
                        return Some((
                            w.ellipse_curve(center, axis, major_dir, semi_major, semi_minor),
                            false,
                        ));
                    }
                }
            }
            None
        }
        // Coaxial quadric-quadric intersections (e.g. cylinder∩cone, cone∩cone, cyl∩sphere, sphere∩sphere)
        (
            AnalyticSurface::Sphere {
                center: ca,
                radius: ra,
                ..
            },
            AnalyticSurface::Sphere {
                center: cb,
                radius: rb,
                ..
            },
        ) => {
            let diff = cb - ca;
            let d = diff.len();
            if d > 1e-9 && d < ra + rb && d > (ra - rb).abs() {
                let ax = diff / d;
                let x = (d * d - rb * rb + ra * ra) / (2.0 * d);
                let cr2 = ra * ra - x * x;
                if cr2 > 1e-18 {
                    let cr = cr2.sqrt();
                    let center = ca + ax * x;
                    if verify_circle_poly(center, ax, cr, poly, tol) {
                        let axis = orient_ccw_axis(center, ax, poly);
                        let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                        return Some((w.circle_curve(center, axis, ref_dir, cr), false));
                    }
                }
            }
            None
        }
        _ => {
            // Exact coaxial circle solver (handles Cylinder∩Cone, Cylinder∩Sphere, Cone∩Sphere,
            // Cone∩Cone, Torus∩Cylinder, Torus∩Cone, Torus∩Sphere with zero chord bias).
            if let Some((ax, ax_orig)) = shared_revolution_axis(s0, s1, tol) {
                let z_hint: f64 = poly.iter().map(|&p| (p - ax_orig).dot(ax)).sum::<f64>()
                    / (poly.len() as f64);
                let (z_exact, r_exact) =
                    exact_coaxial_circle(s0, s1, ax, ax_orig, z_hint).unwrap_or_else(|| {
                        let c = ax_orig + ax * z_hint;
                        let r_mean = poly
                            .iter()
                            .map(|&p| {
                                let d = p - c;
                                (d - ax * d.dot(ax)).len()
                            })
                            .sum::<f64>()
                            / (poly.len() as f64);
                        (z_hint, r_mean)
                    });
                let center = ax_orig + ax * z_exact;
                if verify_circle_poly(center, ax, r_exact, poly, tol) {
                    let axis = orient_ccw_axis(center, ax, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some((w.circle_curve(center, axis, ref_dir, r_exact), false));
                }
            }
            None
        }
    }
}

fn shared_revolution_axis(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    tol: f64,
) -> Option<(Vec3, Vec3)> {
    let rev_axis = |s: &AnalyticSurface| -> Option<(Vec3, Vec3)> {
        match *s {
            AnalyticSurface::Cylinder { origin, axis, .. }
            | AnalyticSurface::Cone { origin, axis, .. } => Some((axis, origin)),
            AnalyticSurface::Torus { center, axis, .. } => Some((axis, center)),
            _ => None,
        }
    };
    match (rev_axis(sa), rev_axis(sb)) {
        (Some((aa, oa)), Some((ab, ob))) => {
            if aa.dot(ab).abs() > 1.0 - 1e-8 {
                let d = ob - oa;
                if (d - aa * d.dot(aa)).len() <= tol {
                    return Some((aa, oa));
                }
            }
            None
        }
        (Some((aa, oa)), None) => {
            if let AnalyticSurface::Sphere { center, .. } = *sb {
                let d = center - oa;
                if (d - aa * d.dot(aa)).len() <= tol {
                    return Some((aa, oa));
                }
            }
            None
        }
        (None, Some((ab, ob))) => {
            if let AnalyticSurface::Sphere { center, .. } = *sa {
                let d = center - ob;
                if (d - ab * d.dot(ab)).len() <= tol {
                    return Some((ab, ob));
                }
            }
            None
        }
        _ => None,
    }
}

/// Solve the exact `(z, radius)` along shared revolution axis `(ax, ax_orig)` for coaxial
/// quadric pairs (`Cylinder∩Cone`, `Cylinder∩Sphere`, `Cone∩Cone`, `Cone∩Sphere`,
/// `Torus∩Cylinder`), choosing the root nearest `z_hint`.
fn exact_coaxial_circle(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    ax: Vec3,
    ax_orig: Vec3,
    z_hint: f64,
) -> Option<(f64, f64)> {
    // Express a coaxial cone's radius as linear function r(z) = r0 + slope * z along (ax, ax_orig).
    let cone_linear = |s: &AnalyticSurface| -> Option<(f64, f64)> {
        if let AnalyticSurface::Cone {
            origin,
            axis,
            base_radius,
            semi_angle,
            ..
        } = *s
        {
            let dir_sign = if axis.dot(ax) >= 0.0 { 1.0 } else { -1.0 };
            let z0 = (origin - ax_orig).dot(ax);
            let slope = dir_sign * semi_angle.tan();
            Some((base_radius - slope * z0, slope))
        } else {
            None
        }
    };

    let pick_nearest = |cands: &[(f64, f64)]| -> Option<(f64, f64)> {
        cands
            .iter()
            .copied()
            .filter(|&(z, r)| z.is_finite() && r.is_finite() && r > 1e-9)
            .min_by(|a, b| (a.0 - z_hint).abs().total_cmp(&(b.0 - z_hint).abs()))
    };

    match (*sa, *sb) {
        (AnalyticSurface::Cylinder { radius, .. }, AnalyticSurface::Cone { .. })
        | (AnalyticSurface::Cone { .. }, AnalyticSurface::Cylinder { radius, .. }) => {
            let (r0, slope) = cone_linear(sa).or_else(|| cone_linear(sb))?;
            if slope.abs() < 1e-12 {
                return None;
            }
            Some(((radius - r0) / slope, radius))
        }
        (AnalyticSurface::Cone { .. }, AnalyticSurface::Cone { .. }) => {
            let (ra0, sa_sl) = cone_linear(sa)?;
            let (rb0, sb_sl) = cone_linear(sb)?;
            let ds = sa_sl - sb_sl;
            if ds.abs() < 1e-12 {
                return None;
            }
            let z = (rb0 - ra0) / ds;
            let r = ra0 + sa_sl * z;
            (r > 1e-9).then_some((z, r))
        }
        (AnalyticSurface::Cylinder { radius: cr, .. }, AnalyticSurface::Sphere { center, radius: sr, .. })
        | (AnalyticSurface::Sphere { center, radius: sr, .. }, AnalyticSurface::Cylinder { radius: cr, .. }) => {
            let dz2 = sr * sr - cr * cr;
            if dz2 < -1e-12 {
                return None;
            }
            let dz = dz2.max(0.0).sqrt();
            let zc = (center - ax_orig).dot(ax);
            pick_nearest(&[(zc + dz, cr), (zc - dz, cr)])
        }
        (AnalyticSurface::Cone { .. }, AnalyticSurface::Sphere { center, radius: sr, .. })
        | (AnalyticSurface::Sphere { center, radius: sr, .. }, AnalyticSurface::Cone { .. }) => {
            // (r0 + s*z)^2 + (z - zc)^2 = sr^2
            let (r0, sl) = cone_linear(sa).or_else(|| cone_linear(sb))?;
            let zc = (center - ax_orig).dot(ax);
            let a = 1.0 + sl * sl;
            let b = 2.0 * (r0 * sl - zc);
            let c = r0 * r0 + zc * zc - sr * sr;
            let disc = b * b - 4.0 * a * c;
            if disc < -1e-10 {
                return None;
            }
            let sdisc = disc.max(0.0).sqrt();
            let z1 = (-b + sdisc) / (2.0 * a);
            let z2 = (-b - sdisc) / (2.0 * a);
            pick_nearest(&[(z1, r0 + sl * z1), (z2, r0 + sl * z2)])
        }
        (
            AnalyticSurface::Cylinder { radius: cr, .. },
            AnalyticSurface::Torus {
                center,
                major_radius,
                minor_radius,
                ..
            },
        )
        | (
            AnalyticSurface::Torus {
                center,
                major_radius,
                minor_radius,
                ..
            },
            AnalyticSurface::Cylinder { radius: cr, .. },
        ) => {
            let dr = cr - major_radius;
            let dz2 = minor_radius * minor_radius - dr * dr;
            if dz2 < -1e-12 {
                return None;
            }
            let dz = dz2.max(0.0).sqrt();
            let zc = (center - ax_orig).dot(ax);
            pick_nearest(&[(zc + dz, cr), (zc - dz, cr)])
        }
        _ => None,
    }
}

/// Project a curved-curved surface-intersection witness polyline onto `{f_a = 0, f_b = 0}`,
/// adaptively bisect high-curvature chords, and emit a C1 piecewise cubic Hermite
/// `B_SPLINE_CURVE_WITH_KNOTS` using exact implicit tangents `grad(f_a) × grad(f_b)`.
fn lift_implicit_hermite_bspline(
    w: &mut StepWriter<'_>,
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    poly: &[Vec3],
    is_closed: bool,
    char_len: f64,
    curve_tol: f64,
) -> Option<usize> {
    if poly.len() < 2 {
        return None;
    }
    let max_proj = 0.03 * char_len;
    let bisect_tol = 2e-6 * char_len;
    let min_seg = 1e-7 * char_len;

    // Project every interior vertex onto `{f_a = 0, f_b = 0}` while keeping snapped endpoints exact.
    let mut pts: Vec<Vec3> = Vec::with_capacity(poly.len());
    for (k, &p) in poly.iter().enumerate() {
        let q = if k == 0 || k + 1 == poly.len() {
            p
        } else {
            project_2_surfaces(sa, sb, p, max_proj)
        };
        if !q.is_finite() {
            return None;
        }
        if pts.last().is_none_or(|&prev| (q - prev).len() > min_seg) {
            pts.push(q);
        }
    }
    if is_closed {
        if let Some(&first) = pts.first() {
            if pts.last().is_none_or(|&last| (last - first).len() > min_seg) {
                pts.push(first);
            } else if let Some(last_mut) = pts.last_mut() {
                *last_mut = first;
            }
        }
    } else if let Some(&end_pt) = poly.last() {
        if let Some(last_mut) = pts.last_mut() {
            *last_mut = end_pt;
        }
    }
    if pts.len() < 2 {
        return None;
    }

    // Adaptive midpoint bisection (up to 4 passes, capped at 256 segments).
    for _pass in 0..4 {
        if pts.len() >= 256 {
            break;
        }
        let mut refined = Vec::with_capacity(pts.len() * 2);
        let mut inserted = false;
        for seg in pts.windows(2) {
            refined.push(seg[0]);
            let chord = (seg[1] - seg[0]).len();
            if chord > bisect_tol * 4.0 && refined.len() < 256 {
                let mid = (seg[0] + seg[1]) * 0.5;
                let mid_proj = project_2_surfaces(sa, sb, mid, chord * 0.5);
                if mid_proj.is_finite()
                    && (mid_proj - mid).len() > bisect_tol
                    && (mid_proj - seg[0]).len() > min_seg
                    && (seg[1] - mid_proj).len() > min_seg
                {
                    refined.push(mid_proj);
                    inserted = true;
                }
            }
        }
        refined.push(*pts.last()?);
        pts = refined;
        if !inserted {
            break;
        }
    }

    // Verify all projected curve knots lie on BOTH surfaces within tolerance.
    for &p in &pts {
        if sa.signed_distance(p).abs() > curve_tol || sb.signed_distance(p).abs() > curve_tol {
            return None;
        }
    }

    let n_segs = pts.len() - 1;
    let mut tangents: Vec<Vec3> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let hint = if is_closed && (i == 0 || i == n_segs) {
            pts[1] - pts[n_segs - 1]
        } else if i == 0 {
            pts[1] - pts[0]
        } else if i == n_segs {
            pts[n_segs] - pts[n_segs - 1]
        } else {
            pts[i + 1] - pts[i - 1]
        };
        tangents.push(intersection_tangent(sa, sb, pts[i], hint));
    }
    if is_closed {
        tangents[n_segs] = tangents[0];
    }

    // Convert C1 piecewise cubic Hermite into a single clamped degree-3 B_SPLINE_CURVE_WITH_KNOTS:
    // Control points = 3 * n_segs + 1; knot multiplicities = [4, 3, ..., 3, 4].
    let mut ctrl_pts: Vec<Vec3> = Vec::with_capacity(3 * n_segs + 1);
    let mut knots: Vec<f64> = Vec::with_capacity(n_segs + 1);
    let mut mults: Vec<usize> = Vec::with_capacity(n_segs + 1);
    let mut u_acc = 0.0_f64;
    knots.push(0.0);
    mults.push(4);
    ctrl_pts.push(pts[0]);

    for k in 0..n_segs {
        let h = (pts[k + 1] - pts[k]).len().max(1e-12);
        let p1 = pts[k] + tangents[k] * (h / 3.0);
        let p2 = pts[k + 1] - tangents[k + 1] * (h / 3.0);
        ctrl_pts.push(p1);
        ctrl_pts.push(p2);
        ctrl_pts.push(pts[k + 1]);
        u_acc += h;
        knots.push(u_acc);
        mults.push(if k + 1 == n_segs { 4 } else { 3 });
    }

    Some(w.bspline_cubic_curve(&ctrl_pts, &knots, &mults, is_closed))
}

/// Emit a complete closed `SPHERICAL_SURFACE` solid as 2 hemispherical `ADVANCED_FACE`s sharing
/// 2 semicircular equatorial `CIRCLE` edges (zero closed edges, zero pole singularities).
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn emit_full_sphere_solid(
    w: &mut StepWriter<'_>,
    solid_name: &str,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    radius: f64,
    same_sense: bool,
    mat_id: u16,
) -> StepSolidInfo {
    let z = axis.normalized();
    let x = ortho_ref_dir(z, Some(ref_dir));
    let (_, v_pos) = w.vertex_point(center + x * radius);
    let (_, v_neg) = w.vertex_point(center - x * radius);

    // Front semicircle (+X -> +Y -> -X) and back semicircle (-X -> -Y -> +X), both CCW around +Z.
    let c_front = w.circle_curve(center, z, x, radius);
    let c_back = w.circle_curve(center, z, -x, radius);
    let ec_front = w.edge_curve(v_pos, v_neg, c_front);
    let ec_back = w.edge_curve(v_neg, v_pos, c_back);

    let surf_id = w.surface(&AnalyticSurface::Sphere {
        center,
        axis: z,
        ref_dir: x,
        radius,
    });

    // North hemisphere: outer loop winds CCW around +Z (front .T., back .T.).
    let n_oe0 = w.oriented_edge(ec_front, true);
    let n_oe1 = w.oriented_edge(ec_back, true);
    let n_el = w.edge_loop(&[n_oe0, n_oe1]);
    let n_fb = w.face_bound(n_el, true);
    let f_north = w.advanced_face(&[n_fb], surf_id, same_sense);

    // South hemisphere: outer loop winds CW around +Z (back .F., front .F.).
    let s_oe0 = w.oriented_edge(ec_back, false);
    let s_oe1 = w.oriented_edge(ec_front, false);
    let s_el = w.edge_loop(&[s_oe0, s_oe1]);
    let s_fb = w.face_bound(s_el, true);
    let f_south = w.advanced_face(&[s_fb], surf_id, same_sense);

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    w.out.push('#');
    push_usize_str(w.out, sh_id);
    w.out.push_str("=CLOSED_SHELL('',(#");
    push_usize_str(w.out, f_north);
    w.out.push_str(",#");
    push_usize_str(w.out, f_south);
    w.out.push_str("));\n#");
    push_usize_str(w.out, msb_id);
    w.out.push_str("=MANIFOLD_SOLID_BREP('");
    push_step_escaped_str(w.out, solid_name);
    w.out.push_str("',#");
    push_usize_str(w.out, sh_id);
    w.out.push_str(");\n");
    StepSolidInfo {
        msb_id,
        face_mats: vec![(f_north, mat_id), (f_south, mat_id)],
    }
}

/// Emit a complete closed `TOROIDAL_SURFACE` solid as 4 clean quadrant `ADVANCED_FACE`s bounded by
/// 8 semicircular `CIRCLE` arcs (4 equatorial + 4 meridional) sharing 4 `VERTEX_POINT`s.
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn emit_full_torus_solid(
    w: &mut StepWriter<'_>,
    solid_name: &str,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f64,
    minor_r: f64,
    same_sense: bool,
    mat_id: u16,
) -> StepSolidInfo {
    let z = axis.normalized();
    let x = ortho_ref_dir(z, Some(ref_dir));
    let y = z.cross(x).normalized();

    // 4 vertices at (u in {0, pi}, v in {0, pi}):
    // v_o0 = (u=0, outer), v_o1 = (u=pi, outer), v_i0 = (u=0, inner), v_i1 = (u=pi, inner).
    let (_, v_o0) = w.vertex_point(center + x * (major_r + minor_r));
    let (_, v_o1) = w.vertex_point(center - x * (major_r + minor_r));
    let (_, v_i0) = w.vertex_point(center + x * (major_r - minor_r));
    let (_, v_i1) = w.vertex_point(center - x * (major_r - minor_r));

    // 4 equatorial semicircular arcs (CCW around +Z):
    let ec_o_pos = {
        let c = w.circle_curve(center, z, x, major_r + minor_r);
        w.edge_curve(v_o0, v_o1, c)
    };
    let ec_o_neg = {
        let c = w.circle_curve(center, z, -x, major_r + minor_r);
        w.edge_curve(v_o1, v_o0, c)
    };
    let ec_i_pos = {
        let c = w.circle_curve(center, z, x, major_r - minor_r);
        w.edge_curve(v_i0, v_i1, c)
    };
    let ec_i_neg = {
        let c = w.circle_curve(center, z, -x, major_r - minor_r);
        w.edge_curve(v_i1, v_i0, c)
    };

    // 4 meridional semicircular tube cross-section arcs:
    // At u = 0 (tube center = center + x * major_r), plane normal = -y:
    //   increasing v goes +x -> +z -> -x (top half: v_o0 -> v_i0, bottom half: v_i0 -> v_o0).
    let tc0 = center + x * major_r;
    let ec_m0_top = {
        let c = w.circle_curve(tc0, -y, x, minor_r);
        w.edge_curve(v_o0, v_i0, c)
    };
    let ec_m0_bot = {
        let c = w.circle_curve(tc0, -y, -x, minor_r);
        w.edge_curve(v_i0, v_o0, c)
    };
    // At u = pi (tube center = center - x * major_r), plane normal = +y:
    //   increasing v goes -x -> +z -> +x (top half: v_o1 -> v_i1, bottom half: v_i1 -> v_o1).
    let tc1 = center - x * major_r;
    let ec_m1_top = {
        let c = w.circle_curve(tc1, y, -x, minor_r);
        w.edge_curve(v_o1, v_i1, c)
    };
    let ec_m1_bot = {
        let c = w.circle_curve(tc1, y, x, minor_r);
        w.edge_curve(v_i1, v_o1, c)
    };

    let surf_id = w.surface(&AnalyticSurface::Torus {
        center,
        axis: z,
        ref_dir: x,
        major_radius: major_r,
        minor_radius: minor_r,
    });

    // 4 patches covering (u in [0,pi] / [pi,2pi]) × (v in [0,pi] top / [pi,2pi] bottom),
    // oriented CCW around outward normal (du × dv -> +u then +v then -u then -v):
    let patches: [[(usize, bool); 4]; 4] = [
        // u in [0, pi], v in [0, pi] (top-front): v_o0 -> v_o1 -> v_i1 -> v_i0 -> v_o0
        [(ec_o_pos, true), (ec_m1_top, true), (ec_i_pos, false), (ec_m0_top, false)],
        // u in [pi, 2pi], v in [0, pi] (top-back): v_o1 -> v_o0 -> v_i0 -> v_i1 -> v_o1
        [(ec_o_neg, true), (ec_m0_top, true), (ec_i_neg, false), (ec_m1_top, false)],
        // u in [0, pi], v in [pi, 2pi] (bot-front): v_i0 -> v_i1 -> v_o1 -> v_o0 -> v_i0
        [(ec_i_pos, true), (ec_m1_bot, true), (ec_o_pos, false), (ec_m0_bot, false)],
        // u in [pi, 2pi], v in [pi, 2pi] (bot-back): v_i1 -> v_i0 -> v_o0 -> v_o1 -> v_i1
        [(ec_i_neg, true), (ec_m0_bot, true), (ec_o_neg, false), (ec_m1_bot, false)],
    ];

    let mut f_ids = Vec::with_capacity(4);
    for edges in patches {
        let oe: Vec<usize> = edges
            .iter()
            .map(|&(ec, ss)| w.oriented_edge(ec, ss))
            .collect();
        let el = w.edge_loop(&oe);
        let fb = w.face_bound(el, true);
        f_ids.push(w.advanced_face(&[fb], surf_id, same_sense));
    }

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    w.out.push('#');
    push_usize_str(w.out, sh_id);
    w.out.push_str("=CLOSED_SHELL('',(");
    for (idx, &id) in f_ids.iter().enumerate() {
        if idx > 0 {
            w.out.push(',');
        }
        w.out.push('#');
        push_usize_str(w.out, id);
    }
    w.out.push_str("));\n#");
    push_usize_str(w.out, msb_id);
    w.out.push_str("=MANIFOLD_SOLID_BREP('");
    push_step_escaped_str(w.out, solid_name);
    w.out.push_str("',#");
    push_usize_str(w.out, sh_id);
    w.out.push_str(");\n");
    StepSolidInfo {
        msb_id,
        face_mats: f_ids.into_iter().map(|id| (id, mat_id)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_scratch_reuse_and_validation_fast_paths_preserve_exact_results() {
        // Verify `insert_sorted_u32` keeps unique ascending order across duplicates and out-of-order inserts.
        let mut v: SmallVec<[u32; 4]> = SmallVec::new();
        for x in [7u32, 2, 7, 5, 0, 2, 9, 1, 5] {
            insert_sorted_u32(&mut v, x);
        }
        assert_eq!(v.as_slice(), &[0, 1, 2, 5, 7, 9]);

        // Verify `in_surface_band` and `tri_normal_aligned` agree with exact `signed_distance`/`oriented_normal`
        // including right around the 0.65 cosine threshold and band boundaries.
        let sphere = AnalyticSurface::sphere(Vec3::new(1.0, -2.0, 0.5), 2.5);
        let cyl = AnalyticSurface::cylinder(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, 1.25);
        let plane = AnalyticSurface::plane(Vec3::new(0.0, 0.0, 1.0), Vec3::Z);
        for surf in [&sphere, &cyl, &plane] {
            let (in_tol, out_tol) = surface_validation_tol(surf, 5.0);
            for k in -5..=5 {
                let off = k as f64 * (in_tol * 0.35);
                let p = Vec3::new(1.0 + 2.5 + off, -2.0 + off * 0.2, 1.0 + off);
                let exact_d = surf.signed_distance(p);
                assert_eq!(
                    in_surface_band(surf, p, in_tol, out_tol),
                    exact_d >= -in_tol && exact_d <= out_tol,
                    "band mismatch k={k}"
                );
            }
            for &ss in &[true, false] {
                for deg in (0..180).step_by(5) {
                    let th = (deg as f64).to_radians();
                    let pa = Vec3::new(3.5, -2.0, 0.5);
                    let pb = pa + Vec3::new(0.0, 0.1, 0.0);
                    let pc = pa + Vec3::new(0.1 * th.sin(), 0.0, 0.1 * th.cos());
                    let cross = (pb - pa).cross(pc - pa);
                    let cl_sq = cross.len_sq();
                    let centroid = (pa + pb + pc) * (1.0 / 3.0);
                    let exact_ok =
                        (cross / cl_sq.sqrt()).dot(surf.oriented_normal(centroid, ss)) > 0.65;
                    assert_eq!(
                        tri_normal_aligned(surf, ss, cross, cl_sq, pa, pb, pc),
                        exact_ok,
                        "normal mismatch deg={deg} ss={ss}"
                    );
                }
            }
        }

        // Verify `STEP_SCRATCH` resets `head` cleanly even after a mid-build open-mesh failure.
        let sphere_mesh = crate::primitives::make_sphere(1.0, 16, 10, 1);
        let mut open_mesh = sphere_mesh.clone();
        open_mesh.faces.pop();
        let mut out_bad = String::new();
        let mut id_bad = 20usize;
        assert!(append_single_analytic_step_solid(&open_mesh, "open", &mut out_bad, &mut id_bad).is_none());
        assert!(out_bad.is_empty());
        assert_eq!(id_bad, 20);

        // Subsequent valid lifts must produce byte-identical STEP output across repeated calls.
        let mut out1 = String::new();
        let mut id1 = 20usize;
        assert!(append_single_analytic_step_solid(&sphere_mesh, "s", &mut out1, &mut id1).is_some());
        let mut out2 = String::new();
        let mut id2 = 20usize;
        assert!(append_single_analytic_step_solid(&sphere_mesh, "s", &mut out2, &mut id2).is_some());
        assert_eq!(out1, out2);
        assert_eq!(id1, id2);

        // Verify `build_half_edges_into` accepts a closed tetrahedron, resolves `get_he` in both
        // directions (`u < v` and `u > v`), and rejects duplicate directed half-edges in all orderings.
        let tet = [
            WorkTri { v: [0, 2, 1], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [0, 1, 3], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [1, 2, 3], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [2, 0, 3], surf: None, mat_id: 0, split_id: 0 },
        ];
        let mut head = vec![u32::MAX; 4];
        let mut edges = Vec::new();
        let mut twin_he = Vec::new();
        assert!(build_half_edges_into(4, &tet, &mut head, &mut edges, &mut twin_he));
        let view = HalfEdgeView {
            head: &head,
            edges: &edges,
            twin_he: &twin_he,
        };
        assert_eq!(view.get_he(0, 1), Some(3));
        assert_eq!(view.get_he(1, 0), Some(2));
        assert_eq!(view.twin_he_of(3), 2);
        assert_eq!(view.twin_he_of(2), 3);
        assert_eq!(view.twin_of(1, 0), 0);
        assert_eq!(view.twin_of(0, 2), 1);
        assert_eq!(unpack_he_idx((5u32 << 2) | 2), 17);
        assert_eq!(view.get_he(0, 0), None);
        // Non-manifold orderings containing duplicate directed half-edge `(0, 1)` must all fail:
        // 1) `(0,1), (0,1), (1,0)`; 2) `(0,1), (1,0), (0,1)`; 3) `(1,0), (0,1), (0,1)`.
        for bad in [
            [tet[1].v, [0, 1, 2], tet[0].v],
            [tet[1].v, tet[0].v, [0, 1, 2]],
            [tet[0].v, tet[1].v, [0, 1, 2]],
        ] {
            let bad_tris: Vec<WorkTri> = bad
                .into_iter()
                .map(|v| WorkTri { v, surf: None, mat_id: 0, split_id: 0 })
                .collect();
            head.fill(u32::MAX);
            assert!(!build_half_edges_into(4, &bad_tris, &mut head, &mut edges, &mut twin_he));
        }
    }

    #[test]
    fn step_scratch_band_mask_and_counting_bucket_reuse() {
        use crate::boolean::{boolean_op, BoolOp};
        use crate::primitives::{make_box, make_cylinder, make_sphere};

        let plate = make_box(4.0, 2.0, 0.4, 1);
        let bore = make_cylinder(0.5, 1.0, 24, 2);
        let flange = boolean_op(&plate, &bore, BoolOp::Difference, None, 3).expect("flange");
        let small_box = make_box(1.0, 1.0, 1.0, 4);
        let sphere = make_sphere(0.6, 20, 14, 5);

        let mut out_a = String::new();
        let mut id_a = 20usize;
        assert!(append_single_analytic_step_solid(&flange, "flange", &mut out_a, &mut id_a).is_some());

        // Interleave smaller/different solids through TLS `STEP_SCRATCH` (`band_mask` & `dirty_vr_len`).
        for (name, m) in [("box", &small_box), ("sphere", &sphere)] {
            let mut tmp = String::new();
            let mut tid = 20usize;
            assert!(append_single_analytic_step_solid(m, name, &mut tmp, &mut tid).is_some());
        }

        let mut out_b = String::new();
        let mut id_b = 20usize;
        assert!(append_single_analytic_step_solid(&flange, "flange", &mut out_b, &mut id_b).is_some());
        assert_eq!(out_a, out_b);
        assert_eq!(id_a, id_b);

        // Fused region-DSU must reject a disconnected 2-shell analytic mesh for single-solid lifting.
        let mut two_boxes = make_box(1.0, 1.0, 1.0, 6);
        let mut box2 = make_box(1.0, 1.0, 1.0, 7);
        box2.translate(Vec3::new(5.0, 0.0, 0.0));
        two_boxes.append_mesh(&box2);
        let mut out_two = String::new();
        let mut id_two = 20usize;
        assert!(append_single_analytic_step_solid(&two_boxes, "two", &mut out_two, &mut id_two).is_none());
        assert!(out_two.is_empty());
        assert_eq!(id_two, 20);

        // Verify `insert_sorted_pair_u32` handles empty, exact hit, reversed hit, and 3+ regions.
        let mut vr: SmallVec<[u32; 4]> = SmallVec::new();
        insert_sorted_pair_u32(&mut vr, 7, 2);
        assert_eq!(vr.as_slice(), &[2, 7]);
        insert_sorted_pair_u32(&mut vr, 2, 7);
        assert_eq!(vr.as_slice(), &[2, 7]);
        insert_sorted_pair_u32(&mut vr, 7, 2);
        assert_eq!(vr.as_slice(), &[2, 7]);
        insert_sorted_pair_u32(&mut vr, 5, 2);
        assert_eq!(vr.as_slice(), &[2, 5, 7]);
        insert_sorted_pair_u32(&mut vr, 9, 1);
        assert_eq!(vr.as_slice(), &[1, 2, 5, 7, 9]);

        // Odd half-edge count (single triangle = 3 half-edges) and excess-edge open meshes
        // must fail fast in `build_half_edges_into` without panicking.
        let mut head = vec![u32::MAX; 8];
        let mut edges = Vec::new();
        let mut twin_he = Vec::new();
        let one_tri = [WorkTri { v: [0, 1, 2], surf: None, mat_id: 0, split_id: 0 }];
        assert!(!build_half_edges_into(3, &one_tri, &mut head, &mut edges, &mut twin_he));
        head.fill(u32::MAX);
        let two_disjoint = [
            WorkTri { v: [0, 1, 2], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [3, 4, 5], surf: None, mat_id: 0, split_id: 0 },
        ];
        assert!(!build_half_edges_into(6, &two_disjoint, &mut head, &mut edges, &mut twin_he));
    }

    #[test]
    fn build_half_edges_paired_bit_and_brep_verts_preserve_closed_and_open_loops() {
        // Duplicate opposite twin (3rd copy of edge (0, 1)) must be rejected via `HALF_EDGE_PAIRED_BIT`
        // leaving `twin_he` empty on failure.
        let mut head = vec![u32::MAX; 8];
        let mut edges = Vec::new();
        let mut twin_he = Vec::new();
        let dup_twin = [
            WorkTri { v: [0, 1, 2], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [1, 0, 3], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [1, 0, 4], surf: None, mat_id: 0, split_id: 0 },
            WorkTri { v: [2, 3, 4], surf: None, mat_id: 0, split_id: 0 },
        ];
        assert!(!build_half_edges_into(5, &dup_twin, &mut head, &mut edges, &mut twin_he));
        assert!(twin_he.is_empty());

        // Cylinder exercises Step 7b 360-deg closed loops (pushing `min_vi` to `brep_verts` + sort),
        // while box exercises Step 6 corner vertices; repeated calls verify warm `vert_step_ids`.
        let cyl = crate::primitives::make_cylinder(1.0, 2.0, 24, 1);
        let bx = crate::primitives::make_box(2.0, 2.0, 2.0, 2);
        let mut s1 = String::new();
        let mut id1 = 20usize;
        assert!(append_single_analytic_step_solid(&cyl, "cyl", &mut s1, &mut id1).is_some());
        let mut sb = String::new();
        let mut idb = 20usize;
        assert!(append_single_analytic_step_solid(&bx, "box", &mut sb, &mut idb).is_some());
        let mut s2 = String::new();
        let mut id2 = 20usize;
        assert!(append_single_analytic_step_solid(&cyl, "cyl", &mut s2, &mut id2).is_some());
        assert_eq!(s1, s2);
        assert_eq!(id1, id2);

        // Multi-hole plate exercises carried-projection `pick_outer_loop_index` + warm `edge_poly`/
        // `edge_use_counts`/`canon_map` across repeated exports.
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 10);
        let h1 = crate::primitives::make_cylinder(0.35, 1.0, 16, 11);
        let mut h2 = crate::primitives::make_cylinder(0.35, 1.0, 16, 12);
        h2.translate(Vec3::new(1.1, 0.0, 0.0));
        let cut1 = crate::boolean::boolean_op(&plate, &h1, crate::boolean::BoolOp::Difference, None, 13)
            .expect("cut1");
        let cut2 = crate::boolean::boolean_op(&cut1, &h2, crate::boolean::BoolOp::Difference, None, 14)
            .expect("cut2");
        let mut p1 = String::new();
        let mut pid1 = 20usize;
        assert!(append_single_analytic_step_solid(&cut2, "plate2", &mut p1, &mut pid1).is_some());
        let mut p2 = String::new();
        let mut pid2 = 20usize;
        assert!(append_single_analytic_step_solid(&cut2, "plate2", &mut p2, &mut pid2).is_some());
        assert_eq!(p1, p2);
        assert_eq!(pid1, pid2);
    }

    #[test]
    fn step_scratch_full_reuse_untagged_snap_escape_and_bspline_match_exact() {
        // 1. Escape helper: clean ASCII vs apostrophes/control characters.
        let mut esc = String::new();
        push_step_escaped_str(&mut esc, "flange_01");
        assert_eq!(esc, "flange_01");
        esc.clear();
        push_step_escaped_str(&mut esc, "a'b\nc\x7fd");
        assert_eq!(esc, "a_b_c_d");

        // 2. B-spline emitter matches reference format! output byte-for-byte.
        let mut bs_out = String::new();
        let mut bs_id = 10usize;
        let mut w = StepWriter {
            out: &mut bs_out,
            next_id: &mut bs_id,
        };
        let pts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.5, 0.0),
            Vec3::new(2.0, 0.5, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
        ];
        let knots = [0.0, 1.0];
        let mults = [4, 4];
        let cid = w.bspline_cubic_curve(&pts, &knots, &mults, false);
        assert_eq!(cid, 14);
        assert!(bs_out.ends_with(
            "#14=B_SPLINE_CURVE_WITH_KNOTS('',3,(#10,#11,#12,#13),.UNSPECIFIED.,.F.,.F.,(4,4),(0.0000000000,1.0000000000),.UNSPECIFIED.);\n"
        ));

        // 3. Exercise full StepScratch reuse across:
        //    - >16-surface, >8-loop solid (10-hole plate)
        //    - single-region full sphere (early return with `dirty_vr_len == 0`)
        //    - solid with an untagged planar facet (exercises `touches_untagged` -> `snapped_verts[vi] = seed`)
        let mut plate = crate::primitives::make_box(40.0, 40.0, 4.0, 100);
        for i in 0..10 {
            let a = std::f64::consts::TAU * (i as f64) / 10.0;
            let mut h = crate::primitives::make_cylinder(1.5, 8.0, 12, (110 + i) as u32);
            h.translate(Vec3::new(12.0 * a.cos(), 12.0 * a.sin(), 0.0));
            plate = crate::boolean::boolean_op(
                &plate,
                &h,
                crate::boolean::BoolOp::Difference,
                None,
                (130 + i) as u32,
            )
            .expect("hole");
        }
        let sph = crate::primitives::make_sphere(1.0, 16, 10, 200);
        let mut partial_untagged = crate::primitives::make_box(2.0, 2.0, 2.0, 201);
        partial_untagged.faces[0].surface = None;

        let mut out_a = String::new();
        let mut id_a = 20usize;
        assert!(append_single_analytic_step_solid(&plate, "p10", &mut out_a, &mut id_a).is_some());
        let mut out_s = String::new();
        let mut id_s = 20usize;
        assert!(append_single_analytic_step_solid(&sph, "sp'1", &mut out_s, &mut id_s).is_some());
        assert!(out_s.contains("MANIFOLD_SOLID_BREP('sp_1',"));
        let mut out_u1 = String::new();
        let mut id_u1 = 20usize;
        assert!(
            append_single_analytic_step_solid(&partial_untagged, "u", &mut out_u1, &mut id_u1)
                .is_some()
        );
        let mut out_b = String::new();
        let mut id_b = 20usize;
        assert!(append_single_analytic_step_solid(&plate, "p10", &mut out_b, &mut id_b).is_some());
        assert_eq!(out_a, out_b);
        assert_eq!(id_a, id_b);
    }
}
