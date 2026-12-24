//! Queryable analytic trimmed solid (planes + cylinders) retained across CSG cuts and STEP export (#887).

use crate::{CadError, Result};
use sculta_core::analytic::AnalyticSurface;
use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Unit};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// Summary of one exact analytic face retained in an [`AnalyticSolid`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AnalyticFaceSummary {
    Plane {
        surface_id: u32,
        origin: [f64; 3],
        normal: [f64; 3],
        mesh_face_count: usize,
        exact_area: f64,
    },
    Cylinder {
        surface_id: u32,
        origin: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        diameter: f64,
        height: f64,
        concave_bore: bool,
        mesh_face_count: usize,
        exact_area: f64,
    },
    OtherAnalytic {
        surface_id: u32,
        surface_type: String,
        mesh_face_count: usize,
    },
}

/// Consistency audit for an [`AnalyticSolid`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticAudit {
    pub watertight: bool,
    pub non_manifold_edges: usize,
    pub analytic_face_groups: usize,
    pub faceted_face_count: usize,
    pub adjacency_pairs: usize,
    pub exact_volume: Option<f64>,
    pub mesh_volume: f64,
    pub volume_delta_pct: Option<f64>,
    pub exact_area: f64,
    pub step_ready: bool,
}

/// A solid whose exact analytic surface records (planes and cylinders) are compiled and
/// queryable independently of polyhedral tessellation density.
#[derive(Debug, Clone)]
pub struct AnalyticSolid {
    mesh: PolyMesh,
    faces: Vec<AnalyticFaceSummary>,
    adjacency: Vec<(u32, u32)>,
    faceted_face_count: usize,
    exact_volume: Option<f64>,
    exact_area: f64,
}

impl AnalyticSolid {
    /// Compile an [`AnalyticSolid`] from a [`PolyMesh`], grouping faces by `(surface_id, same_sense)`,
    /// building the analytic face adjacency graph, and computing exact analytic areas & volume
    /// when all faces are planar/cylindrical.
    pub fn from_mesh(mesh: PolyMesh) -> Result<Self> {
        if mesh.faces.is_empty() {
            return Err(CadError::InvalidGeometry("empty mesh".into()));
        }
        let mut groups: BTreeMap<(u32, bool), Vec<usize>> = BTreeMap::new();
        let mut faceted_face_count = 0usize;

        for (fi, f) in mesh.faces.iter().enumerate() {
            if let Some(sref) = f.surface {
                if (sref.id as usize) < mesh.surfaces.len() {
                    groups.entry((sref.id, sref.same_sense)).or_default().push(fi);
                    continue;
                }
            }
            faceted_face_count += 1;
        }

        // Build adjacency between distinct surface IDs across shared mesh edges.
        let mut edge_surfs: BTreeMap<(usize, usize), BTreeSet<u32>> = BTreeMap::new();
        for f in &mesh.faces {
            let Some(sref) = f.surface else { continue };
            let m = f.verts.len();
            for k in 0..m {
                let a = f.verts[k];
                let b = f.verts[(k + 1) % m];
                let key = if a < b { (a, b) } else { (b, a) };
                edge_surfs.entry(key).or_default().insert(sref.id);
            }
        }
        let mut adj_set: BTreeSet<(u32, u32)> = BTreeSet::new();
        for sids in edge_surfs.values() {
            let v: Vec<u32> = sids.iter().copied().collect();
            for i in 0..v.len() {
                for j in (i + 1)..v.len() {
                    adj_set.insert((v[i], v[j]));
                }
            }
        }
        let adjacency: Vec<(u32, u32)> = adj_set.into_iter().collect();

        // Compute exact analytic face summaries.
        let mut faces = Vec::with_capacity(groups.len());
        let mut cyl_records: Vec<(Vec3, Vec3, f64, f64, bool)> = Vec::new(); // (origin, axis, r, h, concave)
        let mut z_planes: Vec<(f64, f64, bool)> = Vec::new(); // (coord, poly_area, is_top)

        for ((sid, same_sense), fis) in &groups {
            let surf = mesh.surfaces[*sid as usize];
            match surf {
                AnalyticSurface::Plane { origin, normal, .. } => {
                    let n = if *same_sense { normal } else { -normal }.normalized();
                    let poly_area = sum_face_area(&mesh, fis);
                    if n.z.abs() > 0.9999 {
                        z_planes.push((origin.z, poly_area, n.z > 0.0));
                    }
                    faces.push(AnalyticFaceSummary::Plane {
                        surface_id: *sid,
                        origin: [origin.x, origin.y, origin.z],
                        normal: [n.x, n.y, n.z],
                        mesh_face_count: fis.len(),
                        exact_area: poly_area,
                    });
                }
                AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    radius,
                    ..
                } => {
                    let ax = axis.normalized();
                    let mut min_t = f64::INFINITY;
                    let mut max_t = f64::NEG_INFINITY;
                    for &fi in fis {
                        for &vi in &mesh.faces[fi].verts {
                            let t = (mesh.verts[vi] - origin).dot(ax);
                            min_t = min_t.min(t);
                            max_t = max_t.max(t);
                        }
                    }
                    let h = if min_t.is_finite() && max_t.is_finite() {
                        (max_t - min_t).max(0.0)
                    } else {
                        0.0
                    };
                    // Exact cylindrical lateral surface area: 2 * pi * r * h (tessellation-independent!).
                    let exact_cyl_area = 2.0 * PI * radius * h;
                    let concave = !*same_sense;
                    cyl_records.push((origin, ax, radius, h, concave));
                    faces.push(AnalyticFaceSummary::Cylinder {
                        surface_id: *sid,
                        origin: [origin.x, origin.y, origin.z],
                        axis: [ax.x, ax.y, ax.z],
                        radius,
                        diameter: 2.0 * radius,
                        height: h,
                        concave_bore: concave,
                        mesh_face_count: fis.len(),
                        exact_area: exact_cyl_area,
                    });
                }
                AnalyticSurface::Cone { .. } => {
                    faces.push(AnalyticFaceSummary::OtherAnalytic {
                        surface_id: *sid,
                        surface_type: "cone".into(),
                        mesh_face_count: fis.len(),
                    });
                }
                AnalyticSurface::Sphere { .. } => {
                    faces.push(AnalyticFaceSummary::OtherAnalytic {
                        surface_id: *sid,
                        surface_type: "sphere".into(),
                        mesh_face_count: fis.len(),
                    });
                }
                AnalyticSurface::Torus { .. } => {
                    faces.push(AnalyticFaceSummary::OtherAnalytic {
                        surface_id: *sid,
                        surface_type: "torus".into(),
                        mesh_face_count: fis.len(),
                    });
                }
            }
        }

        // Exact analytic volume & planar cap area correction for plane+cylinder solids:
        // Case A: pure concentric/parallel cylindrical solid or ring (all lateral faces are Z-cylinders + 2 Z-planes).
        let all_cyls_parallel_z =
            !cyl_records.is_empty() && cyl_records.iter().all(|c| c.1.z.abs() > 0.9999);
        let plane_count = faces
            .iter()
            .filter(|f| matches!(f, AnalyticFaceSummary::Plane { .. }))
            .count();
        let other_count = faces
            .iter()
            .filter(|f| matches!(f, AnalyticFaceSummary::OtherAnalytic { .. }))
            .count();

        let exact_volume = if faceted_face_count == 0 && other_count == 0 {
            if all_cyls_parallel_z && plane_count == 2 && z_planes.len() == 2 {
                // Pure cylinder or ring/plate with circular outer boundary and circular bores:
                // Exact volume = sum( +pi*r^2*h for convex cylinders, -pi*r^2*h for concave bores ).
                let mut v = 0.0;
                for &(_, _, r, h, concave) in &cyl_records {
                    let cv = PI * r * r * h;
                    if concave {
                        v -= cv;
                    } else {
                        v += cv;
                    }
                }
                if v > 0.0 {
                    // Also upgrade the top/bottom planar cap exact areas to exact analytic cap area!
                    let h_span = (z_planes[0].0 - z_planes[1].0).abs().max(1e-12);
                    let cap_area = v / h_span;
                    for face in &mut faces {
                        if let AnalyticFaceSummary::Plane { exact_area, .. } = face {
                            *exact_area = cap_area;
                        }
                    }
                    Some(v)
                } else {
                    None
                }
            } else if cyl_records.is_empty() {
                // Pure planar polyhedron: polyhedral volume is already exact!
                Some(sculta_core::MeshInvariants::compute(&mesh).volume)
            } else {
                // Box/prism with cylindrical bores: compute exact stock volume from bounding box
                // (when outer planes are axis-aligned) minus exact bore cylinder volumes.
                let all_bores = cyl_records.iter().all(|c| c.4);
                let bb = mesh.aabb();
                if all_bores && bb.is_valid() && plane_count >= 6 {
                    let sz = bb.size();
                    let box_vol = sz.x * sz.y * sz.z;
                    let bore_vol: f64 = cyl_records.iter().map(|c| PI * c.2 * c.2 * c.3).sum();
                    if box_vol > bore_vol {
                        Some(box_vol - bore_vol)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        } else {
            None
        };

        let exact_area: f64 = faces
            .iter()
            .map(|f| match f {
                AnalyticFaceSummary::Plane { exact_area, .. }
                | AnalyticFaceSummary::Cylinder { exact_area, .. } => *exact_area,
                AnalyticFaceSummary::OtherAnalytic { .. } => 0.0,
            })
            .sum();

        Ok(Self {
            mesh,
            faces,
            adjacency,
            faceted_face_count,
            exact_volume,
            exact_area,
        })
    }

    /// Create an exact analytic cylinder centered at the origin along +Z.
    pub fn cylinder(radius: f64, height: f64, segs: usize) -> Result<Self> {
        if !radius.is_finite() || radius <= 1e-9 || !height.is_finite() || height <= 1e-9 {
            return Err(CadError::InvalidOption(
                "cylinder radius and height must be finite and > 0".into(),
            ));
        }
        let segs = segs.max(sculta_core::analytic::MIN_ANALYTIC_CURVED_SEGS);
        let mesh = sculta_core::primitives::make_cylinder(radius, height, segs, 1);
        Self::from_mesh(mesh)
    }

    /// Create an exact analytic axis-aligned box centered at the origin.
    pub fn box_solid(sx: f64, sy: f64, sz: f64) -> Result<Self> {
        if sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
            return Err(CadError::InvalidOption(
                "box dimensions must be > 0".into(),
            ));
        }
        let mesh = sculta_core::primitives::make_box(sx, sy, sz, 1);
        Self::from_mesh(mesh)
    }

    /// Subtract a cylindrical bore while preserving exact analytic surface records.
    pub fn cut_cylinder(
        &self,
        origin: Vec3,
        axis: Vec3,
        radius: f64,
        depth: f64,
        segs: usize,
    ) -> Result<Self> {
        if !radius.is_finite() || radius <= 1e-9 || !depth.is_finite() || depth <= 1e-9 {
            return Err(CadError::InvalidOption(
                "cut_cylinder radius and depth must be finite and > 0".into(),
            ));
        }
        let ax = axis.normalized();
        if ax.len_sq() < 1e-18 {
            return Err(CadError::InvalidOption(
                "cut_cylinder axis cannot be zero".into(),
            ));
        }
        let segs = segs.max(sculta_core::analytic::MIN_ANALYTIC_CURVED_SEGS);
        let mut tool = sculta_core::primitives::make_cylinder(radius, depth, segs, 2);
        // Orient tool from +Z to `ax` if needed.
        if (ax - Vec3::Z).len() > 1e-9 {
            if (ax + Vec3::Z).len() < 1e-9 {
                tool.rotate_deg(180.0, 0.0, 0.0);
            } else {
                let x = sculta_core::analytic::ortho_ref_dir(ax, Some(Vec3::X));
                let y = ax.cross(x).normalized();
                for v in &mut tool.verts {
                    *v = x * v.x + y * v.y + ax * v.z;
                }
                for s in &mut tool.surfaces {
                    *s = match *s {
                        AnalyticSurface::Plane {
                            origin: o,
                            normal: n,
                            ref_dir: r,
                        } => AnalyticSurface::Plane {
                            origin: x * o.x + y * o.y + ax * o.z,
                            normal: (x * n.x + y * n.y + ax * n.z).normalized(),
                            ref_dir: (x * r.x + y * r.y + ax * r.z).normalized(),
                        },
                        AnalyticSurface::Cylinder {
                            origin: o,
                            axis: a,
                            ref_dir: r,
                            radius: rad,
                        } => AnalyticSurface::Cylinder {
                            origin: x * o.x + y * o.y + ax * o.z,
                            axis: (x * a.x + y * a.y + ax * a.z).normalized(),
                            ref_dir: (x * r.x + y * r.y + ax * r.z).normalized(),
                            radius: rad,
                        },
                        other => other,
                    };
                }
            }
        }
        tool.translate(origin);
        let cut = boolean_op(&self.mesh, &tool, BoolOp::Difference, None, 3)
            .map_err(CadError::InvalidGeometry)?;
        Self::from_mesh(cut)
    }

    #[must_use]
    pub fn mesh(&self) -> &PolyMesh {
        &self.mesh
    }

    #[must_use]
    pub fn faces(&self) -> &[AnalyticFaceSummary] {
        &self.faces
    }

    #[must_use]
    pub fn adjacency(&self) -> &[(u32, u32)] {
        &self.adjacency
    }

    #[must_use]
    pub fn exact_volume(&self) -> Option<f64> {
        self.exact_volume
    }

    #[must_use]
    pub fn exact_area(&self) -> f64 {
        self.exact_area
    }

    /// Audit topological closure, analytic surface retention, and exact vs tessellated volume.
    #[must_use]
    pub fn audit_consistency(&self) -> AnalyticAudit {
        let inv = sculta_core::MeshInvariants::compute(&self.mesh);
        let volume_delta_pct = self.exact_volume.map(|ev| {
            if ev > 1e-12 {
                ((inv.volume - ev).abs() / ev) * 100.0
            } else {
                0.0
            }
        });
        let step_ready =
            inv.watertight && inv.non_manifold_edges == 0 && self.faceted_face_count == 0;
        AnalyticAudit {
            watertight: inv.watertight,
            non_manifold_edges: inv.non_manifold_edges,
            analytic_face_groups: self.faces.len(),
            faceted_face_count: self.faceted_face_count,
            adjacency_pairs: self.adjacency.len(),
            exact_volume: self.exact_volume,
            mesh_volume: inv.volume,
            volume_delta_pct,
            exact_area: self.exact_area,
            step_ready,
        }
    }

    /// Export strictly as an analytic ISO 10303-21 AP214 STEP solid — never silently falling
    /// back to faceted output when any face lacks an analytic surface record.
    pub fn export_step_strict(&self, unit: Unit) -> Result<Vec<u8>> {
        let audit = self.audit_consistency();
        if !audit.watertight || audit.non_manifold_edges > 0 {
            return Err(CadError::Export(format!(
                "strict STEP export refused: solid is not watertight (watertight={}, nm={})",
                audit.watertight, audit.non_manifold_edges
            )));
        }
        if audit.faceted_face_count > 0 {
            return Err(CadError::Export(format!(
                "strict STEP export refused: {} faceted face(s) lack analytic surface definitions",
                audit.faceted_face_count
            )));
        }
        let bytes = sculta_core::export::write_step_bytes_with_unit(&self.mesh, unit)
            .map_err(CadError::Export)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| CadError::Export(format!("STEP output not UTF-8: {e}")))?;
        if !text.contains("MANIFOLD_SOLID_BREP") {
            return Err(CadError::Export(
                "strict STEP export failed: output missing MANIFOLD_SOLID_BREP".into(),
            ));
        }
        Ok(bytes)
    }
}

fn sum_face_area(mesh: &PolyMesh, fis: &[usize]) -> f64 {
    let mut area = 0.0;
    for &fi in fis {
        let f = &mesh.faces[fi];
        if f.verts.len() < 3 {
            continue;
        }
        let p0 = mesh.verts[f.verts[0]];
        for k in 1..f.verts.len() - 1 {
            let a = mesh.verts[f.verts[k]] - p0;
            let b = mesh.verts[f.verts[k + 1]] - p0;
            area += 0.5 * a.cross(b).len();
        }
    }
    area
}
