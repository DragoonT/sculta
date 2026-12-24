//! Subtractive / CNC machinability DFM auditor powered by `sculta-core`'s exact
//! [`sculta_core::AnalyticSurface`] table and [`sculta_core::features::extract_features`].
//!
//! Runs 6 deterministic checks in millimetres:
//! 1. `watertight_solid` — Closed manifold solid check.
//! 2. `bore_depth_ratio` — Drill L/D aspect ratio (`<= 4×` pass, `<= 8×` warn, `> 8×` fail).
//! 3. `internal_corner_radius` — Concave vertical corner radii vs minimum endmill radius (sharp 90° internal pocket corners fail on 3-axis/5-axis mills).
//! 4. `thin_wall_chatter` — Opposite-wall thickness vs material machining floor (`alu6061` 0.8 mm, `steel304` 0.5 mm, `delrin` 1.5 mm).
//! 5. `standard_drill_size` — Checks circular bores against common metric drill sizes (warns on odd custom diameters).
//! 6. `setup_accessibility` — Estimates required fixture setups from distinct bore & planar approach axes.

use crate::{CadError, Result};
use sculta_core::analytic::AnalyticSurface;
use sculta_core::bvh4::Bvh4;
use sculta_core::features::extract_features;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::{Aabb, Vec3};
use sculta_core::{PolyMesh, Scene, Unit};
use serde::Serialize;

/// Supported CNC machine classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CncMachine {
    ThreeAxis,
    FiveAxis,
    Lathe,
}

impl CncMachine {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "3axis" | "3-axis" | "vmc" | "mill" => Ok(Self::ThreeAxis),
            "5axis" | "5-axis" | "trunnion" => Ok(Self::FiveAxis),
            "lathe" | "turning" | "swiss" => Ok(Self::Lathe),
            other => Err(CadError::InvalidOption(format!(
                "unknown CNC machine '{other}' (use 3axis, 5axis, or lathe)"
            ))),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ThreeAxis => "3-axis VMC",
            Self::FiveAxis => "5-axis Mill",
            Self::Lathe => "CNC Lathe",
        }
    }
}

/// Supported CNC stock materials and their minimum safe wall thicknesses (mm).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CncMaterial {
    Alu6061,
    Steel304,
    Brass360,
    Delrin,
}

impl CncMaterial {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "alu6061" | "al6061" | "aluminum" | "aluminium" => Ok(Self::Alu6061),
            "steel304" | "steel" | "ss304" => Ok(Self::Steel304),
            "brass360" | "brass" => Ok(Self::Brass360),
            "delrin" | "pom" | "acetal" | "plastic" => Ok(Self::Delrin),
            other => Err(CadError::InvalidOption(format!(
                "unknown CNC material '{other}' (use alu6061, steel304, brass360, or delrin)"
            ))),
        }
    }

    pub fn min_wall_mm(self) -> f64 {
        match self {
            Self::Steel304 => 0.5,
            Self::Alu6061 | Self::Brass360 => 0.8,
            Self::Delrin => 1.5,
        }
    }
}

/// Configuration for [`audit_cnc_mesh`] / [`audit_cnc_scene`].
#[derive(Debug, Clone, Copy)]
pub struct CncOptions {
    pub machine: CncMachine,
    pub material: CncMaterial,
    /// Minimum endmill radius (mm) expected for internal pocket corners (default `1.0` mm = Ø2 mm endmill).
    pub min_endmill_radius_mm: f64,
    /// Scale multiplier to convert mesh coordinates into millimetres (default `1.0`).
    pub scale_to_mm: f64,
}

impl Default for CncOptions {
    fn default() -> Self {
        Self {
            machine: CncMachine::ThreeAxis,
            material: CncMaterial::Alu6061,
            min_endmill_radius_mm: 1.0,
            scale_to_mm: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CncCheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize)]
pub struct CncCheck {
    pub id: &'static str,
    pub status: CncCheckStatus,
    pub summary: String,
    pub hint: Option<String>,
}

/// Canonical 3-axis CNC spindle approach directions (`+Z, -Z, +X, -X, +Y, -Y`).
///
/// Bit `i` in [`FaceAccessibility::dir_mask`] corresponds to `ApproachDir::ALL[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum ApproachDir {
    #[serde(rename = "+Z")]
    PosZ = 0,
    #[serde(rename = "-Z")]
    NegZ = 1,
    #[serde(rename = "+X")]
    PosX = 2,
    #[serde(rename = "-X")]
    NegX = 3,
    #[serde(rename = "+Y")]
    PosY = 4,
    #[serde(rename = "-Y")]
    NegY = 5,
}

impl ApproachDir {
    /// All 6 orthogonal 3-axis approach directions in canonical tie-break preference order.
    pub const ALL: [Self; 6] = [
        Self::PosZ,
        Self::NegZ,
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
    ];

    #[inline]
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PosZ => "+Z",
            Self::NegZ => "-Z",
            Self::PosX => "+X",
            Self::NegX => "-X",
            Self::PosY => "+Y",
            Self::NegY => "-Y",
        }
    }

    #[inline]
    pub const fn axis_and_sign(self) -> (usize, bool) {
        match self {
            Self::PosX => (0, true),
            Self::NegX => (0, false),
            Self::PosY => (1, true),
            Self::NegY => (1, false),
            Self::PosZ => (2, true),
            Self::NegZ => (2, false),
        }
    }

    #[inline]
    pub const fn vec3(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::new(1.0, 0.0, 0.0),
            Self::NegX => Vec3::new(-1.0, 0.0, 0.0),
            Self::PosY => Vec3::new(0.0, 1.0, 0.0),
            Self::NegY => Vec3::new(0.0, -1.0, 0.0),
            Self::PosZ => Vec3::new(0.0, 0.0, 1.0),
            Self::NegZ => Vec3::new(0.0, 0.0, -1.0),
        }
    }
}

/// Per-face 3-axis ray-cast accessibility result for one machined face.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct FaceAccessibility {
    pub face_index: usize,
    pub area_mm2: f64,
    pub inaccessible_area_mm2: f64,
    /// 6-bit visibility mask over `[+Z, -Z, +X, -X, +Y, -Y]` (`ApproachDir::bit()`).
    pub dir_mask: u8,
    pub is_undercut: bool,
}

impl FaceAccessibility {
    /// Decode `dir_mask` into the list of accessible [`ApproachDir`]s.
    pub fn accessible_dirs(&self) -> Vec<ApproachDir> {
        ApproachDir::ALL
            .into_iter()
            .filter(|d| (self.dir_mask & d.bit()) != 0)
            .collect()
    }
}

/// 3-axis ray-cast face accessibility, undercut area, and exact minimum setup cover report.
#[derive(Debug, Clone, Serialize)]
pub struct AccessibilityReport {
    /// Explicit description of which faces are counted as needing machining.
    pub machined_face_rule: String,
    pub total_faces: usize,
    pub stock_envelope_faces: usize,
    pub machined_faces: usize,
    pub accessible_faces: usize,
    pub undercut_faces: usize,
    pub total_machined_area_mm2: f64,
    pub inaccessible_area_mm2: f64,
    /// Exact minimum-size subset of `{+Z, -Z, +X, -X, +Y, -Y}` covering all accessible machined faces.
    pub setup_directions: Vec<ApproachDir>,
    /// Per-machined-face visibility masks in ascending `face_index` order.
    pub face_masks: Vec<FaceAccessibility>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CncReport {
    pub part_name: String,
    pub machine: CncMachine,
    pub material: CncMaterial,
    pub overall: CncCheckStatus,
    pub size_mm: [f64; 3],
    pub bore_count: usize,
    pub estimated_setups: usize,
    pub undercut_area_mm2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accessibility: Option<AccessibilityReport>,
    pub checks: Vec<CncCheck>,
}

/// Audit a single [`PolyMesh`] for CNC machinability.
pub fn audit_cnc_mesh(part_name: &str, mesh: &PolyMesh, opts: CncOptions) -> Result<CncReport> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err(CadError::InvalidGeometry(format!(
            "cannot run CNC DFM on empty mesh '{part_name}'"
        )));
    }
    let mut scaled = mesh.clone();
    if opts.scale_to_mm.is_finite()
        && opts.scale_to_mm > 0.0
        && (opts.scale_to_mm - 1.0).abs() > 1e-12
    {
        scaled.scale(Vec3::splat(opts.scale_to_mm));
    }

    let inv = MeshInvariants::compute(&scaled);
    let feats = extract_features(&scaled);
    let mut checks = Vec::with_capacity(6);

    // 1. Watertight solid
    checks.push(if inv.is_valid_solid() {
        CncCheck {
            id: "watertight_solid",
            status: CncCheckStatus::Pass,
            summary: format!("closed manifold solid (V={}, F={})", scaled.verts.len(), scaled.faces.len()),
            hint: None,
        }
    } else {
        CncCheck {
            id: "watertight_solid",
            status: CncCheckStatus::Fail,
            summary: format!(
                "non-watertight mesh (boundary={}, non_manifold={})",
                inv.boundary_edges, inv.non_manifold_edges
            ),
            hint: Some("CAM toolpaths require a watertight closed solid; repair open seams first".into()),
        }
    });

    // 2. Bore L/D depth ratio
    let bores: Vec<_> = feats.cylinders.iter().filter(|c| c.kind == "bore").collect();
    let mut max_ld = 0.0f64;
    let mut worst_bore_desc = String::new();
    for b in &bores {
        if b.diameter > 1e-6 {
            let ld = b.height / b.diameter;
            if ld > max_ld {
                max_ld = ld;
                worst_bore_desc = format!("Ø{:.2}mm × {:.2}mm deep (L/D={:.1})", b.diameter, b.height, ld);
            }
        }
    }
    checks.push(if bores.is_empty() {
        CncCheck {
            id: "bore_depth_ratio",
            status: CncCheckStatus::Pass,
            summary: "no drilled bores detected".into(),
            hint: None,
        }
    } else if max_ld <= 4.0 {
        CncCheck {
            id: "bore_depth_ratio",
            status: CncCheckStatus::Pass,
            summary: format!("{} bore(s), max L/D={:.2} ({worst_bore_desc})", bores.len(), max_ld),
            hint: None,
        }
    } else if max_ld <= 8.0 {
        CncCheck {
            id: "bore_depth_ratio",
            status: CncCheckStatus::Warn,
            summary: format!("deep bore detected: {worst_bore_desc}"),
            hint: Some("L/D > 4 requires peck drilling or parabolic flute drills; keep <= 4x where possible".into()),
        }
    } else {
        CncCheck {
            id: "bore_depth_ratio",
            status: CncCheckStatus::Fail,
            summary: format!("excessive bore aspect ratio: {worst_bore_desc}"),
            hint: Some("widen bore diameter, reduce depth, or drill from both sides".into()),
        }
    });

    // 3. Internal concave corner radii (using exact AnalyticSurface concave cylinders + sharp concave dihedral check)
    let min_concave_r = min_concave_fillet_radius(&scaled);
    let sharp_concave_edges = count_sharp_concave_internal_edges(&scaled);
    checks.push(if let Some(r) = min_concave_r {
        if r + 1e-4 >= opts.min_endmill_radius_mm {
            CncCheck {
                id: "internal_corner_radius",
                status: CncCheckStatus::Pass,
                summary: format!(
                    "smallest internal concave fillet R={:.2}mm >= min tool R={:.2}mm",
                    r, opts.min_endmill_radius_mm
                ),
                hint: None,
            }
        } else {
            CncCheck {
                id: "internal_corner_radius",
                status: CncCheckStatus::Warn,
                summary: format!(
                    "tight internal fillet R={:.2}mm < target endmill R={:.2}mm",
                    r, opts.min_endmill_radius_mm
                ),
                hint: Some(format!(
                    "increase internal corner radius to >= {:.2}mm or use a smaller micro-endmill",
                    opts.min_endmill_radius_mm
                )),
            }
        }
    } else if sharp_concave_edges > 0 && opts.machine != CncMachine::Lathe {
        CncCheck {
            id: "internal_corner_radius",
            status: CncCheckStatus::Warn,
            summary: format!(
                "{sharp_concave_edges} sharp internal concave edge(s) with R=0mm detected"
            ),
            hint: Some(format!(
                "add vertical pocket fillets R >= {:.2}mm (or dogbone relief) because rotating endmills cannot cut sharp 90° internal corners",
                opts.min_endmill_radius_mm
            )),
        }
    } else {
        CncCheck {
            id: "internal_corner_radius",
            status: CncCheckStatus::Pass,
            summary: "no tight or sharp internal pocket corners detected".into(),
            hint: None,
        }
    });

    // 4. Thin-wall CNC chatter risk
    let min_wall_req = opts.material.min_wall_mm();
    checks.push(match &feats.wall_thickness {
        Some(wt) if wt.p01 < min_wall_req * 0.7 => CncCheck {
            id: "thin_wall_chatter",
            status: CncCheckStatus::Fail,
            summary: format!(
                "wall_p01={:.2}mm (min={:.2}mm) is below {:?} CNC minimum {:.2}mm",
                wt.p01, wt.min, opts.material, min_wall_req
            ),
            hint: Some(format!(
                "thicken walls to >= {:.2}mm to avoid deflection and machining chatter",
                min_wall_req
            )),
        },
        Some(wt) if wt.p01 < min_wall_req => CncCheck {
            id: "thin_wall_chatter",
            status: CncCheckStatus::Warn,
            summary: format!(
                "thin wall_p01={:.2}mm approaches {:?} floor {:.2}mm",
                wt.p01, opts.material, min_wall_req
            ),
            hint: Some(format!("target >= {:.2}mm wall thickness for rigid milling", min_wall_req)),
        },
        Some(wt) => CncCheck {
            id: "thin_wall_chatter",
            status: CncCheckStatus::Pass,
            summary: format!(
                "wall_p01={:.2}mm (med={:.2}mm) >= {:?} floor {:.2}mm",
                wt.p01, wt.median, opts.material, min_wall_req
            ),
            hint: None,
        },
        None => CncCheck {
            id: "thin_wall_chatter",
            status: CncCheckStatus::Pass,
            summary: "wall thickness check skipped (insufficient opposing faces)".into(),
            hint: None,
        },
    });

    // 5. Standard metric drill size check
    let non_std: Vec<String> = bores
        .iter()
        .filter(|b| !is_standard_metric_drill(b.diameter))
        .map(|b| format!("Ø{:.3}mm", b.diameter))
        .collect();
    checks.push(if non_std.is_empty() {
        CncCheck {
            id: "standard_drill_size",
            status: CncCheckStatus::Pass,
            summary: if bores.is_empty() {
                "no bores to check".into()
            } else {
                format!("all {} bore(s) match standard metric drill/ream sizes", bores.len())
            },
            hint: None,
        }
    } else {
        CncCheck {
            id: "standard_drill_size",
            status: CncCheckStatus::Warn,
            summary: format!("non-standard bore diameter(s): {}", non_std.join(", ")),
            hint: Some("use standard 0.5mm/1.0mm drill increments or plan helical interpolation / boring bar".into()),
        }
    });

    // 6. Setup / approach-axis count & 3-axis ray-cast face accessibility
    let (estimated_setups, undercut_area_mm2, accessibility) = match opts.machine {
        CncMachine::ThreeAxis => {
            let acc = analyze_3axis_accessibility(&scaled);
            let setups = acc.setup_directions.len().max(1);
            let dirs_str: Vec<&str> = acc.setup_directions.iter().map(|d| d.label()).collect();
            let dirs_joined = dirs_str.join(", ");
            let scope_desc = format!(
                "{} machined face(s) excluding {} stock-envelope face(s)",
                acc.machined_faces, acc.stock_envelope_faces
            );
            checks.push(if acc.undercut_faces > 0 {
                CncCheck {
                    id: "setup_accessibility",
                    status: CncCheckStatus::Fail,
                    summary: format!(
                        "undercut detected on {}: {} face(s), {:.2} mm² inaccessible from ±X/±Y/±Z; {setups} setup(s) [{dirs_joined}] for remaining {}/{} machined faces ({scope_desc})",
                        opts.machine.label(),
                        acc.undercut_faces,
                        acc.inaccessible_area_mm2,
                        acc.accessible_faces,
                        acc.machined_faces
                    ),
                    hint: Some(
                        "eliminate internal overhangs/undercuts, add T-slot/lollipop tooling, or switch to 5-axis machining"
                            .into(),
                    ),
                }
            } else if setups <= 2 {
                CncCheck {
                    id: "setup_accessibility",
                    status: CncCheckStatus::Pass,
                    summary: format!(
                        "{setups} setup(s) on {} [{dirs_joined}] ({scope_desc}; 0 undercuts)",
                        opts.machine.label()
                    ),
                    hint: None,
                }
            } else {
                CncCheck {
                    id: "setup_accessibility",
                    status: CncCheckStatus::Warn,
                    summary: format!(
                        "{setups} setups required on {} [{dirs_joined}] ({scope_desc}; 0 undercuts)",
                        opts.machine.label()
                    ),
                    hint: Some(
                        "align pockets/features to fewer orthogonal faces or switch to 5-axis indexing"
                            .into(),
                    ),
                }
            });
            (setups, acc.inaccessible_area_mm2, Some(acc))
        }
        CncMachine::FiveAxis | CncMachine::Lathe => {
            let approach_axes = count_distinct_bore_axes(&bores);
            let setups = match opts.machine {
                CncMachine::FiveAxis => 1.max(if approach_axes > 3 { 2 } else { 1 }),
                CncMachine::Lathe => 1.max(approach_axes),
                CncMachine::ThreeAxis => unreachable!(),
            };
            checks.push(if setups <= 2 {
                CncCheck {
                    id: "setup_accessibility",
                    status: CncCheckStatus::Pass,
                    summary: format!(
                        "{setups} estimated setup(s) on {} ({approach_axes} bore axis/axes)",
                        opts.machine.label()
                    ),
                    hint: None,
                }
            } else {
                CncCheck {
                    id: "setup_accessibility",
                    status: CncCheckStatus::Warn,
                    summary: format!(
                        "{setups} setups required on {} ({approach_axes} distinct bore axes)",
                        opts.machine.label()
                    ),
                    hint: Some(
                        "align features to fewer orthogonal faces or switch to 5-axis indexing"
                            .into(),
                    ),
                }
            });
            (setups, 0.0, None)
        }
    };

    let overall = if checks.iter().any(|c| c.status == CncCheckStatus::Fail) {
        CncCheckStatus::Fail
    } else if checks.iter().any(|c| c.status == CncCheckStatus::Warn) {
        CncCheckStatus::Warn
    } else {
        CncCheckStatus::Pass
    };

    Ok(CncReport {
        part_name: part_name.to_string(),
        machine: opts.machine,
        material: opts.material,
        overall,
        size_mm: feats.size,
        bore_count: bores.len(),
        estimated_setups,
        undercut_area_mm2,
        accessibility,
        checks,
    })
}

/// Audit all non-empty parts of a [`Scene`], scaling from `scene.unit` to millimetres automatically
/// unless overridden via `opts.scale_to_mm`.
pub fn audit_cnc_scene(scene: &Scene, mut opts: CncOptions) -> Result<Vec<CncReport>> {
    if (opts.scale_to_mm - 1.0).abs() <= 1e-12 && scene.unit != Unit::Millimeter {
        opts.scale_to_mm = scene.unit.meters_per_unit() * 1000.0;
    }
    let mut reports = Vec::new();
    for name in scene.part_names() {
        if let Ok(part) = scene.get_part(&name) {
            if !part.verts.is_empty() && !part.faces.is_empty() {
                reports.push(audit_cnc_mesh(&name, part, opts)?);
            }
        }
    }
    if reports.is_empty() {
        return Err(CadError::InvalidGeometry("scene contains no parts".into()));
    }
    Ok(reports)
}

fn min_concave_fillet_radius(mesh: &PolyMesh) -> Option<f64> {
    let mut best: Option<f64> = None;
    for f in &mesh.faces {
        let Some(sr) = f.surface else { continue };
        // Concave cylindrical surfaces have `same_sense == false` (inward-pointing normal).
        if sr.same_sense {
            continue;
        }
        if let Some(AnalyticSurface::Cylinder { radius, .. }) = mesh.surfaces.get(sr.id as usize) {
            if radius.is_finite() && *radius > 1e-6 {
                best = Some(best.map_or(*radius, |cur| cur.min(*radius)));
            }
        }
    }
    best
}

fn count_sharp_concave_internal_edges(mesh: &PolyMesh) -> usize {
    let adj = mesh.build_adjacency();
    let mut count = 0usize;
    for (&(u, v), inc) in &adj.edge_faces {
        if inc.len() != 2 {
            continue;
        }
        let (f0, f1) = (inc[0], inc[1]);
        // Only count crisp plane-plane concave junctions (skip curved tessellation edges).
        let is_plane_pair = mesh.faces[f0]
            .surface
            .and_then(|sr| mesh.surfaces.get(sr.id as usize))
            .is_none_or(|s| matches!(s, AnalyticSurface::Plane { .. }))
            && mesh.faces[f1]
                .surface
                .and_then(|sr| mesh.surfaces.get(sr.id as usize))
                .is_none_or(|s| matches!(s, AnalyticSurface::Plane { .. }));
        if !is_plane_pair {
            continue;
        }
        let n0 = mesh.face_normal(f0);
        let n1 = mesh.face_normal(f1);
        if n0.dot(n1) > 0.35 {
            continue;
        }
        // Check concavity: centroid of f1 lies in the +n0 half-space relative to edge midpoint.
        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        let c1 = mesh.face_centroid(f1);
        if (c1 - mid).dot(n0) > 1e-4 {
            count += 1;
        }
    }
    count
}

fn is_standard_metric_drill(diameter_mm: f64) -> bool {
    if !diameter_mm.is_finite() || diameter_mm <= 0.0 {
        return false;
    }
    // Common metric drill/ream increments: 0.5 mm up to 25 mm, 1.0 mm above.
    let step = if diameter_mm <= 25.0 { 0.5 } else { 1.0 };
    let nearest = (diameter_mm / step).round() * step;
    if (diameter_mm - nearest).abs() <= 0.02 {
        return true;
    }
    // Also accept common ISO metric tap-drill sizes (M2..M12).
    const TAP_DRILLS: [f64; 10] = [1.6, 2.05, 2.5, 3.3, 4.2, 5.0, 6.8, 8.5, 10.2, 12.0];
    TAP_DRILLS
        .iter()
        .any(|&d| (diameter_mm - d).abs() <= 0.03)
}

fn count_distinct_bore_axes(bores: &[&sculta_core::features::CylindricalFeature]) -> usize {
    let mut axes: Vec<Vec3> = Vec::new();
    for b in bores {
        let a = Vec3::from_array(b.axis).normalized();
        if !axes.iter().any(|&prev| prev.dot(a).abs() > 0.995) {
            axes.push(a);
        }
    }
    axes.len()
}

/// Compact 76-byte ray-intersection triangle stored contiguously in BVH leaf order.
#[derive(Clone, Copy)]
struct HitTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    face_idx: u32,
}

/// Sample-side triangle metadata (only accessed sequentially per machined face).
#[derive(Clone, Copy)]
struct SampleTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    area: f64,
    face_idx: u32,
}

#[inline]
fn is_stock_envelope_face(mesh: &PolyMesh, fi: usize, normal: Vec3, bb: &Aabb, tol: f64) -> bool {
    const NORMAL_COS: f64 = 0.999;
    let verts = &mesh.faces[fi].verts;
    if verts.len() < 3 {
        return false;
    }
    if normal.x >= NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].x - bb.max.x).abs() <= tol);
    }
    if normal.x <= -NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].x - bb.min.x).abs() <= tol);
    }
    if normal.y >= NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].y - bb.max.y).abs() <= tol);
    }
    if normal.y <= -NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].y - bb.min.y).abs() <= tol);
    }
    if normal.z >= NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].z - bb.max.z).abs() <= tol);
    }
    if normal.z <= -NORMAL_COS {
        return verts.iter().all(|&vi| (mesh.verts[vi].z - bb.min.z).abs() <= tol);
    }
    false
}

/// Watertight 2D-projected axis-aligned ray-triangle intersection (`axis` in `0..3`).
/// Returns `true` iff the ray hits `tri` at `t > t_min`.
#[inline]
fn axis_ray_hits_tri(
    origin: Vec3,
    axis: usize,
    positive: bool,
    t_min: f64,
    tri: &HitTri,
) -> bool {
    const BARY_EPS: f64 = 1e-9;
    let (ou, ov, ow, au, av, aw, bu, bv, bw, cu, cv, cw) = match axis {
        0 => (
            origin.y, origin.z, origin.x, tri.a.y, tri.a.z, tri.a.x, tri.b.y, tri.b.z, tri.b.x,
            tri.c.y, tri.c.z, tri.c.x,
        ),
        1 => (
            origin.z, origin.x, origin.y, tri.a.z, tri.a.x, tri.a.y, tri.b.z, tri.b.x, tri.b.y,
            tri.c.z, tri.c.x, tri.c.y,
        ),
        _ => (
            origin.x, origin.y, origin.z, tri.a.x, tri.a.y, tri.a.z, tri.b.x, tri.b.y, tri.b.z,
            tri.c.x, tri.c.y, tri.c.z,
        ),
    };
    let area2 = (bu - au) * (cv - av) - (bv - av) * (cu - au);
    if area2.abs() < 1e-18 {
        return false;
    }
    let e0 = (bu - au) * (ov - av) - (bv - av) * (ou - au);
    let e1 = (cu - bu) * (ov - bv) - (cv - bv) * (ou - bu);
    let e2 = (au - cu) * (ov - cv) - (av - cv) * (ou - cu);
    let tol = BARY_EPS * area2.abs();
    let inside = if area2 > 0.0 {
        e0 >= -tol && e1 >= -tol && e2 >= -tol
    } else {
        e0 <= tol && e1 <= tol && e2 <= tol
    };
    if !inside {
        return false;
    }
    let w_hit = (e1 * aw + e2 * bw + e0 * cw) / area2;
    let t = if positive { w_hit - ow } else { ow - w_hit };
    t > t_min
}

struct RayQueryCtx<'a> {
    bvh: &'a Bvh4,
    ordered_tris: &'a [HitTri],
    normal_eps: f64,
    t_min: f64,
    ray_pad: f64,
}

/// Evaluate the 6-bit `{+Z, -Z, +X, -X, +Y, -Y}` visibility mask of a single surface sample `p`
/// with unit outward normal `n`.
#[inline]
fn sample_visibility_mask(p: Vec3, n: Vec3, self_face_idx: u32, ctx: &RayQueryCtx<'_>) -> u8 {
    // Allow flat floors (`n·d > 0`), sloped faces (`n·d > 0`), and vertical walls (`n·d == 0`).
    const OVERHANG_COS: f64 = -1e-3;
    let origin = p + n * ctx.normal_eps;
    let mut mask = 0u8;
    for dir in ApproachDir::ALL {
        if n.dot(dir.vec3()) < OVERHANG_COS {
            continue;
        }
        let (axis, positive) = dir.axis_and_sign();
        let clear = ctx
            .bvh
            .traverse_axis_ray(origin, axis, positive, ctx.ray_pad, |leaf| {
                for &ti in leaf {
                    let tri = &ctx.ordered_tris[ti as usize];
                    if tri.face_idx == self_face_idx {
                        continue;
                    }
                    if axis_ray_hits_tri(origin, axis, positive, ctx.t_min, tri) {
                        return false;
                    }
                }
                true
            });
        if clear {
            mask |= dir.bit();
        }
    }
    mask
}

/// Exact minimum-cardinality set cover over the 6 orthogonal approach directions.
/// Ties break canonically in preference order `[+Z, -Z, +X, -X, +Y, -Y]`.
fn solve_exact_min_setup_cover(mask_present: &[bool; 64]) -> Vec<ApproachDir> {
    let mut required: Vec<u8> = Vec::new();
    for (m, &present) in mask_present.iter().enumerate().skip(1) {
        if present {
            required.push(m as u8);
        }
    }
    if required.is_empty() {
        return vec![ApproachDir::PosZ];
    }
    // Check all 63 non-empty subsets in strictly increasing setup count (1..=6).
    // Within each cardinality, smaller bitmask integer prefers +Z < -Z < +X < -X < +Y < -Y.
    for k in 1u32..=6 {
        for combo in 1u8..64 {
            if combo.count_ones() != k {
                continue;
            }
            if required.iter().all(|&m| (m & combo) != 0) {
                return ApproachDir::ALL
                    .into_iter()
                    .filter(|d| (combo & d.bit()) != 0)
                    .collect();
            }
        }
    }
    vec![ApproachDir::PosZ]
}

/// Perform BVH-accelerated 3-axis ray-cast face accessibility, undercut detection, and exact
/// minimum setup-cover analysis on `mesh` (assumed to be scaled to millimetres).
pub fn analyze_3axis_accessibility(mesh: &PolyMesh) -> AccessibilityReport {
    const RULE: &str = "non-stock faces (excludes outer bounding-box envelope faces whose vertices lie on the part AABB with matching outward normal)";
    let total_faces = mesh.faces.len();
    let bb = mesh.aabb();
    let diag = bb.size().len().max(1e-6);
    let stock_tol = (1e-3 * diag).clamp(1e-4, 0.05);
    let normal_eps = (1e-4 * diag).clamp(1e-5, 2e-3);
    let t_min = 0.25 * normal_eps;
    let ray_pad = 1e-6 * diag;

    let mut is_machined_face = vec![false; total_faces];
    let mut stock_envelope_faces = 0usize;
    let mut machined_faces = 0usize;
    let mut face_sample_ranges: Vec<(usize, usize)> = vec![(0, 0); total_faces];
    let mut hit_tris: Vec<HitTri> = Vec::with_capacity(total_faces);
    let mut tri_aabbs: Vec<Aabb> = Vec::with_capacity(total_faces);
    let mut tri_centers: Vec<Vec3> = Vec::with_capacity(total_faces);
    let mut sample_tris: Vec<SampleTri> = Vec::with_capacity(total_faces);
    let mut total_machined_area = 0.0f64;

    for (fi, face) in mesh.faces.iter().enumerate() {
        let nverts = face.verts.len();
        if nverts < 3 {
            continue;
        }
        let s_start = sample_tris.len();
        if nverts == 3 {
            // Fast path: zero allocations for triangle meshes (e.g. 50k-tri parts).
            let a = mesh.verts[face.verts[0]];
            let b = mesh.verts[face.verts[1]];
            let c = mesh.verts[face.verts[2]];
            let cross = (b - a).cross(c - a);
            let len = cross.len();
            if len <= 1e-14 {
                continue;
            }
            let n = cross * (1.0 / len);
            let stock = is_stock_envelope_face(mesh, fi, n, &bb, stock_tol);
            if stock {
                stock_envelope_faces += 1;
            } else {
                is_machined_face[fi] = true;
                machined_faces += 1;
                let area = 0.5 * len;
                total_machined_area += area;
                sample_tris.push(SampleTri {
                    a,
                    b,
                    c,
                    normal: n,
                    area,
                    face_idx: fi as u32,
                });
            }
            let mut tbb = Aabb::empty();
            tbb.include(a);
            tbb.include(b);
            tbb.include(c);
            hit_tris.push(HitTri {
                a,
                b,
                c,
                face_idx: fi as u32,
            });
            tri_aabbs.push(tbb);
            tri_centers.push(a + b + c);
        } else {
            let fn_raw = mesh.face_normal(fi);
            let fn_len = fn_raw.len();
            if fn_len <= 1e-14 {
                continue;
            }
            let f_normal = fn_raw * (1.0 / fn_len);
            let stock = is_stock_envelope_face(mesh, fi, f_normal, &bb, stock_tol);
            if stock {
                stock_envelope_faces += 1;
            } else {
                is_machined_face[fi] = true;
                machined_faces += 1;
            }
            for [ia, ib, ic] in mesh.triangulate_face(fi) {
                let a = mesh.verts[ia];
                let b = mesh.verts[ib];
                let c = mesh.verts[ic];
                let cross = (b - a).cross(c - a);
                let len = cross.len();
                if len <= 1e-14 {
                    continue;
                }
                let area = 0.5 * len;
                let mut tbb = Aabb::empty();
                tbb.include(a);
                tbb.include(b);
                tbb.include(c);
                hit_tris.push(HitTri {
                    a,
                    b,
                    c,
                    face_idx: fi as u32,
                });
                tri_aabbs.push(tbb);
                tri_centers.push(a + b + c);
                if !stock {
                    total_machined_area += area;
                    sample_tris.push(SampleTri {
                        a,
                        b,
                        c,
                        normal: cross * (1.0 / len),
                        area,
                        face_idx: fi as u32,
                    });
                }
            }
        }
        face_sample_ranges[fi] = (s_start, sample_tris.len());
    }

    if hit_tris.is_empty() || machined_faces == 0 {
        return AccessibilityReport {
            machined_face_rule: RULE.to_string(),
            total_faces,
            stock_envelope_faces,
            machined_faces: 0,
            accessible_faces: 0,
            undercut_faces: 0,
            total_machined_area_mm2: 0.0,
            inaccessible_area_mm2: 0.0,
            setup_directions: vec![ApproachDir::PosZ],
            face_masks: Vec::new(),
        };
    }

    let mut bvh = Bvh4::build(hit_tris.len(), |i| tri_aabbs[i], |i| tri_centers[i]);
    // Permute triangles into BVH leaf order so every leaf visit touches one contiguous cache line.
    let ordered_tris: Vec<HitTri> = bvh
        .indices
        .iter()
        .map(|&idx| hit_tris[idx as usize])
        .collect();
    for (pos, slot) in bvh.indices.iter_mut().enumerate() {
        *slot = pos as u32;
    }

    let ray_ctx = RayQueryCtx {
        bvh: &bvh,
        ordered_tris: &ordered_tris,
        normal_eps,
        t_min,
        ray_pad,
    };

    // Subdivide large coarse triangles into uniform barycentric sub-triangles for accurate
    // partial-occlusion area measurement while keeping dense meshes (>= 2k tris) at 1 sample/tri.
    let adaptive_subdiv = hit_tris.len() <= 2_000 && total_machined_area > 1e-12;
    let target_cell_area = 0.002 * total_machined_area;

    let mut mask_present = [false; 64];
    let mut face_masks = Vec::with_capacity(machined_faces);
    let mut accessible_faces = 0usize;
    let mut undercut_faces = 0usize;
    let mut total_inaccessible_area = 0.0f64;

    for fi in 0..total_faces {
        if !is_machined_face[fi] {
            continue;
        }
        let (s_start, s_end) = face_sample_ranges[fi];
        if s_start == s_end {
            continue;
        }
        let mut face_area = 0.0f64;
        let mut face_inacc_area = 0.0f64;
        let mut common_mask = 0x3Fu8;
        let mut union_mask = 0u8;
        let mut any_accessible = false;

        for tri in &sample_tris[s_start..s_end] {
            face_area += tri.area;
            let k = if adaptive_subdiv && tri.area > target_cell_area {
                ((tri.area / target_cell_area).sqrt().ceil() as usize).clamp(1, 8)
            } else {
                1
            };
            if k == 1 {
                let c = (tri.a + tri.b + tri.c) * (1.0 / 3.0);
                let m = sample_visibility_mask(c, tri.normal, tri.face_idx, &ray_ctx);
                if m == 0 {
                    face_inacc_area += tri.area;
                } else {
                    any_accessible = true;
                    common_mask &= m;
                    union_mask |= m;
                    mask_present[m as usize] = true;
                }
            } else {
                let kf = k as f64;
                let sub_area = tri.area / (kf * kf);
                for i in 0..k {
                    for j in 0..(k - i) {
                        // Upward sub-triangle centroid
                        let u = (i as f64 + 1.0 / 3.0) / kf;
                        let v = (j as f64 + 1.0 / 3.0) / kf;
                        let w = 1.0 - u - v;
                        let p = tri.a * w + tri.b * u + tri.c * v;
                        let m = sample_visibility_mask(p, tri.normal, tri.face_idx, &ray_ctx);
                        if m == 0 {
                            face_inacc_area += sub_area;
                        } else {
                            any_accessible = true;
                            common_mask &= m;
                            union_mask |= m;
                            mask_present[m as usize] = true;
                        }
                        // Downward sub-triangle centroid
                        if j + 1 < k - i {
                            let u2 = (i as f64 + 2.0 / 3.0) / kf;
                            let v2 = (j as f64 + 2.0 / 3.0) / kf;
                            let w2 = 1.0 - u2 - v2;
                            let p2 = tri.a * w2 + tri.b * u2 + tri.c * v2;
                            let m2 = sample_visibility_mask(p2, tri.normal, tri.face_idx, &ray_ctx);
                            if m2 == 0 {
                                face_inacc_area += sub_area;
                            } else {
                                any_accessible = true;
                                common_mask &= m2;
                                union_mask |= m2;
                                mask_present[m2 as usize] = true;
                            }
                        }
                    }
                }
            }
        }

        let dir_mask = if !any_accessible {
            0
        } else if common_mask != 0 {
            common_mask
        } else {
            union_mask
        };
        let is_undercut = face_inacc_area > 1e-4 * face_area.max(1e-6);
        if is_undercut {
            undercut_faces += 1;
        } else {
            accessible_faces += 1;
        }
        total_inaccessible_area += face_inacc_area;
        face_masks.push(FaceAccessibility {
            face_index: fi,
            area_mm2: face_area,
            inaccessible_area_mm2: face_inacc_area,
            dir_mask,
            is_undercut,
        });
    }

    let setup_directions = solve_exact_min_setup_cover(&mask_present);

    AccessibilityReport {
        machined_face_rule: RULE.to_string(),
        total_faces,
        stock_envelope_faces,
        machined_faces,
        accessible_faces,
        undercut_faces,
        total_machined_area_mm2: total_machined_area,
        inaccessible_area_mm2: total_inaccessible_area,
        setup_directions,
        face_masks,
    }
}
