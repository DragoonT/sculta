//! Declarative feature & bore metrology verification gate on exported meshes (#881, #882).
//!
//! Combines `sculta_core::features::MeshFeatures` cylindrical bore extraction with active BVH
//! axial (through vs blind depth) and radial diameter probes, plus strict 1-to-1 matching so
//! multiple requirements can never be satisfied by the same hole.

use crate::bvh::TriBvh;
use crate::calibration::{
    resolve_bore_fit, BoreOrientation, FitCalibrationProfile, FitResolution,
};
use sculta_core::features::extract_features;
use sculta_core::math::Vec3;
use sculta_core::PolyMesh;
use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_units_mm() -> String {
    "mm".to_string()
}

fn default_tol_mm() -> f64 {
    0.05
}

fn default_true() -> bool {
    true
}

fn default_axis() -> BoreAxis {
    BoreAxis::Label("z".to_string())
}

fn default_kind() -> BoreKind {
    BoreKind::Through
}

/// Bore axis specification: `"x" | "y" | "z"` (case-insensitive) or a 3D unit vector `[ax, ay, az]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BoreAxis {
    Label(String),
    Vector([f64; 3]),
}

impl BoreAxis {
    pub fn to_unit_vec(&self) -> Result<Vec3, String> {
        let v = match self {
            Self::Label(s) => match s.trim().to_ascii_lowercase().as_str() {
                "x" | "+x" | "-x" => Vec3::X,
                "y" | "+y" | "-y" => Vec3::Y,
                "z" | "+z" | "-z" => Vec3::Z,
                other => {
                    return Err(format!(
                        "invalid bore axis '{other}' (expected x, y, z, or [ax, ay, az])"
                    ))
                }
            },
            Self::Vector([x, y, z]) => Vec3::new(*x, *y, *z),
        };
        if !v.is_finite() || v.len_sq() <= 1e-18 {
            return Err("bore axis vector must be finite and non-zero".into());
        }
        Ok(v.normalized())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoreKind {
    Through,
    Blind,
}

impl BoreKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Through => "through",
            Self::Blind => "blind",
        }
    }
}

/// Declarative bore verification requirement in the exported coordinate frame (mm).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoreRequirement {
    pub id: String,
    #[serde(default = "default_axis")]
    pub axis: BoreAxis,
    /// Expected bore center in mm: `[u, v]` (e.g. `[x, y]` for Z-axis bores) or `[x, y, z]`.
    pub center_mm: Vec<f64>,
    #[serde(default = "default_tol_mm")]
    pub pos_tol_mm: f64,
    /// Explicit expected bore diameter in mm (optional when `nominal_shaft_diameter_mm` is set).
    #[serde(default)]
    pub diameter_mm: Option<f64>,
    /// Optional nominal mating shaft diameter in mm for calibrated fit resolution (#882).
    #[serde(default)]
    pub nominal_shaft_diameter_mm: Option<f64>,
    /// Optional radial clearance per side in mm paired with `nominal_shaft_diameter_mm` (#882).
    #[serde(default)]
    pub radial_clearance_mm: Option<f64>,
    #[serde(default = "default_tol_mm")]
    pub diameter_tol_mm: f64,
    #[serde(default = "default_kind")]
    pub kind: BoreKind,
    /// Optional expected blind depth in mm (evaluated when `kind == blind`).
    #[serde(default)]
    pub depth_mm: Option<f64>,
    #[serde(default)]
    pub depth_tol_mm: Option<f64>,
    #[serde(default = "default_true")]
    pub required: bool,
}

/// Optional overall bounding-box size requirement in mm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BboxRequirement {
    pub size_mm: [f64; 3],
    #[serde(default = "default_tol_mm")]
    pub tol_mm: f64,
    #[serde(default = "default_true")]
    pub required: bool,
}

/// Declarative JSON spec contract passed via `--spec` or MCP `print_check`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecContract {
    #[serde(default = "default_units_mm")]
    pub units: String,
    #[serde(default)]
    pub bores: Vec<BoreRequirement>,
    #[serde(default)]
    pub bbox_mm: Option<BboxRequirement>,
}

impl SpecContract {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let contract: Self =
            serde_json::from_str(raw).map_err(|e| format!("invalid spec JSON: {e}"))?;
        contract.validate()?;
        Ok(contract)
    }

    pub fn from_value(v: &serde_json::Value) -> Result<Self, String> {
        let contract: Self =
            serde_json::from_value(v.clone()).map_err(|e| format!("invalid spec object: {e}"))?;
        contract.validate()?;
        Ok(contract)
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading spec '{}': {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.units.trim().eq_ignore_ascii_case("mm") {
            return Err(format!("spec units must be 'mm' (got '{}')", self.units));
        }
        if self.bores.is_empty() && self.bbox_mm.is_none() {
            return Err("spec must contain at least one bore or bbox_mm requirement".into());
        }
        let mut seen_ids = std::collections::HashSet::new();
        for (idx, b) in self.bores.iter().enumerate() {
            if b.id.trim().is_empty() {
                return Err(format!("spec bore[{idx}] has empty id"));
            }
            if !seen_ids.insert(b.id.clone()) {
                return Err(format!("spec contains duplicate bore id '{}'", b.id));
            }
            let _ = b.axis.to_unit_vec()?;
            if b.center_mm.len() != 2 && b.center_mm.len() != 3 {
                return Err(format!(
                    "spec bore '{}' center_mm must have 2 or 3 coordinates",
                    b.id
                ));
            }
            if b.center_mm.iter().any(|c| !c.is_finite()) {
                return Err(format!("spec bore '{}' center_mm must be finite", b.id));
            }
            if !b.pos_tol_mm.is_finite() || b.pos_tol_mm < 0.0 {
                return Err(format!("spec bore '{}' pos_tol_mm must be >= 0", b.id));
            }
            if !b.diameter_tol_mm.is_finite() || b.diameter_tol_mm < 0.0 {
                return Err(format!("spec bore '{}' diameter_tol_mm must be >= 0", b.id));
            }
            if b.diameter_mm.is_none() && b.nominal_shaft_diameter_mm.is_none() {
                return Err(format!(
                    "spec bore '{}' must set either diameter_mm or nominal_shaft_diameter_mm",
                    b.id
                ));
            }
            if let Some(d) = b.diameter_mm {
                if !d.is_finite() || d <= 0.0 {
                    return Err(format!("spec bore '{}' diameter_mm must be > 0", b.id));
                }
            }
            if let Some(d) = b.nominal_shaft_diameter_mm {
                if !d.is_finite() || d <= 0.0 {
                    return Err(format!(
                        "spec bore '{}' nominal_shaft_diameter_mm must be > 0",
                        b.id
                    ));
                }
            }
            if let Some(dep) = b.depth_mm {
                if !dep.is_finite() || dep <= 0.0 {
                    return Err(format!("spec bore '{}' depth_mm must be > 0", b.id));
                }
            }
        }
        if let Some(ref bb) = self.bbox_mm {
            if bb.size_mm.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err("spec bbox_mm.size_mm components must be finite and > 0".into());
            }
            if !bb.tol_mm.is_finite() || bb.tol_mm < 0.0 {
                return Err("spec bbox_mm.tol_mm must be finite and >= 0".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureCheckStatus {
    Pass,
    Fail,
    Unchecked,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedBoreValues {
    pub axis: [f64; 3],
    pub center_mm: Vec<f64>,
    pub pos_tol_mm: f64,
    pub diameter_mm: f64,
    pub diameter_tol_mm: f64,
    pub kind: BoreKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_tol_mm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeasuredBoreValues {
    pub axis: [f64; 3],
    pub center_mm: [f64; 3],
    pub diameter_mm: f64,
    pub kind: BoreKind,
    pub through: bool,
    pub depth_mm: f64,
    pub arc_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoreErrors {
    pub position_error_mm: f64,
    pub delta_mm: [f64; 3],
    pub diameter_error_mm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_error_mm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureCheckResult {
    pub id: String,
    pub kind: String,
    pub status: FeatureCheckStatus,
    pub required: bool,
    pub units: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<ExpectedBoreValues>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measured: Option<MeasuredBoreValues>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub errors: Option<BoreErrors>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitResolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UncheckedFeature {
    pub id: String,
    pub reason: String,
}

/// Complete verification report for a [`SpecContract`] on an exported mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecReport {
    pub passed: bool,
    pub units: String,
    pub checked_count: usize,
    pub passed_count: usize,
    pub failed_count: usize,
    pub unchecked_count: usize,
    pub detected_bore_count: usize,
    pub features: Vec<FeatureCheckResult>,
    pub unchecked: Vec<UncheckedFeature>,
}

/// Context needed to resolve calibrated fit allowances when a bore spec uses nominal shaft + clearance.
#[derive(Debug, Clone, Copy)]
pub struct SpecEvalContext<'a> {
    pub printer_id: &'a str,
    pub nozzle_mm: f64,
    pub material_id: &'a str,
    pub calibration: Option<&'a FitCalibrationProfile>,
}

#[derive(Debug, Clone)]
struct DetectedBore {
    axis: Vec3,
    center: Vec3,
    diameter: f64,
    through: bool,
    depth: f64,
    arc_deg: f64,
}

/// Build an orthonormal basis `(u, v)` perpendicular to unit `axis`.
fn perp_basis(axis: Vec3) -> (Vec3, Vec3) {
    let ref_v = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(ref_v).normalized();
    let v = axis.cross(u).normalized();
    (u, v)
}

/// Probe a candidate cylindrical bore with active BVH axial & radial rays to determine
/// exact through-vs-blind status, measured depth, and median radial diameter.
fn probe_detected_bore(
    mesh: &PolyMesh,
    bvh: &TriBvh,
    center: Vec3,
    axis: Vec3,
    est_radius: f64,
    est_height: f64,
    arc_deg: f64,
) -> DetectedBore {
    let ax = axis.normalized();
    let (u, v) = perp_basis(ax);

    // Project all mesh vertices onto `ax` so ray reach adapts to actual part extent (never a fixed cap).
    let (mut t_min, mut t_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in &mesh.verts {
        let t = p.dot(ax);
        t_min = t_min.min(t);
        t_max = t_max.max(t);
    }
    let part_span = (t_max - t_min).max(est_height).max(1.0);
    let ray_reach = part_span + 2.0;

    // 1. Axial through-vs-blind probe: cast rays from `center` and 4 small jitter offsets along +ax and -ax.
    let jitter = (est_radius * 0.15).min(0.25);
    let offsets = [
        Vec3::ZERO,
        u * jitter,
        -u * jitter,
        v * jitter,
        -v * jitter,
    ];
    let mut pos_hits = Vec::new();
    let mut neg_hits = Vec::new();
    for off in offsets {
        let orig = center + off;
        if let Some(hit) = bvh.raycast(orig, ax, None) {
            if hit.t >= 1e-4 && hit.t <= ray_reach {
                pos_hits.push(hit.t);
            }
        }
        if let Some(hit) = bvh.raycast(orig, -ax, None) {
            if hit.t >= 1e-4 && hit.t <= ray_reach {
                neg_hits.push(hit.t);
            }
        }
    }

    let pos_blocked = pos_hits.len() >= 3;
    let neg_blocked = neg_hits.len() >= 3;
    let through = !pos_blocked && !neg_blocked;

    let median = |vals: &mut Vec<f64>| -> f64 {
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    };

    let depth = if through {
        est_height.max(1e-6)
    } else if pos_blocked && !neg_blocked {
        let floor_t = center.dot(ax) + median(&mut pos_hits);
        (floor_t - t_min).max(est_height)
    } else if neg_blocked && !pos_blocked {
        let floor_t = center.dot(ax) - median(&mut neg_hits);
        (t_max - floor_t).max(est_height)
    } else {
        est_height
    };

    // 2. Median-of-3-station radial ring probe to cross-check bore diameter immune to tessellation seams.
    let mut radial_samples = Vec::new();
    let probe_max = est_radius * 1.5 + 1.0;
    let half_h = (est_height * 0.3).min(depth * 0.3);
    for &dz in &[-half_h, 0.0, half_h] {
        let station = center + ax * dz;
        for k in 0..16 {
            let ang = std::f64::consts::TAU * (k as f64 + 0.13) / 16.0;
            let (s, c) = ang.sin_cos();
            let dir = u * c + v * s;
            if let Some(hit) = bvh.raycast(station, dir, None) {
                if hit.t >= 1e-4
                    && hit.t <= probe_max
                    && (hit.t - est_radius).abs() <= est_radius * 0.25 + 0.2
                {
                    radial_samples.push(hit.t);
                }
            }
        }
    }
    let measured_diameter = if radial_samples.len() >= 8 {
        // Use the fitted feature diameter when radial samples agree closely (fitted circle avoids
        // polygonal apothem bias on coarse 24-32-segment STL holes); otherwise report radial median.
        let med_d = 2.0 * median(&mut radial_samples);
        let fit_d = 2.0 * est_radius;
        if (med_d - fit_d).abs() <= fit_d * 0.05 + 0.05 {
            fit_d
        } else {
            med_d
        }
    } else {
        2.0 * est_radius
    };

    DetectedBore {
        axis: ax,
        center,
        diameter: measured_diameter,
        through,
        depth,
        arc_deg,
    }
}

/// Evaluate a [`SpecContract`] against a mm-scaled [`PolyMesh`] in the mesh's exact coordinate frame (#881, #882).
pub fn verify_spec_on_mesh(
    mesh: &PolyMesh,
    contract: &SpecContract,
    ctx: Option<SpecEvalContext<'_>>,
) -> SpecReport {
    let mut results = Vec::new();
    let mut unchecked = Vec::new();

    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        for b in &contract.bores {
            let reason = "mesh is empty; bore could not be measured".to_string();
            unchecked.push(UncheckedFeature {
                id: b.id.clone(),
                reason: reason.clone(),
            });
            results.push(FeatureCheckResult {
                id: b.id.clone(),
                kind: "bore".into(),
                status: FeatureCheckStatus::Unchecked,
                required: b.required,
                units: "mm".into(),
                expected: None,
                measured: None,
                errors: None,
                fit: None,
                reason: Some(reason),
            });
        }
        return SpecReport {
            passed: false,
            units: "mm".into(),
            checked_count: 0,
            passed_count: 0,
            failed_count: 0,
            unchecked_count: unchecked.len(),
            detected_bore_count: 0,
            features: results,
            unchecked,
        };
    }

    // Optional bbox_mm check.
    if let Some(ref bb_req) = contract.bbox_mm {
        let sz = mesh.aabb().size().to_array();
        let err = [
            sz[0] - bb_req.size_mm[0],
            sz[1] - bb_req.size_mm[1],
            sz[2] - bb_req.size_mm[2],
        ];
        let max_err = err.iter().map(|e| e.abs()).fold(0.0_f64, f64::max);
        let ok = max_err <= bb_req.tol_mm + 1e-9;
        results.push(FeatureCheckResult {
            id: "bbox_mm".into(),
            kind: "bbox".into(),
            status: if ok {
                FeatureCheckStatus::Pass
            } else {
                FeatureCheckStatus::Fail
            },
            required: bb_req.required,
            units: "mm".into(),
            expected: None,
            measured: None,
            errors: Some(BoreErrors {
                position_error_mm: max_err,
                delta_mm: err,
                diameter_error_mm: 0.0,
                depth_error_mm: None,
            }),
            fit: None,
            reason: if ok {
                None
            } else {
                Some(format!(
                    "bbox size [{:.3}, {:.3}, {:.3}] mm deviates by {:.4} mm from [{:.3}, {:.3}, {:.3}] ±{:.3} mm",
                    sz[0], sz[1], sz[2], max_err, bb_req.size_mm[0], bb_req.size_mm[1], bb_req.size_mm[2], bb_req.tol_mm
                ))
            },
        });
    }

    // Extract cylindrical bores from the mesh (works on raw STL / OBJ / 3MF / GLB / Sculta).
    let features = extract_features(mesh);
    let bvh = TriBvh::build(mesh);
    let detected: Vec<DetectedBore> = features
        .cylinders
        .iter()
        .filter(|c| c.kind == "bore")
        .map(|c| {
            probe_detected_bore(
                mesh,
                &bvh,
                Vec3::from_array(c.center),
                Vec3::from_array(c.axis),
                c.radius,
                c.height,
                c.arc_deg,
            )
        })
        .collect();

    // Precompute perpendicular center error between requirement `b` and detected bore `d`.
    let perp_delta = |req_ax: Vec3, req_center: &[f64], det_center: Vec3| -> (Vec3, f64) {
        if req_center.len() == 2 {
            // Interpret [u, v] as the two axes perpendicular to canonical X/Y/Z axis.
            let target = if req_ax.z.abs() >= 0.99 {
                Vec3::new(req_center[0], req_center[1], det_center.z)
            } else if req_ax.x.abs() >= 0.99 {
                Vec3::new(det_center.x, req_center[0], req_center[1])
            } else if req_ax.y.abs() >= 0.99 {
                Vec3::new(req_center[0], det_center.y, req_center[1])
            } else {
                let (u, v) = perp_basis(req_ax);
                u * req_center[0] + v * req_center[1] + req_ax * det_center.dot(req_ax)
            };
            let diff = det_center - target;
            let perp = diff - req_ax * diff.dot(req_ax);
            (perp, perp.len())
        } else {
            let target = Vec3::new(req_center[0], req_center[1], req_center[2]);
            let diff = det_center - target;
            let perp = diff - req_ax * diff.dot(req_ax);
            (perp, perp.len())
        }
    };

    // Strict 1-to-1 matching: evaluate all compatible (req_idx, det_idx) pairs ordered by
    // (pos_error, diameter_error) so closest valid pairs claim their holes first, guaranteeing
    // two requirements can never share the same measured bore.
    struct ResolvedReq {
        axis: Vec3,
        expected_diameter: f64,
        fit: Option<FitResolution>,
        unchecked_reason: Option<String>,
    }

    let mut resolved_reqs = Vec::with_capacity(contract.bores.len());
    for req in &contract.bores {
        let axis = match req.axis.to_unit_vec() {
            Ok(a) => a,
            Err(e) => {
                resolved_reqs.push(ResolvedReq {
                    axis: Vec3::Z,
                    expected_diameter: req.diameter_mm.unwrap_or(0.0),
                    fit: None,
                    unchecked_reason: Some(e),
                });
                continue;
            }
        };
        let mut fit_res = None;
        let expected_diameter = if let Some(shaft_d) = req.nominal_shaft_diameter_mm {
            let radial_clr = req.radial_clearance_mm.unwrap_or(0.0);
            let orient = BoreOrientation::from_axis(axis);
            let (pid, noz, mid, cal) = match ctx {
                Some(c) => (c.printer_id, c.nozzle_mm, c.material_id, c.calibration),
                None => ("unknown", 0.4, "unknown", None),
            };
            match resolve_bore_fit(cal, pid, noz, mid, orient, shaft_d, radial_clr) {
                Ok(fr) => {
                    let target_d = req.diameter_mm.unwrap_or(fr.compensated_cutter_diameter_mm);
                    fit_res = Some(fr);
                    target_d
                }
                Err(e) => {
                    resolved_reqs.push(ResolvedReq {
                        axis,
                        expected_diameter: 0.0,
                        fit: None,
                        unchecked_reason: Some(e),
                    });
                    continue;
                }
            }
        } else {
            req.diameter_mm.unwrap_or(0.0)
        };
        resolved_reqs.push(ResolvedReq {
            axis,
            expected_diameter,
            fit: fit_res,
            unchecked_reason: None,
        });
    }

    let mut pairs: Vec<(usize, usize, f64, f64)> = Vec::new();
    for (ri, req) in contract.bores.iter().enumerate() {
        let r = &resolved_reqs[ri];
        if r.unchecked_reason.is_some() {
            continue;
        }
        for (di, det) in detected.iter().enumerate() {
            if det.axis.dot(r.axis).abs() < 0.99 {
                continue;
            }
            let (_, pos_err) = perp_delta(r.axis, &req.center_mm, det.center);
            let diam_err = (det.diameter - r.expected_diameter).abs();
            pairs.push((ri, di, pos_err, diam_err));
        }
    }
    pairs.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.3.total_cmp(&b.3)));

    let mut req_match: Vec<Option<usize>> = vec![None; contract.bores.len()];
    let mut det_used = vec![false; detected.len()];
    for (ri, di, _, _) in pairs {
        if req_match[ri].is_none() && !det_used[di] {
            req_match[ri] = Some(di);
            det_used[di] = true;
        }
    }

    for (ri, req) in contract.bores.iter().enumerate() {
        let r = &resolved_reqs[ri];
        if let Some(ref reason) = r.unchecked_reason {
            unchecked.push(UncheckedFeature {
                id: req.id.clone(),
                reason: reason.clone(),
            });
            results.push(FeatureCheckResult {
                id: req.id.clone(),
                kind: "bore".into(),
                status: FeatureCheckStatus::Unchecked,
                required: req.required,
                units: "mm".into(),
                expected: None,
                measured: None,
                errors: None,
                fit: r.fit.clone(),
                reason: Some(reason.clone()),
            });
            continue;
        }

        let expected = ExpectedBoreValues {
            axis: r.axis.to_array(),
            center_mm: req.center_mm.clone(),
            pos_tol_mm: req.pos_tol_mm,
            diameter_mm: r.expected_diameter,
            diameter_tol_mm: req.diameter_tol_mm,
            kind: req.kind,
            depth_mm: req.depth_mm,
            depth_tol_mm: req.depth_tol_mm,
        };

        let Some(di) = req_match[ri] else {
            let reason = format!(
                "no unmatched bore parallel to [{:.2}, {:.2}, {:.2}] found (detected {} total bore(s))",
                r.axis.x,
                r.axis.y,
                r.axis.z,
                detected.len()
            );
            results.push(FeatureCheckResult {
                id: req.id.clone(),
                kind: "bore".into(),
                status: FeatureCheckStatus::Fail,
                required: req.required,
                units: "mm".into(),
                expected: Some(expected),
                measured: None,
                errors: None,
                fit: r.fit.clone(),
                reason: Some(reason),
            });
            continue;
        };

        let det = &detected[di];
        let (delta_vec, pos_err) = perp_delta(r.axis, &req.center_mm, det.center);
        let diam_err = det.diameter - r.expected_diameter;
        let measured_kind = if det.through {
            BoreKind::Through
        } else {
            BoreKind::Blind
        };
        let depth_err = req.depth_mm.map(|exp_d| det.depth - exp_d);

        let mut fail_reasons = Vec::new();
        if pos_err > req.pos_tol_mm + 1e-9 {
            fail_reasons.push(format!(
                "center offset {:.4} mm (delta [{:.4}, {:.4}, {:.4}] mm) exceeds ±{:.4} mm",
                pos_err, delta_vec.x, delta_vec.y, delta_vec.z, req.pos_tol_mm
            ));
        }
        if diam_err.abs() > req.diameter_tol_mm + 1e-9 {
            fail_reasons.push(format!(
                "diameter {:.4} mm deviates by {:+.4} mm from {:.4} ±{:.4} mm",
                det.diameter, diam_err, r.expected_diameter, req.diameter_tol_mm
            ));
        }
        if measured_kind != req.kind {
            fail_reasons.push(format!(
                "bore is {} (depth {:.3} mm), expected {}",
                measured_kind.as_str(),
                det.depth,
                req.kind.as_str()
            ));
        }
        if req.kind == BoreKind::Blind {
            if let (Some(exp_depth), Some(d_err)) = (req.depth_mm, depth_err) {
                let dtol = req.depth_tol_mm.unwrap_or(req.diameter_tol_mm);
                if d_err.abs() > dtol + 1e-9 {
                    fail_reasons.push(format!(
                        "blind depth {:.4} mm deviates by {:+.4} mm from {:.4} ±{:.4} mm",
                        det.depth, d_err, exp_depth, dtol
                    ));
                }
            }
        }

        let status = if fail_reasons.is_empty() {
            FeatureCheckStatus::Pass
        } else {
            FeatureCheckStatus::Fail
        };

        results.push(FeatureCheckResult {
            id: req.id.clone(),
            kind: "bore".into(),
            status,
            required: req.required,
            units: "mm".into(),
            expected: Some(expected),
            measured: Some(MeasuredBoreValues {
                axis: det.axis.to_array(),
                center_mm: det.center.to_array(),
                diameter_mm: det.diameter,
                kind: measured_kind,
                through: det.through,
                depth_mm: det.depth,
                arc_deg: det.arc_deg,
            }),
            errors: Some(BoreErrors {
                position_error_mm: pos_err,
                delta_mm: delta_vec.to_array(),
                diameter_error_mm: diam_err,
                depth_error_mm: depth_err,
            }),
            fit: r.fit.clone(),
            reason: if fail_reasons.is_empty() {
                None
            } else {
                Some(fail_reasons.join("; "))
            },
        });
    }

    let passed_count = results
        .iter()
        .filter(|r| r.status == FeatureCheckStatus::Pass)
        .count();
    let failed_count = results
        .iter()
        .filter(|r| r.status == FeatureCheckStatus::Fail)
        .count();
    let unchecked_count = results
        .iter()
        .filter(|r| r.status == FeatureCheckStatus::Unchecked)
        .count();
    let checked_count = passed_count + failed_count;
    let passed = !results
        .iter()
        .any(|r| r.required && r.status != FeatureCheckStatus::Pass);

    SpecReport {
        passed,
        units: "mm".into(),
        checked_count,
        passed_count,
        failed_count,
        unchecked_count,
        detected_bore_count: detected.len(),
        features: results,
        unchecked,
    }
}
