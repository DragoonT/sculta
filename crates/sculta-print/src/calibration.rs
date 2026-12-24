//! Local measured fit-allowance calibration profiles keyed by printer, nozzle,
//! material, and bore orientation (#882).
//!
//! Keeps mechanical fit requirements (nominal shaft diameter + radial clearance per side)
//! strictly separate from process-specific diametral bore undersize compensation, and
//! surfaces missing calibration explicitly without cross-inheriting across orientations.

use crate::profiles::{get_material, get_printer};
use sculta_core::math::Vec3;
use serde::{Deserialize, Serialize};
use std::path::Path;

fn default_units_mm() -> String {
    "mm".to_string()
}

/// Bore axis orientation relative to the build plate Z axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoreOrientation {
    /// Bore axis parallel to build Z (typically within ~5° of vertical).
    Vertical,
    /// Bore axis parallel to XY build plane (perpendicular to Z).
    Horizontal,
    /// Bore axis neither vertical nor horizontal.
    Angled,
}

impl BoreOrientation {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vertical" | "v" | "z" => Ok(Self::Vertical),
            "horizontal" | "h" | "xy" | "x" | "y" => Ok(Self::Horizontal),
            "angled" | "oblique" => Ok(Self::Angled),
            other => Err(format!(
                "invalid bore orientation '{other}' (expected vertical, horizontal, or angled)"
            )),
        }
    }

    pub fn from_axis(axis: Vec3) -> Self {
        let len = axis.len();
        if !len.is_finite() || len <= 1e-12 {
            return Self::Angled;
        }
        let az = (axis.z / len).abs();
        if az >= 0.996 {
            Self::Vertical
        } else if az <= 0.087 {
            Self::Horizontal
        } else {
            Self::Angled
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vertical => "vertical",
            Self::Horizontal => "horizontal",
            Self::Angled => "angled",
        }
    }
}

/// One measured bore-undersize entry for a specific printer, nozzle, material, and orientation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitCalibrationEntry {
    pub printer: String,
    pub nozzle_mm: f64,
    pub material: String,
    pub orientation: BoreOrientation,
    /// Measured diametral undersize in mm (positive = printed bore prints smaller than modeled
    /// diameter by this amount, so the CAD cutter diameter is enlarged by `+bore_undersize_diameter_mm`).
    #[serde(alias = "diametral_correction_mm")]
    pub bore_undersize_diameter_mm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Optional local calibration profile containing measured process fit allowances.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FitCalibrationProfile {
    #[serde(default = "default_units_mm")]
    pub units: String,
    #[serde(default)]
    pub entries: Vec<FitCalibrationEntry>,
}

/// Whether a matching calibration entry existed for the exact `(printer, nozzle, material, orientation)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    Calibrated,
    Missing,
}

/// Resolved fit numbers distinguishing nominal shaft, radial clearance per side, target finished
/// bore diameter, diametral process correction, and compensated CAD cutter diameter (#882).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitResolution {
    pub units: String,
    pub printer_id: String,
    pub nozzle_mm: f64,
    pub material_id: String,
    pub orientation: BoreOrientation,
    /// Nominal mating shaft diameter in mm.
    pub nominal_shaft_diameter_mm: f64,
    /// Mechanical radial clearance per side in mm (contributes `2 * radial_clearance_mm` to diameter).
    pub radial_clearance_mm: f64,
    /// Target finished (as-printed) bore diameter in mm (`nominal_shaft + 2 * radial_clearance`).
    pub target_finished_bore_diameter_mm: f64,
    /// Process-specific diametral bore correction in mm (positive enlarges cutter diameter),
    /// or `None` when no calibration entry matched.
    pub diametral_correction_mm: Option<f64>,
    /// Recommended CAD cutter diameter in mm (`target_finished + diametral_correction.unwrap_or(0)`).
    pub compensated_cutter_diameter_mm: f64,
    pub calibration_status: CalibrationStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn canonical_printer_key(raw: &str) -> String {
    get_printer(raw)
        .map(|p| p.id.to_string())
        .unwrap_or_else(|| raw.trim().to_ascii_lowercase())
}

fn canonical_material_key(raw: &str) -> String {
    get_material(raw)
        .map(|m| m.id.to_string())
        .unwrap_or_else(|| raw.trim().to_ascii_uppercase())
}

impl FitCalibrationProfile {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let profile: Self =
            serde_json::from_str(raw).map_err(|e| format!("invalid calibration JSON: {e}"))?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn from_value(v: &serde_json::Value) -> Result<Self, String> {
        let profile: Self = serde_json::from_value(v.clone())
            .map_err(|e| format!("invalid calibration object: {e}"))?;
        profile.validate()?;
        Ok(profile)
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading calibration '{}': {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.units.trim().eq_ignore_ascii_case("mm") {
            return Err(format!(
                "calibration profile units must be 'mm' (got '{}')",
                self.units
            ));
        }
        for (idx, e) in self.entries.iter().enumerate() {
            if e.printer.trim().is_empty() || e.material.trim().is_empty() {
                return Err(format!(
                    "calibration entry {idx} must specify non-empty printer and material"
                ));
            }
            if !e.nozzle_mm.is_finite() || e.nozzle_mm <= 0.0 {
                return Err(format!(
                    "calibration entry {idx} nozzle_mm must be finite and > 0"
                ));
            }
            if !e.bore_undersize_diameter_mm.is_finite() {
                return Err(format!(
                    "calibration entry {idx} bore_undersize_diameter_mm must be finite"
                ));
            }
        }
        Ok(())
    }

    /// Look up the exact calibration entry for `(printer_id, nozzle_mm, material_id, orientation)`.
    /// Never falls back across orientations (e.g., horizontal never inherits vertical).
    pub fn lookup(
        &self,
        printer_id: &str,
        nozzle_mm: f64,
        material_id: &str,
        orientation: BoreOrientation,
    ) -> Option<&FitCalibrationEntry> {
        let p_key = canonical_printer_key(printer_id);
        let m_key = canonical_material_key(material_id);
        self.entries.iter().find(|e| {
            canonical_printer_key(&e.printer) == p_key
                && canonical_material_key(&e.material) == m_key
                && e.orientation == orientation
                && (e.nozzle_mm - nozzle_mm).abs() <= 1e-3
        })
    }
}

/// Resolve a mechanical bore fit (`nominal_shaft_diameter_mm`, `radial_clearance_mm`) against an
/// optional local [`FitCalibrationProfile`] for the active `(printer_id, nozzle_mm, material_id, orientation)`.
pub fn resolve_bore_fit(
    profile: Option<&FitCalibrationProfile>,
    printer_id: &str,
    nozzle_mm: f64,
    material_id: &str,
    orientation: BoreOrientation,
    nominal_shaft_diameter_mm: f64,
    radial_clearance_mm: f64,
) -> Result<FitResolution, String> {
    if !nominal_shaft_diameter_mm.is_finite() || nominal_shaft_diameter_mm <= 0.0 {
        return Err("nominal_shaft_diameter_mm must be finite and > 0".into());
    }
    if !radial_clearance_mm.is_finite() {
        return Err("radial_clearance_mm must be finite".into());
    }
    if !nozzle_mm.is_finite() || nozzle_mm <= 0.0 {
        return Err("nozzle_mm must be finite and > 0".into());
    }
    let target_finished = nominal_shaft_diameter_mm + 2.0 * radial_clearance_mm;
    if target_finished <= 0.0 {
        return Err("target finished bore diameter must be positive".into());
    }

    let p_canon = canonical_printer_key(printer_id);
    let m_canon = canonical_material_key(material_id);

    if let Some(entry) = profile.and_then(|p| p.lookup(&p_canon, nozzle_mm, &m_canon, orientation))
    {
        let corr = entry.bore_undersize_diameter_mm;
        let cutter = target_finished + corr;
        if cutter <= 0.0 {
            return Err("compensated cutter diameter must be positive".into());
        }
        Ok(FitResolution {
            units: "mm".into(),
            printer_id: p_canon,
            nozzle_mm,
            material_id: m_canon,
            orientation,
            nominal_shaft_diameter_mm,
            radial_clearance_mm,
            target_finished_bore_diameter_mm: target_finished,
            diametral_correction_mm: Some(corr),
            compensated_cutter_diameter_mm: cutter,
            calibration_status: CalibrationStatus::Calibrated,
            note: entry.notes.clone(),
        })
    } else {
        Ok(FitResolution {
            units: "mm".into(),
            printer_id: p_canon.clone(),
            nozzle_mm,
            material_id: m_canon.clone(),
            orientation,
            nominal_shaft_diameter_mm,
            radial_clearance_mm,
            target_finished_bore_diameter_mm: target_finished,
            diametral_correction_mm: None,
            compensated_cutter_diameter_mm: target_finished,
            calibration_status: CalibrationStatus::Missing,
            note: Some(format!(
                "missing calibration for printer={p_canon} nozzle={nozzle_mm:.2}mm material={m_canon} orientation={} (other orientations are not inherited)",
                orientation.as_str()
            )),
        })
    }
}
