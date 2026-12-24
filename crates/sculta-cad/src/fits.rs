//! ISO 286-1 / ISO 286-2 hole & shaft tolerance and fit calculator.
//!
//! Computes exact upper/lower deviations (in micrometres and millimetres) and classifies mating
//! fits (`Clearance`, `Transition`, `Interference`) for common engineering fits such as
//! `H7/g6`, `H7/h6`, `H7/js6`, `H7/k6`, `H7/n6`, `H7/p6`, `H8/f7`, and `H9/d9`.

use crate::{CadError, Result};
use serde::Serialize;

/// Tolerance band for one feature (hole or shaft).
#[derive(Debug, Clone, Serialize)]
pub struct ToleranceBand {
    pub symbol: String,
    pub is_hole: bool,
    pub it_grade: u8,
    pub lower_um: f64,
    pub upper_um: f64,
    pub min_mm: f64,
    pub max_mm: f64,
}

/// Mechanical fit classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FitClass {
    Clearance,
    Transition,
    Interference,
}

/// Complete ISO 286 mating-fit analysis.
#[derive(Debug, Clone, Serialize)]
pub struct IsoFitResult {
    pub nominal_mm: f64,
    pub fit_designation: String,
    pub hole: ToleranceBand,
    pub shaft: ToleranceBand,
    pub min_clearance_um: f64,
    pub max_clearance_um: f64,
    pub fit_class: FitClass,
}

/// Compute an ISO 286 hole/shaft fit for `nominal_mm` (supported range `1.0..=500.0` mm),
/// e.g. `compute_iso_fit(10.0, "H7", "g6")`.
pub fn compute_iso_fit(
    nominal_mm: f64,
    hole_class: &str,
    shaft_class: &str,
) -> Result<IsoFitResult> {
    if !nominal_mm.is_finite() || !(1.0..=500.0).contains(&nominal_mm) {
        return Err(CadError::InvalidFit(format!(
            "nominal_mm must be in 1.0..=500.0 mm (got {nominal_mm})"
        )));
    }
    let hole = parse_and_eval_band(nominal_mm, hole_class, true)?;
    let shaft = parse_and_eval_band(nominal_mm, shaft_class, false)?;

    let min_clearance_um = hole.lower_um - shaft.upper_um;
    let max_clearance_um = hole.upper_um - shaft.lower_um;
    let fit_class = if min_clearance_um >= 0.0 {
        FitClass::Clearance
    } else if max_clearance_um <= 0.0 {
        FitClass::Interference
    } else {
        FitClass::Transition
    };

    Ok(IsoFitResult {
        nominal_mm,
        fit_designation: format!("{}/{}", hole.symbol, shaft.symbol),
        hole,
        shaft,
        min_clearance_um: round1(min_clearance_um),
        max_clearance_um: round1(max_clearance_um),
        fit_class,
    })
}

fn parse_and_eval_band(nominal_mm: f64, spec: &str, expect_hole: bool) -> Result<ToleranceBand> {
    let s = spec.trim();
    let split_idx = s
        .find(|c: char| c.is_ascii_digit())
        .ok_or_else(|| CadError::InvalidFit(format!("missing IT grade in '{spec}'")))?;
    let letters = &s[..split_idx];
    let grade: u8 = s[split_idx..]
        .parse()
        .map_err(|_| CadError::InvalidFit(format!("invalid IT grade in '{spec}'")))?;
    if !(5..=11).contains(&grade) {
        return Err(CadError::InvalidFit(format!(
            "unsupported IT grade IT{grade} (supported: IT5..=IT11)"
        )));
    }
    let is_hole = letters.chars().all(|c| c.is_ascii_uppercase());
    let is_shaft = letters.chars().all(|c| c.is_ascii_lowercase());
    if expect_hole && !is_hole {
        return Err(CadError::InvalidFit(format!(
            "hole class '{spec}' must use uppercase fundamental deviation (e.g. H7)"
        )));
    }
    if !expect_hole && !is_shaft {
        return Err(CadError::InvalidFit(format!(
            "shaft class '{spec}' must use lowercase fundamental deviation (e.g. g6)"
        )));
    }

    let step_idx = iso_main_step_index(nominal_mm);
    let it_um = f64::from(iso_it_width_um(step_idx, grade));

    let (lower_um, upper_um) = if is_hole {
        match letters {
            "H" => (0.0, it_um),
            "JS" => (-0.5 * it_um, 0.5 * it_um),
            "G" => {
                let ei = f64::from(-SHAFT_G_ES_UM[step_idx]);
                (ei, ei + it_um)
            }
            "F" => {
                let ei = f64::from(-SHAFT_F_ES_UM[step_idx]);
                (ei, ei + it_um)
            }
            "K" => {
                // ISO 286-1:2010 §4.3.2.5 / Table 2 & Table 3: for grades <= IT8 and nominal > 3 mm,
                // ES = -ei_k + Δ where Δ = IT_n - IT_{n-1}; otherwise ES = 0.
                let es = if grade <= 8 && step_idx > 0 {
                    let delta = iso_delta_um(step_idx, grade);
                    f64::from(-SHAFT_K_EI_UM[step_idx] + delta)
                } else {
                    0.0
                };
                (es - it_um, es)
            }
            other => {
                return Err(CadError::InvalidFit(format!(
                    "unsupported hole deviation '{other}' (supported: H, JS, G, F, K)"
                )));
            }
        }
    } else {
        match letters {
            "h" => (-it_um, 0.0),
            "js" => (-0.5 * it_um, 0.5 * it_um),
            "g" => {
                let es = f64::from(SHAFT_G_ES_UM[step_idx]);
                (es - it_um, es)
            }
            "f" => {
                let es = f64::from(SHAFT_F_ES_UM[step_idx]);
                (es - it_um, es)
            }
            "e" => {
                let es = f64::from(SHAFT_E_ES_UM[step_idx]);
                (es - it_um, es)
            }
            "d" => {
                let es = f64::from(SHAFT_D_ES_UM[step_idx]);
                (es - it_um, es)
            }
            "k" => {
                // ISO 286-1:2010 Table 5: tabulated ei applies to IT4..=IT7; above IT7, ei = 0.
                let ei = if grade <= 7 {
                    f64::from(SHAFT_K_EI_UM[step_idx])
                } else {
                    0.0
                };
                (ei, ei + it_um)
            }
            "m" => {
                let ei = f64::from(SHAFT_M_EI_UM[step_idx]);
                (ei, ei + it_um)
            }
            "n" => {
                let ei = f64::from(SHAFT_N_EI_UM[step_idx]);
                (ei, ei + it_um)
            }
            "p" => {
                let ei = f64::from(SHAFT_P_EI_UM[step_idx]);
                (ei, ei + it_um)
            }
            "s" => {
                let ei = f64::from(iso_shaft_s_ei_um(nominal_mm));
                (ei, ei + it_um)
            }
            other => {
                return Err(CadError::InvalidFit(format!(
                    "unsupported shaft deviation '{other}' (supported: d, e, f, g, h, js, k, m, n, p, s)"
                )));
            }
        }
    };

    Ok(ToleranceBand {
        symbol: format!("{letters}{grade}"),
        is_hole,
        it_grade: grade,
        lower_um: round1(lower_um),
        upper_um: round1(upper_um),
        min_mm: nominal_mm + lower_um * 1e-3,
        max_mm: nominal_mm + upper_um * 1e-3,
    })
}

/// Upper bounds (mm, inclusive) for the 13 main ISO 286-1 nominal diameter steps (`0 < d <= 500`).
const ISO_MAIN_STEPS_MM: [f64; 13] = [
    3.0, 6.0, 10.0, 18.0, 30.0, 50.0, 80.0, 120.0, 180.0, 250.0, 315.0, 400.0, 500.0,
];

/// ISO 286-1:2010 Table 1 standard tolerance widths (µm) for `IT4..=IT11` (`col = grade - 4`).
/// `IT4` is stored so `Delta = IT_n - IT_{n-1}` is exact for `IT5..=IT8` (Table 3).
const ISO_IT_UM: [[i32; 8]; 13] = [
    // IT4, IT5, IT6, IT7, IT8, IT9, IT10, IT11
    [3, 4, 6, 10, 14, 25, 40, 60],       // <= 3
    [4, 5, 8, 12, 18, 30, 48, 75],       // > 3 ..= 6
    [4, 6, 9, 15, 22, 36, 58, 90],       // > 6 ..= 10
    [5, 8, 11, 18, 27, 43, 70, 110],     // > 10 ..= 18
    [6, 9, 13, 21, 33, 52, 84, 130],     // > 18 ..= 30
    [7, 11, 16, 25, 39, 62, 100, 160],   // > 30 ..= 50
    [8, 13, 19, 30, 46, 74, 120, 190],   // > 50 ..= 80
    [10, 15, 22, 35, 54, 87, 140, 220],  // > 80 ..= 120
    [12, 18, 25, 40, 63, 100, 160, 250], // > 120 ..= 180
    [14, 20, 29, 46, 72, 115, 185, 290], // > 180 ..= 250
    [16, 23, 32, 52, 81, 130, 210, 320], // > 250 ..= 315
    [18, 25, 36, 57, 89, 140, 230, 360], // > 315 ..= 400
    [20, 27, 40, 63, 97, 155, 250, 400], // > 400 ..= 500
];

/// ISO 286-1:2010 Table 4 fundamental upper deviations `es` (µm) for shafts `d`, `e`, `f`, `g`.
const SHAFT_D_ES_UM: [i32; 13] = [
    -20, -30, -40, -50, -65, -80, -100, -120, -145, -170, -190, -210, -230,
];
const SHAFT_E_ES_UM: [i32; 13] = [
    -14, -20, -25, -32, -40, -50, -60, -72, -85, -100, -110, -125, -135,
];
const SHAFT_F_ES_UM: [i32; 13] = [
    -6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68,
];
const SHAFT_G_ES_UM: [i32; 13] = [-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20];

/// ISO 286-1:2010 Table 5 fundamental lower deviations `ei` (µm) for shafts `k` (IT4..=IT7), `m`, `n`, `p`.
const SHAFT_K_EI_UM: [i32; 13] = [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5];
const SHAFT_M_EI_UM: [i32; 13] = [2, 4, 6, 7, 8, 9, 11, 13, 15, 17, 20, 21, 23];
const SHAFT_N_EI_UM: [i32; 13] = [4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40];
const SHAFT_P_EI_UM: [i32; 13] = [6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68];

/// ISO 286-1:2010 Table 5 fundamental lower deviations `ei` (µm) for shaft `s` across all
/// subdivided size steps up to 500 mm.
const SHAFT_S_SUBSTEPS_UM: [(f64, i32); 22] = [
    (3.0, 14),
    (6.0, 19),
    (10.0, 23),
    (18.0, 28),
    (30.0, 35),
    (50.0, 43),
    (65.0, 53),
    (80.0, 59),
    (100.0, 71),
    (120.0, 79),
    (140.0, 92),
    (160.0, 100),
    (180.0, 108),
    (200.0, 122),
    (225.0, 130),
    (250.0, 140),
    (280.0, 158),
    (315.0, 170),
    (355.0, 190),
    (400.0, 208),
    (450.0, 232),
    (500.0, 252),
];

/// Index into [`ISO_MAIN_STEPS_MM`] for a nominal diameter `d` in `1.0..=500.0` mm.
fn iso_main_step_index(d: f64) -> usize {
    for (idx, &hi) in ISO_MAIN_STEPS_MM.iter().enumerate() {
        if d <= hi {
            return idx;
        }
    }
    ISO_MAIN_STEPS_MM.len() - 1
}

/// Exact ISO 286-1:2010 Table 1 standard tolerance width `IT_n` (µm) for `grade` in `4..=11`.
#[inline]
fn iso_it_width_um(step_idx: usize, grade: u8) -> i32 {
    ISO_IT_UM[step_idx][usize::from(grade - 4)]
}

/// Exact ISO 286-1:2010 Table 3 `Delta = IT_n - IT_{n-1}` (µm) for `grade` in `5..=8` above 3 mm.
#[inline]
fn iso_delta_um(step_idx: usize, grade: u8) -> i32 {
    if step_idx == 0 {
        0
    } else {
        iso_it_width_um(step_idx, grade) - iso_it_width_um(step_idx, grade - 1)
    }
}

/// Exact ISO 286-1:2010 Table 5 lower deviation `ei` (µm) for shaft `s` (including >50 mm sub-steps).
fn iso_shaft_s_ei_um(d: f64) -> i32 {
    for &(hi, ei) in &SHAFT_S_SUBSTEPS_UM {
        if d <= hi {
            return ei;
        }
    }
    SHAFT_S_SUBSTEPS_UM[SHAFT_S_SUBSTEPS_UM.len() - 1].1
}

#[inline]
fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// Standard ISO metric fastener hardware specification (ISO 273 clearance holes,
/// DIN 912 / ISO 4762 socket-head cap screw counterbores, and ISO 4032 hex nut pockets).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct MetricFastenerSpec {
    pub size: &'static str,
    pub nominal_mm: f64,
    pub pitch_mm: f64,
    pub tap_drill_mm: f64,
    pub clearance_close_mm: f64,
    pub clearance_normal_mm: f64,
    pub clearance_loose_mm: f64,
    pub shcs_head_dia_mm: f64,
    pub shcs_counterbore_dia_mm: f64,
    pub shcs_counterbore_depth_mm: f64,
    pub hex_nut_across_flats_mm: f64,
    pub hex_nut_thickness_mm: f64,
}

const METRIC_FASTENERS: &[MetricFastenerSpec] = &[
    MetricFastenerSpec {
        size: "M2",
        nominal_mm: 2.0,
        pitch_mm: 0.4,
        tap_drill_mm: 1.6,
        clearance_close_mm: 2.2,
        clearance_normal_mm: 2.4,
        clearance_loose_mm: 2.6,
        shcs_head_dia_mm: 3.8,
        shcs_counterbore_dia_mm: 4.3,
        shcs_counterbore_depth_mm: 2.2,
        hex_nut_across_flats_mm: 4.0,
        hex_nut_thickness_mm: 1.6,
    },
    MetricFastenerSpec {
        size: "M2.5",
        nominal_mm: 2.5,
        pitch_mm: 0.45,
        tap_drill_mm: 2.05,
        clearance_close_mm: 2.7,
        clearance_normal_mm: 2.9,
        clearance_loose_mm: 3.1,
        shcs_head_dia_mm: 4.5,
        shcs_counterbore_dia_mm: 5.0,
        shcs_counterbore_depth_mm: 2.7,
        hex_nut_across_flats_mm: 5.0,
        hex_nut_thickness_mm: 2.0,
    },
    MetricFastenerSpec {
        size: "M3",
        nominal_mm: 3.0,
        pitch_mm: 0.5,
        tap_drill_mm: 2.5,
        clearance_close_mm: 3.2,
        clearance_normal_mm: 3.4,
        clearance_loose_mm: 3.6,
        shcs_head_dia_mm: 5.5,
        shcs_counterbore_dia_mm: 6.0,
        shcs_counterbore_depth_mm: 3.2,
        hex_nut_across_flats_mm: 5.5,
        hex_nut_thickness_mm: 2.4,
    },
    MetricFastenerSpec {
        size: "M4",
        nominal_mm: 4.0,
        pitch_mm: 0.7,
        tap_drill_mm: 3.3,
        clearance_close_mm: 4.3,
        clearance_normal_mm: 4.5,
        clearance_loose_mm: 4.8,
        shcs_head_dia_mm: 7.0,
        shcs_counterbore_dia_mm: 7.6,
        shcs_counterbore_depth_mm: 4.3,
        hex_nut_across_flats_mm: 7.0,
        hex_nut_thickness_mm: 3.2,
    },
    MetricFastenerSpec {
        size: "M5",
        nominal_mm: 5.0,
        pitch_mm: 0.8,
        tap_drill_mm: 4.2,
        clearance_close_mm: 5.3,
        clearance_normal_mm: 5.5,
        clearance_loose_mm: 5.8,
        shcs_head_dia_mm: 8.5,
        shcs_counterbore_dia_mm: 9.2,
        shcs_counterbore_depth_mm: 5.3,
        hex_nut_across_flats_mm: 8.0,
        hex_nut_thickness_mm: 4.0,
    },
    MetricFastenerSpec {
        size: "M6",
        nominal_mm: 6.0,
        pitch_mm: 1.0,
        tap_drill_mm: 5.0,
        clearance_close_mm: 6.4,
        clearance_normal_mm: 6.6,
        clearance_loose_mm: 7.0,
        shcs_head_dia_mm: 10.0,
        shcs_counterbore_dia_mm: 11.0,
        shcs_counterbore_depth_mm: 6.4,
        hex_nut_across_flats_mm: 10.0,
        hex_nut_thickness_mm: 5.0,
    },
    MetricFastenerSpec {
        size: "M8",
        nominal_mm: 8.0,
        pitch_mm: 1.25,
        tap_drill_mm: 6.8,
        clearance_close_mm: 8.4,
        clearance_normal_mm: 9.0,
        clearance_loose_mm: 10.0,
        shcs_head_dia_mm: 13.0,
        shcs_counterbore_dia_mm: 14.5,
        shcs_counterbore_depth_mm: 8.4,
        hex_nut_across_flats_mm: 13.0,
        hex_nut_thickness_mm: 6.5,
    },
    MetricFastenerSpec {
        size: "M10",
        nominal_mm: 10.0,
        pitch_mm: 1.5,
        tap_drill_mm: 8.5,
        clearance_close_mm: 10.5,
        clearance_normal_mm: 11.0,
        clearance_loose_mm: 12.0,
        shcs_head_dia_mm: 16.0,
        shcs_counterbore_dia_mm: 17.5,
        shcs_counterbore_depth_mm: 10.5,
        hex_nut_across_flats_mm: 16.0,
        hex_nut_thickness_mm: 8.0,
    },
    MetricFastenerSpec {
        size: "M12",
        nominal_mm: 12.0,
        pitch_mm: 1.75,
        tap_drill_mm: 10.2,
        clearance_close_mm: 13.0,
        clearance_normal_mm: 13.5,
        clearance_loose_mm: 14.5,
        shcs_head_dia_mm: 18.0,
        shcs_counterbore_dia_mm: 20.0,
        shcs_counterbore_depth_mm: 12.5,
        hex_nut_across_flats_mm: 18.0,
        hex_nut_thickness_mm: 10.0,
    },
];

/// Return all built-in ISO metric fastener hardware specs (`M2`..`M12`).
pub fn list_metric_fasteners() -> &'static [MetricFastenerSpec] {
    METRIC_FASTENERS
}

/// Look up an ISO metric fastener spec by size (e.g., `"M3"`, `"m6"`, `"M2.5"`).
pub fn lookup_metric_fastener(size: &str) -> Result<&'static MetricFastenerSpec> {
    let norm = size.trim().to_ascii_uppercase();
    METRIC_FASTENERS
        .iter()
        .find(|f| f.size == norm)
        .ok_or_else(|| {
            CadError::InvalidFit(format!(
                "unknown metric fastener '{size}' (supported: M2, M2.5, M3, M4, M5, M6, M8, M10, M12)"
            ))
        })
}
