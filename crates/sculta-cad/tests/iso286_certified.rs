//! Exhaustive ISO 286-1:2010 / ISO 286-2:2010 verification tests for RFC-012 / issue #811.

use sculta_cad::{compute_iso_fit, FitClass};
use std::process::Command;

/// ISO 286-1:2010 Table 1 — IT5..IT11 widths (µm) across the 13 main size steps (1..=500 mm).
const REF_STEPS: [(f64, f64); 13] = [
    (1.0, 3.0),
    (3.0, 6.0),
    (6.0, 10.0),
    (10.0, 18.0),
    (18.0, 30.0),
    (30.0, 50.0),
    (50.0, 80.0),
    (80.0, 120.0),
    (120.0, 180.0),
    (180.0, 250.0),
    (250.0, 315.0),
    (315.0, 400.0),
    (400.0, 500.0),
];

const REF_IT5_TO_11: [[i32; 7]; 13] = [
    [4, 6, 10, 14, 25, 40, 60],
    [5, 8, 12, 18, 30, 48, 75],
    [6, 9, 15, 22, 36, 58, 90],
    [8, 11, 18, 27, 43, 70, 110],
    [9, 13, 21, 33, 52, 84, 130],
    [11, 16, 25, 39, 62, 100, 160],
    [13, 19, 30, 46, 74, 120, 190],
    [15, 22, 35, 54, 87, 140, 220],
    [18, 25, 40, 63, 100, 160, 250],
    [20, 29, 46, 72, 115, 185, 290],
    [23, 32, 52, 81, 130, 210, 320],
    [25, 36, 57, 89, 140, 230, 360],
    [27, 40, 63, 97, 155, 250, 400],
];

/// ISO 286-2:2010 Table 8 — K5, K6, K7, K8 hole limit deviations `(EI, ES)` in µm.
const REF_HOLE_K5_TO_K8: [[(i32, i32); 4]; 13] = [
    // <= 3
    [(-4, 0), (-6, 0), (-10, 0), (-14, 0)],
    // 3..6
    [(-5, 0), (-6, 2), (-9, 3), (-13, 5)],
    // 6..10
    [(-5, 1), (-7, 2), (-10, 5), (-16, 6)],
    // 10..18
    [(-6, 2), (-9, 2), (-12, 6), (-19, 8)],
    // 18..30
    [(-8, 1), (-11, 2), (-15, 6), (-23, 10)],
    // 30..50
    [(-9, 2), (-13, 3), (-18, 7), (-27, 12)],
    // 50..80
    [(-10, 3), (-15, 4), (-21, 9), (-32, 14)],
    // 80..120
    [(-13, 2), (-18, 4), (-25, 10), (-38, 16)],
    // 120..180
    [(-15, 3), (-21, 4), (-28, 12), (-43, 20)],
    // 180..250
    [(-18, 2), (-24, 5), (-33, 13), (-50, 22)],
    // 250..315
    [(-20, 3), (-27, 5), (-36, 16), (-56, 25)],
    // 315..400
    [(-22, 3), (-29, 7), (-40, 17), (-61, 28)],
    // 400..500
    [(-25, 2), (-32, 8), (-45, 18), (-68, 29)],
];

const REF_SHAFT_D_ES: [i32; 13] = [
    -20, -30, -40, -50, -65, -80, -100, -120, -145, -170, -190, -210, -230,
];
const REF_SHAFT_E_ES: [i32; 13] = [
    -14, -20, -25, -32, -40, -50, -60, -72, -85, -100, -110, -125, -135,
];
const REF_SHAFT_F_ES: [i32; 13] = [
    -6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68,
];
const REF_SHAFT_G_ES: [i32; 13] = [-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20];
const REF_SHAFT_K_EI: [i32; 13] = [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5];
const REF_SHAFT_M_EI: [i32; 13] = [2, 4, 6, 7, 8, 9, 11, 13, 15, 17, 20, 21, 23];
const REF_SHAFT_N_EI: [i32; 13] = [4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40];
const REF_SHAFT_P_EI: [i32; 13] = [6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68];

const REF_SHAFT_S_SUBSTEPS: [(f64, f64, i32, usize); 22] = [
    (1.0, 3.0, 14, 0),
    (3.0, 6.0, 19, 1),
    (6.0, 10.0, 23, 2),
    (10.0, 18.0, 28, 3),
    (18.0, 30.0, 35, 4),
    (30.0, 50.0, 43, 5),
    (50.0, 65.0, 53, 6),
    (65.0, 80.0, 59, 6),
    (80.0, 100.0, 71, 7),
    (100.0, 120.0, 79, 7),
    (120.0, 140.0, 92, 8),
    (140.0, 160.0, 100, 8),
    (160.0, 180.0, 108, 8),
    (180.0, 200.0, 122, 9),
    (200.0, 225.0, 130, 9),
    (225.0, 250.0, 140, 9),
    (250.0, 280.0, 158, 10),
    (280.0, 315.0, 170, 10),
    (315.0, 355.0, 190, 11),
    (355.0, 400.0, 208, 11),
    (400.0, 450.0, 232, 12),
    (450.0, 500.0, 252, 12),
];

#[test]
fn issue_811_exact_reproductions_api_and_cli() {
    let k7_h6 = compute_iso_fit(20.0, "K7", "h6").expect("20 K7/h6");
    assert_eq!(k7_h6.hole.lower_um, -15.0);
    assert_eq!(k7_h6.hole.upper_um, 6.0);
    assert_eq!(k7_h6.shaft.lower_um, -13.0);
    assert_eq!(k7_h6.shaft.upper_um, 0.0);
    assert_eq!(k7_h6.min_clearance_um, -15.0);
    assert_eq!(k7_h6.max_clearance_um, 19.0);
    assert_eq!(k7_h6.fit_class, FitClass::Transition);

    let h7_g6 = compute_iso_fit(10.0, "H7", "g6").expect("10 H7/g6");
    assert_eq!(h7_g6.hole.lower_um, 0.0);
    assert_eq!(h7_g6.hole.upper_um, 15.0);
    assert_eq!(h7_g6.shaft.lower_um, -14.0);
    assert_eq!(h7_g6.shaft.upper_um, -5.0);
    assert_eq!(h7_g6.min_clearance_um, 5.0);
    assert_eq!(h7_g6.max_clearance_um, 29.0);
    assert_eq!(h7_g6.fit_class, FitClass::Clearance);

    let bin = env!("CARGO_BIN_EXE_sculta-cad");
    let out1 = Command::new(bin)
        .args(["fit", "20", "K7", "h6", "--json"])
        .output()
        .expect("run sculta-cad fit 20 K7 h6");
    assert!(out1.status.success());
    let j1: serde_json::Value = serde_json::from_slice(&out1.stdout).expect("json");
    assert_eq!(j1["hole"]["lower_um"], -15.0);
    assert_eq!(j1["hole"]["upper_um"], 6.0);
    assert_eq!(j1["min_clearance_um"], -15.0);
    assert_eq!(j1["max_clearance_um"], 19.0);

    let out2 = Command::new(bin)
        .args(["fit", "10", "H7", "g6", "--json"])
        .output()
        .expect("run sculta-cad fit 10 H7 g6");
    assert!(out2.status.success());
    let j2: serde_json::Value = serde_json::from_slice(&out2.stdout).expect("json");
    assert_eq!(j2["hole"]["lower_um"], 0.0);
    assert_eq!(j2["hole"]["upper_um"], 15.0);
    assert_eq!(j2["shaft"]["lower_um"], -14.0);
    assert_eq!(j2["shaft"]["upper_um"], -5.0);
}

#[test]
fn iso286_exhaustive_all_supported_classes_and_boundaries() {
    let mut checks = 0usize;

    // 1. All 13 main steps, sampling both sides of every boundary (lo + 1e-4, mid, hi).
    for (step_idx, &(lo, hi)) in REF_STEPS.iter().enumerate() {
        let mut samples = vec![0.5 * (lo + hi), hi];
        if step_idx == 0 {
            samples.push(1.0);
        } else {
            samples.push(lo + 1e-4);
        }

        for &d in &samples {
            for grade in 5u8..=11 {
                let it = REF_IT5_TO_11[step_idx][usize::from(grade - 5)];

                // Holes: H, JS, G, F
                let hole_cases: [(&str, f64, f64); 4] = [
                    ("H", 0.0, f64::from(it)),
                    ("JS", -0.5 * f64::from(it), 0.5 * f64::from(it)),
                    (
                        "G",
                        f64::from(-REF_SHAFT_G_ES[step_idx]),
                        f64::from(-REF_SHAFT_G_ES[step_idx] + it),
                    ),
                    (
                        "F",
                        f64::from(-REF_SHAFT_F_ES[step_idx]),
                        f64::from(-REF_SHAFT_F_ES[step_idx] + it),
                    ),
                ];
                for (letter, want_lo, want_hi) in hole_cases {
                    let cls = format!("{letter}{grade}");
                    let res = compute_iso_fit(d, &cls, "h6")
                        .unwrap_or_else(|e| panic!("d={d} {cls}: {e}"));
                    assert_eq!(
                        (res.hole.lower_um, res.hole.upper_um),
                        (want_lo, want_hi),
                        "mismatch for hole {cls} at d={d} mm"
                    );
                    checks += 1;
                }

                // Hole K: Table 8 for K5..K8; for K9..K11 (or <= 3 mm), ES = 0, EI = -IT.
                let k_cls = format!("K{grade}");
                if grade <= 8 {
                    let (want_lo, want_hi) = REF_HOLE_K5_TO_K8[step_idx][usize::from(grade - 5)];
                    let res = compute_iso_fit(d, &k_cls, "h6")
                        .unwrap_or_else(|e| panic!("d={d} {k_cls}: {e}"));
                    assert_eq!(
                        (res.hole.lower_um, res.hole.upper_um),
                        (f64::from(want_lo), f64::from(want_hi)),
                        "mismatch for hole {k_cls} at d={d} mm"
                    );
                    checks += 1;
                } else {
                    let res = compute_iso_fit(d, &k_cls, "h6")
                        .unwrap_or_else(|e| panic!("d={d} {k_cls}: {e}"));
                    assert_eq!(
                        (res.hole.lower_um, res.hole.upper_um),
                        (f64::from(-it), 0.0),
                        "mismatch for hole {k_cls} at d={d} mm"
                    );
                    checks += 1;
                }

                // Shafts: d, e, f, g, h, js, k, m, n, p
                let k_ei = if grade <= 7 {
                    REF_SHAFT_K_EI[step_idx]
                } else {
                    0
                };
                let shaft_cases: [(&str, f64, f64); 10] = [
                    (
                        "d",
                        f64::from(REF_SHAFT_D_ES[step_idx] - it),
                        f64::from(REF_SHAFT_D_ES[step_idx]),
                    ),
                    (
                        "e",
                        f64::from(REF_SHAFT_E_ES[step_idx] - it),
                        f64::from(REF_SHAFT_E_ES[step_idx]),
                    ),
                    (
                        "f",
                        f64::from(REF_SHAFT_F_ES[step_idx] - it),
                        f64::from(REF_SHAFT_F_ES[step_idx]),
                    ),
                    (
                        "g",
                        f64::from(REF_SHAFT_G_ES[step_idx] - it),
                        f64::from(REF_SHAFT_G_ES[step_idx]),
                    ),
                    ("h", f64::from(-it), 0.0),
                    ("js", -0.5 * f64::from(it), 0.5 * f64::from(it)),
                    ("k", f64::from(k_ei), f64::from(k_ei + it)),
                    (
                        "m",
                        f64::from(REF_SHAFT_M_EI[step_idx]),
                        f64::from(REF_SHAFT_M_EI[step_idx] + it),
                    ),
                    (
                        "n",
                        f64::from(REF_SHAFT_N_EI[step_idx]),
                        f64::from(REF_SHAFT_N_EI[step_idx] + it),
                    ),
                    (
                        "p",
                        f64::from(REF_SHAFT_P_EI[step_idx]),
                        f64::from(REF_SHAFT_P_EI[step_idx] + it),
                    ),
                ];
                for (letter, want_lo, want_hi) in shaft_cases {
                    let cls = format!("{letter}{grade}");
                    let res = compute_iso_fit(d, "H7", &cls)
                        .unwrap_or_else(|e| panic!("d={d} {cls}: {e}"));
                    assert_eq!(
                        (res.shaft.lower_um, res.shaft.upper_um),
                        (want_lo, want_hi),
                        "mismatch for shaft {cls} at d={d} mm"
                    );
                    checks += 1;
                }
            }
        }
    }

    // 2. Shaft `s` across all 22 ISO 286-1 Table 5 sub-steps, both sides of every boundary.
    for (idx, &(lo, hi, want_ei, main_step)) in REF_SHAFT_S_SUBSTEPS.iter().enumerate() {
        let mut samples = vec![0.5 * (lo + hi), hi];
        if idx == 0 {
            samples.push(1.0);
        } else {
            samples.push(lo + 1e-4);
        }
        for &d in &samples {
            for grade in 5u8..=11 {
                let it = REF_IT5_TO_11[main_step][usize::from(grade - 5)];
                let cls = format!("s{grade}");
                let res =
                    compute_iso_fit(d, "H7", &cls).unwrap_or_else(|e| panic!("d={d} {cls}: {e}"));
                assert_eq!(
                    (res.shaft.lower_um, res.shaft.upper_um),
                    (f64::from(want_ei), f64::from(want_ei + it)),
                    "mismatch for shaft {cls} at d={d} mm"
                );
                checks += 1;
            }
        }
    }

    assert!(checks > 4_000, "expected exhaustive coverage, ran {checks}");
}
