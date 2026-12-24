use sculta_sheet::{
    compute_bend, fold, list_materials, lookup_material, unfold, BendDirection, BendFlange,
    FlangeEdge, SheetHole, SheetPart,
};
use std::f64::consts::PI;

#[test]
fn bend_math_matches_standard_formulas() {
    let mat = lookup_material("alu5052").expect("alu5052 missing");
    assert!((mat.default_k_factor - 0.40).abs() < 1e-9);
    assert!(list_materials().len() >= 6);

    // 2 mm sheet, 2 mm inside radius, 90° bend, K = 0.40:
    // BA = (pi/2) * (2 + 0.4*2) = 1.5707963 * 2.8 = 4.3982297
    // OSSB = (2 + 2) * tan(45°) = 4.0
    // BD = 2*4.0 - 4.3982297 = 3.6017703
    let c = compute_bend(2.0, 2.0, 90.0, 0.40).expect("bend calc failed");
    assert!((c.bend_allowance - (PI * 0.5 * 2.8)).abs() < 1e-6);
    assert!((c.outside_setback - 4.0).abs() < 1e-6);
    assert!((c.bend_deduction - (8.0 - PI * 0.5 * 2.8)).abs() < 1e-6);
}

#[test]
fn unfold_emits_layered_r12_dxf_and_fold_builds_analytic_watertight_step() {
    let bracket = SheetPart {
        name: "u_bracket".into(),
        width: 60.0,
        depth: 30.0,
        thickness: 2.0,
        bend_radius: 2.0,
        material: Some("alu5052".into()),
        k_factor: None,
        flanges: vec![
            BendFlange {
                edge: FlangeEdge::East,
                length: 20.0,
                angle_deg: 90.0,
                bend_radius: None,
            },
            BendFlange {
                edge: FlangeEdge::West,
                length: 20.0,
                angle_deg: -90.0,
                bend_radius: None,
            },
        ],
        holes: vec![
            SheetHole {
                x: -10.0,
                y: 0.0,
                diameter: 5.0,
            },
            SheetHole {
                x: 10.0,
                y: 0.0,
                diameter: 5.0,
            },
        ],
    };

    let fp = unfold(&bracket).expect("unfold failed");
    let bd = compute_bend(2.0, 2.0, 90.0, 0.40).unwrap().bend_deduction;
    let expected_flat_w = 60.0 + 2.0 * (20.0 - bd);
    assert!(
        (fp.flat_width - expected_flat_w).abs() < 1e-6,
        "flat_width={} expected={expected_flat_w}",
        fp.flat_width
    );
    assert_eq!(fp.bend_lines.len(), 2);
    assert!(fp.bend_lines.iter().any(|b| b.direction == BendDirection::Up));
    assert!(fp.bend_lines.iter().any(|b| b.direction == BendDirection::Down));

    let dxf = fp.to_r12_dxf();
    assert!(dxf.contains("AC1009"));
    assert!(dxf.contains("\nCUT\n"));
    assert!(dxf.contains("\nHOLE\n"));
    assert!(dxf.contains("\nBEND_UP\n"));
    assert!(dxf.contains("\nBEND_DOWN\n"));

    let folded = fold(&bracket).expect("fold failed");
    assert!(folded.watertight, "folded sheet must be watertight");
    assert!(folded.volume_mm3 > 1000.0);
    assert!(
        folded.analytic_cylinders >= 6,
        "expected >= 6 analytic cylinders (2 bends * 2 + 2 holes), got {}",
        folded.analytic_cylinders
    );
    let step = folded.to_step_bytes().expect("STEP export failed");
    let step_txt = String::from_utf8(step).unwrap();
    assert!(step_txt.contains("MANIFOLD_SOLID_BREP"));
    assert!(step_txt.contains("CYLINDRICAL_SURFACE"));
}
