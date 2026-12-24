use sculta_fem::{list_materials, lookup_material, solve_static_fem, BoundaryPlane, FemOptions};

#[test]
fn cantilever_beam_matches_euler_bernoulli_and_safety_factor() {
    assert!(list_materials().len() >= 9);
    let alu = lookup_material("alu6061").expect("alu6061 missing");

    // 100 x 10 x 10 mm Aluminum 6061 cantilever beam fixed at MinX, 100 N downward (-Z) at MaxX.
    // Analytical Euler-Bernoulli:
    //   I = b * h^3 / 12 = 10 * 1000 / 12 = 833.3333 mm^4
    //   w = F * L^3 / (3 * E * I) = 100 * 1e6 / (3 * 68900 * 833.3333) = 0.58055 mm
    //   sigma_root = F * L * (h/2) / I = 100 * 100 * 5 / 833.3333 = 60.0 MPa
    //   SF = 276 / 60 = 4.6
    let beam = sculta_core::primitives::make_box(100.0, 10.0, 10.0, 1);
    let opts = FemOptions {
        material: "alu6061".into(),
        fixed: BoundaryPlane::MinX,
        load_face: BoundaryPlane::MaxX,
        force_n: [0.0, 0.0, -100.0],
        max_grid_cells: 24,
        min_grid_cells: 4,
        scale_to_mm: 1.0,
        target_safety_factor: 2.0,
    };
    let rep = solve_static_fem(&beam, &opts).expect("FEM solve failed");
    assert!(rep.pass, "expected Alu6061 beam to pass: {}", rep.summary);
    assert!(rep.relative_residual < 1e-6);

    assert!(
        (0.35..=0.65).contains(&rep.max_displacement_mm),
        "unexpected tip deflection {} mm (analytical 0.581 mm)",
        rep.max_displacement_mm
    );
    assert!(
        (35.0..=75.0).contains(&rep.max_von_mises_mpa),
        "unexpected max von Mises {} MPa (analytical 60 MPa)",
        rep.max_von_mises_mpa
    );
    assert!(
        (rep.safety_factor - (alu.yield_strength_mpa / rep.max_von_mises_mpa)).abs() < 1e-6
    );

    // Same beam in PLA under 100 N should FAIL safety factor >= 2.0 (yield 50 MPa < ~60 MPa stress).
    let pla_opts = FemOptions {
        material: "pla".into(),
        ..opts
    };
    let rep_pla = solve_static_fem(&beam, &pla_opts).expect("PLA FEM solve failed");
    assert!(!rep_pla.pass, "expected PLA beam under 100 N to fail SF>=2: {}", rep_pla.summary);
    assert!(rep_pla.max_displacement_mm > rep.max_displacement_mm * 15.0);
}

#[test]
fn axial_bar_tension_matches_exact_formula() {
    // 50 x 10 x 10 mm steel bar under 10,000 N axial tension (+X):
    //   stress = F / A = 10,000 / 100 = 100.0 MPa
    //   delta = F * L / (E * A) = 10,000 * 50 / (205,000 * 100) = 0.02439 mm
    let bar = sculta_core::primitives::make_box(50.0, 10.0, 10.0, 1);
    let opts = FemOptions {
        material: "steel1018".into(),
        fixed: BoundaryPlane::MinX,
        load_face: BoundaryPlane::MaxX,
        force_n: [10_000.0, 0.0, 0.0],
        max_grid_cells: 10,
        min_grid_cells: 2,
        scale_to_mm: 1.0,
        target_safety_factor: 2.0,
    };
    let rep = solve_static_fem(&bar, &opts).expect("axial FEM solve failed");
    assert!(rep.pass);
    assert!(
        (rep.max_displacement_mm - 0.02439).abs() < 0.003,
        "axial elongation mismatch: {} mm",
        rep.max_displacement_mm
    );
    assert!(
        (rep.max_von_mises_mpa - 100.0).abs() < 15.0,
        "axial stress mismatch: {} MPa",
        rep.max_von_mises_mpa
    );
}
