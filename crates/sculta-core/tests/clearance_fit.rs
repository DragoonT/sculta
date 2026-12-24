use sculta_core::{
    boolean::{boolean_op, BoolOp},
    math::Vec3,
    primitives::{make_box, make_cylinder, make_pipe},
    spatial::{clearance, clearance_analytic, ClearanceSource},
    PolyMesh,
};

fn bar(x: f64, y: f64, z: f64, at: Vec3) -> PolyMesh {
    let mut mesh = make_box(x, y, z, 0);
    mesh.translate(at);
    mesh
}

#[test]
fn transverse_face_piercing_has_a_shared_witness() {
    let mut a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    let mut b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, 0.005));
    for rotation in [0.0, 17.0, 82.0] {
        a.rotate_deg(rotation, 7.0, 3.0);
        b.rotate_deg(rotation, 7.0, 3.0);
        for (p, q) in [(&a, &b), (&b, &a)] {
            let hit = clearance(p, q);
            assert!(hit.intersecting);
            assert_eq!(hit.min_distance, 0.0);
            assert_eq!(hit.closest_a, hit.closest_b);
        }
    }
}

#[test]
fn contact_coplanar_and_positive_gap() {
    let a = bar(1.0, 0.08, 0.10, Vec3::ZERO);
    for (z, gap) in [(0.08, 0.0), (0.081, 0.001), (0.09, 0.01)] {
        let b = bar(0.08, 1.0, 0.06, Vec3::new(0.08, 0.10, z));
        let hit = clearance(&a, &b);
        assert!(!hit.intersecting, "coplanar touch or positive gap must not report intersecting");
        assert_eq!(hit.flush_contact, gap == 0.0);
        assert!((hit.min_distance - gap).abs() < 1e-10);
    }
}

#[test]
fn issue_142_flush_stacked_parts_report_contact_not_intersecting() {
    let mut a = make_box(10.0, 10.0, 2.0, 1);
    a.translate(Vec3::new(0.0, 0.0, 1.0)); // z in [0, 2]
    let mut b = make_box(10.0, 10.0, 2.0, 2);
    b.translate(Vec3::new(0.0, 0.0, 3.0)); // z in [2, 4]

    let rep = clearance(&a, &b);
    assert!(!rep.intersecting, "flush stacked boxes must not report intersecting");
    assert!(rep.flush_contact, "flush stacked boxes must report flush_contact");
    assert_eq!(rep.min_distance, 0.0);
    let s = rep.summary("a", "b");
    assert!(s.contains("CONTACT") && !s.contains("INTERSECTING"), "summary={s}");

    // Cylinder placed flush on top via place_on_mesh (same as `cyl(2, 5) | on(a)`).
    let mut cyl = sculta_core::primitives::make_cylinder(2.0, 5.0, 32, 3);
    sculta_core::spatial::place_on_mesh(&mut cyl, &a, 0.0);
    let crep = clearance(&a, &cyl);
    assert!(!crep.intersecting, "on(a) cylinder must not report intersecting");
    assert!(crep.flush_contact, "on(a) cylinder must report flush_contact");
    assert_eq!(crep.min_distance, 0.0);
    let cs = crep.summary("a", "b");
    assert!(cs.contains("CONTACT") && !cs.contains("INTERSECTING"), "summary={cs}");

    // Actual penetration still reports INTERSECTING.
    let mut pen = make_box(10.0, 10.0, 2.0, 4);
    pen.translate(Vec3::new(0.0, 0.0, 2.5)); // z in [1.5, 3.5], overlaps [1.5, 2.0]
    let prep = clearance(&a, &pen);
    assert!(prep.intersecting, "overlapping boxes must report intersecting");
    assert!(!prep.flush_contact);
    assert!(prep.summary("a", "pen").contains("INTERSECTING"));
}

#[test]
fn contact_band_scales_with_part_size() {
    for (size, gap) in [(1e-3, 1e-6), (1.0, 1e-6), (1e6, 1e-3)] {
        let a = make_box(size, size, size, 0);
        let mut b = make_box(size, size, size, 1);
        b.translate(Vec3::new(size + gap, 0.0, 0.0));
        let hit = clearance(&a, &b);
        assert!(
            !hit.intersecting,
            "size={size}: a {gap} gap must stay clear"
        );
        let rel = (hit.min_distance - gap).abs() / gap;
        assert!(
            rel < 1e-6,
            "size={size}: distance {} vs gap {gap}",
            hit.min_distance
        );

        let mut touching = make_box(size, size, size, 2);
        touching.translate(Vec3::new(size, 0.0, 0.0));
        // Zero distance, not `intersecting`: flush contact may get its own contact kind.
        assert_eq!(
            clearance(&a, &touching).min_distance,
            0.0,
            "size={size}: exact contact must report zero distance"
        );
    }
}

#[test]
fn contained_islands_are_independent_of_order() {
    let outer = bar(0.5, 0.5, 0.5, Vec3::ZERO);
    let inner = bar(0.03, 0.08, 0.01, Vec3::new(0.1, 0.1, 0.1));
    let mut islands = bar(0.05, 0.05, 0.05, Vec3::new(1.0, 0.0, 0.0));
    assert!(!clearance(&islands, &outer).intersecting);
    islands.append_mesh(&inner);
    assert!(clearance(&islands, &outer).intersecting);
    assert!(clearance(&outer, &islands).intersecting);
}

#[test]
fn empty_mesh_has_no_contact() {
    let empty = PolyMesh::new();
    let mesh = make_box(1.0, 1.0, 1.0, 0);
    for (a, b) in [(&empty, &mesh), (&mesh, &empty)] {
        let hit = clearance(a, b);
        assert!(!hit.intersecting);
        assert!(hit.min_distance.is_infinite());
    }
}

#[test]
fn translated_boxes_agree_with_analytical_distance() {
    let a = bar(0.9, 0.07, 0.11, Vec3::ZERO);
    for x in [-0.51_f64, -0.4, 0.0, 0.07, 0.49, 0.65] {
        for y in [-0.4_f64, 0.09, 0.6] {
            for z in [-0.16_f64, -0.02, 0.01, 0.09] {
                let b = bar(0.09, 0.83, 0.05, Vec3::new(x, y, z));
                let distance = Vec3::new(
                    (x.abs() - 0.495).max(0.0),
                    (y.abs() - 0.45).max(0.0),
                    (z.abs() - 0.08).max(0.0),
                )
                .len();
                let result = clearance(&a, &b);
                assert_eq!(result.intersecting, distance == 0.0);
                assert!((result.min_distance - distance).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn issue_813_analytic_coaxial_clearance_is_rotation_and_segs_invariant() {
    let bore_r = 10.0_f64; // Ø20 mm bore
    let shaft_r = 9.9965_f64; // Ø19.993 mm shaft -> true radial gap = 0.0035 mm
    let expected_gap = 0.0035_f64;

    for segs in [16usize, 32, 64, 128] {
        let plate = make_box(40.0, 40.0, 10.0, 1);
        let cutter = make_cylinder(bore_r, 20.0, segs, 2);
        let bore_part = boolean_op(&plate, &cutter, BoolOp::Difference, None, 10).unwrap();

        // Every 0.25° step from 0° to 11.25° (46 angles).
        for step in 0..=45 {
            let deg = (step as f64) * 0.25;
            let mut shaft = make_cylinder(shaft_r, 20.0, segs, 3);
            shaft.rotate_deg(0.0, 0.0, deg);

            for (a, b) in [(&bore_part, &shaft), (&shaft, &bore_part)] {
                let rep = clearance_analytic(a, b);
                assert_eq!(
                    rep.source,
                    ClearanceSource::Analytic,
                    "segs={segs} deg={deg}: expected Analytic source"
                );
                assert!(!rep.intersecting, "segs={segs} deg={deg}: must not intersect");
                assert!(!rep.flush_contact, "segs={segs} deg={deg}: must not be flush");
                assert!(
                    (rep.min_distance - expected_gap).abs() <= 1e-9,
                    "segs={segs} deg={deg}: min_distance={} != {expected_gap}",
                    rep.min_distance
                );
                assert!(
                    (rep.radius_diff.unwrap() - expected_gap).abs() <= 1e-9,
                    "segs={segs} deg={deg}: radius_diff={:?}",
                    rep.radius_diff
                );
                assert!(
                    rep.axis_offset.unwrap().abs() <= 1e-9,
                    "segs={segs} deg={deg}: axis_offset={:?}",
                    rep.axis_offset
                );
            }
        }
    }

    // Confirm mesh clearance() remains unchanged (still reports INTERSECTING at 5.625° with segs=32).
    let plate32 = make_box(40.0, 40.0, 10.0, 1);
    let bore32 = boolean_op(&plate32, &make_cylinder(bore_r, 20.0, 32, 2), BoolOp::Difference, None, 11)
        .unwrap();
    let mut shaft32 = make_cylinder(shaft_r, 20.0, 32, 3);
    shaft32.rotate_deg(0.0, 0.0, 5.625);
    let mesh_rep = clearance(&bore32, &shaft32);
    assert!(
        mesh_rep.intersecting,
        "mesh clearance() behavior at segs=32 5.625° must stay unchanged"
    );
}

#[test]
fn analytic_clearance_reports_eccentricity_interference_shielding_and_mesh_fallback() {
    let bore_part = boolean_op(
        &make_box(40.0, 40.0, 10.0, 1),
        &make_cylinder(10.0, 20.0, 32, 2),
        BoolOp::Difference,
        None,
        12,
    )
    .unwrap();

    // 1. Eccentric shaft offset by 0.001 mm -> min_distance = 0.0025 mm, axis_offset = 0.001 mm.
    let mut eccentric = make_cylinder(9.9965, 20.0, 32, 3);
    eccentric.translate(Vec3::new(0.001, 0.0, 0.0));
    let ecc_rep = clearance_analytic(&bore_part, &eccentric);
    assert_eq!(ecc_rep.source, ClearanceSource::Analytic);
    assert!(!ecc_rep.intersecting);
    assert!((ecc_rep.radius_diff.unwrap() - 0.0035).abs() <= 1e-9);
    assert!((ecc_rep.axis_offset.unwrap() - 0.001).abs() <= 1e-9);
    assert!((ecc_rep.min_distance - 0.0025).abs() <= 1e-9);

    // 2. Interference fit (shaft R=10.005 > bore R=10.0).
    let press_shaft = make_cylinder(10.005, 20.0, 32, 4);
    let int_rep = clearance_analytic(&bore_part, &press_shaft);
    assert_eq!(int_rep.source, ClearanceSource::Analytic);
    assert!(int_rep.intersecting);
    assert_eq!(int_rep.min_distance, 0.0);
    assert!((int_rep.radius_diff.unwrap() - 0.005).abs() <= 1e-9);

    // 3. Concentric pipe-in-pipe: must pick mating (housing bore R=10, shaft boss R=9.9965),
    //    NOT the shielded (shaft bore R=5, housing boss R=24) pair.
    let outer_pipe = make_pipe(24.0, 10.0, 8.0, 32, 5).unwrap();
    let inner_pipe = make_pipe(9.9965, 5.0, 20.0, 32, 6).unwrap();
    let pipe_rep = clearance_analytic(&outer_pipe, &inner_pipe);
    assert_eq!(pipe_rep.source, ClearanceSource::Analytic);
    assert!(!pipe_rep.intersecting);
    assert!((pipe_rep.min_distance - 0.0035).abs() <= 1e-9);

    // 4. Fallback to Mesh for non-cylindrical parts (two boxes).
    let b1 = bar(10.0, 10.0, 10.0, Vec3::ZERO);
    let b2 = bar(10.0, 10.0, 10.0, Vec3::new(12.5, 0.0, 0.0));
    let mesh_fallback = clearance_analytic(&b1, &b2);
    assert_eq!(mesh_fallback.source, ClearanceSource::Mesh);
    assert!(mesh_fallback.radius_diff.is_none());
    assert!(mesh_fallback.axis_offset.is_none());
    assert!((mesh_fallback.min_distance - 2.5).abs() <= 1e-9);
    assert!(mesh_fallback.summary("b1", "b2").contains("[mesh]"));
}
