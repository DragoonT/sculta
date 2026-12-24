//! End-to-end mechanical CAD benchmark suite (#888) exercising:
//! - #883: 2D parametric sketch constraint solver (plate 60 -> 80 mm edit)
//! - #884: Face-attached workplanes & persistent topological reference tracking (20° -> 35° slope,
//!   adjacent chamfer tolerance, and split-face failure detection)
//! - #885: Assembly joints (`rigid`, `revolute`, `slider`) + motion envelope clearance checks
//!   (hinged lid 0° -> 110°, bore shift, 120° limit rejection, 75° stop collision)
//! - #887: Queryable analytic trimmed solid (Ø32/Ø20×8 mm ring exact volume across two mesh
//!   resolutions + strict analytic STEP export & round-trip)

use sculta_cad::{
    evaluate_joint_motion, import_step_bytes, place_by_joint, resolve_face_reference,
    solve_sketch, AnalyticSolid, EntityRef, FaceReference, JointFrame, JointKind, JointSpec,
    ReferenceStatus, SketchConstraint, SketchEntity, SketchSpec, SketchStatus,
};
use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Scene, Unit};
use sculta_lang::pipeline::eval_pipe;
use std::f64::consts::PI;

fn build_sloped_pad_scene(slope_deg: f64, add_chamfer: bool, split_with_slot: bool) -> Scene {
    let mut scene = Scene::new();
    let extra_chamfer = if add_chamfer {
        " | bevel(bottom_rim, 1.0)"
    } else {
        ""
    };
    let extra_slot = if split_with_slot {
        " | cut(box(4, 50, 40, at=(0, 0, 12)))"
    } else {
        ""
    };
    // Build a block tilted around X by `slope_deg` so its top face is an inclined mounting pad.
    let script = format!(
        r#"
        units("mm")
        pad = box(30, 24, 12) | rot({slope_deg}, 0, 0){extra_chamfer}{extra_slot}
        "#
    );
    eval_pipe(&mut scene, &script).expect("sloped pad script failed");
    scene
}

#[test]
fn issue_884_workplane_tracks_slope_edit_chamfer_and_detects_face_split() {
    // 1. Initial 20° sloped pad: resolve the sloped top face and attach a local counterbored hole.
    let scene_20 = build_sloped_pad_scene(20.0, false, false);
    let n20_y = -(20.0_f64.to_radians().sin());
    let n20_z = 20.0_f64.to_radians().cos();
    let reference = FaceReference {
        id: "sloped_mount_face".into(),
        part: "pad".into(),
        face_tag: Some("top".into()),
        expected_normal: Some([0.0, n20_y, n20_z]),
        normal_tol_deg: 25.0,
        anchor_hint: Some([0.0, 0.0, 6.0]),
        edge_axis_hint: Some([1.0, 0.0, 0.0]),
        dependent_features: vec!["cbore_m4".into(), "locating_boss".into()],
    };

    let wp20 = match resolve_face_reference(&scene_20, &reference) {
        ReferenceStatus::Resolved { workplane } => workplane,
        other => panic!("expected 20° face to resolve, got: {other:?}"),
    };
    let n20 = Vec3::new(wp20.normal[0], wp20.normal[1], wp20.normal[2]);
    let angle20 = n20.dot(Vec3::Z).clamp(-1.0, 1.0).acos().to_degrees();
    assert!((angle20 - 20.0).abs() < 0.5, "expected 20° tilt, got {angle20}");

    // 2. Parametric rebuild: change slope from 20° -> 35° and add an adjacent chamfer.
    let scene_35 = build_sloped_pad_scene(35.0, true, false);
    let wp35 = match resolve_face_reference(&scene_35, &reference) {
        ReferenceStatus::Resolved { workplane } => workplane,
        other => panic!("expected 35° chamfered face to stay resolved, got: {other:?}"),
    };
    let n35 = Vec3::new(wp35.normal[0], wp35.normal[1], wp35.normal[2]);
    let angle35 = n35.dot(Vec3::Z).clamp(-1.0, 1.0).acos().to_degrees();
    assert!((angle35 - 35.0).abs() < 0.5, "expected 35° tilt, got {angle35}");

    // Attach a local cylindrical boss onto the resolved 35° workplane and verify it stays watertight.
    let local_boss = sculta_core::primitives::make_cylinder(3.0, 8.0, 24, 10);
    let placed_boss = wp35.place_mesh_on_plane(&local_boss);
    let merged = boolean_op(
        scene_35.get_part("pad").unwrap(),
        &placed_boss,
        BoolOp::Union,
        None,
        11,
    )
    .expect("union boss on 35° workplane failed");
    assert!(sculta_core::MeshInvariants::compute(&merged).watertight);

    // 3. Split the referenced face into two disconnected coplanar patches with a central slot.
    let scene_split = build_sloped_pad_scene(20.0, false, true);
    match resolve_face_reference(&scene_split, &reference) {
        ReferenceStatus::Split {
            patches,
            affected_features,
            ..
        } => {
            assert_eq!(patches.len(), 2, "expected 2 split patches");
            assert_eq!(affected_features, vec!["cbore_m4", "locating_boss"]);
        }
        other => panic!("expected Split status when face is bisected, got: {other:?}"),
    }

    // 4. Delete the part -> Missing with affected features reported.
    let empty_scene = Scene::new();
    match resolve_face_reference(&empty_scene, &reference) {
        ReferenceStatus::Missing {
            affected_features, ..
        } => {
            assert_eq!(affected_features, vec!["cbore_m4", "locating_boss"]);
        }
        other => panic!("expected Missing status, got: {other:?}"),
    }
}

#[test]
fn issue_885_hinged_lid_joint_travel_limits_and_stop_collision() {
    // Base housing with a hinge knuckle at (0, 0, 10) and hinge axis along X.
    let base_mesh = sculta_core::primitives::make_box(40.0, 40.0, 10.0, 1);
    // Lid modeled in its own local frame: hinge bore at (0, 0, 0), lid extends along +Y (y in [2, 32]), z in [0, 3].
    let mut lid_local = sculta_core::primitives::make_box(36.0, 30.0, 3.0, 2);
    lid_local.translate(Vec3::new(0.0, 17.0, 1.5));

    let make_hinge = |hinge_y: f64| JointSpec {
        name: "lid_hinge".into(),
        host: JointFrame {
            name: "base_hinge_bore".into(),
            part: "base".into(),
            origin: [0.0, hinge_y, 12.0],
            axis: [1.0, 0.0, 0.0],
            ref_dir: [0.0, 1.0, 0.0],
        },
        child: JointFrame {
            name: "lid_hinge_bore".into(),
            part: "lid".into(),
            origin: [0.0, 0.0, 0.0],
            axis: [1.0, 0.0, 0.0],
            ref_dir: [0.0, 1.0, 0.0],
        },
        kind: JointKind::Revolute {
            min_deg: 0.0,
            max_deg: 110.0,
        },
    };

    // Stop wall positioned behind the hinge that blocks the lid around ~75° when opened upward.
    // As lid rotates around +X by +theta, a point (0, r, 0) goes to (0, r*cos(theta), 12 + r*sin(theta)).
    // Place an obstacle stop near (0, 2, 30) so at ~75° (y=17*cos(75°)=4.4, z=12+17*sin(75°)=28.4) it collides!
    let mut stop_mesh = sculta_core::primitives::make_box(20.0, 6.0, 12.0, 3);
    stop_mesh.translate(Vec3::new(0.0, 4.0, 30.0));

    let joint = make_hinge(-15.0);
    // 1. Sweep 0°..110° with only base bearing contact (ignored) -> CLEAR.
    let rep_clear = evaluate_joint_motion(
        &lid_local,
        &joint,
        &[("base".into(), &base_mesh)],
        0.0,
        110.0,
        22,
        0.1,
        &["base".into()],
    )
    .expect("clear sweep failed");
    assert!(rep_clear.clear, "expected clear sweep: {}", rep_clear.summary);
    assert_eq!(rep_clear.bearing_contacts_ignored, vec!["base"]);

    // 2. Move host bore by 4 mm: lid follows automatically from the named joint frame.
    let shifted_joint = make_hinge(-11.0);
    let lid_orig = place_by_joint(&lid_local, &joint.host, &joint.child, &joint.kind, 0.0).unwrap();
    let lid_shifted = place_by_joint(
        &lid_local,
        &shifted_joint.host,
        &shifted_joint.child,
        &shifted_joint.kind,
        0.0,
    )
    .unwrap();
    let dy = lid_shifted.aabb().min.y - lid_orig.aabb().min.y;
    assert!((dy - 4.0).abs() < 1e-6, "expected 4 mm shift, got {dy}");

    // 3. Request sweep to 120° (> 110° limit) -> rejected by travel limit.
    let rep_limit = evaluate_joint_motion(
        &lid_local,
        &joint,
        &[("base".into(), &base_mesh)],
        0.0,
        120.0,
        24,
        0.1,
        &["base".into()],
    )
    .expect("limit sweep failed");
    assert!(!rep_limit.clear);
    assert!(rep_limit.limit_exceeded);

    // 4. Add stop obstacle in the sweep path around ~75° -> detects collision & names obstacle!
    let joint_at_origin = make_hinge(0.0);
    let rep_hit = evaluate_joint_motion(
        &lid_local,
        &joint_at_origin,
        &[("base".into(), &base_mesh), ("stop_wall".into(), &stop_mesh)],
        0.0,
        110.0,
        44,
        0.1,
        &["base".into()],
    )
    .expect("stop sweep failed");
    assert!(!rep_hit.clear, "expected stop collision");
    assert_eq!(rep_hit.colliding_obstacle.as_deref(), Some("stop_wall"));
    let fail_deg = rep_hit.first_failing_value.expect("missing failing angle");
    assert!(
        (45.0..=95.0).contains(&fail_deg),
        "expected collision near ~75°, got {fail_deg}°"
    );
}

#[test]
fn issue_887_analytic_trimmed_solid_exact_ring_volume_and_strict_step() {
    // Ø32 mm outer cylinder, Ø20 mm bore, 8 mm tall -> exact volume = pi * (16^2 - 10^2) * 8 = 3920.70763... mm^3.
    let expected_vol = PI * (16.0_f64.powi(2) - 10.0_f64.powi(2)) * 8.0;

    let ring_coarse = AnalyticSolid::cylinder(16.0, 8.0, 24)
        .unwrap()
        .cut_cylinder(Vec3::ZERO, Vec3::Z, 10.0, 12.0, 24)
        .unwrap();
    let ring_fine = AnalyticSolid::cylinder(16.0, 8.0, 64)
        .unwrap()
        .cut_cylinder(Vec3::ZERO, Vec3::Z, 10.0, 12.0, 64)
        .unwrap();

    let audit_c = ring_coarse.audit_consistency();
    let audit_f = ring_fine.audit_consistency();
    assert!(audit_c.step_ready && audit_f.step_ready);
    assert_eq!(audit_c.faceted_face_count, 0);
    assert_eq!(audit_f.faceted_face_count, 0);

    // Exact analytic volume must match pi*(16^2 - 10^2)*8 to machine precision at BOTH resolutions!
    let vc = ring_coarse.exact_volume().expect("missing exact volume");
    let vf = ring_fine.exact_volume().expect("missing exact volume");
    assert!(
        (vc - expected_vol).abs() < 1e-6 && (vf - expected_vol).abs() < 1e-6,
        "exact volume mismatch: coarse={vc}, fine={vf}, expected={expected_vol}"
    );
    assert!((vc - vf).abs() < 1e-9, "exact volume must be resolution-independent");

    // Strict STEP export succeeds on analytic ring and round-trips through STEP importer.
    let step_bytes = ring_coarse
        .export_step_strict(Unit::Millimeter)
        .expect("strict STEP export failed");
    let step_txt = String::from_utf8(step_bytes.clone()).unwrap();
    assert!(step_txt.contains("CYLINDRICAL_SURFACE"));
    assert!(step_txt.contains("PLANE"));
    let imported = import_step_bytes(&step_bytes).expect("STEP round-trip import failed");
    assert!(imported.is_watertight());

    // Strict STEP export refuses a faceted mesh without analytic surfaces (no silent fallback!).
    let mut faceted: PolyMesh = ring_coarse.mesh().clone();
    faceted.surfaces.clear();
    for f in &mut faceted.faces {
        f.surface = None;
    }
    let faceted_solid = AnalyticSolid::from_mesh(faceted).unwrap();
    let err = faceted_solid
        .export_step_strict(Unit::Millimeter)
        .unwrap_err();
    assert!(
        err.to_string().contains("faceted"),
        "expected faceted refusal error, got: {err}"
    );
}

#[test]
fn issue_888_end_to_end_mechanical_cad_benchmark_suite() {
    // Pillar 1: Parametric sketch edit (width 60 mm -> 80 mm) keeping symmetric holes 8 mm from each end.
    let eref = |entity: &str, anchor: Option<&str>| EntityRef {
        entity: entity.into(),
        anchor: anchor.map(str::to_string),
    };
    let run_plate_sketch = |width: f64| {
        let spec = SketchSpec {
            entities: vec![
                SketchEntity::Rect {
                    id: "plate".into(),
                    cx: 0.0,
                    cy: 0.0,
                    w: width,
                    h: 40.0,
                    fixed_center: true,
                    fixed_size: true,
                },
                SketchEntity::Circle {
                    id: "hole_l".into(),
                    x: -10.0,
                    y: 2.0,
                    r: 4.0,
                    fixed_center: false,
                    fixed_radius: false,
                },
                SketchEntity::Circle {
                    id: "hole_r".into(),
                    x: 10.0,
                    y: -2.0,
                    r: 4.0,
                    fixed_center: false,
                    fixed_radius: false,
                },
            ],
            constraints: vec![
                SketchConstraint::Horizontal {
                    name: "hole_l_centerline".into(),
                    a: eref("hole_l", None),
                    b: eref("plate", Some("center")),
                    driving: true,
                },
                SketchConstraint::SymmetricX {
                    name: "holes_sym".into(),
                    a: eref("hole_l", None),
                    b: eref("hole_r", None),
                    axis_x: 0.0,
                    driving: true,
                },
                SketchConstraint::DistanceX {
                    name: "end_offset_8mm".into(),
                    a: eref("plate", Some("left")),
                    b: eref("hole_l", None),
                    value: 8.0,
                    signed: true,
                    driving: true,
                },
                SketchConstraint::Radius {
                    name: "hole_r_val".into(),
                    circle: "hole_l".into(),
                    value: 5.0,
                    driving: true,
                },
                SketchConstraint::EqualRadius {
                    name: "holes_eq".into(),
                    a: "hole_l".into(),
                    b: "hole_r".into(),
                    driving: true,
                },
                SketchConstraint::DistanceX {
                    name: "ref_pitch".into(),
                    a: eref("hole_l", None),
                    b: eref("hole_r", None),
                    value: 0.0,
                    signed: true,
                    driving: false,
                },
            ],
        };
        solve_sketch(&spec).expect("sketch solve failed")
    };
    let s60 = run_plate_sketch(60.0);
    let s80 = run_plate_sketch(80.0);
    assert_eq!(s60.status, SketchStatus::FullyConstrained);
    assert_eq!(s80.status, SketchStatus::FullyConstrained);
    assert!((s60.reference_dimensions["ref_pitch"] - 44.0).abs() < 1e-4);
    assert!((s80.reference_dimensions["ref_pitch"] - 64.0).abs() < 1e-4);

    // Pillar 2: Analytic trimmed solid + strict STEP export + STL/3MF export verification.
    let bracket = AnalyticSolid::box_solid(80.0, 40.0, 8.0)
        .unwrap()
        .cut_cylinder(Vec3::ZERO, Vec3::Z, 5.0, 12.0, 32)
        .unwrap();
    let audit = bracket.audit_consistency();
    assert!(audit.step_ready);
    let expected_bracket_vol = 80.0 * 40.0 * 8.0 - PI * 25.0 * 8.0;
    assert!(
        (audit.exact_volume.unwrap() - expected_bracket_vol).abs() < 1e-5,
        "bracket analytic volume mismatch"
    );
    let step = bracket.export_step_strict(Unit::Millimeter).unwrap();
    let stl = sculta_core::export::export_mesh_bytes_with_unit(
        bracket.mesh(),
        "stl",
        Unit::Millimeter,
    )
    .unwrap();
    let threemf = sculta_core::export::export_mesh_bytes_with_unit(
        bracket.mesh(),
        "3mf",
        Unit::Millimeter,
    )
    .unwrap();
    assert!(!step.is_empty() && !stl.is_empty() && !threemf.is_empty());

    // Emit structured benchmark summary JSON (verifying serializability for CI tracking).
    let report = serde_json::json!({
        "suite": "sculta_cad_m2_benchmark",
        "sketch_60_pitch_mm": s60.reference_dimensions["ref_pitch"],
        "sketch_80_pitch_mm": s80.reference_dimensions["ref_pitch"],
        "analytic_step_ready": audit.step_ready,
        "analytic_volume_mm3": audit.exact_volume,
        "step_bytes": step.len(),
        "stl_bytes": stl.len(),
        "threemf_bytes": threemf.len(),
    });
    assert!(report["analytic_step_ready"].as_bool().unwrap());
}
