//! Regression tests for #883: 2D parametric sketch constraint solver in `sculta-cad`.
use sculta_cad::{
    solve_sketch, EntityRef, SketchConstraint, SketchEntity, SketchSpec, SketchStatus,
};

fn eref(entity: &str, anchor: Option<&str>) -> EntityRef {
    EntityRef {
        entity: entity.into(),
        anchor: anchor.map(str::to_string),
    }
}

fn mounting_plate_spec(width: f64, include_end_offset: bool, extra_conflict: bool) -> SketchSpec {
    let mut constraints = vec![
        SketchConstraint::Horizontal {
            name: "left_on_centerline".into(),
            a: eref("hole_l", None),
            b: eref("plate", Some("center")),
            driving: true,
        },
        SketchConstraint::SymmetricX {
            name: "holes_symmetric".into(),
            a: eref("hole_l", None),
            b: eref("hole_r", None),
            axis_x: 0.0,
            driving: true,
        },
        SketchConstraint::Radius {
            name: "hole_l_radius".into(),
            circle: "hole_l".into(),
            value: 2.0,
            driving: true,
        },
        SketchConstraint::EqualRadius {
            name: "equal_holes".into(),
            a: "hole_l".into(),
            b: "hole_r".into(),
            driving: true,
        },
        SketchConstraint::DistanceX {
            name: "ref_center_pitch".into(),
            a: eref("hole_l", None),
            b: eref("hole_r", None),
            value: 0.0,
            signed: true,
            driving: false,
        },
    ];
    if include_end_offset {
        constraints.push(SketchConstraint::DistanceX {
            name: "end_offset_8mm".into(),
            a: eref("plate", Some("left")),
            b: eref("hole_l", None),
            value: 8.0,
            signed: true,
            driving: true,
        });
    }
    if extra_conflict {
        constraints.push(SketchConstraint::DistanceX {
            name: "conflict_pitch_40mm".into(),
            a: eref("hole_l", None),
            b: eref("hole_r", None),
            value: 40.0,
            signed: true,
            driving: true,
        });
    }
    SketchSpec {
        entities: vec![
            SketchEntity::Rect {
                id: "plate".into(),
                cx: 0.0,
                cy: 0.0,
                w: width,
                h: 30.0,
                fixed_center: true,
                fixed_size: true,
            },
            SketchEntity::Circle {
                id: "hole_l".into(),
                x: -10.0,
                y: 3.0,
                r: 1.5,
                fixed_center: false,
                fixed_radius: false,
            },
            SketchEntity::Circle {
                id: "hole_r".into(),
                x: 10.0,
                y: -2.0,
                r: 3.0,
                fixed_center: false,
                fixed_radius: false,
            },
        ],
        constraints,
    }
}

#[test]
fn issue_883_mounting_plate_full_under_and_conflicting() {
    // 1. Width 60 mm -> solves X = ±22 mm, Y = 0, R = 2, DOF = 0.
    let res60 = solve_sketch(&mounting_plate_spec(60.0, true, false)).expect("solve 60");
    assert_eq!(res60.status, SketchStatus::FullyConstrained, "{res60:?}");
    assert_eq!(res60.degrees_of_freedom, 0);
    assert!(res60.conflicting_constraints.is_empty());
    let hl = match &res60.entities[1] {
        SketchEntity::Circle { x, y, r, .. } => (*x, *y, *r),
        other => panic!("expected circle, got {other:?}"),
    };
    let hr = match &res60.entities[2] {
        SketchEntity::Circle { x, y, r, .. } => (*x, *y, *r),
        other => panic!("expected circle, got {other:?}"),
    };
    assert!((hl.0 - (-22.0)).abs() < 1e-6 && hl.1.abs() < 1e-6 && (hl.2 - 2.0).abs() < 1e-6);
    assert!((hr.0 - 22.0).abs() < 1e-6 && hr.1.abs() < 1e-6 && (hr.2 - 2.0).abs() < 1e-6);
    assert!((res60.reference_dimensions["ref_center_pitch"] - 44.0).abs() < 1e-5);

    // 2. Width 80 mm -> solves X = ±32 mm, DOF = 0.
    let res80 = solve_sketch(&mounting_plate_spec(80.0, true, false)).expect("solve 80");
    assert_eq!(res80.status, SketchStatus::FullyConstrained);
    assert_eq!(res80.degrees_of_freedom, 0);
    let hl80 = match &res80.entities[1] {
        SketchEntity::Circle { x, .. } => *x,
        _ => unreachable!(),
    };
    let hr80 = match &res80.entities[2] {
        SketchEntity::Circle { x, .. } => *x,
        _ => unreachable!(),
    };
    assert!((hl80 - (-32.0)).abs() < 1e-6 && (hr80 - 32.0).abs() < 1e-6);
    assert!((res80.reference_dimensions["ref_center_pitch"] - 64.0).abs() < 1e-5);

    // 3. Remove driving 8 mm end offset -> 1 remaining degree of freedom.
    let under = solve_sketch(&mounting_plate_spec(60.0, false, false)).expect("solve under");
    assert_eq!(under.status, SketchStatus::UnderConstrained, "{under:?}");
    assert_eq!(under.degrees_of_freedom, 1);

    // 4. Width 60 + 8 mm offset + conflicting 40 mm pitch -> Conflicting, entities left unchanged.
    let spec_conflict = mounting_plate_spec(60.0, true, true);
    let conflict = solve_sketch(&spec_conflict).expect("solve conflict");
    assert_eq!(conflict.status, SketchStatus::Conflicting, "{conflict:?}");
    assert!(
        !conflict.conflicting_constraints.is_empty(),
        "must name conflicting constraints"
    );
    // Input entities remain intact on conflict.
    if let SketchEntity::Circle { x, .. } = &conflict.entities[1] {
        assert!((*x - (-10.0)).abs() < 1e-9);
    }
}

#[test]
fn issue_883_tangent_circles_solve_cleanly() {
    let spec = SketchSpec {
        entities: vec![
            SketchEntity::Circle {
                id: "c1".into(),
                x: 0.0,
                y: 0.0,
                r: 5.0,
                fixed_center: true,
                fixed_radius: true,
            },
            SketchEntity::Circle {
                id: "c2".into(),
                x: 12.0,
                y: 1.0,
                r: 3.0,
                fixed_center: false,
                fixed_radius: true,
            },
        ],
        constraints: vec![
            SketchConstraint::FixY {
                name: "on_x_axis".into(),
                target: eref("c2", None),
                value: 0.0,
                driving: true,
            },
            SketchConstraint::TangentCircles {
                name: "tangent_ext".into(),
                a: "c1".into(),
                b: "c2".into(),
                internal: false,
                driving: true,
            },
        ],
    };
    let res = solve_sketch(&spec).expect("solve tangent");
    assert_eq!(res.status, SketchStatus::FullyConstrained, "{res:?}");
    if let SketchEntity::Circle { x, y, .. } = &res.entities[1] {
        assert!((*x - 8.0).abs() < 1e-5 && y.abs() < 1e-5, "got ({x}, {y})");
    }
}
