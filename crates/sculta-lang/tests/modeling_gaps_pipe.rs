//! End-to-end `Sculta-Pipe` tests for the 4 high-leverage core modeling additions:
//! 1. 2D Sketch Primitives + 2D Booleans (`rect2d`/`circle2d`/`slot2d`/`fillet2d`/`cut2d`/`offset2d` + `extrude2d`)
//! 2. Declarative `assert` Spatial & Kinematic Contracts (`grounded`, `connected`, `clearance`, `swing_clear`, `slide_clear`)
//! 3. Smooth SDF Booleans (`smooth_add`/`smooth_cut`/`smooth_intersect`)
//! 4. Topology-Preserving Mesh Healing (`repair()`)

use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, eval_script_typed, Dialect, LangError};

fn is_wt(inv: &MeshInvariants) -> bool {
    inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0
}

#[test]
fn test_pipe_2d_sketch_booleans_and_extrude_pipeline() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
units("mm")
plate = rect2d(60, 40)
  | fillet2d(6)
  | cut2d(slot2d(20, 8))
  | cut2d(circle2d(3, at=(-22, -12)))
  | cut2d(circle2d(3, at=(22, 12)))
  | extrude2d(0, 5)
  | mat("steel", color=(0.6, 0.7, 0.8), metallic=0.85, roughness=0.25)

assert grounded(plate, z=0)
assert connected(plate)
assert section_loops(plate, 2.5) == 4
assert size_x(plate) == 60
assert size_y(plate) == 40
assert size_z(plate) == 5
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    let m = s.get_part("plate").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(is_wt(&inv), "inv={inv:?}");
    assert!(inv.signed_volume.abs() > 8000.0 && inv.signed_volume.abs() < 12000.0);
}

#[test]
fn test_pipe_2d_functional_offset_chamfer_union_intersect() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
_a = rect2d(10, 10) | chamfer2d(1)
_b = ellipse2d(6, 3, at=(5, 0))
_u = union2d(_a, _b) | offset2d(1.5, join="round")
_h = regpoly2d(6, 2.0, at=(0, 0), rot=15)
part = extrude2d(cut2d(_u, _h), 0, 4)

_c = intersect2d(rect2d(8, 8, at=(-2, 0)), rect2d(8, 8, at=(2, 0)))
chip = _c | extrude2d(0, 2) | move(0, 0, 4)

assert connected()
assert size_z(chip) == 2
assert volume(chip) == 64
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    assert!(is_wt(&MeshInvariants::compute(s.get_part("part").unwrap())));
    assert!(is_wt(&MeshInvariants::compute(s.get_part("chip").unwrap())));
}

#[test]
fn test_pipe_declarative_assert_pass_and_fail_rollback() {
    let mut s = Scene::new();
    s.strict_manifold = true;

    // 1. Passing assembly with kinematic swing & slide contracts
    let ok_script = r#"
base = box(10, 10, 1, z0=0)
arm = box(4, 0.5, 0.5, at=(2, 0, 1.5))
post = box(1, 1, 3, at=(0, 6, 0), z0=0)
drawer = box(2, 2, 1, at=(0, -3, 1.5))

assert grounded(base, z=0)
assert clearance(arm, post) > 4.0
assert swing_clear(arm, post, origin=(0, 0, 1.5), axis=z, deg=90, steps=16, tol=2) > 1.0
assert slide_clear(drawer, post, dir=x, dist=4, steps=12) > 5.0
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, ok_script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    assert_eq!(s.part_names().len(), 4);

    // 2. Failing clearance assert must return InvariantViolation with exact delta AND roll back
    let fail_script = r#"
blocker = box(1, 1, 3, at=(2, 2, 0), z0=0)
assert swing_clear(arm, blocker, origin=(0, 0, 1.5), axis=z, deg=90, steps=16) >= 0.01, "arm hits blocker"
"#;
    let err = eval_script_typed(&mut s, Dialect::Pipe, fail_script).unwrap_err();
    assert!(
        matches!(err, LangError::InvariantViolation { ref part, ref reason, .. } if part == "assert" && reason.contains("arm hits blocker") && reason.contains("delta=")),
        "unexpected error: {err:?}"
    );
    // Transactional rollback: `blocker` must NOT exist in the scene!
    assert!(
        s.get_part("blocker").is_err(),
        "failed assert did not roll back scene"
    );

    // 3. Intersecting clearance fails `>= 0`
    let overlap_err = eval_script_typed(
        &mut s,
        Dialect::Pipe,
        "a = box(2, 2, 2)\nb = box(2, 2, 2, at=(0.5, 0, 0))\nassert clearance(a, b) >= 0",
    )
    .unwrap_err();
    assert!(overlap_err.is_invariant_violation(), "err={overlap_err:?}");

    // 4. Disconnected scene fails `assert connected()`
    let disc_err = eval_script_typed(
        &mut s,
        Dialect::Pipe,
        "floating = box(1, 1, 1, at=(0, 0, 50))\nassert connected()",
    )
    .unwrap_err();
    assert!(disc_err.is_invariant_violation(), "err={disc_err:?}");
}

#[test]
fn test_pipe_smooth_sdf_booleans_and_repair() {
    let mut s = Scene::new();
    s.strict_manifold = true;

    let script = r#"
body = box(2, 2, 2)
  | mat("body", color=(0.8, 0.3, 0.2))
  | smooth_add(cyl(0.6, 3.4) | mat("boss", color=(0.2, 0.5, 0.8)), 0.3)

hollow = box(2, 2, 2) | scut(cyl(0.6, 3.0), 0.2)
lens = sphere(1.2) | smooth_intersect(sphere(1.2, at=(0.8, 0, 0)), 0.2)
healed = box(2, 2, 2) | repair()

assert volume(body) > 8.0
assert volume(hollow) < 8.0
assert volume(lens) > 0.5
assert volume(healed) == 8.0
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);
    for name in ["body", "hollow", "lens", "healed"] {
        let inv = MeshInvariants::compute(s.get_part(name).unwrap());
        assert!(is_wt(&inv), "{name} not watertight: {inv:?}");
    }
    assert!(
        obs.text.contains("repair(healed): WT=ok"),
        "obs={}",
        obs.text
    );
}
