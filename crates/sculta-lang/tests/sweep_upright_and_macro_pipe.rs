use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

/// Returns the tilt angle (in degrees) from horizontal (`Z = 0`) of the widest edge of a cap face.
fn cap_wide_edge_tilt_deg(mesh: &sculta_core::PolyMesh, tag: &str) -> f64 {
    let face = mesh
        .faces
        .iter()
        .find(|f| f.tags.iter().any(|t| t.as_str() == tag))
        .unwrap_or_else(|| panic!("missing face tagged '{tag}'"));
    let n = face.verts.len();
    let mut best_len = 0.0;
    let mut best_dir = Vec3::X;
    for i in 0..n {
        let a = mesh.verts[face.verts[i]];
        let b = mesh.verts[face.verts[(i + 1) % n]];
        let d = b - a;
        let l = d.len();
        if l > best_len {
            best_len = l;
            best_dir = d / l;
        }
    }
    best_dir.z.abs().clamp(0.0, 1.0).asin().to_degrees()
}

#[test]
fn sweep_up_keeps_stair_handrail_upright_while_default_stays_parallel_transport() {
    // Issue #831 exact repro: 0.6 x 0.1 rail climbing a square stair.
    let default_src = r#"
rail = sweep([(-0.3,-0.05),(0.3,-0.05),(0.3,0.05),(-0.3,0.05)],
             [(0,0,0),(4,0,4),(4,4,8),(0,4,12),(0,0,16),(4,0,20)])
"#;
    let mut scene_default = Scene::new();
    eval_script(&mut scene_default, Dialect::Pipe, default_src).expect("default sweep");
    let default_mesh = scene_default.get_part("rail").unwrap();
    assert!(MeshInvariants::compute(default_mesh).is_valid_solid());
    let default_start = cap_wide_edge_tilt_deg(default_mesh, "cap_start");
    let default_end = cap_wide_edge_tilt_deg(default_mesh, "cap_end");
    assert!(default_start < 1e-6, "start should be level, got {default_start}");
    assert!(
        default_end > 30.0,
        "default parallel transport should still roll on turning+climbing stair, got {default_end} deg"
    );

    let upright_src = r#"
rail = sweep([(-0.3,-0.05),(0.3,-0.05),(0.3,0.05),(-0.3,0.05)],
             [(0,0,0),(4,0,4),(4,4,8),(0,4,12),(0,0,16),(4,0,20)],
             up=(0,0,1))
"#;
    let mut scene_up = Scene::new();
    eval_script(&mut scene_up, Dialect::Pipe, upright_src).expect("upright sweep");
    let up_mesh = scene_up.get_part("rail").unwrap();
    let inv = MeshInvariants::compute(up_mesh);
    assert!(inv.is_valid_solid(), "upright sweep not watertight: {inv:?}");
    assert!(up_mesh.signed_volume() > 0.0);

    let up_start = cap_wide_edge_tilt_deg(up_mesh, "cap_start");
    let up_end = cap_wide_edge_tilt_deg(up_mesh, "cap_end");
    assert!(up_start < 1e-6, "upright start tilt={up_start}");
    assert!(up_end < 1e-6, "upright end tilt={up_end}");

    // Every ring (4 vertices per ring, 6 rings) must keep its wide edges horizontal (dz = 0).
    for r in 0..6 {
        let base = r * 4;
        let dz_bot = (up_mesh.verts[base + 1].z - up_mesh.verts[base].z).abs();
        let dz_top = (up_mesh.verts[base + 2].z - up_mesh.verts[base + 3].z).abs();
        assert!(
            dz_bot < 1e-9 && dz_top < 1e-9,
            "ring {r} wide edges tilted: dz_bot={dz_bot}, dz_top={dz_top}"
        );
    }
}

#[test]
fn sweep_up_keeps_asymmetric_kerb_top_above_base_and_supports_axis_shorthand_and_taper() {
    // Asymmetric kerb: wide base at y=0, narrow crown at y=+0.3.
    let src = r#"
kerb = sweep([(-0.2, 0.0), (0.2, 0.0), (0.1, 0.3), (-0.1, 0.3)],
             [(0,0,0), (4,0,2), (4,4,4), (0,4,6)],
             up=z)
tapered = sweep([(-0.2, 0.0), (0.2, 0.0), (0.1, 0.3), (-0.1, 0.3)],
                [(0,0,0), (4,0,2), (4,4,4)],
                scale_end=0.6, up=(0,0,1))
loop_rail = sweep([(-0.1,-0.05),(0.1,-0.05),(0.1,0.05),(-0.1,0.05)],
                  [(0,0,0),(4,0,2),(4,4,4),(0,4,2)],
                  closed=true, up=(0,0,1))
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, src).expect("eval kerb/tapered/loop");
    for name in ["kerb", "tapered", "loop_rail"] {
        let m = scene.get_part(name).unwrap();
        let inv = MeshInvariants::compute(m);
        assert!(inv.is_valid_solid(), "{name} not watertight: {inv:?}");
        assert!(m.signed_volume() > 0.0, "{name} non-positive volume");
    }

    // For kerb (4 verts/ring: 0=(-0.2,0), 1=(0.2,0), 2=(0.1,0.3), 3=(-0.1,0.3)),
    // verify the narrow crown (verts 2,3) sits strictly above the wide base (verts 0,1) at every ring.
    let kerb = scene.get_part("kerb").unwrap();
    for r in 0..4 {
        let b = r * 4;
        let z_base = 0.5 * (kerb.verts[b].z + kerb.verts[b + 1].z);
        let z_crown = 0.5 * (kerb.verts[b + 2].z + kerb.verts[b + 3].z);
        assert!(
            z_crown > z_base + 0.15,
            "ring {r}: expected crown ({z_crown}) above base ({z_base})"
        );
    }
}

#[test]
fn sweep_up_rejects_parallel_segment_and_zero_vector() {
    let mut s1 = Scene::new();
    let err = eval_script(
        &mut s1,
        Dialect::Pipe,
        "p = sweep([(-0.1,-0.1),(0.1,-0.1),(0.1,0.1),(-0.1,0.1)], [(0,0,0),(0,0,4)], up=(0,0,1))",
    )
    .unwrap_err();
    assert!(
        err.contains("parallel to up"),
        "expected parallel-to-up error, got: {err}"
    );

    let mut s2 = Scene::new();
    let err2 = eval_script(
        &mut s2,
        Dialect::Pipe,
        "p = sweep([(-0.1,-0.1),(0.1,-0.1),(0.1,0.1),(-0.1,0.1)], [(0,0,0),(4,0,0)], up=(0,0,0))",
    )
    .unwrap_err();
    assert!(
        err2.contains("non-zero"),
        "expected non-zero up error, got: {err2}"
    );
}

#[test]
fn user_macros_work_as_pipeline_ops() {
    // Issue #810 exact repro + chained calls + extra args/defaults + mesh list + 2D sketch.
    let src = r#"
def paint(m) = m | mat("ink", color=(1, 0, 0))
def finish(m, r=0.3, col=(0.2, 0.4, 0.8)) = m | mat("coat", color=col, roughness=r)
def round_sketch(p, r=1.0) = p | fillet2d(r)

a = box(1, 1, 1) | paint()
b = paint(box(1, 1, 1))
c = box(2, 2, 2) | finish(0.45, col=(0.1, 0.8, 0.2)) | move(3, 0, 0)
d = [box(1, 1, 1), box(1, 1, 1) | move(0.5, 0, 0)] | paint()
e = rect2d(10, 8) | round_sketch(2.0) | extrude2d(0, 3)
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, src).expect("macro pipe script");

    let a = scene.get_part("a").unwrap();
    let b = scene.get_part("b").unwrap();
    assert!(MeshInvariants::compute(a).is_valid_solid());
    assert_eq!(a.materials.len(), b.materials.len());
    assert_eq!(a.materials.last().unwrap().name, "ink");
    assert_eq!(a.materials.last().unwrap().color, [1.0, 0.0, 0.0, 1.0]);

    let c = scene.get_part("c").unwrap();
    assert!(MeshInvariants::compute(c).is_valid_solid());
    let coat = c.materials.last().unwrap();
    assert_eq!(coat.name, "coat");
    assert!((coat.roughness - 0.45).abs() < 1e-6);
    assert!((c.aabb().center().x - 3.0).abs() < 1e-6);

    let d = scene.get_part("d").unwrap();
    assert!(MeshInvariants::compute(d).is_valid_solid());
    assert_eq!(d.materials.last().unwrap().name, "ink");

    let e = scene.get_part("e").unwrap();
    assert!(MeshInvariants::compute(e).is_valid_solid());
}

#[test]
fn macro_pipe_errors_and_unknown_ops_remain_clear() {
    let mut s1 = Scene::new();
    let err_arity = eval_script(
        &mut s1,
        Dialect::Pipe,
        "def unit_cube() = box(1,1,1)\na = box(2,2,2) | unit_cube()",
    )
    .unwrap_err();
    assert!(
        err_arity.contains("takes at most 0 positional"),
        "unexpected arity error: {err_arity}"
    );

    let mut s2 = Scene::new();
    let err_unknown =
        eval_script(&mut s2, Dialect::Pipe, "a = box(1,1,1) | unknown_op_xyz()").unwrap_err();
    assert!(
        err_unknown.contains("unknown pipeline op 'unknown_op_xyz'"),
        "unexpected unknown-op error: {err_unknown}"
    );
}
