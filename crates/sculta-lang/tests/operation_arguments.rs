use sculta_core::ops::{bevel_edges, decimate_mesh};
use sculta_core::primitives::make_box;
use sculta_core::{EdgeSelector, Scene};
use sculta_lang::{eval_script, Dialect};

#[test]
fn invalid_mesh_arguments_report_the_parameter() {
    for (op, needle) in [
        ("bevel(all, -0.1)", "bevel: width"),
        ("bevel(all, width=0)", "bevel: width"),
        ("remesh(-1)", "remesh: voxel_size"),
        ("remesh(size=-1)", "remesh: voxel_size"),
        ("decimate(2)", "decimate: ratio"),
        ("lod(ratio=1.001)", "decimate: ratio"),
    ] {
        let script = format!("p = box(1,1,1) | {op}");
        let err = eval_script(&mut Scene::new(), Dialect::Pipe, &script).unwrap_err();
        assert!(err.contains(needle), "{op}: {err}");
    }
}

#[test]
fn mesh_arguments_allow_auto_sizing_and_valid_decimation_targets() {
    for op in [
        "remesh(0)",
        "decimate(1)",
        "decimate(0.01)",
        "decimate(faces=6)",
    ] {
        let script = format!("p = box(1,1,1) | {op}");
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let obs = eval_script(&mut scene, Dialect::Pipe, &script).unwrap();
        assert!(obs.ok, "{op}: {}", obs.text);
    }
}

#[test]
fn bevel_and_decimate_reject_non_finite_arguments_at_the_core_boundary() {
    let mesh = make_box(1.0, 1.0, 1.0, 1);
    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(bevel_edges(&mesh, &EdgeSelector::All, value, 1, 2).is_err());
        assert!(decimate_mesh(&mesh, value, None, 2).is_err());
    }
}

#[test]
fn issue_774_777_named_mesh_list_warns_and_notes_shadowed_part() {
    let mut scene = Scene::new();
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        "posts = [cyl(0.1, 1, at=(i, 0, 0)) for i in range(3)]",
    )
    .unwrap();
    let w = obs.warnings.join(" | ");
    assert!(
        w.contains("'posts' holds a list of meshes") && w.contains("posts = union([...])"),
        "{w}"
    );
    assert!(!w.contains("earlier part"), "{w}");

    // Shadowing an existing scene part notes that the old part remains exported.
    let mut scene = Scene::new();
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        "posts = box(4, 5, 6, at=(30, 0, 0))\nposts = [cyl(0.1, 1, at=(i, 0, 0)) for i in range(3)]",
    )
    .unwrap();
    let w = obs.warnings.join(" | ");
    assert!(
        w.contains("the earlier part 'posts' is still in the scene and will be exported"),
        "{w}"
    );

    // Underscore helper lists, numeric lists, and piped mesh lists stay silent.
    let mut scene = Scene::new();
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        "_posts = [cyl(0.1, 1, at=(i, 0, 0)) for i in range(3)]\nxs = [1, 2]\nmerged = [box(1, 1, 1), box(1, 1, 1, at=(2, 0, 0))] | flat()\nplate = box(5, 1, 0.2) | add(_posts)",
    )
    .unwrap();
    assert!(obs.warnings.is_empty(), "{:?}", obs.warnings);
}

#[test]
fn issue_776_out_of_range_material_and_color_values_warn() {
    let mut scene = Scene::new();
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"a = box(1, 1, 1) | mat("orange", color=(255, 128, 0), metallic=3, roughness=-1, alpha=2, emissive=(5, 0, 0), transmission=2, ior=5, emissive_strength=-1)
b = box(1, 1, 1, at=(3, 0, 0)) | color(255, 0, 0)
c = box(1, 1, 1, at=(6, 0, 0)) | vcolor(color=(255, 128, 0))"#,
    )
    .unwrap();
    let w = obs.warnings.join(" | ");
    for needle in [
        "color=(255, 128, 0) clamped to (1, 1, 0)",
        "divide 0-255 values by 255",
        "metallic=3 clamped to 1",
        "roughness=-1 clamped to 0",
        "alpha=2 clamped to 1",
        "emissive=(5, 0, 0) clamped to (1, 0, 0)",
        "emissive_strength=-1 clamped to 0",
        "transmission=2 clamped to 1",
        "ior=5 clamped to 3",
        "color(): color=(255, 0, 0) clamped to (1, 0, 0)",
        "vcolor(): color=(255, 128, 0) clamped to (1, 1, 0)",
    ] {
        assert!(w.contains(needle), "missing {needle:?} in {w}");
    }

    let mut scene = Scene::new();
    let obs = eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"a = box(1, 1, 1) | mat("o", color=(1, 0.5, 0), metallic=1, roughness=0, ior=1.5, emissive_strength=2)"#,
    )
    .unwrap();
    assert!(obs.warnings.is_empty(), "{:?}", obs.warnings);
}

#[test]
fn issue_765_text3d_warns_on_lowercase_and_stays_silent_on_uppercase() {
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"a = text3d("5 mm", 10, 2)"#).unwrap();
    assert_eq!(obs.warnings.len(), 1, "{:?}", obs.warnings);
    assert!(
        obs.warnings[0].contains("lowercase letters in \"5 mm\" are drawn as capitals"),
        "{:?}",
        obs.warnings
    );

    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, r#"a = text3d("HELLO 5", 10, 2)"#).unwrap();
    assert!(obs.warnings.is_empty(), "{:?}", obs.warnings);
}

#[test]
fn issue_775_pipe_extrude2d_rejects_invalid_holes() {
    for (script, needle) in [
        (
            "a = extrude2d([(0,0),(4,0),(4,4),(0,4)], 0, 1, holes=[[(5,5),(6,5),(6,6),(5,6)]])",
            "hole 0 must lie strictly inside",
        ),
        (
            "a = extrude2d([(0,0),(4,0),(4,4),(0,4)], 0, 1, holes=[[(0,1),(1,1),(1,2),(0,2)]])",
            "hole 0 must lie strictly inside",
        ),
        (
            "a = extrude2d([(0,0),(4,0),(4,4),(0,4)], 0, 1, holes=[[(1,1),(2.5,1),(2.5,2),(1,2)],[(2,1),(3,1),(3,2),(2,2)]])",
            "holes 0 and 1 overlap",
        ),
        (
            "a = [(0,0),(4,0),(4,4),(0,4)] | extrude2d(0, 1, holes=[[(5,5),(6,5),(6,6),(5,6)]])",
            "hole 0 must lie strictly inside",
        ),
    ] {
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let err = eval_script(&mut scene, Dialect::Pipe, script).unwrap_err();
        assert!(err.contains(needle), "{script} -> {err}");
    }
}

#[test]
fn issue_832_thin_tilted_sheets_add_cleanly_under_strict() {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let script = r#"
def tri(p, q, r) = sheet([[p, q], [r, r]], t=0.02)
a1 = (0, 0, 6)
a2 = (4, -30, 7)
c2 = (34, -26, 15)
c1 = (30, 1, 15)
c1b = (29, 5, 16)
n0 = (25, 10, 5)
c4 = (59, 8, 15)
roof = add([tri(a1, a2, c2), tri(a1, c2, c1), tri(a1, c1b, n0), tri(n0, c1b, c4)])
"#;
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("strict folded thin-sheet roof");
    assert!(!obs.boolean_approximate, "roof should join without perturbation");
    assert!(obs.warnings.is_empty(), "unexpected warnings: {:?}", obs.warnings);
    let roof = scene.get_part("roof").unwrap();
    let inv = sculta_core::invariants::MeshInvariants::compute(roof);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0 && inv.genus == 0, "{inv:?}");
    assert!((inv.volume - 25.112).abs() < 0.05, "unexpected vol={}", inv.volume);
}
