use sculta_core::{
    export::{write_obj_bytes, write_scene_obj_bytes, write_step_bytes},
    import::read_obj_bytes,
    invariants::MeshInvariants,
    primitives::{make_box, make_cylinder},
    spatial::{clearance_analytic, ClearanceSource},
    Scene,
};
use sculta_lang::{eval_script, Dialect};

#[test]
fn issue_875_analytic_clearance_catches_blind_bore_penetration_and_contact() {
    // 1. Shaft extends 1 mm into blind bore floor -> INTERSECTING (not CLEAR).
    let mut s_pen = Scene::new();
    eval_script(
        &mut s_pen,
        Dialect::Pipe,
        r#"
units("mm")
socket = cyl(16, 10, z0=0) | cut(cyl(10, 9, z0=3))
shaft = cyl(9.8, 10, z0=2)
"#,
    )
    .expect("eval blind bore pen");
    let rep_pen = s_pen
        .clearance_analytic("socket", "shaft")
        .expect("clearance_analytic pen");
    assert_eq!(rep_pen.source, ClearanceSource::Analytic);
    assert!(
        rep_pen.intersecting,
        "shaft penetrating blind bore floor must report intersecting: {rep_pen:?}"
    );
    assert!((rep_pen.radius_diff.expect("radius_diff") - 0.2).abs() < 1e-6);

    // 2. Shaft seated at z0=3 -> bottom CONTACT.
    let mut s_cnt = Scene::new();
    eval_script(
        &mut s_cnt,
        Dialect::Pipe,
        r#"
units("mm")
socket = cyl(16, 10, z0=0) | cut(cyl(10, 9, z0=3))
shaft = cyl(9.8, 10, z0=3)
"#,
    )
    .expect("eval blind bore contact");
    let rep_cnt = s_cnt
        .clearance_analytic("socket", "shaft")
        .expect("clearance_analytic contact");
    assert!(!rep_cnt.intersecting);
    assert!(
        rep_cnt.flush_contact,
        "shaft touching floor at z=3 must report contact: {rep_cnt:?}"
    );
    assert_eq!(rep_cnt.min_distance, 0.0);

    // 3. Shaft lifted to z0=3.1 -> CLEAR min_dist=0.1 mm (axial < 0.2 mm radial).
    let mut s_clr = Scene::new();
    eval_script(
        &mut s_clr,
        Dialect::Pipe,
        r#"
units("mm")
socket = cyl(16, 10, z0=0) | cut(cyl(10, 9, z0=3))
shaft = cyl(9.8, 10, z0=3.1)
"#,
    )
    .expect("eval blind bore clear");
    let rep_clr = s_clr
        .clearance_analytic("socket", "shaft")
        .expect("clearance_analytic clear");
    assert!(!rep_clr.intersecting && !rep_clr.flush_contact);
    assert!(
        (rep_clr.min_distance - 0.1).abs() < 1e-4,
        "expected axial clearance 0.1 mm, got {}",
        rep_clr.min_distance
    );

    // 4. Through-bore rotated #813 regression still reports exact 0.0035 mm radial clearance.
    let mut s_813 = Scene::new();
    eval_script(
        &mut s_813,
        Dialect::Pipe,
        r#"
units("mm")
bore = box(40, 40, 10) | cut(cyl(10, 14, segs=32))
shaft = cyl(9.9965, 14, segs=32) | rot(0, 0, 5.625)
"#,
    )
    .expect("eval #813");
    let rep_813 = clearance_analytic(
        s_813.get_part("bore").expect("bore"),
        s_813.get_part("shaft").expect("shaft"),
    );
    assert_eq!(rep_813.source, ClearanceSource::Analytic);
    assert!(!rep_813.intersecting && !rep_813.flush_contact);
    assert!(
        (rep_813.min_distance - 0.0035).abs() < 1e-9,
        "expected 0.0035 mm on rotated through-bore, got {}",
        rep_813.min_distance
    );
}

#[test]
fn issue_877_rotated_cylinder_shallow_flat_survives_in_mesh_and_step() {
    for angle in [0.0_f64, 2.8125, 5.625, 8.4375] {
        let mut scene = Scene::new();
        eval_script(
            &mut scene,
            Dialect::Pipe,
            &format!(
                r#"
units("mm")
part = cyl(10, 8, segs=32) | rot(0, 0, {angle}) | cut(box(2, 8, 12, at=(10.97, 0, 0)))
"#
            ),
        )
        .expect("eval rotated flat");
        let part = scene.get_part("part").expect("part");
        assert!(MeshInvariants::compute(part).is_valid_solid());
        let max_x = part.aabb().max.x;
        assert!(
            (max_x - 9.97).abs() < 1e-4,
            "angle={angle}: expected max_x=9.97, got {max_x}"
        );
        let step = String::from_utf8(write_step_bytes(part).expect("STEP")).expect("utf8");
        let cyl_count = step.matches("=CYLINDRICAL_SURFACE(").count();
        let plane_count = step.matches("=PLANE(").count();
        assert_eq!(cyl_count, 1, "angle={angle}: expected 1 cylinder");
        assert_eq!(
            plane_count, 3,
            "angle={angle}: expected 3 planes (top, bottom, flat), got {plane_count}"
        );
    }
}

#[test]
fn issue_896_deform_curve_cuts_at_path_stations_and_honors_subdivs() {
    let mut scene = Scene::new();
    eval_script(
        &mut scene,
        Dialect::Pipe,
        r#"
_path = [(0, -0.4, 0)] + [(0, 0.15*sin(i*pi/32), 0.15 - 0.15*cos(i*pi/32)) for i in range(0, 17)] + [(0, 0.15, 0.5)]
_out = [(0.2*cos(i*pi/48), 0.4*sin(i*pi/48)) for i in range(96)]
plain = extrude2d(_out, 0, 0.018) | deform("curve", axis=y, path=_path)
sub = extrude2d(_out, 0, 0.018) | deform("curve", axis=y, path=_path, subdivs=3)
"#,
    )
    .expect("eval deform curve");
    let plain = scene.get_part("plain").expect("plain");
    let sub = scene.get_part("sub").expect("sub");
    assert!(MeshInvariants::compute(plain).is_valid_solid());
    assert!(MeshInvariants::compute(sub).is_valid_solid());
    assert!(
        sub.faces.len() > plain.faces.len(),
        "subdivs=3 must refine mesh ({} vs {})",
        sub.faces.len(),
        plain.faces.len()
    );

    // Verify no edge midpoint in `plain` deviates by more than 0.3 mm from the ideal bent sheet.
    let mut max_err = 0.0_f64;
    for f in &plain.faces {
        for i in 0..f.verts.len() {
            let a = plain.verts[f.verts[i]];
            let b = plain.verts[f.verts[(i + 1) % f.verts.len()]];
            let m = (a + b) * 0.5;
            // In the bend quadrant (y >= 0, z <= 0.15), radial distance from (y=0, z=0.15) should stay in [0.15 - 0.009, 0.15 + 0.009].
            if m.y > 0.01 && m.z < 0.14 {
                let r = m.y.hypot(0.15 - m.z);
                let err = (r - 0.15).abs() - 0.009;
                if err > max_err {
                    max_err = err;
                }
            }
        }
    }
    assert!(
        max_err < 0.0003,
        "deform_curve bend chord error {max_err:.6} m >= 0.3 mm"
    );
}

#[test]
fn issue_897_obj_export_writes_normals_and_uvs() {
    let mut cyl = make_cylinder(0.3, 0.1, 32, 1);
    cyl.smooth_angle_deg = Some(35.0);
    let obj_bytes = write_obj_bytes(&cyl).expect("write_obj_bytes");
    let text = std::str::from_utf8(&obj_bytes).expect("utf8");
    assert!(text.contains("\nvn "), "OBJ must emit vn records");
    assert!(text.contains("//"), "OBJ must emit f v//vn indices");
    let rt = read_obj_bytes(&obj_bytes).expect("read_obj_bytes roundtrip");
    assert_eq!(rt.faces.len(), cyl.faces.len());

    // Part with UVs emits vt and f v/vt/vn.
    let mut b = make_box(1.0, 1.0, 1.0, 1);
    for f in &mut b.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    let uv_bytes = write_obj_bytes(&b).expect("write_obj_bytes uv");
    let uv_text = std::str::from_utf8(&uv_bytes).expect("utf8");
    assert!(uv_text.contains("\nvt "), "OBJ with UVs must emit vt");
    assert!(uv_text.contains("\nvn "), "OBJ with UVs must emit vn");
    assert!(uv_text.contains(" 1/"), "OBJ with UVs must emit v/vt/vn");

    // Multi-object scene OBJ offsets v/vt/vn cleanly.
    let scene_bytes =
        write_scene_obj_bytes(&[("cyl", &cyl), ("box", &b)]).expect("write_scene_obj_bytes");
    let scene_text = std::str::from_utf8(&scene_bytes).expect("utf8");
    assert!(scene_text.contains("o cyl"));
    assert!(scene_text.contains("o box"));
    assert!(read_obj_bytes(&scene_bytes).is_ok());
}

#[test]
fn issue_897_obj_export_honors_scene_smooth_and_flat_defaults() {
    let mut s_smooth = Scene::new();
    eval_script(
        &mut s_smooth,
        Dialect::Pipe,
        r#"
smooth(60)
a = cyl(0.5, 1.0, segs=12)
"#,
    )
    .expect("eval smooth");
    let mut s_flat = Scene::new();
    eval_script(
        &mut s_flat,
        Dialect::Pipe,
        r#"
flat()
a = cyl(0.5, 1.0, segs=12)
"#,
    )
    .expect("eval flat");

    let obj_smooth = String::from_utf8(s_smooth.export_scene_bytes("obj").expect("smooth obj"))
        .expect("utf8");
    let obj_flat =
        String::from_utf8(s_flat.export_scene_bytes("obj").expect("flat obj")).expect("utf8");
    assert_ne!(
        obj_smooth, obj_flat,
        "scene-level smooth(60) vs flat() must change exported OBJ vn records"
    );

    // Single-part export_mesh_bytes_opts also honors scene ExportSettings.
    let p_smooth = s_smooth.get_part("a").expect("part");
    let opts_smooth = s_smooth.glb_options(true);
    let opts_flat = s_flat.glb_options(true);
    let single_smooth =
        sculta_core::export_opts::export_mesh_bytes_opts(p_smooth, "obj", &opts_smooth)
            .expect("single smooth obj");
    let single_flat =
        sculta_core::export_opts::export_mesh_bytes_opts(p_smooth, "obj", &opts_flat)
            .expect("single flat obj");
    assert_ne!(
        single_smooth, single_flat,
        "export_mesh_bytes_opts(obj) must honor ExportSettings smoothing"
    );
}

#[test]
fn issue_879_extrude2d_preserves_circular_arcs_in_analytic_step() {
    // 1. rect2d(40,30) | cut2d(circle2d(3,at=(5,4))) | extrude2d(0,6) -> 6 planes + 1 cylinder (Ø6 at (5,4)) + 2 circles.
    let mut s1 = Scene::new();
    eval_script(
        &mut s1,
        Dialect::Pipe,
        r#"
units("mm")
part = rect2d(40, 30) | cut2d(circle2d(3, at=(5, 4))) | extrude2d(0, 6)
"#,
    )
    .expect("eval cut2d circle2d");
    let p1 = s1.get_part("part").expect("part");
    assert!(MeshInvariants::compute(p1).is_valid_solid());
    let step1 = String::from_utf8(write_step_bytes(p1).expect("STEP 1")).expect("utf8");
    assert_eq!(
        step1.matches("=CYLINDRICAL_SURFACE(").count(),
        1,
        "expected 1 analytic cylinder for circle2d hole"
    );
    assert_eq!(
        step1.matches("=PLANE(").count(),
        6,
        "expected 6 planes for plate with circular bore"
    );
    assert!(
        step1.matches("=CIRCLE(").count() >= 2,
        "expected circular bore edges in STEP"
    );

    // 2. rect2d(40,30,r=3) | extrude2d(0,6) -> 6 planes + 4 cylindrical corner patches.
    let mut s2 = Scene::new();
    eval_script(
        &mut s2,
        Dialect::Pipe,
        r#"
units("mm")
part = rect2d(40, 30, r=3) | extrude2d(0, 6)
"#,
    )
    .expect("eval rect2d rounded");
    let p2 = s2.get_part("part").expect("part");
    assert!(MeshInvariants::compute(p2).is_valid_solid());
    let step2 = String::from_utf8(write_step_bytes(p2).expect("STEP 2")).expect("utf8");
    assert_eq!(
        step2.matches("=CYLINDRICAL_SURFACE(").count(),
        4,
        "expected 4 cylindrical corner patches"
    );
    assert_eq!(
        step2.matches("=PLANE(").count(),
        6,
        "expected 6 planes (4 sides + top + bottom)"
    );
}
