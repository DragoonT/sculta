use sculta_core::curves::eval_pchip_scales;
use sculta_core::invariants::MeshInvariants;
use sculta_core::render::render_view_png_bytes;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

#[test]
fn merged_scene_preserves_per_part_smooth_and_flat_normals_regardless_of_name_order() {
    // Issue #822 exact repro in both alphabetical orders.
    let src_flat_first = r#"
a_wall = box(0.4, 0.4, 0.8, at=(-0.8, 0, 0)) | flat()
z_orb  = sphere(0.4, segs=18, rings=12, at=(0.8, 0, 0)) | smooth(80)
"#;
    let src_smooth_first = r#"
a_orb  = sphere(0.4, segs=18, rings=12, at=(0.8, 0, 0)) | smooth(80)
z_wall = box(0.4, 0.4, 0.8, at=(-0.8, 0, 0)) | flat()
"#;

    let mut s1 = Scene::new();
    eval_script(&mut s1, Dialect::Pipe, src_flat_first).expect("eval flat-first");
    let m1 = s1.merged_scene_mesh().expect("merged flat-first");
    assert_eq!(m1.smooth_spans().len(), 2);
    assert!(m1.has_any_smooth());

    let mut s2 = Scene::new();
    eval_script(&mut s2, Dialect::Pipe, src_smooth_first).expect("eval smooth-first");
    let m2 = s2.merged_scene_mesh().expect("merged smooth-first");
    assert_eq!(m2.smooth_spans().len(), 2);
    assert!(m2.has_any_smooth());

    // Verify corner normals on flat-first merged mesh:
    // First 6 faces (a_wall) must be strictly flat; remaining faces (z_orb) must be smoothly shaded.
    let wall_faces = s1.get_part("a_wall").unwrap().faces.len();
    let cn1 = m1.compute_corner_normals();
    for (fi, corners) in cn1.iter().enumerate().take(wall_faces) {
        let fn0 = m1.face_normal(fi);
        for &n in corners {
            assert!(
                (n - fn0).len() < 1e-9,
                "flat wall face {fi} must keep flat corner normal"
            );
        }
    }
    let orb_smooth_corners = (wall_faces..m1.faces.len())
        .filter(|&fi| {
            let fn0 = m1.face_normal(fi);
            cn1[fi].iter().any(|&n| (n - fn0).len() > 1e-3)
        })
        .count();
    assert!(
        orb_smooth_corners > 50,
        "z_orb must stay smoothly shaded in merged scene (got only {orb_smooth_corners} smooth faces)"
    );

    // Triangulated merged mesh must also keep smooth spans and distinct flat vs smooth shading.
    let tri = m1.triangulated();
    assert_eq!(tri.smooth_spans().len(), 2);
    let tri_wall_end = tri.smooth_spans()[0].face_end;
    let tri_cn = tri.compute_corner_normals();
    for (fi, corners) in tri_cn.iter().enumerate().take(tri_wall_end) {
        let fn0 = tri.face_normal(fi);
        for &n in corners {
            assert!((n - fn0).len() < 1e-9, "triangulated flat wall face {fi} bent");
        }
    }
    assert!(
        (tri_wall_end..tri.faces.len()).any(|fi| {
            let fn0 = tri.face_normal(fi);
            tri_cn[fi].iter().any(|&n| (n - fn0).len() > 1e-3)
        }),
        "triangulated orb lost smooth shading"
    );

    // Software renders must be byte-for-byte identical regardless of alphabetical part naming.
    let png1 = render_view_png_bytes(&m1, 240, "iso").expect("render flat-first");
    let png2 = render_view_png_bytes(&m2, 240, "iso").expect("render smooth-first");
    assert_eq!(
        png1, png2,
        "multi-part --scene preview must not depend on alphabetical part naming"
    );
}

#[test]
fn uniform_policy_merged_scene_allocates_no_smooth_spans() {
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "a = box(1,1,1, at=(-1,0,0))\nb = box(1,1,1, at=(1,0,0))",
    )
    .expect("eval uniform scene");
    let merged = s.merged_scene_mesh().expect("merged");
    assert!(
        merged.smooth_spans().is_empty(),
        "uniform-policy scene should pay zero smooth_spans allocation"
    );
}

#[test]
fn tapered_sweep_and_tube_caps_are_watertight() {
    let src = r#"
prof = [(-0.2,-0.2),(0.2,-0.2),(0.2,0.2),(-0.2,0.2)]
path = [(0,0,0),(0,0,1),(0,0,2),(0,0,3)]

pointed_sweep = sweep(prof, path, scale_end=0)
spindle_sweep = sweep(prof, path, scales=[0, 1.0, 0.8, 0])
flat_sweep    = sweep(prof, path, cap="flat")
round_sweep   = sweep(prof, path, cap="round")
tip_sweep     = sweep(prof, path, cap="round_tip")

pointed_tube  = tube(path, r=0.25, segs=16, scale_end=0)
pchip_tube    = tube(path, r=0.25, segs=16, scales=[0.4, 1.3, 0.7, 0.0])
flat_tube     = tube(path, r=0.25, segs=16, cap="flat")
round_tube    = tube(path, r=0.25, segs=16, cap="round")
tip_tube      = tube(path, r=0.25, segs=16, cap="round_tip")
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, src).expect("eval tapered sweeps and tubes");

    for name in [
        "pointed_sweep",
        "spindle_sweep",
        "flat_sweep",
        "round_sweep",
        "tip_sweep",
        "pointed_tube",
        "pchip_tube",
        "flat_tube",
        "round_tube",
        "tip_tube",
    ] {
        let m = scene.get_part(name).unwrap();
        let inv = MeshInvariants::compute(m);
        assert!(inv.is_valid_solid(), "{name} not watertight: {inv:?}");
        assert!(m.signed_volume() > 0.0, "{name} non-positive volume");
    }

    // Round caps must extend volume beyond flat caps on identical rails.
    let v_flat_s = scene.get_part("flat_sweep").unwrap().signed_volume();
    let v_tip_s = scene.get_part("tip_sweep").unwrap().signed_volume();
    let v_round_s = scene.get_part("round_sweep").unwrap().signed_volume();
    assert!(v_tip_s > v_flat_s && v_round_s > v_tip_s);

    let v_flat_t = scene.get_part("flat_tube").unwrap().signed_volume();
    let v_tip_t = scene.get_part("tip_tube").unwrap().signed_volume();
    let v_round_t = scene.get_part("round_tube").unwrap().signed_volume();
    assert!(v_tip_t > v_flat_t && v_round_t > v_tip_t);
}

#[test]
fn pchip_scales_is_monotone_and_rejects_invalid_inputs() {
    // Monotone step from 0 -> 1 must never overshoot below 0 or above 1.
    let sampled = eval_pchip_scales(&[0.0, 0.0, 1.0, 1.0], 21, false, "sweep").unwrap_err();
    assert!(
        sampled.contains("interior profile scales"),
        "interior zero scale should be rejected cleanly: {sampled}"
    );

    let smooth = eval_pchip_scales(&[0.0, 0.2, 1.0, 1.0], 21, false, "sweep").expect("valid PCHIP");
    assert_eq!(smooth.len(), 21);
    assert!(smooth[0].abs() < 1e-12);
    assert!((smooth[20] - 1.0).abs() < 1e-12);
    for w in smooth.windows(2) {
        assert!(
            w[1] + 1e-12 >= w[0],
            "PCHIP must stay monotone: {} -> {}",
            w[0],
            w[1]
        );
    }

    let mut s = Scene::new();
    let err = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = tube([(0,0,0),(0,0,2)], r=0.2, cap=\"pointy\")",
    )
    .unwrap_err();
    assert!(err.contains("unknown cap style"), "unexpected cap err: {err}");

    // Issue #770 exact hair-strand repro + mutual exclusion between scales= and scale_end=.
    let mut s770 = Scene::new();
    eval_script(
        &mut s770,
        Dialect::Pipe,
        r#"
strand = sweep([(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)],
               [(0,0,0),(1,0,0.3),(2,0,0.4),(3,0,0.3),(4,0,0)],
               scales=[0.4, 1.6, 1.2, 0.15])
twisted = sweep([(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)],
                [(0,0,0),(1,0,0.3),(2,0,0.4),(3,0,0.3),(4,0,0)],
                scales=[0.4, 1.6, 1.2, 0.15], twist=45)
"#,
    )
    .expect("#770 strand with scales");
    for name in ["strand", "twisted"] {
        let m = s770.get_part(name).unwrap();
        assert!(MeshInvariants::compute(m).is_valid_solid());
        assert!(m.signed_volume() > 0.0);
    }
    let mut s_both = Scene::new();
    let err_both = eval_script(
        &mut s_both,
        Dialect::Pipe,
        "p = sweep([(-0.2,-0.2),(0.2,-0.2),(0.2,0.2),(-0.2,0.2)], [(0,0,0),(0,0,2)], scale_end=0.5, scales=[1,0.5])",
    )
    .unwrap_err();
    assert!(
        err_both.contains("not both"),
        "expected mutual exclusion error, got: {err_both}"
    );
}
