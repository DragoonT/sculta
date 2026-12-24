use sculta_core::export_opts::ExportSettings;
use sculta_core::Scene;
use sculta_lang::pipeline::eval_pipe;

#[test]
fn issue_167_uv_and_vcolor_inline_lambdas_and_def_refs() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        def wood_uv(p, n) = (0.55 + 0.40 * clamp(p[1] + 0.5, 0, 1), p[0] * 2.0)

        crate_board = box(2.0, 0.4, 0.1)
          | uv(fn=(p, n) -> (0.25 + 0.5 * clamp(p[0] + 1.0, 0, 2) / 2.0, p[1] + 0.5))
          | vcolor(fn=(p, n) -> (0.2 + 0.6 * clamp(n[2], 0, 1), 0.4, 0.3, clamp(p[2] + 0.5, 0, 1)))

        crate_def = box(2.0, 0.4, 0.1)
          | uv(fn=wood_uv)
          | vcolor(fn=p -> (clamp(p[0] + 1.0, 0, 1), 0.5, 0.25, 0.8))
        "#,
    )
    .expect("lambda uv/vcolor script failed");

    let board = scene.get_part("crate_board").unwrap();
    for f in &board.faces {
        assert_eq!(f.uvs.len(), f.verts.len());
        assert_eq!(f.colors.len(), f.verts.len());
        for &[u, _v] in &f.uvs {
            assert!((0.25 - 1e-5..=0.75 + 1e-5).contains(&u), "unexpected lambda U {u}");
        }
        for &[r, g, b, a] in &f.colors {
            assert!((0.2 - 1e-5..=0.8 + 1e-5).contains(&r), "unexpected R {r}");
            assert!((g - 0.4).abs() < 1e-5 && (b - 0.3).abs() < 1e-5);
            assert!((0.0..=1.0).contains(&a));
        }
    }

    let def_part = scene.get_part("crate_def").unwrap();
    for f in &def_part.faces {
        assert_eq!(f.uvs.len(), f.verts.len());
        assert_eq!(f.colors.len(), f.verts.len());
        for &[u, _v] in &f.uvs {
            assert!((0.55 - 1e-5..=0.95 + 1e-5).contains(&u), "unexpected def U {u}");
        }
        for &[_r, g, b, a] in &f.colors {
            assert!((g - 0.5).abs() < 1e-5 && (b - 0.25).abs() < 1e-5 && (a - 0.8).abs() < 1e-5);
        }
    }
}

#[test]
fn issue_167_box_uv_atlas_strip_along_grain_axis() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        plank = box(3.0, 0.4, 0.1) | box_uv(scale=1.0, axis=x, rect=(0.55, 0.0, 0.95, 1.0))
        "#,
    )
    .expect("box_uv axis+rect script failed");

    let plank = scene.get_part("plank").unwrap();
    let mut saw_world_length_v = false;
    for (fi, f) in plank.faces.iter().enumerate() {
        let n = plank.face_normal(fi);
        assert_eq!(f.uvs.len(), f.verts.len());
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &[u, v] in &f.uvs {
            assert!(
                (0.55 - 1e-5..=0.95 + 1e-5).contains(&u),
                "grain-strip U={u} escaped atlas rect [0.55, 0.95]"
            );
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        // Long faces along X should span ~3.0 metres in V (not compressed to [0, 1])!
        if n.x.abs() < 0.5 && (max_v - min_v) > 2.5 {
            saw_world_length_v = true;
        }
    }
    assert!(saw_world_length_v, "expected V to tile in world metres along grain axis X");
}

#[test]
fn issue_167_single_sided_open_sheet_non_strict_and_rejected_in_strict() {
    // Non-strict mode: sheet(t=0, open=true) produces half the triangles (single-sided).
    let mut scene = Scene::new();
    scene.strict_manifold = false;
    eval_pipe(
        &mut scene,
        r#"
        grid = [[(0, 0, 0), (1, 0, 0)], [(0, 1, 0.1), (1, 1, 0.1)]]
        leaf_open = sheet(grid, t=0, open=true)
        leaf_solid = sheet(grid, t=0.05)
        "#,
    )
    .expect("open sheet failed in non-strict mode");

    let open = scene.get_part("leaf_open").unwrap();
    let solid = scene.get_part("leaf_solid").unwrap();
    assert_eq!(open.faces.len(), 1, "single-sided 2x2 sheet must have 1 quad");
    assert_eq!(solid.faces.len(), 6, "solid 2x2 sheet has 6 quads");
    assert!(!scene.get_invariants("leaf_open").unwrap().watertight);
    assert!(scene.get_invariants("leaf_solid").unwrap().watertight);

    // Strict mode: open=true sheet is rejected cleanly (as requested in #167).
    let mut strict_scene = Scene::new();
    strict_scene.strict_manifold = true;
    let err = eval_pipe(
        &mut strict_scene,
        r#"
        grid = [[(0, 0, 0), (1, 0, 0)], [(0, 1, 0.1), (1, 1, 0.1)]]
        leaf_open = sheet(grid, t=0, open=true)
        "#,
    )
    .unwrap_err();
    assert!(
        err.contains("WT=false") || err.contains("B=4") || err.to_lowercase().contains("non-manifold"),
        "expected strict watertight error, got: {err}"
    );
}

#[test]
fn issue_167_raised_script_limits_allow_large_panel_globe() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        def val(i) = i * 0.5
        xs = [val(i) for i in range(600)]
        b = box(len(xs) * 0.01, 1, 1)
        "#,
    )
    .expect("raised comprehension/macro limit script failed");
    assert!((scene.get_part("b").unwrap().aabb().size().x - 6.0).abs() < 1e-6);
}

#[test]
fn issue_822_per_part_smooth_and_flat_shading_gaps_closed() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        a_wall = box(1, 1, 1, at=(-1.5, 0, 0)) | flat()
        z_orb  = sphere(0.5, segs=18, rings=12, at=(1.5, 0, 0)) | smooth(80)
        both   = merge(a_wall, z_orb)
        both_flat   = merge(a_wall, z_orb) | flat()
        both_smooth = merge(a_wall, z_orb) | smooth(80)
        zero_smooth = sphere(0.5, segs=16, rings=10) | smooth(0)
        "#,
    )
    .expect("issue 822 shading script failed");

    // 1. `both` preserves heterogeneous smooth_spans (wall flat, orb smooth).
    let both = scene.get_part("both").unwrap();
    assert_eq!(both.smooth_spans().len(), 2);
    assert!(both.face_smooth_policy(0).0.is_none(), "wall faces must stay flat");
    assert!(
        both.face_smooth_policy(both.faces.len() - 1).0.is_some(),
        "orb faces must stay smooth"
    );

    // 2. Scene-level --smooth override must NOT clobber heterogeneous smooth_spans!
    let settings = ExportSettings {
        smooth_deg: Some(15.0),
        ..ExportSettings::default()
    };
    let (eff_ang, _) = sculta_core::export_opts::effective_smoothing(both, &settings);
    assert_eq!(eff_ang, None, "scene default must not overwrite merged smooth_spans");

    // 3. Piping merged mesh into `| flat()` or `| smooth(80)` clears stale spans and overrides cleanly.
    let bf = scene.get_part("both_flat").unwrap();
    assert!(bf.smooth_spans().is_empty());
    assert!(!bf.has_any_smooth());

    let bs = scene.get_part("both_smooth").unwrap();
    assert!(bs.smooth_spans().is_empty());
    assert!(bs.has_any_smooth());

    // 4. `smooth(0)` behaves identically to `flat()`.
    let zs = scene.get_part("zero_smooth").unwrap();
    assert!(!zs.has_any_smooth());
    assert_eq!(zs.smooth_angle_deg, None);

    // 5. Verify corner normals on `both` are flat on the box and smooth (averaged) on the sphere.
    let (normals, offs) = both.compute_corner_normals_flat();
    let n_box_faces = scene.get_part("a_wall").unwrap().faces.len();
    for fi in 0..n_box_faces {
        let fn_geom = both.face_normal(fi);
        for n in &normals[offs[fi]..offs[fi + 1]] {
            assert!(
                n.dot(fn_geom) > 0.9999,
                "flat box face {fi} lost flat shading normal in merged mesh"
            );
        }
    }
    // Sphere faces have corners whose averaged smooth normals tilt away from the flat triangle normal.
    let mut smoothed_sphere_corners = 0usize;
    for fi in n_box_faces..both.faces.len() {
        let fn_geom = both.face_normal(fi);
        for n in &normals[offs[fi]..offs[fi + 1]] {
            if n.dot(fn_geom) < 0.999 {
                smoothed_sphere_corners += 1;
            }
        }
    }
    assert!(
        smoothed_sphere_corners > 20,
        "merged sphere lost smooth corner normals (only {smoothed_sphere_corners} smoothed)"
    );
}
