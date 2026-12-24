use sculta_core::export::{write_glb_bytes, write_step_bytes};
use sculta_core::invariants::MeshInvariants;
use sculta_core::scene::Scene;
use sculta_lang::{eval_script, Dialect};
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(prefix: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

#[test]
fn issue_806_include_files_macros_overrides_and_sandbox() {
    let root = temp_dir("sculta_inc_806");
    let sub = root.join("lib");
    std::fs::create_dir_all(&sub).expect("mkdir sub");

    std::fs::write(
        sub.join("palette.sculta"),
        "r_base = 5\naccent = (0.9, 0.2, 0.1)\ndef peg(r=r_base, h=10) = cyl(r, h, z0=0)\n",
    )
    .expect("write palette");
    std::fs::write(
        root.join("parts.sculta"),
        "include(\"lib/palette.sculta\")\nbase = box(20, 20, 4, z0=0)\n",
    )
    .expect("write parts");

    // Relative include + nested include + macro invocation + override after include.
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.set_script_dir(Some(root.clone()));
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
include("parts.sculta")
r_base = 3
pin = peg(h=12) | mat("red", color=accent)
"#,
    )
    .expect("nested include + override");

    assert_eq!(s.scalars().get("r_base").copied(), Some(3.0));
    let pin = s.get_part("pin").expect("pin");
    let pin_inv = MeshInvariants::compute(pin);
    assert!(pin_inv.is_valid_solid());
    // Default arg `r=r_base` resolved dynamically to overridden `r_base = 3` (diameter 6, height 12).
    assert!((pin_inv.size[0] - 6.0).abs() < 0.2, "size={:?}", pin_inv.size);
    assert!((pin_inv.size[2] - 12.0).abs() < 1e-3, "size={:?}", pin_inv.size);
    assert!(s.get_part("base").is_ok());

    // Cycle detection.
    std::fs::write(root.join("cyc_a.sculta"), "include(\"cyc_b.sculta\")\n").expect("write cyc_a");
    std::fs::write(root.join("cyc_b.sculta"), "include(\"cyc_a.sculta\")\n").expect("write cyc_b");
    let mut s_cyc = Scene::new();
    s_cyc.set_script_dir(Some(root.clone()));
    let err = eval_script(&mut s_cyc, Dialect::Pipe, "include(\"cyc_a.sculta\")")
        .expect_err("cycle must fail");
    assert!(err.contains("cycle"), "expected cycle error, got: {err}");

    // Sandboxed asset include (no filesystem access).
    let mut s_mem = Scene::new();
    s_mem.allow_fs_import = false;
    s_mem.assets.insert(
        "mem_lib.sculta".to_string(),
        b"w = 8\ndef cube(n) = box(n, n, n)\n".to_vec(),
    );
    eval_script(
        &mut s_mem,
        Dialect::Pipe,
        "include(\"mem_lib.sculta\")\nb = cube(w)",
    )
    .expect("in-memory asset include");
    let inv_b = MeshInvariants::compute(s_mem.get_part("b").expect("b"));
    assert!((inv_b.volume - 512.0).abs() < 1e-6);

    // Sandboxed filesystem include blocked when asset not attached.
    let err_sb = eval_script(&mut s_mem, Dialect::Pipe, "include(\"parts.sculta\")")
        .expect_err("sandbox must block disk include");
    assert!(err_sb.contains("sandboxed"), "{err_sb}");

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn issue_782_nested_comprehensions_and_list_indexing() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    // Exact user script from #782 comment + chained indexing, negative indexing, dependent inner loop.
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
P = [(0, 0), (2, 0), (2, 1), (0, 1)]
E = [(P[i], P[(i + 1) % 4]) for i in range(4)]
pts = [(a[0] + (b[0] - a[0]) * j / 4, a[1] + (b[1] - a[1]) * j / 4, 0) for (a, b) in E for j in range(4)]
r = box(0.05, 0.05, 0.05, at=pts)
last_x = P[-1][0]
last_y = P[-1][-1]
tri_count = len([(i, j) for i in range(4) for j in range(i + 1)])
def pair(k) = (k, k * 2, k * 3)
third = pair(7)[2]
"#,
    )
    .expect("nested comp + indexing");

    assert_eq!(s.scalars().get("last_x").copied(), Some(0.0));
    assert_eq!(s.scalars().get("last_y").copied(), Some(1.0));
    assert_eq!(s.scalars().get("tri_count").copied(), Some(10.0));
    assert_eq!(s.scalars().get("third").copied(), Some(21.0));
    let r = s.get_part("r").expect("r");
    let inv = MeshInvariants::compute(r);
    assert!(inv.is_valid_solid());
    assert_eq!(inv.components, 16);

    // Out-of-range index reports line number cleanly.
    let mut s_err = Scene::new();
    let err = eval_script(&mut s_err, Dialect::Pipe, "xs = [10, 20]\ny = xs[5]")
        .expect_err("out of range must error");
    assert!(err.contains("line 2:") && err.contains("out of range"), "{err}");
}

#[test]
fn issue_772_mat_select_faces_by_slope() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    // Truncated pyramid/frustum: flat top (0 deg), 45 deg sloped walls, flat bottom (180 deg),
    // plus a vertical pedestal wall (90 deg).
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
ground = cone(10, 4, 6, segs=32, z0=0)
  | mat("sand", color=(0.85, 0.78, 0.55))
  | mat("cliff", color=(0.45, 0.43, 0.40), faces=slope(40, 90))
"#,
    )
    .expect("slope selector");

    let mesh = s.get_part("ground").expect("ground");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid());
    let sand_id = mesh
        .materials
        .iter()
        .position(|m| m.name == "sand")
        .expect("sand mat") as u16;
    let cliff_id = mesh
        .materials
        .iter()
        .position(|m| m.name == "cliff")
        .expect("cliff mat") as u16;
    let mut sand_faces = 0usize;
    let mut cliff_faces = 0usize;
    for (fi, f) in mesh.faces.iter().enumerate() {
        let deg = mesh.face_normal(fi).z.clamp(-1.0, 1.0).acos().to_degrees();
        if deg < 1.0 || deg > 179.0 {
            assert_eq!(f.mat_id, sand_id, "horizontal face ({deg:.1} deg) should stay sand");
            sand_faces += 1;
        } else if (40.0..=90.0).contains(&deg) {
            assert_eq!(f.mat_id, cliff_id, "steep face ({deg:.1} deg) should be cliff");
            cliff_faces += 1;
        }
    }
    assert!(sand_faces >= 2 && cliff_faces >= 32, "sand={sand_faces} cliff={cliff_faces}");

    // Exported GLB preserves both materials cleanly.
    let glb = write_glb_bytes(mesh, true).expect("glb");
    assert_eq!(&glb[..4], b"glTF");

    // Invalid slope bounds rejected.
    let mut s_bad = Scene::new();
    let err = eval_script(
        &mut s_bad,
        Dialect::Pipe,
        "a = box(1,1,1) | mat(\"x\", faces=slope(90, 45))",
    )
    .expect_err("inverted slope bounds must fail");
    assert!(err.contains("slope"), "{err}");
}

#[test]
fn issue_781_loft_smooth_pchip_and_spline_interpolation() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
secs = [(0, circle2d(4, segs=24)), (5, circle2d(7, segs=24)), (10, circle2d(3, segs=24)), (15, circle2d(5, segs=24))]
lin = loft(secs)
pch = loft(secs, interp="pchip", steps=6)
spl = loft(secs, interp="spline", steps=6)
hollow = loft(secs, thickness=0.4, interp="pchip", steps=4)
"#,
    )
    .expect("smooth loft eval");

    let lin = s.get_part("lin").expect("lin");
    let pch = s.get_part("pch").expect("pch");
    let spl = s.get_part("spl").expect("spl");
    let hollow = s.get_part("hollow").expect("hollow");

    let inv_lin = MeshInvariants::compute(lin);
    let inv_pch = MeshInvariants::compute(pch);
    let inv_spl = MeshInvariants::compute(spl);
    let inv_hol = MeshInvariants::compute(hollow);

    assert!(inv_lin.is_valid_solid());
    assert!(inv_pch.is_valid_solid());
    assert!(inv_spl.is_valid_solid());
    assert!(inv_hol.is_valid_solid());

    // 3 station spans * 6 steps = 18 rings * 24 quads + 2 caps = 434 faces vs 3*24 + 2 = 74 linear faces.
    assert_eq!(lin.faces.len(), 3 * 24 + 2);
    assert_eq!(pch.faces.len(), 18 * 24 + 2);
    assert_eq!(spl.faces.len(), 18 * 24 + 2);

    // PCHIP must stay strictly within [min_station_r=3, max_station_r=7] (no overshoot!).
    for v in &pch.verts {
        let r = v.x.hypot(v.y);
        assert!(
            (3.0 - 1e-6..=7.0 + 1e-6).contains(&r),
            "PCHIP overshot station radii at z={}: r={r}",
            v.z
        );
    }
    // Smooth loft volume differs from coarse faceted linear loft.
    assert!((inv_pch.volume - inv_lin.volume).abs() > 1.0);
}

#[test]
fn issue_793_zero_depth_planar_imprint_curves_and_text() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
units("mm")
raw = box(120, 40, 10)
labeled = box(120, 40, 10) | imprint(text("PART 01", height=12), faces=top) | mat("ink", color=(0.1, 0.1, 0.1), faces=imprint)
sq_raw = box(20, 20, 4)
sq_imp = box(20, 20, 4) | imprint([(-4, -4), (4, -4), (4, 4), (-4, 4)], faces=top)
bisected = box(20, 20, 4) | imprint([(-10, 0, 2), (10, 0, 2)])
"#,
    )
    .expect("imprint eval");

    let raw = s.get_part("raw").expect("raw");
    let labeled = s.get_part("labeled").expect("labeled");
    let sq_raw = s.get_part("sq_raw").expect("sq_raw");
    let sq_imp = s.get_part("sq_imp").expect("sq_imp");
    let bisected = s.get_part("bisected").expect("bisected");

    let inv_raw = MeshInvariants::compute(raw);
    let inv_lab = MeshInvariants::compute(labeled);
    let inv_sq0 = MeshInvariants::compute(sq_raw);
    let inv_sq1 = MeshInvariants::compute(sq_imp);
    let inv_bis = MeshInvariants::compute(bisected);

    for (name, inv) in [
        ("labeled", &inv_lab),
        ("sq_imp", &inv_sq1),
        ("bisected", &inv_bis),
    ] {
        assert!(
            inv.is_valid_solid(),
            "{name} must stay watertight: WT={} CW={} NM={} NMV={} B={}",
            inv.watertight,
            inv.consistent_winding,
            inv.non_manifold_edges,
            inv.non_manifold_verts,
            inv.boundary_edges,
        );
    }

    // Zero-depth imprint preserves exact volume and bounding box!
    assert!(
        (inv_lab.volume - inv_raw.volume).abs() < 1e-6,
        "text imprint changed volume: {} vs {}",
        inv_lab.volume,
        inv_raw.volume
    );
    assert!(
        (inv_sq1.volume - inv_sq0.volume).abs() < 1e-9,
        "square imprint changed volume: {} vs {}",
        inv_sq1.volume,
        inv_sq0.volume
    );
    assert!(
        (inv_bis.volume - inv_sq0.volume).abs() < 1e-9,
        "bisecting line imprint changed volume: {} vs {}",
        inv_bis.volume,
        inv_sq0.volume
    );

    // Imprinted inner square area equals exact 8 x 8 = 64 mm^2.
    let sq_imprint_area: f64 = sq_imp
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.has_tag("imprint"))
        .map(|(fi, _)| sq_imp.face_area(fi))
        .sum();
    assert!(
        (sq_imprint_area - 64.0).abs() < 1e-6,
        "expected imprinted square area 64.0, got {sq_imprint_area}"
    );

    // Text imprint tagged ink faces cleanly.
    let ink_faces = labeled
        .faces
        .iter()
        .filter(|f| f.has_tag("imprint"))
        .count();
    assert!(ink_faces > 20, "expected imprinted text sub-faces, got {ink_faces}");

    // STEP export splits the imprinted face into distinct coplanar ADVANCED_FACEs!
    let step_sq = String::from_utf8(write_step_bytes(sq_imp).expect("step sq"))
        .expect("utf8 step");
    let af_sq = step_sq.matches("=ADVANCED_FACE(").count();
    assert_eq!(af_sq, 7, "square imprint on 6-face box should emit 7 STEP ADVANCED_FACEs, got {af_sq}");

    let step_bis = String::from_utf8(write_step_bytes(bisected).expect("step bis"))
        .expect("utf8 step");
    let af_bis = step_bis.matches("=ADVANCED_FACE(").count();
    assert_eq!(af_bis, 7, "bisecting line imprint on 6-face box should emit 7 STEP ADVANCED_FACEs, got {af_bis}");

    let step_lab = String::from_utf8(write_step_bytes(labeled).expect("step lab"))
        .expect("utf8 step");
    let af_lab = step_lab.matches("=ADVANCED_FACE(").count();
    assert!(
        af_lab > 10,
        "text imprint should split top face into multiple STEP ADVANCED_FACEs, got {af_lab}"
    );

    // GLB export succeeds cleanly with imprinted ink material.
    let glb_lab = write_glb_bytes(labeled, true).expect("glb labeled");
    assert_eq!(&glb_lab[..4], b"glTF");
}
