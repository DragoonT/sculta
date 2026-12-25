//! Comprehensive deterministic fuzz & adversarial verification suite for:
//! 1. 2D Sketch Primitives, Fillet/Chamfer/Offset (Miter+Round), 2D Booleans & Extrusion
//! 2. Topology-Preserving Mesh Healing (`repair_mesh`) under randomized corruption
//! 3. Diagnostic Render Modes (`Shaded`, `Section`, `Wire`, `Scale`) across scales, shapes & views
//! 4. Declarative `assert` contracts, `swing_clear`/`slide_clear`, `stdlib` macros, and parser fuzzing

use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use sculta_core::primitives::{make_box, make_cylinder, make_sphere};
use sculta_core::render::{render_view_png_with_options, PreviewOptions, RenderMode};
use sculta_core::repair::{repair_mesh, RepairOptions};
use sculta_core::sketch2d::{
    boolean_2d, chamfer_2d, circle_2d, ellipse_2d, extrude_region_2d, fillet_2d, offset_2d,
    rect_2d, regpoly_2d, slot_2d, BoolOp2d, JoinStyle2d,
};
use sculta_core::spatial::{slide_clearance, swing_clearance};
use sculta_core::{Scene, Unit};
use sculta_lang::{eval_script, eval_script_typed, spec_topic, Dialect};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn is_wt(inv: &MeshInvariants) -> bool {
    inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0
}

fn valid_png(bytes: &[u8]) -> bool {
    bytes.len() > 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" && &bytes[12..16] == b"IHDR"
}

// =========================================================================
// 1. Adversarial 2D Sketch + Offset + Boolean + Extrusion Fuzzing (60 seeds)
// =========================================================================

#[test]
fn fuzz_60_sketch2d_chains_fillet_chamfer_offset_and_booleans() {
    let mut rng = Rng(0x5C01_7A2D_F022_0001);
    let mut extruded_ok = 0usize;

    for seed in 0..60 {
        // Generate a random base shape
        let base = match rng.usize(5) {
            0 => rect_2d(
                rng.f64(14.0, 40.0),
                rng.f64(12.0, 36.0),
                (0.0, 0.0),
                rng.f64(0.0, 3.0),
                6,
            )
            .unwrap(),
            1 => circle_2d(rng.f64(8.0, 20.0), (0.0, 0.0), 16 + rng.usize(24)).unwrap(),
            2 => ellipse_2d(rng.f64(10.0, 22.0), rng.f64(7.0, 16.0), (0.0, 0.0), 24).unwrap(),
            3 => {
                let w = rng.f64(6.0, 12.0);
                let l = w + rng.f64(4.0, 18.0);
                slot_2d(l, w, (0.0, 0.0), 12).unwrap()
            }
            _ => regpoly_2d(
                5 + rng.usize(5),
                rng.f64(9.0, 18.0),
                (0.0, 0.0),
                rng.f64(0.0, 90.0),
            )
            .unwrap(),
        };

        // Optionally apply fillet, chamfer, or offset
        let mut region: Vec<Vec<(f64, f64)>> = match rng.usize(4) {
            0 => vec![fillet_2d(&base, rng.f64(0.5, 4.0), 5).unwrap_or(base)],
            1 => vec![chamfer_2d(&base, rng.f64(0.4, 2.5)).unwrap_or(base)],
            2 => {
                let join = if seed % 2 == 0 {
                    JoinStyle2d::Miter
                } else {
                    JoinStyle2d::Round
                };
                let delta = if seed % 3 == 0 {
                    -rng.f64(0.5, 2.0)
                } else {
                    rng.f64(0.5, 2.5)
                };
                offset_2d(&base, delta, join, 5).unwrap_or_else(|_| vec![base])
            }
            _ => vec![base],
        };

        // Apply 1–2 boolean ops (cut holes or union lobes)
        let n_ops = 1 + rng.usize(2);
        for _ in 0..n_ops {
            let cx = rng.f64(-4.0, 4.0);
            let cy = rng.f64(-4.0, 4.0);
            let tool = match rng.usize(4) {
                0 => circle_2d(rng.f64(1.2, 3.8), (cx, cy), 18).unwrap(),
                1 => rect_2d(rng.f64(2.5, 7.0), rng.f64(2.5, 7.0), (cx, cy), 0.3, 4).unwrap(),
                2 => slot_2d(rng.f64(5.0, 9.0), rng.f64(1.8, 3.5), (cx, cy), 8).unwrap(),
                _ => regpoly_2d(6, rng.f64(1.5, 3.5), (cx, cy), 15.0).unwrap(),
            };
            let op = match rng.usize(3) {
                0 => BoolOp2d::Union,
                1 => BoolOp2d::Difference,
                _ => BoolOp2d::Difference,
            };
            if let Ok(next) = boolean_2d(&region, &[tool], op) {
                region = next;
            }
        }

        let mesh = extrude_region_2d(&region, 0.0, rng.f64(1.0, 10.0), seed as u32 + 1)
            .unwrap_or_else(|e| panic!("seed {seed} extrude_region_2d failed: {e}"));
        let inv = MeshInvariants::compute(&mesh);
        assert!(
            is_wt(&inv) && inv.signed_volume.abs() > 1e-2,
            "seed {seed} extruded mesh not strictly watertight: {inv:?}"
        );
        extruded_ok += 1;
    }
    assert_eq!(extruded_ok, 60);
}

// =========================================================================
// 2. Adversarial Mesh Corruption & Topology-Preserving Repair Fuzz (40 seeds)
// =========================================================================

#[test]
fn fuzz_40_repair_mesh_heals_corrupted_meshes_without_panics() {
    let mut rng = Rng(0x00DE_ADBE_EF42_0002);

    for seed in 0..40 {
        let base = match seed % 3 {
            0 => make_box(
                rng.f64(1.0, 10.0),
                rng.f64(1.0, 10.0),
                rng.f64(1.0, 10.0),
                1,
            ),
            1 => make_cylinder(rng.f64(0.5, 5.0), rng.f64(1.0, 8.0), 12 + rng.usize(12), 1),
            _ => make_sphere(rng.f64(0.5, 5.0), 12, 8, 1),
        };
        let orig_vol = MeshInvariants::compute(&base).signed_volume.abs();

        // Build triangle soup with randomized defects
        let mut dirty = PolyMesh::new();
        let drop_face = if seed % 4 != 3 {
            Some(rng.usize(base.faces.len()))
        } else {
            None
        };
        let invert_all = seed % 2 == 1;

        for fi in 0..base.faces.len() {
            if drop_face == Some(fi) {
                continue;
            }
            for [a, b, c] in base.triangulate_face(fi) {
                // Separate vertices per triangle (unwelded STL soup) with tiny 1e-9 jitter
                let jit = |p: Vec3, r: &mut Rng| {
                    p + Vec3::new(r.f64(-1e-9, 1e-9), r.f64(-1e-9, 1e-9), r.f64(-1e-9, 1e-9))
                };
                let i0 = dirty.add_vert(jit(base.verts[a], &mut rng));
                let i1 = dirty.add_vert(jit(base.verts[b], &mut rng));
                let i2 = dirty.add_vert(jit(base.verts[c], &mut rng));
                let flip_this = (rng.usize(5) == 0) ^ invert_all;
                if flip_this {
                    dirty.add_face(vec![i0, i2, i1], 1, None);
                } else {
                    dirty.add_face(vec![i0, i1, i2], 1, None);
                }
            }
        }
        // Inject degenerate + duplicate faces
        let d0 = dirty.add_vert(Vec3::new(123.0, 456.0, 789.0));
        dirty.add_face(vec![d0, d0, d0], 1, None);
        if !dirty.faces.is_empty() {
            let dup = dirty.faces[0].verts.clone();
            dirty.add_face(dup, 1, None);
        }
        // On half the seeds, also attach a non-manifold fin triangle to an existing edge
        if seed % 2 == 0 && dirty.faces.len() > 2 {
            let e0 = dirty.faces[1].verts[0];
            let e1 = dirty.faces[1].verts[1];
            let tip = dirty.add_vert(Vec3::new(50.0, 50.0, 50.0));
            dirty.add_face(vec![e0, e1, tip], 1, None);
        }

        let (healed, rep) = repair_mesh(&dirty, &RepairOptions::default());
        let inv = MeshInvariants::compute(&healed);
        assert_eq!(inv.nan_verts, 0, "seed {seed}: NaN vertices after repair");
        assert!(
            rep.watertight_after && is_wt(&inv),
            "seed {seed}: expected watertight after repair; rep={rep:?}, inv={inv:?}"
        );
        assert!(
            inv.signed_volume > 0.0,
            "seed {seed}: expected positive outward volume, got {}",
            inv.signed_volume
        );
        // Volume must stay close to original whenever the fin landed on a manifold edge (and was
        // pruned) rather than on an open hole boundary (where the fin legitimately extends the shell).
        if seed % 2 != 0 || rep.pruned_non_manifold_faces > 0 {
            let rel_err = (inv.signed_volume - orig_vol).abs() / orig_vol.max(1e-9);
            assert!(
                rel_err < 0.05,
                "seed {seed}: volume drifted too far (orig={orig_vol}, healed={}, rel={rel_err})",
                inv.signed_volume
            );
        }
    }
}

// =========================================================================
// 3. Diagnostic Render Modes Stress Fuzz (40 seeds x modes x views x scales)
// =========================================================================

#[test]
fn fuzz_40_diagnostic_render_modes_across_scales_shapes_and_views() {
    let mut rng = Rng(0xABCD_1234_9876_0003);
    let views = ["quad", "front", "back", "right", "left", "top", "iso"];
    let modes = [
        RenderMode::Shaded,
        RenderMode::Section,
        RenderMode::Wire,
        RenderMode::Scale,
    ];
    let units = ["m", "mm", "cm", "in"];

    for seed in 0..40 {
        let scale_exp = match seed % 4 {
            0 => 1e-3,
            1 => 1.0,
            2 => 25.0,
            _ => 500.0,
        };
        let mut mesh = match seed % 3 {
            0 => make_box(
                rng.f64(0.2, 4.0) * scale_exp,
                rng.f64(0.2, 4.0) * scale_exp,
                rng.f64(0.2, 4.0) * scale_exp,
                1,
            ),
            1 => make_cylinder(
                rng.f64(0.3, 2.0) * scale_exp,
                rng.f64(0.5, 5.0) * scale_exp,
                16,
                1,
            ),
            _ => make_sphere(rng.f64(0.5, 2.5) * scale_exp, 16, 10, 1),
        };
        mesh.translate(Vec3::new(
            rng.f64(-2.0, 2.0) * scale_exp,
            rng.f64(-2.0, 2.0) * scale_exp,
            rng.f64(-2.0, 2.0) * scale_exp,
        ));
        let view = views[rng.usize(views.len())];
        let mode = modes[seed % modes.len()];
        let size = match seed % 3 {
            0 => 128,
            1 => 256,
            _ => 384,
        };
        let opts = PreviewOptions {
            mode,
            unit_label: Some(units[seed % units.len()]),
            ..Default::default()
        };
        let png = render_view_png_with_options(&mesh, size, view, opts)
            .unwrap_or_else(|e| panic!("seed {seed} ({mode:?}, {view}, {size}) failed: {e}"));
        assert!(
            valid_png(&png),
            "seed {seed} ({mode:?}, {view}, {size}) produced invalid PNG"
        );
    }
}

// =========================================================================
// 4. Parametric Sculta-Pipe + Assert Rollback + Stdlib Macros Fuzz (30 seeds)
// =========================================================================

#[test]
fn fuzz_30_pipe_assert_kinematics_and_stdlib_macros() {
    let mut rng = Rng(0x57D1_1B00_CAFE_0004);
    let stdlib = spec_topic("stdlib").expect("stdlib topic");
    let defs: String = stdlib
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("def "))
        .collect::<Vec<_>>()
        .join("\n");

    for seed in 0..30 {
        let w = rng.f64(30.0, 70.0);
        let d = rng.f64(24.0, 50.0);
        let h = rng.f64(4.0, 10.0);
        let fil = rng.f64(1.0, 4.0);
        let r_thru = rng.f64(1.2, 2.2);
        let r_head = r_thru + rng.f64(1.0, 2.0);
        let depth_head = (h * 0.4).min(3.5);
        let r_shaft = rng.f64(3.0, 6.0);
        let flat = r_shaft * rng.f64(0.15, 0.35);

        let script = format!(
            r#"
units("mm")
{defs}
plate = rect2d({w:.2}, {d:.2}) | fillet2d({fil:.2}) | cut2d(circle2d({r_thru:.2})) | extrude2d(0, {h:.2})
boss = heatset_boss({r_head:.2}, {r_thru:.2}, {h:.2}, {depth_head:.2}) | move({w:.2} * 0.25, 0, {h:.2})
shaft = d_shaft({r_shaft:.2}, {flat:.2}, 12.0) | move(-{w:.2} * 0.25, 0, {h:.2})
rib = gusset(8.0, 8.0, 2.0) | move(0, {d:.2} * 0.2, {h:.2})

assert grounded(plate, z=0)
assert connected()
assert size_z(plate) == {h:.2}
assert section_loops(plate, {h:.2} * 0.5) == 2
assert volume(plate) > 100
assert clearance(boss, shaft) > 1.0
assert slide_clear(shaft, boss, dir=y, dist=5.0, steps=10) > 1.0
"#
        );

        let mut s = Scene::new();
        s.strict_manifold = true;
        let obs = eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("seed {seed} failed: {e}\n{script}"));
        assert!(obs.ok, "seed {seed} obs={}", obs.text);
        assert_eq!(s.unit, Unit::Millimeter);
        assert_eq!(s.part_names().len(), 4);

        // Now run a deliberately failing assert and verify transactional rollback preserves all 4 parts!
        let fail_script = format!(
            "extra = box(5, 5, 5, at=(0, 0, 100))\nassert clearance(plate, extra) < 1.0, \"seed {seed} expected fail\""
        );
        let err = eval_script_typed(&mut s, Dialect::Pipe, &fail_script).unwrap_err();
        assert!(err.is_invariant_violation(), "seed {seed}: {err:?}");
        assert!(err.to_string().contains("delta="), "seed {seed}: {err}");
        assert!(
            s.get_part("extra").is_err() && s.part_names().len() == 4,
            "seed {seed}: failed assert leaked state"
        );
    }
}

// =========================================================================
// 5. Adversarial Error-Path Fuzzing (zero panics on invalid inputs!)
// =========================================================================

#[test]
fn fuzz_invalid_inputs_return_clean_errors_without_panics() {
    // Kinematic sweeps with bad axes/non-finite args
    let b = make_box(1.0, 1.0, 1.0, 1);
    assert!(swing_clearance(&b, &b, Vec3::ZERO, Vec3::ZERO, 90.0, 10, 0.0).is_err());
    assert!(swing_clearance(&b, &b, Vec3::ZERO, Vec3::Z, f64::NAN, 10, 0.0).is_err());
    assert!(swing_clearance(&b, &b, Vec3::ZERO, Vec3::Z, 90.0, 10, -1.0).is_err());
    assert!(slide_clearance(&b, &b, Vec3::ZERO, 5.0, 10, 0.0).is_err());
    assert!(slide_clearance(&b, &b, Vec3::X, f64::INFINITY, 10, 0.0).is_err());
    assert!(slide_clearance(&b, &b, Vec3::X, 5.0, 10, -0.5).is_err());

    // 2D primitives with invalid dimensions
    assert!(rect_2d(-1.0, 5.0, (0.0, 0.0), 0.0, 4).is_err());
    assert!(circle_2d(0.0, (0.0, 0.0), 16).is_err());
    assert!(ellipse_2d(1.0, -2.0, (0.0, 0.0), 16).is_err());
    assert!(slot_2d(2.0, 5.0, (0.0, 0.0), 8).is_err()); // length < width
    assert!(regpoly_2d(2, 5.0, (0.0, 0.0), 0.0).is_err());
    assert!(JoinStyle2d::parse("bevel_invalid").is_err());

    // Sculta-Pipe malformed assert & new op error cases
    let bad_scripts = [
        "assert",
        "assert 1 == \"abc\"",
        "assert true < false",
        "p = box(2,2,2) | smooth_add(box(1,1,1), -0.5)",
        "p = rect2d(10, 10) | offset2d(-20) | extrude2d(0, 1)",
        "p = rect2d(10, 10) | cut2d(rect2d(20, 20)) | extrude2d(0, 1)",
        "p = rect2d(10, 10) | offset2d(1, join=\"bogus\")",
        "a = box(1,1,1)\nassert grounded(a, z=5)",
        "a = box(1,1,1)\nassert 2 == 3",
        "a = box(1,1,1)\nassert 2 != 2",
        "a = box(1,1,1)\nassert 5 <= 4",
        "a = box(1,1,1)\nassert 5 < 5",
        "a = box(1,1,1)\nassert 4 >= 5",
        "a = box(1,1,1)\nassert 5 > 5",
    ];
    for src in bad_scripts {
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert!(
            eval_script(&mut s, Dialect::Pipe, src).is_err(),
            "expected error for script:\n{src}"
        );
    }
}

// =========================================================================
// 6. map_surface Conformal Detailing Fuzz (120 randomized targets x modes)
// =========================================================================

#[test]
fn fuzz_120_map_surface_project_wrap_radial_watertight_and_finite() {
    let mut rng = Rng(0x5C01_7A33_ABCD_0006);
    let modes = ["project", "wrap", "radial"];
    let dirs = ["top", "bottom", "front", "back", "left", "right", "(1, 1, 2)"];
    let axes = ["x", "y", "z"];
    let anchors = ["base", "center", "top"];
    let mut built_ok = 0usize;

    for seed in 0..120 {
        let mode = modes[seed % 3];
        let r = rng.f64(6.0, 22.0);
        let h = rng.f64(14.0, 36.0);
        let target_expr = match rng.usize(5) {
            0 => format!("sphere({r:.3}, segs=24, rings=14)"),
            1 => format!("cyl({r:.3}, {h:.3}, segs=28)"),
            2 => format!("cone({r:.3}, {:.3}, {h:.3}, segs=24)", r * rng.f64(0.35, 0.85)),
            3 => format!("torus({:.3}, {:.3}, segs=24, rings=12)", r, r * rng.f64(0.22, 0.42)),
            _ => format!(
                "revolve([(0, {:.3}), ({:.3}, {:.3}), ({:.3}, 0), ({:.3}, {:.3}), (0, {:.3})], segs=24)",
                -h * 0.5,
                r * 0.7,
                -h * 0.5,
                r,
                r * 0.65,
                h * 0.5,
                h * 0.5,
            ),
        };
        let detail_expr = match rng.usize(4) {
            0 => format!(
                "box({:.3}, {:.3}, {:.3})",
                rng.f64(2.0, r * 0.65),
                rng.f64(1.0, r * 0.45),
                rng.f64(0.5, 2.2)
            ),
            1 => "[box(1.1, 1.1, 0.9, at=(i*1.8 - 1.8, j*1.8 - 0.9, 0)) for i in range(3) for j in range(2)]"
                .to_string(),
            2 => format!(
                "cyl({:.3}, {:.3}, segs=12)",
                rng.f64(0.6, 2.0),
                rng.f64(0.5, 1.8)
            ),
            _ => format!("text3d(\"AB\", height={:.3}, depth=0.6)", rng.f64(2.0, 4.5)),
        };
        let dir_raw = dirs[rng.usize(dirs.len())];
        let dir_arg = if dir_raw.starts_with('(') {
            dir_raw.to_string()
        } else {
            format!("\"{dir_raw}\"")
        };
        let axis = axes[rng.usize(axes.len())];
        let anchor = anchors[rng.usize(anchors.len())];
        let offset = rng.f64(-0.25, 0.35);
        let angle = rng.f64(-180.0, 180.0);
        let span = if rng.usize(2) == 0 {
            0.0
        } else {
            rng.f64(25.0, 140.0)
        };
        let subdivs = [0, 2, 4][rng.usize(3)];

        let script = format!(
            "_t = {target_expr}\n\
             out = {detail_expr} | map_surface(_t, mode=\"{mode}\", dir={dir_arg}, axis={axis}, offset={offset:.3}, anchor=\"{anchor}\", angle={angle:.2}, span={span:.2}, subdivs={subdivs})\n"
        );
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        match eval_script(&mut scene, Dialect::Pipe, &script) {
            Ok(_) => {
                let m = scene.get_part("out").expect("out part exists");
                assert!(
                    m.verts.iter().all(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite()),
                    "seed {seed}: non-finite vertex in map_surface"
                );
                let inv = MeshInvariants::compute(m);
                assert!(
                    is_wt(&inv) && inv.volume > 0.0,
                    "seed {seed} ({mode}): non-watertight or zero vol: {inv:?}\nscript:\n{script}"
                );
                built_ok += 1;
            }
            Err(e) => {
                // Only clean geometric errors (e.g. rays missing a torus hole or degenerate pole) are allowed;
                // never panics or internal errors.
                assert!(!e.is_empty(), "seed {seed}: empty error");
            }
        }
    }
    assert!(
        built_ok >= 100,
        "expected >= 100/120 watertight map_surface fuzz builds, got {built_ok}"
    );

    // Adversarial invalid map_surface arguments must return clean errors
    for bad in [
        "t = sphere(5)\np = box(2,2,1) | map_surface(t, mode=\"bogus\")",
        "t = sphere(5)\np = box(2,2,1) | map_surface(t, anchor=\"bogus\")",
        "t = sphere(5)\np = box(2,2,1) | map_surface(t, mode=\"wrap\", span=-10)",
        "t = sphere(5)\np = box(2,2,1) | map_surface(t, dir=(0,0,0))",
        "p = box(2,2,1) | map_surface(123)",
    ] {
        let mut s = Scene::new();
        s.strict_manifold = true;
        assert!(eval_script(&mut s, Dialect::Pipe, bad).is_err(), "must error: {bad}");
    }
}

// =========================================================================
// 7. Per-Corner fillet2d + extrude2d(plane="xy"|"xz"|"yz") Invariance Fuzz
// =========================================================================

#[test]
fn fuzz_100_per_corner_fillet2d_and_extrude2d_planes() {
    let mut rng = Rng(0x5C01_7A33_F11E_0007);
    let mut verified_triples = 0usize;

    for seed in 0..100 {
        let kind = seed % 3;
        let pts: Vec<(f64, f64, f64)> = match kind {
            0 => {
                // Star/radial polygon with varied convex/concave vertices and mixed radii
                let n = 5 + rng.usize(6);
                (0..n)
                    .map(|i| {
                        let ang = std::f64::consts::TAU * (i as f64) / (n as f64);
                        let rad = if i % 2 == 0 {
                            rng.f64(10.0, 18.0)
                        } else {
                            rng.f64(5.5, 11.0)
                        };
                        let r_corner = match rng.usize(4) {
                            0 => 0.0,
                            1 => rng.f64(0.4, 2.5),
                            2 => rng.f64(2.5, 8.0),
                            _ => rng.f64(10.0, 40.0), // intentionally oversized -> tests clamping
                        };
                        (rad * ang.cos(), rad * ang.sin(), r_corner)
                    })
                    .collect()
            }
            1 => {
                // Asymmetric L-bracket profile
                let w = rng.f64(12.0, 28.0);
                let h = rng.f64(12.0, 26.0);
                let tw = rng.f64(3.0, w * 0.45);
                let th = rng.f64(3.0, h * 0.45);
                let mut rc = || if rng.usize(3) == 0 { 0.0 } else { rng.f64(0.5, 6.0) };
                vec![
                    (0.0, 0.0, rc()),
                    (w, 0.0, rc()),
                    (w, th, rc()),
                    (tw, th, rc()),
                    (tw, h, rc()),
                    (0.0, h, rc()),
                ]
            }
            _ => {
                // Chamfered/filleted notched rectangle
                let w = rng.f64(16.0, 30.0);
                let h = rng.f64(10.0, 22.0);
                let nw = rng.f64(3.0, w * 0.4);
                let nh = rng.f64(2.0, h * 0.4);
                let mut rc = || if rng.usize(3) == 0 { 0.0 } else { rng.f64(0.5, 5.0) };
                vec![
                    (-w * 0.5, 0.0, rc()),
                    (w * 0.5, 0.0, rc()),
                    (w * 0.5, h, rc()),
                    (nw * 0.5, h, rc()),
                    (nw * 0.5, h - nh, rc()),
                    (-nw * 0.5, h - nh, rc()),
                    (-nw * 0.5, h, rc()),
                    (-w * 0.5, h, rc()),
                ]
            }
        };
        let segs = 1 + rng.usize(6);
        let d0 = (rng.f64(-8.0, 4.0) * 1000.0).round() / 1000.0;
        let depth = (rng.f64(1.0, 12.0) * 1000.0).round() / 1000.0;
        let d1 = d0 + depth;

        let pts_str = pts
            .iter()
            .map(|(x, y, r)| format!("({x:.3}, {y:.3}, {r:.3})"))
            .collect::<Vec<_>>()
            .join(", ");

        // Verify both closed extrude across all 3 planes AND open polyline fillet2d + leading-+ continuation
        let script = format!(
            "_prof = fillet2d([{pts_str}], segs={segs})\n\
             _open = fillet2d([{pts_str}], segs={segs}, closed=false)\n\
             p_xy = extrude2d(_prof, {d0:.3}, {d1:.3}, plane=\"xy\")\n\
             p_xz = extrude2d(_prof, {d0:.3}, {d1:.3}, plane=\"xz\")\n\
             p_yz = _prof | extrude2d({d0:.3}, {d1:.3}, plane=\"yz\")\n\
             _n = len(_open)\n\
               + 1\n"
        );
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        eval_script(&mut scene, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("seed {seed} failed: {e}\n{script}"));

        let m_xy = scene.get_part("p_xy").unwrap();
        let m_xz = scene.get_part("p_xz").unwrap();
        let m_yz = scene.get_part("p_yz").unwrap();
        let inv_xy = MeshInvariants::compute(m_xy);
        let inv_xz = MeshInvariants::compute(m_xz);
        let inv_yz = MeshInvariants::compute(m_yz);
        assert!(is_wt(&inv_xy) && is_wt(&inv_xz) && is_wt(&inv_yz), "seed {seed}: non-WT");
        assert!(inv_xy.volume > 0.0, "seed {seed}: zero volume");

        // Exact volume invariance across all 3 coordinate planes
        let tol = 1e-5 * inv_xy.volume.max(1.0);
        assert!(
            (inv_xz.volume - inv_xy.volume).abs() < tol
                && (inv_yz.volume - inv_xy.volume).abs() < tol,
            "seed {seed}: volume mismatch xy={} xz={} yz={}",
            inv_xy.volume,
            inv_xz.volume,
            inv_yz.volume
        );

        // Exact swapped bounding-box invariance
        let s_xy = m_xy.aabb().size();
        let s_xz = m_xz.aabb().size();
        let s_yz = m_yz.aabb().size();
        assert!((s_xy.z - depth).abs() < 1e-4, "seed {seed}: xy depth");
        assert!(
            (s_xz.x - s_xy.x).abs() < 1e-4
                && (s_xz.y - depth).abs() < 1e-4
                && (s_xz.z - s_xy.y).abs() < 1e-4,
            "seed {seed}: xz bbox mismatch xy={s_xy:?} xz={s_xz:?}"
        );
        assert!(
            (s_yz.x - depth).abs() < 1e-4
                && (s_yz.y - s_xy.x).abs() < 1e-4
                && (s_yz.z - s_xy.y).abs() < 1e-4,
            "seed {seed}: yz bbox mismatch xy={s_xy:?} yz={s_yz:?}"
        );

        // Semantic cap tag remapping
        assert!(
            m_xz.faces.iter().any(|f| f.has_tag("front"))
                && m_xz.faces.iter().any(|f| f.has_tag("back")),
            "seed {seed}: xz caps must be tagged front/back"
        );
        assert!(
            m_yz.faces.iter().any(|f| f.has_tag("left"))
                && m_yz.faces.iter().any(|f| f.has_tag("right")),
            "seed {seed}: yz caps must be tagged left/right"
        );
        verified_triples += 1;
    }
    assert_eq!(verified_triples, 100);
}

// =========================================================================
// 8. Studio PBR + ISO Ground Contact Shadow Render Fuzz (80 seeds)
// =========================================================================

#[test]
fn fuzz_80_pbr_studio_render_and_iso_ground_shadow() {
    let mut rng = Rng(0x5C01_7A33_9B20_0008);
    let views = ["iso", "quad", "front", "top"];

    for seed in 0..80 {
        let scale = 10f64.powf(rng.f64(-2.0, 3.0));
        let mut s = Scene::new();
        let m1 = rng.f64(0.0, 1.0);
        let r1 = rng.f64(0.0, 1.0);
        let m2 = rng.f64(0.0, 1.0);
        let r2 = rng.f64(0.0, 1.0);
        let alpha2 = if rng.usize(3) == 0 {
            rng.f64(0.18, 0.75)
        } else {
            1.0
        };
        let trans2 = if alpha2 < 0.99 { rng.f64(0.0, 0.9) } else { 0.0 };
        let em = if rng.usize(4) == 0 { rng.f64(0.5, 2.5) } else { 0.0 };

        let script = format!(
            "base = box({:.4}, {:.4}, {:.4}, z0=0)\n\
               | mat(\"m1\", color=({:.3}, {:.3}, {:.3}), metallic={m1:.3}, roughness={r1:.3})\n\
             top = sphere({:.4}, segs=20, rings=12, z0={:.4})\n\
               | mat(\"m2\", color=({:.3}, {:.3}, {:.3}), metallic={m2:.3}, roughness={r2:.3}, alpha={alpha2:.3}, transmission={trans2:.3}, emissive=({em:.2}, 0.1, 0.0))\n",
            scale * rng.f64(1.0, 3.0),
            scale * rng.f64(1.0, 3.0),
            scale * rng.f64(0.4, 1.5),
            rng.f64(0.05, 0.95),
            rng.f64(0.05, 0.95),
            rng.f64(0.05, 0.95),
            scale * rng.f64(0.35, 0.9),
            scale * 0.6,
            rng.f64(0.05, 0.95),
            rng.f64(0.05, 0.95),
            rng.f64(0.05, 0.95),
        );
        eval_script(&mut s, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("seed {seed} render script failed: {e}"));

        let view = views[seed % views.len()];
        let transparent = rng.usize(3) == 0;
        let opts = PreviewOptions {
            mode: RenderMode::Shaded,
            transparent,
            aa: seed % 7 == 0,
            ..PreviewOptions::default()
        };
        let scene_png1 = s
            .render_preview_scene_view_bytes(192, view)
            .unwrap_or_else(|e| panic!("seed {seed} scene render failed: {e}"));
        assert!(valid_png(&scene_png1), "seed {seed} invalid scene PNG");

        let top_mesh = s.get_part("top").unwrap();
        let png1 = render_view_png_with_options(top_mesh, 192, view, opts)
            .unwrap_or_else(|e| panic!("seed {seed} render failed: {e}"));
        assert!(valid_png(&png1), "seed {seed} invalid PNG");

        // Verify byte-for-byte determinism across repeated frames (dirty-rect + ISO ground shadow cache safety)
        if seed % 5 == 0 {
            let scene_png2 = s.render_preview_scene_view_bytes(192, view).unwrap();
            assert_eq!(
                scene_png1, scene_png2,
                "seed {seed} ({view}) multi-part scene render not deterministic"
            );
            let png2 = render_view_png_with_options(top_mesh, 192, view, opts).unwrap();
            assert_eq!(
                png1, png2,
                "seed {seed} ({view}, transparent={transparent}) render not deterministic"
            );
        }
    }
}

// =========================================================================
// 9. LintProfile::Visual & Compact Fresh-Scene Diff Fuzz (60 seeds)
// =========================================================================

#[test]
fn fuzz_60_visual_lint_profile_and_compact_fresh_diff() {
    let mut rng = Rng(0x5C01_7A33_11A7_0009);

    for seed in 0..60 {
        let extra = rng.usize(12); // total parts = 2 + extra (2..13)
        let major_overlap = seed % 2 == 1;
        let mut lines = Vec::with_capacity(extra + 3);
        let body_w = rng.f64(14.0, 26.0);
        lines.push(format!("body = box({body_w:.2}, {body_w:.2}, 10.0, z0=0)"));
        if major_overlap {
            // Large second body (>25% volume) overlapping body -> MUST warn in BOTH General and Visual
            let w2 = body_w * rng.f64(0.75, 0.95);
            lines.push(format!("major = box({w2:.2}, {w2:.2}, 10.0, at=(4.0, 0, 5.0))"));
        } else {
            // Small seated fastener (<15% volume) embedded in body -> warns in General, silent in Visual
            let r_pin = rng.f64(0.6, 1.6);
            lines.push(format!("pin = cyl({r_pin:.2}, 4.0, at=(0, 0, 9.2))"));
        }
        for i in 0..extra {
            let x = 40.0 + (i as f64) * 6.0;
            lines.push(format!("aux_{i} = box(2.0, 2.0, 2.0, at=({x:.1}, 0, 1.0))"));
        }
        let script = lines.join("\n");
        let mut scene = Scene::new();
        scene.strict_manifold = true;
        let obs = eval_script(&mut scene, Dialect::Pipe, &script)
            .unwrap_or_else(|e| panic!("seed {seed} failed: {e}"));

        let n_parts = 2 + extra;
        if n_parts > 6 {
            assert!(
                obs.text.contains(&format!("diff: +{n_parts} parts")),
                "seed {seed} (n={n_parts}): expected compact diff:\n{}",
                obs.text
            );
        } else {
            assert!(
                obs.text.contains("diff: +"),
                "seed {seed} (n={n_parts}): expected diff line:\n{}",
                obs.text
            );
        }

        let rep_gen = scene.lint(sculta_core::LintOptions::for_profile(
            sculta_core::LintProfile::General,
        ));
        let rep_vis = scene.lint(sculta_core::LintOptions::for_profile(
            sculta_core::LintProfile::Visual,
        ));
        assert!(
            rep_gen.findings.iter().any(|f| f.code == "PART_INTERSECTION"),
            "seed {seed}: general profile must flag overlap"
        );
        assert!(
            rep_vis
                .contacts
                .iter()
                .any(|c| c.kind == sculta_core::ContactKind::Intersecting),
            "seed {seed}: visual profile must preserve contact graph entry"
        );
        let vis_has_ix = rep_vis.findings.iter().any(|f| f.code == "PART_INTERSECTION");
        if major_overlap {
            assert!(vis_has_ix, "seed {seed}: visual profile must still flag major body overlap");
        } else {
            assert!(
                !vis_has_ix,
                "seed {seed}: visual profile must allow small seated hardware overlap: {:?}",
                rep_vis.findings
            );
        }
    }
}
