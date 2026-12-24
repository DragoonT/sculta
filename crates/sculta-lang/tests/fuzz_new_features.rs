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
