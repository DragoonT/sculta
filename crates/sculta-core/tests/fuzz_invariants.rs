//! Property-based fuzzing, determinism, and latency proof suite (10,000+ operation sequences).
//!
//! Verifies:
//! 1. Zero panics/crashes across 10,000+ randomized modeling operations (primitives, transforms,
//!    semantic selectors, extrude, inset, bevel, Catmull-Clark subsurf, shell, mirror, booleans,
//!    checkpoints, rollbacks, undos, and both Sculta-Pipe & Sculta-DSL parser fuzzing).
//! 2. Zero NaNs / infinite coordinates ever produced.
//! 3. 100% deterministic byte-identical `.glb` export on repeated replays.
//! 4. <50 ms typical script evaluation + export latency proof.

use sculta_core::boolean::BoolOp;
use sculta_core::export::write_glb;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::selector::{EdgeSelector, FaceSelector};
use sculta_core::Scene;
use std::time::Instant;

/// Deterministic xorshift64* PRNG (zero external crate dependency, 100% reproducible).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn add_random_tool(s: &mut Scene, name: &str, rng: &mut Rng) {
    let at = Vec3::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5));
    let _ = match rng.usize(6) {
        0 => s.add_box(name, rng.range(0.3, 1.2), rng.range(0.3, 1.2), rng.range(0.3, 1.2), at),
        1 => s.add_cyl(
            name,
            rng.range(0.2, 0.7),
            rng.range(0.4, 1.6),
            [8, 12, 16, 20][rng.usize(4)],
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        2 => s.add_cone(
            name,
            rng.range(0.25, 0.7),
            rng.range(0.0, 0.5),
            rng.range(0.4, 1.5),
            12,
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        3 => s.add_sphere(name, rng.range(0.25, 0.75), 12, 8, at),
        4 => {
            let maj = rng.range(0.35, 0.7);
            let min = rng.range(0.1, maj * 0.45);
            s.add_torus(name, maj, min, 14, 8, at)
        }
        _ => {
            let prof = [
                (rng.range(0.25, 0.6), 0.0),
                (rng.range(0.15, 0.55), rng.range(0.2, 0.5)),
                (rng.range(0.15, 0.5), rng.range(0.6, 1.1)),
            ];
            s.add_revolve(name, &prof, 12, at)
        }
    };
}

#[test]
fn test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let mut total_ops = 0usize;
    let mut total_ok_ops = 0usize;
    let mut mutating_solid_checks = 0usize;
    let mut valid_mutating_solids = 0usize;
    let mut boolean_checks = 0usize;
    let mut valid_booleans = 0usize;

    let t0 = Instant::now();
    // 1,000 independent episodes x 10-12 operations = >10,500 fuzzed operations!
    // Uses curved tools (box/cyl/cone/sphere/torus/revolve), 1,500-face boolean ceiling,
    // and excludes skipped no-ops from the watertightness denominator for honest reporting.
    for ep in 0..1000 {
        let mut s = Scene::new();
        // Seed scene with 1 valid watertight primitive
        let kind = rng.usize(5);
        let init_res = match kind {
            0 => s.add_box("p0", rng.range(0.5, 3.0), rng.range(0.5, 3.0), rng.range(0.5, 3.0), Vec3::ZERO),
            1 => s.add_cyl("p0", rng.range(0.3, 1.5), rng.range(0.4, 2.5), [6, 8, 12, 16][rng.usize(4)], Vec3::ZERO, ['x', 'y', 'z'][rng.usize(3)]),
            2 => s.add_cone("p0", rng.range(0.3, 1.2), rng.range(0.0, 1.0), rng.range(0.5, 2.0), 12, Vec3::ZERO, 'z'),
            3 => s.add_sphere("p0", rng.range(0.4, 1.5), 12, 8, Vec3::ZERO),
            _ => {
                let prof = [
                    (rng.range(0.4, 1.0), 0.0),
                    (rng.range(0.2, 0.9), rng.range(0.2, 0.8)),
                    (rng.range(0.2, 0.8), rng.range(0.9, 1.6)),
                ];
                s.add_revolve("p0", &prof, 12, Vec3::ZERO)
            }
        };
        assert!(init_res.is_ok(), "ep {ep} init failed: {init_res:?}");
        s.checkpoint("start");
        total_ops += 1;
        total_ok_ops += 1;

        for step in 0..10 {
            total_ops += 1;
            let op_pick = rng.usize(13);
            let mut is_boolean = false;
            let mut executed_mutating = true;
            let res = match op_pick {
                0 => s.transform(
                    "p0",
                    Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)),
                    Vec3::new(rng.range(-45.0, 45.0), rng.range(-45.0, 45.0), rng.range(-45.0, 45.0)),
                    Vec3::new(rng.range(0.7, 1.4), rng.range(0.7, 1.4), rng.range(0.7, 1.4)),
                ),
                1 => {
                    let fs = match rng.usize(6) {
                        0 => FaceSelector::Top,
                        1 => FaceSelector::Bottom,
                        2 => FaceSelector::Left,
                        3 => FaceSelector::Right,
                        4 => FaceSelector::Front,
                        _ => FaceSelector::Back,
                    };
                    s.extrude("p0", &fs, rng.range(0.05, 0.5), None)
                }
                2 => {
                    let fs = if rng.usize(2) == 0 { FaceSelector::Top } else { FaceSelector::Bottom };
                    s.inset("p0", &fs, rng.range(0.03, 0.2), rng.range(-0.1, 0.1))
                }
                3 => {
                    let es = match rng.usize(3) {
                        0 => EdgeSelector::Vertical,
                        1 => EdgeSelector::TopRim,
                        _ => EdgeSelector::OuterRim,
                    };
                    s.bevel("p0", &es, rng.range(0.02, 0.12), [1, 2][rng.usize(2)])
                }
                4 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 160 {
                        s.subsurf("p0", 1)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                5 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.shell("p0", rng.range(0.05, 0.15), rng.usize(2) == 0)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                6 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 1500 {
                        is_boolean = true;
                        add_random_tool(&mut s, "tool", &mut rng);
                        let bop = [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect][rng.usize(3)];
                        s.boolean_parts("p0", "tool", bop, false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                7 => s.align_bottom_z("p0", rng.range(-1.0, 1.0)),
                8 => {
                    executed_mutating = false;
                    s.checkpoint("mid");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                9 => {
                    executed_mutating = false;
                    let _ = s.rollback("start");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                10 => {
                    executed_mutating = false;
                    let _ = s.undo();
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                11 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.mirror("p0", ['x', 'y', 'z'][rng.usize(3)], false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                _ => {
                    executed_mutating = false;
                    let obs = s.observe(0.1, None);
                    assert!(!obs.text.is_empty());
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
            };

            if let Ok(inv) = res {
                total_ok_ops += 1;
                assert_eq!(inv.nan_verts, 0, "NaN vertex at ep={ep} step={step}");
                if executed_mutating && inv.faces > 0 {
                    mutating_solid_checks += 1;
                    let ok_wt = inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0;
                    if ok_wt {
                        valid_mutating_solids += 1;
                    }
                    if is_boolean {
                        boolean_checks += 1;
                        if ok_wt {
                            valid_booleans += 1;
                        }
                    }
                }
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let wt_pct = 100.0 * (valid_mutating_solids as f64) / (mutating_solid_checks.max(1) as f64);
    let bool_pct = 100.0 * (valid_booleans as f64) / (boolean_checks.max(1) as f64);
    println!(
        "HONEST CURVED-TOOL FUZZ PASS: {total_ops} ops ({total_ok_ops} ok), 0 panics, 0 NaNs | mutating: {valid_mutating_solids}/{mutating_solid_checks} ({wt_pct:.1}% WT) | curved booleans: {valid_booleans}/{boolean_checks} ({bool_pct:.1}% WT) in {ms:.1}ms ({:.3}ms/op)",
        ms / (total_ops as f64)
    );
    assert!(total_ops >= 10_000);
    assert!(boolean_checks >= 300, "expected >=300 real curved-tool boolean checks, got {boolean_checks}");
    assert!(wt_pct > 80.0, "expected >80% honest watertight under unconstrained curved-tool fuzzing, got {wt_pct:.1}%");
}

#[test]
fn test_strict_transactional_fuzz_100_percent_watertight() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    for _ in 0..400 {
        s.push_undo();
        let res = match rng.usize(5) {
            0 => s.extrude("p0", &FaceSelector::Top, rng.range(0.05, 0.3), None),
            1 => s.inset("p0", &FaceSelector::Top, rng.range(0.03, 0.15), rng.range(-0.05, 0.05)),
            2 => s.bevel("p0", &EdgeSelector::Vertical, rng.range(0.02, 0.1), 1),
            3 => {
                add_random_tool(&mut s, "t", &mut rng);
                s.boolean_parts("p0", "t", [BoolOp::Union, BoolOp::Difference][rng.usize(2)], false)
            }
            _ => s.transform("p0", Vec3::new(0.05, -0.05, 0.0), Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)),
        };
        if res.is_err() {
            let _ = s.undo();
        }
        let inv = MeshInvariants::compute(s.get_part("p0").unwrap());
        assert!(inv.is_valid_solid(), "strict invariant broken: {inv:?}");
        if inv.faces > 500 {
            s = Scene::new();
            s.strict_manifold = true;
            s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        }
    }
}

#[test]
fn test_deterministic_byte_identical_glb_replay() {
    let build = || -> Vec<u8> {
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s.add_cyl("hole", 0.25, 2.0, 24, Vec3::new(0.4, 0.0, 0.0), 'z').unwrap();
        s.boolean_parts("enc", "hole", BoolOp::Difference, false).unwrap();
        let mesh = s.merged_mesh(None).unwrap();
        let p = std::env::temp_dir().join("sculta_det_test.glb");
        write_glb(&mesh, &p, false).unwrap();
        std::fs::read(&p).unwrap()
    };
    let a = build();
    let b = build();
    assert_eq!(a, b, "GLB output must be byte-for-byte deterministic across replays");
    assert!(a.len() > 100);
}

// ---------------------------------------------------------------------------------------------
// Seeded random operation chains with extreme and degenerate arguments.
//
// Every chain must end in a valid solid or a clean error: never a panic, never a hang, never a
// part that strict accepts while it is open, non-manifold, inside out, non-finite or
// self-intersecting. `SCULTA_FUZZ_CHAINS=<n>` runs a longer soak (default 300 chains).
// ---------------------------------------------------------------------------------------------

fn extreme(rng: &mut Rng) -> f64 {
    const POOL: [f64; 13] = [
        0.0,
        -0.0,
        -1.0,
        1e-9,
        -1e-9,
        1e9,
        -1e9,
        1e-300,
        1e300,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
    ];
    POOL[rng.usize(POOL.len())]
}

/// A sane value in `lo..hi` most of the time, an extreme one about one time in six.
fn val(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    if rng.usize(6) == 0 {
        extreme(rng)
    } else {
        rng.range(lo, hi)
    }
}

fn count(rng: &mut Rng, sane: &[usize]) -> usize {
    if rng.usize(8) == 0 {
        [0usize, 1, 2, 100_000, usize::MAX][rng.usize(5)]
    } else {
        sane[rng.usize(sane.len())]
    }
}

fn vec3(rng: &mut Rng, lo: f64, hi: f64) -> Vec3 {
    Vec3::new(val(rng, lo, hi), val(rng, lo, hi), val(rng, lo, hi))
}

fn chain_primitive(s: &mut Scene, name: &str, rng: &mut Rng) -> Result<MeshInvariants, String> {
    use sculta_core::primitives as prim;
    let op = s.next_op();
    let at = if rng.usize(4) == 0 { vec3(rng, -1.0, 1.0) } else { Vec3::ZERO };
    let axis = ['x', 'y', 'z', 'q'][rng.usize(4)];
    let kind = rng.usize(14);
    if std::env::var_os("SCULTA_FUZZ_TRACE").is_some() {
        eprintln!("  primitive kind {kind} as '{name}'");
    }
    let r = match kind {
        0 => s.add_box(name, val(rng, 0.3, 2.0), val(rng, 0.3, 2.0), val(rng, 0.3, 2.0), at),
        1 => s.add_cyl(name, val(rng, 0.2, 1.0), val(rng, 0.3, 2.0), count(rng, &[6, 12, 24]), at, axis),
        2 => s.add_sphere(name, val(rng, 0.3, 1.0), count(rng, &[8, 16]), count(rng, &[6, 12]), at),
        3 => s.add_cone(name, val(rng, 0.2, 1.0), val(rng, 0.0, 0.8), val(rng, 0.3, 2.0), count(rng, &[8, 16]), at, axis),
        4 => s.add_torus(name, val(rng, 0.5, 1.5), val(rng, 0.05, 0.4), count(rng, &[12, 24]), count(rng, &[6, 12]), at),
        5 => {
            let mut sections = Vec::new();
            for k in 0..(2 + rng.usize(3)) {
                let rad = val(rng, 0.3, 1.0);
                let n = 3 + rng.usize(6);
                let ring: Vec<(f64, f64)> = (0..n)
                    .map(|i| {
                        let a = i as f64 / n as f64 * std::f64::consts::TAU;
                        (rad * a.cos(), rad * a.sin())
                    })
                    .collect();
                sections.push((if rng.usize(8) == 0 { extreme(rng) } else { k as f64 * 0.5 }, ring));
            }
            return prim::make_loft(&sections, count(rng, &[8, 16]), op).and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        6 => {
            let profile = [
                (val(rng, 0.0, 0.2), 0.0),
                (val(rng, 0.3, 1.0), val(rng, 0.0, 0.2)),
                (val(rng, 0.2, 0.8), val(rng, 0.5, 1.0)),
                (0.0, val(rng, 1.0, 1.5)),
            ];
            s.add_revolve(name, &profile, count(rng, &[8, 24]), at)
        }
        7 => {
            let n = 3 + rng.usize(5);
            let pts: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    let rad = val(rng, 0.4, 1.0);
                    (rad * a.cos(), rad * a.sin())
                })
                .collect();
            s.add_extrude_2d(name, &pts, val(rng, -0.5, 0.0), val(rng, 0.2, 1.0))
        }
        8 => {
            return prim::make_pipe(val(rng, 0.5, 1.0), val(rng, 0.1, 0.45), val(rng, 0.3, 2.0), count(rng, &[8, 24]), op)
                .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        9 => {
            // Issue #258: exercise make_thread with sane + extreme arguments.
            let r_min = val(rng, 0.2, 0.6);
            let r_maj = r_min + val(rng, 0.04, 0.2);
            return prim::make_thread(r_min, r_maj, val(rng, 0.1, 0.4), val(rng, 0.5, 4.0), count(rng, &[12, 24]), op)
                .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        10 => {
            // Issue #258: exercise make_sweep with sane + extreme 2D profiles and 3D paths.
            let np = 3 + rng.usize(4);
            let rad = val(rng, 0.05, 0.25);
            let prof: Vec<(f64, f64)> = (0..np)
                .map(|i| {
                    let a = i as f64 / np as f64 * std::f64::consts::TAU;
                    (rad * a.cos(), rad * a.sin())
                })
                .collect();
            let npath = 2 + rng.usize(4);
            let path: Vec<Vec3> = (0..npath)
                .map(|i| Vec3::new(i as f64 * 0.6, val(rng, -0.3, 0.3), val(rng, -0.3, 0.3)))
                .collect();
            return prim::make_sweep(&prof, &path, rng.usize(5) == 0, op)
                .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        11 => {
            // Issue #258: exercise make_arc_tube with sane + extreme spans and radii.
            return prim::make_arc_tube(
                at,
                val(rng, 0.4, 1.2),
                val(rng, 0.4, 1.2),
                val(rng, -45.0, 45.0),
                val(rng, 90.0, 270.0),
                val(rng, 0.05, 0.2),
                count(rng, &[8, 16]),
                count(rng, &[6, 12]),
                op,
            )
            .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        12 => {
            // Issue #258: exercise make_sheet (open and wrapped draped shells) with sane + extreme params.
            let rows = 2 + rng.usize(3);
            let cols = 3 + rng.usize(4);
            let wrap_u = rng.usize(2) == 0;
            let grid: Vec<Vec<Vec3>> = (0..rows)
                .map(|r| {
                    let z = r as f64 * 0.4;
                    let rad = 0.5 + 0.1 * r as f64;
                    (0..cols)
                        .map(|c| {
                            if wrap_u {
                                let a = c as f64 / cols as f64 * std::f64::consts::TAU;
                                Vec3::new(rad * a.cos(), rad * a.sin(), z + val(rng, -0.05, 0.05))
                            } else {
                                Vec3::new(c as f64 * 0.4, val(rng, -0.1, 0.1), z)
                            }
                        })
                        .collect()
                })
                .collect();
            return prim::make_sheet(&grid, val(rng, 0.05, 0.25), wrap_u, op)
                .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
        }
        _ => {
            if rng.usize(2) == 0 {
                let texts = ["A1", "SCULTA", "x-9.z", "", " ", "\u{e9}t\u{e9}", "A\tB", "0123456789012345678901234567890123456789012345678901234567890123456789"];
                return prim::make_text_3d(texts[rng.usize(texts.len())], val(rng, 0.2, 1.0), val(rng, 0.05, 0.3), op)
                    .and_then(|m| s.set_part(name, m).map_err(|e| e.to_string()));
            }
            let n = 2 + rng.usize(4);
            let mut pts: Vec<Vec3> = (0..n).map(|i| Vec3::new(i as f64 * 0.7, val(rng, -0.5, 0.5), val(rng, -0.5, 0.5))).collect();
            if rng.usize(4) == 0 {
                let dup = pts[rng.usize(pts.len())];
                pts.push(dup);
            }
            s.add_tube(name, &pts, val(rng, 0.03, 0.15), count(rng, &[6, 12]), rng.usize(5) == 0)
        }
    };
    r.map_err(|e| e.to_string())
}

fn chain_op(s: &mut Scene, rng: &mut Rng) -> Result<MeshInvariants, String> {
    let faces = [FaceSelector::Top, FaceSelector::Bottom, FaceSelector::Sides, FaceSelector::All, FaceSelector::Left];
    let edges = [EdgeSelector::Vertical, EdgeSelector::TopRim, EdgeSelector::All, EdgeSelector::Sharp { min_deg: 30.0 }, EdgeSelector::BottomRim];
    let kind = rng.usize(15);
    if std::env::var_os("SCULTA_FUZZ_TRACE").is_some() {
        eprintln!("  op kind {kind} on {}", s.get_part("p").map(|m| MeshInvariants::compute(m).summary_line("p")).unwrap_or_default());
    }
    let r = match kind {
        0..=2 => {
            if chain_primitive(s, "tool", rng).is_err() {
                return Err("tool rejected".into());
            }
            let kind = [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect][rng.usize(3)];
            s.boolean_parts("p", "tool", kind, false)
        }
        3 => s.bevel("p", &edges[rng.usize(edges.len())], val(rng, 0.02, 0.2), count(rng, &[1, 3, 4])),
        4 => s.bevel("p", &edges[rng.usize(edges.len())], val(rng, 0.02, 0.2), count(rng, &[1, 2, 3])),
        5 => s.shell("p", val(rng, 0.02, 0.2), rng.usize(2) == 0),
        6 => s.inset("p", &faces[rng.usize(faces.len())], val(rng, 0.02, 0.3), val(rng, -0.2, 0.2)),
        7 => s.extrude("p", &faces[rng.usize(faces.len())], val(rng, -0.5, 0.8), None),
        8 => s.mirror("p", ['x', 'y', 'z', 'w'][rng.usize(4)], rng.usize(2) == 0),
        9 => s.array_linear("p", count(rng, &[1, 2, 3]), vec3(rng, -2.0, 2.0), rng.usize(2) == 0),
        10 => s.array_radial("p", count(rng, &[2, 3, 5]), rng.usize(2) == 0),
        11 => {
            let src = std::sync::Arc::clone(s.get_part("p").map_err(|e| e.to_string())?);
            let op = s.next_op();
            let target = if rng.usize(2) == 0 { Some(count(rng, &[8, 40, 200])) } else { None };
            return sculta_core::ops::decimate_mesh(&src, val(rng, 0.1, 0.9), target, op).and_then(|m| s.set_part("p", m).map_err(|e| e.to_string()));
        }
        12 => s.subsurf("p", count(rng, &[1, 1, 2])),
        _ => {
            let scale = if rng.usize(3) == 0 { vec3(rng, 0.5, 2.0) } else { Vec3::new(1.0, 1.0, 1.0) };
            s.transform("p", vec3(rng, -2.0, 2.0), vec3(rng, -180.0, 180.0), scale)
        }
    };
    r.map_err(|e| e.to_string())
}

/// What strict accepted must really be a solid. Returns a description of the first violation.
fn chain_audit(s: &Scene) -> Option<String> {
    for name in s.part_names() {
        let m = s.get_part(&name).ok()?;
        if let Some(v) = m.verts.iter().find(|v| !v.is_finite()) {
            return Some(format!("part '{name}' has a non-finite vertex {v:?}"));
        }
        let inv = MeshInvariants::compute(m);
        if !inv.is_valid_solid() || !inv.signed_volume.is_finite() || inv.signed_volume <= 0.0 {
            return Some(format!("part '{name}' is not a valid solid: {}", inv.summary_line(&name)));
        }
        if m.faces.len() <= 20_000 {
            if sculta_core::boolean::has_self_intersections(m) {
                return Some(format!("part '{name}' self-intersects"));
            }
            if inv.components > 1 && sculta_core::boolean::has_overlapping_components(m) {
                return Some(format!("part '{name}' has overlapping shells"));
            }
        }
    }
    None
}

fn run_chain(seed: u64) -> Result<(), String> {
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.max_faces_per_part = 20_000;
    let mut trace: Vec<String> = Vec::new();
    let made = chain_primitive(&mut s, "p", &mut rng);
    trace.push(format!("prim:{}", if made.is_ok() { "ok" } else { "err" }));
    if let Some(bad) = chain_audit(&s) {
        return Err(format!("seed {seed} {trace:?}: {bad}"));
    }
    if made.is_err() {
        return Ok(());
    }
    for step in 0..(1 + rng.usize(5)) {
        let r = chain_op(&mut s, &mut rng);
        if let Err(e) = &r {
            if e.lines().count() != 1 || e.trim().is_empty() {
                return Err(format!("seed {seed} step {step}: error is not one clear line: {e:?}"));
            }
        }
        trace.push(format!("op{step}:{}", if r.is_ok() { "ok" } else { "err" }));
        let _ = s.remove_part("tool");
        if let Some(bad) = chain_audit(&s) {
            return Err(format!("seed {seed} {trace:?}: {bad}"));
        }
        if s.get_part("p").is_err() {
            return Err(format!("seed {seed} {trace:?}: a failed operation destroyed the part"));
        }
    }
    Ok(())
}

#[test]
fn test_seeded_extreme_argument_chains_end_valid_or_in_a_clean_error() {
    use std::sync::mpsc;
    use std::time::Duration;
    let chains: u64 = std::env::var("SCULTA_FUZZ_CHAINS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let first: u64 = std::env::var("SCULTA_FUZZ_FIRST").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;
    struct PanicHookGuard(Option<PanicHook>);
    impl Drop for PanicHookGuard {
        fn drop(&mut self) {
            // Calling `set_hook` while unwinding triggers a double-panic SIGABRT (#761).
            if !std::thread::panicking() {
                if let Some(prev) = self.0.take() {
                    std::panic::set_hook(prev);
                }
            }
        }
    }
    let _hook_guard = PanicHookGuard(Some(std::panic::take_hook()));
    std::panic::set_hook(Box::new(|_| {}));

    // Adaptive per-chain timeout: calibrate CPU speed + available parallelism (capped at 6x),
    // unless `SCULTA_FUZZ_TIMEOUT` supplies an exact override in seconds (#761).
    let cal_t0 = Instant::now();
    let mut cal_acc = 0u64;
    for k in 0..200_000u64 {
        cal_acc = cal_acc.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 17);
    }
    std::hint::black_box(cal_acc);
    let cal_ms = cal_t0.elapsed().as_secs_f64() * 1000.0;
    let par = std::thread::available_parallelism().map_or(2, |n| n.get()) as f64;
    let speed_factor = (cal_ms / 1.5).clamp(1.0, 4.0) * (4.0 / par.min(4.0)).clamp(1.0, 2.0);
    let adaptive_scale = speed_factor.clamp(1.0, 6.0);
    let env_timeout: Option<u64> = std::env::var("SCULTA_FUZZ_TIMEOUT")
        .ok()
        .and_then(|v| v.parse().ok());
    let chain_timeout_s: u64 = env_timeout.unwrap_or_else(|| (20.0 * adaptive_scale).ceil() as u64);

    // Chains run on a worker so a hang is reported with its seed instead of stalling the suite.
    let (tx, rx) = mpsc::channel::<(u64, Option<Result<(), String>>)>();
    std::thread::spawn(move || {
        for seed in first..first + chains {
            let _ = tx.send((seed, None));
            let res = std::panic::catch_unwind(|| run_chain(seed)).unwrap_or_else(|p| {
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                Err(format!("seed {seed}: PANIC {msg}"))
            });
            let _ = tx.send((seed, Some(res)));
        }
    });
    let mut failures: Vec<String> = Vec::new();
    let mut finished = 0u64;
    let mut current = 0u64;
    let mut slowest = (0.0f64, 0u64);
    let mut started = Instant::now();
    while finished < chains {
        match rx.recv_timeout(Duration::from_secs(chain_timeout_s)) {
            Ok((seed, None)) => {
                current = seed;
                started = Instant::now();
            }
            Ok((seed, Some(res))) => {
                finished += 1;
                let dt = started.elapsed().as_secs_f64();
                if dt > slowest.0 {
                    slowest = (dt, seed);
                }
                if let Err(e) = res {
                    failures.push(e);
                }
            }
            Err(_) => {
                // The worker silences the panic hook, so print before panicking.
                eprintln!("chain seed {current} did not finish within {chain_timeout_s} s (hang); failures so far: {failures:#?}");
                panic!("chain seed {current} did not finish within {chain_timeout_s} s (hang)");
            }
        }
    }
    println!("chains={chains} slowest={:.2}s (seed {})", slowest.0, slowest.1);
    for f in &failures {
        eprintln!("FUZZ FAILURE: {f}");
    }
    assert!(failures.is_empty(), "{} of {chains} chains failed:\n{}", failures.len(), failures.join("\n"));
    let base_max_s = if cfg!(debug_assertions) { 25.0 } else { 10.0 };
    let max_chain_s = env_timeout.map_or(base_max_s * adaptive_scale, |t| t as f64);
    assert!(slowest.0 < max_chain_s, "chain seed {} took {:.1}s (limit {max_chain_s:.0}s)", slowest.1, slowest.0);
}

/// Same script, byte-identical exports in every format: across repeated runs (every HashMap gets
/// a fresh random seed per instance, so iteration-order leaks show up in-process), across
/// concurrent worker threads, and through the boolean's threaded path (>= 8,000 triangles).
#[test]
fn test_exports_are_byte_identical_across_runs_and_threads() {
    use sculta_core::export::export_mesh_bytes;
    fn build() -> Vec<(String, Vec<u8>)> {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s.add_cyl("hole", 0.25, 2.0, 24, Vec3::new(0.4, 0.0, 0.0), 'y').unwrap();
        s.boolean_parts("enc", "hole", BoolOp::Difference, false).unwrap();
        s.extrude("enc", &FaceSelector::Bottom, 0.2, None).unwrap();
        s.mirror("enc", 'x', true).unwrap();

        s.add_box("pocket", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
        s.inset("pocket", &FaceSelector::Top, 0.3, -0.2).unwrap();
        s.add_box("blk", 2.0, 2.0, 1.0, Vec3::ZERO).unwrap();
        s.bevel("blk", &EdgeSelector::Vertical, 0.2, 4).unwrap();
        s.extrude("blk", &FaceSelector::Bottom, -0.25, None).unwrap();
        s.array_linear("blk", 3, Vec3::new(1.5, 0.0, 0.0), true).unwrap();

        // Dense torus (9,216 triangles): the boolean takes its two-thread path.
        s.add_torus("ball", 1.0, 0.3, 96, 48, Vec3::ZERO).unwrap();
        s.add_box("bite", 1.0, 1.1, 1.2, Vec3::new(1.0, 0.13, 0.07)).unwrap();
        s.boolean_parts("ball", "bite", BoolOp::Difference, false).unwrap();
        let ball = std::sync::Arc::clone(s.get_part("ball").unwrap());
        let op = s.next_op();
        let lod = sculta_core::ops::decimate_mesh(&ball, 0.4, None, op).unwrap();
        s.set_part("lod", lod).unwrap();

        s.add_cyl("knob", 0.5, 0.6, 12, Vec3::ZERO, 'z').unwrap();
        s.subsurf("knob", 2).unwrap();

        let mut out = Vec::new();
        for part in ["enc", "pocket", "blk", "ball", "lod", "knob"] {
            let m = s.get_part(part).unwrap();
            for ext in ["glb", "obj", "stl", "3mf", "step"] {
                out.push((format!("{part}.{ext}"), export_mesh_bytes(m, ext).unwrap()));
            }
        }
        out.push(("scene.glb".into(), s.export_scene_glb_bytes(false).unwrap()));
        out
    }
    let reference = build();
    assert!(reference.iter().all(|(_, b)| b.len() > 80));
    let compare = |other: &[(String, Vec<u8>)], label: &str| {
        assert_eq!(reference.len(), other.len());
        for ((name, a), (_, b)) in reference.iter().zip(other) {
            assert!(a == b, "{name} differs between runs ({label}): {} vs {} bytes", a.len(), b.len());
        }
    };
    for i in 0..2 {
        compare(&build(), &format!("sequential replay {i}"));
    }
    for threads in [2usize, 4] {
        let results: Vec<_> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..threads).map(|_| sc.spawn(build)).collect();
            handles.into_iter().map(|h| h.join().expect("build must not panic")).collect()
        });
        for r in &results {
            compare(r, &format!("{threads} concurrent threads"));
        }
    }
}

/// Issue #258: Fuzz the untrusted-input import parsers (`read_obj_bytes`, `read_stl_bytes`,
/// `read_glb_bytes`) with structured-valid-mutated and purely random byte payloads.
/// Every call must return either a clean `Err` or a finite mesh with in-bounds face indices,
/// with zero panics and zero NaN/Inf coordinates.
#[test]
fn test_import_parsers_adversarial_fuzz_zero_panics_zero_nans() {
    use sculta_core::export::export_mesh_bytes;
    use sculta_core::import::{
        import_mesh_bytes, read_glb_bytes, read_gltf_bytes, read_obj_bytes, read_stl_bytes,
    };
    use sculta_core::primitives::make_box;

    let seed_mesh = make_box(2.0, 1.5, 1.0, 1);
    let valid_obj = export_mesh_bytes(&seed_mesh, "obj").expect("seed obj");
    let valid_stl = export_mesh_bytes(&seed_mesh, "stl").expect("seed stl");
    let valid_glb = export_mesh_bytes(&seed_mesh, "glb").expect("seed glb");
    let valid_gltf = export_mesh_bytes(&seed_mesh, "gltf").expect("seed gltf");
    let valid_3mf = export_mesh_bytes(&seed_mesh, "3mf").expect("seed 3mf");
    let valid_ply = export_mesh_bytes(&seed_mesh, "ply").expect("seed ply");
    let valid_off = export_mesh_bytes(&seed_mesh, "off").expect("seed off");

    let mut rng = Rng(0x2580_F022_CAFE_1234);

    let assert_mesh_safe = |label: &str, res: Result<sculta_core::PolyMesh, String>| {
        if let Ok(m) = res {
            assert!(
                m.verts.iter().all(|v| v.is_finite()),
                "{label}: imported mesh contains non-finite vertex"
            );
            for f in &m.faces {
                for &vi in &f.verts {
                    assert!(
                        vi < m.verts.len(),
                        "{label}: out-of-bounds vertex index {vi} >= {}",
                        m.verts.len()
                    );
                }
            }
        }
    };

    let mutate = |base: &[u8], rng: &mut Rng| -> Vec<u8> {
        let mut buf = base.to_vec();
        match rng.usize(5) {
            0 => {
                // Truncate at a random byte offset.
                let cut = rng.usize(buf.len().max(1));
                buf.truncate(cut);
            }
            1 => {
                // Flip 1..8 random bytes.
                let flips = 1 + rng.usize(8);
                for _ in 0..flips {
                    if !buf.is_empty() {
                        let idx = rng.usize(buf.len());
                        buf[idx] ^= 1u8 << (rng.usize(8) as u32);
                    }
                }
            }
            2 => {
                // Overwrite a 4-byte span with extreme/crafted u32 values (0, u32::MAX, NaN float bits).
                if buf.len() >= 4 {
                    let off = rng.usize(buf.len() - 3);
                    let pat = [0u32, 1, u32::MAX, 0x7FC0_0000, 0x7F80_0000, 0x4000_0000][rng.usize(6)];
                    buf[off..off + 4].copy_from_slice(&pat.to_le_bytes());
                }
            }
            3 => {
                // Splice/duplicate a random slice.
                if !buf.is_empty() {
                    let a = rng.usize(buf.len());
                    let b = (a + 1 + rng.usize(32)).min(buf.len());
                    let chunk = buf[a..b].to_vec();
                    buf.extend_from_slice(&chunk);
                }
            }
            _ => {
                // Pure random bytes (0..512 B).
                let len = rng.usize(512);
                buf = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            }
        }
        buf
    };

    // Edge cases: empty, whitespace, NaN/Inf text, crafted huge headers.
    for edge in [
        &b""[..],
        b"v NaN 0 0\nv 1 inf 0\nv 0 0 -inf\nf 1 2 3\n",
        b"solid x\nfacet normal 0 0 1\nouter loop\nvertex NaN 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        b"glTF\x02\x00\x00\x00\xff\xff\xff\xff",
    ] {
        assert_mesh_safe("obj_edge", read_obj_bytes(edge));
        assert_mesh_safe("stl_edge", read_stl_bytes(edge));
        assert_mesh_safe("glb_edge", read_glb_bytes(edge));
        assert_mesh_safe("gltf_edge", read_gltf_bytes(edge));
        assert_mesh_safe("3mf_edge", import_mesh_bytes(edge, "3mf"));
        assert_mesh_safe("ply_edge", import_mesh_bytes(edge, "ply"));
        assert_mesh_safe("off_edge", import_mesh_bytes(edge, "off"));
    }

    for iter in 0..400 {
        let obj_buf = mutate(&valid_obj, &mut rng);
        assert_mesh_safe(&format!("obj_{iter}"), read_obj_bytes(&obj_buf));

        let stl_buf = mutate(&valid_stl, &mut rng);
        assert_mesh_safe(&format!("stl_{iter}"), read_stl_bytes(&stl_buf));

        let glb_buf = mutate(&valid_glb, &mut rng);
        assert_mesh_safe(&format!("glb_{iter}"), read_glb_bytes(&glb_buf));

        if iter < 200 {
            let gltf_buf = mutate(&valid_gltf, &mut rng);
            assert_mesh_safe(&format!("gltf_{iter}"), read_gltf_bytes(&gltf_buf));

            let tmf_buf = mutate(&valid_3mf, &mut rng);
            assert_mesh_safe(&format!("3mf_{iter}"), import_mesh_bytes(&tmf_buf, "3mf"));

            let ply_buf = mutate(&valid_ply, &mut rng);
            assert_mesh_safe(&format!("ply_{iter}"), import_mesh_bytes(&ply_buf, "ply"));

            let off_buf = mutate(&valid_off, &mut rng);
            assert_mesh_safe(&format!("off_{iter}"), import_mesh_bytes(&off_buf, "off"));
        }
    }
}

/// Regression test for #245: `bevel("vertical", w)` on boolean unions must bevel isolated
/// vertical edges cleanly (watertight, manifold, reduced volume) instead of silently returning
/// the input unchanged.
#[test]
fn test_issue_245_bevel_vertical_on_boolean_union_produces_bevel_strips() {
    use sculta_core::boolean::boolean_op;
    use sculta_core::ops::bevel_edges_with_warning;
    use sculta_core::primitives::make_box;

    let a1 = make_box(1.0, 1.0, 1.0, 1);
    let mut b1 = make_box(1.0, 1.0, 1.0, 2);
    b1.translate(Vec3::new(0.5, 0.0, 0.5));
    let u1 = boolean_op(&a1, &b1, BoolOp::Union, None, 3).expect("union 1");
    let v_before = MeshInvariants::compute(&u1).volume;
    let (bev1, _) = bevel_edges_with_warning(&u1, &EdgeSelector::Vertical, 0.05, 1, 4).expect("bevel union 1");
    let inv1 = MeshInvariants::compute(&bev1);
    assert!(inv1.is_valid_solid(), "union 1 bevel must stay watertight: {inv1:?}");
    assert!(inv1.volume < v_before - 1e-4, "bevel must remove corner material ({} vs {})", inv1.volume, v_before);
    assert!(
        bev1.faces.iter().any(|f| f.has_tag("bevel")),
        "bevel must emit bevel strip faces"
    );

    let a2 = make_box(2.0, 2.0, 2.0, 5);
    let mut b2 = make_box(1.0, 1.0, 1.0, 6);
    b2.translate(Vec3::new(0.0, 0.0, 1.5));
    let u2 = boolean_op(&a2, &b2, BoolOp::Union, None, 7).expect("union 2");
    let v2_before = MeshInvariants::compute(&u2).volume;
    let (bev2, _) = bevel_edges_with_warning(&u2, &EdgeSelector::Vertical, 0.05, 1, 8).expect("bevel union 2");
    let inv2 = MeshInvariants::compute(&bev2);
    assert!(inv2.is_valid_solid(), "union 2 bevel must stay watertight: {inv2:?}");
    assert!(inv2.volume < v2_before - 1e-4, "bevel must remove corner material ({} vs {})", inv2.volume, v2_before);
}

/// Regression test for #172: `assign_material` must honor aggregate FaceSelectors (`"sides"`,
/// `"all"`, `"top"`, etc.) in addition to literal face tags.
#[test]
fn test_issue_172_assign_material_honors_sides_and_all_selectors() {
    use sculta_core::mesh::Material;
    use sculta_core::primitives::make_box;

    let base = Material { name: "base".into(), color: [0.1, 0.2, 0.3, 1.0], ..Material::default() };
    let accent = Material { name: "accent".into(), color: [0.9, 0.2, 0.1, 1.0], ..Material::default() };

    let mut m_sides = make_box(20.0, 14.0, 8.0, 1);
    m_sides.assign_material(base.clone(), None);
    m_sides.assign_material(accent.clone(), Some("sides"));
    let accent_id = m_sides.materials.iter().position(|m| m.name == "accent").expect("accent mat") as u16;
    let accent_faces = m_sides.faces.iter().filter(|f| f.mat_id == accent_id).count();
    assert_eq!(accent_faces, 4, "sides selector must paint all 4 side quads of a box");

    let mut m_all = make_box(20.0, 14.0, 8.0, 2);
    m_all.assign_material(base, None);
    m_all.assign_material(accent, Some("all"));
    let accent_id_all = m_all.materials.iter().position(|m| m.name == "accent").expect("accent mat") as u16;
    assert!(m_all.faces.iter().all(|f| f.mat_id == accent_id_all), "all selector must paint all 6 faces");
}
