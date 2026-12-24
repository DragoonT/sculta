//! Verification tests for RFC-013: 3-axis ray-cast face accessibility, undercuts,
//! exact minimum setup cover, independent brute-force oracle agreement, check #1-#5 invariance,
//! and 50k-triangle performance budget.

use sculta_cad::{
    analyze_3axis_accessibility, audit_cnc_mesh, audit_cnc_scene, ApproachDir, CncCheckStatus,
    CncMachine, CncMaterial, CncOptions,
};
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Scene};
use sculta_lang::{eval_script, Dialect};
use std::time::Instant;

fn eval_part(script: &str, name: &str) -> PolyMesh {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval script");
    scene.get_part(name).expect("part").as_ref().clone()
}

/// Completely independent brute-force Möller–Trumbore ray-cast oracle (zero shared code with
/// `Bvh4` or `axis_ray_hits_tri`) to cross-check every machined face mask, setup count, and
/// inaccessible area on the 6-part suite.
fn brute_force_oracle(mesh: &PolyMesh) -> (Vec<(usize, u8, f64)>, usize, f64) {
    struct Tri {
        a: Vec3,
        b: Vec3,
        c: Vec3,
        n: Vec3,
        area: f64,
        fi: usize,
    }
    let bb = mesh.aabb();
    let diag = bb.size().len().max(1e-6);
    let stock_tol = (1e-3 * diag).clamp(1e-4, 0.05);
    let normal_eps = (1e-4 * diag).clamp(1e-5, 2e-3);
    let t_min = 0.25 * normal_eps;

    let is_stock = |fi: usize, n: Vec3| -> bool {
        let vs = &mesh.faces[fi].verts;
        (n.x >= 0.999
            && vs
                .iter()
                .all(|&v| (mesh.verts[v].x - bb.max.x).abs() <= stock_tol))
            || (n.x <= -0.999
                && vs
                    .iter()
                    .all(|&v| (mesh.verts[v].x - bb.min.x).abs() <= stock_tol))
            || (n.y >= 0.999
                && vs
                    .iter()
                    .all(|&v| (mesh.verts[v].y - bb.max.y).abs() <= stock_tol))
            || (n.y <= -0.999
                && vs
                    .iter()
                    .all(|&v| (mesh.verts[v].y - bb.min.y).abs() <= stock_tol))
            || (n.z >= 0.999
                && vs
                    .iter()
                    .all(|&v| (mesh.verts[v].z - bb.max.z).abs() <= stock_tol))
            || (n.z <= -0.999
                && vs
                    .iter()
                    .all(|&v| (mesh.verts[v].z - bb.min.z).abs() <= stock_tol))
    };

    let mut tris = Vec::new();
    let mut machined = vec![false; mesh.faces.len()];
    let mut total_machined_area = 0.0;
    for (fi, is_mach) in machined.iter_mut().enumerate() {
        let fn_raw = mesh.face_normal(fi);
        if fn_raw.len() <= 1e-14 {
            continue;
        }
        let fn_unit = fn_raw.normalized();
        let stock = is_stock(fi, fn_unit);
        *is_mach = !stock;
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let (a, b, c) = (mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]);
            let cr = (b - a).cross(c - a);
            let len = cr.len();
            if len <= 1e-14 {
                continue;
            }
            let area = 0.5 * len;
            if !stock {
                total_machined_area += area;
            }
            tris.push(Tri {
                a,
                b,
                c,
                n: cr * (1.0 / len),
                area,
                fi,
            });
        }
    }

    // Standard Möller–Trumbore ray-triangle intersection.
    let mt_hit = |orig: Vec3, dir: Vec3, t: &Tri| -> bool {
        let e1 = t.b - t.a;
        let e2 = t.c - t.a;
        let h = dir.cross(e2);
        let det = e1.dot(h);
        if det.abs() < 1e-12 {
            return false;
        }
        let inv_det = 1.0 / det;
        let s = orig - t.a;
        let u = inv_det * s.dot(h);
        if !(-1e-9..=1.0 + 1e-9).contains(&u) {
            return false;
        }
        let q = s.cross(e1);
        let v = inv_det * dir.dot(q);
        if v < -1e-9 || u + v > 1.0 + 1e-9 {
            return false;
        }
        let dist = inv_det * e2.dot(q);
        dist > t_min
    };

    let sample_mask = |p: Vec3, n: Vec3, fi: usize| -> u8 {
        let orig = p + n * normal_eps;
        let mut mask = 0u8;
        for dir in ApproachDir::ALL {
            let dv = dir.vec3();
            if n.dot(dv) < -1e-3 {
                continue;
            }
            let blocked = tris.iter().any(|t| t.fi != fi && mt_hit(orig, dv, t));
            if !blocked {
                mask |= dir.bit();
            }
        }
        mask
    };

    let adaptive = tris.len() <= 2_000 && total_machined_area > 1e-12;
    let target = 0.002 * total_machined_area;
    let mut present = [false; 64];
    let mut face_results = Vec::new();
    let mut total_inacc = 0.0;

    for (fi, &is_mach) in machined.iter().enumerate() {
        if !is_mach {
            continue;
        }
        let ftris: Vec<&Tri> = tris.iter().filter(|t| t.fi == fi).collect();
        if ftris.is_empty() {
            continue;
        }
        let mut inacc = 0.0;
        let mut common = 0x3Fu8;
        let mut union = 0u8;
        let mut any_acc = false;
        for t in ftris {
            let k = if adaptive && t.area > target {
                ((t.area / target).sqrt().ceil() as usize).clamp(1, 8)
            } else {
                1
            };
            let kf = k as f64;
            let sub = t.area / (kf * kf);
            for i in 0..k {
                for j in 0..(k - i) {
                    let u = (i as f64 + 1.0 / 3.0) / kf;
                    let v = (j as f64 + 1.0 / 3.0) / kf;
                    let p = t.a * (1.0 - u - v) + t.b * u + t.c * v;
                    let m = sample_mask(p, t.n, fi);
                    if m == 0 {
                        inacc += sub;
                    } else {
                        any_acc = true;
                        common &= m;
                        union |= m;
                        present[m as usize] = true;
                    }
                    if j + 1 < k - i {
                        let u2 = (i as f64 + 2.0 / 3.0) / kf;
                        let v2 = (j as f64 + 2.0 / 3.0) / kf;
                        let p2 = t.a * (1.0 - u2 - v2) + t.b * u2 + t.c * v2;
                        let m2 = sample_mask(p2, t.n, fi);
                        if m2 == 0 {
                            inacc += sub;
                        } else {
                            any_acc = true;
                            common &= m2;
                            union |= m2;
                            present[m2 as usize] = true;
                        }
                    }
                }
            }
        }
        let mask = if !any_acc {
            0
        } else if common != 0 {
            common
        } else {
            union
        };
        total_inacc += inacc;
        face_results.push((fi, mask, inacc));
    }

    let req: Vec<u8> = (1u8..64).filter(|&m| present[m as usize]).collect();
    let min_setups = if req.is_empty() {
        1
    } else {
        (1u32..=6)
            .find(|&k| {
                (1u8..64)
                    .any(|combo| combo.count_ones() == k && req.iter().all(|&m| (m & combo) != 0))
            })
            .unwrap_or(1) as usize
    };
    (face_results, min_setups, total_inacc)
}

#[test]
fn rfc_013_digest_three_parts_and_six_part_oracle_agreement() {
    // 1. Plate with a top pocket -> 1 setup (+Z), 0 undercuts, PASS.
    let plate = eval_part(
        r#"
units("mm")
plate = box(60, 40, 10) | cut(box(30, 20, 6, at=(0, 0, 5)))
"#,
        "plate",
    );
    let rep_plate = audit_cnc_mesh("plate", &plate, CncOptions::default()).expect("audit plate");
    assert_eq!(rep_plate.estimated_setups, 1);
    assert_eq!(rep_plate.undercut_area_mm2, 0.0);
    let acc_plate = rep_plate
        .accessibility
        .as_ref()
        .expect("3-axis accessibility");
    assert_eq!(acc_plate.setup_directions, vec![ApproachDir::PosZ]);
    assert_eq!(acc_plate.undercut_faces, 0);
    let chk_plate = rep_plate
        .checks
        .iter()
        .find(|c| c.id == "setup_accessibility")
        .unwrap();
    assert_eq!(chk_plate.status, CncCheckStatus::Pass);
    assert!(chk_plate.summary.contains("machined face"));

    // 2. 40 mm cube with pockets on +Z, +X, and -Y -> 3 setups [+Z, +X, -Y], 0 undercuts, WARN.
    let bracket = eval_part(
        r#"
units("mm")
bracket = box(40, 40, 40)
  | cut(box(16, 16, 12, at=(0, 0, 20)))
  | cut(box(12, 16, 16, at=(20, 0, 0)))
  | cut(box(16, 12, 16, at=(0, -20, 0)))
"#,
        "bracket",
    );
    let rep_bracket =
        audit_cnc_mesh("bracket", &bracket, CncOptions::default()).expect("audit bracket");
    assert_eq!(rep_bracket.estimated_setups, 3);
    assert_eq!(rep_bracket.undercut_area_mm2, 0.0);
    let acc_bracket = rep_bracket
        .accessibility
        .as_ref()
        .expect("3-axis accessibility");
    assert_eq!(
        acc_bracket.setup_directions,
        vec![ApproachDir::PosZ, ApproachDir::PosX, ApproachDir::NegY]
    );
    assert_eq!(acc_bracket.undercut_faces, 0);
    let chk_bracket = rep_bracket
        .checks
        .iter()
        .find(|c| c.id == "setup_accessibility")
        .unwrap();
    assert_eq!(chk_bracket.status, CncCheckStatus::Warn);

    // 3. Block with a T-profile channel running through X.
    let t_through = eval_part(
        r#"
units("mm")
t_slot = box(40, 40, 20)
  | cut(box(50, 8, 12, at=(0, 0, 10)))
  | cut(box(50, 20, 8, at=(0, 0, 0)))
"#,
        "t_slot",
    );

    // 4. Two-sided plate with pockets on +Z and -Z -> 2 setups [+Z, -Z], 0 undercuts.
    let two_sided = eval_part(
        r#"
units("mm")
two_sided = box(50, 40, 16)
  | cut(box(20, 16, 6, at=(0, 0, 8)))
  | cut(box(20, 16, 6, at=(0, 0, -8)))
"#,
        "two_sided",
    );
    let rep_two =
        audit_cnc_mesh("two_sided", &two_sided, CncOptions::default()).expect("audit two_sided");
    assert_eq!(rep_two.estimated_setups, 2);
    assert_eq!(
        rep_two.accessibility.as_ref().unwrap().setup_directions,
        vec![ApproachDir::PosZ, ApproachDir::NegZ]
    );
    assert_eq!(rep_two.undercut_area_mm2, 0.0);

    // 5. Blind T-slot (closed at both X ends) -> genuine undercuts with exact area.
    let t_blind = eval_part(
        r#"
units("mm")
t_blind = box(40, 40, 20)
  | cut(box(24, 8, 12, at=(0, 0, 10)))
  | cut(box(24, 20, 8, at=(0, 0, 0)))
"#,
        "t_blind",
    );
    let rep_blind =
        audit_cnc_mesh("t_blind", &t_blind, CncOptions::default()).expect("audit t_blind");
    let acc_blind = rep_blind.accessibility.as_ref().unwrap();
    assert!(
        acc_blind.undercut_faces > 0,
        "blind T-slot must detect undercuts"
    );
    // Analytical inaccessible area in the blind T-slot:
    // - 2 ceiling lips: 2 * (24 * 6) = 288 mm^2
    // - 2 recessed floor wings: 2 * (24 * 6) = 288 mm^2
    // - 2 recessed outer Y walls: 2 * (24 * 8) = 384 mm^2
    // - 2 recessed X end-wall wings (outside y in [-4, 4]): 2 * (12 * 8) = 192 mm^2
    // Total = 1152 mm^2!
    let expected_blind_inacc = 1152.0;
    let rel_err =
        (acc_blind.inaccessible_area_mm2 - expected_blind_inacc).abs() / expected_blind_inacc;
    assert!(
        rel_err < 0.03,
        "blind T-slot inaccessible area {:.2} vs analytical {expected_blind_inacc:.2} (rel_err={rel_err:.4})",
        acc_blind.inaccessible_area_mm2
    );
    let chk_blind = rep_blind
        .checks
        .iter()
        .find(|c| c.id == "setup_accessibility")
        .unwrap();
    assert_eq!(chk_blind.status, CncCheckStatus::Fail);

    // 6. Enclosed hollow cavity (20×20×20 inside 40×40×40) -> all 6 inner faces undercut = 2400 mm^2.
    let hollow = eval_part(
        r#"
units("mm")
hollow = box(40, 40, 40) | cut(box(20, 20, 20))
"#,
        "hollow",
    );
    let rep_hollow =
        audit_cnc_mesh("hollow", &hollow, CncOptions::default()).expect("audit hollow");
    let acc_hollow = rep_hollow.accessibility.as_ref().unwrap();
    assert_eq!(acc_hollow.undercut_faces, 6);
    assert!(
        (acc_hollow.inaccessible_area_mm2 - 2400.0).abs() < 1e-3,
        "hollow cavity area={}",
        acc_hollow.inaccessible_area_mm2
    );

    // Independent brute-force Möller–Trumbore oracle must agree 100% on face masks & setup counts
    // and within 1% on inaccessible area across all 6 parts.
    for (name, mesh) in [
        ("plate", &plate),
        ("bracket", &bracket),
        ("t_through", &t_through),
        ("two_sided", &two_sided),
        ("t_blind", &t_blind),
        ("hollow", &hollow),
    ] {
        let fast = analyze_3axis_accessibility(mesh);
        let (ref_faces, ref_setups, ref_inacc) = brute_force_oracle(mesh);
        assert_eq!(
            fast.setup_directions.len(),
            ref_setups,
            "{name}: setup count mismatch"
        );
        assert_eq!(
            fast.face_masks.len(),
            ref_faces.len(),
            "{name}: machined face count mismatch"
        );
        for (got, &(ref_fi, ref_mask, _)) in fast.face_masks.iter().zip(&ref_faces) {
            assert_eq!(got.face_index, ref_fi, "{name}: face index order mismatch");
            assert_eq!(
                got.dir_mask, ref_mask,
                "{name} face {}: mask {:06b} vs oracle {:06b}",
                ref_fi, got.dir_mask, ref_mask
            );
        }
        let area_diff = (fast.inaccessible_area_mm2 - ref_inacc).abs();
        let denom = ref_inacc.max(1.0);
        assert!(
            area_diff / denom < 0.01,
            "{name}: inaccessible area {:.4} vs oracle {:.4}",
            fast.inaccessible_area_mm2,
            ref_inacc
        );
    }
}

#[test]
fn rfc_013_checks_1_to_5_unchanged_and_non_3axis_preserved() {
    let script = r#"
units("mm")
part = box(60, 40, 10) | cut(cyl(5.0, 20, segs=32))
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, script).expect("eval");

    let r3 = audit_cnc_scene(
        &scene,
        CncOptions {
            machine: CncMachine::ThreeAxis,
            material: CncMaterial::Alu6061,
            min_endmill_radius_mm: 1.0,
            scale_to_mm: 1.0,
        },
    )
    .expect("3axis");
    let r5 = audit_cnc_scene(
        &scene,
        CncOptions {
            machine: CncMachine::FiveAxis,
            material: CncMaterial::Alu6061,
            min_endmill_radius_mm: 1.0,
            scale_to_mm: 1.0,
        },
    )
    .expect("5axis");

    assert_eq!(r3[0].checks.len(), 6);
    assert_eq!(r5[0].checks.len(), 6);
    // Checks #1 through #5 are completely unchanged between 3-axis and 5-axis (same id, status, summary).
    for i in 0..5 {
        assert_eq!(r3[0].checks[i].id, r5[0].checks[i].id);
        assert_eq!(r3[0].checks[i].status, r5[0].checks[i].status);
        assert_eq!(r3[0].checks[i].summary, r5[0].checks[i].summary);
    }
    assert!(r3[0].accessibility.is_some());
    assert!(r5[0].accessibility.is_none());
}

fn subdivide_triangles_near_target(mesh: &PolyMesh, target_tris: usize) -> PolyMesh {
    let verts = &mesh.verts;
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for fi in 0..mesh.faces.len() {
        tris.extend(mesh.triangulate_face(fi));
    }
    // Uniform k×k barycentric split per input triangle so final count lands right above target_tris
    // (e.g. ~50k-55k triangles rather than overshooting by 4x).
    let k = ((target_tris as f64 / (tris.len().max(1) as f64))
        .sqrt()
        .ceil() as usize)
        .max(1);
    let mut out = PolyMesh::new();
    out.verts = Vec::with_capacity(tris.len() * (k + 1) * (k + 2) / 2);
    let mut next_tris: Vec<[usize; 3]> = Vec::with_capacity(tris.len() * k * k);
    for [a, b, c] in tris {
        let (va, vb, vc) = (verts[a], verts[b], verts[c]);
        let kf = k as f64;
        let base = out.verts.len();
        let mut row_starts = Vec::with_capacity(k + 1);
        for i in 0..=k {
            row_starts.push(out.verts.len() - base);
            for j in 0..=(k - i) {
                let u = (i as f64) / kf;
                let v = (j as f64) / kf;
                let w = 1.0 - u - v;
                out.verts.push(va * w + vb * u + vc * v);
            }
        }
        let idx = |i: usize, j: usize| base + row_starts[i] + j;
        for i in 0..k {
            for j in 0..(k - i) {
                next_tris.push([idx(i, j), idx(i + 1, j), idx(i, j + 1)]);
                if j + 1 < k - i {
                    next_tris.push([idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]);
                }
            }
        }
    }
    for [a, b, c] in next_tris {
        out.add_face(vec![a, b, c], 1, None);
    }
    out
}

#[test]
fn rfc_013_50k_triangle_performance_budget() {
    // Refine a real pocketed plate with concave occlusion to ~50,000-55,000 triangles.
    let base_plate = eval_part(
        r#"
units("mm")
plate = box(60, 40, 10) | cut(box(30, 20, 6, at=(0, 0, 5)))
"#,
        "plate",
    );
    let dense_plate = subdivide_triangles_near_target(&base_plate, 50_000);
    let tri_count = dense_plate.faces.len();
    assert!(
        (50_000..=60_000).contains(&tri_count),
        "expected ~50k triangles, got {tri_count}"
    );

    let t0 = Instant::now();
    let acc = analyze_3axis_accessibility(&dense_plate);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(acc.undercut_faces, 0, "pocketed plate has no undercuts");
    assert_eq!(
        acc.setup_directions,
        vec![ApproachDir::PosZ],
        "50k-tri pocketed plate still needs 1 setup (+Z)"
    );
    // Enforce the strict <= 50 ms budget on optimized builds.
    if !cfg!(debug_assertions) {
        assert!(
            elapsed_ms <= 50.0,
            "50k-tri ({tri_count} tris) accessibility took {elapsed_ms:.2} ms > 50 ms budget"
        );
    }
    eprintln!("50k-tri pocketed-plate accessibility ({tri_count} tris): {elapsed_ms:.2} ms");
}
