//! Comprehensive unit, integration, and deterministic fuzz tests for Sculta's
//! 4 core modeling additions:
//! 1. 2D Sketch Primitives + 2D Booleans (`sketch2d`)
//! 2. Spatial & Kinematic Articulation Sweeps + Assembly Connectivity (`spatial`)
//! 3. True Smooth SDF Blending (`sdf_blend`)
//! 4. Topology-Preserving Mesh Healing (`repair`) + `ConvertOptions::repair`

use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::convert::{convert_bytes, ConvertOptions, Format};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh};
use sculta_core::primitives::{make_box, make_cylinder, make_sphere};
use sculta_core::repair::{repair_mesh, RepairOptions};
use sculta_core::sdf_blend::{smooth_boolean, SmoothBoolOp};
use sculta_core::sketch2d::{
    boolean_2d, chamfer_2d, circle_2d, ellipse_2d, extrude_region_2d, fillet_2d, offset_2d,
    rect_2d, regpoly_2d, signed_area_2d, slot_2d, BoolOp2d, JoinStyle2d,
};
use sculta_core::spatial::{is_assembly_connected, slide_clearance, swing_clearance};
use smallvec::smallvec;
use std::f64::consts::PI;

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64_range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn is_wt(inv: &MeshInvariants) -> bool {
    inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0
}

fn region_net_area(loops: &[Vec<(f64, f64)>]) -> f64 {
    // Even-odd area: outer loops have positive area, holes have negative area
    // (or compute via containment depth).
    let mut total = 0.0;
    for (i, lp) in loops.iter().enumerate() {
        let a = signed_area_2d(lp).abs();
        let probe = lp[0];
        let mut depth = 0usize;
        for (j, other) in loops.iter().enumerate() {
            if i != j && sculta_core::sketch2d::point_in_loop_2d(probe, other) {
                depth += 1;
            }
        }
        if depth % 2 == 0 {
            total += a;
        } else {
            total -= a;
        }
    }
    total
}

// =========================================================================
// 1. 2D Sketch Primitives, Fillet/Chamfer/Offset, 2D Booleans & Extrusion
// =========================================================================

#[test]
fn test_sketch2d_primitives_and_areas() {
    let r = rect_2d(10.0, 6.0, (1.0, -2.0), 0.0, 8).unwrap();
    assert!((signed_area_2d(&r) - 60.0).abs() < 1e-6);

    let r_fil = rect_2d(10.0, 6.0, (0.0, 0.0), 1.0, 16).unwrap();
    let expected_fil = 60.0 - (4.0 - PI);
    assert!(
        (signed_area_2d(&r_fil) - expected_fil).abs() < 0.05,
        "got {} expected {}",
        signed_area_2d(&r_fil),
        expected_fil
    );

    let c = circle_2d(3.0, (0.0, 0.0), 64).unwrap();
    assert!((signed_area_2d(&c) - PI * 9.0).abs() < 0.05);

    let e = ellipse_2d(4.0, 2.0, (0.0, 0.0), 64).unwrap();
    assert!((signed_area_2d(&e) - PI * 8.0).abs() < 0.05);

    let s = slot_2d(10.0, 4.0, (0.0, 0.0), 32).unwrap();
    // Straight length = 10 - 4 = 6, rect = 6*4 = 24, two semicircles = pi * 2^2 = 4*pi
    let expected_slot = 24.0 + 4.0 * PI;
    assert!(
        (signed_area_2d(&s) - expected_slot).abs() < 0.1,
        "slot area got {} expected {}",
        signed_area_2d(&s),
        expected_slot
    );

    let hex = regpoly_2d(6, 2.0, (0.0, 0.0), 0.0).unwrap();
    let expected_hex = 1.5 * 3.0_f64.sqrt() * 4.0;
    assert!((signed_area_2d(&hex) - expected_hex).abs() < 1e-6);
}

#[test]
fn test_sketch2d_fillet_chamfer_and_offset() {
    // Concave L-shape fillet + auto-clamping of excessive radius
    let l_shape = vec![
        (0.0, 0.0),
        (10.0, 0.0),
        (10.0, 4.0),
        (4.0, 4.0),
        (4.0, 10.0),
        (0.0, 10.0),
    ];
    let fil = fillet_2d(&l_shape, 1.0, 8).unwrap();
    assert!(fil.len() > l_shape.len());
    let mesh = extrude_region_2d(&[fil], 0.0, 2.0, 1).unwrap();
    let inv = MeshInvariants::compute(&mesh);
    assert!(is_wt(&inv), "inv={inv:?}");

    // Excessive radius is auto-clamped safely rather than self-intersecting
    let clamped = fillet_2d(&l_shape, 99.0, 6).unwrap();
    let mesh_c = extrude_region_2d(&[clamped], 0.0, 2.0, 2).unwrap();
    assert!(is_wt(&MeshInvariants::compute(&mesh_c)));

    // Chamfer square 10x10 by d=1 cuts 4 right triangles of leg 1 (area 0.5 each -> total -2.0)
    let sq = rect_2d(10.0, 10.0, (0.0, 0.0), 0.0, 4).unwrap();
    let ch = chamfer_2d(&sq, 1.0).unwrap();
    assert!((signed_area_2d(&ch) - 98.0).abs() < 1e-6);

    // Offset outward miter: 10x10 -> 14x14 (area 196)
    let out_m = offset_2d(&sq, 2.0, JoinStyle2d::Miter, 6).unwrap();
    assert!((region_net_area(&out_m) - 196.0).abs() < 0.05);

    // Offset outward round: 10x10 + 4*2*10 + pi*4 = 180 + 4*pi
    let out_r = offset_2d(&sq, 2.0, JoinStyle2d::Round, 16).unwrap();
    let expected_r = 180.0 + 4.0 * PI;
    assert!(
        (region_net_area(&out_r) - expected_r).abs() < 0.15,
        "got {} expected {}",
        region_net_area(&out_r),
        expected_r
    );

    // Offset inward miter: 10x10 by -2 -> 6x6 (area 36)
    let in_m = offset_2d(&sq, -2.0, JoinStyle2d::Miter, 6).unwrap();
    assert!((region_net_area(&in_m) - 36.0).abs() < 0.05);

    // Over-inward offset collapses cleanly to error
    assert!(offset_2d(&sq, -6.0, JoinStyle2d::Miter, 6).is_err());
}

#[test]
fn test_sketch2d_booleans_and_extrude_region() {
    // 1. Difference creating a hole
    let plate = rect_2d(20.0, 12.0, (0.0, 0.0), 0.0, 4).unwrap();
    let hole = circle_2d(3.0, (0.0, 0.0), 48).unwrap();
    let with_hole = boolean_2d(std::slice::from_ref(&plate), &[hole], BoolOp2d::Difference).unwrap();
    assert_eq!(with_hole.len(), 2, "expected outer + 1 hole");
    let expected_area = 240.0 - PI * 9.0;
    assert!(
        (region_net_area(&with_hole) - expected_area).abs() < 0.1,
        "area={} expected={expected_area}",
        region_net_area(&with_hole)
    );
    let m_hole = extrude_region_2d(&with_hole, 0.0, 4.0, 1).unwrap();
    let inv = MeshInvariants::compute(&m_hole);
    assert!(is_wt(&inv), "inv={inv:?}");
    assert!(
        (inv.signed_volume.abs() - expected_area * 4.0).abs() < 0.5,
        "vol={} expected={}",
        inv.signed_volume.abs(),
        expected_area * 4.0
    );

    // 2. Difference splitting rectangle into 2 disjoint islands
    let bar = rect_2d(4.0, 20.0, (0.0, 0.0), 0.0, 4).unwrap();
    let split = boolean_2d(&[plate], &[bar], BoolOp2d::Difference).unwrap();
    assert_eq!(split.len(), 2, "expected 2 disjoint islands");
    assert!((region_net_area(&split) - (240.0 - 48.0)).abs() < 1e-4);
    let m_split = extrude_region_2d(&split, 0.0, 3.0, 2).unwrap();
    let inv_s = MeshInvariants::compute(&m_split);
    assert!(is_wt(&inv_s), "inv_s={inv_s:?}");
    assert_eq!(inv_s.components, 2);
    assert!((inv_s.signed_volume.abs() - 192.0 * 3.0).abs() < 0.1);

    // 3. Union with coincident shared edge
    let left = rect_2d(4.0, 4.0, (-2.0, 0.0), 0.0, 4).unwrap();
    let right = rect_2d(4.0, 4.0, (2.0, 0.0), 0.0, 4).unwrap();
    let merged = boolean_2d(&[left], &[right], BoolOp2d::Union).unwrap();
    assert_eq!(merged.len(), 1);
    assert!((region_net_area(&merged) - 32.0).abs() < 1e-5);

    // 4. Intersection of two overlapping squares
    let a = rect_2d(6.0, 6.0, (-1.0, 0.0), 0.0, 4).unwrap();
    let b = rect_2d(6.0, 6.0, (1.0, 0.0), 0.0, 4).unwrap();
    let inter = boolean_2d(&[a], &[b], BoolOp2d::Intersection).unwrap();
    assert_eq!(inter.len(), 1);
    assert!((region_net_area(&inter) - 24.0).abs() < 1e-5);
}

#[test]
fn fuzz_sketch2d_booleans_and_extrusion_watertight() {
    let mut rng = XorShift64(0x5C01_7A2D_CAFE_BEEF);
    for seed in 0..30 {
        let w = rng.f64_range(12.0, 30.0);
        let h = rng.f64_range(10.0, 25.0);
        let r = rng.f64_range(0.0, 2.5);
        let outer = rect_2d(w, h, (0.0, 0.0), r, 6).unwrap();

        let dx = rng.f64_range(-3.0, 3.0);
        let dy = rng.f64_range(-3.0, 3.0);
        let tool = match seed % 3 {
            0 => circle_2d(rng.f64_range(1.5, 3.5), (dx, dy), 20).unwrap(),
            1 => slot_2d(
                rng.f64_range(5.0, 9.0),
                rng.f64_range(1.5, 3.0),
                (dx, dy),
                10,
            )
            .unwrap(),
            _ => regpoly_2d(5 + (seed % 4), rng.f64_range(1.5, 3.5), (dx, dy), 15.0).unwrap(),
        };
        let op = if seed % 4 == 0 {
            BoolOp2d::Union
        } else {
            BoolOp2d::Difference
        };
        let region = boolean_2d(&[outer], &[tool], op)
            .unwrap_or_else(|e| panic!("seed {seed} boolean_2d failed: {e}"));
        let mesh = extrude_region_2d(&region, 0.0, 3.0, seed as u32 + 1)
            .unwrap_or_else(|e| panic!("seed {seed} extrude_region_2d failed: {e}"));
        let inv = MeshInvariants::compute(&mesh);
        assert!(
            is_wt(&inv) && inv.signed_volume.abs() > 1.0,
            "seed {seed} not watertight: {inv:?}"
        );
    }
}

// =========================================================================
// 2. Kinematic Sweeps (swing_clearance / slide_clearance) & Connectivity
// =========================================================================

#[test]
fn test_swing_and_slide_clearance_and_connectivity() {
    // Arm along +X from x=0..4, pivoting around origin (0,0,0) around Z from 0..90 deg.
    let mut arm = make_box(4.0, 0.5, 0.5, 1);
    arm.translate(Vec3::new(2.0, 0.0, 0.0));

    // Obstacle far away at (0, 6, 0): clear through 90 deg
    let mut far_post = make_box(1.0, 1.0, 2.0, 2);
    far_post.translate(Vec3::new(0.0, 6.0, 0.0));
    let rep_clear = swing_clearance(&arm, &far_post, Vec3::ZERO, Vec3::Z, 90.0, 24, 2.0).unwrap();
    assert!(!rep_clear.colliding, "expected clear: {rep_clear:?}");
    assert!(rep_clear.min_clearance > 1.0);

    // Obstacle at (2, 2, 0) (at ~45 degrees, radius 2.83 < 4.0): collides mid-swing!
    let mut mid_post = make_box(0.8, 0.8, 2.0, 3);
    mid_post.translate(Vec3::new(2.0, 2.0, 0.0));
    let rep_hit = swing_clearance(&arm, &mid_post, Vec3::ZERO, Vec3::Z, 90.0, 24, 0.0).unwrap();
    assert!(
        rep_hit.colliding,
        "expected mid-swing collision: {rep_hit:?}"
    );
    assert!(rep_hit.min_clearance < 0.0);
    assert!(
        rep_hit.worst_param > 15.0 && rep_hit.worst_param < 75.0,
        "worst_param={}",
        rep_hit.worst_param
    );

    // Slide test: box sliding +X by 5.0
    let drawer = make_box(2.0, 2.0, 1.0, 4);
    let mut stop_far = make_box(1.0, 2.0, 1.0, 5);
    stop_far.translate(Vec3::new(7.0, 0.0, 0.0)); // min.x=6.5; drawer max.x at t=5 is 6.0 -> gap 0.5
    let s_ok = slide_clearance(&drawer, &stop_far, Vec3::X, 5.0, 20, 0.0).unwrap();
    assert!(!s_ok.colliding);
    assert!((s_ok.min_clearance - 0.5).abs() < 1e-4);

    // Overtravel tol=1.0 pushes drawer to t=6.0 -> max.x=7.0 > 6.5 -> collision caught!
    let s_over = slide_clearance(&drawer, &stop_far, Vec3::X, 5.0, 20, 1.0).unwrap();
    assert!(s_over.colliding, "overtravel tolerance should detect hit");

    // Assembly connectivity
    let base = make_box(4.0, 4.0, 1.0, 6);
    let mut mid = make_box(2.0, 2.0, 1.0, 7);
    mid.translate(Vec3::new(0.0, 0.0, 1.0)); // flush on base
    let mut cap = make_box(1.0, 1.0, 1.0, 8);
    cap.translate(Vec3::new(0.0, 0.0, 2.0)); // flush on mid
    let mut floater = make_box(1.0, 1.0, 1.0, 9);
    floater.translate(Vec3::new(0.0, 0.0, 5.0)); // floating

    assert_eq!(
        is_assembly_connected(&[("base", &base), ("mid", &mid), ("cap", &cap)], None),
        (true, 1)
    );
    assert_eq!(
        is_assembly_connected(
            &[("base", &base), ("mid", &mid), ("floater", &floater)],
            None
        ),
        (false, 2)
    );
}

// =========================================================================
// 3. True Smooth SDF Blending ("Fillet Any Boolean")
// =========================================================================

#[test]
fn test_smooth_boolean_union_cut_intersect_and_materials() {
    let mut a = make_box(2.0, 2.0, 2.0, 1);
    let m_red = Material {
        name: "red".into(),
        color: [0.9, 0.2, 0.2, 1.0],
        ..Material::default()
    };
    let rid = a.add_material(m_red);
    for f in &mut a.faces {
        f.mat_id = rid;
    }

    let mut b = make_cylinder(0.6, 3.6, 24, 2);
    let m_blue = Material {
        name: "blue".into(),
        color: [0.2, 0.4, 0.9, 1.0],
        ..Material::default()
    };
    let bid = b.add_material(m_blue);
    for f in &mut b.faces {
        f.mat_id = bid;
    }

    let sharp = boolean_op(&a, &b, BoolOp::Union, None, 3).unwrap();
    let sharp_vol = MeshInvariants::compute(&sharp).signed_volume.abs();

    let smooth_u = smooth_boolean(&a, &b, SmoothBoolOp::Union, 0.35, 0.0, 4).unwrap();
    let inv_u = MeshInvariants::compute(&smooth_u);
    assert!(is_wt(&inv_u), "smooth union not watertight: {inv_u:?}");
    assert!(
        inv_u.signed_volume.abs() > sharp_vol,
        "smooth union fillet should add material ({} vs sharp {})",
        inv_u.signed_volume.abs(),
        sharp_vol
    );
    assert!(
        smooth_u.materials.len() >= 2,
        "expected both materials preserved, got {:?}",
        smooth_u.materials
    );

    let smooth_c = smooth_boolean(&a, &b, SmoothBoolOp::Difference, 0.2, 0.0, 5).unwrap();
    let inv_c = MeshInvariants::compute(&smooth_c);
    assert!(is_wt(&inv_c), "smooth cut not watertight: {inv_c:?}");
    assert!(inv_c.signed_volume.abs() > 1.0 && inv_c.signed_volume.abs() < 8.0);

    let s1 = make_sphere(1.2, 24, 16, 6);
    let mut s2 = make_sphere(1.2, 24, 16, 7);
    s2.translate(Vec3::new(0.8, 0.0, 0.0));
    let smooth_i = smooth_boolean(&s1, &s2, SmoothBoolOp::Intersection, 0.2, 0.0, 8).unwrap();
    let inv_i = MeshInvariants::compute(&smooth_i);
    assert!(is_wt(&inv_i), "smooth intersect not watertight: {inv_i:?}");
    assert!(inv_i.signed_volume.abs() > 0.5);
}

#[test]
fn fuzz_smooth_boolean_always_watertight() {
    let mut rng = XorShift64(0x5DF0_B1E4_D00D_1234);
    for seed in 0..10 {
        let a = make_box(
            rng.f64_range(1.6, 2.6),
            rng.f64_range(1.6, 2.6),
            rng.f64_range(1.6, 2.6),
            seed * 3 + 1,
        );
        let mut b = if seed % 2 == 0 {
            make_cylinder(rng.f64_range(0.45, 0.8), 3.4, 20, seed * 3 + 2)
        } else {
            make_sphere(rng.f64_range(0.8, 1.2), 20, 12, seed * 3 + 2)
        };
        b.translate(Vec3::new(
            rng.f64_range(-0.35, 0.35),
            rng.f64_range(-0.35, 0.35),
            rng.f64_range(-0.2, 0.2),
        ));
        let op = match seed % 3 {
            0 => SmoothBoolOp::Union,
            1 => SmoothBoolOp::Difference,
            _ => SmoothBoolOp::Intersection,
        };
        let r = rng.f64_range(0.1, 0.3);
        let out = smooth_boolean(&a, &b, op, r, 0.0, seed * 3 + 3)
            .unwrap_or_else(|e| panic!("seed {seed} smooth_boolean failed: {e}"));
        let inv = MeshInvariants::compute(&out);
        assert!(
            is_wt(&inv) && inv.signed_volume.abs() > 0.05,
            "seed {seed} ({op:?}) not watertight: {inv:?}"
        );
    }
}

// =========================================================================
// 4. Standalone Topology-Preserving Mesh Healing (`repair_mesh`)
// =========================================================================

#[test]
fn test_repair_mesh_heals_holes_unwelded_winding_degenerate_and_nonmanifold() {
    // A. Missing face hole in a box -> healed to watertight with exact volume 8.0
    let mut open_box = make_box(2.0, 2.0, 2.0, 1);
    open_box.faces.pop();
    assert!(!is_wt(&MeshInvariants::compute(&open_box)));
    let (healed, rep) = repair_mesh(&open_box, &RepairOptions::default());
    assert!(rep.watertight_after, "rep={rep:?}");
    assert_eq!(rep.holes_filled, 1);
    let inv = MeshInvariants::compute(&healed);
    assert!(is_wt(&inv));
    assert!((inv.signed_volume.abs() - 8.0).abs() < 1e-6);

    // B. Un-welded STL triangle soup (each tri has private vertices) + flipped faces + duplicate face
    let clean = make_box(2.0, 2.0, 2.0, 2);
    let mut soup = PolyMesh::new();
    for fi in 0..clean.faces.len() {
        for [a, b, c] in clean.triangulate_face(fi) {
            let i0 = soup.add_vert(clean.verts[a]);
            let i1 = soup.add_vert(clean.verts[b]);
            let i2 = soup.add_vert(clean.verts[c]);
            // Intentionally flip half the triangles and invert the whole shell
            if fi % 2 == 0 {
                soup.add_face(smallvec![i0, i2, i1], 2, None);
            } else {
                soup.add_face(smallvec![i0, i1, i2], 2, None);
            }
        }
    }
    // Add a degenerate zero-area face and a duplicate face
    let d0 = soup.add_vert(Vec3::ZERO);
    soup.add_face(smallvec![d0, d0, d0], 2, None);
    let dup_verts = soup.faces[0].verts.clone();
    soup.add_face(dup_verts, 2, None);

    let (healed_soup, rep_soup) = repair_mesh(&soup, &RepairOptions::default());
    assert!(rep_soup.watertight_after, "rep_soup={rep_soup:?}");
    assert_eq!(healed_soup.verts.len(), 8, "sharp CAD corners preserved");
    assert!(rep_soup.welded_verts > 0);
    assert!(rep_soup.removed_degenerate_faces >= 1);
    assert!(rep_soup.removed_duplicate_faces >= 1);
    assert!(rep_soup.flipped_faces > 0);
    let inv_s = MeshInvariants::compute(&healed_soup);
    assert!(is_wt(&inv_s));
    assert!(inv_s.signed_volume > 7.99 && inv_s.signed_volume < 8.01);

    // C. Non-manifold extra fin face attached to a box edge -> pruned cleanly
    let mut fin_box = make_box(2.0, 2.0, 2.0, 3);
    let tip = fin_box.add_vert(Vec3::new(3.0, 0.0, 0.0));
    let v0 = fin_box.faces[0].verts[0];
    let v1 = fin_box.faces[0].verts[1];
    fin_box.add_face(smallvec![v0, v1, tip], 3, None);
    assert!(MeshInvariants::compute(&fin_box).non_manifold_edges > 0);
    let (healed_fin, rep_fin) = repair_mesh(&fin_box, &RepairOptions::default());
    assert!(rep_fin.watertight_after, "rep_fin={rep_fin:?}");
    assert!(rep_fin.pruned_non_manifold_faces >= 1);
    assert!(is_wt(&MeshInvariants::compute(&healed_fin)));

    // D. T-junction crack: a box where one face is split into 2 quads with an extra midpoint vertex
    // on a shared edge while the neighbor face doesn't contain that midpoint.
    let mut tj = PolyMesh::new();
    // 8 corners of [-1,1]^3
    let c = [
        tj.add_vert(Vec3::new(-1.0, -1.0, -1.0)), // 0
        tj.add_vert(Vec3::new(1.0, -1.0, -1.0)),  // 1
        tj.add_vert(Vec3::new(1.0, 1.0, -1.0)),   // 2
        tj.add_vert(Vec3::new(-1.0, 1.0, -1.0)),  // 3
        tj.add_vert(Vec3::new(-1.0, -1.0, 1.0)),  // 4
        tj.add_vert(Vec3::new(1.0, -1.0, 1.0)),   // 5
        tj.add_vert(Vec3::new(1.0, 1.0, 1.0)),    // 6
        tj.add_vert(Vec3::new(-1.0, 1.0, 1.0)),   // 7
    ];
    let mid_top_front = tj.add_vert(Vec3::new(0.0, -1.0, 1.0)); // T-junction on edge (4,5)!
    let mid_top_back = tj.add_vert(Vec3::new(0.0, 1.0, 1.0)); // T-junction on edge (6,7)!
                                                              // Bottom, front, right, back, left (using original 4 corners, NO midpoints!)
    tj.add_face(smallvec![c[0], c[3], c[2], c[1]], 4, None);
    tj.add_face(smallvec![c[0], c[1], c[5], c[4]], 4, None);
    tj.add_face(smallvec![c[1], c[2], c[6], c[5]], 4, None);
    tj.add_face(smallvec![c[2], c[3], c[7], c[6]], 4, None);
    tj.add_face(smallvec![c[3], c[0], c[4], c[7]], 4, None);
    // Top split into left & right halves introducing T-junctions on front and back top edges
    tj.add_face(smallvec![c[4], mid_top_front, mid_top_back, c[7]], 4, None);
    tj.add_face(smallvec![mid_top_front, c[5], c[6], mid_top_back], 4, None);
    assert!(MeshInvariants::compute(&tj).boundary_edges > 0);
    let (healed_tj, rep_tj) = repair_mesh(&tj, &RepairOptions::default());
    assert!(rep_tj.watertight_after, "rep_tj={rep_tj:?}");
    assert!(rep_tj.split_t_junctions >= 2);
    assert!(is_wt(&MeshInvariants::compute(&healed_tj)));
}

#[test]
fn test_convert_with_repair_flag_heals_open_obj() {
    // Open box (missing top face) in OBJ format
    let open_obj = b"\
v -1 -1 -1
v  1 -1 -1
v  1  1 -1
v -1  1 -1
v -1 -1  1
v  1 -1  1
v  1  1  1
v -1  1  1
f 1 4 3 2
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
";
    let mut opts_raw = ConvertOptions::new();
    let (_, rep_raw) = convert_bytes(open_obj, Format::Obj, Format::Glb, &opts_raw).unwrap();
    assert!(!rep_raw.watertight, "raw open obj should be non-watertight");

    opts_raw.repair = true;
    let (_, rep_fixed) = convert_bytes(open_obj, Format::Obj, Format::Glb, &opts_raw).unwrap();
    assert!(
        rep_fixed.watertight && rep_fixed.boundary_edges == 0 && rep_fixed.non_manifold_edges == 0,
        "repaired conversion should be watertight: {rep_fixed:?}"
    );
}
