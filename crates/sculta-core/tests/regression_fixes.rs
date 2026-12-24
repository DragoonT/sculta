use sculta_core::boolean::has_overlapping_components;
use sculta_core::export::{write_glb_bytes, write_scene_glb_bytes};
use sculta_core::import::read_glb_bytes;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh, Texture};
use sculta_core::primitives::{make_box, make_cylinder};
use sculta_core::render::{render_blueprint_svg_string, render_quad_png_bytes, render_view_png_bytes};
use sculta_core::uv::unwrap_lscm;
use std::sync::Arc;
use std::time::Instant;

fn parse_glb(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte json len")) as usize;
    let json: serde_json::Value =
        serde_json::from_slice(&bytes[20..20 + json_len]).expect("valid glb json");
    let bin_hdr = 20 + json_len;
    let bin_len =
        u32::from_le_bytes(bytes[bin_hdr..bin_hdr + 4].try_into().expect("4-byte bin len"))
            as usize;
    let bin = &bytes[bin_hdr + 8..bin_hdr + 8 + bin_len];
    (json, bin)
}

#[test]
fn flat_normals_follow_mixed_face_offsets_and_repair_late_degeneracy() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = None;
    mesh.verts = vec![
        Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::X + Vec3::Z,
        Vec3::new(2.0, 0.0, 0.5), Vec3::new(0.5, 0.0, 0.0),
    ];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.add_face(vec![0, 3, 4, 1], 2, None);
    mesh.add_face(vec![0, 1, 5, 4, 3], 3, None);
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 3, 7, 12]);
    assert_eq!(&normals[..3], &[Vec3::Z; 3]);
    assert_eq!(&normals[3..7], &[Vec3::Y; 4]);
    assert_eq!(&normals[7..], &[-Vec3::Y; 5]);

    // The final face has no normal, even though every preceding face was valid.
    mesh.add_face(vec![1, 6, 0], 4, None);
    let (repaired, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 3, 7, 12, 15]);
    assert_eq!(&repaired[..12], normals.as_slice());
    assert!(repaired[12..].iter().all(|n| n.z > 0.0 && (n.len() - 1.0).abs() < 1e-12));
}

#[test]
fn corner_normals_stay_in_face_order_across_group_cache_evictions() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = Some(1.0);
    mesh.weighted_normals = true;
    mesh.verts = vec![Vec3::ZERO, Vec3::X];
    for i in 0..6 {
        let angle = std::f64::consts::TAU * i as f64 / 6.0;
        mesh.verts.push(Vec3::new(0.0, angle.cos(), angle.sin()));
    }
    // The first group recurs after one other group and again after five.
    // Its shared corners also move within the triangle.
    for (i, group) in [0, 1, 0, 2, 3, 4, 5, 0].into_iter().enumerate() {
        let mut indices = [0, 1, group + 2];
        indices.rotate_left(i % 3);
        mesh.add_face(indices.to_vec(), 1, None);
    }
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    for fi in 0..mesh.faces.len() {
        for &n in &normals[offsets[fi]..offsets[fi + 1]] {
            assert!((n - mesh.face_normal(fi)).len() < 1e-12);
        }
    }
    assert_eq!(normals[0], normals[offsets[2] + 1]);
    assert_eq!(normals[0], normals[offsets[7] + 2]);
}

#[test]
fn identical_smoothing_masks_keep_distinct_fallbacks_when_normals_cancel() {
    let mut mesh = PolyMesh::new();
    mesh.smooth_angle_deg = Some(180.0);
    mesh.weighted_normals = true;
    mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.add_face(vec![0, 2, 1], 2, None);
    let (normals, _) = mesh.compute_corner_normals_flat();
    assert_eq!(&normals[..3], &[Vec3::Z; 3]);
    assert_eq!(&normals[3..], &[-Vec3::Z; 3]);
}

#[test]
fn short_faces_keep_fallback_normals_for_missing_vertices() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![Vec3::ZERO, Vec3::Y, Vec3::Z];
    mesh.add_face(vec![0, 1, 2], 1, None);
    mesh.faces.push(sculta_core::Face::new(vec![0, usize::MAX], 2, 0));
    mesh.faces.push(sculta_core::Face::new(vec![99], 3, 0));
    for weighted in [true, false] {
        mesh.weighted_normals = weighted;
        for angle in [None, Some(35.0)] {
            mesh.smooth_angle_deg = angle;
            let (normals, offsets) = mesh.compute_corner_normals_flat();
            assert_eq!(offsets, [0, 3, 5, 6]);
            assert_eq!(&normals[3..], &[Vec3::X, Vec3::X, Vec3::Z]);
        }
    }
}

#[test]
fn weighted_corner_normals_distinguish_edges_from_polygon_diagonals() {
    let normals = |second: usize, tag: Option<&str>| {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::X + Vec3::Y,
            Vec3::Y,
            Vec3::new(-1.0, 0.0, 0.0005),
        ];
        // The slight tilt keeps both faces within the coplanar threshold.
        mesh.add_face(smallvec::smallvec![0, second, 4], 1, tag);
        mesh.add_face(smallvec::smallvec![0, 1, 2, 3], 2, None);
        let (normals, offsets) = mesh.compute_corner_normals_flat();
        assert_eq!(offsets, [0, 3, 7]);
        normals
    };

    // Vertex 1 belongs only to the quad. Its normal should tilt only when
    // the triangle shares the closing edge and has the same bevel status.
    let edge = normals(3, None);
    assert!(edge[4].x > 1e-5);
    assert_eq!(edge[0], edge[3]);
    assert_eq!(edge[1], edge[6]);
    assert_eq!(normals(2, None)[4], Vec3::Z);
    assert_eq!(normals(3, Some("bevel"))[4], Vec3::Z);
}

#[test]
fn coplanar_groups_compare_each_triangle_to_the_original_seed() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::new(-1.0, 0.0, 0.001),
        Vec3::new(0.0, -1.0, 0.0013),
    ];
    // Each successive tilt is below the threshold, but the last face is
    // outside the first face's tolerance. Interleave a degenerate face.
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 2, 2], 2, None);
    mesh.add_face(smallvec::smallvec![2, 3, 0], 3, None);
    mesh.add_face(smallvec::smallvec![3, 4, 0], 4, None);
    let normals = mesh.compute_corner_normals();
    // Vertices 1 and 4 each see just their own group.
    assert!((normals[0][1].x - 0.0005).abs() < 1e-9);
    assert_eq!(normals[0][1].y, 0.0);
    assert!(normals[3][1].y > 0.001);
    assert!(normals[1].iter().all(|n| n.is_finite()));
}

#[test]
fn weighted_quad_shares_coordinates_without_changing_normal_or_area() {
    let mut mesh = PolyMesh::new();
    let origin = Vec3::new(1e6, -2e6, 3e6);
    mesh.verts = vec![
        origin,
        origin + Vec3::X,
        origin + Vec3::new(1.5, 2.0, 0.5),
        origin + Vec3::Y,
        origin + Vec3::Z,
    ];
    mesh.add_face(smallvec::smallvec![0, 1, 2, 3], 1, None);
    mesh.add_face(smallvec::smallvec![1, 0, 4], 2, None);
    mesh.smooth_angle_deg = Some(180.0);
    mesh.weighted_normals = true;
    // Both angles at the shared origin are right angles, so only area
    // affects the relative weights of the nonplanar quad and triangle.
    let expected = (mesh.face_normal(0) * mesh.face_area(0)
        + mesh.face_normal(1) * mesh.face_area(1))
        .normalized();
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    assert_eq!(offsets, [0, 4, 7]);
    for i in [0, 5] {
        assert!((normals[i] - expected).len() < 1e-12);
    }
}

#[test]
fn degenerate_corner_fallback_keeps_area_weights_in_all_shading_modes() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::Y,
        Vec3::Z * 2.0,
        Vec3::X * 2.0,
        Vec3::X * 3.0,
    ];
    // The two right angles at the origin face +Z and +Y with areas 0.5 and 2.
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 3, 4], 2, None);
    mesh.add_face(smallvec::smallvec![0, 4, 5], 3, None); // collinear
    let area_normal = (Vec3::Z + Vec3::Y * 4.0).normalized();
    for weighted in [true, false] {
        mesh.weighted_normals = weighted;
        for smooth in [None, Some(100.0)] {
            mesh.smooth_angle_deg = smooth;
            let (normals, offsets) = mesh.compute_corner_normals_flat();
            assert_eq!(offsets, [0, 3, 6, 9]);
            assert!((normals[6] - area_normal).len() < 1e-12);
            let expected = match smooth {
                None => Vec3::Z,
                Some(_) if weighted => area_normal,
                Some(_) => (Vec3::Y + Vec3::Z).normalized(),
            };
            assert!((normals[0] - expected).len() < 1e-12);
        }
    }
}

#[test]
fn corner_weights_stay_aligned_across_degenerate_faces() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![
        Vec3::ZERO,
        Vec3::X,
        Vec3::X + Vec3::Y,
        Vec3::Z,
        Vec3::X + Vec3::Z,
        Vec3::X * 0.5,
        Vec3::Y,
    ];
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 5, 1], 2, None); // collinear
    mesh.add_face(smallvec::smallvec![1, 0, 3, 4], 3, None);
    mesh.add_face(smallvec::smallvec![0, 3, 6], 4, None);
    mesh.smooth_angle_deg = Some(100.0);

    // The origin sees 45° of +Z, 90° of +Y and 90° of -X.
    // The quad has twice the area of either triangle.
    for weighted in [false, true] {
        mesh.weighted_normals = weighted;
        let (normals, offsets) = mesh.compute_corner_normals_flat();
        assert_eq!(offsets, [0, 3, 6, 10, 13]);
        let y = if weighted { 4.0 } else { 2.0 };
        let origin = Vec3::new(-2.0, y, 1.0).normalized();
        for i in [0, 7, 10] {
            assert!((normals[i] - origin).len() < 1e-12);
        }
        let right = Vec3::new(0.0, y, 2.0).normalized();
        for i in [1, 6] {
            assert!((normals[i] - right).len() < 1e-12);
        }
    }

    mesh.smooth_angle_deg = None;
    let (flat, _) = mesh.compute_corner_normals_flat();
    assert_eq!(flat[0], Vec3::Z);
    assert_eq!(flat[7], Vec3::Y);
    assert_eq!(flat[10], -Vec3::X);
    assert!(flat[3..6].iter().all(|n| n.is_finite()));
}

#[test]
fn weighted_normals_keep_the_last_bit_of_a_full_fan() {
    for count in [64, 65] {
        let mut mesh = PolyMesh::new();
        mesh.add_vert(Vec3::ZERO);
        // The triangles share only the center, keeping their area groups
        // separate. Only the final triangle tilts.
        for i in 1..=count {
            let z = if i == count { 0.25 } else { 0.0 };
            let a = mesh.add_vert(Vec3::X);
            let b = mesh.add_vert(Vec3::new(0.0, 1.0, z));
            mesh.add_face(smallvec::smallvec![0, a, b], 1, None);
        }
        let (normals, _) = mesh.compute_corner_normals_flat();
        assert!(normals[0].y < 0.0);

        // A disconnected bevel forces the general mask path without
        // changing any of the original faces' contributions.
        let start = mesh.verts.len();
        mesh.verts.extend([Vec3::X, Vec3::Y, Vec3::Z]);
        mesh.add_face(smallvec::smallvec![start, start + 1, start + 2], 2, Some("bevel"));
        let (general, _) = mesh.compute_corner_normals_flat();
        assert_eq!(normals, general[..normals.len()]);
    }
}

#[test]
fn weighted_normals_apply_primary_face_across_mask_boundaries() {
    let mut mesh = PolyMesh::new();
    mesh.add_vert(Vec3::ZERO);
    for y in -64..=0 {
        mesh.add_vert(Vec3::new(1.0, f64::from(y), 0.0));
    }
    for i in 1..=64 {
        mesh.add_face(smallvec::smallvec![0, i, i + 1], 1, Some("bevel"));
    }
    // The only primary face at the center is the 65th incident triangle.
    let end = mesh.add_vert(Vec3::new(1.0, 1.0, 0.2));
    let primary = mesh.add_face(smallvec::smallvec![0, end - 1, end], 2, None);
    let expected = mesh.face_normal(primary);
    let (normals, offsets) = mesh.compute_corner_normals_flat();
    for &start in &offsets[..mesh.faces.len()] {
        assert!((normals[start] - expected).len() < 1e-12);
    }
    // The outer tip sees only bevel faces.
    assert_eq!(normals[1], Vec3::Z);
}

#[test]
fn test_zero_length_normals_repaired_and_shifted_newell_accurate() {
    // Box far from origin with an intentional collinear stitch triangle attached
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.translate(Vec3::new(1000.0, -500.0, 250.0));
    let v0 = mesh.verts[0];
    let v1 = mesh.verts[1];
    let mid = (v0 + v1) * 0.5;
    let vm = mesh.add_vert(mid);
    // Collinear micro-sliver triangle (exact zero 3D area)
    mesh.add_face(smallvec::smallvec![0, vm, 1], 2, Some("sliver"));

    for smooth in [None, Some(38.0)] {
        let mut m = mesh.clone();
        m.smooth_angle_deg = smooth;
        m.weighted_normals = smooth.is_some();

        let cn = m.compute_corner_normals();
        for face_cn in &cn {
            for &n in face_cn {
                assert!(n.is_finite(), "non-finite corner normal");
                assert!(
                    (n.len() - 1.0).abs() < 1e-6,
                    "non-unit corner normal len={}",
                    n.len()
                );
            }
        }

        let glb = write_glb_bytes(&m, true).expect("glb export");
        let (json, bin) = parse_glb(&glb);
        let prims = json["meshes"][0]["primitives"].as_array().unwrap();
        for prim in prims {
            let nrm_acc_i = prim["attributes"]["NORMAL"].as_u64().unwrap() as usize;
            let nrm_acc = &json["accessors"][nrm_acc_i];
            let bv = &json["bufferViews"][nrm_acc["bufferView"].as_u64().unwrap() as usize];
            let off = bv["byteOffset"].as_u64().unwrap() as usize;
            let cnt = nrm_acc["count"].as_u64().unwrap() as usize;
            for i in 0..cnt {
                let o = off + i * 12;
                let nx = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
                let ny = f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap());
                let nz = f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap());
                let l2 = (nx as f64).powi(2) + (ny as f64).powi(2) + (nz as f64).powi(2);
                assert!(
                    (l2 - 1.0).abs() < 1e-4,
                    "GLB normal #{i} non-unit: [{nx},{ny},{nz}] len^2={l2}"
                );
            }
        }
    }
}

#[test]
fn glb_welds_repeated_corners_but_preserves_seams() {
    let vertex_count = |mesh: &PolyMesh| {
        let bytes = write_glb_bytes(mesh, true).expect("GLB");
        let (json, _) = parse_glb(&bytes);
        let pos = &json["meshes"][0]["primitives"][0]["attributes"]["POSITION"];
        json["accessors"][pos.as_u64().unwrap() as usize]["count"].as_u64().unwrap()
    };
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    mesh.add_face(smallvec::smallvec![0, 1, 2], 1, None);
    mesh.add_face(smallvec::smallvec![0, 1, 2], 2, None);
    assert_eq!(vertex_count(&mesh), 3);

    mesh.faces[1].verts.reverse();
    assert_eq!(vertex_count(&mesh), 6);
    mesh.faces[1].verts.reverse();
    for f in &mut mesh.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    }
    mesh.faces[1].uvs[0][0] = 0.25;
    assert_eq!(vertex_count(&mesh), 4);
    for f in &mut mesh.faces {
        f.uvs.clear();
        f.colors = vec![[1.0; 4]; 3];
    }
    mesh.faces[1].colors[1][0] = 0.5;
    assert_eq!(vertex_count(&mesh), 4);
}

#[test]
fn test_glb_unconditional_welding_per_prim_compaction_and_u16_indices() {
    let mut a = make_cylinder(0.1, 1.0, 16, 1);
    a.assign_material(
        Material {
            name: "orange".into(),
            color: [0.92, 0.28, 0.08, 1.0],
            metallic: 0.2,
            roughness: 0.3,
            ..Default::default()
        },
        None,
    );
    let mut b = make_box(0.4, 0.4, 0.1, 2);
    b.translate(Vec3::new(0.0, 0.0, -0.55));
    b.assign_material(
        Material {
            name: "steel".into(),
            color: [0.58, 0.62, 0.67, 1.0],
            metallic: 0.85,
            roughness: 0.35,
            ..Default::default()
        },
        None,
    );
    // Explicitly test flat raw mesh (smooth_angle_deg = None, no UVs)
    a.smooth_angle_deg = None;
    a.weighted_normals = false;
    a.append_mesh(&b);
    assert!(a.smooth_angle_deg.is_none());

    let glb = write_glb_bytes(&a, true).expect("raw glb");
    let (json, _bin) = parse_glb(&glb);
    let prims = json["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(prims.len(), 2);

    // Distinct per-primitive vertex attribute accessors (no cross-material sharing)
    let pos0 = prims[0]["attributes"]["POSITION"].as_u64().unwrap();
    let pos1 = prims[1]["attributes"]["POSITION"].as_u64().unwrap();
    assert_ne!(pos0, pos1, "primitives must have compacted independent POSITION buffers");

    // Both primitives use u16 (5123) indices and weld vertices (< 3 * tris)
    for prim in prims {
        let idx_acc = &json["accessors"][prim["indices"].as_u64().unwrap() as usize];
        assert_eq!(idx_acc["componentType"].as_u64().unwrap(), 5123);
        let pos_cnt = json["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap();
        let idx_cnt = idx_acc["count"].as_u64().unwrap();
        assert!(pos_cnt < idx_cnt, "raw GLB vertices should be welded ({pos_cnt} vs {idx_cnt})");
    }

    // Scene GLB export also welds, compacts per-prim, and uses u16 indices
    let arc_a = Arc::new(a);
    let sglb = write_scene_glb_bytes(&[("prop", &arc_a, [0.0, 0.0, 0.0])], true).expect("scene glb");
    let (sjson, _) = parse_glb(&sglb);
    let sprims = sjson["meshes"][0]["primitives"].as_array().unwrap();
    assert_eq!(sprims.len(), 2);
    assert_ne!(
        sprims[0]["attributes"]["POSITION"],
        sprims[1]["attributes"]["POSITION"]
    );
    assert_eq!(
        sjson["accessors"][sprims[0]["indices"].as_u64().unwrap() as usize]["componentType"],
        5123
    );

    // Round-trip import succeeds with u16 indices and reconstructs 4-gon quads via `quad_tris`
    let rt = read_glb_bytes(&glb).expect("round-trip u16 glb");
    assert!(rt.faces.iter().any(|f| f.verts.len() == 4));
    assert_eq!(rt.triangulated().faces.len(), arc_a.triangulated().faces.len());
}

#[test]
fn test_uv_unwrap_deterministic_zero_inversions_and_elongated_packing() {
    // Build an 8m kinked tubular rail with stanchions (representative elongated prop)
    let pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-1.5, 0.0, 0.85),
        Vec3::new(1.5, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let bar = sculta_core::primitives::make_tube(&pts, 0.045, 16, false, 1).expect("tube");
    let mut post1 = make_cylinder(0.032, 0.85, 12, 2);
    post1.translate(Vec3::new(-3.4, 0.0, 0.445));
    let mut post2 = make_cylinder(0.032, 0.35, 12, 3);
    post2.translate(Vec3::new(3.4, 0.0, 0.195));
    let m1 = sculta_core::boolean::boolean_op(&bar, &post1, sculta_core::boolean::BoolOp::Union, None, 4)
        .expect("union 1");
    let base = sculta_core::boolean::boolean_op(&m1, &post2, sculta_core::boolean::BoolOp::Union, None, 5)
        .expect("union 2");

    let mut run1 = base.clone();
    let stats1 = unwrap_lscm(&mut run1, 45.0, 0.01).expect("unwrap run1");
    let mut run2 = base;
    let stats2 = unwrap_lscm(&mut run2, 45.0, 0.01).expect("unwrap run2");

    assert_eq!(stats1.charts, stats2.charts, "chart count must be deterministic");
    assert!((stats1.utilization - stats2.utilization).abs() < 1e-12);
    assert_eq!(stats1.inverted_tris, 0, "expected zero inverted UV tris");
    // Longest single indivisible quad on the middle ramp is 3.04m while total surface area is ~2.53 m^2,
    // so the theoretical square-atlas ceiling is 2.53 / 3.04^2 = 27.4%.
    assert!(
        stats1.utilization >= 0.25,
        "expected >=25% atlas utilization (near 27.4% theoretical ceiling), got {:.1}%",
        stats1.utilization * 100.0
    );
    // Byte-identical GLB output across runs
    let g1 = write_glb_bytes(&run1, true).unwrap();
    let g2 = write_glb_bytes(&run2, true).unwrap();
    assert_eq!(g1, g2, "unwrapped GLB must be byte-identical across runs");

    // Multi-segment elongated rail with baseplates reaches >40% utilization
    let seg_pts = vec![
        Vec3::new(-4.0, 0.0, 0.85),
        Vec3::new(-2.5, 0.0, 0.85),
        Vec3::new(-1.0, 0.0, 0.85),
        Vec3::new(0.5, 0.0, 0.60),
        Vec3::new(2.0, 0.0, 0.35),
        Vec3::new(4.0, 0.0, 0.35),
    ];
    let mut seg_rail = sculta_core::primitives::make_tube(&seg_pts, 0.045, 16, false, 10).unwrap();
    for x in [-3.4, -1.5, 1.5, 3.4] {
        let mut plate = make_box(0.32, 0.42, 0.03, 11);
        plate.translate(Vec3::new(x, 0.0, 0.015));
        seg_rail.append_mesh(&plate);
    }
    let seg_stats = unwrap_lscm(&mut seg_rail, 45.0, 0.01).expect("unwrap seg_rail");
    assert_eq!(seg_stats.inverted_tris, 0);
    assert!(
        seg_stats.utilization >= 0.45,
        "expected >=45% utilization on segmented rail + plates, got {:.1}%",
        seg_stats.utilization * 100.0
    );
}

#[test]
fn test_renderer_per_view_tight_framing_on_elongated_prop() {
    // 20:1 aspect ratio beam (8.0m X, 0.4m Y, 0.4m Z)
    let beam = make_box(8.0, 0.4, 0.4, 1);
    let png = render_quad_png_bytes(&beam, 256).expect("quad png");
    assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut rendered: Vec<Vec<u8>> = Vec::new();
    for view in ["quad", "front", "back", "right", "left", "top", "iso"] {
        let bytes = render_view_png_bytes(&beam, 256, view).expect(view);
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(bytes.len() > 1500, "view '{view}' PNG too small ({} bytes)", bytes.len());
        rendered.push(bytes);
    }
    assert_ne!(rendered[1], rendered[3], "front and right views of 20:1 beam must differ");
    assert_ne!(rendered[1], rendered[6], "front and iso views of 20:1 beam must differ");
    let svg = render_blueprint_svg_string(&beam, "beam").expect("svg");
    assert!(svg.contains("8.000 m"));
    assert!(svg.contains("0.400 m"));
}

#[test]
fn test_sweep_and_prune_many_disjoint_shells_fast_and_accurate() {
    // 10 x 10 x 10 = 1,000 disjoint shells verified via sweep-and-prune broadphase.
    let mut grid = PolyMesh::new();
    let unit = make_box(0.5, 0.5, 0.5, 1);
    for ix in 0..10 {
        for iy in 0..10 {
            for iz in 0..10 {
                let mut c = unit.clone();
                c.translate(Vec3::new(ix as f64 * 1.0, iy as f64 * 1.0, iz as f64 * 1.0));
                grid.append_mesh(&c);
            }
        }
    }
    let t0 = Instant::now();
    let ov = has_overlapping_components(&grid);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!ov, "disjoint 1,000-shell grid must not report overlap");
    let max_ms = if cfg!(debug_assertions) { 2000.0 } else { 250.0 };
    assert!(
        elapsed_ms < max_ms,
        "1,000-shell overlap check took too long: {elapsed_ms:.2} ms (limit {max_ms:.0} ms)"
    );

    // Inject one overlapping shell into the grid -> must return true
    let mut collider = make_box(0.6, 0.6, 0.6, 2);
    collider.translate(Vec3::new(4.2, 4.2, 4.2));
    grid.append_mesh(&collider);
    assert!(
        has_overlapping_components(&grid),
        "injected overlapping shell must be detected"
    );

    // Valid negative-volume inner cavity inside an outer shell -> must return false
    let mut hollow = make_box(2.0, 2.0, 2.0, 3);
    let mut cavity = make_box(1.0, 1.0, 1.0, 4);
    cavity.flip_winding();
    hollow.append_mesh(&cavity);
    assert!(
        !has_overlapping_components(&hollow),
        "valid negative-volume inner cavity must not trigger overlap"
    );
}

#[test]
fn test_glb_omits_unused_texcoord0_and_welds_smooth_vertices_without_45deg_splits() {
    use sculta_core::primitives::{make_sphere, make_thread};
    use std::collections::HashSet;

    fn count_unique_pos_normal_pairs(mesh: &PolyMesh) -> usize {
        let cn = mesh.compute_corner_normals();
        let mut uniq: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            let raw_n = mesh.face_normal(fi);
            for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                let va = mesh.verts[f.verts[ca]];
                let vb = mesh.verts[f.verts[cb]];
                let vc = mesh.verts[f.verts[cc]];
                let tri_n = (vb - va).cross(vc - va).normalized();
                let fb = if tri_n.len_sq() > 1e-18 { tri_n } else { raw_n };
                for ci in [ca, cb, cc] {
                    let v = mesh.verts[f.verts[ci]];
                    let p = [v.x as f32, v.z as f32, (-v.y) as f32];
                    let raw = cn[fi][ci];
                    let n_raw = [raw.x as f32, raw.z as f32, (-raw.y) as f32];
                    let n = if n_raw.iter().all(|x| x.is_finite()) {
                        let l = ((n_raw[0] as f64).powi(2)
                            + (n_raw[1] as f64).powi(2)
                            + (n_raw[2] as f64).powi(2))
                        .sqrt();
                        if l > 1e-6 {
                            [(n_raw[0] as f64 / l) as f32, (n_raw[1] as f64 / l) as f32, (n_raw[2] as f64 / l) as f32]
                        } else {
                            [fb.x as f32, fb.z as f32, (-fb.y) as f32]
                        }
                    } else {
                        [fb.x as f32, fb.z as f32, (-fb.y) as f32]
                    };
                    uniq.insert((
                        [
                            (p[0] as f64 * 1e6).round() as i64,
                            (p[1] as f64 * 1e6).round() as i64,
                            (p[2] as f64 * 1e6).round() as i64,
                        ],
                        [
                            (n[0] as f64 * 1e4).round() as i64,
                            (n[1] as f64 * 1e4).round() as i64,
                            (n[2] as f64 * 1e4).round() as i64,
                        ],
                    ));
                }
            }
        }
        uniq.len()
    }

    // 1. Smooth sphere & smooth thread (crosses 45° normal octant boundaries repeatedly)
    let mut sphere = make_sphere(1.0, 32, 16, 1);
    sphere.smooth_angle_deg = Some(60.0);
    sphere.weighted_normals = true;

    let mut thread = make_thread(0.12, 0.25, 0.15, 6.0, 32, 2).unwrap();
    thread.smooth_angle_deg = Some(180.0);
    thread.weighted_normals = true;

    for (label, mesh) in [("sphere", &sphere), ("thread", &thread)] {
        let expected_verts = count_unique_pos_normal_pairs(mesh);
        let glb = write_glb_bytes(mesh, true).expect("glb export");
        let (json, _bin) = parse_glb(&glb);
        let prim = &json["meshes"][0]["primitives"][0];
        let attrs = prim["attributes"].as_object().unwrap();
        assert!(attrs.get("TEXCOORD_0").is_none(), "{label}: untextured GLB must omit TEXCOORD_0");
        assert!(attrs.contains_key("POSITION") && attrs.contains_key("NORMAL"));
        let pos_cnt = json["accessors"][attrs["POSITION"].as_u64().unwrap() as usize]["count"]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(
            pos_cnt, expected_verts,
            "{label}: UV-less GLB should weld strictly on (POSITION, NORMAL) ({pos_cnt} != {expected_verts})"
        );
        let rt = read_glb_bytes(&glb).expect("round-trip untextured glb");
        let expected_glb_faces: usize = mesh
            .faces
            .iter()
            .map(|f| if f.verts.len() <= 4 { 1 } else { f.verts.len() - 2 })
            .sum();
        assert_eq!(rt.faces.len(), expected_glb_faces);
        assert_eq!(rt.triangulated().faces.len(), mesh.triangulated().faces.len());
    }

    // 2. Scene GLB export also omits TEXCOORD_0 when untextured and preserves it when unwrapped
    let arc_sphere = Arc::new(sphere);
    let mut unwrapped_box = make_box(1.0, 1.0, 1.0, 3);
    unwrap_lscm(&mut unwrapped_box, 45.0, 0.01).expect("unwrap box");
    let arc_box = Arc::new(unwrapped_box);

    let sglb = write_scene_glb_bytes(
        &[("smooth_sphere", &arc_sphere, [0.0, 0.0, 0.0]), ("uv_box", &arc_box, [3.0, 0.0, 0.0])],
        true,
    )
    .expect("scene glb");
    let (sjson, _) = parse_glb(&sglb);
    let sphere_prim = &sjson["meshes"][0]["primitives"][0]["attributes"];
    let box_prim = &sjson["meshes"][1]["primitives"][0]["attributes"];
    assert!(sphere_prim.get("TEXCOORD_0").is_none(), "untextured scene mesh must omit TEXCOORD_0");
    assert!(box_prim.get("TEXCOORD_0").is_some(), "unwrapped scene mesh must keep TEXCOORD_0");

    // 3. Mixed partial-UV primitive group still emits a valid TEXCOORD_0 accessor matching POSITION count
    let mut mixed = make_box(1.0, 1.0, 1.0, 4);
    mixed.faces[0].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mglb = write_glb_bytes(&mixed, true).expect("mixed uv glb");
    let (mjson, _) = parse_glb(&mglb);
    let mattrs = &mjson["meshes"][0]["primitives"][0]["attributes"];
    let mpos = mjson["accessors"][mattrs["POSITION"].as_u64().unwrap() as usize]["count"].as_u64().unwrap();
    let muv = mjson["accessors"][mattrs["TEXCOORD_0"].as_u64().unwrap() as usize]["count"].as_u64().unwrap();
    assert_eq!(mpos, muv, "mixed-UV primitive TEXCOORD_0 count must match POSITION count");
}

/// Every (POSITION, TEXCOORD_0) pair of the first primitive, rounded so welding order does not matter.
fn position_uv_pairs(glb: &[u8]) -> Vec<[i64; 5]> {
    let (json, bin) = parse_glb(glb);
    let attrs = &json["meshes"][0]["primitives"][0]["attributes"];
    let read = |acc_i: &serde_json::Value, comps: usize| -> Vec<f32> {
        let acc = &json["accessors"][acc_i.as_u64().expect("accessor index") as usize];
        let bv = &json["bufferViews"][acc["bufferView"].as_u64().expect("bufferView") as usize];
        let off = (bv["byteOffset"].as_u64().unwrap_or(0) + acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
        let n = acc["count"].as_u64().expect("count") as usize * comps;
        (0..n)
            .map(|i| f32::from_le_bytes(bin[off + 4 * i..off + 4 * i + 4].try_into().expect("4-byte float")))
            .collect()
    };
    let pos = read(&attrs["POSITION"], 3);
    let uv = read(&attrs["TEXCOORD_0"], 2);
    let mut pairs: Vec<[i64; 5]> = pos
        .chunks_exact(3)
        .zip(uv.chunks_exact(2))
        .map(|(p, t)| [p[0], p[1], p[2], t[0], t[1]].map(|x| (x as f64 * 1e4).round() as i64))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

/// A GLB from a glTF JSON document and its binary chunk.
fn assemble_glb(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(json).expect("json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total).expect("GLB size").to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).expect("JSON size").to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).expect("BIN size").to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(bin);
    glb
}

#[test]
fn test_glb_import_keeps_texcoord0_through_a_round_trip() {
    // glTF 2.0 "Vertex Attributes": TEXCOORD_n is VEC2 float32, unorm8 or unorm16. An imported UV
    // layout is the artist's: it has to come back out unchanged, not be dropped or regenerated.
    let mut uv_box = make_box(1.0, 1.0, 1.0, 3);
    unwrap_lscm(&mut uv_box, 45.0, 0.01).expect("unwrap box");
    let glb = write_glb_bytes(&uv_box, true).expect("export unwrapped box");
    let imported = read_glb_bytes(&glb).expect("import unwrapped box");
    assert!(
        imported.faces.iter().all(|f| f.uvs.len() == f.verts.len()),
        "every imported face keeps one UV per corner"
    );
    let again = write_glb_bytes(&imported, true).expect("re-export imported box");
    let (json, _) = parse_glb(&again);
    assert!(
        json["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some(),
        "re-export writes TEXCOORD_0"
    );
    assert_eq!(position_uv_pairs(&glb), position_uv_pairs(&again), "UVs survive the round trip");

    // unorm16 texture coordinates (normalized UNSIGNED_SHORT) decode to value / 65535.
    let (mut json, bin) = parse_glb(&glb);
    let uv_acc_i = json["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"].as_u64().expect("uv accessor") as usize;
    let bin_bytes = bin.to_vec();
    let floats_acc = json["accessors"][uv_acc_i].clone();
    let bv = &json["bufferViews"][floats_acc["bufferView"].as_u64().expect("uv bufferView") as usize];
    let off = (bv["byteOffset"].as_u64().unwrap_or(0) + floats_acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
    let count = floats_acc["count"].as_u64().expect("uv count") as usize;
    let mut unorm = Vec::with_capacity(count * 4);
    for i in 0..count * 2 {
        let f = f32::from_le_bytes(bin_bytes[off + 4 * i..off + 4 * i + 4].try_into().expect("uv float"));
        unorm.extend_from_slice(&((f.clamp(0.0, 1.0) * 65535.0).round() as u16).to_le_bytes());
    }
    let mut new_bin = bin_bytes;
    let unorm_off = new_bin.len();
    new_bin.extend_from_slice(&unorm);
    while new_bin.len() % 4 != 0 {
        new_bin.push(0);
    }
    let bv_count = json["bufferViews"].as_array().expect("bufferViews").len();
    json["bufferViews"].as_array_mut().expect("bufferViews").push(serde_json::json!({
        "buffer": 0, "byteOffset": unorm_off, "byteLength": unorm.len()
    }));
    json["buffers"][0]["byteLength"] = serde_json::json!(new_bin.len());
    json["accessors"][uv_acc_i] = serde_json::json!({
        "bufferView": bv_count, "componentType": 5123, "normalized": true, "count": count, "type": "VEC2"
    });
    let unorm_glb = assemble_glb(&json, &new_bin);
    let from_unorm = read_glb_bytes(&unorm_glb).expect("import unorm16 UVs");
    let unorm_again = write_glb_bytes(&from_unorm, true).expect("re-export unorm16 import");
    let a = position_uv_pairs(&glb);
    let b = position_uv_pairs(&unorm_again);
    assert_eq!(a.len(), b.len(), "same welded vertices");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x[..3], y[..3], "same positions");
        assert!((x[3] - y[3]).abs() <= 1 && (x[4] - y[4]).abs() <= 1, "unorm16 UV within one step: {x:?} {y:?}");
    }

    // An accessor without a bufferView holds zeros or sparse data: the mesh loads, without UVs.
    json["accessors"][uv_acc_i].as_object_mut().expect("uv accessor object").remove("bufferView");
    let no_view = read_glb_bytes(&assemble_glb(&json, &new_bin)).expect("import UVs without a bufferView");
    assert!(no_view.faces.iter().all(|f| f.uvs.is_empty()), "no bufferView: no UVs, no error");
}

/// A 2x2 RGB PNG (red and blue columns).
const TINY_PNG: [u8; 73] = [
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xFD, 0xD4, 0x9A, 0x73, 0x00, 0x00, 0x00, 0x10, 0x49,
    0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0xF8, 0xCF, 0x00, 0x04, 0xFF, 0x19, 0x20, 0x14, 0x00, 0x1B, 0xF2, 0x03, 0xFD,
    0xD6, 0x96, 0xF2, 0x2B, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
];

/// The bytes of every image in a GLB, in `images` order.
fn glb_image_bytes(glb: &[u8]) -> Vec<Vec<u8>> {
    let (json, bin) = parse_glb(glb);
    json["images"]
        .as_array()
        .map(|imgs| {
            imgs.iter()
                .map(|img| {
                    let bv = &json["bufferViews"][img["bufferView"].as_u64().expect("image bufferView") as usize];
                    let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                    bin[off..off + bv["byteLength"].as_u64().expect("byteLength") as usize].to_vec()
                })
                .collect()
        })
        .unwrap_or_default()
}

/// An unwrapped box whose one material carries a PNG base-colour image (clamped, nearest) and a
/// JPEG emissive image (bytes are never decoded, so a JPEG header is enough).
fn textured_box() -> PolyMesh {
    let mut m = make_box(1.0, 1.0, 1.0, 1);
    unwrap_lscm(&mut m, 45.0, 0.01).expect("unwrap box");
    m.materials = vec![Material {
        name: "label".into(),
        color: [1.0; 4],
        emissive: [1.0; 3],
        base_color_tex: Some(Texture {
            name: "albedo".into(),
            mime: "image/png",
            data: Arc::from(&TINY_PNG[..]),
            sampler: [9728, 9728, 33071, 33071],
        }),
        emissive_tex: Some(Texture {
            name: String::new(),
            mime: "image/jpeg",
            data: Arc::from(&[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0xFF, 0xD9][..]),
            sampler: [0; 4],
        }),
        ..Default::default()
    }];
    for f in &mut m.faces {
        f.mat_id = 0;
    }
    m
}

#[test]
fn test_glb_round_trip_keeps_base_colour_and_emissive_images() {
    // glTF 2.0 "Images": PNG or JPEG bytes, which a round trip can copy without decoding them.
    let glb = write_glb_bytes(&textured_box(), true).expect("export textured box");
    let (json, _) = parse_glb(&glb);
    assert_eq!(json["images"].as_array().map(Vec::len), Some(2), "both images written: {}", json["images"]);
    assert_eq!(json["images"][0]["mimeType"], "image/png");
    assert_eq!(json["images"][0]["name"], "albedo");
    assert_eq!(json["images"][1]["mimeType"], "image/jpeg");
    assert_eq!(json["samplers"][0], serde_json::json!({"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}));
    assert_eq!(json["samplers"].as_array().map(Vec::len), Some(1), "an unset sampler stays unset (glTF defaults)");
    let mat = &json["materials"][0];
    let base = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().expect("baseColorTexture") as usize;
    let emis = mat["emissiveTexture"]["index"].as_u64().expect("emissiveTexture") as usize;
    assert_eq!(json["textures"][base], serde_json::json!({"source": 0, "sampler": 0}));
    assert_eq!(json["textures"][emis], serde_json::json!({"source": 1}));
    assert!(json["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_some());

    let imported = read_glb_bytes(&glb).expect("import textured box");
    let m = imported.materials.iter().find(|m| m.name == "label").expect("label material");
    let t = m.base_color_tex.as_ref().expect("base-colour image kept");
    assert_eq!((t.mime, &*t.data, t.sampler, t.name.as_str()), ("image/png", &TINY_PNG[..], [9728, 9728, 33071, 33071], "albedo"));
    assert_eq!(m.emissive_tex.as_ref().map(|t| t.mime), Some("image/jpeg"));

    let again = write_glb_bytes(&imported, true).expect("re-export");
    assert_eq!(glb_image_bytes(&again), glb_image_bytes(&glb), "image bytes survive unchanged");
    let (json2, _) = parse_glb(&again);
    assert_eq!(json2["samplers"], json["samplers"]);

    // One image shared by two parts of a scene is written once.
    let part = Arc::new(imported);
    let scene = write_scene_glb_bytes(&[("a", &part, [0.0; 3]), ("b", &part, [3.0, 0.0, 0.0])], true).expect("scene");
    let (sj, _) = parse_glb(&scene);
    assert_eq!(glb_image_bytes(&scene), glb_image_bytes(&glb), "scene keeps each image once");
    assert!(sj["materials"].as_array().expect("materials").iter().any(|m| m["pbrMetallicRoughness"].get("baseColorTexture").is_some()));
}

#[test]
fn scene_preserves_distinct_texture_samplers() {
    let a = Arc::new(textured_box());
    let mut b = (*a).clone();
    b.materials[0].base_color_tex.as_mut().expect("albedo").sampler = [9729, 9729, 10497, 10497];
    let b = Arc::new(b);
    let glb = write_scene_glb_bytes(&[("a", &a, [0.0; 3]), ("b", &b, [3.0, 0.0, 0.0])], true)
        .expect("export differently sampled boxes");
    let (doc, _) = parse_glb(&glb);
    assert_eq!(doc["images"].as_array().expect("images").len(), 2);
    let filters: Vec<_> = doc["nodes"].as_array().expect("nodes").iter().map(|node| {
        let mesh = node["mesh"].as_u64().expect("mesh") as usize;
        let mat = doc["meshes"][mesh]["primitives"][0]["material"].as_u64().expect("material") as usize;
        let tex = doc["materials"][mat]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64().expect("base texture") as usize;
        let sampler = doc["textures"][tex]["sampler"].as_u64().expect("sampler") as usize;
        doc["samplers"][sampler]["magFilter"].as_u64().expect("filter")
    }).collect();
    assert_eq!(filters, [9728, 9729]);
}

#[test]
fn test_glb_images_only_written_where_they_can_be_sampled() {
    // Faces without UVs: the primitive has no TEXCOORD_0, so its material must not reference an
    // image (the Khronos validator rejects that) and no image is written at all.
    let mut no_uv = textured_box();
    for f in &mut no_uv.faces {
        f.uvs.clear();
    }
    for glb in [
        write_glb_bytes(&no_uv, true).expect("export"),
        write_scene_glb_bytes(&[("p", &Arc::new(no_uv.clone()), [0.0; 3])], true).expect("scene"),
    ] {
        let (json, _) = parse_glb(&glb);
        assert!(json["meshes"][0]["primitives"][0]["attributes"].get("TEXCOORD_0").is_none());
        assert!(json.get("images").is_none() && json.get("textures").is_none(), "{json}");
        assert!(json["materials"][0]["pbrMetallicRoughness"].get("baseColorTexture").is_none());
        assert!(json["materials"][0].get("emissiveTexture").is_none());
    }

    // On import, an image sampled through TEXCOORD_1, or one that is neither PNG nor JPEG, is dropped.
    let glb = write_glb_bytes(&textured_box(), true).expect("export");
    let (mut json, bin) = parse_glb(&glb);
    json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = serde_json::json!(1);
    let mut bin = bin.to_vec();
    let jpeg_bv = &json["bufferViews"][json["images"][1]["bufferView"].as_u64().expect("bv") as usize];
    let jpeg_off = jpeg_bv["byteOffset"].as_u64().expect("offset") as usize;
    bin[jpeg_off..jpeg_off + 4].copy_from_slice(b"RIFF");
    let m = read_glb_bytes(&assemble_glb(&json, &bin)).expect("import");
    let mat = m.materials.iter().find(|m| m.name == "label").expect("label material");
    assert!(mat.base_color_tex.is_none(), "TEXCOORD_1 image dropped");
    assert!(mat.emissive_tex.is_none(), "unknown image format dropped");
    assert!(mat.color.iter().all(|c| (c - 1.0).abs() < 1e-4), "the material itself is kept");
}

#[test]
fn test_glb_import_applies_khr_texture_transform_to_texcoord0() {
    // gltfpack writes TEXCOORD_0 as unorm16 and scales it back with KHR_texture_transform on each
    // textureInfo. Faces hold plain UVs, so the import applies offset * rotation * scale to them.
    let glb = write_glb_bytes(&textured_box(), true).expect("export");
    let (json, bin) = parse_glb(&glb);
    let plain = read_glb_bytes(&glb).expect("import");
    let import = |base: serde_json::Value, emissive: serde_json::Value| {
        let mut json = json.clone();
        json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["extensions"]["KHR_texture_transform"] = base;
        json["materials"][0]["emissiveTexture"]["extensions"]["KHR_texture_transform"] = emissive;
        read_glb_bytes(&assemble_glb(&json, bin)).expect("import with KHR_texture_transform")
    };
    let label = |m: &PolyMesh| m.materials.iter().find(|m| m.name == "label").expect("label material").clone();
    // Each corner's UV as the file has it (V down), next to the same corner of the plain import.
    let file_uvs = |m: &PolyMesh| -> Vec<([f64; 2], [f64; 2])> {
        assert_eq!(m.faces.len(), plain.faces.len());
        let uv = |f: &sculta_core::mesh::Face| f.uvs.iter().map(|t| [f64::from(t[0]), 1.0 - f64::from(t[1])]).collect::<Vec<_>>();
        m.faces.iter().zip(&plain.faces).flat_map(|(a, b)| uv(a).into_iter().zip(uv(b))).collect()
    };

    let xf = serde_json::json!({ "offset": [0.25, -0.5], "rotation": 0.3, "scale": [2.0, 0.5] });
    let moved = import(xf.clone(), xf);
    let (sin, cos) = 0.3f64.sin_cos();
    for (got, [u, v]) in file_uvs(&moved) {
        let want = [cos * 2.0 * u + sin * 0.5 * v + 0.25, -sin * 2.0 * u + cos * 0.5 * v - 0.5];
        assert!((got[0] - want[0]).abs() < 1e-5 && (got[1] - want[1]).abs() < 1e-5, "{got:?} != {want:?}");
    }
    assert!(label(&moved).base_color_tex.is_some() && label(&moved).emissive_tex.is_some(), "one transform serves both images");

    // The extension's own example: "only the lower left quadrant of the source image".
    let quadrant = serde_json::json!({ "offset": [0, 1], "rotation": std::f64::consts::FRAC_PI_2, "scale": [0.5, 0.5] });
    for (got, [u, v]) in file_uvs(&import(quadrant.clone(), quadrant)) {
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v), "unwrap() packs into the unit square");
        assert!(got[0] > -1e-5 && got[0] < 0.5 + 1e-5 && got[1] > 0.5 - 1e-5 && got[1] < 1.0 + 1e-5, "{got:?}");
    }

    // An image that samples a different UV set cannot change TEXCOORD_0.
    let other = serde_json::json!({ "texCoord": 1, "offset": [2.0, 3.0] });
    let skipped = import(other.clone(), other);
    assert!(label(&skipped).base_color_tex.is_none() && label(&skipped).emissive_tex.is_none());
    assert!(file_uvs(&skipped).iter().all(|(got, original)| got == original));

    // Faces hold one UV set: it follows the base-colour image, and an emissive image that needs
    // another transform, or that the extension points at TEXCOORD_1, is dropped.
    let scale2 = serde_json::json!({ "scale": [2.0, 2.0] });
    for emissive in [serde_json::json!({ "scale": [3.0, 3.0] }), serde_json::json!({ "scale": [2.0, 2.0], "texCoord": 1 })] {
        let m = import(scale2.clone(), emissive);
        assert!(label(&m).base_color_tex.is_some() && label(&m).emissive_tex.is_none());
        assert!(file_uvs(&m).iter().all(|(got, [u, v])| (got[0] - 2.0 * u).abs() < 1e-5 && (got[1] - 2.0 * v).abs() < 1e-5));
    }
}

#[test]
fn test_glb_import_copies_no_more_image_bytes_than_the_file_holds() {
    // Many images may point at the same bytes; each is copied, so the copies are capped at the
    // size of the binary chunk instead of growing with the number of images.
    let glb = write_glb_bytes(&textured_box(), true).expect("export");
    let (mut json, bin) = parse_glb(&glb);
    let png_view = json["images"][0]["bufferView"].clone();
    let prim = json["meshes"][0]["primitives"][0].clone();
    let n = 100;
    for k in 0..n {
        json["images"].as_array_mut().expect("images").push(serde_json::json!({ "bufferView": png_view, "mimeType": "image/png" }));
        let img = json["images"].as_array().expect("images").len() - 1;
        json["textures"].as_array_mut().expect("textures").push(serde_json::json!({ "source": img }));
        let tex = json["textures"].as_array().expect("textures").len() - 1;
        json["materials"].as_array_mut().expect("materials").push(serde_json::json!({
            "name": format!("m{k}"), "pbrMetallicRoughness": { "baseColorTexture": { "index": tex } }
        }));
        let mut p = prim.clone();
        p["material"] = serde_json::json!(json["materials"].as_array().expect("materials").len() - 1);
        json["meshes"][0]["primitives"].as_array_mut().expect("primitives").push(p);
    }
    let m = read_glb_bytes(&assemble_glb(&json, bin)).expect("import");
    let kept: usize = m
        .materials
        .iter()
        .flat_map(|m| [&m.base_color_tex, &m.emissive_tex])
        .flatten()
        .map(|t| t.data.len())
        .sum();
    assert!(n * TINY_PNG.len() > bin.len(), "the test asks for more bytes than the file holds");
    assert!(kept <= bin.len(), "image copies bounded by the file: kept {kept} of {} bytes", bin.len());
    assert!(m.materials.iter().any(|m| m.base_color_tex.is_some()), "images within the budget are kept");
}

#[test]
fn test_auto_smooth_default_propagation_and_smooth_render() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::mesh::DEFAULT_SMOOTH_ANGLE_DEG;
    use sculta_core::ops::{decimate_mesh, subsurf_catmull_clark_creased};
    use sculta_core::primitives::make_sphere;
    use sculta_core::render::render_view_png_bytes;

    // 1. Primitives default to 35° weighted auto-smooth
    let sphere = make_sphere(1.0, 24, 16, 1);
    assert_eq!(sphere.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sphere.weighted_normals);

    let mut flat_sphere = sphere.clone();
    flat_sphere.smooth_angle_deg = None;
    flat_sphere.weighted_normals = false;

    let smooth_glb = write_glb_bytes(&sphere, true).expect("smooth glb");
    let flat_glb = write_glb_bytes(&flat_sphere, true).expect("flat glb");
    let (sjson, _) = parse_glb(&smooth_glb);
    let (fjson, _) = parse_glb(&flat_glb);
    let smooth_v = sjson["accessors"][sjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    let flat_v = fjson["accessors"][fjson["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize]["count"]
        .as_u64()
        .unwrap();
    assert!(
        smooth_v * 2 < flat_v,
        "default auto-smooth sphere should weld far fewer GLB vertices than flat ({smooth_v} vs {flat_v})"
    );
    assert!(smooth_glb.len() < flat_glb.len());

    // 2. Sharp 90° box and 60° hex prism remain razor-sharp flat under 35° auto-smooth
    for sharp_mesh in [make_box(2.0, 2.0, 2.0, 2), make_cylinder(1.0, 2.0, 6, 3)] {
        let cn = sharp_mesh.compute_corner_normals();
        for (fi, face_cn) in cn.iter().enumerate() {
            let fnrm = sharp_mesh.face_normal(fi).normalized();
            for &n in face_cn {
                assert!(n.dot(fnrm) > 0.9999);
            }
        }
    }

    // 3. Smooth settings propagate across boolean, subsurf, and decimate
    let hole = make_cylinder(0.4, 3.0, 24, 4);
    let cut_res = boolean_op(&sphere, &hole, BoolOp::Difference, Some("hole"), 5).unwrap();
    assert_eq!(cut_res.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(cut_res.weighted_normals);

    let sub = subsurf_catmull_clark_creased(&make_box(1.0, 1.0, 1.0, 6), 1, Some(35.0), 7);
    assert_eq!(sub.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(sub.weighted_normals);

    let dec = decimate_mesh(&sphere, 0.6, None, 8).unwrap();
    assert_eq!(dec.smooth_angle_deg, Some(DEFAULT_SMOOTH_ANGLE_DEG));
    assert!(dec.weighted_normals);

    let flat_cut = boolean_op(&flat_sphere, &hole, BoolOp::Difference, Some("hole"), 9).unwrap();
    assert!(flat_cut.smooth_angle_deg.is_none());

    // 4. Studio renderer visibly distinguishes smooth Gouraud shading from flat shading
    let smooth_png = render_view_png_bytes(&sphere, 256, "iso").expect("smooth png");
    let flat_png = render_view_png_bytes(&flat_sphere, 256, "iso").expect("flat png");
    assert!(smooth_png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_ne!(smooth_png, flat_png);
}

#[test]
fn test_concave_loft_alignment_hollow_loft_and_3d_sheet() {
    use sculta_core::boolean::has_self_intersections;
    use sculta_core::invariants::MeshInvariants;
    use sculta_core::primitives::{make_loft_ext, make_sheet};

    let c_profile = |dx: f64, dy: f64, scale: f64, rot_idx: usize| -> Vec<(f64, f64)> {
        let mut pts = vec![
            (1.0, 0.2),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, -0.2),
            (0.4, -0.2),
            (0.4, -0.6),
            (-0.4, -0.6),
            (-0.4, 0.6),
            (0.4, 0.6),
            (0.4, 0.2),
        ];
        for p in &mut pts {
            p.0 = p.0 * scale + dx;
            p.1 = p.1 * scale + dy;
        }
        let len = pts.len();
        pts.rotate_left(rot_idx % len);
        pts
    };

    let secs = vec![
        (0.0, c_profile(0.0, 0.0, 1.0, 0)),
        (1.0, c_profile(0.35, -0.2, 0.9, 5)),
        (2.0, c_profile(0.7, -0.4, 0.8, 9)),
    ];
    let solid_c = make_loft_ext(&secs, 48, 0.0, true, 1).expect("concave solid loft");
    let inv_c = MeshInvariants::compute(&solid_c);
    assert!(inv_c.watertight && inv_c.non_manifold_edges == 0 && inv_c.boundary_edges == 0);
    assert_eq!(inv_c.genus, 0);
    assert!(inv_c.signed_volume > 2.0);
    assert!(!has_self_intersections(&solid_c));

    let pleated_ring = |r_base: f64, amp: f64, n: usize| -> Vec<(f64, f64)> {
        (0..n)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
                let r = r_base + amp * (6.0 * a).sin();
                (r * a.cos(), r * a.sin())
            })
            .collect()
    };
    let mantle_secs = vec![
        (0.0, pleated_ring(0.75, 0.07, 48)),
        (0.5, pleated_ring(0.52, 0.04, 48)),
        (1.0, pleated_ring(0.28, 0.01, 48)),
    ];
    let mantle = make_loft_ext(&mantle_secs, 48, 0.035, true, 2).expect("hollow loft mantle");
    let inv_m = MeshInvariants::compute(&mantle);
    assert!(inv_m.watertight && inv_m.non_manifold_edges == 0 && inv_m.boundary_edges == 0);
    assert_eq!(inv_m.genus, 1);
    assert!(inv_m.signed_volume > 0.0);
    assert!(!has_self_intersections(&mantle));

    let open_grid: Vec<Vec<Vec3>> = (0..10)
        .map(|r| {
            let v = (r as f64) / 9.0 * 2.0 - 1.0;
            (0..12)
                .map(|c| {
                    let u = (c as f64) / 11.0 * 2.0 - 1.0;
                    let z = 0.25 * (u * u - v * v) + 0.08 * (3.0 * u).sin();
                    Vec3::new(u, v, z)
                })
                .collect()
        })
        .collect();
    let canopy = make_sheet(&open_grid, 0.03, false, 3).expect("open 3D sheet");
    let inv_canopy = MeshInvariants::compute(&canopy);
    assert!(inv_canopy.watertight && inv_canopy.non_manifold_edges == 0 && inv_canopy.boundary_edges == 0);
    assert_eq!(inv_canopy.genus, 0);
    assert!(inv_canopy.signed_volume > 0.0);
    assert!(!has_self_intersections(&canopy));

    let poncho_grid: Vec<Vec<Vec3>> = (0..9)
        .map(|r| {
            let t = (r as f64) / 8.0;
            let r_base = 0.65 * (1.0 - t) + 0.20 * t;
            let z_base = 0.72 * t;
            (0..28)
                .map(|c| {
                    let a = 2.0 * std::f64::consts::PI * (c as f64) / 28.0;
                    let pleat = (1.0 - t) * 0.045 * (5.0 * a).sin();
                    let dip = (1.0 - t) * (-0.14 * a.cos().abs());
                    let rad = r_base + pleat;
                    Vec3::new(rad * a.cos(), rad * a.sin(), z_base + dip)
                })
                .collect()
        })
        .collect();
    let poncho = make_sheet(&poncho_grid, 0.025, true, 4).expect("wrapped 3D poncho sheet");
    let inv_p = MeshInvariants::compute(&poncho);
    assert!(inv_p.watertight && inv_p.non_manifold_edges == 0 && inv_p.boundary_edges == 0);
    assert_eq!(inv_p.genus, 1);
    assert!(inv_p.signed_volume > 0.0);
    assert!(!has_self_intersections(&poncho));
}

#[test]
fn remeshing_a_distant_box_preserves_its_volume_and_winding() {
    let mut mesh = make_box(1.0, 1.0, 1.0, 0);
    let reference = sculta_core::remesh::remesh_voxel(&mesh, 0.15, 1).unwrap();
    mesh.translate(Vec3::splat(1e6));
    let translated = sculta_core::remesh::remesh_voxel(&mesh, 0.15, 1).unwrap();
    let reference_volume = sculta_core::MeshInvariants::compute(&reference).signed_volume;
    let translated_volume = sculta_core::MeshInvariants::compute(&translated).signed_volume;
    assert!((translated_volume - reference_volume).abs() < 1e-6, "{translated_volume} vs {reference_volume}");

    mesh.translate(Vec3::splat(1e8));
    assert!((mesh.signed_volume() - 1.0).abs() < 1e-9);
    mesh.flip_winding();
    assert!((mesh.signed_volume() + 1.0).abs() < 1e-9);
}

/// A 2 x 4 x 6 box whose KHR_mesh_quantization positions sit in 8-byte strides; the node
/// transform maps the integer or normalized grid back to metres (gltfpack and
/// gltf-transform `quantize` both write this layout).
fn quantized_box_glb(component_type: u32, normalized: bool, corner: [f64; 2]) -> Vec<u8> {
    let faces: [[u16; 3]; 12] = [[0,2,1],[1,2,3],[4,5,6],[5,7,6],[0,1,4],[1,5,4],[2,6,3],[3,6,7],[0,4,2],[2,4,6],[1,3,5],[3,7,5]];
    let mut bin: Vec<u8> = Vec::new();
    for x in corner { for y in corner { for z in corner {
        for c in [x, y, z] {
            match component_type {
                5120 => bin.push(c as i8 as u8),
                5121 => bin.push(c as u8),
                5122 => bin.extend_from_slice(&(c as i16).to_le_bytes()),
                _ => bin.extend_from_slice(&(c as u16).to_le_bytes()),
            }
        }
        bin.resize(bin.len().next_multiple_of(4), 0);
    }}}
    let stride = bin.len() / 8;
    let istart = bin.len();
    for f in faces { for i in f { bin.extend_from_slice(&i.to_le_bytes()); } }
    // The node scale maps the decoded span onto (2, 4, 6) metres, centred on the origin.
    let unit = match (normalized, component_type) {
        (false, _) => 1.0,
        (true, 5120) => 127.0,
        (true, 5121) => 255.0,
        (true, 5122) => 32767.0,
        (true, _) => 65535.0,
    };
    let span = (corner[1] - corner[0]) / unit;
    let mid = 0.5 * (corner[0] + corner[1]) / unit;
    let scale = [2.0 / span, 4.0 / span, 6.0 / span];
    let j = serde_json::json!({"asset":{"version":"2.0"},
        "extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"],
        "scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0,"scale":scale,"translation":[-mid*scale[0],-mid*scale[1],-mid*scale[2]]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
        "accessors":[
            {"bufferView":0,"componentType":component_type,"normalized":normalized,"count":8,"type":"VEC3",
             "min":[corner[0], corner[0], corner[0]],"max":[corner[1], corner[1], corner[1]]},
            {"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":istart,"byteStride":stride,"target":34962},
            {"buffer":0,"byteOffset":istart,"byteLength":72,"target":34963}],
        "buffers":[{"byteLength":bin.len()}]});
    let mut js = j.to_string().into_bytes();
    while js.len() % 4 != 0 { js.push(b' '); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let mut out = Vec::new();
    for v in [0x4654_6C67u32, 2, (12 + 8 + js.len() + 8 + bin.len()) as u32, js.len() as u32, 0x4E4F_534A] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(&js);
    for v in [bin.len() as u32, 0x004E_4942] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(&bin);
    out
}

#[test]
fn glb_import_reads_quantized_positions() {
    for (ctype, normalized, corner) in [
        (5123, false, [0.0, 65535.0]),  // gltfpack: unsigned short
        (5122, true, [-32767.0, 32767.0]), // gltf-transform: normalized short
        (5120, true, [-127.0, 127.0]),  // normalized byte
        (5121, false, [0.0, 255.0]),    // unsigned byte
    ] {
        let glb = quantized_box_glb(ctype, normalized, corner);
        let mesh = read_glb_bytes(&glb)
            .unwrap_or_else(|e| panic!("componentType {ctype} normalized={normalized}: {e}"));
        let inv = sculta_core::invariants::MeshInvariants::compute(&mesh);
        // glTF Y-up (2, 4, 6) becomes Sculta Z-up (2, 6, 4).
        for (got, want) in inv.size.iter().zip([2.0, 6.0, 4.0]) {
            assert!((got - want).abs() < 1e-9, "componentType {ctype}: size {:?}", inv.size);
        }
        assert!(inv.watertight && (inv.volume - 48.0).abs() < 1e-9, "componentType {ctype}: {inv:?}");
    }
}

#[test]
fn glb_import_names_a_required_compression_extension() {
    let plain = quantized_box_glb(5123, false, [0.0, 65535.0]);
    for (ext, command) in [
        ("KHR_draco_mesh_compression", "gltf-transform copy"),
        ("EXT_meshopt_compression", "gltf-transform copy"),
        ("KHR_meshopt_compression", "gltfpack -i in.glb -o out.glb -noq"),
    ] {
        let (mut doc, bin) = parse_glb(&plain);
        doc["extensionsUsed"] = serde_json::json!(["KHR_mesh_quantization", ext]);
        doc["extensionsRequired"] = doc["extensionsUsed"].clone();
        match read_glb_bytes(&assemble_glb(&doc, bin)) {
            Ok(_) => panic!("{ext} is required but the import went ahead"),
            Err(e) => assert!(e.contains(&format!("'{ext}'")) && e.contains(command), "{ext}: {e}"),
        }
        // Only used: the uncompressed data is there for loaders without a decoder, so the import goes ahead.
        doc["extensionsRequired"] = serde_json::json!(["KHR_mesh_quantization"]);
        let mesh = read_glb_bytes(&assemble_glb(&doc, bin))
            .unwrap_or_else(|e| panic!("{ext} listed only in extensionsUsed: {e}"));
        assert!((sculta_core::invariants::MeshInvariants::compute(&mesh).volume - 48.0).abs() < 1e-9, "{ext}");
    }
}

#[test]
fn summary_reports_non_finite_vertices() {
    let mut mesh = make_box(1.0, 1.0, 1.0, 1);
    mesh.verts[0].x = f64::NAN;
    let line = sculta_core::MeshInvariants::compute(&mesh).summary_line("box");
    assert!(line.contains("WT=BAD") && line.contains(" NaN=1 "), "{line}");
}

#[test]
fn test_uv_unwrap_analytic_developable_cyl_cone_crosspipe_sphere_and_torus() {
    use sculta_core::boolean::{boolean_op, BoolOp};
    use sculta_core::primitives::{make_cone, make_icosphere, make_torus};

    // 1. 360° Cylinder (`segs = 32 >= 16`) -> 3 charts (1 isometric band + 2 caps), ~1.000 stretch
    let mut cyl = make_cylinder(1.0, 2.5, 32, 1);
    let st_cyl = unwrap_lscm(&mut cyl, 45.0, 0.01).expect("unwrap cylinder");
    assert_eq!(st_cyl.inverted_tris, 0);
    assert_eq!(
        st_cyl.charts, 3,
        "expected 3 charts (1 360° band + 2 caps) on cylinder, got {}",
        st_cyl.charts
    );
    assert!(
        st_cyl.mean_stretch <= 1.005,
        "expected near-zero isometric stretch on cylinder, got {:.4}",
        st_cyl.mean_stretch
    );

    // 2. Pointed Cone (`r_top = 0`, `segs = 32`) -> 2 charts (1 single-sector polar mantle + 1 base disc)
    let mut cone = make_cone(1.2, 0.0, 2.4, 32, 2);
    let st_cone = unwrap_lscm(&mut cone, 45.0, 0.01).expect("unwrap pointed cone");
    assert_eq!(st_cone.inverted_tris, 0);
    assert_eq!(
        st_cone.charts, 2,
        "expected 2 charts (1 polar paper-cone sector + 1 base cap) on pointed cone, got {}",
        st_cone.charts
    );
    assert!(
        st_cone.mean_stretch <= 1.01,
        "expected near-zero isometric stretch on pointed cone, got {:.4}",
        st_cone.mean_stretch
    );

    // 3. Steinmetz Cross-Drilled Pipe (`cyl | cut(transverse cyl)`) -> <= 6 developable half-shell + cap charts!
    let host = make_cylinder(1.0, 4.0, 32, 3);
    let mut bore = make_cylinder(0.45, 3.0, 24, 4);
    bore.rotate_deg(90.0, 0.0, 0.0);
    let mut cross_pipe =
        boolean_op(&host, &bore, BoolOp::Difference, None, 5).expect("cross_pipe diff");
    let st_cp = unwrap_lscm(&mut cross_pipe, 45.0, 0.01).expect("unwrap cross_pipe");
    assert_eq!(st_cp.inverted_tris, 0);
    assert!(
        st_cp.charts <= 8,
        "expected <= 8 developable charts on cross-drilled pipe, got {}",
        st_cp.charts
    );
    assert!(
        st_cp.mean_stretch <= 1.015,
        "expected isometric developable stretch on cross-drilled pipe, got {:.4}",
        st_cp.mean_stretch
    );

    // 4. Analytic Icosphere (`subdiv = 2`) -> 6 Cube-Sphere charts
    let mut sph = make_icosphere(1.5, 2, 6);
    let st_sph = unwrap_lscm(&mut sph, 45.0, 0.01).expect("unwrap icosphere");
    assert_eq!(st_sph.inverted_tris, 0);
    assert_eq!(
        st_sph.charts, 6,
        "expected 6 Cube-Sphere UV charts on analytic icosphere, got {}",
        st_sph.charts
    );

    // 5. Analytic Torus (`segs = 32 x 20`) -> 4 quadrant strip charts
    let mut tor = make_torus(2.0, 0.55, 32, 20, 7);
    let st_tor = unwrap_lscm(&mut tor, 45.0, 0.01).expect("unwrap torus");
    assert_eq!(st_tor.inverted_tris, 0);
    assert_eq!(
        st_tor.charts, 4,
        "expected 4 quadrant UV charts on analytic torus, got {}",
        st_tor.charts
    );

    // 6. Revolved Spherical Dome + Toroidal Fillet + Cylindrical Stem + Planar Base:
    //    verifies `make_revolve` lifts circular-arc runs to `Sphere` & `Torus` and coalesces collinear segments!
    use sculta_core::analytic::AnalyticSurface;
    use sculta_core::curves::eval_bezier_3d;
    use sculta_core::primitives::{make_loft, make_revolve, make_sheet, make_sweep};

    let mut rev_pts: Vec<(f64, f64)> = vec![
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 0.0), // 2 collinear base plane segments -> 1 Plane
        (1.0, 0.6),
        (1.0, 1.2), // 2 collinear vertical segments -> 1 Cylinder
    ];
    // Quarter-circle toroidal fillet centered at `(rc = 1.4, zc = 1.2)` with `r_arc = 0.4` (`rc > r_arc`)
    for k in 1..=6 {
        let a = std::f64::consts::PI - (std::f64::consts::FRAC_PI_2 * (k as f64) / 6.0);
        rev_pts.push((1.4 + 0.4 * a.cos(), 1.2 + 0.4 * a.sin()));
    }
    // Spherical dome cap centered on Z axis `(rc = 0.0, zc = 1.6)` with `R = 1.4`
    for k in 1..=8 {
        let a = std::f64::consts::FRAC_PI_2 * (k as f64) / 8.0;
        rev_pts.push((1.4 * a.cos(), 1.6 + 1.4 * a.sin()));
    }
    let mut goblet = make_revolve(&rev_pts, 28, 8).expect("revolve dome+fillet");
    assert!(
        goblet
            .surfaces
            .iter()
            .any(|s| matches!(s, AnalyticSurface::Sphere { .. })),
        "make_revolve must lift Z-axis circular-arc profile runs to AnalyticSurface::Sphere"
    );
    assert!(
        goblet
            .surfaces
            .iter()
            .any(|s| matches!(s, AnalyticSurface::Torus { .. })),
        "make_revolve must lift off-axis circular-arc fillet runs to AnalyticSurface::Torus"
    );
    assert_eq!(
        goblet.surfaces.len(),
        4,
        "expected exact 4 coalesced B-Rep surfaces (Plane + Cylinder + Torus + Sphere), got {:?}",
        goblet.surfaces
    );
    let st_gob = unwrap_lscm(&mut goblet, 45.0, 0.01).expect("unwrap revolved dome+fillet");
    assert_eq!(st_gob.inverted_tris, 0);

    // 7. Curved 3D Bezier Sweep (`16`-gon smooth profile) -> 2 planar end-cap surfaces +
    //    `3` charts on proportioned tubes (`<= 4` when Pass-2 bisects >2.4:1 elongated ribbons for 2x atlas fill)!
    let path = eval_bezier_3d(
        &[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.2, 0.8, 0.5),
            Vec3::new(2.4, -0.6, 1.4),
            Vec3::new(3.6, 0.2, 2.0),
        ],
        18,
    )
    .expect("bezier path");
    let prof16: Vec<(f64, f64)> = (0..16)
        .map(|k| {
            let a = std::f64::consts::TAU * (k as f64) / 16.0;
            (0.48 * a.cos(), 0.36 * a.sin())
        })
        .collect();
    let mut swept = make_sweep(&prof16, &path, false, 9).expect("make_sweep");
    assert_eq!(
        swept.surfaces.len(),
        2,
        "curved smooth sweep must tag exact 2 planar end-caps without fragmenting the smooth quad mantle"
    );
    let st_sw = unwrap_lscm(&mut swept, 45.0, 0.01).expect("unwrap curved sweep");
    assert_eq!(st_sw.inverted_tris, 0);
    assert_eq!(
        st_sw.charts, 3,
        "expected 3 UV charts (1 structured R x C sweep mantle + 2 end-caps), got {}",
        st_sw.charts
    );

    // 8. Smooth Multi-Section Loft -> 2 planar end-caps + 3 UV charts (`1` structured mantle + `2` caps)
    let mut sections = Vec::new();
    for s in 0..6 {
        let u = (s as f64) / 5.0;
        let z = 2.5 * u;
        let rx = 0.8 - 0.25 * u;
        let ry = 0.55 + 0.2 * (u * std::f64::consts::PI).sin();
        let ring: Vec<(f64, f64)> = (0..16)
            .map(|k| {
                let a = std::f64::consts::TAU * (k as f64) / 16.0;
                (rx * a.cos(), ry * a.sin())
            })
            .collect();
        sections.push((z, ring));
    }
    let mut lofted = make_loft(&sections, 16, 10).expect("make_loft");
    assert_eq!(lofted.surfaces.len(), 2);
    let st_lf = unwrap_lscm(&mut lofted, 45.0, 0.01).expect("unwrap loft");
    assert_eq!(st_lf.inverted_tris, 0);
    assert_eq!(
        st_lf.charts, 3,
        "expected 3 UV charts (1 structured R x C loft mantle + 2 end-caps), got {}",
        st_lf.charts
    );

    // 9. Thickened Open Curved Parametric Sheet (`8 x 10` grid) -> 0 UV inversions, <= 6 charts (top + bottom + 4 rims)
    let grid_pts: Vec<Vec<Vec3>> = (0..8)
        .map(|r| {
            let v = (r as f64) / 7.0;
            (0..10)
                .map(|c| {
                    let u = (c as f64) / 9.0;
                    Vec3::new(
                        3.0 * (u - 0.5),
                        2.2 * (v - 0.5),
                        0.45 * (u * std::f64::consts::PI).sin() * (v * std::f64::consts::PI).sin(),
                    )
                })
                .collect()
        })
        .collect();
    let mut canopy = make_sheet(&grid_pts, 0.08, false, 11).expect("make_sheet");
    let st_sh = unwrap_lscm(&mut canopy, 45.0, 0.01).expect("unwrap sheet");
    assert_eq!(st_sh.inverted_tris, 0);
    assert!(
        st_sh.charts <= 6,
        "expected <= 6 structured UV charts (top + bottom + 4 rims) on curved sheet, got {}",
        st_sh.charts
    );
}
