use sculta_core::{
    boolean::{boolean_op_with_corner_map, boolean_op_with_uvs, BoolOp, BooleanSource},
    export::{write_glb_bytes, write_step_bytes},
    export_opts::{
        patch_glb_json, write_glb_nodes, write_glb_nodes_by_corner, GlbNode, GlbOptions,
    },
    import::{read_glb_parts, read_glb_triangle_parts},
    invariants::MeshInvariants,
    math::Vec3,
    mesh::PolyMesh,
    primitives::{make_box, make_cylinder, make_sphere},
    render::{write_blueprint_svg_with_options, BlueprintOptions},
    units::Unit,
};

#[test]
fn issue_848_vec3_scaled_normal_inverse_transpose() {
    let n = Vec3::new(1.0, 1.0, 0.0).normalized();
    let m = n.scaled_normal(Vec3::new(2.0, 1.0, 3.0));
    let tangent = Vec3::new(2.0, -1.0, 0.0);
    assert!(m.dot(tangent).abs() < 1e-14);
    assert!((m.len() - 1.0).abs() < 1e-14);
    assert!((m.x - 1.0 / 5.0_f64.sqrt()).abs() < 1e-12);
    assert!((m.y - 2.0 / 5.0_f64.sqrt()).abs() < 1e-12);
    assert!(m.z.abs() < 1e-14);

    // Negative X scale reflects only the X component.
    let flipped = n.scaled_normal(Vec3::new(-1.0, 1.0, 1.0));
    assert!((flipped.x + n.x).abs() < 1e-14);
    assert!((flipped.y - n.y).abs() < 1e-14);
    assert!((flipped.z - n.z).abs() < 1e-14);

    // Near-zero scale component preserves the corresponding component (DecalAnchor contract).
    let near_zero = Vec3::new(0.0, 0.0, 1.0).scaled_normal(Vec3::new(1.0, 1.0, 0.0));
    assert!((near_zero - Vec3::Z).len() < 1e-14);
}

#[test]
fn issue_840_read_glb_triangle_parts_skips_quad_restoration() {
    let mut b = make_box(2.0, 3.0, 5.0, 0);
    let mut uv_counter = 0usize;
    for f in &mut b.faces {
        f.uvs = (0..f.verts.len())
            .map(|_| {
                uv_counter += 1;
                [uv_counter as f32 * 0.03, (uv_counter as f32) * 0.02]
            })
            .collect();
    }
    let bytes = write_glb_bytes(&b, true).expect("write_glb_bytes");
    let cad = read_glb_parts(&bytes, Some(true)).expect("read_glb_parts");
    let triangles = read_glb_triangle_parts(&bytes, Some(true)).expect("read_glb_triangle_parts");
    assert_eq!(cad[0].1.faces.len(), 6);
    assert_eq!(triangles[0].1.faces.len(), 12);
    assert!(triangles[0].1.faces.iter().all(|f| f.verts.len() == 3));

    // Verify all 36 corners match triangulate_face_corners in order.
    let mut expected_corners = Vec::new();
    for fi in 0..b.faces.len() {
        let f = &b.faces[fi];
        for tri in b.triangulate_face_corners(fi) {
            for ci in tri {
                expected_corners.push((b.verts[f.verts[ci]], f.uvs[ci]));
            }
        }
    }
    let mut actual_corners = Vec::new();
    for f in &triangles[0].1.faces {
        for (ci, &vi) in f.verts.iter().enumerate() {
            actual_corners.push((triangles[0].1.verts[vi], f.uvs[ci]));
        }
    }
    assert_eq!(actual_corners.len(), 36);
    assert_eq!(expected_corners.len(), 36);
    for ((ep, euv), (ap, auv)) in expected_corners.iter().zip(&actual_corners) {
        assert!((*ep - *ap).len() < 1e-5, "pos mismatch: {ep:?} vs {ap:?}");
        assert!((euv[0] - auv[0]).abs() < 1e-5);
        assert!((euv[1] - auv[1]).abs() < 1e-5);
    }

    // Truncated input is rejected.
    assert!(read_glb_triangle_parts(&bytes[..12], Some(true)).is_err());
}

#[test]
fn issue_841_write_glb_nodes_by_corner_keeps_distinct_face_corners() {
    let mut m = PolyMesh::new();
    for (x, y) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
        m.add_vert(Vec3::new(x, y, 0.0));
    }
    for (face, r) in [(vec![0, 1, 2], 0.5_f32), (vec![0, 2, 3], 0.50000006)] {
        let i = m.add_face(face, 0, None);
        m.faces[i].colors = vec![[r, 0.0, 0.0, 1.0]; 3];
    }
    let nodes = [GlbNode {
        name: "plane",
        mesh: &m,
        translation: [0.0; 3],
        extras: None,
    }];
    let opts = GlbOptions::new(true, Unit::Meter);
    for (bytes, expected) in [
        (write_glb_nodes(&nodes, &opts), 4),
        (write_glb_nodes_by_corner(&nodes, &opts), 6),
    ] {
        patch_glb_json(&bytes.expect("glb write"), |root| {
            let p = &root["meshes"][0]["primitives"][0];
            for key in ["POSITION", "COLOR_0"] {
                let id = p["attributes"][key].as_u64().expect("attr id") as usize;
                assert_eq!(root["accessors"][id]["count"], expected);
            }
        })
        .expect("patch_glb_json");
    }

    // Single quad face (2 triangles from the same polygon) still shares its 4 corners.
    let q = make_box(1.0, 1.0, 1.0, 0);
    let q_nodes = [GlbNode {
        name: "box",
        mesh: &q,
        translation: [0.0; 3],
        extras: None,
    }];
    let q_bytes = write_glb_nodes_by_corner(&q_nodes, &opts).expect("quad by_corner");
    patch_glb_json(&q_bytes, |root| {
        let p = &root["meshes"][0]["primitives"][0];
        let id = p["attributes"]["POSITION"].as_u64().expect("pos id") as usize;
        // 6 quads * 4 corners each = 24 vertices (not 36).
        assert_eq!(root["accessors"][id]["count"], 24);
    })
    .expect("patch_glb_json quad");
}

#[test]
fn issue_847_boolean_op_with_uvs_and_corner_map_sphere_box() {
    let mut a = make_sphere(1.0, 32, 16, 1);
    let mut b = make_box(0.8, 0.8, 0.8, 2);
    b.translate(Vec3::new(0.2, 0.1, 0.9));
    for (offset, mesh) in [(0.0_f32, &mut a), (2.0_f32, &mut b)] {
        for f in &mut mesh.faces {
            for &v in &f.verts {
                let p = mesh.verts[v];
                f.uvs.push([offset + p.x as f32, p.z as f32]);
            }
        }
    }

    for op in [BoolOp::Difference, BoolOp::Union, BoolOp::Intersect] {
        let mut samples = Vec::new();
        let (out, ids) =
            boolean_op_with_corner_map(&a, &b, op, Some("tool"), 3, |source, corner| {
                samples.push((source, corner));
            })
            .expect("boolean_op_with_corner_map");
        assert_eq!(out.faces.len(), ids.len());
        assert!(ids.iter().any(|s| matches!(s, BooleanSource::Tool(_))));

        let (out_uv, ids_uv) =
            boolean_op_with_uvs(&a, &b, op, Some("tool"), 3).expect("boolean_op_with_uvs");
        assert_eq!(out.faces.len(), out_uv.faces.len());
        assert_eq!(ids, ids_uv);

        let mut cursor = 0usize;
        for (fi, (&src, f)) in ids.iter().zip(&out.faces).enumerate() {
            let (src_mesh, src_idx, offset) = match src {
                BooleanSource::Base(i) => (&a, i, 0.0_f32),
                BooleanSource::Tool(j) => (&b, j, 2.0_f32),
            };
            assert_eq!(
                f.lineage, src_mesh.faces[src_idx].lineage,
                "lineage mismatch on face {fi}"
            );
            assert_eq!(f.uvs.len(), f.verts.len());
            for (ci, &vi) in f.verts.iter().enumerate() {
                let p = out.verts[vi];
                let expected_uv = [offset + p.x as f32, p.z as f32];
                assert!(
                    (f.uvs[ci][0] - expected_uv[0]).abs() < 2e-6
                        && (f.uvs[ci][1] - expected_uv[1]).abs() < 2e-6,
                    "UV mismatch on op={op:?} face={fi} corner={ci}: {:?} vs {:?}",
                    f.uvs[ci],
                    expected_uv
                );

                let (s_src, sample) = samples[cursor];
                cursor += 1;
                assert_eq!(s_src, src);
                let sf = &src_mesh.faces[src_idx];
                let recon = src_mesh.verts[sf.verts[sample.indices[0]]] * sample.weights[0]
                    + src_mesh.verts[sf.verts[sample.indices[1]]] * sample.weights[1]
                    + src_mesh.verts[sf.verts[sample.indices[2]]] * sample.weights[2];
                assert!(
                    (recon - p).len() < 2e-6,
                    "reconstructed pos error {:.3e}",
                    (recon - p).len()
                );
            }
        }
        assert_eq!(cursor, samples.len());
    }

    // Incomplete UV input is rejected without calling on_corner.
    let mut bad_a = a;
    bad_a.faces[0].uvs.pop();
    let mut called = false;
    assert!(
        boolean_op_with_corner_map(&bad_a, &b, BoolOp::Difference, None, 3, |_, _| {
            called = true;
        })
        .is_err()
    );
    assert!(!called);
}

#[test]
fn issue_847_fan_triangulated_box_preserves_chart_boundaries() {
    let mut a = make_box(2.0, 2.0, 2.0, 1);
    for f in std::mem::take(&mut a.faces) {
        let c = a.add_vert(f.verts.iter().fold(Vec3::ZERO, |p, &v| p + a.verts[v]) * 0.25);
        for k in 0..4 {
            let mut t = f.clone();
            t.verts.clear();
            t.verts
                .extend_from_slice(&[f.verts[k], f.verts[(k + 1) % 4], c]);
            a.faces.push(t);
        }
    }
    let mut b = make_box(0.8, 0.8, 0.8, 2);
    b.translate(Vec3::new(0.2, 0.1, 0.9));
    for (offset, m) in [(0.0_f32, &mut a), (2.0_f32, &mut b)] {
        for f in &mut m.faces {
            for &v in &f.verts {
                let p = m.verts[v];
                f.uvs.push([offset + p.x as f32, p.z as f32]);
            }
        }
    }

    for op in [BoolOp::Difference, BoolOp::Union, BoolOp::Intersect] {
        let (mesh, donors) =
            boolean_op_with_uvs(&a, &b, op, Some("tool"), 3).expect("fan-box boolean_op_with_uvs");
        assert_eq!(mesh.faces.len(), donors.len());
        assert!(donors.iter().any(|s| matches!(s, BooleanSource::Tool(_))));
    }
}

#[test]
fn issue_847_untouched_planar_quads_restored_nonplanar_kept_triangulated() {
    let mut a = make_box(2.0, 2.0, 2.0, 1);
    a.verts[0].z += 0.000002;
    for f in &mut a.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    let mut b = make_box(0.7, 0.6, 0.8, 2);
    b.translate(Vec3::new(0.13, 0.17, 0.9));
    let (out, ids) = boolean_op_with_corner_map(&a, &b, BoolOp::Difference, None, 3, |_, _| {})
        .expect("untouched quad boolean");
    for (i, base_face) in a.faces.iter().enumerate().skip(1) {
        let mut faces = out
            .faces
            .iter()
            .zip(&ids)
            .filter(|(_, s)| **s == BooleanSource::Base(i));
        let first = faces.next().expect("missing base face").0;
        assert_eq!(first.verts.len(), 4, "base face {i} should stay a quad");
        assert_eq!(first.uvs, base_face.uvs);
        assert!(
            faces.next().is_none(),
            "base face {i} should be merged into 1 quad"
        );
    }

    // A visibly nonplanar quad must keep its triangulation diagonal.
    let mut bent = make_box(2.0, 2.0, 2.0, 1);
    bent.verts[0].z += 0.15;
    for f in &mut bent.faces {
        f.uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    }
    let (bent_out, bent_ids) =
        boolean_op_with_corner_map(&bent, &b, BoolOp::Difference, None, 3, |_, _| {})
            .expect("bent quad boolean");
    let bot_faces: Vec<_> = bent_out
        .faces
        .iter()
        .zip(&bent_ids)
        .filter(|(_, s)| **s == BooleanSource::Base(1))
        .collect();
    assert_eq!(
        bot_faces.len(),
        2,
        "nonplanar bottom quad must remain triangulated"
    );
}

#[test]
fn issue_836_hlr_step_and_inplace_boolean_smoke() {
    let mut plate = make_box(12.0, 12.0, 1.0, 1);
    let mut op_id = 2u32;
    for ix in 0..4 {
        for iy in 0..4 {
            let mut hole = make_cylinder(0.4, 2.0, 16, op_id);
            hole.translate(Vec3::new(-4.5 + 3.0 * ix as f64, -4.5 + 3.0 * iy as f64, 0.0));
            plate = sculta_core::boolean::boolean_op(&plate, &hole, BoolOp::Difference, None, op_id)
                .expect("plate hole cut");
            op_id += 1;
        }
    }
    assert!(MeshInvariants::compute(&plate).is_valid_solid());
    let step = String::from_utf8(write_step_bytes(&plate).expect("STEP export")).expect("utf8");
    assert!(step.contains("CLOSED_SHELL"));
    assert!(step.contains("ADVANCED_FACE"));

    let svg_path = std::env::temp_dir().join("sculta_issue_836_smoke.svg");
    write_blueprint_svg_with_options(
        &plate,
        "plate",
        &svg_path,
        Unit::Millimeter,
        &BlueprintOptions::default(),
    )
    .expect("SVG export");
    let svg = std::fs::read_to_string(&svg_path).expect("read svg");
    let _ = std::fs::remove_file(&svg_path);
    assert!(svg.contains("<svg"));
    assert!(svg.contains("</svg>"));
}
