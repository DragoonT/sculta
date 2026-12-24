use sculta_core::{
    invariants::MeshInvariants,
    math::Vec3,
    mesh::{Material, PolyMesh},
    ops::{
        bevel_edge_pairs_clamped, bevel_edge_pairs_profiled, bevel_vertices,
        bevel_vertices_profile, BevelMeasure, BevelUvCorner, VertexCapCharts,
    },
    primitives::{make_box, make_cone},
};

#[test]
fn issue_833_uniform_clamped_edge_bevel_returns_exact_applied_offset() {
    let m = make_box(2.0, 5.0, 7.0, 0);
    let edges = [(0, 4), (1, 5), (2, 6)];
    let (b, sizes) =
        bevel_edge_pairs_clamped(&m, &edges, 1.4, BevelMeasure::Offset, 1, 0.0001, 1)
            .expect("clamped edge bevel");
    assert_eq!(sizes.requested, 1.4);
    let contact = sizes.contact.expect("contact limit");
    assert!((contact - 1.0).abs() < 1e-12, "contact={contact}");
    assert!(
        (sizes.applied - 0.9999).abs() < 1e-12,
        "applied={}",
        sizes.applied
    );
    assert_eq!(b.faces.len(), m.faces.len() + 3);
    assert!(MeshInvariants::compute(&b).is_valid_solid());

    // Verify all three bevel strips sit at exact offset 0.9999 from their original vertical edges.
    for (ei, &(u, v)) in edges.iter().enumerate() {
        let strip = &b.faces[m.faces.len() + ei];
        let a = m.verts[u];
        let dir = (m.verts[v] - a).normalized();
        for &vi in &strip.verts {
            let p = b.verts[vi];
            let perp = (p - a) - dir * (p - a).dot(dir);
            assert!(
                (perp.len() - 0.9999).abs() < 1e-9,
                "strip {ei} offset {:.12} != 0.9999",
                perp.len()
            );
        }
    }
}

#[test]
fn issue_833_two_endpoint_vertex_bevel_percent_clamping() {
    let mut m = make_box(2.0, 5.0, 7.0, 0);
    for (i, f) in m.faces.iter_mut().enumerate() {
        for &v in &f.verts {
            let p = m.verts[v];
            f.uvs.push([10.0 * i as f32 + p.x as f32, p.y as f32]);
            f.colors.push([i as f32 / 8.0, 0.25, 0.5, 1.0]);
        }
    }

    // Without clamping, 70% exceeds the 50% two-ended contact limit and fails.
    assert!(bevel_vertices(&m, &[0, 1], 70.0, BevelMeasure::Percent, None, 1).is_err());

    let (b, s) = bevel_vertices(&m, &[0, 1], 70.0, BevelMeasure::Percent, Some(0.0001), 1)
        .expect("clamped vertex bevel");
    assert_eq!(s.requested, 70.0);
    assert!((s.contact.expect("contact") - 50.0).abs() < 1e-12);
    assert!((s.applied - 49.995).abs() < 1e-12);
    assert_eq!(b.verts.len(), 12);
    assert_eq!(b.faces.len(), 8);
    assert!(MeshInvariants::compute(&b).is_valid_solid());
}

#[test]
fn issue_837_per_strip_materials_and_strip_samples() {
    let mut m = make_box(2.0, 2.0, 2.0, 0);
    m.add_material(Material::default());
    m.add_material(Material::default());
    m.faces[2].mat_id = 1;
    for (i, f) in m.faces.iter_mut().enumerate() {
        for &v in &f.verts {
            let p = m.verts[v];
            let u = if i == 5 { p.y + 1.0 } else { 1.0 - p.x };
            f.uvs.push([10.0 * i as f32 + u as f32, p.z as f32]);
            f.colors.push([i as f32 / 8.0, 0.0, 0.0, 1.0]);
        }
    }

    let (out3, _) =
        bevel_edge_pairs_profiled(&m, &[(1, 5)], 0.2, BevelMeasure::Offset, 3, 0.5, None, 7)
            .expect("3-seg strip bevel");
    assert!(MeshInvariants::compute(&out3).is_valid_solid());
    let q: Vec<[Vec3; 4]> = out3.faces[6..]
        .iter()
        .map(|f| std::array::from_fn(|k| out3.verts[f.verts[k]]))
        .collect();
    let charts = VertexCapCharts::new(&m).expect("charts");
    let layers = charts.strip_samples(1, 5, &q).expect("strip_samples");
    assert_eq!(
        layers.iter().map(|s| s.face).collect::<Vec<_>>(),
        vec![2, 2, 5]
    );
    assert_eq!(
        out3.faces[6..].iter().map(|f| f.mat_id).collect::<Vec<_>>(),
        vec![1, 1, 0]
    );

    // 4 segments: split [1, 1, 0, 0].
    let (out4, _) =
        bevel_edge_pairs_profiled(&m, &[(1, 5)], 0.2, BevelMeasure::Offset, 4, 0.5, None, 7)
            .expect("4-seg strip bevel");
    assert!(MeshInvariants::compute(&out4).is_valid_solid());
    assert_eq!(
        out4.faces[6..].iter().map(|f| f.mat_id).collect::<Vec<_>>(),
        vec![1, 1, 0, 0]
    );

    // Broken rail is rejected.
    let mut broken = q.clone();
    broken[1][0] += Vec3::new(0.5, 0.0, 0.0);
    assert!(charts.strip_samples(1, 5, &broken).is_err());

    // Reversed traversal succeeds and matches donor colors.
    let rev_q: Vec<[Vec3; 4]> = q.into_iter().rev().collect();
    let rev_layers = charts.strip_samples(1, 5, &rev_q).expect("reversed strip");
    assert_eq!(
        rev_layers.iter().map(|s| s.face).collect::<Vec<_>>(),
        vec![5, 2, 2]
    );
}

#[test]
fn issue_837_merge_corner_uvs_and_strip_layer_mask() {
    // merge_corner_uvs exact threshold check from #837.
    let mut m = make_box(2.0, 2.0, 2.0, 0);
    for f in &mut m.faces {
        f.uvs = vec![[0.0, 0.0]; f.verts.len()];
    }
    let set_uv = |mesh: &mut PolyMesh, fi: usize, vi: usize, uv: [f32; 2]| {
        let pos = mesh.faces[fi]
            .verts
            .iter()
            .position(|&x| x == vi)
            .expect("v in face");
        mesh.faces[fi].uvs[pos] = uv;
    };
    set_uv(&mut m, 0, 5, [0.0, 0.0]);
    set_uv(&mut m, 2, 5, [0.0001, 0.0001]);
    set_uv(&mut m, 5, 5, [0.00021, 0.0]);

    let charts = VertexCapCharts::new(&m).expect("charts");
    let mut corners = vec![
        BevelUvCorner {
            out_vert: 10,
            src_vert: 5,
            src_face: 0,
            uv: [0.0, 1.0],
        },
        BevelUvCorner {
            out_vert: 10,
            src_vert: 5,
            src_face: 2,
            uv: [1.0, 0.0],
        },
        BevelUvCorner {
            out_vert: 10,
            src_vert: 5,
            src_face: 5,
            uv: [0.25, 0.75],
        },
        BevelUvCorner {
            out_vert: 11,
            src_vert: 5,
            src_face: 0,
            uv: [0.1, 0.2],
        },
    ];
    charts
        .merge_corner_uvs(&mut corners)
        .expect("merge_corner_uvs");
    assert_eq!(corners[0].uv, [0.5, 0.5]);
    assert_eq!(corners[1].uv, [0.5, 0.5]);
    assert_eq!(corners[2].uv, [0.25, 0.75]);
    assert_eq!(corners[3].uv, [0.1, 0.2]);

    // Conflicting src_vert and non-finite UV rejected.
    let mut conflict = vec![
        BevelUvCorner {
            out_vert: 10,
            src_vert: 5,
            src_face: 0,
            uv: [0.0, 0.0],
        },
        BevelUvCorner {
            out_vert: 10,
            src_vert: 4,
            src_face: 0,
            uv: [0.0, 0.0],
        },
    ];
    assert!(charts.merge_corner_uvs(&mut conflict).is_err());
    let mut nan_c = vec![BevelUvCorner {
        out_vert: 10,
        src_vert: 5,
        src_face: 0,
        uv: [f32::NAN, 0.0],
    }];
    assert!(charts.merge_corner_uvs(&mut nan_c).is_err());

    // strip_layer_mask exact propagation check from #837.
    let mut m2 = make_box(2.0, 2.0, 2.0, 0);
    for f in &mut m2.faces {
        f.uvs = vec![[0.0, 0.0]; f.verts.len()];
    }
    set_uv(&mut m2, 2, 5, [0.25, 0.5]);
    let charts2 = VertexCapCharts::new(&m2).expect("charts2");
    let mask = charts2
        .strip_layer_mask(&[(6, 7), (1, 5), (0, 3), (5, 6)])
        .expect("strip_layer_mask");
    assert_eq!(mask.seams, vec![false, true, false, false]);
    assert_eq!(mask.independent_samples, vec![true, true, false, true]);

    let mask_disc = charts2
        .strip_layer_mask(&[(6, 7), (1, 5), (0, 3)])
        .expect("disconnected mask");
    assert_eq!(mask_disc.independent_samples, vec![false, true, false]);

    // Reversed duplicate and missing edge rejected.
    assert!(charts2.strip_layer_mask(&[(1, 5), (5, 1)]).is_err());
    assert!(charts2.strip_layer_mask(&[(0, 6)]).is_err());
}

#[test]
fn issue_837_junction_materials_and_samples() {
    let mut m = make_box(2.0, 2.0, 2.0, 0);
    for _ in 0..6 {
        m.add_material(Material::default());
    }
    for (i, f) in m.faces.iter_mut().enumerate() {
        f.mat_id = i as u16;
        for &v in &f.verts {
            let p = m.verts[v];
            f.uvs.push([10.0 * i as f32 + p.x as f32, p.y as f32]);
            f.colors.push([i as f32 / 8.0, 0.0, 0.0, 1.0]);
        }
    }

    // n = 2 -> patch after strips has material IDs [2, 0, 5]
    let (out2, _) = bevel_edge_pairs_profiled(
        &m,
        &[(1, 5), (4, 5), (5, 6)],
        0.2,
        BevelMeasure::Offset,
        2,
        0.5,
        None,
        7,
    )
    .expect("n=2 junction");
    assert!(MeshInvariants::compute(&out2).is_valid_solid());
    let patch2_start = 6 + 3 * 2;
    let mats2: Vec<u16> = out2.faces[patch2_start..]
        .iter()
        .map(|f| f.mat_id)
        .collect();
    assert_eq!(mats2, vec![2, 0, 5]);

    // n = 3 -> patch after strips has material IDs [2, 2, 0, 0, 5, 0, 0]
    let (out3, _) = bevel_edge_pairs_profiled(
        &m,
        &[(1, 5), (4, 5), (5, 6)],
        0.2,
        BevelMeasure::Offset,
        3,
        0.5,
        None,
        7,
    )
    .expect("n=3 junction");
    assert!(MeshInvariants::compute(&out3).is_valid_solid());
    let patch3_start = 6 + 3 * 3;
    let mats3: Vec<u16> = out3.faces[patch3_start..]
        .iter()
        .map(|f| f.mat_id)
        .collect();
    assert_eq!(mats3, vec![2, 2, 0, 0, 5, 0, 0]);

    // Single-segment continuous vs seam junction_samples check from #837.
    let mut m_cont = make_box(2.0, 2.0, 2.0, 0);
    for (i, f) in m_cont.faces.iter_mut().enumerate() {
        f.mat_id = i as u16;
        for &v in &f.verts {
            let p = m_cont.verts[v];
            f.uvs.push([(p.x + p.z) as f32, p.y as f32]);
            f.colors.push([0.5, 0.5, 0.5, 1.0]);
        }
    }
    let (out1, _) = bevel_edge_pairs_profiled(
        &m_cont,
        &[(1, 5), (4, 5), (5, 6)],
        0.2,
        BevelMeasure::Offset,
        1,
        0.5,
        None,
        7,
    )
    .expect("n=1 junction");
    let last_face = out1.faces.last().expect("corner face");
    let grid: Vec<Vec<Vec3>> = vec![last_face.verts.iter().map(|&vi| out1.verts[vi]).collect()];
    let charts_cont = VertexCapCharts::new(&m_cont).expect("charts_cont");
    let js = charts_cont
        .junction_samples(5, &[4, 1, 6], 1, &grid)
        .expect("junction_samples continuous");
    assert_eq!(js.len(), 1);
    assert_eq!(js[0].face, 0);
    assert_eq!(js[0].uvs.len(), 3);
    // Reversed spokes are rejected.
    assert!(charts_cont
        .junction_samples(5, &[6, 1, 4], 1, &grid)
        .is_err());

    // Adding 4 to U at face 0 corner 1 creates a seam and switches all 3 samples to face 0's island.
    m_cont.faces[0].uvs[1][0] += 4.0;
    let charts_seam = VertexCapCharts::new(&m_cont).expect("charts_seam");
    let js_seam = charts_seam
        .junction_samples(5, &[4, 1, 6], 1, &grid)
        .expect("junction_samples seam");
    assert_eq!(js_seam[0].face, 0);
    assert!(js_seam[0].uvs.iter().all(|uv| uv[0] > 4.0));
}

#[test]
fn issue_834_vertex_bevel_single_island_and_profiles() {
    let make_sheared = || {
        let mut m = make_box(2.0, 4.0, 3.0, 0);
        m.clear_surfaces();
        for p in &mut m.verts[4..] {
            p.x += 0.4;
            p.y += 0.6;
        }
        m.faces.swap(1, 4);
        m.add_material(Material::default());
        let slot = m.add_material(Material {
            name: "floor".into(),
            ..Default::default()
        });
        for (i, face) in m.faces.iter_mut().enumerate() {
            for &v in &face.verts {
                let p = m.verts[v];
                face.uvs.push([p.x as f32 + 10.0 * i as f32, p.y as f32]);
                face.colors.push([i as f32 / 10.0, 0.0, 0.0, 1.0]);
            }
        }
        m.faces[4].mat_id = slot;
        (m, slot)
    };

    // Single-segment vertex bevel: cap uses face 4 (slot 1) with exact projected UVs.
    let (m, slot) = make_sheared();
    let (b, _) = bevel_vertices(&m, &[0], 0.25, BevelMeasure::Offset, None, 1)
        .expect("single-seg vertex bevel");
    assert!(MeshInvariants::compute(&b).is_valid_solid());
    let cap = &b.faces[6];
    assert_eq!(cap.mat_id, slot);
    assert_eq!(cap.uvs.len(), 3);
    let expected_uvs = [[39.0_f32, -1.75], [39.25, -2.0], [39.03241, -1.9513847]];
    for exp in expected_uvs {
        assert!(
            cap.uvs
                .iter()
                .any(|u| (u[0] - exp[0]).abs() < 1e-4 && (u[1] - exp[1]).abs() < 1e-4),
            "expected UV {exp:?} missing from {:?}",
            cap.uvs
        );
    }

    // Multi-segment profiles: shape=0.5 (outward), 0.125 (inward), and 0.0 (inward square).
    for shape in [0.5_f64, 0.125, 0.0] {
        let r = bevel_vertices_profile(&m, &[0], 0.25, BevelMeasure::Offset, None, 3, shape, 1)
            .unwrap_or_else(|e| panic!("shape={shape} failed: {e}"));
        assert!(MeshInvariants::compute(&r.mesh).is_valid_solid());
        let p = &r.patches[0];
        assert_eq!(p.first_face, 6);
        assert_eq!(p.donors, vec![4, 4, 2, 2, 1, 1, 4]);
        // Center triangle stays on face 4's UV island (u in [38, 41], mat_id = slot).
        let center = &r.mesh.faces[12];
        assert_eq!(center.mat_id, slot);
        assert!(
            center.uvs.iter().all(|u| u[0] > 38.5 && u[0] < 41.5),
            "shape={shape} center uvs escaped island 4: {:?}",
            center.uvs
        );
    }

    // Outward square (shape = 1.0) retraces cut edges and is rejected.
    assert!(bevel_vertices_profile(&m, &[0], 0.25, BevelMeasure::Offset, None, 3, 1.0, 1).is_err());

    // Two adjacent 3-segment cuts on a box -> 30 vertices, 20 faces.
    let box_m = make_box(2.0, 2.0, 2.0, 0);
    let r2 = bevel_vertices_profile(&box_m, &[0, 1], 0.25, BevelMeasure::Offset, None, 3, 0.5, 1)
        .expect("two adjacent 3-seg vertex cuts");
    assert!(MeshInvariants::compute(&r2.mesh).is_valid_solid());
    assert_eq!(r2.mesh.verts.len(), 30);
    assert_eq!(r2.mesh.faces.len(), 20);

    // 4-segment cut on a pentagonal pyramid apex -> 36 vertices, 26 faces.
    let pyr = make_cone(1.0, 0.0, 2.0, 5, 0);
    let apex = pyr
        .verts
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.z.total_cmp(&b.1.z))
        .expect("apex")
        .0;
    let r_pyr = bevel_vertices_profile(&pyr, &[apex], 0.3, BevelMeasure::Offset, None, 4, 0.5, 1)
        .expect("4-seg pentagonal pyramid apex");
    assert!(MeshInvariants::compute(&r_pyr.mesh).is_valid_solid());
    assert_eq!(r_pyr.mesh.verts.len(), 36);
    assert_eq!(r_pyr.mesh.faces.len(), 26);

    // 4-segment inward square (shape = 0.0) on unit corner hits exact X+Y, Y+Z, Z+X midpoints.
    let unit = make_box(2.0, 2.0, 2.0, 0);
    let r_sq = bevel_vertices_profile(&unit, &[0], 0.5, BevelMeasure::Offset, None, 4, 0.0, 1)
        .expect("4-seg inward square");
    assert!(MeshInvariants::compute(&r_sq.mesh).is_valid_solid());
    let v0 = unit.verts[0]; // (-1, -1, -1)
    for expected_mid in [
        v0 + Vec3::new(0.5, 0.5, 0.0),
        v0 + Vec3::new(0.0, 0.5, 0.5),
        v0 + Vec3::new(0.5, 0.0, 0.5),
    ] {
        assert!(
            r_sq.mesh
                .verts
                .iter()
                .any(|&p| (p - expected_mid).len() < 1e-9),
            "inward square missing midpoint {expected_mid:?}"
        );
    }

    // 4-segment unit 3-edge corner with shape = 0.125 satisfies x^(2/3) + y^(2/3) + z^(2/3) = 1.
    let (u_ast, _) = bevel_edge_pairs_profiled(
        &unit,
        &[(1, 5), (4, 5), (5, 6)],
        0.5,
        BevelMeasure::Offset,
        4,
        0.125,
        None,
        7,
    )
    .expect("4-seg shape=0.125 corner");
    assert!(MeshInvariants::compute(&u_ast).is_valid_solid());
    let origin = Vec3::new(0.5, -0.5, 0.5);
    let patch_start = 6 + 3 * 4;
    for f in &u_ast.faces[patch_start..] {
        for &vi in &f.verts {
            let p = u_ast.verts[vi] - origin;
            let x = (p.x / 0.5).abs();
            let y = (-p.y / 0.5).abs();
            let z = (p.z / 0.5).abs();
            let res = (x.powf(2.0 / 3.0) + y.powf(2.0 / 3.0) + z.powf(2.0 / 3.0) - 1.0).abs();
            assert!(
                res < 2e-7,
                "astroid residual {res:.3e} >= 2e-7 at ({x}, {y}, {z})"
            );
        }
    }
}
