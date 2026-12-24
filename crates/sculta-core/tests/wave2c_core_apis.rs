//! Regression tests for Batch 2A core mesh / UV / boolean / influence APIs
//! (#901, #903, #904, #905, #907, #854, #856, #860, #861, #862, #863).

use sculta_core::{
    boolean::CornerSample,
    box_grid::sharp_box_grid,
    edge_split::split_edge_fans,
    influence::Distance,
    invariants::MeshInvariants,
    math::Vec3,
    mesh::{DirectedFaceIndex, EdgeAdjacency, Face, PolyMesh},
    primitives::make_box,
    uv::indexed_islands,
};

#[test]
fn issue_901_corner_sample_interpolate_attrs_and_normals() {
    let c = CornerSample {
        indices: [2, 0, 1],
        weights: [0.5, 0.5, 0.0],
    };
    let rgba = [[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 0.]];
    assert_eq!(c.interpolate(&rgba), Some([0.5, 0., 0.5, 0.5]));

    let normals = [[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]];
    let n = c.interpolate_normal(&normals).unwrap();
    assert_eq!(
        n,
        [
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.
        ]
    );
    assert!(c.interpolate(&rgba[..2]).is_none());
    assert!(c
        .interpolate_normal(&[[1., 0., 0.], [0., 0., 1.], [-1., 0., 0.]])
        .is_none());

    let hit = CornerSample {
        weights: [1., 0., 0.],
        ..c
    };
    let v = [0.8f32, -0.0, 0.6];
    assert_eq!(
        hit.interpolate_normal(&[normals[0], normals[1], v])
            .unwrap()
            .map(f32::to_bits),
        v.map(f32::to_bits)
    );
    assert_eq!(
        hit.interpolate(&[normals[0], normals[1], v])
            .unwrap()
            .map(f32::to_bits),
        v.map(f32::to_bits)
    );
}

#[test]
fn issue_903_directed_face_index_matches_unique_rotation_and_rejects_reverse_reuse_ambiguity() {
    let source: &[&[usize]] = &[&[5, 2, 7, 3], &[10, 11, 12], &[12, 10, 11]];
    let mut donors = DirectedFaceIndex::new(source.iter().copied());
    // Reversed winding neither matches nor consumes donor 0.
    assert_eq!(donors.take(&[3, 7, 2, 5]), None);
    // Cyclic shift left by 2 matches donor 0.
    assert_eq!(donors.take(&[7, 3, 5, 2]), Some((0, 2)));
    // Second take of donor 0 is rejected.
    assert_eq!(donors.take(&[2, 7, 3, 5]), None);
    // Ambiguous duplicate source ring [10, 11, 12] / [12, 10, 11] is rejected.
    assert_eq!(donors.take(&[11, 12, 10]), None);
}

#[test]
fn issue_904_edge_adjacency_from_loops_and_surface_report() {
    let faces = [[7, 1, 2], [7, 3, 4], [3, 4, 5]];
    let adj = EdgeAdjacency::from_loops(faces.iter().map(|f| f.as_slice()));
    let report = adj.surface_report().unwrap();
    assert_eq!(report.boundary_edges, 7);
    assert_eq!(report.inconsistent_edges, 1);
    assert_eq!(report.overused_edges, 0);
    assert_eq!(report.disconnected_fans, [7]);

    // Three triangles sharing one edge -> 1 overused edge.
    let fan3 = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
    let r3 = EdgeAdjacency::from_loops(fan3.iter().map(|f| f.as_slice()))
        .surface_report()
        .unwrap();
    assert_eq!(r3.overused_edges, 1);
    assert!(r3.disconnected_fans.is_empty());

    // Closed box -> zero issues.
    let b = make_box(2., 2., 2., 0);
    let rb = b.build_adjacency().surface_report().unwrap();
    assert_eq!(
        (
            rb.boundary_edges,
            rb.inconsistent_edges,
            rb.overused_edges,
            rb.disconnected_fans.len()
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn issue_905_indexed_islands_explicit_seams_uv_mismatch_and_validation() {
    let mut m = PolyMesh::new();
    m.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::X + Vec3::Y];
    m.add_face(vec![0, 1, 2], 0, None);
    m.add_face(vec![2, 1, 3], 0, None);
    let uv = [[0., 0.], [1., 0.], [0., 1.], [0., 1.], [1., 0.], [1., 1.]];
    let mut cut = [false; 6];
    assert_eq!(indexed_islands(&m, &uv, &cut).unwrap(), [vec![0, 1]]);

    // Seam marked only on the second triangle splits the island.
    cut[3] = true;
    assert_eq!(indexed_islands(&m, &uv, &cut).unwrap(), [vec![0], vec![1]]);

    // Tiny UV discrepancy splits even with no explicit seam.
    cut[3] = false;
    let mut uv2 = uv;
    uv2[3][0] += 1e-6;
    assert_eq!(indexed_islands(&m, &uv2, &cut).unwrap(), [vec![0], vec![1]]);

    // Missing corner is rejected.
    assert!(indexed_islands(&m, &uv[..5], &cut).is_err());

    // Reversed triangle sharing same directed edge (1 -> 2) is rejected.
    let mut bad = PolyMesh::new();
    bad.verts = m.verts.clone();
    bad.add_face(vec![0, 1, 2], 0, None);
    bad.add_face(vec![1, 2, 3], 0, None);
    assert!(indexed_islands(&bad, &uv, &cut).is_err());
}

#[test]
fn issue_907_soft_weights_edges_and_volume() {
    let mut m = PolyMesh::new();
    m.verts = vec![
        Vec3::new(0., 0., 0.),
        Vec3::new(1., 0., 0.),
        Vec3::new(1., 1., 0.),
        Vec3::new(0., 1., 0.),
        Vec3::new(0., 0., 1.),
    ];
    m.faces.push(Face::new(vec![0, 1, 2, 3], 0, 0));
    assert_eq!(
        m.soft_weights(&[0], 2., Distance::Edges).unwrap(),
        [1., 0.5, 0., 0.5, 0.]
    );
    let vol = m.soft_weights(&[0], 2., Distance::Volume).unwrap();
    assert_eq!(vol[4], 0.5);
    assert!(vol[2] > 0.0);
    // Multiple seeds and invalid inputs.
    assert_eq!(m.soft_weights(&[0, 4], 2., Distance::Edges).unwrap()[4], 1.0);
    assert!(m.soft_weights(&[9], 2., Distance::Edges).is_err());
    assert!(m.soft_weights(&[0], 0.0, Distance::Edges).is_err());
    assert!(m.soft_weights(&[0], f64::NAN, Distance::Volume).is_err());
}

#[test]
fn issue_854_smoothed_positions_simultaneous_and_validation() {
    let mut m = PolyMesh::new();
    for (x, y) in [(0., 0.), (3., 0.), (3., 3.), (0., 3.)] {
        m.add_vert(Vec3::new(x, y, 0.));
    }
    m.add_face(vec![0, 1, 2], 0, None);
    m.add_face(vec![0, 2, 3], 0, None);
    let p = m.smoothed_positions(&[0, 2], 0.25).unwrap();
    assert_eq!(p, [Vec3::new(0.5, 0.5, 0.), Vec3::new(2.5, 2.5, 0.)]);
    assert_eq!(m.verts[0], Vec3::ZERO);

    let rev = m.smoothed_positions(&[2, 0], 0.25).unwrap();
    assert_eq!(rev, [p[1], p[0]]);

    assert!(m.smoothed_positions(&[0, 0], 0.25).is_err());
    assert!(m.smoothed_positions(&[9], 0.25).is_err());
    assert!(m.smoothed_positions(&[0], f64::NAN).is_err());
}

#[test]
fn issue_856_sharp_box_grid_counts_volume_and_rejections() {
    let m = make_box(2., 3., 5., 0);
    let g = sharp_box_grid(&m, 4, 0.9, 1).unwrap();
    let mut counts = [0usize; 6];
    for (i, &source) in g.source_faces.iter().enumerate() {
        counts[source] += 1;
        assert!(g.mesh.face_normal(i).dot(m.face_normal(source)) > 0.99999);
    }
    let inv = MeshInvariants::compute(&g.mesh);
    assert!(inv.is_valid_solid());
    assert!((inv.signed_volume - 30.).abs() < 1e-9);
    assert_eq!(g.mesh.verts.len(), 512);
    assert_eq!(g.mesh.faces.len(), 510);
    assert_eq!(g.mesh.faces.len(), g.source_faces.len());
    let mut sorted_counts = counts;
    sorted_counts.sort_unstable();
    assert_eq!(sorted_counts, [45, 45, 75, 75, 135, 135]);

    // Boundary on lattice sample (fill=0.5) rejected.
    assert!(sharp_box_grid(&m, 4, 0.5, 1).is_err());
    // Depth out of 1..=7 rejected.
    assert!(sharp_box_grid(&m, 0, 0.9, 1).is_err());
    assert!(sharp_box_grid(&m, 8, 0.9, 1).is_err());
    // Reversed panel rejected.
    let mut rev_box = m;
    rev_box.faces[0].verts.reverse();
    assert!(sharp_box_grid(&rev_box, 4, 0.9, 1).is_err());
}

#[test]
fn issue_860_and_861_split_edge_fans_and_weld_selected() {
    let m = make_box(2., 3., 5., 0);
    let ring0 = &m.faces[0].verts;
    let edges0: Vec<_> = (0..4).map(|i| (ring0[i], ring0[(i + 1) % 4])).collect();
    let cut0 = split_edge_fans(&m, &edges0).unwrap();
    let inv0 = MeshInvariants::compute(&cut0.mesh);
    assert_eq!(
        (cut0.mesh.verts.len(), inv0.boundary_edges, inv0.components),
        (12, 8, 2)
    );
    // Isolated single edge on closed box cannot be split solely by duplicating vertices.
    assert!(split_edge_fans(&m, &[(ring0[0], ring0[1])]).is_err());

    // #861 round-trip with split_edge_fans on last face.
    let ring = &m.faces.last().unwrap().verts;
    let edges: Vec<_> = (0..4).map(|i| (ring[i], ring[(i + 1) % 4])).collect();
    let cut = split_edge_fans(&m, &edges).unwrap();
    let mut seam = cut.mesh;
    for p in &mut seam.verts[8..] {
        p.z += 0.0004;
    }
    let ids: Vec<_> = (8..12).chain(ring.iter().copied()).collect();
    assert_eq!(seam.weld_selected(&ids, 0.0001).unwrap().0.verts.len(), 12);
    let (fixed, map) = seam.weld_selected(&ids, 0.0005).unwrap();
    assert_eq!(fixed.verts, m.verts);
    assert_eq!(map, cut.source_vertices);
    assert!(MeshInvariants::compute(&fixed).is_valid_solid());

    // Invalid tolerance / index / collapsed face rejected.
    assert!(seam.weld_selected(&ids, f64::NAN).is_err());
    assert!(seam.weld_selected(&[99], 0.01).is_err());
    assert!(m.weld_selected(&[0, 1, 2, 3], 10.0).is_err());
}

#[test]
fn issue_862_symmetric_positions_pairing_and_rejections() {
    let mut m = PolyMesh::new();
    m.verts = vec![Vec3::new(1., 0., -2.), Vec3::new(1., 0., 2.25)];
    let out = m.symmetric_positions(&[1, 0], 'Z', 0.25, 0.25).unwrap();
    assert_eq!((out[0].z, out[1].z), (2.0625, -2.0625));
    assert!(m.symmetric_positions(&[1, 0], 'Z', 0.249, 0.25).is_err());

    // Ambiguous unselected neighbor rejected.
    let mut m2 = m.clone();
    m2.verts.push(Vec3::new(1., 0., 2.1));
    assert!(m2.symmetric_positions(&[1, 0], 'Z', 0.25, 0.5).is_err());
    // Duplicate index / nonfinite factor / missing partner rejected.
    assert!(m.symmetric_positions(&[0, 0], 'Z', 0.25, 0.5).is_err());
    assert!(m.symmetric_positions(&[1, 0], 'Z', 0.25, f64::NAN).is_err());
    assert!(m.symmetric_positions(&[0], 'Z', 0.25, 0.5).is_err());
}

#[test]
fn issue_863_planar_face_positions_exact_projection() {
    let mut m = PolyMesh::new();
    m.verts = vec![
        Vec3::new(0., 0., 0.),
        Vec3::new(3., 0., 0.),
        Vec3::new(2., 2., 0.4),
        Vec3::new(0., 1., 0.),
    ];
    m.add_face([0, 1, 2, 3], 0, None);
    let full = m.planar_face_positions(0, 1.).unwrap();
    let half = m.planar_face_positions(0, 0.5).unwrap();
    assert!((full[2].z - 0.326_829_268_292_683).abs() < 1e-12);
    assert!((half[2].z - 0.363_414_634_146_341_5).abs() < 1e-12);
    assert_eq!(m.verts[2].z, 0.4);
    assert!(m.planar_face_positions(1, 1.0).is_err());
    assert!(m.planar_face_positions(0, f64::NAN).is_err());
}
