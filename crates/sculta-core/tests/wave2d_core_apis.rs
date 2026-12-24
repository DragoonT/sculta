//! Regression tests for Batch 2B core mesh / ops / quad-ring / bridge APIs
//! (#864, #865, #868, #869, #871, #872, #873).

use sculta_core::{
    bridge::bridge_loops,
    invariants::MeshInvariants,
    math::Vec3,
    mesh::PolyMesh,
    ops::{inset_faces, inset_individual_faces, subsurf_catmull_clark},
    primitives::make_box,
    quad_ring::cut_quad_ring,
    selector::FaceSelector,
    Scene,
};

#[test]
fn issue_864_extrusion_wall_uvs_unfolds_all_walls_and_rejects_bad_charts() {
    let mut scene = Scene::new();
    scene.add_box("p", 2., 2., 1., Vec3::ZERO).unwrap();
    scene.extrude("p", &FaceSelector::Top, 0.5, None).unwrap();
    let m = scene.get_part("p").unwrap();
    let cap = m.faces.iter().position(|f| f.has_tag("cap")).unwrap();
    let chart = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    let walls: Vec<usize> = m
        .faces
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.has_tag("wall").then_some(i))
        .collect();
    assert_eq!(walls.len(), 4);

    let w0 = m.extrusion_wall_uvs(cap, walls[0], &chart).unwrap();
    assert_eq!(w0, [[0., -0.25], [1., -0.25], [1., 0.], [0., 0.]]);
    // Every wall unfolds with exact height 0.25 in UV space.
    for &wf in &walls {
        let uvs = m.extrusion_wall_uvs(cap, wf, &chart).unwrap();
        let d0 = ((uvs[3][0] - uvs[0][0]).hypot(uvs[3][1] - uvs[0][1]) - 0.25).abs();
        let d1 = ((uvs[2][0] - uvs[1][0]).hypot(uvs[2][1] - uvs[1][1]) - 0.25).abs();
        assert!(d0 < 1e-6 && d1 < 1e-6);
    }
    // Reject constant, incomplete, and collinear charts.
    assert!(m.extrusion_wall_uvs(cap, walls[0], &[[0., 0.]; 4]).is_err());
    assert!(m.extrusion_wall_uvs(cap, walls[0], &chart[..3]).is_err());
    assert!(m
        .extrusion_wall_uvs(cap, walls[0], &[[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
        .is_err());
}

#[test]
fn issue_865_inset_individual_faces_preserves_source_order_and_lineage() {
    let mut m = PolyMesh::new();
    for y in 0..=1 {
        for x in 0..=2 {
            m.add_vert(Vec3::new(x as f64, y as f64, 0.));
        }
    }
    m.add_face([0, 1, 4, 3], 0, None);
    m.add_face([1, 2, 5, 4], 0, None);
    let s = FaceSelector::All;
    let per = inset_individual_faces(&m, &s, 0.1, 0., 1).unwrap();
    let region = inset_faces(&m, &s, 0.1, 0., 1).unwrap();
    let inner = |p: &PolyMesh| p.faces.iter().filter(|f| f.has_tag("inner")).count();
    assert_eq!((inner(&per), inner(&region), per.faces.len()), (2, 1, 10));
    for i in 0..2 {
        assert_eq!(per.faces[i * 5 + 4].lineage, m.faces[i].lineage);
    }
    assert!(inset_individual_faces(&m, &s, 0.0, 0., 1).is_err());
}

#[test]
fn issue_868_cut_quad_ring_preserves_ancestry_uvs_and_rejects_diagonals() {
    let mut m = make_box(2., 4., 8., 1);
    for (fi, f) in m.faces.iter_mut().enumerate() {
        let base = fi as f32;
        f.uvs = vec![
            [base, 0.0],
            [base + 1.0, 0.0],
            [base + 1.0, 1.0],
            [base, 1.0]
        ];
    }
    let cut = cut_quad_ring(&m, [0, 4], &[0.25, 0.5], 2).unwrap();
    let out = &cut.mesh;
    assert_eq!((out.verts.len(), out.faces.len(), cut.edges.len()), (16, 14, 8));
    assert_eq!(cut.source_faces.len(), 14);
    assert_eq!(out.verts[8].z, -2.);
    assert_eq!(out.verts[9].z, 0.);
    assert!((MeshInvariants::compute(out).volume - 64.).abs() < 1e-9);
    // Every output face preserves 4 UVs.
    assert!(out.faces.iter().all(|f| f.uvs.len() == 4));
    // Diagonal seed [0, 6] fails.
    assert!(cut_quad_ring(&m, [0, 6], &[0.5], 2).is_err());
    // Unsorted / out-of-range fractions fail.
    assert!(cut_quad_ring(&m, [0, 4], &[0.5, 0.25], 2).is_err());
    assert!(cut_quad_ring(&m, [0, 4], &[0.0, 0.5], 2).is_err());
}

#[test]
fn issue_869_bridge_loops_closed_and_open_rims_with_uvs() {
    let mut m = make_box(2., 2., 2., 1);
    for (fi, f) in m.faces.iter_mut().enumerate() {
        let s = fi as f32;
        f.uvs = vec![[s, 0.], [s + 1., 0.], [s + 1., 1.], [s, 1.]];
    }
    let mut upper = m.clone();
    upper.translate(Vec3::new(0., 0., 4.));
    m.append_mesh(&upper);

    let b = bridge_loops(&m, &[4, 5, 6, 7], &[8, 11, 10, 9], 0, 2).unwrap();
    assert_eq!(b.rails, [[4, 8], [5, 9], [6, 10], [7, 11]]);
    assert_eq!(b.mesh.faces.len(), 14);
    assert_eq!(b.mesh.verts.len(), 16);
    let inv = MeshInvariants::compute(&b.mesh);
    assert!(inv.is_valid_solid());
    assert!((inv.volume - 24.).abs() < 1e-9);

    // Removing both facing caps before bridging gives identical first wall UVs.
    let mut open = m.clone();
    open.faces.retain(|f| {
        let v = f.verts.as_slice();
        v != [4, 5, 6, 7] && v != [8, 11, 10, 9]
    });
    let b_open = bridge_loops(&open, &[4, 5, 6, 7], &[8, 11, 10, 9], 0, 2).unwrap();
    assert_eq!(b_open.mesh.faces[10].uvs, b.mesh.faces[10].uvs);

    // Removing just one cap returns an error.
    let mut one_cap = m.clone();
    one_cap.faces.retain(|f| f.verts.as_slice() != [4, 5, 6, 7]);
    assert!(bridge_loops(&one_cap, &[4, 5, 6, 7], &[8, 11, 10, 9], 0, 2).is_err());
}

#[test]
fn issue_871_dissolve_short_edge_collinear_and_uv_validation() {
    let mut m = make_box(2., 2., 2., 0);
    let a = m.faces[0].verts[0];
    let b = m.faces[0].verts[1];
    let v = m.add_vert(m.verts[a] + (m.verts[b] - m.verts[a]) * 0.125);
    for f in &mut m.faces {
        if let Some(i) = (0..4).find(|&i| {
            let pair = [f.verts[i], f.verts[(i + 1) % 4]];
            pair == [a, b] || pair == [b, a]
        }) {
            f.verts.insert(i + 1, v);
        }
    }
    let (out, map) = m.dissolve_short_edge([v, a], 0.3).unwrap();
    assert_eq!((out.verts.len(), out.faces.len()), (8, 6));
    assert_eq!(map[v], map[a]);
    assert!(m.dissolve_short_edge([v, a], 0.25).is_err());

    // Distinct non-interpolated UV at the removed vertex is rejected.
    let mut bad_uv = m.clone();
    for f in &mut bad_uv.faces {
        let n = f.verts.len();
        f.uvs = vec![[0.0, 0.0]; n];
        if let Some(pos) = f.verts.iter().position(|&x| x == v) {
            f.uvs[pos] = [0.9, 0.9];
        }
    }
    assert!(bad_uv.dissolve_short_edge([v, a], 0.3).is_err());
}

#[test]
fn issue_872_bisect_edges_shared_midpoints_seams_and_rejections() {
    let mut mesh = make_box(2., 4., 6., 0);
    for (fi, f) in mesh.faces.iter_mut().enumerate() {
        let s = fi as f32;
        f.uvs = vec![[s, 0.], [s + 1., 0.], [s + 1., 1.], [s, 1.]];
    }
    let v: Vec<usize> = mesh.faces[0].verts.iter().copied().collect();
    let out = mesh.bisect_edges(&[[v[1], v[0]], [v[1], v[2]]]).unwrap();
    assert_eq!((out.verts.len(), out.faces.len()), (10, 6));
    assert_eq!(out.faces[0].verts.len(), 6);
    assert_eq!(out.faces[0].uvs.len(), 6);
    assert!(MeshInvariants::compute(&out).is_valid_solid());

    // Face diagonal rejected.
    assert!(mesh.bisect_edges(&[[v[0], v[2]]]).is_err());
    // Duplicate reversed edge rejected.
    assert!(mesh.bisect_edges(&[[v[0], v[1]], [v[1], v[0]]]).is_err());
    // Incomplete corner layer rejected.
    let mut bad = mesh.clone();
    bad.faces[0].uvs.pop();
    assert!(bad.bisect_edges(&[[v[0], v[1]]]).is_err());
}

#[test]
fn issue_873_unsubdivide_plan_reverses_catmull_clark_box() {
    let orig = make_box(2., 3., 4., 0);
    let m = subsurf_catmull_clark(&orig, 2, 1);
    assert_eq!(m.unsubdivide_plan(0, 2).unwrap().quads.len(), 24);
    let plan = m.unsubdivide_plan(0, 4).unwrap();
    assert_eq!(
        plan.survivors.iter().map(Vec::len).collect::<Vec<_>>(),
        [50, 26, 14, 8]
    );
    assert_eq!(plan.quads.len(), 6);

    // Every recovered coarse quad matches an original box face up to cyclic rotation.
    let mut idx = sculta_core::mesh::DirectedFaceIndex::new(
        orig.faces.iter().map(|f| f.verts.as_slice()),
    );
    for q in &plan.quads {
        assert!(idx.take(q.as_slice()).is_some(), "coarse quad {q:?} missing");
    }
    // Fifth pass fails (box corners are valence 3, not 4).
    assert!(m.unsubdivide_plan(0, 5).is_err());
    // Missing face (open shell) fails.
    let mut open = m;
    open.faces.pop();
    assert!(open.unsubdivide_plan(0, 2).is_err());
}
