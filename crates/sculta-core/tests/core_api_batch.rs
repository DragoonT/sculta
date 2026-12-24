use sculta_core::{
    boundary::winding_plan,
    box_grid::box_frame,
    deform::{deform_simple, taper_positions, wave_heights, WaveMotion},
    invariants::MeshInvariants,
    math::Vec3,
    mesh::PolyMesh,
    primitives::{make_box, make_sweep},
};

#[test]
fn issue_900_winding_plan_read_only_and_closed_components() {
    let mut m = make_box(2.0, 3.0, 1.0, 0);
    m.faces[2].verts.reverse();
    let mut loops: Vec<&[usize]> = m.faces.iter().map(|f| f.verts.as_slice()).collect();
    loops.extend([&[8, 9, 10][..], &[8, 9, 11][..]]);
    let p = winding_plan(&loops).unwrap();
    assert!(p.components[0].closed);
    assert!(!p.components[1].closed);
    assert_eq!(p.components[1].faces, [6, 7]);
    assert_eq!(
        p.flip,
        [false, false, true, false, false, false, false, true]
    );
    // Non-manifold edge (3 faces sharing edge (0, 1)) rejected.
    assert!(winding_plan(&[&[0, 1, 2], &[1, 0, 3], &[0, 1, 4]]).is_err());
    // Möbius strip / contradictory cycle rejected.
    assert!(winding_plan(&[&[0, 1, 3, 2], &[2, 3, 5, 4], &[4, 5, 0, 1]]).is_err());
}

#[test]
fn issue_899_masked_shells_keeps_whole_components_with_maps_and_smoothing() {
    let mut m = make_box(2.0, 2.0, 2.0, 1);
    let mut b = make_box(1.0, 3.0, 1.0, 2);
    b.translate(Vec3::new(4.0, 0.0, 0.0));
    b.smooth_angle_deg = Some(38.0);
    b.weighted_normals = true;
    b.faces[0].uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    b.faces[0].colors = vec![[1.0, 0.0, 0.0, 1.0]; 4];
    m.append_mesh(&b);

    let mut mask: Vec<bool> = (0..16).map(|i| i >= 8).collect();
    let (out, vertices, faces) = m.masked_shells(&mask).unwrap();
    assert_eq!(vertices, (8..16).collect::<Vec<_>>());
    assert_eq!(faces, (6..12).collect::<Vec<_>>());
    assert_eq!(out.face_smooth_policy(0), (Some(38.0), true));
    assert_eq!(out.faces[0].uvs, b.faces[0].uvs);
    assert_eq!(out.faces[0].colors, b.faces[0].colors);
    assert_eq!(out.faces[0].lineage, m.faces[6].lineage);
    assert_eq!(out.faces[0].verts, b.faces[0].verts);

    mask[9] = false;
    assert!(m.masked_shells(&mask).is_err());
    assert_eq!(m.faces.len(), 12);

    // Reject empty, full, and isolated-vertex masks.
    assert!(m.masked_shells(&[false; 16]).is_err());
    assert!(m.masked_shells(&[true; 16]).is_err());
    let mut with_iso = m.clone();
    with_iso.add_vert(Vec3::new(9.0, 9.0, 9.0));
    let mut iso_mask: Vec<bool> = (0..17).map(|i| i >= 8).collect();
    assert!(with_iso.masked_shells(&iso_mask).is_err());
    iso_mask[16] = false;
    assert!(with_iso.masked_shells(&iso_mask).is_ok());
}

#[test]
fn issue_895_bounds_positions_anchor_scale_and_extent_shift() {
    let mut m = make_box(2.0, 4.0, 1.0, 1);
    m.translate(Vec3::new(3.0, 1.0, -2.0));
    let anchor = Vec3::new(-0.5, 0.0, 0.0);
    let scale = Vec3::new(1.5, 0.5, 1.0);
    let out = m
        .bounds_positions(anchor, scale, Vec3::new(0.0, 0.25, 0.0))
        .unwrap();
    assert_eq!(out.len(), 8);
    for (p, q) in m.verts.iter().zip(out) {
        assert!((q.x - if p.x == 2.0 { 2.0 } else { 5.0 }).abs() < 1e-12);
        assert!((q.y - if p.y == -1.0 { 1.0 } else { 3.0 }).abs() < 1e-12);
        assert!((q.z - p.z).abs() < 1e-12);
    }
    assert_eq!(m.aabb().max.x, 4.0);
    assert!(m.bounds_positions(anchor, Vec3::ZERO, Vec3::ZERO).is_err());
}

#[test]
fn issue_894_taper_positions_about_local_origin_preserves_order() {
    let mut m = make_box(2.0, 4.0, 1.0, 1);
    m.translate(Vec3::new(3.0, 1.0, 0.0));
    let out = taper_positions(&m, 'Y', -0.4).unwrap();
    assert_eq!(out.len(), 8);
    for (p, q) in m.verts.iter().zip(out) {
        let scale = if p.y < 0.0 { 1.1 } else { 0.7 };
        assert_eq!(p.y, q.y);
        assert!((q.x - scale * p.x).abs() < 1e-12);
        assert!((q.z - scale * p.z).abs() < 1e-12);
    }
    assert!(taper_positions(&m, 'y', -2.0).is_err());
    assert!(taper_positions(&m, 'q', 0.1).is_err());
    let smooth = deform_simple(&m, "taper", 'y', 0.0, 0.4, 4, 2).unwrap();
    assert!(smooth.verts.len() > m.verts.len());
    assert!((smooth.aabb().max.x - 4.4).abs() < 1e-12);
}

#[test]
fn issue_893_wave_heights_truncated_gaussian_and_repeat() {
    let points = [-0.25, 0.0, 0.125, 0.25, 0.5].map(|x| Vec3::new(x, 0.0, 0.0));
    let sample = |w, repeat| {
        wave_heights(
            &points,
            WaveMotion::X,
            Vec3::ZERO,
            0.0,
            w,
            -0.003,
            repeat,
        )
    };
    let z = sample(0.25, false).unwrap();
    assert_eq!([z[0], z[3], z[4]], [0.0; 3]);
    assert!((z[1] + 0.003 * (1.0 - (-0.140625_f32).exp())).abs() < 1e-10);
    assert!(z[1] < z[2] && z[2] < 0.0);
    assert_eq!(sample(0.25, true).unwrap()[4], z[1]);
    assert!(sample(0.0, false).is_err());
}

#[test]
fn issue_892_area_weighted_and_radial_vertex_normals() {
    let mut m = PolyMesh::new();
    for p in [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 3.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 0.0, 1.0],
    ] {
        m.add_vert(Vec3::from_array(p));
    }
    m.add_face(vec![0, 1, 2, 3], 0, None);
    m.add_face(vec![1, 0, 4], 0, None);

    let a = m.area_weighted_vertex_normals().unwrap();
    let expected = Vec3::new(0.0, 1.0, 6.0).normalized();
    assert!((a[0] - expected).len() < 1e-12 && (a[1] - expected).len() < 1e-12);

    let b = m.radial_vertex_normals(Vec3::new(1.0, 1.0, 0.5)).unwrap();
    assert!((b[2] - Vec3::new(9.0, 8.0, -18.0).normalized()).len() < 1e-12);
    assert!(m.radial_vertex_normals(Vec3::ZERO).is_err());

    m.add_vert(Vec3::new(5.0, 2.0, 1.0));
    assert!(m.area_weighted_vertex_normals().is_err());
}

#[test]
fn issue_891_skin_link_path_samples_face_edges_and_rejects_diagonals() {
    let mut m = PolyMesh::new();
    for (x, y) in [(0.0, 0.0), (0.3125, 0.0), (0.3125, 0.25), (0.0, 0.25)] {
        m.add_vert(Vec3::new(x, y, 0.0));
    }
    m.add_face(vec![0, 1, 2, 3], 0, None);
    let r = 0.03125;
    let path = m.skin_link_path([0, 1], r).unwrap();
    assert_eq!(path.len(), 7);
    let mesh = make_sweep(&[(-r, -r), (r, -r), (r, r), (-r, r)], &path, false, 1).unwrap();
    assert_eq!((mesh.verts.len(), mesh.faces.len()), (28, 26));

    let rev = m.skin_link_path([1, 0], 0.020).unwrap();
    assert_eq!(rev.len(), 9);
    assert_eq!(rev[0].to_array(), path[6].to_array());
    assert_eq!(rev[8].to_array(), path[0].to_array());
    assert!(m.skin_link_path([0, 2], r).is_err());
    assert!(m.skin_link_path([0, 1], f64::NAN).is_err());
}

#[test]
fn issue_890_x_segment_transform_fits_beam_preserving_topology() {
    let mut m = make_box(2.0, 1.0, 1.0, 1);
    m.translate(Vec3::new(4.0, 1.0, 2.0));
    let orig_verts = m.verts.clone();
    let a = Vec3::new(3.0, -2.0, 5.0);
    let b = Vec3::new(6.0, 2.0, 5.0);

    let (k, yaw, t) = m.x_segment_transform(a, b).unwrap();
    assert!((k - 2.5).abs() < 1e-12);
    assert!((yaw - 53.13010235415598).abs() < 1e-9);

    m.scale(Vec3::new(k, 1.0, 1.0));
    m.rotate_deg(0.0, 0.0, yaw);
    m.translate(t);
    assert_eq!((m.verts.len(), m.faces.len()), (8, 6));

    let (sy, cy) = yaw.to_radians().sin_cos();
    for (orig, got) in orig_verts.iter().zip(m.verts.iter()) {
        let ep = if (orig.x - 3.0).abs() < 1e-9 { a } else { b };
        let rot_off = Vec3::new(-orig.y * sy, orig.y * cy, orig.z);
        assert!(
            (*got - (ep + rot_off)).len() < 1e-12,
            "corner mismatch: got {got:?}, expected {:?}",
            ep + rot_off
        );
    }

    assert!(m.x_segment_transform(a, a).is_err());
    assert!(m.x_segment_transform(a, Vec3::new(6.0, 2.0, 6.0)).is_err());
}

#[test]
fn issue_889_box_frame_closed_solid_with_source_panels() {
    let mut input = make_box(2.0, 4.0, 8.0, 1);
    input.faces.rotate_left(2);
    input.faces[0].verts.rotate_left(1);
    let frame = box_frame(&input, 0.2, 2).unwrap();
    assert_eq!((frame.mesh.verts.len(), frame.mesh.faces.len()), (40, 48));
    assert!(frame.source_faces.iter().enumerate().all(|(i, &f)| f == i / 8));

    let inv = MeshInvariants::compute(&frame.mesh);
    assert!(inv.is_valid_solid(), "box_frame must be watertight: {inv:?}");
    assert!(inv.signed_volume > 0.0);

    // Width >= shortest side and inward panel rejected.
    assert!(box_frame(&input, 2.0, 2).is_err());
    let mut bad = input.clone();
    bad.faces[0].verts.reverse();
    assert!(box_frame(&bad, 0.2, 2).is_err());
}
