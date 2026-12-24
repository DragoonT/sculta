use super::*;

// Freeze the original sweep independently so candidate lookup changes cannot change the oracle.
fn old_remap(verts: &[Vec3], tol: f64) -> (Vec<Vec3>, Vec<usize>) {
    let nv = verts.len();
    let tol_sq = tol * tol;
    let mut order: Vec<(f64, u32)> = verts
        .iter()
        .enumerate()
        .map(|(i, v)| (v.x, i as u32))
        .collect();
    order.sort_unstable_by(|&(ax, ai), &(bx, bi)| {
        ax.total_cmp(&bx).then_with(|| {
            let va = verts[ai as usize];
            let vb = verts[bi as usize];
            va.y.total_cmp(&vb.y)
                .then_with(|| va.z.total_cmp(&vb.z))
                .then_with(|| ai.cmp(&bi))
        })
    });
    let mut remap = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    for &(_, orig_u32) in &order {
        let orig_i = orig_u32 as usize;
        let p = verts[orig_i];
        let mut found = None;
        let mut k = new_verts.len();
        while k > 0 {
            k -= 1;
            let q = new_verts[k];
            if p.x - q.x > tol {
                break;
            }
            if (p - q).len_sq() <= tol_sq {
                found = Some(k);
                break;
            }
        }
        if let Some(ni) = found {
            remap[orig_i] = ni;
        } else {
            let ni = new_verts.len();
            new_verts.push(p);
            remap[orig_i] = ni;
        }
    }
    (new_verts, remap)
}

fn assert_vertex_bits(actual: &[Vec3], expected: &[Vec3]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_array().map(f64::to_bits),
            b.to_array().map(f64::to_bits),
            "vertex {i}"
        );
    }
}

fn check(verts: &[Vec3], tol: f64) -> (Vec<Vec3>, Vec<usize>) {
    let expected = old_remap(verts, tol);
    let actual = weld_remap(verts, tol);
    assert_eq!(actual.remap, expected.1, "tol={tol:?}, n={}", verts.len());
    assert_vertex_bits(&actual.verts, &expected.0);
    (actual.verts, actual.remap)
}

fn padded(points: &[Vec3], before: usize, total: usize) -> Vec<Vec3> {
    let mut verts: Vec<_> = (0..before)
        .map(|i| Vec3::new(0.0, -8192.0 + 4.0 * i as f64, 64.0))
        .collect();
    verts.extend_from_slice(points);
    while verts.len() < total {
        verts.push(Vec3::new(1e6 + 4.0 * verts.len() as f64, 1e6, 0.0));
    }
    verts
}

#[test]
fn weld_order_matches_total_cmp_at_sign_and_payload_boundaries() {
    let xs = [
        f64::from_bits(0x7ff8_0000_0000_0002),
        -0.0,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        f64::from_bits(0xfff8_0000_0000_0001),
        0.0,
        f64::from_bits(0x7ff8_0000_0000_0001),
        -f64::from_bits(1),
        f64::INFINITY,
        f64::from_bits(0xfff8_0000_0000_0002),
    ];
    // Distinct y coordinates keep every position observable after welding.
    let points: Vec<_> = xs.iter().enumerate().map(|(i, &x)| Vec3::new(x, i as f64, 0.0)).collect();
    check(&points, 1e-6);
}

#[test]
fn latest_representative_wins_not_nearest() {
    let points = [
        Vec3::new(0.0, -0.6, 0.0),
        Vec3::new(0.0, 0.6, 0.0),
        Vec3::new(0.1, -0.3, 0.0),
    ];
    for (before, total) in [
        (0, 3),
        (63, 255),
        (63, 256),
        (64, 256),
        (65, 256),
        (2048, 2051),
    ] {
        let (_, remap) = check(&padded(&points, before, total), 1.0);
        assert_eq!(
            &remap[before..before + 3],
            &[before, before + 1, before + 1]
        );
    }
}

#[test]
fn merged_points_do_not_extend_tolerance_chains() {
    let points = [
        Vec3::ZERO,
        Vec3::new(0.75, 0.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
    ];
    for (before, total) in [
        (0, 3),
        (63, 255),
        (63, 256),
        (64, 256),
        (65, 256),
        (2048, 2051),
    ] {
        let (_, remap) = check(&padded(&points, before, total), 1.0);
        assert_eq!(&remap[before..before + 3], &[before, before, before + 1]);
    }
}

#[test]
fn all_nine_neighbor_cells_preserve_candidates() {
    for dy in -1..=1 {
        for dz in -1..=1 {
            let axis = |d| match d {
                -1 => (-0.125, 0.125),
                0 => (2.0, 2.0),
                _ => (4.125, 3.875),
            };
            let (qy, py) = axis(dy);
            let (qz, pz) = axis(dz);
            let points = [Vec3::new(0.0, qy, qz), Vec3::new(0.125, py, pz)];
            for before in [0, 64, 2048] {
                let (_, remap) = check(
                    &padded(&points, before, if before == 0 { 2 } else { 300 }),
                    1.0,
                );
                assert_eq!(remap[before], remap[before + 1], "cell {dy},{dz}");
            }
        }
    }
}

#[test]
fn y_search_does_not_skip_matches_across_overlapping_x_groups() {
    // Y restarts from zero in the next group, even when the X values compare equal.
    for (x, next) in [(-0.0, 0.0), (8.0, 8.5), (8.0, 9.0)] {
        let points = [
            Vec3::new(-5.0, 0.0, 0.0),
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(x, 100.0, 0.0),
            Vec3::new(next, 0.0, 0.0),
        ];
        let (_, remap) = check(&points, 1.0);
        assert_eq!(remap[1], remap[3]);
    }
}

#[test]
fn isolated_plane_respects_underflow_in_squared_distance() {
    let points = [Vec3::ZERO, Vec3::new(0.0, 2e-200, 0.0)];
    let (_, remap) = check(&points, 1e-200);
    assert_eq!(remap[0], remap[1]);
}

#[test]
fn rounded_distance_and_next_bit_boundaries() {
    let rounded = [Vec3::new(0.0, -2.0f64.powi(-54), 0.0), Vec3::Y];
    for before in [0, 64, 2048] {
        let (_, remap) = check(
            &padded(&rounded, before, if before == 0 { 2 } else { 300 }),
            1.0,
        );
        assert_eq!(remap[before], remap[before + 1]);
    }
    let below_four = f64::from_bits(4.0f64.to_bits() - 1);
    let above_four = f64::from_bits(4.0f64.to_bits() + 1);
    for boundary in [-above_four, -4.0, -below_four, below_four, 4.0, above_four] {
        for distance in [
            f64::from_bits(1.0f64.to_bits() - 1),
            1.0,
            f64::from_bits(1.0f64.to_bits() + 1),
        ] {
            let points = [
                Vec3::new(0.0, boundary, boundary),
                Vec3::new(0.0, boundary + distance, boundary),
            ];
            for before in [0, 64, 2048] {
                check(
                    &padded(&points, before, if before == 0 { 2 } else { 300 }),
                    1.0,
                );
            }
        }
    }
}

#[test]
fn signed_zero_and_nan_payloads_keep_representative_bits() {
    let zeros = [
        Vec3::ZERO,
        Vec3::new(-0.0, 0.0, 0.0),
        Vec3::new(-0.0, -0.0, 0.0),
        Vec3::new(-0.0, -0.0, -0.0),
    ];
    let (verts, remap) = check(&zeros, 1.0);
    assert_vertex_bits(&verts, &[zeros[3]]);
    assert_eq!(remap, vec![0; 4]);
    let payloads = [
        0x7ff8_0000_0000_0001,
        0x7ff8_0000_0000_1234,
        0xfff8_0000_0000_0001,
    ];
    for axis in 0..3 {
        let mut points = zeros.to_vec();
        for bits in payloads {
            let mut v = [0.0; 3];
            v[axis] = f64::from_bits(bits);
            points.push(Vec3::from_array(v));
        }
        for before in [0, 64, 2048] {
            check(
                &padded(
                    &points,
                    before,
                    if before == 0 { points.len() } else { 300 },
                ),
                1.0,
            );
        }
    }
    let points = [Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 2.0, -0.0)];
    let (verts, remap) = check(&padded(&points, 2048, 2100), 1.0);
    assert_eq!(verts[remap[2048]].z.to_bits(), (-0.0f64).to_bits());
}

#[test]
fn exceptional_tolerances_and_coordinates_match_old_sweep() {
    for tol in [
        0.0,
        -0.0,
        -1.0,
        1e-200,
        1e-160,
        1e200,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let points = [
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(1e-170, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ];
        for before in [0, 64, 2048] {
            check(
                &padded(
                    &points,
                    before,
                    if before == 0 { points.len() } else { 300 },
                ),
                tol,
            );
        }
    }
    for value in [1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for axis in 0..3 {
            let mut coords = [0.0; 3];
            coords[axis] = value;
            let p = Vec3::from_array(coords);
            for before in [0, 64, 2048] {
                check(
                    &padded(&[p, p], before, if before == 0 { 2 } else { 300 }),
                    1.0,
                );
            }
        }
    }
}

#[test]
fn safe_quotient_limits_and_normal_tolerance_scales() {
    let bound = 2.0f64.powi(42);
    for base in [
        -bound,
        f64::from_bits((-bound).to_bits() - 1),
        f64::from_bits(bound.to_bits() - 1),
        bound,
        f64::from_bits(bound.to_bits() + 1),
    ] {
        for axis in 1..3 {
            let mut a = [0.0; 3];
            a[axis] = base;
            let mut b = a;
            b[axis] += 0.25;
            check(
                &padded(&[Vec3::from_array(a), Vec3::from_array(b)], 2048, 2100),
                1.0,
            );
        }
    }
    for tol in [f64::MIN_POSITIVE.sqrt(), 1e-100, 1e-6, 1.0, 1e100, 1e150] {
        let points: Vec<_> = (0..300)
            .map(|i| Vec3::new(0.0, i as f64 * 8.0 * tol, 0.0))
            .collect();
        check(&points, tol);
    }
}

#[test]
fn fixed_seed_plane_slab_volume_clusters_and_duplicates() {
    let mut seed = 0x8e3c_9b71_642a_d50fu64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut indexed_cases = 0;
    for n in [0, 1, 63, 64, 65, 255, 256, 257, 512, 2100, 5000] {
        for shape in 0..5 {
            for scale in [1e-100, 1.0, 1e100] {
                let mut points = Vec::new();
                for i in 0..n {
                    let a = random();
                    let b = random();
                    let c = random();
                    let p = match shape {
                        0 => Vec3::new(0.0, a * 100.0, b * 100.0),
                        1 => Vec3::new(a * 0.1, b * 100.0, c * 100.0),
                        2 => Vec3::new(a * 100.0, b * 100.0, c * 100.0),
                        3 => Vec3::new(a, b + (i % 8) as f64 * 4.0, c),
                        _ => Vec3::new((i % 7) as f64, (i % 5) as f64, 0.0),
                    } * scale;
                    points.push(p);
                    if i % 11 == 0 {
                        points.push(p);
                    }
                }
                check(&points, scale);
                indexed_cases += usize::from(weld_remap(&points, scale).indexed_at.is_some());
                points.reverse();
                check(&points, scale);
                indexed_cases += usize::from(weld_remap(&points, scale).indexed_at.is_some());
            }
        }
    }
    assert!(
        indexed_cases > 0,
        "differential corpus must exercise the index"
    );
}

#[test]
fn cleanup_keeps_corner_attributes_aligned_after_multiple_collapses() {
    let mut mesh = PolyMesh::new();
    mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y];
    let mut face = Face::new(vec![0, 0, 1, 1, 1, 2, 3, 3, 0], 17, 0);
    face.uvs = (0..9).map(|i| [i as f32, 0.0]).collect();
    face.colors = (0..9).map(|i| [i as f32 / 8.0; 4]).collect();
    mesh.faces = vec![Face::new(vec![0, 0, 1], 16, 0), face];
    mesh.weld_and_clean(1e-6);
    assert_eq!(mesh.faces.len(), 1);
    let kept = &mesh.faces[0];
    assert_eq!(kept.lineage, 17);
    assert_eq!(kept.verts.as_slice(), &[0, 2, 3, 1]);
    assert_eq!(kept.uvs, [0, 2, 5, 6].map(|i| [i as f32, 0.0]));
    assert_eq!(kept.colors, [0, 2, 5, 6].map(|i| [i as f32 / 8.0; 4]));
}

#[test]
fn cleanup_keeps_actual_corner_attributes_and_mesh_metadata() {
    let points = [
        Vec3::ZERO,
        Vec3::new(0.05, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(1.5, 0.0, 0.0),
    ];
    for before in [0, 64, 2048] {
        let mut mesh = PolyMesh::new();
        mesh.verts = padded(
            &points,
            before,
            if before == 0 { points.len() } else { 300 },
        );
        mesh.materials = vec![
            Material::default(),
            Material {
                name: "weld-contract".into(),
                color: [0.2, 0.4, 0.6, 0.8],
                metallic: 0.3,
                roughness: 0.7,
                emissive: [0.1, 0.3, 0.5],
                emissive_strength: 2.0,
                transmission: 0.6,
                ior: 1.4,
                double_sided: true,
                ..Default::default()
            },
        ];
        mesh.smooth_angle_deg = Some(17.5);
        mesh.weighted_normals = false;
        mesh.pivot = Some(Pivot::Point([2.0, 3.0, 4.0]));
        mesh.surfaces = vec![AnalyticSurface::plane(Vec3::ZERO, Vec3::Z)];
        mesh.next_lineage = 9876;
        let mut face = Face::new(
            vec![before, before + 1, before + 2, before + 3, before],
            42,
            17,
        )
        .with_tag("front")
        .with_tag("custom");
        face.mat_id = 1;
        face.surface = Some(SurfaceRef::new(0, false));
        face.uvs = (0..5).map(|i| [i as f32 + 0.25, -(i as f32)]).collect();
        face.colors = (0..5).map(|i| [i as f32 / 8.0, 0.25, 0.75, 0.5]).collect();
        let mut malformed = face.clone();
        malformed.uvs = vec![[9.0, 8.0]];
        malformed.colors = vec![[0.1, 0.2, 0.3, 0.4]; 2];
        mesh.faces = vec![
            face.clone(),
            malformed.clone(),
            Face::new(vec![before, before + 1, before + 2], 43, 18),
            Face::new(vec![before, before + 4, before + 2], 44, 19),
        ];
        let saved = mesh.clone();
        check(&mesh.verts, 0.1);
        mesh.weld_and_clean(0.1);
        assert_vertex_bits(&mesh.verts, &[points[0], points[3], points[2]]);
        assert_eq!(mesh.faces.len(), 2);
        for actual in &mesh.faces {
            assert_eq!(actual.verts.as_slice(), &[0, 2, 1]);
            assert_eq!(actual.mat_id, 1);
            assert_eq!(actual.tags, face.tags);
            assert_eq!(actual.lineage, 42);
            assert_eq!(actual.op_id, 17);
            assert_eq!(actual.surface, face.surface);
        }
        let uv_bits =
            |uvs: &[[f32; 2]]| uvs.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>();
        let color_bits = |colors: &[[f32; 4]]| {
            colors
                .iter()
                .map(|v| v.map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            uv_bits(&mesh.faces[0].uvs),
            uv_bits(&[face.uvs[0], face.uvs[2], face.uvs[3]])
        );
        assert_eq!(
            color_bits(&mesh.faces[0].colors),
            color_bits(&[face.colors[0], face.colors[2], face.colors[3]])
        );
        assert_eq!(uv_bits(&mesh.faces[1].uvs), uv_bits(&malformed.uvs));
        assert_eq!(
            color_bits(&mesh.faces[1].colors),
            color_bits(&malformed.colors)
        );
        assert_eq!(mesh.materials, saved.materials);
        assert_eq!(mesh.smooth_angle_deg, saved.smooth_angle_deg);
        assert_eq!(mesh.weighted_normals, saved.weighted_normals);
        assert_eq!(mesh.pivot, saved.pivot);
        assert_eq!(mesh.surfaces, saved.surfaces);
        assert_eq!(mesh.next_lineage, saved.next_lineage);
    }
}

#[test]
fn moderate_or_cheap_searches_do_not_pay_for_an_index() {
    for reps in [255, 256, 257, 2047] {
        let points = padded(&[], reps, reps);
        check(&points, 1.0);
        let actual = weld_remap(&points, 1.0);
        assert_eq!(actual.index_attempts, 0);
        assert_eq!(actual.indexed_at, None);
    }
    let cheap_searches: Vec<_> = (0..512)
        .map(|i| Vec3::new((i / 64) as f64 * 2.0, (i % 64) as f64 * 4.0, 0.0))
        .collect();
    for points in [cheap_searches, vec![Vec3::ZERO; 512]] {
        check(&points, 1.0);
        let actual = weld_remap(&points, 1.0);
        assert_eq!(actual.index_attempts, 0);
        assert_eq!(actual.indexed_at, None);
    }
}

#[test]
fn long_x_separated_searches_never_activate_the_index() {
    let points: Vec<_> = (0..3000).map(|i| Vec3::new(i as f64, 0.0, 0.0)).collect();
    check(&points, 1e-6);
    let actual = weld_remap(&points, 1e-6);
    assert_eq!(actual.index_attempts, 0);
    assert_eq!(actual.indexed_at, None);
}

#[test]
fn index_unsafe_domain_keeps_the_full_legacy_scan() {
    let mut points: Vec<_> = (0..100)
        .map(|i| Vec3::new(2.0 * i as f64, 0.0, 0.0))
        .collect();
    points.extend((0..2100).map(|i| Vec3::new(200.0, 2.0 * i as f64, 0.0)));
    check(&points, 0.0);
    let actual = weld_remap(&points, 0.0);
    assert_eq!(actual.index_attempts, 1);
    assert_eq!(actual.indexed_at, None);
}

#[test]
fn a_long_unsuccessful_search_activates_the_index_once() {
    for reps in [2048, 2049, 4096] {
        let points = padded(&[], reps, reps);
        check(&points, 1.0);
        let actual = weld_remap(&points, 1.0);
        assert_eq!(actual.index_attempts, usize::from(reps > 2048));
        assert_eq!(
            actual.indexed_at,
            if reps > 2048 { Some(2048) } else { None }
        );
    }
}

#[test]
fn activated_index_uses_seeded_and_new_representatives() {
    let a = Vec3::new(0.0, -0.6, 0.0);
    let b = Vec3::new(0.0, 0.6, 0.0);
    for (point, representative) in [
        (Vec3::new(0.1, -0.5, 0.0), 2048),
        (Vec3::new(0.1, -0.3, 0.0), 2049),
    ] {
        let points = padded(&[a, b, point], 2048, 2051);
        for _ in 0..8 {
            check(&points, 1.0);
            let actual = weld_remap(&points, 1.0);
            assert_eq!(actual.index_attempts, 1);
            assert_eq!(actual.indexed_at, Some(2048));
            assert_eq!(actual.remap[2050], representative);
        }
    }
    let points = padded(&[Vec3::ZERO, Vec3::new(1.01, 0.0, 0.0)], 2048, 2100);
    let actual = weld_remap(&points, 1.0);
    assert_eq!(actual.indexed_at, Some(2048));
    assert_ne!(actual.remap[2048], actual.remap[2049]);
    check(&points, 1.0);
}

#[test]
fn per_cell_x_break_and_emitted_x_window_keep_older_representatives_out() {
    let points = [
        Vec3::ZERO,
        Vec3::new(3.0, 0.0, 0.0),
        Vec3::new(4.5, 4.0, 0.0),
        Vec3::new(5.0, 0.0, 0.0),
        Vec3::new(10.0, 0.0, 0.0),
    ];
    let input = padded(&points, 2048, 2100);
    let (_, remap) = check(&input, 1.0);
    let actual = weld_remap(&input, 1.0);
    assert_eq!(actual.indexed_at, Some(2048));
    assert_eq!(remap[2048], 2048);
    assert_eq!(remap[2049], 2049);
    assert_eq!(remap[2050], 2050);
    assert_eq!(remap[2051], 2051);
    assert_eq!(remap[2052], 2052);
}

#[test]
fn unsafe_domain_is_validated_once_including_future_points() {
    for tol in [0.0, 1e-200, 1e-160, f64::NAN] {
        let points = padded(&[], 2100, 2100);
        check(&points, tol);
        let actual = weld_remap(&points, tol);
        assert_eq!(actual.index_attempts, 1);
        assert_eq!(actual.indexed_at, None);
    }
    for tol in [-1.0, 1e200, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(WeldIndex::new(&[Vec3::ZERO], tol, &[]).is_none());
        check(&padded(&[], 2100, 2100), tol);
    }
    let beyond = f64::from_bits(2.0f64.powi(42).to_bits() + 1);
    for value in [beyond, -beyond, 1e300, f64::INFINITY, f64::NAN] {
        for axis in 0..3 {
            if axis == 0 && value.is_finite() {
                continue;
            }
            let mut points = padded(&[], 2100, 2100);
            let mut coords = [1e6, 0.0, 0.0];
            coords[axis] = value;
            points.push(Vec3::from_array(coords));
            check(&points, 1.0);
            let actual = weld_remap(&points, 1.0);
            assert_eq!(actual.index_attempts, 1);
            assert_eq!(actual.indexed_at, None);
        }
    }
}

#[test]
fn numerical_fixtures_really_use_the_index_when_safe() {
    let rounded = [Vec3::new(0.0, -2.0f64.powi(-54), 0.0), Vec3::Y];
    for before in [64, 2048] {
        let actual = weld_remap(&padded(&rounded, before, 300), 1.0);
        assert_eq!(
            actual.indexed_at,
            if before == 2048 { Some(2048) } else { None }
        );
        assert_eq!(actual.remap[before], actual.remap[before + 1]);
    }
    for tol in [f64::MIN_POSITIVE.sqrt(), 1e-100, 1.0, 1e100, 1e150] {
        let points: Vec<_> = (0..2100)
            .map(|i| Vec3::new(0.0, i as f64 * 8.0 * tol, 0.0))
            .collect();
        let actual = weld_remap(&points, tol);
        assert_eq!(actual.indexed_at, Some(2048));
    }
    for sign in [-1.0, 1.0] {
        let bound = sign * 2.0f64.powi(42);
        let mut points = padded(&[], 2048, 2048);
        points.extend([Vec3::new(0.0, bound, bound), Vec3::new(0.125, bound, bound)]);
        check(&points, 1.0);
        let actual = weld_remap(&points, 1.0);
        assert!(actual.indexed_at.is_some());
        assert_eq!(actual.remap[2048], actual.remap[2049]);
    }
}

#[test]
fn empty_input_preserves_early_return() {
    check(&[], 1.0);
    let mut mesh = PolyMesh::new();
    mesh.faces.push(Face::new(vec![0, 1, 2], 7, 9));
    mesh.weld_and_clean(1.0);
    assert!(mesh.verts.is_empty());
    assert_eq!(mesh.faces.len(), 1);
    assert_eq!(mesh.faces[0].verts.as_slice(), &[0, 1, 2]);
}
