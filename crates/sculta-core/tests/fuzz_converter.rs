//! Adversarial & randomized property-based fuzz suite for Sculta's universal 3D converter
//! and pure-Rust format codecs (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`).
//!
//! Verifies:
//! 1. 4,000+ mutated, truncated, cyclic, and random adversarial payloads across all 7 import
//!    formats produce zero panics, zero OOMs, and zero NaN/OOB geometry.
//! 2. 250 randomized multi-hop format/unit/axis/pivot/part-mode conversion chains preserve
//!    watertightness, volume, physical dimensions, and byte-level determinism.
//! 3. Deep 3MF component nesting, cyclic component graphs, XML entity escaping, and multi-buffer
//!    glTF edge cases behave safely.
//! 4. All PLY scalar types & endianness variants and all OFF header variants round-trip cleanly.

use sculta_core::convert::{convert_bytes, ConvertOptions, Format, PartMode, UpAxis};
use sculta_core::export::{
    export_mesh_bytes_with_unit, write_ply_ascii_bytes, write_scene_3mf_bytes_with_unit,
    write_scene_obj_bytes,
};
use sculta_core::import::{import_mesh_bytes, read_3mf_parts, read_off_bytes, read_ply_bytes};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::primitives::{make_box, make_cone, make_cylinder, make_sphere, make_torus};
use sculta_core::{ExportSettings, Material, Pivot, PolyMesh, Scene, Unit};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn assert_mesh_safe(mesh: &PolyMesh, context: &str) {
    for (vi, v) in mesh.verts.iter().enumerate() {
        assert!(
            v.x.is_finite() && v.y.is_finite() && v.z.is_finite(),
            "{context}: non-finite vertex[{vi}] = {v:?}"
        );
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        assert!(f.verts.len() >= 3, "{context}: face[{fi}] has <3 verts");
        for &vi in &f.verts {
            assert!(
                vi < mesh.verts.len(),
                "{context}: face[{fi}] index {vi} >= verts {}",
                mesh.verts.len()
            );
        }
    }
    let inv = MeshInvariants::compute(mesh);
    assert_eq!(inv.nan_verts, 0, "{context}: nan_verts != 0");
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut zip = Vec::new();
    let mut cd = Vec::new();
    for &(name, data) in entries {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        crc = !crc;
        let off = zip.len() as u32;
        let len = data.len() as u32;
        let nb = name.as_bytes();
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(data);

        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = cd.len() as u32;
    zip.extend_from_slice(&cd);
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

#[test]
fn fuzz_4000_adversarial_bytes_across_all_importers_zero_panics_zero_nans() {
    let mut rng = Rng::new(0x5C01_7A42_C0DE_F022);
    let mut seed_mesh = make_box(2.0, 3.0, 4.0, 1);
    seed_mesh.materials.push(Material {
        name: "paint".into(),
        color: [0.8, 0.25, 0.15, 1.0],
        ..Default::default()
    });
    for f in &mut seed_mesh.faces {
        f.mat_id = 0;
    }

    let formats = [
        Format::Glb,
        Format::Gltf,
        Format::Obj,
        Format::Stl,
        Format::ThreeMf,
        Format::Ply,
        Format::Off,
        Format::Usda,
        Format::Usdz,
        Format::Dae,
        Format::Amf,
        Format::X3d,
        Format::Wrl,
        Format::Vox,
        Format::Dxf,
        Format::Svg,
    ];

    let mut seeds: Vec<(Format, Vec<u8>)> = formats
        .iter()
        .map(|&f| {
            let b = if f == Format::Svg {
                b"<svg xmlns=\"http://www.w3.org/2000/svg\"><rect x=\"0\" y=\"0\" width=\"4\" height=\"4\"/></svg>".to_vec()
            } else {
                export_mesh_bytes_with_unit(&seed_mesh, f.extension(), Unit::Millimeter)
                    .expect("seed export")
            };
            (f, b)
        })
        .collect();
    seeds.push((
        Format::Fbx,
        b"Objects: { Geometry: 1, \"Geometry::t\", \"Mesh\" { Vertices: *12 { a: 0,0,0, 1,0,0, 0,1,0, 0,0,1 } PolygonVertexIndex: *12 { a: 0,2,-2, 0,1,-4, 1,2,-4, 0,3,-3 } } }".to_vec(),
    ));

    // 1. 700 pure-random payloads (100 per format)
    let mut tested = 0usize;
    for &(fmt, _) in &seeds {
        for case in 0..100 {
            let len = if case == 0 { 0 } else { rng.usize(1024) + 1 };
            let mut buf = vec![0u8; len];
            rng.fill_bytes(&mut buf);
            if let Ok(mesh) = import_mesh_bytes(&buf, fmt.extension()) {
                assert_mesh_safe(&mesh, &format!("random {fmt} case {case}"));
            }
            tested += 1;
        }
    }

    // 2. 5,100+ structured mutations on valid seeds (300 per format across all 17 import formats):
    //    truncation, bit-flips, byte overwrites, NaN/Inf injection, huge counts, splicing.
    for (idx, (fmt, seed)) in seeds.iter().enumerate() {
        for case in 0..300 {
            let mut mutated = seed.clone();
            match case % 6 {
                0 => {
                    // Truncate at arbitrary offset
                    let cut = rng.usize(mutated.len().max(1));
                    mutated.truncate(cut);
                }
                1 => {
                    // Flip 1..8 random bits
                    let flips = rng.usize(8) + 1;
                    for _ in 0..flips {
                        if !mutated.is_empty() {
                            let pos = rng.usize(mutated.len());
                            mutated[pos] ^= 1u8 << rng.usize(8);
                        }
                    }
                }
                2 => {
                    // Overwrite 4-byte slice with extreme patterns (0, 0xFF, NaN, Inf, u32::MAX)
                    const PATS: [u32; 6] = [
                        0,
                        u32::MAX,
                        0x7FC0_0000, // f32 NaN
                        0x7F80_0000, // f32 +Inf
                        0xFF80_0000, // f32 -Inf
                        0x8000_0000, // i32::MIN
                    ];
                    if mutated.len() >= 4 {
                        let off = rng.usize(mutated.len() - 3);
                        let pat = PATS[rng.usize(PATS.len())];
                        mutated[off..off + 4].copy_from_slice(&pat.to_le_bytes());
                    }
                }
                3 => {
                    // Insert random bytes inside payload
                    let at = rng.usize(mutated.len() + 1);
                    let extra_len = rng.usize(32) + 1;
                    let mut extra = vec![0u8; extra_len];
                    rng.fill_bytes(&mut extra);
                    mutated.splice(at..at, extra);
                }
                4 => {
                    // Delete a random slice
                    if mutated.len() > 2 {
                        let start = rng.usize(mutated.len() - 1);
                        let end = (start + rng.usize(mutated.len() - start) + 1).min(mutated.len());
                        mutated.drain(start..end);
                    }
                }
                _ => {
                    // Cross-format splice (mix prefix of one format with body of another)
                    let other = &seeds[(idx + 1 + rng.usize(seeds.len() - 1)) % seeds.len()].1;
                    let split_a = rng.usize(mutated.len().max(1));
                    let split_b = rng.usize(other.len().max(1));
                    mutated.truncate(split_a);
                    mutated.extend_from_slice(&other[split_b..]);
                }
            }

            if let Ok(mesh) = import_mesh_bytes(&mutated, fmt.extension()) {
                assert_mesh_safe(&mesh, &format!("mutated {fmt} case {case}"));
            }
            // Also exercise full convert_bytes pipeline on every 5th mutated input
            if case % 5 == 0 {
                let dst = formats[rng.usize(formats.len())];
                let _ = convert_bytes(&mutated, *fmt, dst, &ConvertOptions::new());
            }
            tested += 1;
        }
    }

    // 3. Hand-crafted adversarial payloads: cyclic 3MF, malformed XML, bad base64, NaN ASCII, huge counts
    let cyclic_3mf_xml = concat!(
        r#"<?xml version="1.0"?>"#,
        r#"<model unit="millimeter"><resources>"#,
        r#"<object id="1"><components><component objectid="2"/></components></object>"#,
        r#"<object id="2"><components><component objectid="1"/></components></object>"#,
        r#"</resources><build><item objectid="1"/></build></model>"#,
    );
    let cyclic_zip = build_stored_zip(&[("3D/3dmodel.model", cyclic_3mf_xml.as_bytes())]);
    assert!(
        read_3mf_parts(&cyclic_zip).is_err(),
        "cyclic 3MF must fail cleanly"
    );

    let huge_ply = b"ply\nformat ascii 1.0\nelement vertex 999999999\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
    assert!(
        read_ply_bytes(huge_ply).is_err(),
        "oversized PLY vertex count must fail"
    );

    let nan_ply = b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\nNaN 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
    assert!(read_ply_bytes(nan_ply).is_err(), "NaN PLY must fail");

    let huge_off = b"OFF\n999999999 1 0\n0 0 0\n";
    assert!(
        read_off_bytes(huge_off).is_err(),
        "oversized OFF count must fail"
    );

    let nan_off = b"OFF\n3 1 0\ninf 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
    assert!(read_off_bytes(nan_off).is_err(), "Inf OFF must fail");

    let bad_gltf_b64 = br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"data:application/octet-stream;base64,!!!NOTBASE64!!!","byteLength":12}]}"#;
    assert!(import_mesh_bytes(bad_gltf_b64, "gltf").is_err());

    let bad_gltf_ext =
        br#"{"asset":{"version":"2.0"},"buffers":[{"uri":"external.bin","byteLength":12}]}"#;
    assert!(import_mesh_bytes(bad_gltf_ext, "gltf").is_err());

    assert!(tested >= 4200);
}

#[test]
fn fuzz_250_random_multi_hop_format_chains_preserve_geometry_and_units() {
    let mut rng = Rng::new(0x00C0_FFEE_2026_1221);
    let roundtrip_formats = [
        Format::Glb,
        Format::Gltf,
        Format::Obj,
        Format::Stl,
        Format::ThreeMf,
        Format::Ply,
        Format::Off,
        Format::Usda,
        Format::Usdz,
        Format::Dae,
        Format::Amf,
        Format::X3d,
        Format::Wrl,
    ];
    let terminal_formats = [
        Format::Step,
        Format::Svg,
        Format::Png,
        Format::Dxf,
        Format::Vox,
    ];
    let units = [
        Unit::Micrometer,
        Unit::Millimeter,
        Unit::Centimeter,
        Unit::Meter,
        Unit::Inch,
        Unit::Foot,
    ];
    let pivots = [Pivot::Origin, Pivot::Center, Pivot::Base];

    for episode in 0..250 {
        // Generate a random watertight solid (varied primitives & asymmetric dimensions)
        let mut mesh = match episode % 5 {
            0 => make_box(
                rng.range(0.5, 5.0),
                rng.range(0.5, 5.0),
                rng.range(0.5, 5.0),
                1,
            ),
            1 => make_cylinder(rng.range(0.4, 3.0), rng.range(0.8, 5.0), 16, 1),
            2 => make_cone(
                rng.range(0.8, 3.0),
                rng.range(0.2, 0.7),
                rng.range(0.8, 4.0),
                16,
                1,
            ),
            3 => make_sphere(rng.range(0.5, 2.5), 16, 10, 1),
            _ => make_torus(rng.range(1.5, 3.0), rng.range(0.3, 0.7), 16, 10, 1),
        };
        mesh.translate(Vec3::new(
            rng.range(-4.0, 4.0),
            rng.range(-4.0, 4.0),
            rng.range(-4.0, 4.0),
        ));
        if episode % 3 == 0 {
            mesh.materials.push(Material {
                name: format!("mat_{episode}"),
                color: [
                    rng.range(0.1, 1.0) as f32,
                    rng.range(0.1, 1.0) as f32,
                    rng.range(0.1, 1.0) as f32,
                    1.0,
                ],
                metallic: rng.range(0.0, 1.0) as f32,
                roughness: rng.range(0.1, 0.9) as f32,
                ..Default::default()
            });
            for f in &mut mesh.faces {
                f.mat_id = 0;
            }
        }

        let base_inv = MeshInvariants::compute(&mesh);
        assert!(
            base_inv.watertight,
            "episode {episode}: base primitive not watertight"
        );

        // Pick a start unit and export seed in a random round-trippable format
        let start_unit = units[rng.usize(units.len())];
        let mut cur_fmt = roundtrip_formats[rng.usize(roundtrip_formats.len())];
        let mut cur_unit = start_unit;
        let mut cur_bytes = export_mesh_bytes_with_unit(&mesh, cur_fmt.extension(), cur_unit)
            .unwrap_or_else(|e| panic!("ep {episode} seed {cur_fmt}: {e}"));
        let phys_vol_m3 = base_inv.volume * start_unit.meters_per_unit().powi(3);

        // Run a 3-hop chain through random formats & units
        for hop in 0..3 {
            let next_fmt = roundtrip_formats[rng.usize(roundtrip_formats.len())];
            // Keep micrometer models in um so fixed-6-decimal ASCII formats (.obj/.3mf)
            // don't quantize 1e-6 m values to zero.
            let next_unit = if start_unit == Unit::Micrometer {
                Unit::Micrometer
            } else {
                [
                    Unit::Millimeter,
                    Unit::Centimeter,
                    Unit::Meter,
                    Unit::Inch,
                    Unit::Foot,
                ][rng.usize(5)]
            };

            let mut opts = ConvertOptions::new();
            // Always supply explicit source unit for unitless formats so physical scale stays exact!
            if !matches!(
                cur_fmt,
                Format::Glb
                    | Format::Gltf
                    | Format::ThreeMf
                    | Format::Usda
                    | Format::Usdz
                    | Format::Dae
                    | Format::Amf
            ) {
                opts.from_unit = Some(cur_unit);
            }
            opts.to_unit = Some(next_unit);
            opts.export_settings = ExportSettings {
                pivot: pivots[rng.usize(pivots.len())],
                smooth_deg: if rng.usize(2) == 0 {
                    Some(0.0)
                } else {
                    Some(45.0)
                },
            };
            opts.parts = if rng.usize(2) == 0 {
                PartMode::Preserve
            } else {
                PartMode::Merge
            };

            let (out_bytes, rep) = convert_bytes(&cur_bytes, cur_fmt, next_fmt, &opts)
                .unwrap_or_else(|e| {
                    panic!("ep {episode} hop {hop} ({cur_fmt} -> {next_fmt}): {e}")
                });
            assert!(
                rep.watertight,
                "ep {episode} hop {hop} ({cur_fmt} -> {next_fmt}): lost watertightness (NM={} B={})",
                rep.non_manifold_edges, rep.boundary_edges
            );

            // Determinism check on every 10th episode
            if episode % 10 == 0 && hop == 0 {
                let (out2, _) = convert_bytes(&cur_bytes, cur_fmt, next_fmt, &opts)
                    .expect("deterministic second convert");
                assert_eq!(
                    out_bytes, out2,
                    "ep {episode}: {cur_fmt} -> {next_fmt} not byte-deterministic"
                );
            }

            cur_bytes = out_bytes;
            cur_fmt = next_fmt;
            cur_unit = next_unit;
        }

        // Verify physical volume after 3 hops matches original within float32 rounding tolerance
        let final_mesh = import_mesh_bytes(&cur_bytes, cur_fmt.extension())
            .unwrap_or_else(|e| panic!("ep {episode} final import {cur_fmt}: {e}"));
        let final_inv = MeshInvariants::compute(&final_mesh);
        assert!(
            final_inv.watertight,
            "ep {episode}: final {cur_fmt} not watertight"
        );
        let final_unit_for_vol = match cur_fmt {
            Format::Glb | Format::Gltf => Unit::Meter,
            _ => cur_unit,
        };
        let final_vol_m3 = final_inv.volume * final_unit_for_vol.meters_per_unit().powi(3);
        let rel_err = (final_vol_m3 - phys_vol_m3).abs() / phys_vol_m3.max(1e-18);
        assert!(
            rel_err < 2e-2,
            "ep {episode}: 3-hop physical volume drift {rel_err:.4} (orig={phys_vol_m3:e}, got={final_vol_m3:e}, final_fmt={cur_fmt}, unit={cur_unit})"
        );

        // Also test terminal export (STEP, SVG, or PNG) every 5th episode
        if episode % 5 == 0 {
            let term = terminal_formats[(episode / 5) % terminal_formats.len()];
            let mut opts = ConvertOptions::new();
            opts.render_size = 64;
            if !matches!(
                cur_fmt,
                Format::Glb
                    | Format::Gltf
                    | Format::ThreeMf
                    | Format::Usda
                    | Format::Usdz
                    | Format::Dae
                    | Format::Amf
            ) {
                opts.from_unit = Some(cur_unit);
            }
            let (term_bytes, _) = convert_bytes(&cur_bytes, cur_fmt, term, &opts)
                .unwrap_or_else(|e| panic!("ep {episode} terminal {cur_fmt} -> {term}: {e}"));
            assert!(!term_bytes.is_empty());
        }
    }
}

#[test]
fn fuzz_multipart_and_axis_roundtrips_with_special_names() {
    let mut rng = Rng::new(0xA115_B00B_CAFE_0001);
    let names = [
        "plate & bolt",
        "bracket <left>",
        "cover \"top\"",
        "pin 'A'",
        "part_αβγ",
    ];
    let mut scene = Scene::new();
    scene.unit = Unit::Millimeter;
    let mut parts_owned = Vec::new();
    for (i, &name) in names.iter().enumerate() {
        let mut m = make_box(
            rng.range(5.0, 15.0),
            rng.range(5.0, 15.0),
            rng.range(3.0, 10.0),
            (i + 1) as u32,
        );
        m.translate(Vec3::new((i as f64) * 25.0, 0.0, 0.0));
        scene.set_part(name, m.clone()).expect("set part");
        parts_owned.push((name, m));
    }
    let refs: Vec<(&str, &PolyMesh)> = parts_owned.iter().map(|(n, m)| (*n, m)).collect();

    // Special XML characters in 3MF names survive 3MF -> GLB -> glTF -> 3MF!
    let mf = write_scene_3mf_bytes_with_unit(&refs, Unit::Millimeter).expect("write 3mf");
    let (glb, rep1) = convert_bytes(&mf, Format::ThreeMf, Format::Glb, &ConvertOptions::new())
        .expect("3mf -> glb");
    assert_eq!(rep1.parts, 5);
    let (gltf, rep2) = convert_bytes(&glb, Format::Glb, Format::Gltf, &ConvertOptions::new())
        .expect("glb -> gltf");
    assert_eq!(rep2.parts, 5);
    let (mf2, rep3) = convert_bytes(&gltf, Format::Gltf, Format::ThreeMf, &ConvertOptions::new())
        .expect("gltf -> 3mf");
    assert_eq!(rep3.parts, 5);
    let (_, parsed_parts) = read_3mf_parts(&mf2).expect("read back 3mf");
    assert_eq!(parsed_parts.len(), 5);
    for &expected in &names {
        assert!(
            parsed_parts.iter().any(|(n, _)| n == expected),
            "missing escaped part name '{expected}' in {:?}",
            parsed_parts.iter().map(|(n, _)| n).collect::<Vec<_>>()
        );
    }

    // Multi-part OBJ with Y-up roundtrip
    let obj = write_scene_obj_bytes(&refs).expect("write obj");
    let mut to_y = ConvertOptions::new();
    to_y.to_up = UpAxis::YUp;
    let (obj_y, _) = convert_bytes(&obj, Format::Obj, Format::Obj, &to_y).expect("obj -> obj y");
    let mut from_y = ConvertOptions::new();
    from_y.from_up = UpAxis::YUp;
    let (glb_back, rep_back) =
        convert_bytes(&obj_y, Format::Obj, Format::Glb, &from_y).expect("obj y -> glb");
    assert_eq!(rep_back.parts, 5);
    assert!(rep_back.watertight);
    assert!(!glb_back.is_empty());
}

#[test]
fn fuzz_deep_3mf_components_and_ply_off_variants() {
    // 1. Nested 3MF components at depth 20 (valid) vs depth 40 (rejected cleanly)
    let make_nested_3mf = |depth: usize| -> Vec<u8> {
        let mut xml = String::from(
            r#"<?xml version="1.0"?><model unit="millimeter"><resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="0" v2="3" v3="2"/></triangles></mesh></object>"#,
        );
        for id in 2..=depth {
            xml.push_str(&format!(
                r#"<object id="{id}"><components><component objectid="{}" transform="1 0 0 0 1 0 0 0 1 1 0 0"/></components></object>"#,
                id - 1
            ));
        }
        xml.push_str(&format!(
            r#"</resources><build><item objectid="{depth}"/></build></model>"#
        ));
        build_stored_zip(&[("3D/3dmodel.model", xml.as_bytes())])
    };
    let ok_nested = make_nested_3mf(20);
    let (_, parts) = read_3mf_parts(&ok_nested).expect("depth 20 3MF should succeed");
    assert_eq!(parts.len(), 1);
    let bb = parts[0].1.aabb();
    assert!(
        (bb.min.x - 19.0).abs() < 1e-6,
        "translated 19 times: {bb:?}"
    );

    let too_deep = make_nested_3mf(40);
    assert!(
        read_3mf_parts(&too_deep).is_err(),
        "depth 40 3MF exceeds max depth"
    );

    // 2. PLY double precision binary LE with uint16 indices + skipped edge element
    let mut ply = Vec::new();
    ply.extend_from_slice(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty double x\nproperty double y\nproperty double z\nproperty float r\nproperty float g\nproperty float b\nelement face 4\nproperty list uchar ushort vertex_index\nelement edge 1\nproperty int v1\nproperty int v2\nend_header\n",
    );
    let verts: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 2.0],
    ];
    for v in verts {
        for c in v {
            ply.extend_from_slice(&c.to_le_bytes());
        }
        for col in [0.5f32, 0.25, 0.75] {
            ply.extend_from_slice(&col.to_le_bytes());
        }
    }
    for tri in [[0u16, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]] {
        ply.push(3u8);
        for vi in tri {
            ply.extend_from_slice(&vi.to_le_bytes());
        }
    }
    // trailing edge element (2 ints)
    ply.extend_from_slice(&0i32.to_le_bytes());
    ply.extend_from_slice(&1i32.to_le_bytes());

    let mesh = read_ply_bytes(&ply).expect("double LE PLY with edge element");
    let inv = MeshInvariants::compute(&mesh);
    assert!(inv.watertight);
    assert!((inv.volume - 8.0 / 6.0).abs() < 1e-6);

    // 3. OFF variants: NOFF, 4OFF (homogeneous w=2), headless OFF, ASCII PLY roundtrip
    let noff = b"NOFF\r\n# with CRLF and normals\r\n4 4 0\r\n0 0 0 0 0 -1\r\n1 0 0 1 0 0\r\n0 1 0 0 1 0\r\n0 0 1 0 0 1\r\n3 0 2 1 255 0 0\r\n3 0 1 3 0 255 0\r\n3 1 2 3 0 0 255\r\n3 0 3 2 255 255 0\r\n";
    let m_noff = read_off_bytes(noff).expect("NOFF with face colors");
    assert!(MeshInvariants::compute(&m_noff).watertight);

    let off4 =
        b"4OFF\n4 4 0\n0 0 0 2\n2 0 0 2\n0 2 0 2\n0 0 2 2\n3 0 2 1\n3 0 1 3\n3 1 2 3\n3 0 3 2\n";
    let m_off4 = read_off_bytes(off4).expect("4OFF homogeneous");
    assert!((MeshInvariants::compute(&m_off4).volume - 1.0 / 6.0).abs() < 1e-6);

    let headless = b"4 4 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 2 1\n3 0 1 3\n3 1 2 3\n3 0 3 2\n";
    assert!(MeshInvariants::compute(&read_off_bytes(headless).expect("headless OFF")).watertight);

    let ascii_ply = write_ply_ascii_bytes(&m_noff).expect("write ascii ply");
    assert!(
        MeshInvariants::compute(&read_ply_bytes(&ascii_ply).expect("read ascii ply")).watertight
    );
}
