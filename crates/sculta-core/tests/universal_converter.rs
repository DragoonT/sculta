//! Integration tests for Sculta's universal 3D format converter and pure-Rust codecs
//! (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`,
//! `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf`, `.step`, `.svg`, `.png`).

use sculta_core::convert::{
    convert_bytes, convert_file, ConvertError, ConvertOptions, Encoding, Format, PartMode, UpAxis,
};
use sculta_core::export::{
    export_mesh_bytes_with_unit, write_ply_ascii_bytes, write_scene_3mf_bytes_with_unit,
    write_scene_obj_bytes,
};
use sculta_core::import::{
    import_mesh_bytes, read_3mf_parts, read_fbx_parts, read_glb_parts_with_groups,
    read_gltf_parts_with_groups, read_obj_parts, read_off_bytes, read_ply_bytes, read_usda_parts,
    read_usdz_parts,
};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_core::{ExportSettings, Material, Pivot, Scene, Unit};

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sculta_convert_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn full_13x18_format_conversion_matrix_preserves_geometry() {
    // Asymmetric box so X/Y/Z axis swaps are immediately caught.
    let mut box_mesh = make_box(2.0, 4.0, 6.0, 1);
    box_mesh.materials.push(Material {
        name: "steel".into(),
        color: [0.2, 0.5, 0.85, 1.0],
        metallic: 0.8,
        roughness: 0.25,
        ..Default::default()
    });
    for f in &mut box_mesh.faces {
        f.mat_id = 0;
    }

    let import_formats = [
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
    let export_formats = [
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
        Format::Step,
        Format::Svg,
        Format::Png,
    ];

    let seeds: Vec<(Format, Vec<u8>)> = import_formats
        .iter()
        .map(|&fmt| {
            let bytes = export_mesh_bytes_with_unit(&box_mesh, fmt.extension(), Unit::Meter)
                .unwrap_or_else(|e| panic!("seed export {}: {e}", fmt));
            (fmt, bytes)
        })
        .collect();

    let mut opts = ConvertOptions::new();
    opts.render_size = 64;

    for (src_fmt, src_bytes) in &seeds {
        for &dst_fmt in &export_formats {
            let (out_bytes, rep) = convert_bytes(src_bytes, *src_fmt, dst_fmt, &opts)
                .unwrap_or_else(|e| panic!("convert {src_fmt} -> {dst_fmt} failed: {e}"));
            assert!(
                !out_bytes.is_empty(),
                "{src_fmt} -> {dst_fmt}: empty output"
            );
            assert!(
                rep.watertight,
                "{src_fmt} -> {dst_fmt}: expected watertight"
            );
            assert_eq!(rep.non_manifold_edges, 0, "{src_fmt} -> {dst_fmt}");
            assert!(
                approx_eq(rep.size[0], 2.0, 1e-3)
                    && approx_eq(rep.size[1], 4.0, 1e-3)
                    && approx_eq(rep.size[2], 6.0, 1e-3),
                "{src_fmt} -> {dst_fmt}: wrong report size {:?}",
                rep.size
            );

            // Re-import every exact round-trippable format and verify volume and dimensions.
            if matches!(
                dst_fmt,
                Format::Glb
                    | Format::Gltf
                    | Format::Obj
                    | Format::Stl
                    | Format::ThreeMf
                    | Format::Ply
                    | Format::Off
                    | Format::Usda
                    | Format::Usdz
                    | Format::Dae
                    | Format::Amf
                    | Format::X3d
                    | Format::Wrl
            ) {
                let reimported = import_mesh_bytes(&out_bytes, dst_fmt.extension())
                    .unwrap_or_else(|e| panic!("re-import {src_fmt} -> {dst_fmt}: {e}"));
                let inv = MeshInvariants::compute(&reimported);
                assert!(
                    inv.watertight,
                    "re-import {src_fmt} -> {dst_fmt} not watertight"
                );
                assert!(
                    approx_eq(inv.volume, 48.0, 1e-2),
                    "re-import {src_fmt} -> {dst_fmt}: volume {} != 48.0",
                    inv.volume
                );
                assert!(
                    approx_eq(inv.size[0], 2.0, 1e-3)
                        && approx_eq(inv.size[1], 4.0, 1e-3)
                        && approx_eq(inv.size[2], 6.0, 1e-3),
                    "re-import {src_fmt} -> {dst_fmt}: size {:?} != [2, 4, 6]",
                    inv.size
                );
            } else if dst_fmt == Format::Vox {
                assert!(out_bytes.starts_with(b"VOX "));
                let reimported = import_mesh_bytes(&out_bytes, "vox")
                    .unwrap_or_else(|e| panic!("re-import vox: {e}"));
                assert!(MeshInvariants::compute(&reimported).watertight);
            } else if dst_fmt == Format::Dxf {
                let dxf = std::str::from_utf8(&out_bytes).expect("valid utf8 dxf");
                assert!(dxf.contains("3DFACE"));
            } else if dst_fmt == Format::Png {
                assert!(out_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
            } else if dst_fmt == Format::Svg {
                let svg = std::str::from_utf8(&out_bytes).expect("valid utf8 svg");
                assert!(svg.contains("<svg"));
            } else if dst_fmt == Format::Step {
                let step = std::str::from_utf8(&out_bytes).expect("valid utf8 step");
                assert!(step.contains("ISO-10303-21;"));
            }
        }
    }
}

#[test]
fn unit_scaling_across_unit_bearing_and_unitless_formats() {
    // 1. 40 x 30 x 10 mm box in 3MF -> GLB (default flags) => 0.04 x 0.03 x 0.01 m in GLB.
    let mm_box = make_box(40.0, 30.0, 10.0, 1);
    let mf_bytes =
        export_mesh_bytes_with_unit(&mm_box, "3mf", Unit::Millimeter).expect("write 3mf");
    let (glb_bytes, rep) = convert_bytes(
        &mf_bytes,
        Format::ThreeMf,
        Format::Glb,
        &ConvertOptions::new(),
    )
    .expect("3mf -> glb");
    assert_eq!(rep.source_unit, "mm");
    assert_eq!(rep.target_unit, "mm");
    let glb_mesh = import_mesh_bytes(&glb_bytes, "glb").expect("read glb");
    let inv = MeshInvariants::compute(&glb_mesh);
    assert!(approx_eq(inv.size[0], 0.04, 1e-5), "got {:?}", inv.size);
    assert!(approx_eq(inv.size[1], 0.03, 1e-5), "got {:?}", inv.size);
    assert!(approx_eq(inv.size[2], 0.01, 1e-5), "got {:?}", inv.size);

    // 2. GLB (metres) -> 3MF with to_unit=Millimeter => 40 x 30 x 10 in mm 3MF.
    let mut to_mm = ConvertOptions::new();
    to_mm.to_unit = Some(Unit::Millimeter);
    let (mf_back, rep_back) =
        convert_bytes(&glb_bytes, Format::Glb, Format::ThreeMf, &to_mm).expect("glb -> 3mf mm");
    assert_eq!(rep_back.source_unit, "m");
    assert_eq!(rep_back.target_unit, "mm");
    let (u, parts) = read_3mf_parts(&mf_back).expect("read back 3mf");
    assert_eq!(u, Unit::Millimeter);
    let inv_mm = MeshInvariants::compute(&parts[0].1);
    assert!(
        approx_eq(inv_mm.size[0], 40.0, 1e-3),
        "got {:?}",
        inv_mm.size
    );
    assert!(
        approx_eq(inv_mm.size[1], 30.0, 1e-3),
        "got {:?}",
        inv_mm.size
    );
    assert!(
        approx_eq(inv_mm.size[2], 10.0, 1e-3),
        "got {:?}",
        inv_mm.size
    );

    // 3. Unitless STL (1 inch cube) converted from_unit=Inch to_unit=Millimeter => 25.4 mm.
    let inch_cube = make_box(1.0, 1.0, 1.0, 1);
    let stl_in = export_mesh_bytes_with_unit(&inch_cube, "stl", Unit::Inch).expect("write stl");
    let mut in_to_mm = ConvertOptions::new();
    in_to_mm.from_unit = Some(Unit::Inch);
    in_to_mm.to_unit = Some(Unit::Millimeter);
    let (stl_mm, rep_stl) =
        convert_bytes(&stl_in, Format::Stl, Format::Stl, &in_to_mm).expect("stl in -> mm");
    assert_eq!(rep_stl.source_unit, "in");
    assert_eq!(rep_stl.target_unit, "mm");
    let out_mesh = import_mesh_bytes(&stl_mm, "stl").expect("read stl mm");
    let inv_out = MeshInvariants::compute(&out_mesh);
    assert!(
        approx_eq(inv_out.size[0], 25.4, 1e-3),
        "got {:?}",
        inv_out.size
    );

    // 4. Unitless STL -> 3MF with only to_unit=mm tags unit=millimeter without surprise 1000x scaling.
    let (mf_tagged, _) =
        convert_bytes(&stl_mm, Format::Stl, Format::ThreeMf, &to_mm).expect("stl -> 3mf tagged mm");
    let (u_tagged, parts_tagged) = read_3mf_parts(&mf_tagged).expect("read tagged 3mf");
    assert_eq!(u_tagged, Unit::Millimeter);
    let inv_tagged = MeshInvariants::compute(&parts_tagged[0].1);
    assert!(
        approx_eq(inv_tagged.size[0], 25.4, 1e-3),
        "got {:?}",
        inv_tagged.size
    );
}

#[test]
fn axis_conversion_between_yup_and_zup() {
    let box_zup = make_box(2.0, 4.0, 6.0, 1);
    let obj_zup = export_mesh_bytes_with_unit(&box_zup, "obj", Unit::Meter).expect("write obj");

    // Export Z-up OBJ as Y-up OBJ: (x, y, z) -> (x, z, -y), so size becomes [2, 6, 4].
    let mut to_yup = ConvertOptions::new();
    to_yup.to_up = UpAxis::YUp;
    let (obj_yup, rep_yup) =
        convert_bytes(&obj_zup, Format::Obj, Format::Obj, &to_yup).expect("obj z -> y");
    assert_eq!(rep_yup.source_up, "z");
    assert_eq!(rep_yup.target_up, "y");
    let raw_yup = import_mesh_bytes(&obj_yup, "obj").expect("read raw yup obj");
    let inv_yup = MeshInvariants::compute(&raw_yup);
    assert!(
        approx_eq(inv_yup.size[0], 2.0, 1e-4)
            && approx_eq(inv_yup.size[1], 6.0, 1e-4)
            && approx_eq(inv_yup.size[2], 4.0, 1e-4),
        "expected [2, 6, 4], got {:?}",
        inv_yup.size
    );

    // Import Y-up OBJ back to Z-up STL via from_up=YUp => recovers [2, 4, 6].
    let mut from_yup = ConvertOptions::new();
    from_yup.from_up = UpAxis::YUp;
    let (stl_back, rep_back) =
        convert_bytes(&obj_yup, Format::Obj, Format::Stl, &from_yup).expect("obj y -> stl z");
    assert_eq!(rep_back.source_up, "y");
    assert_eq!(rep_back.target_up, "z");
    let back_mesh = import_mesh_bytes(&stl_back, "stl").expect("read stl");
    let inv_back = MeshInvariants::compute(&back_mesh);
    assert!(
        approx_eq(inv_back.size[0], 2.0, 1e-4)
            && approx_eq(inv_back.size[1], 4.0, 1e-4)
            && approx_eq(inv_back.size[2], 6.0, 1e-4),
        "expected [2, 4, 6], got {:?}",
        inv_back.size
    );
}

#[test]
fn multipart_scene_preservation_and_merge_mode() {
    let mut scene = Scene::new();
    scene.unit = Unit::Millimeter;
    let base = make_box(40.0, 30.0, 5.0, 1);
    let mut pin = make_box(6.0, 6.0, 10.0, 2);
    pin.translate(Vec3::new(0.0, 0.0, 7.5));
    scene.set_part("base", base.clone()).expect("set base");
    scene.set_part("pin", pin.clone()).expect("set pin");
    scene
        .set_part_group("base", "assembly")
        .expect("group base");
    scene.set_part_group("pin", "assembly").expect("group pin");

    // 1. GLB -> glTF -> GLB preserves both part names AND group path!
    let glb_in = scene
        .export_scene_glb_bytes(true)
        .expect("export scene glb");
    let (gltf_bytes, rep_gltf) =
        convert_bytes(&glb_in, Format::Glb, Format::Gltf, &ConvertOptions::new())
            .expect("glb -> gltf");
    assert_eq!(rep_gltf.parts, 2);
    assert_eq!(rep_gltf.part_names, vec!["base", "pin"]);
    let mut gltf_parts: Vec<(String, String)> =
        read_gltf_parts_with_groups(&gltf_bytes, None, None)
            .expect("read gltf parts")
            .into_iter()
            .map(|(n, g, _)| (n, g))
            .collect();
    gltf_parts.sort();
    assert_eq!(
        gltf_parts,
        vec![
            ("base".to_string(), "assembly".to_string()),
            ("pin".to_string(), "assembly".to_string()),
        ]
    );

    // 2. Multi-part 3MF -> OBJ -> GLB preserves both named parts!
    let mf_bytes =
        write_scene_3mf_bytes_with_unit(&[("base", &base), ("pin", &pin)], Unit::Millimeter)
            .expect("write scene 3mf");
    let (obj_bytes, rep_obj) = convert_bytes(
        &mf_bytes,
        Format::ThreeMf,
        Format::Obj,
        &ConvertOptions::new(),
    )
    .expect("3mf -> obj");
    assert_eq!(rep_obj.parts, 2);
    let obj_parts = read_obj_parts(&obj_bytes).expect("read obj parts");
    assert_eq!(obj_parts.len(), 2);
    assert_eq!(obj_parts[0].0, "base");
    assert_eq!(obj_parts[1].0, "pin");

    let (glb_from_obj, rep_glb) =
        convert_bytes(&obj_bytes, Format::Obj, Format::Glb, &ConvertOptions::new())
            .expect("obj -> glb");
    assert_eq!(rep_glb.parts, 2);
    let glb_parts = read_glb_parts_with_groups(&glb_from_obj, None).expect("read glb parts");
    assert_eq!(glb_parts.len(), 2);
    assert_eq!(glb_parts[0].0, "base");
    assert_eq!(glb_parts[1].0, "pin");

    // 3. PartMode::Merge collapses 2 parts into 1.
    let mut merge_opts = ConvertOptions::new();
    merge_opts.parts = PartMode::Merge;
    let obj_multi = write_scene_obj_bytes(&[("base", &base), ("pin", &pin)]).expect("scene obj");
    let (glb_merged, rep_merged) =
        convert_bytes(&obj_multi, Format::Obj, Format::Glb, &merge_opts).expect("merge obj -> glb");
    assert_eq!(rep_merged.parts, 1);
    let merged_parts = read_glb_parts_with_groups(&glb_merged, None).expect("read merged glb");
    assert_eq!(merged_parts.len(), 1);
}

#[test]
fn ply_ascii_binary_le_binary_be_and_colors() {
    let mut mesh = make_box(2.0, 2.0, 2.0, 1);
    mesh.materials.push(Material {
        name: "red".into(),
        color: [1.0, 0.2, 0.1, 1.0],
        ..Default::default()
    });
    for f in &mut mesh.faces {
        f.mat_id = 0;
    }

    // ASCII PLY round-trip with colors
    let ascii = write_ply_ascii_bytes(&mesh).expect("write ascii ply");
    let parsed_ascii = read_ply_bytes(&ascii).expect("read ascii ply");
    assert!(MeshInvariants::compute(&parsed_ascii).watertight);
    assert!(
        parsed_ascii.faces.iter().all(|f| !f.colors.is_empty()),
        "ASCII PLY should preserve vertex colors"
    );
    assert!((parsed_ascii.faces[0].colors[0][0] - 1.0).abs() < 0.02);

    // Binary big-endian PLY (hand-crafted unit tetrahedron with extra nx/ny/nz properties skipped)
    let mut be = Vec::new();
    let hdr = concat!(
        "ply\n",
        "format binary_big_endian 1.0\n",
        "element vertex 4\n",
        "property float x\n",
        "property float y\n",
        "property float z\n",
        "property float nx\n",
        "element face 4\n",
        "property list uchar int vertex_indices\n",
        "end_header\n",
    );
    be.extend_from_slice(hdr.as_bytes());
    let pts: [[f32; 4]; 4] = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    for p in pts {
        for c in p {
            be.extend_from_slice(&c.to_be_bytes());
        }
    }
    let tris: [[i32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
    for t in tris {
        be.push(3u8);
        for vi in t {
            be.extend_from_slice(&vi.to_be_bytes());
        }
    }
    let parsed_be = read_ply_bytes(&be).expect("read binary BE ply");
    let inv = MeshInvariants::compute(&parsed_be);
    assert!(
        inv.watertight,
        "BE PLY tetrahedron should be watertight: {inv:?}"
    );
    assert!(approx_eq(inv.volume, 1.0 / 6.0, 1e-4));
}

#[test]
fn off_variants_and_colors() {
    // COFF with comments, inline counts, and 0..1 float colors
    let coff = concat!(
        "# test COFF tetrahedron\n",
        "COFF 4 4 0\n",
        "0 0 0 1.0 0.0 0.0 1.0\n",
        "1 0 0 0.0 1.0 0.0 1.0\n",
        "0 1 0 0.0 0.0 1.0 1.0\n",
        "0 0 1 1.0 1.0 0.0 1.0\n",
        "3 0 2 1\n",
        "3 0 1 3\n",
        "3 1 2 3\n",
        "3 0 3 2\n",
    );
    let mesh = read_off_bytes(coff.as_bytes()).expect("read COFF");
    let inv = MeshInvariants::compute(&mesh);
    assert!(inv.watertight);
    assert!(approx_eq(inv.volume, 1.0 / 6.0, 1e-6));
    assert!(mesh.faces.iter().all(|f| !f.colors.is_empty()));
}

#[test]
fn threemf_components_transforms_materials_and_mirror_winding() {
    // Build a 3MF XML with <basematerials>, a component with translation + mirror transform, and unit="inch".
    let model = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<model unit="inch" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">"#,
        r#"<resources>"#,
        r##"<basematerials id="10"><base name="brass" displaycolor="#D4AF37"/></basematerials>"##,
        r#"<object id="1" name="tet" pid="10" pindex="0" type="model"><mesh><vertices>"#,
        r#"<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/><vertex x="0" y="0" z="1"/>"#,
        r#"</vertices><triangles>"#,
        r#"<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="0" v2="3" v3="2"/>"#,
        r#"</triangles></mesh></object>"#,
        r#"<object id="2" name="mirrored_pair" type="model"><components>"#,
        r#"<component objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>"#,
        r#"<component objectid="1" transform="-1 0 0 0 1 0 0 0 1 5 0 0"/>"#,
        r#"</components></object>"#,
        r#"</resources><build><item objectid="2"/></build></model>"#,
    );
    // Package into a minimal Stored ZIP.
    let mut zip = Vec::new();
    let mut cd = Vec::new();
    let entries: [(&str, &[u8]); 1] = [("3D/3dmodel.model", model.as_bytes())];
    for (name, data) in entries {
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
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());

    let (unit, parts) = read_3mf_parts(&zip).expect("parse 3mf components");
    assert_eq!(unit, Unit::Inch);
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].0, "mirrored_pair");
    let inv = MeshInvariants::compute(&parts[0].1);
    assert!(
        inv.watertight,
        "mirrored component should stay watertight: {inv:?}"
    );
    assert!(
        approx_eq(inv.volume, 2.0 / 6.0, 1e-5),
        "two tetrahedra volume: {}",
        inv.volume
    );
    assert_eq!(parts[0].1.materials.len(), 1);
    assert_eq!(parts[0].1.materials[0].name, "brass");
}

#[test]
fn gltf_external_bin_file_and_path_traversal_guard() {
    let dir = temp_dir("gltf_ext_bin");
    let mesh = make_box(2.0, 3.0, 4.0, 1);
    let glb = export_mesh_bytes_with_unit(&mesh, "glb", Unit::Meter).expect("write glb");

    // Extract JSON + BIN from GLB and write external `mesh.gltf` + `mesh.bin`.
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let mut root: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("parse glb json");
    let bin_hdr = 20 + json_len;
    let bin_len = u32::from_le_bytes([
        glb[bin_hdr],
        glb[bin_hdr + 1],
        glb[bin_hdr + 2],
        glb[bin_hdr + 3],
    ]) as usize;
    let bin = &glb[bin_hdr + 8..bin_hdr + 8 + bin_len];

    root["buffers"][0]["uri"] = serde_json::json!("mesh.bin");
    let gltf_path = dir.join("mesh.gltf");
    let bin_path = dir.join("mesh.bin");
    let out_obj = dir.join("nested").join("dir").join("mesh.obj");
    std::fs::write(&bin_path, bin).expect("write bin");
    std::fs::write(&gltf_path, serde_json::to_vec(&root).expect("json")).expect("write gltf");

    let rep =
        convert_file(&gltf_path, &out_obj, &ConvertOptions::new()).expect("convert external gltf");
    assert!(out_obj.exists());
    assert!(rep.watertight);
    assert!(approx_eq(rep.size[0], 2.0, 1e-4));
    assert!(approx_eq(rep.size[1], 3.0, 1e-4));
    assert!(approx_eq(rep.size[2], 4.0, 1e-4));

    // Path traversal URI must be rejected!
    root["buffers"][0]["uri"] = serde_json::json!("../secret.bin");
    let bad_gltf = dir.join("bad.gltf");
    std::fs::write(&bad_gltf, serde_json::to_vec(&root).expect("json")).expect("write bad gltf");
    let err = convert_file(&bad_gltf, &out_obj, &ConvertOptions::new()).unwrap_err();
    assert!(
        err.to_string().contains("safe relative path"),
        "expected path traversal rejection, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pivot_and_smoothing_settings_apply_on_conversion() {
    let mut mesh = make_box(2.0, 2.0, 4.0, 1);
    mesh.translate(Vec3::new(1.0, 0.0, 2.0));
    let stl = export_mesh_bytes_with_unit(&mesh, "stl", Unit::Meter).expect("write stl");

    let mut opts = ConvertOptions::new();
    opts.export_settings = ExportSettings {
        pivot: Pivot::Base,
        smooth_deg: Some(0.0),
    };
    let (gltf, _) = convert_bytes(&stl, Format::Stl, Format::Gltf, &opts).expect("stl -> gltf");
    let root: serde_json::Value = serde_json::from_slice(&gltf).expect("valid gltf json");
    // Base pivot for box centered at (1, 0, 2) with height 4 is at (1, 0, 0) in Z-up => [1, 0, 0] in Y-up.
    let trans = root["nodes"][0]["translation"]
        .as_array()
        .expect("node translation present for non-origin pivot");
    assert!(approx_eq(trans[0].as_f64().unwrap_or(0.0), 1.0, 1e-4));
}

#[test]
fn error_paths_report_clear_diagnostics() {
    let err = Format::from_extension("3ds").unwrap_err();
    assert!(matches!(err, ConvertError::UnsupportedFormat { .. }));
    assert!(err.to_string().contains(".glb"));
    assert!(err.to_string().contains(".usda"));

    let err = convert_bytes(
        b"ISO-10303-21;",
        Format::Step,
        Format::Glb,
        &ConvertOptions::new(),
    )
    .unwrap_err();
    assert!(matches!(err, ConvertError::FormatCannotImport { .. }));
    assert!(err.to_string().contains("sculta-cad"));

    let err = convert_bytes(
        b"\x89PNG\r\n\x1a\n",
        Format::Png,
        Format::Glb,
        &ConvertOptions::new(),
    )
    .unwrap_err();
    assert!(matches!(err, ConvertError::FormatCannotImport { .. }));
}

#[test]
fn usdz_64_byte_alignment_and_usda_xforms() {
    let box_mesh = make_box(2.0, 3.0, 4.0, 1);
    let usdz = export_mesh_bytes_with_unit(&box_mesh, "usdz", Unit::Millimeter).expect("usdz");
    // Verify ZIP local file header starts at 0 and data payload is 64-byte aligned with compression=0.
    assert_eq!(&usdz[0..4], b"PK\x03\x04");
    let method = u16::from_le_bytes([usdz[8], usdz[9]]);
    assert_eq!(method, 0, "USDZ entries must be uncompressed Stored");
    let name_len = u16::from_le_bytes([usdz[26], usdz[27]]) as usize;
    let extra_len = u16::from_le_bytes([usdz[28], usdz[29]]) as usize;
    let data_offset = 30 + name_len + extra_len;
    assert_eq!(
        data_offset % 64,
        0,
        "USDZ payload offset {data_offset} must be 64-byte aligned"
    );

    let (unit, is_yup, parts) = read_usdz_parts(&usdz).expect("read usdz");
    assert_eq!(unit, Unit::Millimeter);
    assert!(is_yup);
    assert_eq!(parts.len(), 1);
    let inv = MeshInvariants::compute(&parts[0].1);
    assert!(inv.watertight);
    assert!(approx_eq(inv.volume, 24.0, 1e-3));

    // Hand-authored USDA with Xform transform matrix and Y-up axis.
    let usda = r#"#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 0.001
)
def Xform "Root" {
    matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (10, 20, 30, 1) )
    def Mesh "Tet" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        int[] faceVertexCounts = [3, 3, 3, 3]
        int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2]
    }
}
"#;
    let (u2, y2, p2) = read_usda_parts(usda.as_bytes()).expect("read hand usda");
    assert_eq!(u2, Unit::Millimeter);
    assert!(y2);
    assert_eq!(p2.len(), 1);
    assert_eq!(p2[0].0, "Tet");
    let inv2 = MeshInvariants::compute(&p2[0].1);
    assert!(inv2.watertight);
    assert!(approx_eq(inv2.volume, 1.0 / 6.0, 1e-5));
}

#[test]
fn pure_rust_fbx_binary_v7400_and_ascii_import() {
    // 1. ASCII FBX tetrahedron
    let ascii_fbx = r#"; FBX 7.4.0 project file
Objects:  {
    Geometry: 1001, "Geometry::Tet", "Mesh" {
        Vertices: *12 {
            a: 0,0,0, 2,0,0, 0,2,0, 0,0,2
        }
        PolygonVertexIndex: *12 {
            a: 0,2,-2, 0,1,-4, 1,2,-4, 0,3,-3
        }
    }
}
"#;
    let (_, _, ascii_parts) = read_fbx_parts(ascii_fbx.as_bytes()).expect("read ascii fbx");
    assert_eq!(ascii_parts.len(), 1);
    assert_eq!(ascii_parts[0].0, "Tet");
    let inv_a = MeshInvariants::compute(&ascii_parts[0].1);
    assert!(inv_a.watertight);
    assert!(approx_eq(inv_a.volume, 8.0 / 6.0, 1e-4));

    // 2. Binary FBX v7400 tetrahedron (uncompressed double/int32 arrays)
    fn fbx_node(name: &str, props: &[Vec<u8>], children: &[Vec<u8>], base_off: usize) -> Vec<u8> {
        let props_len: usize = props.iter().map(Vec::len).sum();
        let hdr_len = 13 + name.len();
        let mut child_bytes = Vec::new();
        let mut cur = base_off + hdr_len + props_len;
        // Re-encode children? We'll pass pre-built child blobs at exact offsets below.
        for c in children {
            child_bytes.extend_from_slice(c);
            cur += c.len();
        }
        if !children.is_empty() {
            child_bytes.extend_from_slice(&[0u8; 13]);
            cur += 13;
        }
        let end_off = cur as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&end_off.to_le_bytes());
        out.extend_from_slice(&(props.len() as u32).to_le_bytes());
        out.extend_from_slice(&(props_len as u32).to_le_bytes());
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        for p in props {
            out.extend_from_slice(p);
        }
        out.extend_from_slice(&child_bytes);
        out
    }
    fn fbx_str_prop(s: &str) -> Vec<u8> {
        let mut out = vec![b'S'];
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
        out
    }
    fn fbx_f64_array(vals: &[f64]) -> Vec<u8> {
        let mut out = vec![b'd'];
        out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // raw
        out.extend_from_slice(&((vals.len() * 8) as u32).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
    fn fbx_i32_array(vals: &[i32]) -> Vec<u8> {
        let mut out = vec![b'i'];
        out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // raw
        out.extend_from_slice(&((vals.len() * 4) as u32).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    let mut bin = Vec::new();
    bin.extend_from_slice(b"Kaydara FBX Binary  \0\x1a\0");
    bin.extend_from_slice(&7400u32.to_le_bytes());
    let objects_off = bin.len();
    let geom_off = objects_off + 13 + "Objects".len();
    let geom_props = vec![fbx_str_prop("BinTet\x00\x01Geometry"), fbx_str_prop("Mesh")];
    let geom_props_len: usize = geom_props.iter().map(Vec::len).sum();
    let verts_off = geom_off + 13 + "Geometry".len() + geom_props_len;
    let verts_node = fbx_node(
        "Vertices",
        &[fbx_f64_array(&[
            0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0,
        ])],
        &[],
        verts_off,
    );
    let idx_off = verts_off + verts_node.len();
    let idx_node = fbx_node(
        "PolygonVertexIndex",
        &[fbx_i32_array(&[0, 2, -2, 0, 1, -4, 1, 2, -4, 0, 3, -3])],
        &[],
        idx_off,
    );
    let geom_node = fbx_node("Geometry", &geom_props, &[verts_node, idx_node], geom_off);
    let objects_node = fbx_node("Objects", &[], &[geom_node], objects_off);
    bin.extend_from_slice(&objects_node);
    bin.extend_from_slice(&[0u8; 13]); // top-level sentinel

    let (glb_bytes, rep) =
        convert_bytes(&bin, Format::Fbx, Format::Glb, &ConvertOptions::new()).expect("fbx -> glb");
    assert!(!glb_bytes.is_empty());
    assert!(rep.watertight);
    assert_eq!(rep.source_unit, "cm");
    assert_eq!(rep.part_names, vec!["BinTet"]);
    let re = import_mesh_bytes(&glb_bytes, "glb").expect("re-import glb");
    // Default FBX unit is centimetres (2 cm tet -> 0.02 m tet in glTF/GLB => vol = (8/6) * 1e-6 m^3).
    assert!(approx_eq(
        MeshInvariants::compute(&re).volume,
        (8.0 / 6.0) * 1e-6,
        1e-9
    ));
}

#[test]
fn vox_roundtrip_and_dxf_svg_2d_3d_roundtrips_and_ascii_stl_ply() {
    let box_mesh = make_box(4.0, 4.0, 4.0, 1);
    let obj_bytes = export_mesh_bytes_with_unit(&box_mesh, "obj", Unit::Meter).expect("obj");

    // 1. ASCII STL & ASCII PLY export options
    let mut ascii_opts = ConvertOptions::new();
    ascii_opts.encoding = Encoding::Ascii;
    let (stl_ascii, _) =
        convert_bytes(&obj_bytes, Format::Obj, Format::Stl, &ascii_opts).expect("ascii stl");
    assert!(stl_ascii.starts_with(b"solid "));
    let stl_re = import_mesh_bytes(&stl_ascii, "stl").expect("re-import ascii stl");
    assert!(MeshInvariants::compute(&stl_re).watertight);

    let (ply_ascii, _) =
        convert_bytes(&obj_bytes, Format::Obj, Format::Ply, &ascii_opts).expect("ascii ply");
    assert!(std::str::from_utf8(&ply_ascii)
        .expect("utf8")
        .contains("format ascii 1.0"));

    // 2. VOX voxelizer export + MagicaVoxel import
    let mut vox_opts = ConvertOptions::new();
    vox_opts.voxel_res = 8;
    let (vox_bytes, _) =
        convert_bytes(&obj_bytes, Format::Obj, Format::Vox, &vox_opts).expect("obj -> vox");
    assert!(vox_bytes.starts_with(b"VOX "));
    let (glb_from_vox, rep_vox) =
        convert_bytes(&vox_bytes, Format::Vox, Format::Glb, &ConvertOptions::new())
            .expect("vox -> glb");
    assert!(!glb_from_vox.is_empty());
    assert!(rep_vox.watertight);

    // 3. 3D -> 2D DXF section -> 3D extruded GLB
    let mut sec_opts = ConvertOptions::new();
    sec_opts.section_z = Some(0.0);
    let (dxf_2d, _) =
        convert_bytes(&obj_bytes, Format::Obj, Format::Dxf, &sec_opts).expect("3d -> 2d dxf");
    let dxf_text = std::str::from_utf8(&dxf_2d).expect("utf8 dxf");
    assert!(dxf_text.contains("LWPOLYLINE"));

    let mut ext_opts = ConvertOptions::new();
    ext_opts.extrude_depth = 5.0;
    let (glb_ext, rep_ext) =
        convert_bytes(&dxf_2d, Format::Dxf, Format::Glb, &ext_opts).expect("2d dxf -> 3d glb");
    assert!(!glb_ext.is_empty());
    assert!(rep_ext.watertight);
    assert!(approx_eq(rep_ext.size[0], 4.0, 1e-2));
    assert!(approx_eq(rep_ext.size[1], 4.0, 1e-2));
    assert!(approx_eq(rep_ext.size[2], 5.0, 1e-2));
    let re_ext = import_mesh_bytes(&glb_ext, "glb").expect("re-import ext glb");
    assert!(approx_eq(
        MeshInvariants::compute(&re_ext).volume,
        80.0,
        0.5
    ));

    // 4. 2D SVG with outer square + inner hole -> watertight genus-1 3D mesh
    let svg_with_hole = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20">
        <rect x="0" y="0" width="20" height="20"/>
        <circle cx="10" cy="10" r="4"/>
    </svg>"#;
    let mut svg_ext = ConvertOptions::new();
    svg_ext.extrude_depth = 2.0;
    let (svg_glb, rep_svg) =
        convert_bytes(svg_with_hole.as_bytes(), Format::Svg, Format::Glb, &svg_ext)
            .expect("2d svg -> 3d glb");
    assert!(rep_svg.watertight);
    let inv_svg =
        MeshInvariants::compute(&import_mesh_bytes(&svg_glb, "glb").expect("re-import svg glb"));
    let expected_vol = (400.0 - std::f64::consts::PI * 16.0) * 2.0;
    assert!(
        approx_eq(inv_svg.volume, expected_vol, 10.0),
        "svg plate with hole volume {} != ~{}",
        inv_svg.volume,
        expected_vol
    );
}

#[test]
fn polish_edge_cases_wrl_group_usd_xform_dxf_bulge_svg_arc_transform_and_multicolor_vox() {
    // 1. VRML Group + DEF Shape + Appearance/Material preserves both part name AND material color!
    let wrl = r#"#VRML V2.0 utf8
Group {
  children [
    DEF RedTet Shape {
      appearance Appearance {
        material Material { diffuseColor 0.9 0.1 0.2 transparency 0.0 }
      }
      geometry IndexedFaceSet {
        coord Coordinate { point [ 0 0 0, 2 0 0, 0 2 0, 0 0 2 ] }
        coordIndex [ 0 2 1 -1, 0 1 3 -1, 1 2 3 -1, 0 3 2 -1 ]
      }
    }
  ]
}
"#;
    let wrl_parts =
        sculta_core::import::read_wrl_parts(wrl.as_bytes(), true).expect("read wrl group");
    assert_eq!(wrl_parts.len(), 1);
    assert_eq!(wrl_parts[0].0, "RedTet");
    assert!(!wrl_parts[0].1.materials.is_empty());
    assert!(approx_eq(
        f64::from(wrl_parts[0].1.materials[0].color[0]),
        0.9,
        1e-3
    ));
    assert!(MeshInvariants::compute(&wrl_parts[0].1).watertight);

    // 2. USDA single-axis rotateX + xformOpOrder + nested child Mesh inherits parent transform!
    let usda = r#"#usda 1.0
(
    upAxis = "Z"
    metersPerUnit = 1.0
)
def Xform "Rig" {
    float3 xformOp:translate = (10, 0, 0)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    def Mesh "ParentBox" {
        point3f[] points = [(0,0,0), (2,0,0), (2,4,0), (0,4,0), (0,0,1), (2,0,1), (2,4,1), (0,4,1)]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [0,3,2,1, 4,5,6,7, 0,1,5,4, 1,2,6,5, 2,3,7,6, 3,0,4,7]
    }
}
"#;
    let (_, is_yup, usd_parts) = read_usda_parts(usda.as_bytes()).expect("read usda xformOpOrder");
    assert!(!is_yup);
    assert_eq!(usd_parts.len(), 1);
    let inv_u = MeshInvariants::compute(&usd_parts[0].1);
    assert!(inv_u.watertight);
    // Rotated 90 deg around X swaps Y (4) and Z (1): size becomes [2, 1, 4].
    assert!(
        approx_eq(inv_u.size[0], 2.0, 1e-3)
            && approx_eq(inv_u.size[1], 1.0, 1e-3)
            && approx_eq(inv_u.size[2], 4.0, 1e-3),
        "expected [2, 1, 4] after rotateX=90, got {:?}",
        inv_u.size
    );

    // 3. DXF LWPOLYLINE with bulge=1.0 semicircle caps (stadium slot: 10x4 rect + two r=2 semicircles)
    let dxf_slot = concat!(
        "0\nSECTION\n2\nENTITIES\n",
        "0\nLWPOLYLINE\n8\n0\n90\n4\n70\n1\n",
        "10\n0\n20\n0\n",
        "10\n10\n20\n0\n42\n1.0\n",
        "10\n10\n20\n4\n",
        "10\n0\n20\n4\n42\n1.0\n",
        "0\nENDSEC\n0\nEOF\n",
    );
    let mut ext = ConvertOptions::new();
    ext.extrude_depth = 2.0;
    let (slot_glb, slot_rep) =
        convert_bytes(dxf_slot.as_bytes(), Format::Dxf, Format::Glb, &ext).expect("dxf bulge slot");
    assert!(slot_rep.watertight);
    let slot_inv = MeshInvariants::compute(&import_mesh_bytes(&slot_glb, "glb").expect("slot glb"));
    let expected_slot_vol = (40.0 + std::f64::consts::PI * 4.0) * 2.0;
    assert!(
        approx_eq(slot_inv.volume, expected_slot_vol, 1.5),
        "DXF bulge slot volume {} != ~{}",
        slot_inv.volume,
        expected_slot_vol
    );

    // 4. SVG <g transform="translate(5, 5) scale(2)"> + <path> with A elliptical arc command
    let svg_arc = r#"<svg xmlns="http://www.w3.org/2000/svg">
        <g transform="translate(5, 5) scale(2)">
            <path d="M 0 0 L 10 0 A 2 2 0 0 1 10 4 L 0 4 A 2 2 0 0 1 0 0 Z"/>
        </g>
    </svg>"#;
    let (arc_glb, arc_rep) =
        convert_bytes(svg_arc.as_bytes(), Format::Svg, Format::Glb, &ext).expect("svg arc + g xf");
    assert!(arc_rep.watertight);
    let arc_inv = MeshInvariants::compute(&import_mesh_bytes(&arc_glb, "glb").expect("arc glb"));
    // Scaled 2x in X and Y => 4x area * depth 2
    let expected_arc_vol = (40.0 + std::f64::consts::PI * 4.0) * 4.0 * 2.0;
    assert!(
        approx_eq(arc_inv.volume, expected_arc_vol, 4.0),
        "SVG arc+scale volume {} != ~{}",
        arc_inv.volume,
        expected_arc_vol
    );

    // 5. Multi-color VOX export preserves distinct palette colors on re-import!
    let mut left_box = make_box(2.0, 2.0, 2.0, 1);
    left_box.materials.push(Material {
        name: "red".into(),
        color: [1.0, 0.0, 0.0, 1.0],
        ..Default::default()
    });
    for f in &mut left_box.faces {
        f.mat_id = 0;
    }
    let mut right_box = make_box(2.0, 2.0, 2.0, 2);
    right_box.translate(Vec3::new(3.0, 0.0, 0.0));
    right_box.materials.push(Material {
        name: "blue".into(),
        color: [0.0, 0.0, 1.0, 1.0],
        ..Default::default()
    });
    for f in &mut right_box.faces {
        f.mat_id = 0;
    }
    left_box.append_mesh(&right_box);
    let vox_multi =
        sculta_core::export::write_vox_bytes(&left_box, 12).expect("write multicolor vox");
    let vox_re = import_mesh_bytes(&vox_multi, "vox").expect("re-import multicolor vox");
    let has_red = vox_re
        .faces
        .iter()
        .any(|f| f.colors.first().is_some_and(|c| c[0] > 0.9 && c[2] < 0.1));
    let has_blue = vox_re
        .faces
        .iter()
        .any(|f| f.colors.first().is_some_and(|c| c[2] > 0.9 && c[0] < 0.1));
    assert!(
        has_red && has_blue,
        "multi-color VOX should preserve both red and blue voxels"
    );

    // 6. Collada (.dae) round-trip preserves material diffuse color!
    let mut green_box = make_box(2.0, 2.0, 2.0, 1);
    green_box.materials.push(Material {
        name: "emerald".into(),
        color: [0.1, 0.85, 0.3, 1.0],
        ..Default::default()
    });
    for f in &mut green_box.faces {
        f.mat_id = 0;
    }
    let dae_bytes = export_mesh_bytes_with_unit(&green_box, "dae", Unit::Meter).expect("write dae");
    let (_, _, dae_parts) = sculta_core::import::read_dae_parts(&dae_bytes).expect("read dae");
    assert_eq!(dae_parts.len(), 1);
    assert!(!dae_parts[0].1.materials.is_empty());
    assert!(approx_eq(
        f64::from(dae_parts[0].1.materials[0].color[1]),
        0.85,
        1e-3
    ));

    // 7. AMF top-level <material id="7"><color> referenced by <volume materialid="7">
    let amf_mat = r#"<?xml version="1.0" encoding="UTF-8"?>
<amf unit="millimeter">
  <material id="7">
    <color><r>0.8</r><g>0.2</g><b>0.9</b><a>1.0</a></color>
  </material>
  <object id="1">
    <metadata type="name">PurpleTet</metadata>
    <mesh>
      <vertices>
        <vertex><coordinates><x>0</x><y>0</y><z>0</z></coordinates></vertex>
        <vertex><coordinates><x>2</x><y>0</y><z>0</z></coordinates></vertex>
        <vertex><coordinates><x>0</x><y>2</y><z>0</z></coordinates></vertex>
        <vertex><coordinates><x>0</x><y>0</y><z>2</z></coordinates></vertex>
      </vertices>
      <volume materialid="7">
        <triangle><v1>0</v1><v2>2</v2><v3>1</v3></triangle>
        <triangle><v1>0</v1><v2>1</v2><v3>3</v3></triangle>
        <triangle><v1>1</v1><v2>2</v2><v3>3</v3></triangle>
        <triangle><v1>0</v1><v2>3</v2><v3>2</v3></triangle>
      </volume>
    </mesh>
  </object>
</amf>"#;
    let (amf_u, amf_parts) =
        sculta_core::import::read_amf_parts(amf_mat.as_bytes()).expect("read amf mat");
    assert_eq!(amf_u, Unit::Millimeter);
    assert_eq!(amf_parts[0].0, "PurpleTet");
    assert!(approx_eq(
        f64::from(amf_parts[0].1.materials[0].color[0]),
        0.8,
        1e-3
    ));
    assert!(approx_eq(
        f64::from(amf_parts[0].1.materials[0].color[2]),
        0.9,
        1e-3
    ));

    // 8. X3D <Shape DEF="MyPart"> preserves part name
    let x3d_named = r#"<X3D><Scene>
      <Shape DEF="BracketShape">
        <IndexedFaceSet coordIndex="0 2 1 -1 0 1 3 -1 1 2 3 -1 0 3 2 -1">
          <Coordinate point="0 0 0 1 0 0 0 1 0 0 0 1"/>
        </IndexedFaceSet>
      </Shape>
    </Scene></X3D>"#;
    let x3d_parts =
        sculta_core::import::read_x3d_parts(x3d_named.as_bytes(), true).expect("read x3d shape");
    assert_eq!(x3d_parts[0].0, "BracketShape");

    // 9. FBX PreRotation + Material DiffuseColor + Connections
    let fbx_pre_mat = r#"; FBX 7.4.0 project file
GlobalSettings:  {
    Properties70:  {
        P: "UnitScaleFactor", "double", "Number", "", 100.0
        P: "UpAxis", "int", "Integer", "", 2
    }
}
Objects:  {
    Geometry: 1001, "Geometry::BoxGeo", "Mesh" {
        Vertices: *24 {
            a: 0,0,0, 2,0,0, 2,4,0, 0,4,0, 0,0,1, 2,0,1, 2,4,1, 0,4,1
        }
        PolygonVertexIndex: *24 {
            a: 0,3,2,-2, 4,5,6,-8, 0,1,5,-5, 1,2,6,-6, 2,3,7,-7, 3,0,4,-8
        }
    }
    Model: 2001, "Model::RotatedBox", "Mesh" {
        Properties70:  {
            P: "PreRotation", "Vector3D", "Vector", "", 90, 0, 0
        }
    }
    Material: 3001, "Material::Copper", "" {
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A", 0.72, 0.45, 0.20
        }
    }
}
Connections:  {
    C: "OO", 1001, 2001
    C: "OO", 3001, 2001
}
"#;
    let (fbx_u, fbx_yup, fbx_parts) =
        read_fbx_parts(fbx_pre_mat.as_bytes()).expect("read fbx pre-rot + mat");
    assert_eq!(fbx_u, Unit::Meter);
    assert!(!fbx_yup);
    assert_eq!(fbx_parts.len(), 1);
    assert_eq!(fbx_parts[0].0, "RotatedBox");
    assert!(!fbx_parts[0].1.materials.is_empty());
    assert!(approx_eq(
        f64::from(fbx_parts[0].1.materials[0].color[0]),
        0.72,
        1e-3
    ));
    let fbx_inv = MeshInvariants::compute(&fbx_parts[0].1);
    assert!(fbx_inv.watertight);
    // 90 deg PreRotation around X swaps Y (4) and Z (1) -> [2, 1, 4]
    assert!(
        approx_eq(fbx_inv.size[0], 2.0, 1e-3)
            && approx_eq(fbx_inv.size[1], 1.0, 1e-3)
            && approx_eq(fbx_inv.size[2], 4.0, 1e-3),
        "FBX PreRotation size {:?} != [2, 1, 4]",
        fbx_inv.size
    );
}
