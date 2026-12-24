use sculta_core::{Scene, Unit};
use sculta_lang::pipeline::eval_pipe;

/// Minimal valid 1x1 RGBA PNG bytes for texture attachment tests (#471).
fn minimal_png_1x1() -> Vec<u8> {
    // 1x1 transparent PNG
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG sig
        0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R', // IHDR
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1x1
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4, 0x89,
        0x00, 0x00, 0x00, 0x0A, b'I', b'D', b'A', b'T', // IDAT
        0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01,
        0x0D, 0x0A, 0x2D, 0xB4,
        0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', // IEND
        0xAE, 0x42, 0x60, 0x82,
    ]
}

/// Build a tiny valid synthetic TrueType `.ttf` font containing simple rectangular glyphs for
/// `'H'` (U+0048) and `'i'` (U+0069) to test the pure-Rust TTF outline parser (#386).
fn synthetic_minimal_ttf() -> Vec<u8> {
    fn push_u16(b: &mut Vec<u8>, v: u16) {
        b.extend_from_slice(&v.to_be_bytes());
    }
    fn push_i16(b: &mut Vec<u8>, v: i16) {
        b.extend_from_slice(&v.to_be_bytes());
    }
    fn push_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_be_bytes());
    }

    // Simple 1-contour rectangular glyph (4 on-curve points, clockwise in TrueType = outer).
    fn rect_glyph(x0: i16, y0: i16, x1: i16, y1: i16) -> Vec<u8> {
        let mut g = Vec::new();
        push_i16(&mut g, 1); // numberOfContours
        push_i16(&mut g, x0);
        push_i16(&mut g, y0);
        push_i16(&mut g, x1);
        push_i16(&mut g, y1);
        push_u16(&mut g, 3); // endPtsOfContours[0] = 3 (4 points)
        push_u16(&mut g, 0); // instructionLength
        // Flags: all 4 points on-curve (0x01), 16-bit deltas (no short/same flags)
        g.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        // Points: (x0,y0) -> (x0,y1) -> (x1,y1) -> (x1,y0)
        // x deltas: x0, 0, x1-x0, 0
        push_i16(&mut g, x0);
        push_i16(&mut g, 0);
        push_i16(&mut g, x1 - x0);
        push_i16(&mut g, 0);
        // y deltas: y0, y1-y0, 0, -(y1-y0)
        push_i16(&mut g, y0);
        push_i16(&mut g, y1 - y0);
        push_i16(&mut g, 0);
        push_i16(&mut g, -(y1 - y0));
        while g.len() % 4 != 0 {
            g.push(0);
        }
        g
    }

    // Glyphs: 0 = .notdef (empty), 1 = 'H' (0x48), 2 = 'i' (0x69)
    let g1 = rect_glyph(50, 0, 550, 700);
    let g2 = rect_glyph(100, 0, 300, 500);
    let mut glyf = Vec::new();
    let off0 = 0u32;
    let off1 = glyf.len() as u32;
    glyf.extend_from_slice(&g1);
    let off2 = glyf.len() as u32;
    glyf.extend_from_slice(&g2);
    let off3 = glyf.len() as u32;

    // loca (format 1 = long u32 offsets, numGlyphs + 1 = 4 entries)
    let mut loca = Vec::new();
    for off in [off0, off1, off2, off3] {
        push_u32(&mut loca, off);
    }

    // head (54 bytes): unitsPerEm=1000 at 18, indexToLocFormat=1 at 50
    let mut head = vec![0u8; 54];
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[50..52].copy_from_slice(&1u16.to_be_bytes());

    // maxp (6 bytes): version 1.0, numGlyphs = 3
    let mut maxp = Vec::new();
    push_u32(&mut maxp, 0x0001_0000);
    push_u16(&mut maxp, 3);

    // hhea (36 bytes): numberOfHMetrics = 3 at offset 34
    let mut hhea = vec![0u8; 36];
    hhea[34..36].copy_from_slice(&3u16.to_be_bytes());

    // hmtx: 3 * (advanceWidth u16, lsb i16)
    let mut hmtx = Vec::new();
    for adv in [500u16, 650, 400] {
        push_u16(&mut hmtx, adv);
        push_i16(&mut hmtx, 0);
    }

    // cmap: 1 subtable (platform 3, encoding 1 -> format 4) mapping 0x48->1, 0x69->2
    let mut fmt4 = Vec::new();
    push_u16(&mut fmt4, 4); // format
    let len_pos = fmt4.len();
    push_u16(&mut fmt4, 0); // length placeholder
    push_u16(&mut fmt4, 0); // language
    push_u16(&mut fmt4, 6); // segCountX2 = 3 segments * 2
    push_u16(&mut fmt4, 4); // searchRange
    push_u16(&mut fmt4, 1); // entrySelector
    push_u16(&mut fmt4, 2); // rangeShift
    // endCode: 0x0048, 0x0069, 0xFFFF
    for v in [0x0048u16, 0x0069, 0xFFFF] {
        push_u16(&mut fmt4, v);
    }
    push_u16(&mut fmt4, 0); // reservedPad
    // startCode
    for v in [0x0048u16, 0x0069, 0xFFFF] {
        push_u16(&mut fmt4, v);
    }
    // idDelta: (1 - 0x48), (2 - 0x69), 1
    push_i16(&mut fmt4, 1i16 - 0x0048);
    push_i16(&mut fmt4, 2i16 - 0x0069);
    push_i16(&mut fmt4, 1);
    // idRangeOffset: all 0
    for _ in 0..3 {
        push_u16(&mut fmt4, 0);
    }
    let fmt4_len = fmt4.len() as u16;
    fmt4[len_pos..len_pos + 2].copy_from_slice(&fmt4_len.to_be_bytes());

    let mut cmap = Vec::new();
    push_u16(&mut cmap, 0); // version
    push_u16(&mut cmap, 1); // numTables
    push_u16(&mut cmap, 3); // platformID (Windows)
    push_u16(&mut cmap, 1); // encodingID (Unicode BMP)
    push_u32(&mut cmap, 12); // offset to format 4 subtable
    cmap.extend_from_slice(&fmt4);

    let tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"cmap", cmap),
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];

    let num_tables = tables.len() as u16;
    let mut font = Vec::new();
    push_u32(&mut font, 0x0001_0000); // TrueType sfnt
    push_u16(&mut font, num_tables);
    push_u16(&mut font, 64);
    push_u16(&mut font, 2);
    push_u16(&mut font, 48);

    let mut offset = 12u32 + (tables.len() as u32) * 16;
    let mut padded_bodies = Vec::new();
    for (tag, mut body) in tables {
        let orig_len = body.len() as u32;
        while body.len() % 4 != 0 {
            body.push(0);
        }
        font.extend_from_slice(tag);
        push_u32(&mut font, 0); // checksum (unused by parser)
        push_u32(&mut font, offset);
        push_u32(&mut font, orig_len);
        offset += body.len() as u32;
        padded_bodies.push(body);
    }
    for body in padded_bodies {
        font.extend_from_slice(&body);
    }
    font
}

#[test]
fn issue_465_heightfield_csv_json_and_sandbox() {
    let mut scene = Scene::new();
    scene.allow_fs_import = false;
    scene.insert_asset(
        "relief.asc",
        b"ncols 4\nnrows 4\nxllcorner 0\nyllcorner 0\ncellsize 2.0\n1 2 2 1\n2 5 5 2\n2 5 5 2\n1 2 2 1\n"
            .to_vec(),
    );
    scene.insert_asset("dims.csv", b"name,w,h\nplate,10,4\npost,2,8\n".to_vec());
    scene.insert_asset(
        "cfg.json",
        br#"{"enclosure":{"w":20,"d":12,"h":6},"holes":[[-6,0,0],[6,0,0]]}"#.to_vec(),
    );

    eval_pipe(
        &mut scene,
        r#"
        terrain = heightfield("relief.asc", base=0.0, z_scale=0.5)
        grid_part = heightfield([[1, 2, 1], [2, 4, 2], [1, 2, 1]], cell=1.5, base=0.0)
        rows = load_csv("dims.csv", header=true)
        w_csv = rows[0][1]
        h_csv = rows[0][2]
        from_csv = box(w_csv, h_csv, 2)
        w_json = load_json("cfg.json", key="enclosure.w")
        d_json = load_json("cfg.json", key="enclosure.d")
        h_json = load_json("cfg.json", key="enclosure.h")
        holes = load_json("cfg.json", key="holes")
        from_json = box(w_json, d_json, h_json) | cut(cyl(1.5, h_json + 2), at=holes)
        "#,
    )
    .expect("data-file import script failed");

    for name in ["terrain", "grid_part", "from_csv", "from_json"] {
        let inv = scene.get_invariants(name).expect("missing part");
        assert!(inv.watertight, "{name} not watertight: {inv:?}");
        assert_eq!(inv.non_manifold_edges, 0, "{name} non-manifold");
        assert!(inv.volume > 0.0, "{name} volume <= 0");
    }
    let sz_csv = scene.get_part("from_csv").unwrap().aabb().size();
    assert!((sz_csv.x - 10.0).abs() < 1e-6 && (sz_csv.y - 4.0).abs() < 1e-6);
    let sz_json = scene.get_part("from_json").unwrap().aabb().size();
    assert!((sz_json.x - 20.0).abs() < 1e-6 && (sz_json.y - 12.0).abs() < 1e-6);

    // Confirm filesystem sandbox refusal when allow_fs=false and asset is absent
    let err = eval_pipe(&mut scene, r#"x = load_json("/etc/hosts")"#).unwrap_err();
    assert!(
        err.contains("disabled") || err.contains("not registered"),
        "expected sandbox error, got: {err}"
    );
}

#[test]
fn issue_466_internal_bevel_and_worm_gears() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        ring = gear(24, module=1.0, h=4.0, internal=true, rim=3.0)
        bevel = bevel_gear(16, module=1.0, cone=45.0, face_width=4.0, bore=2.0)
        screw = worm(module=1.0, starts=2, length=18.0)
        "#,
    )
    .expect("gear types script failed");

    for name in ["ring", "bevel", "screw"] {
        let inv = scene.get_invariants(name).expect("missing gear part");
        assert!(inv.watertight, "{name} not watertight: {inv:?}");
        assert_eq!(inv.non_manifold_edges, 0, "{name} non-manifold");
        assert!(inv.volume > 10.0, "{name} unexpectedly tiny volume {}", inv.volume);
    }
    // Internal ring gear must have a central hole (genus >= 1)
    assert!(scene.get_invariants("ring").unwrap().genus >= 1);
    // Bevel gear tapers: top vertices are strictly narrower than bottom vertices
    let bevel = scene.get_part("bevel").unwrap();
    let bb = bevel.aabb();
    let max_r_bot = bevel
        .verts
        .iter()
        .filter(|v| v.z < bb.min.z + 0.05)
        .map(|v| v.x.hypot(v.y))
        .fold(0.0_f64, f64::max);
    let max_r_top = bevel
        .verts
        .iter()
        .filter(|v| v.z > bb.max.z - 0.05)
        .map(|v| v.x.hypot(v.y))
        .fold(0.0_f64, f64::max);
    assert!(
        max_r_top < max_r_bot * 0.9,
        "expected bevel gear taper: top_r={max_r_top}, bot_r={max_r_bot}"
    );
}

#[test]
fn issue_471_mat_texture_and_emissive_glb_roundtrip() {
    let mut scene = Scene::new();
    scene.insert_asset("albedo.png", minimal_png_1x1());
    scene.insert_asset("glow.png", minimal_png_1x1());

    eval_pipe(
        &mut scene,
        r#"
        panel = box(4, 4, 0.5)
          | box_uv(scale=1.0)
          | mat("sign", color=(1, 1, 1), texture="albedo.png", emissive=(1, 0.9, 0.7), emissive_texture="glow.png")
        "#,
    )
    .expect("mat texture script failed");

    let panel = scene.get_part("panel").unwrap();
    assert_eq!(panel.materials.len(), 1);
    assert!(panel.materials[0].base_color_tex.is_some());
    assert!(panel.materials[0].emissive_tex.is_some());

    let glb = sculta_core::export::export_mesh_bytes(panel, "glb").expect("glb export failed");
    let reimported = sculta_core::import::import_mesh_bytes(&glb, "glb").expect("glb import failed");
    assert!(
        reimported
            .materials
            .iter()
            .any(|m| m.base_color_tex.is_some() && m.emissive_tex.is_some()),
        "GLB round-trip dropped base_color_tex or emissive_tex"
    );
}

#[test]
fn issue_386_truetype_text3d_and_cff_rejection() {
    let mut scene = Scene::new();
    scene.insert_asset("mini.ttf", synthetic_minimal_ttf());
    scene.insert_asset("bad.otf", b"OTTO\x00\x01\x00\x00\x00\x00\x00\x00".to_vec());

    eval_pipe(
        &mut scene,
        r#"
        label = text3d("Hi", 2.0, 0.4, font="mini.ttf")
        "#,
    )
    .expect("TTF text3d failed");

    let inv = scene.get_invariants("label").unwrap();
    assert!(inv.watertight, "TTF text3d not watertight: {inv:?}");
    assert_eq!(inv.non_manifold_edges, 0);
    assert!(inv.volume > 0.1);
    // TrueType supports lowercase without uppercase warning
    let warns = scene.take_warnings();
    assert!(warns.is_empty(), "unexpected warnings: {warns:?}");

    let err = eval_pipe(&mut scene, r#"bad = text3d("Hi", 2.0, 0.4, font="bad.otf")"#).unwrap_err();
    assert!(
        err.contains("CFF") || err.contains("TrueType"),
        "expected CFF/TrueType error, got: {err}"
    );
}

#[test]
fn issue_779_offset_and_conform_surface_detail() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        base = box(2, 2, 2)
        swollen = base | offset(0.25)
        dome = sphere(3.0, segs=32)
        badge = conform(rect2d(1.2, 1.2), onto=dome, t=0.15, dir=(0, 0, -1), offset=0.02)
        "#,
    )
    .expect("offset/conform script failed");

    let base_vol = scene.get_invariants("base").unwrap().volume;
    let s_inv = scene.get_invariants("swollen").unwrap();
    assert!(s_inv.watertight, "offset mesh not watertight: {s_inv:?}");
    assert!(s_inv.volume > base_vol * 1.4, "expected offset to enlarge volume");

    let badge = scene.get_part("badge").unwrap();
    let b_inv = scene.get_invariants("badge").unwrap();
    assert!(b_inv.watertight, "conform badge not watertight: {b_inv:?}");
    assert_eq!(b_inv.non_manifold_edges, 0);
    assert!(b_inv.volume > 0.05);
    // Badge should lie near the top of the r=3 sphere (z > 2.5)
    assert!(badge.aabb().max.z > 2.8, "badge did not conform to dome top: {:?}", badge.aabb());
}

#[test]
fn issue_338_vector_pdf_blueprint_export() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        units("mm")
        flange = box(40, 20, 6) | cut(cyl(5, 10))
        "#,
    )
    .expect("flange failed");

    let flange = scene.get_part("flange").unwrap();
    let pdf = sculta_core::export::export_mesh_bytes_with_unit(
        flange,
        "pdf",
        Unit::Millimeter,
    )
    .expect("PDF blueprint export failed");
    let text = String::from_utf8_lossy(&pdf);
    assert!(text.starts_with("%PDF-1.4"), "missing PDF header");
    assert!(text.contains("%%EOF"), "missing PDF EOF");
    assert!(text.contains(" m ") && text.contains(" l S\n"), "missing vector paths in PDF");
    assert!(text.contains(" Tj ET\n"), "missing dimension/title text in PDF");
}

#[test]
fn issue_167_box_uv_atlas_subrect() {
    let mut scene = Scene::new();
    eval_pipe(
        &mut scene,
        r#"
        tile = box(2, 2, 2) | box_uv(scale=1.0, rect=(0.25, 0.5, 0.5, 0.75))
        "#,
    )
    .expect("box_uv rect failed");

    let m = scene.get_part("tile").unwrap();
    let mut count = 0usize;
    for f in &m.faces {
        assert!(!f.uvs.is_empty(), "missing UVs");
        for &[u, v] in &f.uvs {
            assert!(
                (0.25 - 1e-5..=0.5 + 1e-5).contains(&u) && (0.5 - 1e-5..=0.75 + 1e-5).contains(&v),
                "UV ({u}, {v}) outside atlas rect"
            );
            count += 1;
        }
    }
    assert!(count >= 24);
}
