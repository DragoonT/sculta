//! Tests for per-corner vertex colors (`Face::colors`), `op_vcolor`, and glTF 2.0 `COLOR_0` export/import.

use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::export::write_glb_bytes;
use sculta_core::import::read_glb_bytes_with_opts;
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use sculta_core::ops::{decimate_mesh, mirror_mesh, op_vcolor, VColorParams};
use sculta_core::primitives::{make_box, make_sphere};
use sculta_core::selector::FaceSelector;
use sculta_core::{MeshInvariants, Scene};

fn parse_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() >= 20 && &glb[0..4] == b"glTF", "invalid GLB header");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json_bytes = &glb[20..20 + json_len];
    serde_json::from_slice(json_bytes).expect("valid GLB JSON chunk")
}

#[test]
fn vcolor_height_gradient_and_glb_color0_roundtrip() {
    let cube = make_box(1.0, 1.0, 2.0, 1);
    let low = [0.2, 0.3, 0.4, 1.0];
    let high = [0.8, 0.9, 1.0, 1.0];
    let painted = op_vcolor(
        &cube,
        &VColorParams {
            low: Some(low),
            high: Some(high),
            axis: 2,
            ..Default::default()
        },
    )
    .expect("gradient vcolor");

    let inv = MeshInvariants::compute(&painted);
    assert!(inv.watertight && inv.non_manifold_edges == 0, "inv={inv:?}");

    // Verify top corners match `high` and bottom corners match `low`.
    let mut saw_low = false;
    let mut saw_high = false;
    for f in &painted.faces {
        assert_eq!(f.colors.len(), f.verts.len());
        for (&vi, &col) in f.verts.iter().zip(&f.colors) {
            let z = painted.verts[vi].z;
            if z < -0.9 {
                saw_low = true;
                for k in 0..4 {
                    assert!((col[k] - low[k]).abs() < 1e-5, "low mismatch: {col:?}");
                }
            } else if z > 0.9 {
                saw_high = true;
                for k in 0..4 {
                    assert!((col[k] - high[k]).abs() < 1e-5, "high mismatch: {col:?}");
                }
            }
        }
    }
    assert!(saw_low && saw_high);

    // Export single-part GLB and inspect COLOR_0 accessor.
    let glb = write_glb_bytes(&painted, true).expect("write_glb_bytes");
    let doc = parse_glb_json(&glb);
    let prim = &doc["meshes"][0]["primitives"][0];
    let col_acc_idx = prim["attributes"]["COLOR_0"]
        .as_u64()
        .expect("COLOR_0 attribute present") as usize;
    let pos_acc_idx = prim["attributes"]["POSITION"].as_u64().expect("POSITION") as usize;
    let col_acc = &doc["accessors"][col_acc_idx];
    let pos_acc = &doc["accessors"][pos_acc_idx];
    assert_eq!(col_acc["componentType"].as_u64(), Some(5123)); // UNSIGNED_SHORT
    assert_eq!(col_acc["normalized"].as_bool(), Some(true));
    assert_eq!(col_acc["type"].as_str(), Some("VEC4"));
    assert_eq!(col_acc["count"].as_u64(), pos_acc["count"].as_u64());

    // Plain uncolored mesh must NOT emit COLOR_0.
    let plain_glb = write_glb_bytes(&cube, true).expect("plain glb");
    let plain_doc = parse_glb_json(&plain_glb);
    assert!(plain_doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"].is_null());

    // Roundtrip through GLB importer preserves Face::colors accurately.
    let imported = read_glb_bytes_with_opts(&glb, Some(true)).expect("read_glb_bytes");
    assert!(imported.faces.iter().all(|f| f.colors.len() == f.verts.len()));
    let mut rt_low = false;
    let mut rt_high = false;
    for f in &imported.faces {
        for (&vi, &col) in f.verts.iter().zip(&f.colors) {
            let z = imported.verts[vi].z;
            if z < -0.9 {
                rt_low = true;
                for k in 0..3 {
                    assert!((col[k] - low[k]).abs() < 2e-3, "rt low mismatch: {col:?}");
                }
            } else if z > 0.9 {
                rt_high = true;
                for k in 0..3 {
                    assert!((col[k] - high[k]).abs() < 2e-3, "rt high mismatch: {col:?}");
                }
            }
        }
    }
    assert!(rt_low && rt_high);
}

#[test]
fn vcolor_toon_steps_and_ao_directional_shading() {
    let sphere = make_sphere(1.0, 12, 8, 1);
    let toon = op_vcolor(
        &sphere,
        &VColorParams {
            color: Some([0.9, 0.6, 0.3, 1.0]),
            sun: Some(Vec3::new(0.0, 0.0, 1.0)),
            ambient: 0.3,
            steps: 3,
            ao: 0.25,
            ..Default::default()
        },
    )
    .expect("toon vcolor");

    let mut top_r = 0.0f32;
    let mut bot_r = 1.0f32;
    for (fi, f) in toon.faces.iter().enumerate() {
        let n = toon.face_normal(fi);
        if n.z > 0.8 {
            top_r = top_r.max(f.colors[0][0]);
        } else if n.z < -0.8 {
            bot_r = bot_r.min(f.colors[0][0]);
        }
    }
    assert!(top_r > 0.85, "sunlit top should stay bright, got {top_r}");
    assert!(bot_r < 0.25, "shadowed + AO underside should darken, got {bot_r}");
}

#[test]
fn vcolor_selective_faces_and_multiply_layering() {
    let cube = make_box(1.0, 1.0, 1.0, 1);
    let top_red = op_vcolor(
        &cube,
        &VColorParams {
            selector: Some(FaceSelector::parse_simple("top").expect("top")),
            color: Some([1.0, 0.0, 0.0, 1.0]),
            ..Default::default()
        },
    )
    .expect("top red");
    let layered = op_vcolor(
        &top_red,
        &VColorParams {
            color: Some([0.5, 0.5, 0.5, 1.0]),
            multiply: true,
            ..Default::default()
        },
    )
    .expect("multiply pass");

    let mut checked_top = false;
    let mut checked_other = false;
    for (fi, f) in layered.faces.iter().enumerate() {
        let n = layered.face_normal(fi);
        if n.z > 0.9 {
            checked_top = true;
            assert!((f.colors[0][0] - 0.5).abs() < 1e-5 && f.colors[0][1].abs() < 1e-5);
        } else {
            checked_other = true;
            assert!((f.colors[0][0] - 0.5).abs() < 1e-5 && (f.colors[0][1] - 0.5).abs() < 1e-5);
        }
    }
    assert!(checked_top && checked_other);
}

#[test]
fn scene_glb_exports_color0_only_for_colored_parts() {
    let mut scene = Scene::new();
    let colored = op_vcolor(
        &make_box(1.0, 1.0, 1.0, 1),
        &VColorParams {
            color: Some([0.3, 0.7, 0.9, 1.0]),
            ..Default::default()
        },
    )
    .expect("colored box");
    let plain = make_box(1.0, 1.0, 1.0, 2);
    scene.set_part("colored", colored).expect("set colored");
    scene.set_part("plain", plain).expect("set plain");

    let glb = scene.export_scene_glb_bytes(true).expect("scene glb");
    let doc = parse_glb_json(&glb);
    let meshes = doc["meshes"].as_array().expect("meshes array");
    let colored_count = meshes
        .iter()
        .filter(|m| !m["primitives"][0]["attributes"]["COLOR_0"].is_null())
        .count();
    let plain_count = meshes
        .iter()
        .filter(|m| m["primitives"][0]["attributes"]["COLOR_0"].is_null())
        .count();
    assert_eq!(colored_count, 1, "exactly one mesh should carry COLOR_0");
    assert_eq!(plain_count, 1, "uncolored mesh should omit COLOR_0");
}

const LOW: [f32; 4] = [0.9, 0.2, 0.1, 1.0];
const HIGH: [f32; 4] = [0.1, 0.3, 0.9, 1.0];

/// A sphere painted with a z gradient from `LOW` at `at.z - 1` to `HIGH` at `at.z + 1`.
fn painted_sphere(at: Vec3) -> PolyMesh {
    let mut sphere = make_sphere(1.0, 32, 16, 1);
    sphere.translate(at);
    op_vcolor(&sphere, &VColorParams { low: Some(LOW), high: Some(HIGH), axis: 2, ..Default::default() })
        .expect("gradient vcolor")
}

/// The color `painted_sphere(at)` gives height `z`: linear, so interpolation reproduces it exactly.
fn gradient_at(z: f64, at: Vec3) -> [f32; 4] {
    let t = ((z - (at.z - 1.0)) / 2.0).clamp(0.0, 1.0) as f32;
    [0, 1, 2, 3].map(|k| LOW[k] + t * (HIGH[k] - LOW[k]))
}

/// Checks every colored corner against the gradient; returns (colored, uncolored) face counts,
/// with the faces tagged `tool_tag` required to be the uncolored ones.
fn check_gradient(m: &PolyMesh, at: Vec3, tool_tag: &str, tol: f32) -> (usize, usize) {
    let (mut colored, mut plain) = (0, 0);
    for f in &m.faces {
        let from_tool = f.tags.iter().any(|t| t.as_str() == tool_tag);
        if f.colors.is_empty() {
            assert!(from_tool, "a face of the painted part lost its colors: tags {:?}", f.tags);
            plain += 1;
            continue;
        }
        assert!(!from_tool, "a face of the unpainted tool got colors");
        assert_eq!(f.colors.len(), f.verts.len());
        for (&vi, c) in f.verts.iter().zip(&f.colors) {
            let want = gradient_at(m.verts[vi].z, at);
            let err = (0..4).map(|k| (c[k] - want[k]).abs()).fold(0.0f32, f32::max);
            assert!(err <= tol, "corner at {:?}: {c:?}, gradient gives {want:?}", m.verts[vi]);
        }
        colored += 1;
    }
    (colored, plain)
}

#[test]
fn booleans_keep_and_interpolate_vertex_colors() {
    let at = Vec3::new(0.0, 0.0, 0.0);
    let painted = painted_sphere(at);
    // A box through the top of the sphere: it splits sphere faces, and most faces stay whole.
    let mut tool = make_box(0.8, 0.8, 0.8, 2);
    tool.translate(Vec3::new(0.2, 0.1, 0.9));
    for op in [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect] {
        let res = boolean_op(&painted, &tool, op, Some("box"), 3).expect("boolean");
        let (colored, plain) = check_gradient(&res, at, "bool:box", 1e-4);
        assert!(colored > 0 && plain > 0, "{op:?}: {colored} colored, {plain} plain faces");
    }
}

#[test]
fn box_booleans_interpolate_split_faces_and_inserted_edge_corners() {
    let painted = op_vcolor(
        &make_box(2.0, 2.0, 2.0, 1),
        &VColorParams { low: Some(LOW), high: Some(HIGH), axis: 2, ..Default::default() },
    ).expect("gradient vcolor");
    let mut tool = make_box(1.0, 1.0, 1.0, 2);
    tool.translate(Vec3::new(1.0, 0.0, 0.0));
    for op in [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect] {
        let out = boolean_op(&painted, &tool, op, Some("box"), 3).expect("box boolean");
        let (colored, plain) = check_gradient(&out, Vec3::ZERO, "bool:box", 1e-6);
        assert!(colored > 0 && plain > 0);
        if op != BoolOp::Intersect {
            assert!(out.faces.iter().any(|f| f.colors.len() > 4), "expected extra edge corners");
        }
    }
}

#[test]
fn a_painted_tool_keeps_its_own_colors_through_a_boolean() {
    let (at_a, at_b) = (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.2));
    let res = boolean_op(&painted_sphere(at_a), &painted_sphere(at_b), BoolOp::Union, Some("top"), 3)
        .expect("union");
    let (mut from_a, mut from_b) = (0, 0);
    for f in &res.faces {
        assert_eq!(f.colors.len(), f.verts.len(), "every face of two painted parts keeps colors");
        let at = if f.tags.iter().any(|t| t.as_str() == "bool:top") {
            from_b += 1;
            at_b
        } else {
            from_a += 1;
            at_a
        };
        for (&vi, c) in f.verts.iter().zip(&f.colors) {
            let want = gradient_at(res.verts[vi].z, at);
            assert!((0..4).all(|k| (c[k] - want[k]).abs() <= 1e-4), "{c:?} vs {want:?}");
        }
    }
    assert!(from_a > 0 && from_b > 0);
}

#[test]
fn coplanar_faces_of_two_painted_parts_keep_their_own_colors() {
    // Two slabs side by side, painted red and blue: the union's top, bottom, front and back are
    // each one plane made of faces from both. Cleanup must not stretch a red face over the blue side.
    let (red, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    let paint = |m: &PolyMesh, c| op_vcolor(m, &VColorParams { color: Some(c), ..Default::default() }).expect("vcolor");
    let a = paint(&make_box(2.0, 2.0, 1.0, 1), red);
    let mut b = make_box(2.0, 2.0, 1.0, 2);
    b.translate(Vec3::new(2.0, 0.0, 0.0));
    let b = paint(&b, blue);
    let res = boolean_op(&a, &b, BoolOp::Union, Some("b"), 3).expect("union");
    let inside = |p: Vec3, c: Vec3| (p.x - c.x).abs() <= 1.0 + 1e-9 && (p.y - c.y).abs() <= 1.0 + 1e-9;
    let mut top = [false; 2];
    for f in &res.faces {
        assert_eq!(f.colors.len(), f.verts.len(), "every face of two painted parts keeps colors");
        let is_red = f.colors.iter().all(|c| *c == red);
        assert!(is_red || f.colors.iter().all(|c| *c == blue), "a face mixes the two colors: {:?}", f.colors);
        let center = if is_red { Vec3::new(0.0, 0.0, 0.0) } else { Vec3::new(2.0, 0.0, 0.0) };
        for &vi in &f.verts {
            let p = res.verts[vi];
            assert!(inside(p, center), "a {} face reaches {p:?}, outside its own part", if is_red { "red" } else { "blue" });
        }
        if f.verts.iter().all(|&vi| (res.verts[vi].z - 0.5).abs() < 1e-9) {
            top[usize::from(is_red)] = true;
        }
    }
    assert_eq!(top, [true, true], "the top contains both colors");
}

#[test]
fn mirror_of_overlapping_halves_keeps_vertex_colors() {
    let at = Vec3::new(0.6, 0.0, 0.0);
    let res = mirror_mesh(&painted_sphere(at), 'x', true, 3).expect("mirror");
    // Both halves are the painted sphere, so no face may come out plain.
    let (colored, plain) = check_gradient(&res, at, "-", 1e-4);
    assert!(colored > 0 && plain == 0);
    assert!(res.aabb().min.x < -1.5, "the reflected half is there");
}

#[test]
fn decimate_keeps_vertex_colors() {
    let at = Vec3::new(0.0, 0.0, 0.0);
    let painted = painted_sphere(at);
    let res = decimate_mesh(&painted, 0.5, None, 3).expect("decimate");
    assert!(res.faces.len() < painted.faces.len());
    // A collapse can move a vertex slightly off the sphere; it takes the color of the nearest point
    // of the original surface, while the gradient here is read at the vertex's own height.
    let (colored, plain) = check_gradient(&res, at, "-", 0.005);
    assert!(colored == res.faces.len() && plain == 0);
}

#[test]
fn vcolor_validation_errors() {
    let cube = make_box(1.0, 1.0, 1.0, 1);
    assert!(op_vcolor(&cube, &VColorParams { axis: 3, ..Default::default() }).is_err());
    assert!(op_vcolor(&cube, &VColorParams { steps: 1, ..Default::default() }).is_err());
    assert!(op_vcolor(&cube, &VColorParams { ambient: 1.5, ..Default::default() }).is_err());
    assert!(op_vcolor(&cube, &VColorParams { ao: -0.1, ..Default::default() }).is_err());
    assert!(op_vcolor(&cube, &VColorParams { sun: Some(Vec3::ZERO), ..Default::default() }).is_err());
}

#[test]
fn translucent_vcolor_emits_alpha_mode_blend_in_part_and_scene_glb() {
    // 1. No explicit material: must synthesize a BLEND material so glTF viewers honor vertex alpha.
    let no_mat = op_vcolor(
        &make_box(1.0, 1.0, 1.0, 1),
        &VColorParams {
            color: Some([0.2, 0.6, 1.0, 0.25]),
            ..Default::default()
        },
    )
    .expect("translucent vcolor without material");
    let glb_no_mat = write_glb_bytes(&no_mat, true).expect("export glb");
    let doc_no_mat = parse_glb_json(&glb_no_mat);
    let prim_no_mat = &doc_no_mat["meshes"][0]["primitives"][0];
    let mat_idx = prim_no_mat["material"]
        .as_u64()
        .expect("translucent vcolor primitive must reference a material") as usize;
    assert_eq!(
        doc_no_mat["materials"][mat_idx]["alphaMode"].as_str(),
        Some("BLEND")
    );

    // 2. Explicit opaque material + translucent vcolor: material must also get alphaMode = BLEND.
    let mut with_opaque_mat = make_box(1.0, 1.0, 1.0, 2);
    with_opaque_mat.materials.push(sculta_core::mesh::Material {
        name: "white".into(),
        color: [1.0, 1.0, 1.0, 1.0],
        ..Default::default()
    });
    let with_opaque_mat = op_vcolor(
        &with_opaque_mat,
        &VColorParams {
            color: Some([0.2, 0.6, 1.0, 0.25]),
            ..Default::default()
        },
    )
    .expect("translucent vcolor with opaque material");
    let glb_with_mat = write_glb_bytes(&with_opaque_mat, true).expect("export glb");
    let doc_with_mat = parse_glb_json(&glb_with_mat);
    let mat_idx = doc_with_mat["meshes"][0]["primitives"][0]["material"]
        .as_u64()
        .expect("material index") as usize;
    assert_eq!(
        doc_with_mat["materials"][mat_idx]["alphaMode"].as_str(),
        Some("BLEND")
    );

    // 3. Opaque vcolor must NOT emit BLEND or synthesize a material.
    let opaque_vcol = op_vcolor(
        &make_box(1.0, 1.0, 1.0, 3),
        &VColorParams {
            color: Some([0.2, 0.6, 1.0, 1.0]),
            ..Default::default()
        },
    )
    .expect("opaque vcolor");
    let doc_opaque = parse_glb_json(&write_glb_bytes(&opaque_vcol, true).expect("export opaque"));
    assert!(doc_opaque["meshes"][0]["primitives"][0]["material"].is_null());
    assert!(doc_opaque["materials"].is_null());

    // 4. Multi-part scene GLB: translucent vcolor parts (with and without mat) get BLEND, while
    //    an opaque part sharing the same white material stays OPAQUE (no alphaMode).
    let mut scene = Scene::new();
    let mut plain_white = make_box(1.0, 1.0, 1.0, 4);
    plain_white.materials.push(sculta_core::mesh::Material {
        name: "white".into(),
        color: [1.0, 1.0, 1.0, 1.0],
        ..Default::default()
    });
    scene.set_part("no_mat_blend", no_mat).expect("set no_mat_blend");
    scene
        .set_part("mat_blend", with_opaque_mat)
        .expect("set mat_blend");
    scene
        .set_part("mat_opaque", plain_white)
        .expect("set mat_opaque");

    let scene_doc = parse_glb_json(&scene.export_scene_glb_bytes(true).expect("scene glb"));
    let mats = scene_doc["materials"].as_array().expect("scene materials");
    let mut seen = std::collections::HashMap::new();
    for m in scene_doc["meshes"].as_array().expect("scene meshes") {
        let name = m["name"].as_str().expect("mesh name");
        let mi = m["primitives"][0]["material"].as_u64().expect("mat idx") as usize;
        seen.insert(name.to_string(), mats[mi]["alphaMode"].as_str().map(str::to_string));
    }
    assert_eq!(seen.get("no_mat_blend").and_then(|v| v.as_deref()), Some("BLEND"));
    assert_eq!(seen.get("mat_blend").and_then(|v| v.as_deref()), Some("BLEND"));
    assert_eq!(seen.get("mat_opaque").and_then(|v| v.as_deref()), None);
}
