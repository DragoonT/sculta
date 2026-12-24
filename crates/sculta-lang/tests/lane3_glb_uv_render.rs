use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script_typed, Dialect};

fn parse_glb_json(glb: &[u8]) -> serde_json::Value {
    assert!(glb.len() >= 20 && &glb[0..4] == b"glTF");
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    assert_eq!(&glb[16..20], b"JSON");
    serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glTF JSON chunk")
}

/// Regression for #67: `box_uv(scale=...)` applies world-scale triplanar/box UVs preserving
/// watertightness and vertical Z alignment on walls.
#[test]
fn test_issue_67_box_uv_world_scale_projection() {
    let script = r#"
wall = box(4, 0.5, 2) | box_uv(scale=0.25)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("box_uv script");
    assert!(obs.ok);
    let wall = scene.get_part("wall").unwrap();
    let inv = MeshInvariants::compute(wall);
    assert!(inv.is_valid_solid());
    assert!(wall.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    // 4m wide wall at scale=0.25 => UV U span = 1.0; 2m tall wall => UV V span = 0.5.
    let front = wall.faces.iter().find(|f| f.has_tag("front")).expect("front face");
    let u_min = front.uvs.iter().map(|uv| uv[0]).fold(f32::INFINITY, f32::min);
    let u_max = front.uvs.iter().map(|uv| uv[0]).fold(f32::NEG_INFINITY, f32::max);
    let v_min = front.uvs.iter().map(|uv| uv[1]).fold(f32::INFINITY, f32::min);
    let v_max = front.uvs.iter().map(|uv| uv[1]).fold(f32::NEG_INFINITY, f32::max);
    assert!(((u_max - u_min) - 1.0).abs() < 1e-4, "u span={}", u_max - u_min);
    assert!(((v_max - v_min) - 0.5).abs() < 1e-4, "v span={}", v_max - v_min);
}

/// Regression for #68: `merge([...])` combines multi-material parts into one glTF mesh node
/// with multiple material primitives without running CSG booleans.
#[test]
fn test_issue_68_non_boolean_multi_material_merge() {
    let script = r#"
_wall = box(4, 2, 3) | mat("brick", color=(0.7, 0.25, 0.2))
_trim = box(4.2, 2.2, 0.2, z0=3.0) | mat("concrete", color=(0.6, 0.6, 0.6))
building = merge([_wall, _trim])
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("merge script");
    assert!(obs.ok);
    let m = scene.get_part("building").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.is_valid_solid(), "merged shells must stay watertight: {inv:?}");
    let glb = scene.export_scene_bytes("glb").expect("glb export");
    let root = parse_glb_json(&glb);
    let meshes = root["meshes"].as_array().expect("meshes");
    assert_eq!(meshes.len(), 1, "merged asset should export as a single glTF mesh");
    let prims = meshes[0]["primitives"].as_array().expect("primitives");
    assert_eq!(prims.len(), 2, "single glTF mesh should carry 2 material primitives");
}

/// Regression for #822: `ellipsoid()` and `capsule()` primitives + per-part `smooth()`/`flat()`
/// preservation in merged scenes.
#[test]
fn test_issue_822_ellipsoid_capsule_and_smooth_spans() {
    let script = r#"
egg = ellipsoid(1.5, 1.0, 2.0, segs=24, rings=12)
pill = capsule(0.5, 2.0, segs=24, axis=x)
ball = capsule(0.6, 0.0, segs=24)
a_wall = box(0.4, 0.4, 0.8, at=(-2, 0, 0)) | flat()
z_orb = sphere(0.4, segs=18, rings=12, at=(2, 0, 0)) | smooth(80)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("822 script");
    assert!(obs.ok);
    for name in ["egg", "pill", "ball"] {
        let inv = MeshInvariants::compute(scene.get_part(name).unwrap());
        assert!(inv.is_valid_solid(), "{name} must be watertight: {inv:?}");
        assert_eq!(inv.genus, 0);
    }
    let merged = scene.merged_scene_mesh().expect("merged scene");
    assert!(
        !merged.smooth_spans().is_empty(),
        "heterogeneous flat/smooth parts must preserve per-part smooth_spans"
    );
}

/// Regression for #472: `camera()`, `light()`, and `sun()` export glTF 2.0 camera nodes and
/// `KHR_lights_punctual` lights, and roll back cleanly with transactions.
#[test]
fn test_issue_472_gltf_camera_and_punctual_lights() {
    let script = r#"
units("m")
a = box(1, 1, 1)
camera(eye=(4, -5, 3), target=(0, 0, 0.5), fov=35, name="hero_cam")
sun(at=(5, -5, 8), target=(0, 0, 0), color=(1.0, 0.95, 0.85), intensity=3.0, name="key_sun")
light("point", at=(-2, 2, 3), color=(0.4, 0.6, 1.0), intensity=15.0, name="fill_pt")
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    eval_script_typed(&mut scene, Dialect::Pipe, script).expect("cam/light script");
    assert_eq!(scene.cameras().len(), 1);
    assert_eq!(scene.lights().len(), 2);

    let glb = scene.export_scene_bytes("glb").expect("glb export");
    let root = parse_glb_json(&glb);
    let cams = root["cameras"].as_array().expect("glTF cameras array");
    assert_eq!(cams.len(), 1);
    assert_eq!(cams[0]["name"], "hero_cam");
    assert_eq!(cams[0]["type"], "perspective");
    let lights = root["extensions"]["KHR_lights_punctual"]["lights"]
        .as_array()
        .expect("KHR_lights_punctual lights");
    assert_eq!(lights.len(), 2);
    assert_eq!(lights[0]["type"], "directional");
    assert_eq!(lights[1]["type"], "point");
    assert!(root["extensionsUsed"]
        .as_array()
        .is_some_and(|a| a.iter().any(|v| v == "KHR_lights_punctual")));
}

/// Regression for #473: importing a GLB with Draco/meshopt in `extensionsRequired` returns a
/// clear diagnostic pointing to `gltf-transform copy`.
#[test]
fn test_issue_473_compressed_glb_clear_error() {
    let gltf_json = r#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],"meshes":[]}"#;
    let mut json_bytes = gltf_json.as_bytes().to_vec();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8;
    let mut glb = Vec::with_capacity(total);
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&0u32.to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes());

    let err = sculta_core::import::read_glb_bytes(&glb).expect_err("draco GLB must fail clearly");
    assert!(
        err.contains("KHR_draco_mesh_compression") && err.contains("gltf-transform copy"),
        "unexpected error: {err}"
    );
}
