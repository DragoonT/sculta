use sculta_core::render::{render_camera_bytes, render_camera_png_bytes, Camera, PreviewFormat};
use sculta_core::{PolyMesh, Scene, SceneError};
use std::fs;
use std::path::Path;

pub fn render(mesh: &PolyMesh, path: &Path, format: PreviewFormat) -> Result<Vec<u8>, String> {
    let camera: Camera = serde_json::from_slice(
        &fs::read(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?,
    )
    .map_err(|e| format!("camera {}: {e}", path.display()))?;
    render_camera_bytes(mesh, &camera, format)
}

/// Render `frames` equally spaced turntable orbit PNGs (`frame_0000.png` ..) into `out_dir` (#140).
pub fn render_turntable(
    scene: &Scene,
    all: bool,
    frames: usize,
    size: usize,
    out_dir: &Path,
) -> Result<usize, SceneError> {
    if frames == 0 || frames > 3600 {
        return Err(SceneError::OpFailed(format!(
            "--turntable frames must be in 1..=3600 (got {frames})"
        )));
    }
    let mesh = if all {
        scene.merged_scene_mesh()?
    } else {
        scene.merged_mesh(None)?
    };
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Err(SceneError::OpFailed("turntable: scene has empty bounding box".into()));
    }
    let center = bb.center();
    let radius = (bb.size().len() * 0.5).max(1e-3);
    let dist = radius * 2.8;
    let elev = 24.0_f64.to_radians();
    let r_xy = dist * elev.cos();
    let dz = dist * elev.sin();
    let dim = size.clamp(64, 2048);

    fs::create_dir_all(out_dir)
        .map_err(|e| SceneError::OpFailed(format!("create {}: {e}", out_dir.display())))?;
    for i in 0..frames {
        let az = std::f64::consts::TAU * (i as f64) / (frames as f64);
        let (s, c) = az.sin_cos();
        let cam = Camera {
            eye: [center.x + r_xy * c, center.y + r_xy * s, center.z + dz],
            target: [center.x, center.y, center.z],
            up: [0.0, 0.0, 1.0],
            width: dim,
            height: dim,
            ortho_height: None,
            fov_y_degrees: Some(35.0),
        };
        let png = render_camera_png_bytes(&mesh, &cam).map_err(SceneError::OpFailed)?;
        let frame_path = out_dir.join(format!("frame_{i:04}.png"));
        fs::write(&frame_path, png)
            .map_err(|e| SceneError::OpFailed(format!("write {}: {e}", frame_path.display())))?;
    }
    Ok(frames)
}
