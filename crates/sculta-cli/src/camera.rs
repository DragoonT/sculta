use sculta_core::render::{render_camera_bytes, Camera, PreviewFormat};
use sculta_core::PolyMesh;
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
