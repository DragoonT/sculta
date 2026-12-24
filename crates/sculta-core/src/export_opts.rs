//! Export settings layered over the glTF writers in `export.rs`: per-part and scene-default pivots,
//! a scene-default smoothing angle, and provenance `extras`. The writers themselves are untouched;
//! a part is moved to its pivot before it is handed to them and the JSON chunk is amended afterwards.

use std::path::Path;
use std::sync::Arc;

use crate::export::{
    export_mesh_bytes_with_unit, export_mesh_with_unit, write_named_glb_bytes,
    write_scene_glb_bytes_with_options,
};
use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
use crate::math::Vec3;
use crate::mesh::{Pivot, PolyMesh, DEFAULT_SMOOTH_ANGLE_DEG};
use crate::units::Unit;

/// Scene-wide glTF export defaults, set from scripts (`pivot("base")`, `smooth(50)`) or the
/// CLI (`--pivot base`, `--smooth 50`). The defaults leave the writers' output as it is.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExportSettings {
    /// Pivot for parts that did not set their own with `| pivot(...)`.
    pub pivot: Pivot,
    /// Auto-smooth angle in degrees for parts still on the built-in default; `Some(0.0)` makes
    /// them flat. `None` keeps the built-in default.
    pub smooth_deg: Option<f64>,
}

/// Options for the glTF 2.0 writers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlbOptions {
    /// Emit spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
    pub yup: bool,
    /// Model unit; glTF positions are written in metres.
    pub unit: Unit,
    pub settings: ExportSettings,
}

impl GlbOptions {
    /// Options with default export settings.
    pub fn new(yup: bool, unit: Unit) -> Self {
        Self {
            yup,
            unit,
            settings: ExportSettings::default(),
        }
    }

    pub fn with_settings(mut self, settings: ExportSettings) -> Self {
        self.settings = settings;
        self
    }
}

/// One node of a multi-node glTF export.
pub struct GlbNode<'a> {
    pub name: &'a str,
    pub mesh: &'a PolyMesh,
    /// Extra node translation in model units, added on top of the part's pivot.
    pub translation: [f64; 3],
    /// Optional JSON written to the node's `extras`.
    pub extras: Option<serde_json::Value>,
}

/// Smoothing used at export. A part that still carries the built-in default takes the scene
/// default when one is set; a part that called `smooth()` with another angle, or `flat()`, keeps
/// its own. (A part that called `smooth()` with exactly the built-in default cannot be told apart
/// from an untouched one, so it follows the scene default too.)
pub fn effective_smoothing(mesh: &PolyMesh, settings: &ExportSettings) -> (Option<f64>, bool) {
    let on_default = mesh.smooth_spans().is_empty()
        && mesh.smooth_angle_deg == Some(DEFAULT_SMOOTH_ANGLE_DEG)
        && mesh.weighted_normals;
    match settings.smooth_deg {
        Some(a) if on_default => (Some(a).filter(|a| *a > 0.0), true),
        _ => (
            mesh.smooth_angle_deg.filter(|a| *a > 0.0),
            mesh.weighted_normals,
        ),
    }
}

/// Pivot used at export (the part's own `| pivot(...)`, else the scene default), in model units.
pub fn effective_pivot(mesh: &PolyMesh, settings: &ExportSettings) -> Vec3 {
    mesh.pivot.unwrap_or(settings.pivot).resolve(mesh)
}

/// The mesh to write for a part and where its node goes: geometry moved so the pivot sits at the
/// origin, with the effective smoothing set. `None` when the part can be written as it is.
fn prepare_mesh(mesh: &PolyMesh, settings: &ExportSettings) -> Option<(PolyMesh, Vec3)> {
    let pivot = effective_pivot(mesh, settings);
    let (angle, weighted) = effective_smoothing(mesh, settings);
    let moved = pivot.x.abs() > 1e-12 || pivot.y.abs() > 1e-12 || pivot.z.abs() > 1e-12;
    let own = (
        mesh.smooth_angle_deg.filter(|a| *a > 0.0),
        mesh.weighted_normals,
    );
    if !moved && own == (angle, weighted) {
        return None;
    }
    let mut m = mesh.clone();
    if moved {
        m.translate(Vec3::new(-pivot.x, -pivot.y, -pivot.z));
    }
    m.smooth_angle_deg = angle;
    m.weighted_normals = weighted;
    Some((m, if moved { pivot } else { Vec3::ZERO }))
}

/// [`prepare_mesh`] for a shared part: the same `Arc` comes back when nothing changes.
pub fn prepare_part(mesh: &Arc<PolyMesh>, settings: &ExportSettings) -> (Arc<PolyMesh>, Vec3) {
    match prepare_mesh(mesh, settings) {
        Some((m, pivot)) => (Arc::new(m), pivot),
        None => (Arc::clone(mesh), Vec3::ZERO),
    }
}

/// Rewrite the JSON chunk of a `.glb`, leaving the binary chunk as it is.
pub fn patch_glb_json(
    glb: &[u8],
    edit: impl FnOnce(&mut serde_json::Value),
) -> Result<Vec<u8>, String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" || &glb[16..20] != b"JSON" {
        return Err("not a binary glTF file".into());
    }
    let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    let json_end = 20usize
        .checked_add(json_len)
        .filter(|e| *e <= glb.len())
        .ok_or("truncated glTF JSON chunk")?;
    let mut root: serde_json::Value =
        serde_json::from_slice(&glb[20..json_end]).map_err(|e| format!("glTF JSON: {e}"))?;
    edit(&mut root);
    let mut json = serde_json::to_vec(&root).map_err(|e| format!("glTF JSON: {e}"))?;
    while json.len() % 4 != 0 {
        json.push(b' ');
    }
    let rest = &glb[json_end..];
    let total = 20 + json.len() + rest.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&glb[0..8]);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(rest);
    Ok(out)
}

/// Add provenance to a `.glb`: the model unit and engine version on `asset.extras`, optional
/// world-space decal anchors on `asset.extras.sculta_decals`, and the given `extras` on each named part node.
pub fn add_glb_provenance(
    glb: &[u8],
    unit: Unit,
    node_extras: &[(&str, serde_json::Value)],
) -> Result<Vec<u8>, String> {
    add_glb_provenance_with_decals(glb, unit, node_extras, &[])
}

/// [`add_glb_provenance`] plus an optional world-space `sculta_decals` array on `asset.extras`.
pub fn add_glb_provenance_with_decals(
    glb: &[u8],
    unit: Unit,
    node_extras: &[(&str, serde_json::Value)],
    asset_decals: &[serde_json::Value],
) -> Result<Vec<u8>, String> {
    patch_glb_json(glb, |root| {
        let asset = &mut root["asset"];
        asset["generator"] = serde_json::json!(concat!("sculta-core ", env!("CARGO_PKG_VERSION")));
        if !asset["extras"].is_object() {
            asset["extras"] = serde_json::json!({});
        }
        asset["extras"]["sculta_unit"] = serde_json::json!(unit.symbol());
        asset["extras"]["sculta_version"] = serde_json::json!(env!("CARGO_PKG_VERSION"));
        if !asset_decals.is_empty() {
            asset["extras"]["sculta_decals"] = serde_json::json!(asset_decals);
        }
        if node_extras.is_empty() {
            return;
        }
        let Some(nodes) = root["nodes"].as_array_mut() else {
            return;
        };
        for (name, extras) in node_extras {
            // A group node can share a part's name; the part is the one that carries a mesh.
            let named = |n: &serde_json::Value| n["name"].as_str() == Some(*name);
            let idx = nodes
                .iter()
                .position(|n| named(n) && n.get("mesh").is_some())
                .or_else(|| nodes.iter().position(named));
            if let Some(i) = idx {
                nodes[i]["extras"] = extras.clone();
            }
        }
    })
}

/// Write glTF 2.0 binary bytes for `nodes`. Each node's geometry is written relative to its pivot
/// (see [`ExportSettings`]) and the node is translated to `pivot + translation`, so world placement
/// is unchanged. Every node keeps its own mesh.
pub fn write_glb_nodes(nodes: &[GlbNode], opts: &GlbOptions) -> Result<Vec<u8>, String> {
    write_glb_nodes_with_mode(nodes, opts, false)
}

/// Like [`write_glb_nodes`], but keeps separate polygon corners when packing primitives so
/// distinct faces never share vertex indices even when positions, normals, UVs, and quantized
/// colors coincide. Triangles from the same polygon still reuse corners.
pub fn write_glb_nodes_by_corner(nodes: &[GlbNode], opts: &GlbOptions) -> Result<Vec<u8>, String> {
    write_glb_nodes_with_mode(nodes, opts, true)
}

fn write_glb_nodes_with_mode(
    nodes: &[GlbNode],
    opts: &GlbOptions,
    by_corner: bool,
) -> Result<Vec<u8>, String> {
    let prepared: Vec<(Arc<PolyMesh>, Vec3)> = nodes
        .iter()
        .map(|n| match prepare_mesh(n.mesh, &opts.settings) {
            Some((m, pivot)) => (Arc::new(m), pivot),
            None => (Arc::new(n.mesh.clone()), Vec3::ZERO),
        })
        .collect();
    let wrapped: Vec<SceneExportNode<'_>> = nodes
        .iter()
        .zip(&prepared)
        .map(|(n, (mesh, pivot))| SceneExportNode {
            name: n.name,
            group: None,
            mesh,
            trs: Trs::from_translation(Vec3::new(
                n.translation[0] + pivot.x,
                n.translation[1] + pivot.y,
                n.translation[2] + pivot.z,
            )),
        })
        .collect();
    let scene_opts = GlbSceneOptions {
        yup: opts.yup,
        deduplicate: false,
        preserve_node_names: true,
        by_corner,
        ..Default::default()
    };
    let glb = write_scene_glb_bytes_with_options(&wrapped, opts.unit, scene_opts)?;
    let extras: Vec<(&str, serde_json::Value)> = nodes
        .iter()
        .filter_map(|n| n.extras.clone().map(|e| (n.name, e)))
        .collect();
    add_glb_provenance(&glb, opts.unit, &extras)
}

/// Serialize one PolyMesh to `.glb` bytes as a single `sculta_mesh` node, honouring export settings
/// (pivot, smoothing default).
pub fn write_glb_bytes_opts(mesh: &PolyMesh, opts: &GlbOptions) -> Result<Vec<u8>, String> {
    write_glb_bytes_opts_named(mesh, opts, "sculta_mesh")
}

/// [`write_glb_bytes_opts`] with the node (and mesh) named `name`, so a single exported part keeps
/// its scene name.
pub fn write_glb_bytes_opts_named(
    mesh: &PolyMesh,
    opts: &GlbOptions,
    name: &str,
) -> Result<Vec<u8>, String> {
    let glb = match prepare_mesh(mesh, &opts.settings) {
        None => write_named_glb_bytes(mesh, opts.yup, opts.unit, name)?,
        Some((m, pivot)) if pivot == Vec3::ZERO => {
            write_named_glb_bytes(&m, opts.yup, opts.unit, name)?
        }
        Some((m, _)) => {
            let mpu = opts.unit.meters_per_unit();
            let node_ext = (!m.decal_anchors().is_empty()).then(|| {
                let local: Vec<serde_json::Value> = m
                    .decal_anchors()
                    .iter()
                    .map(|a| a.to_gltf_json(opts.yup, mpu, None))
                    .collect();
                serde_json::json!({ "sculta": { "decal_anchors": local } })
            });
            let asset_decals: Vec<serde_json::Value> = mesh
                .decal_anchors()
                .iter()
                .map(|a| a.to_gltf_json(opts.yup, mpu, Some(name)))
                .collect();
            let node = GlbNode {
                name,
                mesh,
                translation: [0.0, 0.0, 0.0],
                extras: node_ext,
            };
            let raw = write_glb_nodes(std::slice::from_ref(&node), opts).map_err(|e| {
                if e.starts_with("scene had no") {
                    "cannot export empty mesh to GLB".to_string()
                } else {
                    e
                }
            })?;
            return if asset_decals.is_empty() {
                Ok(raw)
            } else {
                add_glb_provenance_with_decals(&raw, opts.unit, &[], &asset_decals)
            };
        }
    };
    add_glb_provenance(&glb, opts.unit, &[])
}

/// Export a mesh to Wavefront `.obj` bytes while applying `settings`'s default smoothing
/// policy (`smooth(angle)` / `flat()`, preserving any per-part override on `mesh`).
pub fn write_obj_bytes_with_settings(
    mesh: &PolyMesh,
    yup: bool,
    settings: &ExportSettings,
) -> Result<Vec<u8>, String> {
    let (angle, weighted) = effective_smoothing(mesh, settings);
    let own = (
        mesh.smooth_angle_deg.filter(|a| *a > 0.0),
        mesh.weighted_normals,
    );
    if own == (angle, weighted) {
        crate::export::write_obj_bytes_with_yup(mesh, yup)
    } else {
        let mut m = mesh.clone();
        m.smooth_angle_deg = angle;
        m.weighted_normals = weighted;
        crate::export::write_obj_bytes_with_yup(&m, yup)
    }
}

/// Export by extension string into memory bytes; `.glb`, `.gltf`, and `.obj` honour `opts.settings`.
pub fn export_mesh_bytes_opts(
    mesh: &PolyMesh,
    ext: &str,
    opts: &GlbOptions,
) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_opts(mesh, opts),
        "gltf" => crate::export::glb_to_gltf_bytes(&write_glb_bytes_opts(mesh, opts)?),
        "obj" => write_obj_bytes_with_settings(mesh, false, &opts.settings),
        _ => export_mesh_bytes_with_unit(mesh, ext, opts.unit),
    }
}

/// Export by extension to `path`; `.glb` and `.blend` honour `opts.settings` (pivot, smoothing).
pub fn export_mesh_with_options(
    mesh: &PolyMesh,
    path: &Path,
    opts: &GlbOptions,
) -> Result<(), String> {
    export_mesh_with_options_named(mesh, path, opts, "sculta_mesh")
}

/// [`export_mesh_with_options`] with the `.glb` node or `.blend` object named `name`.
pub fn export_mesh_with_options_named(
    mesh: &PolyMesh,
    path: &Path,
    opts: &GlbOptions,
    name: &str,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => {
            let bytes = write_glb_bytes_opts_named(mesh, opts, name)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "gltf" => {
            let glb = write_glb_bytes_opts_named(mesh, opts, name)?;
            let gltf = crate::export::glb_to_gltf_bytes(&glb)?;
            std::fs::write(path, gltf).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "obj" => {
            let obj = write_obj_bytes_with_settings(mesh, false, &opts.settings)?;
            std::fs::write(path, obj).map_err(|e| format!("create {}: {e}", path.display()))
        }
        #[cfg(not(target_arch = "wasm32"))]
        "blend" => crate::export::write_blend_from_glb_bytes(&write_glb_bytes_opts_named(mesh, opts, name)?, path),
        _ => export_mesh_with_unit(mesh, path, opts.unit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn issue_394_named_glb_for_blend_keeps_part_name() {
        let mesh = make_box(1.0, 1.0, 1.0, 1);
        let opts = GlbOptions::new(true, crate::Unit::Meter);
        let glb = write_glb_bytes_opts_named(&mesh, &opts, "bolt").unwrap();
        let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
        let json: serde_json::Value = serde_json::from_slice(&glb[20..20 + len]).unwrap();
        assert_eq!(json["nodes"][0]["name"], "bolt");
        assert_eq!(json["meshes"][0]["name"], "bolt");
    }
}
