//! Universal 3D format converter for Sculta.
//!
//! Converts 3D meshes, voxel volumes, 2D CAD profiles, and multi-part scenes across pure-Rust
//! import formats (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`, `.usda`, `.usdz`,
//! `.dae`, `.amf`, `.x3d`, `.wrl`, `.fbx`, `.vox`, `.dxf`, `.svg`, plus `.blend` on native via
//! Blender bridge) and export formats (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`, `.off`,
//! `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.vox`, `.dxf`, `.step`/`.stp`, `.svg`,
//! `.png`, plus `.blend` and `.fbx` on native via Blender bridge), with full unit scaling,
//! Y-up/Z-up axis conversion, ASCII/binary encoding selection, 2D extrude / 3D cross-section
//! slicing, glTF pivot/smoothing defaults, and multi-part scene preservation.

use crate::export_opts::ExportSettings;
use crate::import::{
    read_3mf_parts, read_amf_parts, read_dae_parts, read_dxf_extruded, read_fbx_parts,
    read_glb_geometry, read_gltf_geometry, read_obj_bytes, read_obj_parts, read_off_bytes,
    read_ply_bytes, read_stl_bytes, read_svg_extruded, read_usda_parts, read_usdz_parts,
    read_vox_parts, read_wrl_parts, read_x3d_parts, step_import_hint, GlbImportWarnings,
};
use crate::instancing::GlbSceneOptions;
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::scene::Scene;
use crate::units::Unit;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;
use std::str::FromStr;

/// Supported 3D mesh, CAD, voxel, 2D vector, blueprint, and preview formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Format {
    Glb,
    Gltf,
    Obj,
    Stl,
    #[serde(rename = "3mf")]
    ThreeMf,
    Ply,
    Off,
    Usda,
    Usdz,
    Dae,
    Amf,
    X3d,
    Wrl,
    Fbx,
    Vox,
    Dxf,
    Step,
    Svg,
    Png,
    Blend,
}

impl Format {
    /// Extensions accepted as converter inputs on this build target.
    pub const IMPORT_EXTENSIONS: &'static [&'static str] = &[
        "glb",
        "gltf",
        "obj",
        "stl",
        "3mf",
        "ply",
        "off",
        "usda",
        "usdz",
        "dae",
        "amf",
        "x3d",
        "wrl",
        "fbx",
        "vox",
        "dxf",
        "svg",
        #[cfg(not(target_arch = "wasm32"))]
        "blend",
    ];

    /// Extensions accepted as converter outputs on this build target.
    pub const EXPORT_EXTENSIONS: &'static [&'static str] = &[
        "glb",
        "gltf",
        "obj",
        "stl",
        "3mf",
        "ply",
        "off",
        "usda",
        "usdz",
        "dae",
        "amf",
        "x3d",
        "wrl",
        "vox",
        "dxf",
        "step",
        "stp",
        "svg",
        "png",
        #[cfg(not(target_arch = "wasm32"))]
        "blend",
        #[cfg(not(target_arch = "wasm32"))]
        "fbx",
    ];

    /// Parse a format from a file extension (with or without leading `.`, case-insensitive).
    ///
    /// # Errors
    /// Returns [`ConvertError::UnsupportedFormat`] if the extension is not recognized.
    pub fn from_extension(ext: &str) -> Result<Self, ConvertError> {
        let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        match clean.as_str() {
            "glb" => Ok(Self::Glb),
            "gltf" => Ok(Self::Gltf),
            "obj" => Ok(Self::Obj),
            "stl" => Ok(Self::Stl),
            "3mf" => Ok(Self::ThreeMf),
            "ply" => Ok(Self::Ply),
            "off" => Ok(Self::Off),
            "usda" => Ok(Self::Usda),
            "usdz" => Ok(Self::Usdz),
            "dae" => Ok(Self::Dae),
            "amf" => Ok(Self::Amf),
            "x3d" => Ok(Self::X3d),
            "wrl" | "vrml" => Ok(Self::Wrl),
            "fbx" => Ok(Self::Fbx),
            "vox" => Ok(Self::Vox),
            "dxf" => Ok(Self::Dxf),
            "step" | "stp" => Ok(Self::Step),
            "svg" => Ok(Self::Svg),
            "png" => Ok(Self::Png),
            "blend" => Ok(Self::Blend),
            _ => Err(ConvertError::UnsupportedFormat {
                ext: clean,
                import_list: format!(".{}", Self::IMPORT_EXTENSIONS.join(", .")),
                export_list: format!(".{}", Self::EXPORT_EXTENSIONS.join(", .")),
            }),
        }
    }

    /// Infer a [`Format`] from a filesystem path's extension.
    ///
    /// # Errors
    /// Returns [`ConvertError::UnsupportedFormat`] if the path has no recognized extension.
    pub fn from_path(path: &Path) -> Result<Self, ConvertError> {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        Self::from_extension(ext)
    }

    /// Canonical lowercase file extension without a leading dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::ThreeMf => "3mf",
            Self::Ply => "ply",
            Self::Off => "off",
            Self::Usda => "usda",
            Self::Usdz => "usdz",
            Self::Dae => "dae",
            Self::Amf => "amf",
            Self::X3d => "x3d",
            Self::Wrl => "wrl",
            Self::Fbx => "fbx",
            Self::Vox => "vox",
            Self::Dxf => "dxf",
            Self::Step => "step",
            Self::Svg => "svg",
            Self::Png => "png",
            Self::Blend => "blend",
        }
    }

    /// Whether this format can be read as a converter input on the current target.
    #[must_use]
    pub const fn can_import(self) -> bool {
        match self {
            Self::Glb
            | Self::Gltf
            | Self::Obj
            | Self::Stl
            | Self::ThreeMf
            | Self::Ply
            | Self::Off
            | Self::Usda
            | Self::Usdz
            | Self::Dae
            | Self::Amf
            | Self::X3d
            | Self::Wrl
            | Self::Fbx
            | Self::Vox
            | Self::Dxf
            | Self::Svg => true,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Blend => true,
            #[cfg(target_arch = "wasm32")]
            Self::Blend => false,
            Self::Step | Self::Png => false,
        }
    }

    /// Whether this format can be written as a converter output on the current target.
    #[must_use]
    pub const fn can_export(self) -> bool {
        match self {
            #[cfg(target_arch = "wasm32")]
            Self::Blend | Self::Fbx => false,
            _ => true,
        }
    }

    /// Whether this format's specification uses Y-up coordinates by default.
    #[must_use]
    pub const fn is_yup_by_default(self) -> bool {
        matches!(
            self,
            Self::Glb
                | Self::Gltf
                | Self::Blend
                | Self::Usda
                | Self::Usdz
                | Self::X3d
                | Self::Wrl
                | Self::Fbx
        )
    }

    /// Whether this format preserves named multi-part assemblies on export.
    #[must_use]
    pub const fn supports_multi_part(self) -> bool {
        matches!(
            self,
            Self::Glb
                | Self::Gltf
                | Self::Obj
                | Self::ThreeMf
                | Self::Usda
                | Self::Usdz
                | Self::Dae
                | Self::Amf
                | Self::X3d
                | Self::Wrl
                | Self::Dxf
                | Self::Step
                | Self::Svg
                | Self::Png
                | Self::Blend
                | Self::Fbx
        )
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.extension())
    }
}

impl FromStr for Format {
    type Err = ConvertError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_extension(s)
    }
}

/// Up-axis convention for conversion input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpAxis {
    /// Follow the format's native convention (Y-up for glTF/GLB/USD/X3D/VRML/FBX/Blend, Z-up for CAD/mesh formats).
    #[default]
    Auto,
    /// Right-handed Y-up coordinates.
    #[serde(rename = "y")]
    YUp,
    /// Right-handed Z-up coordinates (Sculta internal convention).
    #[serde(rename = "z")]
    ZUp,
}

impl UpAxis {
    /// Parse an up-axis specifier (`auto`, `y`, `yup`, `z`, `zup`), case-insensitive.
    ///
    /// # Errors
    /// Returns [`ConvertError::InvalidOption`] for unrecognized values.
    pub fn parse(s: &str) -> Result<Self, ConvertError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "y" | "yup" | "y-up" | "y_up" => Ok(Self::YUp),
            "z" | "zup" | "z-up" | "z_up" => Ok(Self::ZUp),
            other => Err(ConvertError::InvalidOption(format!(
                "unknown up-axis '{other}' (valid: auto, y, z)"
            ))),
        }
    }

    /// Resolve `Auto` against a format's native convention, returning `true` for Y-up.
    #[must_use]
    pub const fn resolves_yup(self, format: Format) -> bool {
        match self {
            Self::Auto => format.is_yup_by_default(),
            Self::YUp => true,
            Self::ZUp => false,
        }
    }

    /// Short human-readable label for resolved axis (`"y"` or `"z"`).
    #[must_use]
    pub const fn resolved_label(self, format: Format) -> &'static str {
        if self.resolves_yup(format) {
            "y"
        } else {
            "z"
        }
    }
}

impl fmt::Display for UpAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::YUp => "y",
            Self::ZUp => "z",
        })
    }
}

impl FromStr for UpAxis {
    type Err = ConvertError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// How multi-part inputs are handled during conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartMode {
    /// Keep separate named parts and ancestor group hierarchies intact.
    #[default]
    Preserve,
    /// Merge all parts into a single mesh before exporting.
    Merge,
}

/// Output wire encoding for formats that have both binary and ASCII variants (`.stl`, `.ply`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Encoding {
    /// Format default (binary for `.stl` and `.ply`).
    #[default]
    Auto,
    /// Compact binary encoding.
    Binary,
    /// Human-readable ASCII encoding (`.stl`, `.ply`).
    Ascii,
}

/// Configuration for universal 3D format conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertOptions {
    /// Override source length unit (otherwise inferred from unit-bearing formats or assumed to match `to_unit`).
    pub from_unit: Option<Unit>,
    /// Target length unit for output coordinates and unit metadata.
    pub to_unit: Option<Unit>,
    /// Override source up-axis convention (default [`UpAxis::Auto`]).
    pub from_up: UpAxis,
    /// Override target up-axis convention (default [`UpAxis::Auto`]).
    pub to_up: UpAxis,
    /// Whether to preserve separate named parts or merge them into one mesh.
    pub parts: PartMode,
    /// Whether to run topology-preserving mesh healing (`repair_mesh`) on imported parts before exporting.
    pub repair: bool,
    /// Output encoding for `.stl` and `.ply` (`Binary` by default, or `Ascii`).
    pub encoding: Encoding,
    /// Extrusion thickness along Z when importing 2D `.dxf` or `.svg` profiles (default `1.0`).
    pub extrude_depth: f64,
    /// Optional elevation `Z` for 3D → 2D cross-section slicing when exporting `.dxf` or `.svg`.
    pub section_z: Option<f64>,
    /// Maximum voxel grid resolution along the longest axis when exporting `.vox` (default `32`, range `4..=128`).
    pub voxel_res: usize,
    /// Pivot and auto-smoothing settings applied to glTF/GLB/Blend/FBX exports.
    pub export_settings: ExportSettings,
    /// Image dimension in pixels when exporting to `.png` (default `512`).
    pub render_size: usize,
    /// Camera preset when exporting to `.png` (default `"quad"`).
    pub render_view: String,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            from_unit: None,
            to_unit: None,
            from_up: UpAxis::Auto,
            to_up: UpAxis::Auto,
            parts: PartMode::Preserve,
            repair: false,
            encoding: Encoding::Auto,
            extrude_depth: 1.0,
            section_z: None,
            voxel_res: 32,
            export_settings: ExportSettings::default(),
            render_size: 512,
            render_view: "quad".to_string(),
        }
    }
}

impl ConvertOptions {
    /// Create conversion options with defaults (auto units/axes, preserve parts, 512px quad preview).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Structured summary returned after a successful conversion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvertReport {
    pub input_format: String,
    pub output_format: String,
    pub source_unit: String,
    pub target_unit: String,
    pub source_up: String,
    pub target_up: String,
    pub parts: usize,
    pub part_names: Vec<String>,
    pub verts: usize,
    pub faces: usize,
    pub tris: usize,
    pub watertight: bool,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub size: [f64; 3],
    pub bytes_written: usize,
    pub warnings: Vec<String>,
}

/// Errors returned by the universal converter.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConvertError {
    #[error("unsupported format '.{ext}' (import: {import_list}; export: {export_list})")]
    UnsupportedFormat {
        ext: String,
        import_list: String,
        export_list: String,
    },
    #[error("format '.{}' is export-only (supported inputs: {import_list}){hint}", format.extension())]
    FormatCannotImport {
        format: Format,
        import_list: String,
        hint: String,
    },
    #[error("format '.{}' cannot be exported in this build", format.extension())]
    FormatCannotExport { format: Format },
    #[error("invalid conversion option: {0}")]
    InvalidOption(String),
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("import failed: {0}")]
    Import(String),
    #[error("export failed: {0}")]
    Export(String),
    #[error("input produced no geometry")]
    EmptyScene,
}

/// Loaded scene along with resolved unit/axis metadata and any non-fatal import warnings.
pub struct LoadedConversion {
    pub scene: Scene,
    pub input_format_label: String,
    pub source_unit: Unit,
    pub target_unit: Unit,
    pub source_up: String,
    pub warnings: Vec<String>,
}

impl LoadedConversion {
    /// Wrap an already-evaluated or externally imported [`Scene`] (e.g. from `.sculta` or `sculta-cad` STEP)
    /// so it can be normalized (unit/axis/merge/pivot/smooth) and exported through the converter.
    ///
    /// # Errors
    /// Returns [`ConvertError::EmptyScene`] if `scene` has no parts or instances.
    pub fn from_scene(
        scene: Scene,
        input_format_label: impl Into<String>,
        opts: &ConvertOptions,
    ) -> Result<Self, ConvertError> {
        let mut parts: Vec<(String, String, PolyMesh)> = scene
            .placed_nodes()
            .map(|n| {
                (
                    n.name.to_string(),
                    n.group.unwrap_or("").to_string(),
                    n.world_mesh().into_owned(),
                )
            })
            .collect();
        if parts.is_empty() {
            return Err(ConvertError::EmptyScene);
        }
        if opts.from_up == UpAxis::YUp {
            for (_, _, m) in &mut parts {
                transform_mesh_verts(m, yup_to_zup);
            }
        }
        let source_unit = opts.from_unit.unwrap_or(scene.unit);
        let target_unit = opts.to_unit.unwrap_or(source_unit);
        let scale = source_unit.meters_per_unit() / target_unit.meters_per_unit();
        if (scale - 1.0).abs() > 1e-12 {
            let sv = Vec3::new(scale, scale, scale);
            for (_, _, m) in &mut parts {
                m.scale(sv);
            }
        }
        if opts.parts == PartMode::Merge && parts.len() > 1 {
            let mut iter = parts.into_iter();
            let (first_name, _, mut merged) = iter.next().ok_or(ConvertError::EmptyScene)?;
            for (_, _, m) in iter {
                merged.append_mesh(&m);
            }
            parts = vec![(first_name, String::new(), merged)];
        }
        let mut warnings = Vec::new();
        if opts.repair {
            let ropts = crate::repair::RepairOptions::default();
            for (name, _, m) in &mut parts {
                let (repaired, rep) = crate::repair::repair_mesh(m, &ropts);
                *m = repaired;
                if !rep.watertight_after {
                    warnings.push(rep.summary(name));
                }
            }
        }

        let mut out_scene = Scene::new();
        out_scene.strict_manifold = false;
        out_scene.max_faces_per_part = 0;
        out_scene.unit = target_unit;
        out_scene.export_settings = if opts.export_settings != ExportSettings::default() {
            opts.export_settings
        } else {
            scene.export_settings
        };
        for (idx, (raw_name, group, mesh)) in parts.into_iter().enumerate() {
            let base = if raw_name.trim().is_empty() {
                format!("part_{}", idx + 1)
            } else {
                raw_name
            };
            let mut name = base.clone();
            let mut suffix = 2usize;
            while out_scene.get_part(&name).is_ok() {
                name = format!("{base}_{suffix}");
                suffix += 1;
            }
            out_scene
                .set_part(name.clone(), mesh)
                .map_err(|e| ConvertError::Import(e.to_string()))?;
            if !group.is_empty() {
                out_scene
                    .set_part_group(&name, &group)
                    .map_err(|e| ConvertError::Import(e.to_string()))?;
            }
        }

        Ok(Self {
            scene: out_scene,
            input_format_label: input_format_label.into(),
            source_unit,
            target_unit,
            source_up: match opts.from_up {
                UpAxis::YUp => "y".into(),
                UpAxis::Auto | UpAxis::ZUp => "z".into(),
            },
            warnings,
        })
    }
}

fn yup_to_zup(v: Vec3) -> Vec3 {
    Vec3::new(v.x, -v.z, v.y)
}

fn zup_to_yup(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

fn transform_mesh_verts(mesh: &mut PolyMesh, f: impl Fn(Vec3) -> Vec3) {
    for v in &mut mesh.verts {
        *v = f(*v);
    }
}

fn ensure_can_import(format: Format) -> Result<(), ConvertError> {
    if format.can_import() {
        return Ok(());
    }
    let hint = match step_import_hint(format.extension()) {
        Some(h) => format!(". {h} or run `sculta-cad convert`"),
        None => String::new(),
    };
    Err(ConvertError::FormatCannotImport {
        format,
        import_list: format!(".{}", Format::IMPORT_EXTENSIONS.join(", .")),
        hint,
    })
}

fn ensure_can_export(format: Format) -> Result<(), ConvertError> {
    if format.can_export() {
        Ok(())
    } else {
        Err(ConvertError::FormatCannotExport { format })
    }
}

fn apply_axis_override_if_needed(
    parts: &mut [(String, String, PolyMesh)],
    file_already_yup_converted: bool,
    from_up: UpAxis,
) {
    // Importers that already converted Y-up -> Z-up (like USDA/DAE/FBX) need to undo that
    // if the caller explicitly forced `--from-up z`, or apply it if `--from-up y` on a Z-up file.
    match (file_already_yup_converted, from_up) {
        (true, UpAxis::ZUp) => {
            for (_, _, m) in parts {
                transform_mesh_verts(m, zup_to_yup);
            }
        }
        (false, UpAxis::YUp) => {
            for (_, _, m) in parts {
                transform_mesh_verts(m, yup_to_zup);
            }
        }
        _ => {}
    }
}

fn load_scene_internal(
    input: &[u8],
    format: Format,
    base_dir: Option<&Path>,
    default_part_name: &str,
    opts: &ConvertOptions,
) -> Result<LoadedConversion, ConvertError> {
    ensure_can_import(format)?;

    let mut warnings = Vec::new();
    let preserve = opts.parts == PartMode::Preserve;
    let gltf_yup = match opts.from_up {
        UpAxis::Auto => None,
        UpAxis::YUp => Some(true),
        UpAxis::ZUp => Some(false),
    };
    let mut detected_source_up: Option<&'static str> = None;

    let (mut parts, intrinsic_unit): (Vec<(String, String, PolyMesh)>, Option<Unit>) = match format
    {
        Format::Glb => {
            let mut glb_w = GlbImportWarnings::default();
            let loaded = if preserve {
                read_glb_geometry(input, gltf_yup, true, None, &mut glb_w).or_else(|_| {
                    let mut fallback_w = GlbImportWarnings::default();
                    let res = read_glb_geometry(input, gltf_yup, false, None, &mut fallback_w);
                    if res.is_ok() {
                        glb_w = fallback_w;
                    }
                    res
                })
            } else {
                read_glb_geometry(input, gltf_yup, false, None, &mut glb_w)
            }
            .map_err(ConvertError::Import)?;
            if let Some(msg) = glb_w.message() {
                warnings.push(msg);
            }
            (loaded, Some(Unit::Meter))
        }
        Format::Gltf => {
            let mut glb_w = GlbImportWarnings::default();
            let loaded = if preserve {
                read_gltf_geometry(input, base_dir, gltf_yup, true, None, &mut glb_w).or_else(
                    |_| {
                        let mut fallback_w = GlbImportWarnings::default();
                        let res = read_gltf_geometry(
                            input,
                            base_dir,
                            gltf_yup,
                            false,
                            None,
                            &mut fallback_w,
                        );
                        if res.is_ok() {
                            glb_w = fallback_w;
                        }
                        res
                    },
                )
            } else {
                read_gltf_geometry(input, base_dir, gltf_yup, false, None, &mut glb_w)
            }
            .map_err(ConvertError::Import)?;
            if let Some(msg) = glb_w.message() {
                warnings.push(msg);
            }
            (loaded, Some(Unit::Meter))
        }
        Format::ThreeMf => {
            let (unit, named) = read_3mf_parts(input).map_err(ConvertError::Import)?;
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, false, opts.from_up);
            (items, Some(unit))
        }
        Format::Usda => {
            let (unit, file_yup, named) = read_usda_parts(input).map_err(ConvertError::Import)?;
            detected_source_up = Some(if file_yup { "y" } else { "z" });
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, file_yup, opts.from_up);
            (items, Some(unit))
        }
        Format::Usdz => {
            let (unit, file_yup, named) = read_usdz_parts(input).map_err(ConvertError::Import)?;
            detected_source_up = Some(if file_yup { "y" } else { "z" });
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, file_yup, opts.from_up);
            (items, Some(unit))
        }
        Format::Dae => {
            let (unit, file_yup, named) = read_dae_parts(input).map_err(ConvertError::Import)?;
            detected_source_up = Some(if file_yup { "y" } else { "z" });
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, file_yup, opts.from_up);
            (items, Some(unit))
        }
        Format::Amf => {
            let (unit, named) = read_amf_parts(input).map_err(ConvertError::Import)?;
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, false, opts.from_up);
            (items, Some(unit))
        }
        Format::X3d => {
            let conv_yup = opts.from_up.resolves_yup(Format::X3d);
            let named = read_x3d_parts(input, conv_yup).map_err(ConvertError::Import)?;
            let items = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            (items, None)
        }
        Format::Wrl => {
            let conv_yup = opts.from_up.resolves_yup(Format::Wrl);
            let named = read_wrl_parts(input, conv_yup).map_err(ConvertError::Import)?;
            let items = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            (items, None)
        }
        Format::Fbx => {
            let (unit, file_yup, named) = read_fbx_parts(input).map_err(ConvertError::Import)?;
            detected_source_up = Some(if file_yup { "y" } else { "z" });
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, file_yup, opts.from_up);
            (items, Some(unit))
        }
        Format::Vox => {
            let named = read_vox_parts(input).map_err(ConvertError::Import)?;
            let mut items: Vec<(String, String, PolyMesh)> = named
                .into_iter()
                .map(|(n, m)| (n, String::new(), m))
                .collect();
            apply_axis_override_if_needed(&mut items, false, opts.from_up);
            (items, None)
        }
        Format::Dxf => {
            let mut mesh =
                read_dxf_extruded(input, opts.extrude_depth).map_err(ConvertError::Import)?;
            if opts.from_up == UpAxis::YUp {
                transform_mesh_verts(&mut mesh, yup_to_zup);
            }
            (
                vec![(default_part_name.to_string(), String::new(), mesh)],
                None,
            )
        }
        Format::Svg => {
            let mut mesh =
                read_svg_extruded(input, opts.extrude_depth).map_err(ConvertError::Import)?;
            if opts.from_up == UpAxis::YUp {
                transform_mesh_verts(&mut mesh, yup_to_zup);
            }
            (
                vec![(default_part_name.to_string(), String::new(), mesh)],
                None,
            )
        }
        Format::Obj => {
            let mut items: Vec<(String, String, PolyMesh)> = if preserve {
                read_obj_parts(input)
                    .map_err(ConvertError::Import)?
                    .into_iter()
                    .map(|(n, m)| (n, String::new(), m))
                    .collect()
            } else {
                let mesh = read_obj_bytes(input).map_err(ConvertError::Import)?;
                vec![(default_part_name.to_string(), String::new(), mesh)]
            };
            apply_axis_override_if_needed(&mut items, false, opts.from_up);
            (items, None)
        }
        Format::Stl => {
            let mut mesh = read_stl_bytes(input).map_err(ConvertError::Import)?;
            if opts.from_up == UpAxis::YUp {
                transform_mesh_verts(&mut mesh, yup_to_zup);
            }
            (
                vec![(default_part_name.to_string(), String::new(), mesh)],
                None,
            )
        }
        Format::Ply => {
            let mut mesh = read_ply_bytes(input).map_err(ConvertError::Import)?;
            if opts.from_up == UpAxis::YUp {
                transform_mesh_verts(&mut mesh, yup_to_zup);
            }
            (
                vec![(default_part_name.to_string(), String::new(), mesh)],
                None,
            )
        }
        Format::Off => {
            let mut mesh = read_off_bytes(input).map_err(ConvertError::Import)?;
            if opts.from_up == UpAxis::YUp {
                transform_mesh_verts(&mut mesh, yup_to_zup);
            }
            (
                vec![(default_part_name.to_string(), String::new(), mesh)],
                None,
            )
        }
        Format::Blend => {
            return Err(ConvertError::Import(
                ".blend import requires a filesystem path (use convert_file or load_scene_from_file)"
                    .into(),
            ));
        }
        Format::Step | Format::Png => {
            return Err(ConvertError::FormatCannotImport {
                format,
                import_list: format!(".{}", Format::IMPORT_EXTENSIONS.join(", .")),
                hint: String::new(),
            });
        }
    };

    if parts.is_empty() {
        return Err(ConvertError::EmptyScene);
    }

    if !preserve && parts.len() > 1 {
        let mut iter = parts.into_iter();
        let (first_name, _, mut merged) = iter.next().ok_or(ConvertError::EmptyScene)?;
        for (_, _, m) in iter {
            merged.append_mesh(&m);
        }
        let name = if first_name.trim().is_empty() {
            default_part_name.to_string()
        } else {
            first_name
        };
        parts = vec![(name, String::new(), merged)];
    }

    let (source_unit, target_unit) = match (opts.from_unit, opts.to_unit, intrinsic_unit) {
        (Some(src), Some(dst), _) => (src, dst),
        (Some(src), None, _) => (src, src),
        (None, Some(dst), Some(file_u)) => (file_u, dst),
        (None, Some(dst), None) => (dst, dst),
        (None, None, Some(file_u)) => (file_u, file_u),
        (None, None, None) => (Unit::Meter, Unit::Meter),
    };

    let scale = source_unit.meters_per_unit() / target_unit.meters_per_unit();
    if (scale - 1.0).abs() > 1e-12 {
        let sv = Vec3::new(scale, scale, scale);
        for (_, _, m) in &mut parts {
            m.scale(sv);
        }
    }
    if opts.repair {
        let ropts = crate::repair::RepairOptions::default();
        for (name, _, m) in &mut parts {
            let (repaired, rep) = crate::repair::repair_mesh(m, &ropts);
            *m = repaired;
            if !rep.watertight_after {
                warnings.push(rep.summary(name));
            }
        }
    }

    let mut scene = Scene::new();
    scene.strict_manifold = false;
    scene.max_faces_per_part = 0;
    scene.unit = target_unit;
    scene.export_settings = opts.export_settings;

    for (idx, (raw_name, group, mesh)) in parts.into_iter().enumerate() {
        let fallback = if idx == 0 && !default_part_name.is_empty() {
            default_part_name.to_string()
        } else {
            format!("part_{}", idx + 1)
        };
        let base = if raw_name.trim().is_empty() {
            fallback
        } else {
            raw_name
        };
        let mut name = base.clone();
        let mut suffix = 2usize;
        while scene.get_part(&name).is_ok() {
            name = format!("{base}_{suffix}");
            suffix += 1;
        }
        scene
            .set_part(name.clone(), mesh)
            .map_err(|e| ConvertError::Import(e.to_string()))?;
        if !group.is_empty() {
            scene
                .set_part_group(&name, &group)
                .map_err(|e| ConvertError::Import(e.to_string()))?;
        }
    }

    let source_up = match opts.from_up {
        UpAxis::Auto => detected_source_up.unwrap_or_else(|| opts.from_up.resolved_label(format)),
        _ => opts.from_up.resolved_label(format),
    };

    Ok(LoadedConversion {
        scene,
        input_format_label: format.extension().to_string(),
        source_unit,
        target_unit,
        source_up: source_up.to_string(),
        warnings,
    })
}

/// Load a 3D asset from in-memory bytes into a normalized Sculta [`Scene`] ready for export.
///
/// # Errors
/// Returns [`ConvertError`] if `format` cannot be imported or the payload is invalid.
pub fn load_scene_from_bytes(
    input: &[u8],
    format: Format,
    opts: &ConvertOptions,
) -> Result<LoadedConversion, ConvertError> {
    load_scene_internal(input, format, None, "mesh", opts)
}

/// Load a 3D asset from disk into a normalized Sculta [`Scene`] ready for export.
///
/// Resolves external relative `.bin` buffers and textures for `.gltf` files against `input`'s
/// parent directory, and bridges `.blend` imports via local Blender on native builds.
///
/// # Errors
/// Returns [`ConvertError`] on I/O failure, unsupported format, or invalid input data.
pub fn load_scene_from_file(
    input: &Path,
    format_override: Option<Format>,
    opts: &ConvertOptions,
) -> Result<LoadedConversion, ConvertError> {
    let format = match format_override {
        Some(f) => f,
        None => Format::from_path(input)?,
    };
    ensure_can_import(format)?;
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("mesh");

    #[cfg(not(target_arch = "wasm32"))]
    if format == Format::Blend {
        let glb = crate::export::read_blend_to_glb_bytes(input).map_err(ConvertError::Import)?;
        let mut loaded = load_scene_internal(&glb, Format::Glb, None, stem, opts)?;
        loaded.input_format_label = "blend".to_string();
        return Ok(loaded);
    }

    let bytes = std::fs::read(input).map_err(|source| ConvertError::Io {
        path: input.display().to_string(),
        source,
    })?;
    load_scene_internal(&bytes, format, input.parent(), stem, opts)
}

fn collect_refs(scene: &Scene) -> Result<Vec<(String, PolyMesh)>, ConvertError> {
    let items: Vec<(String, PolyMesh)> = scene
        .placed_nodes()
        .map(|n| (n.name.to_string(), n.world_mesh().into_owned()))
        .collect();
    if items.is_empty() {
        return Err(ConvertError::EmptyScene);
    }
    Ok(items)
}

fn export_loaded_bytes(
    scene: &Scene,
    format: Format,
    opts: &ConvertOptions,
) -> Result<Vec<u8>, ConvertError> {
    ensure_can_export(format)?;
    let export_yup = opts.to_up.resolves_yup(format);

    match format {
        Format::Glb => {
            let glb_opts = GlbSceneOptions {
                yup: export_yup,
                ..Default::default()
            };
            scene
                .export_scene_glb_bytes_with_options(glb_opts)
                .map_err(|e| ConvertError::Export(e.to_string()))
        }
        Format::Gltf => {
            let glb_opts = GlbSceneOptions {
                yup: export_yup,
                ..Default::default()
            };
            let glb = scene
                .export_scene_glb_bytes_with_options(glb_opts)
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            crate::export::glb_to_gltf_bytes(&glb).map_err(ConvertError::Export)
        }
        Format::Usda => {
            let owned = collect_refs(scene)?;
            let refs: Vec<(&str, &PolyMesh)> =
                owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
            crate::export::write_scene_usda_bytes_with_unit(&refs, scene.unit, export_yup)
                .map_err(ConvertError::Export)
        }
        Format::Usdz => {
            let owned = collect_refs(scene)?;
            let refs: Vec<(&str, &PolyMesh)> =
                owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
            crate::export::write_scene_usdz_bytes_with_unit(&refs, scene.unit, export_yup)
                .map_err(ConvertError::Export)
        }
        Format::Dae => {
            let owned = collect_refs(scene)?;
            let refs: Vec<(&str, &PolyMesh)> =
                owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
            crate::export::write_scene_dae_bytes_with_unit(&refs, scene.unit, export_yup)
                .map_err(ConvertError::Export)
        }
        Format::X3d => {
            let owned = collect_refs(scene)?;
            let refs: Vec<(&str, &PolyMesh)> =
                owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
            crate::export::write_scene_x3d_bytes(&refs, export_yup).map_err(ConvertError::Export)
        }
        Format::Wrl => {
            let owned = collect_refs(scene)?;
            let refs: Vec<(&str, &PolyMesh)> =
                owned.iter().map(|(n, m)| (n.as_str(), m)).collect();
            crate::export::write_scene_wrl_bytes(&refs, export_yup).map_err(ConvertError::Export)
        }
        Format::Blend | Format::Fbx => Err(ConvertError::Export(format!(
            ".{} export requires an output file path via local Blender bridge (use convert_file or export_loaded_to_file)",
            format.extension()
        ))),
        Format::Stl => {
            let target_scene = if export_yup {
                scene.map_world_vertices(zup_to_yup)
            } else {
                scene.clone()
            };
            let merged = target_scene
                .merged_scene_mesh()
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            if opts.encoding == Encoding::Ascii {
                let name = target_scene.last_part_name().unwrap_or("sculta");
                crate::export::write_stl_ascii_bytes(&merged, name).map_err(ConvertError::Export)
            } else {
                crate::export::write_stl_binary_bytes(&merged).map_err(ConvertError::Export)
            }
        }
        Format::Ply => {
            let target_scene = if export_yup {
                scene.map_world_vertices(zup_to_yup)
            } else {
                scene.clone()
            };
            let merged = target_scene
                .merged_scene_mesh()
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            if opts.encoding == Encoding::Ascii {
                crate::export::write_ply_ascii_bytes(&merged).map_err(ConvertError::Export)
            } else {
                crate::export::write_ply_bytes(&merged).map_err(ConvertError::Export)
            }
        }
        Format::Vox => {
            let target_scene = if export_yup {
                scene.map_world_vertices(zup_to_yup)
            } else {
                scene.clone()
            };
            let merged = target_scene
                .merged_scene_mesh()
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            crate::export::write_vox_bytes(&merged, opts.voxel_res).map_err(ConvertError::Export)
        }
        Format::Dxf => {
            if let Some(z) = opts.section_z {
                let merged = scene
                    .merged_scene_mesh()
                    .map_err(|e| ConvertError::Export(e.to_string()))?;
                crate::export::write_dxf_section_bytes(&merged, z).map_err(ConvertError::Export)
            } else if export_yup {
                let mapped = scene.map_world_vertices(zup_to_yup);
                mapped
                    .export_scene_bytes("dxf")
                    .map_err(|e| ConvertError::Export(e.to_string()))
            } else {
                scene
                    .export_scene_bytes("dxf")
                    .map_err(|e| ConvertError::Export(e.to_string()))
            }
        }
        Format::Svg => {
            if let Some(z) = opts.section_z {
                let merged = scene
                    .merged_scene_mesh()
                    .map_err(|e| ConvertError::Export(e.to_string()))?;
                crate::export::write_svg_section_bytes(&merged, z).map_err(ConvertError::Export)
            } else if export_yup {
                let mut mapped = scene.map_world_vertices(zup_to_yup);
                mapped.export_settings = scene.export_settings;
                mapped
                    .export_scene_bytes("svg")
                    .map_err(|e| ConvertError::Export(e.to_string()))
            } else {
                scene
                    .export_scene_bytes("svg")
                    .map_err(|e| ConvertError::Export(e.to_string()))
            }
        }
        Format::Png => {
            if export_yup {
                let mut mapped = scene.map_world_vertices(zup_to_yup);
                mapped.export_settings = scene.export_settings;
                mapped
                    .render_preview_scene_view_bytes(opts.render_size, &opts.render_view)
                    .map_err(|e| ConvertError::Export(e.to_string()))
            } else {
                scene
                    .render_preview_scene_view_bytes(opts.render_size, &opts.render_view)
                    .map_err(|e| ConvertError::Export(e.to_string()))
            }
        }
        Format::Obj | Format::ThreeMf | Format::Off | Format::Amf | Format::Step => {
            if export_yup {
                let mut mapped = scene.map_world_vertices(zup_to_yup);
                mapped.export_settings = scene.export_settings;
                mapped
                    .export_scene_bytes(format.extension())
                    .map_err(|e| ConvertError::Export(e.to_string()))
            } else {
                scene
                    .export_scene_bytes(format.extension())
                    .map_err(|e| ConvertError::Export(e.to_string()))
            }
        }
    }
}

fn build_report(
    loaded: &LoadedConversion,
    output_format: Format,
    opts: &ConvertOptions,
    bytes_written: usize,
) -> Result<ConvertReport, ConvertError> {
    let merged = loaded
        .scene
        .merged_scene_mesh()
        .map_err(|e| ConvertError::Export(e.to_string()))?;
    let inv = MeshInvariants::compute(&merged);
    let part_names = loaded.scene.part_names();
    Ok(ConvertReport {
        input_format: loaded.input_format_label.clone(),
        output_format: output_format.extension().to_string(),
        source_unit: loaded.source_unit.symbol().to_string(),
        target_unit: loaded.target_unit.symbol().to_string(),
        source_up: loaded.source_up.clone(),
        target_up: opts.to_up.resolved_label(output_format).to_string(),
        parts: part_names.len(),
        part_names,
        verts: inv.verts,
        faces: inv.faces,
        tris: inv.tris,
        watertight: inv.watertight,
        non_manifold_edges: inv.non_manifold_edges,
        boundary_edges: inv.boundary_edges,
        size: inv.size,
        bytes_written,
        warnings: loaded.warnings.clone(),
    })
}

/// Export a previously loaded [`LoadedConversion`] to in-memory bytes in `output_format`.
///
/// # Errors
/// Returns [`ConvertError`] if `output_format` cannot be serialized in memory or fails.
pub fn export_loaded_to_bytes(
    loaded: &LoadedConversion,
    output_format: Format,
    opts: &ConvertOptions,
) -> Result<(Vec<u8>, ConvertReport), ConvertError> {
    let bytes = export_loaded_bytes(&loaded.scene, output_format, opts)?;
    let report = build_report(loaded, output_format, opts, bytes.len())?;
    Ok((bytes, report))
}

/// Export a previously loaded [`LoadedConversion`] to `output` on disk.
///
/// # Errors
/// Returns [`ConvertError`] on unsupported format, export failure, or filesystem error.
pub fn export_loaded_to_file(
    loaded: &LoadedConversion,
    output: &Path,
    format_override: Option<Format>,
    opts: &ConvertOptions,
) -> Result<ConvertReport, ConvertError> {
    let output_format = match format_override {
        Some(f) => f,
        None => Format::from_path(output)?,
    };
    ensure_can_export(output_format)?;

    let bytes_written = match output_format {
        #[cfg(not(target_arch = "wasm32"))]
        Format::Blend => {
            let export_yup = opts.to_up.resolves_yup(Format::Blend);
            let glb_opts = GlbSceneOptions {
                yup: export_yup,
                ..Default::default()
            };
            let glb = loaded
                .scene
                .export_scene_glb_bytes_with_options(glb_opts)
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            crate::export::write_blend_from_glb_bytes(&glb, output)
                .map_err(ConvertError::Export)?;
            std::fs::metadata(output)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        }
        #[cfg(not(target_arch = "wasm32"))]
        Format::Fbx => {
            let export_yup = opts.to_up.resolves_yup(Format::Fbx);
            let glb_opts = GlbSceneOptions {
                yup: export_yup,
                ..Default::default()
            };
            let glb = loaded
                .scene
                .export_scene_glb_bytes_with_options(glb_opts)
                .map_err(|e| ConvertError::Export(e.to_string()))?;
            crate::export::write_fbx_from_glb_bytes(&glb, output).map_err(ConvertError::Export)?;
            std::fs::metadata(output)
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        }
        _ => {
            let bytes = export_loaded_bytes(&loaded.scene, output_format, opts)?;
            if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|source| ConvertError::Io {
                    path: parent.display().to_string(),
                    source,
                })?;
            }
            std::fs::write(output, &bytes).map_err(|source| ConvertError::Io {
                path: output.display().to_string(),
                source,
            })?;
            bytes.len()
        }
    };

    build_report(loaded, output_format, opts, bytes_written)
}

/// Convert in-memory 3D bytes from `from` format to `to` format.
///
/// # Errors
/// Returns [`ConvertError`] if either format is unsupported for the requested direction or conversion fails.
pub fn convert_bytes(
    input: &[u8],
    from: Format,
    to: Format,
    opts: &ConvertOptions,
) -> Result<(Vec<u8>, ConvertReport), ConvertError> {
    ensure_can_export(to)?;
    let loaded = load_scene_from_bytes(input, from, opts)?;
    export_loaded_to_bytes(&loaded, to, opts)
}

/// Convert a 3D file on disk to another format on disk (auto-detecting formats from extensions).
///
/// # Errors
/// Returns [`ConvertError`] if extensions are unsupported, I/O fails, or import/export fails.
pub fn convert_file(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, ConvertError> {
    let to = Format::from_path(output)?;
    ensure_can_export(to)?;
    let loaded = load_scene_from_file(input, None, opts)?;
    export_loaded_to_file(&loaded, output, Some(to), opts)
}
