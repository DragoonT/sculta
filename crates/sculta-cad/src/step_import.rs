//! Pure-Rust ISO 10303-21 STEP AP203/AP214/AP242 parser, inspector, and analytic importer.
//!
//! Reads STEP Part 21 files (including Sculta's own analytic B-Rep exports and external CAD
//! exports) to extract:
//! - Model length unit (`SI_UNIT` / `CONVERSION_BASED_UNIT`)
//! - `PRODUCT` & `NEXT_ASSEMBLY_USAGE_OCCURRENCE` assembly hierarchy
//! - `COLOUR_RGB` / `PRESENTATION_STYLE_ASSIGNMENT` / `STYLED_ITEM` materials
//! - Analytic surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`,
//!   `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE_WITH_KNOTS`) and boundary curves (`LINE`, `CIRCLE`,
//!   `ELLIPSE`, `B_SPLINE_CURVE_WITH_KNOTS`)
//! - Reconstructed [`sculta_core::Scene`] with named parts, AP214 materials, and [`AnalyticSurface`]
//!   provenance preserved on tessellated faces.

use crate::nurbs::{eval_bspline_curve_step, NurbsSurface, NurbsTessOptions};
use crate::{CadError, Result};
use sculta_core::analytic::{AnalyticSurface, SurfaceRef};
use sculta_core::math::Vec3;
use sculta_core::mesh::Material;
use sculta_core::{PolyMesh, Scene, Unit};
use serde::Serialize;
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::Path;

/// Maximum STEP input payload accepted by [`inspect_step_bytes`] and [`import_step_bytes`] (32 MiB).
pub const MAX_STEP_BYTES: usize = 32 * 1024 * 1024;
/// Maximum STEP Part 21 entities accepted in a single document.
pub const MAX_STEP_ENTITIES: usize = 500_000;
/// Maximum total tessellated output faces across all solids in a single STEP import.
pub const MAX_STEP_OUTPUT_FACES: usize = 200_000;
/// Maximum total tessellated output vertices across all solids in a single STEP import.
pub const MAX_STEP_OUTPUT_VERTS: usize = 600_000;

/// Read a STEP file from disk while enforcing [`MAX_STEP_BYTES`] before buffering it in memory.
pub fn read_step_file_bounded(path: &Path) -> Result<Vec<u8>> {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() > MAX_STEP_BYTES as u64 {
            return Err(CadError::StepParse(format!(
                "STEP file '{}' exceeds max size ({MAX_STEP_BYTES} bytes)",
                path.display()
            )));
        }
    }
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_STEP_BYTES as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_STEP_BYTES {
        return Err(CadError::StepParse(format!(
            "STEP file '{}' exceeds max size ({MAX_STEP_BYTES} bytes)",
            path.display()
        )));
    }
    Ok(bytes)
}

/// RGB color extracted from STEP AP214 `COLOUR_RGB` / `STYLED_ITEM`.
#[derive(Debug, Clone, Serialize)]
pub struct StepColor {
    pub name: String,
    pub rgb: [f64; 3],
}

/// One node in the STEP `PRODUCT` / `NEXT_ASSEMBLY_USAGE_OCCURRENCE` tree.
#[derive(Debug, Clone, Serialize)]
pub struct StepAssemblyNode {
    pub parent: String,
    pub child: String,
    pub instance_name: String,
}

/// Summary of one `MANIFOLD_SOLID_BREP` solid in a STEP file.
#[derive(Debug, Clone, Serialize)]
pub struct StepSolidSummary {
    pub name: String,
    pub face_count: usize,
    pub surfaces: BTreeMap<String, usize>,
    pub curves: BTreeMap<String, usize>,
    pub color: Option<StepColor>,
}

/// Complete structural summary returned by [`inspect_step_bytes`].
#[derive(Debug, Clone, Serialize)]
pub struct StepDocumentSummary {
    pub schema: String,
    pub unit: String,
    pub entity_count: usize,
    pub products: Vec<String>,
    pub assembly: Vec<StepAssemblyNode>,
    pub colors: Vec<StepColor>,
    pub solids: Vec<StepSolidSummary>,
    pub total_surfaces: BTreeMap<String, usize>,
    pub total_curves: BTreeMap<String, usize>,
}

/// Result of [`import_step_bytes`]: a ready-to-use Sculta [`Scene`] plus STEP metadata.
#[derive(Debug, Clone)]
pub struct StepImportedScene {
    pub summary: StepDocumentSummary,
    pub scene: Scene,
    /// Faces of `MANIFOLD_SOLID_BREP` shells that produced no geometry, counted by surface kind
    /// (e.g. `SURFACE_OF_LINEAR_EXTRUSION`). Non-empty means the import is incomplete.
    pub skipped_faces: BTreeMap<String, usize>,
    /// Names of `MANIFOLD_SOLID_BREP` parts with missing, empty or non-manifold geometry.
    pub open_parts: Vec<String>,
}

impl StepImportedScene {
    /// `true` when no face was skipped and every imported solid is a closed manifold.
    pub fn is_watertight(&self) -> bool {
        self.skipped_faces.is_empty() && self.open_parts.is_empty()
    }

    /// One-line description of skipped faces and open parts, `None` for a complete import.
    pub fn defect_summary(&self) -> Option<String> {
        let mut notes = Vec::new();
        if !self.skipped_faces.is_empty() {
            let kinds: Vec<String> = self
                .skipped_faces
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            notes.push(format!(
                "{} face(s) not tessellated ({})",
                self.skipped_faces.values().sum::<usize>(),
                kinds.join(", ")
            ));
        }
        if !self.open_parts.is_empty() {
            notes.push(format!(
                "non-watertight part(s): {}",
                self.open_parts.join(", ")
            ));
        }
        (!notes.is_empty()).then(|| notes.join("; "))
    }
}

type ParsedAdvancedFace = (Vec<(usize, bool)>, usize, bool);
type HoleLoop2D = (Vec<(f64, f64)>, Vec<usize>);

struct ConicFrame {
    center: Vec3,
    x_ax: Vec3,
    y_ax: Vec3,
    ra: f64,
    rb: f64,
}

#[derive(Debug, Clone)]
struct RawEntity {
    kind: String,
    args: String,
}

/// Inspect an ISO 10303-21 STEP file without tessellating geometry.
pub fn inspect_step_bytes(bytes: &[u8]) -> Result<StepDocumentSummary> {
    if bytes.len() > MAX_STEP_BYTES {
        return Err(CadError::StepParse(format!(
            "STEP input exceeds max size ({MAX_STEP_BYTES} bytes)"
        )));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::StepParse(format!("STEP input is not valid UTF-8: {e}")))?;
    let doc = ParsedStep::parse(text)?;
    Ok(doc.summarize())
}

/// Import an ISO 10303-21 STEP file into a [`sculta_core::Scene`] with named parts, AP214 colors,
/// declared model units, and preserved [`AnalyticSurface`] tags.
pub fn import_step_bytes(bytes: &[u8]) -> Result<StepImportedScene> {
    if bytes.len() > MAX_STEP_BYTES {
        return Err(CadError::StepParse(format!(
            "STEP input exceeds max size ({MAX_STEP_BYTES} bytes)"
        )));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::StepParse(format!("STEP input is not valid UTF-8: {e}")))?;
    let doc = ParsedStep::parse(text)?;
    let summary = doc.summarize();
    let mut skipped_faces = BTreeMap::new();
    let mut open_parts = Vec::new();
    let scene = doc.build_scene(&mut skipped_faces, &mut open_parts)?;
    Ok(StepImportedScene {
        summary,
        scene,
        skipped_faces,
        open_parts,
    })
}

struct ParsedStep {
    schema: String,
    unit: Unit,
    entities: BTreeMap<usize, RawEntity>,
}

impl ParsedStep {
    fn parse(text: &str) -> Result<Self> {
        let stripped = strip_step_comments(text);
        if !stripped.contains("ISO-10303-21") || !stripped.contains("DATA;") {
            return Err(CadError::StepParse(
                "missing ISO-10303-21 header or DATA section".into(),
            ));
        }

        let schema = extract_header_schema(&stripped).unwrap_or_else(|| "UNKNOWN".to_string());
        let data_start = stripped
            .find("DATA;")
            .ok_or_else(|| CadError::StepParse("missing DATA; section".into()))?
            + 5;
        let data_body = &stripped[data_start..];
        let data_end = data_body.find("ENDSEC;").unwrap_or(data_body.len());
        let data_section = &data_body[..data_end];

        let mut entities = BTreeMap::new();
        for stmt in split_step_statements(data_section) {
            let trimmed = stmt.trim();
            if !trimmed.starts_with('#') {
                continue;
            }
            let Some((lhs, rhs)) = trimmed.split_once('=') else {
                continue;
            };
            let Ok(id) = lhs.trim()[1..].parse::<usize>() else {
                continue;
            };
            let rhs = rhs.trim();
            if !entities.contains_key(&id) && entities.len() >= MAX_STEP_ENTITIES {
                return Err(CadError::StepParse(format!(
                    "STEP input exceeds max entity budget ({MAX_STEP_ENTITIES})"
                )));
            }
            if rhs.starts_with('(') {
                entities.insert(
                    id,
                    RawEntity {
                        kind: "COMPLEX".into(),
                        args: rhs.to_string(),
                    },
                );
            } else if let Some(open) = rhs.find('(') {
                let kind = rhs[..open].trim().to_ascii_uppercase();
                let args = rhs[open + 1..].trim();
                let args = args.strip_suffix(')').unwrap_or(args).to_string();
                entities.insert(id, RawEntity { kind, args });
            }
        }

        if entities.is_empty() {
            return Err(CadError::StepParse("no entities found in DATA section".into()));
        }

        let unit = detect_step_unit(&entities);
        Ok(Self {
            schema,
            unit,
            entities,
        })
    }

    fn summarize(&self) -> StepDocumentSummary {
        let mut products = Vec::new();
        let mut prod_by_id: HashMap<usize, String> = HashMap::new();
        let mut pdf_to_prod: HashMap<usize, usize> = HashMap::new();
        let mut pd_to_prod: HashMap<usize, usize> = HashMap::new();

        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT" {
                let parts = split_top_level(&ent.args);
                let name = parts
                    .first()
                    .map(|s| unquote_step(s))
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("product_{id}"));
                prod_by_id.insert(id, name.clone());
                products.push(name);
            }
        }
        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT_DEFINITION_FORMATION"
                || ent.kind == "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE"
            {
                let parts = split_top_level(&ent.args);
                if let Some(pid) = parts.get(2).and_then(|s| parse_ref(s)) {
                    pdf_to_prod.insert(id, pid);
                }
            }
        }
        for (&id, ent) in &self.entities {
            if ent.kind == "PRODUCT_DEFINITION" {
                let parts = split_top_level(&ent.args);
                if let Some(pdf_id) = parts.get(2).and_then(|s| parse_ref(s)) {
                    if let Some(&pid) = pdf_to_prod.get(&pdf_id) {
                        pd_to_prod.insert(id, pid);
                    }
                }
            }
        }

        let mut assembly = Vec::new();
        for ent in self.entities.values() {
            if ent.kind == "NEXT_ASSEMBLY_USAGE_OCCURRENCE" {
                let parts = split_top_level(&ent.args);
                let inst = parts
                    .get(1)
                    .or_else(|| parts.first())
                    .map(|s| unquote_step(s))
                    .unwrap_or_default();
                let parent_name = parts
                    .get(3)
                    .and_then(|s| parse_ref(s))
                    .and_then(|pd| pd_to_prod.get(&pd))
                    .and_then(|pid| prod_by_id.get(pid))
                    .cloned()
                    .unwrap_or_default();
                let child_name = parts
                    .get(4)
                    .and_then(|s| parse_ref(s))
                    .and_then(|pd| pd_to_prod.get(&pd))
                    .and_then(|pid| prod_by_id.get(pid))
                    .cloned()
                    .unwrap_or_default();
                assembly.push(StepAssemblyNode {
                    parent: parent_name,
                    child: child_name,
                    instance_name: inst,
                });
            }
        }

        let item_colors = self.extract_item_colors();
        let mut unique_colors: Vec<StepColor> = Vec::new();
        for c in item_colors.values() {
            if !unique_colors.iter().any(|u| {
                u.name == c.name
                    && (u.rgb[0] - c.rgb[0]).abs() < 1e-4
                    && (u.rgb[1] - c.rgb[1]).abs() < 1e-4
                    && (u.rgb[2] - c.rgb[2]).abs() < 1e-4
            }) {
                unique_colors.push(c.clone());
            }
        }

        let mut solids = Vec::new();
        let mut total_surfaces: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_curves: BTreeMap<String, usize> = BTreeMap::new();

        for (&id, ent) in &self.entities {
            if ent.kind != "MANIFOLD_SOLID_BREP" && ent.kind != "BREP_WITH_VOIDS" {
                continue;
            }
            let parts = split_top_level(&ent.args);
            let name = parts
                .first()
                .map(|s| unquote_step(s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("solid_{id}"));
            let shells = self.solid_shells(ent);
            if shells.is_empty() {
                continue;
            }
            let mut face_ids = Vec::new();
            let mut seen_solid_faces: HashSet<usize> = HashSet::new();
            for (shell_id, _) in shells {
                for fid in self.shell_faces(shell_id) {
                    if seen_solid_faces.insert(fid) {
                        face_ids.push(fid);
                    }
                }
            }
            let mut surfs: BTreeMap<String, usize> = BTreeMap::new();
            let mut curves: BTreeMap<String, usize> = BTreeMap::new();
            let mut seen_edges: HashMap<usize, ()> = HashMap::new();

            for &fid in &face_ids {
                if let Some((bounds, surf_id, _)) = self.parse_advanced_face(fid) {
                    let sname = self.surface_kind_name(surf_id);
                    *surfs.entry(sname.clone()).or_insert(0) += 1;
                    *total_surfaces.entry(sname).or_insert(0) += 1;
                    for (bid, _) in bounds {
                        for (ec_id, _) in self.bound_edges(bid) {
                            if seen_edges.insert(ec_id, ()).is_none() {
                                if let Some((_, _, cid, _)) = self.parse_edge_curve(ec_id) {
                                    let cname = self.curve_kind_name(cid);
                                    *curves.entry(cname.clone()).or_insert(0) += 1;
                                    *total_curves.entry(cname).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
            }
            let color = item_colors.get(&id).cloned().or_else(|| {
                face_ids
                    .first()
                    .and_then(|fid| item_colors.get(fid))
                    .cloned()
            });
            solids.push(StepSolidSummary {
                name,
                face_count: face_ids.len(),
                surfaces: surfs,
                curves,
                color,
            });
        }

        StepDocumentSummary {
            schema: self.schema.clone(),
            unit: self.unit.symbol().to_string(),
            entity_count: self.entities.len(),
            products,
            assembly,
            colors: unique_colors,
            solids,
            total_surfaces,
            total_curves,
        }
    }

    fn build_scene(
        &self,
        skipped_faces: &mut BTreeMap<String, usize>,
        open_parts: &mut Vec<String>,
    ) -> Result<Scene> {
        let item_colors = self.extract_item_colors();
        let mut scene = Scene::new();
        scene.strict_manifold = false;
        scene.unit = self.unit;

        let mut added = 0usize;
        let mut total_faces = 0usize;
        let mut total_verts = 0usize;
        for (&msb_id, ent) in &self.entities {
            if ent.kind != "MANIFOLD_SOLID_BREP" && ent.kind != "BREP_WITH_VOIDS" {
                continue;
            }
            let parts = split_top_level(&ent.args);
            let mut name = parts
                .first()
                .map(|s| unquote_step(s))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("solid_{msb_id}"));
            if scene.get_part(&name).is_ok() {
                name = format!("{name}_{msb_id}");
            }
            let shells = self.solid_shells(ent);
            if shells.is_empty() {
                open_parts.push(name);
                continue;
            }
            let mesh = self.tessellate_solid(
                msb_id,
                &shells,
                &item_colors,
                skipped_faces,
                total_faces,
                total_verts,
            )?;
            if mesh.faces.is_empty() {
                open_parts.push(name);
                continue;
            }
            total_faces = total_faces.saturating_add(mesh.faces.len());
            total_verts = total_verts.saturating_add(mesh.verts.len());
            if total_faces > MAX_STEP_OUTPUT_FACES {
                return Err(CadError::StepParse(format!(
                    "STEP import exceeds global output face budget ({MAX_STEP_OUTPUT_FACES})"
                )));
            }
            if total_verts > MAX_STEP_OUTPUT_VERTS {
                return Err(CadError::StepParse(format!(
                    "STEP import exceeds global output vertex budget ({MAX_STEP_OUTPUT_VERTS})"
                )));
            }
            if !scene.set_part(&name, mesh)?.is_valid_solid() {
                open_parts.push(name);
            }
            added += 1;
        }

        if added == 0 {
            for (&id, ent) in &self.entities {
                if ent.kind == "B_SPLINE_SURFACE_WITH_KNOTS"
                    || (ent.kind == "COMPLEX" && ent.args.contains("B_SPLINE_SURFACE_WITH_KNOTS"))
                {
                    if let Some(nurbs) = self.parse_nurbs_surface(id) {
                        let mesh = nurbs.tessellate(NurbsTessOptions::default())?;
                        total_faces = total_faces.saturating_add(mesh.faces.len());
                        total_verts = total_verts.saturating_add(mesh.verts.len());
                        if total_faces > MAX_STEP_OUTPUT_FACES {
                            return Err(CadError::StepParse(format!(
                                "STEP import exceeds global output face budget ({MAX_STEP_OUTPUT_FACES})"
                            )));
                        }
                        if total_verts > MAX_STEP_OUTPUT_VERTS {
                            return Err(CadError::StepParse(format!(
                                "STEP import exceeds global output vertex budget ({MAX_STEP_OUTPUT_VERTS})"
                            )));
                        }
                        scene.set_part(format!("nurbs_{id}"), mesh)?;
                        added += 1;
                    }
                }
            }
        }

        if added == 0 {
            return Err(CadError::StepParse(
                "STEP file contained no importable solids or surfaces".into(),
            ));
        }
        Ok(scene)
    }

    fn tessellate_solid(
        &self,
        msb_id: usize,
        shells: &[(usize, bool)],
        item_colors: &HashMap<usize, StepColor>,
        skipped_faces: &mut BTreeMap<String, usize>,
        prior_faces: usize,
        prior_verts: usize,
    ) -> Result<PolyMesh> {
        let mut mesh = PolyMesh::new();
        let mut mat_cache: HashMap<String, u16> = HashMap::new();
        let solid_color = item_colors.get(&msb_id);

        let mut get_mat = |mesh: &mut PolyMesh, col: Option<&StepColor>| -> u16 {
            let Some(c) = col else { return 0 };
            let key = format!(
                "{}:{:.4},{:.4},{:.4}",
                c.name, c.rgb[0], c.rgb[1], c.rgb[2]
            );
            if let Some(&id) = mat_cache.get(&key) {
                return id;
            }
            let id = mesh.add_material(Material {
                name: if c.name.is_empty() {
                    format!("step_mat_{}", mat_cache.len())
                } else {
                    c.name.clone()
                },
                color: [c.rgb[0] as f32, c.rgb[1] as f32, c.rgb[2] as f32, 1.0],
                metallic: 0.25,
                roughness: 0.45,
                ..Default::default()
            });
            mat_cache.insert(key, id);
            id
        };

        if let Some(sc) = solid_color {
            let _ = get_mat(&mut mesh, Some(sc));
        }

        let mut fi_counter = 0u32;
        let mut seen_shell_faces: HashSet<(usize, bool)> = HashSet::new();
        for &(shell_id, shell_orient) in shells {
            let face_ids = self.shell_faces(shell_id);
            for &fid in &face_ids {
                if !seen_shell_faces.insert((fid, shell_orient)) {
                    continue;
                }
                fi_counter += 1;
                let Some((bounds, surf_id, raw_same_sense)) = self.parse_advanced_face(fid) else {
                    let kind = self
                        .entities
                        .get(&fid)
                        .map_or("Unknown", |e| e.kind.as_str());
                    *skipped_faces.entry(kind.to_string()).or_insert(0) += 1;
                    continue;
                };
                let same_sense = raw_same_sense == shell_orient;
                let faces_before = mesh.faces.len();
                let mat_id = get_mat(&mut mesh, item_colors.get(&fid).or(solid_color));
                let op_id = fi_counter;

                if let Some(surf) = self.parse_analytic_surface(surf_id) {
                    let s_id = mesh.add_surface(surf);
                    let sr = SurfaceRef::new(s_id, same_sense);
                    let loops = self.collect_face_loops(&bounds);
                    let band = |tag| StepBand {
                        sr,
                        mat_id,
                        op_id,
                        tag,
                    };
                    match surf {
                        AnalyticSurface::Plane { origin, normal, .. } => {
                            let eff_n = if same_sense { normal } else { -normal };
                            tessellate_planar_face(
                                &mut mesh, origin, eff_n, &loops, sr, mat_id, op_id,
                            );
                        }
                        AnalyticSurface::Cylinder {
                            origin,
                            axis,
                            radius,
                            ..
                        } => {
                            tessellate_cylinder_face(
                                &mut mesh,
                                origin,
                                axis,
                                radius,
                                &loops,
                                band("step_cyl"),
                            );
                        }
                        AnalyticSurface::Cone {
                            origin,
                            axis,
                            base_radius,
                            semi_angle,
                            ..
                        } => {
                            tessellate_cone_face(
                                &mut mesh,
                                origin,
                                axis,
                                base_radius,
                                semi_angle,
                                &loops,
                                band("step_cone"),
                            );
                        }
                        AnalyticSurface::Sphere {
                            center,
                            axis,
                            ref_dir,
                            radius,
                        } => {
                            tessellate_sphere_face(
                                &mut mesh,
                                center,
                                axis,
                                ref_dir,
                                radius,
                                &loops,
                                band("step_sphere"),
                            );
                        }
                        AnalyticSurface::Torus {
                            center,
                            axis,
                            ref_dir,
                            major_radius,
                            minor_radius,
                        } => {
                            tessellate_torus_face(
                                &mut mesh,
                                center,
                                axis,
                                ref_dir,
                                major_radius,
                                minor_radius,
                                same_sense,
                                &loops,
                                sr,
                                mat_id,
                                op_id,
                            );
                        }
                    }
                } else if let Some(nurbs) = self.parse_nurbs_surface(surf_id) {
                    let loops = self.collect_face_loops(&bounds);
                    tessellate_nurbs_face(&mut mesh, &nurbs, &loops, same_sense, mat_id, op_id)?;
                    if !shell_orient {
                        for f in &mut mesh.faces[faces_before..] {
                            f.verts.reverse();
                        }
                    }
                } else if let Some(extrude_dir) = self.parse_linear_extrusion_dir(surf_id) {
                    let loops = self.collect_face_loops(&bounds);
                    tessellate_linear_extrusion_face(
                        &mut mesh,
                        extrude_dir,
                        &loops,
                        mat_id,
                        op_id,
                    );
                    if !shell_orient {
                        for f in &mut mesh.faces[faces_before..] {
                            f.verts.reverse();
                        }
                    }
                }
                if mesh.faces.len() == faces_before {
                    *skipped_faces
                        .entry(self.surface_kind_name(surf_id))
                        .or_insert(0) += 1;
                }
                if prior_faces.saturating_add(mesh.faces.len()) > MAX_STEP_OUTPUT_FACES {
                    return Err(CadError::StepParse(format!(
                        "STEP import exceeds global output face budget ({MAX_STEP_OUTPUT_FACES})"
                    )));
                }
                if prior_verts.saturating_add(mesh.verts.len()) > MAX_STEP_OUTPUT_VERTS {
                    return Err(CadError::StepParse(format!(
                        "STEP import exceeds global output vertex budget ({MAX_STEP_OUTPUT_VERTS})"
                    )));
                }
            }
        }

        if !mesh.verts.is_empty() {
            let weld_eps = (mesh.aabb().size().len() * 1e-6).clamp(1e-9, 1e-4);
            mesh.weld_and_clean(weld_eps);
        }
        Ok(mesh)
    }

    fn extract_item_colors(&self) -> HashMap<usize, StepColor> {
        let mut colour_rgb: HashMap<usize, StepColor> = HashMap::new();
        for (&id, ent) in &self.entities {
            if ent.kind == "COLOUR_RGB" {
                let parts = split_top_level(&ent.args);
                if parts.len() >= 4 {
                    if let (Ok(r), Ok(g), Ok(b)) = (
                        parts[1].trim().parse::<f64>(),
                        parts[2].trim().parse::<f64>(),
                        parts[3].trim().parse::<f64>(),
                    ) {
                        colour_rgb.insert(
                            id,
                            StepColor {
                                name: unquote_step(parts[0]),
                                rgb: [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)],
                            },
                        );
                    }
                }
            }
        }

        let mut psa_color: HashMap<usize, StepColor> = HashMap::new();
        let mut dead_depth: HashMap<usize, usize> = HashMap::new();
        for (&id, ent) in &self.entities {
            if ent.kind == "PRESENTATION_STYLE_ASSIGNMENT" {
                let mut visits = 0usize;
                if let Some(col) =
                    self.find_color_recursive(id, &colour_rgb, 0, &mut dead_depth, &mut visits)
                {
                    psa_color.insert(id, col);
                }
            }
        }

        let mut out = HashMap::new();
        for ent in self.entities.values() {
            if ent.kind == "STYLED_ITEM" {
                let parts = split_top_level(&ent.args);
                if parts.len() >= 3 {
                    let style_refs = parse_ref_list(parts[1]);
                    if let Some(target_id) = parse_ref(parts[2]) {
                        for sr in style_refs {
                            if let Some(col) = psa_color.get(&sr).cloned().or_else(|| {
                                let mut visits = 0usize;
                                self.find_color_recursive(
                                    sr,
                                    &colour_rgb,
                                    0,
                                    &mut dead_depth,
                                    &mut visits,
                                )
                            }) {
                                out.insert(target_id, col);
                                break;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn find_color_recursive(
        &self,
        id: usize,
        colours: &HashMap<usize, StepColor>,
        depth: usize,
        dead_depth: &mut HashMap<usize, usize>,
        visits: &mut usize,
    ) -> Option<StepColor> {
        const MAX_COLOR_DEPTH: usize = 8;
        const MAX_COLOR_VISITS: usize = 1024;
        if depth > MAX_COLOR_DEPTH || *visits >= MAX_COLOR_VISITS {
            return None;
        }
        if let Some(c) = colours.get(&id) {
            return Some(c.clone());
        }
        if dead_depth.get(&id).is_some_and(|&d| d <= depth) {
            return None;
        }
        dead_depth.insert(id, depth);
        *visits += 1;
        let ent = self.entities.get(&id)?;
        for child in extract_all_refs(&ent.args) {
            if let Some(c) =
                self.find_color_recursive(child, colours, depth + 1, dead_depth, visits)
            {
                return Some(c);
            }
        }
        None
    }

    /// Resolve a shell reference (plain `CLOSED_SHELL` or `ORIENTED_CLOSED_SHELL`) into
    /// `(closed_shell_id, orientation)` where `orientation = false` flips all shell faces.
    fn resolve_shell_ref(&self, id: usize) -> Option<(usize, bool)> {
        let mut cur = id;
        let mut orient = true;
        for _ in 0..8 {
            let ent = self.entities.get(&cur)?;
            if ent.kind == "ORIENTED_CLOSED_SHELL" {
                let parts = split_top_level(&ent.args);
                // ISO 10303-42: ORIENTED_CLOSED_SHELL(name, *, #closed_shell, .T.|.F.)
                let next_id = parts
                    .get(2)
                    .and_then(|s| parse_ref(s))
                    .or_else(|| parts.get(1).and_then(|s| parse_ref(s)))?;
                let flag = parts
                    .get(3)
                    .and_then(|s| parse_bool(s))
                    .or_else(|| parts.get(2).and_then(|s| parse_bool(s)))
                    .unwrap_or(true);
                orient = orient == flag;
                cur = next_id;
            } else {
                return Some((cur, orient));
            }
        }
        Some((cur, orient))
    }

    /// Collect the outer shell (and any void shells for `BREP_WITH_VOIDS`) with effective orientations.
    fn solid_shells(&self, ent: &RawEntity) -> Vec<(usize, bool)> {
        let parts = split_top_level(&ent.args);
        let mut shells = Vec::new();
        let mut seen_shells: HashSet<(usize, bool)> = HashSet::new();
        if let Some(outer_ref) = parts.get(1).and_then(|s| parse_ref(s)) {
            if let Some(resolved) = self.resolve_shell_ref(outer_ref) {
                if seen_shells.insert(resolved) {
                    shells.push(resolved);
                }
            }
        }
        if ent.kind == "BREP_WITH_VOIDS" {
            if let Some(voids_str) = parts.get(2) {
                for vref in parse_unique_ref_list(voids_str) {
                    if let Some(resolved) = self.resolve_shell_ref(vref) {
                        if seen_shells.insert(resolved) {
                            shells.push(resolved);
                        }
                    }
                }
            }
        }
        shells
    }

    fn shell_faces(&self, shell_id: usize) -> Vec<usize> {
        let Some((resolved_id, _)) = self.resolve_shell_ref(shell_id) else {
            return Vec::new();
        };
        let Some(ent) = self.entities.get(&resolved_id) else {
            return Vec::new();
        };
        let parts = split_top_level(&ent.args);
        parts
            .get(1)
            .map(|s| parse_unique_ref_list(s))
            .unwrap_or_default()
    }

    fn parse_advanced_face(&self, fid: usize) -> Option<ParsedAdvancedFace> {
        let ent = self.entities.get(&fid)?;
        if ent.kind != "ADVANCED_FACE" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 4 {
            return None;
        }
        let bound_refs = parse_unique_ref_list(parts[1]);
        let mut bounds = Vec::with_capacity(bound_refs.len());
        for bid in bound_refs {
            let is_outer = self
                .entities
                .get(&bid)
                .is_some_and(|e| e.kind == "FACE_OUTER_BOUND");
            bounds.push((bid, is_outer));
        }
        let surf_id = parse_ref(parts[2])?;
        let same_sense = parse_bool(parts[3]).unwrap_or(true);
        Some((bounds, surf_id, same_sense))
    }

    fn bound_edges(&self, bound_id: usize) -> Vec<(usize, bool)> {
        let Some(bent) = self.entities.get(&bound_id) else {
            return Vec::new();
        };
        let bparts = split_top_level(&bent.args);
        let Some(loop_id) = bparts.get(1).and_then(|s| parse_ref(s)) else {
            return Vec::new();
        };
        let bound_sense = bparts.get(2).and_then(|s| parse_bool(s)).unwrap_or(true);
        let Some(lent) = self.entities.get(&loop_id) else {
            return Vec::new();
        };
        if lent.kind != "EDGE_LOOP" {
            return Vec::new();
        }
        let lparts = split_top_level(&lent.args);
        let oe_refs = lparts
            .get(1)
            .map(|s| parse_unique_ref_list(s))
            .unwrap_or_default();
        let mut edges = Vec::with_capacity(oe_refs.len());
        for oe_id in oe_refs {
            if let Some(oent) = self.entities.get(&oe_id) {
                if oent.kind == "ORIENTED_EDGE" {
                    let op = split_top_level(&oent.args);
                    if let Some(ec_id) = op.get(3).and_then(|s| parse_ref(s)) {
                        let ss = op.get(4).and_then(|s| parse_bool(s)).unwrap_or(true);
                        edges.push((ec_id, ss == bound_sense));
                    }
                }
            }
        }
        if !bound_sense {
            edges.reverse();
        }
        edges
    }

    fn parse_edge_curve(&self, ec_id: usize) -> Option<(usize, usize, usize, bool)> {
        let ent = self.entities.get(&ec_id)?;
        if ent.kind != "EDGE_CURVE" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 4 {
            return None;
        }
        let same_sense = parts.get(4).and_then(|s| parse_bool(s)).unwrap_or(true);
        Some((
            parse_ref(parts[1])?,
            parse_ref(parts[2])?,
            parse_ref(parts[3])?,
            same_sense,
        ))
    }

    fn resolve_curve_entity(&self, mut cid: usize) -> Option<&RawEntity> {
        for _ in 0..8 {
            let ent = self.entities.get(&cid)?;
            match ent.kind.as_str() {
                "SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" | "TRIMMED_CURVE" => {
                    let parts = split_top_level(&ent.args);
                    cid = parts.get(1).and_then(|s| parse_ref(s))?;
                }
                _ => return Some(ent),
            }
        }
        self.entities.get(&cid)
    }

    fn collect_face_loops(&self, bounds: &[(usize, bool)]) -> Vec<(Vec<Vec3>, bool)> {
        let mut out = Vec::new();
        for &(bid, is_outer) in bounds {
            let raw_edges = self.bound_edges(bid);
            let sub_loops = split_seam_edge_loop(raw_edges);
            let multi = sub_loops.len() > 1;
            for (idx, edges) in sub_loops.into_iter().enumerate() {
                let mut pts: Vec<Vec3> = Vec::new();
                for (ec_id, ss) in edges {
                    let seg = self.sample_edge_curve(ec_id, ss);
                    for p in seg {
                        if pts.last().is_none_or(|&prev| (p - prev).len() > 1e-7) {
                            pts.push(p);
                        }
                    }
                }
                if pts.len() >= 2 && pts.last().is_some_and(|&last| (pts[0] - last).len() <= 1e-7) {
                    pts.pop();
                }
                if pts.len() >= 3 {
                    // When a seam splits a single periodic face bound into two closed rims
                    // (e.g. top and bottom circles of a cylinder), both rims are boundary loops.
                    out.push((pts, is_outer && (!multi || idx == 0)));
                }
            }
        }
        out
    }

    fn sample_edge_curve(&self, ec_id: usize, same_sense: bool) -> Vec<Vec3> {
        let Some((vp0, vp1, cid, ec_same_sense)) = self.parse_edge_curve(ec_id) else {
            return Vec::new();
        };
        let (Some(p0), Some(p1)) = (self.vertex_point(vp0), self.vertex_point(vp1)) else {
            return Vec::new();
        };
        let (start, end) = if same_sense { (p0, p1) } else { (p1, p0) };
        let curve_sense = same_sense == ec_same_sense;
        let Some(cent) = self.resolve_curve_entity(cid) else {
            return vec![start, end];
        };
        match cent.kind.as_str() {
            "LINE" => vec![start, end],
            "CIRCLE" => {
                let parts = split_top_level(&cent.args);
                let Some(ax_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                    return vec![start, end];
                };
                let Ok(r) = parts.get(2).unwrap_or(&"").trim().parse::<f64>() else {
                    return vec![start, end];
                };
                let Some((c, z, x)) = self.axis2(ax_id) else {
                    return vec![start, end];
                };
                let y = z.cross(x).normalized();
                sample_conic_arc(
                    &ConicFrame {
                        center: c,
                        x_ax: x,
                        y_ax: y,
                        ra: r,
                        rb: r,
                    },
                    start,
                    end,
                    curve_sense,
                    24,
                )
            }
            "ELLIPSE" => {
                let parts = split_top_level(&cent.args);
                let Some(ax_id) = parts.get(1).and_then(|s| parse_ref(s)) else {
                    return vec![start, end];
                };
                let (Ok(a), Ok(b)) = (
                    parts.get(2).unwrap_or(&"").trim().parse::<f64>(),
                    parts.get(3).unwrap_or(&"").trim().parse::<f64>(),
                ) else {
                    return vec![start, end];
                };
                let Some((c, z, x)) = self.axis2(ax_id) else {
                    return vec![start, end];
                };
                let y = z.cross(x).normalized();
                sample_conic_arc(
                    &ConicFrame {
                        center: c,
                        x_ax: x,
                        y_ax: y,
                        ra: a,
                        rb: b,
                    },
                    start,
                    end,
                    curve_sense,
                    24,
                )
            }
            "B_SPLINE_CURVE_WITH_KNOTS" => {
                let parts = split_top_level(&cent.args);
                let deg = parts.get(1).and_then(|s| s.trim().parse::<usize>().ok());
                let ctrl_refs = parts.get(2).map(|s| parse_ref_list(s)).unwrap_or_default();
                let ctrl_pts: Vec<Vec3> = ctrl_refs
                    .into_iter()
                    .filter_map(|id| self.cartesian_point(id))
                    .collect();
                let mut pts = if let (Some(deg), Some(mults_s), Some(knots_s)) =
                    (deg, parts.get(6), parts.get(7))
                {
                    if deg >= 2 {
                        let mults = parse_usize_list(mults_s);
                        let knots = parse_f64_list(knots_s);
                        let segs = (ctrl_pts.len() * 4).clamp(16, 48);
                        eval_bspline_curve_step(deg, &mults, &knots, &ctrl_pts, None, segs)
                            .unwrap_or(ctrl_pts)
                    } else {
                        ctrl_pts
                    }
                } else {
                    ctrl_pts
                };
                if !curve_sense {
                    pts.reverse();
                }
                if pts.len() >= 2 { pts } else { vec![start, end] }
            }
            "COMPLEX" => {
                let recs = parse_complex_records(&cent.args);
                if let Some(curve_args) = recs.get("B_SPLINE_CURVE") {
                    let cparts = split_top_level(curve_args);
                    let deg = cparts.first().and_then(|s| s.trim().parse::<usize>().ok());
                    let ctrl_refs = cparts.get(1).map(|s| parse_ref_list(s)).unwrap_or_default();
                    let ctrl_pts: Vec<Vec3> = ctrl_refs
                        .into_iter()
                        .filter_map(|id| self.cartesian_point(id))
                        .collect();
                    let weights = recs
                        .get("RATIONAL_B_SPLINE_CURVE")
                        .and_then(|wargs| split_top_level(wargs).first().copied())
                        .map(parse_f64_list);
                    let mut pts = if let (Some(deg), Some(kargs)) =
                        (deg, recs.get("B_SPLINE_CURVE_WITH_KNOTS"))
                    {
                        if deg >= 2 {
                            let kparts = split_top_level(kargs);
                            let mults = kparts.first().map(|s| parse_usize_list(s)).unwrap_or_default();
                            let knots = kparts.get(1).map(|s| parse_f64_list(s)).unwrap_or_default();
                            let segs = (ctrl_pts.len() * 4).clamp(16, 48);
                            eval_bspline_curve_step(
                                deg,
                                &mults,
                                &knots,
                                &ctrl_pts,
                                weights.as_deref(),
                                segs,
                            )
                            .unwrap_or(ctrl_pts)
                        } else {
                            ctrl_pts
                        }
                    } else {
                        ctrl_pts
                    };
                    if !curve_sense {
                        pts.reverse();
                    }
                    if pts.len() >= 2 { pts } else { vec![start, end] }
                } else {
                    vec![start, end]
                }
            }
            _ => vec![start, end],
        }
    }

    fn surface_kind_name(&self, surf_id: usize) -> String {
        let Some(ent) = self.entities.get(&surf_id) else {
            return "Unknown".into();
        };
        if ent.kind == "COMPLEX" && ent.args.contains("B_SPLINE_SURFACE") {
            return "BSplineSurface".into();
        }
        match ent.kind.as_str() {
            "PLANE" => "Plane".into(),
            "CYLINDRICAL_SURFACE" => "Cylinder".into(),
            "CONICAL_SURFACE" => "Cone".into(),
            "SPHERICAL_SURFACE" => "Sphere".into(),
            "TOROIDAL_SURFACE" => "Torus".into(),
            "B_SPLINE_SURFACE_WITH_KNOTS" => "BSplineSurface".into(),
            other => other.to_string(),
        }
    }

    fn curve_kind_name(&self, cid: usize) -> String {
        let Some(ent) = self.resolve_curve_entity(cid) else {
            return "Unknown".into();
        };
        if ent.kind == "COMPLEX" && ent.args.contains("B_SPLINE_CURVE") {
            return "BSpline".into();
        }
        match ent.kind.as_str() {
            "LINE" => "Line".into(),
            "CIRCLE" => "Circle".into(),
            "ELLIPSE" => "Ellipse".into(),
            "B_SPLINE_CURVE_WITH_KNOTS" => "BSpline".into(),
            other => other.to_string(),
        }
    }

    fn parse_analytic_surface(&self, id: usize) -> Option<AnalyticSurface> {
        let ent = self.entities.get(&id)?;
        let parts = split_top_level(&ent.args);
        match ent.kind.as_str() {
            "PLANE" => {
                let (origin, normal, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                Some(AnalyticSurface::Plane {
                    origin,
                    normal,
                    ref_dir,
                })
            }
            "CYLINDRICAL_SURFACE" => {
                let (origin, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    ref_dir,
                    radius,
                })
            }
            "CONICAL_SURFACE" => {
                let (origin, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let base_radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                let semi_angle = parts.get(3)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Cone {
                    origin,
                    axis,
                    ref_dir,
                    base_radius,
                    semi_angle,
                })
            }
            "SPHERICAL_SURFACE" => {
                let (center, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                })
            }
            "TOROIDAL_SURFACE" => {
                let (center, axis, ref_dir) = self.axis2(parse_ref(parts.get(1)?)?)?;
                let major_radius = parts.get(2)?.trim().parse::<f64>().ok()?;
                let minor_radius = parts.get(3)?.trim().parse::<f64>().ok()?;
                Some(AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                })
            }
            _ => None,
        }
    }

    fn parse_nurbs_surface(&self, id: usize) -> Option<NurbsSurface> {
        let ent = self.entities.get(&id)?;
        if ent.kind == "COMPLEX" {
            let recs = parse_complex_records(&ent.args);
            let surf_args = recs.get("B_SPLINE_SURFACE")?;
            let knot_args = recs.get("B_SPLINE_SURFACE_WITH_KNOTS")?;
            let sp = split_top_level(surf_args);
            let kp = split_top_level(knot_args);
            if sp.len() < 3 || kp.len() < 4 {
                return None;
            }
            let deg_u = sp[0].trim().parse::<usize>().ok()?;
            let deg_v = sp[1].trim().parse::<usize>().ok()?;
            let rows = parse_nested_ref_lists(sp[2]);
            let mut ctrl_pts = Vec::with_capacity(rows.len());
            for row in rows {
                let pts: Vec<Vec3> = row
                    .into_iter()
                    .filter_map(|pid| self.cartesian_point(pid))
                    .collect();
                if pts.is_empty() {
                    return None;
                }
                ctrl_pts.push(pts);
            }
            let mults_u = parse_usize_list(kp[0]);
            let mults_v = parse_usize_list(kp[1]);
            let knots_u = parse_f64_list(kp[2]);
            let knots_v = parse_f64_list(kp[3]);
            let weights = recs
                .get("RATIONAL_B_SPLINE_SURFACE")
                .and_then(|wargs| split_top_level(wargs).first().copied())
                .map(parse_nested_f64_lists);
            return NurbsSurface::from_step_knots(
                deg_u, deg_v, &mults_u, &knots_u, &mults_v, &knots_v, ctrl_pts, weights,
            )
            .ok();
        }
        if ent.kind != "B_SPLINE_SURFACE_WITH_KNOTS" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        if parts.len() < 12 {
            return None;
        }
        let deg_u = parts[1].trim().parse::<usize>().ok()?;
        let deg_v = parts[2].trim().parse::<usize>().ok()?;
        let rows = parse_nested_ref_lists(parts[3]);
        let mut ctrl_pts = Vec::with_capacity(rows.len());
        for row in rows {
            let pts: Vec<Vec3> = row
                .into_iter()
                .filter_map(|pid| self.cartesian_point(pid))
                .collect();
            if pts.is_empty() {
                return None;
            }
            ctrl_pts.push(pts);
        }
        let mults_u = parse_usize_list(parts[8]);
        let mults_v = parse_usize_list(parts[9]);
        let knots_u = parse_f64_list(parts[10]);
        let knots_v = parse_f64_list(parts[11]);
        NurbsSurface::from_step_knots(
            deg_u, deg_v, &mults_u, &knots_u, &mults_v, &knots_v, ctrl_pts, None,
        )
        .ok()
    }

    /// Parse `SURFACE_OF_LINEAR_EXTRUSION(name, #swept_curve, #vector)` and return its unit
    /// extrusion direction.
    fn parse_linear_extrusion_dir(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "SURFACE_OF_LINEAR_EXTRUSION" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let vec_id = parse_ref(parts.get(2)?)?;
        let vent = self.entities.get(&vec_id)?;
        if vent.kind == "VECTOR" {
            let vparts = split_top_level(&vent.args);
            let dir_id = parse_ref(vparts.get(1)?)?;
            let dir = self.direction(dir_id)?;
            let mag = vparts
                .get(2)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(1.0);
            Some(if mag < 0.0 { -dir } else { dir })
        } else if vent.kind == "DIRECTION" {
            self.direction(vec_id)
        } else {
            None
        }
    }

    fn cartesian_point(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "CARTESIAN_POINT" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let coords = parse_f64_list(parts.get(1)?);
        if coords.len() >= 3 {
            Some(Vec3::new(coords[0], coords[1], coords[2]))
        } else {
            None
        }
    }

    fn direction(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "DIRECTION" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let coords = parse_f64_list(parts.get(1)?);
        if coords.len() >= 3 {
            let v = Vec3::new(coords[0], coords[1], coords[2]);
            (v.len_sq() > 1e-24).then(|| v.normalized())
        } else {
            None
        }
    }

    fn vertex_point(&self, id: usize) -> Option<Vec3> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "VERTEX_POINT" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        self.cartesian_point(parse_ref(parts.get(1)?)?)
    }

    fn axis2(&self, id: usize) -> Option<(Vec3, Vec3, Vec3)> {
        let ent = self.entities.get(&id)?;
        if ent.kind != "AXIS2_PLACEMENT_3D" {
            return None;
        }
        let parts = split_top_level(&ent.args);
        let origin = self.cartesian_point(parse_ref(parts.get(1)?)?)?;
        let z = parts
            .get(2)
            .and_then(|s| parse_ref(s))
            .and_then(|d| self.direction(d))
            .unwrap_or(Vec3::Z);
        let x_raw = parts
            .get(3)
            .and_then(|s| parse_ref(s))
            .and_then(|d| self.direction(d))
            .unwrap_or_else(|| if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y });
        let ortho = x_raw - z * x_raw.dot(z);
        let x = if ortho.len_sq() > 1e-20 {
            ortho.normalized()
        } else {
            let fb = if z.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            z.cross(fb).normalized()
        };
        Some((origin, z, x))
    }
}

/// Split a cyclic edge loop along non-crossing seam edge pairs (the same `EDGE_CURVE` traversed
/// once forward and once in reverse, as OCCT writes for periodic cylinder/cone/sphere faces) into
/// its constituent closed boundary rim loops. Crossing seam pairs (e.g. a full torus `[+u,+v,-u,-v]`)
/// are left intact so both parametric directions remain represented.
fn split_seam_edge_loop(edges: Vec<(usize, bool)>) -> Vec<Vec<(usize, bool)>> {
    if edges.len() < 2 {
        return if edges.is_empty() {
            Vec::new()
        } else {
            vec![edges]
        };
    }
    for i in 0..edges.len() {
        for j in (i + 1)..edges.len() {
            if edges[i].0 == edges[j].0 && edges[i].1 != edges[j].1 {
                let inside = &edges[i + 1..j];
                let crosses = inside.iter().any(|&(ec, ss)| {
                    edges[..i]
                        .iter()
                        .chain(&edges[j + 1..])
                        .any(|&(oec, oss)| oec == ec && oss != ss)
                });
                if crosses {
                    continue;
                }
                let sub_a = inside.to_vec();
                let mut sub_b = Vec::with_capacity(edges.len() - (j - i) - 1);
                sub_b.extend_from_slice(&edges[j + 1..]);
                sub_b.extend_from_slice(&edges[..i]);
                let mut out = split_seam_edge_loop(sub_a);
                out.extend(split_seam_edge_loop(sub_b));
                return out;
            }
        }
    }
    vec![edges]
}

fn sample_conic_arc(
    frame: &ConicFrame,
    start: Vec3,
    end: Vec3,
    same_sense: bool,
    segs: usize,
) -> Vec<Vec3> {
    let ConicFrame {
        center,
        x_ax,
        y_ax,
        ra,
        rb,
    } = *frame;
    let ang = |p: Vec3| -> f64 {
        let d = p - center;
        (d.dot(y_ax) / rb.max(1e-12)).atan2(d.dot(x_ax) / ra.max(1e-12))
    };
    let a0 = ang(start);
    let closed = (start - end).len() <= 1e-6 * ra.max(rb).max(1.0);
    let sweep = if closed {
        if same_sense {
            std::f64::consts::TAU
        } else {
            -std::f64::consts::TAU
        }
    } else {
        let mut da = ang(end) - a0;
        if same_sense {
            while da <= 0.0 {
                da += std::f64::consts::TAU;
            }
        } else {
            while da >= 0.0 {
                da -= std::f64::consts::TAU;
            }
        }
        da
    };
    let steps = ((sweep.abs() / std::f64::consts::TAU * segs as f64).ceil() as usize).clamp(4, 64);
    (0..=steps)
        .map(|i| {
            let a = a0 + sweep * (i as f64 / steps as f64);
            let (sa, ca) = a.sin_cos();
            center + x_ax * (ra * ca) + y_ax * (rb * sa)
        })
        .collect()
}

/// Tessellate a B-spline / NURBS face trimmed to its STEP boundary `loops`, keeping exact
/// boundary edge vertices so the patch welds cleanly to adjacent faces with zero T-junctions.
fn tessellate_nurbs_face(
    mesh: &mut PolyMesh,
    nurbs: &NurbsSurface,
    loops: &[(Vec<Vec3>, bool)],
    same_sense: bool,
    mat_id: u16,
    op_id: u32,
) -> Result<()> {
    if loops.is_empty() {
        let patch = nurbs.tessellate(NurbsTessOptions {
            u_segs: 16,
            v_segs: 16,
            op_id,
        })?;
        let v_off = mesh.verts.len();
        mesh.verts.extend_from_slice(&patch.verts);
        for f in patch.faces {
            let mut verts: SmallVec<[usize; 4]> =
                f.verts.into_iter().map(|v| v + v_off).collect();
            if !same_sense {
                verts.reverse();
            }
            let idx = mesh.add_face(verts, op_id, Some("nurbs"));
            mesh.faces[idx].mat_id = mat_id;
        }
        return Ok(());
    }

    // Project boundary loops into (u, v) parameter space while keeping exact 3D loop positions.
    type UvLoop = (Vec<(f64, f64)>, Vec<Vec3>, bool);
    let mut uv_loops: Vec<UvLoop> = Vec::with_capacity(loops.len());
    for (pts, is_outer) in loops {
        let uvs: Vec<(f64, f64)> = pts.iter().map(|&p| nurbs.project_uv(p)).collect();
        uv_loops.push((uvs, pts.clone(), *is_outer));
    }

    let outer_idx = uv_loops
        .iter()
        .position(|(_, _, is_out)| *is_out)
        .unwrap_or_else(|| {
            uv_loops
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    signed_area_2d(&a.0)
                        .abs()
                        .total_cmp(&signed_area_2d(&b.0).abs())
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

    let mut outer_uv = uv_loops[outer_idx].0.clone();
    let mut outer_3d = uv_loops[outer_idx].1.clone();
    let orig_outer_uv_area = signed_area_2d(&outer_uv);
    if orig_outer_uv_area < 0.0 {
        outer_uv.reverse();
        outer_3d.reverse();
    }

    // Build local 2D/3D vertex arrays: indices 0..n_boundary are locked boundary vertices.
    let mut all_uv: Vec<(f64, f64)> = Vec::new();
    let mut all_vid: Vec<usize> = Vec::new();
    let mut boundary_edges: HashMap<(usize, usize), ()> = HashMap::new();

    let mut add_ring_verts = |uvs: &[(f64, f64)], pts3d: &[Vec3]| -> Vec<usize> {
        let mut local_ids = Vec::with_capacity(uvs.len());
        for (&uv, &p) in uvs.iter().zip(pts3d.iter()) {
            let lid = all_uv.len();
            all_uv.push(uv);
            all_vid.push(mesh.add_vert(p));
            local_ids.push(lid);
        }
        for i in 0..local_ids.len() {
            let a = local_ids[i];
            let b = local_ids[(i + 1) % local_ids.len()];
            boundary_edges.insert(if a < b { (a, b) } else { (b, a) }, ());
        }
        local_ids
    };

    let mut stitched_uv = outer_uv.clone();
    let mut stitched_lid = add_ring_verts(&outer_uv, &outer_3d);

    if uv_loops.len() > 1 {
        let mut holes: Vec<HoleLoop2D> = Vec::new();
        for (li, (uvs, pts3d, _)) in uv_loops.iter().enumerate() {
            if li == outer_idx {
                continue;
            }
            let mut h_uv = uvs.clone();
            let mut h_3d = pts3d.clone();
            if signed_area_2d(&h_uv) > 0.0 {
                h_uv.reverse();
                h_3d.reverse();
            }
            let h_lid = add_ring_verts(&h_uv, &h_3d);
            holes.push((h_uv, h_lid));
        }
        (stitched_uv, stitched_lid) = stitch_holes_into_polygon(stitched_uv, stitched_lid, holes);
    }

    let mut tris = ear_clip_simple(&stitched_uv, &stitched_lid);
    if tris.is_empty() {
        return Ok(());
    }

    // Refine interior of the trimmed (u, v) triangulation by inserting grid samples strictly
    // inside existing triangles (never splitting boundary edges -> zero T-junctions).
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(u, v) in &outer_uv {
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    const INTERIOR_SEGS: usize = 12;
    let is_flat_bilinear = nurbs.degree_u == 1 && nurbs.degree_v == 1;
    if !is_flat_bilinear && u_max - u_min > 1e-9 && v_max - v_min > 1e-9 {
        let mut candidates = Vec::with_capacity((INTERIOR_SEGS - 1) * (INTERIOR_SEGS - 1));
        for i in 1..INTERIOR_SEGS {
            let u = u_min + (u_max - u_min) * (i as f64 / INTERIOR_SEGS as f64);
            for j in 1..INTERIOR_SEGS {
                let v = v_min + (v_max - v_min) * (j as f64 / INTERIOR_SEGS as f64);
                candidates.push((u, v));
            }
        }
        for (u, v) in candidates {
            let mut hit = None;
            for (ti, &[a, b, c]) in tris.iter().enumerate() {
                let (pa, pb, pc) = (all_uv[a], all_uv[b], all_uv[c]);
                let area2 = cross2d(pa, pb, pc);
                if area2 <= 1e-12 {
                    continue;
                }
                let l0 = cross2d(pb, pc, (u, v)) / area2;
                let l1 = cross2d(pc, pa, (u, v)) / area2;
                let l2 = cross2d(pa, pb, (u, v)) / area2;
                if l0 > 1e-3 && l1 > 1e-3 && l2 > 1e-3 {
                    hit = Some(ti);
                    break;
                }
            }
            if let Some(ti) = hit {
                let p3 = nurbs.eval_point(u, v);
                if !p3.is_finite() {
                    continue;
                }
                let lid = all_uv.len();
                all_uv.push((u, v));
                all_vid.push(mesh.add_vert(p3));
                let [a, b, c] = tris[ti];
                tris[ti] = [a, b, lid];
                tris.push([b, c, lid]);
                tris.push([c, a, lid]);
            }
        }
        // Lawson Delaunay edge-flip passes on non-boundary interior edges for well-shaped triangles.
        // Use BTreeMap for deterministic edge visitation order across runs (#867).
        for _ in 0..24 {
            let mut edge_map: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
            for (ti, &tri) in tris.iter().enumerate() {
                for k in 0..3 {
                    let u = tri[k];
                    let v = tri[(k + 1) % 3];
                    let opp = tri[(k + 2) % 3];
                    let key = if u < v { (u, v) } else { (v, u) };
                    edge_map.entry(key).or_default().push((ti, opp));
                }
            }
            let mut flipped_any = false;
            let mut touched = vec![false; tris.len()];
            for ((u, v), inc) in edge_map {
                if inc.len() != 2 || boundary_edges.contains_key(&(u, v)) {
                    continue;
                }
                let (t0, d0) = inc[0];
                let (t1, d1) = inc[1];
                if touched[t0] || touched[t1] {
                    continue;
                }
                let (pu, pv, p0, p1) = (all_uv[u], all_uv[v], all_uv[d0], all_uv[d1]);
                // Keep CCW orientation on the two triangles: find which triangle has (u, v) vs (v, u).
                let t0_has_uv = (0..3).any(|k| tris[t0][k] == u && tris[t0][(k + 1) % 3] == v);
                let (a, b, c, d) = if t0_has_uv {
                    (u, v, d0, d1)
                } else {
                    (v, u, d0, d1)
                };
                let (pa, pb, pc, pd) = (all_uv[a], all_uv[b], all_uv[c], all_uv[d]);
                // Ensure quadrilateral (a, d, b, c) is strictly convex before considering a flip.
                if cross2d(pc, pa, pd) <= 1e-12 || cross2d(pd, pb, pc) <= 1e-12 {
                    continue;
                }
                // Delaunay incircle test: flip if d lies strictly inside circumcircle of (a, b, c).
                let incircle = {
                    let ax = pa.0 - pd.0;
                    let ay = pa.1 - pd.1;
                    let bx = pb.0 - pd.0;
                    let by = pb.1 - pd.1;
                    let cx = pc.0 - pd.0;
                    let cy = pc.1 - pd.1;
                    (ax * ax + ay * ay) * (bx * cy - cx * by)
                        - (bx * bx + by * by) * (ax * cy - cx * ay)
                        + (cx * cx + cy * cy) * (ax * by - bx * ay)
                };
                let _ = (pu, pv, p0, p1);
                if incircle > 1e-12 {
                    tris[t0] = [a, d, c];
                    tris[t1] = [d, b, c];
                    touched[t0] = true;
                    touched[t1] = true;
                    flipped_any = true;
                }
            }
            if !flipped_any {
                break;
            }
        }
    }

    // Preserve the exact STEP `EDGE_LOOP` boundary winding so shared edges cancel with adjacent
    // faces regardless of the NURBS patch's (u, v) handedness.
    let flip = orig_outer_uv_area < 0.0;

    for [a, b, c] in tris {
        let verts = if flip {
            SmallVec::from_slice(&[all_vid[a], all_vid[c], all_vid[b]])
        } else {
            SmallVec::from_slice(&[all_vid[a], all_vid[b], all_vid[c]])
        };
        let fi = mesh.add_face(verts, op_id, Some("nurbs"));
        mesh.faces[fi].mat_id = mat_id;
    }
    Ok(())
}

fn tessellate_planar_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    normal: Vec3,
    loops: &[(Vec<Vec3>, bool)],
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
) {
    if loops.is_empty() {
        return;
    }
    let u = {
        let fb = if normal.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        normal.cross(fb).normalized()
    };
    let v = normal.cross(u).normalized();
    let proj = |p: Vec3| ((p - origin).dot(u), (p - origin).dot(v));

    let outer_idx = loops
        .iter()
        .position(|&(_, is_out)| is_out)
        .unwrap_or_else(|| {
            loops
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    let aa = signed_area_2d(&a.0.iter().map(|&p| proj(p)).collect::<Vec<_>>()).abs();
                    let ab = signed_area_2d(&b.0.iter().map(|&p| proj(p)).collect::<Vec<_>>()).abs();
                    aa.total_cmp(&ab)
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });
    let mut outer_2d: Vec<(f64, f64)> = loops[outer_idx].0.iter().map(|&p| proj(p)).collect();
    let mut outer_3d = loops[outer_idx].0.clone();
    if signed_area_2d(&outer_2d) < 0.0 {
        outer_2d.reverse();
        outer_3d.reverse();
    }
    let outer_vids: Vec<usize> = outer_3d.iter().map(|&p| mesh.add_vert(p)).collect();

    if loops.len() == 1 {
        for tri in ear_clip_simple(&outer_2d, &outer_vids) {
            let fi = mesh.add_face(SmallVec::from_slice(&tri), op_id, Some("step_plane"));
            mesh.faces[fi].surface = Some(sr);
            mesh.faces[fi].mat_id = mat_id;
        }
        return;
    }

    let mut holes: Vec<HoleLoop2D> = Vec::new();
    for (li, (pts, _)) in loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        let mut h2: Vec<(f64, f64)> = pts.iter().map(|&p| proj(p)).collect();
        let mut h3 = pts.clone();
        if signed_area_2d(&h2) > 0.0 {
            h2.reverse();
            h3.reverse();
        }
        let hv: Vec<usize> = h3.iter().map(|&p| mesh.add_vert(p)).collect();
        holes.push((h2, hv));
    }
    let (stitched_2d, stitched_v) = stitch_holes_into_polygon(outer_2d, outer_vids, holes);

    for tri in ear_clip_simple(&stitched_2d, &stitched_v) {
        let fi = mesh.add_face(SmallVec::from_slice(&tri), op_id, Some("step_plane"));
        mesh.faces[fi].surface = Some(sr);
        mesh.faces[fi].mat_id = mat_id;
    }
}

/// Returns true if the ray from `v` toward `q` lies strictly on the material side (left side)
/// of the polygon corner `vp -> v -> vn` (valid for both CCW outer rings and CW hole rings).
fn in_left_material_cone(
    vp: (f64, f64),
    v: (f64, f64),
    vn: (f64, f64),
    q: (f64, f64),
) -> bool {
    let eps = 1e-11;
    let turn = cross2d(vp, v, vn);
    let c_in = cross2d(vp, v, q);
    let c_out = cross2d(v, vn, q);
    if turn >= -eps {
        c_in > eps && c_out > eps
    } else {
        c_in > eps || c_out > eps
    }
}

fn point_on_open_segment_2d(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> bool {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-22 {
        return false;
    }
    let cross = (p.0 - a.0) * dy - (p.1 - a.1) * dx;
    if cross * cross > 1e-18 * len2 {
        return false;
    }
    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2;
    t > 1e-9 && t < 1.0 - 1e-9
}

fn segments_block_bridge_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let near = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).abs() <= 1e-9 && (p.1 - q.1).abs() <= 1e-9;
    // Incident edges sharing an endpoint with the bridge are checked via the local cone,
    // except if the other endpoint lies strictly on the open bridge segment.
    if near(a, c) || near(b, c) {
        return point_on_open_segment_2d(a, b, d);
    }
    if near(a, d) || near(b, d) {
        return point_on_open_segment_2d(a, b, c);
    }
    let eps = 1e-11;
    let c1 = cross2d(a, b, c);
    let c2 = cross2d(a, b, d);
    let c3 = cross2d(c, d, a);
    let c4 = cross2d(c, d, b);
    if ((c1 > eps && c2 < -eps) || (c1 < -eps && c2 > eps))
        && ((c3 > eps && c4 < -eps) || (c3 < -eps && c4 > eps))
    {
        return true;
    }
    point_on_open_segment_2d(a, b, c)
        || point_on_open_segment_2d(a, b, d)
        || point_on_open_segment_2d(c, d, a)
        || point_on_open_segment_2d(c, d, b)
}

fn bridge_is_mutually_visible(
    stitched: &[(f64, f64)],
    o_idx: usize,
    hole: &[(f64, f64)],
    h_idx: usize,
    remaining_holes: &[HoleLoop2D],
) -> bool {
    let a = hole[h_idx];
    let b = stitched[o_idx];
    if (b.0 - a.0).hypot(b.1 - a.1) <= 1e-10 {
        return false;
    }
    let hn = hole.len();
    let hp_prev = hole[(h_idx + hn - 1) % hn];
    let hp_next = hole[(h_idx + 1) % hn];
    if !in_left_material_cone(hp_prev, a, hp_next, b) {
        return false;
    }
    let sn = stitched.len();
    let sp_prev = stitched[(o_idx + sn - 1) % sn];
    let sp_next = stitched[(o_idx + 1) % sn];
    if !in_left_material_cone(sp_prev, b, sp_next, a) {
        return false;
    }
    for i in 0..sn {
        let j = (i + 1) % sn;
        if segments_block_bridge_2d(a, b, stitched[i], stitched[j]) {
            return false;
        }
    }
    for i in 0..hn {
        let j = (i + 1) % hn;
        if segments_block_bridge_2d(a, b, hole[i], hole[j]) {
            return false;
        }
    }
    for (rh, _) in remaining_holes {
        let rn = rh.len();
        for i in 0..rn {
            let j = (i + 1) % rn;
            if segments_block_bridge_2d(a, b, rh[i], rh[j]) {
                return false;
            }
        }
    }
    true
}

/// Eberly visibility candidate for connecting the rightmost vertex `hp` of a hole to the CCW
/// outer polygon `stitched` via a horizontal `+X` ray without crossing any boundary edge (#874).
fn eberly_bridge_candidate(stitched: &[(f64, f64)], hp: (f64, f64)) -> Option<usize> {
    let n = stitched.len();
    let mut best_ix = f64::INFINITY;
    let mut hit_edge: Option<(usize, usize)> = None;
    for i in 0..n {
        let j = (i + 1) % n;
        let p0 = stitched[i];
        let p1 = stitched[j];
        // For a CCW boundary, an edge crossing y = hp.1 with interior to the left has p0.1 <= hp.1 <= p1.1.
        if (p0.1 <= hp.1 && p1.1 >= hp.1) || (p1.1 <= hp.1 && p0.1 >= hp.1) {
            let dy = p1.1 - p0.1;
            let ix = if dy.abs() <= 1e-12 {
                if (p0.1 - hp.1).abs() > 1e-12 {
                    continue;
                }
                p0.0.min(p1.0)
            } else {
                p0.0 + (hp.1 - p0.1) * (p1.0 - p0.0) / dy
            };
            if ix >= hp.0 - 1e-10 && ix < best_ix {
                best_ix = ix;
                hit_edge = Some((i, j));
            }
        }
    }
    let (ei, ej) = hit_edge?;
    let p0 = stitched[ei];
    let p1 = stitched[ej];
    let hit_pt = (best_ix, hp.1);
    if (p0.0 - hit_pt.0).hypot(p0.1 - hit_pt.1) <= 1e-9 {
        return Some(ei);
    }
    if (p1.0 - hit_pt.0).hypot(p1.1 - hit_pt.1) <= 1e-9 {
        return Some(ej);
    }
    let p_idx = if p0.0 >= p1.0 { ei } else { ej };
    let p_pt = stitched[p_idx];

    // Check whether any reflex vertex of `stitched` lies inside triangle (hp, hit_pt, p_pt).
    let tri_sign = cross2d(hp, hit_pt, p_pt);
    let mut best_reflex: Option<(usize, f64, f64)> = None;
    for k in 0..n {
        if k == p_idx {
            continue;
        }
        let prev = stitched[(k + n - 1) % n];
        let curr = stitched[k];
        let next = stitched[(k + 1) % n];
        if cross2d(prev, curr, next) >= 1e-11 {
            continue; // convex vertex
        }
        let in_tri = if tri_sign >= 0.0 {
            cross2d(hp, hit_pt, curr) >= -1e-10
                && cross2d(hit_pt, p_pt, curr) >= -1e-10
                && cross2d(p_pt, hp, curr) >= -1e-10
        } else {
            cross2d(hp, hit_pt, curr) <= 1e-10
                && cross2d(hit_pt, p_pt, curr) <= 1e-10
                && cross2d(p_pt, hp, curr) <= 1e-10
        };
        if in_tri {
            let dx = curr.0 - hp.0;
            let dy = curr.1 - hp.1;
            let dist = dx.hypot(dy);
            if dist <= 1e-10 {
                continue;
            }
            let ang = dy.abs().atan2(dx);
            let better = best_reflex.is_none_or(|(_, ba, bd)| {
                ang < ba - 1e-10 || ((ang - ba).abs() <= 1e-10 && dist < bd)
            });
            if better {
                best_reflex = Some((k, ang, dist));
            }
        }
    }
    Some(best_reflex.map_or(p_idx, |(k, _, _)| k))
}

/// Stitch CW hole loops into a CCW outer polygon using visibility-verified bridges so bridges
/// never intersect the hole or any other boundary loop (#874).
fn stitch_holes_into_polygon(
    mut stitched_2d: Vec<(f64, f64)>,
    mut stitched_v: Vec<usize>,
    mut holes: Vec<HoleLoop2D>,
) -> (Vec<(f64, f64)>, Vec<usize>) {
    holes.sort_by(|a, b| {
        let ma = a.0.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let mb = b.0.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        mb.total_cmp(&ma)
    });

    for h_idx in 0..holes.len() {
        let (ref h2, ref hv) = holes[h_idx];
        let remaining = &holes[h_idx + 1..];
        let Some((mut h_start, _)) = h2
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
        else {
            continue;
        };
        let hp = h2[h_start];

        let mut chosen_oi = eberly_bridge_candidate(&stitched_2d, hp)
            .filter(|&oi| bridge_is_mutually_visible(&stitched_2d, oi, h2, h_start, remaining));

        if chosen_oi.is_none() {
            let mut order: Vec<usize> = (0..stitched_2d.len()).collect();
            order.sort_by(|&a, &b| {
                let pa = stitched_2d[a];
                let pb = stitched_2d[b];
                let a_right = pa.0 >= hp.0 - 1e-9;
                let b_right = pb.0 >= hp.0 - 1e-9;
                b_right
                    .cmp(&a_right)
                    .then_with(|| {
                        let da = (pa.0 - hp.0).hypot(pa.1 - hp.1);
                        let db = (pb.0 - hp.0).hypot(pb.1 - hp.1);
                        da.total_cmp(&db)
                    })
            });
            chosen_oi = order
                .into_iter()
                .find(|&oi| bridge_is_mutually_visible(&stitched_2d, oi, h2, h_start, remaining));
        }

        if chosen_oi.is_none() {
            let mut best: Option<(usize, usize, f64)> = None;
            for hi in 0..h2.len() {
                for oi in 0..stitched_2d.len() {
                    let d = (stitched_2d[oi].0 - h2[hi].0).hypot(stitched_2d[oi].1 - h2[hi].1);
                    if best.is_some_and(|(_, _, bd)| d >= bd) {
                        continue;
                    }
                    if bridge_is_mutually_visible(&stitched_2d, oi, h2, hi, remaining) {
                        best = Some((hi, oi, d));
                    }
                }
            }
            if let Some((hi, oi, _)) = best {
                h_start = hi;
                chosen_oi = Some(oi);
            }
        }

        let best_oi = chosen_oi.unwrap_or_else(|| {
            stitched_2d
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    let da = (a.1 .0 - hp.0).hypot(a.1 .1 - hp.1);
                    let db = (b.1 .0 - hp.0).hypot(b.1 .1 - hp.1);
                    da.total_cmp(&db)
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

        let mut next_2d = Vec::with_capacity(stitched_2d.len() + h2.len() + 2);
        let mut next_v = Vec::with_capacity(stitched_v.len() + hv.len() + 2);
        next_2d.extend_from_slice(&stitched_2d[..=best_oi]);
        next_v.extend_from_slice(&stitched_v[..=best_oi]);
        for k in 0..=h2.len() {
            let idx = (h_start + k) % h2.len();
            next_2d.push(h2[idx]);
            next_v.push(hv[idx]);
        }
        next_2d.push(stitched_2d[best_oi]);
        next_v.push(stitched_v[best_oi]);
        next_2d.extend_from_slice(&stitched_2d[best_oi + 1..]);
        next_v.extend_from_slice(&stitched_v[best_oi + 1..]);
        stitched_2d = next_2d;
        stitched_v = next_v;
    }

    (stitched_2d, stitched_v)
}

/// Tessellate a `SURFACE_OF_LINEAR_EXTRUSION` face directly from its sampled STEP boundary loops
/// so shared curve samples weld watertightly to adjacent end caps and side walls (#878).
fn tessellate_linear_extrusion_face(
    mesh: &mut PolyMesh,
    dir: Vec3,
    loops: &[(Vec<Vec3>, bool)],
    mat_id: u16,
    op_id: u32,
) {
    let ax = dir.normalized();
    if ax.len_sq() < 0.5 || loops.is_empty() {
        return;
    }
    let proj_perp = |p: Vec3| p - ax * p.dot(ax);

    let emit_face = |mesh: &mut PolyMesh, indices: &[usize]| {
        if indices.len() < 3 {
            return;
        }
        let fi = mesh.add_face(SmallVec::from_slice(indices), op_id, Some("step_extrude"));
        mesh.faces[fi].mat_id = mat_id;
    };

    // Case 1: Closed extruded profile (2 loops at distinct extrusion stations, e.g. seam-split loop).
    if let [(a, _), (b, _)] = loops {
        if a.len() >= 3 && b.len() >= 3 {
            // Keep `a` in original STEP loop order; reverse `b` so both traverse the cross-section
            // in the same direction, then align `b_rev[0]` to `a[0]` in the perpendicular plane.
            let mut b_rev = b.clone();
            b_rev.reverse();
            let a0_perp = proj_perp(a[0]);
            if let Some((start_b, _)) = b_rev.iter().enumerate().min_by(|(_, p), (_, q)| {
                (proj_perp(**p) - a0_perp)
                    .len_sq()
                    .total_cmp(&(proj_perp(**q) - a0_perp).len_sq())
            }) {
                b_rev.rotate_left(start_b);
            }
            let va: Vec<usize> = a.iter().map(|&p| mesh.add_vert(p)).collect();
            let vb: Vec<usize> = b_rev.iter().map(|&p| mesh.add_vert(p)).collect();
            let sa = closed_transverse_arc_params(a, ax);
            let sb = closed_transverse_arc_params(&b_rev, ax);
            let (mut i, mut j) = (0usize, 0usize);
            let (na, nb) = (va.len(), vb.len());
            while i < na || j < nb {
                let pa = if i < na { sa[i + 1] } else { f64::INFINITY };
                let pb = if j < nb { sb[j + 1] } else { f64::INFINITY };
                let ai = va[i % na];
                let bj = vb[j % nb];
                if (pa - pb).abs() < 1e-4 && i < na && j < nb {
                    let ai1 = va[(i + 1) % na];
                    let bj1 = vb[(j + 1) % nb];
                    emit_face(mesh, &[ai, ai1, bj1, bj]);
                    i += 1;
                    j += 1;
                } else if pa < pb && i < na {
                    let ai1 = va[(i + 1) % na];
                    emit_face(mesh, &[ai, ai1, bj]);
                    i += 1;
                } else if j < nb {
                    let bj1 = vb[(j + 1) % nb];
                    emit_face(mesh, &[ai, bj1, bj]);
                    j += 1;
                } else {
                    break;
                }
            }
            return;
        }
    }

    // Case 2: Open extruded profile (1 loop consisting of 2 opposite profile chains joined by
    // 2 ruling edges parallel to `ax`, e.g. an extruded Bézier arc in #878).
    if let [(pts, _)] = loops {
        let n = pts.len();
        if n >= 4 {
            let is_ruling: Vec<bool> = (0..n)
                .map(|k| {
                    let d = pts[(k + 1) % n] - pts[k];
                    let len = d.len();
                    if len <= 1e-9 {
                        return false;
                    }
                    let dt = d.dot(ax).abs();
                    let d_perp = (d - ax * d.dot(ax)).len();
                    dt > 1e-7 && d_perp <= 1e-3 * len
                })
                .collect();

            // Find maximal contiguous runs of ruling edges.
            let mut ruling_runs: Vec<(usize, usize)> = Vec::new();
            let first_non_ruling = is_ruling.iter().position(|&r| !r);
            if let Some(base) = first_non_ruling {
                let mut offset = 0usize;
                while offset < n {
                    let idx = (base + offset) % n;
                    if is_ruling[idx] {
                        let start = idx;
                        let mut len = 0usize;
                        while offset < n && is_ruling[(base + offset) % n] {
                            len += 1;
                            offset += 1;
                        }
                        ruling_runs.push((start, len));
                    } else {
                        offset += 1;
                    }
                }
            }

            if ruling_runs.len() == 2 && ruling_runs[0].1 == 1 && ruling_runs[1].1 == 1 {
                let r0 = ruling_runs[0].0; // edge r0 -> (r0+1)%n
                let r1 = ruling_runs[1].0; // edge r1 -> (r1+1)%n
                let collect_chain = |start: usize, end: usize| -> Vec<Vec3> {
                    let mut out = Vec::new();
                    let mut cur = start;
                    loop {
                        out.push(pts[cur]);
                        if cur == end {
                            break;
                        }
                        cur = (cur + 1) % n;
                    }
                    out
                };
                // chain_a runs from (r1+1)%n -> ... -> r0 (exact loop order).
                // chain_b runs from (r0+1)%n -> ... -> r1 (exact loop order).
                let chain_a = collect_chain((r1 + 1) % n, r0);
                let mut chain_b = collect_chain((r0 + 1) % n, r1);
                chain_b.reverse(); // align chain_b[0] with chain_a[0] on ruling r1, end on r0.
                if chain_a.len() >= 2 && chain_b.len() >= 2 {
                    let va: Vec<usize> = chain_a.iter().map(|&p| mesh.add_vert(p)).collect();
                    let vb: Vec<usize> = chain_b.iter().map(|&p| mesh.add_vert(p)).collect();
                    let sa = open_transverse_arc_params(&chain_a, ax);
                    let sb = open_transverse_arc_params(&chain_b, ax);
                    let (mut i, mut j) = (0usize, 0usize);
                    let (na, nb) = (va.len() - 1, vb.len() - 1);
                    while i < na || j < nb {
                        let pa = if i < na { sa[i + 1] } else { f64::INFINITY };
                        let pb = if j < nb { sb[j + 1] } else { f64::INFINITY };
                        if (pa - pb).abs() < 1e-4 && i < na && j < nb {
                            emit_face(mesh, &[va[i], va[i + 1], vb[j + 1], vb[j]]);
                            i += 1;
                            j += 1;
                        } else if pa < pb && i < na {
                            emit_face(mesh, &[va[i], va[i + 1], vb[j]]);
                            i += 1;
                        } else if j < nb {
                            emit_face(mesh, &[va[i], vb[j + 1], vb[j]]);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    return;
                }
            }
        }
    }

    // Fallback: project loops into 2D (dominant transverse axis, extrusion axis) and ear-clip.
    let all_pts: Vec<Vec3> = loops.iter().flat_map(|(l, _)| l.iter().copied()).collect();
    if all_pts.len() < 3 {
        return;
    }
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();
    // Pick transverse projection direction with largest span.
    let span_u = all_pts
        .iter()
        .map(|p| p.dot(u))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), x| {
            (mn.min(x), mx.max(x))
        });
    let span_v = all_pts
        .iter()
        .map(|p| p.dot(v))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), x| {
            (mn.min(x), mx.max(x))
        });
    let s_ax = if (span_u.1 - span_u.0) >= (span_v.1 - span_v.0) {
        u
    } else {
        v
    };
    let proj = |p: Vec3| (p.dot(s_ax), p.dot(ax));
    let outer_idx = loops
        .iter()
        .position(|&(_, is_out)| is_out)
        .unwrap_or(0);
    let mut outer_2d: Vec<(f64, f64)> = loops[outer_idx].0.iter().map(|&p| proj(p)).collect();
    let mut outer_3d = loops[outer_idx].0.clone();
    let orig_area = signed_area_2d(&outer_2d);
    if orig_area < 0.0 {
        outer_2d.reverse();
        outer_3d.reverse();
    }
    let outer_vids: Vec<usize> = outer_3d.iter().map(|&p| mesh.add_vert(p)).collect();
    let mut holes: Vec<HoleLoop2D> = Vec::new();
    for (li, (pts, _)) in loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        let mut h2: Vec<(f64, f64)> = pts.iter().map(|&p| proj(p)).collect();
        let mut h3 = pts.clone();
        if signed_area_2d(&h2) > 0.0 {
            h2.reverse();
            h3.reverse();
        }
        let hv: Vec<usize> = h3.iter().map(|&p| mesh.add_vert(p)).collect();
        holes.push((h2, hv));
    }
    let (stitched_2d, stitched_v) = stitch_holes_into_polygon(outer_2d, outer_vids, holes);
    let flip = orig_area < 0.0;
    for [a, b, c] in ear_clip_simple(&stitched_2d, &stitched_v) {
        if flip {
            emit_face(mesh, &[a, c, b]);
        } else {
            emit_face(mesh, &[a, b, c]);
        }
    }
}

fn open_transverse_arc_params(pts: &[Vec3], ax: Vec3) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        let d = w[1] - w[0];
        let perp = (d - ax * d.dot(ax)).len();
        cum.push(cum.last().copied().unwrap_or(0.0) + perp);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total > 1e-12 {
        for s in &mut cum {
            *s /= total;
        }
    } else if pts.len() > 1 {
        let denom = (pts.len() - 1) as f64;
        for (i, s) in cum.iter_mut().enumerate() {
            *s = i as f64 / denom;
        }
    }
    cum
}

fn closed_transverse_arc_params(pts: &[Vec3], ax: Vec3) -> Vec<f64> {
    let n = pts.len();
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for i in 0..n {
        let d = pts[(i + 1) % n] - pts[i];
        let perp = (d - ax * d.dot(ax)).len();
        cum.push(cum.last().copied().unwrap_or(0.0) + perp);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total > 1e-12 {
        for s in &mut cum {
            *s /= total;
        }
    } else if n > 0 {
        let denom = n as f64;
        for (i, s) in cum.iter_mut().enumerate() {
            *s = i as f64 / denom;
        }
    }
    cum
}

// Measure around the axis, keeping the original samples so adjacent faces
// weld even when their local STEP frames and sampling densities differ.
fn ordered_rim(points: &[Vec3], origin: Vec3, axis: Vec3) -> Option<Vec<(f64, Vec3)>> {
    let u = axis
        .cross(if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y })
        .normalized();
    let v = axis.cross(u);
    let mut rim: Vec<_> = points
        .iter()
        .map(|&p| {
            let d = p - origin;
            (d.dot(v).atan2(d.dot(u)), p)
        })
        .collect();
    let start = rim
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))?
        .0;
    rim.rotate_left(start);
    if rim.len() < 3 {
        return None;
    }
    if rim[1].0 > rim.last()?.0 {
        rim[1..].reverse();
    }
    // Only bridge trims that wind once around the axis. An interior
    // cutout on a partial face is not a second rim.
    for i in 0..rim.len() {
        let next = if i + 1 == rim.len() {
            rim[0].0 + std::f64::consts::TAU
        } else {
            rim[i + 1].0
        };
        if !(next > rim[i].0 && next - rim[i].0 < std::f64::consts::PI) {
            return None;
        }
    }
    Some(rim)
}

fn rim_center(points: &[Vec3]) -> Vec3 {
    // Weight by edge length because spline control points can cluster.
    let mut sum = Vec3::ZERO;
    let mut length = 0.0;
    for (&a, &b) in points.iter().zip(points.iter().cycle().skip(1)) {
        let edge = (b - a).len();
        sum += (a + b) * (0.5 * edge);
        length += edge;
    }
    sum / length
}

struct StepBand {
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
    tag: &'static str,
}

impl StepBand {
    fn face(&self, mesh: &mut PolyMesh, indices: &[usize]) {
        let mut verts = SmallVec::<[usize; 4]>::from_slice(indices);
        if !self.sr.same_sense {
            verts.reverse();
        }
        let fi = mesh.add_face(verts, self.op_id, Some(self.tag));
        mesh.faces[fi].surface = Some(self.sr);
        mesh.faces[fi].mat_id = self.mat_id;
    }

    fn add_rim(mesh: &mut PolyMesh, rim: &[(f64, Vec3)]) -> Vec<(f64, usize)> {
        rim.iter().map(|&(a, p)| (a, mesh.add_vert(p))).collect()
    }

    // Walk the two rims in angular order. Advance both for a quad, or
    // just one for a triangle when the two edges were sampled differently.
    fn stitch(&self, mesh: &mut PolyMesh, lower: &[(f64, usize)], upper: &[(f64, usize)]) {
        let mut l = lower[lower.len() - 1].1;
        let mut h = upper[upper.len() - 1].1;
        let (mut i, mut j) = (0, 0);
        while i < lower.len() || j < upper.len() {
            let lo = lower.get(i).map_or(f64::INFINITY, |p| p.0);
            let hi = upper.get(j).map_or(f64::INFINITY, |p| p.0);
            if (lo - hi).abs() < 1e-7 {
                self.face(mesh, &[l, lower[i].1, upper[j].1, h]);
                l = lower[i].1;
                h = upper[j].1;
                i += 1;
                j += 1;
            } else if lo < hi {
                self.face(mesh, &[l, lower[i].1, h]);
                l = lower[i].1;
                i += 1;
            } else {
                self.face(mesh, &[l, upper[j].1, h]);
                h = upper[j].1;
                j += 1;
            }
        }
    }

    fn bridge(
        &self,
        mesh: &mut PolyMesh,
        loops: &[(Vec<Vec3>, bool)],
        origin: Vec3,
        axis: Vec3,
    ) -> Option<()> {
        let [(a, _), (b, _)] = loops else { return None };
        let dz = (rim_center(b) - rim_center(a)).dot(axis);
        if dz.abs() <= 1e-9 {
            return None;
        }
        let (bottom, top) = if dz > 0.0 { (a, b) } else { (b, a) };
        let lower = ordered_rim(bottom, origin, axis)?;
        let upper = ordered_rim(top, origin, axis)?;
        let lower = Self::add_rim(mesh, &lower);
        let upper = Self::add_rim(mesh, &upper);
        self.stitch(mesh, &lower, &upper);
        Some(())
    }
}

// Parameterize from inside the bore. A sphere-centered sweep can follow
// the short arc across an offset hole and discard most of the sphere.
fn sphere_zone(
    mesh: &mut PolyMesh,
    band: &StepBand,
    loops: &[(Vec<Vec3>, bool)],
    center: Vec3,
    radius: f64,
) -> Option<()> {
    let [(a, _), (b, _)] = loops else { return None };
    let (ca, cb) = (rim_center(a), rim_center(b));
    let axis = (cb - ca).normalized();
    let origin = (ca + cb) * 0.5;
    let offset = origin - center;
    let radius_sq_remaining = radius * radius - offset.len_sq();
    if radius_sq_remaining <= 0.0 || axis == Vec3::ZERO {
        return None;
    }
    let lower = ordered_rim(a, origin, axis)?;
    let upper = ordered_rim(b, origin, axis)?;
    if a.iter().any(|&p| (p - origin).dot(axis) >= 0.0)
        || b.iter().any(|&p| (p - origin).dot(axis) <= 0.0)
    {
        return None;
    }
    // Move each rim towards a common equator and intersect each ray
    // with the sphere. Keep the measured end rings exactly as supplied.
    let row = |mesh: &mut PolyMesh, rim: &[(f64, Vec3)], t: f64| -> Vec<_> {
        rim.iter()
            .map(|&(angle, p)| {
                let d = p - origin;
                let z = d.dot(axis);
                let radial = d - axis * z;
                let (sin, cos) = (z.atan2(radial.len()) * t).sin_cos();
                let ray = radial.normalized() * cos + axis * sin;
                let h = offset.dot(ray);
                (
                    angle,
                    mesh.add_vert(origin + ray * ((h * h + radius_sq_remaining).sqrt() - h)),
                )
            })
            .collect()
    };
    const STEPS: i32 = 6;
    let mut prev = StepBand::add_rim(mesh, &lower);
    for i in (1 - STEPS)..STEPS {
        let next = row(
            mesh,
            if i <= 0 { &lower } else { &upper },
            f64::from(i.abs()) / f64::from(STEPS),
        );
        band.stitch(mesh, &prev, &next);
        prev = next;
    }
    let upper = StepBand::add_rim(mesh, &upper);
    band.stitch(mesh, &prev, &upper);
    Some(())
}

type UvLoop3d = (Vec<(f64, f64)>, Vec<Vec3>, bool);
type RevolvedUvLoop = (Vec<(f64, f64)>, Vec<Vec3>, bool, f64);

struct TrimmedUvInput {
    all_uv: Vec<(f64, f64)>,
    all_vid: Vec<usize>,
    outer_uv: Vec<(f64, f64)>,
    outer_lid: Vec<usize>,
    holes: Vec<HoleLoop2D>,
    locked_edges: BTreeSet<(usize, usize)>,
    interior_candidates: Vec<(f64, f64)>,
    flip_winding: bool,
    sr: Option<SurfaceRef>,
    mat_id: u16,
    op_id: u32,
    tag: &'static str,
}

/// Shared trimmed 2D-UV triangulator with visibility-verified hole stitching, interior point
/// refinement (including interior non-locked diagonal splitting), and deterministic `BTreeMap`
/// Lawson Delaunay edge flips (#855). Boundary and seam edges in `locked_edges` are never split
/// or flipped, guaranteeing zero T-junctions against adjacent STEP faces.
fn triangulate_uv_trimmed(
    mesh: &mut PolyMesh,
    mut inp: TrimmedUvInput,
    eval_uv: impl Fn(f64, f64) -> Vec3,
) -> bool {
    let (stitched_uv, stitched_lid) = if inp.holes.is_empty() {
        (inp.outer_uv, inp.outer_lid)
    } else {
        stitch_holes_into_polygon(inp.outer_uv, inp.outer_lid, inp.holes)
    };
    let mut tris = ear_clip_simple(&stitched_uv, &stitched_lid);
    if tris.is_empty() {
        return false;
    }

    for (u, v) in inp.interior_candidates {
        let mut hit_interior = None;
        let mut hit_edge: Option<(usize, usize, usize)> = None;
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            let (pa, pb, pc) = (inp.all_uv[a], inp.all_uv[b], inp.all_uv[c]);
            let area2 = cross2d(pa, pb, pc);
            if area2 <= 1e-12 {
                continue;
            }
            let l0 = cross2d(pb, pc, (u, v)) / area2;
            let l1 = cross2d(pc, pa, (u, v)) / area2;
            let l2 = cross2d(pa, pb, (u, v)) / area2;
            if l0 > 1e-3 && l1 > 1e-3 && l2 > 1e-3 {
                hit_interior = Some(ti);
                break;
            }
            if l0 >= -1e-6 && l1 >= -1e-6 && l2 >= -1e-6 {
                let edge_pair = if l0 <= 1e-3 && l1 > 1e-3 && l2 > 1e-3 {
                    Some((b, c))
                } else if l1 <= 1e-3 && l0 > 1e-3 && l2 > 1e-3 {
                    Some((c, a))
                } else if l2 <= 1e-3 && l0 > 1e-3 && l1 > 1e-3 {
                    Some((a, b))
                } else {
                    None
                };
                if let Some((eu, ev)) = edge_pair {
                    let key = if eu < ev { (eu, ev) } else { (ev, eu) };
                    if !inp.locked_edges.contains(&key) {
                        hit_edge = Some((ti, eu, ev));
                    }
                }
            }
        }
        if let Some(ti) = hit_interior {
            let p3 = eval_uv(u, v);
            if !p3.is_finite() {
                continue;
            }
            let lid = inp.all_uv.len();
            inp.all_uv.push((u, v));
            inp.all_vid.push(mesh.add_vert(p3));
            let [a, b, c] = tris[ti];
            tris[ti] = [a, b, lid];
            tris.push([b, c, lid]);
            tris.push([c, a, lid]);
        } else if let Some((t0, eu, ev)) = hit_edge {
            let opp = tris.iter().enumerate().find_map(|(tj, &tri)| {
                if tj == t0 {
                    return None;
                }
                for k in 0..3 {
                    if tri[k] == ev && tri[(k + 1) % 3] == eu {
                        return Some((tj, tri[(k + 2) % 3]));
                    }
                }
                None
            });
            if let Some((t1, d1)) = opp {
                let d0 = tris[t0].iter().copied().find(|&w| w != eu && w != ev);
                if let Some(d0) = d0 {
                    let p3 = eval_uv(u, v);
                    if !p3.is_finite() {
                        continue;
                    }
                    let lid = inp.all_uv.len();
                    inp.all_uv.push((u, v));
                    inp.all_vid.push(mesh.add_vert(p3));
                    tris[t0] = [eu, lid, d0];
                    tris.push([lid, ev, d0]);
                    tris[t1] = [ev, lid, d1];
                    tris.push([lid, eu, d1]);
                }
            }
        }
    }

    // Deterministic Lawson Delaunay edge flips on non-locked interior edges.
    for _ in 0..24 {
        let mut edge_map: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (ti, &tri) in tris.iter().enumerate() {
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let opp = tri[(k + 2) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                edge_map.entry(key).or_default().push((ti, opp));
            }
        }
        let mut flipped_any = false;
        let mut touched = vec![false; tris.len()];
        for ((u, v), inc) in edge_map {
            if inc.len() != 2 || inp.locked_edges.contains(&(u, v)) {
                continue;
            }
            let (t0, d0) = inc[0];
            let (t1, d1) = inc[1];
            if touched[t0] || touched[t1] {
                continue;
            }
            let t0_has_uv = (0..3).any(|k| tris[t0][k] == u && tris[t0][(k + 1) % 3] == v);
            let (a, b, c, d) = if t0_has_uv {
                (u, v, d0, d1)
            } else {
                (v, u, d0, d1)
            };
            let (pa, pb, pc, pd) = (inp.all_uv[a], inp.all_uv[b], inp.all_uv[c], inp.all_uv[d]);
            if cross2d(pc, pa, pd) <= 1e-12 || cross2d(pd, pb, pc) <= 1e-12 {
                continue;
            }
            let incircle = {
                let ax = pa.0 - pd.0;
                let ay = pa.1 - pd.1;
                let bx = pb.0 - pd.0;
                let by = pb.1 - pd.1;
                let cx = pc.0 - pd.0;
                let cy = pc.1 - pd.1;
                (ax * ax + ay * ay) * (bx * cy - cx * by)
                    - (bx * bx + by * by) * (ax * cy - cx * ay)
                    + (cx * cx + cy * cy) * (ax * by - bx * ay)
            };
            if incircle > 1e-12 {
                tris[t0] = [a, d, c];
                tris[t1] = [d, b, c];
                touched[t0] = true;
                touched[t1] = true;
                flipped_any = true;
            }
        }
        if !flipped_any {
            break;
        }
    }

    let mut emitted = false;
    for [a, b, c] in tris {
        let (va, vb, vc) = (inp.all_vid[a], inp.all_vid[b], inp.all_vid[c]);
        if va == vb || vb == vc || vc == va {
            continue;
        }
        let verts = if inp.flip_winding {
            SmallVec::from_slice(&[va, vc, vb])
        } else {
            SmallVec::from_slice(&[va, vb, vc])
        };
        let fi = mesh.add_face(verts, inp.op_id, Some(inp.tag));
        mesh.faces[fi].surface = inp.sr;
        mesh.faces[fi].mat_id = inp.mat_id;
        emitted = true;
    }
    emitted
}

/// Unwrap a 3D loop continuously in polar angle around `(origin, ax, u, v)`.
/// Returns `(angles, zs, net_winding)`.
fn unwrap_revolved_loop(
    pts: &[Vec3],
    origin: Vec3,
    ax: Vec3,
    u: Vec3,
    v: Vec3,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mut angles = Vec::with_capacity(pts.len());
    let mut zs = Vec::with_capacity(pts.len());
    let raw_ang = |p: Vec3| -> (f64, f64) {
        let d = p - origin;
        let z = d.dot(ax);
        let a = d.dot(v).atan2(d.dot(u));
        (a, z)
    };
    let wrap_delta = |mut da: f64| -> f64 {
        while da > std::f64::consts::PI {
            da -= std::f64::consts::TAU;
        }
        while da <= -std::f64::consts::PI {
            da += std::f64::consts::TAU;
        }
        da
    };
    let (a0, z0) = raw_ang(pts[0]);
    angles.push(a0);
    zs.push(z0);
    let mut cur = a0;
    let mut prev_raw = a0;
    for &p in &pts[1..] {
        let (ra, z) = raw_ang(p);
        cur += wrap_delta(ra - prev_raw);
        prev_raw = ra;
        angles.push(cur);
        zs.push(z);
    }
    let close_cur = cur + wrap_delta(a0 - prev_raw);
    let net_winding = close_cur - a0;
    Some((angles, zs, net_winding))
}

/// Find the widest free angular gap `(gap_start, gap_len)` on `[0, TAU)` disjoint from `forbidden`
/// intervals (each `(start, end)` with `start < end` and `end - start < TAU`).
fn widest_angular_gap(forbidden: &[(f64, f64)]) -> Option<(f64, f64)> {
    let tau = std::f64::consts::TAU;
    let mut segs: Vec<(f64, f64)> = Vec::new();
    for &(lo, hi) in forbidden {
        let span = hi - lo;
        if span >= tau - 1e-4 {
            return None;
        }
        let s = lo.rem_euclid(tau);
        let e = s + span;
        if e <= tau {
            segs.push((s, e));
        } else {
            segs.push((s, tau));
            segs.push((0.0, e - tau));
        }
    }
    if segs.is_empty() {
        return Some((0.0, tau));
    }
    segs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in segs {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1e-6 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut best: Option<(f64, f64)> = None;
    for i in 0..merged.len() {
        let g_start = merged[i].1;
        let g_end = if i + 1 < merged.len() {
            merged[i + 1].0
        } else {
            merged[0].0 + tau
        };
        let g_len = g_end - g_start;
        if g_len > 1e-3 && best.is_none_or(|(_, bl)| g_len > bl) {
            best = Some((g_start, g_len));
        }
    }
    best
}

/// General trimmed surface tessellator for cylinders and cones (#855):
/// handles 2 full rims + interior window/cross-hole loops (via seam-unwrapping with exact shared
/// 3D seam vertices) as well as partial cylinder/cone patches (non-ring loops).
/// Returns `false` if the trim configuration cannot be represented cleanly so the face is
/// reported in `skipped_faces` rather than emitting an untrimmed full surface.
fn tessellate_revolved_trimmed(
    mesh: &mut PolyMesh,
    origin: Vec3,
    ax: Vec3,
    r_scale: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: &StepBand,
    eval_az: impl Fn(f64, f64) -> Vec3,
) -> bool {
    if loops.is_empty() || !r_scale.is_finite() || r_scale <= 1e-9 {
        return false;
    }
    let tau = std::f64::consts::TAU;
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();

    let mut rims: Vec<usize> = Vec::new();
    let mut non_rims: Vec<(usize, Vec<f64>, Vec<f64>)> = Vec::new();
    for (li, (pts, _)) in loops.iter().enumerate() {
        let Some((angs, zs, winding)) = unwrap_revolved_loop(pts, origin, ax, u, v) else {
            return false;
        };
        if winding.abs() > std::f64::consts::PI && ordered_rim(pts, origin, ax).is_some() {
            rims.push(li);
        } else if winding.abs() < 0.25 {
            non_rims.push((li, angs, zs));
        } else {
            return false;
        }
    }

    // Case 1: Two full-revolution rims + 1 or more interior hole loops (window, cross-hole, etc.).
    if rims.len() == 2 && !non_rims.is_empty() {
        let (ra, rb) = (&loops[rims[0]].0, &loops[rims[1]].0);
        let dz = (rim_center(rb) - rim_center(ra)).dot(ax);
        if dz.abs() <= 1e-9 {
            return false;
        }
        let (bot_pts, top_pts) = if dz > 0.0 { (ra, rb) } else { (rb, ra) };
        let Some(mut lower) = ordered_rim(bot_pts, origin, ax) else {
            return false;
        };
        let Some(mut upper) = ordered_rim(top_pts, origin, ax) else {
            return false;
        };
        for item in &mut lower {
            let d = item.1 - origin;
            item.0 = d.dot(v).atan2(d.dot(u));
        }
        for item in &mut upper {
            let d = item.1 - origin;
            item.0 = d.dot(v).atan2(d.dot(u));
        }
        let normalize_ordered = |rim: &mut Vec<(f64, Vec3)>| -> bool {
            let Some(start) = rim
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
                .map(|(i, _)| i)
            else {
                return false;
            };
            rim.rotate_left(start);
            if rim.len() < 3 {
                return false;
            }
            if rim[1].0 > rim[rim.len() - 1].0 {
                rim[1..].reverse();
            }
            true
        };
        if !normalize_ordered(&mut lower) || !normalize_ordered(&mut upper) {
            return false;
        }

        let mut forbidden: Vec<(f64, f64)> = Vec::with_capacity(non_rims.len());
        let mut hole_ranges: Vec<(f64, f64)> = Vec::with_capacity(non_rims.len());
        for (_, angs, _) in &non_rims {
            let a_min = angs.iter().copied().fold(f64::INFINITY, f64::min);
            let a_max = angs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if a_max - a_min >= tau - 1e-3 {
                return false;
            }
            hole_ranges.push((a_min, a_max));
            forbidden.push((a_min - 1e-3, a_max + 1e-3));
        }
        let Some((gap_start, gap_len)) = widest_angular_gap(&forbidden) else {
            return false;
        };
        let theta_cut = (gap_start + 0.5 * gap_len).rem_euclid(tau);
        let in_gap = |a: f64| -> bool {
            let mut x = a.rem_euclid(tau);
            if x < gap_start {
                x += tau;
            }
            x > gap_start + 1e-4 && x < gap_start + gap_len - 1e-4
        };
        let ang_dist = |a: f64, b: f64| -> f64 {
            let mut d = (a - b).rem_euclid(tau);
            if d > std::f64::consts::PI {
                d = tau - d;
            }
            d
        };
        let pick_seam_idx = |rim: &[(f64, Vec3)]| -> Option<usize> {
            rim.iter()
                .enumerate()
                .filter(|(_, (a, _))| in_gap(*a))
                .min_by(|(_, (a, _)), (_, (b, _))| {
                    ang_dist(*a, theta_cut).total_cmp(&ang_dist(*b, theta_cut))
                })
                .or_else(|| {
                    rim.iter().enumerate().min_by(|(_, (a, _)), (_, (b, _))| {
                        ang_dist(*a, theta_cut).total_cmp(&ang_dist(*b, theta_cut))
                    })
                })
                .map(|(i, _)| i)
        };
        let Some(b_idx) = pick_seam_idx(&lower) else {
            return false;
        };
        let Some(t_idx) = pick_seam_idx(&upper) else {
            return false;
        };

        lower.rotate_left(b_idx);
        upper.rotate_left(t_idx);
        let a_b0 = lower[0].0;
        for k in 1..lower.len() {
            while lower[k].0 < lower[k - 1].0 - 1e-9 {
                lower[k].0 += tau;
            }
        }
        while upper[0].0 - a_b0 > std::f64::consts::PI {
            upper[0].0 -= tau;
        }
        while upper[0].0 - a_b0 < -std::f64::consts::PI {
            upper[0].0 += tau;
        }
        let a_t0 = upper[0].0;
        for k in 1..upper.len() {
            while upper[k].0 < upper[k - 1].0 - 1e-9 {
                upper[k].0 += tau;
            }
        }

        let lower_vids: Vec<usize> = lower.iter().map(|&(_, p)| mesh.add_vert(p)).collect();
        let upper_vids: Vec<usize> = upper.iter().map(|&(_, p)| mesh.add_vert(p)).collect();
        let z_b0 = (lower[0].1 - origin).dot(ax);
        let z_t0 = (upper[0].1 - origin).dot(ax);

        const SEAM_SEGS: usize = 6;
        let mut seam_mid: Vec<(f64, f64, usize)> = Vec::with_capacity(SEAM_SEGS - 1);
        for s in 1..SEAM_SEGS {
            let frac = s as f64 / SEAM_SEGS as f64;
            let a_s = a_b0 + (a_t0 - a_b0) * frac;
            let z_s = z_b0 + (z_t0 - z_b0) * frac;
            let p_s = eval_az(a_s, z_s);
            seam_mid.push((a_s, z_s, mesh.add_vert(p_s)));
        }

        let mut all_uv: Vec<(f64, f64)> = Vec::new();
        let mut all_vid: Vec<usize> = Vec::new();
        let mut locked_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut push_outer = |a: f64, z: f64, vid: usize| -> usize {
            let lid = all_uv.len();
            all_uv.push((r_scale * a, z));
            all_vid.push(vid);
            lid
        };

        let mut outer_lid: Vec<usize> = Vec::new();
        for (k, &(a, p)) in lower.iter().enumerate() {
            outer_lid.push(push_outer(a, (p - origin).dot(ax), lower_vids[k]));
        }
        outer_lid.push(push_outer(a_b0 + tau, z_b0, lower_vids[0]));
        for &(a_s, z_s, svid) in &seam_mid {
            outer_lid.push(push_outer(a_s + tau, z_s, svid));
        }
        outer_lid.push(push_outer(a_t0 + tau, z_t0, upper_vids[0]));
        for k in (1..upper.len()).rev() {
            let (a, p) = upper[k];
            outer_lid.push(push_outer(a, (p - origin).dot(ax), upper_vids[k]));
        }
        outer_lid.push(push_outer(a_t0, z_t0, upper_vids[0]));
        for &(a_s, z_s, svid) in seam_mid.iter().rev() {
            outer_lid.push(push_outer(a_s, z_s, svid));
        }

        let outer_uv: Vec<(f64, f64)> = outer_lid.iter().map(|&lid| all_uv[lid]).collect();
        for i in 0..outer_lid.len() {
            let a = outer_lid[i];
            let b = outer_lid[(i + 1) % outer_lid.len()];
            locked_edges.insert(if a < b { (a, b) } else { (b, a) });
        }

        let seam_left_max = a_b0.max(a_t0);
        let seam_right_min = a_b0.min(a_t0) + tau;
        let mut holes: Vec<HoleLoop2D> = Vec::with_capacity(non_rims.len());
        for ((li, angs, zs), (a_min, a_max)) in non_rims.iter().zip(hole_ranges.iter()) {
            let mid = 0.5 * (a_min + a_max);
            let target_mid = 0.5 * (seam_left_max + seam_right_min);
            let k_shift = ((target_mid - mid) / tau).round();
            let shift = k_shift * tau;
            let shifted_min = a_min + shift;
            let shifted_max = a_max + shift;
            if shifted_min <= seam_left_max + 1e-5 || shifted_max >= seam_right_min - 1e-5 {
                return false;
            }
            let pts = &loops[*li].0;
            let mut h_uv: Vec<(f64, f64)> = angs
                .iter()
                .zip(zs.iter())
                .map(|(&a, &z)| (r_scale * (a + shift), z))
                .collect();
            let mut h_pts = pts.clone();
            if signed_area_2d(&h_uv) > 0.0 {
                h_uv.reverse();
                h_pts.reverse();
            }
            let mut h_lid = Vec::with_capacity(h_uv.len());
            for (&uv, &p) in h_uv.iter().zip(h_pts.iter()) {
                let lid = all_uv.len();
                all_uv.push(uv);
                all_vid.push(mesh.add_vert(p));
                h_lid.push(lid);
            }
            for i in 0..h_lid.len() {
                let a = h_lid[i];
                let b = h_lid[(i + 1) % h_lid.len()];
                locked_edges.insert(if a < b { (a, b) } else { (b, a) });
            }
            holes.push((h_uv, h_lid));
        }

        let (mut s_min, mut s_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(s, z) in &outer_uv {
            s_min = s_min.min(s);
            s_max = s_max.max(s);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        let mut interior_candidates = Vec::new();
        const U_GRID: usize = 20;
        const V_GRID: usize = 8;
        for i in 1..U_GRID {
            let s = s_min + (s_max - s_min) * (i as f64 / U_GRID as f64);
            for j in 1..V_GRID {
                let z = z_min + (z_max - z_min) * (j as f64 / V_GRID as f64);
                interior_candidates.push((s, z));
            }
        }

        return triangulate_uv_trimmed(
            mesh,
            TrimmedUvInput {
                all_uv,
                all_vid,
                outer_uv,
                outer_lid,
                holes,
                locked_edges,
                interior_candidates,
                flip_winding: !band.sr.same_sense,
                sr: Some(band.sr),
                mat_id: band.mat_id,
                op_id: band.op_id,
                tag: band.tag,
            },
            |s, z| eval_az(s / r_scale, z),
        );
    }

    // Case 2: Non-ring patch loops (partial cylinder/cone face, or window touching a rim).
    if rims.is_empty() && !non_rims.is_empty() {
        let mut uv_loops: Vec<RevolvedUvLoop> = Vec::with_capacity(non_rims.len());
        for (li, angs, zs) in &non_rims {
            let mean_a = angs.iter().sum::<f64>() / angs.len() as f64;
            let uvs: Vec<(f64, f64)> = angs
                .iter()
                .zip(zs.iter())
                .map(|(&a, &z)| (r_scale * a, z))
                .collect();
            uv_loops.push((uvs, loops[*li].0.clone(), loops[*li].1, mean_a));
        }
        let outer_idx = uv_loops
            .iter()
            .position(|(_, _, is_out, _)| *is_out)
            .unwrap_or_else(|| {
                uv_loops
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| {
                        signed_area_2d(&a.0)
                            .abs()
                            .total_cmp(&signed_area_2d(&b.0).abs())
                    })
                    .map_or(0, |(i, _)| i)
            });
        let ref_a = uv_loops[outer_idx].3;
        for (li, (uvs, _, _, mean_a)) in uv_loops.iter_mut().enumerate() {
            if li == outer_idx {
                continue;
            }
            let k_shift = ((ref_a - *mean_a) / tau).round();
            if k_shift != 0.0 {
                let ds = r_scale * k_shift * tau;
                for uv in uvs.iter_mut() {
                    uv.0 += ds;
                }
            }
        }
        let mut outer_uv = uv_loops[outer_idx].0.clone();
        let mut outer_3d = uv_loops[outer_idx].1.clone();
        let orig_area = signed_area_2d(&outer_uv);
        if orig_area.abs() <= 1e-12 {
            return false;
        }
        if orig_area < 0.0 {
            outer_uv.reverse();
            outer_3d.reverse();
        }
        let mut all_uv = Vec::new();
        let mut all_vid = Vec::new();
        let mut locked_edges = BTreeSet::new();
        let mut add_ring = |uvs: &[(f64, f64)], pts: &[Vec3]| -> Vec<usize> {
            let mut lids = Vec::with_capacity(uvs.len());
            for (&uv, &p) in uvs.iter().zip(pts.iter()) {
                let lid = all_uv.len();
                all_uv.push(uv);
                all_vid.push(mesh.add_vert(p));
                lids.push(lid);
            }
            for i in 0..lids.len() {
                let a = lids[i];
                let b = lids[(i + 1) % lids.len()];
                locked_edges.insert(if a < b { (a, b) } else { (b, a) });
            }
            lids
        };
        let outer_lid = add_ring(&outer_uv, &outer_3d);
        let mut holes = Vec::new();
        for (li, (uvs, pts, _, _)) in uv_loops.iter().enumerate() {
            if li == outer_idx {
                continue;
            }
            let mut h_uv = uvs.clone();
            let mut h_3d = pts.clone();
            if signed_area_2d(&h_uv) > 0.0 {
                h_uv.reverse();
                h_3d.reverse();
            }
            let h_lid = add_ring(&h_uv, &h_3d);
            holes.push((h_uv, h_lid));
        }
        let (mut s_min, mut s_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(s, z) in &outer_uv {
            s_min = s_min.min(s);
            s_max = s_max.max(s);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        let mut interior_candidates = Vec::new();
        let u_steps = (((s_max - s_min) / (r_scale * tau) * 24.0).ceil() as usize).clamp(4, 24);
        let v_steps = 8usize;
        for i in 1..u_steps {
            let s = s_min + (s_max - s_min) * (i as f64 / u_steps as f64);
            for j in 1..v_steps {
                let z = z_min + (z_max - z_min) * (j as f64 / v_steps as f64);
                interior_candidates.push((s, z));
            }
        }
        return triangulate_uv_trimmed(
            mesh,
            TrimmedUvInput {
                all_uv,
                all_vid,
                outer_uv,
                outer_lid,
                holes,
                locked_edges,
                interior_candidates,
                flip_winding: orig_area < 0.0,
                sr: Some(band.sr),
                mat_id: band.mat_id,
                op_id: band.op_id,
                tag: band.tag,
            },
            |s, z| eval_az(s / r_scale, z),
        );
    }

    false
}

fn tessellate_cylinder_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    axis: Vec3,
    radius: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    let ax = axis.normalized();
    if band.bridge(mesh, loops, origin, ax).is_some() {
        return;
    }
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();
    let _ = tessellate_revolved_trimmed(mesh, origin, ax, radius, loops, &band, |a, z| {
        let (sa, ca) = a.sin_cos();
        origin + ax * z + u * (radius * ca) + v * (radius * sa)
    });
}

fn tessellate_cone_face(
    mesh: &mut PolyMesh,
    origin: Vec3,
    axis: Vec3,
    base_radius: f64,
    semi_angle: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    let ax = axis.normalized();
    if band.bridge(mesh, loops, origin, ax).is_some() {
        return;
    }
    let all_pts: Vec<Vec3> = loops.iter().flat_map(|(l, _)| l.iter().copied()).collect();
    if all_pts.is_empty() {
        return;
    }
    let tan_a = semi_angle.tan();
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in &all_pts {
        let z = (p - origin).dot(ax);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    if z_max - z_min <= 1e-6 && tan_a.abs() > 1e-9 {
        let z_apex = -base_radius / tan_a;
        // A cone ends at a VERTEX_LOOP, which has no sampled edges.
        // Fan to its apex from the actual base rim, including its phase.
        if let [(base, _)] = loops {
            if let Some(mut rim) = ordered_rim(base, origin, ax) {
                if z_apex < z_min {
                    rim.reverse();
                }
                let tip = mesh.add_vert(origin + ax * z_apex);
                let start = mesh.verts.len();
                for &(_, p) in &rim {
                    mesh.add_vert(p);
                }
                for i in 0..rim.len() {
                    band.face(mesh, &[start + i, start + (i + 1) % rim.len(), tip]);
                }
                return;
            }
        }
    }
    let u = {
        let fb = if ax.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        ax.cross(fb).normalized()
    };
    let v = ax.cross(u).normalized();
    let avg_r = (base_radius + 0.5 * (z_min + z_max) * tan_a).abs().max(1e-3);
    let _ = tessellate_revolved_trimmed(mesh, origin, ax, avg_r, loops, &band, |a, z| {
        let r = (base_radius + z * tan_a).max(0.0);
        let (sa, ca) = a.sin_cos();
        origin + ax * z + u * (r * ca) + v * (r * sa)
    });
}

fn tessellate_sphere_face(
    mesh: &mut PolyMesh,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    radius: f64,
    loops: &[(Vec<Vec3>, bool)],
    band: StepBand,
) {
    if !radius.is_finite() || radius <= 1e-9 {
        return;
    }
    if loops.is_empty() {
        let z = axis.normalized();
        let x = (ref_dir - z * ref_dir.dot(z)).normalized();
        let y = z.cross(x).normalized();
        let u_segs = 24usize;
        let v_segs = 8usize;
        let mut rings = Vec::with_capacity(v_segs + 1);
        for j in 0..=v_segs {
            let phi = -std::f64::consts::FRAC_PI_2
                + std::f64::consts::PI * (j as f64 / v_segs as f64);
            let (sp, cp) = phi.sin_cos();
            let mut ring = Vec::with_capacity(u_segs);
            for i in 0..u_segs {
                let theta = std::f64::consts::TAU * (i as f64 / u_segs as f64);
                let (st, ct) = theta.sin_cos();
                let p = center + (x * (cp * ct) + y * (cp * st) + z * sp) * radius;
                ring.push(mesh.add_vert(p));
            }
            rings.push(ring);
        }
        for j in 0..v_segs {
            for i in 0..u_segs {
                let ni = (i + 1) % u_segs;
                band.face(
                    mesh,
                    &[rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]],
                );
            }
        }
        return;
    }
    if sphere_zone(mesh, &band, loops, center, radius).is_some() {
        return;
    }

    // Trimmed spherical cap / hemisphere / multi-arc spherical patch via conformal stereographic
    // projection from the antipodal pole `-pole` (#855). Keeps all exact STEP boundary vertices
    // so adjacent planar/cylindrical/conical faces weld with zero boundary edges.
    let outer_idx = loops.iter().position(|&(_, is_out)| is_out).unwrap_or(0);
    let outer_pts = &loops[outer_idx].0;
    if outer_pts.len() < 3 {
        return;
    }
    let c_vec = rim_center(outer_pts) - center;
    let mut area_vec = Vec3::ZERO;
    for i in 0..outer_pts.len() {
        let a = outer_pts[i] - center;
        let b = outer_pts[(i + 1) % outer_pts.len()] - center;
        area_vec += a.cross(b);
    }
    let c_dir = if c_vec.len() > 1e-5 * radius {
        c_vec.normalized()
    } else if area_vec.len() > 1e-12 {
        area_vec.normalized()
    } else {
        axis.normalized()
    };
    let raw_sweep = area_vec.dot(c_dir);
    let mut pole = if (raw_sweep >= 0.0) == band.sr.same_sense {
        c_dir
    } else {
        -c_dir
    };
    let min_dot = loops
        .iter()
        .flat_map(|(l, _)| l.iter())
        .map(|&p| (p - center).normalized().dot(pole))
        .fold(f64::INFINITY, f64::min);
    if min_dot <= -0.995 {
        let alt_min = loops
            .iter()
            .flat_map(|(l, _)| l.iter())
            .map(|&p| (p - center).normalized().dot(-pole))
            .fold(f64::INFINITY, f64::min);
        if alt_min > -0.995 {
            pole = -pole;
        } else {
            return;
        }
    }

    let u = {
        let fb = if pole.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        pole.cross(fb).normalized()
    };
    let v = pole.cross(u).normalized();
    let stereo = |p: Vec3| -> (f64, f64) {
        let d = (p - center).normalized();
        let denom = (1.0 + d.dot(pole)).max(1e-6);
        (d.dot(u) / denom, d.dot(v) / denom)
    };
    let inv_stereo = |x: f64, y: f64| -> Vec3 {
        let r2 = x * x + y * y;
        let inv = 1.0 / (1.0 + r2);
        center + (u * (2.0 * x * inv) + v * (2.0 * y * inv) + pole * ((1.0 - r2) * inv)) * radius
    };

    let mut uv_loops: Vec<UvLoop3d> = Vec::with_capacity(loops.len());
    for (pts, is_out) in loops {
        let uvs: Vec<(f64, f64)> = pts.iter().map(|&p| stereo(p)).collect();
        uv_loops.push((uvs, pts.clone(), *is_out));
    }
    let outer_idx = uv_loops
        .iter()
        .position(|(_, _, is_out)| *is_out)
        .unwrap_or_else(|| {
            uv_loops
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    signed_area_2d(&a.0)
                        .abs()
                        .total_cmp(&signed_area_2d(&b.0).abs())
                })
                .map_or(0, |(i, _)| i)
        });
    let mut outer_uv = uv_loops[outer_idx].0.clone();
    let mut outer_3d = uv_loops[outer_idx].1.clone();
    let orig_area = signed_area_2d(&outer_uv);
    if orig_area.abs() <= 1e-12 {
        return;
    }
    if orig_area < 0.0 {
        outer_uv.reverse();
        outer_3d.reverse();
    }

    let mut all_uv = Vec::new();
    let mut all_vid = Vec::new();
    let mut locked_edges = BTreeSet::new();
    let mut add_ring = |uvs: &[(f64, f64)], pts: &[Vec3]| -> Vec<usize> {
        let mut lids = Vec::with_capacity(uvs.len());
        for (&uv, &p) in uvs.iter().zip(pts.iter()) {
            let lid = all_uv.len();
            all_uv.push(uv);
            all_vid.push(mesh.add_vert(p));
            lids.push(lid);
        }
        for i in 0..lids.len() {
            let a = lids[i];
            let b = lids[(i + 1) % lids.len()];
            locked_edges.insert(if a < b { (a, b) } else { (b, a) });
        }
        lids
    };
    let outer_lid = add_ring(&outer_uv, &outer_3d);
    let mut holes = Vec::new();
    for (li, (uvs, pts, _)) in uv_loops.iter().enumerate() {
        if li == outer_idx {
            continue;
        }
        let mut h_uv = uvs.clone();
        let mut h_3d = pts.clone();
        if signed_area_2d(&h_uv) > 0.0 {
            h_uv.reverse();
            h_3d.reverse();
        }
        let h_lid = add_ring(&h_uv, &h_3d);
        holes.push((h_uv, h_lid));
    }

    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(sx, sy) in &outer_uv {
        u_min = u_min.min(sx);
        u_max = u_max.max(sx);
        v_min = v_min.min(sy);
        v_max = v_max.max(sy);
    }
    let mut interior_candidates = vec![(0.0, 0.0)];
    const GRID: usize = 10;
    for i in 1..GRID {
        let sx = u_min + (u_max - u_min) * (i as f64 / GRID as f64);
        for j in 1..GRID {
            let sy = v_min + (v_max - v_min) * (j as f64 / GRID as f64);
            if sx.hypot(sy) > 1e-3 {
                interior_candidates.push((sx, sy));
            }
        }
    }

    let _ = triangulate_uv_trimmed(
        mesh,
        TrimmedUvInput {
            all_uv,
            all_vid,
            outer_uv,
            outer_lid,
            holes,
            locked_edges,
            interior_candidates,
            flip_winding: orig_area < 0.0,
            sr: Some(band.sr),
            mat_id: band.mat_id,
            op_id: band.op_id,
            tag: band.tag,
        },
        inv_stereo,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "analytic STEP face tessellator takes surface frame, bounds, and target mesh metadata"
)]
fn tessellate_torus_face(
    mesh: &mut PolyMesh,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f64,
    minor_r: f64,
    same_sense: bool,
    loops: &[(Vec<Vec3>, bool)],
    sr: SurfaceRef,
    mat_id: u16,
    op_id: u32,
) {
    let z = axis.normalized();
    let x = (ref_dir - z * ref_dir.dot(z)).normalized();
    let y = z.cross(x).normalized();
    // A torus can be split around either circle. Wrapping every patch
    // all the way around the tube duplicates the inner and outer halves.
    let mut u_angles = Vec::new();
    let mut v_angles = Vec::new();
    for &p in loops.iter().flat_map(|(l, _)| l) {
        let d = p - center;
        let (dx, dy) = (d.dot(x), d.dot(y));
        u_angles.push(dy.atan2(dx));
        v_angles.push(d.dot(z).atan2(dx.hypot(dy) - major_r));
    }
    let (u_start, u_sweep, u_full) = angular_span(&u_angles);
    let (v_start, v_sweep, v_full) = angular_span(&v_angles);
    let u_segs = ((u_sweep / std::f64::consts::TAU * 24.0).round() as usize).clamp(4, 32);
    let v_segs = ((v_sweep / std::f64::consts::TAU * 16.0).round() as usize).clamp(4, 32);
    let u_cnt = if u_full { u_segs } else { u_segs + 1 };
    let v_cnt = if v_full { v_segs } else { v_segs + 1 };
    let mut rings = Vec::with_capacity(u_cnt);
    for i in 0..u_cnt {
        let u = u_start + u_sweep * (i as f64 / u_segs as f64);
        let (su, cu) = u.sin_cos();
        let rad = x * cu + y * su;
        let rc = center + rad * major_r;
        let mut ring = Vec::with_capacity(v_cnt);
        for j in 0..v_cnt {
            let v = v_start + v_sweep * (j as f64 / v_segs as f64);
            let (sv, cv) = v.sin_cos();
            ring.push(mesh.add_vert(rc + rad * (minor_r * cv) + z * (minor_r * sv)));
        }
        rings.push(ring);
    }
    for i in 0..u_segs {
        let ni = if u_full { (i + 1) % u_segs } else { i + 1 };
        for j in 0..v_segs {
            let nj = if v_full { (j + 1) % v_segs } else { j + 1 };
            let quad = if same_sense {
                SmallVec::from_slice(&[rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]])
            } else {
                SmallVec::from_slice(&[rings[i][j], rings[i][nj], rings[ni][nj], rings[ni][j]])
            };
            let fi = mesh.add_face(quad, op_id, Some("step_torus"));
            mesh.faces[fi].surface = Some(sr);
            mesh.faces[fi].mat_id = mat_id;
        }
    }
}

fn angular_span(angles: &[f64]) -> (f64, f64, bool) {
    if angles.len() < 2 {
        return (0.0, std::f64::consts::TAU, true);
    }
    let mut sorted = angles.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut max_gap = 0.0;
    let mut max_i = 0usize;
    for i in 0..sorted.len() {
        let gap = if i + 1 < sorted.len() {
            sorted[i + 1] - sorted[i]
        } else {
            std::f64::consts::TAU + sorted[0] - sorted[i]
        };
        if gap > max_gap {
            max_gap = gap;
            max_i = i;
        }
    }
    if max_gap < 0.7 {
        (0.0, std::f64::consts::TAU, true)
    } else {
        let start = sorted[(max_i + 1) % sorted.len()];
        let sweep = (std::f64::consts::TAU - max_gap).max(0.05);
        (start, sweep, false)
    }
}

fn signed_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn cross2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn ear_clip_simple(poly: &[(f64, f64)], vids: &[usize]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 16;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let (a, b, c) = (poly[ip], poly[ic], poly[inx]);
            if cross2d(a, b, c) <= 1e-11 {
                continue;
            }
            let any_in = rem.iter().any(|&k| {
                if k == ip || k == ic || k == inx {
                    return false;
                }
                let p = poly[k];
                if (p.0 - a.0).abs() < 1e-9 && (p.1 - a.1).abs() < 1e-9
                    || (p.0 - b.0).abs() < 1e-9 && (p.1 - b.1).abs() < 1e-9
                    || (p.0 - c.0).abs() < 1e-9 && (p.1 - c.1).abs() < 1e-9
                {
                    return false;
                }
                cross2d(a, b, p) >= -1e-10
                    && cross2d(b, c, p) >= -1e-10
                    && cross2d(c, a, p) >= -1e-10
            });
            if !any_in {
                if vids[ip] != vids[ic] && vids[ic] != vids[inx] && vids[inx] != vids[ip] {
                    tris.push([vids[ip], vids[ic], vids[inx]]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            let best_i = (0..m)
                .max_by(|&i, &j| {
                    let ai = cross2d(
                        poly[rem[(i + m - 1) % m]],
                        poly[rem[i]],
                        poly[rem[(i + 1) % m]],
                    );
                    let aj = cross2d(
                        poly[rem[(j + m - 1) % m]],
                        poly[rem[j]],
                        poly[rem[(j + 1) % m]],
                    );
                    ai.total_cmp(&aj)
                })
                .unwrap_or(0);
            let (ip, ic, inx) = (
                rem[(best_i + m - 1) % m],
                rem[best_i],
                rem[(best_i + 1) % m],
            );
            if vids[ip] != vids[ic] && vids[ic] != vids[inx] && vids[inx] != vids[ip] {
                tris.push([vids[ip], vids[ic], vids[inx]]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 {
        let (a, b, c) = (vids[rem[0]], vids[rem[1]], vids[rem[2]]);
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    tris
}

fn strip_step_comments(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        if ch == '\'' {
            in_str = !in_str;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn split_step_statements(data: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut in_str = false;
    for (i, ch) in data.char_indices() {
        if ch == '\'' {
            in_str = !in_str;
        } else if ch == ';' && !in_str {
            out.push(&data[start..i]);
            start = i + 1;
        }
    }
    out
}

fn split_top_level(args: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0;
    for (i, ch) in args.char_indices() {
        if ch == '\'' {
            in_str = !in_str;
        } else if !in_str {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(args[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    if start <= args.len() {
        let tail = args[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn extract_header_schema(s: &str) -> Option<String> {
    let idx = s.find("FILE_SCHEMA")?;
    let rest = &s[idx..];
    let q1 = rest.find('\'')?;
    let after = &rest[q1 + 1..];
    let q2 = after.find('\'')?;
    Some(after[..q2].to_string())
}

fn detect_step_unit(entities: &BTreeMap<usize, RawEntity>) -> Unit {
    for ent in entities.values() {
        let upper = ent.args.to_ascii_uppercase();
        if upper.contains("CONVERSION_BASED_UNIT") && upper.contains("'INCH'") {
            return Unit::Inch;
        }
        if upper.contains("CONVERSION_BASED_UNIT") && upper.contains("'FOOT'") {
            return Unit::Foot;
        }
        if upper.contains("LENGTH_UNIT") && upper.contains("SI_UNIT") {
            if upper.contains(".MILLI.") {
                return Unit::Millimeter;
            }
            if upper.contains(".CENTI.") {
                return Unit::Centimeter;
            }
            if upper.contains(".MICRO.") {
                return Unit::Micrometer;
            }
            return Unit::Meter;
        }
    }
    Unit::Meter
}

fn unquote_step(s: &str) -> String {
    let t = s.trim();
    t.strip_prefix('\'')
        .and_then(|x| x.strip_suffix('\''))
        .unwrap_or(t)
        .replace("''", "'")
}

fn parse_ref(s: &str) -> Option<usize> {
    s.trim().strip_prefix('#')?.parse::<usize>().ok()
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_uppercase().as_str() {
        ".T." => Some(true),
        ".F." => Some(false),
        _ => None,
    }
}

fn parse_ref_list(s: &str) -> Vec<usize> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner.split(',').filter_map(parse_ref).collect()
}

/// Stream-deduplicate a STEP `#id` reference list while preserving first-seen order,
/// preventing repeated references from amplifying work or memory (#911).
fn parse_unique_ref_list(s: &str) -> Vec<usize> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for id in inner.split(',').filter_map(parse_ref) {
        if seen.insert(id) {
            out.push(id);
        }
    }
    out
}

/// Split a STEP Part 21 `COMPLEX` entity body `( REC1(...) REC2(...) ... )` into a map of
/// uppercase record names to their inner argument strings.
fn parse_complex_records(args: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let trimmed = args.trim();
    let body = trimmed
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(trimmed);
    let bytes = body.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i == name_start {
            i += 1;
            continue;
        }
        let name = body[name_start..i].to_ascii_uppercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'(' {
            continue;
        }
        let open = i;
        i += 1;
        let mut depth = 1usize;
        let mut in_str = false;
        while i < bytes.len() && depth > 0 {
            match bytes[i] {
                b'\'' => in_str = !in_str,
                b'(' if !in_str => depth += 1,
                b')' if !in_str => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        let close = i.saturating_sub(1);
        if close > open {
            out.insert(name, body[open + 1..close].trim().to_string());
        }
    }
    out
}

fn parse_nested_f64_lists(s: &str) -> Vec<Vec<f64>> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    split_top_level(inner)
        .into_iter()
        .map(parse_f64_list)
        .collect()
}

fn parse_nested_ref_lists(s: &str) -> Vec<Vec<usize>> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    split_top_level(inner)
        .into_iter()
        .map(parse_ref_list)
        .collect()
}

fn parse_f64_list(s: &str) -> Vec<f64> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner
        .split(',')
        .filter_map(|x| x.trim().parse::<f64>().ok())
        .collect()
}

fn parse_usize_list(s: &str) -> Vec<usize> {
    let inner = s
        .trim()
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(s);
    inner
        .split(',')
        .filter_map(|x| x.trim().parse::<usize>().ok())
        .collect()
}

fn extract_all_refs(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(id) = s[start..end].parse::<usize>() {
                    out.push(id);
                }
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}
