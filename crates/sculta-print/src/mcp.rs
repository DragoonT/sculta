//! Opt-in JSON-RPC 2.0 stdio MCP server for `sculta-print` (`391` `o200k` tokens).

use crate::calibration::{resolve_bore_fit, BoreOrientation, FitCalibrationProfile};
use crate::dfm::{
    compute_checked_pose, CheckedPose, CompactDfmIssue, DfmCheckStatus, DfmOptions, DfmReport,
    PlacementMode, PrintStats,
};
use crate::export_3mf::Export3mfOptions;
use crate::gate::{verify_spec_on_mesh, SpecContract, SpecEvalContext, SpecReport};
use crate::orient::OrientCandidate;
use crate::profiles::{
    default_material_for_printer, get_material, get_printer, list_heat_inserts, list_materials,
    list_printers, MaterialProfile, PrinterProfile,
};
use crate::units::{UnitMode, UnitScale};
use crate::{
    load_input_or_inline_with_roots, parse_tech, LoadedInput, PrintError, DEFAULT_PRINTER_ID,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "print_check",
            "description": "Audit 3D printability (9 DFM checks) on .sculta/.stl/.obj/.glb or Sculta-Pipe script; optional heatmap PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "nozzle": { "type": "number" },
                    "placement": { "type": "string", "enum": ["auto", "fixed"] },
                    "spec": {},
                    "calibration": {},
                    "heatmap_out": { "type": "string" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "print_prep",
            "description": "Auto-orient part for minimal overhangs/islands and bed stability; optional oriented mesh or heatmap PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "out": { "type": "string" },
                    "heatmap_out": { "type": "string" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "print_export",
            "description": "Export mm-scaled Deflate .3mf (slicer configs + thumbnail), .step, .stl, .obj, or .glb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string" },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "unit": { "type": "string", "enum": ["auto", "m", "mm"] },
                    "scale": { "type": "number" },
                    "nozzle": { "type": "number" },
                    "placement": { "type": "string", "enum": ["fixed", "auto"] },
                    "orient": { "type": "boolean" }
                },
                "required": ["input", "out"]
            }
        },
        {
            "name": "print_profiles",
            "description": "List built-in FDM/MSLA/SLS printers, materials, and M2-M5 heat-set inserts (compact summary by default; pass printer/material or detail='full' for all fields).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tech": { "type": "string", "enum": ["fdm", "sla", "msla", "sls"] },
                    "printer": { "type": "string" },
                    "material": { "type": "string" },
                    "nozzle": { "type": "number" },
                    "calibration": {},
                    "fit": { "type": "object" },
                    "detail": { "type": "string", "enum": ["summary", "full"] }
                }
            }
        }
    ])
}

#[derive(Serialize)]
struct McpCheckOutput {
    printable: bool,
    printer_id: String,
    material_id: String,
    part_count: usize,
    checked_pose: CheckedPose,
    unit_scale: UnitScale,
    checks: BTreeMap<String, DfmCheckStatus>,
    issues: Vec<CompactDfmIssue>,
    stats: PrintStats,
    ams_swaps: usize,
    purge_grams: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_report: Option<SpecReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    heatmap_out: Option<String>,
}

impl McpCheckOutput {
    fn from_report(
        report: DfmReport,
        part_count: usize,
        unit_scale: UnitScale,
        heatmap_out: Option<String>,
        spec_report: Option<SpecReport>,
    ) -> Self {
        let ams_swaps = report.stats.ams_swap_count;
        let purge_grams = report.stats.purge_mass_g;
        let issues = report.issues.iter().map(CompactDfmIssue::from).collect();
        let printable = report.printable && spec_report.as_ref().is_none_or(|s| s.passed);
        Self {
            printable,
            printer_id: report.printer_id,
            material_id: report.material_id,
            part_count,
            checked_pose: report.checked_pose,
            unit_scale,
            checks: report.checks,
            issues,
            stats: report.stats,
            ams_swaps,
            purge_grams,
            spec_report,
            heatmap_out,
        }
    }
}

#[derive(Serialize)]
struct McpPrepOutput {
    rotated_from_input: bool,
    candidates_evaluated: usize,
    best: OrientCandidate,
    top_candidates: Vec<OrientCandidate>,
    report: McpCheckOutput,
    #[serde(skip_serializing_if = "Option::is_none")]
    out: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    heatmap_out: Option<String>,
}

#[derive(Serialize)]
struct McpExportOutput {
    ok: bool,
    out: String,
    format: String,
    output_unit: String,
    bytes: usize,
    printer_id: String,
    material_id: String,
    oriented: bool,
    checked_pose: CheckedPose,
    unit_scale: UnitScale,
    parts: usize,
    bbox_min_mm: [f64; 3],
    bbox_max_mm: [f64; 3],
    size_mm: [f64; 3],
}

fn opt_str_arg<'a>(args: &'a Value, keys: &[&str]) -> std::result::Result<Option<&'a str>, String> {
    for &k in keys {
        if let Some(v) = args.get(k) {
            if v.is_null() {
                continue;
            }
            let s = v
                .as_str()
                .ok_or_else(|| format!("'{k}' must be a string"))?;
            return Ok(Some(s));
        }
    }
    Ok(None)
}

fn opt_nonempty_str_arg<'a>(
    args: &'a Value,
    keys: &[&str],
    field_name: &str,
) -> std::result::Result<Option<&'a str>, String> {
    match opt_str_arg(args, keys)? {
        Some(s) if s.trim().is_empty() => Err(format!("'{field_name}' must not be empty")),
        other => Ok(other),
    }
}

fn opt_f64_arg(args: &Value, key: &str) -> std::result::Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("'{key}' must be a positive finite number"))?;
            if !n.is_finite() || n <= 0.0 {
                return Err(format!("'{key}' must be finite and > 0, got {n}"));
            }
            Ok(Some(n))
        }
    }
}

fn opt_bool_arg(args: &Value, key: &str, default: bool) -> std::result::Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

struct CommonResolved {
    loaded_mm: LoadedInput,
    unit_scale: UnitScale,
    printer: &'static PrinterProfile,
    material: &'static MaterialProfile,
}

fn resolve_common(args: &Value, roots: &[PathBuf]) -> std::result::Result<CommonResolved, String> {
    let input = opt_str_arg(args, &["input", "path", "file", "code", "script"])?
        .ok_or_else(|| "missing 'input' string".to_string())?;
    let printer_id = opt_str_arg(args, &["printer", "printer_id", "profile"])?.unwrap_or(DEFAULT_PRINTER_ID);
    let printer = get_printer(printer_id)
        .ok_or_else(|| PrintError::UnknownPrinter(printer_id.to_string()).to_string())?;
    let material = match opt_str_arg(args, &["material", "material_id", "filament"])? {
        Some(mid) => get_material(mid)
            .ok_or_else(|| PrintError::UnknownMaterial(mid.to_string()).to_string())?,
        None => default_material_for_printer(printer),
    };
    let unit_mode = match opt_str_arg(args, &["unit", "units"])? {
        Some(u) => UnitMode::parse(u).map_err(|e| e.to_string())?,
        None => UnitMode::Auto,
    };
    let scale_mult = opt_f64_arg(args, "scale")?;

    let loaded = load_input_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;
    let unit_scale = loaded
        .resolve_units_and_scale(unit_mode, scale_mult)
        .map_err(|e| e.to_string())?;
    let loaded_mm = loaded
        .try_scaled_to_mm(unit_scale.scale_to_mm)
        .map_err(|e| e.to_string())?;

    Ok(CommonResolved {
        loaded_mm,
        unit_scale,
        printer,
        material,
    })
}

/// Refuse the whole call, before anything is read or written, if any output is outside the roots.
fn check_out_paths(roots: &[PathBuf], paths: &[Option<&String>]) -> std::result::Result<(), String> {
    for p in paths.iter().flatten() {
        sculta_core::fs_roots::check_inside_roots(roots, p, "output path")?;
    }
    Ok(())
}

fn load_spec_arg(
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<Option<SpecContract>, String> {
    match args.get("spec") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.starts_with('{') {
                SpecContract::from_json_str(trimmed).map(Some)
            } else {
                sculta_core::fs_roots::check_inside_roots(roots, trimmed, "spec path")?;
                SpecContract::from_path(Path::new(trimmed)).map(Some)
            }
        }
        Some(obj @ Value::Object(_)) => SpecContract::from_value(obj).map(Some),
        Some(_) => Err("'spec' must be a JSON object or file path string".into()),
    }
}

fn load_calibration_arg(
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<Option<FitCalibrationProfile>, String> {
    match args.get("calibration") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.starts_with('{') {
                FitCalibrationProfile::from_json_str(trimmed).map(Some)
            } else {
                sculta_core::fs_roots::check_inside_roots(roots, trimmed, "calibration path")?;
                FitCalibrationProfile::from_path(Path::new(trimmed)).map(Some)
            }
        }
        Some(obj @ Value::Object(_)) => FitCalibrationProfile::from_value(obj).map(Some),
        Some(_) => Err("'calibration' must be a JSON object or file path string".into()),
    }
}

fn handle_print_check(
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<(String, Option<Vec<u8>>), String> {
    let heatmap_out = opt_nonempty_str_arg(args, &["heatmap_out"], "heatmap_out")?.map(str::to_string);
    check_out_paths(roots, &[heatmap_out.as_ref()])?;
    let placement = match opt_str_arg(args, &["placement"])? {
        Some(p) => PlacementMode::parse(p)?,
        None => PlacementMode::Auto,
    };
    let nozzle = opt_f64_arg(args, "nozzle")?;
    let spec_contract = load_spec_arg(args, roots)?;
    let calibration = load_calibration_arg(args, roots)?;
    let resolved = resolve_common(args, roots)?;

    let dfm_opts = DfmOptions {
        nozzle_mm: nozzle,
        placement,
        ..Default::default()
    };
    let report = resolved
        .loaded_mm
        .audit(resolved.printer, resolved.material, &dfm_opts);

    let spec_report = spec_contract.as_ref().map(|contract| {
        let ctx = SpecEvalContext {
            printer_id: resolved.printer.id,
            nozzle_mm: nozzle.unwrap_or(resolved.printer.default_nozzle_mm),
            material_id: resolved.material.id,
            calibration: calibration.as_ref(),
        };
        verify_spec_on_mesh(&resolved.loaded_mm.to_merged_mesh(), contract, Some(ctx))
    });

    let heatmap_png = if let Some(ref hm_path) = heatmap_out {
        let png = resolved
            .loaded_mm
            .render_heatmap_png(&report, 512)
            .map_err(|e| e.to_string())?;
        std::fs::write(hm_path, &png)
            .map_err(|e| format!("failed writing heatmap '{hm_path}': {e}"))?;
        Some(png)
    } else {
        None
    };

    let out = McpCheckOutput::from_report(
        report,
        resolved.loaded_mm.part_count(),
        resolved.unit_scale,
        heatmap_out,
        spec_report,
    );
    let text = serde_json::to_string(&out).map_err(|e| format!("json serialization failed: {e}"))?;
    Ok((text, heatmap_png))
}

fn handle_print_prep(
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<(String, Option<Vec<u8>>), String> {
    let out_path = opt_nonempty_str_arg(args, &["out", "output", "out_path"], "out")?.map(str::to_string);
    let heatmap_out = opt_nonempty_str_arg(args, &["heatmap_out"], "heatmap_out")?.map(str::to_string);
    check_out_paths(roots, &[out_path.as_ref(), heatmap_out.as_ref()])?;
    let resolved = resolve_common(args, roots)?;

    let (oriented, orient_res) = resolved
        .loaded_mm
        .auto_orient_mm(resolved.printer, resolved.material, &DfmOptions::default())
        .map_err(|e| e.to_string())?;

    if let Some(ref path_str) = out_path {
        let p = Path::new(path_str);
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let opts_3mf = Export3mfOptions {
            part_name: oriented.source_label.clone(),
            scale_to_mm: 1.0,
            ..Default::default()
        };
        let bytes = oriented
            .export_to_format_bytes(ext, resolved.printer, resolved.material, &opts_3mf)
            .map_err(|e| e.to_string())?;
        std::fs::write(p, &bytes).map_err(|e| format!("failed writing '{path_str}': {e}"))?;
    }

    let heatmap_png = if let Some(ref hm_path) = heatmap_out {
        let png = oriented
            .render_heatmap_png(&orient_res.report, 512)
            .map_err(|e| e.to_string())?;
        std::fs::write(hm_path, &png)
            .map_err(|e| format!("failed writing heatmap '{hm_path}': {e}"))?;
        Some(png)
    } else {
        None
    };

    // Skip the winning candidate already reported in `best`, keeping up to 3 distinct alternatives.
    let top_candidates: Vec<OrientCandidate> = orient_res
        .candidates
        .into_iter()
        .filter(|c| c.index != orient_res.best.index)
        .take(3)
        .collect();
    let report = McpCheckOutput::from_report(
        orient_res.report,
        oriented.part_count(),
        resolved.unit_scale,
        heatmap_out.clone(),
        None,
    );
    let out = McpPrepOutput {
        rotated_from_input: orient_res.rotated_from_input,
        candidates_evaluated: orient_res.candidates_evaluated,
        best: orient_res.best,
        top_candidates,
        report,
        out: out_path,
        heatmap_out,
    };
    let text = serde_json::to_string(&out).map_err(|e| format!("json serialization failed: {e}"))?;
    Ok((text, heatmap_png))
}

fn handle_print_export(args: &Value, roots: &[PathBuf]) -> std::result::Result<String, String> {
    let out_path = opt_nonempty_str_arg(args, &["out", "output", "out_path"], "out")?
        .ok_or_else(|| "missing 'out' path".to_string())?
        .to_string();
    check_out_paths(roots, &[Some(&out_path)])?;
    let orient = opt_bool_arg(args, "orient", false)?;
    let placement = match opt_str_arg(args, &["placement"])? {
        Some(p) => PlacementMode::parse(p)?,
        None => PlacementMode::Fixed,
    };
    let nozzle = opt_f64_arg(args, "nozzle")?;
    let resolved = resolve_common(args, roots)?;

    let dfm_opts = DfmOptions {
        nozzle_mm: nozzle,
        placement,
        ..Default::default()
    };
    let target = if orient {
        resolved
            .loaded_mm
            .auto_orient_mm(resolved.printer, resolved.material, &dfm_opts)
            .map_err(|e| e.to_string())?
            .0
    } else {
        resolved.loaded_mm
    };

    let bb = target.aabb();
    let checked_pose = if orient {
        compute_checked_pose(
            bb.min.to_array(),
            bb.max.to_array(),
            resolved.printer,
            &DfmOptions {
                placement: PlacementMode::Fixed,
                ..dfm_opts
            },
        )
    } else {
        compute_checked_pose(bb.min.to_array(), bb.max.to_array(), resolved.printer, &dfm_opts)
    };
    let build_transform_mm = if checked_pose.transform_3mf.is_some() {
        Some(checked_pose.translation_mm)
    } else {
        None
    };

    let p = Path::new(&out_path);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let opts_3mf = Export3mfOptions {
        part_name: target.source_label.clone(),
        scale_to_mm: 1.0,
        nozzle_mm: nozzle,
        build_transform_mm,
        ..Default::default()
    };

    let bytes = target
        .export_to_format_bytes(&ext, resolved.printer, resolved.material, &opts_3mf)
        .map_err(|e| e.to_string())?;
    std::fs::write(p, &bytes).map_err(|e| format!("failed writing '{out_path}': {e}"))?;

    let sz = bb.size();
    let output_unit = crate::export_format_output_unit(&ext).to_string();
    let out = McpExportOutput {
        ok: true,
        out: out_path,
        format: ext,
        output_unit,
        bytes: bytes.len(),
        printer_id: resolved.printer.id.to_string(),
        material_id: resolved.material.id.to_string(),
        oriented: orient,
        checked_pose,
        unit_scale: resolved.unit_scale,
        parts: target.part_count(),
        bbox_min_mm: bb.min.to_array(),
        bbox_max_mm: bb.max.to_array(),
        size_mm: sz.to_array(),
    };
    serde_json::to_string(&out).map_err(|e| format!("json serialization failed: {e}"))
}

fn handle_print_profiles(args: &Value, roots: &[PathBuf]) -> std::result::Result<String, String> {
    if let Some(fit_obj) = args.get("fit").filter(|v| !v.is_null()) {
        let fit_map = fit_obj
            .as_object()
            .ok_or_else(|| "'fit' must be an object".to_string())?;
        let printer_id =
            opt_str_arg(args, &["printer", "printer_id"])?.unwrap_or(DEFAULT_PRINTER_ID);
        let printer = get_printer(printer_id)
            .ok_or_else(|| PrintError::UnknownPrinter(printer_id.to_string()).to_string())?;
        let material = match opt_str_arg(args, &["material", "material_id"])? {
            Some(mid) => get_material(mid)
                .ok_or_else(|| PrintError::UnknownMaterial(mid.to_string()).to_string())?,
            None => default_material_for_printer(printer),
        };
        let nozzle_mm = opt_f64_arg(args, "nozzle")?.unwrap_or(printer.default_nozzle_mm);
        let shaft = fit_map
            .get("nominal_shaft_diameter_mm")
            .or_else(|| fit_map.get("shaft_mm"))
            .and_then(Value::as_f64)
            .ok_or_else(|| "'fit.nominal_shaft_diameter_mm' (or 'shaft_mm') is required".to_string())?;
        let clearance = fit_map
            .get("radial_clearance_mm")
            .or_else(|| fit_map.get("clearance_mm"))
            .and_then(Value::as_f64)
            .ok_or_else(|| "'fit.radial_clearance_mm' (or 'clearance_mm') is required".to_string())?;
        let orient_str = fit_map
            .get("orientation")
            .and_then(Value::as_str)
            .unwrap_or("vertical");
        let orientation = BoreOrientation::parse(orient_str)?;
        let cal = load_calibration_arg(args, roots)?;
        let res = resolve_bore_fit(
            cal.as_ref(),
            printer.id,
            nozzle_mm,
            material.id,
            orientation,
            shaft,
            clearance,
        )?;
        return serde_json::to_string(&res)
            .map_err(|e| format!("json serialization failed: {e}"));
    }
    let tech = match opt_str_arg(args, &["tech", "technology"])? {
        Some(t) => Some(parse_tech(t).map_err(|e| e.to_string())?),
        None => None,
    };
    let printer_filter = opt_nonempty_str_arg(args, &["printer", "printer_id"], "printer")?;
    let material_filter = opt_nonempty_str_arg(args, &["material", "material_id"], "material")?;
    let detail = opt_str_arg(args, &["detail"])?.unwrap_or("summary");
    let full = match detail.trim().to_ascii_lowercase().as_str() {
        "summary" => false,
        "full" => true,
        other => return Err(format!("'detail' must be 'summary' or 'full', got '{other}'")),
    };

    if printer_filter.is_some() || material_filter.is_some() {
        let mut obj = serde_json::Map::new();
        if let Some(pid) = printer_filter {
            let p = get_printer(pid)
                .ok_or_else(|| PrintError::UnknownPrinter(pid.to_string()).to_string())?;
            obj.insert(
                "printer".into(),
                serde_json::to_value(p).map_err(|e| format!("json serialization failed: {e}"))?,
            );
        }
        if let Some(mid) = material_filter {
            let m = get_material(mid)
                .ok_or_else(|| PrintError::UnknownMaterial(mid.to_string()).to_string())?;
            obj.insert(
                "material".into(),
                serde_json::to_value(m).map_err(|e| format!("json serialization failed: {e}"))?,
            );
        }
        return serde_json::to_string(&Value::Object(obj))
            .map_err(|e| format!("json serialization failed: {e}"));
    }

    let payload = if full {
        json!({
            "printers": list_printers(tech),
            "materials": list_materials(tech),
            "heat_inserts": list_heat_inserts(),
        })
    } else {
        let printers: Vec<Value> = list_printers(tech)
            .into_iter()
            .map(|p| {
                json!({
                    "id": p.id,
                    "name": p.name,
                    "tech": p.tech,
                    "build_volume_mm": p.build_volume_mm,
                    "default_nozzle_mm": p.default_nozzle_mm,
                    "min_wall_mm": p.min_wall_mm,
                })
            })
            .collect();
        let materials: Vec<Value> = list_materials(tech)
            .into_iter()
            .map(|m| {
                json!({
                    "id": m.id,
                    "name": m.name,
                    "tech": m.tech,
                    "min_wall_mm": m.min_wall_mm,
                    "max_overhang_deg": m.max_overhang_deg,
                })
            })
            .collect();
        let heat_inserts: Vec<Value> = list_heat_inserts()
            .iter()
            .map(|h| {
                json!({
                    "id": h.id,
                    "pilot_hole_mm": h.pilot_hole_mm,
                    "blind_depth_mm": h.blind_depth_mm,
                    "min_boss_od_mm": h.min_boss_od_mm,
                })
            })
            .collect();
        json!({
            "printers": printers,
            "materials": materials,
            "heat_inserts": heat_inserts,
        })
    };
    serde_json::to_string(&payload).map_err(|e| format!("json serialization failed: {e}"))
}

fn handle_tool_call(
    name: &str,
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<(String, Option<Vec<u8>>), String> {
    if !args.is_object() {
        return Err("'arguments' must be an object".into());
    }
    match name {
        "print_check" => handle_print_check(args, roots),
        "print_prep" => handle_print_prep(args, roots),
        "print_export" => handle_print_export(args, roots).map(|t| (t, None)),
        "print_profiles" => handle_print_profiles(args, roots).map(|t| (t, None)),
        other => Err(format!("unknown tool '{other}'")),
    }
}

pub fn handle_jsonrpc_value(req: &Value) -> Option<Value> {
    handle_jsonrpc_value_with_roots(req, &[])
}

/// Like [`handle_jsonrpc_value`], but tool file reads and writes must be under `roots`
/// (empty = unrestricted).
pub fn handle_jsonrpc_value_with_roots(req: &Value, roots: &[PathBuf]) -> Option<Value> {
    let Some(obj) = req.as_object() else {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {
                "code": -32600,
                "message": "invalid request: expected JSON object"
            }
        }));
    };
    let id = obj.get("id").cloned()?;
    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");

    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "sculta-print-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        }),
        "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tools_list_json() }
        }),
        "tools/call" => {
            let Some(params) = obj.get("params").and_then(Value::as_object) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: expected object"
                    }
                }));
            };
            let Some(name) = params
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32602,
                        "message": "invalid params: missing non-empty tool 'name'"
                    }
                }));
            };
            let args = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(v) => v.clone(),
            };
            let (is_err, text, inline_png) =
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_tool_call(name, &args, roots)
                })) {
                    Ok(Ok((text, png))) => (false, text, png),
                    Ok(Err(e)) => (true, format!("ERR: {e}"), None),
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("internal panic");
                        (
                            true,
                            format!("ERR: internal panic in tool '{name}': {msg}"),
                            None,
                        )
                    }
                };
            let mut content = vec![json!({ "type": "text", "text": text })];
            if let Some(png_bytes) = inline_png {
                content.push(json!({
                    "type": "image",
                    "mimeType": "image/png",
                    "data": sculta_core::base64_encode(&png_bytes),
                }));
            }
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": content,
                    "isError": is_err
                }
            })
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("method not found: {method}")
            }
        }),
    };
    Some(resp)
}

pub fn handle_jsonrpc_request(line: &str) -> Option<String> {
    handle_jsonrpc_request_with_roots(line, &[])
}

/// Like [`handle_jsonrpc_request`], with file access limited to `roots` (empty = unrestricted).
pub fn handle_jsonrpc_request_with_roots(line: &str, roots: &[PathBuf]) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {
                    "code": -32700,
                    "message": format!("parse error: {e}")
                }
            });
            return Some(err.to_string());
        }
    };
    handle_jsonrpc_value_with_roots(&req, roots).map(|v| v.to_string())
}

/// Extract `--log PATH` / `--log=PATH` (or `SCULTA_MCP_LOG`), returning `(log_path, remaining_args)`.
///
/// # Errors
/// Returns an error if `--log` is given with a missing or empty value.
pub fn extract_log_arg(
    args: &[String],
    env_log: Option<String>,
) -> std::result::Result<(Option<PathBuf>, Vec<String>), String> {
    let mut log_path: Option<PathBuf> = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let s = args[i].as_str();
        if s == "--log" {
            let Some(val) = args.get(i + 1).map(|v| v.trim()).filter(|v| !v.is_empty()) else {
                return Err("--log requires a file path".into());
            };
            log_path = Some(PathBuf::from(val));
            i += 2;
        } else if let Some(val) = s.strip_prefix("--log=") {
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err("--log= requires a non-empty file path".into());
            }
            log_path = Some(PathBuf::from(trimmed));
            i += 1;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    if log_path.is_none() {
        log_path = env_log
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
    }
    Ok((log_path, rest))
}

fn append_journal(
    log_path: &Path,
    rec_seq: u64,
    tool: &str,
    args: &Value,
    resp: &Value,
    elapsed_ms: f64,
    is_retry: bool,
) -> io::Result<()> {
    if let Some(parent) = log_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let result = resp.get("result");
    let is_error = result
        .and_then(|r| r.get("isError"))
        .and_then(Value::as_bool)
        .unwrap_or(resp.get("error").is_some());
    let text = result
        .and_then(|r| r.get("content"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|b| b.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let args_bytes = serde_json::to_string(args).map(|s| s.len()).unwrap_or(0);
    let code_bytes = args.get("input").and_then(Value::as_str).map_or(0, str::len);
    let summary = text.lines().next().unwrap_or("");
    let entry = json!({
        "rec": format!("r{rec_seq}"),
        "server": "sculta-print",
        "tool": tool,
        "rev": 0,
        "ms": (elapsed_ms * 100.0).round() / 100.0,
        "ok": !is_error,
        "stale_render": false,
        "stale_export": false,
        "images": 0,
        "args": args,
        "summary": summary,
        "text": text,
        "telemetry": {
            "args_bytes": args_bytes,
            "code_bytes": code_bytes,
            "resp_text_bytes": text.len(),
            "image_bytes": 0,
            "image_dims": [],
            "is_retry": is_retry,
        },
    });
    let mut file = OpenOptions::new().create(true).append(true).open(log_path)?;
    writeln!(file, "{entry}")
}

pub fn run_mcp_stdio() -> crate::Result<()> {
    run_mcp_stdio_with_roots_and_log(&[], None)
}

/// Run the stdio server with file access limited to `roots` (empty = unrestricted).
pub fn run_mcp_stdio_with_roots(roots: &[PathBuf]) -> crate::Result<()> {
    run_mcp_stdio_with_roots_and_log(roots, None)
}

/// Run the stdio server with file access limited to `roots` and optional JSONL session journaling.
pub fn run_mcp_stdio_with_roots_and_log(
    roots: &[PathBuf],
    log_path: Option<&Path>,
) -> crate::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut rec_seq: u64 = 0;
    let mut prev_failed = false;
    let mut journal_warned = false;

    loop {
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let req_val = serde_json::from_str::<Value>(trimmed).ok();
        let resp_val = match req_val.as_ref() {
            Some(v) => handle_jsonrpc_value_with_roots(v, roots),
            None => handle_jsonrpc_request_with_roots(&line, roots)
                .and_then(|s| serde_json::from_str::<Value>(&s).ok()),
        };
        if let Some(resp) = resp_val {
            if let (Some(lp), Some(req)) = (log_path, req_val.as_ref()) {
                if req.get("method").and_then(Value::as_str) == Some("tools/call") {
                    rec_seq += 1;
                    let params = req.get("params").unwrap_or(&Value::Null);
                    let tool = params.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = params.get("arguments").unwrap_or(&Value::Null);
                    let is_err = resp
                        .get("result")
                        .and_then(|r| r.get("isError"))
                        .and_then(Value::as_bool)
                        .unwrap_or(resp.get("error").is_some());
                    let is_retry = prev_failed && !is_err;
                    prev_failed = is_err;
                    if let Err(err) = append_journal(
                        lp,
                        rec_seq,
                        tool,
                        args,
                        &resp,
                        t0.elapsed().as_secs_f64() * 1000.0,
                        is_retry,
                    ) {
                        if !journal_warned {
                            journal_warned = true;
                            eprintln!("WARN: could not write MCP journal '{}': {err}", lp.display());
                        }
                    }
                }
            }
            let mut out = io::BufWriter::new(stdout.lock());
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}
