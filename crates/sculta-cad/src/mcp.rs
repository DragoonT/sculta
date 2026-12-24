//! Opt-in JSON-RPC 2.0 stdio MCP server for `sculta-cad`.
//!
//! Exposes 6 focused mechanical CAD tools without touching `sculta-mcp`'s core token budget:
//! - `cad_inspect_step`: Inspect STEP AP203/AP214/AP242 schema, units, assembly tree, colors, surfaces.
//! - `cad_import_step`: Import a STEP file into Sculta geometry and optionally export `.glb`/`.png`/`.svg`/`.3mf`/`.stl`/`.step`.
//! - `cad_cnc_check`: Run 6 deterministic subtractive CNC DFM checks powered by `AnalyticSurface`.
//! - `cad_iso_fit`: Compute ISO 286-1/2 hole/shaft tolerances & clearance/transition/interference fits, or look up ISO metric fasteners (`M2`..`M12`).
//! - `cad_params`: Extract bidirectional parametric slider schema from a `.sculta` script, apply bounded overrides, check drift, and optionally re-export.
//! - `cad_probe`: Point-at-the-part analytic surface classification (`Plane`, `Cylinder` Ø, `Cone`, `Sphere`, `Torus`) and Named Spot anchor rebuild verification.

use crate::cnc_dfm::{audit_cnc_mesh, audit_cnc_scene, CncMachine, CncMaterial, CncOptions};
use crate::fits::{compute_iso_fit, list_metric_fasteners, lookup_metric_fastener};
use crate::params::{diff_params, eval_with_params_with_roots, extract_params};
use crate::spatial::{probe_mesh_surface, probe_scene_surface, verify_anchors, NamedAnchor};
use crate::step_import::{import_step_bytes, inspect_step_bytes};
use crate::{export_scene_to_path, load_cad_path_or_inline_with_roots, LoadedCadInput};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "cad_inspect_step",
            "description": "Inspect a STEP (.step/.stp) file or inline STEP text: schema, units, assembly hierarchy, AP214 colors, and analytic/NURBS surface counts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .step/.stp file or inline ISO-10303-21 text" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "cad_import_step",
            "description": "Import a STEP (.step/.stp) file into Sculta geometry (preserving analytic surfaces & colors) and optionally export to .glb/.png/.svg/.3mf/.stl/.obj/.step. Check watertight, skipped_faces and open_parts. A requested export can contain incomplete geometry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "out": { "type": "string", "description": "Optional output file path (.glb, .png, .svg, .3mf, .stl, .obj, .step)" },
                    "view": { "type": "string", "enum": ["quad", "iso", "front", "back", "right", "left", "top"] },
                    "size": { "type": "integer" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "cad_cnc_check",
            "description": "Audit CNC machinability (6 analytic checks: watertight, bore L/D, internal corners, thin walls, standard drills, setups) on .sculta/.step/.glb/.obj/.stl or inline Sculta-Pipe.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "machine": { "type": "string", "enum": ["3axis", "5axis", "lathe"] },
                    "material": { "type": "string", "enum": ["alu6061", "steel304", "brass360", "delrin"] },
                    "min_endmill_radius_mm": { "type": "number" },
                    "scale_to_mm": { "type": "number" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "cad_iso_fit",
            "description": "Compute an ISO 286-1/2 hole/shaft fit (e.g. nominal_mm=20, hole='H7', shaft='g6') or look up ISO metric fastener clearance/tap/counterbore dims (fastener='M3' or 'all').",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "nominal_mm": { "type": "number" },
                    "hole": { "type": "string" },
                    "shaft": { "type": "string" },
                    "fastener": { "type": "string", "description": "Optional metric fastener size (M2..M12 or 'all')" }
                }
            }
        },
        {
            "name": "cad_params",
            "description": "Extract slider parameter schema from a .sculta script, apply bounded overrides, compute variant drift, and optionally evaluate/export updated geometry.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .sculta file or inline Sculta-Pipe script" },
                    "overrides": { "type": "object", "additionalProperties": { "type": "number" } },
                    "enforce_bounds": { "type": "boolean" },
                    "out": { "type": "string", "description": "Optional output path (.glb, .step, .3mf, .stl, .svg, .png)" },
                    "view": { "type": "string" },
                    "size": { "type": "integer" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "cad_probe",
            "description": "Probe the closest analytic surface (Plane, Cylinder diameter/axis, Cone, Sphere, Torus) to a 3D point, or verify persistent Named Spot anchors after a rebuild.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "point": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                    "part": { "type": "string" },
                    "anchors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "part": { "type": "string" },
                                "point": { "type": "array", "items": { "type": "number" } },
                                "expected_normal": { "type": "array", "items": { "type": "number" } }
                            },
                            "required": ["name", "point"]
                        }
                    },
                    "pos_tol": { "type": "number" },
                    "detach_tol": { "type": "number" },
                    "normal_tol_deg": { "type": "number" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "cad_solve_sketch",
            "description": "Solve a dimensioned 2D parametric sketch (points, circles, rects + geometric/distance/symmetry/tangency constraints), returning solved coordinates, remaining degrees of freedom, reference dimensions, or conflicting constraint names.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entities": { "type": "array", "items": { "type": "object" } },
                    "constraints": { "type": "array", "items": { "type": "object" } }
                },
                "required": ["entities", "constraints"]
            }
        },
        {
            "name": "cad_resolve_workplane",
            "description": "Resolve persistent face-attached workplane references against a Sculta scene, reporting resolved local frames or split/ambiguous/missing face diagnostics with affected feature IDs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .sculta/.step file or inline Sculta-Pipe script" },
                    "references": { "type": "array", "items": { "type": "object" } }
                },
                "required": ["input", "references"]
            }
        }
    ])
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
        "server": "sculta-cad",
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

/// Run the JSON-RPC 2.0 MCP server on stdin/stdout until EOF.
pub fn run_stdio_server() -> io::Result<()> {
    run_stdio_server_with_roots_and_log(&[], None)
}

/// Run the stdio server with tool file reads and writes limited to `roots` (empty = unrestricted).
pub fn run_stdio_server_with_roots(roots: &[PathBuf]) -> io::Result<()> {
    run_stdio_server_with_roots_and_log(roots, None)
}

/// Run the stdio server with file access limited to `roots` and optional JSONL session journaling.
pub fn run_stdio_server_with_roots_and_log(
    roots: &[PathBuf],
    log_path: Option<&Path>,
) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut rec_seq: u64 = 0;
    let mut prev_failed = false;
    let mut journal_warned = false;

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(out, "{err}")?;
                out.flush()?;
                continue;
            }
        };
        let t0 = Instant::now();
        if let Some(resp) = handle_request_with_roots(&req, roots) {
            if let Some(lp) = log_path {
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
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}

/// Handle a single JSON-RPC 2.0 request (public for deterministic unit/integration tests).
pub fn handle_request(req: &Value) -> Option<Value> {
    handle_request_with_roots(req, &[])
}

/// Like [`handle_request`], but tool file reads and writes must be under `roots`
/// (empty = unrestricted).
pub fn handle_request_with_roots(req: &Value, roots: &[PathBuf]) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

    // Notifications (no `id`) receive no response per JSON-RPC 2.0.
    if id.is_none() || method.starts_with("notifications/") {
        return None;
    }
    let id = id.unwrap_or(Value::Null);

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "sculta-cad",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {}
        })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": tools_list_json() }
        })),
        "tools/call" => {
            let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let (payload, is_error) = match dispatch_tool(tool_name, &args, roots) {
                Ok(val) => (val, false),
                Err(msg) => (json!({ "error": msg }), true),
            };
            let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".into());
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": text }],
                    "isError": is_error
                }
            }))
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {other}") }
        })),
    }
}

fn dispatch_tool(
    name: &str,
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<Value, String> {
    match name {
        "cad_inspect_step" => tool_inspect_step(args, roots),
        "cad_import_step" => tool_import_step(args, roots),
        "cad_cnc_check" => tool_cnc_check(args, roots),
        "cad_iso_fit" => tool_iso_fit(args),
        "cad_params" => tool_params(args, roots),
        "cad_probe" => tool_probe(args, roots),
        "cad_solve_sketch" => tool_solve_sketch(args),
        "cad_resolve_workplane" => tool_resolve_workplane(args, roots),
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn check_root(roots: &[PathBuf], p: &str, what: &str) -> std::result::Result<(), String> {
    sculta_core::fs_roots::check_inside_roots(roots, p, what)
}

fn load_step_bytes_arg(args: &Value, roots: &[PathBuf]) -> std::result::Result<Vec<u8>, String> {
    let input = req_str(args, "input")?;
    let trimmed = input.trim();
    if trimmed.starts_with("ISO-10303-21;") {
        return Ok(trimmed.as_bytes().to_vec());
    }
    check_root(roots, trimmed, "input path")?;
    crate::step_import::read_step_file_bounded(Path::new(trimmed))
        .map_err(|e| format!("failed to read '{trimmed}': {e}"))
}

fn load_script_text_arg(args: &Value, roots: &[PathBuf]) -> std::result::Result<String, String> {
    let input = req_str(args, "input")?;
    let trimmed = input.trim();
    if !trimmed.contains('\n') {
        let p = Path::new(trimmed);
        if p.exists() && p.is_file() {
            check_root(roots, trimmed, "input path")?;
            return std::fs::read_to_string(p)
                .map_err(|e| format!("failed to read '{trimmed}': {e}"));
        }
    }
    Ok(input.to_string())
}

fn tool_inspect_step(args: &Value, roots: &[PathBuf]) -> std::result::Result<Value, String> {
    let bytes = load_step_bytes_arg(args, roots)?;
    let summary = inspect_step_bytes(&bytes).map_err(|e| e.to_string())?;
    serde_json::to_value(summary).map_err(|e| e.to_string())
}

fn tool_import_step(args: &Value, roots: &[PathBuf]) -> std::result::Result<Value, String> {
    if let Some(out_str) = opt_str(args, "out") {
        check_root(roots, out_str, "output path")?;
    }
    let bytes = load_step_bytes_arg(args, roots)?;
    let imported = import_step_bytes(&bytes).map_err(|e| e.to_string())?;
    let parts: Vec<String> = imported.scene.part_names();
    let exported = if let Some(out_str) = opt_str(args, "out") {
        let view = opt_str(args, "view").unwrap_or("iso");
        let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let written = export_scene_to_path(&imported.scene, Path::new(out_str), view, size)
            .map_err(|e| e.to_string())?;
        Some(json!({ "out": out_str, "bytes": written }))
    } else {
        None
    };
    Ok(json!({
        "summary": imported.summary,
        "parts": parts,
        "watertight": imported.is_watertight(),
        "skipped_faces": imported.skipped_faces,
        "open_parts": imported.open_parts,
        "exported": exported
    }))
}

fn tool_cnc_check(args: &Value, roots: &[PathBuf]) -> std::result::Result<Value, String> {
    let input = req_str(args, "input")?;
    let mut opts = CncOptions::default();
    if let Some(m) = opt_str(args, "machine") {
        opts.machine = CncMachine::parse(m).map_err(|e| e.to_string())?;
    }
    if let Some(mat) = opt_str(args, "material") {
        opts.material = CncMaterial::parse(mat).map_err(|e| e.to_string())?;
    }
    if let Some(r) = args.get("min_endmill_radius_mm").and_then(|v| v.as_f64()) {
        opts.min_endmill_radius_mm = r;
    }
    if let Some(s) = args.get("scale_to_mm").and_then(|v| v.as_f64()) {
        opts.scale_to_mm = s;
    }
    let loaded = load_cad_path_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;
    let reports = match loaded {
        LoadedCadInput::Mesh(mesh) => {
            vec![audit_cnc_mesh("part", &mesh, opts).map_err(|e| e.to_string())?]
        }
        LoadedCadInput::Scene(scene) => audit_cnc_scene(&scene, opts).map_err(|e| e.to_string())?,
    };
    let all_machinable = reports
        .iter()
        .all(|r| r.overall != crate::CncCheckStatus::Fail);
    Ok(json!({
        "machinable": all_machinable,
        "parts": reports
    }))
}

fn tool_iso_fit(args: &Value) -> std::result::Result<Value, String> {
    if let Some(fastener) = opt_str(args, "fastener") {
        if fastener.eq_ignore_ascii_case("all") {
            return serde_json::to_value(json!({
                "fasteners": list_metric_fasteners()
            }))
            .map_err(|e| e.to_string());
        }
        let spec = lookup_metric_fastener(fastener).map_err(|e| e.to_string())?;
        return serde_json::to_value(spec).map_err(|e| e.to_string());
    }
    let nominal = args
        .get("nominal_mm")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| "provide either 'fastener' or ('nominal_mm', 'hole', 'shaft')".to_string())?;
    let hole = req_str(args, "hole")?;
    let shaft = req_str(args, "shaft")?;
    let fit = compute_iso_fit(nominal, hole, shaft).map_err(|e| e.to_string())?;
    serde_json::to_value(fit).map_err(|e| e.to_string())
}

fn tool_params(args: &Value, roots: &[PathBuf]) -> std::result::Result<Value, String> {
    if let Some(out_str) = opt_str(args, "out") {
        check_root(roots, out_str, "output path")?;
    }
    let script = load_script_text_arg(args, roots)?;
    let baseline = extract_params(&script);
    let mut overrides = BTreeMap::new();
    if let Some(obj) = args.get("overrides").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            let num = v
                .as_f64()
                .ok_or_else(|| format!("override '{k}' must be a number"))?;
            overrides.insert(k.clone(), num);
        }
    }
    let enforce_bounds = args
        .get("enforce_bounds")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let out_opt = opt_str(args, "out");

    if overrides.is_empty() && out_opt.is_none() {
        return Ok(json!({
            "schema": baseline,
            "deltas": []
        }));
    }

    let deltas = diff_params(&baseline, &overrides);
    let eval_res = eval_with_params_with_roots(&script, &overrides, enforce_bounds, false, roots)
        .map_err(|e| e.to_string())?;
    let parts: Vec<String> = eval_res.scene.part_names();
    let exported = if let Some(out_str) = out_opt {
        let view = opt_str(args, "view").unwrap_or("iso");
        let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let written = export_scene_to_path(&eval_res.scene, Path::new(out_str), view, size)
            .map_err(|e| e.to_string())?;
        Some(json!({ "out": out_str, "bytes": written }))
    } else {
        None
    };

    Ok(json!({
        "schema": eval_res.schema,
        "deltas": deltas,
        "parts": parts,
        "exported": exported
    }))
}

fn tool_probe(args: &Value, roots: &[PathBuf]) -> std::result::Result<Value, String> {
    let input = req_str(args, "input")?;
    let loaded = load_cad_path_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;

    if let Some(anchors_val) = args.get("anchors") {
        let anchors: Vec<NamedAnchor> = serde_json::from_value(anchors_val.clone())
            .map_err(|e| format!("invalid anchors: {e}"))?;
        let pos_tol = args.get("pos_tol").and_then(|v| v.as_f64()).unwrap_or(0.25);
        let detach_tol = args
            .get("detach_tol")
            .and_then(|v| v.as_f64())
            .unwrap_or(5.0);
        let normal_tol_deg = args
            .get("normal_tol_deg")
            .and_then(|v| v.as_f64())
            .unwrap_or(10.0);
        let scene = match loaded {
            LoadedCadInput::Scene(s) => s,
            LoadedCadInput::Mesh(m) => {
                let mut s = sculta_core::Scene::new();
                s.strict_manifold = false;
                s.set_part("part", m).map_err(|e| e.to_string())?;
                s
            }
        };
        let results = verify_anchors(&scene, &anchors, pos_tol, detach_tol, normal_tol_deg);
        return Ok(json!({ "anchors": results }));
    }

    let pt_arr = args
        .get("point")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "provide either 'point': [x,y,z] or 'anchors': [...]".to_string())?;
    if pt_arr.len() != 3 {
        return Err("'point' must be an array of 3 numbers [x, y, z]".into());
    }
    let point = [
        pt_arr[0].as_f64().ok_or("point[0] must be a number")?,
        pt_arr[1].as_f64().ok_or("point[1] must be a number")?,
        pt_arr[2].as_f64().ok_or("point[2] must be a number")?,
    ];
    let part_filter = opt_str(args, "part");
    let hit = match loaded {
        LoadedCadInput::Scene(scene) => {
            probe_scene_surface(&scene, point, part_filter).map_err(|e| e.to_string())?
        }
        LoadedCadInput::Mesh(mesh) => {
            probe_mesh_surface(part_filter.unwrap_or("part"), &mesh, point)
                .map_err(|e| e.to_string())?
        }
    };
    serde_json::to_value(hit).map_err(|e| e.to_string())
}

fn tool_solve_sketch(args: &Value) -> std::result::Result<Value, String> {
    let spec: crate::sketch_solver::SketchSpec =
        serde_json::from_value(args.clone()).map_err(|e| format!("invalid sketch spec: {e}"))?;
    let res = crate::sketch_solver::solve_sketch(&spec).map_err(|e| e.to_string())?;
    serde_json::to_value(res).map_err(|e| e.to_string())
}

fn tool_resolve_workplane(
    args: &Value,
    roots: &[PathBuf],
) -> std::result::Result<Value, String> {
    let input = req_str(args, "input")?;
    let refs_val = args
        .get("references")
        .ok_or_else(|| "missing required 'references' array".to_string())?;
    let refs: Vec<crate::workplane::FaceReference> =
        serde_json::from_value(refs_val.clone()).map_err(|e| format!("invalid references: {e}"))?;
    let loaded = load_cad_path_or_inline_with_roots(input, roots).map_err(|e| e.to_string())?;
    let scene = match loaded {
        LoadedCadInput::Scene(s) => s,
        LoadedCadInput::Mesh(m) => {
            let mut s = sculta_core::Scene::new();
            s.strict_manifold = false;
            s.set_part("part", m).map_err(|e| e.to_string())?;
            s
        }
    };
    let resolutions = crate::workplane::verify_workplane_references(&scene, &refs);
    serde_json::to_value(json!({ "resolutions": resolutions })).map_err(|e| e.to_string())
}

fn req_str<'a>(args: &'a Value, key: &str) -> std::result::Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing required string argument '{key}'"))
}

fn opt_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str())
}
