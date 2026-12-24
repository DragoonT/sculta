//! CLI and opt-in stdio MCP server for `sculta-sheet`.

use sculta_sheet::{compute_bend, fold, list_materials, unfold, SheetPart};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "bend" => {
            if args.len() < 4 {
                eprintln!("usage: sculta-sheet bend <thickness> <inside_radius> <angle_deg> [k_factor]");
                std::process::exit(2);
            }
            let t: f64 = args[1].parse().unwrap_or(0.0);
            let r: f64 = args[2].parse().unwrap_or(0.0);
            let a: f64 = args[3].parse().unwrap_or(90.0);
            let k: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.42);
            match compute_bend(t, r, a, k) {
                Ok(c) => println!("{}", serde_json::to_string_pretty(&c).unwrap_or_default()),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "materials" => {
            println!(
                "{}",
                serde_json::to_string_pretty(list_materials()).unwrap_or_default()
            );
        }
        "unfold" => {
            let Some(spec_path) = args.get(1) else {
                eprintln!("usage: sculta-sheet unfold <spec.json> [out.dxf]");
                std::process::exit(2);
            };
            let raw = std::fs::read_to_string(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading {spec_path}: {e}");
                std::process::exit(1);
            });
            let part: SheetPart = serde_json::from_str(&raw).unwrap_or_else(|e| {
                eprintln!("invalid spec JSON: {e}");
                std::process::exit(1);
            });
            let fp = unfold(&part).unwrap_or_else(|e| {
                eprintln!("unfold failed: {e}");
                std::process::exit(1);
            });
            if let Some(out) = args.get(2) {
                if let Err(e) = std::fs::write(out, fp.to_r12_dxf()) {
                    eprintln!("write failed: {e}");
                    std::process::exit(1);
                }
            }
            println!("{}", serde_json::to_string_pretty(&fp).unwrap_or_default());
        }
        "fold" => {
            let Some(spec_path) = args.get(1) else {
                eprintln!("usage: sculta-sheet fold <spec.json> [out.step|out.glb]");
                std::process::exit(2);
            };
            let raw = std::fs::read_to_string(spec_path).unwrap_or_else(|e| {
                eprintln!("error reading {spec_path}: {e}");
                std::process::exit(1);
            });
            let part: SheetPart = serde_json::from_str(&raw).unwrap_or_else(|e| {
                eprintln!("invalid spec JSON: {e}");
                std::process::exit(1);
            });
            let folded = fold(&part).unwrap_or_else(|e| {
                eprintln!("fold failed: {e}");
                std::process::exit(1);
            });
            if let Some(out) = args.get(2) {
                let ext = Path::new(out)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("step")
                    .to_ascii_lowercase();
                let bytes = sculta_core::export::export_mesh_bytes_with_unit(
                    &folded.mesh,
                    &ext,
                    sculta_core::Unit::Millimeter,
                )
                .unwrap_or_else(|e| {
                    eprintln!("export failed: {e}");
                    std::process::exit(1);
                });
                if let Err(e) = std::fs::write(out, bytes) {
                    eprintln!("write failed: {e}");
                    std::process::exit(1);
                }
            }
            println!(
                "{}",
                json!({
                    "watertight": folded.watertight,
                    "volume_mm3": folded.volume_mm3,
                    "analytic_cylinders": folded.analytic_cylinders,
                    "analytic_planes": folded.analytic_planes,
                })
            );
        }
        "mcp" => {
            if let Err(e) = run_mcp_stdio() {
                eprintln!("mcp error: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            println!("sculta-sheet: bend | materials | unfold <spec.json> [out.dxf] | fold <spec.json> [out.step] | mcp");
        }
    }
}

fn run_mcp_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(id) = req.get("id").cloned() else {
            continue;
        };
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "protocolVersion": "2024-11-05", "capabilities": { "tools": {} }, "serverInfo": { "name": "sculta-sheet", "version": env!("CARGO_PKG_VERSION") } }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "tools": [
                    { "name": "sheet_bend_calc", "description": "Compute bend allowance (BA), outside setback (OSSB), and bend deduction (BD).", "inputSchema": { "type": "object", "properties": { "thickness": {"type":"number"}, "inside_radius": {"type":"number"}, "angle_deg": {"type":"number"}, "k_factor": {"type":"number"} }, "required": ["thickness", "inside_radius", "angle_deg"] } },
                    { "name": "sheet_unfold", "description": "Unfold a SheetPart JSON spec into a flat pattern and R12 DXF (CUT/HOLE/BEND_UP/BEND_DOWN layers).", "inputSchema": { "type": "object", "properties": { "part": {"type":"object"} }, "required": ["part"] } },
                    { "name": "sheet_fold", "description": "Fold a SheetPart JSON spec into an analytic watertight 3D solid (optionally exporting STEP/GLB).", "inputSchema": { "type": "object", "properties": { "part": {"type":"object"}, "out": {"type":"string"} }, "required": ["part"] } }
                ]}
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let res: Result<Value, String> = match name {
                    "sheet_bend_calc" => {
                        let t = args.get("thickness").and_then(Value::as_f64).unwrap_or(0.0);
                        let r = args.get("inside_radius").and_then(Value::as_f64).unwrap_or(0.0);
                        let a = args.get("angle_deg").and_then(Value::as_f64).unwrap_or(90.0);
                        let k = args.get("k_factor").and_then(Value::as_f64).unwrap_or(0.42);
                        compute_bend(t, r, a, k)
                            .map_err(|e| e.to_string())
                            .and_then(|c| serde_json::to_value(c).map_err(|e| e.to_string()))
                    }
                    "sheet_unfold" => {
                        serde_json::from_value::<SheetPart>(args.get("part").cloned().unwrap_or(Value::Null))
                            .map_err(|e| e.to_string())
                            .and_then(|p| unfold(&p).map_err(|e| e.to_string()))
                            .map(|fp| json!({ "pattern": fp, "dxf": fp.to_r12_dxf() }))
                    }
                    "sheet_fold" => {
                        serde_json::from_value::<SheetPart>(args.get("part").cloned().unwrap_or(Value::Null))
                            .map_err(|e| e.to_string())
                            .and_then(|p| fold(&p).map_err(|e| e.to_string()))
                            .map(|f| json!({ "watertight": f.watertight, "volume_mm3": f.volume_mm3, "analytic_cylinders": f.analytic_cylinders, "analytic_planes": f.analytic_planes }))
                    }
                    other => Err(format!("unknown tool '{other}'")),
                };
                let (payload, is_err) = match res {
                    Ok(v) => (v, false),
                    Err(e) => (json!({ "error": e }), true),
                };
                json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": { "content": [{ "type": "text", "text": payload.to_string() }], "isError": is_err }
                })
            }
            _ => json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "Method not found" } }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}
