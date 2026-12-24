//! CLI and opt-in stdio MCP server for `sculta-fem`.

use sculta_fem::{list_materials, solve_static_fem, BoundaryPlane, FemOptions};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    match cmd {
        "materials" => {
            println!(
                "{}",
                serde_json::to_string_pretty(list_materials()).unwrap_or_default()
            );
        }
        "check" => {
            if args.len() < 7 {
                eprintln!(
                    "usage: sculta-fem check <mesh.stl|glb|obj> <material> <fixed_plane> <load_plane> <fx> <fy> <fz>"
                );
                std::process::exit(2);
            }
            let path = &args[1];
            let ext = Path::new(path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("stl");
            let bytes = std::fs::read(path).unwrap_or_else(|e| {
                eprintln!("failed to read {path}: {e}");
                std::process::exit(1);
            });
            let mesh = sculta_core::import::import_mesh_bytes(&bytes, ext).unwrap_or_else(|e| {
                eprintln!("failed to import {path}: {e}");
                std::process::exit(1);
            });
            let fixed = BoundaryPlane::parse(&args[3]).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
            let load_face = BoundaryPlane::parse(&args[4]).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
            let fx: f64 = args[5].parse().unwrap_or(0.0);
            let fy: f64 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let fz: f64 = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let opts = FemOptions {
                material: args[2].clone(),
                fixed,
                load_face,
                force_n: [fx, fy, fz],
                max_grid_cells: 20,
                min_grid_cells: 2,
                scale_to_mm: 1.0,
                target_safety_factor: 2.0,
            };
            match solve_static_fem(&mesh, &opts) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default()),
                Err(e) => {
                    eprintln!("FEM error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "mcp" => {
            if let Err(e) = run_mcp_stdio() {
                eprintln!("mcp error: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            println!("sculta-fem: materials | check <mesh> <mat> <fixed> <load> <fx> <fy> <fz> | mcp");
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
                "result": { "protocolVersion": "2024-11-05", "capabilities": { "tools": {} }, "serverInfo": { "name": "sculta-fem", "version": env!("CARGO_PKG_VERSION") } }
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "tools": [
                    { "name": "fem_materials", "description": "List built-in isotropic materials (Young's modulus, Poisson's ratio, yield strength, density).", "inputSchema": { "type": "object", "properties": {} } },
                    { "name": "fem_check", "description": "Run a static linear-elastic 3D FEM stress/deflection check on a mesh file (.stl/.glb/.obj/.3mf).", "inputSchema": { "type": "object", "properties": { "path": {"type":"string"}, "material": {"type":"string"}, "fixed": {"type":"string"}, "load_face": {"type":"string"}, "force_n": {"type":"array","items":{"type":"number"}}, "max_grid_cells": {"type":"integer"}, "target_safety_factor": {"type":"number"} }, "required": ["path", "material", "fixed", "load_face", "force_n"] } }
                ]}
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let res: Result<Value, String> = match name {
                    "fem_materials" => serde_json::to_value(list_materials()).map_err(|e| e.to_string()),
                    "fem_check" => (|| -> Result<Value, String> {
                        let path = args.get("path").and_then(Value::as_str).ok_or("missing path")?;
                        let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("stl");
                        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
                        let mesh = sculta_core::import::import_mesh_bytes(&bytes, ext)?;
                        let opts: FemOptions = serde_json::from_value(args.clone()).map_err(|e| e.to_string())?;
                        let rep = solve_static_fem(&mesh, &opts).map_err(|e| e.to_string())?;
                        serde_json::to_value(rep).map_err(|e| e.to_string())
                    })(),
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
