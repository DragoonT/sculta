//! `sculta convert` subcommand implementation.

use sculta_core::convert::{
    export_loaded_to_file, load_scene_from_file, ConvertError, ConvertOptions, Encoding, Format,
    LoadedConversion, PartMode, UpAxis,
};
use sculta_core::{Pivot, Scene, Unit};
use sculta_lang::{eval_script_typed, Dialect};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use crate::{option_value, write_stdout_line};

pub(crate) fn run(args: &[String]) {
    let mut opts = ConvertOptions::new();
    let mut from_fmt_raw: Option<String> = None;
    let mut to_fmt: Option<Format> = None;
    let mut dialect = Dialect::Pipe;
    let mut as_json = false;
    let mut out_paths: Vec<PathBuf> = Vec::new();
    let mut positionals: Vec<String> = Vec::new();
    let mut options_ended = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--" if !options_ended => {
                options_ended = true;
                i += 1;
            }
            arg if options_ended => {
                positionals.push(arg.to_string());
                i += 1;
            }
            "--from" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --from requires a format (glb|gltf|obj|stl|3mf|ply|off|usda|usdz|dae|amf|x3d|wrl|fbx|vox|dxf|svg|blend|sculta)");
                    process::exit(2);
                };
                from_fmt_raw = Some(val.trim().trim_start_matches('.').to_ascii_lowercase());
                i += 2;
            }
            "--to" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!(
                        "ERR: --to requires a format (glb|gltf|obj|stl|3mf|ply|off|usda|usdz|dae|amf|x3d|wrl|vox|dxf|step|svg|png|blend|fbx)"
                    );
                    process::exit(2);
                };
                to_fmt = Some(Format::from_extension(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--dialect" | "-d" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                };
                dialect = Dialect::parse_name(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--from-unit" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --from-unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                };
                opts.from_unit = Some(Unit::parse(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--to-unit" | "--unit" | "-u" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: {} requires value (m|cm|mm|um|in|ft)", args[i]);
                    process::exit(2);
                };
                opts.to_unit = Some(Unit::parse(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--from-up" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --from-up requires value (auto|y|z)");
                    process::exit(2);
                };
                opts.from_up = UpAxis::parse(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--to-up" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --to-up requires value (auto|y|z)");
                    process::exit(2);
                };
                opts.to_up = UpAxis::parse(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--merge" => {
                opts.parts = PartMode::Merge;
                i += 1;
            }
            "--repair" => {
                opts.repair = true;
                i += 1;
            }
            "--ascii" => {
                opts.encoding = Encoding::Ascii;
                i += 1;
            }
            "--binary" => {
                opts.encoding = Encoding::Binary;
                i += 1;
            }
            "--extrude" => {
                let depth = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && d.abs() > 1e-9);
                let Some(depth) = depth else {
                    eprintln!("ERR: --extrude requires a non-zero finite thickness (e.g. 5.0)");
                    process::exit(2);
                };
                opts.extrude_depth = depth;
                i += 2;
            }
            "--section" => {
                let z = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|z| z.is_finite());
                let Some(z) = z else {
                    eprintln!("ERR: --section requires a finite Z elevation (e.g. 0.0)");
                    process::exit(2);
                };
                opts.section_z = Some(z);
                i += 2;
            }
            "--voxel-res" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --voxel-res requires an integer in 4..=128");
                    process::exit(2);
                };
                let res = val
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| (4..=128).contains(&n));
                let Some(res) = res else {
                    eprintln!("ERR: invalid --voxel-res '{val}': expected integer in 4..=128");
                    process::exit(2);
                };
                opts.voxel_res = res;
                i += 2;
            }
            "--pivot" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --pivot requires value (origin|center|base)");
                    process::exit(2);
                };
                opts.export_settings.pivot = Pivot::parse(val).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--smooth" => {
                let deg = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && *d >= 0.0);
                let Some(deg) = deg else {
                    eprintln!("ERR: --smooth requires an angle in degrees (e.g. 35; 0 = flat)");
                    process::exit(2);
                };
                opts.export_settings.smooth_deg = Some(deg.min(180.0));
                i += 2;
            }
            "--size" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                };
                let px = val.parse::<u32>().unwrap_or_else(|_| {
                    eprintln!(
                        "ERR: invalid --size '{val}': expected positive integer up to 4294967295"
                    );
                    process::exit(2);
                }) as usize;
                if px == 0 {
                    eprintln!("ERR: invalid --size '0': expected positive integer");
                    process::exit(2);
                }
                opts.render_size = px;
                i += 2;
            }
            "--view" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                };
                opts.render_view = val.to_string();
                i += 2;
            }
            "--out" | "-o" => {
                let Some(val) = option_value(args, i) else {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                };
                for part in val.split(',') {
                    let p = part.trim();
                    if p.is_empty() {
                        eprintln!("ERR: --out list contains an empty path ('{val}')");
                        process::exit(2);
                    }
                    out_paths.push(PathBuf::from(p));
                }
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            arg if arg.starts_with('-') => {
                eprintln!(
                    "ERR: unknown flag '{arg}' for `sculta convert`. Run `sculta help convert`."
                );
                process::exit(2);
            }
            arg => {
                positionals.push(arg.to_string());
                i += 1;
            }
        }
    }

    let (input_path, extra_out) = match positionals.len() {
        0 => {
            eprintln!("ERR: `sculta convert` requires an input file and at least one output path");
            process::exit(2);
        }
        1 => (PathBuf::from(&positionals[0]), None),
        2 => (
            PathBuf::from(&positionals[0]),
            Some(PathBuf::from(&positionals[1])),
        ),
        _ => {
            eprintln!(
                "ERR: unexpected extra positional argument '{}' (use --out/-o for multiple outputs)",
                positionals[2]
            );
            process::exit(2);
        }
    };
    if let Some(out) = extra_out {
        out_paths.push(out);
    }
    if out_paths.is_empty() {
        eprintln!("ERR: `sculta convert` requires an output path (positional or --out/-o)");
        process::exit(2);
    }

    let is_sculta_input = match from_fmt_raw.as_deref() {
        Some("sculta") => true,
        Some(_) => false,
        None => input_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("sculta")),
    };
    let from_fmt: Option<Format> = if is_sculta_input {
        None
    } else {
        from_fmt_raw.as_ref().map(|raw| {
            Format::from_extension(raw).unwrap_or_else(|e| {
                eprintln!("ERR: {e}");
                process::exit(2);
            })
        })
    };

    let fail_runtime = |err: ConvertError| -> ! {
        let msg = err.to_string();
        if as_json {
            write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
        } else {
            eprintln!("ERR: {msg}");
        }
        process::exit(1);
    };

    // Validate all output formats up front before replacing any file.
    let mut resolved_outputs: Vec<(PathBuf, Format)> = Vec::with_capacity(out_paths.len());
    for out in &out_paths {
        let fmt = match to_fmt {
            Some(f) => f,
            None => match Format::from_path(out) {
                Ok(f) => f,
                Err(e) => fail_runtime(e),
            },
        };
        if !fmt.can_export() {
            fail_runtime(ConvertError::FormatCannotExport { format: fmt });
        }
        resolved_outputs.push((out.clone(), fmt));
    }

    let t0 = Instant::now();
    let loaded = if is_sculta_input {
        let src = match std::fs::read_to_string(&input_path) {
            Ok(s) => s,
            Err(source) => fail_runtime(ConvertError::Io {
                path: input_path.display().to_string(),
                source,
            }),
        };
        let mut scene = Scene::new();
        scene.strict_manifold = false;
        if let Some(u) = opts.from_unit {
            scene.unit = u;
        }
        if let Err(e) = eval_script_typed(&mut scene, dialect, &src) {
            fail_runtime(ConvertError::Import(e.to_string()));
        }
        match LoadedConversion::from_scene(scene, "sculta", &opts) {
            Ok(l) => l,
            Err(e) => fail_runtime(e),
        }
    } else {
        match load_scene_from_file(&input_path, from_fmt, &opts) {
            Ok(l) => l,
            Err(e) => fail_runtime(e),
        }
    };

    let mut reports = Vec::with_capacity(resolved_outputs.len());
    for (out_path, fmt) in &resolved_outputs {
        match export_loaded_to_file(&loaded, out_path, Some(*fmt), &opts) {
            Ok(rep) => reports.push((out_path.clone(), rep)),
            Err(e) => fail_runtime(e),
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        if reports.len() == 1 {
            let (out_path, rep) = &reports[0];
            let mut val =
                serde_json::to_value(rep).expect("ConvertReport serialization is infallible");
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ok".into(), serde_json::json!(true));
                obj.insert("elapsed_ms".into(), serde_json::json!(elapsed_ms));
                obj.insert(
                    "input".into(),
                    serde_json::json!(input_path.display().to_string()),
                );
                obj.insert(
                    "output".into(),
                    serde_json::json!(out_path.display().to_string()),
                );
            }
            write_stdout_line(&val.to_string());
        } else {
            let outputs: Vec<serde_json::Value> = reports
                .iter()
                .map(|(out_path, rep)| {
                    let mut val = serde_json::to_value(rep)
                        .expect("ConvertReport serialization is infallible");
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "output".into(),
                            serde_json::json!(out_path.display().to_string()),
                        );
                    }
                    val
                })
                .collect();
            let summary = serde_json::json!({
                "ok": true,
                "elapsed_ms": elapsed_ms,
                "input": input_path.display().to_string(),
                "outputs": outputs,
            });
            write_stdout_line(&summary.to_string());
        }
    } else {
        for (idx, (out_path, rep)) in reports.iter().enumerate() {
            let wt = if rep.watertight { "ok" } else { "OPEN" };
            let prefix = if idx == 0 {
                format!("OK [{elapsed_ms:.2}ms]")
            } else {
                "  ".to_string()
            };
            write_stdout_line(&format!(
                "{prefix} {} -> {} ({} -> {}, up {} -> {}) parts={} V={} F={} WT={wt} NM={} B={} size=[{:.2},{:.2},{:.2}] -> {} ({} B)",
                rep.input_format,
                rep.output_format,
                rep.source_unit,
                rep.target_unit,
                rep.source_up,
                rep.target_up,
                rep.parts,
                rep.verts,
                rep.faces,
                rep.non_manifold_edges,
                rep.boundary_edges,
                rep.size[0],
                rep.size[1],
                rep.size[2],
                out_path.display(),
                rep.bytes_written,
            ));
        }
        for w in &loaded.warnings {
            eprintln!("WARN: {w}");
        }
    }
}
