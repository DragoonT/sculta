//! sculta: Unix-composable headless 3D modeling CLI for AI agents.

use sculta_core::render::{render_view_bytes, PreviewFormat};
use sculta_core::{LintOptions, LintProfile, MeshInvariants, Scene, Unit};
use sculta_lang::{
    eval_script_typed, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF,
};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process;

mod camera;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Write one line to stdout, returning `false` cleanly when a downstream pipe (`head`, `grep -q`, etc.) closes early.
fn write_stdout_line(line: &str) -> bool {
    let mut out = io::stdout().lock();
    match writeln!(out, "{line}").and_then(|()| out.flush()) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("ERR: stdout write failed: {e}");
            process::exit(1);
        }
    }
}

const SCRIPT_OPTIONS: &str = "[--dialect|-d pipe|compact] [--unit|-u UNIT] [--strict|--no-strict] [--no-fs] [--allow-import-dir|--fs-root DIR] [--json] [--critique] [--profile general|mechanical|print] [--raw-box] [--contact-tolerance LEN] [--report-disjoint] [--scene] [--pivot origin|center|base] [--smooth DEG]";
const PREVIEW_OPTIONS: &str = "[--size PX] [--view quad|front|back|right|left|top|iso]";

const IMAGE: &str = if PreviewFormat::JPEG_ENABLED { "PNG|JPG|JPEG" } else { "PNG" };

fn command_usage(cmd: &str) -> Option<String> {
    let options = match cmd {
        "eval" | "lint" => format!(
            "{SCRIPT_OPTIONS} [--out|-o FILE] [--render {IMAGE}] [--draw SVG] {PREVIEW_OPTIONS} [file|-]"
        ),
        "render" => format!(
            "{SCRIPT_OPTIONS} (--out|-o|--render) {IMAGE} [--draw SVG] [{PREVIEW_OPTIONS} | --camera FILE] [file|-]"
        ),
        "draw" => format!(
            "{SCRIPT_OPTIONS} (--out|-o|--draw) SVG [--render {IMAGE}] {PREVIEW_OPTIONS} [file|-]"
        ),
        "inspect" => "[--unit|-u m|cm|mm|um|in|ft] [--yup|--no-yup] [--json] <file.(glb|obj|stl)>".into(),
        "spec" => "[--dialect|-d pipe|compact] [--topic|-t TOPIC | TOPIC] [--gbnf]".into(),
        "version" => return Some("sculta version | sculta --version | sculta -V".into()),
        _ => return None,
    };
    Some(format!("sculta {cmd} {options}"))
}

fn print_help() {
    let general_gap = LintOptions::for_profile(LintProfile::General).grazing_ratio;
    let mechanical_gap = LintOptions::for_profile(LintProfile::Mechanical).grazing_ratio;
    let usage = ["eval", "lint", "render", "draw", "inspect", "spec", "version"]
        .iter()
        .filter_map(|cmd| command_usage(cmd))
        .collect::<Vec<_>>()
        .join("\n  ");
    write_stdout_line(&format!(
        "sculta {VERSION} — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\n\
         USAGE:\n  {usage}\n  sculta help [subcommand]\n  sculta --help\n\n\
         KEY OPTIONS:\n\
           --scene               Export/render/draw ALL named parts together\n\
                                 (default without --scene exports ONLY the last-modified part)\n\
           --out, -o FILE        Write a mesh or {IMAGE}. Repeat or separate paths with commas for eval and lint.\n\
           --render {IMAGE}          Render studio preview (combine with --scene for full assembly)\n\
           --view VIEW           Preview angle: quad|front|back|right|left|top|iso (default: quad)\n\
           --size PX             Preview image size in pixels (default: 512)\n\
           --camera FILE         Render one JSON camera frame (eye, target, up, width, height,\n\
                                 and ortho_height or fov_y_degrees)\n\
           --draw SVG            Emit 3-view orthographic blueprint SVG (combine with --scene for full assembly)\n\
           --unit, -u UNIT       Model unit: m|cm|mm|um|in|ft (default: m)\n\
           --strict/--no-strict  Enforce watertight manifold geometry and reject perturbed Boolean results (default: --strict)\n\
           --critique            Run deterministic craftsmanship lint & assembly contact checks\n\
           --contact-tolerance L Absolute NEAR_GAP window in model units\n\
                                 (default: {general_gap:e} * each pair's bounding-box diagonal, {mechanical_gap:e} with --profile mechanical|print)\n\
           --report-disjoint     Also list DISJOINT pairs in the contact graph\n\
           --json                Emit machine-readable JSON observation to stdout\n\
           --pivot MODE          glTF node origin for every part: origin|center|base (default: origin)\n\
           --smooth DEG          Default auto-smooth angle for parts that never call smooth()/flat() (0 = flat)\n\
         \n\
         EXAMPLES:\n\
           sculta eval --scene --out scene.glb --render preview.png scene.sculta\n\
           sculta spec --topic deform     # also: curves, uv, remesh, scene\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed"
    ));
}

// A following flag cannot be an option value. Leave negative numbers and "-" alone.
fn option_value(args: &[String], i: usize) -> Option<&str> {
    let value = args.get(i + 1)?;
    if value.starts_with("--") || matches!(value.as_bytes(), [b'-', c] if c.is_ascii_alphabetic()) {
        return None;
    }
    Some(value)
}

fn set_input_file(input: &mut Option<String>, arg: &str) {
    if input.is_some() {
        eprintln!("ERR: unexpected extra input file '{arg}' (only one script file is accepted)");
        process::exit(2);
    }
    *input = Some(arg.to_string());
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "--help" | "-h")
}

fn unknown_command(cmd: &str) -> ! {
    if cmd == "docs" {
        eprintln!("ERR: unknown subcommand 'docs'. Run `sculta spec` for the language reference or `sculta --help` for usage.");
    } else {
        eprintln!("ERR: unknown subcommand '{cmd}'. Run `sculta --help`.");
    }
    process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_help();
        return;
    };
    if is_help(cmd)
        || (cmd == "help" && args.get(1).is_none_or(|arg| is_help(arg) || arg == "help"))
    {
        print_help();
        return;
    }
    let help_flag = args[1..].iter().take_while(|arg| arg.as_str() != "--").any(|arg| is_help(arg));
    if cmd == "help" || (!matches!(cmd, "--version" | "-V") && help_flag) {
        let topic = if cmd == "help" { &args[1] } else { cmd };
        let usage = command_usage(topic).unwrap_or_else(|| unknown_command(topic));
        write_stdout_line(&format!("USAGE:\n  {usage}\n\n  -h, --help  Print this help"));
        return;
    }

    match cmd {
        "version" | "--version" | "-V" => {
            write_stdout_line(&format!("sculta {VERSION}"));
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `sculta spec`. Run `sculta --help`.");
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `sculta spec`. Run `sculta --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => {
                        write_stdout_line(s);
                    }
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                write_stdout_line(SPEC_PIPE_GBNF);
            } else {
                write_stdout_line(match dialect {
                    Dialect::Pipe => SPEC_PIPE,
                    Dialect::Compact => SPEC_COMPACT,
                });
            }
            return;
        }
        "inspect" => {
            let mut unit = Unit::default();
            let mut as_json = false;
            let mut yup: Option<bool> = None;
            let mut mesh_file: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--unit" | "-u" => {
                        if option_value(&args, i).is_none() {
                            eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                            process::exit(2);
                        }
                        unit = Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    "--yup" => {
                        yup = Some(true);
                        i += 1;
                    }
                    "--no-yup" => {
                        yup = Some(false);
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `sculta inspect`. Run `sculta --help`.");
                        process::exit(2);
                    }
                    arg if mesh_file.is_none() => {
                        mesh_file = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected extra argument '{arg}' for `sculta inspect`");
                        process::exit(2);
                    }
                }
            }
            let Some(path_str) = mesh_file else {
                eprintln!("ERR: `sculta inspect` requires a mesh file (.glb, .obj, or .stl)");
                process::exit(2);
            };
            let path = PathBuf::from(&path_str);
            let t0 = std::time::Instant::now();
            let mut scene = Scene::new();
            scene.unit = unit;
            // A GLB with several nodes is welded node by node, as `eval --scene` wrote it, so two
            // parts that touch do not share a vertex and each node is checked on its own.
            let is_glb = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb"));
            let loaded = match is_glb.then(|| scene.load_glb_parts(&path_str, yup)) {
                Some(Ok(parts)) => {
                    let mut parts = parts.into_iter();
                    let (name, mut mesh) = parts.next().expect("successful GLB import has a mesh");
                    let mut invs = Vec::new();
                    if !parts.as_slice().is_empty() {
                        invs.push((name, MeshInvariants::compute(&mesh)));
                        for (name, part) in parts {
                            invs.push((name, MeshInvariants::compute(&part)));
                            mesh.append_mesh(&part);
                        }
                    }
                    Ok((mesh, invs))
                }
                // Helper-only GLBs have no visual nodes. Keep the original mesh import for them.
                _ => scene.load_asset_mesh_with_opts(&path_str, yup).map(|mesh| (mesh, Vec::new())),
            };
            match loaded {
                Ok((mesh, part_invs)) => {
                    let inv = MeshInvariants::compute(&mesh);
                    let feats = sculta_core::features::extract_features(&mesh);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("mesh");
                    // One line per node; the tags line is left out, it only repeats `imported`.
                    let part_lines: String = part_invs
                        .iter()
                        .filter_map(|(n, i)| Some(format!("\n  {}", i.summary_line(n).lines().next()?)))
                        .collect();
                    let text = format!(
                        "OK [{ms:.2}ms]\n{}{part_lines}\n{}",
                        inv.summary_line(name),
                        feats.summary(name, unit)
                    );
                    if as_json {
                        let mut report = serde_json::json!({
                            "ok": true,
                            "elapsed_ms": ms,
                            "part": name,
                            "unit": unit.symbol(),
                            "invariants": inv,
                            "features": feats,
                            "text": text,
                        });
                        if !part_invs.is_empty() {
                            report["parts"] = part_invs
                                .iter()
                                .map(|(n, i)| serde_json::json!({ "name": n, "invariants": i }))
                                .collect();
                        }
                        write_stdout_line(&report.to_string());
                    } else {
                        write_stdout_line(&text);
                    }
                }
                Err(e) => {
                    if as_json {
                        write_stdout_line(&serde_json::json!({ "ok": false, "error": e }).to_string());
                    } else {
                        eprintln!("ERR: {e}");
                    }
                    process::exit(1);
                }
            }
            return;
        }
        "eval" | "lint" | "render" | "draw" => {}
        other => unknown_command(other),
    }

    let is_lint_cmd = args[0] == "lint";
    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut export_settings = sculta_core::ExportSettings::default();
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut critique = is_lint_cmd;
    let mut lint_profile = LintProfile::General;
    let mut include_raw_box = false;
    let mut contact_tolerance: Option<f64> = None;
    let mut report_disjoint = false;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_paths: Vec<PathBuf> = Vec::new();
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut render_view: String = "quad".into();
    let mut camera_path = None;
    let mut preset_option = false;
    let mut in_file: Option<String> = None;
    let mut options_ended = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--" if !options_ended => {
                options_ended = true;
                i += 1;
            }
            arg if options_ended => {
                set_input_file(&mut in_file, arg);
                i += 1;
            }
            "--dialect" | "-d" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    for part in args[i + 1].split(',') {
                        let p = part.trim();
                        if p.is_empty() {
                            eprintln!("ERR: --out list contains an empty path ('{}')", args[i + 1]);
                            process::exit(2);
                        }
                        out_paths.push(PathBuf::from(p));
                    }
                }
                i += 2;
            }
            "--render" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --render requires {IMAGE} path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--camera" if is_render_cmd => {
                camera_path = Some(PathBuf::from(option_value(&args, i).unwrap_or_else(|| {
                    eprintln!("ERR: --camera requires a JSON file");
                    process::exit(2)
                })));
                i += 2;
            }
            "--size" => {
                preset_option = true;
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse::<u32>().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}': expected positive integer up to 4294967295", args[i + 1]);
                    process::exit(2);
                }) as usize;
                if render_size == 0 {
                    eprintln!("ERR: invalid --size '0': expected positive integer");
                    process::exit(2);
                }
                i += 2;
            }
            "--view" => {
                preset_option = true;
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: {} requires a directory path", args[i]);
                    process::exit(2);
                }
                fs_import_root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--critique" => {
                critique = true;
                i += 1;
            }
            "--profile" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --profile requires value (general|mechanical|print)");
                    process::exit(2);
                }
                lint_profile = LintProfile::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                critique = true;
                i += 2;
            }
            "--raw-box" => {
                include_raw_box = true;
                i += 1;
            }
            "--contact-tolerance" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --contact-tolerance requires a length in model units");
                    process::exit(2);
                }
                match args[i + 1].parse::<f64>() {
                    Ok(t) if t.is_finite() && t > 0.0 => contact_tolerance = Some(t),
                    _ => {
                        eprintln!(
                            "ERR: --contact-tolerance must be a positive finite length (got '{}')",
                            args[i + 1]
                        );
                        process::exit(2);
                    }
                }
                i += 2;
            }
            "--report-disjoint" => {
                report_disjoint = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            "--pivot" => {
                if option_value(&args, i).is_none() {
                    eprintln!("ERR: --pivot requires value (origin|center|base)");
                    process::exit(2);
                }
                export_settings.pivot = sculta_core::Pivot::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--smooth" => {
                let deg = args.get(i + 1).and_then(|v| v.parse::<f64>().ok()).filter(|d| d.is_finite() && *d >= 0.0);
                let Some(deg) = deg else {
                    eprintln!("ERR: --smooth requires an angle in degrees (e.g. 35; 0 = flat)");
                    process::exit(2);
                };
                export_settings.smooth_deg = Some(deg.min(180.0));
                i += 2;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                eprintln!("ERR: unknown flag '{arg}'. Run `sculta --help`.");
                process::exit(2);
            }
            arg => {
                set_input_file(&mut in_file, arg);
                i += 1;
            }
        }
    }

    if is_render_cmd && render_path.is_none() {
        eprintln!("ERR: `sculta render` requires `--out preview.png`");
        process::exit(2);
    }
    if preset_option && camera_path.is_some() {
        eprintln!("ERR: --camera supplies both view and image dimensions");
        process::exit(2)
    }
    if is_draw_cmd && draw_path.is_none() {
        eprintln!("ERR: `sculta draw` requires `--out blueprint.svg`");
        process::exit(2);
    }
    if let Some(ref path) = render_path {
        if PreviewFormat::from_path(path).is_none() {
            let flag = if is_render_cmd { "--out" } else { "--render" };
            let extra = if PreviewFormat::JPEG_ENABLED { " or a .jpg/.jpeg path" } else { "" };
            eprintln!("ERR: {flag} expects a .png path{extra} (got '{}')", path.display());
            process::exit(2);
        }
    }
    if let Some(ref svg) = draw_path {
        require_extension(if is_draw_cmd { "--out" } else { "--draw" }, svg, "svg");
    }

    let fail_io = |msg: String| -> ! {
        if as_json {
            write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
        } else {
            eprintln!("ERR: {msg}");
        }
        process::exit(1);
    };

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                fail_io(format!("stdin read failed: {e}"));
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => fail_io(format!("cannot read '{path}': {e}")),
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    // Script statements `pivot(...)` / `smooth(...)` override these command-line defaults.
    scene.export_settings = export_settings;
    if let Some(u) = unit {
        scene.unit = u;
    }

    match eval_script_typed(&mut scene, dialect, &src) {
        Ok(mut obs) => {
            let total_objs = scene.part_names().len() + scene.total_instance_count();
            let wrote_any = !out_paths.is_empty() || render_path.is_some() || draw_path.is_some();
            if !export_scene && wrote_any && total_objs > 1 {
                let last = scene.last_part_name().unwrap_or("last");
                let note = format!(
                    "scene has {total_objs} objects, but exported/rendered only the last part ('{last}') because --scene was not set. Pass --scene to export/render all {total_objs} objects together."
                );
                eprintln!("NOTE: {note}");
                // A caller that reads only the JSON on stdout must see it too.
                if as_json {
                    obs.warnings.push(note);
                }
            }
            if export_scene && wrote_any {
                let helpers = scene.consumed_helper_names();
                if !helpers.is_empty() {
                    eprintln!(
                        "NOTE: --scene includes {} consumed helper part(s) [{}]; prefix helpers with '_' or call del() to omit them from multi-part exports.",
                        helpers.len(),
                        helpers.join(", ")
                    );
                }
            }
            let fail_output = |msg: String| -> ! {
                if as_json {
                    write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
                } else {
                    eprintln!("ERR: {msg}");
                }
                process::exit(1);
            };
            for out in out_paths.iter().chain(render_path.iter()) {
                if let Some(format) = PreviewFormat::from_path(out) {
                    let res = if let Some(ref path) = camera_path {
                        let mesh = if export_scene { scene.scene_mesh_view() } else { scene.mesh_view(None) }
                            .unwrap_or_else(|e| fail_output(format!("render failed: {e}")));
                        camera::render(&mesh, path, format)
                    } else if export_scene {
                        scene.render_scene_preview(render_size, &render_view, Default::default(), format)
                            .map_err(|e| e.to_string())
                    } else {
                        let mesh = scene.mesh_view(None)
                            .unwrap_or_else(|e| fail_output(format!("render failed: {e}")));
                        render_view_bytes(&mesh, render_size, &render_view, format)
                    }
                    .and_then(|bytes| std::fs::write(out, bytes).map_err(|e| format!("write {}: {e}", out.display())));
                    if let Err(e) = res {
                        fail_output(format!("render failed: {e}"));
                    }
                } else if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        fail_output(format!("scene export failed: {e}"));
                    }
                } else if let Err(e) = scene.export(out, None) {
                    fail_output(format!("export failed: {e}"));
                }
            }
            if let Some(ref svg) = draw_path {
                let res = if export_scene {
                    scene.export_blueprint_svg_scene(svg)
                } else {
                    scene.export_blueprint_svg(svg, None)
                };
                if let Err(e) = res {
                    fail_output(format!("draw failed: {e}"));
                }
            }
            let lint_report = if critique {
                let mut opts = LintOptions::for_profile(lint_profile);
                opts.include_raw_box = include_raw_box;
                opts.contact_tolerance = contact_tolerance;
                opts.report_disjoint = report_disjoint;
                Some(scene.lint(opts))
            } else {
                None
            };
            if is_lint_cmd {
                let rep = lint_report.expect("is_lint_cmd forces critique = true");
                if as_json {
                    let mut value = serde_json::to_value(&rep).expect("LintReport serialization is infallible");
                    if let Some(obj) = value.as_object_mut() {
                        obj.insert("warnings".into(), serde_json::json!(obs.warnings));
                        obj.insert("boolean_approximate".into(), serde_json::json!(obs.boolean_approximate));
                    }
                    write_stdout_line(&value.to_string());
                } else {
                    write_stdout_line(&rep.full_text());
                    for warning in &obs.warnings {
                        eprintln!("WARN: {warning}");
                    }
                }
            } else if as_json {
                if let Some(rep) = lint_report {
                    let mut val = serde_json::to_value(&obs)
                        .expect("Observation serialization is infallible");
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "lint".into(),
                            serde_json::to_value(&rep)
                                .expect("LintReport serialization is infallible"),
                        );
                    }
                    write_stdout_line(&val.to_string());
                } else {
                    write_stdout_line(
                        &serde_json::to_string(&obs)
                            .expect("Observation serialization is infallible"),
                    );
                }
            } else if write_stdout_line(&obs.text) {
                if let Some(rep) = lint_report {
                    if let Some(crit) = rep.critique_text() {
                        write_stdout_line(&crit);
                    }
                }
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            let msg = e.to_string();
            if as_json {
                write_stdout_line(&serde_json::json!({ "ok": false, "error": msg }).to_string());
            } else {
                eprintln!("ERR: {msg}");
            }
            if strict && e.is_invariant_violation() {
                process::exit(3);
            }
            process::exit(1);
        }
    }
}

/// Exit with a usage error unless `path` ends in `.{ext}` (any case).
fn require_extension(flag: &str, path: &Path, ext: &str) {
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)) {
        eprintln!("ERR: {flag} expects a .{ext} path (got '{}')", path.display());
        process::exit(2);
    }
}
