//! `--pivot` / `--smooth` export defaults on `sculta eval`.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn run_sculta(args: &[&str], stdin_data: &str) -> (i32, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta binary");
    // On a usage error sculta exits before it reads the script, and the write then meets a closed pipe.
    if let Err(e) = child.stdin.as_mut().expect("test setup").write_all(stdin_data.as_bytes()) {
        assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
    }
    let out = child.wait_with_output().expect("test setup");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn tmp_glb(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sculta_cli_flags_{tag}_{}.glb", std::process::id()))
}

fn glb_json(path: &PathBuf) -> serde_json::Value {
    let glb = std::fs::read(path).expect("test setup");
    let _ = std::fs::remove_file(path);
    let len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
    serde_json::from_slice(&glb[20..20 + len]).expect("test setup")
}

#[test]
fn pivot_flag_sets_the_default_and_scripts_can_override_it() {
    let out = tmp_glb("base");
    let (code, err) = run_sculta(
        &["eval", "--strict", "--scene", "--pivot", "base", "--smooth", "35", "--out", out.to_str().unwrap(), "-"],
        "crate = box(2, 2, 1) | move(0, 0, 3)\n",
    );
    assert_eq!(code, 0, "{err}");
    let json = glb_json(&out);
    assert_eq!(json["nodes"][0]["translation"], serde_json::json!([0.0, 2.5, 0.0]));
    assert_eq!(json["nodes"][0]["extras"]["sculta"]["pivot"], "base");
    assert_eq!(json["asset"]["extras"]["sculta_version"], env!("CARGO_PKG_VERSION"));

    let out = tmp_glb("override");
    let (code, err) = run_sculta(
        &["eval", "--scene", "--pivot", "base", "--out", out.to_str().unwrap(), "-"],
        "pivot(\"origin\")\ncrate = box(2, 2, 1) | move(0, 0, 3)\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(glb_json(&out)["nodes"][0].get("translation").is_none(), "script pivot(\"origin\") wins over --pivot");
}

#[test]
fn invalid_export_flag_values_exit_2() {
    for args in [
        &["eval", "--pivot", "sideways", "-"][..],
        &["eval", "--pivot"][..],
        &["eval", "--smooth", "-5", "-"][..],
        &["eval", "--smooth", "soft", "-"][..],
    ] {
        let (code, err) = run_sculta(args, "a = box(1, 1, 1)\n");
        assert_eq!(code, 2, "{args:?} should be a usage error: {err}");
    }
}

#[test]
fn issue_393_eval_accepts_repeated_and_comma_separated_out_flags() {
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let out_glb = dir.join(format!("sculta_multi_out_{pid}.glb"));
    let out_stl = dir.join(format!("sculta_multi_out_{pid}.stl"));
    let out_obj = dir.join(format!("sculta_multi_out_{pid}.obj"));
    let comma_arg = format!("{},{},{}", out_glb.display(), out_stl.display(), out_obj.display());

    // Repeated --out
    let (code, err) = run_sculta(
        &[
            "eval",
            "--strict",
            "--out",
            out_glb.to_str().unwrap(),
            "--out",
            out_stl.to_str().unwrap(),
            "--out",
            out_obj.to_str().unwrap(),
            "-",
        ],
        "b = box(1, 1, 1)\n",
    );
    assert_eq!(code, 0, "{err}");
    assert!(out_glb.exists() && out_stl.exists() && out_obj.exists());
    for p in [&out_glb, &out_stl, &out_obj] {
        let _ = std::fs::remove_file(p);
    }

    // Comma-separated --out
    let (code, err) = run_sculta(&["eval", "--strict", "--out", &comma_arg, "-"], "b = box(1, 1, 1)\n");
    assert_eq!(code, 0, "{err}");
    assert!(out_glb.exists() && out_stl.exists() && out_obj.exists());
    for p in [&out_glb, &out_stl, &out_obj] {
        let _ = std::fs::remove_file(p);
    }

    // Empty entry in --out list exits with code 2.
    let (code, _) = run_sculta(&["eval", "--out", "a.glb,", "-"], "b = box(1, 1, 1)\n");
    assert_eq!(code, 2);
}

#[test]
fn json_output_says_when_only_the_last_part_was_written() {
    let export_json = |cmd: &str, extra: &[&str], tag: &str| {
        let out = tmp_glb(tag);
        let mut args = vec![cmd, "--json", "--out", out.to_str().unwrap()];
        args.extend_from_slice(extra);
        args.push("-");
        let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn sculta binary");
        child
            .stdin
            .as_mut()
            .expect("test setup")
            .write_all(b"a = box(1,1,1)\nb = box(1,1,1, at=(3,0,0))\n")
            .expect("test setup");
        let res = child.wait_with_output().expect("test setup");
        let _ = std::fs::remove_file(&out);
        assert_eq!(res.status.code(), Some(0));
        let json: serde_json::Value = serde_json::from_slice(&res.stdout).expect("one JSON object");
        json
    };
    for cmd in ["eval", "lint"] {
        let json = export_json(cmd, &[], "last_part");
        let warnings = json["warnings"].as_array().expect("warnings array");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].as_str().unwrap().contains("only the last part ('b')"));
        let scene = export_json(cmd, &["--scene"], "whole_scene");
        assert!(scene["warnings"].is_null() || scene["warnings"] == serde_json::json!([]));
    }
}

#[test]
fn unsupported_later_format_preserves_existing_output() {
    let saved = tmp_glb("preserved");
    let bad = saved.with_extension("fbx");
    std::fs::write(&saved, b"previous export").expect("write fixture");
    for mode in ["--strict", "--scene"] {
        let paths = format!("{},{}", saved.display(), bad.display());
        let (code, err) = run_sculta(&["eval", mode, "-o", &paths], "p = box(1,1,1)\n");
        assert_eq!(code, 1, "{err}");
        assert!(err.contains(&bad.display().to_string()) && err.contains("export .glb"), "{err}");
        assert_eq!(std::fs::read(&saved).expect("read fixture"), b"previous export");
        assert!(!bad.exists());
    }
    std::fs::remove_file(saved).expect("remove fixture");
}

#[test]
fn issue_808_cli_export_note_lists_omitted_parts_and_instances() {
    let out_mix = tmp_glb("808_mix");
    let (code, err) = run_sculta(
        &["eval", "--strict", "--out", out_mix.to_str().unwrap(), "-"],
        "a = box(1,1,1)\n_s = box(0.5,0.5,0.5)\ninst(_s, at=[(2,0,0), (4,0,0)])\n",
    );
    let _ = std::fs::remove_file(&out_mix);
    assert_eq!(code, 0, "{err}");
    assert!(
        err.contains("only the last part ('a')")
            && err.contains("omitted: s_0, s_1")
            && err.contains("--scene"),
        "{err}"
    );

    let out_inst = tmp_glb("808_instonly");
    let (code, err) = run_sculta(
        &["eval", "--strict", "--out", out_inst.to_str().unwrap(), "-"],
        "_s = box(0.5,0.5,0.5)\ninst(_s, at=[(2,0,0), (4,0,0)])\n",
    );
    let _ = std::fs::remove_file(&out_inst);
    assert_eq!(code, 0, "{err}");
    assert!(!err.contains("NOTE:"), "instance-only scene already exports all instances: {err}");
}

#[test]
fn issue_849_public_mesh_list_warns_even_when_empty_scene_export_fails() {
    let out_obj = std::env::temp_dir().join(format!(
        "sculta_issue_849_empty_list_{}.obj",
        std::process::id()
    ));
    let script = "post = [cyl(0.2, 2, at=(x,0,0)) for x in range(3)]\n";
    let (code, err) = run_sculta(
        &["eval", "--scene", "--out", out_obj.to_str().unwrap(), "-"],
        script,
    );
    let _ = std::fs::remove_file(&out_obj);
    assert_eq!(code, 1, "exporting a list-only scene should exit 1: {err}");
    assert!(
        err.contains("WARN:") && err.contains("holds a list of meshes") && err.contains("union([...])"),
        "expected mesh-list warning before EmptyScene error, got:\n{err}"
    );
    assert!(
        err.contains("scene has no parts to export"),
        "expected EmptyScene error, got:\n{err}"
    );

    let out_json = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args([
            "eval",
            "--scene",
            "--json",
            "--out",
            out_obj.to_str().unwrap(),
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn sculta");
    {
        let mut child = out_json;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(script.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        let json: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("valid json error payload");
        assert_eq!(json["ok"], false);
        let warnings = json["warnings"].as_array().expect("warnings array in JSON error");
        assert!(
            warnings
                .iter()
                .any(|w| w.as_str().is_some_and(|s| s.contains("holds a list of meshes"))),
            "expected mesh-list warning in JSON error: {json}"
        );
    }
}
