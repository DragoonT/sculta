//! End-to-end CLI tests for `sculta convert` and expanded `sculta inspect` formats.

use std::path::PathBuf;
use std::process::Command;

fn sculta_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sculta")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("sculta_cli_convert_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn convert_help_and_usage_errors() {
    let help = Command::new(sculta_bin())
        .args(["help", "convert"])
        .output()
        .expect("run sculta help convert");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("sculta convert"));
    assert!(stdout.contains("--from-unit"));
    assert!(stdout.contains("--to-up"));

    let missing = Command::new(sculta_bin())
        .args(["convert"])
        .output()
        .expect("run sculta convert with no args");
    assert_eq!(missing.status.code(), Some(2));

    let bad_flag = Command::new(sculta_bin())
        .args(["convert", "--bogus-flag", "a.stl", "b.glb"])
        .output()
        .expect("run sculta convert with bad flag");
    assert_eq!(bad_flag.status.code(), Some(2));
}

#[test]
fn convert_positional_multi_output_units_axes_and_inspect() {
    let dir = temp_dir("e2e");
    let script = dir.join("assembly.sculta");
    let src_3mf = dir.join("assembly.3mf");
    std::fs::write(
        &script,
        "units(\"mm\")\nbase = box(40, 30, 5, z0=0)\npin = cyl(4, 12, z0=5)\n",
    )
    .expect("write script");

    // 1. Author multi-part 3MF via `sculta eval --scene`
    let eval_out = Command::new(sculta_bin())
        .args([
            "eval",
            "--scene",
            "--out",
            src_3mf.to_str().expect("utf8 path"),
            script.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run sculta eval");
    assert!(
        eval_out.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );

    // 2. Positional conversion: 3MF -> GLB (default unit/axis/part preservation)
    let out_glb = dir.join("assembly.glb");
    let conv1 = Command::new(sculta_bin())
        .args([
            "convert",
            src_3mf.to_str().expect("utf8"),
            out_glb.to_str().expect("utf8"),
        ])
        .output()
        .expect("run sculta convert 3mf -> glb");
    assert!(
        conv1.status.success(),
        "convert failed: {}",
        String::from_utf8_lossy(&conv1.stderr)
    );
    let stdout1 = String::from_utf8_lossy(&conv1.stdout);
    assert!(stdout1.contains("3mf -> glb"), "stdout: {stdout1}");
    assert!(stdout1.contains("parts=2"), "stdout: {stdout1}");
    assert!(stdout1.contains("WT=ok"), "stdout: {stdout1}");

    // 3. Multi-output single pass with --json: GLB -> glTF, PLY, OFF, STEP, SVG, PNG
    let out_gltf = dir.join("assembly.gltf");
    let out_ply = dir.join("assembly.ply");
    let out_off = dir.join("assembly.off");
    let out_step = dir.join("assembly.step");
    let out_svg = dir.join("assembly.svg");
    let out_png = dir.join("assembly.png");
    let multi_arg = format!(
        "{},{},{},{},{},{}",
        out_gltf.display(),
        out_ply.display(),
        out_off.display(),
        out_step.display(),
        out_svg.display(),
        out_png.display()
    );
    let conv_multi = Command::new(sculta_bin())
        .args([
            "convert",
            "--to-unit",
            "mm",
            "--pivot",
            "base",
            "--smooth",
            "35",
            "--size",
            "128",
            "--view",
            "iso",
            "--json",
            "-o",
            &multi_arg,
            out_glb.to_str().expect("utf8"),
        ])
        .output()
        .expect("run multi-output convert");
    assert!(
        conv_multi.status.success(),
        "multi convert failed: {}",
        String::from_utf8_lossy(&conv_multi.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&conv_multi.stdout).expect("parse multi convert json");
    assert_eq!(report["ok"], true);
    let outputs = report["outputs"].as_array().expect("outputs array");
    assert_eq!(outputs.len(), 6);
    for o in outputs {
        assert_eq!(o["target_unit"], "mm");
        assert_eq!(o["parts"], 2);
        assert_eq!(o["watertight"], true);
        assert!(o["bytes_written"].as_u64().unwrap_or(0) > 0);
    }

    // 4. Verify `sculta inspect` works on all newly supported formats (.gltf, .3mf, .ply, .off)
    for path in [&src_3mf, &out_gltf, &out_ply, &out_off] {
        let insp = Command::new(sculta_bin())
            .args([
                "inspect",
                "--unit",
                "mm",
                "--json",
                path.to_str().expect("utf8"),
            ])
            .output()
            .expect("run sculta inspect");
        assert!(
            insp.status.success(),
            "inspect {} failed: {}",
            path.display(),
            String::from_utf8_lossy(&insp.stderr)
        );
        let iv: serde_json::Value =
            serde_json::from_slice(&insp.stdout).expect("parse inspect json");
        assert_eq!(iv["ok"], true, "inspect {}", path.display());
        assert_eq!(
            iv["invariants"]["watertight"],
            true,
            "inspect {} watertight",
            path.display()
        );
    }

    // 5. Verify --merge flag collapses parts into 1
    let out_merged = dir.join("merged.glb");
    let conv_merge = Command::new(sculta_bin())
        .args([
            "convert",
            "--merge",
            "--json",
            out_gltf.to_str().expect("utf8"),
            out_merged.to_str().expect("utf8"),
        ])
        .output()
        .expect("run merge convert");
    assert!(conv_merge.status.success());
    let mv: serde_json::Value =
        serde_json::from_slice(&conv_merge.stdout).expect("parse merge json");
    assert_eq!(mv["ok"], true);
    assert_eq!(mv["parts"], 1);

    // 6. Verify invalid output format in multi-output rejects BEFORE creating earlier files
    let untouched = dir.join("should_not_exist.stl");
    let bad_multi = format!("{},{}", untouched.display(), dir.join("bad.3ds").display());
    let conv_bad = Command::new(sculta_bin())
        .args(["convert", "-o", &bad_multi, out_glb.to_str().expect("utf8")])
        .output()
        .expect("run bad convert");
    assert_eq!(conv_bad.status.code(), Some(1));
    assert!(
        !untouched.exists(),
        "earlier output must not be written when a later output format is unsupported"
    );

    // 7. Convert .sculta script directly to USD, USDZ, DAE, AMF, X3D, WRL, VOX, ASCII STL & 3D DXF
    let sculta_outs = [
        dir.join("from_script.usda"),
        dir.join("from_script.usdz"),
        dir.join("from_script.dae"),
        dir.join("from_script.amf"),
        dir.join("from_script.x3d"),
        dir.join("from_script.wrl"),
        dir.join("from_script.vox"),
        dir.join("from_script.stl"),
        dir.join("from_script.dxf"),
    ];
    let sculta_out_arg = sculta_outs
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(",");
    let conv_script = Command::new(sculta_bin())
        .args([
            "convert",
            "--ascii",
            "--voxel-res",
            "16",
            "--json",
            "-o",
            &sculta_out_arg,
            script.to_str().expect("utf8"),
        ])
        .output()
        .expect("run sculta convert on .sculta script");
    assert!(
        conv_script.status.success(),
        "sculta script convert failed: {}",
        String::from_utf8_lossy(&conv_script.stderr)
    );
    let sv: serde_json::Value =
        serde_json::from_slice(&conv_script.stdout).expect("parse script convert json");
    assert_eq!(sv["ok"], true);
    assert_eq!(sv["outputs"].as_array().expect("outputs").len(), 9);
    let ascii_stl = std::fs::read_to_string(dir.join("from_script.stl")).expect("read ascii stl");
    assert!(ascii_stl.starts_with("solid "));

    // 8. 3D -> 2D --section DXF -> 3D --extrude GLB roundtrip via CLI
    let sec_dxf = dir.join("slice.dxf");
    let ext_glb = dir.join("extruded.glb");
    let conv_sec = Command::new(sculta_bin())
        .args([
            "convert",
            "--section",
            "2.5",
            script.to_str().expect("utf8"),
            sec_dxf.to_str().expect("utf8"),
        ])
        .output()
        .expect("run section convert");
    assert!(
        conv_sec.status.success(),
        "section convert failed: {}",
        String::from_utf8_lossy(&conv_sec.stderr)
    );
    let conv_ext = Command::new(sculta_bin())
        .args([
            "convert",
            "--extrude",
            "10",
            "--json",
            sec_dxf.to_str().expect("utf8"),
            ext_glb.to_str().expect("utf8"),
        ])
        .output()
        .expect("run extrude convert");
    assert!(
        conv_ext.status.success(),
        "extrude convert failed: {}",
        String::from_utf8_lossy(&conv_ext.stderr)
    );
    let ev: serde_json::Value =
        serde_json::from_slice(&conv_ext.stdout).expect("parse extrude json");
    assert_eq!(ev["watertight"], true);

    let _ = std::fs::remove_dir_all(&dir);
}
