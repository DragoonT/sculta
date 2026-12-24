//! Tests for RFC-012 Part 3 / issue #814: opt-in bore and bolt-circle callouts in `sculta draw`.

use sculta_core::{
    render::{render_blueprint_svg_string_with_options, render_blueprint_svg_string_with_unit},
    BlueprintOptions, FitCalloutSpec, Scene, Unit,
};
use sculta_lang::{eval_script, Dialect};
use std::process::Command;

const FLANGE_SCRIPT: &str = r#"
units("mm")
flange = cyl(24, 8, segs=48)
  | cut(cyl(10, 16, segs=32))
  | cut(cyl(2.5, 16, segs=24), at=[(18*cos(2*pi*i/4), 18*sin(2*pi*i/4), 0) for i in range(4)])
"#;

#[test]
fn issue_814_default_svg_bytes_unchanged_and_opt_in_callouts_work() {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, FLANGE_SCRIPT).expect("eval flange");
    let mesh = scene.get_part("flange").expect("flange part");

    // 1. Default SVG bytes are strictly identical and emit NO callouts or fits.
    let svg_legacy =
        render_blueprint_svg_string_with_unit(mesh, "flange", Unit::Millimeter).expect("legacy");
    let svg_default_opts = render_blueprint_svg_string_with_options(
        mesh,
        "flange",
        Unit::Millimeter,
        &BlueprintOptions::default(),
    )
    .expect("default opts");
    assert_eq!(svg_legacy, svg_default_opts);
    assert!(!svg_legacy.contains("feature-callouts"));
    assert!(!svg_legacy.contains("bolt circle"));
    assert!(!svg_legacy.contains('Ø'));

    // 2. Opt-in feature callouts emit Ø20 bore + "4 × Ø5 on Ø36 bolt circle" with NO fit designation.
    let svg_callouts = render_blueprint_svg_string_with_options(
        mesh,
        "flange",
        Unit::Millimeter,
        &BlueprintOptions {
            feature_callouts: true,
            fit_callouts: Vec::new(),
        },
    )
    .expect("callouts");
    assert!(
        svg_callouts.contains(">Ø20<"),
        "expected center bore Ø20 callout in SVG"
    );
    assert!(
        svg_callouts.contains(">4 × Ø5 on Ø36 bolt circle<"),
        "expected bolt-circle callout in SVG"
    );
    assert!(
        !svg_callouts.contains("H7"),
        "fit designation must NOT appear unless supplied by the designer"
    );

    // 3. Opt-in designer-supplied fit designation attaches ONLY to the targeted bore.
    let svg_fit = render_blueprint_svg_string_with_options(
        mesh,
        "flange",
        Unit::Millimeter,
        &BlueprintOptions {
            feature_callouts: true,
            fit_callouts: vec![FitCalloutSpec::parse("H7").unwrap()],
        },
    )
    .expect("fit callout");
    assert!(
        svg_fit.contains(">Ø20 H7<"),
        "expected designer fit H7 on primary bore Ø20"
    );
    assert!(
        svg_fit.contains(">4 × Ø5 on Ø36 bolt circle<"),
        "bolt-circle holes must not receive primary bore fit"
    );

    // 4. End-to-end CLI `sculta draw` verification (default vs --callouts vs --fit).
    let bin = env!("CARGO_BIN_EXE_sculta");
    let dir = std::env::temp_dir().join(format!("sculta_draw_814_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let script_path = dir.join("flange.sculta");
    std::fs::write(&script_path, FLANGE_SCRIPT).unwrap();

    let svg_plain_path = dir.join("plain.svg");
    let svg_callouts_path = dir.join("callouts.svg");
    let svg_fit_path = dir.join("fit.svg");

    let run = |extra: &[&str], out: &std::path::Path| {
        let mut cmd = Command::new(bin);
        cmd.arg("draw")
            .arg("--out")
            .arg(out)
            .args(extra)
            .arg(&script_path);
        let output = cmd.output().expect("run sculta draw");
        assert!(
            output.status.success(),
            "sculta draw failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        std::fs::read_to_string(out).expect("read svg")
    };

    let cli_plain = run(&[], &svg_plain_path);
    assert_eq!(
        cli_plain, svg_legacy,
        "CLI default SVG bytes must not change"
    );

    let cli_callouts = run(&["--callouts"], &svg_callouts_path);
    assert!(cli_callouts.contains(">Ø20<"));
    assert!(cli_callouts.contains(">4 × Ø5 on Ø36 bolt circle<"));
    assert!(!cli_callouts.contains("H7"));

    let cli_fit = run(&["--callouts", "--fit", "20=H7"], &svg_fit_path);
    assert!(cli_fit.contains(">Ø20 H7<"));
    assert!(cli_fit.contains(">4 × Ø5 on Ø36 bolt circle<"));

    let _ = std::fs::remove_dir_all(&dir);
}
