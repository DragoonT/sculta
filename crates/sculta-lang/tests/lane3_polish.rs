//! Regression tests for Lane 3 language, lint, and modeling polish
//! (#761, #760, #458, #396, #463, #464, #771).

use sculta_core::{LintOptions, LintSeverity, Scene};
use sculta_lang::{eval_script, Dialect};

#[test]
fn issue_463_and_771_noise_expr_deform_noise_and_scatter() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
n1 = noise(0, 0, 0, seed=7)
n2 = noise(1, 2, 3, seed=7)
n1_same = noise(0, 0, 0, seed=7)
assert n1 == n1_same
assert n1 >= 0
assert n1 <= 1
assert n2 >= 0
assert n2 <= 1
assert n1 != n2
rock = icosphere(2, subdiv=3) | deform("noise", amount=0.2, scale=1.2, octaves=4, seed=3) | smooth(60)
rock2 = icosphere(2, subdiv=3) | deform("noise", amp=0.15, scale=0.8, seed=5) | move(6, 0, 0)
pts = scatter(rock, 12, seed=42)
assert len(pts) == 12
inst(sphere(0.1), at=pts, name="pebble")
"#,
    )
    .expect("noise, deform('noise'), and scatter should evaluate cleanly");
    let inv = &obs.parts["rock"];
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(s.total_instance_count(), 12);
}

#[test]
fn issue_464_vcolor_height_ramp_and_validation() {
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
slab = box(4, 4, 20, z0=0)
  | vcolor(ramp=[(0, (0.2, 0.6, 0.2)), (8, (0.8, 0.7, 0.4)), (18, (0.95, 0.95, 0.95))], axis=z)
"#,
    )
    .expect("vcolor(ramp=...) should succeed");
    let m = s.get_part("slab").unwrap();
    // Bottom corners (z=0) get green, top corners (z=20 > 18) clamp to white.
    let mut saw_bottom = false;
    let mut saw_top = false;
    for f in &m.faces {
        assert_eq!(f.colors.len(), f.verts.len());
        for (&vi, &col) in f.verts.iter().zip(f.colors.iter()) {
            let z = m.verts[vi].z;
            if z < 0.01 {
                assert!((col[0] - 0.2).abs() < 1e-4 && (col[1] - 0.6).abs() < 1e-4);
                saw_bottom = true;
            } else if z > 19.99 {
                assert!((col[0] - 0.95).abs() < 1e-4 && (col[2] - 0.95).abs() < 1e-4);
                saw_top = true;
            }
        }
    }
    assert!(saw_bottom && saw_top);

    // Error cases from #464.
    for (script, needle) in [
        (
            "p = box(1,1,1) | vcolor(ramp=[(0, (1,0,0))])",
            "at least 2 stops",
        ),
        (
            "p = box(1,1,1) | vcolor(ramp=[(5, (1,0,0)), (2, (0,1,0))])",
            "must not decrease",
        ),
        (
            "p = box(1,1,1) | vcolor(low=(0,0,0), high=(1,1,1), ramp=[(0,(0,0,0)),(1,(1,1,1))])",
            "not both",
        ),
    ] {
        let mut s_err = Scene::new();
        let err = eval_script(&mut s_err, Dialect::Pipe, script).unwrap_err();
        assert!(err.contains(needle), "expected '{needle}' in '{err}'");
    }
}

#[test]
fn issue_458_and_396_lint_intents_and_union_false_instancing() {
    // 1. Seated overlap + reveal + thin backdrop + union=false drawers all lint clean with intent.
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
ground = box(10, 10, 1, z0=-1)
rock = sphere(0.5, at=(0, 0, 0.2)) | intent("seated")
wall = box(20, 1, 5, at=(0, 0, 2.5))
trim = box(1, 1, 1, at=(0, 1.004, 2.5)) | intent("reveal")
cove = box(600, 400, 1, at=(0, -500, 0)) | intent("display")
drawers = box(1, 1, 1, at=(0, 10, 0)) | array(6, (2, 0, 0), union=false)
"#,
    )
    .expect("eval scene with intents");
    let rep = s.lint(LintOptions::default());
    assert!(rep.clean, "expected clean lint with intents, got: {:?}", rep.findings);
    assert!(
        rep.findings.iter().all(|f| f.severity == LintSeverity::Info),
        "all intent findings should be Info: {:?}",
        rep.findings
    );
    assert!(rep.findings.iter().any(|f| f.code == "PART_INTERSECTION"));
    assert!(rep.findings.iter().any(|f| f.code == "THIN_WALL"));

    // 2. Without intent, accidental overlap still warns and marks clean=false.
    let mut s_bad = Scene::new();
    eval_script(
        &mut s_bad,
        Dialect::Pipe,
        "a = box(2,2,2)\nb = box(2,2,2, at=(0.5, 0, 0))",
    )
    .unwrap();
    let rep_bad = s_bad.lint(LintOptions::default());
    assert!(!rep_bad.clean);
    assert!(rep_bad
        .findings
        .iter()
        .any(|f| f.code == "PART_INTERSECTION" && f.severity == LintSeverity::Warn));
}

#[test]
fn issue_760_and_761_power_op_text3d_punctuation_latin1_and_clamp_warnings() {
    let mut s = Scene::new();
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        r#"
a = 2 ** 3 ** 2
b = -2 ** 2
c = 2 ** -2
assert a == 512
assert b == -4
assert c == 0.25
label = text3d("Café! 100% (ß/æ/œ)", height=1.0, depth=0.2)
sm = box(1, 1, 1, at=(0, 20, 0)) | smooth(999)
dc = sphere(1, at=(0, 30, 0)) | decimate(faces=1)
units("mm")
"#,
    )
    .expect("eval #760/#761 features");
    assert!(obs.parts["label"].watertight);
    assert!(obs
        .warnings
        .iter()
        .any(|w| w.contains("smooth: angle=999 clamped to 180")));
    assert!(obs
        .warnings
        .iter()
        .any(|w| w.contains("decimate: faces=1 clamped to 4")));
    assert!(obs
        .warnings
        .iter()
        .any(|w| w.contains("units(\"mm\")") && w.contains("not rescaled")));

    // array(300) exceeds limit (256) with explicit inst() remediation rather than silent clamping.
    let mut s_arr = Scene::new();
    let arr_err = eval_script(
        &mut s_arr,
        Dialect::Pipe,
        "arr = box(0.2, 0.2, 0.2) | array(300, (1, 0, 0), union=false)",
    )
    .unwrap_err();
    assert!(
        arr_err.contains("exceeds limit (256)") && arr_err.contains("inst(proto, at=[...])"),
        "{arr_err}"
    );

    // Unsupported CJK character still produces named error with transliteration hint.
    let mut s_cjk = Scene::new();
    let err = eval_script(&mut s_cjk, Dialect::Pipe, "p = text3d(\"A你\", height=1, depth=0.2)")
        .unwrap_err();
    assert!(err.contains("unsupported character") && err.contains("transliterate"));
}
