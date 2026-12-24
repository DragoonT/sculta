//! End-to-end tests for Visual Verification & Agent Loop features:
//! 1. Diagnostic render modes: `shaded`, `section` (mid-plane cutaway + hatch), `wire` (clay + edges), `scale` (rulers + scale bar)
//! 2. Actionable boolean-failure diagnostics (centroid + coplanar plane + fix delta on grazing/coplanar strict rollbacks)
//! 3. Lazy Industrial-Design Standard Library (`spec_topic("stdlib")`) — parses and executes every single `def` macro under `strict_manifold = true`!

use sculta_core::boolean::{
    boolean_op, diagnose_bad_edges, tool_nudge_warning, with_tool_nudge_report, BoolOp,
};
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_core::{MeshInvariants, RenderMode, Scene};
use sculta_lang::{eval_script, spec_topic, Dialect};

fn is_png(bytes: &[u8]) -> bool {
    bytes.len() > 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n"
}

#[test]
fn test_diagnostic_render_modes_section_wire_scale() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let script = r#"
units("mm")
housing = box(40, 30, 20, z0=0)
  | shell(3, open_top=false)
  | cut(cyl(5, 12, z0=10))
  | mat("aluminum", color=(0.55, 0.65, 0.78), metallic=0.8, roughness=0.3)
"#;
    let obs = eval_script(&mut s, Dialect::Pipe, script).unwrap();
    assert!(obs.ok, "obs={}", obs.text);

    assert_eq!(RenderMode::parse("shaded").unwrap(), RenderMode::Shaded);
    assert_eq!(RenderMode::parse("cutaway").unwrap(), RenderMode::Section);
    assert_eq!(RenderMode::parse("wireframe").unwrap(), RenderMode::Wire);
    assert_eq!(RenderMode::parse("ruler").unwrap(), RenderMode::Scale);
    assert!(RenderMode::parse("xray").is_err());

    let shaded = s
        .render_preview_view_bytes_with_mode(None, 256, "quad", RenderMode::Shaded)
        .unwrap();
    let section = s
        .render_preview_view_bytes_with_mode(None, 256, "quad", RenderMode::Section)
        .unwrap();
    let wire = s
        .render_preview_view_bytes_with_mode(None, 256, "quad", RenderMode::Wire)
        .unwrap();
    let scale = s
        .render_preview_view_bytes_with_mode(None, 256, "quad", RenderMode::Scale)
        .unwrap();

    for (name, bytes) in [
        ("shaded", &shaded),
        ("section", &section),
        ("wire", &wire),
        ("scale", &scale),
    ] {
        assert!(is_png(bytes), "{name} did not produce valid PNG");
    }
    assert_ne!(shaded, section, "section cutaway should differ from shaded");
    assert_ne!(
        shaded, wire,
        "wireframe clay mode should differ from shaded"
    );
    assert_ne!(
        shaded, scale,
        "dimensioned scale mode should differ from shaded"
    );
    assert_ne!(section, wire);

    // Also test single views (`front`, `right`, `top`, `iso`) in section & scale modes
    for view in ["front", "right", "top", "iso"] {
        let sec_v = s
            .render_preview_view_bytes_with_mode(None, 256, view, RenderMode::Section)
            .unwrap();
        let sc_v = s
            .render_preview_view_bytes_with_mode(None, 256, view, RenderMode::Scale)
            .unwrap();
        assert!(is_png(&sec_v), "section {view} PNG invalid");
        assert!(is_png(&sc_v), "scale {view} PNG invalid");
    }
}

#[test]
fn test_actionable_boolean_failure_diagnostics() {
    // 1. Deterministic grazing/coplanar boolean triggering strict rollback (`ToolNudgeKind::Global`).
    let mut s = Scene::new();
    s.strict_manifold = true;
    let err = sculta_lang::eval_script_typed(
        &mut s,
        Dialect::Pipe,
        "p = box(2, 2, 2) | add(box(1, 1, 1, at=(1.499999, 1.0, 1.5), rot=(0, 0, 1e-7)))",
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        err.is_invariant_violation(),
        "expected InvariantViolation: {msg}"
    );
    assert!(
        msg.contains("SCULTA_BOOLEAN_APPROXIMATE"),
        "expected SCULTA_BOOLEAN_APPROXIMATE: {msg}"
    );
    assert!(
        msg.contains("Failing seam near ("),
        "expected failing seam centroid in strict rollback: {msg}"
    );
    assert!(
        msg.contains("fix:") && msg.contains("by +"),
        "expected concrete extension/overlap fix hint in strict rollback: {msg}"
    );

    // 2. Also verify direct core API `with_tool_nudge_report` + `tool_nudge_warning`.
    let a = make_box(2.0, 2.0, 2.0, 1);
    let mut b = make_box(1.0, 1.0, 1.0, 2);
    b.rotate_deg(0.0, 0.0, 1e-7);
    b.translate(Vec3::new(1.499999, 1.0, 1.5));
    let (_mesh, nudges) = with_tool_nudge_report(|| boolean_op(&a, &b, BoolOp::Union, None, 3))
        .expect("boolean runs");
    assert!(!nudges.is_empty(), "expected ToolNudge event");
    assert!(nudges[0].failure_centroid.is_some());
    assert!(nudges[0].suggested_delta.is_some());
    let warn = tool_nudge_warning(&nudges).expect("warning");
    assert!(warn.contains("Failing seam near ("), "warn={warn}");
    assert!(warn.contains("fix: increase overlap past"), "warn={warn}");

    // 3. Also verify `diagnose_bad_edges` on an open imported mesh points to `| repair()`.
    let mut c = make_box(2.0, 2.0, 2.0, 10);
    c.faces.pop();
    for f in &mut c.faces {
        f.tags.push("imported".into());
    }
    let imp_diag = diagnose_bad_edges(&c).expect("open box has bad edges");
    assert!(
        imp_diag.contains("at (") && imp_diag.contains("repair()"),
        "expected centroid and repair() hint: {imp_diag}"
    );
}

#[test]
fn test_stdlib_topic_all_macros_parse_and_build_strict_watertight() {
    let stdlib = spec_topic("stdlib").expect("stdlib topic exists");
    assert_eq!(spec_topic("lib").unwrap(), stdlib);
    assert_eq!(spec_topic("hardware").unwrap(), stdlib);
    assert_eq!(spec_topic("macros").unwrap(), stdlib);

    // Extract every `def ...` line straight from the live `spec_topic("stdlib")` text so
    // documentation can never drift out of sync with valid strict Sculta-Pipe!
    let defs: Vec<&str> = stdlib
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("def "))
        .collect();
    assert_eq!(defs.len(), 8, "expected 8 stdlib macros, found: {defs:?}");

    let mut script = String::from("units(\"mm\")\n");
    for d in &defs {
        script.push_str(d);
        script.push('\n');
    }
    script.push_str(
        r#"
p_cbore = box(20, 20, 8, z0=0) | cut(cbore_hole(1.7, 3.2, 3.5, 8))
p_boss  = heatset_boss(4.0, 2.0, 8.0, 5.5)
p_snap  = snap_hook(12, 5, 1.8, 1.5, 2.0)
p_gusset = gusset(10, 12, 2.5)
p_hinge = pip_hinge_leaf(2.0, 0.35, 1.8, 10, 14, 3.0)
p_living = box(24, 30, 2.0, z0=0) | cut(living_hinge_cuts(7, 2.2, 16, 0.8, 2.0))
p_dshaft = d_shaft(4.0, 1.2, 15.0)
p_oring = box(30, 30, 8, z0=0) | cut(oring_groove(8.0, 2.4, 2.2, z0=6.2))
"#,
    );

    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(&mut s, Dialect::Pipe, &script).unwrap_or_else(|e| {
        panic!("stdlib macro test failed:\n{e}\n--- script ---\n{script}");
    });
    assert!(obs.ok, "obs={}", obs.text);

    for name in [
        "p_cbore", "p_boss", "p_snap", "p_gusset", "p_hinge", "p_living", "p_dshaft", "p_oring",
    ] {
        let m = s
            .get_part(name)
            .unwrap_or_else(|_| panic!("missing {name}"));
        let inv = MeshInvariants::compute(m);
        assert!(
            inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0,
            "{name} not watertight: {inv:?}"
        );
        assert!(
            inv.signed_volume.abs() > 10.0,
            "{name} volume too small: {}",
            inv.signed_volume
        );
    }
}
