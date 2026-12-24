//! Tests for opt-in `clearance(a, b, analytic=true)` in Sculta-Pipe (RFC-012 / issue #813).

use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

#[test]
fn sculta_pipe_analytic_clearance_is_opt_in_and_reports_source() {
    let script = r#"
units("mm")
housing = box(40, 40, 10) | cut(cyl(10.0, 20.0, segs=32))
shaft = cyl(9.9965, 20.0, segs=32) | rot(0, 0, 5.625)
g_mesh = clearance(housing, shaft)
g_ana = clearance(housing, shaft, analytic=true)
b1 = box(10, 10, 10)
b2 = box(10, 10, 10, at=(13, 0, 0))
g_fb = clearance(b1, b2, analytic=true)
"#;
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, script).expect("eval script");

    // Default clearance() keeps original format (no [analytic]/[mesh] tag) and mesh result.
    assert!(
        obs.text
            .contains("query: clearance(housing, shaft): INTERSECTING"),
        "default mesh clearance must stay unchanged:\n{}",
        obs.text
    );
    // Opt-in analytic clearance reports [analytic], CLEAR 0.0035, radius_diff and axis_offset.
    assert!(
        obs.text
            .contains("query: clearance(housing, shaft) [analytic]: CLEAR min_dist=0.0035 radius_diff=0.0035 axis_offset=0.0000"),
        "expected analytic clearance summary:\n{}",
        obs.text
    );
    // Opt-in analytic clearance on boxes falls back cleanly and marks [mesh].
    assert!(
        obs.text
            .contains("query: clearance(b1, b2) [mesh]: CLEAR min_dist=3.0000"),
        "expected [mesh] fallback summary:\n{}",
        obs.text
    );

    assert!(
        scene.get_scalar("g_mesh").unwrap() < 0.0,
        "intersecting mesh clearance returns negative sentinel"
    );
    let g_ana = scene.get_scalar("g_ana").expect("g_ana var");
    assert!((g_ana - 0.0035).abs() <= 1e-9, "g_ana={g_ana}");
    let g_fb = scene.get_scalar("g_fb").expect("g_fb var");
    assert!((g_fb - 3.0).abs() <= 1e-9, "g_fb={g_fb}");
}
