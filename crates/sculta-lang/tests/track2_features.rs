use sculta_core::{
    export::write_stl_binary_bytes,
    import::read_stl_bytes,
    invariants::MeshInvariants,
    Scene,
};
use sculta_lang::{eval_script_typed, Dialect};

#[test]
fn issue_898_bevel_superellipse_shape_in_sculta_pipe() {
    // Default shape=0.5 matches existing circular bevel identically.
    let mut s_def = Scene::new();
    let mut s_half = Scene::new();
    let outline = "[(0.2*cos(i*pi/24), 0.3*sin(i*pi/24)) for i in range(48)]";
    eval_script_typed(
        &mut s_def,
        Dialect::Pipe,
        &format!("seat = extrude2d({outline}, 0, 0.35) | bevel(top_rim, 0.04, segs=12)"),
    )
    .expect("eval default bevel");
    eval_script_typed(
        &mut s_half,
        Dialect::Pipe,
        &format!("seat = extrude2d({outline}, 0, 0.35) | bevel(top_rim, 0.04, segs=12, shape=0.5)"),
    )
    .expect("eval shape=0.5 bevel");
    let m_def = s_def.get_part("seat").expect("seat def");
    let m_half = s_half.get_part("seat").expect("seat half");
    assert_eq!(m_def.verts.len(), m_half.verts.len());
    assert_eq!(m_def.faces.len(), m_half.faces.len());
    for (a, b) in m_def.verts.iter().zip(&m_half.verts) {
        assert!((*a - *b).len() < 1e-12, "shape=0.5 must match default");
    }

    // shape=0.6 (r > 2, G2 zero-curvature join) produces a fuller superellipse shoulder than shape=0.5
    // and honors segs=12 without clamping to 8.
    let mut s_g2 = Scene::new();
    let obs_g2 = eval_script_typed(
        &mut s_g2,
        Dialect::Pipe,
        &format!(
            "seat = extrude2d({outline}, 0, 0.35) | bevel(top_rim, 0.04, segs=12, shape=0.6) | bevel(bottom_rim, 0.02, segs=8, shape=0.6)"
        ),
    )
    .expect("eval shape=0.6 bevel");
    assert!(obs_g2.ok);
    assert!(
        obs_g2.warnings.is_empty(),
        "segs=12 on top_rim must not clamp: {:?}",
        obs_g2.warnings
    );
    let m_g2 = s_g2.get_part("seat").expect("seat g2");
    assert!(MeshInvariants::compute(m_g2).is_valid_solid());
    // Higher exponent superellipse (shape=0.6) fills more volume near the corner than circular (shape=0.5).
    let mut s_circ_both = Scene::new();
    eval_script_typed(
        &mut s_circ_both,
        Dialect::Pipe,
        &format!(
            "seat = extrude2d({outline}, 0, 0.35) | bevel(top_rim, 0.04, segs=12, shape=0.5) | bevel(bottom_rim, 0.02, segs=8, shape=0.5)"
        ),
    )
    .expect("eval shape=0.5 both");
    let vol_circ = s_circ_both.get_part("seat").expect("seat").signed_volume();
    let vol_g2 = m_g2.signed_volume();
    assert!(
        vol_g2 > vol_circ,
        "shape=0.6 squircle volume ({vol_g2:.6}) must exceed circular ({vol_circ:.6})"
    );

    // Invalid shape values are rejected cleanly.
    let mut s_bad = Scene::new();
    assert!(
        eval_script_typed(
            &mut s_bad,
            Dialect::Pipe,
            "b = box(1,1,1) | bevel(top_rim, 0.1, segs=4, shape=1.2)"
        )
        .is_err()
    );
}

#[test]
fn issue_880_chord_tol_sets_circular_segs_and_reports_achieved_bound() {
    // Ø20 bore with 0.01 mm chord error budget must admit a Ø19.98 gauge (inscribed dia >= 19.98 mm).
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(
        &mut scene,
        Dialect::Pipe,
        r#"
units("mm")
chord_tol(0.01)
ring = cyl(16, 8) | cut(cyl(10, 12, segs=32))
"#,
    )
    .expect("eval with chord_tol");
    assert!(obs.ok, "strict eval with reachable chord_tol must pass: {obs:?}");
    assert!(
        !obs.chord_features.is_empty(),
        "chord_features must report achieved per-feature bounds"
    );
    let bore_rep = obs
        .chord_features
        .iter()
        .find(|f| f.kind == "bore")
        .expect("bore chord report");
    assert!(bore_rep.met, "bore chord budget not met: {bore_rep:?}");
    assert!(
        bore_rep.achieved_dev <= 0.01 + 1e-9,
        "achieved_dev={} > 0.01",
        bore_rep.achieved_dev
    );

    // Export to STL and measure actual inscribed diameter from exported triangles.
    let ring = scene.get_part("ring").expect("ring");
    let stl = write_stl_binary_bytes(ring).expect("write_stl");
    let rt = read_stl_bytes(&stl).expect("read_stl");
    // Measure minimum radial distance to inner bore wall edge midpoints (r < 12 mm).
    let mut min_bore_r = f64::INFINITY;
    for f in &rt.faces {
        let n = f.verts.len();
        for i in 0..n {
            let p0 = rt.verts[f.verts[i]];
            let p1 = rt.verts[f.verts[(i + 1) % n]];
            if (p0.z - p1.z).abs() < 1e-3 && p0.x.hypot(p0.y) < 12.0 && p1.x.hypot(p1.y) < 12.0 {
                let mid = (p0 + p1) * 0.5;
                let r = mid.x.hypot(mid.y);
                if r > 5.0 && r < min_bore_r {
                    min_bore_r = r;
                }
            }
        }
    }
    let inscribed_dia = 2.0 * min_bore_r;
    assert!(
        inscribed_dia >= 19.98,
        "Ø20 bore with 0.01 mm budget must admit Ø19.98 gauge (got inscribed dia {inscribed_dia:.6} mm)"
    );

    // Tight budget needing > 128 segs (0.001 mm on r=10 -> ~223 segs) lifts past 128 cleanly.
    let mut s_tight = Scene::new();
    s_tight.strict_manifold = true;
    let obs_tight = eval_script_typed(
        &mut s_tight,
        Dialect::Pipe,
        r#"
units("mm")
chord_tol(0.001)
pin = cyl(10, 8, segs=32)
"#,
    )
    .expect("eval tight chord_tol");
    assert!(obs_tight.ok);
    let pin_rep = obs_tight.chord_features.first().expect("pin chord report");
    assert!(pin_rep.met && pin_rep.achieved_dev <= 0.001 + 1e-9);

    // Impossible budget (exceeds 1024-seg hard cap) fails strict mode explicitly.
    let mut s_cap = Scene::new();
    s_cap.strict_manifold = true;
    let obs_cap = eval_script_typed(
        &mut s_cap,
        Dialect::Pipe,
        r#"
units("mm")
chord_tol(0.000001)
pin = cyl(10, 8, segs=32)
"#,
    )
    .expect("eval capped chord_tol");
    assert!(
        !obs_cap.ok,
        "strict mode must report failure when hard cap prevents meeting chord_tol"
    );
    assert!(
        obs_cap.warnings.iter().any(|w| w.contains("chord_tol")),
        "missing chord_tol cap warning: {:?}",
        obs_cap.warnings
    );
}

#[test]
fn issue_859_bevel_select_thread_major_length_and_cut_rot() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script_typed(
        &mut s,
        Dialect::Pipe,
        r#"
units("mm")
b_kw = box(90, 60, 32) | bevel(4, select="vertical")
b_pos = box(90, 60, 32) | bevel("vertical", 4)
bolt = thread(major=10, pitch=1.5, length=24)
base = box(90, 60, 32) | shell(3)
enclosure = base | cut(cyl(6, 12), at=[(0, -30, 14)], rot=(90, 0, 0))
"#,
    )
    .expect("eval issue 859 aliases");
    assert!(obs.ok, "obs not ok: {obs:?}");

    let v_kw = MeshInvariants::compute(s.get_part("b_kw").expect("b_kw")).volume;
    let v_pos = MeshInvariants::compute(s.get_part("b_pos").expect("b_pos")).volume;
    assert!(
        (v_kw - v_pos).abs() < 1e-6,
        "bevel(4, select=\"vertical\") vol {v_kw} != bevel(\"vertical\", 4) vol {v_pos}"
    );

    let bolt = s.get_part("bolt").expect("bolt");
    let bolt_inv = MeshInvariants::compute(bolt);
    assert!(
        bolt_inv.watertight && bolt_inv.non_manifold_edges == 0 && bolt_inv.boundary_edges == 0,
        "bolt invariants: {bolt_inv:?}"
    );
    let bolt_bb = bolt.aabb();
    let bolt_sz = bolt_bb.max - bolt_bb.min;
    assert!(
        (bolt_sz.x - 10.0).abs() < 0.25
            && (bolt_sz.y - 10.0).abs() < 0.25
            && (bolt_sz.z - 24.0).abs() < 0.1,
        "bolt size {bolt_sz:?} should match major=10, length=24"
    );

    let base_vol = MeshInvariants::compute(s.get_part("base").expect("base")).volume;
    let enc = s.get_part("enclosure").expect("enclosure");
    let enc_inv = MeshInvariants::compute(enc);
    assert!(
        enc_inv.watertight && enc_inv.non_manifold_edges == 0 && enc_inv.boundary_edges == 0,
        "enclosure invariants: {enc_inv:?}"
    );
    assert!(
        enc_inv.volume < base_vol - 50.0,
        "rotated cut should punch through front wall: enc={} vs base={}",
        enc_inv.volume,
        base_vol
    );
}
