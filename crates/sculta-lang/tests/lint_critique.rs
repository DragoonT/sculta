use sculta_core::{ContactKind, LintOptions, Scene};
use sculta_lang::{eval_script, Dialect};

fn eval_clean_scene(code: &str) -> Scene {
    let mut scene = Scene::new();
    let obs = eval_script(&mut scene, Dialect::Pipe, code).expect("script failed");
    assert!(obs.ok, "script not ok:\n{}", obs.text);
    scene
}

#[test]
fn layer_a_lint_zero_false_positives_on_clean_solids_and_assemblies() {
    let clean_cases: &[(&str, &str)] = &[
        (
            "beveled_bracket",
            "p = box(4, 2, 0.5) | bevel(vertical, 0.2, segs=2) | cut(cyl(0.4, 2))",
        ),
        (
            "flush_stacked_assembly",
            "base = box(4, 4, 0.6, z0=0) | bevel(vertical, 0.2)\n\
             pillar = cyl(0.6, 2.0, segs=24) | on(base)",
        ),
        (
            "meshing_spur_gears_mm",
            "units(\"mm\")\n\
             m = 2.0\n\
             g1 = gear(16, module=m, h=8, bore=6)\n\
             g2 = gear(24, module=m, h=8, bore=8) | rot(0, 0, 180/24) | move(m*(16+24)/2, 0, 0)",
        ),
        (
            "pin_in_clearance_bore",
            "block = box(3, 3, 1) | cut(cyl(0.55, 2, segs=24))\n\
             pin = cyl(0.50, 1.4, segs=24)",
        ),
        (
            "flush_pin_in_exact_bore",
            "block = box(3, 3, 1) | cut(cyl(0.5, 2, segs=24))\n\
             pin = cyl(0.5, 1.4, segs=24)",
        ),
        (
            "hollow_shelled_cup",
            "cup = cyl(1.2, 2.4, segs=24) | shell(0.15, open_top=true)",
        ),
    ];

    for (name, code) in clean_cases {
        let scene = eval_clean_scene(code);
        let report = scene.lint(LintOptions::default());
        assert!(
            report.clean && report.findings.is_empty(),
            "false positive on clean case '{name}': {:?}",
            report.findings
        );
        assert!(
            report.critique_text().is_none(),
            "clean build '{name}' must emit 0 critique tokens, got: {:?}",
            report.critique_text()
        );
    }

    // Verify flush stacked assembly is classified as FlushContact, NOT Intersecting
    let stacked = eval_clean_scene(
        "base = box(4, 4, 0.6, z0=0)\n\
         pillar = cyl(0.6, 2.0, segs=24) | on(base)",
    );
    let rep = stacked.lint(LintOptions::default());
    assert_eq!(rep.contacts.len(), 1);
    assert_eq!(rep.contacts[0].kind, ContactKind::FlushContact);
}

#[test]
fn layer_a_lint_detects_all_failure_modes() {
    // 1. FLOATING_SHELL (disconnected component inside a single named part)
    let s_float = eval_clean_scene("a = box(1, 1, 1) | add(box(1, 1, 1, at=(4, 0, 0)))");
    let r_float = s_float.lint(LintOptions::default());
    assert!(!r_float.clean);
    assert!(
        r_float.findings.iter().any(|f| f.code == "FLOATING_SHELL"),
        "{:?}",
        r_float.findings
    );

    // 2. THIN_WALL (paper-thin wall relative to part diagonal)
    let s_thin = eval_clean_scene("sheet = box(10, 10, 0.02)");
    let r_thin = s_thin.lint(LintOptions::default());
    assert!(!r_thin.clean);
    assert!(
        r_thin.findings.iter().any(|f| f.code == "THIN_WALL"),
        "{:?}",
        r_thin.findings
    );

    // 3. EXTREME_ASPECT (needle / rod > 20:1)
    let s_aspect = eval_clean_scene("needle = box(25, 0.5, 0.5)");
    let r_aspect = s_aspect.lint(LintOptions::default());
    assert!(!r_aspect.clean);
    assert!(
        r_aspect.findings.iter().any(|f| f.code == "EXTREME_ASPECT"),
        "{:?}",
        r_aspect.findings
    );

    // 4. GRAZING_GAP (microscopic unintended air gap < 5e-4 * pair_diag)
    let s_gap = eval_clean_scene(
        "a = box(2, 2, 1, z0=0)\n\
         b = box(2, 2, 1, z0=1.0005)",
    );
    let r_gap = s_gap.lint(LintOptions::default());
    assert!(!r_gap.clean);
    assert!(
        r_gap.findings.iter().any(|f| f.code == "GRAZING_GAP"),
        "{:?}",
        r_gap.findings
    );
    assert_eq!(r_gap.contacts.len(), 1);
    assert_eq!(r_gap.contacts[0].kind, ContactKind::NearGap);

    // 5. PART_INTERSECTION (deep volumetric interpenetration, NOT flush contact)
    let s_clash = eval_clean_scene(
        "a = box(2, 2, 2, at=(0, 0, 0))\n\
         b = box(2, 2, 2, at=(1, 0, 0))",
    );
    let r_clash = s_clash.lint(LintOptions::default());
    assert!(!r_clash.clean);
    assert!(
        r_clash.findings.iter().any(|f| f.code == "PART_INTERSECTION"),
        "{:?}",
        r_clash.findings
    );
    assert_eq!(r_clash.contacts.len(), 1);
    assert_eq!(r_clash.contacts[0].kind, ContactKind::Intersecting);

    // 6. Oversized pin piercing through a smaller bore -> PART_INTERSECTION
    let s_pin_clash = eval_clean_scene(
        "block = box(3, 3, 1) | cut(cyl(0.4, 2, segs=24))\n\
         pin = cyl(0.6, 1.4, segs=24)",
    );
    let r_pin_clash = s_pin_clash.lint(LintOptions::default());
    assert!(
        r_pin_clash.findings.iter().any(|f| f.code == "PART_INTERSECTION"),
        "{:?}",
        r_pin_clash.findings
    );

    // 7. RAW_BOX is opt-in only (silent by default, reported when include_raw_box=true)
    let s_raw = eval_clean_scene("b = box(2, 2, 2)");
    assert!(s_raw.lint(LintOptions::default()).clean);
    let r_raw = s_raw.lint(LintOptions {
        include_raw_box: true,
        ..LintOptions::default()
    });
    assert!(!r_raw.clean);
    assert!(
        r_raw.findings.iter().any(|f| f.code == "RAW_BOX"),
        "{:?}",
        r_raw.findings
    );
    let critique = r_raw.critique_text().expect("expected critique lines");
    assert!(critique.contains("lint[INFO|RAW_BOX]: b:"), "{critique}");
}

#[test]
fn explicit_placements_only_excuse_the_requested_copies() {
    let pair = "box(1,1,1, at=[(0,0,0),(3,0,0)])";
    let floating = |src: &str| {
        eval_clean_scene(src)
            .lint(LintOptions::default())
            .findings
            .iter()
            .any(|f| f.code == "FLOATING_SHELL")
    };
    assert!(!floating("units(\"mm\")\np = cyl(0.3,0.32, at=[[0,0,0],[3,0,0],[6,0,0]])"));
    assert!(!floating(&format!("p = {pair} | move(0,1,0)")));
    assert!(!floating(&format!("_p = {pair}\ninst(_p, at=(0,0,0))")));
    assert!(floating("p = cyl(0.3,0.32) | add(cyl(0.3,0.32, at=(3,0,0)))"));
    assert!(floating(&format!("p = {pair} | add({pair} | move(0,4,0))")));

    let thin = eval_clean_scene("p = box(10,10,0.02, at=[(0,0,0),(12,0,0)])");
    let report = thin.lint(LintOptions::default());
    assert!(report.findings.iter().any(|f| f.code == "THIN_WALL"));
    assert!(!report.findings.iter().any(|f| f.code == "FLOATING_SHELL"));
}

#[test]
fn non_union_patterns_only_excuse_the_requested_copies() {
    for code in [
        "drawers = box(1,1,1) | array(6,(2,0,0),union=false)",
        "p = box(1,1,1) | radial(6,r=4,union=false)",
        "p = box(1,1,1) | pattern_linear(3,(2,0,0),union=false) | array(2,(0,2,0),union=false)",
        "p = box(1,1,1,at=[(0,0,0),(0,0,2)]) | pattern_radial(4,r=3,union=false)",
    ] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        assert!(report.clean, "{code}: {:?}", report.findings);
    }

    // A stray body in the source or added afterwards must still be reported.
    for code in [
        "p = box(1,1,1) | add(box(1,1,1,at=(0,0,3))) | array(2,(2,0,0),union=false)",
        "p = box(1,1,1) | radial(4,r=3,union=false) | add(box(1,1,1))",
        "p = box(1,1,1) | array(2,(2,0,0),union=true)",
    ] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        assert!(
            report.findings.iter().any(|f| f.code == "FLOATING_SHELL"),
            "{code}: {:?}",
            report.findings
        );
    }

    let thin = eval_clean_scene("p = box(10,10,0.02) | array(2,(12,0,0),union=false)");
    let report = thin.lint(LintOptions::default());
    assert!(report.findings.iter().any(|f| f.code == "THIN_WALL"));
    assert!(!report.findings.iter().any(|f| f.code == "FLOATING_SHELL"));
}

#[test]
fn sealed_cavities_are_not_floating_shells() {
    // One body each, with one or two voids sealed inside it; the last is an instanced prototype.
    for code in [
        "carton = box(70, 40, 120) | cut(box(69, 39, 119))",
        "block = box(4, 4, 4) | cut(sphere(1))",
        "block = box(4, 4, 4) | cut(box(1, 1, 1, at=(-1, 0, 0))) | cut(box(1, 1, 1, at=(1, 0, 0)))",
        "_hollow = box(4, 4, 4) | cut(box(2, 2, 2))\ninst(_hollow, at=[(0, 0, 0), (10, 0, 0)])",
    ] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        let floating: Vec<_> = report.findings.iter().filter(|f| f.code == "FLOATING_SHELL").collect();
        assert!(floating.is_empty(), "{code}: {floating:?}");
    }

    // A second lump of material is still a floating shell, and the void is not counted as one.
    for code in [
        "two = box(1, 1, 1) | add(box(1, 1, 1, at=(4, 0, 0)))",
        "two = box(4, 4, 4) | cut(box(2, 2, 2)) | add(box(1, 1, 1, at=(6, 0, 0)))",
    ] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        let floating: Vec<&str> = report
            .findings
            .iter()
            .filter(|f| f.code == "FLOATING_SHELL")
            .map(|f| f.message.as_str())
            .collect();
        assert_eq!(
            floating,
            ["2 disconnected shells in one part (overlap/union or split into named parts)"],
            "{code}"
        );
    }
}

#[test]
fn contacts_cover_transformed_instances_and_large_assemblies() {
    let mut code = String::from("body=box(3,3,3,at=(5,0,0))\n_pin=box(1,1,1)\ninst(_pin, at=(5,0,0), name=\"pin\")\n");
    for i in 0..64 {
        code.push_str(&format!("other{i}=box(1,1,1,at=({},0,0))\n", 20 + i * 2));
    }
    let report = eval_clean_scene(&code).lint(LintOptions::default());
    assert_eq!(report.contacts.len(), 1);
    assert_eq!(
        (&*report.contacts[0].a, &*report.contacts[0].b, report.contacts[0].kind),
        ("body", "pin", ContactKind::Intersecting)
    );
    assert!(!report.findings.iter().any(|f| f.code == "CONTACT_CHECK_INCOMPLETE"));

    // 65 disjoint instances along Y pass cleanly via AABB overlap filtering before budget decrement!
    let disjoint_y = eval_clean_scene("_p=box(1,1,1)\ninst(_p,at=[(0,3*i,0) for i in range(65)])");
    let rep_y = disjoint_y.lint(LintOptions::default());
    assert!(rep_y.clean && rep_y.findings.is_empty(), "{:?}", rep_y.findings);

    // 91 overlapping boxes give 4095 candidates. One isolated touching pair fits exactly.
    let exact = eval_clean_scene(
        "_p=box(1,1,1)\ninst(_p,at=[(0,0.01*i,0) for i in range(91)])\n\
         a=box(1,1,1,at=(4,0,0))\nb=box(1,1,1,at=(5,0,0))",
    );
    let report = exact.lint(LintOptions::default());
    assert_eq!(report.contacts.len(), 4096);
    assert!(!report.findings.iter().any(|f| f.code == "CONTACT_CHECK_INCOMPLETE"));
}

#[test]
fn contact_budget_counts_only_skipped_candidates() {
    let warning = |scene: &Scene, report_disjoint| {
        let report = scene.lint(LintOptions {
            report_disjoint,
            ..Default::default()
        });
        assert!(!report.clean);
        assert_eq!(report.contacts.len(), 4096);
        report
            .findings
            .into_iter()
            .find(|f| f.code == "CONTACT_CHECK_INCOMPLETE")
            .expect("expected a contact budget warning")
            .message
    };

    // The 50 by 20 roof in #458. Every tile touches the slab, plus edge and corner neighbors.
    let roof = eval_clean_scene(
        "slab=box(50,20,1,z0=-1)\n_tile=box(1,1,1,z0=0)\n\
         inst(_tile,at=[(i%50-24.5,floor(i/50)-9.5,0) for i in range(500)],name=\"a\")\n\
         inst(_tile,at=[(i%50-24.5,floor(i/50)+0.5,0) for i in range(500)],name=\"b\")",
    );
    let msg = warning(&roof, false);
    assert!(msg.contains("4096 of 4792 candidate pairs checked, 696 skipped"), "{msg}");

    // Every probe hits. Count the first skipped pair plus 65,536 bounded probes.
    let dense = eval_clean_scene("_p=box(1,1,1)\ninst(_p,at=[(0,0.001*i,0) for i in range(400)])");
    let msg = warning(&dense, false);
    assert!(msg.contains("4096 candidate pairs checked, at least 65537 skipped"), "{msg}");

    // Rejected comparisons spend the counting budget, but are not skipped candidates.
    // The first 92 boxes contribute 4,186 candidates. The last pair is beyond the probe limit.
    let sparse = eval_clean_scene(
        "_p=box(1,1,1)\ninst(_p,at=[(0,0.001*i,0) for i in range(92)],name=\"cluster\")\n\
         inst(_p,at=[(5,3*i,0) for i in range(400)],name=\"row\")\n\
         a=box(1,1,1,at=(9,0,0))\nb=box(1,1,1,at=(10,0,0))",
    );
    let msg = warning(&sparse, false);
    assert!(msg.contains("4096 candidate pairs checked, at least 90 skipped"), "{msg}");

    // All 400 * 399 / 2 pairs qualify with --report-disjoint, even for distant boxes.
    let far = eval_clean_scene("_p=box(1,1,1)\ninst(_p,at=[(3*i,0,0) for i in range(400)])");
    let msg = warning(&far, true);
    assert!(msg.contains("4096 of 79800 candidate pairs checked, 75704 skipped"), "{msg}");
}

#[test]
fn gear_bore_fits_a_default_shaft_turned_with_the_gear() {
    // The docs promise: the 32-sided bore turns with the gear, so `cyl(bore, h)` fits it flush
    // when it gets the same turn as the gear, and needs clearance otherwise.
    let lint = |code: &str| eval_clean_scene(code).lint(LintOptions::default());
    for shaft in ["cyl(5, 20) | rot(0, 0, 180 / 40)", "cyl(4.9, 20)"] {
        let code = format!("units(\"mm\")\nwheel = gear(40, module=2, h=8, bore=5) | rot(0, 0, 180 / 40)\nshaft = {shaft}");
        let report = lint(&code);
        assert!(report.findings.is_empty(), "{code}\n{:?}", report.findings);
    }
    let unturned = lint("units(\"mm\")\nwheel = gear(40, module=2, h=8, bore=5) | rot(0, 0, 180 / 40)\nshaft = cyl(5, 20)");
    assert!(unturned.findings.iter().any(|f| f.code == "PART_INTERSECTION"), "{:?}", unturned.findings);
}

#[test]
fn contact_tolerance_and_disjoint_reporting() {
    // Regression: on a `units("mm")` model a 0.05 mm gap is 2.5e-5 of the pair diagonal, so the
    // default scale-relative window (5e-4) never fires and the pair was silently dropped.
    let mm_gap = "units(\"mm\")\n\
                  a = box(10,10,2, z0=0)\n\
                  b = box(10,10,2, z0=2.05)";
    let scene = eval_clean_scene(mm_gap);
    assert!(scene.lint(LintOptions::default()).contacts.is_empty());

    let abs = scene.lint(LintOptions {
        contact_tolerance: Some(0.1),
        ..Default::default()
    });
    assert_eq!(abs.contacts.len(), 1);
    assert_eq!(abs.contacts[0].kind, ContactKind::NearGap);
    assert!((abs.contacts[0].min_distance - 0.05).abs() < 1e-9);
    assert!(abs.findings.iter().any(|f| f.code == "GRAZING_GAP"));

    // An absolute window also bounds the far side: a 0.5 mm gap stays disjoint at 0.1.
    let far = eval_clean_scene("units(\"mm\")\na = box(10,10,2, z0=0)\nb = box(10,10,2, z0=2.5)");
    assert!(far
        .lint(LintOptions {
            contact_tolerance: Some(0.1),
            ..Default::default()
        })
        .contacts
        .is_empty());

    // DISJOINT pairs are opt-in and reported with their true separation.
    let disjoint = scene.lint(LintOptions {
        report_disjoint: true,
        ..Default::default()
    });
    assert_eq!(disjoint.contacts.len(), 1);
    assert_eq!(disjoint.contacts[0].kind, ContactKind::Disjoint);
    assert!((disjoint.contacts[0].min_distance - 0.05).abs() < 1e-9);
}

#[test]
fn dag_provenance_profiles_and_text3d_zero_false_positives() {
    // Boolean consumed helpers (plate, wall, h1, h2) excluded from default lint
    let s = eval_clean_scene(
        "plate = box(2.0, 1.0, 0.4, at=(0, 0, -0.8))\n\
         wall = box(0.4, 1.0, 2.0, at=(-0.8, 0, 0))\n\
         h1 = cyl(0.25, 0.8, segs=32, at=(0.4, 0, -0.8))\n\
         h2 = cyl(0.25, 0.8, segs=32, axis=x, at=(-0.8, 0, 0.4))\n\
         bracket = plate | add(wall) | cut(h1) | cut(h2)",
    );
    assert!(s.is_consumed_operand("plate") && s.is_consumed_operand("wall"));
    assert!(s.is_consumed_operand("h1") && s.is_consumed_operand("h2"));
    assert!(!s.is_consumed_operand("bracket"));
    let rep = s.lint(LintOptions::default());
    assert!(rep.clean && rep.findings.is_empty(), "{:?}", rep.findings);
    let rep_all = s.lint(LintOptions {
        include_consumed_helpers: true,
        ..LintOptions::default()
    });
    assert!(rep_all.findings.iter().any(|f| f.code == "PART_INTERSECTION"));

    // Unary in-place refinement chain (raw -> bevel -> cut) suppresses superseded ancestors
    let s_chain = eval_clean_scene(
        "raw = box(4, 2, 0.5)\n\
         bev = raw | bevel(vertical, 0.2, segs=2)\n\
         out = bev | cut(cyl(0.4, 2))",
    );
    assert!(s_chain.is_consumed_operand("raw") && s_chain.is_consumed_operand("bev"));
    assert_eq!(s_chain.consumed_helper_names(), vec!["bev", "raw"]);
    assert!(s_chain.lint(LintOptions::default()).clean);

    // Disjoint sibling copy keeps source active; accidental overlapping move still catches clash
    let s_sib = eval_clean_scene(
        "leg_l = cyl(0.4, 3, segs=20) | move(-2, 0, 0)\n\
         leg_r = leg_l | move(4, 0, 0)\n\
         leg_c = leg_l | bevel(top_rim, 0.05) | move(0, 3, 0)",
    );
    assert!(!s_sib.is_consumed_operand("leg_l"));
    assert!(s_sib.lint(LintOptions::default()).clean);

    let s_ov = eval_clean_scene("a = box(2, 2, 2)\nb = a | move(0.5, 0, 0)");
    assert!(!s_ov.is_consumed_operand("a"));
    assert!(s_ov
        .lint(LintOptions::default())
        .findings
        .iter()
        .any(|f| f.code == "PART_INTERSECTION"));

    // Rejected bare expression and underscore local assignment do NOT mark existing part consumed
    let mut s_bare = eval_clean_scene("a = box(2, 2, 2)");
    assert!(eval_script(&mut s_bare, Dialect::Pipe, "a | add(box(2, 2, 2, at=(0.5, 0, 0)))").is_err());
    assert!(!s_bare.is_consumed_operand("a"));
    eval_script(&mut s_bare, Dialect::Pipe, "_tmp = a | add(box(2, 2, 2, at=(0.5, 0, 0)))").unwrap();
    assert!(!s_bare.is_consumed_operand("a"));

    // text3d multi-glyph solids must not false-positive FLOATING_SHELL
    let s_text = eval_clean_scene("lbl = text3d(\"SCULTA\", height=1.0, depth=0.2)");
    assert!(!s_text
        .lint(LintOptions::default())
        .findings
        .iter()
        .any(|f| f.code == "FLOATING_SHELL"));

    // Flat PCB/card clean under General, thin card guarded under Print
    let s_pcb = eval_clean_scene("units(\"mm\")\npcb = box(100, 80, 1.6)");
    assert!(s_pcb.lint(LintOptions::default()).clean);
    let s_card = eval_clean_scene("units(\"mm\")\ncard = box(120, 80, 1.0)");
    assert!(s_card.lint(LintOptions::default()).clean);
    assert!(!s_card
        .lint(LintOptions::for_profile(sculta_core::LintProfile::Print))
        .clean);

    // 3:1 meshing spur gear pair clean under General
    let s_gears = eval_clean_scene(
        "units(\"mm\")\nm = 1.5\n\
         p = gear(12, module=m, h=8, bore=3, z0=0)\n\
         w = gear(36, module=m, h=8, bore=6, z0=0) | rot(0, 0, 180/36) | move(m*(12+36)/2, 0, 0)",
    );
    assert!(s_gears.lint(LintOptions::default()).clean);
}

#[test]
fn lint_of_an_empty_scene_says_nothing_was_checked() {
    // Scalars only, and a `_` helper only: neither leaves a part or instance to check.
    for code in ["w = 5", "_h = box(1, 1, 1)"] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        assert!(!report.clean, "empty scene read as clean for '{code}'");
        assert!(
            report.findings.iter().any(|f| f.code == "EMPTY_SCENE" && f.part == "scene"),
            "{code}: {:?}",
            report.findings
        );
        let text = report.full_text();
        assert!(!text.starts_with("OK"), "{code}: {text}");
        assert!(text.contains("EMPTY_SCENE"), "{code}: {text}");
        // `eval` already prints parts=0, so its auto-critique stays at 0 tokens.
        assert!(report.critique_text().is_none(), "{code}: {:?}", report.critique_text());
    }

    // One part, or one instance and nothing else, is something to check.
    for code in ["b = box(1, 1, 1)", "_p = box(1, 1, 1)\ninst(_p, at=(0, 0, 0))"] {
        let report = eval_clean_scene(code).lint(LintOptions::default());
        assert!(report.clean, "{code}: {:?}", report.findings);
        assert_eq!(report.full_text(), "OK lint: 0 findings", "{code}");
    }
}
