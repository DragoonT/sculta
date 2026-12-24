use sculta_core::export::write_stl_binary_bytes;
use sculta_core::import::import_mesh_bytes;
use sculta_core::scene::Scene;
use sculta_lang::{eval_script, Dialect};
use sculta_print::{
    compute_checked_pose, default_material_for_printer, export_3mf_bytes, get_printer,
    load_sculta_script, mcp, resolve_bore_fit, verify_spec_on_mesh, BoreOrientation,
    CalibrationStatus, DfmCheckStatus, DfmOptions, Export3mfOptions, FeatureCheckStatus,
    FitCalibrationProfile, PlacementMode, SpecContract, SpecEvalContext,
};
use serde_json::json;
use std::process::Command;

#[test]
fn issue_876_fixed_placement_nozzle_reach_and_3mf_pose() {
    let x2d = get_printer("bambu_x2d").expect("bambu_x2d");
    let x2d_dual = get_printer("bambu_x2d_dual").expect("bambu_x2d_dual");
    let pla = default_material_for_printer(x2d);

    let load_box_at = |x: f64| {
        load_sculta_script(
            &format!("units(\"mm\")\npart = box(20, 20, 5, at=({x}, 100, 2.5))"),
            "edge",
        )
        .expect("eval box")
    };

    let fixed_opts = DfmOptions {
        placement: PlacementMode::Fixed,
        ..Default::default()
    };
    let auto_opts = DfmOptions {
        placement: PlacementMode::Auto,
        ..Default::default()
    };

    // X = 0..20 passes primary X2D in fixed mode.
    let edge = load_box_at(10.0);
    let rep_primary = edge.audit(x2d, pla, &fixed_opts);
    assert!(rep_primary.printable, "{:?}", rep_primary.issues);
    assert_eq!(rep_primary.checked_pose.mode, PlacementMode::Fixed);
    assert_eq!(rep_primary.checked_pose.translation_mm, [0.0, 0.0, 0.0]);
    assert!(rep_primary.checked_pose.transform_3mf.is_none());

    // X = 0..20 passes dual in auto mode, and reports the non-zero auto translation.
    let rep_dual_auto = edge.audit(x2d_dual, pla, &auto_opts);
    assert!(rep_dual_auto.printable, "{:?}", rep_dual_auto.issues);
    assert_eq!(rep_dual_auto.checked_pose.mode, PlacementMode::Auto);
    assert!(rep_dual_auto.checked_pose.translation_mm[0] > 20.5);
    assert!(rep_dual_auto.checked_pose.transform_3mf.is_some());

    // X = 0..20 fails dual in fixed mode (outside shared envelope X >= 20.5 mm).
    let rep_dual_fixed = edge.audit(x2d_dual, pla, &fixed_opts);
    assert!(!rep_dual_fixed.printable);
    assert_eq!(
        rep_dual_fixed.checks.get("build_volume"),
        Some(&DfmCheckStatus::Fail)
    );

    // Dual fixed boundary from #876: center at X=30.4 (min X=20.4) fails; X=30.5 (min X=20.5) passes.
    let rep_30_4 = load_box_at(30.4).audit(x2d_dual, pla, &fixed_opts);
    assert!(!rep_30_4.printable, "center X=30.4 (min 20.4) must fail dual");
    let rep_30_5 = load_box_at(30.5).audit(x2d_dual, pla, &fixed_opts);
    assert!(
        rep_30_5.printable,
        "center X=30.5 (min 20.5) must pass dual: {:?}",
        rep_30_5.issues
    );

    // Negative X coordinates (center X=-5 => min X=-15) must fail fixed mode even on primary X2D.
    let rep_neg = load_box_at(-5.0).audit(x2d, pla, &fixed_opts);
    assert!(!rep_neg.printable, "negative coordinates must fail fixed mode");
    assert_eq!(
        rep_neg.checks.get("build_volume"),
        Some(&DfmCheckStatus::Fail)
    );

    // 3MF export with checked auto pose embeds `<item ... transform="1 0 0 0 1 0 0 0 1 dx dy dz"/>`.
    let mesh = edge.to_merged_mesh();
    let bb = mesh.aabb();
    let pose = compute_checked_pose(bb.min.to_array(), bb.max.to_array(), x2d_dual, &auto_opts);
    let expected_tf = pose.transform_3mf.clone().expect("non-identity transform");
    let opts_3mf = Export3mfOptions {
        build_transform_mm: Some(pose.translation_mm),
        include_thumbnail: false,
        ..Default::default()
    };
    let bytes = export_3mf_bytes(&mesh, x2d_dual, pla, &opts_3mf).expect("export 3mf");
    let rt = import_mesh_bytes(&bytes, "3mf").expect("roundtrip 3mf");
    let rt_bb = rt.aabb();
    assert!(
        (rt_bb.min.x - pose.checked_bbox_min_mm[0]).abs() < 1e-3
            && (rt_bb.min.y - pose.checked_bbox_min_mm[1]).abs() < 1e-3
            && (rt_bb.min.z - pose.checked_bbox_min_mm[2]).abs() < 1e-3,
        "3MF round-trip bbox {:?}..{:?} must match checked pose {:?}..{:?} (transform='{expected_tf}')",
        rt_bb.min,
        rt_bb.max,
        pose.checked_bbox_min_mm,
        pose.checked_bbox_max_mm
    );
}

#[test]
fn issue_881_bore_spec_position_diameter_through_blind_and_1to1_matching() {
    let build_stl_mesh = |script: &str| {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, script).expect("eval");
        let p = s.get_part("part").expect("part");
        let stl = write_stl_binary_bytes(p).expect("stl");
        import_mesh_bytes(&stl, "stl").expect("reload stl")
    };

    let spec = SpecContract::from_json_str(
        r#"{
            "units": "mm",
            "bores": [
                {
                    "id": "mount_a",
                    "axis": "z",
                    "center_mm": [5.0, 4.0],
                    "pos_tol_mm": 0.05,
                    "diameter_mm": 6.0,
                    "diameter_tol_mm": 0.05,
                    "kind": "through",
                    "required": true
                }
            ]
        }"#,
    )
    .expect("valid spec");

    // 1. Correct STL plate (Ø6 through hole at (5, 4)) passes.
    let good = build_stl_mesh("units(\"mm\")\npart = box(40,30,6,z0=0) | cut(cyl(3,10,at=(5,4,3)))");
    let r_good = verify_spec_on_mesh(&good, &spec, None);
    assert!(r_good.passed, "expected pass: {r_good:?}");
    assert_eq!(r_good.passed_count, 1);
    assert_eq!(r_good.failed_count, 0);
    assert_eq!(r_good.unchecked_count, 0);

    // 2. Misplaced hole at (7, 4) fails and reports ~2 mm X error.
    let shifted =
        build_stl_mesh("units(\"mm\")\npart = box(40,30,6,z0=0) | cut(cyl(3,10,at=(7,4,3)))");
    let r_shift = verify_spec_on_mesh(&shifted, &spec, None);
    assert!(!r_shift.passed);
    let f = &r_shift.features[0];
    assert_eq!(f.id, "mount_a");
    assert_eq!(f.status, FeatureCheckStatus::Fail);
    assert_eq!(f.units, "mm");
    let errs = f.errors.as_ref().expect("errors");
    assert!((errs.delta_mm[0] - 2.0).abs() < 0.05, "expected +2 mm X delta, got {:?}", errs.delta_mm);
    assert!((errs.position_error_mm - 2.0).abs() < 0.05);

    // 3. Blind pocket at (5, 4) (depth 4 mm in 6 mm plate) fails `through` requirement,
    //    and passes a matching `blind` depth requirement.
    let blind = build_stl_mesh(
        "units(\"mm\")\npart = box(40,30,6,z0=0) | cut(cyl(3,6,z0=2,at=(5,4,0)))",
    );
    let r_blind_vs_through = verify_spec_on_mesh(&blind, &spec, None);
    assert!(!r_blind_vs_through.passed);
    let fb = &r_blind_vs_through.features[0];
    assert_eq!(fb.status, FeatureCheckStatus::Fail);
    assert!(!fb.measured.as_ref().expect("measured").through);
    assert!(fb.reason.as_deref().unwrap_or("").contains("blind"));

    let blind_spec = SpecContract::from_json_str(
        r#"{
            "units": "mm",
            "bores": [
                {
                    "id": "pocket_a",
                    "axis": "z",
                    "center_mm": [5.0, 4.0],
                    "pos_tol_mm": 0.05,
                    "diameter_mm": 6.0,
                    "diameter_tol_mm": 0.05,
                    "kind": "blind",
                    "depth_mm": 4.0,
                    "depth_tol_mm": 0.1
                }
            ]
        }"#,
    )
    .expect("blind spec");
    let r_blind_ok = verify_spec_on_mesh(&blind, &blind_spec, None);
    assert!(r_blind_ok.passed, "expected blind spec pass: {r_blind_ok:?}");

    // 4. Two requirements cannot both be satisfied by the same measured hole.
    let dup_spec = SpecContract::from_json_str(
        r#"{
            "units": "mm",
            "bores": [
                { "id": "h1", "axis": "z", "center_mm": [5.0, 4.0], "diameter_mm": 6.0 },
                { "id": "h2", "axis": "z", "center_mm": [5.0, 4.0], "diameter_mm": 6.0 }
            ]
        }"#,
    )
    .expect("dup spec");
    let r_dup = verify_spec_on_mesh(&good, &dup_spec, None);
    assert!(!r_dup.passed);
    assert_eq!(r_dup.passed_count, 1);
    assert_eq!(r_dup.failed_count, 1);

    // 5. Empty mesh reports `unchecked` with an explicit reason (never conflated with pass).
    let empty = sculta_core::PolyMesh::new();
    let r_empty = verify_spec_on_mesh(&empty, &spec, None);
    assert!(!r_empty.passed);
    assert_eq!(r_empty.unchecked_count, 1);
    assert_eq!(r_empty.features[0].status, FeatureCheckStatus::Unchecked);
    assert!(!r_empty.unchecked[0].reason.is_empty());
}

#[test]
fn issue_882_measured_fit_allowances_and_orientation_isolation() {
    let profile = FitCalibrationProfile::from_json_str(
        r#"{
            "units": "mm",
            "entries": [
                {
                    "printer": "bambu_p1s",
                    "nozzle_mm": 0.4,
                    "material": "PLA",
                    "orientation": "vertical",
                    "bore_undersize_diameter_mm": 0.20,
                    "notes": "coupon #12 vertical bore undersize"
                },
                {
                    "printer": "bambu_x1c",
                    "nozzle_mm": 0.4,
                    "material": "PLA",
                    "orientation": "vertical",
                    "bore_undersize_diameter_mm": 0.0
                }
            ]
        }"#,
    )
    .expect("valid profile");

    // 1. Exact #882 example: 10.00 shaft + 0.15 radial clearance => 10.30 target bore;
    //    +0.20 vertical diametral undersize => 10.50 cutter.
    let v_cal = resolve_bore_fit(
        Some(&profile),
        "bambu_p1s",
        0.4,
        "PLA",
        BoreOrientation::Vertical,
        10.0,
        0.15,
    )
    .expect("resolve vertical");
    assert_eq!(v_cal.calibration_status, CalibrationStatus::Calibrated);
    assert!((v_cal.nominal_shaft_diameter_mm - 10.0).abs() < 1e-12);
    assert!((v_cal.radial_clearance_mm - 0.15).abs() < 1e-12);
    assert!((v_cal.target_finished_bore_diameter_mm - 10.30).abs() < 1e-12);
    assert_eq!(v_cal.diametral_correction_mm, Some(0.20));
    assert!((v_cal.compensated_cutter_diameter_mm - 10.50).abs() < 1e-12);

    // 2. Zero compensation entry yields 10.30 cutter with Calibrated status.
    let v_zero = resolve_bore_fit(
        Some(&profile),
        "bambu_x1c",
        0.4,
        "PLA",
        BoreOrientation::Vertical,
        10.0,
        0.15,
    )
    .expect("resolve zero");
    assert_eq!(v_zero.calibration_status, CalibrationStatus::Calibrated);
    assert_eq!(v_zero.diametral_correction_mm, Some(0.0));
    assert!((v_zero.compensated_cutter_diameter_mm - 10.30).abs() < 1e-12);

    // 3. Horizontal bore NEVER silently inherits vertical calibration!
    let h_miss = resolve_bore_fit(
        Some(&profile),
        "bambu_p1s",
        0.4,
        "PLA",
        BoreOrientation::Horizontal,
        10.0,
        0.15,
    )
    .expect("resolve horizontal");
    assert_eq!(h_miss.calibration_status, CalibrationStatus::Missing);
    assert_eq!(h_miss.diametral_correction_mm, None);
    assert!((h_miss.target_finished_bore_diameter_mm - 10.30).abs() < 1e-12);
    assert!((h_miss.compensated_cutter_diameter_mm - 10.30).abs() < 1e-12);
    assert!(h_miss.note.as_deref().unwrap_or("").contains("missing calibration"));

    // 4. End-to-end calibrated bore spec verification on an exported mesh cut at Ø10.50 mm.
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "units(\"mm\")\npart = box(30,30,8,z0=0) | cut(cyl(5.25,12,at=(0,0,4)))",
    )
    .expect("eval");
    let mesh = s.get_part("part").expect("part");
    let cal_spec = SpecContract::from_json_str(
        r#"{
            "units": "mm",
            "bores": [
                {
                    "id": "bearing_bore",
                    "axis": "z",
                    "center_mm": [0.0, 0.0],
                    "nominal_shaft_diameter_mm": 10.0,
                    "radial_clearance_mm": 0.15,
                    "diameter_tol_mm": 0.05
                }
            ]
        }"#,
    )
    .expect("cal spec");
    let ctx = SpecEvalContext {
        printer_id: "bambu_p1s",
        nozzle_mm: 0.4,
        material_id: "PLA",
        calibration: Some(&profile),
    };
    let rep = verify_spec_on_mesh(mesh, &cal_spec, Some(ctx));
    assert!(rep.passed, "calibrated 10.50 mm cutter bore must pass: {rep:?}");
    let fit = rep.features[0].fit.as_ref().expect("fit report");
    assert!((fit.target_finished_bore_diameter_mm - 10.30).abs() < 1e-12);
    assert!((fit.compensated_cutter_diameter_mm - 10.50).abs() < 1e-12);
}

#[test]
fn cli_and_mcp_parity_for_placement_spec_and_calibration() {
    // MCP print_check with placement=fixed fails on X=0..20 for bambu_x2d_dual.
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "print_check",
            "arguments": {
                "input": "units(\"mm\")\npart = box(20,20,5,at=(10,100,2.5))",
                "printer": "bambu_x2d_dual",
                "placement": "fixed"
            }
        }
    });
    let resp = mcp::handle_jsonrpc_value(&req).expect("mcp resp");
    let text = resp["result"]["content"][0]["text"].as_str().expect("text");
    let body: serde_json::Value = serde_json::from_str(text).expect("json");
    assert_eq!(body["printable"], false);
    assert_eq!(body["checked_pose"]["mode"], "fixed");

    // MCP print_check with inline spec catches misplaced bore.
    let req_spec = json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "print_check",
            "arguments": {
                "input": "units(\"mm\")\npart = box(40,30,6,z0=0) | cut(cyl(3,10,at=(7,4,3)))",
                "printer": "bambu_x2d",
                "spec": {
                    "units": "mm",
                    "bores": [{
                        "id": "m1",
                        "axis": "z",
                        "center_mm": [5.0, 4.0],
                        "diameter_mm": 6.0,
                        "pos_tol_mm": 0.05,
                        "diameter_tol_mm": 0.05,
                        "kind": "through"
                    }]
                }
            }
        }
    });
    let resp_spec = mcp::handle_jsonrpc_value(&req_spec).expect("mcp spec resp");
    let text_spec = resp_spec["result"]["content"][0]["text"]
        .as_str()
        .expect("text");
    let body_spec: serde_json::Value = serde_json::from_str(text_spec).expect("json");
    assert_eq!(body_spec["printable"], false);
    assert_eq!(body_spec["spec_report"]["passed"], false);
    assert_eq!(body_spec["spec_report"]["features"][0]["id"], "m1");

    // MCP print_profiles with fit query + inline calibration.
    let req_fit = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "print_profiles",
            "arguments": {
                "printer": "bambu_p1s",
                "material": "PLA",
                "nozzle": 0.4,
                "calibration": {
                    "units": "mm",
                    "entries": [{
                        "printer": "bambu_p1s",
                        "nozzle_mm": 0.4,
                        "material": "PLA",
                        "orientation": "vertical",
                        "bore_undersize_diameter_mm": 0.20
                    }]
                },
                "fit": {
                    "nominal_shaft_diameter_mm": 10.0,
                    "radial_clearance_mm": 0.15,
                    "orientation": "vertical"
                }
            }
        }
    });
    let resp_fit = mcp::handle_jsonrpc_value(&req_fit).expect("mcp fit resp");
    let text_fit = resp_fit["result"]["content"][0]["text"]
        .as_str()
        .expect("text");
    let body_fit: serde_json::Value = serde_json::from_str(text_fit).expect("json");
    assert_eq!(body_fit["calibration_status"], "calibrated");
    assert_eq!(body_fit["target_finished_bore_diameter_mm"], 10.3);
    assert_eq!(body_fit["compensated_cutter_diameter_mm"], 10.5);

    // CLI binary smoke: `sculta-print fit --shaft 10 --clearance 0.15 --orientation horizontal --json`
    let bin = env!("CARGO_BIN_EXE_sculta-print");
    let out = Command::new(bin)
        .args([
            "fit",
            "--shaft",
            "10.0",
            "--clearance",
            "0.15",
            "--orientation",
            "horizontal",
            "--json",
        ])
        .output()
        .expect("run sculta-print fit");
    assert!(out.status.success());
    let fit_json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("fit json");
    assert_eq!(fit_json["calibration_status"], "missing");
    assert_eq!(fit_json["target_finished_bore_diameter_mm"], 10.3);
    assert_eq!(fit_json["compensated_cutter_diameter_mm"], 10.3);
}
