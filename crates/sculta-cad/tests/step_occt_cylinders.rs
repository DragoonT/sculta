use sculta_cad::step_import::{import_step_bytes, inspect_step_bytes};
use sculta_core::analytic::AnalyticSurface;
use sculta_core::invariants::MeshInvariants;

/// Realistic OCCT / build123d STEP AP214 encoding of `Cylinder(5, 8)` centered at Z in [-4, 4]:
/// - Top and bottom planar caps bounded by a single `SURFACE_CURVE` wrapping a closed `CIRCLE`.
/// - Cylindrical wall bounded by a single `FACE_BOUND` whose `EDGE_LOOP` contains a `SEAM_CURVE`
///   traversed forward and backward connecting the top and bottom `SURFACE_CURVE(CIRCLE)` edges.
fn occt_cylinder_step(seam_angle_deg: f64) -> String {
    let r = 5.0_f64;
    let (sa, ca) = seam_angle_deg.to_radians().sin_cos();
    let (sx, sy) = (r * ca, r * sa);
    format!(
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('cylinder.step','2026-12-22T00:00:00',('Author'),(''),'Open CASCADE STEP processor 8.0','build123d','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));
ENDSEC;
DATA;
#1 = APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#2);
#2 = APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#3 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('Cylinder',#11);
#11 = CLOSED_SHELL('',(#20,#60,#80));

/* Cylindrical wall face with SEAM_CURVE and SURFACE_CURVE circles */
#20 = ADVANCED_FACE('',(#21),#22,.T.);
#21 = FACE_BOUND('',#23,.T.);
#22 = CYLINDRICAL_SURFACE('',#24,5.);
#23 = EDGE_LOOP('',(#25,#26,#27,#28));
#24 = AXIS2_PLACEMENT_3D('',#29,#30,#31);
#25 = ORIENTED_EDGE('',*,*,#40,.T.);
#26 = ORIENTED_EDGE('',*,*,#41,.T.);
#27 = ORIENTED_EDGE('',*,*,#40,.F.);
#28 = ORIENTED_EDGE('',*,*,#42,.F.);
#29 = CARTESIAN_POINT('',(0.,0.,-4.));
#30 = DIRECTION('',(0.,0.,1.));
#31 = DIRECTION('',(1.,0.,0.));

#35 = VERTEX_POINT('',#36);
#36 = CARTESIAN_POINT('',({sx:.8},{sy:.8},-4.));
#37 = VERTEX_POINT('',#38);
#38 = CARTESIAN_POINT('',({sx:.8},{sy:.8},4.));

/* Seam edge: SEAM_CURVE wrapping LINE */
#40 = EDGE_CURVE('',#35,#37,#43,.T.);
#43 = SEAM_CURVE('',#44,(#45,#46),.PCURVE_S1.);
#44 = LINE('',#36,#47);
#45 = PCURVE('',#22,#48);
#46 = PCURVE('',#22,#48);
#47 = VECTOR('',#30,1.);
#48 = DEFINITIONAL_REPRESENTATION('',(),#49);
#49 = GEOMETRIC_REPRESENTATION_CONTEXT(2);

/* Top circle: SURFACE_CURVE wrapping CIRCLE */
#41 = EDGE_CURVE('',#37,#37,#50,.T.);
#50 = SURFACE_CURVE('',#51,(#52),.PCURVE_S1.);
#51 = CIRCLE('',#53,5.);
#52 = PCURVE('',#22,#48);
#53 = AXIS2_PLACEMENT_3D('',#54,#30,#31);
#54 = CARTESIAN_POINT('',(0.,0.,4.));

/* Bottom circle: SURFACE_CURVE wrapping CIRCLE */
#42 = EDGE_CURVE('',#35,#35,#55,.T.);
#55 = SURFACE_CURVE('',#56,(#57),.PCURVE_S1.);
#56 = CIRCLE('',#58,5.);
#57 = PCURVE('',#22,#48);
#58 = AXIS2_PLACEMENT_3D('',#29,#30,#31);

/* Top planar disk */
#60 = ADVANCED_FACE('',(#61),#62,.T.);
#61 = FACE_OUTER_BOUND('',#63,.T.);
#62 = PLANE('',#53);
#63 = EDGE_LOOP('',(#64));
#64 = ORIENTED_EDGE('',*,*,#41,.T.);

/* Bottom planar disk */
#80 = ADVANCED_FACE('',(#81),#82,.F.);
#81 = FACE_OUTER_BOUND('',#83,.T.);
#82 = PLANE('',#58);
#83 = EDGE_LOOP('',(#84));
#84 = ORIENTED_EDGE('',*,*,#42,.F.);
ENDSEC;
END-ISO-10303-21;
"#
    )
}

/// Realistic OCCT / build123d STEP AP214 encoding of `Box(40, 30, 6) - Cylinder(5, 8)`:
/// 4 outer box side planes, top/bottom planes with circular `FACE_BOUND` hole (`SURFACE_CURVE(CIRCLE)`),
/// and an inward-facing `CYLINDRICAL_SURFACE` (`same_sense = .F.`) with a `SEAM_CURVE`.
fn occt_plate_with_through_hole_step() -> String {
    r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('plate.step','2026-12-22T00:00:00',('Author'),(''),'Open CASCADE STEP processor 8.0','build123d','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('PlateWithHole',#11);
#11 = CLOSED_SHELL('',(#100,#110,#120,#130,#140,#150,#200));

/* Directions */
#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(-1.,0.,0.));
#22 = DIRECTION('',(0.,1.,0.));
#23 = DIRECTION('',(0.,-1.,0.));
#24 = DIRECTION('',(0.,0.,1.));
#25 = DIRECTION('',(0.,0.,-1.));

/* Box corners: x in [-20, 20], y in [-15, 15], z in [-3, 3] */
#30 = CARTESIAN_POINT('',(-20.,-15.,-3.));
#31 = CARTESIAN_POINT('',( 20.,-15.,-3.));
#32 = CARTESIAN_POINT('',( 20., 15.,-3.));
#33 = CARTESIAN_POINT('',(-20., 15.,-3.));
#34 = CARTESIAN_POINT('',(-20.,-15., 3.));
#35 = CARTESIAN_POINT('',( 20.,-15., 3.));
#36 = CARTESIAN_POINT('',( 20., 15., 3.));
#37 = CARTESIAN_POINT('',(-20., 15., 3.));

#40 = VERTEX_POINT('',#30);
#41 = VERTEX_POINT('',#31);
#42 = VERTEX_POINT('',#32);
#43 = VERTEX_POINT('',#33);
#44 = VERTEX_POINT('',#34);
#45 = VERTEX_POINT('',#35);
#46 = VERTEX_POINT('',#36);
#47 = VERTEX_POINT('',#37);

/* Box edges (12 lines) */
#50 = LINE('',#30,#59); #59 = VECTOR('',#20,1.);
#51 = LINE('',#31,#59);
#52 = LINE('',#32,#59);
#53 = LINE('',#33,#59);
#60 = EDGE_CURVE('',#40,#41,#50,.T.);
#61 = EDGE_CURVE('',#41,#42,#51,.T.);
#62 = EDGE_CURVE('',#42,#43,#52,.T.);
#63 = EDGE_CURVE('',#43,#40,#53,.T.);
#64 = EDGE_CURVE('',#44,#45,#50,.T.);
#65 = EDGE_CURVE('',#45,#46,#51,.T.);
#66 = EDGE_CURVE('',#46,#47,#52,.T.);
#67 = EDGE_CURVE('',#47,#44,#53,.T.);
#68 = EDGE_CURVE('',#40,#44,#50,.T.);
#69 = EDGE_CURVE('',#41,#45,#51,.T.);
#70 = EDGE_CURVE('',#42,#46,#52,.T.);
#71 = EDGE_CURVE('',#43,#47,#53,.T.);

/* Hole seam vertices and curves (R=5 at Z=-3 and Z=+3) */
#80 = CARTESIAN_POINT('',(0.,0.,-3.));
#81 = CARTESIAN_POINT('',(0.,0., 3.));
#82 = CARTESIAN_POINT('',(5.,0.,-3.));
#83 = CARTESIAN_POINT('',(5.,0., 3.));
#84 = VERTEX_POINT('',#82);
#85 = VERTEX_POINT('',#83);

#86 = AXIS2_PLACEMENT_3D('',#80,#24,#20);
#87 = AXIS2_PLACEMENT_3D('',#81,#24,#20);
#88 = CYLINDRICAL_SURFACE('',#86,5.);

#89 = LINE('',#82,#99); #99 = VECTOR('',#24,1.);
#90 = SEAM_CURVE('',#89,(#98),.PCURVE_S1.);
#91 = EDGE_CURVE('',#84,#85,#90,.T.);
#92 = CIRCLE('',#87,5.);
#93 = SURFACE_CURVE('',#92,(#98),.PCURVE_S1.);
#94 = EDGE_CURVE('',#85,#85,#93,.T.);
#95 = CIRCLE('',#86,5.);
#96 = SURFACE_CURVE('',#95,(#98),.PCURVE_S1.);
#97 = EDGE_CURVE('',#84,#84,#96,.T.);
#98 = PCURVE('',#88,#980);
#980 = DEFINITIONAL_REPRESENTATION('',(),#981);
#981 = GEOMETRIC_REPRESENTATION_CONTEXT(2);

/* Front (-Y) face */
#100 = ADVANCED_FACE('',(#101),#102,.T.);
#101 = FACE_OUTER_BOUND('',#103,.T.);
#102 = PLANE('',#104); #104 = AXIS2_PLACEMENT_3D('',#30,#23,#20);
#103 = EDGE_LOOP('',(#105,#106,#107,#108));
#105 = ORIENTED_EDGE('',*,*,#60,.T.);
#106 = ORIENTED_EDGE('',*,*,#69,.T.);
#107 = ORIENTED_EDGE('',*,*,#64,.F.);
#108 = ORIENTED_EDGE('',*,*,#68,.F.);

/* Right (+X) face */
#110 = ADVANCED_FACE('',(#111),#112,.T.);
#111 = FACE_OUTER_BOUND('',#113,.T.);
#112 = PLANE('',#114); #114 = AXIS2_PLACEMENT_3D('',#31,#20,#22);
#113 = EDGE_LOOP('',(#115,#116,#117,#118));
#115 = ORIENTED_EDGE('',*,*,#61,.T.);
#116 = ORIENTED_EDGE('',*,*,#70,.T.);
#117 = ORIENTED_EDGE('',*,*,#65,.F.);
#118 = ORIENTED_EDGE('',*,*,#69,.F.);

/* Back (+Y) face */
#120 = ADVANCED_FACE('',(#121),#122,.T.);
#121 = FACE_OUTER_BOUND('',#123,.T.);
#122 = PLANE('',#124); #124 = AXIS2_PLACEMENT_3D('',#32,#22,#21);
#123 = EDGE_LOOP('',(#125,#126,#127,#128));
#125 = ORIENTED_EDGE('',*,*,#62,.T.);
#126 = ORIENTED_EDGE('',*,*,#71,.T.);
#127 = ORIENTED_EDGE('',*,*,#66,.F.);
#128 = ORIENTED_EDGE('',*,*,#70,.F.);

/* Left (-X) face */
#130 = ADVANCED_FACE('',(#131),#132,.T.);
#131 = FACE_OUTER_BOUND('',#133,.T.);
#132 = PLANE('',#134); #134 = AXIS2_PLACEMENT_3D('',#33,#21,#23);
#133 = EDGE_LOOP('',(#135,#136,#137,#138));
#135 = ORIENTED_EDGE('',*,*,#63,.T.);
#136 = ORIENTED_EDGE('',*,*,#68,.T.);
#137 = ORIENTED_EDGE('',*,*,#67,.F.);
#138 = ORIENTED_EDGE('',*,*,#71,.F.);

/* Top (+Z) face with circular hole bound */
#140 = ADVANCED_FACE('',(#141,#142),#143,.T.);
#141 = FACE_OUTER_BOUND('',#144,.T.);
#142 = FACE_BOUND('',#145,.T.);
#143 = PLANE('',#87);
#144 = EDGE_LOOP('',(#146,#147,#148,#149));
#146 = ORIENTED_EDGE('',*,*,#64,.T.);
#147 = ORIENTED_EDGE('',*,*,#65,.T.);
#148 = ORIENTED_EDGE('',*,*,#66,.T.);
#149 = ORIENTED_EDGE('',*,*,#67,.T.);
#145 = EDGE_LOOP('',(#1490));
#1490 = ORIENTED_EDGE('',*,*,#94,.F.);

/* Bottom (-Z) face with circular hole bound */
#150 = ADVANCED_FACE('',(#151,#152),#153,.F.);
#151 = FACE_OUTER_BOUND('',#154,.T.);
#152 = FACE_BOUND('',#155,.T.);
#153 = PLANE('',#86);
#154 = EDGE_LOOP('',(#156,#157,#158,#159));
#156 = ORIENTED_EDGE('',*,*,#63,.F.);
#157 = ORIENTED_EDGE('',*,*,#62,.F.);
#158 = ORIENTED_EDGE('',*,*,#61,.F.);
#159 = ORIENTED_EDGE('',*,*,#60,.F.);
#155 = EDGE_LOOP('',(#1590));
#1590 = ORIENTED_EDGE('',*,*,#97,.T.);

/* Cylindrical through-hole wall (inward normal: same_sense = .F.) */
#200 = ADVANCED_FACE('',(#201),#88,.F.);
#201 = FACE_BOUND('',#202,.T.);
#202 = EDGE_LOOP('',(#203,#204,#205,#206));
#203 = ORIENTED_EDGE('',*,*,#91,.T.);
#204 = ORIENTED_EDGE('',*,*,#94,.T.);
#205 = ORIENTED_EDGE('',*,*,#91,.F.);
#206 = ORIENTED_EDGE('',*,*,#97,.F.);
ENDSEC;
END-ISO-10303-21;
"#
    .to_string()
}

#[test]
fn occt_plate_with_through_hole_imports_watertight() {
    let step = occt_plate_with_through_hole_step();
    let summary = inspect_step_bytes(step.as_bytes()).expect("inspect plate STEP");
    assert_eq!(summary.solids.len(), 1);
    assert_eq!(summary.total_surfaces.get("Cylinder"), Some(&1));
    assert_eq!(summary.total_curves.get("Circle"), Some(&2));

    let imported = import_step_bytes(step.as_bytes()).expect("import plate STEP");
    assert!(
        imported.is_watertight(),
        "expected watertight plate import, got defect: {:?}",
        imported.defect_summary()
    );
    assert!(imported.skipped_faces.is_empty());
    assert!(imported.open_parts.is_empty());

    let mesh = imported
        .scene
        .get_part("PlateWithHole")
        .expect("PlateWithHole part");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "plate not watertight: {inv:?}");

    // True volume: 40*30*6 - pi*5^2*6 = 7200 - 471.2389 = 6728.7611 mm^3.
    // 24-gon cylinder approximation has area 24*0.5*r^2*sin(15 deg) = 25*3.1058, so ~6734.1 mm^3.
    let vol = mesh.signed_volume();
    assert!(
        (vol - 6728.76).abs() < 15.0,
        "expected volume near 6728.76 mm^3, got {vol}"
    );
    let has_cyl_r5 = mesh.surfaces.iter().any(|s| {
        matches!(s, AnalyticSurface::Cylinder { radius, .. } if (*radius - 5.0).abs() < 1e-9)
    });
    assert!(has_cyl_r5, "analytic cylinder surface R=5 must be preserved");
}

#[test]
fn occt_standalone_cylinder_with_seam_imports_watertight() {
    for seam_deg in [0.0, 37.0, 123.5] {
        let step = occt_cylinder_step(seam_deg);
        let imported = import_step_bytes(step.as_bytes())
            .unwrap_or_else(|e| panic!("seam {seam_deg} deg failed: {e}"));
        assert!(
            imported.is_watertight(),
            "seam {seam_deg} deg not watertight: {:?}",
            imported.defect_summary()
        );
        let mesh = imported.scene.get_part("Cylinder").expect("Cylinder part");
        let inv = MeshInvariants::compute(mesh);
        assert!(inv.is_valid_solid(), "seam {seam_deg} deg: {inv:?}");
        // True volume: pi*5^2*8 = 628.32; 24-gon prism ~ 621.17.
        let vol = mesh.signed_volume();
        assert!(
            (vol - 621.17).abs() < 12.0,
            "seam {seam_deg} deg: unexpected volume {vol}"
        );
        let has_cyl_r5 = mesh.surfaces.iter().any(|s| {
            matches!(s, AnalyticSurface::Cylinder { radius, .. } if (*radius - 5.0).abs() < 1e-9)
        });
        assert!(has_cyl_r5, "analytic cylinder surface R=5 must be preserved");
    }
}

#[test]
fn occt_cone_with_seam_to_apex_imports_watertight() {
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('cone.step','2026-12-22T00:00:00',('Author'),(''),'OCCT','build123d','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('Cone',#11);
#11 = CLOSED_SHELL('',(#20,#60));

#29 = CARTESIAN_POINT('',(0.,0.,0.));
#30 = DIRECTION('',(0.,0.,1.));
#31 = DIRECTION('',(1.,0.,0.));
#24 = AXIS2_PLACEMENT_3D('',#29,#30,#31);
#22 = CONICAL_SURFACE('',#24,5.,-0.4636476090008061);

#35 = VERTEX_POINT('',#36);
#36 = CARTESIAN_POINT('',(5.,0.,0.));
#37 = VERTEX_POINT('',#38);
#38 = CARTESIAN_POINT('',(0.,0.,10.));

#40 = EDGE_CURVE('',#35,#37,#43,.T.);
#43 = SEAM_CURVE('',#44,(#45),.PCURVE_S1.);
#44 = LINE('',#36,#47);
#45 = PCURVE('',#22,#48);
#47 = VECTOR('',#30,1.);
#48 = DEFINITIONAL_REPRESENTATION('',(),#49);
#49 = GEOMETRIC_REPRESENTATION_CONTEXT(2);

#42 = EDGE_CURVE('',#35,#35,#55,.T.);
#55 = SURFACE_CURVE('',#56,(#57),.PCURVE_S1.);
#56 = CIRCLE('',#24,5.);
#57 = PCURVE('',#22,#48);

#20 = ADVANCED_FACE('',(#21),#22,.T.);
#21 = FACE_BOUND('',#23,.T.);
#23 = EDGE_LOOP('',(#25,#26,#27));
#25 = ORIENTED_EDGE('',*,*,#40,.T.);
#26 = ORIENTED_EDGE('',*,*,#40,.F.);
#27 = ORIENTED_EDGE('',*,*,#42,.T.);

#60 = ADVANCED_FACE('',(#61),#62,.F.);
#61 = FACE_OUTER_BOUND('',#63,.T.);
#62 = PLANE('',#24);
#63 = EDGE_LOOP('',(#64));
#64 = ORIENTED_EDGE('',*,*,#42,.F.);
ENDSEC;
END-ISO-10303-21;
"#;
    let imported = import_step_bytes(step.as_bytes()).expect("import cone STEP");
    assert!(
        imported.is_watertight(),
        "cone not watertight: {:?}",
        imported.defect_summary()
    );
    let mesh = imported.scene.get_part("Cone").expect("Cone part");
    assert!(MeshInvariants::compute(mesh).is_valid_solid());
    // True volume: (1/3) * pi * 5^2 * 10 = 261.80 mm^3 (24-gon ~ 258.82).
    let vol = mesh.signed_volume();
    assert!(
        (vol - 258.82).abs() < 10.0,
        "unexpected cone volume {vol}"
    );
}
