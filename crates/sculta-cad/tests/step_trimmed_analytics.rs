use sculta_cad::step_import::import_step_bytes;
use sculta_core::invariants::MeshInvariants;

/// #855: exact `sphere_cap.step` from the issue (sphere R=5 cut at z=2) must import as a
/// watertight spherical cap (z in 2..5, volume ~113.097 mm^3), NOT a full untrimmed sphere.
#[test]
fn issue_855_trimmed_sphere_cap_imports_watertight() {
    let sphere_cap_step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('Open CASCADE Shape Model','2026-12-22T15:04:45',('Author'),(
    'Open CASCADE'),'Open CASCADE STEP processor 8.0','Open CASCADE 8.0'
  ,'Unknown');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = APPLICATION_PROTOCOL_DEFINITION('international standard',
  'automotive_design',2000,#2);
#2 = APPLICATION_CONTEXT(
  'core data for automotive mechanical design processes');
#3 = SHAPE_DEFINITION_REPRESENTATION(#4,#10);
#4 = PRODUCT_DEFINITION_SHAPE('','',#5);
#5 = PRODUCT_DEFINITION('design','',#6,#9);
#6 = PRODUCT_DEFINITION_FORMATION('','',#7);
#7 = PRODUCT('Open CASCADE STEP translator 8.0 1',
  'Open CASCADE STEP translator 8.0 1','',(#8));
#8 = PRODUCT_CONTEXT('',#2,'mechanical');
#9 = PRODUCT_DEFINITION_CONTEXT('part definition',#2,'design');
#10 = ADVANCED_BREP_SHAPE_REPRESENTATION('',(#11,#15),#83);
#11 = AXIS2_PLACEMENT_3D('',#12,#13,#14);
#12 = CARTESIAN_POINT('',(0.,0.,0.));
#13 = DIRECTION('',(0.,0.,1.));
#14 = DIRECTION('',(1.,0.,-0.));
#15 = MANIFOLD_SOLID_BREP('',#16);
#16 = CLOSED_SHELL('',(#17,#79));
#17 = ADVANCED_FACE('',(#18),#33,.T.);
#18 = FACE_BOUND('',#19,.T.);
#19 = EDGE_LOOP('',(#20,#51,#52));
#20 = ORIENTED_EDGE('',*,*,#21,.T.);
#21 = EDGE_CURVE('',#22,#24,#26,.T.);
#22 = VERTEX_POINT('',#23);
#23 = CARTESIAN_POINT('',(4.582575694956,-1.122407331336E-15,2.));
#24 = VERTEX_POINT('',#25);
#25 = CARTESIAN_POINT('',(3.061616997868E-16,-7.498798913309E-32,5.));
#26 = SEAM_CURVE('',#27,(#32,#44),.PCURVE_S1.);
#27 = CIRCLE('',#28,5.);
#28 = AXIS2_PLACEMENT_3D('',#29,#30,#31);
#29 = CARTESIAN_POINT('',(0.,0.,0.));
#30 = DIRECTION('',(-2.449293598295E-16,-1.,0.));
#31 = DIRECTION('',(1.,-2.449293598295E-16,0.));
#32 = PCURVE('',#33,#38);
#33 = SPHERICAL_SURFACE('',#34,5.);
#34 = AXIS2_PLACEMENT_3D('',#35,#36,#37);
#35 = CARTESIAN_POINT('',(0.,0.,0.));
#36 = DIRECTION('',(0.,0.,1.));
#37 = DIRECTION('',(1.,0.,0.));
#38 = DEFINITIONAL_REPRESENTATION('',(#39),#43);
#39 = LINE('',#40,#41);
#40 = CARTESIAN_POINT('',(6.28318530718,-6.28318530718));
#41 = VECTOR('',#42,1.);
#42 = DIRECTION('',(0.,1.));
#43 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)
PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D SPACE',''
  ) );
#44 = PCURVE('',#33,#45);
#45 = DEFINITIONAL_REPRESENTATION('',(#46),#50);
#46 = LINE('',#47,#48);
#47 = CARTESIAN_POINT('',(0.,-6.28318530718));
#48 = VECTOR('',#49,1.);
#49 = DIRECTION('',(0.,1.));
#50 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)
PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D SPACE',''
  ) );
#51 = ORIENTED_EDGE('',*,*,#21,.F.);
#52 = ORIENTED_EDGE('',*,*,#53,.T.);
#53 = EDGE_CURVE('',#22,#22,#54,.T.);
#54 = SURFACE_CURVE('',#55,(#60,#67),.PCURVE_S1.);
#55 = CIRCLE('',#56,4.582575694956);
#56 = AXIS2_PLACEMENT_3D('',#57,#58,#59);
#57 = CARTESIAN_POINT('',(0.,0.,2.));
#58 = DIRECTION('',(0.,0.,1.));
#59 = DIRECTION('',(1.,0.,-0.));
#60 = PCURVE('',#33,#61);
#61 = DEFINITIONAL_REPRESENTATION('',(#62),#66);
#62 = LINE('',#63,#64);
#63 = CARTESIAN_POINT('',(0.,0.411516846067));
#64 = VECTOR('',#65,1.);
#65 = DIRECTION('',(1.,0.));
#66 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)
PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D SPACE',''
  ) );
#67 = PCURVE('',#68,#73);
#68 = PLANE('',#69);
#69 = AXIS2_PLACEMENT_3D('',#70,#71,#72);
#70 = CARTESIAN_POINT('',(-10.,-10.,2.));
#71 = DIRECTION('',(0.,0.,1.));
#72 = DIRECTION('',(1.,0.,-0.));
#73 = DEFINITIONAL_REPRESENTATION('',(#74),#78);
#74 = CIRCLE('',#75,4.582575694956);
#75 = AXIS2_PLACEMENT_2D('',#76,#77);
#76 = CARTESIAN_POINT('',(10.,10.));
#77 = DIRECTION('',(1.,0.));
#78 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)
PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D SPACE',''
  ) );
#79 = ADVANCED_FACE('',(#80),#68,.F.);
#80 = FACE_BOUND('',#81,.F.);
#81 = EDGE_LOOP('',(#82));
#82 = ORIENTED_EDGE('',*,*,#53,.T.);
#83 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3)
GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#87)) GLOBAL_UNIT_ASSIGNED_CONTEXT(
(#84,#85,#86)) REPRESENTATION_CONTEXT('Context #1',
  '3D Context with UNIT and UNCERTAINTY') );
#84 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#85 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) );
#86 = ( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() );
#87 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#84,
  'distance_accuracy_value','confusion accuracy');
#88 = PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#7));
ENDSEC;
END-ISO-10303-21;
"#;

    let imported = import_step_bytes(sphere_cap_step.as_bytes()).expect("import sphere_cap");
    assert!(
        imported.is_watertight(),
        "sphere_cap must import watertight: {:?}",
        imported.defect_summary()
    );
    assert!(imported.skipped_faces.is_empty());
    assert!(imported.open_parts.is_empty());
    let name = imported.scene.part_names().into_iter().next().unwrap();
    let mesh = imported.scene.get_part(&name).unwrap();
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "invalid solid: {inv:?}");
    assert!(
        (inv.bbox_min[2] - 2.0).abs() < 1e-4 && (inv.bbox_max[2] - 5.0).abs() < 1e-3,
        "expected z in [2, 5], got [{}, {}]",
        inv.bbox_min[2],
        inv.bbox_max[2]
    );
    // Exact spherical cap volume = pi * 3^2 * (15 - 3) / 3 = 36*pi = 113.097 mm^3
    assert!(
        (inv.signed_volume - 113.097).abs() < 4.0,
        "expected volume ~113.097 mm^3, got {}",
        inv.signed_volume
    );
}

/// #855: cylinder (r=5, h=10) with a rectangular side window cut x∈[0,10], y∈[-2,2], z∈[3,7]
/// (3 bounds on outer CYLINDRICAL_SURFACE: bottom rim, top rim, window loop) must import watertight
/// with volume ~707.586 mm^3.
#[test]
fn issue_855_trimmed_cylinder_with_side_window_imports_watertight() {
    let xw = 21.0_f64.sqrt();
    let step = format!(
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Cylinder with side window'),'2;1');
FILE_NAME('cylinder_window.step','2026-12-23',('test'),('test'),'test','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(0.,0.,10.));
#12 = CARTESIAN_POINT('',(5.,0.,0.));
#13 = CARTESIAN_POINT('',(5.,0.,10.));
#14 = DIRECTION('',(0.,0.,1.));
#15 = DIRECTION('',(1.,0.,0.));
#16 = DIRECTION('',(0.,1.,0.));
#17 = DIRECTION('',(0.,0.,-1.));
#18 = DIRECTION('',(-1.,0.,0.));
#19 = DIRECTION('',(0.,-1.,0.));
#20 = AXIS2_PLACEMENT_3D('',#10,#14,#15);
#21 = AXIS2_PLACEMENT_3D('',#11,#14,#15);
#22 = CYLINDRICAL_SURFACE('',#20,5.);
#23 = PLANE('',#20);
#24 = PLANE('',#21);
#25 = CIRCLE('',#20,5.);
#26 = CIRCLE('',#21,5.);
#27 = VERTEX_POINT('',#12);
#28 = VERTEX_POINT('',#13);
#29 = EDGE_CURVE('',#27,#27,#25,.T.);
#30 = EDGE_CURVE('',#28,#28,#26,.T.);
#100 = CARTESIAN_POINT('',({xw:.12},-2.,3.));
#101 = CARTESIAN_POINT('',({xw:.12},2.,3.));
#102 = CARTESIAN_POINT('',({xw:.12},2.,7.));
#103 = CARTESIAN_POINT('',({xw:.12},-2.,7.));
#104 = CARTESIAN_POINT('',(0.,-2.,3.));
#105 = CARTESIAN_POINT('',(0.,2.,3.));
#106 = CARTESIAN_POINT('',(0.,2.,7.));
#107 = CARTESIAN_POINT('',(0.,-2.,7.));
#110 = VERTEX_POINT('',#100);
#111 = VERTEX_POINT('',#101);
#112 = VERTEX_POINT('',#102);
#113 = VERTEX_POINT('',#103);
#114 = VERTEX_POINT('',#104);
#115 = VERTEX_POINT('',#105);
#116 = VERTEX_POINT('',#106);
#117 = VERTEX_POINT('',#107);
#120 = CARTESIAN_POINT('',(0.,0.,3.));
#121 = CARTESIAN_POINT('',(0.,0.,7.));
#122 = AXIS2_PLACEMENT_3D('',#120,#14,#15);
#123 = AXIS2_PLACEMENT_3D('',#121,#14,#15);
#124 = CIRCLE('',#122,5.);
#125 = CIRCLE('',#123,5.);
#126 = VECTOR('',#14,1.);
#127 = VECTOR('',#15,1.);
#128 = VECTOR('',#16,1.);
#130 = LINE('',#101,#126);
#131 = LINE('',#100,#126);
#132 = LINE('',#104,#127);
#133 = LINE('',#105,#127);
#134 = LINE('',#106,#127);
#135 = LINE('',#107,#127);
#136 = LINE('',#104,#128);
#137 = LINE('',#107,#128);
#138 = LINE('',#104,#126);
#139 = LINE('',#105,#126);
#140 = EDGE_CURVE('',#110,#111,#124,.T.);
#141 = EDGE_CURVE('',#111,#112,#130,.T.);
#142 = EDGE_CURVE('',#112,#113,#125,.F.);
#143 = EDGE_CURVE('',#113,#110,#131,.F.);
#144 = EDGE_CURVE('',#114,#110,#132,.T.);
#145 = EDGE_CURVE('',#115,#111,#133,.T.);
#146 = EDGE_CURVE('',#116,#112,#134,.T.);
#147 = EDGE_CURVE('',#117,#113,#135,.T.);
#148 = EDGE_CURVE('',#114,#115,#136,.T.);
#149 = EDGE_CURVE('',#117,#116,#137,.T.);
#150 = EDGE_CURVE('',#114,#117,#138,.T.);
#151 = EDGE_CURVE('',#115,#116,#139,.T.);
#160 = AXIS2_PLACEMENT_3D('',#104,#14,#15);
#161 = AXIS2_PLACEMENT_3D('',#107,#17,#15);
#162 = AXIS2_PLACEMENT_3D('',#104,#16,#15);
#163 = AXIS2_PLACEMENT_3D('',#105,#19,#15);
#164 = AXIS2_PLACEMENT_3D('',#104,#15,#16);
#165 = PLANE('',#160);
#166 = PLANE('',#161);
#167 = PLANE('',#162);
#168 = PLANE('',#163);
#169 = PLANE('',#164);
#200 = ORIENTED_EDGE('',*,*,#29,.T.);
#201 = EDGE_LOOP('',(#200));
#202 = FACE_BOUND('',#201,.T.);
#203 = ORIENTED_EDGE('',*,*,#30,.F.);
#204 = EDGE_LOOP('',(#203));
#205 = FACE_BOUND('',#204,.T.);
#206 = ORIENTED_EDGE('',*,*,#140,.F.);
#207 = ORIENTED_EDGE('',*,*,#143,.F.);
#208 = ORIENTED_EDGE('',*,*,#142,.F.);
#209 = ORIENTED_EDGE('',*,*,#141,.F.);
#210 = EDGE_LOOP('',(#206,#207,#208,#209));
#211 = FACE_BOUND('',#210,.T.);
#212 = ADVANCED_FACE('',(#202,#205,#211),#22,.T.);
#220 = ORIENTED_EDGE('',*,*,#29,.F.);
#221 = EDGE_LOOP('',(#220));
#222 = FACE_OUTER_BOUND('',#221,.T.);
#223 = ADVANCED_FACE('',(#222),#23,.F.);
#230 = ORIENTED_EDGE('',*,*,#30,.T.);
#231 = EDGE_LOOP('',(#230));
#232 = FACE_OUTER_BOUND('',#231,.T.);
#233 = ADVANCED_FACE('',(#232),#24,.T.);
#240 = ORIENTED_EDGE('',*,*,#144,.T.);
#241 = ORIENTED_EDGE('',*,*,#140,.T.);
#242 = ORIENTED_EDGE('',*,*,#145,.F.);
#243 = ORIENTED_EDGE('',*,*,#148,.F.);
#244 = EDGE_LOOP('',(#240,#241,#242,#243));
#245 = FACE_OUTER_BOUND('',#244,.T.);
#246 = ADVANCED_FACE('',(#245),#165,.T.);
#250 = ORIENTED_EDGE('',*,*,#149,.T.);
#251 = ORIENTED_EDGE('',*,*,#146,.T.);
#252 = ORIENTED_EDGE('',*,*,#142,.T.);
#253 = ORIENTED_EDGE('',*,*,#147,.F.);
#254 = EDGE_LOOP('',(#250,#251,#252,#253));
#255 = FACE_OUTER_BOUND('',#254,.T.);
#256 = ADVANCED_FACE('',(#255),#166,.T.);
#260 = ORIENTED_EDGE('',*,*,#150,.T.);
#261 = ORIENTED_EDGE('',*,*,#147,.T.);
#262 = ORIENTED_EDGE('',*,*,#143,.T.);
#263 = ORIENTED_EDGE('',*,*,#144,.F.);
#264 = EDGE_LOOP('',(#260,#261,#262,#263));
#265 = FACE_OUTER_BOUND('',#264,.T.);
#266 = ADVANCED_FACE('',(#265),#167,.T.);
#270 = ORIENTED_EDGE('',*,*,#145,.T.);
#271 = ORIENTED_EDGE('',*,*,#141,.T.);
#272 = ORIENTED_EDGE('',*,*,#146,.F.);
#273 = ORIENTED_EDGE('',*,*,#151,.F.);
#274 = EDGE_LOOP('',(#270,#271,#272,#273));
#275 = FACE_OUTER_BOUND('',#274,.T.);
#276 = ADVANCED_FACE('',(#275),#168,.T.);
#280 = ORIENTED_EDGE('',*,*,#148,.T.);
#281 = ORIENTED_EDGE('',*,*,#151,.T.);
#282 = ORIENTED_EDGE('',*,*,#149,.F.);
#283 = ORIENTED_EDGE('',*,*,#150,.F.);
#284 = EDGE_LOOP('',(#280,#281,#282,#283));
#285 = FACE_OUTER_BOUND('',#284,.T.);
#286 = ADVANCED_FACE('',(#285),#169,.T.);
#300 = CLOSED_SHELL('',(#212,#223,#233,#246,#256,#266,#276,#286));
#301 = MANIFOLD_SOLID_BREP('cyl_window',#300);
ENDSEC;
END-ISO-10303-21;
"#
    );

    let imported = import_step_bytes(step.as_bytes()).expect("import cyl_window");
    assert!(
        imported.is_watertight(),
        "cylinder with side window must import watertight: {:?}",
        imported.defect_summary()
    );
    assert!(imported.skipped_faces.is_empty());
    let mesh = imported.scene.get_part("cyl_window").unwrap();
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "invalid solid: {inv:?}");
    // True OCCT volume = 707.586 mm^3
    assert!(
        (inv.signed_volume - 707.586).abs() < 15.0,
        "expected volume ~707.586 mm^3, got {}",
        inv.signed_volume
    );
}

/// #855: cylinder (r=5, h=10) with a transverse cross-hole (r=1.5 along X at z=5) —
/// outer cylinder has 4 bounds (bottom rim, top rim, +X saddle loop, -X saddle loop) —
/// must import watertight with volume ~715.516 mm^3.
#[test]
fn issue_855_trimmed_cylinder_with_transverse_crosshole_imports_watertight() {
    // Represent each saddle intersection curve `(x=±sqrt(25-y^2), y=1.5*cos(t), z=5+1.5*sin(t))`
    // as a 24-segment closed piecewise-linear B_SPLINE_CURVE_WITH_KNOTS (degree 1) shared between
    // the outer Z-cylinder and the inner X-cylinder.
    let n = 24usize;
    let mut pts_pos = String::new();
    let mut pts_neg = String::new();
    let mut ref_pos = Vec::new();
    let mut ref_neg = Vec::new();
    for i in 0..=n {
        let idx = i % n;
        let t = std::f64::consts::TAU * (idx as f64 / n as f64);
        let y = 1.5 * t.cos();
        let z = 5.0 + 1.5 * t.sin();
        let x = (25.0 - y * y).sqrt();
        if i < n {
            let pid_p = 1000 + i;
            let pid_n = 2000 + i;
            pts_pos.push_str(&format!(
                "#{pid_p} = CARTESIAN_POINT('',({x:.12},{y:.12},{z:.12}));\n"
            ));
            pts_neg.push_str(&format!(
                "#{pid_n} = CARTESIAN_POINT('',({:.12},{y:.12},{z:.12}));\n",
                -x
            ));
        }
        ref_pos.push(format!("#{}", 1000 + idx));
        ref_neg.push(format!("#{}", 2000 + idx));
    }
    let knots: Vec<String> = (0..=n).map(|i| format!("{i}.")).collect();
    let mut mults = vec!["2".to_string()];
    for _ in 1..n {
        mults.push("1".to_string());
    }
    mults.push("2".to_string());

    let step = format!(
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Cylinder with transverse cross-hole'),'2;1');
FILE_NAME('cylinder_crosshole.step','2026-12-23',('test'),('test'),'test','test','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = CARTESIAN_POINT('',(0.,0.,0.));
#11 = CARTESIAN_POINT('',(0.,0.,10.));
#12 = CARTESIAN_POINT('',(5.,0.,0.));
#13 = CARTESIAN_POINT('',(5.,0.,10.));
#14 = DIRECTION('',(0.,0.,1.));
#15 = DIRECTION('',(1.,0.,0.));
#16 = DIRECTION('',(0.,1.,0.));
#20 = AXIS2_PLACEMENT_3D('',#10,#14,#15);
#21 = AXIS2_PLACEMENT_3D('',#11,#14,#15);
#22 = CYLINDRICAL_SURFACE('',#20,5.);
#23 = PLANE('',#20);
#24 = PLANE('',#21);
#25 = CIRCLE('',#20,5.);
#26 = CIRCLE('',#21,5.);
#27 = VERTEX_POINT('',#12);
#28 = VERTEX_POINT('',#13);
#29 = EDGE_CURVE('',#27,#27,#25,.T.);
#30 = EDGE_CURVE('',#28,#28,#26,.T.);
#40 = CARTESIAN_POINT('',(0.,0.,5.));
#41 = AXIS2_PLACEMENT_3D('',#40,#15,#16);
#42 = CYLINDRICAL_SURFACE('',#41,1.5);
{pts_pos}{pts_neg}#3000 = VERTEX_POINT('',#1000);
#3001 = VERTEX_POINT('',#2000);
#3010 = B_SPLINE_CURVE_WITH_KNOTS('',1,({}),.UNSPECIFIED.,.T.,.F.,({}),({}),.UNSPECIFIED.);
#3011 = B_SPLINE_CURVE_WITH_KNOTS('',1,({}),.UNSPECIFIED.,.T.,.F.,({}),({}),.UNSPECIFIED.);
#3020 = EDGE_CURVE('',#3000,#3000,#3010,.T.);
#3021 = EDGE_CURVE('',#3001,#3001,#3011,.T.);
/* Outer cylinder face: 4 bounds (bottom rim, top rim, +X hole, -X hole) */
#4000 = ORIENTED_EDGE('',*,*,#29,.T.);
#4001 = EDGE_LOOP('',(#4000));
#4002 = FACE_BOUND('',#4001,.T.);
#4003 = ORIENTED_EDGE('',*,*,#30,.F.);
#4004 = EDGE_LOOP('',(#4003));
#4005 = FACE_BOUND('',#4004,.T.);
#4006 = ORIENTED_EDGE('',*,*,#3020,.F.);
#4007 = EDGE_LOOP('',(#4006));
#4008 = FACE_BOUND('',#4007,.T.);
#4009 = ORIENTED_EDGE('',*,*,#3021,.T.);
#4010 = EDGE_LOOP('',(#4009));
#4011 = FACE_BOUND('',#4010,.T.);
#4012 = ADVANCED_FACE('',(#4002,#4005,#4008,#4011),#22,.T.);
/* Inner transverse bore cylinder (same_sense = .F.) */
#4020 = ORIENTED_EDGE('',*,*,#3020,.T.);
#4021 = EDGE_LOOP('',(#4020));
#4022 = FACE_BOUND('',#4021,.T.);
#4023 = ORIENTED_EDGE('',*,*,#3021,.F.);
#4024 = EDGE_LOOP('',(#4023));
#4025 = FACE_BOUND('',#4024,.T.);
#4026 = ADVANCED_FACE('',(#4022,#4025),#42,.F.);
/* Bottom & top caps */
#4030 = ORIENTED_EDGE('',*,*,#29,.F.);
#4031 = EDGE_LOOP('',(#4030));
#4032 = FACE_OUTER_BOUND('',#4031,.T.);
#4033 = ADVANCED_FACE('',(#4032),#23,.F.);
#4040 = ORIENTED_EDGE('',*,*,#30,.T.);
#4041 = EDGE_LOOP('',(#4040));
#4042 = FACE_OUTER_BOUND('',#4041,.T.);
#4043 = ADVANCED_FACE('',(#4042),#24,.T.);
#5000 = CLOSED_SHELL('',(#4012,#4026,#4033,#4043));
#5001 = MANIFOLD_SOLID_BREP('cyl_crosshole',#5000);
ENDSEC;
END-ISO-10303-21;
"#,
        ref_pos.join(","),
        mults.join(","),
        knots.join(","),
        ref_neg.join(","),
        mults.join(","),
        knots.join(",")
    );

    let imported = import_step_bytes(step.as_bytes()).expect("import cyl_crosshole");
    assert!(
        imported.is_watertight(),
        "cylinder with transverse crosshole must import watertight: {:?}",
        imported.defect_summary()
    );
    assert!(imported.skipped_faces.is_empty());
    let mesh = imported.scene.get_part("cyl_crosshole").unwrap();
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "invalid solid: {inv:?}");
    // True OCCT volume = 715.516 mm^3
    assert!(
        (inv.signed_volume - 715.516).abs() < 15.0,
        "expected volume ~715.516 mm^3, got {}",
        inv.signed_volume
    );
}
