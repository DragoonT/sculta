//! Tests for Sculta-Pipe comparisons, boolean logic, conditional expressions,
//! filtered list comprehensions, `deform("shear", ...)`, and transform hints.

use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE, SPEC_PIPE_GBNF};

fn run(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    s.strict_manifold = true;
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

fn assert_num(expr: &str, want: f64) {
    let s = run(&format!("v = {expr}")).unwrap_or_else(|e| panic!("{expr}: {e}"));
    let got = s
        .get_scalar("v")
        .unwrap_or_else(|| panic!("{expr}: no scalar"));
    assert!(
        (got - want).abs() < 1e-9,
        "{expr} = {got:?}, want {want:?}"
    );
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected error from:\n{src}"),
        Err(e) => e,
    }
}

#[test]
fn comparisons_and_boolean_logic_work_and_short_circuit() {
    assert_num("1 if 2 < 3 else 0", 1.0);
    assert_num("1 if 3 < 2 else 0", 0.0);
    assert_num("1 if 3 <= 3 else 0", 1.0);
    assert_num("1 if 4 > 3 else 0", 1.0);
    assert_num("1 if 3 >= 4 else 0", 0.0);
    assert_num("1 if 2 + 2 == 4 else 0", 1.0);
    assert_num("1 if 2 + 2 != 5 else 0", 1.0);
    assert_num("1 if 2 + 2 != 4 else 0", 0.0);

    // Chained comparisons (Python-style)
    assert_num("1 if 0 <= 3 < 5 else 0", 1.0);
    assert_num("1 if 0 <= 5 < 5 else 0", 0.0);
    assert_num("1 if -2 < -1 < 0 < 1 else 0", 1.0);

    // String, bare-axis, bool, and list equality
    assert_num("1 if \"a\" == \"a\" else 0", 1.0);
    assert_num("1 if \"a\" != \"b\" else 0", 1.0);
    assert_num("1 if z == \"z\" else 0", 1.0);
    assert_num("1 if (1, 2) == [1, 2] else 0", 1.0);
    assert_num("1 if (1, 2) == (1, 3) else 0", 0.0);
    assert_num("1 if true == true and false != true else 0", 1.0);

    // Precedence: not > and > or, comparisons tighter than boolean ops
    assert_num("1 if true or false and false else 0", 1.0);
    assert_num("1 if not false and 1 < 2 else 0", 1.0);
    assert_num("1 if not(2 < 1) else 0", 1.0);
    assert_num("1 if not true or false else 0", 0.0);

    // Short-circuiting prevents division by zero in untaken RHS
    let s = run("x = 0\nv = 1 if x != 0 and 10 / x > 2 else 7\nw = 1 if x == 0 or 10 / x > 2 else 0")
        .expect("short-circuit should avoid div-by-zero");
    assert_eq!(s.get_scalar("v"), Some(7.0));
    assert_eq!(s.get_scalar("w"), Some(1.0));

    // Bare axis compared against a number tells the caller to define the variable
    let e_axis = err("v = 1 if x < 5 else 0");
    assert!(
        e_axis.contains("expected number, got axis name 'x'"),
        "e_axis={e_axis}"
    );
    let e_eq_axis = err("v = 1 if x == 0 else 0");
    assert!(
        e_eq_axis.contains("expected number, got axis name 'x'"),
        "e_eq_axis={e_eq_axis}"
    );

    // Helpful errors for `!` and `&`
    assert!(err("v = !true").contains("use 'not' for negation"));
    assert!(err("v = true && false").contains("use 'and' for logical AND"));
}

#[test]
fn conditional_expressions_support_pipes_chaining_macros_and_lazy_branches() {
    // Lazy evaluation avoids invalid geometry or division by zero in untaken branch
    let s = run("w = 0\n\
                 v = 10 / w if w != 0 else 42\n\
                 p = box(w, 1, 1) if w > 0 else box(2, 1, 1)")
    .expect("untaken branch must not evaluate");
    assert_eq!(s.get_scalar("v"), Some(42.0));
    assert!((s.get_part("p").unwrap().aabb().size().x - 2.0).abs() < 1e-9);

    // Right-associative chained ternary
    let s_chain = run("def bucket(n) = 1 if n < 0 else 2 if n < 5 else 3\n\
                       a = bucket(-2)\n\
                       b = bucket(3)\n\
                       c = bucket(9)")
    .expect("chained ternary");
    assert_eq!(s_chain.get_scalar("a"), Some(1.0));
    assert_eq!(s_chain.get_scalar("b"), Some(2.0));
    assert_eq!(s_chain.get_scalar("c"), Some(3.0));

    // Full pipelines inside both branches and parenthesized ternary piped into an op
    let s_pipe = run("flag = 1\n\
                      a = box(1, 1, 1) | move(2, 0, 0) if flag == 1 else cyl(0.5, 1) | move(-2, 0, 0)\n\
                      b = (box(1, 1, 1) if flag == 0 else cyl(0.5, 2)) | move(0, 0, 1)")
    .expect("piped conditional");
    assert!((s_pipe.get_part("a").unwrap().aabb().center().x - 2.0).abs() < 1e-9);
    assert!((s_pipe.get_part("b").unwrap().aabb().size().z - 2.0).abs() < 1e-9);
    assert!((s_pipe.get_part("b").unwrap().aabb().center().z - 1.0).abs() < 1e-9);

    // Macro with axis comparison using bare axis default
    let s_ax = run("def post(ax=z) = cyl(0.2, 2, axis=ax) if ax == \"z\" else box(2, 0.4, 0.4)\n\
                    p1 = post()\n\
                    p2 = post(x)")
    .expect("macro with axis comparison");
    assert!((s_ax.get_part("p1").unwrap().aabb().size().z - 2.0).abs() < 1e-9);
    assert!((s_ax.get_part("p2").unwrap().aabb().size().x - 2.0).abs() < 1e-9);

    // Missing `else` and missing branch expression error cleanly
    assert!(err("v = 1 if true").contains("missing 'else'"));
    assert!(err("v = 1 if true else").contains("missing expression after 'else'"));
    assert!(err("v = 1 if false else").contains("missing expression after 'else'"));

    // Statement-level `if ...:` gives actionable guidance
    let e_if_colon = err("if x < 0:\n    a = box(1, 1, 1)");
    assert!(
        e_if_colon.contains("a if cond else b") && e_if_colon.contains("if cond"),
        "e_if_colon={e_if_colon}"
    );
    let e_if_bare = err("if true\na = box(1, 1, 1)");
    assert!(
        e_if_bare.contains("a if cond else b"),
        "e_if_bare={e_if_bare}"
    );
}

#[test]
fn filtered_list_comprehensions_work_with_ranges_lists_unpacking_and_multiple_ifs() {
    // Filter skips 0 so `1 / x` never divides by zero
    let s = run("xs = [1 / x for x in [0, 1, 2, 4] if x != 0]\n\
                 total = sum(xs)")
    .expect("filtered comprehension should skip body when false");
    assert!((s.get_scalar("total").unwrap() - 1.75).abs() < 1e-9);

    // Multiple stacked `if` filters and geometry union
    let s_geom = run("posts = union([box(0.5, 0.5, 2 if i % 2 == 0 else 1, at=(i * 2, 0, 0)) for i in range(6) if i > 0 if i < 5])")
        .expect("filtered geometry comprehension");
    let m = s_geom.get_part("posts").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(inv.components, 4);
    // i in {1, 2, 3, 4} -> heights {1, 2, 1, 2} -> volume = 0.5 * 0.5 * (1 + 2 + 1 + 2) = 1.5
    assert!((m.signed_volume() - 1.5).abs() < 1e-6);

    // Tuple unpacking with filter
    let s_pairs = run("pts = [(0, 0), (2, 0), (4, 1), (6, 0)]\n\
                       dots = box(0.5, 0.5, 0.5, at=[(x, 0, z) for (x, z) in pts if z == 0 and x < 5])")
    .expect("tuple unpacking with filter");
    assert_eq!(
        MeshInvariants::compute(s_pairs.get_part("dots").unwrap()).components,
        2
    );

    // Missing condition after `if` errors cleanly
    assert!(err("xs = [i for i in range(5) if]").contains("missing condition after 'if'"));
}

#[test]
fn deform_shear_leans_geometry_preserving_volume_and_base() {
    // Factor form: 1x1x2 box standing on z=0 sheared along z toward +x by factor=0.5 -> top shifts +1.0 in x
    let s = run("p = box(1, 1, 2, z0=0) | deform(\"shear\", axis=z, factor=0.5)")
        .expect("shear factor");
    let m = s.get_part("p").unwrap();
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert!((m.signed_volume() - 2.0).abs() < 1e-6, "shear must preserve volume");
    let bb = m.aabb();
    assert!((bb.min.z - 0.0).abs() < 1e-9 && (bb.max.z - 2.0).abs() < 1e-9);
    assert!((bb.min.x - (-0.5)).abs() < 1e-9 && (bb.max.x - 1.5).abs() < 1e-9);

    // Angle + negative direction form: 45 deg toward -y shifts top by -2.0 in y
    let s_ang = run("p = box(1, 1, 2, z0=0) | deform(\"shear\", axis=z, angle=45, dir=-y)")
        .expect("shear angle with -y dir");
    let bb_ang = s_ang.get_part("p").unwrap().aabb();
    assert!((bb_ang.min.y - (-2.5)).abs() < 1e-6 && (bb_ang.max.y - 0.5).abs() < 1e-6);
    assert!((s_ang.get_part("p").unwrap().signed_volume() - 2.0).abs() < 1e-6);

    // Positional form with explicit dir and subdivs
    let s_pos = run("p = box(2, 1, 1) | deform(\"shear\", \"x\", 0.5, \"y\", subdivs=4)")
        .expect("positional shear");
    let m_pos = s_pos.get_part("p").unwrap();
    assert!(MeshInvariants::compute(m_pos).watertight);
    assert!((m_pos.signed_volume() - 2.0).abs() < 1e-6);
    assert!((m_pos.aabb().max.y - 1.5).abs() < 1e-6);

    // Validation errors
    assert!(
        err("p = box(1,1,2) | deform(\"shear\", axis=z, factor=0.5, angle=15)")
            .contains("either 'factor' or 'angle', not both")
    );
    assert!(
        err("p = box(1,1,2) | deform(\"shear\", axis=z, angle=90)")
            .contains("strictly between -89 and 89")
    );
    assert!(
        err("p = box(1,1,2) | deform(\"shear\", axis=z, factor=0.5, dir=z)")
            .contains("must differ from axis")
    );
    assert!(
        err("p = box(1,1,2) | deform(\"shear\", axis=z, factor=0.5, dir=\"q\")")
            .contains("invalid shear dir 'q'")
    );
}

#[test]
fn lean_tilt_skew_shear_and_deform_modes_give_actionable_hints() {
    for verb in ["lean", "tilt", "slant", "skew", "shear"] {
        let e_call = err(&format!("p = {verb}(box(1, 1, 2), 15)"));
        assert!(
            e_call.contains("rot(rx, ry, rz)") && e_call.contains("deform(\"shear\""),
            "{verb}() call hint missing: {e_call}"
        );
        assert!(
            !e_call.contains("did you mean 'len'") && !e_call.contains("did you mean 'shell'"),
            "{verb}() gave misleading typo hint: {e_call}"
        );

        let e_pipe = err(&format!("p = box(1, 1, 2) | {verb}(15)"));
        assert!(
            e_pipe.contains("rot(rx, ry, rz)") && e_pipe.contains("deform(\"shear\""),
            "| {verb}() pipe hint missing: {e_pipe}"
        );
    }

    for mode in ["bend", "twist", "taper"] {
        let e_pipe = err(&format!("p = box(1, 1, 2) | {mode}(30)"));
        assert!(
            e_pipe.contains(&format!("deform(\"{mode}\"")),
            "| {mode}() hint missing: {e_pipe}"
        );
        assert!(
            !e_pipe.contains("did you mean 'bevel'"),
            "| {mode}() gave misleading bevel hint: {e_pipe}"
        );
    }

    assert!(SPEC_PIPE.contains("a if c else b"));
    assert!(SPEC_PIPE.contains("< <= > >= == !="));
    assert!(spec_topic("deform").unwrap().contains("shear"));
    assert!(SPEC_PIPE_GBNF.contains("\"<=\""));
}
