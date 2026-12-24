//! Cold-start Sculta-Pipe ergonomics tests:
//! `//` floor division, `[..] + [..]` list concatenation, `[expr for x in list]`,
//! and actionable statement-level `for` error guidance.

use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script, Dialect, SPEC_PIPE, SPEC_PIPE_GBNF};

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
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{expr} = {got:?}, want {want:?}"
    );
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected an error from:\n{src}"),
        Err(e) => e,
    }
}

#[test]
fn floor_division_operator_semantics_and_precedence() {
    assert_num("7 // 2", 3.0);
    assert_num("-7 // 2", -4.0);
    assert_num("7 // -2", -4.0);
    assert_num("-7 // -2", 3.0);
    assert_num("7.5 // 2", 3.0);
    assert_num("1.0 // 0.1", 9.0);
    assert_num("-1.0 // 0.1", -10.0);
    assert_num("0.3 // 0.1", 2.0);
    assert_num("(-0.0) // 2", 0.0);
    assert_num("0 // -2", 0.0);
    assert_num("1 + 7 // 2", 4.0);
    assert_num("8 / 2 // 2", 2.0);
    assert_num("7 // 2 * 3", 9.0);

    assert_eq!(err("v = 1 // 0"), "line 1: arithmetic: '//' by zero");
    assert_eq!(err("v = 1 // -0.0"), "line 1: arithmetic: '//' by zero");
    assert_eq!(err("v = // 2"), "line 1: unexpected '//'");
    assert_eq!(err("v = 2 //"), "line 1: unexpected end of input");
    let comment_hint = "'//' is floor division, not a comment; start comments with '#'";
    assert_eq!(err("// note\nv = 1"), format!("line 1: {comment_hint}"));
    assert_eq!(err("v = 1\n  // note"), format!("line 2: {comment_hint}"));
    assert_eq!(err("v = 1; // note"), format!("line 1: {comment_hint}"));

    // Comments and strings containing `//` remain unaffected.
    let s =
        run("v = 7 // 2 # 10 // 3\nm = box(1, 1, 1) | mat(\"a//b\")").expect("valid test scene");
    assert_eq!(s.get_scalar("v"), Some(3.0));
}

#[test]
fn list_concatenation_works_for_numbers_and_meshes() {
    // Numeric list concatenation preserves order and contents.
    let s = run("xs = [1, 2] + [3, 4]\n\
         u = union([box(0.5, 0.5, 0.5, at=(x * 2, 0, 0)) for x in xs])")
    .expect("valid test scene");
    let m = s.get_part("u").expect("u part");
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(inv.components, 4);
    let bb = m.aabb();
    assert!(
        (bb.min.x - 1.75).abs() < 1e-6 && (bb.max.x - 8.25).abs() < 1e-6,
        "bb={bb:?}"
    );

    // Pipe `| union()` and `union(...)` both work on concatenated mesh lists.
    let s_pipe = run("u = [box(1, 1, 1)] + [cyl(0.5, 1, at=(2, 0, 0))] | union()")
        .expect("valid test scene");
    let inv_pipe = MeshInvariants::compute(s_pipe.get_part("u").expect("u part"));
    assert!(inv_pipe.watertight && inv_pipe.components == 2);

    let s_fn =
        run("u = union([box(1, 1, 1)] + [cyl(0.5, 1, at=(2, 0, 0))])").expect("valid test scene");
    let inv_fn = MeshInvariants::compute(s_fn.get_part("u").expect("u part"));
    assert!(inv_fn.watertight && inv_fn.components == 2);

    // Mismatched types and exceeding MAX_BATCH_POINTS error cleanly.
    assert_eq!(
        err("v = [1] + 2"),
        "line 1: arithmetic: '+' requires two numbers or two lists"
    );
    assert_eq!(
        err("v = 2 + [1]"),
        "line 1: arithmetic: '+' requires two numbers or two lists"
    );
    assert_eq!(err("v = [1] - [2]"), "line 1: arithmetic: expected number");

    let e_cap = err("a = [i for i in range(300)]\nb = [i for i in range(300)]\nc = a + b");
    assert!(e_cap.contains("exceeds limit (512)"), "e_cap={e_cap}");
    let e_cap2 = err("c = [i for i in range(512)] + [1]");
    assert!(e_cap2.contains("exceeds limit (512)"), "e_cap2={e_cap2}");
}

#[test]
fn list_comprehension_iterates_arbitrary_lists() {
    // Inline numeric list directly with union(...) producing 3 parts' geometry.
    let s = run("u = union([box(1, 1, 1, at=(x, 0, 0)) for x in [-2, 0, 2]])")
        .expect("valid test scene");
    let m = s.get_part("u").expect("u part");
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
    assert_eq!(inv.components, 3);
    assert!((m.signed_volume() - 3.0).abs() < 1e-6);

    // Variable holding list of 3D tuples.
    let s_pts = run("pts = [(0, 0, 0), (2, 0, 0)]\n\
         u = union([box(1, 1, 1, at=p) for p in pts])")
    .expect("valid test scene");
    let inv_pts = MeshInvariants::compute(s_pts.get_part("u").expect("u part"));
    assert!(inv_pts.watertight && inv_pts.components == 2);

    // List of meshes iterated in comprehension.
    let s_meshes =
        run("u = [m | move(0, 0, 2) for m in [box(1, 1, 1), cyl(0.5, 1, at=(3, 0, 0))]] | union()")
            .expect("valid test scene");
    let m_meshes = s_meshes.get_part("u").expect("u part");
    assert!((m_meshes.aabb().min.z - 1.5).abs() < 1e-6);
    assert_eq!(MeshInvariants::compute(m_meshes).components, 2);

    // Empty list returns empty list.
    let s_empty = run("xs = [x * 2 for x in []]\n\
         ys = xs + [1, 3]\n\
         u = union([box(1, 1, 1, at=(y, 0, 0)) for y in ys])")
    .expect("valid test scene");
    assert_eq!(
        MeshInvariants::compute(s_empty.get_part("u").expect("u part")).components,
        2
    );

    // Non-list iterable and > MAX_COMP_ITERS error cleanly.
    let e_num = err("xs = [x for x in 123]");
    assert!(
        e_num.contains("expected 'range(...)' or list after 'in'") && e_num.contains("123"),
        "e_num={e_num}"
    );

    let big_lit = format!("[{}]", vec!["0"; 2049].join(", "));
    let e_len = err(&format!("xs = [x for x in {big_lit}]"));
    assert!(e_len.contains("exceeds limit (2048)"), "e_len={e_len}");
}

#[test]
fn list_comprehension_unpacks_tuples_into_names() {
    // The window from #460: four panes placed from an (x, z) table.
    let s = run("pairs = [(0, 0), (1, 0), (0, 1.1), (1, 1.1)]\n\
         panes = box(0.9, 0.03, 1.0, at=[(x, 0, z) for (x, z) in pairs])")
    .expect("valid test scene");
    let panes = s.get_part("panes").expect("panes part");
    assert_eq!(MeshInvariants::compute(panes).components, 4);
    assert!((panes.signed_volume() - 4.0 * 0.9 * 0.03 * 1.0).abs() < 1e-9);
    let bb = panes.aabb();
    assert!((bb.min.x + 0.45).abs() < 1e-9 && (bb.max.x - 1.45).abs() < 1e-9);
    assert!((bb.min.z + 0.5).abs() < 1e-9 && (bb.max.z - 1.6).abs() < 1e-9);

    // Bare names without parentheses, three values per element; each name reaches the body.
    let s_bare = run(
        "u = union([box(1, 1, h, at=(x, y, h / 2)) for x, y, h in [(0, 0, 1), (3, 0, 2), (0, 3, 4)]])",
    )
    .expect("valid test scene");
    let u = s_bare.get_part("u").expect("u part");
    assert_eq!(MeshInvariants::compute(u).components, 3);
    assert!((u.signed_volume() - 7.0).abs() < 1e-9);
    assert!((u.aabb().max.z - 4.0).abs() < 1e-9 && (u.aabb().max.y - 3.5).abs() < 1e-9);

    // Trailing comma and multiline parenthesized targets match tuple literals and Python.
    let s_trail =
        run("u = union([box(1, 1, 1, at=(x, 0, z)) for (\n    x,\n    z,\n) in [(0, 0), (2, 1)]])")
            .expect("valid test scene");
    let ut = s_trail.get_part("u").expect("u part");
    assert_eq!(MeshInvariants::compute(ut).components, 2);
    assert!((ut.aabb().max.x - 2.5).abs() < 1e-9 && (ut.aabb().max.z - 1.5).abs() < 1e-9);

    // `(x,)` unpacks 1-tuples whereas `(x)` binds whole elements.
    let s_one = run("u = union([box(w, 1, 1, at=(w, 0, 0)) for (w,) in [(1,), (3,)]])")
        .expect("valid test scene");
    assert!((s_one.get_part("u").expect("u part").signed_volume() - 4.0).abs() < 1e-9);
    assert_eq!(
        err("xs = [x for (x,) in [5]]"),
        "line 1: list comprehension: element 1 of 1 is number '5', expected 1 value"
    );

    // Loop names are restored afterwards: an outer `x` keeps its value, `w` stays unbound.
    let s_scope =
        run("x = 7\nxs = [x + w for (x, w) in [(1, 2)]]\nv = x").expect("valid test scene");
    assert_eq!(s_scope.get_scalar("v"), Some(7.0));
    assert!(err("xs = [x for (x, w) in [(1, 2)]]\nv = w").contains("unknown identifier 'w'"));

    // Mismatches name the element and both lengths.
    assert_eq!(
        err("xs = [x for (x, z) in [(0, 0), (1, 2, 3)]]"),
        "line 1: list comprehension: element 2 of 2 has 3 values, expected 2"
    );
    assert_eq!(
        err("xs = [x for (x, z) in [(0, 0), 5]]"),
        "line 1: list comprehension: element 2 of 2 is number '5', expected 2 values"
    );
    assert_eq!(
        err("xs = [x for (x, z) in range(3)]"),
        "line 1: list comprehension: element 1 of 3 is number '0', expected 2 values"
    );
    assert_eq!(
        err("xs = [x for (x, x) in [(0, 0)]]"),
        "line 1: list comprehension: loop variable 'x' is named twice"
    );
    assert_eq!(
        err("xs = [x for x, in [(1, 2)]]"),
        "line 1: list comprehension: expected loop variable name after ',', got identifier 'in'"
    );
    assert_eq!(
        err("xs = [x for (1, z) in [(1, 2)]]"),
        "line 1: list comprehension: expected loop variable name after '(', got number '1'"
    );
}

#[test]
fn statement_level_for_gives_actionable_comprehension_error() {
    let e1 = err("for x in [1, 2]:\n    a = box(1, 1, 1, at=(x, 0, 0))");
    assert!(
        e1.contains("line 1:") && e1.contains("for") && e1.contains("[expr for x in"),
        "e1={e1}"
    );

    let e2 = err("b = box(1, 1, 1)\nfor i in range(3):\n    c = box(1, 1, 1)");
    assert!(
        e2.contains("line 2:") && e2.contains("range(n)") && e2.contains("[expr for x in"),
        "e2={e2}"
    );

    // Variable named `for` remains usable in assignments and pipes.
    let s_var = run("for = box(1, 1, 1)\nres = for | move(1, 0, 0)").expect("valid test scene");
    assert!((s_var.get_part("res").expect("res part").aabb().min.x - 0.5).abs() < 1e-6);

    // Colons outside statement-level `for` headers and slice brackets still fail cleanly.
    assert!(err("def f() = 1:2").contains("unexpected character ':'"));
    assert!(err("xs = [1:2 for x in [0]]").contains("unexpected ':'"));
    assert!(err("for x in [1:2]:\n    a = box(1, 1, 1)").contains("[expr for x in"));
}

#[test]
fn spec_and_gbnf_document_cold_start_ergonomics() {
    assert!(SPEC_PIPE.contains("//"));
    assert!(SPEC_PIPE.contains("[..]+[..]"));
    assert!(SPEC_PIPE.contains("[e for i in xs]"));
    assert!(SPEC_PIPE_GBNF.contains("\"//\""));
    assert!(SPEC_PIPE_GBNF.contains("| expr"));
}
