//! Expression maths in Sculta-Pipe: the `%` operator, rounding and range functions, and seeded `rand`.
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect, SPEC_PIPE_GBNF};

fn run(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

/// Value of one expression, read back as the scalar `v`.
fn num(expr: &str) -> f64 {
    let s = run(&format!("v = {expr}")).unwrap_or_else(|e| panic!("{expr}: {e}"));
    s.get_scalar("v").unwrap_or_else(|| panic!("{expr}: no scalar"))
}

/// Compares bit patterns, so `-0.0` never passes for `0.0`.
fn assert_num(expr: &str, want: f64) {
    let got = num(expr);
    assert_eq!(got.to_bits(), want.to_bits(), "{expr} = {got:?}, want {want:?}");
}

/// Runs a whole script and checks the scalar `v`, bit for bit.
fn assert_num_in(src: &str, want: f64) {
    let got = run(src).unwrap_or_else(|e| panic!("{src}: {e}")).get_scalar("v");
    assert_eq!(got.map(f64::to_bits), Some(want.to_bits()), "{src}: v = {got:?}, want {want:?}");
}

fn err(src: &str) -> String {
    match run(src) {
        Ok(_) => panic!("expected an error from: {src}"),
        Err(e) => e,
    }
}

#[test]
fn percent_is_the_floored_remainder_with_the_sign_of_the_divisor() {
    assert_num("7 % 3", 1.0);
    assert_num("-1 % 3", 2.0);
    assert_num("7 % -3", -2.0);
    assert_num("-7 % -3", -1.0);
    assert_num("5.5 % 2", 1.5);
    assert_num("6 % 3", 0.0);
    assert_num("-6 % 3", 0.0);
    assert_num("6 % -3", 0.0);
}

#[test]
fn percent_binds_like_multiply_and_divide_from_the_left() {
    assert_num("2 + 7 % 3", 3.0);
    assert_num("8 / 4 % 3", 2.0);
    assert_num("7 % 4 * 2", 6.0);
    assert_num("-7 % 3", 2.0);
}

#[test]
fn percent_by_zero_is_an_arithmetic_error() {
    assert_eq!(err("x = 2\nv = x % 0"), "line 2: arithmetic: '%' by zero");
    assert_eq!(err("v = 1 / 0"), "line 1: arithmetic: non-finite numeric result (inf)");
}

#[test]
fn percent_works_on_numbers_only() {
    assert_eq!(err("v = \"a\" % 2"), "line 1: arithmetic: expected number");
    assert_eq!(err("v = 2 % box(1, 1, 1)"), "line 1: arithmetic: expected number");
}

#[test]
fn a_stray_percent_is_a_clear_syntax_error() {
    assert_eq!(err("v = % 2"), "line 1: unexpected '%'");
    assert_eq!(err("v = 2 %"), "line 1: unexpected end of input");
}

#[test]
fn percent_by_tiny_or_huge_numbers_is_an_exact_value() {
    // The same values as Python's `%`.
    assert_num("1 % 1e-300", 8.963186528039712e-301);
    assert_num("-1 % 1e-300", 1.0368134719602886e-301);
    assert_num("1e300 % 7", 1.0);
}

#[test]
fn percent_inside_strings_and_comments_is_still_text() {
    let s = run("v = 2 # 50% of 4\nm = box(1, 1, 1) | mat(\"100%\")").unwrap();
    assert_eq!(s.get_scalar("v"), Some(2.0));
}

#[test]
fn floor_ceil_and_round_give_whole_numbers() {
    for (expr, want) in [
        ("floor(2.7)", 2.0),
        ("floor(-2.2)", -3.0),
        ("floor(2.5)", 2.0),
        ("floor(3)", 3.0),
        ("ceil(2.2)", 3.0),
        ("ceil(-2.7)", -2.0),
        ("ceil(2.5)", 3.0),
        ("ceil(-3)", -3.0),
        ("round(2.4)", 2.0),
        ("round(2.6)", 3.0),
        ("round(-2.6)", -3.0),
        ("round(4)", 4.0),
        ("floor(x=7.5)", 7.0),
    ] {
        assert_num(expr, want);
    }
}

#[test]
fn round_takes_halves_away_from_zero() {
    assert_num("round(0.5)", 1.0);
    assert_num("round(2.5)", 3.0);
    assert_num("round(-0.5)", -1.0);
    assert_num("round(-2.5)", -3.0);
}

#[test]
fn a_zero_result_is_never_negative_zero() {
    for expr in [
        "round(-0.4)",
        "ceil(-0.4)",
        "floor(-0.0)",
        "min(-0.0, 1)",
        "max(-0.0, -1)",
        "clamp(-0.0, 0, 1)",
        "pow(-0.0, 1)",
        "-3 % 3",
    ] {
        assert_num(expr, 0.0);
    }
}

#[test]
fn min_and_max_take_two_or_more_numbers() {
    assert_num("min(3, -1)", -1.0);
    assert_num("max(3, -1)", 3.0);
    assert_num("min(4, 2, 8, 6)", 2.0);
    assert_num("max(4, 2, 8, 6)", 8.0);
    assert_num("min(2.5, 2.5)", 2.5);
}

#[test]
fn min_and_max_name_themselves_when_given_fewer_than_two() {
    assert_eq!(err("v = min(1)"), "line 1: min(): takes at least 2 positional arguments, got 1");
    assert_eq!(err("v = max()"), "line 1: max(): takes at least 2 positional arguments, got 0");
}

#[test]
fn min_and_max_are_still_selector_keywords_when_bare() {
    let s = run("a = box(2, 2, 2) | align(z, min)\nb = box(2, 2, 2) | align(z, max)").unwrap();
    assert_eq!(s.get_part("a").unwrap().aabb().min.z, 0.0);
    assert_eq!(s.get_part("b").unwrap().aabb().max.z, 0.0);
}

#[test]
fn clamp_holds_a_value_inside_its_range() {
    assert_num("clamp(5, 0, 10)", 5.0);
    assert_num("clamp(-2, 0, 10)", 0.0);
    assert_num("clamp(12, 0, 10)", 10.0);
    assert_num("clamp(0, 0, 10)", 0.0);
    assert_num("clamp(10, 0, 10)", 10.0);
    assert_num("clamp(3, 2, 2)", 2.0);
    assert_num("clamp(x=3, lo=4, hi=6)", 4.0);
}

#[test]
fn clamp_rejects_lo_above_hi() {
    assert_eq!(err("v = clamp(1, 5, 2)"), "line 1: clamp(): lo (5) must not be greater than hi (2)");
}

#[test]
fn pow_raises_and_rejects_non_finite_results() {
    assert_num("pow(2, 10)", 1024.0);
    assert_num("pow(9, 0.5)", 3.0);
    assert_num("pow(2, -1)", 0.5);
    assert_num("pow(base=3, exp=2)", 9.0);
    assert_num("pow(1, 1e308)", 1.0);
    assert_eq!(err("v = pow(-8, 1 / 3)"), "line 1: pow(): non-finite numeric result (NaN)");
    assert_eq!(err("v = pow(0, -1)"), "line 1: pow(): non-finite numeric result (inf)");
    assert_eq!(err("v = pow(10, 400)"), "line 1: pow(): non-finite numeric result (inf)");
}

#[test]
fn non_finite_literals_and_results_leave_earlier_scalars_intact() {
    let mut s = run("v = 7").unwrap();
    for call in [
        "floor(1e309)", "ceil(1e309)", "round(-1e309)", "max(1, 1e309)", "min(1, -1e309)",
        "clamp(1e309, 0, 1e309)", "min(1, 1e309)", "clamp(5, 0, 1e309)",
    ] {
        let e = eval_script(&mut s, Dialect::Pipe, &format!("v = {call}")).unwrap_err();
        assert_eq!(e, "line 1: non-finite number '1e309' (out of range)", "{call}");
        assert_eq!(s.get_scalar("v"), Some(7.0), "{call}");
    }
    let e = eval_script(&mut s, Dialect::Pipe, "v = pow(10, 400)").unwrap_err();
    assert_eq!(e, "line 1: pow(): non-finite numeric result (inf)");
    assert_eq!(s.get_scalar("v"), Some(7.0));
    assert_num("min(1, 1e308)", 1.0);
    assert_num("clamp(5, 0, 1e308)", 5.0);
}

#[test]
fn a_3_by_4_grid_from_one_comprehension() {
    let s = run("tiles = box(0.5, 0.5, 0.5, at=[(i % 3, floor(i / 3), 0) for i in range(12)])").unwrap();
    let one = run("tile = box(0.5, 0.5, 0.5)").unwrap();
    let mut want: Vec<[u64; 3]> = Vec::new();
    for y in 0..4 {
        for x in 0..3 {
            for v in &one.get_part("tile").unwrap().verts {
                want.push([(v.x + x as f64).to_bits(), (v.y + y as f64).to_bits(), v.z.to_bits()]);
            }
        }
    }
    let mut got: Vec<[u64; 3]> =
        s.get_part("tiles").unwrap().verts.iter().map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]).collect();
    want.sort_unstable();
    got.sort_unstable();
    assert_eq!(got, want);
}

#[test]
fn new_function_names_stay_usable_as_variables_and_parts_like_sqrt() {
    for name in ["sqrt", "floor", "ceil", "round", "min", "max", "clamp", "pow"] {
        // A macro cannot take a built-in name, as on main for sqrt...
        assert_eq!(err(&format!("def {name}(x) = x")), format!("line 1: cannot redefine built-in '{name}'"));
        // ...but a variable or a part can, and a call still reaches the built-in.
        let s = run(&format!("{name} = 4\nv = {name}\n{name}_part = box(1, 1, 1)\n{name} = box(1, 1, 1)")).unwrap();
        assert_eq!(s.get_scalar("v"), Some(4.0), "{name}");
        assert!(s.get_part(name).is_ok(), "{name}");
    }
    assert_num_in("sqrt = 16\nv = sqrt(sqrt)", 4.0);
    assert_num_in("floor = 2.5\nv = floor(floor)", 2.0);
    assert_num_in("min = 3\nv = min(min, 1)", 1.0);
}

#[test]
fn a_part_named_floor_and_a_call_to_floor_share_a_script() {
    let s = run("floor = box(4, 4, 0.2, z0=0)\nstep = box(1, 1, 1, z0=floor(2.5))\nraised = floor | move(0, 0, floor(1.9))")
        .unwrap();
    assert_eq!(s.get_part("floor").unwrap().aabb().max.z, 0.2);
    assert_eq!(s.get_part("step").unwrap().aabb().min.z, 2.0);
    assert_eq!(s.get_part("raised").unwrap().aabb().min.z, 1.0);
}

#[test]
fn argument_errors_read_like_sqrt() {
    for name in ["floor", "ceil", "round"] {
        for (sqrt_src, ours) in [
            ("v = sqrt(1, 2)", format!("v = {name}(1, 2)")),
            ("v = sqrt(y=1)", format!("v = {name}(y=1)")),
            ("v = sqrt(\"a\")", format!("v = {name}(\"a\")")),
            ("v = sqrt()", format!("v = {name}()")),
        ] {
            assert_eq!(err(&ours), err(sqrt_src).replace("sqrt", name));
        }
    }
    assert_eq!(err("v = sqrt(1, 2)"), "line 1: sqrt(): takes at most 1 positional argument(s), got 2; keywords: x");
    assert_eq!(err("v = pow(1, 2, 3)"), "line 1: pow(): takes at most 2 positional argument(s), got 3; keywords: base, exp");
    assert_eq!(err("v = clamp(1, 2, 3, 4)"), "line 1: clamp(): takes at most 3 positional argument(s), got 4; keywords: x, lo, hi");
    assert!(err("v = pow(2, e=3)").starts_with("line 1: pow(): unknown keyword argument 'e'"));
    assert!(err("v = clamp(1, 0, top=3)").starts_with("line 1: clamp(): unknown keyword argument 'top'"));
    assert_eq!(err("v = min(1, x=2)"), "line 1: min(): unknown keyword argument 'x' (accepts positional arguments only)");
    assert_eq!(err("v = max(1, \"a\")"), "line 1: max(): expected number");
    assert_eq!(err("v = pow(2, \"a\")"), "line 1: pow(): expected number");
    assert_eq!(err("v = clamp(box(1, 1, 1), 0, 1)"), "line 1: clamp(): expected number");
    assert_eq!(err("v = clamp(1, 0)"), "line 1: clamp(): missing argument 'hi' (pos 2)");
}

/// Reference values for `rand(i, seed)`, computed outside Sculta from the algorithm in the plan.
const RAND_REFERENCE: [(&str, f64); 14] = [
    ("rand(0, 0)", 0.6524484863740322),
    ("rand(1, 0)", 0.013996059553765816),
    ("rand(2, 0)", 0.9810574185844778),
    ("rand(0, 1)", 0.5527267908469196),
    ("rand(1, 1)", 0.6478326283837885),
    ("rand(1, 7)", 0.7057511780935919),
    ("rand(7, 1)", 0.11898199646371233),
    ("rand(-1, 0)", 0.7855987764578293),
    ("rand(100, 3)", 0.029496443301447184),
    ("rand(3, -2)", 0.4561123066141074),
    ("rand(4294967296, 0)", 0.988841089430779),
    ("rand(-4294967296, 0)", 0.8207282290689563),
    ("rand(0, 4294967296)", 0.3435825198311332),
    ("rand(511, 42)", 0.9148520906311491),
];

#[test]
fn rand_matches_the_reference_values_exactly() {
    for (expr, want) in RAND_REFERENCE {
        assert_num(expr, want);
    }
}

#[test]
fn rand_takes_whole_numbers_from_minus_to_plus_2_pow_32_only() {
    // rand promises the same number for the same arguments. Platform maths (sin, cos, atan2, pow) can
    // differ in the last bit between native and WASM; below 2^32 that cannot turn one whole number into
    // another, so such a value passed straight in fails on at least one target instead of moving a part
    // (a whole number computed from it, say with round, can still differ). From 2^52 up every
    // double is whole: pow(3, 33.2) is 6925093742954803 on native and 6925093742954804 on WASM.
    // The message leaves the value out, so it reads the same on every target even when the value does not.
    let rejected = |arg: &str| {
        format!("line 1: rand(): {arg} must be a whole number from -2^32 to 2^32, such as a loop index or a literal seed")
    };
    assert_eq!(err("v = rand(0.5)"), rejected("i"));
    assert_eq!(err("v = rand(1, 0.5)"), rejected("seed"));
    assert_eq!(err("v = rand(pow(2, 1.5))"), rejected("i"));
    assert_eq!(err("v = rand(pow(3, 33.2))"), rejected("i"));
    assert_eq!(err("v = rand(4294967297)"), rejected("i"));
    assert_eq!(err("v = rand(-4294967297)"), rejected("i"));
    assert_eq!(err("v = rand(1, seed=4294967297)"), rejected("seed"));
    assert_eq!(err("v = rand(1, -4294967297)"), rejected("seed"));
    assert_eq!(err("v = rand(1e308)"), rejected("i"));
    assert_eq!(err("v = rand(1e309)"), "line 1: non-finite number '1e309' (out of range)");
    // The endpoints themselves are accepted (the reference table pins 2^32 and -2^32 as i and 2^32 as seed).
    assert!((0.0..1.0).contains(&num("rand(-4294967296, -4294967296)")));
    assert_num("rand(-0.0)", num("rand(0)"));
}

#[test]
fn rand_seed_defaults_to_zero_and_can_be_named() {
    assert_num("rand(3)", num("rand(3, 0)"));
    assert_num("rand(3, seed=7)", num("rand(3, 7)"));
    assert_num("rand(i=3, seed=7)", num("rand(3, 7)"));
    assert_num("rand(-0.0, -0.0)", num("rand(0, 0)"));
}

#[test]
fn rand_stays_in_the_unit_interval_and_differs_between_seeds() {
    let mut differ = 0;
    for i in 0..512 {
        let a = num(&format!("rand({i}, 1)"));
        let b = num(&format!("rand({i}, 2)"));
        assert!((0.0..1.0).contains(&a), "rand({i}, 1) = {a}");
        assert!((0.0..1.0).contains(&b), "rand({i}, 2) = {b}");
        differ += usize::from(a != b);
    }
    assert_eq!(differ, 512);
}

#[test]
fn rand_does_not_depend_on_call_order() {
    let s = run("a = rand(5, 3)\nb = rand(1, 3)").unwrap();
    let t = run("b = rand(1, 3)\nx = rand(9, 9)\na = rand(5, 3)").unwrap();
    assert_eq!(s.get_scalar("a"), t.get_scalar("a"));
    assert_eq!(s.get_scalar("b"), t.get_scalar("b"));
}

#[test]
fn a_rand_scatter_gives_the_same_scene_every_time() {
    let src = "apples = box(0.2, 0.2, 0.2, at=[(4 * rand(i, 11), 4 * rand(i, 12), 0) for i in range(21)])";
    let verts = |s: Scene| -> Vec<[u64; 3]> {
        s.get_part("apples").unwrap().verts.iter().map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]).collect()
    };
    let first = verts(run(src).unwrap());
    assert!(!first.is_empty());
    assert_eq!(first, verts(run(src).unwrap()));
}

#[test]
fn rand_is_reserved_and_checks_its_arguments_like_its_neighbours() {
    assert_eq!(err("def rand(i) = i"), "line 1: cannot redefine built-in 'rand'");
    assert_num_in("rand = 2\nv = rand(rand) * 0 + rand", 2.0);
    assert_eq!(err("v = rand(1, 2, 3)"), "line 1: rand(): takes at most 2 positional argument(s), got 3; keywords: i, seed");
    let typo = err("v = rand(1, sed=2)");
    assert!(typo.starts_with("line 1: rand(): unknown keyword argument 'sed'") && typo.contains("did you mean 'seed'?"), "{typo}");
    assert_eq!(err("v = rand(\"a\")"), "line 1: rand(): expected number");
    assert_eq!(err("v = rand()"), "line 1: rand(): missing argument 'i' (pos 0)");
}

#[test]
fn string_plus_joins_strings_and_numbers() {
    // The #445 palette macro: a distinct material name per colour, built inline.
    let s = run(
        r#"def book(c, n) = box(1, 1, 1) | mat("book_" + n, color=c)
b1 = book((1, 0, 0), "red")
b2 = book((0, 0, 1), "blue") | move(2, 0, 0)"#,
    )
    .unwrap_or_else(|e| panic!("palette macro: {e}"));
    let names = |part: &str| {
        s.get_part(part)
            .expect("book part")
            .materials
            .iter()
            .map(|m| m.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names("b1"), ["book_red"]);
    assert_eq!(names("b2"), ["book_blue"]);
    // Numbers join without a trailing .0, so loop-built names read tile_0, tile_1.
    let s = run(r#"t0 = box(1, 1, 1) | mat("tile_" + 0, color=(1, 0, 0))
t1 = box(1, 1, 1) | mat("tile_" + 1.5, color=(0, 1, 0)) | move(2, 0, 0)"#)
    .unwrap_or_else(|e| panic!("number joins: {e}"));
    assert_eq!(s.get_part("t0").expect("first tile").materials[0].name, "tile_0");
    assert_eq!(s.get_part("t1").expect("second tile").materials[0].name, "tile_1.5");
    // `-` never joins, and a mesh operand still reports the numeric error.
    assert_eq!(
        err(r#"v = "a" - "b""#),
        "line 1: arithmetic: expected number"
    );
    assert_eq!(
        err(r#"v = "a" + box(1, 1, 1)"#),
        "line 1: arithmetic: expected number"
    );
    assert_num("1 + 2", 3.0);
}

#[test]
fn the_grammar_accepts_percent_and_the_new_calls() {
    // `//` and `%` sit with `*` and `/`; the new functions are ordinary calls through the generic `call` rule.
    assert!(SPEC_PIPE_GBNF.contains(r#"mul-expr   ::= unary-expr (ws ("*" | "//" | "/" | "%") ws unary-expr)*"#));
    assert!(SPEC_PIPE_GBNF.contains(r#"call       ::= ident "(" ws-nl arg-list? ws-nl ")""#));
}

#[test]
fn len_counts_items_and_unicode_scalars() {
    assert_num("len([])", 0.0);
    assert_num("len([[1,2], [], true])", 3.0);
    assert_num("len(xs='')", 0.0);
    assert_num("len(\"日😀e\u{301}\")", 4.0);
    assert_num("len(list=[i for i in range(5)])", 5.0);
}

#[test]
fn sum_accepts_numeric_lists_and_comprehensions() {
    assert_num("sum([])", 0.0);
    assert_num("sum(list=[-3, 0.5, 2])", -0.5);
    assert_num("sum(xs=[i*i for i in range(4)])", 14.0);
    assert_num_in("sizes = [1,2,3]\nv = sum(sizes) / len(sizes)", 2.0);
    assert_num_in("len = 7\nv = len + len([0])", 8.0);
}

#[test]
fn list_helpers_require_one_unambiguous_argument() {
    for name in ["len", "sum"] {
        for args in ["[1], xs=[2]", "[1], list=[2]", "xs=[1], list=[2]"] {
            assert_eq!(
                err(&format!("v = {name}({args})")),
                format!("line 1: {name}(): multiple values for argument 'xs'")
            );
        }
        assert!(err(&format!("v = {name}()")).contains("missing argument 'xs'"));
        assert!(err(&format!("v = {name}([], [])")).contains("at most 1 positional"));
        assert!(err(&format!("v = {name}(items=[])")).contains("unknown keyword argument"));
    }
    assert_eq!(err("v = len(1)"), "line 1: len(): expected list or string");
    assert_eq!(err("v = sum('12')"), "line 1: sum(): expected list of numbers");
    for expr in ["sum([1, true])", "sum([1, [2]])", "sum([1, '2'])"] {
        assert_eq!(err(&format!("v = {expr}")), "line 1: sum(): expected number");
    }
    assert_eq!(
        err("a = 1\nv = sum([1e308, 1e308])"),
        "line 2: sum(): non-finite numeric result (inf)"
    );
}


#[test]
fn string_joins_share_a_budget_across_statements() {
    let script = format!("s = \"x\"\n{}", "s = s + s\n".repeat(24));
    assert!(err(&script).contains("string joins exceed"));
}

#[test]
fn range_limit_error_points_at_the_split() {
    // #459 / #167: the range() cap names the workaround (splitting into calls of 2048 or fewer)
    // instead of only the refusal.
    assert_eq!(
        err("xs = [i for i in range(3000)]"),
        "line 1: list comprehension: range count (3000) exceeds limit (2048). \
         Split into ranges of 2048 or fewer, one call each"
    );
    assert_num_in(
        "xs = [i for i in range(512)]\nys = [i for i in range(512)]\nv = len(ys)",
        512.0,
    );
}

#[test]
fn boolean_limit_counts_every_tool_in_each_placement() {
    let tools = "[box(1,1,1), box(1,1,1,at=(0,2,0))]";
    let cut = |n| format!("p = box(1,1,1) | cut({tools},at=[(i+5,0,0) for i in range({n})])");
    let msg = err(&cut(257));
    assert!(msg.contains("2 tools x 257 placements") && msg.contains("batches of 256"), "{msg}");
    assert_num_in(&format!("{}\nv = 1", cut(256)), 1.0);
}
