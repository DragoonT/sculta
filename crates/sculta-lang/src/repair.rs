//! Error-path repair for Sculta-Pipe: turn a failed line into one verified, corrected line.
//!
//! An agent that has never read the spec writes what it already knows (OpenSCAD, CadQuery,
//! bpy habits). Instead of answering with the full list of accepted names, a failed eval
//! ends with `; fix: <corrected line>`, so the error message teaches the language.
//!
//! Guarantees:
//! - Runs only after the canonical parse/eval has already failed, so every script that
//!   works today evaluates exactly as before. The grammar is unchanged.
//! - A fix is shown only when re-evaluating the patched script on a copy of the scene gets
//!   past the failing line. Otherwise the original error stays as it was (plus, at most, a
//!   short hint).

/// What a known-but-foreign name maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Synonym {
    /// Same meaning under a Sculta name; the rename is offered as the fix.
    Rename(&'static str),
    /// No direct equivalent; a short pointer to the Sculta way.
    Hint(&'static str),
}

/// Names agents bring from OpenSCAD, CadQuery, build123d and bpy that edit distance gets
/// wrong (`cube` is closest to `tube`, `hole` to `move`).
pub(crate) fn synonym(name: &str) -> Option<Synonym> {
    use Synonym::{Hint, Rename};
    let s = match name.to_ascii_lowercase().as_str() {
        "cube" | "cuboid" | "block" => Rename("box"),
        "ball" => Rename("sphere"),
        "donut" | "doughnut" => Rename("torus"),
        "difference" | "subtract" | "minus" => Rename("cut"),
        "intersection" => Rename("intersect"),
        "fuse" | "join" | "merge" | "combine" => Rename("add"),
        "translated" | "moved" => Rename("move"),
        "rotated" => Rename("rot"),
        "scaled" => Rename("scale"),
        "mirrored" => Rename("mirror"),
        "fillet" | "chamfer" => Rename("bevel"),
        "hollow" => Rename("shell"),
        "subdivide" => Rename("subsurf"),
        "colour" => Rename("color"),
        "linear_pattern" => Rename("array"),
        "polar_pattern" | "circular_pattern" | "polar_array" => Rename("radial"),
        "hole" | "cbore_hole" | "csk_hole" | "cboreHole" | "cskHole" => {
            Hint("no hole op: | cut(cyl(r, h)) with h taller than the part")
        }
        "linear_extrude" | "polygon" | "polyline" => Hint("use extrude2d([(x,y),...], z0, z1)"),
        "rotate_extrude" => Hint("use revolve([(r,z),...])"),
        "hull" => Hint("no hull op; use loft([(z,[(x,y),...]),...]) or revolve(...)"),
        "minkowski" => Hint("no minkowski op; use bevel(edges, w, segs=3) or shell(t)"),
        "workplane" => Hint("no workplanes: name = box(...) | cut(...)"),
        _ => return None,
    };
    Some(s)
}

const MAX_ROUNDS: usize = 4;
const MAX_FIXED_LINES: usize = 5;
const MAX_SRC_BYTES: usize = 64 * 1024;
/// Verification evals per failed script, across all lines (each one re-runs the script).
const MAX_VERIFY_EVALS: usize = 12;

/// Annotate a failed Pipe eval error with verified fixes (or a hint when none verifies).
/// `try_eval` evaluates a patched script on a scratch copy of the pre-eval scene.
///
/// After fixing the failing line, repair continues down the script (up to
/// `MAX_FIXED_LINES` lines) so one round trip covers several foreign lines.
pub(crate) fn annotate(
    src: &str,
    err: String,
    mut try_eval: impl FnMut(&str) -> Result<(), String>,
) -> String {
    if src.len() > MAX_SRC_BYTES {
        return err;
    }
    let mut evals = 0usize;
    let mut try_eval = move |patched: &str| {
        evals += 1;
        if evals > MAX_VERIFY_EVALS {
            return Err("repair budget spent".to_string());
        }
        try_eval(patched)
    };
    let mut lines: Vec<String> = src
        .split('\n')
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();
    let mut fixes: Vec<(usize, String)> = Vec::new();
    let mut notes: Vec<&'static str> = Vec::new();
    let mut hint = None;
    let mut remaining: Option<String> = None;
    let mut cur_err = err.clone();
    while fixes.len() < MAX_FIXED_LINES {
        let Some(n) = error_line(&cur_err) else { break };
        if fixes.last().is_some_and(|(m, _)| *m >= n) {
            break;
        }
        let Some(orig) = lines.get(n.wrapping_sub(1)).cloned() else {
            break;
        };
        match find_fix(&lines, n, &orig, &cur_err, &mut try_eval) {
            Some((fixed, line_notes, next_err)) => {
                for note in line_notes {
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                }
                lines[n - 1] = fixed.clone();
                fixes.push((n, fixed));
                match next_err {
                    Some(e) => {
                        remaining = Some(e.clone());
                        cur_err = e;
                    }
                    None => {
                        remaining = None;
                        break;
                    }
                }
            }
            None => {
                if fixes.is_empty() {
                    hint = line_hint(&orig);
                }
                break;
            }
        }
    }
    if fixes.is_empty() {
        return match hint {
            Some(h) if !err.contains(h) => format!("{err}; hint: {h}"),
            _ => err,
        };
    }
    let mut out = strip_accepted_list(&err);
    for note in notes {
        out.push_str("; note: ");
        out.push_str(note);
    }
    let single = fixes.len() == 1;
    for (n, fixed) in fixes {
        let label = if single {
            "fix".to_string()
        } else {
            format!("fix line {n}")
        };
        if fixed.trim().is_empty() {
            out.push_str(&format!("; {label}: delete line {n} (not Sculta-Pipe)"));
        } else {
            out.push_str(&format!("; {label}: {}", fixed.trim()));
        }
    }
    // The fixed script still fails further down: show that error now to save a round trip.
    if let Some(next) = remaining {
        out.push_str("; next: ");
        out.push_str(&strip_accepted_list(&next));
    }
    out
}

/// Rewrite line `n` until the patched script gets past it. Returns the fixed line, any
/// notes, and the next error further down the script (if the patched script still fails).
fn find_fix(
    lines: &[String],
    n: usize,
    orig: &str,
    err: &str,
    try_eval: &mut impl FnMut(&str) -> Result<(), String>,
) -> Option<(String, Vec<&'static str>, Option<String>)> {
    let mut cur = orig.to_string();
    let mut cur_err = err.to_string();
    let mut notes: Vec<&'static str> = Vec::new();
    for _ in 0..MAX_ROUNDS {
        let (next, note) = rewrite(&cur, &cur_err)?;
        if next == cur {
            return None;
        }
        if let Some(note) = note {
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
        cur = next;
        // Keep the line slot (even when deleting) so later line numbers stay comparable.
        let patched: Vec<&str> = lines
            .iter()
            .enumerate()
            .map(|(i, l)| if i + 1 == n { cur.as_str() } else { l.as_str() })
            .collect();
        match try_eval(&patched.join("\n")) {
            Ok(()) => return Some((cur, notes, None)),
            Err(e) => match error_line(&e) {
                Some(m) if m > n => return Some((cur, notes, Some(e))),
                Some(m) if m == n && e != cur_err => cur_err = e,
                _ => return None,
            },
        }
    }
    None
}

/// `line N: ...` → N.
pub(crate) fn error_line(err: &str) -> Option<usize> {
    let rest = err.strip_prefix("line ")?;
    rest[..rest.find(':')?].trim().parse().ok()
}

/// Drop the `; accepted: a, b, c, ...` list once a concrete fix makes it redundant.
fn strip_accepted_list(err: &str) -> String {
    let Some(start) = err.find("; accepted: ") else {
        return err.to_string();
    };
    let tail = &err[start..];
    match tail.find(" (usage:") {
        Some(u) => format!("{}{}", &err[..start], &tail[u..]),
        None => err[..start].to_string(),
    }
}

/// Pointers for constructs that have no one-line rewrite.
fn line_hint(line: &str) -> Option<&'static str> {
    let t = line.trim();
    if t.starts_with("for ") && t.ends_with(':') {
        return Some("no for-blocks: build a list [expr for i in range(n)] and add/cut it, or use array(n, step) / radial(n, r=)");
    }
    if t.starts_with("with ") && t.ends_with(':') {
        return Some("no context managers: name = prim(...) | op(...)");
    }
    if t.starts_with("def ") && t.ends_with(':') {
        return Some("macros are one line: def name(a, b=1) = expr");
    }
    if t.starts_with("module ") || t.contains('{') {
        return Some("no { } blocks: name = box(...) | cut(cyl(...)) | move(x, y, z)");
    }
    None
}

// ---------------------------------------------------------------------------------------
// Line rewrites. Each round applies the first rule that matches the current error.
// ---------------------------------------------------------------------------------------

type Rewrite = (String, Option<&'static str>);

fn rewrite(line: &str, err: &str) -> Option<Rewrite> {
    let rules: [fn(&str, &str) -> Option<Rewrite>; 10] = [
        drop_import_line,
        slash_comment,
        openscad_fn,
        method_chain,
        unknown_kwarg,
        unknown_name,
        mesh_arithmetic,
        unwrap_vector_arg,
        named_color,
        bool_center_kwarg,
    ];
    rules
        .iter()
        .find_map(|rule| rule(line, err).filter(|(next, _)| next != line))
}

/// `import cadquery as cq`, `from build123d import *` → delete the line.
fn drop_import_line(line: &str, _err: &str) -> Option<Rewrite> {
    let t = line.trim_start();
    let is_import = (t.starts_with("import ")
        || t.starts_with("from ")
        || t.starts_with("using ")
        || t.starts_with("include <"))
        && !t.contains('(')
        && !t.contains('=');
    is_import.then(|| (String::new(), None))
}

/// Trailing `// comment` → `# comment` (skip floor-division syntax/arithmetic errors and
/// lines where the parser already explained `//` vs `#`).
fn slash_comment(line: &str, err: &str) -> Option<Rewrite> {
    if err.contains("arithmetic:")
        || err.contains("start comments with '#'")
        || err.contains("unexpected '//'")
        || err.contains("unexpected end of input")
    {
        return None;
    }
    let i = find_outside_strings(line, "//")?;
    if line[i + 2..].trim().is_empty() {
        return None;
    }
    Some((format!("{}#{}", &line[..i], &line[i + 2..]), None))
}

/// OpenSCAD `$fn=64` → `segs=64`.
fn openscad_fn(line: &str, err: &str) -> Option<Rewrite> {
    if !err.contains("unexpected character '$'") {
        return None;
    }
    let mut out = line.replace("$fn", "segs");
    for special in ["$fa", "$fs"] {
        while let Some(i) = out.find(special) {
            let (start, end) = kwarg_span(&out, i)?;
            out.replace_range(start..end, "");
        }
    }
    Some((out, None))
}

/// CadQuery/build123d/three.js chaining: `box(1,1,1).cut(x)` → `box(1,1,1) | cut(x)`.
fn method_chain(line: &str, err: &str) -> Option<Rewrite> {
    if !err.contains("unexpected character '.'") {
        return None;
    }
    let chars: Vec<char> = line.chars().collect();
    let in_str = string_mask(&chars);
    let mut out = String::with_capacity(line.len() + 8);
    let mut changed = false;
    for (i, &c) in chars.iter().enumerate() {
        if c == '.' && !in_str[i] && is_method_dot(&chars, i) {
            out.push_str(" | ");
            changed = true;
        } else {
            out.push(c);
        }
    }
    changed.then_some((out, None))
}

fn is_method_dot(chars: &[char], i: usize) -> bool {
    let next_ident = chars
        .get(i + 1)
        .is_some_and(|c| c.is_ascii_alphabetic() || *c == '_');
    if !next_ident || i == 0 {
        return false;
    }
    let prev = chars[i - 1];
    if prev == ')' || prev == ']' {
        return true;
    }
    if !(prev.is_ascii_alphanumeric() || prev == '_') {
        return false;
    }
    // The token before the dot must be an identifier, not a number like `1.` in `1.e3`.
    let mut j = i;
    while j > 0 && (chars[j - 1].is_ascii_alphanumeric() || chars[j - 1] == '_') {
        j -= 1;
    }
    chars[j].is_ascii_alphabetic() || chars[j] == '_'
}

/// `unknown keyword argument 'widht' — did you mean 'width'?` → rename the keyword.
fn unknown_kwarg(line: &str, err: &str) -> Option<Rewrite> {
    let bad = quoted_after(err, "unknown keyword argument '")?;
    let good = quoted_after(err, "did you mean '")?;
    let i = find_kwarg(line, &bad)?;
    Some((
        format!("{}{}{}", &line[..i], good, &line[i + bad.len()..]),
        None,
    ))
}

/// Unknown function/op: use the semantic synonym or the edit-distance suggestion.
fn unknown_name(line: &str, err: &str) -> Option<Rewrite> {
    let bad = quoted_after(err, "unknown function '")
        .or_else(|| quoted_after(err, "unknown pipeline op '"))?;
    let lower = bad.to_ascii_lowercase();
    if lower == "fillet" || lower == "chamfer" {
        return fillet_to_bevel(line, &bad, lower == "fillet");
    }
    let good = match synonym(&bad) {
        Some(Synonym::Rename(k)) => k.to_string(),
        Some(Synonym::Hint(_)) => return None,
        None => quoted_after(err, "did you mean '")?,
    };
    let note = matches!(lower.as_str(), "cube" | "cuboid" | "block")
        .then_some("box is centered on the origin; add | align(z, min, 0) to rest it on z=0");
    Some((rename_calls(line, &bad, &good)?, note))
}

/// `fillet(0.1)` → `bevel(all, 0.1, segs=3)`; `chamfer(0.1)` → `bevel(all, 0.1)`.
fn fillet_to_bevel(line: &str, name: &str, round: bool) -> Option<Rewrite> {
    let (start, open, close) = find_call(line, name)?;
    let args = split_top_level(&line[open + 1..close]);
    let body = match args.as_slice() {
        [w] if !w.contains('=') => {
            if round {
                format!("bevel(all, {}, segs=3)", w.trim())
            } else {
                format!("bevel(all, {})", w.trim())
            }
        }
        _ => format!("bevel({})", &line[open + 1..close]),
    };
    let note = "bevel(all, ...) touches every sharp edge; use vertical, top_rim, bottom_rim or outer_rim to limit it";
    Some((
        format!("{}{}{}", &line[..start], body, &line[close + 1..]),
        Some(note),
    ))
}

/// `p = a - b + c` on meshes → `p = a | cut(b) | add(c)`.
fn mesh_arithmetic(line: &str, err: &str) -> Option<Rewrite> {
    if !err.contains("arithmetic") {
        return None;
    }
    let eq = top_level_assign(line)?;
    let (lhs, rhs) = (&line[..=eq], &line[eq + 1..]);
    let terms = split_binary_plus_minus(rhs);
    if terms.len() < 2 {
        return None;
    }
    let mut out = format!("{} {}", lhs.trim_end(), terms[0].1.trim());
    for (op, term) in &terms[1..] {
        let f = if *op == '-' { "cut" } else { "add" };
        out.push_str(&format!(" | {f}({})", term.trim()));
    }
    Some((out, None))
}

/// OpenSCAD vectors: `rotate([0,0,45])`, `translate([1,0,0])`, `cube([4,2,1])` → unwrap.
fn unwrap_vector_arg(line: &str, err: &str) -> Option<Rewrite> {
    if !err.contains("expected number") {
        return None;
    }
    let name = quoted_call_name(err)?;
    if !matches!(
        name.as_str(),
        "move" | "translate" | "rot" | "rotate" | "scale" | "box"
    ) {
        return None;
    }
    let (_, open, close) = find_call(line, &name)?;
    let args = split_top_level(&line[open + 1..close]);
    let first = args.first()?.trim();
    if first.contains('=') {
        return None;
    }
    let inner = first
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| first.strip_prefix('(').and_then(|s| s.strip_suffix(')')))?;
    let n = split_top_level(inner).len();
    if !(2..=3).contains(&n) {
        return None;
    }
    let mut new_args = vec![inner.trim().to_string()];
    new_args.extend(args[1..].iter().map(|a| a.trim().to_string()));
    Some((
        format!(
            "{}{}{}",
            &line[..=open],
            new_args.join(", "),
            &line[close..]
        ),
        None,
    ))
}

/// `color("red")` → `color(1, 0, 0)`; `color="red"` → `color=(1, 0, 0)`.
fn named_color(line: &str, err: &str) -> Option<Rewrite> {
    if !(err.contains("color") || err.contains("RGB")) {
        return None;
    }
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let q = chars[i];
        if q == '"' || q == '\'' {
            let end = (i + 1..chars.len()).find(|&j| chars[j] == q)?;
            let word: String = chars[i + 1..end].iter().collect();
            let before: String = chars[..i].iter().collect();
            let before_t = before.trim_end();
            if let Some(rgb) = color_rgb(&word) {
                let after: String = chars[end + 1..].iter().collect();
                if before_t.ends_with("color(") {
                    return Some((format!("{before}{rgb}{after}"), None));
                }
                if before_t.ends_with("color=") {
                    return Some((format!("{before}({rgb}){after}"), None));
                }
            }
            i = end + 1;
        } else {
            i += 1;
        }
    }
    None
}

fn color_rgb(name: &str) -> Option<&'static str> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "red" => "1, 0, 0",
        "green" => "0, 0.5, 0",
        "lime" => "0, 1, 0",
        "blue" => "0, 0, 1",
        "navy" => "0, 0, 0.5",
        "white" => "1, 1, 1",
        "black" => "0, 0, 0",
        "gray" | "grey" => "0.5, 0.5, 0.5",
        "silver" => "0.75, 0.75, 0.75",
        "yellow" => "1, 1, 0",
        "gold" => "1, 0.84, 0",
        "orange" => "1, 0.65, 0",
        "brown" => "0.65, 0.16, 0.16",
        "purple" => "0.5, 0, 0.5",
        "pink" => "1, 0.75, 0.8",
        "cyan" => "0, 1, 1",
        "magenta" => "1, 0, 1",
        _ => return None,
    })
}

/// OpenSCAD `center=true` → drop it (primitives are already centered).
fn bool_center_kwarg(line: &str, _err: &str) -> Option<Rewrite> {
    let i = find_kwarg(line, "center")?;
    let (start, end) = kwarg_span(line, i)?;
    let value = line[i..end].split_once('=')?.1.trim().to_ascii_lowercase();
    let note = match value.as_str() {
        "true" => None,
        "false" => {
            Some("primitives are centered on the origin; add | align(z, min, 0) to rest one on z=0")
        }
        _ => return None,
    };
    let mut out = line.to_string();
    out.replace_range(start..end, "");
    Some((out, note))
}

// ---------------------------------------------------------------------------------------
// Small text helpers (byte offsets; Pipe source outside strings is ASCII).
// ---------------------------------------------------------------------------------------

fn quoted_after(s: &str, prefix: &str) -> Option<String> {
    let rest = &s[s.find(prefix)? + prefix.len()..];
    Some(rest[..rest.find('\'')?].to_string())
}

/// `line 1: | rotate(): expected number` / `line 1: box(): ...` → the call name.
fn quoted_call_name(err: &str) -> Option<String> {
    let close = err.find("():")?;
    let head = &err[..close];
    let start = head
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map_or(0, |i| i + 1);
    Some(head[start..].to_string())
}

fn string_mask(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len()];
    let mut quote: Option<char> = None;
    for (i, &c) in chars.iter().enumerate() {
        match quote {
            Some(q) => {
                mask[i] = true;
                if c == q {
                    quote = None;
                }
            }
            None if c == '"' || c == '\'' => {
                mask[i] = true;
                quote = Some(c);
            }
            None => {}
        }
    }
    mask
}

fn find_outside_strings(line: &str, pat: &str) -> Option<usize> {
    if !line.is_ascii() {
        return None;
    }
    let mask = string_mask(&line.chars().collect::<Vec<_>>());
    line.match_indices(pat).map(|(i, _)| i).find(|&i| !mask[i])
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Byte index of a call `name(` at a word boundary outside strings: (name start, '(' , ')').
fn find_call(line: &str, name: &str) -> Option<(usize, usize, usize)> {
    if !line.is_ascii() {
        return None;
    }
    let b = line.as_bytes();
    let mask = string_mask(&line.chars().collect::<Vec<_>>());
    for (i, _) in line.match_indices(name) {
        if mask[i] || (i > 0 && is_ident_byte(b[i - 1])) {
            continue;
        }
        let mut j = i + name.len();
        while j < b.len() && b[j] == b' ' {
            j += 1;
        }
        if j < b.len() && b[j] == b'(' {
            let close = matching_close(b, j)?;
            return Some((i, j, close));
        }
    }
    None
}

fn rename_calls(line: &str, from: &str, to: &str) -> Option<String> {
    let mut out = line.to_string();
    let mut changed = false;
    while let Some((start, _, _)) = find_call(&out, from) {
        out.replace_range(start..start + from.len(), to);
        changed = true;
    }
    changed.then_some(out)
}

fn matching_close(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    for (k, &c) in b.iter().enumerate().skip(open) {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'"' | b'\'' => quote = Some(c),
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split on commas at nesting depth 0, outside strings.
fn split_top_level(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0usize);
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if !s[start..].trim().is_empty() {
        out.push(&s[start..]);
    }
    out
}

/// Byte index of keyword `name` used as `name=` (not `==`) at a word boundary, outside strings.
fn find_kwarg(line: &str, name: &str) -> Option<usize> {
    if !line.is_ascii() {
        return None;
    }
    let b = line.as_bytes();
    let mask = string_mask(&line.chars().collect::<Vec<_>>());
    line.match_indices(name).map(|(i, _)| i).find(|&i| {
        if mask[i] || (i > 0 && is_ident_byte(b[i - 1])) {
            return false;
        }
        let mut j = i + name.len();
        if j < b.len() && is_ident_byte(b[j]) {
            return false;
        }
        while j < b.len() && b[j] == b' ' {
            j += 1;
        }
        j < b.len() && b[j] == b'=' && b.get(j + 1) != Some(&b'=')
    })
}

/// Span of a `, key=value` argument starting at `key_at`, including its separating comma.
fn kwarg_span(line: &str, key_at: usize) -> Option<(usize, usize)> {
    let b = line.as_bytes();
    let mut depth = 0i32;
    let mut end = key_at;
    while end < b.len() {
        match b[end] {
            b'(' | b'[' => depth += 1,
            b')' | b']' if depth == 0 => break,
            b')' | b']' => depth -= 1,
            b',' if depth == 0 => break,
            _ => {}
        }
        end += 1;
    }
    let before = line[..key_at].trim_end();
    if before.ends_with(',') {
        // `f(a, key=v)` → remove ", key=v"
        Some((before.len() - 1, end))
    } else if end < b.len() && b[end] == b',' {
        // `f(key=v, a)` → remove "key=v, "
        let mut e = end + 1;
        while e < b.len() && b[e] == b' ' {
            e += 1;
        }
        Some((key_at, e))
    } else {
        Some((key_at, end))
    }
}

/// Index of the `=` in `name = expr` at depth 0 (not `==`, not a keyword argument).
fn top_level_assign(line: &str) -> Option<usize> {
    let i = line.find('=')?;
    let lhs = line[..i].trim();
    let ok = !lhs.is_empty()
        && lhs.bytes().all(is_ident_byte)
        && line.as_bytes().get(i + 1) != Some(&b'=');
    ok.then_some(i)
}

/// Split `a - b + c` at depth-0 binary `+`/`-` (unary signs and exponents stay attached).
fn split_binary_plus_minus(s: &str) -> Vec<(char, &str)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let (mut depth, mut start, mut op) = (0i32, 0usize, '+');
    let mut quote: Option<u8> = None;
    for i in 0..b.len() {
        let c = b[i];
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            b'"' | b'\'' => quote = Some(c),
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'+' | b'-' if depth == 0 => {
                let prev = s[..i].trim_end().as_bytes().last().copied();
                let binary = matches!(prev, Some(p) if is_ident_byte(p) || p == b')' || p == b']')
                    && !(matches!(prev, Some(b'e' | b'E')) && i > 1 && b[i - 2].is_ascii_digit());
                if binary {
                    out.push((op, &s[start..i]));
                    op = c as char;
                    start = i + 1;
                }
            }
            _ => {}
        }
    }
    out.push((op, &s[start..]));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rw(line: &str, err: &str) -> String {
        rewrite(line, err)
            .map(|(s, _)| s)
            .unwrap_or_else(|| "<none>".into())
    }

    #[test]
    fn rewrites_are_targeted() {
        assert_eq!(
            rw(
                "p = box(4,2,0.4).cut(cyl(0.5,1))",
                "line 1: unexpected character '.'"
            ),
            "p = box(4,2,0.4) | cut(cyl(0.5,1))"
        );
        assert_eq!(
            rw(
                "p = q.cut(cyl(0.5, 1.5))",
                "line 1: unexpected character '.'"
            ),
            "p = q | cut(cyl(0.5, 1.5))"
        );
        assert_eq!(
            rw(
                "p = box(1,1,1) - cyl(0.5,2) + sphere(0.2)",
                "line 1: arithmetic: expected number"
            ),
            "p = box(1,1,1) | cut(cyl(0.5,2)) | add(sphere(0.2))"
        );
        assert_eq!(
            rw(
                "p = box(1,1,1) | rotate([0,0,45])",
                "line 1: | rotate(): expected number"
            ),
            "p = box(1,1,1) | rotate(0,0,45)"
        );
        assert_eq!(
            rw(
                "p = box([4,2,1], center=true)",
                "line 1: box(): expected number"
            ),
            "p = box(4,2,1, center=true)"
        );
        assert_eq!(
            rw(
                "p = box(1,1,1) | color(\"red\")",
                "line 1: | color(): expected RGB"
            ),
            "p = box(1,1,1) | color(1, 0, 0)"
        );
        assert_eq!(
            rw(
                "p = box(1,1,1, center=true)",
                "line 1: box(): expected (x,y,z)"
            ),
            "p = box(1,1,1)"
        );
        assert_eq!(
            rw("p = cyl(1, 2, $fn=64)", "line 1: unexpected character '$'"),
            "p = cyl(1, 2, segs=64)"
        );
        assert_eq!(
            rw(
                "import cadquery as cq",
                "line 1: unknown identifier 'import'"
            ),
            ""
        );
        assert_eq!(
            rw("p = box(1,1,1) // base", "line 1: unexpected '/'"),
            "p = box(1,1,1) # base"
        );
        assert_eq!(
            rw(
                "p = box(1,1,1) | fillet(0.1)",
                "line 1: | fillet(): unknown pipeline op 'fillet'"
            ),
            "p = box(1,1,1) | bevel(all, 0.1, segs=3)"
        );
        assert_eq!(
            rw(
                "p = cube(1,2,3)",
                "line 1: cube(): unknown function 'cube' (did you mean 'box'?)"
            ),
            "p = box(1,2,3)"
        );
        // Decimals and string contents are left alone.
        assert_eq!(
            rw(
                "p = text3d(\"a.b\", height=0.5)",
                "line 1: unexpected character '.'"
            ),
            "<none>"
        );
        // A hint-only name never becomes a rename.
        assert_eq!(
            rw(
                "p = box(1,1,1) | hole(0.5)",
                "line 1: | hole(): unknown pipeline op 'hole' (no hole op)"
            ),
            "<none>"
        );
    }

    #[test]
    fn helpers() {
        assert_eq!(error_line("line 12: x"), Some(12));
        assert_eq!(error_line("strict: invariant"), None);
        assert_eq!(
            strip_accepted_list("e (did you mean 'box'?); accepted: a, b"),
            "e (did you mean 'box'?)"
        );
        assert_eq!(
            strip_accepted_list("e; accepted: a, b (usage: x)"),
            "e (usage: x)"
        );
        assert_eq!(
            quoted_call_name("line 1: | rotate(): expected number"),
            Some("rotate".into())
        );
        assert_eq!(
            split_binary_plus_minus("box(1,1,1) - cyl(-1, 2e-3)").len(),
            2
        );
        assert_eq!(split_binary_plus_minus("-2 * x").len(), 1);
    }
}
