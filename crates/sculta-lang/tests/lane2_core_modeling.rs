use sculta_core::{MeshInvariants, Scene};
use sculta_lang::{eval_script_typed, Dialect};

/// Regression for #354: 3D convex `hull()` on parts, lists, piped parts, and 3D point clouds.
#[test]
fn test_issue_354_convex_hull_parts_and_points() {
    let script = r#"
a = cyl(0.5, 1.0, segs=24, at=(-1.5, 0, 0))
b = cyl(0.5, 1.0, segs=24, at=(1.5, 0, 0))
slot_solid = hull(a, b)
piped_hull = [a, b] | hull()
cloud_hull = hull([(0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2), (0.5, 0.5, 0.5)])
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("hull script");
    assert!(obs.ok);

    let inv_slot = MeshInvariants::compute(scene.get_part("slot_solid").unwrap());
    let inv_piped = MeshInvariants::compute(scene.get_part("piped_hull").unwrap());
    let inv_cloud = MeshInvariants::compute(scene.get_part("cloud_hull").unwrap());
    for (n, inv) in [
        ("slot_solid", &inv_slot),
        ("piped_hull", &inv_piped),
        ("cloud_hull", &inv_cloud),
    ] {
        assert!(inv.is_valid_solid(), "{n} must be watertight: {inv:?}");
        assert_eq!(inv.genus, 0, "{n} convex hull must have genus 0");
    }
    // Volume of stadium slot hull: cylinder + 3.0 * 1.0 * 1.0 prism ≈ pi*0.25 + 3.0 = 3.785
    assert!((inv_slot.volume - 3.78).abs() < 0.05, "vol={}", inv_slot.volume);
    assert!((inv_slot.volume - inv_piped.volume).abs() < 1e-6);
    // Tetrahedron of edge 2 has volume 8 / 6 = 1.3333...
    assert!((inv_cloud.volume - (8.0 / 6.0)).abs() < 1e-6, "vol={}", inv_cloud.volume);
}

/// Regression for #340: `revolve()` accepts `spline(...)`, 2D `bezier(...)`, and 2D/3D `bspline(...)`.
#[test]
fn test_issue_340_revolve_spline_and_bspline_profiles() {
    let script = r#"
units("mm")
bottle = revolve(spline([
  (38, 180), (37, 200), (33, 220), (26, 238), (16, 252), (14.5, 262), (14.5, 278), (16, 284), (16, 290)
], segs=6), segs=48)
b2 = revolve(bspline([(38, 180, 0), (33, 220, 0), (16, 252, 0), (16, 290, 0)], segs=24), segs=32)
b3 = revolve(bezier([(20, 0), (30, 20), (12, 50)], segs=16), segs=32)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("revolve spline script");
    assert!(obs.ok);
    for name in ["bottle", "b2", "b3"] {
        let inv = MeshInvariants::compute(scene.get_part(name).unwrap());
        assert!(inv.is_valid_solid(), "{name} must be watertight: {inv:?}");
        assert!(inv.volume > 1000.0, "{name} vol={}", inv.volume);
    }
}

/// Regression for #247: slicing, lazy ternary `a if cond else b`, `and`/`or`/`not`,
/// and math/list helpers (`lerp`, `smoothstep`, `sign`, `exp`, `log`, `hypot`, `linspace`, `rev`, `concat`).
#[test]
fn test_issue_247_pipe_slicing_ternary_bool_and_math_helpers() {
    let script = r#"
def fact(n) = 1 if n <= 1 else n * fact(n - 1)
assert fact(5) == 120
assert (10 if true and not false else 20) == 10
assert (10 if false or (2 < 1) else 20) == 20

xs = [1, 2, 3, 4, 5]
assert xs[1:4] == [2, 3, 4]
assert xs[::-1] == [5, 4, 3, 2, 1]
assert rev(xs) == [5, 4, 3, 2, 1]
assert concat([1, 2], [3, 4]) == [1, 2, 3, 4]

ls = linspace(0, 10, 5)
assert len(ls) == 5
assert ls[2] == 5
assert abs(lerp(2, 10, 0.25) - 4.0) < 1e-9
assert abs(smoothstep(0, 1, 0.5) - 0.5) < 1e-9
assert sign(-7) == -1
assert abs(hypot(3, 4) - 5.0) < 1e-9
assert abs(log(exp(2.5)) - 2.5) < 1e-9

p = box(fact(3), hypot(3, 4), lerp(1, 3, 0.5))
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("pipe expr script");
    assert!(obs.ok);
    let inv = MeshInvariants::compute(scene.get_part("p").unwrap());
    assert!((inv.volume - 60.0).abs() < 1e-6, "6 * 5 * 2 = 60, got {}", inv.volume);
}

/// Regression for #780: 2D profile helpers `rrect`, `superellipse`, `lens`, `ellipse`.
#[test]
fn test_issue_780_2d_profile_helpers() {
    let script = r#"
p_rrect = extrude2d(rrect(4, 2, 0.4, segs=6), 0, 1)
p_super = extrude2d(superellipse(2, 1.5, 4.0, segs=48), 0, 1)
p_lens = extrude2d(lens(4, 1.6, segs=32), 0, 1)
p_ell = extrude2d(ellipse(2, 1, segs=32), 0, 1)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("2d helpers script");
    assert!(obs.ok);
    for name in ["p_rrect", "p_super", "p_lens", "p_ell"] {
        let inv = MeshInvariants::compute(scene.get_part(name).unwrap());
        assert!(inv.is_valid_solid(), "{name} must be watertight: {inv:?}");
        assert!(inv.volume > 1.0, "{name} vol={}", inv.volume);
    }
}

/// Regression for #759: weighted `nurbs_surface()` quarter-cylinder panel & periodic wrapped sleeve.
#[test]
fn test_issue_759_weighted_nurbs_surface() {
    let script = r#"
panel = nurbs_surface([
  [(1,0,0), (1,1,0), (0,1,0)],
  [(1,0,2), (1,1,2), (0,1,2)]
], degree_u=2, degree_v=1, weights=[[1, sqrt(0.5), 1], [1, sqrt(0.5), 1]], tol=0.005, thickness=0.04)

sleeve = nurbs_surface([
  [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0)],
  [(1.3,0,1), (0,1.3,1), (-1.3,0,1), (0,-1.3,1)],
  [(1,0,2), (0,1,2), (-1,0,2), (0,-1,2)]
], degree_u=2, degree_v=2, tol=0.02, thickness=0.08, wrap_u=true)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("nurbs_surface script");
    assert!(obs.ok);
    let inv_p = MeshInvariants::compute(scene.get_part("panel").unwrap());
    let inv_s = MeshInvariants::compute(scene.get_part("sleeve").unwrap());
    assert!(inv_p.is_valid_solid(), "panel must be watertight: {inv_p:?}");
    assert!(inv_s.is_valid_solid(), "sleeve must be watertight: {inv_s:?}");
    assert_eq!(inv_s.genus, 1, "wrapped sleeve must be genus 1");
}

/// Regression for #466: helical `gear(..., helix=)` produces watertight gears with ~6x fewer
/// triangles than `deform("twist")` and meshes cleanly with opposite-hand mating gears.
#[test]
fn test_issue_466_helical_gear_pair() {
    let script = r#"
units("mm")
pinion = gear(20, module=2, h=10, bore=4, helix=15)
wheel  = gear(30, module=2, h=10, bore=5, helix=-15) | rot(0, 0, 180 / 30) | move(50, 0, 0)
"#;
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let obs = eval_script_typed(&mut scene, Dialect::Pipe, script).expect("helical gear script");
    assert!(obs.ok);
    let p = scene.get_part("pinion").unwrap();
    let w = scene.get_part("wheel").unwrap();
    let inv_p = MeshInvariants::compute(p);
    let inv_w = MeshInvariants::compute(w);
    assert!(inv_p.is_valid_solid(), "pinion must be watertight: {inv_p:?}");
    assert!(inv_w.is_valid_solid(), "wheel must be watertight: {inv_w:?}");
    assert_eq!(inv_p.genus, 1, "bored helical pinion must have genus 1");
    assert_eq!(inv_w.genus, 1, "bored helical wheel must have genus 1");
    // Compare triangle count vs deform("twist") (which was ~17,408 tris for the pinion):
    assert!(
        p.faces.len() < 5_000,
        "helical pinion should avoid end-cap subdivision bloat, got {} faces",
        p.faces.len()
    );
}
