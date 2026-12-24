//! Ultra-fast (<3 ms), zero-dependency pure-Rust headless software 3D preview renderer.
//!
//! Renders a 2x2 multi-view studio contact sheet (Front / Right / Top / Isometric 3/4)
//! with Z-buffered hemisphere+key+rim shading, per-face PBR base colors, sharp feature-edge
//! overlays, and a zero-dependency pure-Rust PNG encoder (for VLM visual inspection without
//! needing a GPU, X11/Wayland, or Blender).

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::simd::F32x4;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};

mod blend;
mod camera;
pub(crate) mod checksum;
mod projection;
pub(crate) use projection::ProjectionCache;
#[cfg(fastlibjpeg)]
mod jpeg;
pub use camera::Camera;
use camera::Frame;

thread_local! {
    static RENDER_POOL: RefCell<Framebuffer> = const { RefCell::new(Framebuffer::empty()) };
    static DRAW_SCRATCH: RefCell<Vec<DrawList>> = const { RefCell::new(Vec::new()) };
}

const MAX_DIRTY_RECTS: usize = 8;

/// Tight per-scanline dirty pixel bounds split into left (`0..hx`) and right (`hx..w`)
/// panel slots so quad views skip the empty middle studio gap in both reset and PNG encoding.
#[derive(Clone, Copy)]
struct RowSpan {
    lx0: u16,
    lx1: u16,
    rx0: u16,
    rx1: u16,
}

impl RowSpan {
    const EMPTY: Self = Self { lx0: u16::MAX, lx1: 0, rx0: u16::MAX, rx1: 0 };

    #[inline(always)]
    fn is_empty(self) -> bool {
        self.lx0 >= self.lx1 && self.rx0 >= self.rx1
    }

    #[inline(always)]
    fn union_span(self) -> Option<(usize, usize)> {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        if self.lx0 < self.lx1 {
            lo = usize::from(self.lx0);
            hi = usize::from(self.lx1);
        }
        if self.rx0 < self.rx1 {
            lo = lo.min(usize::from(self.rx0));
            hi = hi.max(usize::from(self.rx1));
        }
        (lo < hi).then_some((lo, hi))
    }
}

struct Framebuffer {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    alpha: Vec<u8>,
    zbuf: Vec<f32>,
    tile_w: usize,
    tile_h: usize,
    tile_zmax: Vec<f32>,
    tile_epoch: Vec<u32>,
    write_epoch: u32,
    hiz_active: bool,
    bg_valid: bool,
    zbuf_valid: bool,
    alpha_valid: bool,
    dirty_rects: [(u32, u32, u32, u32); MAX_DIRTY_RECTS],
    dirty_len: u8,
    dirty_overflow: bool,
    dirty_quad_dividers: bool,
    row_bounds: Vec<RowSpan>,
    row_bounds_valid: bool,
    row_bounds_quad: bool,
    bg_y_offset: usize,
    bg_full_h: usize,
}

impl Framebuffer {
    const fn empty() -> Self {
        Self {
            w: 0,
            h: 0,
            rgb: Vec::new(),
            alpha: Vec::new(),
            zbuf: Vec::new(),
            tile_w: 0,
            tile_h: 0,
            tile_zmax: Vec::new(),
            tile_epoch: Vec::new(),
            write_epoch: 1,
            hiz_active: false,
            bg_valid: false,
            zbuf_valid: false,
            alpha_valid: false,
            dirty_rects: [(0, 0, 0, 0); MAX_DIRTY_RECTS],
            dirty_len: 0,
            dirty_overflow: false,
            dirty_quad_dividers: false,
            row_bounds: Vec::new(),
            row_bounds_valid: false,
            row_bounds_quad: false,
            bg_y_offset: 0,
            bg_full_h: 0,
        }
    }
}

/// Which pixel centres a screen triangle covers, decided exactly.
///
/// Vertices snap to 1/16 pixel and the edge functions are evaluated in integers, so a pixel
/// centre on an edge two triangles share is drawn by exactly one of them (a top-left rule).
/// Testing it in `f32` with a small tolerance let rounding leave such a pixel to neither.
enum TriCoverage {
    // Per edge: dy * x <= limit, with limit increasing by dx each row.
    Screen([(i64, i64, i64); 3]),
    Wide(WideCoverage),
}

/// Division-free quotient-remainder stepper for a single non-horizontal screen edge.
///
/// Maintains `limit = q * d + r` with `0 <= r < d`, where `d = |dy| <= 2^25`.
/// Advancing one scanline adds `dx = dq * d + dr` without any integer division.
#[derive(Clone, Copy)]
struct EdgeStepper {
    q: i64,
    dq: i64,
    r: i32,
    dr: i32,
    d: i32,
}

#[inline(always)]
fn floor_div_pos(n: i64, d: i64) -> i64 {
    let d = d.max(1);
    let q = n / d;
    let r = n - q * d;
    q + (r >> 63)
}

#[inline(always)]
fn floor_div_rem_pos(n: i64, d: i64) -> (i64, i32) {
    let d = d.max(1);
    let q = n / d;
    let r = n - q * d;
    let neg = r >> 63;
    (q + neg, (r + (d & neg)) as i32)
}

impl EdgeStepper {
    #[inline(always)]
    fn new(limit: i64, dx: i64, d: i64) -> Self {
        let (q, r) = floor_div_rem_pos(limit, d);
        let (dq, dr) = if dx >= 0 && dx < d {
            (0, dx as i32)
        } else if dx < 0 && -dx <= d {
            (-1, (dx + d) as i32)
        } else {
            floor_div_rem_pos(dx, d)
        };
        Self { q, dq, r, dr, d: d as i32 }
    }

    #[inline(always)]
    fn step(&mut self) {
        let sum = self.r + self.dr;
        let carry = sum >= self.d;
        self.r = if carry { sum - self.d } else { sum };
        self.q += self.dq + i64::from(carry);
    }
}

/// Snapped 1/16-pixel screen triangle before edge-stepper division setup.
struct SnappedTri {
    a: [i64; 2],
    b: [i64; 2],
    c: [i64; 2],
    tx0: i64,
    tx1: i64,
    ty0: i64,
    ty1: i64,
}

enum SnapResult {
    Screen(SnappedTri),
    Wide,
}

impl SnappedTri {
    #[inline(always)]
    fn snap(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], vp: (i32, i32, i32, i32)) -> Option<SnapResult> {
        let fits = |p: [f32; 3]| p[0].abs() < 1_048_576.0 && p[1].abs() < 1_048_576.0;
        if !fits(p0) || !fits(p1) || !fits(p2) {
            return Some(SnapResult::Wide);
        }
        let to_s = |p: [f32; 3]| [(p[0] * 16.0).round() as i64, (p[1] * 16.0).round() as i64];
        let (a, mut b, mut c) = (to_s(p0), to_s(p1), to_s(p2));
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area == 0 {
            return None;
        }
        // Tight pixel-center bounding box: a pixel center (16*x + 8, 16*y + 8) can only
        // lie inside [min_s, max_s] when x in [(min_sx+7)>>4 ..= (max_sx-8)>>4].
        let tx0 = ((a[0].min(b[0]).min(c[0]) + 7) >> 4).max(i64::from(vp.0));
        let tx1 = ((a[0].max(b[0]).max(c[0]) - 8) >> 4).min(i64::from(vp.2 - 1));
        let mut ty0 = ((a[1].min(b[1]).min(c[1]) + 7) >> 4).max(i64::from(vp.1));
        let mut ty1 = ((a[1].max(b[1]).max(c[1]) - 8) >> 4).min(i64::from(vp.3 - 1));
        if tx0 > tx1 || ty0 > ty1 {
            return None;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
        }
        // Tighten row bounds for any horizontal edge (dy == 0); at most one exists since area != 0.
        for (from, to) in [(b, c), (c, a), (a, b)] {
            if to[1] == from[1] {
                if to[0] > from[0] {
                    ty0 = ty0.max((from[1] + 8) >> 4);
                } else {
                    ty1 = ty1.min((from[1] - 8) >> 4);
                }
                if ty0 > ty1 {
                    return None;
                }
            }
        }
        Some(SnapResult::Screen(Self { a, b, c, tx0, tx1, ty0, ty1 }))
    }

    #[inline(always)]
    fn build_plan(self) -> Option<ScreenPlan> {
        let Self { a, b, c, tx0, tx1, ty0, ty1 } = self;
        let pairs = [(b, c), (c, a), (a, b)];
        let py = ty0 * 16 + 8;
        if ty0 == ty1 {
            let (mut lo, mut hi) = (tx0, tx1);
            for (from, to) in pairs {
                let dy = to[1] - from[1];
                if dy == 0 {
                    continue;
                }
                let dx = to[0] - from[0];
                let owns = dy > 0;
                let k = dx * (py - from[1]) - dy * (8 - from[0]);
                let limit = (k - i64::from(!owns)) >> 4;
                if dy > 0 {
                    hi = hi.min(floor_div_pos(limit, dy));
                } else {
                    lo = lo.max(-floor_div_pos(limit, -dy));
                }
            }
            return (lo <= hi).then_some(ScreenPlan::SingleRow {
                y: ty0 as i32,
                sx0: lo as usize,
                sx1: hi as usize,
            });
        }

        let mut left: Option<EdgeStepper> = None;
        let mut right: Option<EdgeStepper> = None;
        let mut extra: Option<(bool, EdgeStepper)> = None;
        for (from, to) in pairs {
            let dy = to[1] - from[1];
            if dy == 0 {
                continue;
            }
            let dx = to[0] - from[0];
            let owns = dy > 0;
            let k = dx * (py - from[1]) - dy * (8 - from[0]);
            let limit = (k - i64::from(!owns)) >> 4;
            if dy > 0 {
                let st = EdgeStepper::new(limit, dx, dy);
                if right.is_none() {
                    right = Some(st);
                } else {
                    extra = Some((true, st));
                }
            } else {
                let st = EdgeStepper::new(limit, dx, -dy);
                if left.is_none() {
                    left = Some(st);
                } else {
                    extra = Some((false, st));
                }
            }
        }
        let (Some(left), Some(right)) = (left, right) else {
            return None;
        };
        Some(ScreenPlan::MultiRow {
            ty0: ty0 as i32,
            ty1: ty1 as i32,
            tx0,
            tx1,
            left,
            right,
            extra,
        })
    }
}

/// Exact screen-space triangle coverage with tight pixel-center row bounds and
/// division-free scanline stepping.
enum ScreenPlan {
    /// Triangle intersects at most one pixel row with exact non-empty column span.
    SingleRow { y: i32, sx0: usize, sx1: usize },
    /// Triangle spans multiple pixel rows; `left` (`dy < 0`) and `right` (`dy > 0`)
    /// are always present, and `extra` holds the optional third non-horizontal edge.
    MultiRow {
        ty0: i32,
        ty1: i32,
        tx0: i64,
        tx1: i64,
        left: EdgeStepper,
        right: EdgeStepper,
        extra: Option<(bool, EdgeStepper)>,
    },
}

impl TriCoverage {
    fn new(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], y: i32) -> Option<Self> {
        // Below 2^20 pixels, snapped coordinates fit within ±2^24 and deltas
        // within ±2^25. Even for an i32 row, the edge products fit in i64.
        let fits = |p: [f32; 3]| p[0].abs() < 1_048_576.0 && p[1].abs() < 1_048_576.0;
        if !fits(p0) || !fits(p1) || !fits(p2) {
            return WideCoverage::new(p0, p1, p2, y).map(Self::Wide);
        }
        let snap = |p: [f32; 3]| [(p[0] * 16.0).round() as i64, (p[1] * 16.0).round() as i64];
        let (a, mut b, mut c) = (snap(p0), snap(p1), snap(p2));
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area == 0 {
            return None;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
        }
        let py = i64::from(y) * 16 + 8;
        let edge = |from: [i64; 2], to: [i64; 2]| {
            let dx = to[0] - from[0];
            let dy = to[1] - from[1];
            let owns = dy > 0 || (dy == 0 && dx < 0);
            let k = dx * (py - from[1]) - dy * (8 - from[0]);
            // 16 * dy * x <= k - !owns. Floor the right side once, even
            // when negative. Moving down a row adds exactly 16 * dx to k.
            (dy, (k - i64::from(!owns)) >> 4, dx)
        };
        Some(Self::Screen([edge(b, c), edge(c, a), edge(a, b)]))
    }

    fn next_span(&mut self, x0: i32, x1: i32) -> Option<(usize, usize)> {
        let edges = match self {
            Self::Screen(edges) => edges,
            Self::Wide(wide) => return wide.next_span(x0, x1),
        };
        let (mut lo, mut hi) = (i64::from(x0), i64::from(x1));
        for (dy, limit, dx) in edges {
            let n = *limit;
            *limit += *dx;
            if *dy > 0 {
                hi = hi.min(n.div_euclid(*dy));
            } else if *dy < 0 {
                lo = lo.max(-n.div_euclid(-*dy));
            } else if n < 0 {
                lo = hi + 1;
            }
        }
        (lo <= hi).then_some((lo as usize, hi as usize))
    }
}

// Very large projected triangles can still intersect the viewport.
struct WideCoverage {
    /// Per edge, for the pixel centres of the current row: a centre x is covered when
    /// `slope * x >= need`. `step` moves `need` down one row.
    edges: [(i128, i128, i128); 3],
}

impl WideCoverage {
    /// Coverage of the triangle, starting at pixel row `y`.
    #[cold]
    fn new(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], y: i32) -> Option<Self> {
        let snap = |p: [f32; 3]| {
            let fixed = |v: f32| {
                let v = (f64::from(v) * 16.0).round();
                (v.abs() < 2f64.powi(50)).then_some(v as i128)
            };
            Some([fixed(p[0])?, fixed(p[1])?])
        };
        let (a, mut b, mut c) = (snap(p0)?, snap(p1)?, snap(p2)?);
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area == 0 {
            return None;
        }
        if area < 0 {
            std::mem::swap(&mut b, &mut c);
        }
        let py = i128::from(y) * 16 + 8;
        let edge = |from: [i128; 2], to: [i128; 2]| {
            let d = [to[0] - from[0], to[1] - from[1]];
            // Of two triangles sharing an edge, each sees it in the opposite direction:
            // exactly one of them owns the pixel centres lying on it.
            let owns = d[1] > 0 || (d[1] == 0 && d[0] < 0);
            // Edge function at the centre of pixel x in row y: k + slope * x.
            let k = d[0] * (py - from[1]) - d[1] * (8 - from[0]);
            (-16 * d[1], i128::from(!owns) - k, 16 * d[0])
        };
        Some(Self { edges: [edge(b, c), edge(c, a), edge(a, b)] })
    }

    /// First and last covered pixel column of the current row within `x0..=x1`, then
    /// moves to the next row.
    #[cold]
    fn next_span(&mut self, x0: i32, x1: i32) -> Option<(usize, usize)> {
        let (mut lo, mut hi) = (i128::from(x0), i128::from(x1));
        for (slope, need, step) in &mut self.edges {
            let (slope, need) = (*slope, std::mem::replace(need, *need - *step));
            if slope > 0 {
                lo = lo.max(-Self::floor_div(-need, slope));
            } else if slope < 0 {
                hi = hi.min(Self::floor_div(-need, -slope));
            } else if need > 0 {
                lo = hi + 1;
            }
        }
        (lo <= hi).then_some((lo as usize, hi as usize))
    }

    /// `floor(n / d)` for `d > 0`, in 64-bit arithmetic whenever both fit, as on screen.
    fn floor_div(n: i128, d: i128) -> i128 {
        match (i64::try_from(n), i64::try_from(d)) {
            (Ok(n), Ok(d)) => i128::from(n.div_euclid(d)),
            _ => n.div_euclid(d),
        }
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::{TriCoverage, WideCoverage};

    #[test]
    fn spans_match_wide_arithmetic() {
        let check = |[a, b, c]: [[f32; 3]; 3], y| {
            let mut actual = TriCoverage::new(a, b, c, y);
            let mut wide = WideCoverage::new(a, b, c, y);
            assert_eq!(actual.is_some(), wide.is_some());
            if let (Some(actual), Some(wide)) = (&mut actual, &mut wide) {
                for row in 0..20 {
                    assert_eq!(
                        actual.next_span(0, 127),
                        wide.next_span(0, 127),
                        "{a:?} {b:?} {c:?} starting at {y}, row {row}"
                    );
                }
            }
        };
        // Half subpixel steps exercise ties in both directions.
        let mut state = 42u32;
        let mut coord = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 19) as f32 - 2048.0) / 32.0
        };
        for _ in 0..5000 {
            let tri = std::array::from_fn(|_| [coord(), coord(), 0.0]);
            check(tri, coord() as i32);
        }
        for v in [1_048_575.94, 1_048_576.0, 1e13, f32::INFINITY, f32::NAN] {
            for y in [i32::MIN, 0, i32::MAX - 19] {
                check([[-v, -v, 0.0], [v, v, 0.0], [-v, v, 0.0]], y);
            }
        }
        check([[0.5, 0.5, 0.0]; 3], 0);
    }

    #[test]
    fn shared_diagonal_is_covered_once() {
        let [a, b, c, d] = [[0.5, 0.5, 0.0], [8.5, 0.5, 0.0], [8.5, 8.5, 0.0], [0.5, 8.5, 0.0]];
        let mut first = TriCoverage::new(a, b, c, 0).unwrap();
        let mut second = TriCoverage::new(a, d, c, 0).unwrap();
        for y in 0..10 {
            let spans = [first.next_span(0, 9), second.next_span(0, 9)];
            for x in 0..10 {
                let count = spans.iter().flatten().filter(|&&(l, r)| l <= x && x <= r).count();
                assert_eq!(count, usize::from((1..=8).contains(&x) && (1..=8).contains(&y)));
            }
        }
    }

    #[test]
    fn screen_plan_matches_wide_coverage_on_randomized_and_horizontal_triangles() {
        use super::{ScreenPlan, SnapResult, SnappedTri};

        let vp = (0i32, 0i32, 96i32, 96i32);
        let check = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]| {
            let mut expected = vec![None; vp.3 as usize];
            if let Some(mut wide) = WideCoverage::new(p0, p1, p2, vp.1) {
                for slot in &mut expected {
                    *slot = wide.next_span(vp.0, vp.2 - 1);
                }
            }
            let mut actual = vec![None; vp.3 as usize];
            if let Some(SnapResult::Screen(snapped)) = SnappedTri::snap(p0, p1, p2, vp) {
                if let Some(plan) = snapped.build_plan() {
                    match plan {
                        ScreenPlan::SingleRow { y, sx0, sx1 } => {
                            actual[y as usize] = Some((sx0, sx1));
                        }
                        ScreenPlan::MultiRow { ty0, ty1, tx0, tx1, mut left, mut right, mut extra } => {
                            for y in ty0..=ty1 {
                                let mut lo = tx0.max(-left.q);
                                let mut hi = tx1.min(right.q);
                                if let Some((is_right, ref mut e)) = extra {
                                    if is_right {
                                        hi = hi.min(e.q);
                                    } else {
                                        lo = lo.max(-e.q);
                                    }
                                    e.step();
                                }
                                left.step();
                                right.step();
                                if lo <= hi {
                                    actual[y as usize] = Some((lo as usize, hi as usize));
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(actual, expected, "tri={p0:?} {p1:?} {p2:?}");
        };

        let mut state = 1337u32;
        let mut coord = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 19) as f32 - 1024.0) / 32.0
        };
        for _ in 0..5000 {
            check([coord(), coord(), 0.0], [coord(), coord(), 0.0], [coord(), coord(), 0.0]);
        }
        // Horizontal top and bottom edges right on pixel centres and half-subpixels.
        for y in [0.5, 4.5, 4.4375, 4.5625, 12.5] {
            check([2.5, y, 0.0], [20.5, y, 0.0], [11.5, y + 8.0, 0.0]);
            check([2.5, y, 0.0], [20.5, y, 0.0], [11.5, y - 8.0, 0.0]);
            check([2.5, y, 0.0], [20.5, y, 0.0], [11.5, y + 0.5, 0.0]);
        }
    }

    #[test]
    fn lazy_shading_and_hiz_skip_occluded_and_subpixel_triangles() {
        use super::Framebuffer;

        let mut fb = Framebuffer::empty();
        let vp = (0, 0, 64, 64);
        fb.reset(64, 64);

        // Subpixel sliver between pixel centres: shade closure must never run.
        let mut calls = 0usize;
        fb.raster_tri_gouraud_lazy(
            None,
            [10.6, 10.6, 0.2],
            [11.4, 10.6, 0.2],
            [11.0, 11.4, 0.2],
            vp,
            &mut |_| {
                calls += 1;
                [[255.0, 0.0, 0.0]; 3]
            },
        );
        assert_eq!(calls, 0);

        // Front visible large triangle: shade closure runs exactly once.
        fb.raster_tri_gouraud_lazy(
            None,
            [0.0, 0.0, 0.2],
            [64.0, 0.0, 0.2],
            [0.0, 64.0, 0.2],
            vp,
            &mut |_| {
                calls += 1;
                [[200.0, 100.0, 50.0]; 3]
            },
        );
        assert_eq!(calls, 1);

        // Two fully occluded large triangles behind it: first refreshes Hi-Z, second hits Hi-Z.
        // Neither may invoke the shading closure.
        for z in [0.5, 0.7] {
            fb.raster_tri_gouraud_lazy(
                None,
                [4.0, 4.0, z],
                [40.0, 4.0, z],
                [4.0, 40.0, z],
                vp,
                &mut |_| {
                    calls += 1;
                    [[0.0, 255.0, 0.0]; 3]
                },
            );
        }
        assert_eq!(calls, 1);
        assert!(fb.hiz_active);

        // A nearer triangle in front of the occluder must still pass Hi-Z and overwrite pixels.
        fb.raster_tri_gouraud_lazy(
            None,
            [8.0, 8.0, 0.1],
            [24.0, 8.0, 0.1],
            [8.0, 24.0, 0.1],
            vp,
            &mut |_| {
                calls += 1;
                [[10.0, 20.0, 240.0]; 3]
            },
        );
        assert_eq!(calls, 2);
        let idx = (10 * 64 + 10) * 3;
        assert_eq!(&fb.rgb[idx..idx + 3], &[10, 20, 240]);
    }
}

// Screen barycentrics are proportional to opposite edge functions. Weight each
// by reciprocal eye distance before normalizing, in raster order.
struct PerspectivePaint {
    edges: [[f64; 3]; 3],
    rgb: [[f32; 3]; 3],
}

impl PerspectivePaint {
    fn new(frame: &Frame, p: [[f32; 3]; 3], rgb: [[f32; 3]; 3], sign: f32) -> Option<Self> {
        if p[0][2] == p[1][2] && p[1][2] == p[2][2] {
            return None;
        }
        let edges = std::array::from_fn(|i| {
            let [ax, ay, _] = p[(i + 1) % 3].map(f64::from);
            let [bx, by, _] = p[(i + 2) % 3].map(f64::from);
            let k = frame.reciprocal_distance(p[i][2]) * f64::from(sign);
            [(ay - by) * k, (bx - ax) * k, (ax * by - ay * bx) * k]
        });
        Some(Self { edges, rgb })
    }

    fn sample(&self, x: usize, y: i32) -> [f32; 3] {
        // Evaluate at the pixel centre in f64 to avoid accumulating scanline error.
        // Snapped coverage may admit a centre just outside an unsnapped edge.
        let [a, b, c] = self.edges.map(|[dx, dy, k]| {
            (dx * (x as f64 + 0.5) + dy * (f64::from(y) + 0.5) + k).max(0.)
        });
        let scale = (a + b + c).recip();
        let [u, v] = [(b * scale) as f32, (c * scale) as f32];
        let [r0, r1, r2] = self.rgb;
        std::array::from_fn(|i| {
            (r0[i] + u * (r1[i] - r0[i]) + v * (r2[i] - r0[i])).clamp(0., 255.)
        })
    }

    fn four(&self, x: usize, y: i32) -> [[f32; 4]; 3] {
        let pixels: [_; 4] = std::array::from_fn(|i| self.sample(x + i, y));
        std::array::from_fn(|i| pixels.map(|p| p[i]))
    }
}

// PNG stores straight colour. Weight the source by its share of output opacity.
#[inline(always)]
fn blend_pixel(dst: &mut [u8], opacity: Option<&mut u8>, src: [f32; 3], a: f32) {
    let (src_weight, dst_weight) = match opacity {
        Some(dst_a) if *dst_a != 255 => {
            let behind = (*dst_a as f32 / 255.0) * (1.0 - a);
            let out = a + behind;
            *dst_a = (out * 255.0).round() as u8;
            (a / out, behind / out)
        }
        _ => (a, 1.0 - a),
    };
    for i in 0..3 {
        dst[i] = (src[i] * src_weight + dst[i] as f32 * dst_weight).clamp(0.0, 255.0) as u8;
    }
}

// Anchor the screen-space gradients at the farthest perspective vertex.
// A near-plane vertex can project hundreds of thousands of pixels away.
// Subtracting it from both far vertices loses their separation in f32.
// Rotate the attributes together to preserve winding and corner colours.
#[inline(always)]
fn order_verts(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> ([f32; 3], [f32; 3], [f32; 3], u8) {
    if p0[2] >= 0.0 || p0[2] >= p1[2].max(p2[2]) {
        (p0, p1, p2, 0)
    } else if p1[2] >= p2[2] {
        (p1, p2, p0, 1)
    } else {
        (p2, p0, p1, 2)
    }
}

#[inline(always)]
fn rotate_rgb(c0: [f32; 3], c1: [f32; 3], c2: [f32; 3], rot: u8) -> [[f32; 3]; 3] {
    match rot {
        0 => [c0, c1, c2],
        1 => [c1, c2, c0],
        _ => [c2, c0, c1],
    }
}

struct TriBasis {
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    sign: f32,
    inv_area_s: f32,
    e1_dx: f32,
    e1_dy: f32,
    e2_dx: f32,
    e2_dy: f32,
    w1_row: f32,
    w2_row: f32,
    dz_dx: f32,
    dz_dy: f32,
    z_row: f32,
}

impl TriBasis {
    #[expect(
        clippy::too_many_arguments,
        reason = "triangle setup takes three projected vertices, signed/abs area, and screen bounds"
    )]
    #[inline(always)]
    fn new(
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        area: f32,
        abs_area: f32,
        x0: i32,
        x1: i32,
        y0: i32,
        y1: i32,
    ) -> Self {
        let sign = area.signum();
        let inv_area_s = 1.0 / abs_area;
        let e1_dx = (p2[1] - p0[1]) * sign;
        let e1_dy = (p0[0] - p2[0]) * sign;
        let e2_dx = (p0[1] - p1[1]) * sign;
        let e2_dy = (p1[0] - p0[0]) * sign;
        let dz_dw1 = (p1[2] - p0[2]) * inv_area_s;
        let dz_dw2 = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_dw1 + e2_dx * dz_dw2;
        let dz_dy = e1_dy * dz_dw1 + e2_dy * dz_dw2;
        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let z_row = p0[2] + w1_row * dz_dw1 + w2_row * dz_dw2;
        Self {
            x0,
            x1,
            y0,
            y1,
            sign,
            inv_area_s,
            e1_dx,
            e1_dy,
            e2_dx,
            e2_dy,
            w1_row,
            w2_row,
            dz_dx,
            dz_dy,
            z_row,
        }
    }
}

struct GouraudColor {
    dr_dx: f32,
    dg_dx: f32,
    db_dx: f32,
    dr_dx4: F32x4,
    dg_dx4: F32x4,
    db_dx4: F32x4,
    dr_dy: f32,
    dg_dy: f32,
    db_dy: f32,
    r_row: f32,
    g_row: f32,
    b_row: f32,
    row_y: i32,
}

impl GouraudColor {
    #[inline]
    fn init(b: &TriBasis, [c0, c1, c2]: [[f32; 3]; 3], y: i32) -> Self {
        let dr_dw1 = (c1[0] - c0[0]) * b.inv_area_s;
        let dr_dw2 = (c2[0] - c0[0]) * b.inv_area_s;
        let dr_dx = b.e1_dx * dr_dw1 + b.e2_dx * dr_dw2;
        let dr_dy = b.e1_dy * dr_dw1 + b.e2_dy * dr_dw2;

        let dg_dw1 = (c1[1] - c0[1]) * b.inv_area_s;
        let dg_dw2 = (c2[1] - c0[1]) * b.inv_area_s;
        let dg_dx = b.e1_dx * dg_dw1 + b.e2_dx * dg_dw2;
        let dg_dy = b.e1_dy * dg_dw1 + b.e2_dy * dg_dw2;

        let db_dw1 = (c1[2] - c0[2]) * b.inv_area_s;
        let db_dw2 = (c2[2] - c0[2]) * b.inv_area_s;
        let db_dx = b.e1_dx * db_dw1 + b.e2_dx * db_dw2;
        let db_dy = b.e1_dy * db_dw1 + b.e2_dy * db_dw2;

        let mut r_row = c0[0] + b.w1_row * dr_dw1 + b.w2_row * dr_dw2;
        let mut g_row = c0[1] + b.w1_row * dg_dw1 + b.w2_row * dg_dw2;
        let mut b_row = c0[2] + b.w1_row * db_dw1 + b.w2_row * db_dw2;
        for _ in b.y0..y {
            r_row += dr_dy;
            g_row += dg_dy;
            b_row += db_dy;
        }
        Self {
            dr_dx,
            dg_dx,
            db_dx,
            dr_dx4: F32x4::splat(dr_dx * 4.0),
            dg_dx4: F32x4::splat(dg_dx * 4.0),
            db_dx4: F32x4::splat(db_dx * 4.0),
            dr_dy,
            dg_dy,
            db_dy,
            r_row,
            g_row,
            b_row,
            row_y: y,
        }
    }

    #[inline(always)]
    fn advance_to(&mut self, y: i32) {
        while self.row_y < y {
            self.r_row += self.dr_dy;
            self.g_row += self.dg_dy;
            self.b_row += self.db_dy;
            self.row_y += 1;
        }
    }
}

#[inline(always)]
fn advance_z_row(mut z_row: f32, dz_dy: f32, from_y: i32, to_y: i32) -> f32 {
    for _ in from_y..to_y {
        z_row += dz_dy;
    }
    z_row
}

#[inline(always)]
fn tri_anchor_min(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    vp: (i32, i32, i32, i32),
) -> (i32, i32) {
    let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
    (min_x.max(vp.0), min_y.max(vp.1))
}

#[inline(always)]
fn clip_tri_bbox(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    vp: (i32, i32, i32, i32),
) -> Option<(i32, i32, i32, i32)> {
    let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
    let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
    let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;
    let x0 = min_x.max(vp.0);
    let x1 = max_x.min(vp.2 - 1);
    let y0 = min_y.max(vp.1);
    let y1 = max_y.min(vp.3 - 1);
    (x0 <= x1 && y0 <= y1).then_some((x0, x1, y0, y1))
}

#[inline(always)]
fn init_flat_color(
    color: &mut Option<([u8; 3], [u8; 12])>,
    shade: &mut impl FnMut() -> [u8; 3],
) -> ([u8; 3], [u8; 12]) {
    *color.get_or_insert_with(|| {
        let c = shade();
        (c, [c[0], c[1], c[2], c[0], c[1], c[2], c[0], c[1], c[2], c[0], c[1], c[2]])
    })
}

#[inline(always)]
fn write_flat_chunk4_lit(
    z4: &mut [f32],
    rgb12: &mut [u8],
    zv: F32x4,
    zc: F32x4,
    pass: crate::simd::Mask32x4,
    c: [u8; 3],
    c4: [u8; 12],
) {
    let mask = pass.lane_mask();
    if mask.is_empty() {
        return;
    }
    if mask.is_all() {
        zv.store_slice(z4);
        rgb12.copy_from_slice(&c4);
    } else {
        F32x4::select(pass, zv, zc).store_slice(z4);
        for lane in 0..4 {
            if mask.lane(lane) {
                let o = lane * 3;
                rgb12[o] = c[0];
                rgb12[o + 1] = c[1];
                rgb12[o + 2] = c[2];
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot flat scanline span writer once triangle color is materialized"
)]
#[inline(always)]
fn write_flat_span_lit(
    z_span: &mut [f32],
    rgb_span: &mut [u8],
    s0: usize,
    z_row: f32,
    dz_dx: f32,
    dz_dx4: F32x4,
    c: [u8; 3],
    c4: [u8; 12],
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let mut z_v = F32x4::step_from(z_row + (s0 as f32) * dz_dx, dz_dx);
        let mut z_iter8 = z_span.chunks_exact_mut(8);
        let mut bi = 0usize;
        for z8 in &mut z_iter8 {
            let zc0 = F32x4::load_slice(&z8[..4]);
            let zc1 = F32x4::load_slice(&z8[4..]);
            let z_v1 = z_v + dz_dx4;
            let p0 = z_v.lt(zc0);
            let p1 = z_v1.lt(zc1);
            if p0.or(p1).any() {
                let rgb24 = &mut rgb_span[bi * 24..bi * 24 + 24];
                let (z_lo, z_hi) = z8.split_at_mut(4);
                let (rgb_lo, rgb_hi) = rgb24.split_at_mut(12);
                write_flat_chunk4_lit(z_lo, rgb_lo, z_v, zc0, p0, c, c4);
                write_flat_chunk4_lit(z_hi, rgb_hi, z_v1, zc1, p1, c, c4);
            }
            z_v = z_v1 + dz_dx4;
            bi += 1;
        }
        let z_rem = z_iter8.into_remainder();
        if z_rem.len() >= 4 {
            let z4 = &mut z_rem[..4];
            let zcur = F32x4::load_slice(z4);
            let pass = z_v.lt(zcur);
            if pass.any() {
                let off = bi * 24;
                write_flat_chunk4_lit(z4, &mut rgb_span[off..off + 12], z_v, zcur, pass, c, c4);
            }
        }
    }
    let tail = chunks * 4;
    if tail < span_len {
        let tf = (s0 + tail) as f32;
        let mut z = z_row + tf * dz_dx;
        for (zslot, px) in z_span[tail..]
            .iter_mut()
            .zip(rgb_span[tail * 3..].chunks_exact_mut(3))
        {
            if z < *zslot {
                *zslot = z;
                px[0] = c[0];
                px[1] = c[1];
                px[2] = c[2];
            }
            z += dz_dx;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot flat scanline span writer with lazy color materialization"
)]
#[inline]
fn write_flat_span_probe(
    z_span: &mut [f32],
    rgb_span: &mut [u8],
    s0: usize,
    z_row: f32,
    dz_dx: f32,
    dz_dx4: F32x4,
    color: &mut Option<([u8; 3], [u8; 12])>,
    mut shade: impl FnMut() -> [u8; 3],
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let mut z_v = F32x4::step_from(z_row + (s0 as f32) * dz_dx, dz_dx);
        let pairs = chunks / 2;
        let mut hit_off = None;
        for bi in 0..pairs {
            let off = bi * 8;
            let zc0 = F32x4::load_slice(&z_span[off..off + 4]);
            let zc1 = F32x4::load_slice(&z_span[off + 4..off + 8]);
            let z_v1 = z_v + dz_dx4;
            if z_v.lt(zc0).or(z_v1.lt(zc1)).any() {
                hit_off = Some((off, z_v));
                break;
            }
            z_v = z_v1 + dz_dx4;
        }
        if hit_off.is_none() && (chunks & 1) != 0 {
            let off = pairs * 8;
            let zcur = F32x4::load_slice(&z_span[off..off + 4]);
            if z_v.lt(zcur).any() {
                hit_off = Some((off, z_v));
            }
        }
        if let Some((off, mut z_v)) = hit_off {
            let (c, c4) = init_flat_color(color, &mut || shade());
            for (z4, rgb12) in z_span[off..]
                .chunks_exact_mut(4)
                .zip(rgb_span[off * 3..].chunks_exact_mut(12))
            {
                let zcur = F32x4::load_slice(z4);
                let pass = z_v.lt(zcur);
                write_flat_chunk4_lit(z4, rgb12, z_v, zcur, pass, c, c4);
                z_v = z_v + dz_dx4;
            }
            let tail = chunks * 4;
            if tail < span_len {
                let tf = (s0 + tail) as f32;
                let mut z = z_row + tf * dz_dx;
                for (zslot, px) in z_span[tail..]
                    .iter_mut()
                    .zip(rgb_span[tail * 3..].chunks_exact_mut(3))
                {
                    if z < *zslot {
                        *zslot = z;
                        px[0] = c[0];
                        px[1] = c[1];
                        px[2] = c[2];
                    }
                    z += dz_dx;
                }
            }
            return;
        }
    }
    let tail = chunks * 4;
    if tail < span_len {
        let tf = (s0 + tail) as f32;
        let mut z = z_row + tf * dz_dx;
        for (zslot, px) in z_span[tail..]
            .iter_mut()
            .zip(rgb_span[tail * 3..].chunks_exact_mut(3))
        {
            if z < *zslot {
                *zslot = z;
                let (c, _) = init_flat_color(color, &mut || shade());
                px[0] = c[0];
                px[1] = c[1];
                px[2] = c[2];
            }
            z += dz_dx;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot register-resident Gouraud 4-pixel span writer"
)]
#[inline(always)]
fn write_gouraud_simd_lit(
    z_slice: &mut [f32],
    rgb_slice: &mut [u8],
    mut z_v: F32x4,
    mut r_v: F32x4,
    mut g_v: F32x4,
    mut b_v: F32x4,
    dz_dx4: F32x4,
    gc: &GouraudColor,
    zero4: F32x4,
    c255_4: F32x4,
) {
    for (z4, rgb12) in z_slice.chunks_exact_mut(4).zip(rgb_slice.chunks_exact_mut(12)) {
        let zcur = F32x4::load_slice(z4);
        let pass = z_v.lt(zcur);
        let mask = pass.lane_mask();
        if !mask.is_empty() {
            if mask.is_all() {
                z_v.store_slice(z4);
                F32x4::store_rgb4(r_v, g_v, b_v, zero4, c255_4, rgb12);
            } else {
                F32x4::select(pass, z_v, zcur).store_slice(z4);
                let packed = F32x4::pack_rgb4(r_v, g_v, b_v, zero4, c255_4);
                for lane in 0..4 {
                    if mask.lane(lane) {
                        let o = lane * 3;
                        rgb12[o] = packed[o];
                        rgb12[o + 1] = packed[o + 1];
                        rgb12[o + 2] = packed[o + 2];
                    }
                }
            }
        }
        z_v = z_v + dz_dx4;
        r_v = r_v + gc.dr_dx4;
        g_v = g_v + gc.dg_dx4;
        b_v = b_v + gc.db_dx4;
    }
}

#[inline(always)]
fn write_gouraud_tail_lit(
    z_tail: &mut [f32],
    rgb_tail: &mut [u8],
    tf: f32,
    z_row: f32,
    dz_dx: f32,
    gc: &GouraudColor,
) {
    let mut z = z_row + tf * dz_dx;
    let mut r = gc.r_row + tf * gc.dr_dx;
    let mut g = gc.g_row + tf * gc.dg_dx;
    let mut b = gc.b_row + tf * gc.db_dx;
    for (zslot, px) in z_tail.iter_mut().zip(rgb_tail.chunks_exact_mut(3)) {
        if z < *zslot {
            *zslot = z;
            px[0] = r.clamp(0.0, 255.0) as u8;
            px[1] = g.clamp(0.0, 255.0) as u8;
            px[2] = b.clamp(0.0, 255.0) as u8;
        }
        z += dz_dx;
        r += gc.dr_dx;
        g += gc.dg_dx;
        b += gc.db_dx;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot Gouraud scanline span writer once triangle color is materialized"
)]
#[inline(always)]
fn write_gouraud_span_lit(
    z_span: &mut [f32],
    rgb_span: &mut [u8],
    s0: usize,
    z_row: f32,
    dz_dx: f32,
    dz_dx4: F32x4,
    gc: &GouraudColor,
    zero4: F32x4,
    c255_4: F32x4,
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let dxf = s0 as f32;
        let z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
        let r_v = F32x4::step_from(gc.r_row + dxf * gc.dr_dx, gc.dr_dx);
        let g_v = F32x4::step_from(gc.g_row + dxf * gc.dg_dx, gc.dg_dx);
        let b_v = F32x4::step_from(gc.b_row + dxf * gc.db_dx, gc.db_dx);
        write_gouraud_simd_lit(z_span, rgb_span, z_v, r_v, g_v, b_v, dz_dx4, gc, zero4, c255_4);
    }
    let tail = chunks * 4;
    if tail < span_len {
        write_gouraud_tail_lit(
            &mut z_span[tail..],
            &mut rgb_span[tail * 3..],
            (s0 + tail) as f32,
            z_row,
            dz_dx,
            gc,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot Gouraud depth-only probe span writer transitioning to lit path on first hit"
)]
#[inline(always)]
fn write_gouraud_span_probe(
    z_span: &mut [f32],
    rgb_span: &mut [u8],
    y: i32,
    s0: usize,
    z_row: f32,
    basis: &TriBasis,
    dz_dx4: F32x4,
    zero4: F32x4,
    c255_4: F32x4,
    color: &mut Option<GouraudColor>,
    mut shade: impl FnMut() -> [[f32; 3]; 3],
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let dxf = s0 as f32;
        let mut z_v = F32x4::step_from(z_row + dxf * basis.dz_dx, basis.dz_dx);
        let pairs = chunks / 2;
        let mut hit = None;
        for bi in 0..pairs {
            let off = bi * 8;
            let zc0 = F32x4::load_slice(&z_span[off..off + 4]);
            let zc1 = F32x4::load_slice(&z_span[off + 4..off + 8]);
            let z_v1 = z_v + dz_dx4;
            if z_v.lt(zc0).or(z_v1.lt(zc1)).any() {
                hit = Some((bi * 2, z_v));
                break;
            }
            z_v = z_v1 + dz_dx4;
        }
        if hit.is_none() && (chunks & 1) != 0 {
            let off = pairs * 8;
            let zcur = F32x4::load_slice(&z_span[off..off + 4]);
            if z_v.lt(zcur).any() {
                hit = Some((pairs * 2, z_v));
            }
        }
        if let Some((ci, z_v)) = hit {
            let off = ci * 4;
            let gc = color.insert(GouraudColor::init(basis, shade(), y));
            let mut r_v = F32x4::step_from(gc.r_row + dxf * gc.dr_dx, gc.dr_dx);
            let mut g_v = F32x4::step_from(gc.g_row + dxf * gc.dg_dx, gc.dg_dx);
            let mut b_v = F32x4::step_from(gc.b_row + dxf * gc.db_dx, gc.db_dx);
            for _ in 0..ci {
                r_v = r_v + gc.dr_dx4;
                g_v = g_v + gc.dg_dx4;
                b_v = b_v + gc.db_dx4;
            }
            write_gouraud_simd_lit(
                &mut z_span[off..],
                &mut rgb_span[off * 3..],
                z_v,
                r_v,
                g_v,
                b_v,
                dz_dx4,
                gc,
                zero4,
                c255_4,
            );
            let tail = chunks * 4;
            if tail < span_len {
                write_gouraud_tail_lit(
                    &mut z_span[tail..],
                    &mut rgb_span[tail * 3..],
                    (s0 + tail) as f32,
                    z_row,
                    basis.dz_dx,
                    gc,
                );
            }
            return;
        }
    }
    let tail = chunks * 4;
    if tail < span_len {
        let tf = (s0 + tail) as f32;
        let mut z = z_row + tf * basis.dz_dx;
        let z_tail = &mut z_span[tail..];
        let rgb_tail = &mut rgb_span[tail * 3..];
        for i in 0..z_tail.len() {
            if z < z_tail[i] {
                let gc = color.insert(GouraudColor::init(basis, shade(), y));
                let mut r = gc.r_row + tf * gc.dr_dx;
                let mut g = gc.g_row + tf * gc.dg_dx;
                let mut b = gc.b_row + tf * gc.db_dx;
                for _ in 0..i {
                    r += gc.dr_dx;
                    g += gc.dg_dx;
                    b += gc.db_dx;
                }
                for (zslot, px) in z_tail[i..].iter_mut().zip(rgb_tail[i * 3..].chunks_exact_mut(3)) {
                    if z < *zslot {
                        *zslot = z;
                        px[0] = r.clamp(0.0, 255.0) as u8;
                        px[1] = g.clamp(0.0, 255.0) as u8;
                        px[2] = b.clamp(0.0, 255.0) as u8;
                    }
                    z += basis.dz_dx;
                    r += gc.dr_dx;
                    g += gc.dg_dx;
                    b += gc.db_dx;
                }
                return;
            }
            z += basis.dz_dx;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot register-resident alpha-blended 4-pixel span writer"
)]
#[inline(always)]
fn write_blend_simd_lit(
    z_slice: &[f32],
    rgb_slice: &mut [u8],
    mut alpha_slice: Option<&mut [u8]>,
    mut z_v: F32x4,
    mut r_v: F32x4,
    mut g_v: F32x4,
    mut b_v: F32x4,
    dz_dx4: F32x4,
    gc: &GouraudColor,
    zero4: F32x4,
    c255_4: F32x4,
    a: f32,
) {
    for (ci, (z4, rgb12)) in z_slice
        .chunks_exact(4)
        .zip(rgb_slice.chunks_exact_mut(12))
        .enumerate()
    {
        let zcur = F32x4::load_slice(z4);
        let mask = z_v.lt(zcur).lane_mask();
        if !mask.is_empty() {
            let ra = r_v.clamp(zero4, c255_4).to_array();
            let ga = g_v.clamp(zero4, c255_4).to_array();
            let ba = b_v.clamp(zero4, c255_4).to_array();
            for lane in 0..4 {
                if mask.lane(lane) {
                    let o = lane * 3;
                    let op = alpha_slice.as_deref_mut().map(|al| &mut al[ci * 4 + lane]);
                    blend_pixel(&mut rgb12[o..o + 3], op, [ra[lane], ga[lane], ba[lane]], a);
                }
            }
        }
        z_v = z_v + dz_dx4;
        r_v = r_v + gc.dr_dx4;
        g_v = g_v + gc.dg_dx4;
        b_v = b_v + gc.db_dx4;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot scalar alpha-blended span tail writer"
)]
#[inline(always)]
fn write_blend_tail_lit(
    z_tail: &[f32],
    rgb_tail: &mut [u8],
    mut alpha_tail: Option<&mut [u8]>,
    tf: f32,
    z_row: f32,
    dz_dx: f32,
    gc: &GouraudColor,
    a: f32,
) {
    let mut z = z_row + tf * dz_dx;
    let mut r = gc.r_row + tf * gc.dr_dx;
    let mut g = gc.g_row + tf * gc.dg_dx;
    let mut b = gc.b_row + tf * gc.db_dx;
    for (i, (&zcur, px)) in z_tail.iter().zip(rgb_tail.chunks_exact_mut(3)).enumerate() {
        if z < zcur {
            let op = alpha_tail.as_deref_mut().map(|al| &mut al[i]);
            blend_pixel(px, op, [r.clamp(0.0, 255.0), g.clamp(0.0, 255.0), b.clamp(0.0, 255.0)], a);
        }
        z += dz_dx;
        r += gc.dr_dx;
        g += gc.dg_dx;
        b += gc.db_dx;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot alpha-blended scanline span writer once triangle color is materialized"
)]
#[inline(always)]
fn write_blend_span_lit(
    z_span: &[f32],
    rgb_span: &mut [u8],
    mut alpha_span: Option<&mut [u8]>,
    s0: usize,
    z_row: f32,
    dz_dx: f32,
    dz_dx4: F32x4,
    gc: &GouraudColor,
    zero4: F32x4,
    c255_4: F32x4,
    a: f32,
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let dxf = s0 as f32;
        let z_v = F32x4::step_from(z_row + dxf * dz_dx, dz_dx);
        let r_v = F32x4::step_from(gc.r_row + dxf * gc.dr_dx, gc.dr_dx);
        let g_v = F32x4::step_from(gc.g_row + dxf * gc.dg_dx, gc.dg_dx);
        let b_v = F32x4::step_from(gc.b_row + dxf * gc.db_dx, gc.db_dx);
        write_blend_simd_lit(
            z_span,
            rgb_span,
            alpha_span.as_deref_mut(),
            z_v,
            r_v,
            g_v,
            b_v,
            dz_dx4,
            gc,
            zero4,
            c255_4,
            a,
        );
    }
    let tail = chunks * 4;
    if tail < span_len {
        write_blend_tail_lit(
            &z_span[tail..],
            &mut rgb_span[tail * 3..],
            alpha_span.map(|al| &mut al[tail..]),
            (s0 + tail) as f32,
            z_row,
            dz_dx,
            gc,
            a,
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot alpha-blended depth-only probe span writer transitioning to lit path on first hit"
)]
#[inline(always)]
fn write_blend_span_probe(
    z_span: &[f32],
    rgb_span: &mut [u8],
    mut alpha_span: Option<&mut [u8]>,
    y: i32,
    s0: usize,
    z_row: f32,
    basis: &TriBasis,
    dz_dx4: F32x4,
    zero4: F32x4,
    c255_4: F32x4,
    a: f32,
    color: &mut Option<GouraudColor>,
    mut shade: impl FnMut() -> [[f32; 3]; 3],
) {
    let span_len = z_span.len();
    let chunks = span_len / 4;
    if chunks > 0 {
        let dxf = s0 as f32;
        let mut z_v = F32x4::step_from(z_row + dxf * basis.dz_dx, basis.dz_dx);
        for ci in 0..chunks {
            let off = ci * 4;
            let zcur = F32x4::load_slice(&z_span[off..off + 4]);
            if z_v.lt(zcur).any() {
                let gc = color.insert(GouraudColor::init(basis, shade(), y));
                let mut r_v = F32x4::step_from(gc.r_row + dxf * gc.dr_dx, gc.dr_dx);
                let mut g_v = F32x4::step_from(gc.g_row + dxf * gc.dg_dx, gc.dg_dx);
                let mut b_v = F32x4::step_from(gc.b_row + dxf * gc.db_dx, gc.db_dx);
                for _ in 0..ci {
                    r_v = r_v + gc.dr_dx4;
                    g_v = g_v + gc.dg_dx4;
                    b_v = b_v + gc.db_dx4;
                }
                write_blend_simd_lit(
                    &z_span[off..],
                    &mut rgb_span[off * 3..],
                    alpha_span.as_deref_mut().map(|al| &mut al[off..]),
                    z_v,
                    r_v,
                    g_v,
                    b_v,
                    dz_dx4,
                    gc,
                    zero4,
                    c255_4,
                    a,
                );
                let tail = chunks * 4;
                if tail < span_len {
                    write_blend_tail_lit(
                        &z_span[tail..],
                        &mut rgb_span[tail * 3..],
                        alpha_span.map(|al| &mut al[tail..]),
                        (s0 + tail) as f32,
                        z_row,
                        basis.dz_dx,
                        gc,
                        a,
                    );
                }
                return;
            }
            z_v = z_v + dz_dx4;
        }
    }
    let tail = chunks * 4;
    if tail < span_len {
        let tf = (s0 + tail) as f32;
        let mut z = z_row + tf * basis.dz_dx;
        let z_tail = &z_span[tail..];
        let rgb_tail = &mut rgb_span[tail * 3..];
        for i in 0..z_tail.len() {
            if z < z_tail[i] {
                let gc = color.insert(GouraudColor::init(basis, shade(), y));
                let mut r = gc.r_row + tf * gc.dr_dx;
                let mut g = gc.g_row + tf * gc.dg_dx;
                let mut b = gc.b_row + tf * gc.db_dx;
                for _ in 0..i {
                    r += gc.dr_dx;
                    g += gc.dg_dx;
                    b += gc.db_dx;
                }
                for (j, (&zcur, px)) in z_tail[i..]
                    .iter()
                    .zip(rgb_tail[i * 3..].chunks_exact_mut(3))
                    .enumerate()
                {
                    if z < zcur {
                        let op = alpha_span.as_deref_mut().map(|al| &mut al[tail + i + j]);
                        blend_pixel(
                            px,
                            op,
                            [r.clamp(0.0, 255.0), g.clamp(0.0, 255.0), b.clamp(0.0, 255.0)],
                            a,
                        );
                    }
                    z += basis.dz_dx;
                    r += gc.dr_dx;
                    g += gc.dg_dx;
                    b += gc.db_dx;
                }
                return;
            }
            z += basis.dz_dx;
        }
    }
}

impl Framebuffer {
    #[cfg(test)]
    fn reset(&mut self, w: usize, h: usize) {
        self.bg_valid = false;
        self.zbuf_valid = false;
        self.alpha_valid = false;
        self.dirty_len = 0;
        self.dirty_overflow = false;
        self.dirty_quad_dividers = false;
        self.row_bounds_valid = false;
        self.reset_for_frame(w, h, true, false, false);
    }

    #[inline(always)]
    fn studio_bg_rgb(y: usize, inv_h: f32) -> (u8, u8, u8) {
        let t = y as f32 * inv_h;
        (
            (246.0 - 12.0 * t) as u8,
            (248.0 - 11.0 * t) as u8,
            (252.0 - 8.0 * t) as u8,
        )
    }

    #[inline(always)]
    fn fill_rgb_span(span: &mut [u8], r: u8, g: u8, b: u8) {
        crate::simd::fill_rgb_span(span, r, g, b);
    }

    #[inline(always)]
    fn record_dirty(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let ux0 = x0.max(0) as usize;
        let uy0 = y0.max(0) as usize;
        let ux1 = (x1.max(0) as usize).min(self.w);
        let uy1 = (y1.max(0) as usize).min(self.h);
        if ux0 < ux1 && uy0 < uy1 {
            let idx = usize::from(self.dirty_len);
            if idx < MAX_DIRTY_RECTS {
                self.dirty_rects[idx] = (ux0 as u32, uy0 as u32, ux1 as u32, uy1 as u32);
                self.dirty_len += 1;
            } else {
                self.dirty_overflow = true;
            }
        }
    }

    #[inline(always)]
    fn mark_row_span(&mut self, y: usize, x0: usize, x1: usize) {
        if self.row_bounds_valid && y < self.row_bounds.len() && x0 < x1 {
            let b = &mut self.row_bounds[y];
            if !self.row_bounds_quad {
                b.lx0 = b.lx0.min(x0 as u16);
                b.lx1 = b.lx1.max(x1 as u16);
            } else {
                let hx = self.w / 2;
                if x0 < hx {
                    b.lx0 = b.lx0.min(x0 as u16);
                    b.lx1 = b.lx1.max(x1.min(hx) as u16);
                }
                if x1 > hx {
                    b.rx0 = b.rx0.min(x0.max(hx) as u16);
                    b.rx1 = b.rx1.max(x1 as u16);
                }
            }
        }
    }

    #[inline(always)]
    fn mark_row_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        if !self.row_bounds_valid {
            return;
        }
        let ux0 = x0.max(0) as usize;
        let uy0 = y0.max(0) as usize;
        let ux1 = (x1.max(0) as usize).min(self.w);
        let uy1 = (y1.max(0) as usize).min(self.h);
        if ux0 < ux1 && uy0 < uy1 {
            if !self.row_bounds_quad {
                let bx0 = ux0 as u16;
                let bx1 = ux1 as u16;
                for b in &mut self.row_bounds[uy0..uy1] {
                    b.lx0 = b.lx0.min(bx0);
                    b.lx1 = b.lx1.max(bx1);
                }
            } else {
                let hx = self.w / 2;
                if ux0 < hx {
                    let lx0 = ux0 as u16;
                    let lx1 = ux1.min(hx) as u16;
                    for b in &mut self.row_bounds[uy0..uy1] {
                        b.lx0 = b.lx0.min(lx0);
                        b.lx1 = b.lx1.max(lx1);
                    }
                }
                if ux1 > hx {
                    let rx0 = ux0.max(hx) as u16;
                    let rx1 = ux1 as u16;
                    for b in &mut self.row_bounds[uy0..uy1] {
                        b.rx0 = b.rx0.min(rx0);
                        b.rx1 = b.rx1.max(rx1);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn row_dirty_span(&self, y: usize) -> Option<(usize, usize)> {
        if self.row_bounds_valid {
            return self.row_bounds[y].union_span();
        }
        let yu = y as u32;
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &(x0, y0, x1, y1) in &self.dirty_rects[..usize::from(self.dirty_len)] {
            if yu >= y0 && yu < y1 {
                lo = lo.min(x0 as usize);
                hi = hi.max(x1 as usize);
            }
        }
        (lo < hi).then_some((lo, hi))
    }

    /// Reset the pooled framebuffer for a new frame, clearing only previously touched
    /// dirty scanlines/rectangles when dimensions match and the dirty area is at most 75%.
    /// Returns `true` when `alpha` is already zeroed outside the upcoming dirty rects.
    #[inline(never)]
    fn reset_for_frame(
        &mut self,
        w: usize,
        h: usize,
        need_rgb: bool,
        need_alpha: bool,
        full_vp_coverage: bool,
    ) -> bool {
        self.reset_for_frame_bg(w, h, 0, h, need_rgb, need_alpha, full_vp_coverage)
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper extending reset_for_frame with full-frame background gradient coords"
    )]
    fn reset_for_frame_bg(
        &mut self,
        w: usize,
        h: usize,
        bg_y_offset: usize,
        bg_full_h: usize,
        need_rgb: bool,
        need_alpha: bool,
        full_vp_coverage: bool,
    ) -> bool {
        let rgb_len = w * h * 3;
        let z_len = w * h;
        let same_dim =
            self.w == w && self.h == h && self.rgb.len() == rgb_len && self.zbuf.len() == z_len;
        let same_bg =
            self.bg_valid && self.bg_y_offset == bg_y_offset && self.bg_full_h == bg_full_h;
        let dirty_count = usize::from(self.dirty_len);
        let use_row_bounds = same_dim && self.row_bounds_valid && self.row_bounds.len() == h;
        let mut dirty_area = 0usize;
        if use_row_bounds {
            for &b in &self.row_bounds {
                if b.lx0 < b.lx1 {
                    dirty_area += usize::from(b.lx1 - b.lx0);
                }
                if b.rx0 < b.rx1 {
                    dirty_area += usize::from(b.rx1 - b.rx0);
                }
            }
        } else if same_dim && !self.dirty_overflow {
            for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                dirty_area += (x1 - x0) as usize * (y1 - y0) as usize;
            }
        }
        let min_dirty_pixels = if need_rgb { 262_144 } else { 65_536 };
        let use_dirty = same_dim
            && (use_row_bounds || !self.dirty_overflow)
            && z_len >= min_dirty_pixels
            && dirty_area * 4 <= z_len * 3;
        let inv_h = 1.0f32 / (bg_full_h.max(1) as f32);

        self.w = w;
        self.h = h;
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }
        if self.zbuf.len() != z_len {
            self.zbuf.resize(z_len, 2.0);
        }

        let mut alpha_dirty_ready = false;

        if use_dirty && use_row_bounds && self.zbuf_valid && need_rgb && same_bg && !need_alpha {
            // Fused per-scanline tight dirty clear for opaque RGB/JPEG frames (both panel slots).
            for (y, b) in self.row_bounds.iter_mut().enumerate() {
                if !b.is_empty() {
                    let (r, g, b_col) = Self::studio_bg_rgb(y + bg_y_offset, inv_h);
                    let row_px = y * w;
                    if b.lx0 < b.lx1 {
                        let (x0, x1) = (usize::from(b.lx0), usize::from(b.lx1));
                        Self::fill_rgb_span(
                            &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                            r,
                            g,
                            b_col,
                        );
                        self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                    }
                    if b.rx0 < b.rx1 {
                        let (x0, x1) = (usize::from(b.rx0), usize::from(b.rx1));
                        Self::fill_rgb_span(
                            &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                            r,
                            g,
                            b_col,
                        );
                        self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                    }
                    *b = RowSpan::EMPTY;
                }
            }
            if self.dirty_quad_dividers {
                self.restore_bg_dividers(w, h, inv_h);
            }
            self.alpha.clear();
            self.alpha_valid = false;
        } else if use_dirty
            && use_row_bounds
            && self.zbuf_valid
            && !need_rgb
            && need_alpha
            && self.alpha_valid
            && self.alpha.len() == z_len
        {
            // Fused per-scanline tight dirty clear for transparent PNG frames (both panel slots).
            for (y, b) in self.row_bounds.iter_mut().enumerate() {
                if !b.is_empty() {
                    let row_px = y * w;
                    if b.lx0 < b.lx1 {
                        let (x0, x1) = (usize::from(b.lx0), usize::from(b.lx1));
                        self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                        self.alpha[row_px + x0..row_px + x1].fill(0);
                    }
                    if b.rx0 < b.rx1 {
                        let (x0, x1) = (usize::from(b.rx0), usize::from(b.rx1));
                        self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                        self.alpha[row_px + x0..row_px + x1].fill(0);
                    }
                    *b = RowSpan::EMPTY;
                }
            }
            if self.dirty_quad_dividers {
                self.clear_alpha_dividers(w, h);
            }
            self.bg_valid = false;
            alpha_dirty_ready = true;
        } else if use_dirty && self.zbuf_valid && need_rgb && same_bg && !need_alpha {
            // Fused dirty-rect clear for opaque RGB/JPEG frames (1 row pass over rgb + zbuf).
            for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                for y in y0..y1 {
                    let (r, g, b) = Self::studio_bg_rgb(y + bg_y_offset, inv_h);
                    let row_px = y * w;
                    let start = (row_px + x0) * 3;
                    let end = (row_px + x1) * 3;
                    Self::fill_rgb_span(&mut self.rgb[start..end], r, g, b);
                    self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                }
            }
            if self.dirty_quad_dividers {
                self.restore_bg_dividers(w, h, inv_h);
            }
            self.alpha.clear();
            self.alpha_valid = false;
            self.reset_row_bounds(w, h);
        } else if use_dirty
            && self.zbuf_valid
            && !need_rgb
            && need_alpha
            && self.alpha_valid
            && self.alpha.len() == z_len
        {
            // Fused dirty-rect clear for transparent PNG frames (1 row pass over zbuf + alpha).
            for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                for y in y0..y1 {
                    let row_px = y * w;
                    self.zbuf[row_px + x0..row_px + x1].fill(2.0);
                    self.alpha[row_px + x0..row_px + x1].fill(0);
                }
            }
            if self.dirty_quad_dividers {
                self.clear_alpha_dividers(w, h);
            }
            self.bg_valid = false;
            alpha_dirty_ready = true;
            self.reset_row_bounds(w, h);
        } else {
            if need_rgb {
                if use_dirty && same_bg {
                    if use_row_bounds {
                        for (y, &b) in self.row_bounds.iter().enumerate() {
                            if !b.is_empty() {
                                let (r, g, b_col) = Self::studio_bg_rgb(y + bg_y_offset, inv_h);
                                let row_px = y * w;
                                if b.lx0 < b.lx1 {
                                    let (x0, x1) = (usize::from(b.lx0), usize::from(b.lx1));
                                    Self::fill_rgb_span(
                                        &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                                        r,
                                        g,
                                        b_col,
                                    );
                                }
                                if b.rx0 < b.rx1 {
                                    let (x0, x1) = (usize::from(b.rx0), usize::from(b.rx1));
                                    Self::fill_rgb_span(
                                        &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                                        r,
                                        g,
                                        b_col,
                                    );
                                }
                            }
                        }
                    } else {
                        for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                            let (x0, y0, x1, y1) =
                                (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                            for y in y0..y1 {
                                let (r, g, b) = Self::studio_bg_rgb(y + bg_y_offset, inv_h);
                                let start = (y * w + x0) * 3;
                                let end = (y * w + x1) * 3;
                                Self::fill_rgb_span(&mut self.rgb[start..end], r, g, b);
                            }
                        }
                    }
                    if self.dirty_quad_dividers {
                        self.restore_bg_dividers(w, h, inv_h);
                    }
                } else {
                    for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
                        let (r, g, b) = Self::studio_bg_rgb(y + bg_y_offset, inv_h);
                        Self::fill_rgb_span(row, r, g, b);
                    }
                    self.bg_valid = true;
                    self.bg_y_offset = bg_y_offset;
                    self.bg_full_h = bg_full_h;
                }
            } else {
                self.bg_valid = false;
            }

            // Depth spans [-1, 0] in perspective and [0, 1] otherwise. Keep 2 as the SSAO sentinel.
            if use_dirty && self.zbuf_valid {
                if use_row_bounds {
                    for (y, &b) in self.row_bounds.iter().enumerate() {
                        let row_px = y * w;
                        if b.lx0 < b.lx1 {
                            self.zbuf[row_px + usize::from(b.lx0)..row_px + usize::from(b.lx1)]
                                .fill(2.0);
                        }
                        if b.rx0 < b.rx1 {
                            self.zbuf[row_px + usize::from(b.rx0)..row_px + usize::from(b.rx1)]
                                .fill(2.0);
                        }
                    }
                } else {
                    for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                        let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                        for y in y0..y1 {
                            let start = y * w + x0;
                            self.zbuf[start..start + (x1 - x0)].fill(2.0);
                        }
                    }
                }
            } else {
                self.zbuf.fill(2.0);
                self.zbuf_valid = true;
            }

            if need_alpha {
                if use_dirty && self.alpha_valid && self.alpha.len() == z_len {
                    if use_row_bounds {
                        for (y, &b) in self.row_bounds.iter().enumerate() {
                            let row_px = y * w;
                            if b.lx0 < b.lx1 {
                                self.alpha
                                    [row_px + usize::from(b.lx0)..row_px + usize::from(b.lx1)]
                                    .fill(0);
                            }
                            if b.rx0 < b.rx1 {
                                self.alpha
                                    [row_px + usize::from(b.rx0)..row_px + usize::from(b.rx1)]
                                    .fill(0);
                            }
                        }
                    } else {
                        for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                            let (x0, y0, x1, y1) =
                                (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                            for y in y0..y1 {
                                let start = y * w + x0;
                                self.alpha[start..start + (x1 - x0)].fill(0);
                            }
                        }
                    }
                    if self.dirty_quad_dividers {
                        self.clear_alpha_dividers(w, h);
                    }
                    alpha_dirty_ready = true;
                } else {
                    if self.alpha.len() != z_len {
                        self.alpha.resize(z_len, 0);
                        alpha_dirty_ready = true;
                    } else if !full_vp_coverage {
                        self.alpha.fill(0);
                        alpha_dirty_ready = true;
                    }
                    self.alpha_valid = true;
                }
            } else {
                self.alpha.clear();
                self.alpha_valid = false;
            }
            self.reset_row_bounds(w, h);
        }

        self.dirty_len = 0;
        self.dirty_overflow = false;
        self.dirty_quad_dividers = false;
        self.row_bounds_valid = w <= usize::from(u16::MAX);
        self.row_bounds_quad = false;
        self.tile_w = w.div_ceil(16);
        self.tile_h = h.div_ceil(16);
        self.write_epoch = 1;
        self.hiz_active = false;
        alpha_dirty_ready
    }

    #[inline(always)]
    fn reset_row_bounds(&mut self, w: usize, h: usize) {
        if w <= usize::from(u16::MAX) {
            if self.row_bounds.len() != h {
                self.row_bounds.resize(h, RowSpan::EMPTY);
            }
            self.row_bounds.fill(RowSpan::EMPTY);
        } else {
            self.row_bounds.clear();
        }
    }

    #[inline(always)]
    fn restore_bg_dividers(&mut self, w: usize, h: usize, inv_h: f32) {
        let hy = h / 2;
        if hy < h {
            let (r, g, b) = Self::studio_bg_rgb(hy, inv_h);
            Self::fill_rgb_span(&mut self.rgb[hy * w * 3..(hy + 1) * w * 3], r, g, b);
        }
        let hx = w / 2;
        if hx < w {
            for y in 0..h {
                let (r, g, b) = Self::studio_bg_rgb(y, inv_h);
                let idx = (y * w + hx) * 3;
                self.rgb[idx] = r;
                self.rgb[idx + 1] = g;
                self.rgb[idx + 2] = b;
            }
        }
    }

    #[inline(always)]
    fn clear_alpha_dividers(&mut self, w: usize, h: usize) {
        let hy = h / 2;
        if hy < h {
            self.alpha[hy * w..(hy + 1) * w].fill(0);
        }
        let hx = w / 2;
        if hx < w {
            for y in 0..h {
                self.alpha[y * w + hx] = 0;
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[inline(never)]
    fn reset_output_for_quad(&mut self, w: usize, h: usize, need_rgb: bool, need_alpha: bool) {
        let rgb_len = w * h * 3;
        let z_len = w * h;
        let same_dim = self.w == w && self.h == h && self.rgb.len() == rgb_len;
        let same_bg = self.bg_valid && self.bg_y_offset == 0 && self.bg_full_h == h;
        let dirty_count = usize::from(self.dirty_len);
        let use_row_bounds = same_dim && self.row_bounds_valid && self.row_bounds.len() == h;
        let mut dirty_area = 0usize;
        if use_row_bounds {
            for &b in &self.row_bounds {
                if b.lx0 < b.lx1 {
                    dirty_area += usize::from(b.lx1 - b.lx0);
                }
                if b.rx0 < b.rx1 {
                    dirty_area += usize::from(b.rx1 - b.rx0);
                }
            }
        } else if same_dim && !self.dirty_overflow {
            for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                dirty_area += (x1 - x0) as usize * (y1 - y0) as usize;
            }
        }
        let use_dirty = same_dim
            && (use_row_bounds || !self.dirty_overflow)
            && dirty_area * 4 <= z_len * 3;
        let inv_h = 1.0f32 / (h.max(1) as f32);

        self.w = w;
        self.h = h;
        self.zbuf_valid = false;
        #[cfg(test)]
        {
            if self.zbuf.len() != z_len {
                self.zbuf.resize(z_len, 2.0);
            }
            self.zbuf.fill(2.0);
            self.zbuf_valid = true;
        }
        if self.rgb.len() != rgb_len {
            self.rgb.resize(rgb_len, 0);
        }

        if need_rgb {
            if use_dirty && same_bg {
                if use_row_bounds {
                    for (y, &b) in self.row_bounds.iter().enumerate() {
                        if !b.is_empty() {
                            let (r, g, b_col) = Self::studio_bg_rgb(y, inv_h);
                            let row_px = y * w;
                            if b.lx0 < b.lx1 {
                                let (x0, x1) = (usize::from(b.lx0), usize::from(b.lx1));
                                Self::fill_rgb_span(
                                    &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                                    r,
                                    g,
                                    b_col,
                                );
                            }
                            if b.rx0 < b.rx1 {
                                let (x0, x1) = (usize::from(b.rx0), usize::from(b.rx1));
                                Self::fill_rgb_span(
                                    &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                                    r,
                                    g,
                                    b_col,
                                );
                            }
                        }
                    }
                } else {
                    for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                        let (x0, y0, x1, y1) =
                            (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                        for y in y0..y1 {
                            let (r, g, b_col) = Self::studio_bg_rgb(y, inv_h);
                            let row_px = y * w;
                            Self::fill_rgb_span(
                                &mut self.rgb[(row_px + x0) * 3..(row_px + x1) * 3],
                                r,
                                g,
                                b_col,
                            );
                        }
                    }
                }
                if self.dirty_quad_dividers {
                    self.restore_bg_dividers(w, h, inv_h);
                }
            } else {
                for (y, row) in self.rgb.chunks_exact_mut(w * 3).enumerate() {
                    let (r, g, b_col) = Self::studio_bg_rgb(y, inv_h);
                    Self::fill_rgb_span(row, r, g, b_col);
                }
                self.bg_valid = true;
                self.bg_y_offset = 0;
                self.bg_full_h = h;
            }
        } else {
            self.bg_valid = false;
        }

        if need_alpha {
            if use_dirty && self.alpha_valid && self.alpha.len() == z_len {
                if use_row_bounds {
                    for (y, &b) in self.row_bounds.iter().enumerate() {
                        let row_px = y * w;
                        if b.lx0 < b.lx1 {
                            self.alpha[row_px + usize::from(b.lx0)..row_px + usize::from(b.lx1)]
                                .fill(0);
                        }
                        if b.rx0 < b.rx1 {
                            self.alpha[row_px + usize::from(b.rx0)..row_px + usize::from(b.rx1)]
                                .fill(0);
                        }
                    }
                } else {
                    for &(x0, y0, x1, y1) in &self.dirty_rects[..dirty_count] {
                        let (x0, y0, x1, y1) =
                            (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
                        for y in y0..y1 {
                            self.alpha[y * w + x0..y * w + x1].fill(0);
                        }
                    }
                }
                if self.dirty_quad_dividers {
                    self.clear_alpha_dividers(w, h);
                }
            } else {
                if self.alpha.len() != z_len {
                    self.alpha.resize(z_len, 0);
                }
                self.alpha.fill(0);
                self.alpha_valid = true;
            }
        } else {
            self.alpha.clear();
            self.alpha_valid = false;
        }

        self.reset_row_bounds(w, h);
        self.dirty_len = 0;
        self.dirty_overflow = false;
        self.dirty_quad_dividers = false;
        self.row_bounds_valid = w <= usize::from(u16::MAX);
        self.row_bounds_quad = true;
    }

    #[inline(always)]
    fn bump_write_epoch(&mut self) {
        if self.hiz_active {
            self.write_epoch = self.write_epoch.wrapping_add(1).max(1);
        }
    }

    /// Sound lower bound on interpolated `z` across `[tx0..=tx1] x [ty0..=ty1]`.
    #[inline(always)]
    fn tri_safe_min_z(basis: &TriBasis, tx0: usize, tx1: usize, ty0: i32, ty1: i32, z_ty0: f32) -> f32 {
        let x0u = basis.x0 as usize;
        let dx0 = (tx0 - x0u) as f32;
        let dx1 = (tx1 - x0u) as f32;
        let zx = if basis.dz_dx >= 0.0 { dx0 * basis.dz_dx } else { dx1 * basis.dz_dx };
        let dy = (ty1 - ty0) as f32;
        let zy = if basis.dz_dy >= 0.0 { 0.0 } else { dy * basis.dz_dy };
        let min_z = z_ty0 + zx + zy;
        let span = (tx1 - tx0) as f32 * basis.dz_dx.abs() + dy * basis.dz_dy.abs();
        min_z - (min_z.abs() + span) * 1e-4 - 1e-5
    }

    /// True when every 16x16 tile overlapping `[tx0..=tx1] x [ty0..=ty1]` has
    /// `tile_zmax <= safe_min_z`, proving no pixel in the triangle can pass `z < zbuf`.
    #[inline(never)]
    fn hiz_occluded(&self, tx0: usize, tx1: usize, ty0: usize, ty1: usize, safe_min_z: f32) -> bool {
        let bx0 = tx0 >> 4;
        let bx1 = tx1 >> 4;
        let by0 = ty0 >> 4;
        let by1 = ty1 >> 4;
        for ty in by0..=by1 {
            let row = ty * self.tile_w;
            for tx in bx0..=bx1 {
                if safe_min_z < self.tile_zmax[row + tx] {
                    return false;
                }
            }
        }
        true
    }

    /// Lazily tighten `tile_zmax` for tiles overlapped by an occluded triangle.
    /// Since opaque depth only ever decreases, `tile_zmax` is always a sound upper bound.
    #[cold]
    #[inline(never)]
    fn hiz_refresh(&mut self, tx0: usize, tx1: usize, ty0: usize, ty1: usize) {
        if !self.hiz_active {
            let tiles = self.tile_w * self.tile_h;
            if self.tile_zmax.len() != tiles {
                self.tile_zmax.resize(tiles, 2.0);
                self.tile_epoch.resize(tiles, 0);
            }
            self.tile_zmax.fill(2.0);
            self.tile_epoch.fill(0);
            self.hiz_active = true;
        }
        let bx0 = tx0 >> 4;
        let bx1 = tx1 >> 4;
        let by0 = ty0 >> 4;
        let by1 = ty1 >> 4;
        let epoch = self.write_epoch;
        for ty in by0..=by1 {
            let row = ty * self.tile_w;
            let py0 = ty * 16;
            let py1 = (py0 + 16).min(self.h);
            for tx in bx0..=bx1 {
                let idx = row + tx;
                if self.tile_epoch[idx] == epoch {
                    continue;
                }
                let px0 = tx * 16;
                let px1 = (px0 + 16).min(self.w);
                let zmax = if px0 + 16 <= self.w {
                    let mut vmax = F32x4::splat(f32::NEG_INFINITY);
                    for y in py0..py1 {
                        let r = &self.zbuf[y * self.w + px0..y * self.w + px0 + 16];
                        let a = F32x4::load_slice(&r[0..4]).max(F32x4::load_slice(&r[4..8]));
                        let b = F32x4::load_slice(&r[8..12]).max(F32x4::load_slice(&r[12..16]));
                        vmax = vmax.max(a.max(b));
                    }
                    let a = vmax.to_array();
                    a[0].max(a[1]).max(a[2]).max(a[3])
                } else {
                    let mut m = f32::NEG_INFINITY;
                    for y in py0..py1 {
                        for &z in &self.zbuf[y * self.w + px0..y * self.w + px1] {
                            m = m.max(z);
                        }
                    }
                    m
                };
                self.tile_zmax[idx] = zmax;
                self.tile_epoch[idx] = epoch;
            }
        }
    }

    #[inline]
    fn set_px(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 {
            return;
        }
        let idx = (y as usize * self.w + x as usize) * 3;
        self.rgb[idx] = r;
        self.rgb[idx + 1] = g;
        self.rgb[idx + 2] = b;
        if !self.alpha.is_empty() {
            self.alpha[idx / 3] = 255;
        }
    }

    #[inline(never)]
    fn raster_tri_lazy(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        vp: (i32, i32, i32, i32),
        mut shade: impl FnMut() -> [u8; 3],
    ) {
        let (p0, p1, p2, _) = order_verts(p0, p1, p2);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }
        let snapped = match SnappedTri::snap(p0, p1, p2, vp) {
            Some(SnapResult::Screen(s)) => s,
            Some(SnapResult::Wide) => {
                let Some((x0, x1, y0, y1)) = clip_tri_bbox(p0, p1, p2, vp) else {
                    return;
                };
                let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, x1, y0, y1);
                self.raster_tri_wide(p0, p1, p2, &basis, shade());
                self.bump_write_epoch();
                return;
            }
            None => return,
        };
        let (ux0, ux1) = (snapped.tx0 as usize, snapped.tx1 as usize);
        let (uy0, uy1) = (snapped.ty0 as usize, snapped.ty1 as usize);
        let big = (ux1 - ux0 + 1) * (uy1 - uy0 + 1) >= 96;
        let (basis, z_ty0, plan, x0) = if big && self.hiz_active {
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, snapped.tx1 as i32, y0, snapped.ty1 as i32);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, snapped.ty0 as i32);
            if self.hiz_occluded(ux0, ux1, uy0, uy1, Self::tri_safe_min_z(&basis, ux0, ux1, snapped.ty0 as i32, snapped.ty1 as i32, z_ty0)) {
                return;
            }
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            (basis, z_ty0, plan, x0)
        } else {
            let ty0 = snapped.ty0 as i32;
            let tx1 = snapped.tx1 as i32;
            let ty1 = snapped.ty1 as i32;
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, tx1, y0, ty1);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, ty0);
            (basis, z_ty0, plan, x0)
        };
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = x0 as usize;
        let mut color: Option<([u8; 3], [u8; 12])> = None;

        match plan {
            ScreenPlan::SingleRow { y, sx0, sx1 } => {
                let row = y as usize * self.w;
                let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                if z_span.len() < 4 {
                    let mut z = z_ty0 + ((sx0 - x0u) as f32) * basis.dz_dx;
                    for (zslot, px) in z_span.iter_mut().zip(rgb_span.chunks_exact_mut(3)) {
                        if z < *zslot {
                            *zslot = z;
                            let (c, _) = init_flat_color(&mut color, &mut || shade());
                            px[0] = c[0];
                            px[1] = c[1];
                            px[2] = c[2];
                        }
                        z += basis.dz_dx;
                    }
                } else {
                    write_flat_span_probe(
                        z_span,
                        rgb_span,
                        sx0 - x0u,
                        z_ty0,
                        basis.dz_dx,
                        dz_dx4,
                        &mut color,
                        shade,
                    );
                }
                if color.is_some() {
                    self.bump_write_epoch();
                }
            }
            ScreenPlan::MultiRow { ty0, ty1, tx0, tx1, mut left, mut right, mut extra } => {
                let mut z_row = z_ty0;
                for y in ty0..=ty1 {
                    let mut lo = tx0.max(-left.q);
                    let mut hi = tx1.min(right.q);
                    if let Some((is_right, ref mut e)) = extra {
                        if is_right {
                            hi = hi.min(e.q);
                        } else {
                            lo = lo.max(-e.q);
                        }
                        e.step();
                    }
                    left.step();
                    right.step();
                    if lo <= hi {
                        let (sx0, sx1) = (lo as usize, hi as usize);
                        let row = y as usize * self.w;
                        let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                        let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                        if let Some((c, c4)) = color {
                            write_flat_span_lit(
                                z_span,
                                rgb_span,
                                sx0 - x0u,
                                z_row,
                                basis.dz_dx,
                                dz_dx4,
                                c,
                                c4,
                            );
                        } else {
                            write_flat_span_probe(
                                z_span,
                                rgb_span,
                                sx0 - x0u,
                                z_row,
                                basis.dz_dx,
                                dz_dx4,
                                &mut color,
                                &mut shade,
                            );
                        }
                    }
                    z_row += basis.dz_dy;
                }
                if color.is_some() {
                    self.bump_write_epoch();
                } else if big {
                    self.hiz_refresh(ux0, ux1, uy0, uy1);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn raster_tri_wide(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        basis: &TriBasis,
        c: [u8; 3],
    ) {
        let Some(mut coverage) = WideCoverage::new(p0, p1, p2, basis.y0) else {
            return;
        };
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = basis.x0 as usize;
        let mut z_row = basis.z_row;
        let c4 = [c[0], c[1], c[2], c[0], c[1], c[2], c[0], c[1], c[2], c[0], c[1], c[2]];
        for y in basis.y0..=basis.y1 {
            if let Some((sx0, sx1)) = coverage.next_span(basis.x0, basis.x1) {
                let row = y as usize * self.w;
                write_flat_span_lit(
                    &mut self.zbuf[row + sx0..=row + sx1],
                    &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3],
                    sx0 - x0u,
                    z_row,
                    basis.dz_dx,
                    dz_dx4,
                    c,
                    c4,
                );
            }
            z_row += basis.dz_dy;
        }
    }

    #[inline(never)]
    fn raster_tri_gouraud_lazy(
        &mut self,
        paint_frame: Option<&Frame>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        vp: (i32, i32, i32, i32),
        mut shade: impl FnMut(u8) -> [[f32; 3]; 3],
    ) {
        let (p0, p1, p2, rot) = order_verts(p0, p1, p2);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }
        let snapped = match SnappedTri::snap(p0, p1, p2, vp) {
            Some(SnapResult::Screen(s)) => s,
            Some(SnapResult::Wide) => {
                let Some((x0, x1, y0, y1)) = clip_tri_bbox(p0, p1, p2, vp) else {
                    return;
                };
                let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, x1, y0, y1);
                if let Some(frame) = paint_frame {
                    if p0[2] != p1[2] || p1[2] != p2[2] {
                        self.raster_tri_gouraud_perspective(frame, p0, p1, p2, shade(rot), &basis);
                        self.bump_write_epoch();
                        return;
                    }
                }
                self.raster_tri_gouraud_wide(p0, p1, p2, shade(rot), &basis);
                self.bump_write_epoch();
                return;
            }
            None => return,
        };
        let (ux0, ux1) = (snapped.tx0 as usize, snapped.tx1 as usize);
        let (uy0, uy1) = (snapped.ty0 as usize, snapped.ty1 as usize);
        let big = (ux1 - ux0 + 1) * (uy1 - uy0 + 1) >= 96;
        if let Some(frame) = paint_frame {
            if p0[2] != p1[2] || p1[2] != p2[2] {
                let Some((bx0, bx1, by0, by1)) = clip_tri_bbox(p0, p1, p2, vp) else {
                    return;
                };
                let basis = TriBasis::new(p0, p1, p2, area, abs_area, bx0, bx1, by0, by1);
                self.raster_tri_gouraud_perspective(frame, p0, p1, p2, shade(rot), &basis);
                self.bump_write_epoch();
                return;
            }
        }
        // Small-triangle division-free half-space path (`<= 6x6` pixel bbox): evaluates the exact
        // integer edge inequalities `limit(y) - x * dy >= 0` directly without `EdgeStepper`'s 6x
        // 64-bit integer divisions, skipping `TriBasis::new` entirely when no pixel center is hit.
        if ux1 - ux0 <= 5 && uy1 - uy0 <= 5 {
            let bw = ux1 - ux0 + 1;
            let ty0 = snapped.ty0 as i32;
            let ty1 = snapped.ty1 as i32;
            let tx0 = snapped.tx0;
            let py = snapped.ty0 * 16 + 8;
            let init_edge = |from: [i64; 2], to: [i64; 2]| -> (i64, i64, i64) {
                let dy = to[1] - from[1];
                if dy == 0 {
                    return (0, 0, 0);
                }
                let dx = to[0] - from[0];
                let k = dx * (py - from[1]) - dy * (8 - from[0]);
                let limit = (k - i64::from(dy < 0)) >> 4;
                (limit - tx0 * dy, -dy, dx)
            };
            let (mut e0_r, de0_x, de0_y) = init_edge(snapped.b, snapped.c);
            let (mut e1_r, de1_x, de1_y) = init_edge(snapped.c, snapped.a);
            let (mut e2_r, de2_x, de2_y) = init_edge(snapped.a, snapped.b);
            let mut y = ty0;
            let mut first_span = None;
            while y <= ty1 {
                let (mut e0, mut e1, mut e2) = (e0_r, e1_r, e2_r);
                let mut k_lo = usize::MAX;
                let mut k_hi = 0usize;
                for k in 0..bw {
                    if (e0 | e1 | e2) >= 0 {
                        if k_lo == usize::MAX {
                            k_lo = k;
                        }
                        k_hi = k;
                    }
                    e0 += de0_x;
                    e1 += de1_x;
                    e2 += de2_x;
                }
                if k_lo != usize::MAX {
                    first_span = Some((y, ux0 + k_lo, ux0 + k_hi));
                    break;
                }
                e0_r += de0_y;
                e1_r += de1_y;
                e2_r += de2_y;
                y += 1;
            }
            let Some((y_first, first_sx0, first_sx1)) = first_span else {
                return;
            };
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, snapped.tx1 as i32, y0, ty1);
            let mut z_row = advance_z_row(basis.z_row, basis.dz_dy, y0, ty0);
            for _ in ty0..y_first {
                z_row += basis.dz_dy;
            }
            let x0u = x0 as usize;
            let w = self.w;
            let mut row = y_first as usize * w;
            let mut color: Option<GouraudColor> = None;
            let mut cur_span = Some((first_sx0, first_sx1));
            let mut y_cur = y_first;
            let dz_dx = basis.dz_dx;
            // Phase 1 (Probe)
            loop {
                if let Some((sx0, sx1)) = cur_span {
                    let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                    let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                    if z_span.len() < 4 {
                        let tf = (sx0 - x0u) as f32;
                        let mut z = z_row + tf * dz_dx;
                        for i in 0..z_span.len() {
                            if z < z_span[i] {
                                let gc = color.insert(GouraudColor::init(&basis, shade(rot), y_cur));
                                let mut r = gc.r_row + tf * gc.dr_dx;
                                let mut g = gc.g_row + tf * gc.dg_dx;
                                let mut b = gc.b_row + tf * gc.db_dx;
                                for _ in 0..i {
                                    r += gc.dr_dx;
                                    g += gc.dg_dx;
                                    b += gc.db_dx;
                                }
                                for (zslot, px) in z_span[i..]
                                    .iter_mut()
                                    .zip(rgb_span[i * 3..].chunks_exact_mut(3))
                                {
                                    if z < *zslot {
                                        *zslot = z;
                                        px[0] = r.clamp(0.0, 255.0) as u8;
                                        px[1] = g.clamp(0.0, 255.0) as u8;
                                        px[2] = b.clamp(0.0, 255.0) as u8;
                                    }
                                    z += dz_dx;
                                    r += gc.dr_dx;
                                    g += gc.dg_dx;
                                    b += gc.db_dx;
                                }
                                break;
                            }
                            z += dz_dx;
                        }
                    } else {
                        let zero4 = F32x4::splat(0.0);
                        let c255_4 = F32x4::splat(255.0);
                        let dz_dx4 = F32x4::splat(dz_dx * 4.0);
                        let mut get_rgb = || shade(rot);
                        write_gouraud_span_probe(
                            z_span,
                            rgb_span,
                            y_cur,
                            sx0 - x0u,
                            z_row,
                            &basis,
                            dz_dx4,
                            zero4,
                            c255_4,
                            &mut color,
                            &mut get_rgb,
                        );
                    }
                }
                e0_r += de0_y;
                e1_r += de1_y;
                e2_r += de2_y;
                z_row += basis.dz_dy;
                row += w;
                y_cur += 1;
                if color.is_some() || y_cur > ty1 {
                    break;
                }
                let (mut e0, mut e1, mut e2) = (e0_r, e1_r, e2_r);
                let mut k_lo = usize::MAX;
                let mut k_hi = 0usize;
                for k in 0..bw {
                    if (e0 | e1 | e2) >= 0 {
                        if k_lo == usize::MAX {
                            k_lo = k;
                        }
                        k_hi = k;
                    }
                    e0 += de0_x;
                    e1 += de1_x;
                    e2 += de2_x;
                }
                cur_span = if k_lo != usize::MAX {
                    Some((ux0 + k_lo, ux0 + k_hi))
                } else {
                    None
                };
            }
            // Phase 2 (Lit)
            if let Some(mut gc) = color {
                if y_cur <= ty1 {
                    let zero4 = F32x4::splat(0.0);
                    let c255_4 = F32x4::splat(255.0);
                    let dz_dx4 = F32x4::splat(dz_dx * 4.0);
                    while y_cur <= ty1 {
                        gc.r_row += gc.dr_dy;
                        gc.g_row += gc.dg_dy;
                        gc.b_row += gc.db_dy;
                        let (mut e0, mut e1, mut e2) = (e0_r, e1_r, e2_r);
                        let mut k_lo = usize::MAX;
                        let mut k_hi = 0usize;
                        for k in 0..bw {
                            if (e0 | e1 | e2) >= 0 {
                                if k_lo == usize::MAX {
                                    k_lo = k;
                                }
                                k_hi = k;
                            }
                            e0 += de0_x;
                            e1 += de1_x;
                            e2 += de2_x;
                        }
                        if k_lo != usize::MAX {
                            let (sx0, sx1) = (ux0 + k_lo, ux0 + k_hi);
                            let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                            let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                            if z_span.len() < 4 {
                                write_gouraud_tail_lit(
                                    z_span,
                                    rgb_span,
                                    (sx0 - x0u) as f32,
                                    z_row,
                                    dz_dx,
                                    &gc,
                                );
                            } else {
                                write_gouraud_span_lit(
                                    z_span,
                                    rgb_span,
                                    sx0 - x0u,
                                    z_row,
                                    dz_dx,
                                    dz_dx4,
                                    &gc,
                                    zero4,
                                    c255_4,
                                );
                            }
                        }
                        e0_r += de0_y;
                        e1_r += de1_y;
                        e2_r += de2_y;
                        z_row += basis.dz_dy;
                        row += w;
                        y_cur += 1;
                    }
                }
                self.bump_write_epoch();
            }
            return;
        }
        let (basis, z_ty0, plan, x0) = if big && self.hiz_active {
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, snapped.tx1 as i32, y0, snapped.ty1 as i32);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, snapped.ty0 as i32);
            if self.hiz_occluded(ux0, ux1, uy0, uy1, Self::tri_safe_min_z(&basis, ux0, ux1, snapped.ty0 as i32, snapped.ty1 as i32, z_ty0)) {
                return;
            }
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            (basis, z_ty0, plan, x0)
        } else {
            let ty0 = snapped.ty0 as i32;
            let tx1 = snapped.tx1 as i32;
            let ty1 = snapped.ty1 as i32;
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, tx1, y0, ty1);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, ty0);
            (basis, z_ty0, plan, x0)
        };
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = x0 as usize;
        let mut color: Option<GouraudColor> = None;
        let mut get_rgb = || shade(rot);

        match plan {
            ScreenPlan::SingleRow { y, sx0, sx1 } => {
                let row = y as usize * self.w;
                let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                if z_span.len() < 4 {
                    let tf = (sx0 - x0u) as f32;
                    let mut z = z_ty0 + tf * basis.dz_dx;
                    for i in 0..z_span.len() {
                        if z < z_span[i] {
                            let gc = color.insert(GouraudColor::init(&basis, get_rgb(), y));
                            let mut r = gc.r_row + tf * gc.dr_dx;
                            let mut g = gc.g_row + tf * gc.dg_dx;
                            let mut b = gc.b_row + tf * gc.db_dx;
                            for _ in 0..i {
                                r += gc.dr_dx;
                                g += gc.dg_dx;
                                b += gc.db_dx;
                            }
                            for (zslot, px) in z_span[i..]
                                .iter_mut()
                                .zip(rgb_span[i * 3..].chunks_exact_mut(3))
                            {
                                if z < *zslot {
                                    *zslot = z;
                                    px[0] = r.clamp(0.0, 255.0) as u8;
                                    px[1] = g.clamp(0.0, 255.0) as u8;
                                    px[2] = b.clamp(0.0, 255.0) as u8;
                                }
                                z += basis.dz_dx;
                                r += gc.dr_dx;
                                g += gc.dg_dx;
                                b += gc.db_dx;
                            }
                            break;
                        }
                        z += basis.dz_dx;
                    }
                } else {
                    write_gouraud_span_probe(
                        z_span,
                        rgb_span,
                        y,
                        sx0 - x0u,
                        z_ty0,
                        &basis,
                        dz_dx4,
                        zero4,
                        c255_4,
                        &mut color,
                        &mut get_rgb,
                    );
                }
                if color.is_some() {
                    self.bump_write_epoch();
                }
            }
            ScreenPlan::MultiRow { ty0, ty1, tx0, tx1, mut left, mut right, mut extra } => {
                let mut z_row = z_ty0;
                let w = self.w;
                let mut row = ty0 as usize * w;
                let mut y = ty0;
                // Phase 1 (Probe): depth-test rows until the first pixel passes and materializes
                // `GouraudColor`, keeping the `Option` check and `shade` closure out of Phase 2.
                while y <= ty1 {
                    let mut lo = tx0.max(-left.q);
                    let mut hi = tx1.min(right.q);
                    if let Some((is_right, ref mut e)) = extra {
                        if is_right {
                            hi = hi.min(e.q);
                        } else {
                            lo = lo.max(-e.q);
                        }
                        e.step();
                    }
                    left.step();
                    right.step();
                    if lo <= hi {
                        let (sx0, sx1) = (lo as usize, hi as usize);
                        let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                        let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                        write_gouraud_span_probe(
                            z_span,
                            rgb_span,
                            y,
                            sx0 - x0u,
                            z_row,
                            &basis,
                            dz_dx4,
                            zero4,
                            c255_4,
                            &mut color,
                            &mut get_rgb,
                        );
                        if color.is_some() {
                            z_row += basis.dz_dy;
                            row += w;
                            y += 1;
                            break;
                        }
                    }
                    z_row += basis.dz_dy;
                    row += w;
                    y += 1;
                }
                // Phase 2 (Lit): once color is materialized, stream remaining rows branchlessly
                // with exact per-row `+ dr_dy` increments matching `GouraudColor::advance_to`.
                if let Some(mut gc) = color {
                    while y <= ty1 {
                        gc.r_row += gc.dr_dy;
                        gc.g_row += gc.dg_dy;
                        gc.b_row += gc.db_dy;
                        let mut lo = tx0.max(-left.q);
                        let mut hi = tx1.min(right.q);
                        if let Some((is_right, ref mut e)) = extra {
                            if is_right {
                                hi = hi.min(e.q);
                            } else {
                                lo = lo.max(-e.q);
                            }
                            e.step();
                        }
                        left.step();
                        right.step();
                        if lo <= hi {
                            let (sx0, sx1) = (lo as usize, hi as usize);
                            let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                            let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                            write_gouraud_span_lit(
                                z_span,
                                rgb_span,
                                sx0 - x0u,
                                z_row,
                                basis.dz_dx,
                                dz_dx4,
                                &gc,
                                zero4,
                                c255_4,
                            );
                        }
                        z_row += basis.dz_dy;
                        row += w;
                        y += 1;
                    }
                    self.bump_write_epoch();
                } else if big {
                    self.hiz_refresh(ux0, ux1, uy0, uy1);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn raster_tri_gouraud_wide(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        rgb: [[f32; 3]; 3],
        basis: &TriBasis,
    ) {
        let Some(mut coverage) = WideCoverage::new(p0, p1, p2, basis.y0) else {
            return;
        };
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = basis.x0 as usize;
        let mut z_row = basis.z_row;
        let mut gc = GouraudColor::init(basis, rgb, basis.y0);
        for y in basis.y0..=basis.y1 {
            if let Some((sx0, sx1)) = coverage.next_span(basis.x0, basis.x1) {
                gc.advance_to(y);
                let row = y as usize * self.w;
                write_gouraud_span_lit(
                    &mut self.zbuf[row + sx0..=row + sx1],
                    &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3],
                    sx0 - x0u,
                    z_row,
                    basis.dz_dx,
                    dz_dx4,
                    &gc,
                    zero4,
                    c255_4,
                );
            }
            z_row += basis.dz_dy;
        }
    }

    #[cold]
    #[inline(never)]
    fn raster_tri_gouraud_perspective(
        &mut self,
        frame: &Frame,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        rgb: [[f32; 3]; 3],
        basis: &TriBasis,
    ) {
        let Some(paint) = PerspectivePaint::new(frame, [p0, p1, p2], rgb, basis.sign) else {
            return;
        };
        let Some(mut coverage) = TriCoverage::new(p0, p1, p2, basis.y0) else {
            return;
        };
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = basis.x0 as usize;
        let mut z_row = basis.z_row;
        for y in basis.y0..=basis.y1 {
            if let Some((sx0, sx1)) = coverage.next_span(basis.x0, basis.x1) {
                let s0 = sx0 - x0u;
                let row = y as usize * self.w;
                let z_span = &mut self.zbuf[row + sx0..=row + sx1];
                let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                let span_len = z_span.len();
                let chunks = span_len / 4;
                if chunks > 0 {
                    let mut z_v = F32x4::step_from(z_row + (s0 as f32) * basis.dz_dx, basis.dz_dx);
                    for (ci, (z4, rgb12)) in z_span
                        .chunks_exact_mut(4)
                        .zip(rgb_span.chunks_exact_mut(12))
                        .enumerate()
                    {
                        let zcur = F32x4::load_slice(z4);
                        let pass = z_v.lt(zcur);
                        let mask = pass.lane_mask();
                        if !mask.is_empty() {
                            if mask.is_all() {
                                z_v.store_slice(z4);
                            } else {
                                F32x4::select(pass, z_v, zcur).store_slice(z4);
                            }
                            let [ra, ga, ba] = paint.four(sx0 + ci * 4, y);
                            for lane in 0..4 {
                                if mask.lane(lane) {
                                    let o = lane * 3;
                                    rgb12[o] = ra[lane] as u8;
                                    rgb12[o + 1] = ga[lane] as u8;
                                    rgb12[o + 2] = ba[lane] as u8;
                                }
                            }
                        }
                        z_v = z_v + dz_dx4;
                    }
                }
                let tail = chunks * 4;
                if tail < span_len {
                    let tf = (s0 + tail) as f32;
                    let mut z = z_row + tf * basis.dz_dx;
                    for (i, (zslot, px)) in z_span[tail..]
                        .iter_mut()
                        .zip(rgb_span[tail * 3..].chunks_exact_mut(3))
                        .enumerate()
                    {
                        if z < *zslot {
                            *zslot = z;
                            let rgb = paint.sample(sx0 + tail + i, y);
                            px[0] = rgb[0] as u8;
                            px[1] = rgb[1] as u8;
                            px[2] = rgb[2] as u8;
                        }
                        z += basis.dz_dx;
                    }
                }
            }
            z_row += basis.dz_dy;
        }
    }

    /// Alpha-blended Gouraud triangle rasterizer tested against opaque `zbuf` without writing depth.
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "test helper matching alpha-blended rasterizer parameters"
    )]
    fn raster_tri_blend(
        &mut self,
        paint_frame: Option<&Frame>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        c0: [f32; 3],
        c1: [f32; 3],
        c2: [f32; 3],
        alpha: f32,
        vp: (i32, i32, i32, i32),
    ) {
        self.raster_tri_blend_lazy(paint_frame, p0, p1, p2, alpha, vp, &mut |rot| {
            rotate_rgb(c0, c1, c2, rot)
        });
    }

    /// Alpha-blended Gouraud triangle rasterizer with lazy shading and early depth rejection.
    #[expect(
        clippy::too_many_arguments,
        reason = "hot alpha-blended software triangle rasterizer taking per-vertex positions, alpha, and viewport"
    )]
    #[inline(never)]
    fn raster_tri_blend_lazy(
        &mut self,
        paint_frame: Option<&Frame>,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        alpha: f32,
        vp: (i32, i32, i32, i32),
        mut shade: impl FnMut(u8) -> [[f32; 3]; 3],
    ) {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-4 {
            return;
        }
        let (p0, p1, p2, rot) = order_verts(p0, p1, p2);
        let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        let abs_area = area.abs();
        if abs_area < 1e-4 {
            return;
        }
        let snapped = match SnappedTri::snap(p0, p1, p2, vp) {
            Some(SnapResult::Screen(s)) => s,
            Some(SnapResult::Wide) => {
                let Some((x0, x1, y0, y1)) = clip_tri_bbox(p0, p1, p2, vp) else {
                    return;
                };
                let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, x1, y0, y1);
                if let Some(frame) = paint_frame {
                    if p0[2] != p1[2] || p1[2] != p2[2] {
                        self.raster_tri_blend_perspective(frame, p0, p1, p2, shade(rot), a, &basis);
                        return;
                    }
                }
                self.raster_tri_blend_wide(p0, p1, p2, shade(rot), a, &basis);
                return;
            }
            None => return,
        };
        let (ux0, ux1) = (snapped.tx0 as usize, snapped.tx1 as usize);
        let (uy0, uy1) = (snapped.ty0 as usize, snapped.ty1 as usize);
        let big = (ux1 - ux0 + 1) * (uy1 - uy0 + 1) >= 96;
        if let Some(frame) = paint_frame {
            if p0[2] != p1[2] || p1[2] != p2[2] {
                let Some((bx0, bx1, by0, by1)) = clip_tri_bbox(p0, p1, p2, vp) else {
                    return;
                };
                let basis = TriBasis::new(p0, p1, p2, area, abs_area, bx0, bx1, by0, by1);
                self.raster_tri_blend_perspective(frame, p0, p1, p2, shade(rot), a, &basis);
                return;
            }
        }
        let (basis, z_ty0, plan, x0) = if big && self.hiz_active {
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, snapped.tx1 as i32, y0, snapped.ty1 as i32);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, snapped.ty0 as i32);
            if self.hiz_occluded(ux0, ux1, uy0, uy1, Self::tri_safe_min_z(&basis, ux0, ux1, snapped.ty0 as i32, snapped.ty1 as i32, z_ty0)) {
                return;
            }
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            (basis, z_ty0, plan, x0)
        } else {
            let ty0 = snapped.ty0 as i32;
            let tx1 = snapped.tx1 as i32;
            let ty1 = snapped.ty1 as i32;
            let Some(plan) = snapped.build_plan() else {
                return;
            };
            let (x0, y0) = tri_anchor_min(p0, p1, p2, vp);
            let basis = TriBasis::new(p0, p1, p2, area, abs_area, x0, tx1, y0, ty1);
            let z_ty0 = advance_z_row(basis.z_row, basis.dz_dy, y0, ty0);
            (basis, z_ty0, plan, x0)
        };
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = x0 as usize;
        let has_alpha = !self.alpha.is_empty();
        let mut color: Option<GouraudColor> = None;
        let mut get_rgb = || shade(rot);

        match plan {
            ScreenPlan::SingleRow { y, sx0, sx1 } => {
                let row = y as usize * self.w;
                let alpha_span = has_alpha.then(|| &mut self.alpha[row + sx0..=row + sx1]);
                write_blend_span_probe(
                    &self.zbuf[row + sx0..=row + sx1],
                    &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3],
                    alpha_span,
                    y,
                    sx0 - x0u,
                    z_ty0,
                    &basis,
                    dz_dx4,
                    zero4,
                    c255_4,
                    a,
                    &mut color,
                    &mut get_rgb,
                );
            }
            ScreenPlan::MultiRow { ty0, ty1, tx0, tx1, mut left, mut right, mut extra } => {
                let mut z_row = z_ty0;
                for y in ty0..=ty1 {
                    let mut lo = tx0.max(-left.q);
                    let mut hi = tx1.min(right.q);
                    if let Some((is_right, ref mut e)) = extra {
                        if is_right {
                            hi = hi.min(e.q);
                        } else {
                            lo = lo.max(-e.q);
                        }
                        e.step();
                    }
                    left.step();
                    right.step();
                    if lo <= hi {
                        let (sx0, sx1) = (lo as usize, hi as usize);
                        let row = y as usize * self.w;
                        let z_span = &self.zbuf[row + sx0..=row + sx1];
                        let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                        let alpha_span = has_alpha.then(|| &mut self.alpha[row + sx0..=row + sx1]);
                        if let Some(ref mut gc) = color {
                            gc.advance_to(y);
                            write_blend_span_lit(
                                z_span,
                                rgb_span,
                                alpha_span,
                                sx0 - x0u,
                                z_row,
                                basis.dz_dx,
                                dz_dx4,
                                gc,
                                zero4,
                                c255_4,
                                a,
                            );
                        } else {
                            write_blend_span_probe(
                                z_span,
                                rgb_span,
                                alpha_span,
                                y,
                                sx0 - x0u,
                                z_row,
                                &basis,
                                dz_dx4,
                                zero4,
                                c255_4,
                                a,
                                &mut color,
                                &mut get_rgb,
                            );
                        }
                    }
                    z_row += basis.dz_dy;
                }
                if color.is_none() && big {
                    self.hiz_refresh(ux0, ux1, uy0, uy1);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn raster_tri_blend_wide(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        rgb: [[f32; 3]; 3],
        a: f32,
        basis: &TriBasis,
    ) {
        let Some(mut coverage) = WideCoverage::new(p0, p1, p2, basis.y0) else {
            return;
        };
        let zero4 = F32x4::splat(0.0);
        let c255_4 = F32x4::splat(255.0);
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = basis.x0 as usize;
        let has_alpha = !self.alpha.is_empty();
        let mut z_row = basis.z_row;
        let mut gc = GouraudColor::init(basis, rgb, basis.y0);
        for y in basis.y0..=basis.y1 {
            if let Some((sx0, sx1)) = coverage.next_span(basis.x0, basis.x1) {
                gc.advance_to(y);
                let row = y as usize * self.w;
                let alpha_span = has_alpha.then(|| &mut self.alpha[row + sx0..=row + sx1]);
                write_blend_span_lit(
                    &self.zbuf[row + sx0..=row + sx1],
                    &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3],
                    alpha_span,
                    sx0 - x0u,
                    z_row,
                    basis.dz_dx,
                    dz_dx4,
                    &gc,
                    zero4,
                    c255_4,
                    a,
                );
            }
            z_row += basis.dz_dy;
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold perspective alpha-blended fallback path"
    )]
    fn raster_tri_blend_perspective(
        &mut self,
        frame: &Frame,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        rgb: [[f32; 3]; 3],
        a: f32,
        basis: &TriBasis,
    ) {
        let Some(paint) = PerspectivePaint::new(frame, [p0, p1, p2], rgb, basis.sign) else {
            return;
        };
        let Some(mut coverage) = TriCoverage::new(p0, p1, p2, basis.y0) else {
            return;
        };
        let dz_dx4 = F32x4::splat(basis.dz_dx * 4.0);
        let x0u = basis.x0 as usize;
        let mut z_row = basis.z_row;
        for y in basis.y0..=basis.y1 {
            if let Some((sx0, sx1)) = coverage.next_span(basis.x0, basis.x1) {
                let s0 = sx0 - x0u;
                let row = y as usize * self.w;
                let z_span = &self.zbuf[row + sx0..=row + sx1];
                let rgb_span = &mut self.rgb[(row + sx0) * 3..(row + sx1 + 1) * 3];
                let span_len = z_span.len();
                let chunks = span_len / 4;
                if chunks > 0 {
                    let mut z_v = F32x4::step_from(z_row + (s0 as f32) * basis.dz_dx, basis.dz_dx);
                    for (ci, (z4, rgb12)) in z_span
                        .chunks_exact(4)
                        .zip(rgb_span.chunks_exact_mut(12))
                        .enumerate()
                    {
                        let zcur = F32x4::load_slice(z4);
                        let mask = z_v.lt(zcur).lane_mask();
                        if !mask.is_empty() {
                            let [ra, ga, ba] = paint.four(sx0 + ci * 4, y);
                            for lane in 0..4 {
                                if mask.lane(lane) {
                                    let o = lane * 3;
                                    blend_pixel(
                                        &mut rgb12[o..o + 3],
                                        self.alpha.get_mut(row + sx0 + ci * 4 + lane),
                                        [ra[lane], ga[lane], ba[lane]],
                                        a,
                                    );
                                }
                            }
                        }
                        z_v = z_v + dz_dx4;
                    }
                }
                let tail = chunks * 4;
                if tail < span_len {
                    let tf = (s0 + tail) as f32;
                    let mut z = z_row + tf * basis.dz_dx;
                    for (i, (&zcur, px)) in z_span[tail..]
                        .iter()
                        .zip(rgb_span[tail * 3..].chunks_exact_mut(3))
                        .enumerate()
                    {
                        if z < zcur {
                            blend_pixel(
                                px,
                                self.alpha.get_mut(row + sx0 + tail + i),
                                paint.sample(sx0 + tail + i, y),
                                a,
                            );
                        }
                        z += basis.dz_dx;
                    }
                }
            }
            z_row += basis.dz_dy;
        }
    }

    fn draw_line_z(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        infinity_depth: Option<f32>,
        vp: (i32, i32, i32, i32),
    ) {
        self.draw_line_z_offset(p0, p1, color, infinity_depth, vp, (0, 0), self.w.max(self.h));
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper extending draw_line_z with panel-local offset and full-frame step cap"
    )]
    fn draw_line_z_offset(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        color: [u8; 3],
        infinity_depth: Option<f32>,
        vp: (i32, i32, i32, i32),
        offset: (i32, i32),
        max_dim: usize,
    ) {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let steps = dx.abs().max(dy.abs()).ceil() as i32;
        let max_steps = (max_dim * 2).max(2048) as i32;
        if steps <= 0 || steps > max_steps {
            return;
        }
        let inv = 1.0 / (steps as f32);
        for s in 0..=steps {
            let t = s as f32 * inv;
            let x = (p0[0] + dx * t).round() as i32;
            let y = (p0[1] + dy * t).round() as i32;
            if x < vp.0 || x >= vp.2 || y < vp.1 || y >= vp.3 {
                continue;
            }
            let z = p0[2] + (p1[2] - p0[2]) * t;
            let lx = (x - offset.0) as usize;
            let ly = (y - offset.1) as usize;
            let pi = ly * self.w + lx;
            // In perspective, z(infinity) - z is proportional to 1 / eye distance.
            // Cap the combined bias at 0.35% of that range so that a near object
            // cannot expose distant edges. Keep the original rounding at full bias.
            let scale = infinity_depth.map_or(1.0, |limit| (limit - z).clamp(0.0, 1.0));
            if z - 0.0025 * scale <= self.zbuf[pi] + 0.001 * scale {
                self.mark_row_span(ly, lx, lx + 1);
                let ci = pi * 3;
                if !self.alpha.is_empty() && self.alpha[pi] < 255 {
                    blend_pixel(
                        &mut self.rgb[ci..ci + 3],
                        Some(&mut self.alpha[pi]),
                        color.map(f32::from),
                        5.0 / 8.0,
                    );
                    continue;
                }
                // Crisp dark blend
                self.rgb[ci] = ((self.rgb[ci] as u16 * 3 + color[0] as u16 * 5) / 8) as u8;
                self.rgb[ci + 1] = ((self.rgb[ci + 1] as u16 * 3 + color[1] as u16 * 5) / 8) as u8;
                self.rgb[ci + 2] = ((self.rgb[ci + 2] as u16 * 3 + color[2] as u16 * 5) / 8) as u8;
            }
        }
    }

    fn draw_label(&mut self, mut x: i32, y: i32, text: &str) {
        for ch in text.bytes() {
            let glyph: [u8; 5] = match ch {
                b'-' => [0, 0, 0b111, 0, 0],
                b'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
                b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
                b'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
                b'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
                b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
                b'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
                b'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
                b'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
                b'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
                b'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
                b'N' => [0b101, 0b111, 0b111, 0b101, 0b101],
                b'O' => [0b111, 0b101, 0b101, 0b101, 0b111],
                b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
                b'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
                b'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
                b'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
                _ => [0; 5],
            };
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..3 {
                    if (bits >> (2 - col)) & 1 != 0 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set_px(x + col * 2 + dx, y + row as i32 * 2 + dy, 70, 82, 102);
                            }
                        }
                    }
                }
            }
            x += 8;
        }
    }
}

#[derive(Clone, Copy)]
struct OrthoCam {
    right: Vec3,
    up: Vec3,
    fwd: Vec3, // pointing from camera toward scene
}

impl OrthoCam {
    fn from_dir(view_dir: Vec3, world_up: Vec3) -> Self {
        let fwd = view_dir.normalized();
        let right = fwd.cross(world_up).normalized();
        let up = right.cross(fwd).normalized();
        Self { right, up, fwd }
    }
}

fn project_view_bounds<'a>(verts: impl IntoIterator<Item = &'a Vec3>, cam: &OrthoCam) -> (f64, f64, f64, f64, f64, f64) {
    let (mut u_min, mut u_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_min, mut v_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in verts {
        let u = p.dot(cam.right);
        let v = p.dot(cam.up);
        let d = p.dot(cam.fwd);
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    (u_min, u_max, v_min, v_max, d_min, d_max)
}

type ViewSpec<'a> = (&'a str, OrthoCam, (i32, i32, i32, i32));

#[cfg(test)]
mod look_at_camera_tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn opaque_wall_hides_edges_even_with_an_offscreen_box_at_the_eye() {
        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10., 0.],
            up: [0., 0., 1.],
            width: 320,
            height: 180,
            ortho_height: None,
            fov_y_degrees: Some(42.),
        };
        let mut wall = make_box(8., 0.2, 5., 0);
        wall.translate(Vec3::new(0., 5., 0.));
        // Outside the image, but stretches the range of reciprocal depths.
        let mut side = make_box(0.4, 0.4, 0.4, 0);
        side.translate(Vec3::new(30., 0., 0.));
        wall.append_mesh(&side);
        let control = render_camera_png_bytes(&wall, &camera).expect("render wall");
        let with_box = |y| {
            let mut scene = wall.clone();
            let mut cube = make_box(1.9, 0.6, 1.4, 0);
            cube.translate(Vec3::new(0., y, 0.));
            scene.append_mesh(&cube);
            render_camera_png_bytes(&scene, &camera).expect("render wall and box")
        };
        assert!(with_box(7.) == control, "a fully hidden box changed the wall");
        assert!(with_box(5.2) != control, "a flush box lost its outline");
    }

    fn camera() -> Camera {
        Camera { eye: [0., -5., 0.], target: [0.; 3], up: [0., 0., 1.],
            width: 200, height: 100, ortho_height: Some(4.), fov_y_degrees: None }
    }

    #[test]
    fn rectangular_camera_uses_vertical_span_or_vertical_fov() {
        let mut mesh = make_box(0.5, 0.5, 0.5, 0);
        for p in &mut mesh.verts { p.x += 1.0; }
        let mut c = camera();
        for (perspective, expected_x) in [(false, 125), (true, 110)] {
            if perspective { c.ortho_height = None; c.fov_y_degrees = Some(90.); }
            let png = render_camera_png_bytes(&mesh, &c).unwrap();
            assert_eq!(&png[16..24], &[0, 0, 0, 200, 0, 0, 0, 100]);
            RENDER_POOL.with(|pool| {
                let fb = pool.borrow();
                assert!(fb.zbuf[50 * fb.w + expected_x] < 2.);
                assert_eq!(fb.zbuf[50 * fb.w + 100], 2.);
            });
        }
        c.ortho_height = Some(4.);
        assert!(render_camera_png_bytes(&mesh, &c).is_err());
    }

    #[test]
    fn coplanar_translucent_faces_blend_in_one_order_across_their_overlap() {
        // Two translucent boxes overlap by half: their top faces share the plane z = 0.5.
        let mut mesh = PolyMesh::new();
        for (dx, rgb) in [(0.0, [0.3, 0.5, 0.8]), (0.5, [0.93, 0.6, 0.2])] {
            let mut part = make_box(1.0, 1.0, 1.0, 0);
            for p in &mut part.verts {
                p.x += dx;
            }
            let mat = part.add_material(crate::mesh::Material {
                color: [rgb[0], rgb[1], rgb[2], 0.55],
                ..crate::mesh::Material::default()
            });
            for f in &mut part.faces {
                f.mat_id = mat;
            }
            mesh.append_mesh(&part);
        }
        assert_uniform_overlap(&mesh);
        let bytes = crate::export::write_glb_bytes(&mesh, true).unwrap();
        let reloaded = crate::import::read_glb_bytes(&bytes).unwrap();
        assert!(reloaded.faces.iter().all(|f| f.verts.len() == 3));
        assert_uniform_overlap(&reloaded);
    }

    fn assert_uniform_overlap(mesh: &PolyMesh) {
        let c = Camera { eye: [3.5, -5., 3.5], target: [0.25, 0., 0.], up: [0., 0., 1.],
            width: 400, height: 300, ortho_height: Some(2.6), fov_y_degrees: None };
        render_camera_png_bytes(mesh, &c).unwrap();
        let frame = Frame::new(&c, mesh).unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            // Colours at points spread over the overlap, kept away from its edges.
            let samples: Vec<[u8; 3]> = (1..8).flat_map(|i| (1..8).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let [x, y, _] = frame.project(Vec3::new(0.05 + 0.4 * f64::from(i) / 8.0, -0.45 + 0.9 * f64::from(j) / 8.0, 0.5));
                    let k = (y as usize * fb.w + x as usize) * 3;
                    [fb.rgb[k], fb.rgb[k + 1], fb.rgb[k + 2]]
                })
                .collect();
            let spread = (0..3).map(|ch| {
                let v = samples.iter().map(|s| s[ch]);
                v.clone().max().unwrap_or(0) - v.min().unwrap_or(0)
            }).max().unwrap_or(0);
            assert!(spread <= 8, "colour spread {spread} over the overlap: {samples:?}");
        });
    }

    #[test]
    fn perspective_keeps_the_nearer_rail_in_front_of_a_wall() {
        let mut mesh = PolyMesh::new();
        for (size, center, color) in [
            ([0.14, 10., 2.7], [1.24, 4., 1.47], [1., 0., 0., 1.]),
            ([0.12, 7.5, 0.54], [1.1, 4.25, 1.5], [0., 1., 0., 1.]),
        ] {
            let mut part = make_box(size[0], size[1], size[2], 0);
            part.translate(Vec3::from_array(center));
            let mat = part.add_material(crate::mesh::Material { color, ..Default::default() });
            for face in &mut part.faces {
                face.mat_id = mat;
            }
            mesh.append_mesh(&part);
        }
        for distance in [5., 1., 4., 6.] {
            let c = Camera {
                eye: [0., 2.5, 1.5],
                target: [0., 2.5 + distance, 1.5],
                width: 640,
                height: 360,
                ortho_height: None,
                fov_y_degrees: Some(54.),
                ..camera()
            };
            render_camera_png_bytes(&mesh, &c).expect("render rail");
            // These rays hit the green face at x = 1.04 before the red wall at x = 1.17.
            RENDER_POOL.with(|pool| {
                let fb = pool.borrow();
                for y in 165..195 {
                    for x in 495..545 {
                        let i = (y * fb.w + x) * 3;
                        assert!(fb.rgb[i + 1] > fb.rgb[i], "wall at ({x}, {y}), target {distance}");
                    }
                }
            });
        }
    }

    #[test]
    fn free_camera_clips_geometry_behind_the_eye() {
        let mesh = make_box(2., 2., 2., 0);
        let mut c = camera();
        c.eye = [0., 0., 0.];
        c.target = [0., 1., 0.];
        c.ortho_height = None;
        c.fov_y_degrees = Some(60.);
        let frame = Frame::new(&c, &mesh).unwrap();
        let cut = frame.clip(&mesh).unwrap();
        assert!(!cut.faces.is_empty());
        assert!(cut.verts.iter().all(|&p| frame.distance(p) >= frame.near - 1e-12));
        c.eye = [0., 4., 0.];
        c.target = [0., 5., 0.];
        render_camera_png_bytes(&mesh, &c).unwrap();
        RENDER_POOL.with(|p| assert!(p.borrow().zbuf.iter().all(|&d| d == 2.)));
    }

    #[test]
    fn perspective_paint_midpoint_stays_on_the_surface() {
        // At x = 1, the ray 40 pixels right of centre hits y = 120 / 40 = 3,
        // halfway between y = 1 and 5. Try both diagonals and both paint passes.
        let c = Camera {
            eye: [0.; 3], target: [0., 1., 0.], width: 361, height: 240,
            ortho_height: None, fov_y_degrees: Some(90.), ..camera()
        };
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::new(1., 1., -1.), Vec3::new(1., 1., 1.),
            Vec3::new(1., 5., 1.), Vec3::new(1., 5., -1.),
        ];
        for alpha in [1., 0.5] {
            for diagonal in 0..2 {
                mesh.faces.clear();
                for mut indices in [[0, 1, 2], [0, 2, 3]] {
                    indices = indices.map(|i| (i + diagonal) % 4);
                    let fi = mesh.add_face(indices.to_vec(), 0, None);
                    mesh.faces[fi].colors = indices.map(|i| {
                        if i < 2 { [0., 0., 1., alpha] } else { [1., 0., 0., alpha] }
                    }).to_vec();
                }
                render_camera_png_bytes(&mesh, &c).expect("render painted surface");
                RENDER_POOL.with(|pool| {
                    let fb = pool.borrow();
                    for y in 105..135 {
                        let sample = |x: usize, k: usize| fb.rgb[(y * fb.w + x) * 3 + k] as f32;
                        let paint = |k| sample(220, k) - (1. - alpha) * sample(10, k);
                        let (r, b) = (paint(0), paint(2));
                        assert!(r + b > 30. && (r - b).abs() <= 2., "{alpha} {diagonal} {y}: {r} {b}");
                    }
                });
            }
        }
    }

    #[test]
    fn vertex_colors_blend_across_a_face() {
        // Blue corners at the bottom, red at the top: the front face is a gradient, not
        // one colour averaged from its four corners.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        for fi in 0..mesh.faces.len() {
            let colors = mesh.faces[fi].verts.iter()
                .map(|&v| if mesh.verts[v].z > 0.0 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] })
                .collect();
            mesh.faces[fi].colors = colors;
        }
        render_view_png_bytes(&mesh, 256, "front").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let rows: Vec<usize> = (0..fb.h).filter(|&y| fb.zbuf[y * fb.w + fb.w / 2] < 2.0).collect();
            let rgb = |y: usize| {
                let i = (y * fb.w + fb.w / 2) * 3;
                [fb.rgb[i], fb.rgb[i + 1], fb.rgb[i + 2]]
            };
            let (top, bottom) = (rgb(rows[4]), rgb(rows[rows.len() - 5]));
            assert!(top[0] > bottom[0] + 60 && bottom[2] > top[2] + 60, "top {top:?} bottom {bottom:?}");
        });
    }

    #[test]
    fn iso_places_the_positive_x_marker_on_the_right() {
        // Looking from (+X, -Y, +Z), +X projects to the right.
        // Render unlike boxes so a horizontal reflection changes the result.
        let mut mesh = make_box(1.0, 1.0, 1.0, 0);
        let mut marker = make_box(0.3, 0.3, 0.3, 0);
        for p in &mut marker.verts {
            p.x += 3.0;
        }
        mesh.append_mesh(&marker);
        render_view_png_bytes(&mesh, 256, "iso").unwrap();
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let mut count = [0; 2];
            for (i, &depth) in fb.zbuf.iter().enumerate() {
                if depth < 2.0 {
                    count[(i % fb.w >= fb.w / 2) as usize] += 1;
                }
            }
            assert!(count[1] > 100 && count[0] > 4 * count[1], "{count:?}");
        });
    }

    /// Background pixels whose four neighbours are all drawn: holes in a convex solid.
    fn enclosed_background_pixels() -> Vec<(usize, usize)> {
        RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            let drawn = |x: usize, y: usize| fb.zbuf[y * fb.w + x] < 2.0;
            let mut holes = Vec::new();
            for y in 1..fb.h - 1 {
                for x in 1..fb.w - 1 {
                    if !drawn(x, y)
                        && drawn(x - 1, y)
                        && drawn(x + 1, y)
                        && drawn(x, y - 1)
                        && drawn(x, y + 1)
                    {
                        holes.push((x, y));
                    }
                }
            }
            holes
        })
    }

    #[test]
    fn translucent_diagonal_is_blended_exactly_once_in_either_winding() {
        let a = [0., 0., 0.5];
        let b = [9., 0., 0.5];
        let c = [9., 9., 0.5];
        let d = [0., 9., 0.5];
        let black = [0.; 3];
        RENDER_POOL.with(|pool| {
            let mut fb = pool.borrow_mut();
            for triangles in [[[a, b, c], [a, c, d]], [[c, b, a], [d, c, a]]] {
                fb.reset(9, 9);
                fb.rgb.fill(200);
                for [p, q, r] in triangles {
                    fb.raster_tri_blend(None, p, q, r, black, black, black, 0.5, (0, 0, 9, 9));
                }
                // Uncovered channels stay at 200 and double-blended channels fall to 50.
                assert!(fb.rgb.iter().all(|&v| v == 100));
            }
        });
    }

    #[test]
    fn triangles_that_share_an_edge_leave_no_hole_between_them() {
        // In the 512 px sheet the right view puts the box face's diagonal exactly on pixel
        // centres (x + y = 523), where both of the face's triangles meet.
        let mesh = make_box(1.0, 1.0, 1.0, 0);
        render_quad_png_bytes(&mesh, 512).unwrap();
        assert_eq!(enclosed_background_pixels(), []);
    }
}

/// Named preview settings. Defaults preserve the labelled RGB studio view.
#[derive(Clone, Copy, Default)]
pub struct PreviewOptions {
    /// Write an RGBA PNG with a transparent background.
    pub transparent: bool,
    /// Omit view names and quad dividers, and centre each view.
    pub hide_labels: bool,
}

/// Available preview codecs. Explicit PNG entry points always remain lossless.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewFormat {
    Png,
    #[cfg(fastlibjpeg)]
    Jpeg,
}

impl PreviewFormat {
    pub const JPEG_ENABLED: bool = cfg!(fastlibjpeg);

    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?;
        if ext.eq_ignore_ascii_case("png") {
            return Some(Self::Png);
        }
        #[cfg(fastlibjpeg)]
        if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") {
            return Some(Self::Jpeg);
        }
        None
    }

    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            #[cfg(fastlibjpeg)]
            Self::Jpeg => "image/jpeg",
        }
    }
}

/// Actual width and height of a square named view.
pub fn preview_size(size: usize) -> usize {
    size.clamp(128, 2048)
}

/// Render one explicitly framed view. The camera's vertical span or field of
/// view stays fixed when the aspect ratio changes.
pub fn render_camera_png_bytes(mesh: &PolyMesh, camera: &Camera) -> Result<Vec<u8>, String> {
    render_camera_bytes(mesh, camera, PreviewFormat::Png)
}

/// Render a camera frame with the requested encoding.
pub fn render_camera_bytes(
    mesh: &PolyMesh,
    camera: &Camera,
    format: PreviewFormat,
) -> Result<Vec<u8>, String> {
    let frame = Frame::new(camera, mesh)?;
    let clipped = frame.clip(mesh);
    let vp = (0, 0, camera.width as i32, camera.height as i32);
    render_framebuffer(&[PreviewPart::new(clipped.as_ref().unwrap_or(mesh))], (camera.width, camera.height),
        &[("", frame.axes, vp)], PreviewOptions::default(), Some(&frame), format)
}

/// Only opaque named scenes supply multiple parts. Camera clipping and
/// transparency use one mesh with global face indices.
pub(crate) struct PreviewPart<'a> {
    pub mesh: &'a PolyMesh,
    pub normals: Option<Arc<[Vec3]>>,
    pub topology: Option<Arc<PreviewTopology>>,
    pub commands: Option<Arc<PreviewCommands>>,
    pub projections: Option<Arc<ProjectionCache>>,
}

impl<'a> PreviewPart<'a> {
    pub fn new(mesh: &'a PolyMesh) -> Self {
        Self { mesh, normals: None, topology: None, commands: None, projections: None }
    }
}

pub(crate) struct PreviewTopology {
    face_normals: Vec<Vec3>,
    ends: Vec<u32>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<(usize, usize)>,
}

impl PreviewTopology {
    // All eligible faces have at least three corners and contribute at most
    // n - 2 triangles. The scene budget keeps both counts within u32.
    fn with_capacity(faces: usize, corners: usize) -> Self {
        Self {
            face_normals: Vec::with_capacity(faces),
            ends: Vec::with_capacity(faces),
            triangles: Vec::with_capacity(corners - 2 * faces),
            edges: Vec::new(),
        }
    }

    pub fn build(mesh: &PolyMesh, corners: usize) -> Self {
        let mut data = Self::with_capacity(mesh.faces.len(), corners);
        let mut runs = Vec::with_capacity(corners);
        for (fi, face) in mesh.faces.iter().enumerate() {
            let n = mesh.face_normal(fi);
            data.face_normals.push(n);
            add_face_edges(&mut runs, &face.verts, fi);
            if n.len_sq() > 1e-18 {
                for tri in mesh.triangulate_face_corners(fi) {
                    data.triangles.push(tri.map(|c| c as u32));
                }
            }
            data.ends.push(data.triangles.len() as u32);
        }
        data.edges = sharp_edges(mesh.verts.len(), runs, &data.face_normals, mesh.smooth_angle_deg);
        data.edges.shrink_to_fit();
        data
    }

    fn face_triangles(&self, fi: usize) -> &[[u32; 3]] {
        let start = if fi == 0 { 0 } else { self.ends[fi - 1] };
        &self.triangles[start as usize..self.ends[fi] as usize]
    }
}

fn add_face_edges(runs: &mut Vec<(u64, u32)>, verts: &[usize], fi: usize) {
    let n = verts.len();
    let fi32 = fi as u32;
    for i in 0..n {
        let u = verts[i];
        let v = if i + 1 < n { verts[i + 1] } else { verts[0] };
        if u != v {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            runs.push(((lo << 32) | hi, fi32));
        }
    }
}

/// Visit every undirected edge run `(lo, hi, incident_face_indices)` in exact ascending
/// `(lo, hi)` lexicographical order using O(V + E) bucketed sorting on `lo`.
fn for_each_edge_run(
    nv: usize,
    mut edge_runs: Vec<(u64, u32)>,
    mut visit: impl FnMut(usize, usize, &[u32]),
) {
    let ne = edge_runs.len();
    if ne == 0 {
        return;
    }
    if nv > 0 && ne >= 64 && nv <= ne * 4 {
        let mut counts = vec![0u32; nv + 1];
        for &(k, _) in &edge_runs {
            counts[(k >> 32) as usize + 1] += 1;
        }
        let mut sum = 0u32;
        for c in &mut counts[1..] {
            let n = *c;
            *c = sum;
            sum += n;
        }
        let mut buckets = vec![[0u32; 2]; ne];
        for &(k, fi) in &edge_runs {
            let lo = (k >> 32) as usize;
            let slot = counts[lo + 1] as usize;
            counts[lo + 1] += 1;
            buckets[slot] = [k as u32, fi];
        }
        let mut faces_buf = [0u32; 8];
        let mut faces_spill: Vec<u32> = Vec::new();
        for lo in 0..nv {
            let start = counts[lo] as usize;
            let end = counts[lo + 1] as usize;
            let len = end - start;
            if len == 0 {
                continue;
            }
            let slice = &mut buckets[start..end];
            if len <= 16 {
                for i in 1..len {
                    let cur = slice[i];
                    let mut j = i;
                    while j > 0 && slice[j - 1][0] > cur[0] {
                        slice[j] = slice[j - 1];
                        j -= 1;
                    }
                    slice[j] = cur;
                }
            } else {
                slice.sort_unstable_by_key(|e| e[0]);
            }
            let mut i = 0;
            while i < len {
                let hi = slice[i][0];
                let mut j = i + 1;
                while j < len && slice[j][0] == hi {
                    j += 1;
                }
                let run_len = j - i;
                if run_len <= faces_buf.len() {
                    for k in 0..run_len {
                        faces_buf[k] = slice[i + k][1];
                    }
                    visit(lo, hi as usize, &faces_buf[..run_len]);
                } else {
                    faces_spill.clear();
                    for item in &slice[i..j] {
                        faces_spill.push(item[1]);
                    }
                    visit(lo, hi as usize, &faces_spill);
                }
                i = j;
            }
        }
        return;
    }

    edge_runs.sort_unstable_by_key(|&(k, _)| k);
    let mut faces_buf = [0u32; 8];
    let mut faces_spill: Vec<u32> = Vec::new();
    let mut ei = 0usize;
    while ei < ne {
        let key = edge_runs[ei].0;
        let mut ej = ei + 1;
        while ej < ne && edge_runs[ej].0 == key {
            ej += 1;
        }
        let run_len = ej - ei;
        let lo = (key >> 32) as usize;
        let hi = (key & 0xFFFF_FFFF) as usize;
        if run_len <= faces_buf.len() {
            for k in 0..run_len {
                faces_buf[k] = edge_runs[ei + k].1;
            }
            visit(lo, hi, &faces_buf[..run_len]);
        } else {
            faces_spill.clear();
            for &(_, fi) in &edge_runs[ei..ej] {
                faces_spill.push(fi);
            }
            visit(lo, hi, &faces_spill);
        }
        ei = ej;
    }
}

fn sharp_edges(
    nv: usize,
    edge_runs: Vec<(u64, u32)>,
    face_normals: &[Vec3],
    angle: Option<f64>,
) -> Vec<(usize, usize)> {
    // Collect crisp feature edges (respecting smooth_angle_deg so smooth curved surfaces stay clean)
    let edge_angle_deg = angle.map(|a| a.clamp(22.0, 89.0)).unwrap_or(22.0);
    let cos_thresh = edge_angle_deg.to_radians().cos();
    let mut feature_edges: Vec<(usize, usize)> = Vec::new();
    for_each_edge_run(nv, edge_runs, |lo, hi, fis| {
        let is_sharp = if fis.len() != 2 {
            true
        } else {
            let n0 = face_normals[fis[0] as usize];
            let n1 = face_normals[fis[1] as usize];
            n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh
        };
        if is_sharp {
            feature_edges.push((lo, hi));
        }
    });
    feature_edges
}

const TRI_SMOOTH: u32 = 1 << 0;
const TRI_DOUBLE_SIDED: u32 = 1 << 1;
const TRI_TRANSLUCENT: u32 = 1 << 2;
const TRI_UNIFORM_BASE: u32 = 1 << 3;

// Hot per-triangle geometry streamed during culling and rejection (40 bytes).
#[derive(Clone, Copy)]
struct TriGeom {
    face_n: Vec3,
    verts: [u32; 3],
    flags: u32,
}

impl TriGeom {
    #[inline(always)]
    fn is_smooth(self) -> bool {
        (self.flags & TRI_SMOOTH) != 0
    }

    #[inline(always)]
    fn double_sided(self) -> bool {
        (self.flags & TRI_DOUBLE_SIDED) != 0
    }

    #[inline(always)]
    fn is_translucent(self) -> bool {
        (self.flags & TRI_TRANSLUCENT) != 0
    }

    #[inline(always)]
    fn uniform_base(self) -> bool {
        (self.flags & TRI_UNIFORM_BASE) != 0
    }
}

// Cold per-triangle shading payload loaded only when a triangle passes culling,
// coverage, and depth testing (128 bytes).
#[derive(Clone, Copy)]
struct TriShade {
    corner_n: [Vec3; 3],
    /// Base colour at each corner, so vertex colours blend across the triangle.
    base: [[f32; 3]; 3],
    emissive: [f32; 3],
    alpha: f32,
    blend_slot: u32,
}

/// The scene owns the key and the renderer initializes the list after the
/// scene cache lock has been released. All triangle indices stay part-local.
pub(crate) struct PreviewCommands {
    pub implicit_material: bool,
    draws: OnceLock<DrawList>,
}

impl PreviewCommands {
    pub fn new(implicit_material: bool) -> Self {
        Self { implicit_material, draws: OnceLock::new() }
    }

    #[cfg(test)]
    pub fn is_ready(&self) -> bool {
        self.draws.get().is_some()
    }
}

// The cache charges three 64-byte units per triangle on every target.
const _: () = assert!(std::mem::size_of::<TriGeom>() + std::mem::size_of::<TriShade>() <= 192);

#[derive(Clone, Default)]
struct DrawList {
    geoms: Vec<TriGeom>,
    shades: Vec<TriShade>,
    feature_edges: Vec<(usize, usize)>,
    face_normals: Vec<Vec3>,
    translucent_faces: Vec<usize>,
}

impl DrawList {
    fn prepare(
        part: &PreviewPart<'_>,
        default_material: Option<&crate::mesh::Material>,
    ) -> Self {
        let mut out = Self::default();
        out.prepare_into(part, default_material);
        out
    }

    fn prepare_into(
        &mut self,
        part: &PreviewPart<'_>,
        default_material: Option<&crate::mesh::Material>,
    ) {
        let mesh = part.mesh;
        let topology = part.topology.as_deref();
        let count = topology.map_or(mesh.faces.len() * 2, |data| data.triangles.len());
        self.geoms.clear();
        self.shades.clear();
        self.feature_edges.clear();
        self.face_normals.clear();
        self.translucent_faces.clear();
        if self.geoms.capacity() < count {
            self.geoms.reserve(count - self.geoms.capacity());
        }
        if self.shades.capacity() < count {
            self.shades.reserve(count - self.shades.capacity());
        }
        let geoms = &mut self.geoms;
        let shades = &mut self.shades;
        let face_normals = &mut self.face_normals;
        let translucent_faces = &mut self.translucent_faces;
        let computed;
        let corner_normals = if let Some(normals) = &part.normals {
            Some(normals.as_ref())
        } else if mesh.smooth_angle_deg.is_some() {
            computed = mesh.compute_corner_normals_flat().0;
            Some(computed.as_slice())
        } else {
            None
        };

        // Fast bare-opaque cached-topology specialization: skips per-face material lookup,
        // color-channel checks, and closure dispatch on default-shaded multi-part scenes.
        if let (Some(data), Some(all_cn)) = (topology, corner_normals) {
            if mesh.materials.is_empty()
                && default_material.is_none()
                && mesh.faces.iter().all(|f| f.colors.is_empty())
            {
                const DEFAULT_BASE: [[f32; 3]; 3] = [[0.66, 0.75, 0.86]; 3];
                const ZERO_EMISSIVE: [f32; 3] = [0.0, 0.0, 0.0];
                let mut corner_start = 0usize;
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let nv_f = f.verts.len();
                    let first = corner_start;
                    corner_start += nv_f;
                    let n = data.face_normals[fi];
                    if n.len_sq() <= 1e-18 {
                        continue;
                    }
                    let normals = &all_cn[first..corner_start];
                    let fv = f.verts.as_slice();
                    for tri in data.face_triangles(fi) {
                        let c0 = tri[0] as usize;
                        let c1 = tri[1] as usize;
                        let c2 = tri[2] as usize;
                        let n0 = normals[c0];
                        let n1 = normals[c1];
                        let n2 = normals[c2];
                        let is_smooth = (n0 - n1).len_sq() > 1e-6
                            || (n0 - n2).len_sq() > 1e-6
                            || (n0 - n).len_sq() > 1e-6;
                        let flags = TRI_UNIFORM_BASE | if is_smooth { TRI_SMOOTH } else { 0 };
                        geoms.push(TriGeom {
                            face_n: n,
                            verts: [fv[c0] as u32, fv[c1] as u32, fv[c2] as u32],
                            flags,
                        });
                        shades.push(TriShade {
                            corner_n: [n0, n1, n2],
                            base: DEFAULT_BASE,
                            emissive: ZERO_EMISSIVE,
                            alpha: 1.0,
                            blend_slot: 0,
                        });
                    }
                }
                return;
            }
        }

        let mut corner_start = 0;
        let mut edge_runs = Vec::new();
        if topology.is_none() {
            if face_normals.capacity() < mesh.faces.len() {
                face_normals.reserve(mesh.faces.len() - face_normals.capacity());
            }
            edge_runs.reserve(mesh.faces.len() * 4);
        }
        for (fi, f) in mesh.faces.iter().enumerate() {
            let n = if let Some(data) = topology {
                data.face_normals[fi]
            } else {
                let n = mesh.face_normal(fi);
                face_normals.push(n);
                n
            };
            let material = mesh.materials.get(f.mat_id as usize).or(default_material);
            let (base_rgb, emissive_rgb, mut alpha, double_sided) =
                if let Some(mat) = material {
                    let raw_a = mat.color[3].clamp(0.0, 1.0);
                    let trans = mat.transmission.clamp(0.0, 1.0);
                    // Show transmissive glass/water as translucent in the software preview too.
                    let eff_a = if trans > 1e-4 && raw_a >= 0.995 {
                        (1.0 - 0.72 * trans).clamp(0.12, 0.95)
                    } else {
                        raw_a
                    };
                    let em_s = mat.emissive_strength.max(0.0);
                    (
                        [mat.color[0], mat.color[1], mat.color[2]],
                        [mat.emissive[0] * em_s, mat.emissive[1] * em_s, mat.emissive[2] * em_s],
                        eff_a,
                        mat.double_sided,
                    )
                } else {
                    ([0.66, 0.75, 0.86], [0.0, 0.0, 0.0], 1.0, false)
                };
            let has_mat = material.is_some();
            let has_colors = !f.colors.is_empty() && f.colors.len() == f.verts.len();
            if has_colors {
                let inv_n = 1.0 / (f.colors.len() as f32);
                let avg_a = f.colors.iter().map(|c| c[3].clamp(0.0, 1.0) * inv_n).sum::<f32>();
                alpha = if has_mat { (alpha * avg_a).clamp(0.0, 1.0) } else { avg_a };
            }
            // Vertex colours tint the material at each corner (or replace the default colour).
            let corner_rgb = |ci: usize| {
                if !has_colors {
                    return base_rgb;
                }
                let c = f.colors[ci].map(|v| v.clamp(0.0, 1.0));
                if has_mat {
                    [base_rgb[0] * c[0], base_rgb[1] * c[1], base_rgb[2] * c[2]]
                } else {
                    [c[0], c[1], c[2]]
                }
            };
            let is_trans = alpha < 0.995;
            let nv_f = f.verts.len();
            if topology.is_none() && !is_trans {
                add_face_edges(&mut edge_runs, &f.verts, fi);
            }
            // Advance even for degenerate faces that emit no triangles.
            let first = corner_start;
            corner_start += nv_f;
            if n.len_sq() <= 1e-18 {
                continue;
            }
            let blend_slot = translucent_faces.len() as u32;
            if is_trans {
                translucent_faces.push(fi);
            }
            let base_flags = (if double_sided { TRI_DOUBLE_SIDED } else { 0 })
                | (if is_trans { TRI_TRANSLUCENT } else { 0 });
            // Keep the original corner index for each attribute, even when a vertex is reused.
            if has_colors || corner_normals.is_some() {
                let normals = corner_normals.as_ref().map(|all| &all[first..corner_start]);
                let mut emit = |corners: [usize; 3]| {
                    let [n0, n1, n2] = normals.map_or([n; 3], |cn| corners.map(|i| cn[i]));
                    let is_smooth = (n0 - n1).len_sq() > 1e-6
                        || (n0 - n2).len_sq() > 1e-6
                        || (n0 - n).len_sq() > 1e-6;
                    let base = corners.map(corner_rgb);
                    let uniform = base[0] == base[1] && base[1] == base[2];
                    let flags = base_flags
                        | (if is_smooth { TRI_SMOOTH } else { 0 })
                        | (if uniform { TRI_UNIFORM_BASE } else { 0 });
                    geoms.push(TriGeom {
                        face_n: n,
                        verts: corners.map(|i| f.verts[i] as u32),
                        flags,
                    });
                    shades.push(TriShade {
                        corner_n: [n0, n1, n2],
                        base,
                        emissive: emissive_rgb,
                        alpha,
                        blend_slot,
                    });
                };
                if let Some(data) = topology {
                    for tri in data.face_triangles(fi) {
                        emit(tri.map(|c| c as usize));
                    }
                } else {
                    for corners in mesh.triangulate_face_corners(fi) {
                        emit(corners);
                    }
                }
            } else {
                let flags = base_flags | TRI_UNIFORM_BASE;
                for tri in mesh.triangulate_face(fi) {
                    geoms.push(TriGeom {
                        face_n: n,
                        verts: tri.map(|v| v as u32),
                        flags,
                    });
                    shades.push(TriShade {
                        corner_n: [n, n, n],
                        base: [base_rgb; 3],
                        emissive: emissive_rgb,
                        alpha,
                        blend_slot,
                    });
                }
            }
        }

        self.feature_edges = if topology.is_some() {
            debug_assert!(translucent_faces.is_empty());
            // Cached edges are borrowed directly at draw time.
            Vec::new()
        } else {
            sharp_edges(mesh.verts.len(), edge_runs, face_normals, mesh.smooth_angle_deg)
        };
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod quad_pool {
    use super::{
        apply_ssao_and_silhouettes, project_view_bounds, projection, rotate_rgb, DrawList,
        Framebuffer, OnceLock, PreviewOptions, PreviewPart, RefCell, Vec3, ViewSpec,
    };
    use std::cell::UnsafeCell;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    struct QuadJob<'a> {
        parts: &'a [PreviewPart<'a>],
        batches: &'a [(usize, &'a DrawList)],
        views: &'a [ViewSpec<'a>],
        width: usize,
        height: usize,
        options: PreviewOptions,
        skip_bg: bool,
        vertex_count: usize,
    }

    type PanelFn = unsafe fn(*const (), usize, &mut Framebuffer, &mut Vec<[f32; 3]>);

    struct JobPtr(*const ());
    // SAFETY: `QuadJob` is strictly read-only across workers and remains alive on the
    // coordinator's stack until `JoinGuard` confirms all 3 workers finished (`done == 3`).
    unsafe impl Send for JobPtr {}
    // SAFETY: Workers only obtain shared `&QuadJob` references from `JobPtr`.
    unsafe impl Sync for JobPtr {}

    struct WorkerSlot {
        fb: UnsafeCell<Framebuffer>,
        proj: UnsafeCell<Vec<[f32; 3]>>,
    }
    // SAFETY: Worker `wi` has exclusive mutable access to `slots[wi]` between observing a new
    // `gen` and releasing via `done.fetch_add(1, AcqRel)`. The coordinator reads `slots[wi]`
    // only after acquiring `done == 3` and before publishing the next `gen`.
    unsafe impl Sync for WorkerSlot {}

    struct DispatchState {
        gen: u64,
        job_ptr: JobPtr,
        job_fn: Option<PanelFn>,
    }

    struct QuadPool {
        busy: AtomicBool,
        dispatch: Mutex<DispatchState>,
        wake_workers: Condvar,
        done: AtomicUsize,
        done_lock: Mutex<()>,
        wake_main: Condvar,
        panicked: AtomicBool,
        slots: [WorkerSlot; 3],
    }

    thread_local! {
        static PANEL0: RefCell<(Framebuffer, Vec<[f32; 3]>)> =
            const { RefCell::new((Framebuffer::empty(), Vec::new())) };
    }

    static POOL: OnceLock<Option<&'static QuadPool>> = OnceLock::new();

    fn init_pool() -> Option<&'static QuadPool> {
        let pool: &'static QuadPool = Box::leak(Box::new(QuadPool {
            busy: AtomicBool::new(false),
            dispatch: Mutex::new(DispatchState {
                gen: 0,
                job_ptr: JobPtr(std::ptr::null()),
                job_fn: None,
            }),
            wake_workers: Condvar::new(),
            done: AtomicUsize::new(0),
            done_lock: Mutex::new(()),
            wake_main: Condvar::new(),
            panicked: AtomicBool::new(false),
            slots: [
                WorkerSlot { fb: UnsafeCell::new(Framebuffer::empty()), proj: UnsafeCell::new(Vec::new()) },
                WorkerSlot { fb: UnsafeCell::new(Framebuffer::empty()), proj: UnsafeCell::new(Vec::new()) },
                WorkerSlot { fb: UnsafeCell::new(Framebuffer::empty()), proj: UnsafeCell::new(Vec::new()) },
            ],
        }));

        for wi in 0..3usize {
            let spawn_res = std::thread::Builder::new()
                .name(format!("sculta-quad-{wi}"))
                .spawn(move || worker_loop(pool, wi));
            if spawn_res.is_err() {
                return None;
            }
        }
        Some(pool)
    }

    fn worker_loop(pool: &'static QuadPool, wi: usize) {
        let mut seen_gen = 0u64;
        loop {
            let (job_ptr, job_fn) = {
                let mut guard = pool.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                while guard.gen == seen_gen {
                    guard = pool.wake_workers.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                seen_gen = guard.gen;
                (guard.job_ptr.0, guard.job_fn)
            };

            if let Some(run) = job_fn {
                // SAFETY: Worker `wi` holds exclusive mutable access to `slots[wi]` while
                // executing `seen_gen` before incrementing `pool.done`.
                let fb = unsafe { &mut *pool.slots[wi].fb.get() };
                // SAFETY: Exclusive mutable access to `slots[wi].proj` under the same protocol.
                let proj = unsafe { &mut *pool.slots[wi].proj.get() };
                let res = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: `job_ptr` points to the live `QuadJob` on the coordinator's stack.
                    unsafe { run(job_ptr, wi, fb, proj) }
                }));
                if res.is_err() {
                    pool.panicked.store(true, Ordering::Release);
                }
            }

            if pool.done.fetch_add(1, Ordering::AcqRel) == 2 {
                let _g = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                pool.wake_main.notify_one();
            }
        }
    }

    /// Ensures all 3 workers complete before `QuadJob` leaves the coordinator's stack,
    /// even if panel 0 unwinds.
    struct JoinGuard {
        pool: &'static QuadPool,
        joined: bool,
    }

    impl JoinGuard {
        fn wait(&mut self) {
            if self.joined {
                return;
            }
            for _ in 0..32 {
                if self.pool.done.load(Ordering::Acquire) == 3 {
                    self.joined = true;
                    return;
                }
                std::hint::spin_loop();
            }
            let mut guard = self.pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            while self.pool.done.load(Ordering::Acquire) < 3 {
                guard = self.pool.wake_main.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            self.joined = true;
        }
    }

    impl Drop for JoinGuard {
        fn drop(&mut self) {
            self.wait();
            self.pool.busy.store(false, Ordering::Release);
        }
    }

    unsafe fn run_panel_erased(
        job_ptr: *const (),
        panel_idx: usize,
        fb: &mut Framebuffer,
        proj_verts: &mut Vec<[f32; 3]>,
    ) {
        // SAFETY: Caller passes `&QuadJob` erased to `*const ()` and keeps it alive until join.
        let job = unsafe { &*(job_ptr as *const QuadJob<'_>) };
        render_ortho_quad_panel(job, panel_idx, fb, proj_verts);
    }

    fn render_ortho_quad_panel(
        job: &QuadJob<'_>,
        panel_idx: usize,
        fb: &mut Framebuffer,
        proj_verts: &mut Vec<[f32; 3]>,
    ) {
        let (label, cam, vp) = job.views[panel_idx];
        let hx = job.width / 2;
        let hy = job.height / 2;
        let ox = vp.0;
        let oy = vp.1;
        let local_vp = (0, 0, hx as i32, hy as i32);

        let alpha_dirty_ready = fb.reset_for_frame_bg(
            hx,
            hy,
            oy as usize,
            job.height,
            !job.skip_bg,
            job.options.transparent,
            true,
        );
        fb.row_bounds_quad = false;

        if proj_verts.len() != job.vertex_count {
            proj_verts.resize(job.vertex_count, [0.0; 3]);
        }
        let mut projected_parts = Vec::with_capacity(job.parts.len());
        let vpw = (vp.2 - vp.0) as f64;
        let vph = (vp.3 - vp.1) as f64;
        let cached = projection::collect(job.parts, label, &cam, &mut projected_parts);
        let (u_min, u_max, v_min, v_max, d_min, d_max) = match cached {
            Some(b) => (b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z),
            None => project_view_bounds(job.parts.iter().flat_map(|p| &p.mesh.verts), &cam),
        };
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let d_span = (d_max - d_min).max(1e-4);
        let inv_d_span = 1.0 / d_span;
        let label_pad = if job.options.hide_labels { 0.0 } else { 22.0f64.min(vph * 0.12) };
        let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
        let cx = vp.0 as f64 + 0.5 * vpw;
        let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

        let screen = |u: f64, v: f64, depth: f64| {
            let sx = cx + (u - u_mid) * scale;
            let sy = cy - (v - v_mid) * scale;
            let sz = (depth - d_min) * inv_d_span;
            [sx as f32, sy as f32, sz as f32]
        };
        if cached.is_some() {
            let mut remaining = proj_verts.as_mut_slice();
            for &points in &projected_parts {
                let (out, rest) = remaining.split_at_mut(points.len());
                for (dst, p) in out.iter_mut().zip(points) {
                    *dst = screen(p.x, p.y, p.z);
                }
                remaining = rest;
            }
            debug_assert!(remaining.is_empty());
        } else {
            for (dst, &p) in proj_verts
                .iter_mut()
                .zip(job.parts.iter().flat_map(|part| &part.mesh.verts))
            {
                *dst = screen(p.dot(cam.right), p.dot(cam.up), p.dot(cam.fwd));
            }
        }

        let half_u = 0.5 * (u_max - u_min) * scale;
        let half_v = 0.5 * (v_max - v_min) * scale;
        let ssao_vp = (
            ((cx - half_u).floor() as i32 - 2).max(vp.0),
            ((cy - half_v).floor() as i32 - 2).max(vp.1),
            ((cx + half_u).ceil() as i32 + 2).min(vp.2),
            ((cy + half_v).ceil() as i32 + 2).min(vp.3),
        );
        let ssao_vp_local = (ssao_vp.0 - ox, ssao_vp.1 - oy, ssao_vp.2 - ox, ssao_vp.3 - oy);

        let key_dir = (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized();
        let fill_dir = (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized();
        let ox_f = ox as f32;
        let oy_f = oy as f32;

        for (base, draws) in job.batches {
            let pv = &proj_verts[*base..];
            let shades = &draws.shades;
            for (ti, &g) in draws.geoms.iter().enumerate() {
                let back_facing = g.face_n.dot(cam.fwd) > 0.05;
                if back_facing && !g.double_sided() {
                    continue;
                }
                let q0 = pv[g.verts[0] as usize];
                let q1 = pv[g.verts[1] as usize];
                let q2 = pv[g.verts[2] as usize];
                // Ortho auto-fit places every vertex in [vp.0, vp.2] x [vp.1, vp.3], so
                // subtracting `ox_f`/`oy_f` is exact in IEEE-754 (Sterbenz's Lemma).
                let p0 = [q0[0] - ox_f, q0[1] - oy_f, q0[2]];
                let p1 = [q1[0] - ox_f, q1[1] - oy_f, q1[2]];
                let p2 = [q2[0] - ox_f, q2[1] - oy_f, q2[2]];
                let flip = if back_facing { -1.0 } else { 1.0 };
                if g.is_smooth() {
                    fb.raster_tri_gouraud_lazy(None, p0, p1, p2, local_vp, |rot| {
                        let s = &shades[ti];
                        let shade = |nv: Vec3, base: [f32; 3]| -> [f32; 3] {
                            let nv = nv * flip;
                            let ndotk = nv.dot(key_dir).max(0.0);
                            let ndotf = nv.dot(fill_dir).max(0.0);
                            let hemi = 0.5 + 0.5 * nv.z;
                            let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                            [
                                ((base[0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                ((base[1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                ((base[2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0),
                            ]
                        };
                        rotate_rgb(
                            shade(s.corner_n[0], s.base[0]),
                            shade(s.corner_n[1], s.base[1]),
                            shade(s.corner_n[2], s.base[2]),
                            rot,
                        )
                    });
                } else if g.uniform_base() {
                    fb.raster_tri_lazy(p0, p1, p2, local_vp, || {
                        let s = &shades[ti];
                        let n = g.face_n * flip;
                        let ndotk = n.dot(key_dir).abs();
                        let ndotf = n.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * n.z;
                        let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                        [
                            ((s.base[0][0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0) as u8,
                            ((s.base[0][1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0) as u8,
                            ((s.base[0][2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0) as u8,
                        ]
                    });
                } else {
                    fb.raster_tri_gouraud_lazy(None, p0, p1, p2, local_vp, |rot| {
                        let s = &shades[ti];
                        let n = g.face_n * flip;
                        let ndotk = n.dot(key_dir).abs();
                        let ndotf = n.dot(fill_dir).max(0.0);
                        let hemi = 0.5 + 0.5 * n.z;
                        let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                        let col = |base: [f32; 3]| {
                            [
                                ((base[0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                ((base[1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                ((base[2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0),
                            ]
                        };
                        rotate_rgb(col(s.base[0]), col(s.base[1]), col(s.base[2]), rot)
                    });
                }
            }
        }

        fb.record_dirty(ssao_vp_local.0, ssao_vp_local.1, ssao_vp_local.2, ssao_vp_local.3);
        if job.options.transparent {
            let Framebuffer { alpha, zbuf, .. } = &mut *fb;
            let mask_vp = if alpha_dirty_ready { ssao_vp_local } else { local_vp };
            let ax0 = mask_vp.0.max(0) as usize;
            let ay0 = mask_vp.1.max(0) as usize;
            let ax1 = (mask_vp.2.max(0) as usize).min(hx);
            let ay1 = (mask_vp.3.max(0) as usize).min(hy);
            if ax0 == 0 && ax1 == hx {
                let start = ay0 * hx;
                let end = ay1 * hx;
                crate::simd::zbuf_to_alpha_mask(&zbuf[start..end], &mut alpha[start..end]);
            } else {
                for y in ay0..ay1 {
                    let start = y * hx + ax0;
                    let end = y * hx + ax1;
                    crate::simd::zbuf_to_alpha_mask(&zbuf[start..end], &mut alpha[start..end]);
                }
            }
        }

        let max_dim = job.width.max(job.height);
        for (part, (base, draws)) in job.parts.iter().zip(job.batches) {
            let edges = part.topology.as_ref().map_or(&draws.feature_edges, |data| &data.edges);
            let projected = &proj_verts[*base..];
            for &(a, b) in edges {
                fb.draw_line_z_offset(
                    projected[a],
                    projected[b],
                    [32, 42, 58],
                    None,
                    vp,
                    (ox, oy),
                    max_dim,
                );
            }
        }

        apply_ssao_and_silhouettes(fb, ssao_vp_local);
        if ssao_vp_local.0 <= 0
            || ssao_vp_local.1 <= 0
            || ssao_vp_local.2 >= hx as i32
            || ssao_vp_local.3 >= hy as i32
        {
            fb.mark_row_rect(ssao_vp_local.0, ssao_vp_local.1, ssao_vp_local.2, ssao_vp_local.3);
        }

        if !job.options.hide_labels {
            fb.draw_label(8, 8, label);
            let lx1 = 8 + label.len() as i32 * 8;
            fb.record_dirty(8, 8, lx1, 18);
            fb.mark_row_rect(8, 8, lx1, 18);
        }
    }

    fn blit_panel(
        dst: &mut Framebuffer,
        src: &Framebuffer,
        ox: usize,
        oy: usize,
        need_alpha: bool,
    ) {
        let dw = dst.w;
        let sw = src.w;
        let sh = src.h;
        if src.row_bounds_valid && src.row_bounds.len() == sh {
            for ly in 0..sh {
                if let Some((x0, x1)) = src.row_bounds[ly].union_span() {
                    let srow = ly * sw;
                    let drow = (oy + ly) * dw + ox;
                    dst.rgb[(drow + x0) * 3..(drow + x1) * 3]
                        .copy_from_slice(&src.rgb[(srow + x0) * 3..(srow + x1) * 3]);
                    if need_alpha {
                        dst.alpha[drow + x0..drow + x1]
                            .copy_from_slice(&src.alpha[srow + x0..srow + x1]);
                    }
                    #[cfg(test)]
                    dst.zbuf[drow + x0..drow + x1]
                        .copy_from_slice(&src.zbuf[srow + x0..srow + x1]);
                    let b = &mut dst.row_bounds[oy + ly];
                    if ox == 0 {
                        b.lx0 = b.lx0.min(x0 as u16);
                        b.lx1 = b.lx1.max(x1 as u16);
                    } else {
                        b.rx0 = b.rx0.min((ox + x0) as u16);
                        b.rx1 = b.rx1.max((ox + x1) as u16);
                    }
                }
            }
        } else {
            for ly in 0..sh {
                let srow = ly * sw;
                let drow = (oy + ly) * dw + ox;
                dst.rgb[drow * 3..(drow + sw) * 3]
                    .copy_from_slice(&src.rgb[srow * 3..(srow + sw) * 3]);
                if need_alpha {
                    dst.alpha[drow..drow + sw].copy_from_slice(&src.alpha[srow..srow + sw]);
                }
                #[cfg(test)]
                dst.zbuf[drow..drow + sw].copy_from_slice(&src.zbuf[srow..srow + sw]);
            }
            dst.dirty_overflow = true;
        }
        for &(x0, y0, x1, y1) in &src.dirty_rects[..usize::from(src.dirty_len)] {
            dst.record_dirty(
                ox as i32 + x0 as i32,
                oy as i32 + y0 as i32,
                ox as i32 + x1 as i32,
                oy as i32 + y1 as i32,
            );
        }
        if src.dirty_overflow {
            dst.dirty_overflow = true;
        }
    }

    #[cfg(test)]
    thread_local! {
        pub(super) static FORCE_SEQ_QUAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal parallel quad dispatcher receiving borrowed scene slices from render_framebuffer"
    )]
    pub(super) fn render_quad(
        fb: &mut Framebuffer,
        parts: &[PreviewPart<'_>],
        batches: &[(usize, &DrawList)],
        views: &[ViewSpec<'_>],
        (width, height): (usize, usize),
        options: PreviewOptions,
        skip_bg: bool,
        vertex_count: usize,
    ) -> bool {
        #[cfg(test)]
        if FORCE_SEQ_QUAD.with(std::cell::Cell::get) {
            return false;
        }
        let Some(pool) = *POOL.get_or_init(init_pool) else {
            return false;
        };
        if pool
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }

        let job = QuadJob {
            parts,
            batches,
            views,
            width,
            height,
            options,
            skip_bg,
            vertex_count,
        };
        let job_ptr = (&job as *const QuadJob<'_>) as *const ();

        pool.done.store(0, Ordering::Relaxed);
        pool.panicked.store(false, Ordering::Release);
        {
            let mut state = pool.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            state.job_ptr = JobPtr(job_ptr);
            state.job_fn = Some(run_panel_erased);
            state.gen += 1;
        }
        pool.wake_workers.notify_all();

        let mut guard = JoinGuard { pool, joined: false };

        let result = PANEL0.with(|cell| {
            let mut state = cell.borrow_mut();
            let (p3_fb, p3_proj) = &mut *state;
            // Run panel 3 (ISO, typically the heaviest panel) on the calling thread at t=0
            // so workers finish the lighter orthographic panels before the join point.
            render_ortho_quad_panel(&job, 3, p3_fb, p3_proj);
            // Reset the assembled output framebuffer and blit panel 3 into its disjoint quadrant
            // while workers 0..3 finish their panels.
            fb.reset_output_for_quad(width, height, !skip_bg, options.transparent);
            let hx = width / 2;
            let hy = height / 2;
            blit_panel(fb, p3_fb, hx, hy, options.transparent);
            guard.wait();
            if pool.panicked.load(Ordering::Acquire) {
                return false;
            }
            for (wi, (ox, oy)) in [(0, 0), (hx, 0), (0, hy)].into_iter().enumerate() {
                // SAFETY: `guard.wait()` acquired `done == 3`, so workers are idle and
                // `slots[wi].fb` is immutable until the next `gen`.
                let panel_fb = unsafe { &*pool.slots[wi].fb.get() };
                blit_panel(fb, panel_fb, ox, oy, options.transparent);
            }
            true
        });

        drop(guard);
        result
    }
}

fn render_framebuffer(
    parts: &[PreviewPart<'_>],
    (width, height): (usize, usize),
    views: &[ViewSpec<'_>],
    options: PreviewOptions,
    frame: Option<&Frame>,
    format: PreviewFormat,
) -> Result<Vec<u8>, String> {
    let vertex_count = parts.iter().map(|p| p.mesh.verts.len()).sum::<usize>();
    let face_count = parts.iter().map(|p| p.mesh.faces.len()).sum::<usize>();
    if frame.is_none() && (face_count == 0 || vertex_count == 0) {
        return Err("cannot render empty mesh".into());
    }

    // Match append_mesh, which inserts a default material for bare parts
    // whenever the scene also includes a material table.
    let default_material = (parts.len() > 1 && parts.iter().any(|p| !p.mesh.materials.is_empty()))
        .then(crate::mesh::Material::default);
    struct DrawScratchGuard(Vec<DrawList>);
    impl Drop for DrawScratchGuard {
        fn drop(&mut self) {
            let mut total_tris = 0usize;
            for dl in &mut self.0 {
                dl.geoms.clear();
                dl.shades.clear();
                dl.feature_edges.clear();
                dl.face_normals.clear();
                dl.translucent_faces.clear();
                total_tris += dl.geoms.capacity();
            }
            if total_tris > 131_072 {
                self.0.clear();
                self.0.shrink_to_fit();
            }
            let buf = std::mem::take(&mut self.0);
            let _ = DRAW_SCRATCH.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    *slot = buf;
                }
            });
        }
    }
    let mut uncached_parts: Vec<usize> = Vec::new();
    #[cfg(not(target_arch = "wasm32"))]
    let mut uncached_faces = 0usize;
    for (pi, part) in parts.iter().enumerate() {
        if part.commands.is_none() {
            uncached_parts.push(pi);
            #[cfg(not(target_arch = "wasm32"))]
            {
                uncached_faces += part.mesh.faces.len();
            }
        }
    }
    let mut scratch_guard = DrawScratchGuard(if uncached_parts.is_empty() {
        Vec::new()
    } else {
        let mut buf = DRAW_SCRATCH.with(|cell| cell.take());
        if buf.len() < uncached_parts.len() {
            buf.resize_with(uncached_parts.len(), DrawList::default);
        }
        buf
    });
    if !uncached_parts.is_empty() {
        let def_mat = default_material.as_ref();
        #[cfg(not(target_arch = "wasm32"))]
        let ran_par = if uncached_parts.len() >= 4 && uncached_faces >= 4096 {
            let n = uncached_parts.len();
            let q1 = n / 4;
            let q2 = n / 2;
            let q3 = (3 * n) / 4;
            let active = &mut scratch_guard.0[..n];
            let (s01, s23) = active.split_at_mut(q2);
            let (s0, s1) = s01.split_at_mut(q1);
            let (s2, s3) = s23.split_at_mut(q3 - q2);
            let run_slice = |out: &mut [DrawList], idxs: &[usize]| {
                for (dl, &pi) in out.iter_mut().zip(idxs) {
                    dl.prepare_into(&parts[pi], def_mat);
                }
            };
            crate::boolean::csg_worker::join4(
                || run_slice(s0, &uncached_parts[..q1]),
                || run_slice(s1, &uncached_parts[q1..q2]),
                || run_slice(s2, &uncached_parts[q2..q3]),
                || run_slice(s3, &uncached_parts[q3..]),
            );
            true
        } else {
            false
        };
        #[cfg(target_arch = "wasm32")]
        let ran_par = false;
        if !ran_par {
            for (dl, &pi) in scratch_guard.0.iter_mut().zip(&uncached_parts) {
                dl.prepare_into(&parts[pi], def_mat);
            }
        }
    }
    let mut batches: Vec<(usize, &DrawList)> = Vec::with_capacity(parts.len());
    let mut vertex_base = 0;
    let mut scratch_idx = 0usize;
    for part in parts {
        let draws: &DrawList = match &part.commands {
            Some(cache) => cache.draws.get_or_init(|| DrawList::prepare(part, default_material.as_ref())),
            None => {
                let dl = &scratch_guard.0[scratch_idx];
                scratch_idx += 1;
                dl
            }
        };
        batches.push((vertex_base, draws));
        vertex_base += part.mesh.verts.len();
    }
    // Only the single-mesh path needs world coordinates for perspective
    // culling or face connectivity for translucent depth sorting.
    let mesh = parts[0].mesh;
    let DrawList { geoms: first_geoms, shades: first_shades, face_normals, translucent_faces, .. } =
        batches[0].1;
    debug_assert!(parts.len() == 1 || (frame.is_none() && translucent_faces.is_empty()));
    let blend_faces = blend::prepare(mesh, face_normals, translucent_faces);
    let vertices = || parts.iter().flat_map(|p| &p.mesh.verts);

    RENDER_POOL.with(|pool| {
        let mut fb = pool.borrow_mut();
        let skip_bg = options.transparent && matches!(format, PreviewFormat::Png);
        let full_vp_coverage = (views.len() == 1
            && views[0].2 == (0, 0, width as i32, height as i32))
            || (views.len() == 4 && {
                let half_w = (width / 2) as i32;
                let half_h = (height / 2) as i32;
                let (wi, hi) = (width as i32, height as i32);
                views[0].2 == (0, 0, half_w, half_h)
                    && views[1].2 == (half_w, 0, wi, half_h)
                    && views[2].2 == (0, half_h, half_w, hi)
                    && views[3].2 == (half_w, half_h, wi, hi)
            });

        #[cfg(not(target_arch = "wasm32"))]
        let rendered_parallel = full_vp_coverage
            && views.len() == 4
            && frame.is_none()
            && translucent_faces.is_empty()
            && width >= 256
            && height >= 256
            && (width & 31) == 0
            && (height & 31) == 0
            && quad_pool::render_quad(
                &mut fb,
                parts,
                &batches,
                views,
                (width, height),
                options,
                skip_bg,
                vertex_count,
            );
        #[cfg(target_arch = "wasm32")]
        let rendered_parallel = false;

        if !rendered_parallel {
            let mut proj_verts = vec![[0.0; 3]; vertex_count];
            let mut projected_parts = Vec::new();
            let alpha_dirty_ready =
                fb.reset_for_frame(width, height, !skip_bg, options.transparent, full_vp_coverage);
            fb.row_bounds_quad = views.len() > 1;

            for (label, cam, vp) in views {
            let ssao_vp = if let Some(frame) = frame {
                for (dst, &p) in proj_verts.iter_mut().zip(vertices()) {
                    let [x, y, d] = frame.project(p);
                    *dst = [x as f32, y as f32, frame.buffer_depth(d) as f32];
                }
                *vp
            } else {
                let vpw = (vp.2 - vp.0) as f64;
                let vph = (vp.3 - vp.1) as f64;
                let cached = projection::collect(parts, label, cam, &mut projected_parts);
                let (u_min, u_max, v_min, v_max, d_min, d_max) = match cached {
                    Some(b) => (b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z),
                    None => project_view_bounds(vertices(), cam),
                };
                let u_mid = 0.5 * (u_min + u_max);
                let v_mid = 0.5 * (v_min + v_max);
                let u_span = (u_max - u_min).max(1e-4);
                let v_span = (v_max - v_min).max(1e-4);
                let d_span = (d_max - d_min).max(1e-4);
                let inv_d_span = 1.0 / d_span;
                let label_pad = if options.hide_labels { 0.0 } else { 22.0f64.min(vph * 0.12) };
                let scale = (0.86 * vpw / u_span).min(0.86 * (vph - label_pad) / v_span);
                let cx = vp.0 as f64 + 0.5 * vpw;
                let cy = vp.1 as f64 + 0.5 * label_pad + 0.5 * vph;

                let screen = |u: f64, v: f64, depth: f64| {
                    let sx = cx + (u - u_mid) * scale;
                    let sy = cy - (v - v_mid) * scale;
                    let sz = (depth - d_min) * inv_d_span;
                    [sx as f32, sy as f32, sz as f32]
                };
                if cached.is_some() {
                    let mut remaining = proj_verts.as_mut_slice();
                    for &points in &projected_parts {
                        let (out, rest) = remaining.split_at_mut(points.len());
                        for (dst, p) in out.iter_mut().zip(points) {
                            *dst = screen(p.x, p.y, p.z);
                        }
                        remaining = rest;
                    }
                    debug_assert!(remaining.is_empty());
                } else {
                    for (dst, &p) in proj_verts.iter_mut().zip(vertices()) {
                        *dst = screen(p.dot(cam.right), p.dot(cam.up), p.dot(cam.fwd));
                    }
                }

                // Tight screen bounds derived directly from projected extents (zero per-triangle overhead!)
                let half_u = 0.5 * (u_max - u_min) * scale;
                let half_v = 0.5 * (v_max - v_min) * scale;
                (
                    ((cx - half_u).floor() as i32 - 2).max(vp.0),
                    ((cy - half_v).floor() as i32 - 2).max(vp.1),
                    ((cx + half_u).ceil() as i32 + 2).min(vp.2),
                    ((cy + half_v).ceil() as i32 + 2).min(vp.3),
                )
            };
            let key_dir = (cam.right * 0.45 + cam.up * 0.65 - cam.fwd * 0.62).normalized();
            let fill_dir = (-cam.right * 0.6 + cam.up * 0.3 - cam.fwd * 0.5).normalized();

            let persp_frame = frame.filter(|f| f.perspective);
            let paint_frame = |g: TriGeom| {
                persp_frame.filter(|_| !g.uniform_base())
            };
            let depths = blend::depths(mesh, &blend_faces, &proj_verts);
            let mut translucent_indices = Vec::new();
            for (base, draws) in &batches {
                let proj_verts = &proj_verts[*base..];
                let shades = &draws.shades;
                for (ti, &g) in draws.geoms.iter().enumerate() {
                    // Backface cull on outward-wound solids unless double_sided (cam.fwd points into scene)
                    let view_dir = match persp_frame {
                        Some(f) => (mesh.verts[g.verts[0] as usize] - f.eye).normalized(),
                        None => cam.fwd,
                    };
                    let back_facing = g.face_n.dot(view_dir) > 0.05;
                    if back_facing && !g.double_sided() {
                        continue;
                    }
                    if g.is_translucent() {
                        let group = blend_faces[shades[ti].blend_slot as usize].group;
                        translucent_indices.push((depths[group] as f32, group, ti, back_facing));
                        continue;
                    }
                    let p0 = proj_verts[g.verts[0] as usize];
                    let p1 = proj_verts[g.verts[1] as usize];
                    let p2 = proj_verts[g.verts[2] as usize];
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    if g.is_smooth() {
                        fb.raster_tri_gouraud_lazy(paint_frame(g), p0, p1, p2, *vp, &mut |rot| {
                            let s = &shades[ti];
                            let shade = |nv: Vec3, base: [f32; 3]| -> [f32; 3] {
                                let nv = nv * flip;
                                let ndotk = nv.dot(key_dir).max(0.0);
                                let ndotf = nv.dot(fill_dir).max(0.0);
                                let hemi = 0.5 + 0.5 * nv.z;
                                let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                                [
                                    ((base[0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                    ((base[1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                    ((base[2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0),
                                ]
                            };
                            rotate_rgb(
                                shade(s.corner_n[0], s.base[0]),
                                shade(s.corner_n[1], s.base[1]),
                                shade(s.corner_n[2], s.base[2]),
                                rot,
                            )
                        });
                    } else if g.uniform_base() {
                        fb.raster_tri_lazy(p0, p1, p2, *vp, &mut || {
                            let s = &shades[ti];
                            let n = g.face_n * flip;
                            let ndotk = n.dot(key_dir).abs();
                            let ndotf = n.dot(fill_dir).max(0.0);
                            let hemi = 0.5 + 0.5 * n.z;
                            let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                            [
                                ((s.base[0][0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0) as u8,
                                ((s.base[0][1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0) as u8,
                                ((s.base[0][2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0) as u8,
                            ]
                        });
                    } else {
                        fb.raster_tri_gouraud_lazy(paint_frame(g), p0, p1, p2, *vp, &mut |rot| {
                            let s = &shades[ti];
                            let n = g.face_n * flip;
                            let ndotk = n.dot(key_dir).abs();
                            let ndotf = n.dot(fill_dir).max(0.0);
                            let hemi = 0.5 + 0.5 * n.z;
                            let lum = (0.24 + 0.16 * hemi + 0.52 * ndotk + 0.18 * ndotf) as f32;
                            let col = |base: [f32; 3]| {
                                [
                                    ((base[0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                    ((base[1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                    ((base[2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0),
                                ]
                            };
                            rotate_rgb(col(s.base[0]), col(s.base[1]), col(s.base[2]), rot)
                        });
                    }
                }
            }

            fb.record_dirty(ssao_vp.0, ssao_vp.1, ssao_vp.2, ssao_vp.3);
            if options.transparent {
                let Framebuffer { alpha, zbuf, .. } = &mut *fb;
                let mask_vp = if alpha_dirty_ready { ssao_vp } else { *vp };
                let ax0 = mask_vp.0.max(0) as usize;
                let ay0 = mask_vp.1.max(0) as usize;
                let ax1 = (mask_vp.2.max(0) as usize).min(width);
                let ay1 = (mask_vp.3.max(0) as usize).min(height);
                if ax0 == 0 && ax1 == width {
                    let start = ay0 * width;
                    let end = ay1 * width;
                    crate::simd::zbuf_to_alpha_mask(&zbuf[start..end], &mut alpha[start..end]);
                } else {
                    for y in ay0..ay1 {
                        let start = y * width + ax0;
                        let end = y * width + ax1;
                        crate::simd::zbuf_to_alpha_mask(&zbuf[start..end], &mut alpha[start..end]);
                    }
                }
            }

            // Crisp dark feature edges on opaque geometry
            let infinity_depth = frame
                .filter(|f| f.perspective)
                .map(|f| f.buffer_depth(f64::INFINITY) as f32);
            for (part, (base, draws)) in parts.iter().zip(&batches) {
                let edges = part.topology.as_ref().map_or(&draws.feature_edges, |data| &data.edges);
                let projected = &proj_verts[*base..];
                for &(a, b) in edges {
                    fb.draw_line_z(projected[a], projected[b], [32, 42, 58], infinity_depth, *vp);
                }
            }

            // Fast branchless 3x3 depth-discontinuity silhouette & screen-space cavity AO pass
            apply_ssao_and_silhouettes(&mut fb, ssao_vp);
            // If geometry touched the viewport border, `apply_ssao_and_silhouettes` skipped
            // the 1px outer frame; fall back to `ssao_vp` bounds for soundness.
            if ssao_vp.0 <= vp.0 || ssao_vp.1 <= vp.1 || ssao_vp.2 >= vp.2 || ssao_vp.3 >= vp.3 {
                fb.mark_row_rect(ssao_vp.0, ssao_vp.1, ssao_vp.2, ssao_vp.3);
            }

            // Back-to-front alpha-blended translucent pass (tested against opaque zbuf)
            if !translucent_indices.is_empty() {
                fb.mark_row_rect(ssao_vp.0, ssao_vp.1, ssao_vp.2, ssao_vp.3);
                translucent_indices.sort_unstable_by(|a, b| {
                    // Keep each patch together even when several share a depth.
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))
                });
                for &(_, _, ti, back_facing) in &translucent_indices {
                    let g = first_geoms[ti];
                    let s = &first_shades[ti];
                    let flip = if back_facing { -1.0 } else { 1.0 };
                    let p0 = proj_verts[g.verts[0] as usize];
                    let p1 = proj_verts[g.verts[1] as usize];
                    let p2 = proj_verts[g.verts[2] as usize];
                    fb.raster_tri_blend_lazy(paint_frame(g), p0, p1, p2, s.alpha, *vp, &mut |rot| {
                        let shade = |nv: Vec3, base: [f32; 3]| -> [f32; 3] {
                            let nv = nv * flip;
                            let ndotk = nv.dot(key_dir).max(0.0);
                            let ndotf = nv.dot(fill_dir).max(0.0);
                            let hemi = 0.5 + 0.5 * nv.z;
                            let lum = (0.28 + 0.16 * hemi + 0.48 * ndotk + 0.18 * ndotf) as f32;
                            [
                                ((base[0] * lum + s.emissive[0]) * 255.0).clamp(0.0, 255.0),
                                ((base[1] * lum + s.emissive[1]) * 255.0).clamp(0.0, 255.0),
                                ((base[2] * lum + s.emissive[2]) * 255.0).clamp(0.0, 255.0),
                            ]
                        };
                        let n = if g.is_smooth() { s.corner_n } else { [g.face_n; 3] };
                        rotate_rgb(
                            shade(n[0], s.base[0]),
                            shade(n[1], s.base[1]),
                            shade(n[2], s.base[2]),
                            rot,
                        )
                    });
                }
            }

                if !options.hide_labels {
                    fb.draw_label(vp.0 + 8, vp.1 + 8, label);
                    let lx0 = vp.0 + 8;
                    let ly0 = vp.1 + 8;
                    let lx1 = vp.0 + 8 + label.len() as i32 * 8;
                    let ly1 = vp.1 + 18;
                    fb.record_dirty(lx0, ly0, lx1, ly1);
                    fb.mark_row_rect(lx0, ly0, lx1, ly1);
                }
            }
        }

        if views.len() > 1 && !options.hide_labels {
            fb.dirty_quad_dividers = true;
            for x in 0..width as i32 {
                fb.set_px(x, (height / 2) as i32, 196, 204, 218);
            }
            for y in 0..height as i32 {
                fb.set_px((width / 2) as i32, y, 196, 204, 218);
            }
        }

        match format {
            PreviewFormat::Png => Ok(encode_png(&fb)),
            #[cfg(fastlibjpeg)]
            PreviewFormat::Jpeg => jpeg::encode(&fb),
        }
    })
}

/// Render a 2x2 multi-view orthographic + isometric contact sheet of `mesh` into a PNG file.
/// `size` is the total square width & height in pixels (e.g. `512` -> four 256x256 views).
pub fn render_quad_png(mesh: &PolyMesh, path: &Path, size: usize) -> Result<(), String> {
    let bytes = render_quad_png_bytes(mesh, size)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// True when an orthographic quad panel would show only a thin edge strip: its
/// two projected extents differ by more than 8:1 (#462; counted from the part
/// bounding boxes of 104 print scenes, 12 panels were past 8:1, nearly all flat
/// parts seen edge-on from the front and the right).
fn quad_panel_edge_on(a: f64, b: f64) -> bool {
    let hi = a.max(b);
    let lo = a.min(b);
    hi > 0.0 && (lo <= 0.0 || hi / lo > 8.0)
}

/// Render a 2x2 studio contact sheet directly to PNG bytes in memory (<3 ms for 512x512).
/// Each quadrant independently frames the mesh's exact 2D projected extents so elongated props stay readable.
/// An orthographic panel whose projected extents differ by more than 8:1 would
/// show only an edge, so it is swapped for an isometric from another corner
/// (labelled ISO-B/-L/-F) instead (#462). Balanced parts keep F/R/T/ISO.
pub fn render_quad_png_bytes(mesh: &PolyMesh, size: usize) -> Result<Vec<u8>, String> {
    render_view_png_with_options(mesh, size, "quad", PreviewOptions::default())
}

/// The four quad panels for a part with `extents`, at total `size` pixels:
/// F/R/T/ISO, with any edge-on orthographic panel swapped for the next
/// alternate-corner isometric (see `quad_panel_edge_on`).
fn quad_view_specs(extents: Vec3, size: usize) -> [ViewSpec<'static>; 4] {
    let half = size / 2;
    // Alternate isometric corners, consumed in panel order by swapped panels.
    // Each entry: (label, look direction); the camera sits opposite it.
    let alt_isos: [(&'static str, Vec3); 3] = [
        ("ISO-B", Vec3::new(-1.0, -1.0, -0.78)), // from back-right-above
        ("ISO-L", Vec3::new(1.0, -1.0, -0.78)),  // from back-left-above
        ("ISO-F", Vec3::new(1.0, 1.0, -0.78)),   // from front-left-above
    ];
    let mut alt = alt_isos.iter();
    let mut panel = |label: &'static str,
                     cam: OrthoCam,
                     proj: (f64, f64),
                     vp: (i32, i32, i32, i32)|
     -> ViewSpec<'static> {
        if quad_panel_edge_on(proj.0, proj.1) {
            if let Some(&(alt_label, dir)) = alt.next() {
                return (alt_label, OrthoCam::from_dir(dir, Vec3::Z), vp);
            }
        }
        (label, cam, vp)
    };
    [
        panel(
            "F",
            OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z),
            (extents.x, extents.z),
            (0, 0, half as i32, half as i32),
        ),
        panel(
            "R",
            OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z),
            (extents.y, extents.z),
            (half as i32, 0, size as i32, half as i32),
        ),
        panel(
            "T",
            OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y),
            (extents.x, extents.y),
            (0, half as i32, half as i32, size as i32),
        ),
        (
            "ISO",
            OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z),
            (half as i32, half as i32, size as i32, size as i32),
        ),
    ]
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) directly to PNG bytes.
pub fn render_view_png_bytes(mesh: &PolyMesh, size: usize, view: &str) -> Result<Vec<u8>, String> {
    render_view_png_with_options(mesh, size, view, PreviewOptions::default())
}

/// Render a named PNG preview with explicit background and label settings.
pub fn render_view_png_with_options(
    mesh: &PolyMesh,
    size: usize,
    view: &str,
    options: PreviewOptions,
) -> Result<Vec<u8>, String> {
    render_view(&[PreviewPart::new(mesh)], size, view, options, PreviewFormat::Png)
}

/// Render a named view directly from the opaque RGB framebuffer.
pub fn render_view_bytes(
    mesh: &PolyMesh,
    size: usize,
    view: &str,
    format: PreviewFormat,
) -> Result<Vec<u8>, String> {
    render_view(&[PreviewPart::new(mesh)], size, view, PreviewOptions::default(), format)
}

pub(crate) fn render_view(
    parts: &[PreviewPart<'_>],
    size: usize,
    view: &str,
    options: PreviewOptions,
    format: PreviewFormat,
) -> Result<Vec<u8>, String> {
    let size = preview_size(size);
    let vp = (0, 0, size as i32, size as i32);
    let render = |views: &[ViewSpec<'_>]| {
        render_framebuffer(parts, (size, size), views, options, None, format)
    };
    match view.to_ascii_lowercase().as_str() {
        "quad" | "all" => {
            render(&quad_view_specs(projection::world_extents(parts), size))
        }
        "front" | "f" => render(&[("FRONT", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), vp)]),
        "back" | "b" => render(&[("BACK", OrthoCam::from_dir(Vec3::new(0.0, -1.0, 0.0), Vec3::Z), vp)]),
        "right" | "r" => render(&[("RIGHT", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), vp)]),
        "left" | "l" => render(&[("LEFT", OrthoCam::from_dir(Vec3::new(1.0, 0.0, 0.0), Vec3::Z), vp)]),
        "top" | "t" => render(&[("TOP", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), vp)]),
        "iso" | "hero" => render(&[("ISO", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), vp)]),
        other => Err(format!(
            "unknown render view '{other}' (expected quad|front|back|right|left|top|iso)"
        )),
    }
}

/// Render a named view (`quad`, `front`, `back`, `right`, `left`, `top`, `iso`) to a PNG file.
pub fn render_view_png(mesh: &PolyMesh, path: &Path, size: usize, view: &str) -> Result<(), String> {
    let bytes = render_view_png_bytes(mesh, size, view)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Fast 4-wide SIMD screen-space ambient occlusion (cavity darkening) + outer/step depth silhouette pass.
#[inline(never)]
fn apply_ssao_and_silhouettes(fb: &mut Framebuffer, vp: (i32, i32, i32, i32)) {
    let x0 = (vp.0 + 1).max(1) as usize;
    let x1 = (vp.2 - 1).min(fb.w as i32 - 1) as usize;
    let y0 = (vp.1 + 1).max(1) as usize;
    let y1 = (vp.3 - 1).min(fb.h as i32 - 1) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let w = fb.w;
    let zbuf = &fb.zbuf;
    let v_1_5 = F32x4::splat(1.5);
    let v_045 = F32x4::splat(0.045);
    let v_0025 = F32x4::splat(0.0025);
    let v_one = F32x4::splat(1.0);
    let v_2_8 = F32x4::splat(2.8);
    let v_032 = F32x4::splat(0.32);

    let track_rows = fb.row_bounds_valid && fb.row_bounds.len() == fb.h;
    let hx = fb.w / 2;
    let track_right_slot = fb.row_bounds_quad && x0 >= hx;
    let track_left_only = !fb.row_bounds_quad || x1 <= hx;
    for y in y0..y1 {
        let prev = &zbuf[(y - 1) * w..y * w];
        let cur = &zbuf[y * w..(y + 1) * w];
        let next = &zbuf[(y + 1) * w..(y + 2) * w];
        let rgb_row = &mut fb.rgb[y * w * 3..(y + 1) * w * 3];
        let mut row_x0 = usize::MAX;
        let mut row_x1 = 0usize;
        let mut x = x0;
        while x + 4 <= x1 {
            let z = F32x4::load_slice(&cur[x..x + 4]);
            let fg = v_1_5.ge(z);
            if !fg.any() {
                x += 4;
                // Fast 16-pixel (full cache line) background skip across empty studio margins.
                while x + 16 <= x1 {
                    let z0 = F32x4::load_slice(&cur[x..x + 4]);
                    let z1 = F32x4::load_slice(&cur[x + 4..x + 8]);
                    let z2 = F32x4::load_slice(&cur[x + 8..x + 12]);
                    let z3 = F32x4::load_slice(&cur[x + 12..x + 16]);
                    if v_1_5.ge(z0.min(z1).min(z2.min(z3))).any() {
                        break;
                    }
                    x += 16;
                }
                while x + 8 <= x1 {
                    let z0 = F32x4::load_slice(&cur[x..x + 4]);
                    let z1 = F32x4::load_slice(&cur[x + 4..x + 8]);
                    if v_1_5.ge(z0.min(z1)).any() {
                        break;
                    }
                    x += 8;
                }
                continue;
            }
            if row_x0 == usize::MAX {
                row_x0 = x;
            }
            row_x1 = x + 4;
            let n0 = F32x4::load_slice(&cur[x - 1..x + 3]);
            let n1 = F32x4::load_slice(&cur[x + 1..x + 5]);
            let n2 = F32x4::load_slice(&prev[x..x + 4]);
            let n3 = F32x4::load_slice(&next[x..x + 4]);
            let n4 = F32x4::load_slice(&prev[x - 1..x + 3]);
            let n5 = F32x4::load_slice(&prev[x + 1..x + 5]);
            let n6 = F32x4::load_slice(&next[x - 1..x + 3]);
            let n7 = F32x4::load_slice(&next[x + 1..x + 5]);

            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            // Since `max_dz > 0.045` implies `max_dz > 0.0025`, one reduction rejects all inactive
            // blocks (`none` = ~60% of ISO foreground), and `active & !sil == ao & !sil`.
            let bg_edge = max_n.gt(v_1_5);
            let active = fg.and(bg_edge.or(max_dz.gt(v_0025))).lane_mask();
            if active.is_empty() {
                x += 4;
                continue;
            }
            let sil = fg.and(bg_edge.or(max_dz.gt(v_045))).lane_mask();
            let ao_only = active.and_not(sil);
            if ao_only.is_empty() {
                for lane in 0..4 {
                    if sil.lane(lane) {
                        let ci = (x + lane) * 3;
                        rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                        rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                        rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                    }
                }
                x += 4;
                continue;
            }
            let d0 = z - n0;
            let d1 = z - n1;
            let d2 = z - n2;
            let d3 = z - n3;
            let d4 = z - n4;
            let d5 = z - n5;
            let d6 = z - n6;
            let d7 = z - n7;
            let occl = d0.and_mask(d0.gt(v_0025))
                + d1.and_mask(d1.gt(v_0025))
                + d2.and_mask(d2.gt(v_0025))
                + d3.and_mask(d3.gt(v_0025))
                + d4.and_mask(d4.gt(v_0025))
                + d5.and_mask(d5.gt(v_0025))
                + d6.and_mask(d6.gt(v_0025))
                + d7.and_mask(d7.gt(v_0025));
            let factor_v = v_one - (occl * v_2_8).min(v_032);
            if sil.is_empty() {
                if ao_only.is_all() {
                    factor_v.scale_rgb4(&mut rgb_row[x * 3..x * 3 + 12]);
                } else {
                    let factors = factor_v.to_array();
                    for (lane, &factor) in factors.iter().enumerate() {
                        if ao_only.lane(lane) {
                            let ci = (x + lane) * 3;
                            rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                            rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                            rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                        }
                    }
                }
            } else {
                let factors = factor_v.to_array();
                for (lane, &factor) in factors.iter().enumerate() {
                    if sil.lane(lane) {
                        let ci = (x + lane) * 3;
                        rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                        rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                        rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                    } else if ao_only.lane(lane) {
                        let ci = (x + lane) * 3;
                        rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                        rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                        rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                    }
                }
            }
            x += 4;
        }
        while x < x1 {
            let z = cur[x];
            if z > 1.5 {
                x += 1;
                continue;
            }
            if row_x0 == usize::MAX {
                row_x0 = x;
            }
            row_x1 = x + 1;
            let n0 = cur[x - 1];
            let n1 = cur[x + 1];
            let n2 = prev[x];
            let n3 = next[x];
            let n4 = prev[x - 1];
            let n5 = prev[x + 1];
            let n6 = next[x - 1];
            let n7 = next[x + 1];
            let max_n = n0.max(n1).max(n2.max(n3)).max(n4.max(n5).max(n6.max(n7)));
            let min_n = n0.min(n1).min(n2.min(n3)).min(n4.min(n5).min(n6.min(n7)));
            let max_dz = z - min_n;
            if max_n > 1.5 || max_dz > 0.045 {
                let ci = x * 3;
                rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
            } else if max_dz > 0.0025 {
                let mut occl = 0.0f32;
                for nz in [n0, n1, n2, n3, n4, n5, n6, n7] {
                    let dz = z - nz;
                    if dz > 0.0025 {
                        occl += dz;
                    }
                }
                let factor = 1.0 - (occl * 2.8).min(0.32);
                let ci = x * 3;
                rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
            }
            x += 1;
        }
        if track_rows && row_x0 < row_x1 {
            let b = &mut fb.row_bounds[y];
            if track_right_slot {
                b.rx0 = b.rx0.min(row_x0 as u16);
                b.rx1 = b.rx1.max(row_x1 as u16);
            } else if track_left_only {
                b.lx0 = b.lx0.min(row_x0 as u16);
                b.lx1 = b.lx1.max(row_x1 as u16);
            } else {
                if row_x0 < hx {
                    b.lx0 = b.lx0.min(row_x0 as u16);
                    b.lx1 = b.lx1.max(row_x1.min(hx) as u16);
                }
                if row_x1 > hx {
                    b.rx0 = b.rx0.min(row_x0.max(hx) as u16);
                    b.rx1 = b.rx1.max(row_x1 as u16);
                }
            }
        }
    }
}

const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_LIT_PACKED: [u32; 288] = {
    let mut t = [0u32; 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = FIXED_LIT_LUT[s];
        t[s] = ((bits as u32) << 16) | (code as u32);
        s += 1;
    }
    t
};

// Fixed Huffman length symbol and its extra bits, in stream order.
const FIXED_LEN_LUT: [(u16, u8); 259] = {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
        115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let mut t = [(0u16, 0u8); 259];
    let mut len = 3usize;
    while len <= 258 {
        let mut li = 0usize;
        while li + 1 < 29 && (LEN_BASE[li + 1] as usize) <= len {
            li += 1;
        }
        let (code, bits) = FIXED_LIT_LUT[257 + li];
        let rem = len as u16 - LEN_BASE[li];
        t[len] = (code | (rem << bits), bits + LEN_EXTRA[li]);
        len += 1;
    }
    t
};

// The first three bytes already matched. Compare the rest a word at a time.
#[inline]
fn match_tail(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0;
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        let x = u64::from_le_bytes(x.try_into().expect("eight-byte chunk"));
        let y = u64::from_le_bytes(y.try_into().expect("eight-byte chunk"));
        if x != y {
            return i + ((x ^ y).trailing_zeros() / 8) as usize;
        }
        i += 8;
    }
    i + a[i..].iter().zip(&b[i..]).take_while(|(x, y)| x == y).count()
}

// Pack each distance code and its extra bits once per image.
#[inline(always)]
fn fixed_distance(dist: usize) -> (u32, u8) {
    // Exact O(1) RFC 1951 distance code via leading_zeros (for dist in 1..=32768)
    let d = (dist - 1) as u32;
    if d < 4 {
        (u32::from(rev_bits(d, 5)), 5)
    } else {
        let msb = 31 - d.leading_zeros();
        let extra = (msb - 1) as u8;
        let code = (msb << 1) + ((d >> extra) & 1);
        let rem = d & ((1u32 << extra) - 1);
        (u32::from(rev_bits(code, 5)) | (rem << 5), 5 + extra)
    }
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

/// Register-resident per-row writer operating inside `BitWriter::out`'s pre-reserved spare capacity.
struct RowBitWriter<'a> {
    bw: &'a mut BitWriter,
    bitbuf: u64,
    bitcnt: u8,
    base: *mut u8,
    len: usize,
    cap: usize,
}

impl<'a> RowBitWriter<'a> {
    #[inline(always)]
    fn start(bw: &'a mut BitWriter, stride: usize) -> Self {
        // Worst-case fixed-Huffman output for `stride` bytes is `ceil(stride * 9 / 8) + 8` bytes.
        let slack = stride * 2 + 32;
        bw.out.reserve(slack);
        let bitbuf = bw.bitbuf;
        let bitcnt = bw.bitcnt;
        let base = bw.out.as_mut_ptr();
        let len = bw.out.len();
        let cap = bw.out.capacity();
        Self { bw, bitbuf, bitcnt, base, len, cap }
    }

    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        debug_assert!(self.bitcnt < 32 && n <= 31);
        self.bitbuf |= u64::from(val) << self.bitcnt;
        self.bitcnt += n;
        debug_assert!(self.len + 4 <= self.cap);
        let word = (self.bitbuf as u32).to_le();
        // SAFETY: `RowBitWriter::start` reserved `stride * 2 + 32` bytes for the row,
        // leaving at least 4 writable bytes at `self.len` even on a speculative write.
        let dst = unsafe { self.base.add(self.len) };
        // SAFETY: `dst` points to 4 writable bytes within `bw.out`'s allocated capacity.
        unsafe { core::ptr::write_unaligned(dst.cast::<u32>(), word) };
        let shift = self.bitcnt & 32;
        self.len += (shift >> 3) as usize;
        self.bitbuf >>= shift;
        self.bitcnt &= 31;
    }

    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: usize) {
        let entry = FIXED_LIT_PACKED[sym];
        self.write_bits_lsb(entry & 0xFFFF, (entry >> 16) as u8);
    }

    #[inline(always)]
    fn write_fixed_lits2(&mut self, b0: u8, b1: u8) {
        let e0 = FIXED_LIT_PACKED[usize::from(b0)];
        let e1 = FIXED_LIT_PACKED[usize::from(b1)];
        let n0 = e0 >> 16;
        let n1 = e1 >> 16;
        self.write_bits_lsb((e0 & 0xFFFF) | ((e1 & 0xFFFF) << n0), (n0 + n1) as u8);
    }

    #[inline(always)]
    fn write_fixed_lits3(&mut self, b0: u8, b1: u8, b2: u8) {
        let e0 = FIXED_LIT_PACKED[usize::from(b0)];
        let e1 = FIXED_LIT_PACKED[usize::from(b1)];
        let e2 = FIXED_LIT_PACKED[usize::from(b2)];
        let n0 = e0 >> 16;
        let n1 = e1 >> 16;
        let n2 = e2 >> 16;
        let n01 = n0 + n1;
        self.write_bits_lsb(
            (e0 & 0xFFFF) | ((e1 & 0xFFFF) << n0) | ((e2 & 0xFFFF) << n01),
            (n01 + n2) as u8,
        );
    }

    #[inline(always)]
    fn write_match(&mut self, len: usize, (distance, dist_bits): (u32, u8)) {
        // A fixed length uses at most 13 bits and a distance at most 18 (total <= 31).
        let (code, bits) = FIXED_LEN_LUT[len];
        self.write_bits_lsb(u32::from(code) | (distance << bits), bits + dist_bits);
    }

    #[inline(always)]
    fn emit_zero_run(&mut self, mut rem: usize, run_distance: (u32, u8)) {
        let (c258, b258) = FIXED_LEN_LUT[258];
        let m1 = u32::from(c258) | (run_distance.0 << b258);
        let b1 = b258 + run_distance.1;
        let m2 = m1 | (m1 << b1);
        let b2 = b1 * 2;
        while rem > 516 {
            self.write_bits_lsb(m2, b2);
            rem -= 516;
        }
        while rem > 258 {
            self.write_bits_lsb(m1, b1);
            rem -= 258;
        }
        if rem >= 3 {
            self.write_match(rem, run_distance);
        } else {
            for _ in 0..rem {
                self.write_fixed_lit(0);
            }
        }
    }

    #[inline(always)]
    fn finish_row(self) {
        self.bw.bitbuf = self.bitbuf;
        self.bw.bitcnt = self.bitcnt;
        // SAFETY: bytes `0..self.len` are initialized and `self.len <= self.cap == bw.out.capacity()`.
        unsafe { self.bw.out.set_len(self.len) };
    }
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }
    fn flush_tail(&mut self) {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf = 0;
            self.bitcnt = 0;
        }
    }
}

#[inline(never)]
fn deflate_row(
    bw: &mut BitWriter,
    cur_row: &[u8],
    prev_row: Option<&[u8]>,
    row_distance: Option<(u32, u8)>,
    run_distance: (u32, u8),
) {
    let row_end = cur_row.len();
    let mut rb = RowBitWriter::start(bw, row_end - 1);
    let cur_ptr = cur_row.as_ptr();
    let mut i = 1usize;
    if let (Some(prev_row), Some(distance)) = (prev_row, row_distance) {
        assert_eq!(prev_row.len(), row_end);
        let prev_ptr = prev_row.as_ptr();
        while i + 7 <= row_end {
            // SAFETY: `1 <= i` and `i + 7 <= row_end == cur_row.len()` guarantees 8 readable bytes at `i - 1`.
            let cp = unsafe { cur_ptr.add(i - 1) };
            // SAFETY: `cp` points to 8 readable bytes inside `cur_row`.
            let cur64 = u64::from_le(unsafe { core::ptr::read_unaligned(cp.cast::<u64>()) });
            let mut cur = cur64 as u32;
            if cur != cur.rotate_left(8) {
                // SAFETY: `prev_row.len() == row_end` guarantees 8 readable bytes at `i - 1`.
                let pp = unsafe { prev_ptr.add(i - 1) };
                // SAFETY: `pp` points to 8 readable bytes inside `prev_row`.
                let prev64 = u64::from_le(unsafe { core::ptr::read_unaligned(pp.cast::<u64>()) });
                let diff64 = cur64 ^ prev64;
                if ((diff64 as u32) >> 8) == 0 {
                    let end = row_end.min(i + 258);
                    let len = 3 + match_tail(&cur_row[i + 3..end], &prev_row[i + 3..end]);
                    rb.write_match(len, distance);
                    i += len;
                    continue;
                }
                let cur1 = (cur64 >> 8) as u32;
                if cur1 == cur1.rotate_left(8) {
                    rb.write_fixed_lit(((cur >> 8) & 0xFF) as usize);
                    i += 1;
                    cur = cur1;
                } else if ((diff64 >> 16) & 0x00FF_FFFF) == 0 {
                    rb.write_fixed_lit(((cur >> 8) & 0xFF) as usize);
                    i += 1;
                    let end = row_end.min(i + 258);
                    let len = 3 + match_tail(&cur_row[i + 3..end], &prev_row[i + 3..end]);
                    rb.write_match(len, distance);
                    i += len;
                    continue;
                } else {
                    let cur2 = (cur64 >> 16) as u32;
                    if cur2 == cur2.rotate_left(8) {
                        rb.write_fixed_lits2((cur >> 8) as u8, (cur >> 16) as u8);
                        i += 2;
                        cur = cur2;
                    } else if ((diff64 >> 24) & 0x00FF_FFFF) == 0 {
                        rb.write_fixed_lits2((cur >> 8) as u8, (cur >> 16) as u8);
                        i += 2;
                        let end = row_end.min(i + 258);
                        let len = 3 + match_tail(&cur_row[i + 3..end], &prev_row[i + 3..end]);
                        rb.write_match(len, distance);
                        i += len;
                        continue;
                    } else {
                        rb.write_fixed_lits3(
                            (cur >> 8) as u8,
                            (cur >> 16) as u8,
                            (cur >> 24) as u8,
                        );
                        i += 3;
                        continue;
                    }
                }
            }
            if cur == 0 {
                let len = 3 + crate::simd::count_zero_bytes(&cur_row[i + 3..row_end]);
                i += len;
                rb.emit_zero_run(len, run_distance);
            } else {
                let end = row_end.min(i + 258);
                let len = 3 + crate::simd::count_byte_run(&cur_row[i + 3..end], cur as u8);
                i += len;
                rb.write_match(len, run_distance);
            }
        }
        while i + 3 <= row_end {
            // SAFETY: `1 <= i` and `i + 3 <= row_end == cur_row.len()` guarantees 4 readable bytes at `i - 1`.
            let cp = unsafe { cur_ptr.add(i - 1) };
            // SAFETY: `cp` points to 4 readable bytes inside `cur_row`.
            let cur = u32::from_le(unsafe { core::ptr::read_unaligned(cp.cast::<u32>()) });
            if cur == cur.rotate_left(8) {
                if cur == 0 {
                    let len = 3 + crate::simd::count_zero_bytes(&cur_row[i + 3..row_end]);
                    i += len;
                    rb.emit_zero_run(len, run_distance);
                } else {
                    let end = row_end.min(i + 258);
                    let len = 3 + crate::simd::count_byte_run(&cur_row[i + 3..end], cur as u8);
                    i += len;
                    rb.write_match(len, run_distance);
                }
                continue;
            }
            // SAFETY: `prev_row.len() == row_end` guarantees 4 readable bytes at `i - 1`.
            let pp = unsafe { prev_ptr.add(i - 1) };
            // SAFETY: `pp` points to 4 readable bytes inside `prev_row`.
            let prev = u32::from_le(unsafe { core::ptr::read_unaligned(pp.cast::<u32>()) });
            if ((prev ^ cur) >> 8) == 0 {
                let end = row_end.min(i + 258);
                let len = 3 + match_tail(&cur_row[i + 3..end], &prev_row[i + 3..end]);
                rb.write_match(len, distance);
                i += len;
                continue;
            }
            rb.write_fixed_lit(((cur >> 8) & 0xFF) as usize);
            i += 1;
        }
    } else {
        while i + 3 <= row_end {
            // SAFETY: `1 <= i` and `i + 3 <= row_end == cur_row.len()` guarantees 4 readable bytes at `i - 1`.
            let cp = unsafe { cur_ptr.add(i - 1) };
            // SAFETY: `cp` points to 4 readable bytes inside `cur_row`.
            let cur = u32::from_le(unsafe { core::ptr::read_unaligned(cp.cast::<u32>()) });
            if cur == cur.rotate_left(8) {
                if cur == 0 {
                    let len = 3 + crate::simd::count_zero_bytes(&cur_row[i + 3..row_end]);
                    i += len;
                    rb.emit_zero_run(len, run_distance);
                } else {
                    let end = row_end.min(i + 258);
                    let len = 3 + crate::simd::count_byte_run(&cur_row[i + 3..end], cur as u8);
                    i += len;
                    rb.write_match(len, run_distance);
                }
                continue;
            }
            rb.write_fixed_lit(((cur >> 8) & 0xFF) as usize);
            i += 1;
        }
    }
    for &byte in &cur_row[i..] {
        rb.write_fixed_lit(usize::from(byte));
    }
    rb.finish_row();
}

#[inline(always)]
fn adler32_zero_tail(adler: u32, prefix: &[u8], zero_count: usize) -> u32 {
    let mut s1 = adler & 0xFFFF;
    let mut s2 = adler >> 16;
    for &b in prefix {
        s1 += u32::from(b);
        if s1 >= 65521 {
            s1 -= 65521;
        }
        s2 += s1;
        if s2 >= 65521 {
            s2 -= 65521;
        }
    }
    let s2 = (u64::from(s2) + (zero_count as u64) * u64::from(s1)) % 65521;
    ((s2 as u32) << 16) | s1
}

/// Bit-exact O(1) deflate emission for a scanline identical to `prev_row` whose bytes
/// from index 5 onward are all zero (e.g. consecutive transparent or studio-bg rows).
#[inline(always)]
fn deflate_identical_zero_tail_row(
    bw: &mut BitWriter,
    stride: usize,
    row_distance: (u32, u8),
    run_distance: (u32, u8),
) {
    let mut rb = RowBitWriter::start(bw, 64 + (stride >> 5));
    rb.write_match(258, row_distance);
    rb.emit_zero_run(stride - 258, run_distance);
    rb.finish_row();
}

/// Bit-exact O(1) deflate emission for a quad divider-only scanline identical to `prev_row`,
/// where bytes are zero except the row prefix (`1..5`) and 6–8 divider bytes at `div_pos`.
#[inline(always)]
fn deflate_identical_divider_row(
    bw: &mut BitWriter,
    stride: usize,
    div_pos: usize,
    row_distance: (u32, u8),
    run_distance: (u32, u8),
) {
    let row_end = stride + 1;
    let mut rb = RowBitWriter::start(bw, 96 + (stride >> 5));
    rb.write_match(258, row_distance);
    rb.emit_zero_run(div_pos - 259, run_distance);
    rb.write_match(258, row_distance);
    rb.emit_zero_run(row_end - (div_pos + 258), run_distance);
    rb.finish_row();
}

#[inline(always)]
fn clear_row_outside(px_bytes: &mut [u8], old_nz: (usize, usize), new_lo: usize, new_hi: usize) {
    if old_nz.0 < old_nz.1 {
        if old_nz.0 < new_lo {
            let e = old_nz.1.min(new_lo);
            px_bytes[old_nz.0..e].fill(0);
        }
        if old_nz.1 > new_hi {
            let s = old_nz.0.max(new_hi);
            px_bytes[s..old_nz.1].fill(0);
        }
    }
}

/// Zero-dependency pure-Rust L1-streaming PNG encoder (2-row ring buffer = ~3 KB instead of 786 KB!).
/// Combines SIMD PNG Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE + incremental Adler-32 in one L1-hot pass.
#[inline(never)]
fn encode_png(fb: &Framebuffer) -> Vec<u8> {
    let (w, h) = (fb.w as u32, fb.h as u32);
    let channels = if fb.alpha.is_empty() { 3 } else { 4 };
    let row_len = fb.w * channels;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let row_distance = (stride <= 32768).then(|| fixed_distance(stride));
    let run_distance = fixed_distance(1);

    // A zero sentinel before the Sub tag (1) prevents a run at the
    // start of a row without excluding the tag from previous-row matches.
    let mut cur_row = vec![0u8; stride + 1];
    let mut prev_row = vec![0u8; stride + 1];
    // Conservative `[lo, hi)` dirty byte range within `row[1..]` (`px_bytes`, starting at byte 3
    // for RGB and byte 0 for RGBA) so horizontal dirty-span encoding avoids redundant `fill(0)`.
    let mut cur_nz = (0usize, 0usize);
    let mut prev_nz = (0usize, 0usize);

    // Write PNG signature + IHDR + IDAT header directly into the output buffer to avoid copying zlib.
    let mut bw = BitWriter::new(raw_len / 6 + 128);
    bw.out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = if channels == 4 { 6 } else { 2 }; // RGBA or RGB
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_png_chunk(&mut bw.out, b"IHDR", &ihdr);
    let idat_len_pos = bw.out.len();
    bw.out.extend_from_slice(&[0, 0, 0, 0, b'I', b'D', b'A', b'T']);
    let zlib_start = bw.out.len();

    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    let mut adler = 1u32;
    let has_valid_bounds = (fb.row_bounds_valid && fb.row_bounds.len() == fb.h) || !fb.dirty_overflow;
    let can_use_bounds = has_valid_bounds
        && if channels == 4 { fb.alpha_valid } else { fb.bg_valid };
    let can_skip_clean = can_use_bounds && stride >= 261 && row_distance.is_some();
    let hx = fb.w / 2;
    let hy = fb.h / 2;
    let div_pos = 2 + hx * channels;
    let can_o1_quad_div = fb.dirty_quad_dividers
        && hx >= 2
        && hx + 2 <= fb.w
        && div_pos >= 262
        && (stride + 1) >= div_pos + 261;
    let inv_h = 1.0f32 / (fb.h.max(1) as f32);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CleanPrev {
        None,
        Plain(u8, u8, u8),
        QuadDiv(u8, u8, u8),
    }
    let mut prev_clean = CleanPrev::None;
    const QUAD_DIV_RGBA: [u8; 8] = [196, 204, 218, 255, 60, 52, 38, 1];

    for y in 0..(h as usize) {
        let span = if can_use_bounds { fb.row_dirty_span(y) } else { Some((0, fb.w)) };

        // Fast path A: completely clean scanline (no geometry/labels on this row).
        if span.is_none() && !(fb.dirty_quad_dividers && y == hy) {
            if !fb.dirty_quad_dividers && can_skip_clean {
                if channels == 4 {
                    if let (Some(dist), CleanPrev::Plain(..)) = (row_distance, prev_clean) {
                        adler = adler32_zero_tail(adler, &[1], stride - 1);
                        deflate_identical_zero_tail_row(&mut bw, stride, dist, run_distance);
                        continue;
                    }
                    let row = &mut cur_row[1..];
                    row[0] = 1;
                    clear_row_outside(&mut row[1..], cur_nz, 0, 0);
                    cur_nz = (0, 0);
                    adler = adler32_zero_tail(adler, &[1], stride - 1);
                    deflate_row(
                        &mut bw,
                        &cur_row,
                        (y > 0).then_some(prev_row.as_slice()),
                        row_distance,
                        run_distance,
                    );
                    std::mem::swap(&mut prev_row, &mut cur_row);
                    std::mem::swap(&mut prev_nz, &mut cur_nz);
                    prev_clean = CleanPrev::Plain(0, 0, 0);
                    continue;
                } else {
                    let bg = Framebuffer::studio_bg_rgb(y, inv_h);
                    if let Some(dist) = row_distance {
                        if prev_clean == CleanPrev::Plain(bg.0, bg.1, bg.2) {
                            adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], stride - 4);
                            deflate_identical_zero_tail_row(&mut bw, stride, dist, run_distance);
                            continue;
                        }
                    }
                    let row = &mut cur_row[1..];
                    row[0] = 1;
                    row[1] = bg.0;
                    row[2] = bg.1;
                    row[3] = bg.2;
                    clear_row_outside(&mut row[1..], cur_nz, 3, 3);
                    cur_nz = (3, 3);
                    adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], stride - 4);
                    deflate_row(
                        &mut bw,
                        &cur_row,
                        (y > 0).then_some(prev_row.as_slice()),
                        row_distance,
                        run_distance,
                    );
                    std::mem::swap(&mut prev_row, &mut cur_row);
                    std::mem::swap(&mut prev_nz, &mut cur_nz);
                    prev_clean = CleanPrev::Plain(bg.0, bg.1, bg.2);
                    continue;
                }
            } else if fb.dirty_quad_dividers && can_skip_clean && can_o1_quad_div {
                if channels == 4 {
                    let tail_zeros = (fb.w - hx - 2) * 4;
                    adler = adler32_zero_tail(adler, &[1], hx * 4);
                    adler = adler32_zero_tail(adler, &QUAD_DIV_RGBA, tail_zeros);
                    if let (Some(dist), CleanPrev::QuadDiv(..)) = (row_distance, prev_clean) {
                        deflate_identical_divider_row(&mut bw, stride, div_pos, dist, run_distance);
                        continue;
                    }
                    let row = &mut cur_row[1..];
                    row[0] = 1;
                    let d0 = hx * 4;
                    let d1 = d0 + 8;
                    clear_row_outside(&mut row[1..], cur_nz, d0, d1);
                    row[1 + d0..1 + d1].copy_from_slice(&QUAD_DIV_RGBA);
                    cur_nz = (d0, d1);
                    deflate_row(
                        &mut bw,
                        &cur_row,
                        (y > 0).then_some(prev_row.as_slice()),
                        row_distance,
                        run_distance,
                    );
                    std::mem::swap(&mut prev_row, &mut cur_row);
                    std::mem::swap(&mut prev_nz, &mut cur_nz);
                    prev_clean = CleanPrev::QuadDiv(0, 0, 0);
                    continue;
                } else {
                    let bg = Framebuffer::studio_bg_rgb(y, inv_h);
                    let div_rgb = [
                        196u8.wrapping_sub(bg.0),
                        204u8.wrapping_sub(bg.1),
                        218u8.wrapping_sub(bg.2),
                        bg.0.wrapping_sub(196),
                        bg.1.wrapping_sub(204),
                        bg.2.wrapping_sub(218),
                    ];
                    let left_zeros = hx * 3 - 3;
                    let right_zeros = (fb.w - hx - 2) * 3;
                    adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], left_zeros);
                    adler = adler32_zero_tail(adler, &div_rgb, right_zeros);
                    if let Some(dist) = row_distance {
                        if prev_clean == CleanPrev::QuadDiv(bg.0, bg.1, bg.2) {
                            deflate_identical_divider_row(
                                &mut bw,
                                stride,
                                div_pos,
                                dist,
                                run_distance,
                            );
                            continue;
                        }
                    }
                    let row = &mut cur_row[1..];
                    row[0] = 1;
                    row[1] = bg.0;
                    row[2] = bg.1;
                    row[3] = bg.2;
                    let d0 = hx * 3;
                    let d1 = d0 + 6;
                    clear_row_outside(&mut row[1..], cur_nz, d0, d1);
                    row[1 + d0..1 + d1].copy_from_slice(&div_rgb);
                    cur_nz = (d0, d1);
                    deflate_row(
                        &mut bw,
                        &cur_row,
                        (y > 0).then_some(prev_row.as_slice()),
                        row_distance,
                        run_distance,
                    );
                    std::mem::swap(&mut prev_row, &mut cur_row);
                    std::mem::swap(&mut prev_nz, &mut cur_nz);
                    prev_clean = CleanPrev::QuadDiv(bg.0, bg.1, bg.2);
                    continue;
                }
            }
        }
        prev_clean = CleanPrev::None;

        let row = &mut cur_row[1..];
        row[0] = 1;
        let start = y * fb.w;
        let rgb = &fb.rgb[start * 3..(start + fb.w) * 3];

        // Fast path B1: dual-panel quad row with clean gap around the center divider `hx`.
        let dual_span = if can_use_bounds
            && fb.row_bounds_valid
            && fb.row_bounds_quad
            && !(fb.dirty_quad_dividers && y == hy)
            && hx >= 2
            && hx + 2 <= fb.w
        {
            let rs = fb.row_bounds[y];
            if rs.lx0 < rs.lx1 && rs.rx0 < rs.rx1 {
                let l_start = usize::from(rs.lx0);
                let l_end = (usize::from(rs.lx1) + 1).min(fb.w);
                let r_start = usize::from(rs.rx0);
                let r_end = (usize::from(rs.rx1) + 1).min(fb.w);
                if fb.dirty_quad_dividers {
                    (l_end + 8 <= hx && hx + 10 <= r_start).then_some((l_start, l_end, r_start, r_end))
                } else {
                    (l_end + 16 <= r_start).then_some((l_start, l_end, r_start, r_end))
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((l_start, l_end, r_start, r_end)) = dual_span {
            let lb0 = l_start * channels;
            let lb1 = l_end * channels;
            let rb0 = r_start * channels;
            let rb1 = r_end * channels;
            // Clear stale bytes outside `[lb0..lb1]` and `[rb0..rb1]` (and divider if present).
            clear_row_outside(&mut row[1..], cur_nz, lb0, rb1);
            if fb.dirty_quad_dividers {
                let d0 = hx * channels;
                let d1 = d0 + channels * 2;
                if cur_nz.0 < cur_nz.1 {
                    let g0_s = lb1.max(cur_nz.0);
                    let g0_e = d0.min(cur_nz.1);
                    if g0_s < g0_e {
                        row[1 + g0_s..1 + g0_e].fill(0);
                    }
                    let g1_s = d1.max(cur_nz.0);
                    let g1_e = rb0.min(cur_nz.1);
                    if g1_s < g1_e {
                        row[1 + g1_s..1 + g1_e].fill(0);
                    }
                }
                if channels == 4 {
                    crate::simd::sub_filter_rgba_row(
                        &rgb[l_start * 3..l_end * 3],
                        &fb.alpha[start + l_start..start + l_end],
                        &mut row[1 + lb0..1 + lb1],
                    );
                    row[1 + d0..1 + d1].copy_from_slice(&QUAD_DIV_RGBA);
                    crate::simd::sub_filter_rgba_row(
                        &rgb[r_start * 3..r_end * 3],
                        &fb.alpha[start + r_start..start + r_end],
                        &mut row[1 + rb0..1 + rb1],
                    );
                    cur_nz = (lb0, rb1);
                    adler = adler32_zero_tail(adler, &[1], lb0);
                    adler = checksum::adler32(adler, &row[1 + lb0..1 + lb1]);
                    adler = adler32_zero_tail(adler, &[], d0 - lb1);
                    adler = adler32_zero_tail(adler, &QUAD_DIV_RGBA, rb0 - d1);
                    adler = checksum::adler32(adler, &row[1 + rb0..1 + rb1]);
                    adler = adler32_zero_tail(adler, &[], row_len - rb1);
                } else {
                    let bg = Framebuffer::studio_bg_rgb(y, inv_h);
                    let div_rgb = [
                        196u8.wrapping_sub(bg.0),
                        204u8.wrapping_sub(bg.1),
                        218u8.wrapping_sub(bg.2),
                        bg.0.wrapping_sub(196),
                        bg.1.wrapping_sub(204),
                        bg.2.wrapping_sub(218),
                    ];
                    if l_start >= 2 {
                        row[1] = bg.0;
                        row[2] = bg.1;
                        row[3] = bg.2;
                        let sub_lo = (l_start - 1) * 3;
                        crate::simd::sub_filter_rgb_row(
                            &rgb[sub_lo..lb1],
                            &mut row[1 + sub_lo..1 + lb1],
                        );
                        row[1 + sub_lo] = 0;
                        row[1 + sub_lo + 1] = 0;
                        row[1 + sub_lo + 2] = 0;
                        adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], lb0 - 3);
                        adler = checksum::adler32(adler, &row[1 + lb0..1 + lb1]);
                    } else {
                        crate::simd::sub_filter_rgb_row(&rgb[..lb1], &mut row[1..1 + lb1]);
                        adler = checksum::adler32(adler, &row[..1 + lb1]);
                    }
                    row[1 + d0..1 + d1].copy_from_slice(&div_rgb);
                    let r_sub_lo = (r_start - 1) * 3;
                    crate::simd::sub_filter_rgb_row(
                        &rgb[r_sub_lo..rb1],
                        &mut row[1 + r_sub_lo..1 + rb1],
                    );
                    row[1 + r_sub_lo] = 0;
                    row[1 + r_sub_lo + 1] = 0;
                    row[1 + r_sub_lo + 2] = 0;
                    cur_nz = (lb0.max(3), rb1);
                    adler = adler32_zero_tail(adler, &[], d0 - lb1);
                    adler = adler32_zero_tail(adler, &div_rgb, rb0 - d1);
                    adler = checksum::adler32(adler, &row[1 + rb0..1 + rb1]);
                    adler = adler32_zero_tail(adler, &[], row_len - rb1);
                }
            } else {
                if cur_nz.0 < cur_nz.1 {
                    let g_s = lb1.max(cur_nz.0);
                    let g_e = rb0.min(cur_nz.1);
                    if g_s < g_e {
                        row[1 + g_s..1 + g_e].fill(0);
                    }
                }
                if channels == 4 {
                    crate::simd::sub_filter_rgba_row(
                        &rgb[l_start * 3..l_end * 3],
                        &fb.alpha[start + l_start..start + l_end],
                        &mut row[1 + lb0..1 + lb1],
                    );
                    crate::simd::sub_filter_rgba_row(
                        &rgb[r_start * 3..r_end * 3],
                        &fb.alpha[start + r_start..start + r_end],
                        &mut row[1 + rb0..1 + rb1],
                    );
                    cur_nz = (lb0, rb1);
                    adler = adler32_zero_tail(adler, &[1], lb0);
                    adler = checksum::adler32(adler, &row[1 + lb0..1 + lb1]);
                    adler = adler32_zero_tail(adler, &[], rb0 - lb1);
                    adler = checksum::adler32(adler, &row[1 + rb0..1 + rb1]);
                    adler = adler32_zero_tail(adler, &[], row_len - rb1);
                } else {
                    let bg = Framebuffer::studio_bg_rgb(y, inv_h);
                    if l_start >= 2 {
                        row[1] = bg.0;
                        row[2] = bg.1;
                        row[3] = bg.2;
                        let sub_lo = (l_start - 1) * 3;
                        crate::simd::sub_filter_rgb_row(
                            &rgb[sub_lo..lb1],
                            &mut row[1 + sub_lo..1 + lb1],
                        );
                        row[1 + sub_lo] = 0;
                        row[1 + sub_lo + 1] = 0;
                        row[1 + sub_lo + 2] = 0;
                        adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], lb0 - 3);
                        adler = checksum::adler32(adler, &row[1 + lb0..1 + lb1]);
                    } else {
                        crate::simd::sub_filter_rgb_row(&rgb[..lb1], &mut row[1..1 + lb1]);
                        adler = checksum::adler32(adler, &row[..1 + lb1]);
                    }
                    let r_sub_lo = (r_start - 1) * 3;
                    crate::simd::sub_filter_rgb_row(
                        &rgb[r_sub_lo..rb1],
                        &mut row[1 + r_sub_lo..1 + rb1],
                    );
                    row[1 + r_sub_lo] = 0;
                    row[1 + r_sub_lo + 1] = 0;
                    row[1 + r_sub_lo + 2] = 0;
                    cur_nz = (lb0.max(3), rb1);
                    adler = adler32_zero_tail(adler, &[], rb0 - lb1);
                    adler = checksum::adler32(adler, &row[1 + rb0..1 + rb1]);
                    adler = adler32_zero_tail(adler, &[], row_len - rb1);
                }
            }
        } else {
        // Fast path B2: foreground row with clean left/right horizontal margins.
        let active_span = if can_use_bounds && !(fb.dirty_quad_dividers && y == hy) {
            let (mut x0, mut x1) = span.unwrap_or((0, fb.w));
            if fb.dirty_quad_dividers {
                x0 = x0.min(hx);
                x1 = x1.max((hx + 1).min(fb.w));
            }
            let end_x = (x1 + 1).min(fb.w);
            let min_x = x0.min(end_x);
            if min_x < end_x && (min_x >= 2 || end_x + 16 <= fb.w) {
                Some((min_x, end_x))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((min_x, end_x)) = active_span {
            if channels == 4 {
                let b0 = min_x * 4;
                let b1 = end_x * 4;
                clear_row_outside(&mut row[1..], cur_nz, b0, b1);
                crate::simd::sub_filter_rgba_row(
                    &rgb[min_x * 3..end_x * 3],
                    &fb.alpha[start + min_x..start + end_x],
                    &mut row[1 + b0..1 + b1],
                );
                cur_nz = (b0, b1);
                adler = adler32_zero_tail(adler, &[1], b0);
                adler = checksum::adler32(adler, &row[1 + b0..1 + b1]);
                adler = adler32_zero_tail(adler, &[], row_len - b1);
            } else if min_x >= 2 {
                let bg = Framebuffer::studio_bg_rgb(y, inv_h);
                let b0 = min_x * 3;
                let b1 = end_x * 3;
                clear_row_outside(&mut row[1..], cur_nz, b0, b1);
                row[1] = bg.0;
                row[2] = bg.1;
                row[3] = bg.2;
                let sub_lo = (min_x - 1) * 3;
                crate::simd::sub_filter_rgb_row(
                    &rgb[sub_lo..b1],
                    &mut row[1 + sub_lo..1 + b1],
                );
                // Pixel `min_x - 1` is pure background (`bg - bg = 0`).
                row[1 + sub_lo] = 0;
                row[1 + sub_lo + 1] = 0;
                row[1 + sub_lo + 2] = 0;
                cur_nz = (b0, b1);
                adler = adler32_zero_tail(adler, &[1, bg.0, bg.1, bg.2], b0 - 3);
                adler = checksum::adler32(adler, &row[1 + b0..1 + b1]);
                adler = adler32_zero_tail(adler, &[], row_len - b1);
            } else {
                let b1 = end_x * 3;
                clear_row_outside(&mut row[1..], cur_nz, 3, b1);
                crate::simd::sub_filter_rgb_row(&rgb[..b1], &mut row[1..1 + b1]);
                cur_nz = (3, b1);
                adler = checksum::adler32(adler, &row[..1 + b1]);
                adler = adler32_zero_tail(adler, &[], row_len - b1);
            }
        } else {
            // 1. SIMD Sub-filter full scanline into L1-resident `cur_row`
            if channels == 4 {
                crate::simd::sub_filter_rgba_row(rgb, &fb.alpha[start..start + fb.w], &mut row[1..]);
                cur_nz = (0, row_len);
            } else {
                crate::simd::sub_filter_rgb_row(rgb, &mut row[1..]);
                cur_nz = (3.min(row_len), row_len);
            }
            // 2. Include the filter byte in the checksum of the uncompressed stream.
            adler = checksum::adler32(adler, row);
        }
        }

        // 3. Deflate `cur_row` directly from L1 cache (RLE dist=1 + prev-scanline dist=stride)
        deflate_row(
            &mut bw,
            &cur_row,
            (y > 0).then_some(prev_row.as_slice()),
            row_distance,
            run_distance,
        );
        std::mem::swap(&mut prev_row, &mut cur_row);
        std::mem::swap(&mut prev_nz, &mut cur_nz);
    }

    bw.write_fixed_lit(256); // End of block
    bw.flush_tail();
    bw.out.extend_from_slice(&adler.to_be_bytes());

    let mut png = bw.out;
    let zlib_len = png.len() - zlib_start;
    png[idat_len_pos..idat_len_pos + 4].copy_from_slice(&(zlib_len as u32).to_be_bytes());
    let crc = checksum::crc32(b"IDAT", &png[zlib_start..]);
    png.extend_from_slice(&crc.to_be_bytes());
    // Constant IEND chunk (length 0 + "IEND" + IEEE CRC32 0xae426082).
    png.extend_from_slice(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = checksum::crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String
/// (using metres for dimension labels).
pub fn render_blueprint_svg_string(mesh: &PolyMesh, title: &str) -> Result<String, String> {
    render_blueprint_svg_string_with_unit(mesh, title, crate::units::Unit::Meter)
}

/// Render a crisp vector 1200x900 orthographic + isometric SVG technical blueprint into a String,
/// labeling dimensions and volume with `unit`.
pub fn render_blueprint_svg_string_with_unit(
    mesh: &PolyMesh,
    title: &str,
    unit: crate::units::Unit,
) -> Result<String, String> {
    use std::fmt::Write as _;
    let unit_sym = unit.symbol();
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot draw blueprint of empty mesh".into());
    }
    let cos_thresh = 22.0f64.to_radians().cos();
    let crate::invariants::BlueprintMeshData {
        size: sz,
        volume,
        genus,
        watertight,
        face_normals,
        feature_edges,
        smooth_edges,
    } = crate::invariants::MeshInvariants::compute_for_blueprint(mesh, cos_thresh);

    let w = 1200.0f64;
    let h = 900.0f64;
    let mut svg = String::with_capacity(feature_edges.len() * 240 + smooth_edges.len() * 16 + 4096);
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="1200" height="900">
<rect width="{w}" height="{h}" fill="#f8fafc"/>
<rect x="20" y="20" width="1160" height="860" fill="none" stroke="#1e293b" stroke-width="2"/>
<line x1="600" y1="20" x2="600" y2="880" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<line x1="20" y1="450" x2="1180" y2="450" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="6,4"/>
<defs><marker id="arr" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/></marker></defs>
"##
    );

    type BlueprintView<'a> = (&'a str, OrthoCam, (f64, f64, f64, f64), Option<(f64, f64)>);
    let views: [BlueprintView<'_>; 4] = [
        ("FRONT (X-Z)", OrthoCam::from_dir(Vec3::new(0.0, 1.0, 0.0), Vec3::Z), (20.0, 20.0, 580.0, 430.0), Some((sz.x, sz.z))),
        ("RIGHT (Y-Z)", OrthoCam::from_dir(Vec3::new(-1.0, 0.0, 0.0), Vec3::Z), (600.0, 20.0, 580.0, 430.0), Some((sz.y, sz.z))),
        ("TOP (X-Y)", OrthoCam::from_dir(Vec3::new(0.0, 0.0, -1.0), Vec3::Y), (20.0, 450.0, 580.0, 430.0), Some((sz.x, sz.y))),
        ("ISOMETRIC 3/4", OrthoCam::from_dir(Vec3::new(-1.0, 1.0, -0.78), Vec3::Z), (600.0, 450.0, 580.0, 340.0), None),
    ];

    let mut proj_uv: Vec<[f64; 2]> = vec![[0.0; 2]; mesh.verts.len()];
    let mut face_sign: Vec<u8> = if smooth_edges.is_empty() {
        Vec::new()
    } else {
        vec![0u8; face_normals.len()]
    };

    for (label, cam, (vx, vy, vw, vh), dims) in &views {
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for (p, dst) in mesh.verts.iter().zip(&mut proj_uv) {
            let u = p.dot(cam.right);
            let v = p.dot(cam.up);
            *dst = [u, v];
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
        let u_mid = 0.5 * (u_min + u_max);
        let v_mid = 0.5 * (v_min + v_max);
        let u_span = (u_max - u_min).max(1e-4);
        let v_span = (v_max - v_min).max(1e-4);
        let avail_w = if dims.is_some() { vw - 120.0 } else { vw - 50.0 };
        let avail_h = if dims.is_some() { vh - 105.0 } else { vh - 60.0 };
        let scale = (avail_w.max(40.0) / u_span).min(avail_h.max(40.0) / v_span);
        let cx = vx + if dims.is_some() { 0.46 * vw } else { 0.5 * vw };
        let cy = vy + if dims.is_some() { 0.48 * vh } else { 0.52 * vh };

        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700" fill="#475569">{label}</text>"##,
            vx + 16.0,
            vy + 26.0
        );

        // Dimensions span the whole projected model, not only the lines drawn (#188).
        let min_x = cx + (u_min - u_mid) * scale;
        let max_x = cx + (u_max - u_mid) * scale;
        let min_y = cy - (v_max - v_mid) * scale;
        let max_y = cy - (v_min - v_mid) * scale;

        if !smooth_edges.is_empty() {
            for (n, dst) in face_normals.iter().zip(&mut face_sign) {
                let s = n.dot(cam.fwd);
                // 0: s < -1e-9, 1: -1e-9 <= s <= 1e-9, 2: s > 1e-9, 4: NaN
                *dst = if s > 1e-9 {
                    2
                } else if s < -1e-9 {
                    0
                } else if s.is_nan() {
                    4
                } else {
                    1
                };
            }
        }

        svg.push_str(r##"<g stroke="#0f172a" stroke-width="1.35" stroke-linecap="round">"##);
        let mut emit_edge = |ui: u32, vi: u32| {
            let [au, av] = proj_uv[ui as usize];
            let [bu, bv] = proj_uv[vi as usize];
            let x0 = cx + (au - u_mid) * scale;
            let y0 = cy - (av - v_mid) * scale;
            let x1 = cx + (bu - u_mid) * scale;
            let y1 = cy - (bv - v_mid) * scale;
            let dx = x1 - x0;
            let dy = y1 - y0;
            let d2 = dx * dx + dy * dy;
            let visible = if d2 > 0.090001 && d2.is_finite() {
                true
            } else if d2 < 0.089999 {
                false
            } else {
                dx.hypot(dy) > 0.3
            };
            if visible {
                svg.push_str(r#"<line x1=""#);
                crate::export::push_fixed2_str(&mut svg, x0);
                svg.push_str(r#"" y1=""#);
                crate::export::push_fixed2_str(&mut svg, y0);
                svg.push_str(r#"" x2=""#);
                crate::export::push_fixed2_str(&mut svg, x1);
                svg.push_str(r#"" y2=""#);
                crate::export::push_fixed2_str(&mut svg, y1);
                svg.push_str(r#""/>"#);
            }
        };

        for &(ui, vi) in &feature_edges {
            emit_edge(ui, vi);
        }
        for &(ui, vi, f0, f1) in &smooth_edges {
            let c0 = face_sign[f0 as usize];
            let c1 = face_sign[f1 as usize];
            if c0 != c1 && (c0 | c1) < 4 {
                emit_edge(ui, vi);
            }
        }
        svg.push_str("</g>\n");

        // Automatic engineering dimension callouts on orthographic views
        if let Some((dim_h, dim_v)) = dims {
            if min_x.is_finite() {
                let dy = max_y + 24.0;
                let _ = write!(
                    svg,
                    r##"<g stroke="#2563eb" stroke-width="1.1" fill="#2563eb" font-family="ui-monospace, Menlo, monospace" font-size="12">
<line x1="{min_x:.1}" y1="{max_y:.1}" x2="{min_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{max_x:.1}" y2="{:.1}" stroke-opacity="0.45"/>
<line x1="{min_x:.1}" y1="{dy:.1}" x2="{max_x:.1}" y2="{dy:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" text-anchor="middle" stroke="none">{dim_h:.3} {unit_sym}</text>
"##,
                    dy + 5.0, dy + 5.0, 0.5 * (min_x + max_x), dy + 16.0
                );
                let dx = max_x + 24.0;
                let _ = write!(
                    svg,
                    r##"<line x1="{max_x:.1}" y1="{min_y:.1}" x2="{:.1}" y2="{min_y:.1}" stroke-opacity="0.45"/>
<line x1="{max_x:.1}" y1="{max_y:.1}" x2="{:.1}" y2="{max_y:.1}" stroke-opacity="0.45"/>
<line x1="{dx:.1}" y1="{min_y:.1}" x2="{dx:.1}" y2="{max_y:.1}" marker-start="url(#arr)" marker-end="url(#arr)"/>
<text x="{:.1}" y="{:.1}" stroke="none">{dim_v:.3} {unit_sym}</text>
</g>
"##,
                    dx + 5.0, dx + 5.0, dx + 8.0, 0.5 * (min_y + max_y) + 4.0
                );
            }
        }
    }

    // ISO Engineering Title Block
    let wt_str = if watertight { "WATERTIGHT (NM=0)" } else { "NON-MANIFOLD" };
    let esc_title = title.replace('&', "&amp;").replace('<', "&lt;");
    let version = env!("CARGO_PKG_VERSION");
    let _ = write!(
        svg,
        r##"<g font-family="ui-monospace, Menlo, monospace">
<rect x="615" y="795" width="555" height="75" fill="#ffffff" stroke="#1e293b" stroke-width="1.5"/>
<line x1="615" y1="825" x2="1170" y2="825" stroke="#1e293b" stroke-width="1"/>
<line x1="900" y1="825" x2="900" y2="870" stroke="#1e293b" stroke-width="1"/>
<text x="628" y="815" font-size="14" font-weight="700" fill="#0f172a">PART: {esc_title}</text>
<text x="1158" y="815" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">SCULTA v{version} CAD</text>
<text x="628" y="844" font-size="11" fill="#334155">SIZE: {:.3} x {:.3} x {:.3} {unit_sym}</text>
<text x="628" y="861" font-size="11" fill="#334155">VOL:  {:.4} {unit_sym}^3  |  GENUS: {}</text>
<text x="912" y="844" font-size="11" fill="#334155">MESH: V={} F={}</text>
<text x="912" y="861" font-size="11" font-weight="700" fill="#059669">{wt_str}</text>
</g>
</svg>
"##,
        sz.x, sz.y, sz.z, volume, genus, mesh.verts.len(), mesh.faces.len()
    );
    Ok(svg)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk (in metres).
pub fn write_blueprint_svg(mesh: &PolyMesh, title: &str, path: &Path) -> Result<(), String> {
    write_blueprint_svg_with_unit(mesh, title, path, crate::units::Unit::Meter)
}

/// Export a crisp vector 1200x900 orthographic + isometric SVG technical blueprint to disk,
/// labeling dimensions and volume with `unit`.
pub fn write_blueprint_svg_with_unit(
    mesh: &PolyMesh,
    title: &str,
    path: &Path,
    unit: crate::units::Unit,
) -> Result<(), String> {
    let svg = render_blueprint_svg_string_with_unit(mesh, title, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bw = BufWriter::new(f);
    bw.write_all(svg.as_bytes()).map_err(|e| e.to_string())?;
    bw.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod camera_tests {
    use super::*;
    use crate::primitives::make_box;

    #[test]
    fn png_preserves_filter_matches_and_short_zero_run_tails() {
        // Original IDAT payloads for four identical rows. The one-pixel row
        // starts with four ones including the Sub tag. It must start with a
        // literal on row one, but can match the previous row from the tag.
        let check = |w, value, expected: &[u8]| {
            let fb = Framebuffer {
                w,
                h: 4,
                rgb: vec![value; 4 * w * 3],
                ..Framebuffer::empty()
            };
            let png = encode_png(&fb);
            assert_eq!(&png[37..41], b"IDAT");
            assert_eq!(&png[41..png.len() - 16], expected);
        };
        check(1, 1, &[120, 1, 99, 4, 2, 16, 6, 97, 16, 6, 0, 0, 152, 0, 17]);
        // After one literal zero and a 258-byte match, two zeros remain.
        check(
            87,
            0,
            &[120, 1, 99, 100, 24, 5, 12, 12, 163, 161, 0, 2, 163, 161, 0, 2, 163, 161, 0, 2, 0, 14, 84, 0, 5],
        );
    }

    #[test]
    fn transparent_reset_and_simd_png_have_no_stale_background_leakage() {
        let mut mesh = crate::primitives::make_sphere(0.6, 16, 12, 0);
        let mut glass = crate::primitives::make_sphere(0.8, 12, 8, 1);
        glass.materials.push(crate::mesh::Material {
            name: "glass".into(),
            color: [0.3, 0.7, 0.9, 0.45],
            ..Default::default()
        });
        for f in &mut glass.faces {
            f.mat_id = 0;
        }
        mesh.append_mesh(&glass);

        for (view, hide_labels) in [("iso", false), ("quad", false), ("quad", true)] {
            let opts = PreviewOptions { transparent: true, hide_labels };
            RENDER_POOL.with(|pool| {
                let mut fb = pool.borrow_mut();
                fb.rgb.fill(0);
                fb.alpha.clear();
            });
            let clean = render_view_png_with_options(&mesh, 192, view, opts).unwrap();

            // Poison the pooled framebuffer with arbitrary stale RGB and alpha bytes.
            RENDER_POOL.with(|pool| {
                let mut fb = pool.borrow_mut();
                fb.rgb.fill(0xA5);
                fb.alpha.fill(0x7F);
            });
            let reused = render_view_png_with_options(&mesh, 192, view, opts).unwrap();
            assert_eq!(clean, reused, "stale framebuffer leaked on view={view} hide_labels={hide_labels}");
        }
    }

    #[test]
    fn dirty_rect_reset_and_clean_row_png_skip_are_byte_identical() {
        let small = make_box(0.4, 0.4, 0.4, 0);
        let mut big = crate::primitives::make_sphere(1.8, 16, 10, 1);
        big.translate(Vec3::new(0.3, -0.2, 0.1));

        // Exercise dirty-rect reset across opaque/transparent, iso/quad, labels/no-labels,
        // JPEG/PNG, large->small transitions, and resolution changes.
        let sequence = [
            (&big, 256usize, "quad", PreviewOptions { transparent: false, hide_labels: false }),
            (&small, 256, "iso", PreviewOptions { transparent: false, hide_labels: true }),
            (&big, 256, "quad", PreviewOptions { transparent: true, hide_labels: false }),
            (&small, 256, "iso", PreviewOptions { transparent: true, hide_labels: true }),
            (&small, 256, "quad", PreviewOptions { transparent: false, hide_labels: false }),
            (&big, 512, "iso", PreviewOptions { transparent: false, hide_labels: false }),
            (&small, 512, "iso", PreviewOptions { transparent: false, hide_labels: false }),
            (&big, 512, "iso", PreviewOptions { transparent: true, hide_labels: false }),
            (&small, 512, "iso", PreviewOptions { transparent: true, hide_labels: false }),
            (&big, 512, "quad", PreviewOptions { transparent: true, hide_labels: true }),
            (&small, 512, "quad", PreviewOptions { transparent: false, hide_labels: false }),
            (&small, 512, "quad", PreviewOptions { transparent: true, hide_labels: false }),
            (&small, 512, "quad", PreviewOptions { transparent: false, hide_labels: true }),
            (&big, 512, "quad", PreviewOptions { transparent: false, hide_labels: false }),
            (&big, 192, "iso", PreviewOptions { transparent: false, hide_labels: false }),
        ];

        for &(m, sz, view, opts) in &sequence {
            let dirty_png = render_view_png_with_options(m, sz, view, opts).unwrap();
            // Compare against full-row encoding on the exact same framebuffer (disabling all row/span skips).
            let full_row_png = RENDER_POOL.with(|pool| {
                let mut fb = pool.borrow_mut();
                let saved_ov = fb.dirty_overflow;
                let saved_rb = fb.row_bounds_valid;
                fb.dirty_overflow = true;
                fb.row_bounds_valid = false;
                let out = encode_png(&fb);
                fb.dirty_overflow = saved_ov;
                fb.row_bounds_valid = saved_rb;
                out
            });
            assert_eq!(
                dirty_png, full_row_png,
                "clean-row PNG skip diverged on sz={sz} view={view} trans={} hide={}",
                opts.transparent, opts.hide_labels
            );

            // Compare against rendering into a brand-new unpooled framebuffer.
            RENDER_POOL.with(|pool| {
                *pool.borrow_mut() = Framebuffer::empty();
            });
            let fresh_png = render_view_png_with_options(m, sz, view, opts).unwrap();
            assert_eq!(
                dirty_png, fresh_png,
                "dirty-rect reset diverged on sz={sz} view={view} trans={} hide={}",
                opts.transparent, opts.hide_labels
            );
        }
    }

    #[test]
    fn triple_literal_deflate_matches_scalar_reference() {
        // Exercise literal runs of lengths 0..12 followed by RLE (zero & non-zero) and prev-row matches.
        let stride = 310usize;
        let row_dist = Some(fixed_distance(stride));
        let run_dist = fixed_distance(1);
        let mut prev = vec![0u8; stride + 1];
        let mut cur = vec![0u8; stride + 1];
        prev[1] = 1;
        cur[1] = 1;
        let mut x = 0x9E37_79B9u32;
        for i in 2..=stride {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            prev[i] = (x >> 24) as u8;
            cur[i] = ((x >> 16) as u8).wrapping_add(1);
        }
        // Plant prev matches and RLE runs at every alignment mod 3
        for &(pos, kind) in &[(10usize, 0u8), (21, 1), (32, 2), (55, 0), (80, 1), (110, 2), (160, 0)] {
            match kind {
                0 => {
                    for k in 0..9 {
                        cur[pos + k] = 0;
                    }
                }
                1 => {
                    for k in 0..7 {
                        cur[pos + k] = 0x5A;
                    }
                }
                _ => {
                    for k in 0..6 {
                        cur[pos + k] = prev[pos + k];
                    }
                }
            }
        }
        // Encode via production `deflate_row`
        let mut bw_fast = BitWriter::new(stride * 2);
        deflate_row(&mut bw_fast, &cur, Some(&prev), row_dist, run_dist);
        bw_fast.flush_tail();

        // Scalar reference (single-byte check + single-literal emission)
        let mut bw_ref = BitWriter::new(stride * 2);
        let mut rb = RowBitWriter::start(&mut bw_ref, stride);
        let mut i = 1usize;
        let row_end = cur.len();
        while i + 3 <= row_end {
            let w = u32::from_le_bytes([cur[i - 1], cur[i], cur[i + 1], cur[i + 2]]);
            if w == w.rotate_left(8) {
                if w == 0 {
                    let len = 3 + crate::simd::count_zero_bytes(&cur[i + 3..row_end]);
                    i += len;
                    rb.emit_zero_run(len, run_dist);
                } else {
                    let end = row_end.min(i + 258);
                    let len = 3 + crate::simd::count_byte_run(&cur[i + 3..end], w as u8);
                    i += len;
                    rb.write_match(len, run_dist);
                }
                continue;
            }
            if cur[i..i + 3] == prev[i..i + 3] {
                let end = row_end.min(i + 258);
                let len = 3 + match_tail(&cur[i + 3..end], &prev[i + 3..end]);
                rb.write_match(len, row_dist.unwrap());
                i += len;
                continue;
            }
            rb.write_fixed_lit(usize::from(cur[i]));
            i += 1;
        }
        for &b in &cur[i..] {
            rb.write_fixed_lit(usize::from(b));
        }
        rb.finish_row();
        bw_ref.flush_tail();

        assert_eq!(bw_fast.out, bw_ref.out);
    }

    #[test]
    fn simd_ssao_matches_scalar_reference_bit_for_bit() {
        let mut mesh = crate::primitives::make_sphere(1.0, 24, 16, 0);
        let bar = make_box(2.4, 0.4, 0.4, 1);
        mesh.append_mesh(&bar);
        render_quad_png_bytes(&mesh, 256).unwrap();

        let (w, h, zbuf, base_rgb) = RENDER_POOL.with(|pool| {
            let fb = pool.borrow();
            (fb.w, fb.h, fb.zbuf.clone(), vec![180u8; fb.rgb.len()])
        });
        let mut fb_simd = Framebuffer {
            w,
            h,
            rgb: base_rgb.clone(),
            zbuf: zbuf.clone(),
            ..Framebuffer::empty()
        };
        let mut fb_scalar = Framebuffer {
            w,
            h,
            rgb: base_rgb,
            zbuf,
            ..Framebuffer::empty()
        };
        let vp = (0, 0, w as i32, h as i32);
        apply_ssao_and_silhouettes(&mut fb_simd, vp);

        // Scalar reference pass across the entire viewport
        for y in 1..(h - 1) {
            let prev = &fb_scalar.zbuf[(y - 1) * w..y * w];
            let cur = &fb_scalar.zbuf[y * w..(y + 1) * w];
            let next = &fb_scalar.zbuf[(y + 1) * w..(y + 2) * w];
            let rgb_row = &mut fb_scalar.rgb[y * w * 3..(y + 1) * w * 3];
            for x in 1..(w - 1) {
                let z = cur[x];
                if z > 1.5 {
                    continue;
                }
                let ns = [
                    cur[x - 1],
                    cur[x + 1],
                    prev[x],
                    next[x],
                    prev[x - 1],
                    prev[x + 1],
                    next[x - 1],
                    next[x + 1],
                ];
                let max_n = ns.into_iter().fold(f32::NEG_INFINITY, f32::max);
                let min_n = ns.into_iter().fold(f32::INFINITY, f32::min);
                let max_dz = z - min_n;
                let ci = x * 3;
                if max_n > 1.5 || max_dz > 0.045 {
                    rgb_row[ci] = ((rgb_row[ci] as u16 * 3 + 150) >> 3) as u8;
                    rgb_row[ci + 1] = ((rgb_row[ci + 1] as u16 * 3 + 190) >> 3) as u8;
                    rgb_row[ci + 2] = ((rgb_row[ci + 2] as u16 * 3 + 260) >> 3) as u8;
                } else if max_dz > 0.0025 {
                    let mut occl = 0.0f32;
                    for nz in ns {
                        let dz = z - nz;
                        if dz > 0.0025 {
                            occl += dz;
                        }
                    }
                    let factor = 1.0 - (occl * 2.8).min(0.32);
                    rgb_row[ci] = (rgb_row[ci] as f32 * factor) as u8;
                    rgb_row[ci + 1] = (rgb_row[ci + 1] as f32 * factor) as u8;
                    rgb_row[ci + 2] = (rgb_row[ci + 2] as f32 * factor) as u8;
                }
            }
        }
        assert_eq!(fb_simd.rgb, fb_scalar.rgb);
    }
    #[test]
    fn quad_panels_swap_only_when_edge_on() {
        let labels = |extents: Vec3| {
            quad_view_specs(extents, 512)
                .iter()
                .map(|v| v.0)
                .collect::<Vec<_>>()
        };
        // Balanced part: the conventional sheet, unchanged.
        assert_eq!(labels(Vec3::new(1.0, 1.0, 1.0)), ["F", "R", "T", "ISO"]);
        // Exactly 8:1 is not past the threshold.
        assert_eq!(labels(Vec3::new(8.0, 8.0, 1.0)), ["F", "R", "T", "ISO"]);
        // Flat plate: F and R look at the edge, T sees the face.
        assert_eq!(
            labels(Vec3::new(10.0, 10.0, 0.1)),
            ["ISO-B", "ISO-L", "T", "ISO"]
        );
        // Long rod along X: F and T are strips, R sees the square end.
        assert_eq!(
            labels(Vec3::new(8.0, 0.4, 0.4)),
            ["ISO-B", "R", "ISO-L", "ISO"]
        );
        // Tall thin wall: R and T look at the edge, F sees the face.
        assert_eq!(
            labels(Vec3::new(10.0, 0.1, 5.0)),
            ["F", "ISO-B", "ISO-L", "ISO"]
        );
        // Degenerate extents keep the conventional panels.
        assert_eq!(labels(Vec3::ZERO), ["F", "R", "T", "ISO"]);
        assert!(quad_panel_edge_on(10.0, 0.0));
        assert!(!quad_panel_edge_on(0.0, 0.0));
        // The swapped sheet still renders a valid PNG.
        let plate = make_box(10.0, 10.0, 0.1, 1);
        let png = render_quad_png_bytes(&plate, 256).unwrap();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.len() > 1500, "quad png too small ({} bytes)", png.len());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn parallel_quad_matches_sequential_byte_for_byte() {
        let mut sphere = crate::primitives::make_sphere(0.8, 24, 16, 1);
        sphere.translate(Vec3::new(0.25, -0.15, 0.1));
        let mut box_part = make_box(1.4, 0.9, 0.5, 2);
        box_part.translate(Vec3::new(-0.9, 0.6, 0.0));
        let parts = [PreviewPart::new(&sphere), PreviewPart::new(&box_part)];

        for size in [256usize, 512, 1024] {
            for transparent in [false, true] {
                for hide_labels in [false, true] {
                    let opts = PreviewOptions { transparent, hide_labels };
                    // Prime ISO -> quad -> quad transitions to verify dirty-state handoff.
                    quad_pool::FORCE_SEQ_QUAD.with(|f| f.set(true));
                    let _ = render_view(&parts, size, "iso", opts, PreviewFormat::Png).unwrap();
                    let seq1 = render_view(&parts, size, "quad", opts, PreviewFormat::Png).unwrap();
                    let seq2 = render_view(&parts, size, "quad", opts, PreviewFormat::Png).unwrap();

                    quad_pool::FORCE_SEQ_QUAD.with(|f| f.set(false));
                    let _ = render_view(&parts, size, "iso", opts, PreviewFormat::Png).unwrap();
                    let par1 = render_view(&parts, size, "quad", opts, PreviewFormat::Png).unwrap();
                    let par2 = render_view(&parts, size, "quad", opts, PreviewFormat::Png).unwrap();

                    assert_eq!(
                        par1, seq1,
                        "parallel quad mismatch (first) size={size} transparent={transparent} hide_labels={hide_labels}"
                    );
                    assert_eq!(
                        par2, seq2,
                        "parallel quad mismatch (second) size={size} transparent={transparent} hide_labels={hide_labels}"
                    );
                }
            }
        }
    }

    #[test]
    fn bucketed_edge_runs_match_sort_order_and_multiplicity() {
        let mut runs = Vec::new();
        // Exercise both the O(V + E) bucketed path (`ne >= 64`) and small fallback (`ne < 64`),
        // including boundary (1), manifold (2), and non-manifold (>= 10, spill) multiplicities.
        for lo in 0u64..40 {
            let hi = (lo + 7) % 45 + lo + 1;
            runs.push(((lo << 32) | hi, (lo * 2) as u32));
            runs.push(((lo << 32) | hi, (lo * 2 + 1) as u32));
        }
        // High-multiplicity non-manifold edge (> 8 inline buffer) at `(3, 9)`.
        for fi in 100u32..111 {
            runs.push(((3u64 << 32) | 9, fi));
        }
        // Boundary edge at `(0, 1)`.
        runs.push((1u64, 999));

        let mut bucketed = Vec::new();
        for_each_edge_run(100, runs.clone(), |lo, hi, fis| {
            let mut sorted_fis = fis.to_vec();
            sorted_fis.sort_unstable();
            bucketed.push((lo, hi, sorted_fis));
        });

        // Reference via `nv = 0` fallback (`sort_unstable_by_key`).
        let mut reference = Vec::new();
        for_each_edge_run(0, runs, |lo, hi, fis| {
            let mut sorted_fis = fis.to_vec();
            sorted_fis.sort_unstable();
            reference.push((lo, hi, sorted_fis));
        });
        assert_eq!(bucketed, reference);
    }

    #[test]
    fn blueprint_single_pass_matches_invariants_and_draws_silhouettes() {
        let sph = crate::primitives::make_sphere(1.0, 24, 16, 1);
        let plate = make_box(4.0, 2.0, 0.4, 1);
        let hole = crate::primitives::make_cylinder(0.5, 1.0, 24, 2);
        let flange = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 3).unwrap();
        let mut open_box = make_box(2.0, 2.0, 2.0, 1);
        open_box.faces.pop();

        let cos_thresh = 22.0f64.to_radians().cos();
        for (name, mesh, expect_wt) in [
            ("sphere", &sph, true),
            ("flange", &flange, true),
            ("open_box", &open_box, false),
        ] {
            let inv = crate::invariants::MeshInvariants::compute(mesh);
            let crate::invariants::BlueprintMeshData {
                size: sz,
                volume: vol,
                genus,
                watertight: wt,
                feature_edges: feat,
                smooth_edges: smooth,
                ..
            } = crate::invariants::MeshInvariants::compute_for_blueprint(mesh, cos_thresh);
            assert_eq!(sz.to_array(), inv.size, "{name} size mismatch");
            assert_eq!(vol, inv.volume, "{name} volume mismatch");
            assert_eq!(genus, inv.genus, "{name} genus mismatch");
            assert_eq!(wt, inv.watertight && inv.non_manifold_edges == 0, "{name} wt mismatch");
            assert_eq!(wt, expect_wt, "{name} expected wt={expect_wt}");
            if name == "sphere" {
                assert!(!smooth.is_empty(), "sphere must have smooth silhouette edges");
            } else {
                assert!(!feat.is_empty(), "{name} must have feature edges");
            }
            let svg = render_blueprint_svg_string(mesh, name).expect("render svg");
            assert!(svg.contains("<line "), "{name} svg missing lines");
            if expect_wt {
                assert!(svg.contains("WATERTIGHT (NM=0)"), "{name} svg missing WT badge");
            } else {
                assert!(svg.contains("NON-MANIFOLD"), "{name} svg missing NM badge");
            }
        }
    }

    #[test]
    fn small_tri_halfspace_and_steep_stepper_match_wide_reference() {
        // 1. Steep-edge `EdgeStepper::new` fast path matches `floor_div_rem_pos` across all signs.
        for d in [1i64, 2, 7, 16, 1000] {
            for dx in [-2 * d - 3, -d - 1, -d, -d + 1, -1, 0, 1, d - 1, d, d + 1, 2 * d + 5] {
                for limit in [-3 * d, -d - 1, -1, 0, 1, d - 1, 2 * d + 3] {
                    let st = EdgeStepper::new(limit, dx, d);
                    let (q, r) = floor_div_rem_pos(limit, d);
                    let (dq, dr) = floor_div_rem_pos(dx, d);
                    assert_eq!((st.q, st.r, st.dq, st.dr), (q, r, dq, dr));
                }
            }
        }

        // 2. Small `<= 6x6` Gouraud triangles (1..6 px wide/tall, horizontal edges, sub-pixel misses,
        //    occluded depth rejections, and mixed widths) match `raster_tri_gouraud_wide` byte-for-byte.
        let vp = (0, 0, 32, 32);
        let tris: &[([f32; 3], [f32; 3], [f32; 3], [[f32; 3]; 3])] = &[
            ([4.2, 4.1, 0.5], [9.7, 5.3, 0.3], [6.4, 9.8, 0.7], [[200.0, 80.0, 40.0], [50.0, 190.0, 90.0], [80.0, 60.0, 230.0]]),
            ([12.1, 12.1, 0.4], [14.8, 12.1, 0.45], [13.4, 15.6, 0.35], [[255.0, 10.0, 20.0], [10.0, 255.0, 20.0], [20.0, 10.0, 255.0]]),
            ([20.2, 20.3, 0.2], [20.4, 20.35, 0.2], [20.3, 20.45, 0.2], [[120.0, 120.0, 120.0]; 3]),
            ([4.2, 4.1, 0.9], [9.7, 5.3, 0.9], [6.4, 9.8, 0.9], [[10.0, 10.0, 10.0]; 3]),
            ([18.0, 6.0, 0.6], [23.9, 6.0, 0.2], [23.9, 11.9, 0.8], [[240.0, 200.0, 10.0], [20.0, 180.0, 220.0], [180.0, 40.0, 200.0]]),
        ];
        let mut fb_fast = Framebuffer::empty();
        fb_fast.reset_for_frame(32, 32, true, false, true);
        let mut fb_wide = Framebuffer::empty();
        fb_wide.reset_for_frame(32, 32, true, false, true);
        for &(p0, p1, p2, cols) in tris {
            fb_fast.raster_tri_gouraud_lazy(None, p0, p1, p2, vp, |rot| {
                rotate_rgb(cols[0], cols[1], cols[2], rot)
            });
            let (q0, q1, q2, rot) = order_verts(p0, p1, p2);
            let area = (q1[0] - q0[0]) * (q2[1] - q0[1]) - (q2[0] - q0[0]) * (q1[1] - q0[1]);
            let abs_area = area.abs();
            if abs_area >= 1e-4 {
                if let Some((x0, x1, y0, y1)) = clip_tri_bbox(q0, q1, q2, vp) {
                    let basis = TriBasis::new(q0, q1, q2, area, abs_area, x0, x1, y0, y1);
                    fb_wide.raster_tri_gouraud_wide(q0, q1, q2, rotate_rgb(cols[0], cols[1], cols[2], rot), &basis);
                }
            }
        }
        assert_eq!(fb_fast.rgb, fb_wide.rgb);
        assert_eq!(fb_fast.zbuf, fb_wide.zbuf);
    }
}
