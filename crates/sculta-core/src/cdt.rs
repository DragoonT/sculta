//! Small constrained Delaunay triangulation of one triangle with interior points and segments,
//! used by the boolean split step to cut a triangle exactly along its intersection segments.
//!
//! Every routine reports failure instead of guessing: the caller then falls back to the plane
//! splitter. Buffers live in [`CdtScratch`] so repeated per-triangle splits make zero heap
//! allocations, and each vertex tracks an incident triangle (`v_tri`) for O(degree) fan walks.

use crate::math::Vec3;
use std::collections::VecDeque;

const NONE: u32 = u32::MAX;
const NEXT3: [usize; 3] = [1, 2, 0];
const PREV3: [usize; 3] = [2, 0, 1];

#[inline(always)]
fn fixed_mask(f0: bool, f1: bool, f2: bool) -> u8 {
    u8::from(f0) | (u8::from(f1) << 1) | (u8::from(f2) << 2)
}

#[inline]
fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let ad = adx * adx + ady * ady;
    let bd = bdx * bdx + bdy * bdy;
    let cd = cdx * cdx + cdy * cdy;
    adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx)
}

/// Find the first matching corner or neighbour. Test all three slots together
/// so the hot edge-flip path can select the index without a search loop.
#[inline]
fn slot_of([a, b, c]: [u32; 3], target: u32) -> Option<usize> {
    let tail = if b == target { 1 } else { 2 };
    ((a == target) | (b == target) | (c == target)).then_some(if a == target { 0 } else { tail })
}

/// Reusable working memory for [`Cdt`] and the boolean arrangement split stage.
pub(crate) struct CdtScratch {
    pub cdt: Cdt,
    pub pts3: Vec<Vec3>,
    // Insertion order, delayed endpoints and the resolved indices of each segment.
    pub ends: Vec<(Vec3, u32)>,
    pub end_u: Vec<f64>,
    /// Generation-stamped 512-slot exact-bit lookup table (`(gen << 16) | ends_idx`) for O(1)
    /// deduplication of shared segment endpoints without clearing between triangles.
    pub end_hash: [u32; 512],
    pub end_hash_gen: u16,
    pub interior: Vec<(usize, Vec3)>,
    pub seg_idx: Vec<u32>,
    pub deg: Vec<u32>,
    pub label: Vec<u32>,
    pub rep: Vec<(f64, usize)>,
    pub keep: Vec<Option<bool>>,
    region_stack: Vec<usize>,
    constrain_queue: VecDeque<(u32, u32)>,
}

impl CdtScratch {
    pub fn with_capacity(points: usize, tris: usize) -> Self {
        Self {
            cdt: Cdt::with_capacity(points, tris),
            pts3: Vec::with_capacity(points),
            ends: Vec::with_capacity(points),
            end_u: Vec::with_capacity(points),
            end_hash: [0u32; 512],
            end_hash_gen: 0,
            interior: Vec::with_capacity(points),
            seg_idx: Vec::with_capacity(tris),
            deg: Vec::with_capacity(points),
            label: Vec::with_capacity(tris),
            rep: Vec::with_capacity(16),
            keep: Vec::with_capacity(16),
            region_stack: Vec::with_capacity(tris),
            constrain_queue: VecDeque::with_capacity(32),
        }
    }

    /// Label connected triangle regions separated by `fixed` edges into `self.label`,
    /// returning the number of distinct regions (`0..n_regions`).
    pub fn compute_regions(&mut self) -> usize {
        let nt = self.cdt.t.len();
        self.label.clear();
        self.label.resize(nt, NONE);
        self.region_stack.clear();
        let mut next = 0u32;
        for s in 0..nt {
            if self.label[s] != NONE {
                continue;
            }
            self.label[s] = next;
            self.region_stack.push(s);
            while let Some(t) = self.region_stack.pop() {
                let nb = self.cdt.nb[t];
                let fx = self.cdt.fixed[t];
                for (k, &n) in nb.iter().enumerate() {
                    if n != NONE && (fx & (1u8 << k)) == 0 && self.label[n as usize] == NONE {
                        self.label[n as usize] = next;
                        self.region_stack.push(n as usize);
                    }
                }
            }
            next += 1;
        }
        next as usize
    }

    #[inline]
    pub fn constrain(&mut self, a: u32, b: u32) -> Option<()> {
        self.cdt
            .constrain_with_queue(a, b, &mut self.constrain_queue)
    }

    #[inline]
    pub fn constrain_segments(&mut self) -> Option<()> {
        for pair in self.seg_idx.chunks_exact(2) {
            self.cdt.constrain_with_queue(pair[0], pair[1], &mut self.constrain_queue)?;
        }
        Some(())
    }
}

/// Counter-clockwise triangles over `p`; `nb[t][i]` is the triangle across the edge opposite
/// vertex `i` of `t`, and bit `i` of `fixed[t]` marks that edge as a constraint (or outer boundary).
pub(crate) struct Cdt {
    pub p: Vec<[f64; 2]>,
    pub t: Vec<[u32; 3]>,
    nb: Vec<[u32; 3]>,
    pub fixed: Vec<u8>,
    /// One currently valid incident triangle index per vertex `0..p.len()`.
    v_tri: Vec<u32>,
    legalize_stack: Vec<(u32, u8)>,
    /// Distance below which a point counts as on a line.
    tol: f64,
    tol_sq: f64,
    last: usize,
}

impl Cdt {
    pub fn with_capacity(points: usize, tris: usize) -> Self {
        Self {
            p: Vec::with_capacity(points),
            t: Vec::with_capacity(tris),
            nb: Vec::with_capacity(tris),
            fixed: Vec::with_capacity(tris),
            v_tri: Vec::with_capacity(points),
            legalize_stack: Vec::with_capacity(32),
            tol: 0.0,
            tol_sq: 0.0,
            last: 0,
        }
    }

    /// Reset in-place from one counter-clockwise triangle; its edges are the fixed outer boundary.
    pub fn reset(&mut self, c: [[f64; 2]; 3], tol: f64) -> bool {
        let o = orient(c[0], c[1], c[2]);
        if o <= 0.0 || o.is_nan() {
            return false;
        }
        self.p.clear();
        self.p.extend_from_slice(&c);
        self.t.clear();
        self.t.push([0, 1, 2]);
        self.nb.clear();
        self.nb.push([NONE; 3]);
        self.fixed.clear();
        self.fixed.push(0b111);
        self.v_tri.clear();
        self.v_tri.extend_from_slice(&[0, 0, 0]);
        self.legalize_stack.clear();
        self.tol = tol;
        // A zero bound disables the squared comparison for unusual tolerances.
        let tol_sq = tol * tol;
        self.tol_sq = if tol > 0.0 && tol_sq.is_normal() { tol_sq } else { 0.0 };
        self.last = 0;
        true
    }

    #[inline(always)]
    fn pt(&self, v: u32) -> [f64; 2] {
        self.p[v as usize]
    }

    #[inline(always)]
    fn is_fixed(&self, t: usize, k: usize) -> bool {
        (self.fixed[t] & (1u8 << k)) != 0
    }

    /// Classify `q` relative to directed edge `a -> b`:
    /// `-1` = strictly outside (`d < -tol`), `0` = on edge (`|d| <= tol`),
    /// `1` = strictly inside (`d > tol`), `2` = NaN / degenerate edge.
    #[inline(always)]
    fn edge_side(&self, a: [f64; 2], b: [f64; 2], q: [f64; 2]) -> i8 {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        let det = dx * (q[1] - a[1]) - dy * (q[0] - a[0]);
        // Compare det² to tol² × length² without normalizing the edge. Leave a
        // factor of two on both sides so rounding cannot decide a close call.
        // `bound >= f64::MIN_POSITIVE` stays in FP registers (no FP->GPR crossing);
        // `sq > 2.0 * bound` is false on `+inf`/`NaN`, and `bound < f64::INFINITY`
        // matches `bound.is_normal()` for all IEEE-754 bit patterns.
        let bound = len_sq * self.tol_sq;
        let sq = det * det;
        if bound >= f64::MIN_POSITIVE {
            if sq > 2.0 * bound {
                return if det < 0.0 { -1 } else { 1 };
            }
            if bound < f64::INFINITY && sq < 0.5 * bound {
                return 0;
            }
        }
        if len_sq <= 0.0 {
            return 2;
        }
        let d = det / len_sq.sqrt();
        if d.is_nan() {
            2
        } else if d < -self.tol {
            -1
        } else if d <= self.tol {
            0
        } else {
            1
        }
    }

    #[cfg(test)]
    fn edge_test_value(&self, t: usize, i: usize, q: [f64; 2]) -> f64 {
        let tri = self.t[t];
        let a = self.pt(tri[NEXT3[i]]);
        let b = self.pt(tri[PREV3[i]]);
        match self.edge_side(a, b, q) {
            -1 => f64::NEG_INFINITY,
            0 => 0.0,
            1 => f64::INFINITY,
            _ => f64::NAN,
        }
    }

    /// Return the containing triangle and a bit for each edge within tolerance.
    /// Retain the walk's edge classifications for insertion, including corner snaps.
    fn locate(&mut self, q: [f64; 2]) -> Option<(usize, u8)> {
        let mut t = self.last.min(self.t.len() - 1);
        'walk: for _ in 0..(4 * self.t.len() + 8) {
            let tri = self.t[t];
            let p1 = self.pt(tri[1]);
            let p2 = self.pt(tri[2]);
            let s0 = self.edge_side(p1, p2, q);
            if s0 < 0 {
                let n = self.nb[t][0];
                if n == NONE {
                    return None;
                }
                t = n as usize;
                continue 'walk;
            }
            if s0 == 2 {
                return None;
            }
            let p0 = self.pt(tri[0]);
            let s1 = self.edge_side(p2, p0, q);
            if s1 < 0 {
                let n = self.nb[t][1];
                if n == NONE {
                    return None;
                }
                t = n as usize;
                continue 'walk;
            }
            if s1 == 2 {
                return None;
            }
            let s2 = self.edge_side(p0, p1, q);
            if s2 < 0 {
                let n = self.nb[t][2];
                if n == NONE {
                    return None;
                }
                t = n as usize;
                continue 'walk;
            }
            if s2 == 2 {
                return None;
            }
            let on = u8::from(s0 == 0) | (u8::from(s1 == 0) << 1) | (u8::from(s2 == 0) << 2);
            self.last = t;
            return Some((t, on));
        }
        // A walk can cycle on near-degenerate input: scan instead.
        'scan: for t in 0..self.t.len() {
            let tri = self.t[t];
            let p1 = self.pt(tri[1]);
            let p2 = self.pt(tri[2]);
            let s0 = self.edge_side(p1, p2, q);
            if s0 < 0 || s0 == 2 {
                continue 'scan;
            }
            let p0 = self.pt(tri[0]);
            let s1 = self.edge_side(p2, p0, q);
            if s1 < 0 || s1 == 2 {
                continue 'scan;
            }
            let s2 = self.edge_side(p0, p1, q);
            if s2 < 0 || s2 == 2 {
                continue 'scan;
            }
            let on = u8::from(s0 == 0) | (u8::from(s1 == 0) << 1) | (u8::from(s2 == 0) << 2);
            self.last = t;
            return Some((t, on));
        }
        None
    }

    /// The neighbour across a shared edge points back to us in the slot
    /// opposite that edge. No need to compare the vertices of both triangles.
    #[inline(always)]
    fn opposite_corner(&self, neighbour: u32, t: usize) -> Option<usize> {
        slot_of(self.nb[neighbour as usize], t as u32)
    }

    #[inline(always)]
    fn replace_nb(&mut self, t: u32, old: u32, new: u32) {
        if t == NONE {
            return;
        }
        let n = &mut self.nb[t as usize];
        if let Some(i) = slot_of(*n, old) {
            n[i] = new;
        }
    }

    /// Insert `q`; returns its vertex index (an existing one if `q` coincides with a vertex).
    pub fn insert(&mut self, q: [f64; 2]) -> Option<u32> {
        let (t, on) = self.locate(q)?;
        let v = self.p.len() as u32;
        match on.count_ones() {
            0 => {
                self.p.push(q);
                self.split_tri(t, v);
            }
            1 => {
                self.p.push(q);
                self.split_edge(t, on.trailing_zeros() as usize, v)?;
            }
            // The shared corner is opposite the one edge that is off the point.
            2 => return Some(self.t[t][on.trailing_ones() as usize]),
            _ => return None,
        }
        Some(v)
    }

    // Pending edges are opposite the newly inserted vertex. A flip expands
    // its fan into a triangle outside the fan, so it cannot repurpose another
    // pending triangle. Fixed edges can be omitted at the time of the split.
    #[inline(always)]
    fn queue_if_free(&mut self, t: u32, k: u8, fixed: bool) {
        if !fixed {
            self.legalize_stack.push((t, k));
        }
    }

    fn split_tri(&mut self, t: usize, v: u32) {
        let [a, b, c] = self.t[t];
        let [na, nbb, nc] = self.nb[t];
        let fx = self.fixed[t];
        let (fa, fb, fc) = ((fx & 1) != 0, (fx & 2) != 0, (fx & 4) != 0);
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let t2 = t1 + 1;
        self.t[t] = [a, b, v];
        self.nb[t] = [t1, t2, nc];
        self.fixed[t] = u8::from(fc) << 2;
        self.t.push([b, c, v]);
        self.nb.push([t2, t0, na]);
        self.fixed.push(u8::from(fa) << 2);
        self.t.push([c, a, v]);
        self.nb.push([t0, t1, nbb]);
        self.fixed.push(u8::from(fb) << 2);
        self.replace_nb(na, t0, t1);
        self.replace_nb(nbb, t0, t2);
        self.v_tri[a as usize] = t0;
        self.v_tri[b as usize] = t0;
        self.v_tri[c as usize] = t1;
        self.v_tri.push(t0);
        // On the first insertion all edges opposite v are fixed outer edges.
        if t1 == 1 {
            return;
        }
        self.legalize_stack.clear();
        self.queue_if_free(t0, 2, fc);
        self.queue_if_free(t1, 2, fa);
        self.queue_if_free(t2, 2, fb);
        self.legalize();
    }

    fn split_edge(&mut self, t: usize, i: usize, v: u32) -> Option<()> {
        let tri = self.t[t];
        let i1 = NEXT3[i];
        let i2 = PREV3[i];
        let (a, b, c) = (tri[i], tri[i1], tri[i2]);
        let u = self.nb[t][i];
        let u_info = if u != NONE {
            let ut = self.t[u as usize];
            let j = self.opposite_corner(u, t)?;
            if ut[NEXT3[j]] != c || ut[PREV3[j]] != b {
                return None;
            }
            Some((ut[j], j))
        } else {
            None
        };
        let fx = self.fixed[t];
        let f = (fx & (1u8 << i)) != 0;
        let n_ab = self.nb[t][i2];
        let f_ab = (fx & (1u8 << i2)) != 0;
        let n_ca = self.nb[t][i1];
        let f_ca = (fx & (1u8 << i1)) != 0;
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let (u0, u1) = if u == NONE { (NONE, NONE) } else { (u, t1 + 1) };
        // T0 = [a, b, v], T1 = [a, v, c]
        self.t[t] = [a, b, v];
        self.nb[t] = [u1, t1, n_ab];
        self.fixed[t] = fixed_mask(f, false, f_ab);
        self.t.push([a, v, c]);
        self.nb.push([u0, n_ca, t0]);
        self.fixed.push(fixed_mask(f, f_ca, false));
        self.replace_nb(n_ca, t0, t1);
        self.v_tri[a as usize] = t0;
        self.v_tri[b as usize] = t0;
        self.v_tri[c as usize] = t1;
        self.v_tri.push(t0);
        // On the first insertion all edges opposite v are fixed outer edges.
        if t1 == 1 {
            return Some(());
        }
        self.legalize_stack.clear();
        self.queue_if_free(t0, 2, f_ab);
        self.queue_if_free(t1, 1, f_ca);
        if let Some((d, j)) = u_info {
            let j1 = NEXT3[j];
            let j2 = PREV3[j];
            let ui = u as usize;
            let ufx = self.fixed[ui];
            let n_dc = self.nb[ui][j2];
            let f_dc = (ufx & (1u8 << j2)) != 0;
            let n_bd = self.nb[ui][j1];
            let f_bd = (ufx & (1u8 << j1)) != 0;
            // U0 = [d, c, v], U1 = [d, v, b]
            self.t[ui] = [d, c, v];
            self.nb[ui] = [t1, u1, n_dc];
            self.fixed[ui] = fixed_mask(f, false, f_dc);
            self.t.push([d, v, b]);
            self.nb.push([t0, n_bd, u0]);
            self.fixed.push(fixed_mask(f, f_bd, false));
            self.replace_nb(n_bd, u0, u1);
            self.v_tri[d as usize] = u0;
            self.queue_if_free(u0, 2, f_dc);
            self.queue_if_free(u1, 1, f_bd);
        }
        self.legalize();
        Some(())
    }

    /// Flip the edge opposite vertex `k` of `t`: `t = [w, b, c]`, neighbour `[d, c, b]` become
    /// `t = [w, b, d]` and `u = [w, d, c]`. Reuse the neighbour and its
    /// opposite corner `j` from the caller's geometric check. Return the fixed
    /// flags for the edges opposite `w` in the two resulting triangles.
    #[inline(always)]
    fn flip(&mut self, t: usize, k: usize, u: u32, j: usize) -> (bool, bool) {
        let tri = self.t[t];
        let k1 = NEXT3[k];
        let k2 = PREV3[k];
        let (w, b, c) = (tri[k], tri[k1], tri[k2]);
        let ui = u as usize;
        let j1 = NEXT3[j];
        let j2 = PREV3[j];
        let d = self.t[ui][j];
        let tfx = self.fixed[t];
        let ufx = self.fixed[ui];
        let (x1, fx1) = (self.nb[t][k1], (tfx & (1u8 << k1)) != 0);
        let (x2, fx2) = (self.nb[t][k2], (tfx & (1u8 << k2)) != 0);
        let (y1, fy1) = (self.nb[ui][j1], (ufx & (1u8 << j1)) != 0);
        let (y2, fy2) = (self.nb[ui][j2], (ufx & (1u8 << j2)) != 0);
        self.t[t] = [w, b, d];
        self.nb[t] = [y1, u, x2];
        self.fixed[t] = fixed_mask(fy1, false, fx2);
        self.t[ui] = [w, d, c];
        self.nb[ui] = [y2, x1, t as u32];
        self.fixed[ui] = fixed_mask(fy2, fx1, false);
        self.replace_nb(x1, t as u32, u);
        self.replace_nb(y1, u, t as u32);
        self.v_tri[w as usize] = t as u32;
        self.v_tri[b as usize] = t as u32;
        self.v_tri[d as usize] = t as u32;
        self.v_tri[c as usize] = u;
        (fy1, fy2)
    }

    fn legalize(&mut self) {
        let mut guard = 0usize;
        while let Some((mut next, mut k_u8)) = self.legalize_stack.pop() {
            loop {
                guard += 1;
                if guard > 64 * self.t.len() + 64 {
                    self.legalize_stack.clear();
                    return;
                }
                let t = next as usize;
                let k = k_u8 as usize;
                if self.is_fixed(t, k) {
                    break;
                }
                let u = self.nb[t][k];
                if u == NONE {
                    break;
                }
                let tri = self.t[t];
                let (b, c) = (tri[NEXT3[k]], tri[PREV3[k]]);
                let ut = self.t[u as usize];
                let Some(j) = self.opposite_corner(u, t) else {
                    break;
                };
                let d = self.pt(ut[j]);
                let (pw, pb, pc) = (self.pt(tri[k]), self.pt(b), self.pt(c));
                // Flip only into two strictly positive triangles.
                if incircle(pw, pb, pc, d) > 0.0
                    && orient(pw, pb, d) > 0.0
                    && orient(pw, d, pc) > 0.0
                {
                    let (fixed_t, fixed_u) = self.flip(t, k, u, j);
                    self.queue_if_free(t as u32, 0, fixed_t);
                    // The second edge would be popped immediately. Visit it
                    // directly, preserving the depth-first order and guard.
                    if !fixed_u {
                        next = u;
                        k_u8 = 0;
                        continue;
                    }
                }
                break;
            }
        }
    }

    #[inline(always)]
    fn corner_of(&self, t: usize, v: u32) -> Option<usize> {
        slot_of(self.t[t], v)
    }

    /// Locate undirected edge `(a, b)` in O(degree(a)) by walking the triangle fan around `a`.
    fn find_edge(&self, a: u32, b: u32) -> Option<(usize, usize)> {
        if let Some(&t0_u32) = self.v_tri.get(a as usize) {
            let t0 = t0_u32 as usize;
            if t0 < self.t.len() {
                if let Some(pos0) = self.corner_of(t0, a) {
                    let cap = self.t.len();
                    let mut cur = t0;
                    let mut pos = pos0;
                    let mut hit_boundary = false;
                    let mut clean_walk = true;
                    for step in 0..=cap {
                        if step > 0 && cur == t0 {
                            return None;
                        }
                        if step == cap {
                            clean_walk = false;
                            break;
                        }
                        let tri = self.t[cur];
                        let n1 = NEXT3[pos];
                        let n2 = PREV3[pos];
                        if tri[n1] == b {
                            return Some((cur, n2));
                        }
                        if tri[n2] == b {
                            return Some((cur, n1));
                        }
                        let next_t = self.nb[cur][n2];
                        if next_t == NONE {
                            hit_boundary = true;
                            break;
                        }
                        cur = next_t as usize;
                        let Some(np) = self.corner_of(cur, a) else {
                            clean_walk = false;
                            break;
                        };
                        pos = np;
                    }
                    if clean_walk && hit_boundary {
                        let mut cur = self.nb[t0][NEXT3[pos0]];
                        let mut steps = 0usize;
                        while cur != NONE {
                            if cur as usize == t0 || steps >= cap {
                                clean_walk = false;
                                break;
                            }
                            steps += 1;
                            let ci = cur as usize;
                            let Some(cpos) = self.corner_of(ci, a) else {
                                clean_walk = false;
                                break;
                            };
                            let tri = self.t[ci];
                            let n1 = NEXT3[cpos];
                            let n2 = PREV3[cpos];
                            if tri[n1] == b {
                                return Some((ci, n2));
                            }
                            if tri[n2] == b {
                                return Some((ci, n1));
                            }
                            cur = self.nb[ci][n1];
                        }
                        if clean_walk {
                            return None;
                        }
                    }
                }
            }
        }
        self.find_edge_scan(a, b)
    }

    fn find_edge_scan(&self, a: u32, b: u32) -> Option<(usize, usize)> {
        for (ti, tri) in self.t.iter().enumerate() {
            for k in 0..3 {
                let (u, v) = (tri[NEXT3[k]], tri[PREV3[k]]);
                if (u == a && v == b) || (u == b && v == a) {
                    return Some((ti, k));
                }
            }
        }
        None
    }

    fn mark_fixed(&mut self, t: usize, k: usize) {
        self.fixed[t] |= 1u8 << k;
        let u = self.nb[t][k];
        if u != NONE {
            if let Some(j) = self.opposite_corner(u, t) {
                self.fixed[u as usize] |= 1u8 << j;
            }
        }
    }

    /// Strict crossing of segment `a-b` and segment `u-v` (no shared or touching endpoints).
    #[inline]
    fn crosses(&self, a: u32, b: u32, u: u32, v: u32) -> bool {
        if u == a || u == b || v == a || v == b {
            return false;
        }
        let (pa, pb, pu, pv) = (self.pt(a), self.pt(b), self.pt(u), self.pt(v));
        let o1 = orient(pa, pb, pu);
        let o2 = orient(pa, pb, pv);
        let o3 = orient(pu, pv, pa);
        let o4 = orient(pu, pv, pb);
        ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
            && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    }

    /// Collect crossing edges along `a -> b` by walking from `a`'s fan across `nb` to `b` in O(crossings).
    /// Returns `Some(false)` if a fixed crossing edge is encountered (constraint recovery impossible),
    /// `Some(true)` if the walk reached `b` cleanly, or `None` if a degenerate geometry requires full scan fallback.
    fn collect_crossings_walk(
        &self,
        a: u32,
        b: u32,
        queue: &mut VecDeque<(u32, u32)>,
    ) -> Option<bool> {
        let t0 = *self.v_tri.get(a as usize)? as usize;
        if t0 >= self.t.len() {
            return None;
        }
        let pos0 = self.corner_of(t0, a)?;
        let cap = self.t.len();

        // Find the unique triangle in `a`'s fan whose opposite edge crosses `a -> b`.
        let mut start_hit: Option<(usize, usize)> = None;
        let mut cur = t0;
        let mut pos = pos0;
        let mut hit_boundary = false;
        for step in 0..=cap {
            if step > 0 && cur == t0 {
                break;
            }
            if step == cap {
                return None;
            }
            let tri = self.t[cur];
            let (u, v) = (tri[NEXT3[pos]], tri[PREV3[pos]]);
            if self.crosses(a, b, u, v) {
                start_hit = Some((cur, pos));
                break;
            }
            let next_t = self.nb[cur][PREV3[pos]];
            if next_t == NONE {
                hit_boundary = true;
                break;
            }
            cur = next_t as usize;
            pos = self.corner_of(cur, a)?;
        }
        if start_hit.is_none() && hit_boundary {
            let mut c = self.nb[t0][NEXT3[pos0]];
            let mut steps = 0usize;
            while c != NONE {
                if c as usize == t0 || steps >= cap {
                    return None;
                }
                steps += 1;
                let ci = c as usize;
                let cpos = self.corner_of(ci, a)?;
                let tri = self.t[ci];
                let (u, v) = (tri[NEXT3[cpos]], tri[PREV3[cpos]]);
                if self.crosses(a, b, u, v) {
                    start_hit = Some((ci, cpos));
                    break;
                }
                c = self.nb[ci][NEXT3[cpos]];
            }
        }
        let (mut tri_idx, mut exit_k) = start_hit?;
        queue.clear();
        for _ in 0..=cap {
            if self.is_fixed(tri_idx, exit_k) {
                return Some(false);
            }
            let tri = self.t[tri_idx];
            let (u, v) = (tri[NEXT3[exit_k]], tri[PREV3[exit_k]]);
            queue.push_back((u, v));
            let next_u32 = self.nb[tri_idx][exit_k];
            if next_u32 == NONE {
                queue.clear();
                return None;
            }
            let next_idx = next_u32 as usize;
            let ntri = self.t[next_idx];
            let enter_k = self.opposite_corner(next_u32, tri_idx)?;
            let opp_v = ntri[enter_k];
            if opp_v == b {
                return Some(true);
            }
            let k1 = NEXT3[enter_k];
            let k2 = PREV3[enter_k];
            let c1 = self.crosses(a, b, ntri[NEXT3[k1]], ntri[PREV3[k1]]);
            let c2 = self.crosses(a, b, ntri[NEXT3[k2]], ntri[PREV3[k2]]);
            match (c1, c2) {
                (true, false) => {
                    tri_idx = next_idx;
                    exit_k = k1;
                }
                (false, true) => {
                    tri_idx = next_idx;
                    exit_k = k2;
                }
                _ => {
                    queue.clear();
                    return None;
                }
            }
        }
        queue.clear();
        None
    }

    /// Make `a-b` an edge of the triangulation by edge flips (no new vertices) and fix it.
    fn constrain_with_queue(
        &mut self,
        a: u32,
        b: u32,
        queue: &mut VecDeque<(u32, u32)>,
    ) -> Option<()> {
        if a == b {
            return Some(());
        }
        let (pa, pb) = (self.pt(a), self.pt(b));
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len_sq = dx * dx + dy * dy;
        let len = len_sq.sqrt();
        if len <= self.tol {
            return None;
        }
        let tol_cross = self.tol * len;
        let inv_len_sq = 1.0 / len_sq;
        let s_eps = self.tol / len;
        let min_x = pa[0].min(pb[0]) - self.tol;
        let max_x = pa[0].max(pb[0]) + self.tol;
        let min_y = pa[1].min(pb[1]) - self.tol;
        let max_y = pa[1].max(pb[1]) + self.tol;
        // A vertex lying on the segment splits it.
        let mut on_seg: Option<(f64, u32)> = None;
        let mut consider = |w: u32, pw: [f64; 2]| {
            if pw[0] < min_x || pw[0] > max_x || pw[1] < min_y || pw[1] > max_y {
                return;
            }
            let s = ((pw[0] - pa[0]) * dx + (pw[1] - pa[1]) * dy) * inv_len_sq;
            if s > s_eps && (1.0 - s) > s_eps && on_seg.is_none_or(|(s0, _)| s < s0) {
                on_seg = Some((s, w));
            }
        };
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                vabsq_f64, vandq_u64, vcgtq_f64, vdupq_n_f64, vld2q_f64, vminvq_u32, vmulq_f64,
                vreinterpretq_u32_u64, vsubq_f64,
            };
            // SAFETY: baseline aarch64 NEON vector ops matching scalar IEEE-754 mul/sub order (no FMA).
            let vpax = unsafe { vdupq_n_f64(pa[0]) };
            // SAFETY: baseline aarch64 NEON vector dup.
            let vpay = unsafe { vdupq_n_f64(pa[1]) };
            // SAFETY: baseline aarch64 NEON vector dup.
            let vdx = unsafe { vdupq_n_f64(dx) };
            // SAFETY: baseline aarch64 NEON vector dup.
            let vdy = unsafe { vdupq_n_f64(dy) };
            // SAFETY: baseline aarch64 NEON vector dup.
            let vtol = unsafe { vdupq_n_f64(tol_cross) };
            let mut groups = self.p.chunks_exact(4);
            for (group, pts) in groups.by_ref().enumerate() {
                let p0 = pts.as_ptr().cast::<f64>();
                // SAFETY: `pts` has 4 contiguous `[f64; 2]` elements (8 `f64`s).
                let xy0 = unsafe { vld2q_f64(p0) };
                // SAFETY: `p0.add(4)` points to elements `2..4` within `pts`.
                let p1 = unsafe { p0.add(4) };
                // SAFETY: second pair within `pts` (`4..8`).
                let xy1 = unsafe { vld2q_f64(p1) };
                // SAFETY: exact IEEE-754 subtraction `pw.y - pa.y` (pair 0).
                let dy0 = unsafe { vsubq_f64(xy0.1, vpay) };
                // SAFETY: exact IEEE-754 subtraction `pw.x - pa.x` (pair 0).
                let dx0 = unsafe { vsubq_f64(xy0.0, vpax) };
                // SAFETY: exact IEEE-754 multiplication `dx * (pw.y - pa.y)` (pair 0).
                let a0 = unsafe { vmulq_f64(vdx, dy0) };
                // SAFETY: exact IEEE-754 multiplication `dy * (pw.x - pa.x)` (pair 0).
                let b0 = unsafe { vmulq_f64(vdy, dx0) };
                // SAFETY: exact IEEE-754 subtraction `a0 - b0` (pair 0).
                let d0 = unsafe { vsubq_f64(a0, b0) };
                // SAFETY: exact IEEE-754 subtraction `pw.y - pa.y` (pair 1).
                let dy1 = unsafe { vsubq_f64(xy1.1, vpay) };
                // SAFETY: exact IEEE-754 subtraction `pw.x - pa.x` (pair 1).
                let dx1 = unsafe { vsubq_f64(xy1.0, vpax) };
                // SAFETY: exact IEEE-754 multiplication `dx * (pw.y - pa.y)` (pair 1).
                let a1 = unsafe { vmulq_f64(vdx, dy1) };
                // SAFETY: exact IEEE-754 multiplication `dy * (pw.x - pa.x)` (pair 1).
                let b1 = unsafe { vmulq_f64(vdy, dx1) };
                // SAFETY: exact IEEE-754 subtraction `a1 - b1` (pair 1).
                let d1 = unsafe { vsubq_f64(a1, b1) };
                // SAFETY: exact IEEE-754 abs (pair 0).
                let ad0 = unsafe { vabsq_f64(d0) };
                // SAFETY: lane is `u64::MAX` iff `|det| > tol_cross` (false on NaN).
                let f0 = unsafe { vcgtq_f64(ad0, vtol) };
                // SAFETY: exact IEEE-754 abs (pair 1).
                let ad1 = unsafe { vabsq_f64(d1) };
                // SAFETY: lane is `u64::MAX` iff `|det| > tol_cross` (false on NaN).
                let f1 = unsafe { vcgtq_f64(ad1, vtol) };
                // SAFETY: bitwise AND of both `far` masks.
                let both = unsafe { vandq_u64(f0, f1) };
                // SAFETY: reinterpret `u64x2` as `u32x4` for horizontal min.
                let both_u32 = unsafe { vreinterpretq_u32_u64(both) };
                // SAFETY: horizontal min is non-zero iff all 4 lanes are strictly `far`.
                let all_far = unsafe { vminvq_u32(both_u32) } != 0;
                if all_far {
                    continue;
                }
                let base = (group * 4) as u32;
                for (i, &pw) in pts.iter().enumerate() {
                    let w = base + i as u32;
                    let far = (dx * (pw[1] - pa[1]) - dy * (pw[0] - pa[0])).abs() > tol_cross;
                    if w != a && w != b && !far {
                        consider(w, pw);
                    }
                }
            }
            let tail = groups.remainder();
            let start = (self.p.len() - tail.len()) as u32;
            for (i, &pw) in tail.iter().enumerate() {
                let w = start + i as u32;
                let far = (dx * (pw[1] - pa[1]) - dy * (pw[0] - pa[0])).abs() > tol_cross;
                if w != a && w != b && !far {
                    consider(w, pw);
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // Test four vertices together, then visit possible splits in index order
            // so ties still select the first vertex. Keep the scalar test for the tail.
            let mut groups = self.p.chunks_exact(4);
            for (group, points) in groups.by_ref().enumerate() {
                let start = (group * 4) as u32;
                let mut mask = 0u32;
                for (i, &pw) in points.iter().enumerate() {
                    let w = start + i as u32;
                    let far = (dx * (pw[1] - pa[1]) - dy * (pw[0] - pa[0])).abs() > tol_cross;
                    mask |= u32::from((w != a) & (w != b) & !far) << i;
                }
                while mask != 0 {
                    let i = mask.trailing_zeros();
                    consider(start + i, points[i as usize]);
                    mask &= mask - 1;
                }
            }
            let tail = groups.remainder();
            let start = (self.p.len() - tail.len()) as u32;
            for (i, &pw) in tail.iter().enumerate() {
                let w = start + i as u32;
                if (w == a) | (w == b) | ((dx * (pw[1] - pa[1]) - dy * (pw[0] - pa[0])).abs() > tol_cross) {
                    continue;
                }
                consider(w, pw);
            }
        }
        if let Some((_, w)) = on_seg {
            self.constrain_with_queue(a, w, queue)?;
            return self.constrain_with_queue(w, b, queue);
        }
        if let Some((t, k)) = self.find_edge(a, b) {
            self.mark_fixed(t, k);
            return Some(());
        }
        match self.collect_crossings_walk(a, b, queue) {
            Some(false) => return None,
            Some(true) => {}
            None => {
                queue.clear();
                for (ti, tri) in self.t.iter().enumerate() {
                    for k in 0..3 {
                        let n = self.nb[ti][k];
                        if n != NONE && (n as usize) < ti {
                            continue;
                        }
                        let (u, v) = (tri[NEXT3[k]], tri[PREV3[k]]);
                        if self.crosses(a, b, u, v) {
                            if self.is_fixed(ti, k) {
                                return None;
                            }
                            queue.push_back((u, v));
                        }
                    }
                }
            }
        }
        let mut stall = 0usize;
        let cap = 64 * (self.t.len() + 4);
        let mut steps = 0usize;
        while let Some((u, v)) = queue.pop_front() {
            steps += 1;
            if steps > cap || stall > queue.len() + 1 {
                return None;
            }
            let (t, k) = self.find_edge(u, v)?;
            let tri = self.t[t];
            let n = self.nb[t][k];
            if n == NONE {
                return None;
            }
            let (w, eb, ec) = (tri[k], tri[NEXT3[k]], tri[PREV3[k]]);
            let ut = self.t[n as usize];
            let j = self.opposite_corner(n, t)?;
            let d = ut[j];
            let (pw, peb, pec, pd) = (self.pt(w), self.pt(eb), self.pt(ec), self.pt(d));
            if !(orient(pw, peb, pd) > 0.0 && orient(pw, pd, pec) > 0.0) {
                queue.push_back((u, v));
                stall += 1;
                continue;
            }
            stall = 0;
            self.flip(t, k, n, j);
            if self.crosses(a, b, w, d) {
                queue.push_back((w, d));
            }
        }
        let (t, k) = self.find_edge(a, b)?;
        self.mark_fixed(t, k);
        Some(())
    }

    /// Twice the area of the starting triangle (its three corners are points 0, 1, 2).
    #[inline]
    pub fn area2_of_corners(&self) -> f64 {
        orient(self.p[0], self.p[1], self.p[2])
    }

    /// Twice the area of triangle `t` (positive for a valid triangulation).
    #[inline]
    pub fn area2(&self, t: usize) -> f64 {
        let tri = self.t[t];
        orient(self.pt(tri[0]), self.pt(tri[1]), self.pt(tri[2]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_classification_matches_signed_distance_at_tolerance_and_extreme_scales() {
        let mut cdt = Cdt::with_capacity(3, 1);
        for tol in [1e-9_f64, 1e-200, 1e200, 0.0, 1e-9] {
            let above = f64::from_bits(tol.to_bits() + 1);
            let below = f64::from_bits(tol.to_bits().saturating_sub(1));
            for len in [1e-200_f64, 1e-155, 0.3, 1.0, 3.0, 1e150, 1e200] {
                assert!(cdt.reset([[0.0, 0.0], [len, 0.0], [0.0, 1.0]], tol));
                let class = |d: f64| (d.is_nan(), d < -tol, d <= tol);
                for y in [0.0, below, tol, above, 1e-12, 1.0, f64::INFINITY, f64::NAN] {
                    for signed in [y, -y] {
                        let q = [len * 0.5, signed];
                        let len_sq = len * len;
                        let expected = if len_sq <= 0.0 {
                            f64::NAN
                        } else {
                            orient(cdt.p[0], cdt.p[1], q) / len_sq.sqrt()
                        };
                        assert_eq!(
                            class(cdt.edge_test_value(0, 2, q)),
                            class(expected),
                            "len={len}, tol={tol}, y={signed}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn slot_lookup_preserves_first_match_and_missing_neighbors() {
        let values = [0, 1, 2, NONE];
        for a in values {
            for b in values {
                for c in values {
                    let slots = [a, b, c];
                    for target in values {
                        let expected = slots.iter().position(|&v| v == target);
                        assert_eq!(slot_of(slots, target), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn constraints_split_at_collinear_vertices_in_groups_and_tail() {
        let mut cdt = Cdt::with_capacity(12, 24);
        let mut queue = VecDeque::new();
        // Insert in a different order from the walk along the segment.
        for extra in 0..4 {
            assert!(cdt.reset([[0., 0.], [16., 0.], [0., 16.]], 1e-9));
            for p in [[1., 1.], [5., 5.], [3., 3.], [2., 2.], [6., 6.]] {
                assert!(cdt.insert(p).is_some());
            }
            for x in [4., 7., 1.5].into_iter().take(extra) {
                assert!(cdt.insert([x, x]).is_some());
            }
            assert!(cdt.constrain_with_queue(3, 7, &mut queue).is_some());
            let mut path = vec![3, 6, 5, 4, 7];
            if extra >= 1 {
                path.insert(3, 8);
            }
            if extra == 3 {
                path.insert(1, 10);
            }
            for pair in path.windows(2) {
                assert!(cdt.find_edge(pair[0], pair[1]).is_some_and(|(t, k)| cdt.is_fixed(t, k)));
            }
            if extra >= 2 {
                assert!(cdt.find_edge(7, 9).is_some_and(|(t, k)| !cdt.is_fixed(t, k)));
            }
        }
    }

    #[test]
    fn neighbour_slots_follow_flips_and_fixed_edge_splits() {
        fn check(cdt: &Cdt) {
            for (t, tri) in cdt.t.iter().enumerate() {
                for (k, &u) in cdt.nb[t].iter().enumerate() {
                    if u == NONE {
                        continue;
                    }
                    let Some(j) = cdt.opposite_corner(u, t) else {
                        panic!("missing reverse edge from {u} to {t}");
                    };
                    let other = cdt.t[u as usize];
                    assert_eq!(other[(j + 1) % 3], tri[(k + 2) % 3]);
                    assert_eq!(other[(j + 2) % 3], tri[(k + 1) % 3]);
                    assert_eq!(cdt.is_fixed(t, k), cdt.is_fixed(u as usize, j));
                }
            }
        }

        let mut cdt = Cdt::with_capacity(8, 12);
        assert!(cdt.reset([[0., 0.], [8., 0.], [0., 8.]], 1e-9));
        for (i, p) in [[2., 0.], [0., 2.], [2., 2.]].into_iter().enumerate() {
            assert_eq!(cdt.insert(p), Some(i as u32 + 3));
            check(&cdt);
        }
        // Force a flip by constraining the missing diagonal of the square.
        let (a, b) = if cdt.find_edge(0, 5).is_none() { (0, 5) } else { (3, 4) };
        assert!(cdt.find_edge(a, b).is_none());
        assert!(cdt.constrain_with_queue(a, b, &mut VecDeque::new()).is_some());
        check(&cdt);
        assert_eq!(cdt.insert([1., 1.]), Some(6));
        check(&cdt);
        for v in [a, b] {
            assert!(cdt.find_edge(v, 6).is_some_and(|(t, k)| cdt.is_fixed(t, k)));
        }
    }

    #[test]
    fn legalization_respects_a_fixed_diagonal_and_checks_both_sides() {
        let mut cdt = Cdt::with_capacity(16, 32);
        assert!(cdt.reset([[0., 0.], [16., 0.], [0., 16.]], 1e-9));
        assert_eq!(cdt.insert([2., 4.]), Some(3));
        assert_eq!(cdt.insert([10., 4.]), Some(4));
        assert!(cdt
            .constrain_with_queue(3, 4, &mut VecDeque::new())
            .is_some());

        // The first two points would make the diagonal illegal without the
        // constraint. Later insertions split boundary and interior triangles.
        let points = [[5., 5.], [6., 3.], [7., 0.], [0., 6.], [8., 6.], [3., 2.]];
        for (i, p) in points.into_iter().enumerate() {
            assert_eq!(cdt.insert(p), Some(5 + i as u32));
            let (t, k) = cdt.find_edge(3, 4).expect("missing diagonal");
            assert!(cdt.is_fixed(t, k));
            let u = cdt.nb[t][k];
            assert_ne!(u, NONE);
            let j = cdt.opposite_corner(u, t).expect("missing reverse edge");
            assert!(cdt.is_fixed(u as usize, j));

            for (t, tri) in cdt.t.iter().enumerate() {
                let [a, b, c] = tri.map(|v| cdt.pt(v));
                for (k, &u) in cdt.nb[t].iter().enumerate() {
                    if u != NONE && !cdt.is_fixed(t, k) {
                        let j = cdt.opposite_corner(u, t).expect("missing reverse edge");
                        let d = cdt.pt(cdt.t[u as usize][j]);
                        assert!(incircle(a, b, c, d) <= 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn insertion_distinguishes_corners_edges_and_interior() {
        let mut cdt = Cdt::with_capacity(8, 8);
        let corners = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]];
        for (i, &p) in corners.iter().enumerate() {
            assert!(cdt.reset(corners, 1e-9));
            assert_eq!(cdt.insert(p), Some(i as u32));
            assert_eq!(cdt.t.len(), 1);
        }
        for p in [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.5, -1e-9]] {
            assert!(cdt.reset(corners, 1e-9));
            assert_eq!(cdt.insert(p), Some(3));
            assert_eq!(cdt.t.len(), 2);
        }
        assert!(cdt.reset(corners, 1e-9));
        assert_eq!(cdt.insert([0.5, -1.1e-9]), None);
        assert_eq!(cdt.insert([0.5, 1.1e-9]), Some(3));
        assert_eq!(cdt.t.len(), 3);
        assert_eq!(cdt.insert([0.5, 1.1e-9]), Some(3));
    }

    #[test]
    fn constrain_with_queue_simd_matches_across_group_remainders() {
        let mut cdt = Cdt::with_capacity(32, 64);
        let mut queue = VecDeque::new();
        // Exercise `chunks_exact(4)` with remainders 0, 1, 2, 3 and multiple off-line + collinear vertices.
        for extra in 0..8 {
            assert!(cdt.reset([[0., 0.], [32., 0.], [0., 32.]], 1e-9));
            let a = cdt.insert([2., 2.]).unwrap();
            let b = cdt.insert([14., 14.]).unwrap();
            let mut collinear = vec![[6., 6.], [10., 10.]];
            if extra >= 4 {
                collinear.push([4., 4.]);
            }
            for p in collinear {
                assert!(cdt.insert(p).is_some());
            }
            // Add off-diagonal points across all remainder counts.
            for k in 0..extra {
                let x = 1.0 + k as f64 * 1.3;
                let y = 18.0 - k as f64 * 0.7;
                assert!(cdt.insert([x, y]).is_some());
            }
            assert!(cdt.constrain_with_queue(a, b, &mut queue).is_some());
            let mut expected = vec![a, 5, 6, b];
            if extra >= 4 {
                expected.insert(1, 7);
            }
            for w in expected.windows(2) {
                let (t, k) = cdt.find_edge(w[0], w[1]).expect("missing constrained sub-edge");
                assert!(cdt.is_fixed(t, k));
                let u = cdt.nb[t][k];
                assert_ne!(u, NONE);
                let j = cdt.opposite_corner(u, t).unwrap();
                assert!(cdt.is_fixed(u as usize, j));
            }
        }
    }
}
