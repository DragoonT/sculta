//! Pure-Rust rational tensor-product NURBS surface evaluator & tessellator.
//!
//! Supports arbitrary clamped/unclamped B-spline and rational NURBS patches
//! (`B_SPLINE_SURFACE_WITH_KNOTS` / `RATIONAL_B_SPLINE_SURFACE`), exact first
//! partial derivatives via Cox-de Boor recursion, Coons patch construction, and
//! deterministic quad-grid tessellation into [`sculta_core::PolyMesh`].

use crate::{CadError, Result};
use sculta_core::math::Vec3;
use sculta_core::PolyMesh;
use smallvec::smallvec;

/// Tessellation controls for [`NurbsSurface::tessellate`].
#[derive(Debug, Clone, Copy)]
pub struct NurbsTessOptions {
    pub u_segs: usize,
    pub v_segs: usize,
    pub op_id: u32,
}

impl Default for NurbsTessOptions {
    fn default() -> Self {
        Self {
            u_segs: 24,
            v_segs: 24,
            op_id: 1,
        }
    }
}

/// Rational tensor-product NURBS surface `S(u, v)`.
#[derive(Debug, Clone)]
pub struct NurbsSurface {
    pub degree_u: usize,
    pub degree_v: usize,
    pub knots_u: Vec<f64>,
    pub knots_v: Vec<f64>,
    /// Control net `[u_idx][v_idx]` with shape `nu × nv`.
    pub ctrl_pts: Vec<Vec<Vec3>>,
    /// Rational weights `[u_idx][v_idx]` with shape `nu × nv` (all > 0).
    pub weights: Vec<Vec<f64>>,
}

/// Maximum supported NURBS degree (matches OpenCascade `Geom_BSplineSurface::MaxDegree`).
pub const MAX_NURBS_DEGREE: usize = 25;

impl NurbsSurface {
    /// Construct and validate a rational tensor-product NURBS surface.
    pub fn new(
        degree_u: usize,
        degree_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        ctrl_pts: Vec<Vec<Vec3>>,
        weights: Option<Vec<Vec<f64>>>,
    ) -> Result<Self> {
        let nu = ctrl_pts.len();
        if nu < 2 {
            return Err(CadError::Nurbs(
                "NURBS surface requires at least 2 control rows in U".into(),
            ));
        }
        let nv = ctrl_pts[0].len();
        if nv < 2 || ctrl_pts.iter().any(|row| row.len() != nv) {
            return Err(CadError::Nurbs(
                "NURBS control net must be rectangular with at least 2 columns in V".into(),
            ));
        }
        if degree_u == 0
            || degree_u >= nu
            || degree_u > MAX_NURBS_DEGREE
            || degree_v == 0
            || degree_v >= nv
            || degree_v > MAX_NURBS_DEGREE
        {
            return Err(CadError::Nurbs(format!(
                "invalid NURBS degrees ({degree_u}, {degree_v}) for control net {nu}×{nv} (max degree {MAX_NURBS_DEGREE})"
            )));
        }
        if knots_u.len() != nu + degree_u + 1 {
            return Err(CadError::Nurbs(format!(
                "knots_u length {} != nu ({nu}) + degree_u ({degree_u}) + 1",
                knots_u.len()
            )));
        }
        if knots_v.len() != nv + degree_v + 1 {
            return Err(CadError::Nurbs(format!(
                "knots_v length {} != nv ({nv}) + degree_v ({degree_v}) + 1",
                knots_v.len()
            )));
        }
        if knots_u
            .windows(2)
            .any(|w| !w[0].is_finite() || !w[1].is_finite() || w[1] < w[0])
            || knots_v
                .windows(2)
                .any(|w| !w[0].is_finite() || !w[1].is_finite() || w[1] < w[0])
        {
            return Err(CadError::Nurbs(
                "NURBS knot vectors must be finite and non-decreasing".into(),
            ));
        }
        let weights = match weights {
            Some(w) => {
                if w.len() != nu || w.iter().any(|r| r.len() != nv) {
                    return Err(CadError::Nurbs(
                        "NURBS weight grid dimensions must match control net".into(),
                    ));
                }
                if w.iter().flatten().any(|&v| !v.is_finite() || v <= 0.0) {
                    return Err(CadError::Nurbs(
                        "NURBS weights must be finite and strictly positive".into(),
                    ));
                }
                w
            }
            None => vec![vec![1.0; nv]; nu],
        };
        Ok(Self {
            degree_u,
            degree_v,
            knots_u,
            knots_v,
            ctrl_pts,
            weights,
        })
    }

    /// Construct from STEP `B_SPLINE_SURFACE_WITH_KNOTS` multiplicity + unique-knot arrays.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors STEP B_SPLINE_SURFACE_WITH_KNOTS parameter list"
    )]
    pub fn from_step_knots(
        degree_u: usize,
        degree_v: usize,
        mults_u: &[usize],
        unique_knots_u: &[f64],
        mults_v: &[usize],
        unique_knots_v: &[f64],
        ctrl_pts: Vec<Vec<Vec3>>,
        weights: Option<Vec<Vec<f64>>>,
    ) -> Result<Self> {
        let nu = ctrl_pts.len();
        if nu < 2 {
            return Err(CadError::Nurbs(
                "NURBS surface requires at least 2 control rows in U".into(),
            ));
        }
        let nv = ctrl_pts[0].len();
        if nv < 2 || ctrl_pts.iter().any(|row| row.len() != nv) {
            return Err(CadError::Nurbs(
                "NURBS control net must be rectangular with at least 2 columns in V".into(),
            ));
        }
        if degree_u == 0
            || degree_u >= nu
            || degree_u > MAX_NURBS_DEGREE
            || degree_v == 0
            || degree_v >= nv
            || degree_v > MAX_NURBS_DEGREE
        {
            return Err(CadError::Nurbs(format!(
                "invalid NURBS degrees ({degree_u}, {degree_v}) for control net {nu}×{nv} (max degree {MAX_NURBS_DEGREE})"
            )));
        }
        let expected_u = nu
            .checked_add(degree_u)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| CadError::Nurbs("NURBS U knot count overflow".into()))?;
        let expected_v = nv
            .checked_add(degree_v)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| CadError::Nurbs("NURBS V knot count overflow".into()))?;
        let knots_u = expand_step_knots(mults_u, unique_knots_u, expected_u)?;
        let knots_v = expand_step_knots(mults_v, unique_knots_v, expected_v)?;
        Self::new(degree_u, degree_v, knots_u, knots_v, ctrl_pts, weights)
    }

    /// Construct a clamped uniform B-spline surface directly from a rectangular control net.
    pub fn clamped_uniform(
        degree_u: usize,
        degree_v: usize,
        ctrl_pts: Vec<Vec<Vec3>>,
        weights: Option<Vec<Vec<f64>>>,
    ) -> Result<Self> {
        let nu = ctrl_pts.len();
        let nv = ctrl_pts.first().map_or(0, Vec::len);
        if nu < 2 || nv < 2 {
            return Err(CadError::Nurbs("control net must be at least 2×2".into()));
        }
        let du = degree_u.clamp(1, nu - 1);
        let dv = degree_v.clamp(1, nv - 1);
        let ku = uniform_clamped_knots(nu, du);
        let kv = uniform_clamped_knots(nv, dv);
        Self::new(du, dv, ku, kv, ctrl_pts, weights)
    }

    /// Bilinear NURBS patch through four corner points.
    pub fn bilinear_patch(p00: Vec3, p10: Vec3, p01: Vec3, p11: Vec3) -> Result<Self> {
        Self::clamped_uniform(1, 1, vec![vec![p00, p01], vec![p10, p11]], None)
    }

    /// Bilinearly blended Coons patch interpolating four boundary polylines
    /// `u0(v)`, `u1(v)` (len `nv`) and `v0(u)`, `v1(u)` (len `nu`).
    pub fn coons_patch(
        u0_curve: &[Vec3],
        u1_curve: &[Vec3],
        v0_curve: &[Vec3],
        v1_curve: &[Vec3],
    ) -> Result<Self> {
        let nv = u0_curve.len();
        let nu = v0_curve.len();
        if nv < 2 || u1_curve.len() != nv || nu < 2 || v1_curve.len() != nu {
            return Err(CadError::Nurbs(
                "Coons patch opposing boundary curves must have matching lengths >= 2".into(),
            ));
        }
        let p00 = u0_curve[0];
        let p01 = u0_curve[nv - 1];
        let p10 = u1_curve[0];
        let p11 = u1_curve[nv - 1];
        let mut net = vec![vec![Vec3::ZERO; nv]; nu];
        for (i, row) in net.iter_mut().enumerate() {
            let u = i as f64 / (nu - 1) as f64;
            for (j, cell) in row.iter_mut().enumerate() {
                let v = j as f64 / (nv - 1) as f64;
                let lc = u0_curve[j] * (1.0 - u) + u1_curve[j] * u;
                let ld = v0_curve[i] * (1.0 - v) + v1_curve[i] * v;
                let b = p00 * ((1.0 - u) * (1.0 - v))
                    + p10 * (u * (1.0 - v))
                    + p01 * ((1.0 - u) * v)
                    + p11 * (u * v);
                *cell = lc + ld - b;
            }
        }
        let du = (nu - 1).min(3);
        let dv = (nv - 1).min(3);
        Self::clamped_uniform(du, dv, net, None)
    }

    /// Valid parameter domain `(u_min, u_max)` and `(v_min, v_max)`.
    pub fn domain(&self) -> ((f64, f64), (f64, f64)) {
        let u0 = self.knots_u[self.degree_u];
        let u1 = self.knots_u[self.ctrl_pts.len()];
        let v0 = self.knots_v[self.degree_v];
        let v1 = self.knots_v[self.ctrl_pts[0].len()];
        ((u0, u1), (v0, v1))
    }

    /// Evaluate surface position `S(u, v)`.
    pub fn eval_point(&self, u: f64, v: f64) -> Vec3 {
        self.eval_point_and_partials(u, v).0
    }

    /// Evaluate `(S(u, v), dS/du, dS/dv)` via exact rational quotient rule.
    pub fn eval_point_and_partials(&self, u: f64, v: f64) -> (Vec3, Vec3, Vec3) {
        let ((u0, u1), (v0, v1)) = self.domain();
        let uc = u.clamp(u0, u1);
        let vc = v.clamp(v0, v1);

        let nu = self.ctrl_pts.len();
        let nv = self.ctrl_pts[0].len();
        let span_u = find_knot_span(nu, self.degree_u, uc, &self.knots_u);
        let span_v = find_knot_span(nv, self.degree_v, vc, &self.knots_v);

        let (bu, dbu) = basis_and_first_deriv(span_u, uc, self.degree_u, &self.knots_u);
        let (bv, dbv) = basis_and_first_deriv(span_v, vc, self.degree_v, &self.knots_v);

        let mut a = Vec3::ZERO;
        let mut au = Vec3::ZERO;
        let mut av = Vec3::ZERO;
        let mut w = 0.0;
        let mut wu = 0.0;
        let mut wv = 0.0;

        for iu in 0..=self.degree_u {
            let ci = span_u - self.degree_u + iu;
            for iv in 0..=self.degree_v {
                let cj = span_v - self.degree_v + iv;
                let wt = self.weights[ci][cj];
                let p = self.ctrl_pts[ci][cj];
                let b_uv = bu[iu] * bv[iv] * wt;
                let du_v = dbu[iu] * bv[iv] * wt;
                let u_dv = bu[iu] * dbv[iv] * wt;
                a += p * b_uv;
                au += p * du_v;
                av += p * u_dv;
                w += b_uv;
                wu += du_v;
                wv += u_dv;
            }
        }

        let inv_w = if w.abs() > 1e-15 { 1.0 / w } else { 1.0 };
        let s = a * inv_w;
        let su = (au - s * wu) * inv_w;
        let sv = (av - s * wv) * inv_w;
        (s, su, sv)
    }

    /// Evaluate `(position, unit_normal)` at `(u, v)`.
    pub fn eval_point_and_normal(&self, u: f64, v: f64) -> (Vec3, Vec3) {
        let (p, su, sv) = self.eval_point_and_partials(u, v);
        let n = su.cross(sv);
        let unit_n = if n.len_sq() > 1e-24 {
            n.normalized()
        } else {
            Vec3::Z
        };
        (p, unit_n)
    }

    /// Project a 3D point onto the closest `(u, v)` parameter in this NURBS patch's domain
    /// using a coarse grid seed followed by damped Gauss-Newton refinement.
    pub fn project_uv(&self, target: Vec3) -> (f64, f64) {
        let ((u0, u1), (v0, v1)) = self.domain();
        const GRID: usize = 16;
        let mut best_u = 0.5 * (u0 + u1);
        let mut best_v = 0.5 * (v0 + v1);
        let mut best_d2 = f64::INFINITY;
        for i in 0..=GRID {
            let u = u0 + (u1 - u0) * (i as f64 / GRID as f64);
            for j in 0..=GRID {
                let v = v0 + (v1 - v0) * (j as f64 / GRID as f64);
                let d2 = (self.eval_point(u, v) - target).len_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_u = u;
                    best_v = v;
                }
            }
        }
        let (mut u, mut v) = (best_u, best_v);
        for _ in 0..12 {
            let (p, su, sv) = self.eval_point_and_partials(u, v);
            let r = p - target;
            let d2 = r.len_sq();
            if d2 <= 1e-22 {
                break;
            }
            let a00 = su.dot(su);
            let a01 = su.dot(sv);
            let a11 = sv.dot(sv);
            let det = a00 * a11 - a01 * a01;
            if det.abs() <= 1e-24 {
                break;
            }
            let b0 = -su.dot(r);
            let b1 = -sv.dot(r);
            let du = (a11 * b0 - a01 * b1) / det;
            let dv = (a00 * b1 - a01 * b0) / det;
            let mut step = 1.0;
            let mut improved = false;
            for _ in 0..5 {
                let nu = (u + du * step).clamp(u0, u1);
                let nv = (v + dv * step).clamp(v0, v1);
                let nd2 = (self.eval_point(nu, nv) - target).len_sq();
                if nd2 < d2 {
                    u = nu;
                    v = nv;
                    improved = true;
                    break;
                }
                step *= 0.5;
            }
            if !improved || (du * step).abs().max((dv * step).abs()) <= 1e-11 {
                break;
            }
        }
        (u, v)
    }

    /// Tessellate the NURBS patch into an open manifold quad sheet [`PolyMesh`].
    pub fn tessellate(&self, opts: NurbsTessOptions) -> Result<PolyMesh> {
        let u_segs = opts.u_segs.clamp(2, 256);
        let v_segs = opts.v_segs.clamp(2, 256);
        let ((u0, u1), (v0, v1)) = self.domain();

        let mut m = PolyMesh::new();
        let mut grid = vec![vec![0usize; v_segs + 1]; u_segs + 1];
        for (i, row) in grid.iter_mut().enumerate() {
            let u = u0 + (u1 - u0) * (i as f64 / u_segs as f64);
            for (j, slot) in row.iter_mut().enumerate() {
                let v = v0 + (v1 - v0) * (j as f64 / v_segs as f64);
                let p = self.eval_point(u, v);
                if !p.is_finite() {
                    return Err(CadError::Nurbs(
                        "non-finite point encountered during NURBS tessellation".into(),
                    ));
                }
                *slot = m.add_vert(p);
            }
        }
        for i in 0..u_segs {
            for j in 0..v_segs {
                m.add_face(
                    smallvec![
                        grid[i][j],
                        grid[i + 1][j],
                        grid[i + 1][j + 1],
                        grid[i][j + 1]
                    ],
                    opts.op_id,
                    Some("nurbs"),
                );
            }
        }
        Ok(m)
    }
}

/// Evaluate a 1D (possibly rational) STEP `B_SPLINE_CURVE_WITH_KNOTS` into `segs + 1` points
/// along its valid parameter domain.
pub fn eval_bspline_curve_step(
    degree: usize,
    mults: &[usize],
    unique_knots: &[f64],
    ctrl_pts: &[Vec3],
    weights: Option<&[f64]>,
    segs: usize,
) -> Option<Vec<Vec3>> {
    let n = ctrl_pts.len();
    if degree == 0 || degree >= n || degree > MAX_NURBS_DEGREE {
        return None;
    }
    let expected = n.checked_add(degree)?.checked_add(1)?;
    let knots = expand_step_knots(mults, unique_knots, expected).ok()?;
    if let Some(ws) = weights {
        if ws.len() != n || ws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            return None;
        }
    }
    let t0 = knots[degree];
    let t1 = knots[n];
    if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
        return None;
    }
    let steps = segs.clamp(4, 64);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = t0 + (t1 - t0) * (i as f64 / steps as f64);
        let span = find_knot_span(n, degree, t, &knots);
        let (basis, _) = basis_and_first_deriv(span, t, degree, &knots);
        let mut acc = Vec3::ZERO;
        let mut w_sum = 0.0;
        for (j, &bj) in basis.iter().enumerate().take(degree + 1) {
            let ci = span - degree + j;
            let wt = weights.map_or(1.0, |ws| ws[ci]);
            let b = bj * wt;
            acc += ctrl_pts[ci] * b;
            w_sum += b;
        }
        if w_sum.abs() <= 1e-15 {
            return None;
        }
        out.push(acc / w_sum);
    }
    Some(out)
}

fn expand_step_knots(mults: &[usize], unique: &[f64], expected: usize) -> Result<Vec<f64>> {
    if mults.len() != unique.len() || mults.is_empty() {
        return Err(CadError::Nurbs(
            "STEP knot multiplicities and knot values must be non-empty with equal length".into(),
        ));
    }
    let total = mults
        .iter()
        .try_fold(0usize, |acc, &m| acc.checked_add(m))
        .ok_or_else(|| CadError::Nurbs("STEP knot multiplicity sum overflow".into()))?;
    if total != expected {
        return Err(CadError::Nurbs(format!(
            "STEP knot multiplicity sum {total} != expected knot count {expected}"
        )));
    }
    let mut out = Vec::with_capacity(total);
    for (&m, &k) in mults.iter().zip(unique.iter()) {
        for _ in 0..m {
            out.push(k);
        }
    }
    Ok(out)
}

fn uniform_clamped_knots(n_ctrl: usize, degree: usize) -> Vec<f64> {
    let m = n_ctrl + degree + 1;
    let mut knots = vec![0.0; m];
    let internal = m - 2 * (degree + 1);
    let denom = (internal + 1).max(1) as f64;
    for (i, k) in knots.iter_mut().enumerate() {
        if i <= degree {
            *k = 0.0;
        } else if i >= m - degree - 1 {
            *k = 1.0;
        } else {
            *k = (i - degree) as f64 / denom;
        }
    }
    knots
}

fn find_knot_span(n_ctrl: usize, p: usize, u: f64, knots: &[f64]) -> usize {
    if u >= knots[n_ctrl] {
        return n_ctrl - 1;
    }
    if u <= knots[p] {
        return p;
    }
    let mut lo = p;
    let mut hi = n_ctrl;
    let mut mid = (lo + hi) / 2;
    while u < knots[mid] || u >= knots[mid + 1] {
        if u < knots[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
        mid = (lo + hi) / 2;
        if hi - lo <= 1 {
            break;
        }
    }
    mid
}

/// Piegl & Tiller Algorithm A2.3 (orders 0 and 1): non-vanishing basis functions `N_{i-p..i,p}(u)`
/// and their first derivatives `N'_{i-p..i,p}(u)`.
fn basis_and_first_deriv(span: usize, u: f64, p: usize, knots: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut ndu = vec![vec![0.0; p + 1]; p + 1];
    let mut left = vec![0.0; p + 1];
    let mut right = vec![0.0; p + 1];
    ndu[0][0] = 1.0;

    for j in 1..=p {
        left[j] = u - knots[span + 1 - j];
        right[j] = knots[span + j] - u;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = if ndu[j][r].abs() > 1e-15 {
                ndu[r][j - 1] / ndu[j][r]
            } else {
                0.0
            };
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut n_vals = vec![0.0; p + 1];
    let mut d_vals = vec![0.0; p + 1];
    for j in 0..=p {
        n_vals[j] = ndu[j][p];
    }

    let pf = p as f64;
    for r in 0..=p {
        let mut d = 0.0;
        if r >= 1 {
            let denom = ndu[p][r - 1];
            if denom.abs() > 1e-15 {
                d += ndu[r - 1][p - 1] / denom;
            }
        }
        if r < p {
            let denom = ndu[p][r];
            if denom.abs() > 1e-15 {
                d -= ndu[r][p - 1] / denom;
            }
        }
        d_vals[r] = pf * d;
    }
    (n_vals, d_vals)
}
