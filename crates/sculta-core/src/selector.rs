//! Persistent semantic & geometric selectors for faces and edges.
//!
//! Solves the Topological Naming Problem for LLM modeling: agents address geometry by
//! semantic tags, creation lineage, surface normals, dihedral angles, or spatial predicates
//! instead of ephemeral integer indices.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FaceSelector {
    All,
    Top,
    Bottom,
    Front,
    Back,
    Left,
    Right,
    Sides,
    Normal { dir: Vec3, tol_deg: f64 },
    /// Select faces whose angle from `+Z` (`acos(n.z)`) lies in `[min_deg, max_deg]`.
    Slope { min_deg: f64, max_deg: f64 },
    Tag(String),
    Op(u32),
    MaxZ,
    MinZ,
    MaxX,
    MinX,
    MaxY,
    MinY,
    CoordGt { axis: char, val: f64 },
    CoordLt { axis: char, val: f64 },
    And(Box<FaceSelector>, Box<FaceSelector>),
    Or(Box<FaceSelector>, Box<FaceSelector>),
    Not(Box<FaceSelector>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EdgeSelector {
    All,
    Vertical,
    Horizontal,
    TopRim,
    BottomRim,
    OuterRim,
    Sharp {
        min_deg: f64,
    },
    /// Edges along the intersection seam introduced by the most recent modeling/boolean operation.
    Seam,
    Boundary,
    OnFaces(FaceSelector),
    Between(FaceSelector, FaceSelector),
    And(Box<EdgeSelector>, Box<EdgeSelector>),
    Or(Box<EdgeSelector>, Box<EdgeSelector>),
    Not(Box<EdgeSelector>),
}

impl FaceSelector {
    pub fn parse_simple(s: &str) -> Result<Self, String> {
        let s = s.trim();
        match s.to_lowercase().as_str() {
            "all" | "*" => Ok(Self::All),
            "top" | "+z" => Ok(Self::Top),
            "bottom" | "bot" | "-z" => Ok(Self::Bottom),
            "front" | "-y" => Ok(Self::Front),
            "back" | "+y" => Ok(Self::Back),
            "left" | "-x" => Ok(Self::Left),
            "right" | "+x" => Ok(Self::Right),
            "sides" | "side" => Ok(Self::Sides),
            "max_z" => Ok(Self::MaxZ),
            "min_z" => Ok(Self::MinZ),
            "max_x" => Ok(Self::MaxX),
            "min_x" => Ok(Self::MinX),
            "max_y" => Ok(Self::MaxY),
            "min_y" => Ok(Self::MinY),
            _ => {
                if let Some(t) = s.strip_prefix("tag:") {
                    Ok(Self::Tag(t.to_string()))
                } else {
                    let lower = s.to_ascii_lowercase();
                    if let Some(rest) = lower.strip_prefix("z>") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordGt { axis: 'z', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("z<") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordLt { axis: 'z', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("x>") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordGt { axis: 'x', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("x<") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordLt { axis: 'x', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("y>") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordGt { axis: 'y', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("y<") {
                        rest.trim()
                            .parse::<f64>()
                            .map(|val| Self::CoordLt { axis: 'y', val })
                            .map_err(|e| e.to_string())
                    } else if let Some(rest) = lower.strip_prefix("slope(").and_then(|r| r.strip_suffix(')')) {
                        let parts: Vec<&str> = rest.split(',').collect();
                        if parts.len() != 2 {
                            return Err(format!(
                                "slope selector expects slope(min_deg, max_deg), got '{s}'"
                            ));
                        }
                        let min_deg: f64 = parts[0]
                            .trim()
                            .parse()
                            .map_err(|_| format!("invalid slope min_deg in '{s}'"))?;
                        let max_deg: f64 = parts[1]
                            .trim()
                            .parse()
                            .map_err(|_| format!("invalid slope max_deg in '{s}'"))?;
                        if !min_deg.is_finite()
                            || !max_deg.is_finite()
                            || min_deg < 0.0
                            || max_deg > 180.0
                            || min_deg > max_deg
                        {
                            return Err(format!(
                                "slope(min_deg, max_deg) requires 0 <= min_deg <= max_deg <= 180 (got {min_deg}, {max_deg})"
                            ));
                        }
                        Ok(Self::Slope { min_deg, max_deg })
                    } else {
                        // Fallback: treat bare identifier as a semantic tag
                        Ok(Self::Tag(s.to_string()))
                    }
                }
            }
        }
    }

    pub fn select(&self, mesh: &PolyMesh) -> Vec<usize> {
        let bb = mesh.aabb();
        (0..mesh.faces.len())
            .filter(|&fi| self.matches(mesh, fi, bb.min, bb.max))
            .collect()
    }

    fn matches(&self, mesh: &PolyMesh, fi: usize, bmin: Vec3, bmax: Vec3) -> bool {
        let ext = bmax - bmin;
        let max_extent = ext.x.abs().max(ext.y.abs()).max(ext.z.abs());
        match self {
            Self::All => true,
            Self::Top => mesh.face_normal(fi).z > 0.7,
            Self::Bottom => mesh.face_normal(fi).z < -0.7,
            Self::Front => mesh.face_normal(fi).y < -0.7,
            Self::Back => mesh.face_normal(fi).y > 0.7,
            Self::Left => mesh.face_normal(fi).x < -0.7,
            Self::Right => mesh.face_normal(fi).x > 0.7,
            Self::Sides => mesh.face_normal(fi).z.abs() < 0.3,
            Self::Normal { dir, tol_deg } => {
                let n = mesh.face_normal(fi);
                let d = dir.normalized();
                n.dot(d) >= tol_deg.to_radians().cos()
            }
            Self::Slope { min_deg, max_deg } => {
                let n = mesh.face_normal(fi);
                if n.len_sq() <= 1e-18 {
                    return false;
                }
                let deg = n.z.clamp(-1.0, 1.0).acos().to_degrees();
                deg >= *min_deg - 1e-9 && deg <= *max_deg + 1e-9
            }
            Self::Tag(t) => mesh.faces[fi].has_tag(t),
            Self::Op(id) => mesh.faces[fi].op_id == *id,
            Self::MaxZ => {
                (mesh.face_centroid(fi).z - bmax.z).abs() < axis_tol(ext.z.abs(), max_extent)
            }
            Self::MinZ => {
                (mesh.face_centroid(fi).z - bmin.z).abs() < axis_tol(ext.z.abs(), max_extent)
            }
            Self::MaxX => {
                (mesh.face_centroid(fi).x - bmax.x).abs() < axis_tol(ext.x.abs(), max_extent)
            }
            Self::MinX => {
                (mesh.face_centroid(fi).x - bmin.x).abs() < axis_tol(ext.x.abs(), max_extent)
            }
            Self::MaxY => {
                (mesh.face_centroid(fi).y - bmax.y).abs() < axis_tol(ext.y.abs(), max_extent)
            }
            Self::MinY => {
                (mesh.face_centroid(fi).y - bmin.y).abs() < axis_tol(ext.y.abs(), max_extent)
            }
            Self::CoordGt { axis, val } => {
                let c = mesh.face_centroid(fi);
                match axis.to_ascii_lowercase() {
                    'x' => c.x > *val,
                    'y' => c.y > *val,
                    _ => c.z > *val,
                }
            }
            Self::CoordLt { axis, val } => {
                let c = mesh.face_centroid(fi);
                match axis.to_ascii_lowercase() {
                    'x' => c.x < *val,
                    'y' => c.y < *val,
                    _ => c.z < *val,
                }
            }
            Self::And(a, b) => a.matches(mesh, fi, bmin, bmax) && b.matches(mesh, fi, bmin, bmax),
            Self::Or(a, b) => a.matches(mesh, fi, bmin, bmax) || b.matches(mesh, fi, bmin, bmax),
            Self::Not(a) => !a.matches(mesh, fi, bmin, bmax),
        }
    }
}

/// Scale-invariant bounding-box tolerance along one axis.
/// Keeps selection consistent across `units("m")` and `units("mm")` scenes without
/// swallowing small ledges or steps near `bmin`/`bmax`.
#[inline]
fn axis_tol(axis_span: f64, max_extent: f64) -> f64 {
    (axis_span * 1e-5).max(max_extent * 1e-9).max(1e-12)
}

impl EdgeSelector {
    pub fn parse_simple(s: &str) -> Result<Self, String> {
        let s = s.trim();
        match s.to_lowercase().as_str() {
            "all" | "*" => Ok(Self::All),
            "vertical" | "vert" => Ok(Self::Vertical),
            "horizontal" | "horiz" => Ok(Self::Horizontal),
            "top_rim" | "top" | "top_edges" => Ok(Self::TopRim),
            "bottom_rim" | "bottom" | "bot_rim" => Ok(Self::BottomRim),
            "outer_rim" | "rim" | "rims" | "top_and_bottom" => Ok(Self::OuterRim),
            "sharp" => Ok(Self::Sharp { min_deg: 35.0 }),
            "seam" | "cut_rim" | "boolean_seam" | "last_op" => Ok(Self::Seam),
            "boundary" => Ok(Self::Boundary),
            _ => {
                if let Some(rest) = s.strip_prefix("sharp:") {
                    rest.parse::<f64>()
                        .map(|min_deg| Self::Sharp { min_deg })
                        .map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("dihedral>") {
                    rest.parse::<f64>()
                        .map(|min_deg| Self::Sharp { min_deg })
                        .map_err(|e| e.to_string())
                } else if let Some(rest) = s.strip_prefix("between:") {
                    let (a_str, b_str) = rest.split_once(',').ok_or_else(|| {
                        format!(
                            "between selector requires two face selectors 'between:a,b', got '{s}'"
                        )
                    })?;
                    Ok(Self::Between(
                        FaceSelector::parse_simple(a_str)?,
                        FaceSelector::parse_simple(b_str)?,
                    ))
                } else if let Some(inner) =
                    s.strip_prefix("between(").and_then(|r| r.strip_suffix(')'))
                {
                    let (a_str, b_str) = inner
                        .split_once(',')
                        .ok_or_else(|| format!("between selector requires two face selectors 'between(a,b)', got '{s}'"))?;
                    Ok(Self::Between(
                        FaceSelector::parse_simple(a_str)?,
                        FaceSelector::parse_simple(b_str)?,
                    ))
                } else if let Some(rest) = s.strip_prefix("on:") {
                    Ok(Self::OnFaces(FaceSelector::parse_simple(rest)?))
                } else if let Some(inner) = s.strip_prefix("on(").and_then(|r| r.strip_suffix(')'))
                {
                    Ok(Self::OnFaces(FaceSelector::parse_simple(inner)?))
                } else {
                    Err(format!(
                        "unknown edge selector '{s}' (valid: all, vertical, horizontal, top_rim, bottom_rim, outer_rim, sharp, sharp:<deg>, seam, between:<a>,<b>, on:<face>, boundary)"
                    ))
                }
            }
        }
    }

    #[inline]
    fn needs_normals(&self) -> bool {
        match self {
            Self::Boundary => false,
            Self::All
            | Self::Horizontal
            | Self::Vertical
            | Self::TopRim
            | Self::BottomRim
            | Self::OuterRim
            | Self::Sharp { .. }
            | Self::Seam
            | Self::OnFaces(_)
            | Self::Between(_, _) => true,
            Self::And(a, b) | Self::Or(a, b) => a.needs_normals() || b.needs_normals(),
            Self::Not(a) => a.needs_normals(),
        }
    }

    pub fn select(&self, mesh: &PolyMesh) -> Vec<(usize, usize)> {
        let nv = mesh.verts.len();
        if nv == 0 || mesh.faces.is_empty() {
            return Vec::new();
        }
        let bb = mesh.aabb();
        let ext = bb.max - bb.min;
        let max_extent = ext.x.abs().max(ext.y.abs()).max(ext.z.abs());
        let eps = axis_tol(ext.z.abs(), max_extent);
        let seam_op = if mesh.faces.len() >= 2 {
            let mut min_op = u32::MAX;
            let mut max_op = 0u32;
            for f in &mesh.faces {
                min_op = min_op.min(f.op_id);
                max_op = max_op.max(f.op_id);
            }
            (min_op < max_op).then_some(max_op)
        } else {
            None
        };
        let face_normals: Vec<Vec3> = if self.needs_normals() {
            (0..mesh.faces.len()).map(|fi| mesh.face_normal(fi)).collect()
        } else {
            Vec::new()
        };

        // O(V + E) counting-bucket edge grouping in ascending `(u, v)` order (zero HashMaps).
        let mut counts = vec![0u32; nv];
        let mut total_he = 0usize;
        for f in &mesh.faces {
            let fv = &f.verts;
            let n = fv.len();
            for i in 0..n {
                let a = fv[i];
                let b = if i + 1 < n { fv[i + 1] } else { fv[0] };
                if a != b {
                    let u = a.min(b);
                    counts[u] += 1;
                    total_he += 1;
                }
            }
        }
        let mut fill = vec![0u32; nv];
        let mut acc = 0u32;
        for u in 0..nv {
            fill[u] = acc;
            acc += counts[u];
        }
        let mut grouped: Vec<(u32, u32)> = vec![(0, 0); total_he];
        for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            let fi32 = fi as u32;
            for i in 0..n {
                let a = fv[i];
                let b = if i + 1 < n { fv[i + 1] } else { fv[0] };
                if a != b {
                    let (u, v) = if a < b { (a, b) } else { (b, a) };
                    let pos = fill[u] as usize;
                    fill[u] = (pos + 1) as u32;
                    grouped[pos] = (v as u32, fi32);
                }
            }
        }

        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut faces_buf: Vec<usize> = Vec::with_capacity(4);
        let mut start = 0usize;
        for (u, &end_u32) in fill.iter().enumerate() {
            let end = end_u32 as usize;
            let bucket = &mut grouped[start..end];
            start = end;
            if bucket.is_empty() {
                continue;
            }
            if bucket.len() <= 16 {
                // Insertion sort by `(v, fi)` for tiny vertex-star buckets.
                for idx in 1..bucket.len() {
                    let cur = bucket[idx];
                    let mut j = idx;
                    while j > 0 && bucket[j - 1] > cur {
                        bucket[j] = bucket[j - 1];
                        j -= 1;
                    }
                    bucket[j] = cur;
                }
            } else {
                bucket.sort_unstable();
            }
            let mut i = 0;
            let len = bucket.len();
            while i < len {
                let v = bucket[i].0 as usize;
                faces_buf.clear();
                faces_buf.push(bucket[i].1 as usize);
                let mut j = i + 1;
                while j < len && bucket[j].0 as usize == v {
                    faces_buf.push(bucket[j].1 as usize);
                    j += 1;
                }
                if self.matches(mesh, &face_normals, u, v, &faces_buf, bb.min, bb.max, eps, seam_op) {
                    out.push((u, v));
                }
                i = j;
            }
        }
        out
    }

    #[inline(always)]
    fn dihedral_ge_deg(face_normals: &[Vec3], f0: usize, f1: usize, min_deg: f64) -> bool {
        let dot = face_normals[f0].dot(face_normals[f1]).clamp(-1.0, 1.0);
        let cos_t = min_deg.to_radians().cos();
        if dot > cos_t + 1e-12 {
            return false;
        }
        if dot < cos_t - 1e-12 {
            return true;
        }
        dot.acos().to_degrees() >= min_deg
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal edge-selector predicate receiving precomputed normals, bounds, and latest op id"
    )]
    fn matches(
        &self,
        mesh: &PolyMesh,
        face_normals: &[Vec3],
        u: usize,
        v: usize,
        faces: &[usize],
        bmin: Vec3,
        bmax: Vec3,
        eps: f64,
        seam_op: Option<u32>,
    ) -> bool {
        let pu = mesh.verts[u];
        let pv = mesh.verts[v];
        let d = pv - pu;
        let len_sq = d.len_sq();
        if len_sq < 1e-24 {
            return false;
        }
        match self {
            Self::All => {
                faces.len() != 2 || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0)
            }
            Self::Vertical => {
                let len = len_sq.sqrt();
                if d.z.abs() <= 0.7 * len {
                    false
                } else if faces.len() == 2 {
                    Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 20.0)
                } else {
                    true
                }
            }
            Self::Horizontal => {
                d.z.abs() < 0.2 * len_sq.sqrt()
                    && (faces.len() != 2
                        || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0))
            }
            Self::TopRim => {
                (pu.z - bmax.z).abs() < eps
                    && (pv.z - bmax.z).abs() < eps
                    && (faces.len() != 2
                        || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0))
            }
            Self::BottomRim => {
                (pu.z - bmin.z).abs() < eps
                    && (pv.z - bmin.z).abs() < eps
                    && (faces.len() != 2
                        || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0))
            }
            Self::OuterRim => {
                (((pu.z - bmax.z).abs() < eps && (pv.z - bmax.z).abs() < eps)
                    || ((pu.z - bmin.z).abs() < eps && (pv.z - bmin.z).abs() < eps))
                    && (faces.len() != 2
                        || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0))
            }
            Self::Sharp { min_deg } => {
                if faces.len() == 2 {
                    Self::dihedral_ge_deg(face_normals, faces[0], faces[1], *min_deg)
                } else {
                    false
                }
            }
            Self::Seam => {
                if faces.len() == 2 {
                    let Some(mop) = seam_op else {
                        return false;
                    };
                    let f0_is_new = mesh.faces[faces[0]].op_id == mop;
                    let f1_is_new = mesh.faces[faces[1]].op_id == mop;
                    f0_is_new != f1_is_new
                        && Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0)
                } else {
                    false
                }
            }
            Self::Boundary => faces.len() == 1,
            Self::OnFaces(fs) => {
                faces.iter().any(|&fi| fs.matches(mesh, fi, bmin, bmax))
                    && (faces.len() != 2
                        || Self::dihedral_ge_deg(face_normals, faces[0], faces[1], 2.0))
            }
            Self::Between(a, b) => {
                if faces.len() == 2 {
                    let (f0, f1) = (faces[0], faces[1]);
                    let paired = (a.matches(mesh, f0, bmin, bmax)
                        && b.matches(mesh, f1, bmin, bmax))
                        || (a.matches(mesh, f1, bmin, bmax) && b.matches(mesh, f0, bmin, bmax));
                    paired && Self::dihedral_ge_deg(face_normals, f0, f1, 2.0)
                } else {
                    false
                }
            }
            Self::And(a, b) => {
                a.matches(mesh, face_normals, u, v, faces, bmin, bmax, eps, seam_op)
                    && b.matches(mesh, face_normals, u, v, faces, bmin, bmax, eps, seam_op)
            }
            Self::Or(a, b) => {
                a.matches(mesh, face_normals, u, v, faces, bmin, bmax, eps, seam_op)
                    || b.matches(mesh, face_normals, u, v, faces, bmin, bmax, eps, seam_op)
            }
            Self::Not(a) => !a.matches(mesh, face_normals, u, v, faces, bmin, bmax, eps, seam_op),
        }
    }
}
