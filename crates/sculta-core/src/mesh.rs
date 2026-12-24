//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::sorting::SharedSort as _;
use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub type LineageId = u64;

#[inline]
fn newell_edge(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (a.y - b.y) * (a.z + b.z),
        (a.z - b.z) * (a.x + b.x),
        (a.x - b.x) * (a.y + b.y),
    )
}

/// A glTF image kept as its encoded PNG or JPEG bytes (never decoded), with the sampler it was
/// read with. Clones share the bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Texture {
    pub name: String,
    /// `image/png` or `image/jpeg`, the two image formats glTF 2.0 core allows.
    pub mime: &'static str,
    pub data: Arc<[u8]>,
    /// glTF sampler `[magFilter, minFilter, wrapS, wrapT]`; `0` means the field is not set.
    pub sampler: [u16; 4],
}

// Sorted lexicographically so `tag_histogram()` inserts static tags into `BTreeMap` in
// strict ascending order without internal key comparisons or node shifts.
const STATIC_TAGS: [&str; 13] = [
    "back",
    "bevel",
    "bevel_corner",
    "bottom",
    "cap",
    "front",
    "inner",
    "left",
    "outer",
    "right",
    "side",
    "surface",
    "top",
];

#[inline]
fn static_tag_id(s: &str) -> Option<u8> {
    match s {
        "back" => Some(0),
        "bevel" => Some(1),
        "bevel_corner" => Some(2),
        "bottom" => Some(3),
        "cap" => Some(4),
        "front" => Some(5),
        "inner" => Some(6),
        "left" => Some(7),
        "outer" => Some(8),
        "right" => Some(9),
        "side" => Some(10),
        "surface" => Some(11),
        "top" => Some(12),
        _ => None,
    }
}

#[derive(Clone)]
enum TagInner {
    Static(u8),
    Dynamic(Arc<str>),
}

/// An immutable semantic face tag. Built-in tags are zero-atomic static indices; custom tags
/// share a single `Arc<str>` allocation. Serialized as a plain string.
#[derive(Clone)]
pub struct Tag(TagInner);

const _: () = assert!(std::mem::size_of::<Tag>() == std::mem::size_of::<Arc<str>>());

impl Tag {
    pub(crate) const STATIC_BACK: Self = Self(TagInner::Static(0));
    pub(crate) const STATIC_BOTTOM: Self = Self(TagInner::Static(3));
    pub(crate) const STATIC_FRONT: Self = Self(TagInner::Static(5));
    pub(crate) const STATIC_LEFT: Self = Self(TagInner::Static(7));
    pub(crate) const STATIC_RIGHT: Self = Self(TagInner::Static(9));
    pub(crate) const STATIC_SIDE: Self = Self(TagInner::Static(10));
    pub(crate) const STATIC_SURFACE: Self = Self(TagInner::Static(11));
    pub(crate) const STATIC_TOP: Self = Self(TagInner::Static(12));

    #[inline(always)]
    pub(crate) fn is_bevel_tag(&self) -> bool {
        matches!(self.0, TagInner::Static(1 | 2))
    }

    #[inline(always)]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            TagInner::Static(i) => STATIC_TAGS[*i as usize],
            TagInner::Dynamic(a) => a,
        }
    }
}

impl PartialEq for Tag {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (TagInner::Static(a), TagInner::Static(b)) => a == b,
            _ => self.as_str() == other.as_str(),
        }
    }
}

impl Eq for Tag {}

impl PartialOrd for Tag {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Tag {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_str().cmp(other.as_str())
    }
}

impl std::hash::Hash for Tag {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl std::ops::Deref for Tag {
    type Target = str;
    #[inline(always)]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl std::borrow::Borrow<str> for Tag {
    #[inline(always)]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for Tag {
    #[inline(always)]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl std::fmt::Debug for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for Tag {
    #[inline]
    fn from(s: &str) -> Self {
        match static_tag_id(s) {
            Some(id) => Tag(TagInner::Static(id)),
            None => Tag(TagInner::Dynamic(s.into())),
        }
    }
}

impl From<String> for Tag {
    #[inline]
    fn from(s: String) -> Self {
        match static_tag_id(s.as_str()) {
            Some(id) => Tag(TagInner::Static(id)),
            None => Tag(TagInner::Dynamic(s.into())),
        }
    }
}

impl From<&String> for Tag {
    #[inline]
    fn from(s: &String) -> Self {
        Tag::from(s.as_str())
    }
}

impl From<&Tag> for Tag {
    #[inline]
    fn from(t: &Tag) -> Self {
        t.clone()
    }
}

impl PartialEq<str> for Tag {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for Tag {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for Tag {
    #[inline]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Serialize for Tag {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Tag {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(Tag::from)
    }
}

#[inline]
fn default_emissive_strength() -> f32 {
    1.0
}

#[inline]
fn default_ior() -> f32 {
    1.5
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub name: String,
    /// Display sRGB `[r, g, b]` plus linear `alpha` in `0.0..=1.0`.
    /// Converted to linear RGB on glTF 2.0 `baseColorFactor` export.
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Display sRGB emissive color `[r, g, b]` in `0.0..=1.0` (all zeros = non-emissive).
    #[serde(default)]
    pub emissive: [f32; 3],
    /// Emissive intensity multiplier (`>= 0.0`, default `1.0`; emits `KHR_materials_emissive_strength` when `!= 1.0`).
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    /// Optical transmission factor `0.0..=1.0` (`KHR_materials_transmission`) for glass/water.
    #[serde(default)]
    pub transmission: f32,
    /// Index of refraction (`1.0..=3.0`, default `1.5`; emits `KHR_materials_ior` when `!= 1.5`).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Render both sides of faces (emits glTF `doubleSided: true`).
    #[serde(default)]
    pub double_sided: bool,
    /// glTF `baseColorTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
    #[serde(skip)]
    pub base_color_tex: Option<Texture>,
    /// glTF `emissiveTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
    #[serde(skip)]
    pub emissive_tex: Option<Texture>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            transmission: 0.0,
            ior: 1.5,
            double_sided: false,
            base_color_tex: None,
            emissive_tex: None,
        }
    }
}

/// Where a part's exported glTF node origin (pivot) sits. Geometry is written relative to the
/// pivot and the node is translated to it, so the part lands in the same world position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Pivot {
    /// World origin: vertices stay in world space and the node has no translation (legacy behaviour).
    #[default]
    Origin,
    /// Bounding-box centre.
    Center,
    /// Bounding-box bottom centre (centre in X/Y, minimum Z): the usual engine "BottomCenter" pivot.
    Base,
    /// Explicit point in model coordinates (for example a hinge axis).
    Point([f64; 3]),
}

impl Pivot {
    /// Parse a named pivot mode: `origin`, `center`/`centre`, or `base`/`bottom`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "origin" | "world" => Ok(Pivot::Origin),
            "center" | "centre" => Ok(Pivot::Center),
            "base" | "bottom" => Ok(Pivot::Base),
            other => Err(format!(
                "unknown pivot '{other}' (expected origin, center, base, or a point (x,y,z))"
            )),
        }
    }

    /// Resolve the pivot to a point in model coordinates for `mesh`.
    pub fn resolve(&self, mesh: &PolyMesh) -> Vec3 {
        self.resolve_bounds(|| mesh.aabb())
    }

    pub(crate) fn resolve_bounds(&self, bounds: impl FnOnce() -> Aabb) -> Vec3 {
        match *self {
            Pivot::Origin => Vec3::ZERO,
            Pivot::Point(p) => Vec3::new(p[0], p[1], p[2]),
            Pivot::Center | Pivot::Base => {
                let bb = bounds();
                if !bb.is_valid() {
                    return Vec3::ZERO;
                }
                let c = (bb.min + bb.max) * 0.5;
                if *self == Pivot::Base {
                    Vec3::new(c.x, c.y, bb.min.z)
                } else {
                    c
                }
            }
        }
    }

    /// Short label used in diagnostics and glTF extras.
    pub fn label(&self) -> String {
        match *self {
            Pivot::Origin => "origin".into(),
            Pivot::Center => "center".into(),
            Pivot::Base => "base".into(),
            Pivot::Point(p) => format!("({}, {}, {})", p[0], p[1], p[2]),
        }
    }
}

/// Per-face-range normal smoothing policy recorded in [`MeshRenderMeta::smooth_spans`] when
/// heterogeneous meshes are merged via [`PolyMesh::append_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmoothSpan {
    /// Exclusive upper face index covered by this span (spans are strictly ascending and
    /// partition `0..faces.len()`).
    pub face_end: usize,
    pub smooth_angle_deg: Option<f64>,
    pub weighted_normals: bool,
}

impl SmoothSpan {
    #[inline]
    pub(crate) fn same_policy(
        a: (Option<f64>, bool),
        b: (Option<f64>, bool),
    ) -> bool {
        a.1 == b.1
            && match (a.0, b.0) {
                (None, None) => true,
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
                _ => false,
            }
    }
}

/// Optional rendering & decal metadata boxed on [`PolyMesh`] so intermediate CSG primitives
/// pay only 8 bytes and zero heap allocations when unused.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshRenderMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent_mode: Option<TangentMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decal_anchors: Vec<DecalAnchor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smooth_spans: Vec<SmoothSpan>,
}
/// Tangent-frame generation policy for glTF 2.0 `TANGENT` (`VEC4`) export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TangentMode {
    /// MikkTSpace-style UV-derivative tangent frame weighted by corner opening angle.
    Mikk,
    /// Analytic circumferential/radial spun-metal tangent frame (`T = normalize(axis × (p - origin))`
    /// orthogonalized against `N`) around `(origin, axis)`.
    Radial { origin: Vec3, axis: Vec3 },
}

/// Oriented bounding-box (OBB) projection frame for compositing high-DPI 2D decals
/// (e.g. from Clipen) onto 3D surfaces at render or texture-bake time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecalAnchor {
    pub name: String,
    /// Anchor center on/near the target surface in model coordinates.
    pub origin: Vec3,
    /// Outward unit surface normal (`+Z` of the decal frame; projection shoots along `-normal`).
    pub normal: Vec3,
    /// Unit artwork "up" vector (`+Y` of the 2D decal, orthogonal to `normal`).
    pub up: Vec3,
    /// `[width, height, depth]` of the projection OBB in model units.
    pub size: [f64; 3],
    /// Optional compositor preset or tag (e.g. `"silkscreen"`, `"foil_sticker"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

impl DecalAnchor {
    /// Construct a validated, orthonormalized [`DecalAnchor`].
    ///
    /// # Errors
    /// Returns an error if `name` is empty, coordinates/dimensions are non-finite or non-positive,
    /// `normal` is zero-length, or an explicit `up` vector is parallel to `normal`.
    pub fn try_new(
        name: impl Into<String>,
        origin: Vec3,
        normal: Vec3,
        up: Option<Vec3>,
        size: [f64; 3],
        mode: Option<String>,
    ) -> Result<Self, String> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err("decal_anchor: name must not be empty".into());
        }
        if !origin.is_finite()
            || !normal.is_finite()
            || !size.iter().all(|x| x.is_finite() && *x > 1e-9)
        {
            return Err(format!(
                "decal_anchor '{name}': origin, normal, and positive size=[w,h,d] must be finite"
            ));
        }
        let n_len = normal.len();
        if n_len <= 1e-12 {
            return Err(format!(
                "decal_anchor '{name}': normal vector must be non-zero"
            ));
        }
        let n = normal / n_len;
        let u = if let Some(u_raw) = up {
            if !u_raw.is_finite() || u_raw.len_sq() <= 1e-18 {
                return Err(format!(
                    "decal_anchor '{name}': up vector must be finite and non-zero"
                ));
            }
            let proj = u_raw - n * n.dot(u_raw);
            let pl = proj.len();
            if pl <= 1e-9 {
                return Err(format!(
                    "decal_anchor '{name}': up vector ({:.3},{:.3},{:.3}) cannot be parallel to normal ({:.3},{:.3},{:.3})",
                    u_raw.x, u_raw.y, u_raw.z, n.x, n.y, n.z
                ));
            }
            proj / pl
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Ok(Self {
            name,
            origin,
            normal: n,
            up: u,
            size,
            mode: mode.filter(|s| !s.trim().is_empty()),
        })
    }

    /// Right-handed artwork `+X` basis vector (`right × up == normal`).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.up.cross(self.normal).normalized()
    }

    #[inline]
    #[must_use]
    pub fn translated(&self, delta: Vec3) -> Self {
        let mut out = self.clone();
        out.origin += delta;
        out
    }

    #[must_use]
    pub fn rotated_mat3(&self, m: &[[f64; 3]; 3]) -> Self {
        let n = self.normal.mul_mat3(m).normalized();
        let u_raw = self.up.mul_mat3(m);
        let u_proj = u_raw - n * n.dot(u_raw);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: self.origin.mul_mat3(m),
            normal: n,
            up: u,
            size: self.size,
            mode: self.mode.clone(),
        }
    }

    #[must_use]
    pub fn scaled(&self, s: Vec3) -> Self {
        let r0 = self.right();
        let scale_vec = |v: Vec3| Vec3::new(v.x * s.x, v.y * s.y, v.z * s.z);
        let sx_r = scale_vec(r0).len().max(1e-12);
        let sy_u = scale_vec(self.up).len().max(1e-12);
        let sz_n = scale_vec(self.normal).len().max(1e-12);

        // Surface normal transforms by inverse-transpose (reflecting across negative axes).
        let n = self.normal.scaled_normal(s);
        let u_sc = scale_vec(self.up);
        let u_proj = u_sc - n * n.dot(u_sc);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: scale_vec(self.origin),
            normal: n,
            up: u,
            size: [
                self.size[0] * sx_r,
                self.size[1] * sy_u,
                self.size[2] * sz_n,
            ],
            mode: self.mode.clone(),
        }
    }

    /// Serialize this anchor into glTF 2.0 JSON coordinates (scaled to metres, and rotated to Y-up when `yup`).
    #[must_use]
    pub fn to_gltf_json(
        &self,
        yup: bool,
        meters_per_unit: f64,
        part: Option<&str>,
    ) -> serde_json::Value {
        let conv = |v: Vec3| -> [f64; 3] {
            if yup {
                [v.x, v.z, -v.y]
            } else {
                [v.x, v.y, v.z]
            }
        };
        let r = self.right();
        let mut obj = serde_json::json!({
            "name": self.name,
            "origin": conv(self.origin * meters_per_unit),
            "right": conv(r),
            "up": conv(self.up),
            "normal": conv(self.normal),
            "size": [
                self.size[0] * meters_per_unit,
                self.size[1] * meters_per_unit,
                self.size[2] * meters_per_unit,
            ],
        });
        if let Some(p) = part {
            obj["part"] = serde_json::json!(p);
        }
        if let Some(ref m) = self.mode {
            obj["mode"] = serde_json::json!(m);
        }
        obj
    }
}

impl Material {
    /// True when the material uses alpha blending (`color[3] < 1.0`).
    #[inline]
    pub fn is_alpha_blended(&self) -> bool {
        self.color[3] < 1.0 - 1e-4
    }

    /// True when any emissive channel is non-zero with positive strength.
    #[inline]
    pub fn has_emissive(&self) -> bool {
        self.emissive_strength > 1e-4
            && (self.emissive[0] > 1e-6 || self.emissive[1] > 1e-6 || self.emissive[2] > 1e-6)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Face {
    pub verts: SmallVec<[usize; 4]>,
    pub lineage: LineageId,
    pub tags: SmallVec<[Tag; 2]>,
    pub op_id: u32,
    #[serde(default)]
    pub mat_id: u16,
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    #[serde(default)]
    pub colors: Vec<[f32; 4]>,
    #[serde(default)]
    pub surface: Option<SurfaceRef>,
}

// Field-for-field the derived clone, but the vertex list is copied as one slice instead of
// element by element through `Extend`: whole-mesh copies are dominated by face clones.
impl Clone for Face {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            verts: SmallVec::from_slice(&self.verts),
            lineage: self.lineage,
            tags: if self.tags.is_empty() { SmallVec::new() } else { self.tags.clone() },
            op_id: self.op_id,
            mat_id: self.mat_id,
            uvs: if self.uvs.is_empty() { Vec::new() } else { self.uvs.clone() },
            colors: if self.colors.is_empty() { Vec::new() } else { self.colors.clone() },
            surface: self.surface,
        }
    }
}

impl Face {
    pub fn new(verts: impl Into<SmallVec<[usize; 4]>>, lineage: LineageId, op_id: u32) -> Self {
        Self {
            verts: verts.into(),
            lineage,
            tags: SmallVec::new(),
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            colors: Vec::new(),
            surface: None,
        }
    }

    pub fn with_tag(mut self, tag: impl Into<Tag>) -> Self {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
        self
    }

    pub fn add_tag(&mut self, tag: impl Into<Tag>) {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

/// Canonical undirected edge key (min_v, max_v).
#[inline]
pub fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Adjacency index computed on demand for O(1) topological queries.
#[derive(Debug, Clone)]
pub struct EdgeAdjacency {
    /// Undirected edge -> list of incident face indices.
    pub edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>>,
    /// Directed half-edge (u, v) -> count of faces using it in that direction.
    pub directed_counts: HashMap<(usize, usize), usize>,
}

/// Open-surface topological diagnostics computed by [`EdgeAdjacency::surface_report`] (#904).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfaceReport {
    /// Number of undirected edges with exactly 1 incident face.
    pub boundary_edges: usize,
    /// Number of undirected edges with 2 incident faces traversing the edge in the same direction.
    pub inconsistent_edges: usize,
    /// Number of undirected edges with 3 or more incident faces.
    pub overused_edges: usize,
    /// Sorted vertex indices whose incident faces split into 2 or more edge-disconnected fans.
    pub disconnected_fans: Vec<usize>,
}

impl EdgeAdjacency {
    /// Build edge adjacency directly from an iterator of simple indexed face loops (#904).
    ///
    /// Consecutive equal vertex indices are skipped, matching [`PolyMesh::build_adjacency`].
    pub fn from_loops<'a>(loops: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let mut edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
        let mut directed_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for (fi, ring) in loops.into_iter().enumerate() {
            let n = ring.len();
            for i in 0..n {
                let u = ring[i];
                let v = ring[(i + 1) % n];
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
                *directed_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        Self {
            edge_faces,
            directed_counts,
        }
    }

    /// Count boundary, winding-conflicting, and overused edges and locate vertices whose incident
    /// faces form disconnected fans (pinch vertices) (#904).
    pub fn surface_report(&self) -> Result<SurfaceReport, String> {
        let mut boundary_edges = 0usize;
        let mut inconsistent_edges = 0usize;
        let mut overused_edges = 0usize;

        // Assign each `(vertex, face)` incidence a compact `u32` corner ID and union faces
        // sharing an undirected edge incident to `vertex`.
        let mut vf_to_id: HashMap<(usize, usize), u32> = HashMap::new();
        let mut vert_corners: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        let mut parent: Vec<u32> = Vec::new();

        let register = |v: usize,
                        fi: usize,
                        vf_to_id: &mut HashMap<(usize, usize), u32>,
                        vert_corners: &mut BTreeMap<usize, Vec<u32>>,
                        parent: &mut Vec<u32>|
         -> Result<u32, String> {
            if let Some(&id) = vf_to_id.get(&(v, fi)) {
                return Ok(id);
            }
            let id = u32::try_from(parent.len())
                .map_err(|_| "surface_report: corner count exceeds u32::MAX".to_string())?;
            parent.push(id);
            vf_to_id.insert((v, fi), id);
            vert_corners.entry(v).or_default().push(id);
            Ok(id)
        };

        fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                let p = parent[x as usize];
                parent[x as usize] = parent[p as usize];
                x = p;
            }
            x
        }

        fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
            let ra = dsu_find(parent, a);
            let rb = dsu_find(parent, b);
            if ra != rb {
                if ra < rb {
                    parent[rb as usize] = ra;
                } else {
                    parent[ra as usize] = rb;
                }
            }
        }

        for (&(u, v), faces) in &self.edge_faces {
            match faces.len() {
                0 => continue,
                1 => boundary_edges += 1,
                2 => {
                    let fwd = self.directed_counts.get(&(u, v)).copied().unwrap_or(0);
                    let rev = self.directed_counts.get(&(v, u)).copied().unwrap_or(0);
                    if !(fwd == 1 && rev == 1) {
                        inconsistent_edges += 1;
                    }
                }
                _ => overused_edges += 1,
            }
            for w in [u, v] {
                let first_id =
                    register(w, faces[0], &mut vf_to_id, &mut vert_corners, &mut parent)?;
                for &fi in &faces[1..] {
                    let id = register(w, fi, &mut vf_to_id, &mut vert_corners, &mut parent)?;
                    dsu_union(&mut parent, first_id, id);
                }
            }
        }

        let mut disconnected_fans = Vec::new();
        for (v, ids) in vert_corners {
            if ids.len() <= 1 {
                continue;
            }
            let r0 = dsu_find(&mut parent, ids[0]);
            if ids[1..].iter().any(|&id| dsu_find(&mut parent, id) != r0) {
                disconnected_fans.push(v);
            }
        }

        Ok(SurfaceReport {
            boundary_edges,
            inconsistent_edges,
            overused_edges,
            disconnected_fans,
        })
    }
}

/// Reusable one-shot lookup index for matching simple directed face rings up to cyclic rotation (#903).
///
/// Ambiguous duplicate rings in the source set are marked unmatchable; reversed windings do not
/// match and do not consume a donor; each unique donor can be taken at most once.
#[derive(Debug, Clone)]
pub struct DirectedFaceIndex {
    entries: HashMap<SmallVec<[usize; 4]>, Option<(usize, usize)>>,
}

impl DirectedFaceIndex {
    fn canonicalize(ring: &[usize]) -> Option<(SmallVec<[usize; 4]>, usize)> {
        let m = ring.len();
        if m < 3 {
            return None;
        }
        // Require distinct vertex indices (simple ring).
        for i in 0..m {
            if ring[i + 1..].contains(&ring[i]) {
                return None;
            }
        }
        let min_pos = ring
            .iter()
            .enumerate()
            .min_by_key(|&(_, &v)| v)
            .map(|(i, _)| i)?;
        let mut key = SmallVec::with_capacity(m);
        key.extend_from_slice(&ring[min_pos..]);
        key.extend_from_slice(&ring[..min_pos]);
        Some((key, min_pos))
    }

    /// Build a directed face index from source face vertex rings in a common vertex index space.
    pub fn new<'a>(faces: impl IntoIterator<Item = &'a [usize]>) -> Self {
        let mut entries: HashMap<SmallVec<[usize; 4]>, Option<(usize, usize)>> = HashMap::new();
        for (fi, ring) in faces.into_iter().enumerate() {
            let Some((key, k_src)) = Self::canonicalize(ring) else {
                continue;
            };
            entries
                .entry(key)
                .and_modify(|slot| *slot = None)
                .or_insert(Some((fi, k_src)));
        }
        Self { entries }
    }

    /// Match `face` against a unique unused donor ring with identical directed winding.
    ///
    /// Returns `Some((source_face_idx, rotation))` where rotating the source face's corner arrays
    /// left by `rotation` aligns them with `face`'s corner order (`face[j] == source[(j + rotation) % m]`).
    pub fn take(&mut self, face: &[usize]) -> Option<(usize, usize)> {
        let (key, k_q) = Self::canonicalize(face)?;
        let slot = self.entries.get_mut(&key)?;
        let (src_idx, k_src) = slot.take()?;
        let m = face.len();
        let rot = (k_src + m - k_q) % m;
        Some((src_idx, rot))
    }
}

/// Non-mutating plan for joining two adjacent triangles into one convex quad.
///
/// The shared diagonal's endpoints sit at indices `0` and `2` of [`Self::verts`]
/// and [`Self::corners`]. Each corner address `(face_index, corner_index)` indexes
/// into [`PolyMesh::faces`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarTriangleJoin {
    pub faces: [usize; 2],
    pub verts: [usize; 4],
    pub corners: [(usize, usize); 4],
}

/// Read-only topology plan for reversing regular quad subdivision (#873).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsubdividePlan {
    /// Original vertex indices surviving after each alternating bipartite dissolve pass.
    pub survivors: Vec<Vec<usize>>,
    /// Resulting oriented coarse quad loops in original vertex indices.
    pub quads: Vec<[usize; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyMesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub smooth_angle_deg: Option<f64>,
    #[serde(default)]
    pub weighted_normals: bool,
    /// Per-part export pivot; `None` falls back to the scene's export default.
    #[serde(default)]
    pub pivot: Option<Pivot>,
    /// Optional explicit tangent-frame policy and named OBB decal projection frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_meta: Option<Box<MeshRenderMeta>>,
    #[serde(default)]
    pub surfaces: Vec<AnalyticSurface>,
    /// Number of bodies requested by multi-point placements or non-union patterns.
    /// This local lint hint is cleared when separate meshes are combined.
    #[serde(skip)]
    pub placement_count: usize,
    /// Optional author-declared lint intents (`"seated"`, `"reveal"`, `"display"`, `"sheet"`) (#458, #396).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub intents: BTreeSet<String>,
    next_lineage: LineageId,
    /// Geometry fingerprint (see [`PolyMesh::geometry_fingerprint`]) of the state in which this
    /// mesh was last proven free of self-intersections. Any later edit of `verts` or of a face's
    /// vertex list changes the fingerprint and so voids the certificate automatically; it is
    /// never serialized.
    #[serde(skip)]
    si_cert: Option<u128>,
    /// Geometry fingerprint of the state in which this mesh was last proven a closed, consistently
    /// oriented 2-manifold (every edge used twice in opposite directions, one closed fan around every
    /// vertex, no face repeating a vertex). Lets [`crate::MeshInvariants::compute`] skip the edge
    /// and vertex-fan passes. Voided by any edit, like `si_cert`; never serialized.
    #[serde(skip)]
    manifold_cert: Option<u128>,
}

/// Eight-lane multiply-rotate hasher for [`PolyMesh::geometry_fingerprint`] (deterministic,
/// platform-independent, no dependency). Not cryptographic: it guards against accidental reuse
/// of a certificate after an edit, not against adversarially crafted collisions. Eight independent
/// lanes break the serial multiply chain so 2 vertices (6 words) and 2 triangles/quads (8 words)
/// hash in parallel across integer execution pipes.
pub(crate) struct GeomHasher {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
}

impl GeomHasher {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xBF58_476D_1CE4_E5B9;
    const K4: u64 = 0xD6E8_FEB8_6659_FD93;
    const K5: u64 = 0x5899_65CC_7537_4CC3;
    const K6: u64 = 0xA076_1D64_78BD_642F;
    const K7: u64 = 0xE703_7ED1_A0B4_28DB;

    pub(crate) fn new() -> Self {
        Self {
            a: 0x243F_6A88_85A3_08D3,
            b: 0x1319_8A2E_0370_7344,
            c: 0xA409_3822_299F_31D0,
            d: 0x082E_FA98_EC4E_6C89,
            e: 0x4528_21E6_38D0_1377,
            f: 0xBE54_66CF_34E9_0C6C,
            g: 0xC0AC_29B7_C97C_50DD,
            h: 0x3F84_D5B5_B547_0917,
        }
    }

    #[inline(always)]
    pub(crate) fn word(&mut self, x: u64) {
        self.a = (self.a.rotate_left(23) ^ x).wrapping_mul(Self::K0);
        self.b = (self.b ^ x.rotate_left(31)).wrapping_mul(Self::K1).rotate_left(29);
    }

    #[inline(always)]
    fn words3(&mut self, x0: u64, x1: u64, x2: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
    }

    #[inline(always)]
    fn words6(&mut self, x0: u64, x1: u64, x2: u64, x3: u64, x4: u64, x5: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
        self.d = (self.d.rotate_left(31) ^ x3).wrapping_mul(Self::K3);
        self.e = (self.e.rotate_left(17) ^ x4).wrapping_mul(Self::K4);
        self.f = (self.f.rotate_left(27) ^ x5).wrapping_mul(Self::K5);
    }

    #[inline(always)]
    fn words4(&mut self, x0: u64, x1: u64, x2: u64, x3: u64) {
        self.a = (self.a.rotate_left(23) ^ x0).wrapping_mul(Self::K0);
        self.b = (self.b.rotate_left(29) ^ x1).wrapping_mul(Self::K1);
        self.c = (self.c.rotate_left(19) ^ x2).wrapping_mul(Self::K2);
        self.d = (self.d.rotate_left(31) ^ x3).wrapping_mul(Self::K3);
    }

    #[inline(always)]
    fn words4_hi(&mut self, x0: u64, x1: u64, x2: u64, x3: u64) {
        self.e = (self.e.rotate_left(17) ^ x0).wrapping_mul(Self::K4);
        self.f = (self.f.rotate_left(27) ^ x1).wrapping_mul(Self::K5);
        self.g = (self.g.rotate_left(21) ^ x2).wrapping_mul(Self::K6);
        self.h = (self.h.rotate_left(33) ^ x3).wrapping_mul(Self::K7);
    }

    pub(crate) fn finish(self) -> u128 {
        let fmix = |mut k: u64| {
            k ^= k >> 33;
            k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            k ^= k >> 33;
            k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            k ^ (k >> 33)
        };
        let lo = fmix(
            self.a
                ^ self.c.rotate_left(17)
                ^ self.e.rotate_left(11)
                ^ self.g.rotate_left(37),
        );
        let hi = fmix(
            self.b
                ^ self.d.rotate_left(23)
                ^ self.f.rotate_left(29)
                ^ self.h.rotate_left(41),
        );
        (u128::from(lo) << 64) | u128::from(hi)
    }
}

impl Default for PolyMesh {
    fn default() -> Self {
        Self::new()
    }
}

/// Default auto-smooth dihedral threshold in degrees (keeps 45°/60°/90° hard edges crisp
/// while smoothly shading curved primitives, multi-segment bevels, and organic surfaces).
pub const DEFAULT_SMOOTH_ANGLE_DEG: f64 = 35.0;

impl PolyMesh {
    /// Feed every field to an operation-cache key. `false` when the mesh holds data too large to
    /// be worth hashing (embedded images). Lists all fields so a new one cannot be forgotten.
    pub(crate) fn hash_content(&self, key: &mut crate::op_cache::OpKeyBuilder) -> bool {
        let Self {
            verts,
            faces,
            materials,
            smooth_angle_deg,
            weighted_normals,
            pivot,
            render_meta,
            surfaces,
            placement_count,
            intents,
            next_lineage,
            si_cert,
            manifold_cert,
        } = self;
        key.word(verts.len() as u64);
        for v in verts {
            key.word(v.x.to_bits());
            key.word(v.y.to_bits());
            key.word(v.z.to_bits());
        }
        key.word(faces.len() as u64);
        let mut last_tags: Option<&[Tag]> = None;
        for f in faces {
            let Face {
                verts,
                lineage,
                tags,
                op_id,
                mat_id,
                uvs,
                colors,
                surface,
            } = f;
            key.word(verts.len() as u64 | (uvs.len() as u64) << 20 | (colors.len() as u64) << 40);
            for &v in verts {
                key.word(v as u64);
            }
            key.word(*lineage);
            let op = key.op_id(*op_id);
            let same_tags = last_tags == Some(tags.as_slice());
            key.word(op | u64::from(*mat_id) << 32 | u64::from(same_tags) << 63);
            if !same_tags {
                key.word(tags.len() as u64);
                for t in tags {
                    key.text(t.as_str());
                }
                last_tags = Some(tags);
            }
            for [u, v] in uvs {
                key.word(u64::from(u.to_bits()) << 32 | u64::from(v.to_bits()));
            }
            for [r, g, b, a] in colors {
                key.word(u64::from(r.to_bits()) << 32 | u64::from(g.to_bits()));
                key.word(u64::from(b.to_bits()) << 32 | u64::from(a.to_bits()));
            }
            key.word(surface.map_or(u64::MAX, |s| u64::from(s.id) << 1 | u64::from(s.same_sense)));
        }
        key.debug(&(smooth_angle_deg, weighted_normals, pivot, render_meta));
        key.debug(&(placement_count, next_lineage, si_cert, manifold_cert));
        key.word(intents.len() as u64);
        for intent in intents {
            key.text(intent);
        }
        key.word(surfaces.len() as u64);
        for s in surfaces {
            s.hash_content(key);
        }
        if materials
            .iter()
            .any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some()) {
            return false;
        }
        key.debug(materials);
        true
    }

    /// Approximate heap size, to bound caches.
    pub(crate) fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        let per_face = |f: &Face| f.uvs.len() * size_of::<[f32; 2]>() + f.colors.len() * size_of::<[f32; 4]>();
        self.verts.len() * size_of::<Vec3>()
            + self.faces.len() * size_of::<Face>()
            + self.faces.iter().map(per_face).sum::<usize>()
            + self.surfaces.len() * size_of::<AnalyticSurface>()
            + self.materials.len() * size_of::<Material>()
    }

    /// Take over the certificates of `other`, which must have the same geometry.
    pub(crate) fn copy_certificates(&mut self, other: (Option<u128>, Option<u128>)) {
        (self.si_cert, self.manifold_cert) = other;
    }

    pub(crate) fn raw_certificates(&self) -> (Option<u128>, Option<u128>) {
        (self.si_cert, self.manifold_cert)
    }

    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            smooth_angle_deg: Some(DEFAULT_SMOOTH_ANGLE_DEG),
            weighted_normals: true,
            pivot: None,
            render_meta: None,
            surfaces: Vec::new(),
            placement_count: 1,
            intents: BTreeSet::new(),
            next_lineage: 1,
            si_cert: None,
            manifold_cert: None,
        }
    }

    /// Per-face-range normal smoothing spans, non-empty only when heterogeneous parts were merged.
    #[inline]
    #[must_use]
    pub fn smooth_spans(&self) -> &[SmoothSpan] {
        self.render_meta
            .as_deref()
            .map_or(&[], |m| m.smooth_spans.as_slice())
    }

    /// True if any face in this mesh uses smooth shading (`smooth_angle_deg > 0`).
    #[inline]
    #[must_use]
    pub fn has_any_smooth(&self) -> bool {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            self.smooth_angle_deg.is_some_and(|a| a > 0.0)
        } else {
            spans
                .iter()
                .any(|s| s.smooth_angle_deg.is_some_and(|a| a > 0.0))
        }
    }

    /// Return `(smooth_angle_deg, weighted_normals)` for face index `fi`.
    #[inline]
    #[must_use]
    pub fn face_smooth_policy(&self, fi: usize) -> (Option<f64>, bool) {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            return (self.smooth_angle_deg, self.weighted_normals);
        }
        let idx = spans.partition_point(|s| s.face_end <= fi);
        spans
            .get(idx)
            .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                (s.smooth_angle_deg, s.weighted_normals)
            })
    }

    /// Replace any heterogeneous per-part smoothing spans (e.g. after remapping faces).
    pub fn set_smooth_spans(&mut self, spans: Vec<SmoothSpan>) {
        if spans.is_empty() {
            if let Some(meta) = self.render_meta.as_deref_mut() {
                meta.smooth_spans.clear();
            }
            return;
        }
        self.render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .smooth_spans = spans;
    }

    /// Explicit tangent-frame generation mode, if configured.
    #[inline]
    #[must_use]
    pub fn tangent_mode(&self) -> Option<TangentMode> {
        self.render_meta.as_ref().and_then(|m| m.tangent_mode)
    }

    /// Set or clear the explicit tangent-frame generation mode.
    pub fn set_tangent_mode(&mut self, mode: Option<TangentMode>) {
        match mode {
            Some(tm) => {
                self.render_meta
                    .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
                    .tangent_mode = Some(tm);
            }
            None => {
                if let Some(ref mut meta) = self.render_meta {
                    meta.tangent_mode = None;
                    if meta.decal_anchors.is_empty() {
                        self.render_meta = None;
                    }
                }
            }
        }
    }

    /// Attached oriented bounding-box (OBB) decal projection frames.
    #[inline]
    #[must_use]
    pub fn decal_anchors(&self) -> &[DecalAnchor] {
        self.render_meta
            .as_ref()
            .map_or(&[], |m| m.decal_anchors.as_slice())
    }

    /// Infer a revolution `(origin, axis)` from this mesh's active analytic quadric surfaces
    /// (falling back to `(aabb.center(), +Z)` when no revolved surface is tagged).
    #[must_use]
    pub fn infer_radial_axis(&self) -> (Vec3, Vec3) {
        for f in &self.faces {
            if let Some(sr) = f.surface {
                if let Some(&surf) = self.surfaces.get(sr.id as usize) {
                    match surf {
                        AnalyticSurface::Cylinder { origin, axis, .. }
                        | AnalyticSurface::Cone { origin, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (origin, axis.normalized());
                            }
                        }
                        AnalyticSurface::Torus { center, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (center, axis.normalized());
                            }
                        }
                        AnalyticSurface::Plane { .. } | AnalyticSurface::Sphere { .. } => {}
                    }
                }
            }
        }
        let c = if self.verts.is_empty() {
            Vec3::ZERO
        } else {
            self.aabb().center()
        };
        (c, Vec3::Z)
    }

    /// Attach or replace a named [`DecalAnchor`] on this mesh.
    pub fn add_decal_anchor(&mut self, anchor: DecalAnchor) {
        let anchors = &mut self
            .render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .decal_anchors;
        if let Some(existing) = anchors.iter_mut().find(|a| a.name == anchor.name) {
            *existing = anchor;
        } else {
            anchors.push(anchor);
        }
    }

    /// Plan deterministic, disjoint, angle-limited joins of adjacent selected triangles into
    /// convex quads without mutating this mesh.
    ///
    /// Two selected triangles sharing a manifold edge are eligible when they have the same
    /// `mat_id`, compatible corner UVs across the shared edge (both empty or matching within
    /// `1e-6`), opposite directed edge winding, a convex quad boundary, and a dihedral angle
    /// strictly less than `max_angle_rad`.
    ///
    /// # Errors
    /// Returns an error if `max_angle_rad` is negative or non-finite, or if any face index in
    /// `faces` is out of range.
    pub fn planar_triangle_joins(
        &self,
        faces: &[usize],
        max_angle_rad: f64,
    ) -> Result<Vec<PlanarTriangleJoin>, String> {
        if !max_angle_rad.is_finite() || max_angle_rad < 0.0 {
            return Err(format!(
                "planar_triangle_joins: max_angle_rad must be finite and >= 0 (got {max_angle_rad})"
            ));
        }
        let nf = self.faces.len();
        let mut selected = vec![false; nf];
        for &fi in faces {
            if fi >= nf {
                return Err(format!(
                    "planar_triangle_joins: face index {fi} out of range (mesh has {nf} faces)"
                ));
            }
            selected[fi] = true;
        }
        if max_angle_rad == 0.0 || faces.len() < 2 {
            return Ok(Vec::new());
        }

        let adj = self.build_adjacency();
        let mut candidates: Vec<(f64, PlanarTriangleJoin)> = Vec::new();
        for inc in adj.edge_faces.values() {
            if inc.len() != 2 {
                continue;
            }
            let (f0, f1) = if inc[0] < inc[1] {
                (inc[0], inc[1])
            } else {
                (inc[1], inc[0])
            };
            if !selected[f0] || !selected[f1] {
                continue;
            }
            let face0 = &self.faces[f0];
            let face1 = &self.faces[f1];
            if face0.verts.len() != 3 || face1.verts.len() != 3 || face0.mat_id != face1.mat_id {
                continue;
            }
            let t0 = [face0.verts[0], face0.verts[1], face0.verts[2]];
            let t1 = [face1.verts[0], face1.verts[1], face1.verts[2]];
            if t0.iter().chain(&t1).any(|&vi| vi >= self.verts.len()) {
                continue;
            }
            let uv_buf: Option<[[f32; 2]; 6]> = match (face0.uvs.len(), face1.uvs.len()) {
                (0, 0) => None,
                (3, 3) => Some([
                    face0.uvs[0],
                    face0.uvs[1],
                    face0.uvs[2],
                    face1.uvs[0],
                    face1.uvs[1],
                    face1.uvs[2],
                ]),
                _ => continue,
            };
            let Some((qv, qc)) = crate::import::merge_glb_quad_tris(
                &self.verts,
                uv_buf.as_ref().map(|b| b.as_slice()),
                t0,
                [0, 1, 2],
                t1,
                [3, 4, 5],
            ) else {
                continue;
            };
            let n0 = (self.verts[t0[1]] - self.verts[t0[0]])
                .cross(self.verts[t0[2]] - self.verts[t0[0]])
                .normalized();
            let n1 = (self.verts[t1[1]] - self.verts[t1[0]])
                .cross(self.verts[t1[2]] - self.verts[t1[0]])
                .normalized();
            let angle = n0.dot(n1).clamp(-1.0, 1.0).acos();
            if !angle.is_finite() || angle >= max_angle_rad {
                continue;
            }
            let corners = qc.map(|idx| if idx < 3 { (f0, idx) } else { (f1, idx - 3) });
            candidates.push((
                angle,
                PlanarTriangleJoin {
                    faces: [f0, f1],
                    verts: qv,
                    corners,
                },
            ));
        }

        candidates.sort_shared_by(|(a0, p0), (a1, p1)| {
            a0.total_cmp(a1)
                .then_with(|| p0.faces.cmp(&p1.faces))
                .then_with(|| p0.verts.cmp(&p1.verts))
        });

        let mut used = vec![false; nf];
        let mut plans = Vec::new();
        for (_, plan) in candidates {
            let [f0, f1] = plan.faces;
            if used[f0] || used[f1] {
                continue;
            }
            used[f0] = true;
            used[f1] = true;
            plans.push(plan);
        }
        Ok(plans)
    }

    /// 128-bit fingerprint of everything the self-intersection check reads: vertex positions
    /// (exact bits) and every face's vertex list in order. O(V + corners), no allocation.
    pub fn geometry_fingerprint(&self) -> u128 {
        let mut h = GeomHasher::new();
        h.word(self.verts.len() as u64);
        let mut vpairs = self.verts.chunks_exact(2);
        for pair in vpairs.by_ref() {
            let v0 = pair[0];
            let v1 = pair[1];
            h.words6(
                v0.x.to_bits(),
                v0.y.to_bits(),
                v0.z.to_bits(),
                v1.x.to_bits(),
                v1.y.to_bits(),
                v1.z.to_bits(),
            );
        }
        if let Some(&v) = vpairs.remainder().first() {
            h.words3(v.x.to_bits(), v.y.to_bits(), v.z.to_bits());
        }
        h.word(self.faces.len() as u64);
        #[inline(always)]
        fn pack_face4(fv: &[usize]) -> Option<[u64; 4]> {
            match *fv {
                [v0, v1, v2] => Some([3 | (1 << 63), v0 as u64, v1 as u64, v2 as u64]),
                [v0, v1, v2, v3] => {
                    let v0u = v0 as u64;
                    if v0u < (1u64 << 62) {
                        Some([v0u | (1u64 << 62), v1 as u64, v2 as u64, v3 as u64])
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        #[inline(always)]
        fn hash_face_lo(h: &mut GeomHasher, fv: &[usize]) {
            if let Some([w0, w1, w2, w3]) = pack_face4(fv) {
                h.words4(w0, w1, w2, w3);
            } else {
                h.word(fv.len() as u64 | (1 << 63));
                for &vi in fv {
                    h.word(vi as u64);
                }
            }
        }
        let mut fpairs = self.faces.chunks_exact(2);
        for pair in fpairs.by_ref() {
            let fv0 = pair[0].verts.as_slice();
            let fv1 = pair[1].verts.as_slice();
            if let (Some([a0, a1, a2, a3]), Some([b0, b1, b2, b3])) = (pack_face4(fv0), pack_face4(fv1)) {
                // Hash both faces in parallel across lanes a..d and e..h (2x ILP).
                h.words4(a0, a1, a2, a3);
                h.words4_hi(b0, b1, b2, b3);
            } else {
                hash_face_lo(&mut h, fv0);
                hash_face_lo(&mut h, fv1);
            }
        }
        if let Some(rem) = fpairs.remainder().first() {
            hash_face_lo(&mut h, rem.verts.as_slice());
        }
        h.finish()
    }

    /// True if this exact geometry was proven free of self-intersections (by the full check or
    /// incrementally by a boolean from a certified operand). Costs one fingerprint pass.
    pub fn self_intersection_certified(&self) -> bool {
        self.si_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// True if this exact geometry was proven a closed, consistently oriented 2-manifold without
    /// pinched vertices (see `manifold_cert`). Costs one fingerprint pass.
    pub fn manifold_certified(&self) -> bool {
        self.manifold_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// `(self_intersection_certified(), manifold_certified())` for one fingerprint pass.
    pub(crate) fn certificates(&self) -> (bool, bool) {
        if self.si_cert.is_none() && self.manifold_cert.is_none() {
            return (false, false);
        }
        let fp = self.geometry_fingerprint();
        (self.si_cert == Some(fp), self.manifold_cert == Some(fp))
    }

    /// Record the certificates just proven for the current geometry (one fingerprint pass); only
    /// the checks that prove them call this. A `false` leaves that certificate as it was: a stale
    /// one never matches the fingerprint.
    #[doc(hidden)]
    pub fn add_certificates(&mut self, self_intersection_free: bool, manifold: bool) {
        if !self_intersection_free && !manifold {
            return;
        }
        let fp = self.geometry_fingerprint();
        if self_intersection_free {
            self.si_cert = Some(fp);
        }
        if manifold {
            self.manifold_cert = Some(fp);
        }
    }

    /// True if no face lists a vertex twice (from face `from` on). With an edge-manifold,
    /// pinch-free proof this rules out the one case the boolean proofs and
    /// [`crate::MeshInvariants::compute`] judge differently: a face using an edge twice.
    pub(crate) fn faces_have_distinct_verts(&self, from: usize) -> bool {
        self.faces[from.min(self.faces.len())..].iter().all(|f| {
            let v = &f.verts;
            match v.len() {
                0..=2 => false,
                3 => v[0] != v[1] && v[1] != v[2] && v[0] != v[2],
                n => (1..n).all(|i| !v[..i].contains(&v[i])),
            }
        })
    }

    /// Append an exact [`AnalyticSurface`] entry to this mesh's surface table and return its ID.
    #[inline]
    pub fn add_surface(&mut self, surf: AnalyticSurface) -> u32 {
        let id = self.surfaces.len() as u32;
        self.surfaces.push(surf);
        id
    }

    /// Clear all analytic surface metadata (e.g. after nonlinear deformation or remeshing).
    pub fn clear_surfaces(&mut self) {
        self.surfaces.clear();
        for f in &mut self.faces {
            f.surface = None;
        }
    }

    /// Compute per-face-corner shading normals in flat contiguous buffers `(normals, face_offsets)`
    /// where face `fi`'s corner normals occupy `&normals[face_offsets[fi]..face_offsets[fi + 1]]`.
    pub fn compute_corner_normals_flat(&self) -> (Vec<Vec3>, Vec<usize>) {
        let nf = self.faces.len();
        let mut face_offsets: Vec<usize> = Vec::with_capacity(nf + 1);
        let mut total_corners = 0usize;
        face_offsets.push(0);
        let spans = self.smooth_spans();
        let has_spans = !spans.is_empty();
        let (face_cos_thresh, face_weighted, face_span_id, any_weighted, any_smooth): (
            Vec<Option<f64>>,
            Vec<bool>,
            Vec<usize>,
            bool,
            bool,
        ) = if has_spans {
            let mut f_ct = Vec::with_capacity(nf);
            let mut f_wt = Vec::with_capacity(nf);
            let mut f_sid = Vec::with_capacity(nf);
            let mut any_w = false;
            let mut any_s = false;
            let mut si = 0usize;
            for fi in 0..nf {
                while si < spans.len() && fi >= spans[si].face_end {
                    si += 1;
                }
                let (ang, wt) = spans
                    .get(si)
                    .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                        (s.smooth_angle_deg, s.weighted_normals)
                    });
                let ct = ang
                    .filter(|&deg| deg > 0.0)
                    .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
                if ct.is_some() {
                    any_s = true;
                    if wt {
                        any_w = true;
                    }
                }
                f_ct.push(ct);
                f_wt.push(wt);
                f_sid.push(si);
            }
            (f_ct, f_wt, f_sid, any_w, any_s)
        } else {
            let ct = self
                .smooth_angle_deg
                .filter(|&deg| deg > 0.0)
                .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
            let wt = self.weighted_normals;
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                wt && ct.is_some(),
                ct.is_some(),
            )
        };
        let cos_thresh = if has_spans {
            None
        } else {
            self.smooth_angle_deg
                .filter(|&deg| deg > 0.0)
                .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos())
        };
        let weighted = any_weighted;
        let face_ct = |fi: usize| -> Option<f64> {
            if has_spans {
                face_cos_thresh[fi]
            } else {
                cos_thresh
            }
        };
        let face_wt = |fi: usize| -> bool {
            if has_spans {
                face_weighted[fi]
            } else {
                weighted
            }
        };

        let mut raw_area = Vec::new();
        let mut is_bevel_face = Vec::new();
        let mut tri_verts: Vec<[u32; 3]> = Vec::new();
        let mut group_init: Vec<u32> = Vec::new();
        let mut any_bevel = false;
        let mut any_degen = false;
        let can_pack_tris = self.verts.len() <= u32::MAX as usize;
        let nf_u32 = nf as u32;
        let degenerate = nf_u32 + 2;
        let unweighted = nf_u32 + 3;
        let face_n = if weighted {
            let mut normals = Vec::with_capacity(nf);
            raw_area.reserve_exact(nf);
            group_init.reserve_exact(nf);
            if can_pack_tris
                && nf > 0
                && self.faces[0].verts.len() == 3
                && self.faces[nf / 2].verts.len() == 3
                && self.faces[nf - 1].verts.len() == 3
            {
                tri_verts.reserve_exact(nf);
            }
            for (fi, f) in self.faces.iter().enumerate() {
                total_corners += f.verts.len();
                face_offsets.push(total_corners);
                let (normal, area, is_degen) = match *f.verts.as_slice() {
                    [a, b, c] => {
                        if can_pack_tris && tri_verts.len() == fi {
                            tri_verts.push([a as u32, b as u32, c as u32]);
                        }
                        // The same cross product gives direction and twice the area with 1 sqrt.
                        let cross = self.triangle_cross(a, b, c);
                        let len = cross.len();
                        if len > 1e-15 {
                            (cross / len, 0.5 * len, false)
                        } else {
                            (Vec3::ZERO, 0.5 * len, true)
                        }
                    }
                    [a, b, c, d] => {
                        tri_verts.clear();
                        // Keep Newell's normal and the fan area in their original
                        // summation orders, sharing the translated coordinates.
                        let origin = self.verts[a];
                        let b = self.verts[b] - origin;
                        let c = self.verts[c] - origin;
                        let d = self.verts[d] - origin;
                        let mut normal = Vec3::ZERO;
                        for (u, v) in [(Vec3::ZERO, b), (b, c), (c, d), (d, Vec3::ZERO)] {
                            normal += newell_edge(u, v);
                        }
                        let area = 0.5 * (b.cross(c) + c.cross(d)).len();
                        let n = normal.normalized();
                        (n, area, n.len_sq() <= 1e-18)
                    }
                    _ => {
                        tri_verts.clear();
                        let n = self.face_normal(fi);
                        (n, self.face_area(fi), n.len_sq() <= 1e-18)
                    }
                };
                normals.push(normal);
                raw_area.push(area.max(1e-12));
                let bevel = !f.tags.is_empty() && f.tags.iter().any(Tag::is_bevel_tag);
                if bevel {
                    if !any_bevel {
                        any_bevel = true;
                        is_bevel_face.resize(nf, false);
                    }
                    is_bevel_face[fi] = true;
                }
                if is_degen {
                    any_degen = true;
                    group_init.push(degenerate);
                } else if has_spans && (!face_weighted[fi] || face_cos_thresh[fi].is_none()) {
                    group_init.push(unweighted);
                } else {
                    group_init.push(nf_u32 + u32::from(bevel));
                }
            }
            normals
        } else {
            let mut normals = Vec::with_capacity(nf);
            for (fi, f) in self.faces.iter().enumerate() {
                total_corners += f.verts.len();
                face_offsets.push(total_corners);
                let normal = if let &[a, b, c] = f.verts.as_slice() {
                    self.triangle_cross(a, b, c).normalized()
                } else {
                    self.face_normal(fi)
                };
                any_degen |= normal.len_sq() <= 1e-18;
                normals.push(normal);
            }
            if !any_smooth && !any_degen {
                let mut flat = Vec::with_capacity(total_corners);
                // A nondegenerate face has at least three corners, so this
                // total is possible only when every face is a triangle.
                if total_corners == 3 * nf {
                    for normal in normals {
                        flat.extend_from_slice(&[normal; 3]);
                    }
                } else {
                    for (&normal, &end) in normals.iter().zip(&face_offsets[1..]) {
                        flat.resize(end, normal);
                    }
                }
                return (flat, face_offsets);
            }
            // Even unweighted shading needs areas to repair degenerate faces.
            if any_degen {
                raw_area = (0..nf).map(|fi| self.face_area(fi).max(1e-12)).collect();
            }
            normals
        };

        // Store incident (face, global corner) pairs in face order. Both the coplanar
        // flood fill and the shading pass need this order for reproducible sums.
        let nv = self.verts.len();
        // Short, degenerate faces can reference missing vertices. Keep their
        // corners in a final bucket so they still receive the fallback normal.
        let mut v_ptr = vec![0u32; nv + 2];
        let all_tris = weighted && tri_verts.len() == nf;
        let mut all_in_bounds = all_tris;
        if all_tris {
            for &[a, b, c] in &tri_verts {
                let (au, bu, cu) = (a as usize, b as usize, c as usize);
                if au < nv && bu < nv && cu < nv {
                    v_ptr[au + 1] += 1;
                    v_ptr[bu + 1] += 1;
                    v_ptr[cu + 1] += 1;
                } else {
                    all_in_bounds = false;
                    v_ptr[au.min(nv) + 1] += 1;
                    v_ptr[bu.min(nv) + 1] += 1;
                    v_ptr[cu.min(nv) + 1] += 1;
                }
            }
        } else {
            for f in &self.faces {
                for &vi in &f.verts {
                    v_ptr[vi.min(nv) + 1] += 1;
                }
            }
        }
        // Each count becomes a write cursor, then the exclusive end of that vertex's fan.
        let mut start = 0;
        for count in &mut v_ptr[1..] {
            let len = *count;
            *count = start;
            start += len;
        }
        let total_inc = start as usize;
        let mut v_inc: Vec<(u32, u32)> = Vec::with_capacity(total_inc);
        {
            let spare = v_inc.spare_capacity_mut();
            if all_in_bounds {
                for (fi, &[a, b, c]) in tri_verts.iter().enumerate() {
                    let base = (fi * 3) as u32;
                    let fi32 = fi as u32;
                    let ea = &mut v_ptr[a as usize + 1];
                    spare[*ea as usize].write((fi32, base));
                    *ea += 1;
                    let eb = &mut v_ptr[b as usize + 1];
                    spare[*eb as usize].write((fi32, base + 1));
                    *eb += 1;
                    let ec = &mut v_ptr[c as usize + 1];
                    spare[*ec as usize].write((fi32, base + 2));
                    *ec += 1;
                }
            } else if all_tris {
                for (fi, &[a, b, c]) in tri_verts.iter().enumerate() {
                    let base = (fi * 3) as u32;
                    let fi32 = fi as u32;
                    for (ci, vi) in [a as usize, b as usize, c as usize].into_iter().enumerate() {
                        let end = &mut v_ptr[vi.min(nv) + 1];
                        spare[*end as usize].write((fi32, base + ci as u32));
                        *end += 1;
                    }
                }
            } else {
                for (fi, f) in self.faces.iter().enumerate() {
                    let base = face_offsets[fi];
                    let fi32 = fi as u32;
                    for (ci, &vi) in f.verts.iter().enumerate() {
                        let end = &mut v_ptr[vi.min(nv) + 1];
                        spare[*end as usize].write((fi32, (base + ci) as u32));
                        *end += 1;
                    }
                }
            }
        }
        // SAFETY: Pass 1 and Pass 2 visit the exact same vertex corners, advancing `v_ptr[1..]`
        // cursors across every slot in `0..total_inc` exactly once.
        unsafe { v_inc.set_len(total_inc) };

        let incident = |vi: usize| &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize];
        let mut shared_groups = None;

        // Group edge-connected coplanar faces (`dihedral < ~0.08°`) with matching bevel-ness and
        // smoothing span so boolean triangulation into uneven sliver triangles never skews planar
        // CAD shading normals.
        let (face_eff_n, face_eff_area): (Vec<Vec3>, Vec<f64>) =
            if weighted && nf > 0 {
                // Group IDs are seed indices below nf. Larger values represent
                // unassigned primary, bevel, degenerate, and unweighted faces, respectively.
                let mut group = group_init;
                let mut eff_n = face_n;
                let mut eff_a: Vec<f64> = Vec::with_capacity(nf);
                let mut queue = Vec::with_capacity(16);
                let eff_a_buf = eff_a.spare_capacity_mut();
                for seed in 0..nf {
                    let pending = group[seed];
                    if pending < nf_u32 {
                        continue;
                    }
                    let seed_u32 = seed as u32;
                    group[seed] = seed_u32;
                    let n_seed = eff_n[seed];
                    if pending == degenerate {
                        eff_a_buf[seed].write(raw_area[seed]);
                        eff_n[seed] = Vec3::ZERO;
                        continue;
                    }
                    if pending == unweighted {
                        eff_a_buf[seed].write(raw_area[seed]);
                        continue;
                    }
                    let sid_seed = if has_spans { face_span_id[seed] } else { 0 };
                    let mut sum_a = 0.0;
                    let mut sum_n = Vec3::ZERO;
                    queue.push(seed);
                    while let Some(cur) = queue.pop() {
                        let a = raw_area[cur];
                        sum_a += a;
                        sum_n += eff_n[cur] * a;
                        if all_tris {
                            let [v0, v1, v2] = tri_verts[cur];
                            let i0 = incident(v0 as usize);
                            let i1 = incident(v1 as usize);
                            let i2 = incident(v2 as usize);
                            for (u32_u, iu, u32_v, iv) in [
                                (v0, i0, v1, i1),
                                (v1, i1, v2, i2),
                                (v2, i2, v0, i0),
                            ] {
                                if u32_u == u32_v {
                                    continue;
                                }
                                let (fan, other) = if iu.len() <= iv.len() {
                                    (iu, u32_v)
                                } else {
                                    (iv, u32_u)
                                };
                                for &(nb, _) in fan {
                                    let nb = nb as usize;
                                    if group[nb] == pending
                                        && (!has_spans || face_span_id[nb] == sid_seed)
                                    {
                                        let [ta, tb, tc] = tri_verts[nb];
                                        if (ta == other || tb == other || tc == other)
                                            && n_seed.dot(eff_n[nb]) >= 1.0 - 1e-6
                                        {
                                            group[nb] = seed_u32;
                                            queue.push(nb);
                                        }
                                    }
                                }
                            }
                        } else {
                            let verts = &self.faces[cur].verts;
                            let m = verts.len();
                            for i in 0..m {
                                let u = verts[i];
                                let v = verts[if i + 1 < m { i + 1 } else { 0 }];
                                if u == v {
                                    continue;
                                }
                                // Scan the smaller endpoint fan in face order. The other
                                // vertex must be adjacent, since it could lie on a diagonal.
                                let iu = incident(u);
                                let iv = incident(v);
                                let (fan, other) = if iu.len() <= iv.len() {
                                    (iu, v)
                                } else {
                                    (iv, u)
                                };
                                for &(nb, corner) in fan {
                                    let nb = nb as usize;
                                    if group[nb] == pending
                                        && (!has_spans || face_span_id[nb] == sid_seed)
                                        && n_seed.dot(eff_n[nb]) >= 1.0 - 1e-6
                                    {
                                        let ring = &self.faces[nb].verts;
                                        // Every pair of distinct triangle vertices is an edge.
                                        let adjacent = if let &[a, b, c] = ring.as_slice() {
                                            a == other || b == other || c == other
                                        } else {
                                            let at = corner as usize - face_offsets[nb];
                                            let prev = if at == 0 { ring.len() - 1 } else { at - 1 };
                                            let next = if at + 1 == ring.len() { 0 } else { at + 1 };
                                            ring[prev] == other || ring[next] == other
                                        };
                                        if adjacent {
                                            group[nb] = seed_u32;
                                            queue.push(nb);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // The flood fill consumed the seed's original normal. No later
                    // group can visit it, so its slot can hold the group result.
                    eff_a_buf[seed].write(sum_a.max(1e-12));
                    eff_n[seed] = if sum_n.len_sq() > 1e-18 {
                        sum_n.normalized()
                    } else {
                        n_seed
                    };
                }
                let mut shared = false;
                for (fi, &seed_u32) in group.iter().enumerate() {
                    let seed = seed_u32 as usize;
                    if fi != seed {
                        eff_n[fi] = eff_n[seed];
                        // SAFETY: `seed < fi` (assigned by an earlier outer-loop iteration) so
                        // `eff_a_buf[seed]` was already initialized above.
                        let sa = unsafe { eff_a_buf[seed].assume_init() };
                        eff_a_buf[fi].write(sa);
                        shared = true;
                    }
                }
                // SAFETY: Every face `fi` is either its own seed (written in the flood-fill loop)
                // or copied from its already-initialized seed in the propagation loop above.
                unsafe { eff_a.set_len(nf) };
                if shared {
                    // Singleton groups have no shared results to cache.
                    shared_groups = Some(group);
                }
                (eff_n, eff_a)
            } else {
                // Only weighted smoothing reads effective areas.
                (face_n, Vec::new())
            };

        // Lazily compute each face's area- and angle-weighted corner normals only when a vertex
        // actually blends across >= 2 distinct face normals, skipping `sqrt`/`acos` for all flat
        // coplanar regions and sharp-edge faces.
        let fn_valid: Vec<bool> = if any_degen {
            face_eff_n.iter().map(|n| n.len_sq() > 1e-18).collect()
        } else {
            Vec::new()
        };
        let fn_is_valid = |fi: usize| !any_degen || fn_valid[fi];
        let is_bevel = |fi: usize| any_bevel && is_bevel_face[fi];
        #[inline(always)]
        fn is_cardinal_unit(n: Vec3) -> bool {
            let zx = n.x.to_bits() == 0;
            let zy = n.y.to_bits() == 0;
            let zz = n.z.to_bits() == 0;
            (zx && zy && n.z.abs() == 1.0)
                || (zx && zz && n.y.abs() == 1.0)
                || (zy && zz && n.x.abs() == 1.0)
        }
        #[inline(always)]
        fn corner_angle_weighted(fn0: Vec3, w_base: f64, incoming: Vec3, outgoing: Vec3) -> Vec3 {
            let dot = incoming.dot(outgoing);
            let angle = if dot == 0.0 {
                // Exact IEEE-754 identity: `acos(±0.0) == FRAC_PI_2`, skipping libm on right corners.
                std::f64::consts::FRAC_PI_2
            } else {
                let clipped = if dot.abs() > 1.0 {
                    1.0_f64.copysign(dot)
                } else {
                    dot
                };
                clipped.acos().max(1e-4)
            };
            fn0 * (w_base * angle)
        }
        let eager = any_smooth && shared_groups.is_none();
        let mut corner_weighted_n: Vec<std::mem::MaybeUninit<Vec3>> = if eager {
            Vec::with_capacity(total_corners)
        } else {
            Vec::new()
        };
        if eager {
            for (fi, f) in self.faces.iter().enumerate() {
                if !fn_is_valid(fi) || (has_spans && face_cos_thresh[fi].is_none()) {
                    corner_weighted_n
                        .resize_with(face_offsets[fi + 1], || std::mem::MaybeUninit::new(Vec3::ZERO));
                    continue;
                }
                let fn0 = face_eff_n[fi];
                let w_base = if face_wt(fi) { face_eff_area[fi] } else { 1.0 };
                match *f.verts.as_slice() {
                    [a, b, c] => {
                        let (a, b, c) = (self.verts[a], self.verts[b], self.verts[c]);
                        let ab = (b - a).normalized();
                        let bc = (c - b).normalized();
                        let ca = (a - c).normalized();
                        corner_weighted_n.extend_from_slice(&[
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ca, ab)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ab, bc)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -bc, ca)),
                        ]);
                    }
                    [a, b, c, d] => {
                        let (a, b, c, d) =
                            (self.verts[a], self.verts[b], self.verts[c], self.verts[d]);
                        let ab = (b - a).normalized();
                        let bc = (c - b).normalized();
                        let cd = (d - c).normalized();
                        let da = (a - d).normalized();
                        corner_weighted_n.extend_from_slice(&[
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -da, ab)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -ab, bc)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -bc, cd)),
                            std::mem::MaybeUninit::new(corner_angle_weighted(fn0, w_base, -cd, da)),
                        ]);
                    }
                    _ => {
                        let k = f.verts.len();
                        let mut p = self.verts[f.verts[0]];
                        let closing = (p - self.verts[f.verts[k - 1]]).normalized();
                        let mut incoming = -closing;
                        for &next in &f.verts[1..] {
                            let q = self.verts[next];
                            let outgoing = (q - p).normalized();
                            corner_weighted_n.push(std::mem::MaybeUninit::new(
                                corner_angle_weighted(fn0, w_base, incoming, outgoing),
                            ));
                            incoming = -outgoing;
                            p = q;
                        }
                        corner_weighted_n.push(std::mem::MaybeUninit::new(
                            corner_angle_weighted(fn0, w_base, incoming, closing),
                        ));
                    }
                }
            }
        }
        let mut face_weighted_done: Vec<bool> = Vec::new();
        let ensure_face_weighted = |fi: usize,
                                    corner_weighted_n: &mut Vec<std::mem::MaybeUninit<Vec3>>,
                                    face_weighted_done: &mut Vec<bool>| {
            if corner_weighted_n.is_empty() {
                corner_weighted_n.reserve_exact(total_corners);
                // SAFETY: `MaybeUninit<Vec3>` requires no initialization; every read below is
                // guarded by `face_weighted_done[fi]`, which is set only after writing `off..off+k`.
                unsafe { corner_weighted_n.set_len(total_corners) };
                face_weighted_done.resize(nf, false);
            }
            if face_weighted_done[fi] {
                return;
            }
            face_weighted_done[fi] = true;
            let off = if all_tris { fi * 3 } else { face_offsets[fi] };
            if !fn_is_valid(fi) {
                for slot in &mut corner_weighted_n[off..face_offsets[fi + 1]] {
                    slot.write(Vec3::ZERO);
                }
                return;
            }
            let fn0 = face_eff_n[fi];
            let w_base = if face_wt(fi) { face_eff_area[fi] } else { 1.0 };
            if all_tris {
                let [a, b, c] = tri_verts[fi];
                let (a, b, c) = (
                    self.verts[a as usize],
                    self.verts[b as usize],
                    self.verts[c as usize],
                );
                let ab = (b - a).normalized();
                let bc = (c - b).normalized();
                let ca = (a - c).normalized();
                corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -ca, ab));
                corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, ca));
                return;
            }
            let f = &self.faces[fi];
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let (a, b, c) = (self.verts[a], self.verts[b], self.verts[c]);
                    let ab = (b - a).normalized();
                    let bc = (c - b).normalized();
                    let ca = (a - c).normalized();
                    corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -ca, ab));
                    corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                    corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, ca));
                }
                [a, b, c, d] => {
                    let (a, b, c, d) =
                        (self.verts[a], self.verts[b], self.verts[c], self.verts[d]);
                    let ab = (b - a).normalized();
                    let bc = (c - b).normalized();
                    let cd = (d - c).normalized();
                    let da = (a - d).normalized();
                    corner_weighted_n[off].write(corner_angle_weighted(fn0, w_base, -da, ab));
                    corner_weighted_n[off + 1].write(corner_angle_weighted(fn0, w_base, -ab, bc));
                    corner_weighted_n[off + 2].write(corner_angle_weighted(fn0, w_base, -bc, cd));
                    corner_weighted_n[off + 3].write(corner_angle_weighted(fn0, w_base, -cd, da));
                }
                _ => {
                    let k = f.verts.len();
                    let mut p = self.verts[f.verts[0]];
                    let closing = (p - self.verts[f.verts[k - 1]]).normalized();
                    let mut incoming = -closing;
                    for (ci, &next) in f.verts[1..].iter().enumerate() {
                        let q = self.verts[next];
                        let outgoing = (q - p).normalized();
                        corner_weighted_n[off + ci]
                            .write(corner_angle_weighted(fn0, w_base, incoming, outgoing));
                        incoming = -outgoing;
                        p = q;
                    }
                    corner_weighted_n[off + k - 1]
                        .write(corner_angle_weighted(fn0, w_base, incoming, closing));
                }
            }
        };

        let incident_fallback = |vi: usize| -> Vec3 {
            let mut acc = Vec3::ZERO;
            if vi < nv {
                for &(nfi_u32, _) in incident(vi) {
                    let nfi = nfi_u32 as usize;
                    if fn_is_valid(nfi) {
                        acc += face_eff_n[nfi] * raw_area[nfi];
                    }
                }
            }
            acc
        };

        // Each bit records one angle test. Reuse the masks across corners, growing
        // only for vertices with unusually many incident faces.
        const MASK_BITS: usize = u64::BITS as usize;
        let mut masks = Vec::new();
        // A fan of valid primary faces needs only one eligibility mask.
        let all_primary = !has_spans && weighted && !any_degen && !any_bevel;
        // Half-angle cosine bound for spherical triangle-inequality fast path:
        // if every face normal in a vertex fan satisfies `fn0.dot(fn_j) >= half_cos`, then
        // every pair satisfies `fn_i.dot(fn_j) >= cos_thresh > thresh`, so all corners share
        // the exact full-fan normal without computing `k^2` pairwise dot products.
        let half_cos = cos_thresh.map(|ct| {
            if ct <= -1.0 {
                -2.0
            } else {
                ((1.0 + ct) * 0.5).sqrt() + 1e-6
            }
        });
        const CACHE_SIZE: usize = 4;
        let mut flat: Vec<Vec3> = Vec::with_capacity(total_corners);
        {
            let flat_buf = flat.spare_capacity_mut();
            for vi in 0..=nv {
                let inc = incident(vi);
                if inc.is_empty() {
                    continue;
                }
                // Fast path for smooth interior vertices where all incident faces lie within
                // half the smoothing angle of the first face (spherical triangle inequality).
                if all_primary && vi < nv && inc.len() >= 2 && inc.len() <= MASK_BITS {
                    if let Some(hc) = half_cos {
                        let f0 = inc[0].0 as usize;
                        let fn0 = face_eff_n[f0];
                        // Check compact 4-byte coplanar group IDs first when shared groups exist:
                        // all interior flat-cap vertices match `g0` without touching 24 B `face_eff_n`
                        // or 8 B `face_eff_area` for the rest of the fan.
                        if let Some(groups) = &shared_groups {
                            let g0 = groups[f0];
                            if is_cardinal_unit(fn0)
                                && inc[1..].iter().all(|&(nfi, _)| groups[nfi as usize] == g0)
                            {
                                for &(_, corner) in inc {
                                    flat_buf[corner as usize].write(fn0);
                                }
                                continue;
                            }
                        }
                        let mut all_close = true;
                        let mut all_same = true;
                        let mut max_area = face_eff_area[f0];
                        for &(nfi, _) in &inc[1..] {
                            let nfi = nfi as usize;
                            let n_other = face_eff_n[nfi];
                            if n_other != fn0 {
                                all_same = false;
                                if fn0.dot(n_other) < hc {
                                    all_close = false;
                                    break;
                                }
                            }
                            max_area = max_area.max(face_eff_area[nfi]);
                        }
                        if all_same && is_cardinal_unit(fn0) {
                            for &(_, corner) in inc {
                                flat_buf[corner as usize].write(fn0);
                            }
                            continue;
                        }
                        if all_close {
                            let mut acc = Vec3::ZERO;
                            for &(nfi, corner) in inc {
                                let nfi_u = nfi as usize;
                                if face_eff_area[nfi_u] * 16.0 >= max_area {
                                    if !eager {
                                        ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                    }
                                    // SAFETY: Either `eager` initialized all corners or `ensure_face_weighted`
                                    // initialized `nfi_u`'s corners (including `corner`).
                                    acc += unsafe { corner_weighted_n[corner as usize].assume_init() };
                                }
                            }
                            if acc.len_sq() > 1e-18 {
                                let n = acc.normalized();
                                for &(_, corner) in inc {
                                    flat_buf[corner as usize].write(n);
                                }
                                continue;
                            }
                        }
                    }
                }

                let mut cached = [(u32::MAX, 0usize); CACHE_SIZE];
                let mut next = 0;
                let mut last_mask = 0u64;
                let mut last_corner = 0usize;
                for &(fi, corner) in inc {
                    let fi = fi as usize;
                    let corner = corner as usize;
                    let fn0 = face_eff_n[fi];
                    let fn0_valid = fn_is_valid(fi);
                    let ct_opt = face_ct(fi);
                    let wt_here = face_wt(fi);
                    let sid_here = if has_spans { face_span_id[fi] } else { 0 };
                    let mut acc = Vec3::ZERO;
                    if let Some(ct) = ct_opt {
                        let thresh = ct - 1e-6;
                        if fn0_valid && vi < nv {
                            if let Some(groups) = &shared_groups {
                                let gid = groups[fi];
                                if let Some(&(_, prev)) = cached.iter().find(|&&(g, _)| g == gid) {
                                    // SAFETY: `prev` was written on an earlier iteration of this `inc` loop.
                                    let prev_n = unsafe { flat_buf[prev].assume_init() };
                                    flat_buf[corner].write(prev_n);
                                    continue;
                                }
                                cached[next] = (gid, corner);
                                next = (next + 1) % CACHE_SIZE;
                            }
                            if all_primary && inc.len() <= MASK_BITS {
                                let mut mask = 0u64;
                                let mut max_area = 0.0f64;
                                let mut same_normal = true;
                                for (i, &(nfi, _)) in inc.iter().enumerate() {
                                    let nfi = nfi as usize;
                                    let n_other = face_eff_n[nfi];
                                    let eligible = if n_other == fn0 {
                                        true
                                    } else if fn0.dot(n_other) >= thresh {
                                        same_normal = false;
                                        true
                                    } else {
                                        false
                                    };
                                    mask |= (eligible as u64) << i;
                                    let area = face_eff_area[nfi];
                                    max_area = max_area.max(if eligible { area } else { 0.0 });
                                }
                                // The same mask selects the same areas and summands in
                                // the same order, even for different reference normals.
                                if mask != 0 && mask == last_mask {
                                    // SAFETY: `last_mask != 0` is only set after writing `flat_buf[last_corner]`.
                                    let prev_n = unsafe { flat_buf[last_corner].assume_init() };
                                    flat_buf[corner].write(prev_n);
                                    continue;
                                }
                                if mask != 0 && same_normal && is_cardinal_unit(fn0) {
                                    flat_buf[corner].write(fn0);
                                    last_mask = mask;
                                    last_corner = corner;
                                    continue;
                                }
                                let mut m = mask;
                                while m != 0 {
                                    let (nfi, c_idx) = inc[m.trailing_zeros() as usize];
                                    m &= m - 1;
                                    let nfi_u = nfi as usize;
                                    if face_eff_area[nfi_u] * 16.0 >= max_area {
                                        if !eager {
                                            ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                        }
                                        // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                        acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                    }
                                }
                                // A cancelling sum falls back to the current face normal.
                                last_mask = if acc.len_sq() > 1e-18 { mask } else { 0 };
                                last_corner = corner;
                            } else if wt_here {
                                let (mut max_primary_area, mut max_any_area) = (0.0f64, 0.0f64);
                                masks.clear();
                                for chunk in inc.chunks(MASK_BITS) {
                                    let mut eligible = 0u64;
                                    let mut primary = 0u64;
                                    for (i, &(nfi, _)) in chunk.iter().enumerate() {
                                        let nfi = nfi as usize;
                                        if fn_is_valid(nfi)
                                            && (!has_spans || face_span_id[nfi] == sid_here)
                                            && fn0.dot(face_eff_n[nfi]) >= thresh
                                        {
                                            let bit = 1u64 << i;
                                            eligible |= bit;
                                            let area = face_eff_area[nfi];
                                            max_any_area = max_any_area.max(area);
                                            if !is_bevel(nfi) {
                                                primary |= bit;
                                                max_primary_area = max_primary_area.max(area);
                                            }
                                        }
                                    }
                                    masks.push((eligible, primary));
                                }
                                // A primary CAD plane locks out bevels across the entire fan.
                                // Ignore faces smaller than 1/16 of the dominant area.
                                let use_primary = max_primary_area > 0.0;
                                let max_area = if use_primary {
                                    max_primary_area
                                } else {
                                    max_any_area
                                };
                                for (chunk, &(eligible, primary)) in inc.chunks(MASK_BITS).zip(&masks) {
                                    let mut m = if use_primary { primary } else { eligible };
                                    while m != 0 {
                                        let (nfi, c_idx) = chunk[m.trailing_zeros() as usize];
                                        m &= m - 1;
                                        let nfi_u = nfi as usize;
                                        if face_eff_area[nfi_u] * 16.0 >= max_area {
                                            if !eager {
                                                ensure_face_weighted(nfi_u, &mut corner_weighted_n, &mut face_weighted_done);
                                            }
                                            // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                            acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                        }
                                    }
                                }
                            } else {
                                let mut same_normal = true;
                                let mut any_hit = false;
                                for &(nfi, _) in inc {
                                    let nfi = nfi as usize;
                                    if fn_is_valid(nfi)
                                        && (!has_spans || face_span_id[nfi] == sid_here)
                                    {
                                        let n_other = face_eff_n[nfi];
                                        if n_other == fn0 {
                                            any_hit = true;
                                        } else if fn0.dot(n_other) >= thresh {
                                            any_hit = true;
                                            same_normal = false;
                                            break;
                                        }
                                    }
                                }
                                if any_hit && same_normal && is_cardinal_unit(fn0) {
                                    acc = fn0;
                                } else if any_hit {
                                    for &(nfi, c_idx) in inc {
                                        let nfi = nfi as usize;
                                        if fn_is_valid(nfi)
                                            && (!has_spans || face_span_id[nfi] == sid_here)
                                            && fn0.dot(face_eff_n[nfi]) >= thresh
                                        {
                                            if !eager {
                                                ensure_face_weighted(nfi, &mut corner_weighted_n, &mut face_weighted_done);
                                            }
                                            // SAFETY: `corner_weighted_n[c_idx]` was initialized above or in `eager`.
                                            acc += unsafe { corner_weighted_n[c_idx as usize].assume_init() };
                                        }
                                    }
                                }
                            }
                        }
                    } else if fn0_valid {
                        acc = fn0;
                    }

                    let n = if acc.len_sq() > 1e-18 {
                        acc.normalized()
                    } else if fn0_valid {
                        fn0.normalized()
                    } else {
                        // Degenerate/collinear sliver face: inherit unit normal from incident valid faces
                        let fb = incident_fallback(vi);
                        if fb.len_sq() > 1e-18 {
                            fb.normalized()
                        } else {
                            let mut face_fb = Vec3::ZERO;
                            for &ovi in &self.faces[fi].verts {
                                face_fb += incident_fallback(ovi);
                            }
                            if face_fb.len_sq() > 1e-18 {
                                face_fb.normalized()
                            } else {
                                Vec3::Z
                            }
                        }
                    };
                    flat_buf[corner].write(n);
                }
            }
        }
        // SAFETY: Every corner in `0..total_corners` was bucketed into `v_inc[0..=nv]` and
        // written once along every control-flow path in the loop above.
        unsafe { flat.set_len(total_corners) };
        (flat, face_offsets)
    }

    /// Compute per-face-corner shading normals respecting `smooth_angle_deg` and `weighted_normals`.
    /// When `smooth_angle_deg` is `None`, returns flat face normals with guaranteed unit-length
    /// fallback from incident non-degenerate faces on collinear/micro-sliver faces.
    pub fn compute_corner_normals(&self) -> Vec<Vec<Vec3>> {
        let (flat, offsets) = self.compute_corner_normals_flat();
        (0..self.faces.len())
            .map(|fi| flat[offsets[fi]..offsets[fi + 1]].to_vec())
            .collect()
    }

    /// Triangulate face `fi` returning local corner index triples `[ci0, ci1, ci2]` into `faces[fi].verts`
    /// with zero heap allocations for triangles and quads and zero HashMaps for n-gons.
    pub fn triangulate_face_corners(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([0, 1, 2]);
            return out;
        }
        if n == 4 {
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            let c012 = e1.cross(e2);
            let c023 = e2.cross(e3);
            let n_approx = c012 + c023;
            let n_sq = n_approx.len_sq();
            let c130 = e1.cross(e3);
            let d0 = c012.dot(n_approx);
            let d1 = n_sq - d0;
            let d3 = c130.dot(n_approx);
            let d2 = n_sq - d3;
            let eps = 1e-12 * n_sq;
            let (split02_ok, split13_ok) = if n_sq > 1e-24
                && d0.abs() > eps
                && d1.abs() > eps
                && d2.abs() > eps
                && d3.abs() > eps
            {
                (d0 >= 0.0 && d1 >= 0.0, d2 >= 0.0 && d3 >= 0.0)
            } else {
                let normal = self.face_normal(fi);
                (
                    c012.dot(normal) >= 0.0 && c023.dot(normal) >= 0.0,
                    (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                        && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0,
                )
            };
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([0, 1, 2]);
                out.push([0, 2, 3]);
            } else {
                out.push([1, 2, 3]);
                out.push([1, 3, 0]);
            }
            return out;
        }
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];
        let mut pts2d: SmallVec<[(f64, f64); 32]> = SmallVec::with_capacity(n);
        for &vi in fv {
            let d = self.verts[vi] - origin;
            pts2d.push((d.dot(u_axis), d.dot(v_axis)));
        }
        out.reserve_exact(n - 2);
        // O(n) fast path for strictly convex simple CCW caps (e.g., cylinder/cone/prism caps):
        // if every turn is strictly CCW with winding number 1 and every fan diagonal's endpoint
        // clearances strictly exceed 1e-9, unimodality of distance to chord `a -> c` along a
        // convex chain guarantees every interior vertex lies strictly outside the diagonal.
        let mut strictly_convex_simple = true;
        let mut wrap_count = 0u32;
        let mut prev_e = (
            pts2d[0].0 - pts2d[n - 1].0,
            pts2d[0].1 - pts2d[n - 1].1,
        );
        let mut prev_neg = prev_e.1 < 0.0 || (prev_e.1 == 0.0 && prev_e.0 < 0.0);
        for i in 0..n {
            let next_i = if i + 1 < n { i + 1 } else { 0 };
            let cur_e = (
                pts2d[next_i].0 - pts2d[i].0,
                pts2d[next_i].1 - pts2d[i].1,
            );
            let turn = prev_e.0 * cur_e.1 - prev_e.1 * cur_e.0;
            if turn <= 1e-12 {
                strictly_convex_simple = false;
                break;
            }
            let cur_neg = cur_e.1 < 0.0 || (cur_e.1 == 0.0 && cur_e.0 < 0.0);
            if prev_neg && !cur_neg {
                wrap_count += 1;
                if wrap_count > 1 {
                    strictly_convex_simple = false;
                    break;
                }
            }
            prev_e = cur_e;
            prev_neg = cur_neg;
        }
        let mut first = 0;
        if strictly_convex_simple && wrap_count == 1 {
            let a = pts2d[n - 1];
            let p_last = pts2d[n - 2];
            while first + 3 < n {
                let b = pts2d[first];
                let c = pts2d[first + 1];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    break;
                }
                let p_next = pts2d[first + 2];
                let acx = a.0 - c.0;
                let acy = a.1 - c.1;
                if acx * (p_next.1 - c.1) - acy * (p_next.0 - c.0) >= -1e-9
                    || acx * (p_last.1 - c.1) - acy * (p_last.0 - c.0) >= -1e-9
                {
                    break;
                }
                out.push([n - 1, first, first + 1]);
                first += 1;
            }
        } else {
            // On nearly-convex caps the first ear usually succeeds at every step. If all
            // remaining points are strictly outside its diagonal, the third side
            // test in point_in_tri_2d already rules them out. Keep the same ear
            // order and resume general clipping on the first ambiguous diagonal.
            while first + 3 < n {
                let a = pts2d[n - 1];
                let b = pts2d[first];
                let c = pts2d[first + 1];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12
                    || pts2d[first + 2..n - 1]
                        .iter()
                        .any(|p| (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0) >= -1e-12)
                {
                    break;
                }
                out.push([n - 1, first, first + 1]);
                first += 1;
            }
        }
        if first + 3 == n {
            out.push([first, first + 1, first + 2]);
            return out;
        }
        let mut poly: SmallVec<[usize; 32]> = (first..n).collect();
        let mut guard = n * n + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = pts2d[prev];
                let b = pts2d[curr];
                let c = pts2d[next];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let (v_prev, v_curr, v_next) = (fv[prev], fv[curr], fv[next]);
                let min_x = a.0.min(b.0).min(c.0);
                let max_x = a.0.max(b.0).max(c.0);
                let min_y = a.1.min(b.1).min(c.1);
                let max_y = a.1.max(b.1).max(c.1);
                // Any point with all 3 edge signed areas >= -1e-12 satisfies barycentric
                // `w_k >= -1e-12 / cross`, so its coords lie within `2e-12 / cross * span` of AABB.
                let eps_w = 2.0e-12 / cross + 1e-12;
                let lo_x = min_x - eps_w * (max_x - min_x) - 1e-12;
                let hi_x = max_x + eps_w * (max_x - min_x) + 1e-12;
                let lo_y = min_y - eps_w * (max_y - min_y) - 1e-12;
                let hi_y = max_y + eps_w * (max_y - min_y) + 1e-12;
                let mut any_inside = false;
                for &cj in &poly[..m] {
                    let p = pts2d[cj];
                    if p.0 < lo_x || p.0 > hi_x || p.1 < lo_y || p.1 > hi_y {
                        continue;
                    }
                    let vj = fv[cj];
                    if vj == v_prev || vj == v_curr || vj == v_next {
                        continue;
                    }
                    if point_in_tri_2d(p, a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    /// Register a PBR material on this mesh (deduplicating by name/params) and return its material slot index.
    pub fn add_material(&mut self, mat: Material) -> u16 {
        if let Some(pos) = self.materials.iter().position(|m| m == &mat) {
            return pos as u16;
        }
        let idx = self.materials.len() as u16;
        self.materials.push(mat);
        idx
    }

    /// Assign a PBR material to faces matching `selector`.
    pub fn assign_material_selector(
        &mut self,
        mat: Material,
        selector: &crate::selector::FaceSelector,
    ) {
        let is_all = matches!(selector, crate::selector::FaceSelector::All);
        if !is_all && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let selected = selector.select(self);
        let id = self.add_material(mat);
        for fi in selected {
            self.faces[fi].mat_id = id;
        }
    }

    /// Assign a PBR material to all faces, or only faces matching `tag_filter`
    /// (parsed as a [`crate::selector::FaceSelector`] so semantic selectors like `"sides"`,
    /// `"all"`, `"top"`, `"z>0"`, as well as arbitrary face tags, all work uniformly).
    pub fn assign_material(&mut self, mat: Material, tag_filter: Option<&str>) {
        if let Some(filter) = tag_filter {
            if let Ok(sel) = crate::selector::FaceSelector::parse_simple(filter) {
                self.assign_material_selector(mat, &sel);
                return;
            }
        }
        // Ensure slot 0 exists if we're assigning a subset of faces so untagged faces keep default
        if tag_filter.is_some() && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let id = self.add_material(mat);
        for f in &mut self.faces {
            if tag_filter.is_none_or(|t| f.has_tag(t)) {
                f.mat_id = id;
            }
        }
    }

    pub fn alloc_lineage(&mut self) -> LineageId {
        let id = self.next_lineage;
        self.next_lineage += 1;
        id
    }

    pub fn add_vert(&mut self, p: Vec3) -> usize {
        let idx = self.verts.len();
        self.verts.push(p);
        idx
    }

    pub fn add_face(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        tag: Option<&str>,
    ) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.add_tag(t);
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    /// Fast single-shot face insertion for primitive builders with a known static [`Tag`] and
    /// optional [`SurfaceRef`], avoiding `Option<&Tag>` branching and a second indexed write.
    #[inline(always)]
    pub(crate) fn push_face_fast(
        &mut self,
        verts: SmallVec<[usize; 4]>,
        op_id: u32,
        tag: Tag,
        surface: Option<SurfaceRef>,
    ) -> usize {
        let lid = self.next_lineage;
        self.next_lineage += 1;
        let idx = self.faces.len();
        self.faces.push(Face {
            verts,
            lineage: lid,
            tags: smallvec::smallvec![tag],
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            colors: Vec::new(),
            surface,
        });
        idx
    }

    /// Like [`Self::add_face`], reusing a pre-built [`Tag`] (`Arc::clone` instead of allocating).
    #[inline]
    pub fn add_face_with_tag(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        tag: Option<&Tag>,
    ) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.tags.push(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn add_face_with_tags(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        lineage: Option<LineageId>,
        tags: &[Tag],
    ) -> usize {
        let lid = lineage.unwrap_or_else(|| self.alloc_lineage());
        let mut f = Face::new(verts, lid, op_id);
        for t in tags {
            f.add_tag(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn tag_all_faces(&mut self, tag: &str) {
        let tag = Tag::from(tag);
        for f in &mut self.faces {
            f.add_tag(&tag);
        }
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.include(v);
        }
        bb
    }

    #[inline]
    fn triangle_cross(&self, a: usize, b: usize, c: usize) -> Vec3 {
        let origin = self.verts[a];
        (self.verts[b] - origin).cross(self.verts[c] - origin)
    }

    /// Origin-shifted Newell's method for translation-invariant, robust polygon normal.
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        if n == 3 {
            return self.triangle_cross(fv[0], fv[1], fv[2]).normalized();
        }
        let origin = self.verts[fv[0]];
        let mut norm = Vec3::ZERO;
        // Carry the translated endpoint forward, preserving Newell's edge order.
        let first = self.verts[fv[0]] - origin;
        let mut prev = first;
        for &vi in &fv[1..] {
            let next = self.verts[vi] - origin;
            norm += newell_edge(prev, next);
            prev = next;
        }
        norm += newell_edge(prev, first);
        norm.normalized()
    }

    pub fn face_area(&self, fi: usize) -> f64 {
        let fv = &self.faces[fi].verts;
        if fv.len() < 3 {
            return 0.0;
        }
        let mut area_vec = Vec3::ZERO;
        let v0 = self.verts[fv[0]];
        for i in 1..(fv.len() - 1) {
            let e1 = self.verts[fv[i]] - v0;
            let e2 = self.verts[fv[i + 1]] - v0;
            area_vec += e1.cross(e2);
        }
        0.5 * area_vec.len()
    }

    pub fn face_centroid(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        if fv.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in fv {
            sum += self.verts[vi];
        }
        sum / (fv.len() as f64)
    }

    pub fn build_adjacency(&self) -> EdgeAdjacency {
        let corners = self.faces.iter().map(|f| f.verts.len()).sum();
        let mut directed_counts = HashMap::with_capacity(corners);
        let edge_faces = self.collect_edge_faces(corners, |u, v| {
            *directed_counts.entry((u, v)).or_insert(0) += 1;
        });
        EdgeAdjacency {
            edge_faces,
            directed_counts,
        }
    }

    fn collect_edge_faces(
        &self,
        corners: usize,
        mut visit_directed: impl FnMut(usize, usize),
    ) -> HashMap<(usize, usize), SmallVec<[usize; 2]>> {
        // Each edge of a closed manifold is shared by two faces.
        let mut edge_faces: HashMap<_, SmallVec<[usize; 2]>> = HashMap::with_capacity(corners / 2);
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
                visit_directed(u, v);
            }
        }
        edge_faces
    }

    /// Dihedral angle (in radians, 0 = coplanar, pi/2 = 90deg corner) between two incident faces.
    pub fn dihedral_angle(&self, f0: usize, f1: usize) -> f64 {
        let n0 = self.face_normal(f0);
        let n1 = self.face_normal(f1);
        let d = n0.dot(n1).clamp(-1.0, 1.0);
        d.acos()
    }

    /// Triangulate a single face using fan (for convex) or ear-clipping (for concave n-gons).
    pub fn triangulate_face(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([fv[0], fv[1], fv[2]]);
            return out;
        }
        if n == 4 {
            // For concave quads, only one diagonal stays inside the face; check signed triangle
            // orientations against the Newell face normal before choosing the shorter diagonal.
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let e1 = v1 - v0;
            let e2 = v2 - v0;
            let e3 = v3 - v0;
            // Only the sign of `dot(normal) >= 0.0` matters, so omit `face_normal`'s `sqrt` and
            // three divisions while preserving its `len <= 1e-15 -> Vec3::ZERO` guard.
            let norm = newell_edge(Vec3::ZERO, e1)
                + newell_edge(e1, e2)
                + newell_edge(e2, e3)
                + newell_edge(e3, Vec3::ZERO);
            let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
            let split02_ok = e1.cross(e2).dot(normal) >= 0.0
                && e2.cross(e3).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => e2.len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([fv[0], fv[1], fv[2]]);
                out.push([fv[0], fv[2], fv[3]]);
            } else {
                out.push([fv[1], fv[2], fv[3]]);
                out.push([fv[1], fv[3], fv[0]]);
            }
            return out;
        }

        // Share the projected polygon and ear order with the UV/color path.
        // Reuse its output storage when converting corners to vertex indices.
        let mut triangles = self.triangulate_face_corners(fi);
        for tri in &mut triangles {
            *tri = tri.map(|corner| fv[corner]);
        }
        triangles
    }

    pub fn triangulated(&self) -> PolyMesh {
        let mut out = PolyMesh::new();
        out.verts = self.verts.clone();
        out.materials = self.materials.clone();
        out.smooth_angle_deg = self.smooth_angle_deg;
        out.weighted_normals = self.weighted_normals;
        out.pivot = self.pivot;
        out.render_meta = self.render_meta.clone();
        out.surfaces = self.surfaces.clone();
        out.next_lineage = self.next_lineage;
        let has_spans = !self.smooth_spans().is_empty();
        let mut new_spans: Vec<SmoothSpan> = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_colors = f.colors.len() == f.verts.len();
            if has_uvs || has_colors {
                for [ca, cb, cc] in self.triangulate_face_corners(fi) {
                    let tri = [f.verts[ca], f.verts[cb], f.verts[cc]];
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    if has_uvs {
                        nf.uvs = vec![f.uvs[ca], f.uvs[cb], f.uvs[cc]];
                    }
                    if has_colors {
                        nf.colors = vec![f.colors[ca], f.colors[cb], f.colors[cc]];
                    }
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            } else {
                for tri in self.triangulate_face(fi) {
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            }
            if has_spans && !out.faces.is_empty() {
                let (ang, wt) = self.face_smooth_policy(fi);
                let end = out.faces.len();
                if let Some(last) = new_spans.last_mut() {
                    if SmoothSpan::same_policy((last.smooth_angle_deg, last.weighted_normals), (ang, wt)) {
                        last.face_end = end;
                    } else {
                        new_spans.push(SmoothSpan {
                            face_end: end,
                            smooth_angle_deg: ang,
                            weighted_normals: wt,
                        });
                    }
                } else {
                    new_spans.push(SmoothSpan {
                        face_end: end,
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            }
        }
        if has_spans {
            out.set_smooth_spans(new_spans);
        }
        out
    }

    pub fn translate(&mut self, delta: Vec3) {
        if delta == Vec3::ZERO {
            return;
        }
        let (keep_si, had_mf) = self.translate_certified(delta, None);
        if keep_si || had_mf {
            self.add_certificates(keep_si, had_mf);
        }
    }

    /// Translate in place when the caller tracks `(si_certified, manifold_certified)` across a
    /// pipeline and defers final certificate stamping (e.g. `Scene::set_part_certified`).
    #[doc(hidden)]
    pub fn translate_certified(
        &mut self,
        delta: Vec3,
        known_certs: Option<(bool, bool)>,
    ) -> (bool, bool) {
        if delta == Vec3::ZERO {
            return known_certs.unwrap_or_else(|| self.certificates());
        }
        let (had_si, had_mf) = known_certs.unwrap_or_else(|| self.certificates());
        let mut bb = crate::math::Aabb::empty();
        let mut all_finite = true;
        for v in &mut self.verts {
            *v += delta;
            if !v.is_finite() {
                all_finite = false;
            }
            if had_si {
                bb.include(*v);
            }
        }
        for s in &mut self.surfaces {
            *s = s.translated(delta);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin + delta,
                    axis,
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.translated(delta);
            }
        }
        if all_finite && (had_si || had_mf) {
            // Preserve `si_cert` only when the rigid shift leaves >39 bits of IEEE-754 mantissa
            // precision relative to the mesh's own extent (preventing catastrophic rounding collapse).
            let keep_si = had_si && {
                let extent = bb.size().len();
                let shift = delta.x.abs().max(delta.y.abs()).max(delta.z.abs());
                extent.is_finite() && extent > 1e-12 && shift <= 1e4 * extent
            };
            (keep_si, had_mf)
        } else {
            (false, false)
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for v in &mut self.verts {
            v.x *= s.x;
            v.y *= s.y;
            v.z *= s.z;
        }
        if !self.surfaces.is_empty() {
            let mut valid = Vec::with_capacity(self.surfaces.len());
            for surf in &mut self.surfaces {
                if let Some(next) = surf.scaled(s) {
                    *surf = next;
                    valid.push(true);
                } else {
                    valid.push(false);
                }
            }
            if valid.iter().any(|&ok| !ok) {
                for f in &mut self.faces {
                    if let Some(sr) = f.surface {
                        if !valid.get(sr.id as usize).copied().unwrap_or(false) {
                            f.surface = None;
                        }
                    }
                }
            }
        }
        // Flip vertex winding if odd number of negative scale axes. Note: `AnalyticSurface::scaled`
        // preserves outward canonical normals across reflections, so `SurfaceRef::same_sense` stays
        // unchanged when reversing vertex order here.
        if s.x * s.y * s.z < 0.0 {
            for f in &mut self.faces {
                f.verts.reverse();
                if f.uvs.len() == f.verts.len() {
                    f.uvs.reverse();
                }
                if f.colors.len() == f.verts.len() {
                    f.colors.reverse();
                }
            }
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let scaled_orig = Vec3::new(origin.x * s.x, origin.y * s.y, origin.z * s.z);
                let scaled_axis = Vec3::new(axis.x * s.x, axis.y * s.y, axis.z * s.z);
                if scaled_axis.len_sq() > 1e-18 {
                    meta.tangent_mode = Some(TangentMode::Radial {
                        origin: scaled_orig,
                        axis: scaled_axis.normalized(),
                    });
                }
            }
            for a in &mut meta.decal_anchors {
                *a = a.scaled(s);
            }
        }
    }

    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        let had_mf = self.manifold_certified();
        let m = Vec3::euler_xyz_deg_matrix(rx, ry, rz);
        for v in &mut self.verts {
            *v = v.mul_mat3(&m);
        }
        for s in &mut self.surfaces {
            *s = s.rotated_mat3(&m);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let rot_ax = axis.mul_mat3(&m);
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin.mul_mat3(&m),
                    axis: if rot_ax.len_sq() > 1e-18 {
                        rot_ax.normalized()
                    } else {
                        axis
                    },
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.rotated_mat3(&m);
            }
        }
        if had_mf && self.verts.iter().all(|v| v.is_finite()) {
            self.add_certificates(false, true);
        }
    }

    pub fn flip_winding(&mut self) {
        for f in &mut self.faces {
            f.verts.reverse();
            if f.uvs.len() == f.verts.len() {
                f.uvs.reverse();
            }
            if f.colors.len() == f.verts.len() {
                f.colors.reverse();
            }
            if let Some(sr) = f.surface {
                f.surface = Some(sr.flipped());
            }
        }
    }

    pub fn signed_volume(&self) -> f64 {
        let origin = self.verts.first().copied().unwrap_or(Vec3::ZERO);
        let mut vol6 = 0.0;
        for (fi, f) in self.faces.iter().enumerate() {
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let va = self.verts[a] - origin;
                    let vb = self.verts[b] - origin;
                    let vc = self.verts[c] - origin;
                    vol6 += va.dot(vb.cross(vc));
                }
                [i0, i1, i2, i3] => {
                    let v0 = self.verts[i0];
                    let v1 = self.verts[i1];
                    let v2 = self.verts[i2];
                    let v3 = self.verts[i3];
                    let e1 = v1 - v0;
                    let e2 = v2 - v0;
                    let e3 = v3 - v0;
                    let norm = newell_edge(Vec3::ZERO, e1)
                        + newell_edge(e1, e2)
                        + newell_edge(e2, e3)
                        + newell_edge(e3, Vec3::ZERO);
                    let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
                    let split02_ok =
                        e1.cross(e2).dot(normal) >= 0.0 && e2.cross(e3).dot(normal) >= 0.0;
                    let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                        && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
                    let use_02 = match (split02_ok, split13_ok) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => e2.len_sq() <= (v1 - v3).len_sq(),
                    };
                    let va = v0 - origin;
                    let vb = v1 - origin;
                    let vc = v2 - origin;
                    let vd = v3 - origin;
                    if use_02 {
                        vol6 += va.dot(vb.cross(vc));
                        vol6 += va.dot(vc.cross(vd));
                    } else {
                        vol6 += vb.dot(vc.cross(vd));
                        vol6 += vb.dot(vd.cross(va));
                    }
                }
                _ => {
                    for [a, b, c] in self.triangulate_face(fi) {
                        let va = self.verts[a] - origin;
                        let vb = self.verts[b] - origin;
                        let vc = self.verts[c] - origin;
                        vol6 += va.dot(vb.cross(vc));
                    }
                }
            }
        }
        vol6 / 6.0
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        let origin = self.verts.first().copied().unwrap_or(Vec3::ZERO);
        let mut vol6 = 0.0f64;
        let mut err6 = 0.0f64;
        for (fi, f) in self.faces.iter().enumerate() {
            match *f.verts.as_slice() {
                [a, b, c] => {
                    let va = self.verts[a] - origin;
                    let vb = self.verts[b] - origin;
                    let vc = self.verts[c] - origin;
                    vol6 += va.dot(vb.cross(vc));
                }
                [i0, i1, i2, i3] => {
                    // For any quad (v0, v1, v2, v3), the two diagonal splits differ in signed
                    // volume by `|(v1 - v0) . ((v2 - v0) x (v3 - v0))| / 6` (0 for planar quads).
                    // Accumulating that exact upper bound avoids per-quad Newell normals and
                    // diagonal tests whenever `|vol6| > err6`.
                    let va = self.verts[i0] - origin;
                    let vb = self.verts[i1] - origin;
                    let vc = self.verts[i2] - origin;
                    let vd = self.verts[i3] - origin;
                    vol6 += va.dot(vb.cross(vc)) + va.dot(vc.cross(vd));
                    err6 += (vb - va).dot((vc - va).cross(vd - va)).abs();
                }
                _ => {
                    // For any planar n-gon (n > 4, e.g. gear/extrude/loft/revolve caps), Stokes'
                    // theorem gives exact signed volume via O(N) fan sum from `fv[0]` without
                    // O(N^2) ear-clipping triangulation. Fall back when out-of-plane warp exists.
                    let fv = f.verts.as_slice();
                    let n = fv.len();
                    if n >= 3 {
                        let v0 = self.verts[fv[0]];
                        let mut fan_n = Vec3::ZERO;
                        let mut area2_abs = 0.0f64;
                        for k in 1..(n - 1) {
                            let c = (self.verts[fv[k]] - v0).cross(self.verts[fv[k + 1]] - v0);
                            fan_n += c;
                            area2_abs += c.len();
                        }
                        let fn_len2 = fan_n.len_sq();
                        let planar_ok = if fn_len2 > 1e-24 {
                            let n_hat = fan_n / fn_len2.sqrt();
                            let mut max_dev = 0.0f64;
                            for &vi in &fv[1..] {
                                max_dev = max_dev.max((self.verts[vi] - v0).dot(n_hat).abs());
                            }
                            if max_dev <= 1e-7 {
                                vol6 += (v0 - origin).dot(fan_n);
                                err6 += area2_abs * max_dev * 2.0;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !planar_ok {
                            for [a, b, c] in self.triangulate_face(fi) {
                                let va = self.verts[a] - origin;
                                let vb = self.verts[b] - origin;
                                let vc = self.verts[c] - origin;
                                vol6 += va.dot(vb.cross(vc));
                            }
                        }
                    }
                }
            }
        }
        let neg = if vol6.is_finite() && err6.is_finite() && vol6.abs() > err6 * 1.0001 + 1e-9 {
            vol6 < 0.0
        } else {
            self.signed_volume() < 0.0
        };
        if neg {
            self.flip_winding();
            true
        } else {
            false
        }
    }

    /// Weld vertices within `tol` using a deterministic X-sorted sweep with a lazy Y/Z index,
    /// drop degenerate faces, and compact vertices.
    pub fn weld_and_clean(&mut self, tol: f64) {
        let nv = self.verts.len();
        if nv == 0 {
            return;
        }
        let WeldRemap {
            verts: new_verts,
            remap,
            ..
        } = weld_remap(&self.verts, tol);
        self.verts = new_verts;
        self.faces.retain_mut(|f| {
            let n = f.verts.len();
            if n == 3 {
                let a = remap[f.verts[0]];
                let b = remap[f.verts[1]];
                let c = remap[f.verts[2]];
                if a == b || b == c || c == a {
                    return false;
                }
                f.verts[0] = a;
                f.verts[1] = b;
                f.verts[2] = c;
                let v0 = self.verts[a];
                return (self.verts[b] - v0).cross(self.verts[c] - v0).len_sq() > 1e-24;
            }
            if n < 3 {
                return false;
            }
            // Most faces survive welding unchanged apart from the vertex indices.
            // Write a compact prefix, moving attributes only when a corner was skipped.
            let mut kept = 0;
            for i in 0..n {
                let vi = remap[f.verts[i]];
                if kept > 0 && f.verts[kept - 1] == vi {
                    continue;
                }
                f.verts[kept] = vi;
                if kept != i {
                    if f.uvs.len() == n {
                        f.uvs[kept] = f.uvs[i];
                    }
                    if f.colors.len() == n {
                        f.colors[kept] = f.colors[i];
                    }
                }
                kept += 1;
            }
            if kept > 1 && f.verts[0] == f.verts[kept - 1] {
                kept -= 1;
            }
            if kept < 3 {
                return false;
            }
            if kept != n {
                f.verts.truncate(kept);
                if f.uvs.len() == n {
                    f.uvs.truncate(kept);
                }
                if f.colors.len() == n {
                    f.colors.truncate(kept);
                }
            }
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..kept - 1 {
                area2 += (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            area2.len_sq() > 1e-24
        });
        self.compact_unused_verts();
    }

    pub fn compact_unused_verts(&mut self) {
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < used.len() {
                    used[vi] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut new_verts = Vec::with_capacity(self.verts.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_verts.len();
                new_verts.push(self.verts[i]);
            }
        }
        self.verts = new_verts;
        for f in &mut self.faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }
    }

    /// Merge another mesh's geometry, materials, and analytic surfaces into self (disjoint append, no boolean).
    pub fn append_mesh(&mut self, other: &PolyMesh) {
        let base_faces = self.faces.len();
        let other_faces = other.faces.len();
        if other_faces > 0 {
            self.placement_count = 1;
            if base_faces == 0 {
                self.smooth_angle_deg = other.smooth_angle_deg;
                self.weighted_normals = other.weighted_normals;
                let other_spans = other.smooth_spans();
                if !other_spans.is_empty() {
                    self.set_smooth_spans(other_spans.to_vec());
                }
            } else {
                let self_has_spans = !self.smooth_spans().is_empty();
                let other_has_spans = !other.smooth_spans().is_empty();
                let diff_policy = !SmoothSpan::same_policy(
                    (self.smooth_angle_deg, self.weighted_normals),
                    (other.smooth_angle_deg, other.weighted_normals),
                );
                if self_has_spans || other_has_spans || diff_policy {
                    let mut spans = if self_has_spans {
                        self.smooth_spans().to_vec()
                    } else {
                        vec![SmoothSpan {
                            face_end: base_faces,
                            smooth_angle_deg: self.smooth_angle_deg,
                            weighted_normals: self.weighted_normals,
                        }]
                    };
                    let push_coalesced = |spans: &mut Vec<SmoothSpan>, span: SmoothSpan| {
                        if let Some(last) = spans.last_mut() {
                            if SmoothSpan::same_policy(
                                (last.smooth_angle_deg, last.weighted_normals),
                                (span.smooth_angle_deg, span.weighted_normals),
                            ) {
                                last.face_end = span.face_end;
                                return;
                            }
                        }
                        spans.push(span);
                    };
                    if other_has_spans {
                        for s in other.smooth_spans() {
                            push_coalesced(
                                &mut spans,
                                SmoothSpan {
                                    face_end: base_faces + s.face_end,
                                    smooth_angle_deg: s.smooth_angle_deg,
                                    weighted_normals: s.weighted_normals,
                                },
                            );
                        }
                    } else {
                        push_coalesced(
                            &mut spans,
                            SmoothSpan {
                                face_end: base_faces + other_faces,
                                smooth_angle_deg: other.smooth_angle_deg,
                                weighted_normals: other.weighted_normals,
                            },
                        );
                    }
                    self.set_smooth_spans(spans);
                }
            }
        }
        let offset = self.verts.len();
        self.verts.extend_from_slice(&other.verts);
        let surf_offset = self.surfaces.len() as u32;
        self.surfaces.extend_from_slice(&other.surfaces);
        let default_other_mat = if other.materials.is_empty()
            && !self.materials.is_empty()
            && !other.faces.is_empty()
        {
            Some(self.add_material(Material::default()))
        } else {
            None
        };
        let mat_remap: Vec<u16> = if other.materials.is_empty() {
            Vec::new()
        } else {
            if self.materials.is_empty() && !self.faces.is_empty() {
                self.materials.push(Material::default());
            }
            other
                .materials
                .iter()
                .map(|m| self.add_material(m.clone()))
                .collect()
        };
        for f in &other.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += offset;
            }
            if !mat_remap.is_empty() {
                nf.mat_id = mat_remap.get(nf.mat_id as usize).copied().unwrap_or(0);
            } else if let Some(def_id) = default_other_mat {
                nf.mat_id = def_id;
            }
            if let Some(sr) = nf.surface {
                nf.surface = Some(SurfaceRef::new(sr.id + surf_offset, sr.same_sense));
            }
            nf.lineage = self.alloc_lineage();
            self.faces.push(nf);
        }
        if self.tangent_mode().is_none() {
            if let Some(tm) = other.tangent_mode() {
                self.set_tangent_mode(Some(tm));
            }
        }
        for anchor in other.decal_anchors() {
            self.add_decal_anchor(anchor.clone());
        }
    }

    /// Keep a nonempty proper subset of whole vertex-connected components selected by `mask`
    /// (`mask.len() == self.verts.len()`), returning `(submesh, source_verts, source_faces)` in
    /// ascending original index order while leaving `self` unchanged (#899).
    ///
    /// Rejects empty or full masks, mixed faces (crossing selected and unselected vertices), and
    /// isolated selected vertices not referenced by any face. Preserves corner UVs, colors,
    /// lineage, materials, analytic surfaces, and per-face smoothing policies.
    pub fn masked_shells(
        &self,
        mask: &[bool],
    ) -> Result<(PolyMesh, Vec<usize>, Vec<usize>), String> {
        if mask.len() != self.verts.len() {
            return Err(format!(
                "masked_shells: mask length ({}) does not match vertex count ({})",
                mask.len(),
                self.verts.len()
            ));
        }
        if self.verts.is_empty() || self.faces.is_empty() {
            return Err("masked_shells: empty mesh".into());
        }
        let selected_count = mask.iter().filter(|&&b| b).count();
        if selected_count == 0 || selected_count == self.verts.len() {
            return Err(
                "masked_shells: mask must select a nonempty proper subset of vertices".into(),
            );
        }

        let mut used_by_face = vec![false; self.verts.len()];
        let mut kept_faces = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let mut any_sel = false;
            let mut any_unsel = false;
            for &vi in &f.verts {
                if vi >= self.verts.len() {
                    return Err(format!("masked_shells: face {fi} references out-of-range vertex {vi}"));
                }
                used_by_face[vi] = true;
                if mask[vi] {
                    any_sel = true;
                } else {
                    any_unsel = true;
                }
            }
            if any_sel && any_unsel {
                return Err(format!(
                    "masked_shells: face {fi} mixes selected and unselected vertices"
                ));
            }
            if any_sel {
                kept_faces.push(fi);
            }
        }
        if kept_faces.is_empty() || kept_faces.len() == self.faces.len() {
            return Err(
                "masked_shells: mask must select a nonempty proper subset of faces".into(),
            );
        }

        let mut kept_verts = Vec::with_capacity(selected_count);
        let mut v_remap = vec![usize::MAX; self.verts.len()];
        for (vi, &sel) in mask.iter().enumerate() {
            if sel {
                if !used_by_face[vi] {
                    return Err(format!(
                        "masked_shells: selected vertex {vi} is isolated (not referenced by any face)"
                    ));
                }
                v_remap[vi] = kept_verts.len();
                kept_verts.push(vi);
            }
        }

        let mut out = PolyMesh::new();
        out.verts = kept_verts.iter().map(|&vi| self.verts[vi]).collect();
        out.materials = self.materials.clone();
        out.surfaces = self.surfaces.clone();
        out.pivot = self.pivot;
        out.next_lineage = self.next_lineage;

        let mut new_spans: Vec<SmoothSpan> = Vec::new();
        for &old_fi in &kept_faces {
            let mut nf = self.faces[old_fi].clone();
            for vi in &mut nf.verts {
                *vi = v_remap[*vi];
            }
            out.faces.push(nf);

            let (ang, wt) = self.face_smooth_policy(old_fi);
            let end = out.faces.len();
            if let Some(last) = new_spans.last_mut() {
                if SmoothSpan::same_policy(
                    (last.smooth_angle_deg, last.weighted_normals),
                    (ang, wt),
                ) {
                    last.face_end = end;
                } else {
                    new_spans.push(SmoothSpan {
                        face_end: end,
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            } else {
                new_spans.push(SmoothSpan {
                    face_end: end,
                    smooth_angle_deg: ang,
                    weighted_normals: wt,
                });
            }
        }

        if let Some(first) = new_spans.first() {
            out.smooth_angle_deg = first.smooth_angle_deg;
            out.weighted_normals = first.weighted_normals;
        }
        if new_spans.len() > 1 {
            out.set_smooth_spans(new_spans);
        }

        Ok((out, kept_verts, kept_faces))
    }

    /// Sample vertex positions resized about a bounds-relative `anchor` (in `[-0.5, 0.5]` for
    /// AABB min..max) by positive `scale` and shifted by `shift` multiples of the original AABB
    /// extents, preserving original vertex order and leaving `self` unchanged (#895).
    pub fn bounds_positions(
        &self,
        anchor: Vec3,
        scale: Vec3,
        shift: Vec3,
    ) -> Result<Vec<Vec3>, String> {
        if self.verts.is_empty() {
            return Err("bounds_positions: empty mesh".into());
        }
        if !anchor.is_finite() || !scale.is_finite() || !shift.is_finite() {
            return Err("bounds_positions: anchor, scale, and shift must be finite".into());
        }
        if scale.x <= 0.0 || scale.y <= 0.0 || scale.z <= 0.0 {
            return Err("bounds_positions: scale components must be positive".into());
        }
        let bb = self.aabb();
        let ext = bb.size();
        let center = bb.center();
        let pivot = Vec3::new(
            center.x + anchor.x * ext.x,
            center.y + anchor.y * ext.y,
            center.z + anchor.z * ext.z,
        );
        let delta = Vec3::new(shift.x * ext.x, shift.y * ext.y, shift.z * ext.z);
        Ok(self
            .verts
            .iter()
            .map(|&p| {
                Vec3::new(
                    pivot.x + (p.x - pivot.x) * scale.x + delta.x,
                    pivot.y + (p.y - pivot.y) * scale.y + delta.y,
                    pivot.z + (p.z - pivot.z) * scale.z + delta.z,
                )
            })
            .collect())
    }

    /// Compute one unit area-weighted vertex normal per vertex using original polygon areas
    /// (neutral face-area weighting from Blender `MOD_weighted_normal.cc`, GPL-2.0-or-later) (#892).
    ///
    /// Rejects isolated vertices or vertices whose accumulated weighted normal has magnitude `<= 1e-6`.
    pub fn area_weighted_vertex_normals(&self) -> Result<Vec<Vec3>, String> {
        if self.verts.is_empty() || self.faces.is_empty() {
            return Err("area_weighted_vertex_normals: empty mesh".into());
        }
        let mut acc = vec![Vec3::ZERO; self.verts.len()];
        for (fi, f) in self.faces.iter().enumerate() {
            let n = self.face_normal(fi);
            let area = self.face_area(fi);
            if n.len_sq() <= 1e-24 || !area.is_finite() || area <= 0.0 {
                continue;
            }
            let w = n.normalized() * area;
            for (ci, &vi) in f.verts.iter().enumerate() {
                if vi < acc.len() && !f.verts[..ci].contains(&vi) {
                    acc[vi] += w;
                }
            }
        }
        let mut out = Vec::with_capacity(self.verts.len());
        for (vi, sum) in acc.into_iter().enumerate() {
            let len = sum.len();
            if !len.is_finite() || len <= 1e-6 {
                return Err(format!(
                    "area_weighted_vertex_normals: degenerate or isolated vertex {vi} (weight={len})"
                ));
            }
            out.push(sum / len);
        }
        Ok(out)
    }

    /// Compute one unit radial ellipsoid vertex normal per vertex about `center` using the mesh
    /// AABB extents as ellipsoid axes (Blender `MOD_normal_edit.cc`, GPL-2.0-or-later) (#892).
    ///
    /// Rejects non-finite `center`, degenerate AABB extents (`< 1e-6`), or vertices whose
    /// ellipsoid gradient has magnitude `< 1e-9` (e.g. coincident with `center`).
    pub fn radial_vertex_normals(&self, center: Vec3) -> Result<Vec<Vec3>, String> {
        if self.verts.is_empty() {
            return Err("radial_vertex_normals: empty mesh".into());
        }
        if !center.is_finite() {
            return Err("radial_vertex_normals: center must be finite".into());
        }
        let ext = self.aabb().size();
        if !ext.is_finite() || ext.x < 1e-6 || ext.y < 1e-6 || ext.z < 1e-6 {
            return Err(format!(
                "radial_vertex_normals: degenerate AABB extents ({}, {}, {})",
                ext.x, ext.y, ext.z
            ));
        }
        let inv_sq = Vec3::new(
            1.0 / (ext.x * ext.x),
            1.0 / (ext.y * ext.y),
            1.0 / (ext.z * ext.z),
        );
        let mut out = Vec::with_capacity(self.verts.len());
        for (vi, &p) in self.verts.iter().enumerate() {
            let d = p - center;
            let grad = Vec3::new(d.x * inv_sq.x, d.y * inv_sq.y, d.z * inv_sq.z);
            let len = grad.len();
            if !len.is_finite() || len < 1e-9 {
                return Err(format!(
                    "radial_vertex_normals: vertex {vi} coincides with radial center"
                ));
            }
            out.push(grad / len);
        }
        Ok(out)
    }

    /// Sample an existing face-incident directed edge `[a, b]` at uniform stations for a
    /// constant-radius skin sweep (#891).
    ///
    /// Follows Blender `MOD_skin.cc` (`calc_edge_subdivisions`, GPL-2.0-or-later): counts full
    /// diameters `floor(len_f32 / (2 * radius_f32))` capped at `128` interior stations and
    /// interpolates in double precision from `verts[a]` to `verts[b]`. Rejects non-adjacent
    /// diagonals, loose/out-of-range vertices, zero-length edges, and non-positive/non-finite radii.
    pub fn skin_link_path(&self, edge: [usize; 2], radius: f64) -> Result<Vec<Vec3>, String> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err("skin_link_path: radius must be finite and positive".into());
        }
        let [a, b] = edge;
        if a >= self.verts.len() || b >= self.verts.len() || a == b {
            return Err(format!(
                "skin_link_path: invalid edge [{a}, {b}] for mesh with {} vertices",
                self.verts.len()
            ));
        }
        let is_face_edge = self.faces.iter().any(|f| {
            let n = f.verts.len();
            (0..n).any(|i| {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                (u == a && v == b) || (u == b && v == a)
            })
        });
        if !is_face_edge {
            return Err(format!(
                "skin_link_path: [{a}, {b}] is not an edge of any face"
            ));
        }
        let p0 = self.verts[a];
        let p1 = self.verts[b];
        let delta = p1 - p0;
        let len = delta.len();
        if !len.is_finite() || len <= 1e-12 {
            return Err("skin_link_path: degenerate zero-length edge".into());
        }
        let interior = ((len as f32 / (2.0_f32 * radius as f32)).floor().max(0.0) as usize).min(128);
        let steps = interior + 1;
        let mut path = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            if i == 0 {
                path.push(p0);
            } else if i == steps {
                path.push(p1);
            } else {
                path.push(p0 + delta * (i as f64 / steps as f64));
            }
        }
        Ok(path)
    }

    /// Compute an affine `(scale_x, yaw_deg, translation)` transform fitting this mesh's X extent
    /// to a horizontal 3D segment `(a, b)` at constant Z while preserving vertex/face indices (#890).
    ///
    /// Applying `m.scale(Vec3::new(k, 1.0, 1.0))`, `m.rotate_deg(0.0, 0.0, yaw)`, and
    /// `m.translate(t)` maps the mesh's `min_x` plane to `a` and `max_x` plane to `b`, preserving
    /// any cross-section offset from the local X axis (following Blender `curve_deform.cc`,
    /// GPL-2.0-or-later). Rejects empty/zero-X meshes, zero-length, and non-horizontal segments.
    pub fn x_segment_transform(&self, a: Vec3, b: Vec3) -> Result<(f64, f64, Vec3), String> {
        if self.verts.is_empty() {
            return Err("x_segment_transform: empty mesh".into());
        }
        if !a.is_finite() || !b.is_finite() {
            return Err("x_segment_transform: segment endpoints must be finite".into());
        }
        let d = b - a;
        if d.z.abs() > 1e-9 {
            return Err(format!(
                "x_segment_transform: segment must be horizontal (dz={})",
                d.z
            ));
        }
        let seg_len = d.x.hypot(d.y);
        if !seg_len.is_finite() || seg_len <= 1e-12 {
            return Err("x_segment_transform: zero-length segment".into());
        }
        let bb = self.aabb();
        let dx = bb.max.x - bb.min.x;
        if !dx.is_finite() || dx <= 1e-12 {
            return Err("x_segment_transform: mesh has zero X extent".into());
        }
        let k = seg_len / dx;
        let yaw_rad = d.y.atan2(d.x);
        let yaw_deg = yaw_rad.to_degrees();
        let (sin_y, cos_y) = yaw_rad.sin_cos();
        let x0 = k * bb.min.x;
        let t = Vec3::new(a.x - x0 * cos_y, a.y - x0 * sin_y, a.z);
        Ok((k, yaw_deg, t))
    }

    pub(crate) fn clear_certs(&mut self) {
        self.si_cert = None;
        self.manifold_cert = None;
    }

    /// Record an author-declared lint intent (`"seated"`, `"reveal"`, `"display"`, or `"sheet"`)
    /// so `Scene::lint` reports matching findings as `Info` while keeping `clean == true` (#458, #396).
    pub fn add_intent(&mut self, intent: &str) -> Result<(), String> {
        let norm = intent.trim().to_ascii_lowercase();
        match norm.as_str() {
            "seated" | "reveal" | "display" | "sheet" => {
                self.intents.insert(norm);
                Ok(())
            }
            _ => Err(format!(
                "intent: unknown intent '{intent}' (accepted: seated, reveal, display, sheet)"
            )),
        }
    }

    /// Simultaneous one-step uniform Laplacian position update for `selected` vertices (#854).
    ///
    /// Each distinct edge neighbor contributes once (including unselected neighbors). Output
    /// positions follow the order of `selected` and leave `self` unchanged. Rejects duplicate
    /// indices, out-of-range indices, and non-finite `factor` or coordinates.
    pub fn smoothed_positions(&self, selected: &[usize], factor: f64) -> Result<Vec<Vec3>, String> {
        if !factor.is_finite() {
            return Err("smoothed_positions: factor must be finite".into());
        }
        let nv = self.verts.len();
        let mut seen = vec![false; nv];
        for &vi in selected {
            if vi >= nv {
                return Err(format!(
                    "smoothed_positions: vertex index {vi} out of range (verts={nv})"
                ));
            }
            if seen[vi] {
                return Err(format!(
                    "smoothed_positions: duplicate vertex index {vi} in selection"
                ));
            }
            seen[vi] = true;
        }
        for (vi, p) in self.verts.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!(
                    "smoothed_positions: vertex {vi} has non-finite position"
                ));
            }
        }
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for f in &self.faces {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u == v || u >= nv || v >= nv {
                    continue;
                }
                if seen[u] {
                    nbrs[u].push(v);
                }
                if seen[v] {
                    nbrs[v].push(u);
                }
            }
        }
        let mut out = Vec::with_capacity(selected.len());
        for &vi in selected {
            let list = &mut nbrs[vi];
            list.sort_unstable();
            list.dedup();
            if list.is_empty() {
                out.push(self.verts[vi]);
            } else {
                let mut sum = Vec3::ZERO;
                for &nb in list.iter() {
                    sum += self.verts[nb];
                }
                let mean = sum / (list.len() as f64);
                out.push(self.verts[vi].lerp(mean, factor));
            }
        }
        Ok(out)
    }

    /// Selection-scoped distance weld returning `(welded_mesh, old_to_new_vertex_map)` (#861).
    ///
    /// Only vertices listed in `selected` are candidates for merging within `tol`. Within each
    /// merged cluster, the lowest original vertex index is kept as the representative position;
    /// any cluster member whose distance to that representative exceeds `tol` returns an error.
    /// Every face and directed corner is preserved (rejecting any weld that collapses a face).
    /// Analytic surface references are cleared on faces whose corners move.
    pub fn weld_selected(
        &self,
        selected: &[usize],
        tol: f64,
    ) -> Result<(PolyMesh, Vec<usize>), String> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(format!(
                "weld_selected: tolerance must be finite and non-negative (got {tol})"
            ));
        }
        let nv = self.verts.len();
        for (vi, p) in self.verts.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!("weld_selected: vertex {vi} has non-finite position"));
            }
        }
        let mut sel_flag = vec![false; nv];
        for &vi in selected {
            if vi >= nv {
                return Err(format!(
                    "weld_selected: vertex index {vi} out of range (verts={nv})"
                ));
            }
            sel_flag[vi] = true;
        }
        let sel_indices: Vec<usize> = (0..nv).filter(|&i| sel_flag[i]).collect();

        // Cluster only selected vertices using the sorted weld sweep, then keep the lowest
        // original index per cluster and verify all displacements stay within `tol`.
        let mut raw_target: Vec<usize> = (0..nv).collect();
        if !sel_indices.is_empty() {
            let sel_pos: Vec<Vec3> = sel_indices.iter().map(|&i| self.verts[i]).collect();
            let wr = weld_remap(&sel_pos, tol);
            let mut cluster_min: Vec<usize> = vec![usize::MAX; wr.verts.len()];
            for (local_i, &orig_v) in sel_indices.iter().enumerate() {
                let cid = wr.remap[local_i];
                cluster_min[cid] = cluster_min[cid].min(orig_v);
            }
            let tol_sq = tol * tol;
            for (local_i, &orig_v) in sel_indices.iter().enumerate() {
                let rep = cluster_min[wr.remap[local_i]];
                if (self.verts[orig_v] - self.verts[rep]).len_sq() > tol_sq + 1e-24 {
                    return Err(format!(
                        "weld_selected: vertex {orig_v} exceeds tolerance {tol} from cluster representative {rep}"
                    ));
                }
                raw_target[orig_v] = rep;
            }
        }

        // Compact surviving vertex indices in ascending original order.
        let mut new_verts = Vec::with_capacity(nv);
        let mut rep_to_new = vec![usize::MAX; nv];
        for vi in 0..nv {
            if raw_target[vi] == vi {
                rep_to_new[vi] = new_verts.len();
                new_verts.push(self.verts[vi]);
            }
        }
        let map: Vec<usize> = (0..nv).map(|vi| rep_to_new[raw_target[vi]]).collect();

        let mut out = self.clone();
        out.verts = new_verts;
        for (fi, f) in out.faces.iter_mut().enumerate() {
            let mut moved = false;
            for v_slot in &mut f.verts {
                let old_v = *v_slot;
                let new_v = map[old_v];
                if out.verts[new_v] != self.verts[old_v] {
                    moved = true;
                }
                *v_slot = new_v;
            }
            if f.verts.len() < 3 {
                return Err(format!("weld_selected: face {fi} collapsed below 3 corners"));
            }
            for i in 0..f.verts.len() {
                if f.verts[i + 1..].contains(&f.verts[i]) {
                    return Err(format!(
                        "weld_selected: face {fi} collapsed with repeated vertex {}",
                        f.verts[i]
                    ));
                }
            }
            if moved {
                f.surface = None;
            }
        }
        out.clear_certs();
        Ok((out, map))
    }

    /// Snap uniquely paired opposite selected vertices to plane symmetry across `axis` (#862).
    ///
    /// Follows Blender's `mesh_symmetry_snap_exec` (GPL-2.0-or-later) interpolation convention:
    /// `factor = 0.0` keeps the negative side, `factor = 1.0` keeps the positive side, and
    /// `factor = 0.5` averages both sides. Output follows `selected` order and leaves `self`
    /// unchanged. Every selected vertex must match a unique opposite-side partner in the full
    /// mesh within absolute distance `threshold`, and that partner must also be selected.
    pub fn symmetric_positions(
        &self,
        selected: &[usize],
        axis: char,
        threshold: f64,
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        let axis_idx = match axis {
            'x' | 'X' => 0usize,
            'y' | 'Y' => 1usize,
            'z' | 'Z' => 2usize,
            _ => {
                return Err(format!(
                    "symmetric_positions: invalid axis '{axis}' (expected X, Y, or Z)"
                ));
            }
        };
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(format!(
                "symmetric_positions: threshold must be finite and non-negative (got {threshold})"
            ));
        }
        if !factor.is_finite() {
            return Err("symmetric_positions: factor must be finite".into());
        }
        let nv = self.verts.len();
        for (vi, p) in self.verts.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!(
                    "symmetric_positions: vertex {vi} has non-finite position"
                ));
            }
        }
        let mut is_selected = vec![false; nv];
        for &vi in selected {
            if vi >= nv {
                return Err(format!(
                    "symmetric_positions: vertex index {vi} out of range (verts={nv})"
                ));
            }
            if is_selected[vi] {
                return Err(format!(
                    "symmetric_positions: duplicate vertex index {vi} in selection"
                ));
            }
            is_selected[vi] = true;
        }

        let reflect = |p: Vec3| -> Vec3 {
            match axis_idx {
                0 => Vec3::new(-p.x, p.y, p.z),
                1 => Vec3::new(p.x, -p.y, p.z),
                _ => Vec3::new(p.x, p.y, -p.z),
            }
        };
        let coord = |p: Vec3| -> f64 {
            match axis_idx {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            }
        };

        // Find unique symmetric partner in the full mesh for every selected vertex.
        let mut partner: HashMap<usize, usize> = HashMap::with_capacity(selected.len());
        for &vi in selected {
            let mirrored = reflect(self.verts[vi]);
            let mut found = None;
            for (vj, &q) in self.verts.iter().enumerate() {
                if vj == vi {
                    continue;
                }
                if (q - mirrored).len() <= threshold {
                    if found.is_some() {
                        return Err(format!(
                            "symmetric_positions: vertex {vi} has ambiguous mirror neighbors within {threshold}"
                        ));
                    }
                    found = Some(vj);
                }
            }
            let Some(vj) = found else {
                return Err(format!(
                    "symmetric_positions: vertex {vi} has no mirror partner within {threshold}"
                ));
            };
            if !is_selected[vj] {
                return Err(format!(
                    "symmetric_positions: mirror partner {vj} of vertex {vi} is not selected"
                ));
            }
            let ci = coord(self.verts[vi]);
            let cj = coord(self.verts[vj]);
            if ci * cj >= 0.0 {
                return Err(format!(
                    "symmetric_positions: paired vertices ({vi}, {vj}) do not lie on opposite sides of axis '{axis}'"
                ));
            }
            partner.insert(vi, vj);
        }
        // Ensure mutual pairing (bijection).
        for (&vi, &vj) in &partner {
            if partner.get(&vj) != Some(&vi) {
                return Err(format!(
                    "symmetric_positions: asymmetric partner mapping between {vi} and {vj}"
                ));
            }
        }

        let mut out = Vec::with_capacity(selected.len());
        for &vi in selected {
            let vj = partner[&vi];
            let pi = self.verts[vi];
            let pj = self.verts[vj];
            let snapped = if coord(pi) > 0.0 {
                reflect(pj).lerp(pi, factor)
            } else {
                pi.lerp(reflect(pj), factor)
            };
            out.push(snapped);
        }
        Ok(out)
    }

    /// Project corners of one warped polygon (`>= 4` corners) toward its original Newell plane
    /// anchored at its edge-length-weighted center, scaled by `factor` (#863).
    ///
    /// Follows Blender's single-face planar projection (`BMO_planar_faces_exec` /
    /// `BM_face_calc_center_median_weighted`, GPL-2.0-or-later). Corners within `1e-5` units of
    /// the plane remain unchanged. Returns positions in face loop order and leaves `self` intact.
    pub fn planar_face_positions(
        &self,
        face_idx: usize,
        factor: f64,
    ) -> Result<Vec<Vec3>, String> {
        if !factor.is_finite() {
            return Err("planar_face_positions: factor must be finite".into());
        }
        let Some(f) = self.faces.get(face_idx) else {
            return Err(format!(
                "planar_face_positions: face index {face_idx} out of range (faces={})",
                self.faces.len()
            ));
        };
        let n = f.verts.len();
        if n < 4 {
            return Err(format!(
                "planar_face_positions: face {face_idx} has {n} corners (requires >= 4)"
            ));
        }
        for &vi in &f.verts {
            if vi >= self.verts.len() || !self.verts[vi].is_finite() {
                return Err(format!(
                    "planar_face_positions: invalid vertex {vi} on face {face_idx}"
                ));
            }
        }
        let normal = self.face_normal(face_idx);
        let n_len = normal.len();
        if !n_len.is_finite() || n_len <= 1e-12 {
            return Err(format!(
                "planar_face_positions: face {face_idx} has degenerate normal"
            ));
        }
        let unit_n = normal / n_len;

        // Edge-length-weighted median center.
        let mut center_sum = Vec3::ZERO;
        let mut weight_sum = 0.0f64;
        for i in 0..n {
            let p_prev = self.verts[f.verts[(i + n - 1) % n]];
            let p_curr = self.verts[f.verts[i]];
            let p_next = self.verts[f.verts[(i + 1) % n]];
            let w = (p_curr - p_prev).len() + (p_next - p_curr).len();
            center_sum += p_curr * w;
            weight_sum += w;
        }
        if !weight_sum.is_finite() || weight_sum <= 1e-12 {
            return Err(format!(
                "planar_face_positions: face {face_idx} has zero perimeter"
            ));
        }
        let center = center_sum / weight_sum;

        let mut out = Vec::with_capacity(n);
        for &vi in &f.verts {
            let p = self.verts[vi];
            let dist = (p - center).dot(unit_n);
            if dist.abs() <= 1e-5 {
                out.push(p);
            } else {
                out.push(p - unit_n * (dist * factor));
            }
        }
        Ok(out)
    }

    /// Unfold per-corner UVs onto an extrusion `wall_face` across its shared edge with `cap_face`
    /// using `cap_uvs` (#864).
    ///
    /// Returns four UV pairs in `wall_face` corner order, reusing both shared-edge cap UVs exactly
    /// and unfolding the opposite wall vertices outward from the cap chart at the shared edge's
    /// isotropic UV-to-3D scale. Rejects incomplete, constant, or collinear cap charts, non-quad
    /// walls, non-convex/non-planar caps, and face pairs without a unique opposite shared edge.
    pub fn extrusion_wall_uvs(
        &self,
        cap_face: usize,
        wall_face: usize,
        cap_uvs: &[[f32; 2]],
    ) -> Result<[[f32; 2]; 4], String> {
        let Some(cap) = self.faces.get(cap_face) else {
            return Err(format!("extrusion_wall_uvs: cap face {cap_face} out of range"));
        };
        let Some(wall) = self.faces.get(wall_face) else {
            return Err(format!("extrusion_wall_uvs: wall face {wall_face} out of range"));
        };
        if cap_face == wall_face {
            return Err("extrusion_wall_uvs: cap and wall must be distinct faces".into());
        }
        let nc = cap.verts.len();
        if nc < 3 {
            return Err("extrusion_wall_uvs: cap face has fewer than 3 corners".into());
        }
        if wall.verts.len() != 4 {
            return Err(format!(
                "extrusion_wall_uvs: wall face must be a quad (got {} corners)",
                wall.verts.len()
            ));
        }
        if cap_uvs.len() != nc {
            return Err(format!(
                "extrusion_wall_uvs: expected {nc} cap UVs, got {}",
                cap_uvs.len()
            ));
        }
        for (i, &[u, v]) in cap_uvs.iter().enumerate() {
            if !u.is_finite() || !v.is_finite() {
                return Err(format!("extrusion_wall_uvs: non-finite cap UV at corner {i}"));
            }
        }
        // Validate cap UV chart has non-zero 2D signed area (rejects constant or collinear charts).
        let mut uv_area2 = 0.0f64;
        for i in 0..nc {
            let [u0, v0] = cap_uvs[i];
            let [u1, v1] = cap_uvs[(i + 1) % nc];
            uv_area2 += f64::from(u0) * f64::from(v1) - f64::from(v0) * f64::from(u1);
        }
        if !uv_area2.is_finite() || uv_area2.abs() <= 1e-10 {
            return Err("extrusion_wall_uvs: cap UV chart is degenerate or collinear".into());
        }

        // Validate cap is convex and planar in 3D.
        let cap_n = self.face_normal(cap_face);
        let cap_nl = cap_n.len();
        if !cap_nl.is_finite() || cap_nl <= 1e-12 {
            return Err("extrusion_wall_uvs: cap face has degenerate normal".into());
        }
        let cap_unit_n = cap_n / cap_nl;
        let cap_c = self.face_centroid(cap_face);
        let plane_tol = 1e-4 * self.aabb().size().len().max(1.0);
        for i in 0..nc {
            let p0 = self.verts[cap.verts[i]];
            let p1 = self.verts[cap.verts[(i + 1) % nc]];
            let p2 = self.verts[cap.verts[(i + 2) % nc]];
            if (p0 - cap_c).dot(cap_unit_n).abs() > plane_tol {
                return Err("extrusion_wall_uvs: cap face is not planar".into());
            }
            if (p1 - p0).cross(p2 - p1).dot(cap_unit_n) <= -1e-9 {
                return Err("extrusion_wall_uvs: cap face is not convex".into());
            }
        }

        // Locate the unique opposite shared edge: cap has `a -> b`, wall has `b -> a`.
        let mut shared: Option<(usize, usize)> = None;
        for ci in 0..nc {
            let a = cap.verts[ci];
            let b = cap.verts[(ci + 1) % nc];
            for wi in 0..4 {
                if wall.verts[wi] == b && wall.verts[(wi + 1) % 4] == a {
                    if shared.is_some() {
                        return Err(
                            "extrusion_wall_uvs: cap and wall share multiple opposite edges".into(),
                        );
                    }
                    shared = Some((ci, wi));
                }
            }
        }
        let Some((ci, wi)) = shared else {
            return Err(
                "extrusion_wall_uvs: wall face does not share an opposite edge with cap face"
                    .into(),
            );
        };

        let ci_next = (ci + 1) % nc;
        let va = cap.verts[ci];
        let vb = cap.verts[ci_next];
        let vc = wall.verts[(wi + 2) % 4]; // adjacent to va
        let vd = wall.verts[(wi + 3) % 4]; // adjacent to vb
        if vc == va || vc == vb || vd == va || vd == vb || vc == vd {
            return Err("extrusion_wall_uvs: wall quad has repeated vertices".into());
        }

        let pa = self.verts[va];
        let pb = self.verts[vb];
        let pc = self.verts[vc];
        let pd = self.verts[vd];

        let e3 = pb - pa;
        let len_3d = e3.len();
        if !len_3d.is_finite() || len_3d <= 1e-12 {
            return Err("extrusion_wall_uvs: shared edge has zero 3D length".into());
        }
        let t_dir = e3 / len_3d;

        let uv_a = cap_uvs[ci];
        let uv_b = cap_uvs[ci_next];
        let du = f64::from(uv_b[0]) - f64::from(uv_a[0]);
        let dv = f64::from(uv_b[1]) - f64::from(uv_a[1]);
        let len_uv = du.hypot(dv);
        if !len_uv.is_finite() || len_uv <= 1e-12 {
            return Err("extrusion_wall_uvs: shared edge has zero UV length".into());
        }
        let scale = len_uv / len_3d;
        // Outward perpendicular in UV space: right of `a -> b` when cap chart is CCW (`uv_area2 > 0`),
        // left when cap chart is CW (`uv_area2 < 0`).
        let (out_u, out_v) = if uv_area2 > 0.0 {
            (dv / len_uv, -du / len_uv)
        } else {
            (-dv / len_uv, du / len_uv)
        };
        let (tan_u, tan_v) = (du / len_uv, dv / len_uv);

        let dc = pc - pa;
        let tc = dc.dot(t_dir);
        let perp_c = dc - t_dir * tc;
        let hc = perp_c.len();

        let dd = pd - pb;
        let td = dd.dot(t_dir);
        let perp_d = dd - t_dir * td;
        let hd = perp_d.len();

        if hc <= 1e-12 || hd <= 1e-12 || perp_c.dot(perp_d) <= 0.0 {
            return Err("extrusion_wall_uvs: degenerate or folded wall quad".into());
        }

        let uv_c = [
            (f64::from(uv_a[0]) + tan_u * (tc * scale) + out_u * (hc * scale)) as f32,
            (f64::from(uv_a[1]) + tan_v * (tc * scale) + out_v * (hc * scale)) as f32,
        ];
        let uv_d = [
            (f64::from(uv_b[0]) + tan_u * (td * scale) + out_u * (hd * scale)) as f32,
            (f64::from(uv_b[1]) + tan_v * (td * scale) + out_v * (hd * scale)) as f32,
        ];

        let mut out = [[0.0f32; 2]; 4];
        out[wi] = uv_b;
        out[(wi + 1) % 4] = uv_a;
        out[(wi + 2) % 4] = uv_c;
        out[(wi + 3) % 4] = uv_d;
        Ok(out)
    }

    /// Dissolve one short collinear edge `[a, b]` on a closed oriented solid where exactly one
    /// endpoint is a valence-2 interior point on a shared straight span, returning `(mesh, map)` (#871).
    ///
    /// The short edge length must be strictly below `threshold` and its collinear neighbor edge
    /// strictly above `threshold`. Both incident faces survive with their own corner layers; any
    /// UV or color at the removed corner that deviates from linear interpolation between its
    /// span endpoints is rejected.
    pub fn dissolve_short_edge(
        &self,
        edge: [usize; 2],
        threshold: f64,
    ) -> Result<(PolyMesh, Vec<usize>), String> {
        if !threshold.is_finite() || threshold <= 0.0 {
            return Err(format!(
                "dissolve_short_edge: threshold must be finite and positive (got {threshold})"
            ));
        }
        let nv = self.verts.len();
        let [u, v] = edge;
        if u == v || u >= nv || v >= nv {
            return Err(format!("dissolve_short_edge: invalid edge [{u}, {v}]"));
        }
        let inv = crate::invariants::MeshInvariants::compute(self);
        if !inv.watertight
            || !inv.consistent_winding
            || inv.boundary_edges > 0
            || inv.non_manifold_edges > 0
            || inv.non_manifold_verts > 0
        {
            return Err("dissolve_short_edge: input must be a closed oriented solid".into());
        }
        for (fi, f) in self.faces.iter().enumerate() {
            if !f.uvs.is_empty() && f.uvs.len() != f.verts.len() {
                return Err(format!(
                    "dissolve_short_edge: incomplete UV layer on face {fi}"
                ));
            }
            if !f.colors.is_empty() && f.colors.len() != f.verts.len() {
                return Err(format!(
                    "dissolve_short_edge: incomplete color layer on face {fi}"
                ));
            }
        }

        let short_len = (self.verts[u] - self.verts[v]).len();
        if !short_len.is_finite() || short_len >= threshold {
            return Err(format!(
                "dissolve_short_edge: edge length ({short_len}) is not below threshold ({threshold})"
            ));
        }

        let adj = self.build_adjacency();
        let Some(inc_faces) = adj.edge_faces.get(&edge_key(u, v)) else {
            return Err(format!(
                "dissolve_short_edge: edge [{u}, {v}] does not exist on mesh"
            ));
        };
        if inc_faces.len() != 2 {
            return Err("dissolve_short_edge: edge must have exactly 2 incident faces".into());
        }
        let f1 = inc_faces[0];
        let f2 = inc_faces[1];
        if self.faces[f1].verts.len() < 4 || self.faces[f2].verts.len() < 4 {
            return Err(
                "dissolve_short_edge: both incident polygons must have at least 4 corners".into(),
            );
        }

        // Count total face incidences and distinct edge neighbors for each endpoint.
        let endpoint_candidate = |rm: usize, keep: usize| -> Option<(usize, f64)> {
            let mut face_count = 0usize;
            let mut nbrs: Vec<usize> = Vec::new();
            for f in &self.faces {
                if let Some(pos) = f.verts.iter().position(|&x| x == rm) {
                    face_count += 1;
                    let n = f.verts.len();
                    nbrs.push(f.verts[(pos + n - 1) % n]);
                    nbrs.push(f.verts[(pos + 1) % n]);
                }
            }
            if face_count != 2 {
                return None;
            }
            nbrs.sort_unstable();
            nbrs.dedup();
            if nbrs.len() != 2 {
                return None;
            }
            let other = if nbrs[0] == keep {
                nbrs[1]
            } else if nbrs[1] == keep {
                nbrs[0]
            } else {
                return None;
            };
            // Verify {rm, other} is shared by the exact same two faces f1 and f2.
            let inc_other = adj.edge_faces.get(&edge_key(rm, other))?;
            if inc_other.len() != 2
                || !((inc_other[0] == f1 && inc_other[1] == f2)
                    || (inc_other[0] == f2 && inc_other[1] == f1))
            {
                return None;
            }
            // Verify rm lies strictly inside the straight collinear span (keep, other),
            // and the neighbor segment (rm, other) is strictly above `threshold`.
            let p_keep = self.verts[keep];
            let p_rm = self.verts[rm];
            let p_other = self.verts[other];
            let span = p_other - p_keep;
            let span_len = span.len();
            if span_len <= 1e-12 {
                return None;
            }
            let t = (p_rm - p_keep).dot(span) / (span_len * span_len);
            if t <= 1e-9 || t >= 1.0 - 1e-9 {
                return None;
            }
            let proj = p_keep + span * t;
            if (p_rm - proj).len() > 1e-6 * span_len.max(1.0) {
                return None;
            }
            if (p_other - p_rm).len() <= threshold {
                return None;
            }
            Some((other, t))
        };

        let cand_u = endpoint_candidate(u, v);
        let cand_v = endpoint_candidate(v, u);
        let (rm, keep, other, t) = match (cand_u, cand_v) {
            (Some((o, t)), None) => (u, v, o, t),
            (None, Some((o, t))) => (v, u, o, t),
            (Some(_), Some(_)) => {
                return Err(
                    "dissolve_short_edge: both endpoints lie inside collinear spans (ambiguous)"
                        .into(),
                );
            }
            (None, None) => {
                return Err(
                    "dissolve_short_edge: neither endpoint lies strictly inside a valid collinear span above threshold"
                        .into(),
                );
            }
        };

        // Validate interpolated corner UVs and colors on both incident faces at `rm`.
        for fi in [f1, f2] {
            let f = &self.faces[fi];
            let n = f.verts.len();
            let pos = f
                .verts
                .iter()
                .position(|&x| x == rm)
                .ok_or_else(|| format!("dissolve_short_edge: missing vertex {rm} on face {fi}"))?;
            let prev_i = (pos + n - 1) % n;
            let next_i = (pos + 1) % n;
            let (i_keep, i_other) = if f.verts[prev_i] == keep && f.verts[next_i] == other {
                (prev_i, next_i)
            } else if f.verts[next_i] == keep && f.verts[prev_i] == other {
                (next_i, prev_i)
            } else {
                return Err(format!(
                    "dissolve_short_edge: non-adjacent span neighbors on face {fi}"
                ));
            };
            if !f.uvs.is_empty() {
                let expected_u =
                    f64::from(f.uvs[i_keep][0]) * (1.0 - t) + f64::from(f.uvs[i_other][0]) * t;
                let expected_v =
                    f64::from(f.uvs[i_keep][1]) * (1.0 - t) + f64::from(f.uvs[i_other][1]) * t;
                if (f64::from(f.uvs[pos][0]) - expected_u).abs() > 1e-4
                    || (f64::from(f.uvs[pos][1]) - expected_v).abs() > 1e-4
                {
                    return Err(format!(
                        "dissolve_short_edge: UV at removed corner on face {fi} deviates from span interpolation"
                    ));
                }
            }
            if !f.colors.is_empty() {
                for ch in 0..4 {
                    let expected = f64::from(f.colors[i_keep][ch]) * (1.0 - t)
                        + f64::from(f.colors[i_other][ch]) * t;
                    if (f64::from(f.colors[pos][ch]) - expected).abs() > 1e-4 {
                        return Err(format!(
                            "dissolve_short_edge: color at removed corner on face {fi} deviates from span interpolation"
                        ));
                    }
                }
            }
        }

        // Compact vertices (omitting `rm`, mapping `rm -> map[keep]`).
        let mut new_verts = Vec::with_capacity(nv - 1);
        let mut compact = vec![0usize; nv];
        for (vi, &p) in self.verts.iter().enumerate() {
            if vi == rm {
                continue;
            }
            compact[vi] = new_verts.len();
            new_verts.push(p);
        }
        compact[rm] = compact[keep];

        let mut out = self.clone();
        out.verts = new_verts;
        for (fi, f) in out.faces.iter_mut().enumerate() {
            if fi == f1 || fi == f2 {
                if let Some(pos) = f.verts.iter().position(|&x| x == rm) {
                    f.verts.remove(pos);
                    if !f.uvs.is_empty() {
                        f.uvs.remove(pos);
                    }
                    if !f.colors.is_empty() {
                        f.colors.remove(pos);
                    }
                }
            }
            for v_slot in &mut f.verts {
                *v_slot = compact[*v_slot];
            }
        }
        out.clear_certs();
        Ok((out, compact))
    }

    /// Insert one shared midpoint vertex on each selected edge while retaining all existing
    /// polygons and sampling each face's own UV and color layers independently (#872).
    ///
    /// New vertices are appended after the original vertices in selection order. Rejects open or
    /// non-manifold inputs, incomplete corner layers, non-edge diagonals, duplicate edges
    /// (including reversed duplicates), and midpoints that depart from a face's analytic surface.
    pub fn bisect_edges(&self, edges: &[[usize; 2]]) -> Result<PolyMesh, String> {
        let nv = self.verts.len();
        let inv = crate::invariants::MeshInvariants::compute(self);
        if !inv.watertight
            || !inv.consistent_winding
            || inv.boundary_edges > 0
            || inv.non_manifold_edges > 0
            || inv.non_manifold_verts > 0
        {
            return Err("bisect_edges: input must be a closed oriented solid".into());
        }
        for (fi, f) in self.faces.iter().enumerate() {
            if !f.uvs.is_empty() && f.uvs.len() != f.verts.len() {
                return Err(format!("bisect_edges: incomplete UV layer on face {fi}"));
            }
            if !f.colors.is_empty() && f.colors.len() != f.verts.len() {
                return Err(format!("bisect_edges: incomplete color layer on face {fi}"));
            }
        }
        let adj = self.build_adjacency();
        let surf_tol = 1e-4 * self.aabb().size().len().max(1.0);

        let mut out = self.clone();
        let mut edge_mid: HashMap<(usize, usize), usize> = HashMap::with_capacity(edges.len());
        for &[a, b] in edges {
            if a == b || a >= nv || b >= nv {
                return Err(format!("bisect_edges: invalid edge [{a}, {b}]"));
            }
            let key = edge_key(a, b);
            if edge_mid.contains_key(&key) {
                return Err(format!("bisect_edges: duplicate edge [{a}, {b}]"));
            }
            let Some(inc) = adj.edge_faces.get(&key) else {
                return Err(format!("bisect_edges: [{a}, {b}] is not a mesh edge"));
            };
            let mid = (self.verts[a] + self.verts[b]) * 0.5;
            for &fi in inc {
                if let Some(sr) = self.faces[fi].surface {
                    if let Some(surf) = self.surfaces.get(sr.id as usize) {
                        if surf.signed_distance(mid).abs() > surf_tol {
                            return Err(format!(
                                "bisect_edges: midpoint of [{a}, {b}] leaves analytic surface on face {fi}"
                            ));
                        }
                    }
                }
            }
            let mid_vid = out.add_vert(mid);
            edge_mid.insert(key, mid_vid);
        }

        for f in &mut out.faces {
            let n = f.verts.len();
            let has_uv = !f.uvs.is_empty();
            let has_col = !f.colors.is_empty();
            let mut new_v = SmallVec::with_capacity(n);
            let mut new_uv = Vec::with_capacity(if has_uv { n } else { 0 });
            let mut new_col = Vec::with_capacity(if has_col { n } else { 0 });
            for i in 0..n {
                let j = (i + 1) % n;
                let a = f.verts[i];
                let b = f.verts[j];
                new_v.push(a);
                if has_uv {
                    new_uv.push(f.uvs[i]);
                }
                if has_col {
                    new_col.push(f.colors[i]);
                }
                if let Some(&mid_vid) = edge_mid.get(&edge_key(a, b)) {
                    new_v.push(mid_vid);
                    if has_uv {
                        let ua = f.uvs[i];
                        let ub = f.uvs[j];
                        new_uv.push([
                            ((f64::from(ua[0]) + f64::from(ub[0])) * 0.5) as f32,
                            ((f64::from(ua[1]) + f64::from(ub[1])) * 0.5) as f32,
                        ]);
                    }
                    if has_col {
                        let ca = f.colors[i];
                        let cb = f.colors[j];
                        new_col.push([
                            ((f64::from(ca[0]) + f64::from(cb[0])) * 0.5) as f32,
                            ((f64::from(ca[1]) + f64::from(cb[1])) * 0.5) as f32,
                            ((f64::from(ca[2]) + f64::from(cb[2])) * 0.5) as f32,
                            ((f64::from(ca[3]) + f64::from(cb[3])) * 0.5) as f32,
                        ]);
                    }
                }
            }
            f.verts = new_v;
            if has_uv {
                f.uvs = new_uv;
            }
            if has_col {
                f.colors = new_col;
            }
        }
        out.clear_certs();
        Ok(out)
    }

    /// Compute a read-only topology plan for reversing regular quad subdivision via `iterations`
    /// alternating bipartite four-way fan dissolves while retaining `keep_vert` on every pass (#873).
    ///
    /// Two passes undo one Catmull-Clark refinement step in topology. Input mesh must be a single
    /// closed, consistently oriented, bipartite quad shell where every dissolved vertex has a
    /// regular 4-quad fan. Leaves `self` unchanged.
    pub fn unsubdivide_plan(
        &self,
        keep_vert: usize,
        iterations: usize,
    ) -> Result<UnsubdividePlan, String> {
        if self.faces.is_empty() {
            return Err("unsubdivide_plan: mesh has no faces".into());
        }
        let mut quads: Vec<[usize; 4]> = Vec::with_capacity(self.faces.len());
        for (fi, f) in self.faces.iter().enumerate() {
            if f.verts.len() != 4 {
                return Err(format!(
                    "unsubdivide_plan: face {fi} is not a quad ({} corners)",
                    f.verts.len()
                ));
            }
            let q = [f.verts[0], f.verts[1], f.verts[2], f.verts[3]];
            for i in 0..4 {
                if q[i] >= self.verts.len() {
                    return Err(format!(
                        "unsubdivide_plan: vertex {} out of range on face {fi}",
                        q[i]
                    ));
                }
                if q[i + 1..].contains(&q[i]) {
                    return Err(format!(
                        "unsubdivide_plan: repeated vertex {} on face {fi}",
                        q[i]
                    ));
                }
            }
            quads.push(q);
        }

        let validate_closed_quad_shell = |qs: &[[usize; 4]]| -> Result<Vec<usize>, String> {
            if qs.is_empty() {
                return Err("unsubdivide_plan: quad shell became empty".into());
            }
            let adj = EdgeAdjacency::from_loops(qs.iter().map(|q| q.as_slice()));
            let rep = adj.surface_report()?;
            if rep.boundary_edges > 0
                || rep.inconsistent_edges > 0
                || rep.overused_edges > 0
                || !rep.disconnected_fans.is_empty()
            {
                return Err(format!(
                    "unsubdivide_plan: not a closed oriented manifold quad shell (B={}, IW={}, OV={}, P={})",
                    rep.boundary_edges,
                    rep.inconsistent_edges,
                    rep.overused_edges,
                    rep.disconnected_fans.len()
                ));
            }
            let mut active: Vec<usize> = qs.iter().flat_map(|q| q.iter().copied()).collect();
            active.sort_unstable();
            active.dedup();
            // Verify single connected component via BFS over quad edges.
            let mut nbrs: HashMap<usize, Vec<usize>> = HashMap::with_capacity(active.len());
            for q in qs {
                for i in 0..4 {
                    let a = q[i];
                    let b = q[(i + 1) % 4];
                    nbrs.entry(a).or_default().push(b);
                    nbrs.entry(b).or_default().push(a);
                }
            }
            let mut visited: std::collections::HashSet<usize> =
                std::collections::HashSet::with_capacity(active.len());
            let mut stack = vec![active[0]];
            visited.insert(active[0]);
            while let Some(u) = stack.pop() {
                if let Some(ns) = nbrs.get(&u) {
                    for &w in ns {
                        if visited.insert(w) {
                            stack.push(w);
                        }
                    }
                }
            }
            if visited.len() != active.len() {
                return Err("unsubdivide_plan: input must be a single connected quad shell".into());
            }
            Ok(active)
        };

        let mut active = validate_closed_quad_shell(&quads)?;
        if !active.contains(&keep_vert) {
            return Err(format!(
                "unsubdivide_plan: keep_vert {keep_vert} is not on the quad shell"
            ));
        }

        let mut survivors = Vec::with_capacity(iterations);
        for pass in 0..iterations {
            // 2-color the bipartite quad graph starting from `keep_vert` (color 0 = keep, 1 = remove).
            let mut nbrs: HashMap<usize, Vec<usize>> = HashMap::with_capacity(active.len());
            for q in &quads {
                for i in 0..4 {
                    let a = q[i];
                    let b = q[(i + 1) % 4];
                    nbrs.entry(a).or_default().push(b);
                    nbrs.entry(b).or_default().push(a);
                }
            }
            let mut color: HashMap<usize, u8> = HashMap::with_capacity(active.len());
            let mut queue = std::collections::VecDeque::new();
            color.insert(keep_vert, 0);
            queue.push_back(keep_vert);
            while let Some(u) = queue.pop_front() {
                let c = color[&u];
                if let Some(ns) = nbrs.get(&u) {
                    for &w in ns {
                        if let Some(&wc) = color.get(&w) {
                            if wc == c {
                                return Err(format!(
                                    "unsubdivide_plan: quad shell is not bipartite at pass {pass}"
                                ));
                            }
                        } else {
                            color.insert(w, 1 - c);
                            queue.push_back(w);
                        }
                    }
                }
            }
            if color.len() != active.len() {
                return Err(format!(
                    "unsubdivide_plan: disconnected vertex during coloring at pass {pass}"
                ));
            }

            // For each color-1 vertex `r`, collect `(out_neighbor -> in_neighbor)` transitions from
            // every incident quad `[r, out_v, opp_v, in_v]`.
            let mut transitions: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
            for q in &quads {
                for i in 0..4 {
                    let r = q[i];
                    if color[&r] == 1 {
                        let out_v = q[(i + 1) % 4];
                        let in_v = q[(i + 3) % 4];
                        transitions.entry(r).or_default().push((out_v, in_v));
                    }
                }
            }

            let mut next_quads = Vec::with_capacity(transitions.len());
            for (&r, pairs) in &transitions {
                if pairs.len() != 4 {
                    return Err(format!(
                        "unsubdivide_plan: vertex {r} has valence {} (expected 4) at pass {pass}",
                        pairs.len()
                    ));
                }
                let mut next_map: HashMap<usize, usize> = HashMap::with_capacity(4);
                for &(a, b) in pairs {
                    if a == b || next_map.insert(a, b).is_some() {
                        return Err(format!(
                            "unsubdivide_plan: irregular fan around vertex {r} at pass {pass}"
                        ));
                    }
                }
                // Walk the 4-cycle starting at the smallest surviving neighbor for determinism.
                let start = *next_map.keys().min().ok_or_else(|| {
                    format!("unsubdivide_plan: empty fan around vertex {r} at pass {pass}")
                })?;
                let mut ring = [0usize; 4];
                let mut cur = start;
                for slot in &mut ring {
                    *slot = cur;
                    cur = *next_map.get(&cur).ok_or_else(|| {
                        format!(
                            "unsubdivide_plan: broken fan around vertex {r} at pass {pass}"
                        )
                    })?;
                }
                if cur != start {
                    return Err(format!(
                        "unsubdivide_plan: fan around vertex {r} does not form a 4-cycle at pass {pass}"
                    ));
                }
                for i in 0..4 {
                    if ring[i + 1..].contains(&ring[i]) {
                        return Err(format!(
                            "unsubdivide_plan: collapsed quad around vertex {r} at pass {pass}"
                        ));
                    }
                }
                next_quads.push(ring);
            }

            let mut pass_survivors: Vec<usize> = active
                .iter()
                .copied()
                .filter(|v| color[v] == 0)
                .collect();
            pass_survivors.sort_unstable();
            let validated_active = validate_closed_quad_shell(&next_quads)?;
            if validated_active != pass_survivors {
                return Err(format!(
                    "unsubdivide_plan: surviving vertices mismatch closed shell at pass {pass}"
                ));
            }
            survivors.push(pass_survivors);
            active = validated_active;
            quads = next_quads;
        }

        Ok(UnsubdividePlan { survivors, quads })
    }

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        // Built-in static tags count directly into a tiny stack table (zero string-table loads or
        // pointer comparisons); dynamic tags fall back to a pointer cache before merging by name.
        const PTR_SLOTS: usize = 32;
        let mut static_counts = [0usize; STATIC_TAGS.len()];
        let mut by_ptr: SmallVec<[(&str, usize); PTR_SLOTS]> = SmallVec::new();
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        fn add(map: &mut BTreeMap<String, usize>, s: &str, count: usize) {
            if let Some(c) = map.get_mut(s) {
                *c += count;
            } else {
                map.insert(s.to_owned(), count);
            }
        }
        let mut last_ptr: *const u8 = std::ptr::null();
        let mut last_len: usize = usize::MAX;
        let mut last_idx: usize = 0;
        for f in &self.faces {
            for t in &f.tags {
                match &t.0 {
                    TagInner::Static(id) => {
                        static_counts[*id as usize] += 1;
                    }
                    TagInner::Dynamic(a) => {
                        let s: &str = a;
                        if s.as_ptr() == last_ptr && s.len() == last_len {
                            by_ptr[last_idx].1 += 1;
                        } else if let Some(idx) = by_ptr.iter().position(|(k, _)| std::ptr::eq(*k, s)) {
                            by_ptr[idx].1 += 1;
                            last_ptr = s.as_ptr();
                            last_len = s.len();
                            last_idx = idx;
                        } else if by_ptr.len() < PTR_SLOTS {
                            last_idx = by_ptr.len();
                            last_ptr = s.as_ptr();
                            last_len = s.len();
                            by_ptr.push((s, 1));
                        } else {
                            add(&mut by_name, s, 1);
                        }
                    }
                }
            }
        }
        for (id, &c) in static_counts.iter().enumerate() {
            if c > 0 {
                by_name.insert(STATIC_TAGS[id].to_owned(), c);
            }
        }
        for (s, c) in by_ptr {
            add(&mut by_name, s, c);
        }
        by_name
    }
}

pub(crate) struct WeldRemap {
    pub(crate) verts: Vec<Vec3>,
    pub(crate) remap: Vec<usize>,
    #[cfg(test)]
    index_attempts: usize,
    #[cfg(test)]
    indexed_at: Option<usize>,
}

// Long enough that ordinary sweeps never pay the index's hashing cost.
const WELD_SCAN_WINDOW: usize = 2048;

struct WeldIndex {
    h: f64,
    heads: HashMap<(i64, i64), usize>,
    prev: Vec<usize>,
    last_x: f64,
}

impl WeldIndex {
    fn new(verts: &[Vec3], tol: f64, reps: &[Vec3]) -> Option<Self> {
        let h = 4.0 * tol;
        if !tol.is_finite() || tol <= 0.0 || !(tol * tol).is_normal() || !h.is_finite() {
            return None;
        }
        // Four-tolerance cells retain rounded matches; bounded quotients limit division error to 2^-13.
        let limit = (1u64 << 40) as f64;
        if !verts.iter().all(|p| {
            let y = p.y / h;
            let z = p.z / h;
            p.is_finite() && y.is_finite() && z.is_finite() && y.abs() <= limit && z.abs() <= limit
        }) {
            return None;
        }
        let mut index = Self {
            h,
            heads: HashMap::with_capacity(reps.len()),
            prev: Vec::with_capacity(reps.len()),
            last_x: reps.last().map_or(f64::NEG_INFINITY, |p| p.x),
        };
        for (i, &p) in reps.iter().enumerate() {
            index.insert(p, i);
        }
        Some(index)
    }

    fn key(&self, p: Vec3) -> (i64, i64) {
        ((p.y / self.h).floor() as i64, (p.z / self.h).floor() as i64)
    }

    fn insert(&mut self, p: Vec3, i: usize) {
        debug_assert_eq!(self.prev.len(), i);
        let previous = self.heads.insert(self.key(p), i).unwrap_or(usize::MAX);
        self.prev.push(previous);
        self.last_x = p.x;
    }

    fn find(&self, p: Vec3, reps: &[Vec3], tol: f64, tol_sq: f64) -> Option<usize> {
        if p.x - self.last_x > tol {
            return None;
        }
        let (y, z) = self.key(p);
        let mut found: Option<usize> = None;
        for dy in -1..=1 {
            for dz in -1..=1 {
                let mut k = self
                    .heads
                    .get(&(y + dy, z + dz))
                    .copied()
                    .unwrap_or(usize::MAX);
                while k != usize::MAX {
                    let q = reps[k];
                    if p.x - q.x > tol {
                        break;
                    }
                    if (p - q).len_sq() <= tol_sq {
                        // The latest emitted representative wins, not the first bucket visited.
                        found = Some(found.map_or(k, |best| best.max(k)));
                        break;
                    }
                    k = self.prev[k];
                }
            }
        }
        found
    }
}

pub(crate) fn weld_remap(verts: &[Vec3], tol: f64) -> WeldRemap {
    let nv = verts.len();
    let tol_sq = tol * tol;
    // Branchless order-preserving total_cmp mapping to unsigned u64 (flips sign bit for
    // positives, inverts all bits for negatives, preserving signed zeros and NaN payloads).
    #[inline(always)]
    fn f64_ord_u64(v: f64) -> u64 {
        let bits = v.to_bits();
        let mask = ((bits as i64) >> 63) as u64;
        bits ^ (mask | (1u64 << 63))
    }
    // Pack the top 32 bits of `y`'s total-order key into the 4 bytes of padding beside `(u64, u32)`
    // (still 16 bytes total) so planar and meridian ties resolve in registers without random `verts`
    // gathers unless both `x` and the top 32 bits of `y` match.
    #[derive(Clone, Copy)]
    struct WeldOrder {
        x: u64,
        y_hi: u32,
        idx: u32,
    }
    #[inline(always)]
    fn cmp_weld_order(a: &WeldOrder, b: &WeldOrder, verts: &[Vec3]) -> std::cmp::Ordering {
        a.x.cmp(&b.x)
            .then_with(|| a.y_hi.cmp(&b.y_hi))
            .then_with(|| {
                let va = verts[a.idx as usize];
                let vb = verts[b.idx as usize];
                va.y.total_cmp(&vb.y)
                    .then_with(|| va.z.total_cmp(&vb.z))
                    .then_with(|| a.idx.cmp(&b.idx))
            })
    }
    #[inline(always)]
    fn sort_bucket(bucket: &mut [WeldOrder], verts: &[Vec3]) {
        let len = bucket.len();
        if len <= 1 {
            return;
        }
        if len <= 16 {
            for i in 1..len {
                let key = bucket[i];
                let mut j = i;
                while j > 0 && cmp_weld_order(&key, &bucket[j - 1], verts).is_lt() {
                    bucket[j] = bucket[j - 1];
                    j -= 1;
                }
                bucket[j] = key;
            }
        } else {
            bucket.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
        }
    }
    let order: Vec<WeldOrder> = if nv >= 128 {
        // Linear-bucket radix scatter on finite `x` (or `y` when every `x` has identical bits).
        // Because `(v - min) * scale` is monotonically non-decreasing in IEEE-754 arithmetic for
        // finite `v in [min, max]` and `scale > 0`, buckets preserve exact `total_cmp` order
        // (including `-0.0` vs `+0.0`, which map to the same bucket and resolve via `cmp_weld_order`).
        let first_x_bits = verts[0].x.to_bits();
        let mut same_x_bits = true;
        let mut all_finite = true;
        let mut min_vx = f64::INFINITY;
        let mut max_vx = f64::NEG_INFINITY;
        let mut min_vy = f64::INFINITY;
        let mut max_vy = f64::NEG_INFINITY;
        for v in verts {
            let x = v.x;
            let y = v.y;
            if !x.is_finite() || !y.is_finite() {
                all_finite = false;
                break;
            }
            if x.to_bits() != first_x_bits {
                same_x_bits = false;
            }
            if x < min_vx {
                min_vx = x;
            }
            if x > max_vx {
                max_vx = x;
            }
            if y < min_vy {
                min_vy = y;
            }
            if y > max_vy {
                max_vy = y;
            }
        }
        let span_x = max_vx - min_vx;
        let span_y = max_vy - min_vy;
        let use_x = all_finite && span_x > 0.0 && span_x.is_finite();
        let use_y = !use_x && all_finite && same_x_bits && span_y > 0.0 && span_y.is_finite();
        if use_x || use_y {
            let (base_v, span) = if use_x { (min_vx, span_x) } else { (min_vy, span_y) };
            #[inline]
            fn bucket_sort_linear<const BUCKETS: usize>(
                verts: &[Vec3],
                use_x: bool,
                base_v: f64,
                span: f64,
            ) -> Vec<WeldOrder> {
                let nv = verts.len();
                let mut sorted = vec![
                    WeldOrder {
                        x: 0,
                        y_hi: 0,
                        idx: 0,
                    };
                    nv
                ];
                let scale = (BUCKETS - 1) as f64 / span;
                if scale.is_finite() && scale > 0.0 {
                    let mut counts = [0u32; BUCKETS];
                    if use_x {
                        for v in verts {
                            let b = (((v.x - base_v) * scale) as usize).min(BUCKETS - 1);
                            counts[b] += 1;
                        }
                    } else {
                        for v in verts {
                            let b = (((v.y - base_v) * scale) as usize).min(BUCKETS - 1);
                            counts[b] += 1;
                        }
                    }
                    let mut sum = 0u32;
                    for c in &mut counts {
                        let n = *c;
                        *c = sum;
                        sum += n;
                    }
                    if use_x {
                        for (i, v) in verts.iter().enumerate() {
                            let b = (((v.x - base_v) * scale) as usize).min(BUCKETS - 1);
                            let dst = counts[b] as usize;
                            counts[b] = (dst + 1) as u32;
                            sorted[dst] = WeldOrder {
                                x: f64_ord_u64(v.x),
                                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                                idx: i as u32,
                            };
                        }
                    } else {
                        for (i, v) in verts.iter().enumerate() {
                            let b = (((v.y - base_v) * scale) as usize).min(BUCKETS - 1);
                            let dst = counts[b] as usize;
                            counts[b] = (dst + 1) as u32;
                            sorted[dst] = WeldOrder {
                                x: f64_ord_u64(v.x),
                                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                                idx: i as u32,
                            };
                        }
                    }
                    let mut start = 0usize;
                    for end_u32 in counts {
                        let end = end_u32 as usize;
                        sort_bucket(&mut sorted[start..end], verts);
                        start = end;
                    }
                    sorted
                } else {
                    for (i, v) in verts.iter().enumerate() {
                        sorted[i] = WeldOrder {
                            x: f64_ord_u64(v.x),
                            y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                            idx: i as u32,
                        };
                    }
                    sorted.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
                    sorted
                }
            }
            if nv >= 4096 {
                bucket_sort_linear::<2048>(verts, use_x, base_v, span)
            } else if nv >= 1024 {
                bucket_sort_linear::<1024>(verts, use_x, base_v, span)
            } else {
                bucket_sort_linear::<256>(verts, use_x, base_v, span)
            }
        } else {
            let mut v_ord: Vec<WeldOrder> = verts
                .iter()
                .enumerate()
                .map(|(i, v)| WeldOrder {
                    x: f64_ord_u64(v.x),
                    y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                    idx: i as u32,
                })
                .collect();
            v_ord.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
            v_ord
        }
    } else {
        let mut v_ord: Vec<WeldOrder> = verts
            .iter()
            .enumerate()
            .map(|(i, v)| WeldOrder {
                x: f64_ord_u64(v.x),
                y_hi: (f64_ord_u64(v.y) >> 32) as u32,
                idx: i as u32,
            })
            .collect();
        v_ord.sort_unstable_by(|a, b| cmp_weld_order(a, b, verts));
        v_ord
    };

    let mut remap: Vec<usize> = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    let mut index: Option<WeldIndex> = None;
    let mut may_index = true;
    let mut plane_x: Option<f64> = None;
    let mut plane_start = 0;
    let mut isolated = true;
    #[cfg(test)]
    let mut index_attempts = 0;
    #[cfg(test)]
    let mut indexed_at = None;
    for entry in &order {
        let orig_i = entry.idx as usize;
        let p = verts[orig_i];
        let mut found = None;
        if let Some(index) = &index {
            found = index.find(p, &new_verts, tol, tol_sq);
        } else {
            let start = new_verts.len();
            // Y is sorted only within one total_cmp group (including the sign of zero).
            // A gap wider than tol rules out every representative in earlier groups.
            if plane_x.map(f64::to_bits) != Some(p.x.to_bits()) {
                isolated = plane_x.is_none_or(|x| p.x - x > tol);
                plane_x = Some(p.x);
                plane_start = start;
            }
            let mut k = start;
            while k > 0 {
                k -= 1;
                let q = new_verts[k];
                let dx = p.x - q.x;
                if dx > tol {
                    break;
                }
                // Use the same rounded square as len_sq, including underflow at tiny scales.
                let dy = p.y - q.y;
                let dy2 = dy * dy;
                if dy2 > tol_sq {
                    if isolated {
                        break;
                    }
                    continue;
                }
                let dz = p.z - q.z;
                if dx * dx + dy2 + dz * dz <= tol_sq {
                    found = Some(k);
                    break;
                }
            }
            // Count the full plane even after a Y exit. A later X group may overlap it.
            let window = if isolated {
                start - plane_start
            } else {
                start - k
            };
            if found.is_none() && may_index && window >= WELD_SCAN_WINDOW {
                may_index = false;
                #[cfg(test)]
                {
                    index_attempts += 1;
                }
                index = WeldIndex::new(verts, tol, &new_verts);
                if index.is_some() {
                    #[cfg(test)]
                    {
                        indexed_at = Some(new_verts.len());
                    }
                }
            }
        }
        if let Some(ni) = found {
            remap[orig_i] = ni;
        } else {
            let ni = new_verts.len();
            new_verts.push(p);
            if let Some(index) = &mut index {
                index.insert(p, ni);
            }
            remap[orig_i] = ni;
        }
    }
    WeldRemap {
        verts: new_verts,
        remap,
        #[cfg(test)]
        index_attempts,
        #[cfg(test)]
        indexed_at,
    }
}
fn point_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let s1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let s2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let s3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    s1 >= -1e-12 && s2 >= -1e-12 && s3 >= -1e-12
}

#[cfg(test)]
mod triangulation_tests {
    use super::*;

    #[test]
    fn cap_fan_preserves_corner_order_through_the_last_triangle() {
        let mesh = crate::primitives::make_cylinder(0.5, 1.0, 128, 1);
        for fi in [128, 129] {
            let mut expected: Vec<_> = (0..125).map(|i| [127, i, i + 1]).collect();
            expected.push([125, 126, 127]);
            assert_eq!(mesh.triangulate_face_corners(fi).as_slice(), expected);
            for tri in &mut expected {
                *tri = tri.map(|corner| mesh.faces[fi].verts[corner]);
            }
            assert_eq!(mesh.triangulate_face(fi).as_slice(), expected);
        }
    }

    #[test]
    fn concave_polygon_resumes_clipping_after_the_first_ear() {
        let mut mesh = PolyMesh::new();
        for (x, y) in [(-1., 0.), (0., 0.), (2., 0.), (2., 2.), (1., 0.8), (0., 2.)] {
            mesh.add_vert(Vec3::new(x, y, 0.0));
        }
        mesh.add_face(vec![0, 1, 2, 3, 4, 5], 1, None);
        let expected = [[5, 0, 1], [2, 3, 4], [1, 2, 4], [1, 4, 5]];
        assert_eq!(mesh.triangulate_face_corners(0).as_slice(), expected);
        assert_eq!(mesh.triangulate_face(0).as_slice(), expected);
    }

    #[test]
    fn triangulate_face_quad_concave_and_degenerate_match_normal_sign() {
        // Concave dart with reflex vertex at 2 -> only diagonal (0, 2) stays inside.
        let mut dart = PolyMesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.4, 0.4, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ] {
            dart.add_vert(p);
        }
        dart.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(dart.triangulate_face(0).as_slice(), &[[0, 1, 2], [0, 2, 3]]);

        // Rotated dart with reflex vertex at 1 -> only diagonal (1, 3) stays inside.
        let mut dart2 = PolyMesh::new();
        for p in [
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.4, 0.4, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ] {
            dart2.add_vert(p);
        }
        dart2.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(dart2.triangulate_face(0).as_slice(), &[[1, 2, 3], [1, 3, 0]]);

        // Tiny sub-1e-15 degenerate quad falls back to shorter diagonal without NaN.
        let mut tiny = PolyMesh::new();
        for p in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1e-9, 0.0, 0.0),
            Vec3::new(1e-9, 1e-9, 0.0),
            Vec3::new(0.0, 1e-9, 0.0),
        ] {
            tiny.add_vert(p);
        }
        tiny.add_face(vec![0, 1, 2, 3], 1, None);
        assert_eq!(tiny.triangulate_face(0).len(), 2);
    }

    #[test]
    fn geometry_fingerprint_four_lane_detects_vertex_face_and_winding_edits() {
        let base = crate::primitives::make_box(2.0, 2.0, 2.0, 1).triangulated();
        let fp0 = base.geometry_fingerprint();
        assert_eq!(fp0, base.geometry_fingerprint());

        let mut moved = base.clone();
        moved.verts[0].x += 1e-12;
        assert_ne!(fp0, moved.geometry_fingerprint());

        // Exercise 6-lane odd/even vertex counts and quad bit-62 tag sensitivity.
        let quad_box = crate::primitives::make_box(2.0, 2.0, 2.0, 1);
        let fp_q = quad_box.geometry_fingerprint();
        assert_ne!(fp_q, fp0);
        let mut moved_odd = quad_box.clone();
        moved_odd.add_vert(Vec3::new(9.0, 9.0, 9.0));
        let fp_odd = moved_odd.geometry_fingerprint();
        assert_ne!(fp_odd, fp_q);
        moved_odd.verts.last_mut().unwrap().z += 1e-12;
        assert_ne!(moved_odd.geometry_fingerprint(), fp_odd);
        let mut swapped_quad = quad_box;
        swapped_quad.faces[0].verts.swap(1, 3);
        assert_ne!(swapped_quad.geometry_fingerprint(), fp_q);

        let mut flipped = base;
        flipped.faces[0].verts.swap(1, 2);
        assert_ne!(fp0, flipped.geometry_fingerprint());

        let quad = crate::primitives::make_box(2.0, 2.0, 2.0, 1);
        assert_ne!(fp0, quad.geometry_fingerprint());
    }

    #[test]
    fn ensure_outward_winding_handles_inverted_warped_quads_and_shared_tags() {
        // Inverted planar quad box -> fast quad path flips to positive volume.
        let mut inverted_box = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        for f in &mut inverted_box.faces {
            f.verts.reverse();
        }
        assert!(inverted_box.signed_volume() < 0.0);
        inverted_box.ensure_outward_winding();
        assert!((inverted_box.signed_volume() - 24.0).abs() < 1e-9);

        // Inverted nearly-flat warped quad box -> tetrahedral warp bound triggers exact signed_volume fallback.
        let mut warped = crate::primitives::make_box(2.0, 2.0, 0.05, 1);
        warped.verts[4].z += 0.25;
        warped.verts[6].z += 0.25;
        let orig_vol = warped.signed_volume();
        assert!(orig_vol > 0.0);
        for f in &mut warped.faces {
            f.verts.reverse();
        }
        warped.ensure_outward_winding();
        assert!((warped.signed_volume() - orig_vol).abs() < 1e-9);

        // Shared Tag reference via add_face_with_tag preserves identical tag values.
        let mut m = PolyMesh::new();
        for p in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
            m.add_vert(p);
        }
        let shared = Tag::from("shared_side");
        m.add_face_with_tag(vec![0, 2, 1], 1, Some(&shared));
        m.add_face_with_tag(vec![0, 1, 3], 1, Some(&shared));
        assert_eq!(m.faces[0].tags.first().map(|t| t.as_ref()), Some("shared_side"));
        assert_eq!(m.faces[1].tags.first().map(|t| t.as_ref()), Some("shared_side"));
    }

    #[test]
    fn planar_ngon_outward_winding_and_translate_certificates() {
        let mut gear = crate::primitives::make_gear(24, 0.5, 1.0, 20.0, 0.0, 1).expect("gear");
        assert!(gear.signed_volume() > 0.0);
        gear.flip_winding();
        assert!(gear.signed_volume() < 0.0);
        assert!(gear.ensure_outward_winding());
        assert!(gear.signed_volume() > 0.0);

        let mut b = crate::primitives::make_box(2.0, 3.0, 1.0, 2);
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Zero shift is a no-op keeping both certificates.
        b.translate(Vec3::ZERO);
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Moderate shift keeps both certificates.
        b.translate(Vec3::new(10.0, -20.0, 5.0));
        assert!(b.self_intersection_certified() && b.manifold_certified());
        // Extreme shift (> 1e4 * extent) drops `si_cert` while retaining `manifold_cert`.
        b.translate(Vec3::new(1e8, 0.0, 0.0));
        assert!(!b.self_intersection_certified() && b.manifold_certified());
    }

    #[test]
    fn corner_normals_half_angle_and_quad_fast_paths_are_unit_and_consistent() {
        // Smooth sphere exercises the spherical half-angle fast path on interior fans.
        let mut sph = crate::primitives::make_sphere(1.0, 24, 16, 1);
        sph.smooth_angle_deg = Some(60.0);
        sph.weighted_normals = true;
        let (norms, offs) = sph.compute_corner_normals_flat();
        assert_eq!(offs.len(), sph.faces.len() + 1);
        assert_eq!(norms.len(), *offs.last().unwrap());
        for (fi, f) in sph.faces.iter().enumerate() {
            for (ci, &vi) in f.verts.iter().enumerate() {
                let n = norms[offs[fi] + ci];
                assert!((n.len() - 1.0).abs() < 1e-9);
                // On a unit sphere centered at origin, smooth normal aligns with radial direction.
                assert!(n.dot(sph.verts[vi].normalized()) > 0.98);
            }
        }
        // Creased all-quad subsurf box exercises the 4-vert quad corner path + u32 coplanar flood-fill.
        let mut bx = crate::ops::subsurf_catmull_clark_creased(
            &crate::primitives::make_box(2.0, 2.0, 1.0, 2),
            2,
            Some(55.0),
            3,
        );
        bx.smooth_angle_deg = Some(45.0);
        bx.weighted_normals = true;
        let (bnorms, boffs) = bx.compute_corner_normals_flat();
        assert_eq!(bnorms.len(), *boffs.last().unwrap());
        assert!(bnorms.iter().all(|n| (n.len() - 1.0).abs() < 1e-9));
    }

    #[test]
    fn weld_remap_linear_bucket_and_triangle_fast_path_exactness() {
        // Reference total_cmp sort + sweep for exact comparison across all bucket sizes & edge cases.
        fn ref_weld(verts: &[Vec3], tol: f64) -> (Vec<Vec3>, Vec<usize>) {
            let tol_sq = tol * tol;
            let mut order: Vec<usize> = (0..verts.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                verts[a]
                    .x
                    .total_cmp(&verts[b].x)
                    .then_with(|| verts[a].y.total_cmp(&verts[b].y))
                    .then_with(|| verts[a].z.total_cmp(&verts[b].z))
                    .then_with(|| a.cmp(&b))
            });
            let mut remap = vec![0usize; verts.len()];
            let mut reps: Vec<Vec3> = Vec::new();
            for oi in order {
                let p = verts[oi];
                let mut found = None;
                let mut k = reps.len();
                while k > 0 {
                    k -= 1;
                    let q = reps[k];
                    if p.x - q.x > tol {
                        break;
                    }
                    if (p - q).len_sq() <= tol_sq {
                        found = Some(k);
                        break;
                    }
                }
                if let Some(ni) = found {
                    remap[oi] = ni;
                } else {
                    remap[oi] = reps.len();
                    reps.push(p);
                }
            }
            (reps, remap)
        }

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_f = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        // Exercise 256-bucket (300), 1024-bucket (1200), and 2048-bucket (4500) paths.
        for n in [300usize, 1200, 4500] {
            let mut verts = Vec::with_capacity(n);
            for i in 0..n {
                if i % 3 == 0 {
                    verts.push(Vec3::new(next_f(), next_f(), next_f()));
                } else {
                    let base = verts[i - 1];
                    verts.push(base + Vec3::new(next_f() * 1e-6, next_f() * 1e-6, next_f() * 1e-6));
                }
            }
            let got = weld_remap(&verts, 1e-5);
            let (exp_v, exp_r) = ref_weld(&verts, 1e-5);
            assert_eq!(got.remap, exp_r, "remap mismatch at n={n}");
            assert_eq!(got.verts.len(), exp_v.len(), "len mismatch at n={n}");
            for (a, b) in got.verts.iter().zip(exp_v.iter()) {
                assert_eq!(a.x.to_bits(), b.x.to_bits());
                assert_eq!(a.y.to_bits(), b.y.to_bits());
                assert_eq!(a.z.to_bits(), b.z.to_bits());
            }
        }
        // Planar YZ slice with identical x bits (hits `use_y`) and mixed -0.0/+0.0 x bits (must NOT use_y).
        let yz_same: Vec<Vec3> = (0..260).map(|i| Vec3::new(1.5, ((i * 37) % 260) as f64 * 0.01, 0.0)).collect();
        let got_same = weld_remap(&yz_same, 1e-5);
        let (exp_v, exp_r) = ref_weld(&yz_same, 1e-5);
        assert_eq!(got_same.remap, exp_r);
        assert_eq!(got_same.verts.len(), exp_v.len());

        let yz_signed_zero: Vec<Vec3> = (0..260)
            .map(|i| Vec3::new(if i % 2 == 0 { -0.0 } else { 0.0 }, (260 - i) as f64, 0.0))
            .collect();
        let got_sz = weld_remap(&yz_signed_zero, 1e-5);
        let (exp_sz_v, exp_sz_r) = ref_weld(&yz_signed_zero, 1e-5);
        assert_eq!(got_sz.remap, exp_sz_r);
        for (a, b) in got_sz.verts.iter().zip(exp_sz_v.iter()) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
        }

        // Non-finite fallback (NaN + Inf).
        let mut with_nan = yz_same;
        with_nan[10].x = f64::NAN;
        with_nan[20].x = f64::INFINITY;
        let got_nan = weld_remap(&with_nan, 1e-5);
        let (exp_nan_v, exp_nan_r) = ref_weld(&with_nan, 1e-5);
        assert_eq!(got_nan.remap, exp_nan_r);
        assert_eq!(got_nan.verts.len(), exp_nan_v.len());

        // `weld_and_clean` n == 3 fast path: drops welded-degenerate & sliver tris, keeps valid tri.
        let mut m = PolyMesh::new();
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1e-8, 0.0, 0.0), // welds into v0
            Vec3::new(0.5, 0.0, 0.0),  // collinear with v0-v1
        ];
        m.faces.push(Face::new(vec![0, 1, 2], 1, 1)); // valid
        m.faces.push(Face::new(vec![0, 3, 2], 2, 1)); // collapses to [0,0,2] -> dropped
        m.faces.push(Face::new(vec![0, 4, 1], 3, 1)); // zero area -> dropped
        m.weld_and_clean(1e-5);
        assert_eq!(m.faces.len(), 1);
        assert_eq!(m.verts.len(), 3);
    }

    #[test]
    fn triangulate_face_corners_convex_cap_and_nonconvex_fallback() {
        // 24-gon and 32-gon strictly convex cylinder caps hit the O(n) fast path.
        for segs in [16usize, 24, 32] {
            let cyl = crate::primitives::make_cylinder(1.5, 2.0, segs, 1);
            for fi in 0..cyl.faces.len() {
                let n = cyl.faces[fi].verts.len();
                let tris = cyl.triangulate_face_corners(fi);
                assert_eq!(tris.len(), n - 2);
                if n > 4 {
                    for (k, t) in tris.iter().enumerate() {
                        if k + 1 < tris.len() {
                            assert_eq!(*t, [n - 1, k, k + 1]);
                        } else {
                            assert_eq!(*t, [n - 3, n - 2, n - 1]);
                        }
                    }
                }
            }
        }
        // Concave L-shaped 6-gon must fall back to ear clipping without emitting inverted triangles.
        let mut m = PolyMesh::new();
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        m.faces.push(Face::new(vec![0, 1, 2, 3, 4, 5], 1, 1));
        let tris = m.triangulate_face_corners(0);
        assert_eq!(tris.len(), 4);
        let area: f64 = tris
            .iter()
            .map(|&[a, b, c]| 0.5 * (m.verts[b] - m.verts[a]).cross(m.verts[c] - m.verts[a]).z)
            .sum();
        assert!((area - 3.0).abs() < 1e-12);
    }

    #[test]
    fn tag_interning_and_histogram_last_ptr_cache_exact() {
        for name in ["top", "bottom", "front", "back", "left", "right", "side", "cap", "inner", "outer"] {
            let a = Tag::from(name);
            let b = Tag::from(name);
            assert!(std::ptr::eq(a.as_str(), b.as_str()), "built-in tag '{name}' must share static Arc");
        }
        let custom = Tag::from("custom_flange_tag");
        assert_eq!(custom.as_str(), "custom_flange_tag");

        let cyl = crate::primitives::make_cylinder(2.0, 5.0, 32, 1);
        let hist = cyl.tag_histogram();
        assert_eq!(hist.get("side"), Some(&32));
        assert_eq!(hist.get("top"), Some(&1));
        assert_eq!(hist.get("bottom"), Some(&1));

        // Verify overflow (>32 distinct tags) + repeated runs match naive counts.
        let mut m = crate::primitives::make_box(1.0, 1.0, 1.0, 2);
        for i in 0..40 {
            m.faces[0].tags.push(Tag::from(format!("extra_{i}").as_str()));
        }
        let mut naive = BTreeMap::new();
        for f in &m.faces {
            for t in &f.tags {
                *naive.entry(t.as_str().to_owned()).or_insert(0) += 1;
            }
        }
        assert_eq!(m.tag_histogram(), naive);
    }

    #[test]
    fn static_tag_variants_ord_hash_serde_and_sphere_histogram() {
        use std::collections::HashSet;
        for name in [
            "top", "bottom", "front", "back", "left", "right", "side", "cap", "inner", "outer",
            "surface", "bevel", "bevel_corner",
        ] {
            let from_str = Tag::from(name);
            let from_string = Tag::from(name.to_string());
            assert_eq!(from_str, from_string);
            assert!(std::ptr::eq(from_str.as_str(), from_string.as_str()));
            let json = serde_json::to_string(&from_str).unwrap();
            let back: Tag = serde_json::from_str(&json).unwrap();
            assert_eq!(back, from_str);
            assert!(std::ptr::eq(back.as_str(), from_str.as_str()));
        }
        let mut set = HashSet::new();
        set.insert(Tag::from("surface"));
        set.insert(Tag::from("custom_tag"));
        assert!(set.contains("surface"));
        assert!(set.contains("custom_tag"));
        let tag_bevel = Tag::from("bevel");
        let tag_surface = Tag::from("surface");
        assert!(tag_bevel < tag_surface);

        let sph = crate::primitives::make_sphere(1.0, 24, 16, 1);
        let hist = sph.tag_histogram();
        assert_eq!(hist.get("surface"), Some(&(24 * 16)));
        assert_eq!(hist.len(), 1);
    }

    #[test]
    fn lazy_corner_normals_handles_flat_smooth_bevel_and_unweighted() {
        // Weighted smooth sphere (all curved, blends across every vertex).
        let mut sph = crate::primitives::make_sphere(1.0, 16, 12, 1);
        sph.smooth_angle_deg = Some(60.0);
        sph.weighted_normals = true;
        let (ns, offs) = sph.compute_corner_normals_flat();
        assert_eq!(offs.len(), sph.faces.len() + 1);
        assert!(ns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));

        // Flat sharp box with smooth_angle_deg = Some(30.0) (zero blended vertices -> zero acos).
        let mut bx = crate::primitives::make_box(2.0, 3.0, 4.0, 2);
        bx.smooth_angle_deg = Some(30.0);
        bx.weighted_normals = true;
        let (bns, _) = bx.compute_corner_normals_flat();
        assert!(bns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // Unweighted smooth cylinder.
        let mut cyl = crate::primitives::make_cylinder(1.0, 2.0, 24, 3);
        cyl.smooth_angle_deg = Some(45.0);
        cyl.weighted_normals = false;
        let (cns, _) = cyl.compute_corner_normals_flat();
        assert!(cns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
    }

    #[test]
    fn eight_lane_fingerprint_static_tag_histogram_and_packed_tri_flood_fill() {
        // Static vs dynamic tags + `is_bevel_tag` + lexicographic `STATIC_TAGS` invariant.
        assert!(STATIC_TAGS.windows(2).all(|w| w[0] < w[1]));
        for (i, &name) in STATIC_TAGS.iter().enumerate() {
            assert_eq!(static_tag_id(name), Some(i as u8));
            assert_eq!(Tag::from(name).as_str(), name);
        }
        assert!(Tag::from("bevel").is_bevel_tag());
        assert!(Tag::from("bevel_corner").is_bevel_tag());
        assert!(!Tag::STATIC_SURFACE.is_bevel_tag());
        assert!(!Tag::from("custom_bevel").is_bevel_tag());

        // Odd and even face counts exercise both 8-lane face pairs and the remainder face.
        let mut m = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        let fp6 = m.geometry_fingerprint();
        m.faces.pop();
        let fp5 = m.geometry_fingerprint();
        assert_ne!(fp6, fp5);
        let mut m2 = crate::primitives::make_box(2.0, 3.0, 4.0, 1);
        m2.faces[5].verts.swap(1, 2);
        assert_ne!(fp6, m2.geometry_fingerprint());

        // All-triangle boolean mesh uses packed `tri_verts` flood fill; compare against
        // adding a dummy 4-vert face? No, verify exact unit normals & group consistency on flange.
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 1);
        let hole = crate::primitives::make_cylinder(0.5, 1.0, 20, 2);
        let flange = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 3)
            .expect("flange");
        assert!(flange.faces.iter().all(|f| f.verts.len() == 3));
        let (ns, offs) = flange.compute_corner_normals_flat();
        assert_eq!(offs.len(), flange.faces.len() + 1);
        assert!(ns.iter().all(|n| (n.len() - 1.0).abs() < 1e-6));
    }

    #[test]
    fn corner_normals_right_angle_acos_and_lazy_bevel_degen_paths_are_exact() {
        // Confirm IEEE-754 bit identity behind the right-angle `dot == 0.0` shortcut.
        assert_eq!((0.0_f64).acos().to_bits(), std::f64::consts::FRAC_PI_2.to_bits());
        assert_eq!((-0.0_f64).acos().to_bits(), std::f64::consts::FRAC_PI_2.to_bits());

        // 1. All-triangle cylinder with orthogonal wall triangles (`all_in_bounds = true`, `!any_bevel`).
        let mut cyl = crate::primitives::make_cylinder(1.0, 2.0, 24, 1).triangulated();
        cyl.smooth_angle_deg = Some(45.0);
        cyl.weighted_normals = true;
        let (cns, coffs) = cyl.compute_corner_normals_flat();
        assert_eq!(coffs.len(), cyl.faces.len() + 1);
        assert!(cns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 2. Beveled mesh (`any_bevel = true`, lazy `is_bevel_face` allocation).
        let bx = crate::primitives::make_box(2.0, 2.0, 2.0, 2);
        let mut bev = crate::ops::bevel_edges(&bx, &crate::selector::EdgeSelector::All, 0.1, 1, 3)
            .expect("bevel box");
        bev.smooth_angle_deg = Some(45.0);
        bev.weighted_normals = true;
        let (bns, _) = bev.compute_corner_normals_flat();
        assert!(bns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 3. Degenerate collinear sliver face (`any_degen = true`, lazy `fn_valid` fallback).
        let mut deg = crate::primitives::make_box(2.0, 2.0, 2.0, 4).triangulated();
        deg.smooth_angle_deg = Some(45.0);
        deg.weighted_normals = true;
        let v0 = deg.faces[0].verts[0];
        let v1 = deg.faces[0].verts[1];
        deg.add_face(SmallVec::from_slice(&[v0, v1, v0]), 5, None);
        let (dns, doffs) = deg.compute_corner_normals_flat();
        assert_eq!(doffs.len(), deg.faces.len() + 1);
        assert!(dns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));

        // 4. Coplanar flat cap with shared group interior vertices (`shared_groups` `g0` fast path).
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 6);
        let hole = crate::primitives::make_cylinder(0.4, 1.0, 16, 7);
        let mut cut = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 8)
            .expect("plate hole");
        cut.smooth_angle_deg = Some(35.0);
        cut.weighted_normals = true;
        let (pns, poffs) = cut.compute_corner_normals_flat();
        assert_eq!(poffs.len(), cut.faces.len() + 1);
        assert!(pns.iter().all(|n| (n.len() - 1.0).abs() < 1e-12));
    }

    #[test]
    fn quad_triangulation_fast_path_matches_exact_newell_across_convex_concave_and_degen() {
        let cases: [([Vec3; 4], &str); 6] = [
            // Convex rectangle (diagonal 0-2 shorter)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(1.5, 1.0, 0.0),
                    Vec3::new(-0.5, 1.0, 0.0),
                ],
                "convex_02",
            ),
            // Convex rhombus (diagonal 1-3 shorter)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.5, -0.5, 0.0),
                    Vec3::new(3.0, 0.0, 0.0),
                    Vec3::new(1.5, 0.5, 0.0),
                ],
                "convex_13",
            ),
            // Concave chevron forcing 0-2 diagonal (v2 reflex)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(0.5, 0.5, 0.0),
                    Vec3::new(0.0, 2.0, 0.0),
                ],
                "concave_02",
            ),
            // Concave chevron forcing 1-3 diagonal (v3 reflex)
            (
                [
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(2.0, 2.0, 0.0),
                    Vec3::new(0.0, 2.0, 0.0),
                    Vec3::new(1.5, 1.5, 0.0),
                ],
                "concave_13",
            ),
            // Exact-tie UV-sphere isosceles trapezoid
            (
                [
                    Vec3::new(-1.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.7, 1.0, 0.2),
                    Vec3::new(-0.7, 1.0, 0.2),
                ],
                "trapezoid_tie",
            ),
            // Degenerate collinear quad (triggers exact fallback)
            (
                [
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                    Vec3::new(3.0, 0.0, 0.0),
                ],
                "degenerate",
            ),
        ];
        for (verts, label) in cases {
            let mut m = PolyMesh::new();
            m.verts.extend_from_slice(&verts);
            m.faces.push(Face::new(vec![0, 1, 2, 3], 1, 1));
            let normal = m.face_normal(0);
            let split02_ok = (verts[1] - verts[0]).cross(verts[2] - verts[0]).dot(normal) >= 0.0
                && (verts[2] - verts[0]).cross(verts[3] - verts[0]).dot(normal) >= 0.0;
            let split13_ok = (verts[2] - verts[1]).cross(verts[3] - verts[1]).dot(normal) >= 0.0
                && (verts[3] - verts[1]).cross(verts[0] - verts[1]).dot(normal) >= 0.0;
            let exp_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (verts[0] - verts[2]).len_sq() <= (verts[1] - verts[3]).len_sq(),
            };
            let exp: [[usize; 3]; 2] = if exp_02 {
                [[0, 1, 2], [0, 2, 3]]
            } else {
                [[1, 2, 3], [1, 3, 0]]
            };
            assert_eq!(m.triangulate_face_corners(0).as_slice(), &exp, "corners {label}");
            assert_eq!(m.triangulate_face(0).as_slice(), &exp, "face {label}");
        }
    }
}

#[cfg(test)]
mod weld_tests;
