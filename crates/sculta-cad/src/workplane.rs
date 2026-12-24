//! Face-attached local workplanes and persistent topological reference tracking across rebuilds (#884).

use sculta_core::analytic::AnalyticSurface;
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Scene};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// A resolved local coordinate frame attached to a planar face patch of a part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workplane {
    pub name: String,
    pub source_part: String,
    pub origin: [f64; 3],
    pub normal: [f64; 3],
    pub x_axis: [f64; 3],
    pub y_axis: [f64; 3],
    pub face_indices: Vec<usize>,
    pub area: f64,
}

impl Workplane {
    /// Convert local `(u, v, w)` coordinates (`w` along outward face normal) to world 3D.
    #[must_use]
    pub fn local_to_world(&self, u: f64, v: f64, w: f64) -> Vec3 {
        let o = Vec3::new(self.origin[0], self.origin[1], self.origin[2]);
        let x = Vec3::new(self.x_axis[0], self.x_axis[1], self.x_axis[2]);
        let y = Vec3::new(self.y_axis[0], self.y_axis[1], self.y_axis[2]);
        let n = Vec3::new(self.normal[0], self.normal[1], self.normal[2]);
        o + x * u + y * v + n * w
    }

    /// Convert a world 3D point into local `(u, v, w)` coordinates on this workplane.
    #[must_use]
    pub fn world_to_local(&self, p: Vec3) -> Vec3 {
        let o = Vec3::new(self.origin[0], self.origin[1], self.origin[2]);
        let d = p - o;
        let x = Vec3::new(self.x_axis[0], self.x_axis[1], self.x_axis[2]);
        let y = Vec3::new(self.y_axis[0], self.y_axis[1], self.y_axis[2]);
        let n = Vec3::new(self.normal[0], self.normal[1], self.normal[2]);
        Vec3::new(d.dot(x), d.dot(y), d.dot(n))
    }

    /// Transform a mesh modeled in local XY (extruded along +Z/-Z) onto this 3D workplane,
    /// updating vertices and analytic surface records in closed form.
    #[must_use]
    pub fn place_mesh_on_plane(&self, mesh: &PolyMesh) -> PolyMesh {
        let mut out = mesh.clone();
        let o = Vec3::new(self.origin[0], self.origin[1], self.origin[2]);
        let x = Vec3::new(self.x_axis[0], self.x_axis[1], self.x_axis[2]);
        let y = Vec3::new(self.y_axis[0], self.y_axis[1], self.y_axis[2]);
        let n = Vec3::new(self.normal[0], self.normal[1], self.normal[2]);
        let map_pt = |p: Vec3| o + x * p.x + y * p.y + n * p.z;
        let map_dir = |d: Vec3| (x * d.x + y * d.y + n * d.z).normalized();

        for v in &mut out.verts {
            *v = map_pt(*v);
        }
        for s in &mut out.surfaces {
            *s = match *s {
                AnalyticSurface::Plane {
                    origin,
                    normal,
                    ref_dir,
                } => AnalyticSurface::Plane {
                    origin: map_pt(origin),
                    normal: map_dir(normal),
                    ref_dir: map_dir(ref_dir),
                },
                AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    ref_dir,
                    radius,
                } => AnalyticSurface::Cylinder {
                    origin: map_pt(origin),
                    axis: map_dir(axis),
                    ref_dir: map_dir(ref_dir),
                    radius,
                },
                AnalyticSurface::Cone {
                    origin,
                    axis,
                    ref_dir,
                    base_radius,
                    semi_angle,
                } => AnalyticSurface::Cone {
                    origin: map_pt(origin),
                    axis: map_dir(axis),
                    ref_dir: map_dir(ref_dir),
                    base_radius,
                    semi_angle,
                },
                AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                } => AnalyticSurface::Sphere {
                    center: map_pt(center),
                    axis: map_dir(axis),
                    ref_dir: map_dir(ref_dir),
                    radius,
                },
                AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                } => AnalyticSurface::Torus {
                    center: map_pt(center),
                    axis: map_dir(axis),
                    ref_dir: map_dir(ref_dir),
                    major_radius,
                    minor_radius,
                },
            };
        }
        out
    }
}

fn default_normal_tol_deg() -> f64 {
    30.0
}

/// Persistent reference targeting a planar face patch on a named part so downstream features
/// survive parametric edits and fail loudly if the face splits or disappears.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceReference {
    pub id: String,
    pub part: String,
    #[serde(default)]
    pub face_tag: Option<String>,
    #[serde(default)]
    pub expected_normal: Option<[f64; 3]>,
    #[serde(default = "default_normal_tol_deg")]
    pub normal_tol_deg: f64,
    #[serde(default)]
    pub anchor_hint: Option<[f64; 3]>,
    /// Optional 3D reference direction projected onto the resolved face plane to orient local X.
    #[serde(default)]
    pub edge_axis_hint: Option<[f64; 3]>,
    /// Downstream feature IDs attached to this face reference.
    #[serde(default)]
    pub dependent_features: Vec<String>,
}

/// Resolution outcome for a [`FaceReference`] on a rebuilt [`Scene`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ReferenceStatus {
    /// Uniquely resolved to one contiguous planar face patch.
    Resolved { workplane: Workplane },
    /// The referenced planar surface was split into multiple disconnected coplanar patches.
    Split {
        patches: Vec<Workplane>,
        affected_features: Vec<String>,
        message: String,
    },
    /// Multiple distinct candidate faces match equally well.
    Ambiguous {
        candidates: Vec<Workplane>,
        affected_features: Vec<String>,
        message: String,
    },
    /// The target part or matching face no longer exists after rebuild.
    Missing {
        affected_features: Vec<String>,
        message: String,
    },
}

/// Full resolution report pairing a reference ID with its [`ReferenceStatus`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceResolution {
    pub reference_id: String,
    pub result: ReferenceStatus,
}

#[derive(Debug, Clone)]
struct PlanarPatch {
    faces: Vec<usize>,
    normal: Vec3,
    plane_d: f64,
    centroid: Vec3,
    area: f64,
    tags: HashSet<String>,
}

/// Extract connected coplanar planar patches from `mesh`.
fn extract_planar_patches(mesh: &PolyMesh) -> Vec<PlanarPatch> {
    let n_faces = mesh.faces.len();
    let mut face_normals = vec![Vec3::ZERO; n_faces];
    let mut face_areas = vec![0.0_f64; n_faces];
    let mut face_centroids = vec![Vec3::ZERO; n_faces];
    let mut face_plane_d = vec![0.0_f64; n_faces];
    let mut is_planar = vec![false; n_faces];

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            continue;
        }
        // Skip explicitly non-planar analytic surfaces (cylinders/cones/spheres/tori).
        if let Some(sref) = f.surface {
            if let Some(surf) = mesh.surfaces.get(sref.id as usize) {
                if !matches!(surf, AnalyticSurface::Plane { .. }) {
                    continue;
                }
            }
        }
        let n_raw = mesh.face_normal(fi);
        let len = n_raw.len();
        if len < 1e-12 {
            continue;
        }
        let n = n_raw / len;
        let p0 = mesh.verts[f.verts[0]];
        let mut area = 0.0;
        let mut c = Vec3::ZERO;
        for k in 1..f.verts.len() - 1 {
            let a = mesh.verts[f.verts[k]] - p0;
            let b = mesh.verts[f.verts[k + 1]] - p0;
            let tri_a = 0.5 * a.cross(b).len();
            area += tri_a;
            c += (p0 + mesh.verts[f.verts[k]] + mesh.verts[f.verts[k + 1]]) * (tri_a / 3.0);
        }
        if area <= 1e-12 {
            continue;
        }
        face_normals[fi] = n;
        face_areas[fi] = area;
        face_centroids[fi] = c / area;
        face_plane_d[fi] = n.dot(p0);
        is_planar[fi] = true;
    }

    // Build edge-adjacency between planar faces so disconnected patches on the same geometric
    // plane (e.g., split by a slot or groove) become separate PlanarPatch components!
    let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        if !is_planar[fi] {
            continue;
        }
        let m = f.verts.len();
        for k in 0..m {
            let a = f.verts[k];
            let b = f.verts[(k + 1) % m];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_to_faces.entry(key).or_default().push(fi);
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
    for fs in edge_to_faces.values() {
        for i in 0..fs.len() {
            for j in (i + 1)..fs.len() {
                let a = fs[i];
                let b = fs[j];
                if face_normals[a].dot(face_normals[b]) > 0.999
                    && (face_plane_d[a] - face_plane_d[b]).abs() < 1e-3
                {
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
        }
    }

    let mut visited = vec![false; n_faces];
    let mut patches = Vec::new();
    for start in 0..n_faces {
        if !is_planar[start] || visited[start] {
            continue;
        }
        let mut q = VecDeque::new();
        q.push_back(start);
        visited[start] = true;
        let mut faces = Vec::new();
        let mut area_sum = 0.0;
        let mut centroid_acc = Vec3::ZERO;
        let mut normal_acc = Vec3::ZERO;
        let mut tags = HashSet::new();
        while let Some(u) = q.pop_front() {
            faces.push(u);
            area_sum += face_areas[u];
            centroid_acc += face_centroids[u] * face_areas[u];
            normal_acc += face_normals[u] * face_areas[u];
            for t in &mesh.faces[u].tags {
                tags.insert(t.as_str().to_string());
            }
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        if area_sum > 1e-12 && normal_acc.len_sq() > 1e-18 {
            let normal = normal_acc.normalized();
            let centroid = centroid_acc / area_sum;
            let plane_d = normal.dot(centroid);
            patches.push(PlanarPatch {
                faces,
                normal,
                plane_d,
                centroid,
                area: area_sum,
                tags,
            });
        }
    }
    patches
}

fn build_workplane(
    name: &str,
    part: &str,
    patch: &PlanarPatch,
    edge_axis_hint: Option<[f64; 3]>,
) -> Workplane {
    let n = patch.normal.normalized();
    let preferred = edge_axis_hint.map(|e| Vec3::new(e[0], e[1], e[2]));
    let x = sculta_core::analytic::ortho_ref_dir(n, preferred);
    let y = n.cross(x).normalized();
    Workplane {
        name: name.to_string(),
        source_part: part.to_string(),
        origin: [patch.centroid.x, patch.centroid.y, patch.centroid.z],
        normal: [n.x, n.y, n.z],
        x_axis: [x.x, x.y, x.z],
        y_axis: [y.x, y.y, y.z],
        face_indices: patch.faces.clone(),
        area: patch.area,
    }
}

/// Resolve a persistent [`FaceReference`] against a [`Scene`].
#[must_use]
pub fn resolve_face_reference(scene: &Scene, reference: &FaceReference) -> ReferenceStatus {
    let Ok(mesh) = scene.get_part(&reference.part) else {
        return ReferenceStatus::Missing {
            affected_features: reference.dependent_features.clone(),
            message: format!(
                "reference '{}': part '{}' not found in scene",
                reference.id, reference.part
            ),
        };
    };

    let patches = extract_planar_patches(mesh);
    if patches.is_empty() {
        return ReferenceStatus::Missing {
            affected_features: reference.dependent_features.clone(),
            message: format!(
                "reference '{}': part '{}' has no planar faces",
                reference.id, reference.part
            ),
        };
    }

    let expected_n = reference
        .expected_normal
        .map(|v| Vec3::new(v[0], v[1], v[2]).normalized());
    let anchor_hint = reference
        .anchor_hint
        .map(|v| Vec3::new(v[0], v[1], v[2]));

    // Filter matching patches by tag and normal tolerance.
    let mut matches: Vec<&PlanarPatch> = patches
        .iter()
        .filter(|p| {
            if let Some(tag) = reference.face_tag.as_deref() {
                if !p.tags.contains(tag) {
                    return false;
                }
            }
            if let Some(en) = expected_n {
                let ang = p.normal.dot(en).clamp(-1.0, 1.0).acos().to_degrees();
                if ang > reference.normal_tol_deg {
                    return false;
                }
            }
            true
        })
        .collect();

    if matches.is_empty() {
        return ReferenceStatus::Missing {
            affected_features: reference.dependent_features.clone(),
            message: format!(
                "reference '{}': no planar face matched on part '{}' (tag={:?}, normal_tol={:.1}°)",
                reference.id, reference.part, reference.face_tag, reference.normal_tol_deg
            ),
        };
    }

    // Check if the best-matching geometric plane was split into >=2 disconnected coplanar patches.
    // First rank matches by combined normal agreement and anchor distance.
    matches.sort_by(|a, b| {
        let score = |p: &PlanarPatch| -> f64 {
            let n_pen = expected_n
                .map(|en| p.normal.dot(en).clamp(-1.0, 1.0).acos().to_degrees())
                .unwrap_or(0.0);
            let d_pen = anchor_hint.map(|h| (p.centroid - h).len()).unwrap_or(0.0);
            n_pen * 2.0 + d_pen
        };
        score(a)
            .partial_cmp(&score(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let best = matches[0];
    let coplanar_group: Vec<&PlanarPatch> = matches
        .iter()
        .copied()
        .filter(|p| {
            p.normal.dot(best.normal) > 0.995 && (p.plane_d - best.plane_d).abs() < 5e-2
        })
        .collect();

    if coplanar_group.len() > 1 {
        let wps: Vec<Workplane> = coplanar_group
            .iter()
            .enumerate()
            .map(|(i, p)| {
                build_workplane(
                    &format!("{}_patch_{i}", reference.id),
                    &reference.part,
                    p,
                    reference.edge_axis_hint,
                )
            })
            .collect();
        return ReferenceStatus::Split {
            patches: wps,
            affected_features: reference.dependent_features.clone(),
            message: format!(
                "reference '{}' on '{}' was split into {} disconnected coplanar patches; affected features: {:?}",
                reference.id,
                reference.part,
                coplanar_group.len(),
                reference.dependent_features
            ),
        };
    }

    // Check if two distinct non-coplanar candidates are nearly tied in score.
    if matches.len() > 1 {
        let score = |p: &PlanarPatch| -> f64 {
            let n_pen = expected_n
                .map(|en| p.normal.dot(en).clamp(-1.0, 1.0).acos().to_degrees())
                .unwrap_or(0.0);
            let d_pen = anchor_hint.map(|h| (p.centroid - h).len()).unwrap_or(0.0);
            n_pen * 2.0 + d_pen
        };
        let s0 = score(matches[0]);
        let s1 = score(matches[1]);
        if (s1 - s0).abs() < 1e-2 {
            let cands = matches
                .iter()
                .take(2)
                .enumerate()
                .map(|(i, p)| {
                    build_workplane(
                        &format!("{}_cand_{i}", reference.id),
                        &reference.part,
                        p,
                        reference.edge_axis_hint,
                    )
                })
                .collect();
            return ReferenceStatus::Ambiguous {
                candidates: cands,
                affected_features: reference.dependent_features.clone(),
                message: format!(
                    "reference '{}' on '{}' is ambiguous between {} faces",
                    reference.id,
                    reference.part,
                    matches.len()
                ),
            };
        }
    }

    ReferenceStatus::Resolved {
        workplane: build_workplane(
            &reference.id,
            &reference.part,
            best,
            reference.edge_axis_hint,
        ),
    }
}

/// Resolve a batch of persistent [`FaceReference`]s against a rebuilt [`Scene`].
#[must_use]
pub fn verify_workplane_references(
    scene: &Scene,
    refs: &[FaceReference],
) -> Vec<ReferenceResolution> {
    refs.iter()
        .map(|r| ReferenceResolution {
            reference_id: r.id.clone(),
            result: resolve_face_reference(scene, r),
        })
        .collect()
}
