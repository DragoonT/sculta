use super::{OrthoCam, PolyMesh, Vec3};
use serde::Deserialize;
use std::collections::HashMap;

/// One frame of a camera path, in Sculta's right-handed Z-up scene coordinates.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub width: usize,
    pub height: usize,
    pub ortho_height: Option<f64>,
    pub fov_y_degrees: Option<f64>,
}

pub(super) struct Frame {
    pub axes: OrthoCam,
    pub eye: Vec3,
    center: [f64; 2],
    scale: f64,
    pub perspective: bool,
    pub near: f64,
    depth_origin: f64,
    depth_span: f64,
}

impl Frame {
    pub fn new(camera: &Camera, mesh: &PolyMesh) -> Result<Self, String> {
        if !(1..=2048).contains(&camera.width) || !(1..=2048).contains(&camera.height) {
            return Err("camera width and height must each be in 1..=2048".into());
        }
        let eye = Vec3::from_array(camera.eye);
        let direction = Vec3::from_array(camera.target) - eye;
        let axes = OrthoCam::from_dir(direction, Vec3::from_array(camera.up).normalized());
        if axes.right.len_sq() < 0.99 || !direction.len().is_finite() {
            return Err("eye, target and up must define a finite camera frame".into());
        }
        let height = camera.height as f64;
        let (scale, perspective) = match (camera.ortho_height, camera.fov_y_degrees) {
            (Some(h), None) if h.is_finite() && h > 0.0 => (height / h, false),
            (None, Some(a)) if a > 0.0 && a < 180.0 => {
                (height * 0.5 / (a.to_radians() * 0.5).tan(), true)
            }
            _ => {
                return Err("supply one positive ortho_height or fov_y_degrees in (0, 180)".into())
            }
        };
        let near = direction.len() * 1e-4;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &p in &mesh.verts {
            let d = (p - eye).dot(axes.fwd).max(near);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        if perspective {
            // Negative reciprocal eye distance interpolates linearly on screen.
            lo = -1.0 / lo;
            hi = -1.0 / hi;
        }
        Ok(Self {
            axes,
            eye,
            center: [camera.width as f64 * 0.5, height * 0.5],
            scale,
            perspective,
            near,
            // Put the far plane at zero in perspective. When a face crosses the
            // near plane, visible depths otherwise cluster near 1 and rounding
            // can swallow small steps across a scanline. Depth differences
            // and the less-than comparison keep the same scale and direction.
            depth_origin: if perspective { hi } else { lo },
            depth_span: (hi - lo).max(1e-12),
        })
    }

    pub fn distance(&self, p: Vec3) -> f64 {
        (p - self.eye).dot(self.axes.fwd)
    }

    // Invert the perspective mapping at a projected corner. With the far plane
    // at zero, both terms have the same sign, even across a large depth range.
    pub fn reciprocal_distance(&self, depth: f32) -> f64 {
        debug_assert!(self.perspective);
        -(f64::from(depth) * self.depth_span + self.depth_origin)
    }

    pub fn buffer_depth(&self, d: f64) -> f64 {
        let z = if self.perspective { -1.0 / d } else { d };
        (z - self.depth_origin) / self.depth_span
    }

    pub fn project(&self, p: Vec3) -> [f64; 3] {
        let offset = p - self.eye;
        let d = offset.dot(self.axes.fwd);
        let s = if self.perspective {
            self.scale / d
        } else {
            self.scale
        };
        [
            self.center[0] + offset.dot(self.axes.right) * s,
            self.center[1] - offset.dot(self.axes.up) * s,
            d,
        ]
    }

    // Clip against the near plane. Keep shared intersections
    // indexed so the feature-edge pass does not outline triangle boundaries.
    pub fn clip(&self, mesh: &PolyMesh) -> Option<PolyMesh> {
        if mesh.verts.iter().all(|&p| self.distance(p) >= self.near) {
            return None;
        }
        let mut out = PolyMesh::new();
        out.materials = mesh.materials.clone();
        out.smooth_angle_deg = mesh.smooth_angle_deg;
        out.weighted_normals = mesh.weighted_normals;
        out.verts = mesh.verts.clone();
        let has_spans = !mesh.smooth_spans().is_empty();
        let mut clipped_spans: Vec<crate::mesh::SmoothSpan> = Vec::new();
        let mut intersections = HashMap::new();
        for (i, face) in mesh.faces.iter().enumerate() {
            let faces_before = out.faces.len();
            if face
                .verts
                .iter()
                .all(|&v| self.distance(mesh.verts[v]) >= self.near)
            {
                out.faces.push(face.clone());
            } else {
                // Intersections share positions, but each face owns its corner colours.
                let has_colors = face.colors.len() == face.verts.len();
                for tri in mesh.triangulate_face_corners(i) {
                    let mut colors = Vec::new();
                    let mut clipped = smallvec::SmallVec::<[usize; 4]>::new();
                    for (u, v) in tri.into_iter().zip([tri[1], tri[2], tri[0]]) {
                        let (a, b) = (face.verts[u], face.verts[v]);
                        let (p, q) = (mesh.verts[a], mesh.verts[b]);
                        let (da, db) = (self.distance(p), self.distance(q));
                        if da >= self.near {
                            clipped.push(a);
                            if has_colors {
                                colors.push(face.colors[u]);
                            }
                        }
                        if (da < self.near && db > self.near) || (da > self.near && db < self.near)
                        {
                            let t = (self.near - da) / (db - da);
                            let k = crate::mesh::edge_key(a, b);
                            clipped.push(
                                *intersections
                                    .entry(k)
                                    .or_insert_with(|| out.add_vert(p + (q - p) * t)),
                            );
                            if has_colors {
                                let (x, y) = (face.colors[u], face.colors[v]);
                                colors.push(std::array::from_fn(|j| {
                                    x[j] + (y[j] - x[j]) * t as f32
                                }));
                            }
                        }
                    }
                    if clipped.len() >= 3 {
                        let index = out.add_face(clipped, face.op_id, None);
                        out.faces[index].mat_id = face.mat_id;
                        out.faces[index].colors = colors;
                    }
                }
            }
            if has_spans && out.faces.len() > faces_before {
                let (ang, wt) = mesh.face_smooth_policy(i);
                let end = out.faces.len();
                let same = clipped_spans.last().is_some_and(|last| {
                    last.weighted_normals == wt
                        && match (last.smooth_angle_deg, ang) {
                            (None, None) => true,
                            (Some(a), Some(b)) => (a - b).abs() <= 1e-9,
                            _ => false,
                        }
                });
                if same {
                    if let Some(last) = clipped_spans.last_mut() {
                        last.face_end = end;
                    }
                } else {
                    clipped_spans.push(crate::mesh::SmoothSpan {
                        face_end: end,
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            }
        }
        if has_spans {
            out.set_smooth_spans(clipped_spans);
        }
        out.compact_unused_verts();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_face_local_rgba_on_a_shared_edge() {
        let mut mesh = PolyMesh::new();
        let a = mesh.add_vert(Vec3::new(-1., 0., 0.));
        let b = mesh.add_vert(Vec3::new(1., 2., 0.));
        let c = mesh.add_vert(Vec3::new(-1., 2., 1.));
        let d = mesh.add_vert(Vec3::new(1., 0., -1.));
        let red = [1., 0., 0., 0.];
        let blue = [0., 0., 1., 1.];
        let green = [0., 1., 0., 1.];
        let first = mesh.add_face(vec![a, b, c], 3, None);
        mesh.faces[first].colors = vec![red, blue, green];
        let second = mesh.add_face(vec![b, a, d], 4, None);
        mesh.faces[second].colors = vec![green; 3];
        mesh.faces[second].mat_id = 1;

        // The near plane at y = 1 bisects both crossing edges of each triangle.
        let camera = Camera {
            eye: [0.; 3],
            target: [0., 10000., 0.],
            up: [0., 0., 1.],
            width: 128,
            height: 128,
            ortho_height: None,
            fov_y_degrees: Some(90.),
        };
        let cut = Frame::new(&camera, &mesh)
            .expect("valid camera")
            .clip(&mesh)
            .expect("near plane cuts mesh");
        let (quad, tri) = (&cut.faces[0], &cut.faces[1]);
        assert_eq!(quad.verts[0], tri.verts[1]);
        assert_eq!(
            quad.colors,
            [[0.5, 0., 0.5, 0.5], blue, green, [0.5, 0.5, 0., 0.5]]
        );
        assert_eq!(tri.colors, [green; 3]);
        assert_eq!((tri.op_id, tri.mat_id), (4, 1));
    }
}
