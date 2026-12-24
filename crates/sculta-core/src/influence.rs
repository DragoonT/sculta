//! Non-mutating soft-selection proximity weights for proportional mesh editing (#907).

use crate::mesh::PolyMesh;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Distance metric used by [`PolyMesh::soft_weights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Distance {
    /// Shortest path distance along polygon edges (weighted by Euclidean edge length).
    Edges,
    /// Direct 3D Euclidean distance through space.
    Volume,
}

#[derive(Debug, Clone, Copy)]
struct HeapNode {
    dist: f64,
    vert: usize,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.vert == other.vert && self.dist.to_bits() == other.dist.to_bits()
    }
}

impl Eq for HeapNode {}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.vert.cmp(&self.vert))
    }
}

#[inline]
fn smoothstep_falloff(dist: f64, radius: f64) -> f64 {
    if dist <= 0.0 {
        1.0
    } else if dist >= radius {
        0.0
    } else {
        let t = dist / radius;
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

impl PolyMesh {
    /// Compute non-mutating smoothstep influence weights in `[0.0, 1.0]` for every vertex
    /// relative to the closest seed in `seeds`, decaying to `0.0` at `radius` (#907).
    ///
    /// # Examples
    /// ```
    /// use sculta_core::{influence::Distance, math::Vec3, mesh::{Face, PolyMesh}};
    /// let mut m = PolyMesh::new();
    /// m.verts = vec![
    ///     Vec3::new(0., 0., 0.),
    ///     Vec3::new(1., 0., 0.),
    ///     Vec3::new(1., 1., 0.),
    ///     Vec3::new(0., 1., 0.),
    ///     Vec3::new(0., 0., 1.),
    /// ];
    /// m.faces.push(Face::new(vec![0, 1, 2, 3], 0, 0));
    /// assert_eq!(m.soft_weights(&[0], 2., Distance::Edges).unwrap(), [1., 0.5, 0., 0.5, 0.]);
    /// assert_eq!(m.soft_weights(&[0], 2., Distance::Volume).unwrap()[4], 0.5);
    /// ```
    pub fn soft_weights(
        &self,
        seeds: &[usize],
        radius: f64,
        mode: Distance,
    ) -> Result<Vec<f64>, String> {
        if !radius.is_finite() || radius <= 0.0 {
            return Err(format!(
                "soft_weights: radius must be finite and positive (got {radius})"
            ));
        }
        let nv = self.verts.len();
        for &s in seeds {
            if s >= nv {
                return Err(format!(
                    "soft_weights: seed index {s} out of range (verts={nv})"
                ));
            }
        }
        for (vi, p) in self.verts.iter().enumerate() {
            if !p.is_finite() {
                return Err(format!("soft_weights: vertex {vi} has non-finite position"));
            }
        }
        if seeds.is_empty() {
            return Ok(vec![0.0; nv]);
        }

        match mode {
            Distance::Volume => {
                let mut weights = Vec::with_capacity(nv);
                for &p in &self.verts {
                    let mut min_d = f64::INFINITY;
                    for &s in seeds {
                        let d = (p - self.verts[s]).len();
                        if d < min_d {
                            min_d = d;
                        }
                    }
                    weights.push(smoothstep_falloff(min_d, radius));
                }
                Ok(weights)
            }
            Distance::Edges => {
                let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
                for f in &self.faces {
                    let n = f.verts.len();
                    for i in 0..n {
                        let u = f.verts[i];
                        let v = f.verts[(i + 1) % n];
                        if u == v || u >= nv || v >= nv {
                            continue;
                        }
                        let len = (self.verts[v] - self.verts[u]).len();
                        adj[u].push((v, len));
                        adj[v].push((u, len));
                    }
                }
                for nbrs in &mut adj {
                    nbrs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                    nbrs.dedup_by_key(|x| x.0);
                }

                let mut dist = vec![f64::INFINITY; nv];
                let mut heap = BinaryHeap::new();
                for &s in seeds {
                    if dist[s] > 0.0 {
                        dist[s] = 0.0;
                        heap.push(HeapNode { dist: 0.0, vert: s });
                    }
                }
                while let Some(HeapNode { dist: d, vert: u }) = heap.pop() {
                    if d > dist[u] || d >= radius {
                        continue;
                    }
                    for &(v, w) in &adj[u] {
                        let nd = d + w;
                        if nd < dist[v] && nd < radius {
                            dist[v] = nd;
                            heap.push(HeapNode { dist: nd, vert: v });
                        }
                    }
                }
                Ok(dist
                    .into_iter()
                    .map(|d| smoothstep_falloff(d, radius))
                    .collect())
            }
        }
    }
}
