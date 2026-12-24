//! Topology edge-fan splitting with vertex ancestry (#860).

use crate::invariants::MeshInvariants;
use crate::mesh::{edge_key, PolyMesh};
use std::collections::{HashMap, HashSet};

/// Result of [`split_edge_fans`]: an open mesh whose selected edges have been split by duplicating
/// vertex fans, plus the original source vertex index for every output vertex.
#[derive(Debug, Clone)]
pub struct EdgeFanSplit {
    pub mesh: PolyMesh,
    /// Original vertex index in the input mesh for each vertex in [`Self::mesh`].
    pub source_vertices: Vec<usize>,
}

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Split a closed, consistently oriented manifold mesh along `edges` by duplicating only the
/// vertex fans separated by the selected edges (#860).
///
/// Unselected edges keep their shared vertices connected. For each original vertex, its first
/// fan (by earliest incident face order) retains the original vertex index; additional fans are
/// appended in deterministic order and recorded in [`EdgeFanSplit::source_vertices`].
///
/// Returns an error if the input is not a closed oriented manifold, if any selected edge does not
/// exist on the mesh, or if any selected edge cannot be opened solely by duplicating vertices
/// (such as an isolated edge inside a closed surface).
pub fn split_edge_fans(mesh: &PolyMesh, edges: &[(usize, usize)]) -> Result<EdgeFanSplit, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("split_edge_fans: mesh is empty".into());
    }
    let inv = MeshInvariants::compute(mesh);
    if !inv.watertight
        || !inv.consistent_winding
        || inv.boundary_edges > 0
        || inv.non_manifold_edges > 0
        || inv.non_manifold_verts > 0
    {
        return Err(format!(
            "split_edge_fans: input must be a closed oriented manifold (B={}, NM={}, NMV={}, CW={})",
            inv.boundary_edges, inv.non_manifold_edges, inv.non_manifold_verts, inv.consistent_winding
        ));
    }

    let nv = mesh.verts.len();
    // Map each face corner `(fi, ci)` to a dense corner id `0..total_corners`, and map each
    // directed half-edge `(u, v)` to `(fi, corner_u, corner_v)`.
    let mut face_corner_base = Vec::with_capacity(mesh.faces.len());
    let mut total_corners = 0usize;
    type HalfEdge = (usize, usize, usize);
    let mut half_edge: HashMap<(usize, usize), HalfEdge> = HashMap::new();
    let mut undirected_pairs: HashMap<(usize, usize), (HalfEdge, HalfEdge)> = HashMap::new();

    for (fi, f) in mesh.faces.iter().enumerate() {
        let base = total_corners;
        face_corner_base.push(base);
        let n = f.verts.len();
        if n < 3 {
            return Err(format!("split_edge_fans: face {fi} has fewer than 3 corners"));
        }
        total_corners += n;
        for ci in 0..n {
            let u = f.verts[ci];
            let v = f.verts[(ci + 1) % n];
            if u == v || u >= nv || v >= nv {
                return Err(format!("split_edge_fans: invalid edge ({u}, {v}) on face {fi}"));
            }
            let cu = base + ci;
            let cv = base + (ci + 1) % n;
            if half_edge.insert((u, v), (fi, cu, cv)).is_some() {
                return Err(format!("split_edge_fans: duplicate directed edge ({u}, {v})"));
            }
        }
    }

    for (&(u, v), &left) in &half_edge {
        if u < v {
            let Some(&right) = half_edge.get(&(v, u)) else {
                return Err(format!("split_edge_fans: edge ({u}, {v}) is not closed"));
            };
            // `left` is (f_l, c_u_l, c_v_l); `right` is (f_r, c_v_r, c_u_r).
            undirected_pairs.insert((u, v), (left, right));
        }
    }

    let mut selected: HashSet<(usize, usize)> = HashSet::with_capacity(edges.len());
    for &(u, v) in edges {
        if u == v || u >= nv || v >= nv {
            return Err(format!(
                "split_edge_fans: edge ({u}, {v}) is out of range or degenerate"
            ));
        }
        let key = edge_key(u, v);
        if !undirected_pairs.contains_key(&key) {
            return Err(format!(
                "split_edge_fans: edge ({u}, {v}) does not exist on mesh"
            ));
        }
        selected.insert(key);
    }

    // Union corners across every UNSELECTED edge.
    let mut dsu = Dsu::new(total_corners);
    for (&key, &(left, right)) in &undirected_pairs {
        if selected.contains(&key) {
            continue;
        }
        // left: u -> v at (cu_l, cv_l); right: v -> u at (cv_r, cu_r).
        dsu.union(left.1, right.2);
        dsu.union(left.2, right.1);
    }

    // Verify every selected edge is actually opened (at least one endpoint split into 2 fans).
    for &key in &selected {
        let (left, right) = undirected_pairs[&key];
        let same_u = dsu.find(left.1) == dsu.find(right.2);
        let same_v = dsu.find(left.2) == dsu.find(right.1);
        if same_u && same_v {
            return Err(format!(
                "split_edge_fans: edge ({}, {}) cannot be split solely by duplicating vertices",
                key.0, key.1
            ));
        }
    }

    // Assign new vertex indices: for each original vertex `v`, its first fan (smallest corner id)
    // retains original index `v`, and extra fans are appended in ascending `(v, root)` order.
    let mut vert_roots: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let base = face_corner_base[fi];
        for (ci, &v) in f.verts.iter().enumerate() {
            let root = dsu.find(base + ci);
            if !vert_roots[v].contains(&root) {
                vert_roots[v].push(root);
            }
        }
    }

    let mut root_to_vid: HashMap<usize, usize> = HashMap::new();
    let mut new_verts = mesh.verts.clone();
    let mut source_vertices: Vec<usize> = (0..nv).collect();

    for (v, roots) in vert_roots.iter().enumerate() {
        for (k, &root) in roots.iter().enumerate() {
            if k == 0 {
                root_to_vid.insert(root, v);
            } else {
                let new_id = new_verts.len();
                new_verts.push(mesh.verts[v]);
                source_vertices.push(v);
                root_to_vid.insert(root, new_id);
            }
        }
    }

    let mut out = mesh.clone();
    out.verts = new_verts;
    for (fi, f) in out.faces.iter_mut().enumerate() {
        let base = face_corner_base[fi];
        for (ci, v_slot) in f.verts.iter_mut().enumerate() {
            let root = dsu.find(base + ci);
            *v_slot = root_to_vid[&root];
        }
    }
    out.clear_certs();

    Ok(EdgeFanSplit {
        mesh: out,
        source_vertices,
    })
}
