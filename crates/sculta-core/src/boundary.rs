//! Read-only boundary and relative winding analysis for indexed polygon loops (#900).

use std::collections::{HashMap, VecDeque};

/// One edge-connected polygon component produced by [`winding_plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindingComponent {
    /// Original face indices belonging to this component (in discovery order).
    pub faces: Vec<usize>,
    /// `true` iff every undirected edge in this component is shared by exactly two faces.
    pub closed: bool,
}

/// Relative face-flip plan and edge-connected component breakdown for indexed polygon loops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindingPlan {
    /// Per-input-face flip flag relative to the first face in its connected component.
    pub flip: Vec<bool>,
    /// Edge-connected components in ascending anchor-face order.
    pub components: Vec<WindingComponent>,
}

#[inline]
fn undir_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Compute a strict read-only relative winding plan for indexed polygon `loops` without
/// modifying any mesh or vertex data (#900).
///
/// The first face in each edge-connected component anchors relative orientation (`flip = false`).
/// Rejects degenerate loops (`len < 3` or repeated vertices), non-manifold edges (3+ incident
/// faces), and non-orientable / contradictory cycles (e.g. Möbius strips).
pub fn winding_plan(loops: &[&[usize]]) -> Result<WindingPlan, String> {
    build_winding_plan(loops, true)
}

/// Best-effort relative winding traversal used internally by `repair_mesh` stage 5:
/// skips non-manifold edges (`len != 2`) and ignores contradictory back-edges instead of failing.
pub(crate) fn compute_best_effort_winding(loops: &[&[usize]]) -> WindingPlan {
    build_winding_plan(loops, false).expect("best-effort winding plan never fails")
}

fn build_winding_plan(loops: &[&[usize]], strict: bool) -> Result<WindingPlan, String> {
    let nf = loops.len();
    let mut adj_edges: HashMap<(usize, usize), Vec<(usize, bool)>> = HashMap::new();

    for (fi, &verts) in loops.iter().enumerate() {
        let n = verts.len();
        if strict {
            if n < 3 {
                return Err(format!("winding_plan: face {fi} has fewer than 3 vertices"));
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    if verts[i] == verts[j] {
                        return Err(format!(
                            "winding_plan: face {fi} contains duplicate vertex {}",
                            verts[i]
                        ));
                    }
                }
            }
        }
        for i in 0..n {
            let u = verts[i];
            let v = verts[(i + 1) % n];
            let key = undir_edge(u, v);
            let forward = u < v;
            adj_edges.entry(key).or_default().push((fi, forward));
        }
    }

    let mut face_adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
    for (&(u, v), list) in &adj_edges {
        if list.len() > 2 {
            if strict {
                return Err(format!(
                    "winding_plan: non-manifold edge ({u}, {v}) shared by {} faces",
                    list.len()
                ));
            }
            continue;
        }
        if list.len() == 2 {
            let (f0, d0) = list[0];
            let (f1, d1) = list[1];
            if f0 == f1 {
                if strict {
                    return Err(format!(
                        "winding_plan: face {f0} reuses edge ({u}, {v})"
                    ));
                }
                continue;
            }
            // Adjacent faces are consistently oriented iff they traverse the shared edge
            // in opposite directions (`d0 != d1`).
            let need_flip_rel = d0 == d1;
            face_adj[f0].push((f1, need_flip_rel));
            face_adj[f1].push((f0, need_flip_rel));
        }
    }

    let mut visited = vec![false; nf];
    let mut flip = vec![false; nf];
    let mut components = Vec::new();

    for start in 0..nf {
        if visited[start] {
            continue;
        }
        let mut comp_faces = Vec::new();
        let mut q = VecDeque::new();
        visited[start] = true;
        q.push_back(start);

        while let Some(u) = q.pop_front() {
            comp_faces.push(u);
            for &(v, need_flip_rel) in &face_adj[u] {
                let expected = flip[u] ^ need_flip_rel;
                if !visited[v] {
                    visited[v] = true;
                    flip[v] = expected;
                    q.push_back(v);
                } else if strict && flip[v] != expected {
                    return Err(format!(
                        "winding_plan: contradictory winding cycle between faces {u} and {v}"
                    ));
                }
            }
        }

        let mut comp_edges: HashMap<(usize, usize), usize> = HashMap::new();
        for &fi in &comp_faces {
            let verts = loops[fi];
            let n = verts.len();
            for i in 0..n {
                *comp_edges
                    .entry(undir_edge(verts[i], verts[(i + 1) % n]))
                    .or_insert(0) += 1;
            }
        }
        let closed = !comp_edges.is_empty() && comp_edges.values().all(|&c| c == 2);
        components.push(WindingComponent {
            faces: comp_faces,
            closed,
        });
    }

    Ok(WindingPlan { flip, components })
}
