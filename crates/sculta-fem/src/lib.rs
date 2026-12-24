//! `sculta-fem`: Opt-in pure-Rust lightweight static linear-elastic 3D FEM stress and
//! deflection sanity checker for Sculta parts (#742).
//!
//! Uses regular 8-node isoparametric hexahedral (H8) voxel elements with 2x2x2 Gauss quadrature
//! and matrix-free Jacobi-preconditioned Conjugate Gradient (PCG) so agents get millisecond
//! von Mises stress, deflection, and safety-factor feedback with zero external dependencies.

use sculta_core::math::Vec3;
use sculta_core::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, thiserror::Error)]
pub enum FemError {
    #[error("invalid FEM parameter: {0}")]
    InvalidParam(String),
    #[error("unknown material '{0}'")]
    UnknownMaterial(String),
    #[error("solver error: {0}")]
    Solver(String),
}

pub type Result<T> = std::result::Result<T, FemError>;

/// Isotropic linear-elastic engineering material properties.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FemMaterial {
    pub id: &'static str,
    pub name: &'static str,
    /// Young's modulus in MPa (`N/mm^2`).
    pub youngs_modulus_mpa: f64,
    /// Poisson's ratio (`0 < nu < 0.49`).
    pub poissons_ratio: f64,
    /// Yield strength in MPa.
    pub yield_strength_mpa: f64,
    /// Density in kg/m^3.
    pub density_kg_m3: f64,
}

const MATERIALS: &[FemMaterial] = &[
    FemMaterial {
        id: "alu6061",
        name: "Aluminum 6061-T6",
        youngs_modulus_mpa: 68_900.0,
        poissons_ratio: 0.33,
        yield_strength_mpa: 276.0,
        density_kg_m3: 2700.0,
    },
    FemMaterial {
        id: "steel1018",
        name: "Mild Steel 1018",
        youngs_modulus_mpa: 205_000.0,
        poissons_ratio: 0.29,
        yield_strength_mpa: 370.0,
        density_kg_m3: 7870.0,
    },
    FemMaterial {
        id: "steel304",
        name: "Stainless Steel 304",
        youngs_modulus_mpa: 193_000.0,
        poissons_ratio: 0.29,
        yield_strength_mpa: 215.0,
        density_kg_m3: 8000.0,
    },
    FemMaterial {
        id: "ti6al4v",
        name: "Titanium Ti-6Al-4V",
        youngs_modulus_mpa: 113_800.0,
        poissons_ratio: 0.342,
        yield_strength_mpa: 880.0,
        density_kg_m3: 4430.0,
    },
    FemMaterial {
        id: "pla",
        name: "PLA (3D Printed)",
        youngs_modulus_mpa: 3_500.0,
        poissons_ratio: 0.36,
        yield_strength_mpa: 50.0,
        density_kg_m3: 1240.0,
    },
    FemMaterial {
        id: "petg",
        name: "PETG (3D Printed)",
        youngs_modulus_mpa: 2_100.0,
        poissons_ratio: 0.38,
        yield_strength_mpa: 45.0,
        density_kg_m3: 1270.0,
    },
    FemMaterial {
        id: "abs",
        name: "ABS",
        youngs_modulus_mpa: 2_300.0,
        poissons_ratio: 0.35,
        yield_strength_mpa: 40.0,
        density_kg_m3: 1040.0,
    },
    FemMaterial {
        id: "nylon",
        name: "Nylon PA12",
        youngs_modulus_mpa: 2_700.0,
        poissons_ratio: 0.39,
        yield_strength_mpa: 60.0,
        density_kg_m3: 1140.0,
    },
    FemMaterial {
        id: "delrin",
        name: "Acetal (Delrin / POM)",
        youngs_modulus_mpa: 3_100.0,
        poissons_ratio: 0.35,
        yield_strength_mpa: 68.0,
        density_kg_m3: 1410.0,
    },
];

#[must_use]
pub fn list_materials() -> &'static [FemMaterial] {
    MATERIALS
}

pub fn lookup_material(id: &str) -> Result<FemMaterial> {
    let key = id.trim().to_ascii_lowercase();
    MATERIALS
        .iter()
        .copied()
        .find(|m| m.id == key)
        .ok_or_else(|| FemError::UnknownMaterial(id.to_string()))
}

/// Which outer bounding-box face of the part carries a fixed support or applied load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryPlane {
    MinX,
    MaxX,
    MinY,
    MaxY,
    MinZ,
    MaxZ,
}

impl BoundaryPlane {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "min_x" | "-x" | "left" => Ok(Self::MinX),
            "max_x" | "+x" | "x" | "right" => Ok(Self::MaxX),
            "min_y" | "-y" | "front" => Ok(Self::MinY),
            "max_y" | "+y" | "y" | "back" => Ok(Self::MaxY),
            "min_z" | "-z" | "bottom" => Ok(Self::MinZ),
            "max_z" | "+z" | "z" | "top" => Ok(Self::MaxZ),
            other => Err(FemError::InvalidParam(format!(
                "unknown boundary plane '{other}' (use min_x, max_x, min_y, max_y, min_z, max_z)"
            ))),
        }
    }
}

/// Configuration for a static linear-elastic FEM check (geometry coordinates assumed in mm
/// unless `scale_to_mm != 1.0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FemOptions {
    pub material: String,
    pub fixed: BoundaryPlane,
    pub load_face: BoundaryPlane,
    /// Total applied force vector in Newtons `[Fx, Fy, Fz]`.
    pub force_n: [f64; 3],
    /// Grid subdivisions along the longest axis (default 20, clamped to 4..=48).
    #[serde(default = "default_resolution")]
    pub max_grid_cells: usize,
    /// Minimum grid subdivisions along thin axes (default 2, clamped to 2..=8).
    #[serde(default = "default_min_cells")]
    pub min_grid_cells: usize,
    /// Scale factor from mesh units to millimetres (default `1.0`).
    #[serde(default = "default_one")]
    pub scale_to_mm: f64,
    /// Minimum required safety factor (`yield_mpa / max_von_mises_mpa`, default `2.0`).
    #[serde(default = "default_sf")]
    pub target_safety_factor: f64,
}

fn default_resolution() -> usize {
    20
}
fn default_min_cells() -> usize {
    2
}
fn default_one() -> f64 {
    1.0
}
fn default_sf() -> f64 {
    2.0
}

/// Summary report returned by [`solve_static_fem`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FemReport {
    pub material: String,
    pub grid_dims: [usize; 3],
    pub active_elements: usize,
    pub active_nodes: usize,
    pub dof_count: usize,
    pub pcg_iterations: usize,
    pub relative_residual: f64,
    pub max_displacement_mm: f64,
    pub max_displacement_xyz_mm: [f64; 3],
    pub max_von_mises_mpa: f64,
    pub yield_strength_mpa: f64,
    pub safety_factor: f64,
    pub target_safety_factor: f64,
    pub pass: bool,
    pub summary: String,
}

const HEX_SIGNS: [(f64, f64, f64); 8] = [
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
];

fn constitutive_d(e_mpa: f64, nu: f64) -> [[f64; 6]; 6] {
    let lam = e_mpa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e_mpa / (2.0 * (1.0 + nu));
    let c0 = lam + 2.0 * mu;
    [
        [c0, lam, lam, 0.0, 0.0, 0.0],
        [lam, c0, lam, 0.0, 0.0, 0.0],
        [lam, lam, c0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, mu, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, mu, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, mu],
    ]
}

fn strain_disp_b(xi: f64, eta: f64, zeta: f64, hx: f64, hy: f64, hz: f64) -> [[f64; 24]; 6] {
    let mut b = [[0.0_f64; 24]; 6];
    let inv_x = 2.0 / hx;
    let inv_y = 2.0 / hy;
    let inv_z = 2.0 / hz;
    for (i, &(sx, sy, sz)) in HEX_SIGNS.iter().enumerate() {
        let dnx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * inv_x;
        let dny = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * inv_y;
        let dnz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * inv_z;
        let col = 3 * i;
        b[0][col] = dnx;
        b[1][col + 1] = dny;
        b[2][col + 2] = dnz;
        b[3][col] = dny;
        b[3][col + 1] = dnx;
        b[4][col + 1] = dnz;
        b[4][col + 2] = dny;
        b[5][col] = dnz;
        b[5][col + 2] = dnx;
    }
    b
}

fn hex_element_stiffness(hx: f64, hy: f64, hz: f64, d_mat: &[[f64; 6]; 6]) -> [[f64; 24]; 24] {
    let mut ke = [[0.0_f64; 24]; 24];
    let gp = 1.0 / 3.0_f64.sqrt();
    let coords = [-gp, gp];
    let det_j = 0.125 * hx * hy * hz;
    for &xi in &coords {
        for &eta in &coords {
            for &zeta in &coords {
                let b = strain_disp_b(xi, eta, zeta, hx, hy, hz);
                let mut db = [[0.0_f64; 24]; 6];
                for r in 0..6 {
                    for c in 0..24 {
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += d_mat[r][k] * b[k][c];
                        }
                        db[r][c] = s;
                    }
                }
                for r in 0..24 {
                    for c in r..24 {
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += b[k][r] * db[k][c];
                        }
                        let v = s * det_j;
                        ke[r][c] += v;
                        if r != c {
                            ke[c][r] += v;
                        }
                    }
                }
            }
        }
    }
    ke
}

fn point_inside_tris(p: Vec3, tris: &[(Vec3, Vec3, Vec3)]) -> bool {
    let dir = Vec3::new(1.0, 1.317e-4, 2.719e-4).normalized();
    let mut hits = 0usize;
    for &(v0, v1, v2) in tris {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = dir.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-12 {
            continue;
        }
        let f = 1.0 / a;
        let s = p - v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = f * dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * e2.dot(q);
        if t > 1e-9 {
            hits += 1;
        }
    }
    hits % 2 == 1
}

/// Run a static linear-elastic 3D FEM stress and deflection check on `mesh`.
pub fn solve_static_fem(mesh: &PolyMesh, opts: &FemOptions) -> Result<FemReport> {
    if mesh.faces.is_empty() {
        return Err(FemError::InvalidParam("mesh has no faces".into()));
    }
    if opts.fixed == opts.load_face {
        return Err(FemError::InvalidParam(
            "fixed support face and load face must be different".into(),
        ));
    }
    if !opts.scale_to_mm.is_finite() || opts.scale_to_mm <= 1e-9 {
        return Err(FemError::InvalidParam("scale_to_mm must be > 0".into()));
    }
    if !opts.force_n.iter().all(|v| v.is_finite()) {
        return Err(FemError::InvalidParam("force_n must be finite".into()));
    }
    let f_mag = (opts.force_n[0].powi(2) + opts.force_n[1].powi(2) + opts.force_n[2].powi(2)).sqrt();
    if f_mag < 1e-12 {
        return Err(FemError::InvalidParam("applied force cannot be zero".into()));
    }
    let mat = lookup_material(&opts.material)?;
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Err(FemError::InvalidParam("mesh has invalid bounding box".into()));
    }

    let s = opts.scale_to_mm;
    let min_p = bb.min * s;
    let sz = bb.size() * s;
    let max_dim = sz.x.max(sz.y).max(sz.z);
    if max_dim < 1e-6 {
        return Err(FemError::InvalidParam("degenerate zero-size mesh".into()));
    }

    let max_cells = opts.max_grid_cells.clamp(4, 48);
    let min_cells = opts.min_grid_cells.clamp(2, 8);
    let nx = ((sz.x / max_dim) * (max_cells as f64))
        .round()
        .max(min_cells as f64) as usize;
    let ny = ((sz.y / max_dim) * (max_cells as f64))
        .round()
        .max(min_cells as f64) as usize;
    let nz = ((sz.z / max_dim) * (max_cells as f64))
        .round()
        .max(min_cells as f64) as usize;
    let hx = sz.x / (nx as f64);
    let hy = sz.y / (ny as f64);
    let hz = sz.z / (nz as f64);

    let mut tris: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(mesh.faces.len() * 2);
    for f in &mesh.faces {
        if f.verts.len() < 3 {
            continue;
        }
        let v0 = mesh.verts[f.verts[0]] * s;
        for k in 1..f.verts.len() - 1 {
            tris.push((v0, mesh.verts[f.verts[k]] * s, mesh.verts[f.verts[k + 1]] * s));
        }
    }

    let mut node_map: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut node_grid_pos: Vec<(usize, usize, usize)> = Vec::new();
    let mut elements: Vec<[usize; 8]> = Vec::new();

    let mut get_node = |ix: usize, iy: usize, iz: usize| -> usize {
        if let Some(&id) = node_map.get(&(ix, iy, iz)) {
            id
        } else {
            let id = node_grid_pos.len();
            node_map.insert((ix, iy, iz), id);
            node_grid_pos.push((ix, iy, iz));
            id
        }
    };

    for ix in 0..nx {
        let cx = min_p.x + (ix as f64 + 0.5) * hx;
        for iy in 0..ny {
            let cy = min_p.y + (iy as f64 + 0.5) * hy;
            for iz in 0..nz {
                let cz = min_p.z + (iz as f64 + 0.5) * hz;
                if point_inside_tris(Vec3::new(cx, cy, cz), &tris) {
                    let en = [
                        get_node(ix, iy, iz),
                        get_node(ix + 1, iy, iz),
                        get_node(ix + 1, iy + 1, iz),
                        get_node(ix, iy + 1, iz),
                        get_node(ix, iy, iz + 1),
                        get_node(ix + 1, iy, iz + 1),
                        get_node(ix + 1, iy + 1, iz + 1),
                        get_node(ix, iy + 1, iz + 1),
                    ];
                    elements.push(en);
                }
            }
        }
    }

    if elements.is_empty() {
        return Err(FemError::Solver(
            "voxelization produced 0 solid elements (mesh may be open or too thin for grid)".into(),
        ));
    }

    let n_nodes = node_grid_pos.len();
    let n_dof = n_nodes * 3;
    let on_plane = |pos: (usize, usize, usize), plane: BoundaryPlane| -> bool {
        match plane {
            BoundaryPlane::MinX => pos.0 == 0,
            BoundaryPlane::MaxX => pos.0 == nx,
            BoundaryPlane::MinY => pos.1 == 0,
            BoundaryPlane::MaxY => pos.1 == ny,
            BoundaryPlane::MinZ => pos.2 == 0,
            BoundaryPlane::MaxZ => pos.2 == nz,
        }
    };

    let mut fixed_dof = vec![false; n_dof];
    let mut fixed_nodes = 0usize;
    let mut load_nodes = Vec::new();
    for (nid, &pos) in node_grid_pos.iter().enumerate() {
        if on_plane(pos, opts.fixed) {
            fixed_dof[3 * nid] = true;
            fixed_dof[3 * nid + 1] = true;
            fixed_dof[3 * nid + 2] = true;
            fixed_nodes += 1;
        }
        if on_plane(pos, opts.load_face) {
            load_nodes.push(nid);
        }
    }
    if fixed_nodes == 0 {
        return Err(FemError::Solver(
            "no active mesh nodes found on fixed boundary plane".into(),
        ));
    }
    if load_nodes.is_empty() {
        return Err(FemError::Solver(
            "no active mesh nodes found on loaded boundary plane".into(),
        ));
    }

    let mut f = vec![0.0_f64; n_dof];
    let n_load = load_nodes.len() as f64;
    for &nid in &load_nodes {
        if !fixed_dof[3 * nid] {
            f[3 * nid] += opts.force_n[0] / n_load;
            f[3 * nid + 1] += opts.force_n[1] / n_load;
            f[3 * nid + 2] += opts.force_n[2] / n_load;
        }
    }

    let d_mat = constitutive_d(mat.youngs_modulus_mpa, mat.poissons_ratio);
    let ke = hex_element_stiffness(hx, hy, hz, &d_mat);

    let mut diag = vec![0.0_f64; n_dof];
    for el in &elements {
        for (a, &nid) in el.iter().enumerate() {
            let base_g = 3 * nid;
            let base_l = 3 * a;
            diag[base_g] += ke[base_l][base_l];
            diag[base_g + 1] += ke[base_l + 1][base_l + 1];
            diag[base_g + 2] += ke[base_l + 2][base_l + 2];
        }
    }
    let inv_diag: Vec<f64> = diag
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            if fixed_dof[i] || d.abs() < 1e-18 {
                0.0
            } else {
                1.0 / d
            }
        })
        .collect();

    let matvec = |p: &[f64], out: &mut [f64]| {
        out.fill(0.0);
        let mut pe = [0.0_f64; 24];
        for el in &elements {
            for a in 0..8 {
                let g = 3 * el[a];
                pe[3 * a] = p[g];
                pe[3 * a + 1] = p[g + 1];
                pe[3 * a + 2] = p[g + 2];
            }
            for r in 0..24 {
                let mut sum = 0.0;
                for c in 0..24 {
                    sum += ke[r][c] * pe[c];
                }
                let g = 3 * el[r / 3] + (r % 3);
                out[g] += sum;
            }
        }
        for i in 0..n_dof {
            if fixed_dof[i] {
                out[i] = 0.0;
            }
        }
    };

    let mut u = vec![0.0_f64; n_dof];
    let mut r = f.clone();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(ri, di)| ri * di).collect();
    let mut p = z.clone();
    let mut ap = vec![0.0_f64; n_dof];

    let f_norm = f.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let max_iters = (n_dof * 4).clamp(400, 6000);
    let tol = 1e-7;
    let mut iters = 0usize;
    let mut rel_res = 1.0;

    for it in 1..=max_iters {
        iters = it;
        matvec(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 1e-24 {
            break;
        }
        let alpha = rz / pap;
        let mut r_sq = 0.0;
        for i in 0..n_dof {
            u[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        rel_res = r_sq.sqrt() / f_norm;
        if rel_res < tol {
            break;
        }
        let mut rz_new = 0.0;
        for i in 0..n_dof {
            z[i] = r[i] * inv_diag[i];
            rz_new += r[i] * z[i];
        }
        let beta = rz_new / rz.max(1e-30);
        for i in 0..n_dof {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    let mut max_disp = 0.0_f64;
    let mut max_disp_xyz = [0.0_f64; 3];
    for nid in 0..n_nodes {
        let dx = u[3 * nid];
        let dy = u[3 * nid + 1];
        let dz = u[3 * nid + 2];
        let mag = (dx * dx + dy * dy + dz * dz).sqrt();
        if mag > max_disp {
            max_disp = mag;
            max_disp_xyz = [dx, dy, dz];
        }
    }

    let b_center = strain_disp_b(0.0, 0.0, 0.0, hx, hy, hz);
    let mut max_vm = 0.0_f64;
    let mut ue = [0.0_f64; 24];
    for el in &elements {
        for a in 0..8 {
            let g = 3 * el[a];
            ue[3 * a] = u[g];
            ue[3 * a + 1] = u[g + 1];
            ue[3 * a + 2] = u[g + 2];
        }
        let mut strain = [0.0_f64; 6];
        for r_idx in 0..6 {
            let mut s_val = 0.0;
            for c_idx in 0..24 {
                s_val += b_center[r_idx][c_idx] * ue[c_idx];
            }
            strain[r_idx] = s_val;
        }
        let mut stress = [0.0_f64; 6];
        for r_idx in 0..6 {
            let mut s_val = 0.0;
            for c_idx in 0..6 {
                s_val += d_mat[r_idx][c_idx] * strain[c_idx];
            }
            stress[r_idx] = s_val;
        }
        let (sx, sy, sz_s, txy, tyz, tzx) = (
            stress[0], stress[1], stress[2], stress[3], stress[4], stress[5],
        );
        let vm = (0.5 * ((sx - sy).powi(2) + (sy - sz_s).powi(2) + (sz_s - sx).powi(2))
            + 3.0 * (txy * txy + tyz * tyz + tzx * tzx))
            .max(0.0)
            .sqrt();
        max_vm = max_vm.max(vm);
    }

    let sf = if max_vm > 1e-12 {
        mat.yield_strength_mpa / max_vm
    } else {
        f64::INFINITY
    };
    let pass = sf >= opts.target_safety_factor;
    let summary = format!(
        "{}: max disp={:.4} mm, max von Mises={:.2} MPa (yield {:.0} MPa), SF={:.2} (target {:.2}) -> {}",
        mat.name,
        max_disp,
        max_vm,
        mat.yield_strength_mpa,
        sf,
        opts.target_safety_factor,
        if pass { "PASS" } else { "FAIL" }
    );

    Ok(FemReport {
        material: mat.id.to_string(),
        grid_dims: [nx, ny, nz],
        active_elements: elements.len(),
        active_nodes: n_nodes,
        dof_count: n_dof,
        pcg_iterations: iters,
        relative_residual: rel_res,
        max_displacement_mm: max_disp,
        max_displacement_xyz_mm: max_disp_xyz,
        max_von_mises_mpa: max_vm,
        yield_strength_mpa: mat.yield_strength_mpa,
        safety_factor: sf,
        target_safety_factor: opts.target_safety_factor,
        pass,
        summary,
    })
}
