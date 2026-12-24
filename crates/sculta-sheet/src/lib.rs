//! `sculta-sheet`: Opt-in pure-Rust sheet metal bend math, layered R12 DXF flat-pattern unfold,
//! and analytic watertight 3D folding (`Plane` + `Cylinder` surfaces) for Sculta (#370).

use sculta_core::analytic::{AnalyticSurface, SurfaceRef};
use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::{PolyMesh, Unit};
use serde::{Deserialize, Serialize};
use smallvec::smallvec;
use std::f64::consts::PI;

#[derive(Debug, thiserror::Error)]
pub enum SheetError {
    #[error("invalid sheet parameter: {0}")]
    InvalidParam(String),
    #[error("unknown sheet material '{0}'")]
    UnknownMaterial(String),
    #[error("geometry error: {0}")]
    Geometry(String),
}

pub type Result<T> = std::result::Result<T, SheetError>;

/// Built-in sheet metal material properties for bend allowance & manufacturability checks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SheetMaterial {
    pub id: &'static str,
    pub name: &'static str,
    pub default_k_factor: f64,
    pub min_bend_radius_ratio: f64,
    pub density_g_cm3: f64,
}

const MATERIALS: &[SheetMaterial] = &[
    SheetMaterial {
        id: "alu5052",
        name: "Aluminum 5052-H32",
        default_k_factor: 0.40,
        min_bend_radius_ratio: 1.0,
        density_g_cm3: 2.68,
    },
    SheetMaterial {
        id: "alu6061",
        name: "Aluminum 6061-T6",
        default_k_factor: 0.42,
        min_bend_radius_ratio: 1.5,
        density_g_cm3: 2.70,
    },
    SheetMaterial {
        id: "mild_steel",
        name: "Cold-Rolled Mild Steel (1018)",
        default_k_factor: 0.44,
        min_bend_radius_ratio: 1.0,
        density_g_cm3: 7.87,
    },
    SheetMaterial {
        id: "stainless304",
        name: "Stainless Steel 304",
        default_k_factor: 0.45,
        min_bend_radius_ratio: 1.5,
        density_g_cm3: 8.00,
    },
    SheetMaterial {
        id: "copper",
        name: "Copper C110",
        default_k_factor: 0.38,
        min_bend_radius_ratio: 0.8,
        density_g_cm3: 8.96,
    },
    SheetMaterial {
        id: "brass",
        name: "Brass C260",
        default_k_factor: 0.40,
        min_bend_radius_ratio: 1.0,
        density_g_cm3: 8.53,
    },
];

/// List all built-in sheet metal materials.
#[must_use]
pub fn list_materials() -> &'static [SheetMaterial] {
    MATERIALS
}

/// Look up a built-in sheet metal material by ID (case-insensitive).
pub fn lookup_material(id: &str) -> Result<SheetMaterial> {
    let key = id.trim().to_ascii_lowercase();
    MATERIALS
        .iter()
        .copied()
        .find(|m| m.id == key)
        .ok_or_else(|| SheetError::UnknownMaterial(id.to_string()))
}

/// Bend calculation outputs (standard DIN 6935 / Machinery's Handbook formulas).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BendCalc {
    pub thickness: f64,
    pub inside_radius: f64,
    pub angle_deg: f64,
    pub k_factor: f64,
    pub neutral_radius: f64,
    pub bend_allowance: f64,
    pub outside_setback: f64,
    pub bend_deduction: f64,
}

/// Compute Bend Allowance (BA), Outside Setback (OSSB), and Bend Deduction (BD)
/// for a sheet bend of `thickness`, `inside_radius`, `angle_deg` (`0 < angle < 180`), and `k_factor`.
pub fn compute_bend(
    thickness: f64,
    inside_radius: f64,
    angle_deg: f64,
    k_factor: f64,
) -> Result<BendCalc> {
    if !thickness.is_finite() || thickness <= 1e-6 {
        return Err(SheetError::InvalidParam(format!(
            "thickness must be > 0 (got {thickness})"
        )));
    }
    if !inside_radius.is_finite() || inside_radius <= 1e-6 {
        return Err(SheetError::InvalidParam(format!(
            "inside_radius must be > 0 (got {inside_radius})"
        )));
    }
    let abs_ang = angle_deg.abs();
    if !abs_ang.is_finite() || abs_ang <= 1e-3 || abs_ang >= 179.5 {
        return Err(SheetError::InvalidParam(format!(
            "angle_deg magnitude must be in (0, 179.5) (got {angle_deg})"
        )));
    }
    if !k_factor.is_finite() || !(0.05..=0.95).contains(&k_factor) {
        return Err(SheetError::InvalidParam(format!(
            "k_factor must be in [0.05, 0.95] (got {k_factor})"
        )));
    }
    let neutral_radius = inside_radius + k_factor * thickness;
    let rad = abs_ang.to_radians();
    let bend_allowance = rad * neutral_radius;
    let outside_setback = (inside_radius + thickness) * (0.5 * rad).tan();
    let bend_deduction = 2.0 * outside_setback - bend_allowance;
    Ok(BendCalc {
        thickness,
        inside_radius,
        angle_deg: abs_ang,
        k_factor,
        neutral_radius,
        bend_allowance,
        outside_setback,
        bend_deduction,
    })
}

/// Which edge of the rectangular base plate a flange attaches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlangeEdge {
    East,
    West,
    North,
    South,
}

/// A bent flange attached along one edge of the base plate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BendFlange {
    pub edge: FlangeEdge,
    /// Outside flange leg length measured from the outer mold line.
    pub length: f64,
    /// Bend angle in degrees: positive = bends upward (+Z), negative = bends downward (-Z).
    #[serde(default = "default_90")]
    pub angle_deg: f64,
    /// Optional override for inside bend radius (defaults to part `bend_radius`).
    #[serde(default)]
    pub bend_radius: Option<f64>,
}

fn default_90() -> f64 {
    90.0
}

/// Circular mounting hole or cutout on the base plate (coordinates relative to base plate center).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SheetHole {
    pub x: f64,
    pub y: f64,
    pub diameter: f64,
}

/// Declarative sheet metal part specification (units in mm).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SheetPart {
    pub name: String,
    pub width: f64,
    pub depth: f64,
    pub thickness: f64,
    pub bend_radius: f64,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub k_factor: Option<f64>,
    #[serde(default)]
    pub flanges: Vec<BendFlange>,
    #[serde(default)]
    pub holes: Vec<SheetHole>,
}

impl SheetPart {
    /// Resolve effective K-factor (explicit > material default > 0.42).
    pub fn effective_k_factor(&self) -> Result<f64> {
        if let Some(k) = self.k_factor {
            if !k.is_finite() || !(0.05..=0.95).contains(&k) {
                return Err(SheetError::InvalidParam(format!(
                    "k_factor must be in [0.05, 0.95] (got {k})"
                )));
            }
            return Ok(k);
        }
        if let Some(ref mat_id) = self.material {
            return Ok(lookup_material(mat_id)?.default_k_factor);
        }
        Ok(0.42)
    }

    fn validate(&self) -> Result<f64> {
        if !self.width.is_finite() || self.width <= 1e-3 || !self.depth.is_finite() || self.depth <= 1e-3 {
            return Err(SheetError::InvalidParam("width and depth must be > 0".into()));
        }
        if !self.thickness.is_finite() || self.thickness <= 1e-3 {
            return Err(SheetError::InvalidParam("thickness must be > 0".into()));
        }
        if !self.bend_radius.is_finite() || self.bend_radius <= 1e-3 {
            return Err(SheetError::InvalidParam("bend_radius must be > 0".into()));
        }
        let k = self.effective_k_factor()?;
        for f in &self.flanges {
            let r = f.bend_radius.unwrap_or(self.bend_radius);
            let calc = compute_bend(self.thickness, r, f.angle_deg, k)?;
            if !f.length.is_finite() || f.length <= calc.outside_setback + 1e-3 {
                return Err(SheetError::InvalidParam(format!(
                    "flange on {:?} length {:.3} must exceed outside setback {:.3}",
                    f.edge, f.length, calc.outside_setback
                )));
            }
        }
        for h in &self.holes {
            if !h.diameter.is_finite() || h.diameter <= 1e-3 {
                return Err(SheetError::InvalidParam("hole diameter must be > 0".into()));
            }
        }
        Ok(k)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BendDirection {
    Up,
    Down,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatBendLine {
    pub edge: FlangeEdge,
    pub direction: BendDirection,
    pub angle_deg: f64,
    pub radius: f64,
    pub bend_allowance: f64,
    pub start: [f64; 2],
    pub end: [f64; 2],
}

/// Unfolded flat-pattern geometry ready for laser/waterjet cutting and press-brake bending.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatPattern {
    pub name: String,
    pub thickness: f64,
    pub k_factor: f64,
    pub flat_width: f64,
    pub flat_depth: f64,
    pub cut_perimeter: f64,
    pub outer_contour: Vec<[f64; 2]>,
    pub bend_lines: Vec<FlatBendLine>,
    pub holes: Vec<SheetHole>,
}

impl FlatPattern {
    /// Emit an AutoCAD R12 DXF string with standard laser/brake layers:
    /// `CUT`, `HOLE`, `BEND_UP`, and `BEND_DOWN`.
    #[must_use]
    pub fn to_r12_dxf(&self) -> String {
        let mut s = String::with_capacity(4096);
        // Header + Layers table
        s.push_str("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");
        s.push_str("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n4\n");
        for (layer, color) in [("CUT", 7), ("HOLE", 3), ("BEND_UP", 1), ("BEND_DOWN", 5)] {
            s.push_str(&format!(
                "0\nLAYER\n2\n{layer}\n70\n0\n62\n{color}\n6\nCONTINUOUS\n"
            ));
        }
        s.push_str("0\nENDTAB\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n");

        // Outer cut contour as closed segments on layer CUT
        let n = self.outer_contour.len();
        for i in 0..n {
            let a = self.outer_contour[i];
            let b = self.outer_contour[(i + 1) % n];
            s.push_str(&format!(
                "0\nLINE\n8\nCUT\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n11\n{:.6}\n21\n{:.6}\n31\n0.0\n",
                a[0], a[1], b[0], b[1]
            ));
        }

        // Holes as CIRCLE entities on layer HOLE
        for h in &self.holes {
            s.push_str(&format!(
                "0\nCIRCLE\n8\nHOLE\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n40\n{:.6}\n",
                h.x,
                h.y,
                h.diameter * 0.5
            ));
        }

        // Bend centerlines on layer BEND_UP / BEND_DOWN
        for bl in &self.bend_lines {
            let layer = match bl.direction {
                BendDirection::Up => "BEND_UP",
                BendDirection::Down => "BEND_DOWN",
            };
            s.push_str(&format!(
                "0\nLINE\n8\n{layer}\n10\n{:.6}\n20\n{:.6}\n30\n0.0\n11\n{:.6}\n21\n{:.6}\n31\n0.0\n",
                bl.start[0], bl.start[1], bl.end[0], bl.end[1]
            ));
        }

        s.push_str("0\nENDSEC\n0\nEOF\n");
        s
    }
}

/// Unfold a [`SheetPart`] into an exact K-factor flat pattern with bend centerlines and corner reliefs.
pub fn unfold(part: &SheetPart) -> Result<FlatPattern> {
    let k = part.validate()?;
    let hw = part.width * 0.5;
    let hd = part.depth * 0.5;

    let mut ext_e = 0.0;
    let mut ext_w = 0.0;
    let mut ext_n = 0.0;
    let mut ext_s = 0.0;
    let mut bend_lines = Vec::new();

    for f in &part.flanges {
        let r = f.bend_radius.unwrap_or(part.bend_radius);
        let calc = compute_bend(part.thickness, r, f.angle_deg, k)?;
        let straight_leg = f.length - calc.outside_setback;
        // Flat extension past the base plate's outer mold line minus setback = BA + straight_leg - OSSB
        // Equivalently: flat length added beyond `(W/2 - OSSB)` is `BA + (L - OSSB)`, so beyond `W/2`
        // the outer edge moves out by `L - BD`!
        let flat_add = f.length - calc.bend_deduction;
        let dir = if f.angle_deg >= 0.0 {
            BendDirection::Up
        } else {
            BendDirection::Down
        };
        let bend_center_offset = calc.outside_setback - 0.5 * calc.bend_allowance;
        match f.edge {
            FlangeEdge::East => {
                ext_e = flat_add.max(straight_leg);
                let bx = hw - bend_center_offset;
                bend_lines.push(FlatBendLine {
                    edge: f.edge,
                    direction: dir,
                    angle_deg: f.angle_deg.abs(),
                    radius: r,
                    bend_allowance: calc.bend_allowance,
                    start: [bx, -hd],
                    end: [bx, hd],
                });
            }
            FlangeEdge::West => {
                ext_w = flat_add.max(straight_leg);
                let bx = -hw + bend_center_offset;
                bend_lines.push(FlatBendLine {
                    edge: f.edge,
                    direction: dir,
                    angle_deg: f.angle_deg.abs(),
                    radius: r,
                    bend_allowance: calc.bend_allowance,
                    start: [bx, -hd],
                    end: [bx, hd],
                });
            }
            FlangeEdge::North => {
                ext_n = flat_add.max(straight_leg);
                let by = hd - bend_center_offset;
                bend_lines.push(FlatBendLine {
                    edge: f.edge,
                    direction: dir,
                    angle_deg: f.angle_deg.abs(),
                    radius: r,
                    bend_allowance: calc.bend_allowance,
                    start: [-hw, by],
                    end: [hw, by],
                });
            }
            FlangeEdge::South => {
                ext_s = flat_add.max(straight_leg);
                let by = -hd + bend_center_offset;
                bend_lines.push(FlatBendLine {
                    edge: f.edge,
                    direction: dir,
                    angle_deg: f.angle_deg.abs(),
                    radius: r,
                    bend_allowance: calc.bend_allowance,
                    start: [-hw, by],
                    end: [hw, by],
                });
            }
        }
    }

    // Build cross-shaped / rectangular outer contour with clean corner cutouts when adjacent edges bend.
    let mut contour: Vec<[f64; 2]> = Vec::new();
    let push_pt = |c: &mut Vec<[f64; 2]>, p: [f64; 2]| {
        if let Some(&last) = c.last() {
            if (last[0] - p[0]).hypot(last[1] - p[1]) < 1e-9 {
                return;
            }
        }
        c.push(p);
    };
    // Trace CCW starting from South-West corner
    push_pt(&mut contour, [-hw, -hd - ext_s]);
    push_pt(&mut contour, [hw, -hd - ext_s]);
    if ext_s > 0.0 && ext_e > 0.0 {
        push_pt(&mut contour, [hw, -hd]);
    }
    push_pt(&mut contour, [hw + ext_e, -hd]);
    push_pt(&mut contour, [hw + ext_e, hd]);
    if ext_e > 0.0 && ext_n > 0.0 {
        push_pt(&mut contour, [hw, hd]);
    }
    push_pt(&mut contour, [hw, hd + ext_n]);
    push_pt(&mut contour, [-hw, hd + ext_n]);
    if ext_n > 0.0 && ext_w > 0.0 {
        push_pt(&mut contour, [-hw, hd]);
    }
    push_pt(&mut contour, [-hw - ext_w, hd]);
    push_pt(&mut contour, [-hw - ext_w, -hd]);
    if ext_w > 0.0 && ext_s > 0.0 {
        push_pt(&mut contour, [-hw, -hd]);
    }

    let mut cut_perimeter = 0.0;
    for i in 0..contour.len() {
        let a = contour[i];
        let b = contour[(i + 1) % contour.len()];
        cut_perimeter += (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    for h in &part.holes {
        cut_perimeter += PI * h.diameter;
    }

    Ok(FlatPattern {
        name: part.name.clone(),
        thickness: part.thickness,
        k_factor: k,
        flat_width: part.width + ext_e + ext_w,
        flat_depth: part.depth + ext_n + ext_s,
        cut_perimeter,
        outer_contour: contour,
        bend_lines,
        holes: part.holes.clone(),
    })
}

/// Output of folding a [`SheetPart`] into a watertight 3D solid with exact analytic surfaces.
#[derive(Debug, Clone)]
pub struct FoldedSheet {
    pub mesh: PolyMesh,
    pub analytic_cylinders: usize,
    pub analytic_planes: usize,
    pub watertight: bool,
    pub volume_mm3: f64,
}

impl FoldedSheet {
    /// Export the folded solid to analytic ISO 10303-21 AP214 STEP bytes (in mm).
    pub fn to_step_bytes(&self) -> Result<Vec<u8>> {
        sculta_core::export::write_step_bytes_with_unit(&self.mesh, Unit::Millimeter)
            .map_err(SheetError::Geometry)
    }
}

struct FlangeGeom {
    edge_pos: f64,
    sign_x: f64, // +1.0 for East/North, -1.0 for West/South
    span_min: f64,
    span_max: f64,
    thickness: f64,
    r_in: f64,
    length: f64,
    angle_deg: f64,
    swap_xy: bool, // false for East/West (bend axis Y), true for North/South (bend axis X)
}

/// Build an extruded sheet-metal flange strip (cylindrical bend + straight leg) along `axis`
/// with exact `AnalyticSurface::Plane` and `AnalyticSurface::Cylinder` surface tags.
fn make_bent_flange_solid(g: FlangeGeom, op_id: u32) -> PolyMesh {
    let FlangeGeom {
        edge_pos,
        sign_x,
        span_min,
        span_max,
        thickness,
        r_in,
        length,
        angle_deg,
        swap_xy,
    } = g;
    let segs = 16usize;
    let abs_rad = angle_deg.abs().to_radians();
    let up = angle_deg >= 0.0;
    let r_out = r_in + thickness;
    let ossb = r_out * (0.5 * abs_rad).tan();
    let straight_len = (length - ossb).max(0.05);

    // Bend center in 2D (u, z) where u is outward perpendicular to the edge:
    // Base plate occupies u <= u_tangent, z in [0, thickness].
    let u_tan = edge_pos - sign_x * ossb;
    let (cz, z_inner_base) = if up {
        (thickness + r_in, thickness)
    } else {
        (-r_in, 0.0)
    };
    let cu = u_tan;

    // Sample inner and outer arcs from angle 0 (tangent to base) to `abs_rad`.
    let mut inner_pts = Vec::with_capacity(segs + 2);
    let mut outer_pts = Vec::with_capacity(segs + 2);
    for i in 0..=segs {
        let th = abs_rad * (i as f64) / (segs as f64);
        let (s, c) = th.sin_cos();
        let (iu, iz, ou, oz) = if up {
            (
                cu + sign_x * r_in * s,
                cz - r_in * c,
                cu + sign_x * r_out * s,
                cz - r_out * c,
            )
        } else {
            (
                cu + sign_x * r_in * s,
                cz + r_in * c,
                cu + sign_x * r_out * s,
                cz + r_out * c,
            )
        };
        inner_pts.push((iu, iz));
        outer_pts.push((ou, oz));
    }
    // Straight leg tangent direction at end of arc:
    let (s_end, c_end) = abs_rad.sin_cos();
    let (tu, tz) = if up {
        (sign_x * c_end, s_end)
    } else {
        (sign_x * c_end, -s_end)
    };
    let last_in = inner_pts[segs];
    let last_out = outer_pts[segs];
    inner_pts.push((last_in.0 + tu * straight_len, last_in.1 + tz * straight_len));
    outer_pts.push((
        last_out.0 + tu * straight_len,
        last_out.1 + tz * straight_len,
    ));

    // Also include a small overlap anchor back into the base plate so boolean union is clean
    // (no grazing coplanar seam).
    let overlap = (thickness * 0.5).min(ossb * 0.5).max(0.2);
    let anchor_u = u_tan - sign_x * overlap;
    let z_outer_base = if up { 0.0 } else { thickness };

    let mut profile: Vec<(f64, f64)> = Vec::with_capacity(2 * segs + 6);
    profile.push((anchor_u, z_inner_base));
    for &p in &inner_pts {
        profile.push(p);
    }
    for &p in outer_pts.iter().rev() {
        profile.push(p);
    }
    profile.push((anchor_u, z_outer_base));

    // Build closed prism extruded along `v in [span_min, span_max]`.
    let to_3d = |u: f64, v: f64, z: f64| -> Vec3 {
        if swap_xy {
            Vec3::new(v, u, z)
        } else {
            Vec3::new(u, v, z)
        }
    };
    let n = profile.len();
    let mut m = PolyMesh::new();
    let mut bot_idx = Vec::with_capacity(n);
    let mut top_idx = Vec::with_capacity(n);
    for &(u, z) in &profile {
        bot_idx.push(m.add_vert(to_3d(u, span_min, z)));
        top_idx.push(m.add_vert(to_3d(u, span_max, z)));
    }

    // Register exact analytic cylinder records for inner and outer bend fillets.
    let cyl_origin = to_3d(cu, 0.5 * (span_min + span_max), cz);
    let cyl_axis = if swap_xy { Vec3::X } else { Vec3::Y };
    let inner_cyl_id = m.surfaces.len() as u32;
    m.surfaces
        .push(AnalyticSurface::cylinder(cyl_origin, cyl_axis, r_in));
    let outer_cyl_id = m.surfaces.len() as u32;
    m.surfaces
        .push(AnalyticSurface::cylinder(cyl_origin, cyl_axis, r_out));

    // Side quads around profile perimeter.
    // Profile indices:
    //   0: anchor_inner
    //   1..=segs+1: inner arc (segs segments: 1->2 .. segs->segs+1)
    //   segs+1 -> segs+2: inner straight leg
    //   segs+2 -> segs+3: tip end face
    //   segs+3 -> segs+4: outer straight leg
    //   segs+4 ..= 2*segs+4: outer arc (segs segments)
    //   2*segs+4 -> 2*segs+5: anchor outer
    let inner_arc_start = 1usize;
    let inner_arc_end = 1 + segs;
    let outer_arc_start = segs + 4;
    let outer_arc_end = outer_arc_start + segs;

    for i in 0..n {
        let j = (i + 1) % n;
        let fi = m.add_face(
            smallvec![bot_idx[i], bot_idx[j], top_idx[j], top_idx[i]],
            op_id,
            Some("bend"),
        );
        if i >= inner_arc_start && i < inner_arc_end {
            m.faces[fi].surface = Some(SurfaceRef::new(inner_cyl_id, false));
        } else if i >= outer_arc_start && i < outer_arc_end {
            m.faces[fi].surface = Some(SurfaceRef::new(outer_cyl_id, true));
        } else {
            let p0 = m.verts[bot_idx[i]];
            let n_face = m.face_normal(fi).normalized();
            if n_face.len_sq() > 1e-12 {
                let sid = m.surfaces.len() as u32;
                m.surfaces.push(AnalyticSurface::plane(p0, n_face));
                m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
            }
        }
    }

    // End caps (triangulated cleanly along the inner/outer strip so non-convex bends triangulate without ears).
    // Fan across pairs: (anchor_in, anchor_out) -> (inner[0], outer[0]) -> ... -> (inner[last], outer[last])
    let n_strip = inner_pts.len();
    let cap_n_min = if swap_xy { -Vec3::X } else { -Vec3::Y };
    let cap_n_max = -cap_n_min;
    let sid_min = m.surfaces.len() as u32;
    m.surfaces
        .push(AnalyticSurface::plane(to_3d(cu, span_min, cz), cap_n_min));
    let sid_max = m.surfaces.len() as u32;
    m.surfaces
        .push(AnalyticSurface::plane(to_3d(cu, span_max, cz), cap_n_max));

    let pair_in = |k: usize| -> usize { k }; // 0 = anchor_in, 1..=n_strip = inner_pts
    let pair_out = |k: usize| -> usize { n - 1 - k }; // 0 = anchor_out, 1..=n_strip = outer_pts
    for k in 0..n_strip {
        let i0 = pair_in(k);
        let i1 = pair_in(k + 1);
        let o0 = pair_out(k);
        let o1 = pair_out(k + 1);
        let f1 = m.add_face(
            smallvec![bot_idx[i0], bot_idx[o0], bot_idx[o1], bot_idx[i1]],
            op_id,
            Some("side"),
        );
        m.faces[f1].surface = Some(SurfaceRef::new(sid_min, true));
        let f2 = m.add_face(
            smallvec![top_idx[i0], top_idx[i1], top_idx[o1], top_idx[o0]],
            op_id,
            Some("side"),
        );
        m.faces[f2].surface = Some(SurfaceRef::new(sid_max, true));
    }

    m.ensure_outward_winding();
    // Re-align surface sense with final outward face normals.
    for fi in 0..m.faces.len() {
        let fn_unit = m.face_normal(fi).normalized();
        if fn_unit.len_sq() < 1e-12 {
            continue;
        }
        if let Some(sref) = m.faces[fi].surface {
            let sid = sref.id as usize;
            if let Some(AnalyticSurface::Plane { normal, .. }) = m.surfaces.get(sid) {
                let same = normal.dot(fn_unit) >= 0.0;
                m.faces[fi].surface = Some(SurfaceRef::new(sref.id, same));
            } else if let Some(AnalyticSurface::Cylinder { origin, axis, .. }) = m.surfaces.get(sid)
            {
                let v0 = m.verts[m.faces[fi].verts[0]];
                let rel = v0 - *origin;
                let radial = (rel - *axis * rel.dot(*axis)).normalized();
                let same = radial.dot(fn_unit) >= 0.0;
                m.faces[fi].surface = Some(SurfaceRef::new(sref.id, same));
            }
        }
    }
    m
}

/// Fold a [`SheetPart`] into a watertight 3D solid with exact `AnalyticSurface::Plane` and
/// `AnalyticSurface::Cylinder` records ready for STEP / GLB / PNG export.
pub fn fold(part: &SheetPart) -> Result<FoldedSheet> {
    let k = part.validate()?;
    let hw = part.width * 0.5;
    let hd = part.depth * 0.5;

    // Trim base plate edges inward by OSSB where flanges attach so the cylindrical bends replace
    // the sharp edge seamlessly.
    let mut x_min = -hw;
    let mut x_max = hw;
    let mut y_min = -hd;
    let mut y_max = hd;
    let mut has_e = false;
    let mut has_w = false;
    let mut has_n = false;
    let mut has_s = false;
    for f in &part.flanges {
        let r = f.bend_radius.unwrap_or(part.bend_radius);
        let calc = compute_bend(part.thickness, r, f.angle_deg, k)?;
        match f.edge {
            FlangeEdge::East => {
                x_max = hw - calc.outside_setback;
                has_e = true;
            }
            FlangeEdge::West => {
                x_min = -hw + calc.outside_setback;
                has_w = true;
            }
            FlangeEdge::North => {
                y_max = hd - calc.outside_setback;
                has_n = true;
            }
            FlangeEdge::South => {
                y_min = -hd + calc.outside_setback;
                has_s = true;
            }
        }
    }
    if x_max <= x_min + 0.1 || y_max <= y_min + 0.1 {
        return Err(SheetError::InvalidParam(
            "base plate is too narrow for the requested bend radii/setbacks".into(),
        ));
    }

    let mut solid = sculta_core::primitives::make_box(x_max - x_min, y_max - y_min, part.thickness, 1);
    solid.translate(Vec3::new(
        0.5 * (x_min + x_max),
        0.5 * (y_min + y_max),
        0.5 * part.thickness,
    ));

    let corner_relief = part.bend_radius + part.thickness + 0.25;
    let mut op_id = 2u32;
    for f in &part.flanges {
        let r = f.bend_radius.unwrap_or(part.bend_radius);
        let flange_mesh = match f.edge {
            FlangeEdge::East => {
                let s0 = if has_s { -hd + corner_relief } else { -hd };
                let s1 = if has_n { hd - corner_relief } else { hd };
                make_bent_flange_solid(FlangeGeom { edge_pos: hw, sign_x: 1.0, span_min: s0, span_max: s1, thickness: part.thickness, r_in: r, length: f.length, angle_deg: f.angle_deg, swap_xy: false }, op_id)
            }
            FlangeEdge::West => {
                let s0 = if has_s { -hd + corner_relief } else { -hd };
                let s1 = if has_n { hd - corner_relief } else { hd };
                make_bent_flange_solid(FlangeGeom { edge_pos: -hw, sign_x: -1.0, span_min: s0, span_max: s1, thickness: part.thickness, r_in: r, length: f.length, angle_deg: f.angle_deg, swap_xy: false }, op_id)
            }
            FlangeEdge::North => {
                let s0 = if has_w { -hw + corner_relief } else { -hw };
                let s1 = if has_e { hw - corner_relief } else { hw };
                make_bent_flange_solid(FlangeGeom { edge_pos: hd, sign_x: 1.0, span_min: s0, span_max: s1, thickness: part.thickness, r_in: r, length: f.length, angle_deg: f.angle_deg, swap_xy: true }, op_id)
            }
            FlangeEdge::South => {
                let s0 = if has_w { -hw + corner_relief } else { -hw };
                let s1 = if has_e { hw - corner_relief } else { hw };
                make_bent_flange_solid(FlangeGeom { edge_pos: -hd, sign_x: -1.0, span_min: s0, span_max: s1, thickness: part.thickness, r_in: r, length: f.length, angle_deg: f.angle_deg, swap_xy: true }, op_id)
            }
        };
        op_id += 1;
        solid = boolean_op(&solid, &flange_mesh, BoolOp::Union, None, op_id)
            .map_err(SheetError::Geometry)?;
        op_id += 1;
    }

    // Subtract base-plate holes with analytic cylinders.
    for h in &part.holes {
        let mut cyl = sculta_core::primitives::make_cylinder(
            h.diameter * 0.5,
            part.thickness * 4.0,
            24,
            op_id,
        );
        cyl.translate(Vec3::new(h.x, h.y, 0.5 * part.thickness));
        op_id += 1;
        solid = boolean_op(&solid, &cyl, BoolOp::Difference, None, op_id)
            .map_err(SheetError::Geometry)?;
        op_id += 1;
    }

    let inv = sculta_core::MeshInvariants::compute(&solid);
    let analytic_cylinders = solid
        .surfaces
        .iter()
        .filter(|s| matches!(s, AnalyticSurface::Cylinder { .. }))
        .count();
    let analytic_planes = solid
        .surfaces
        .iter()
        .filter(|s| matches!(s, AnalyticSurface::Plane { .. }))
        .count();

    Ok(FoldedSheet {
        mesh: solid,
        analytic_cylinders,
        analytic_planes,
        watertight: inv.watertight && inv.non_manifold_edges == 0,
        volume_mm3: inv.volume,
    })
}
