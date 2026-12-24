//! Pure-Rust exporters across 20 formats: glTF 2.0 (`.glb`/`.gltf`), Wavefront (`.obj`),
//! binary/ASCII `.stl`, `.3mf`, binary/ASCII `.ply`, `.off`, OpenUSD (`.usda`/`.usdz`),
//! Collada (`.dae`), `.amf`, `.x3d`, VRML 2.0 (`.wrl`), MagicaVoxel (`.vox`), 3D/2D `.dxf`/`.svg`,
//! analytic B-Rep `.step`/`.stp`, and optional Blender CLI bridge (`.blend`/`.fbx`).

use crate::analytic::ortho_ref_dir;
use crate::math::Vec3;
use crate::mesh::{Material, PolyMesh, TangentMode, Texture};
use crate::units::Unit;
use smallvec::{smallvec, SmallVec};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

/// Convert a single sRGB channel `[0, 1]` to linear light (IEC 61966-2-1) for glTF 2.0 `baseColorFactor`.
#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single linear channel `[0, 1]` back to sRGB (IEC 61966-2-1) when importing glTF 2.0 colors.
#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert sRGB `[r, g, b, a]` (alpha stays linear per glTF 2.0) to linear `[r, g, b, a]`.
#[inline]
pub(crate) fn srgb_rgba_to_linear(rgba: [f32; 4]) -> [f32; 4] {
    [
        srgb_to_linear(rgba[0]),
        srgb_to_linear(rgba[1]),
        srgb_to_linear(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

/// Convert linear `[r, g, b, a]` (alpha stays linear per glTF 2.0) to sRGB `[r, g, b, a]`.
#[inline]
pub(crate) fn linear_rgba_to_srgb(rgba: [f32; 4]) -> [f32; 4] {
    [
        linear_to_srgb(rgba[0]),
        linear_to_srgb(rgba[1]),
        linear_to_srgb(rgba[2]),
        rgba[3].clamp(0.0, 1.0),
    ]
}

/// True when any packed vertex color has alpha < 1.0 (`u16::MAX`).
fn prim_has_translucent_vcolor(p: &PackedGlbPrim) -> bool {
    p.colors.iter().any(|c| c[3] < u16::MAX)
}

/// Neutral glTF 2.0 material with `alphaMode: "BLEND"` for primitives that carry
/// translucent `COLOR_0` vertex colors without an explicit `Material`.
fn build_vcolor_blend_material() -> serde_json::Value {
    serde_json::json!({
        "name": "vcolor_blend",
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.55
        },
        "alphaMode": "BLEND"
    })
}

/// Build a spec-compliant glTF 2.0 material JSON object from a Sculta `Material`.
/// Converts sRGB `color[0..3]` and `emissive[0..3]` to linear RGB per glTF 2.0,
/// emits `alphaMode: "BLEND"` whenever `color[3] < 1.0`, and records any used KHR
/// material extensions (`KHR_materials_transmission`, `KHR_materials_ior`,
/// `KHR_materials_emissive_strength`) in `used_extensions`.
fn build_gltf_material(
    mat: &Material,
    used_extensions: &mut BTreeSet<&'static str>,
) -> serde_json::Value {
    let base_color = srgb_rgba_to_linear(mat.color);
    let mut obj = serde_json::json!({
        "name": mat.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": base_color,
            "metallicFactor": mat.metallic.clamp(0.0, 1.0),
            "roughnessFactor": mat.roughness.clamp(0.0, 1.0)
        }
    });
    if mat.is_alpha_blended() {
        obj["alphaMode"] = serde_json::json!("BLEND");
    }
    if mat.double_sided {
        obj["doubleSided"] = serde_json::json!(true);
    }
    let mut mat_exts = serde_json::Map::new();
    if mat.has_emissive() {
        let em = [
            srgb_to_linear(mat.emissive[0]),
            srgb_to_linear(mat.emissive[1]),
            srgb_to_linear(mat.emissive[2]),
        ];
        obj["emissiveFactor"] = serde_json::json!(em);
        if (mat.emissive_strength - 1.0).abs() > 1e-4 {
            used_extensions.insert("KHR_materials_emissive_strength");
            mat_exts.insert(
                "KHR_materials_emissive_strength".into(),
                serde_json::json!({ "emissiveStrength": mat.emissive_strength.max(0.0) }),
            );
        }
    }
    let trans = mat.transmission.clamp(0.0, 1.0);
    if trans > 1e-4 {
        used_extensions.insert("KHR_materials_transmission");
        mat_exts.insert(
            "KHR_materials_transmission".into(),
            serde_json::json!({ "transmissionFactor": trans }),
        );
    }
    let ior = mat.ior.clamp(1.0, 3.0);
    if (ior - 1.5).abs() > 1e-4 {
        used_extensions.insert("KHR_materials_ior");
        mat_exts.insert(
            "KHR_materials_ior".into(),
            serde_json::json!({ "ior": ior }),
        );
    }
    if !mat_exts.is_empty() {
        obj["extensions"] = serde_json::Value::Object(mat_exts);
    }
    obj
}

/// The glTF `images`, `samplers` and `textures` of one GLB. Each distinct image is written once,
/// as its stored PNG or JPEG bytes.
#[derive(Default)]
struct GlbTextures<'a> {
    images: Vec<&'a Texture>,
    samplers: Vec<[u16; 4]>,
    /// (image, sampler) of each glTF texture; no sampler when none was set.
    textures: Vec<(usize, Option<usize>)>,
}

impl<'a> GlbTextures<'a> {
    /// Point `obj` (a glTF material) at the material's images. A primitive without `TEXCOORD_0`
    /// has nothing to sample them with, so it gets the material without them.
    fn attach(&mut self, obj: &mut serde_json::Value, mat: &'a Material, has_uvs: bool) {
        if !has_uvs {
            return;
        }
        if let Some(t) = &mat.base_color_tex {
            obj["pbrMetallicRoughness"]["baseColorTexture"] =
                serde_json::json!({ "index": self.index(t) });
        }
        if let Some(t) = &mat.emissive_tex {
            obj["emissiveTexture"] = serde_json::json!({ "index": self.index(t) });
        }
    }

    fn index(&mut self, t: &'a Texture) -> usize {
        fn find_or_push<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
            list.iter().position(|e| *e == item).unwrap_or_else(|| {
                list.push(item);
                list.len() - 1
            })
        }
        let image = match self
            .images
            .iter()
            .position(|e| e.mime == t.mime && e.data == t.data)
        {
            Some(i) => i,
            None => {
                self.images.push(t);
                self.images.len() - 1
            }
        };
        let sampler = (t.sampler != [0; 4]).then(|| find_or_push(&mut self.samplers, t.sampler));
        find_or_push(&mut self.textures, (image, sampler))
    }

    /// Append the image bytes to `bin` (bufferViews numbered from `first_bv`) and return those
    /// bufferViews with the `images`, `samplers` and `textures` arrays.
    fn write(&self, bin: &mut Vec<u8>, first_bv: usize) -> [serde_json::Value; 4] {
        let mut views = Vec::with_capacity(self.images.len());
        let mut images = Vec::with_capacity(self.images.len());
        for (i, t) in self.images.iter().enumerate() {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            views.push(serde_json::json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": t.data.len() }));
            bin.extend_from_slice(&t.data);
            let mut img = serde_json::json!({ "bufferView": first_bv + i, "mimeType": t.mime });
            if !t.name.is_empty() {
                img["name"] = serde_json::json!(t.name);
            }
            images.push(img);
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let samplers = self.samplers.iter().map(|s| {
            let mut o = serde_json::Map::new();
            for (k, &v) in ["magFilter", "minFilter", "wrapS", "wrapT"].iter().zip(s) {
                if v != 0 {
                    o.insert((*k).into(), v.into());
                }
            }
            serde_json::Value::Object(o)
        });
        let textures = self
            .textures
            .iter()
            .map(|&(source, sampler)| match sampler {
                Some(sampler) => serde_json::json!({ "source": source, "sampler": sampler }),
                None => serde_json::json!({ "source": source }),
            });
        [
            views.into(),
            images.into(),
            samplers.collect::<Vec<_>>().into(),
            textures.collect::<Vec<_>>().into(),
        ]
    }
}

fn gltf_material_dedup_key(mat: &Material) -> String {
    format!(
        "{}:{:?}:{}:{}:{:?}:{}:{}:{}:{}",
        mat.name,
        mat.color,
        mat.metallic,
        mat.roughness,
        mat.emissive,
        mat.emissive_strength,
        mat.transmission,
        mat.ior,
        mat.double_sided,
    )
}

/// Compute deterministic triplanar box UV coordinates for vertex `p` on a face with normal `n`.
#[inline]
fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

#[inline]
fn normalize_f32_unit(n: [f32; 3], fallback: impl FnOnce() -> [f32; 3], yup: bool) -> [f32; 3] {
    if n[0].is_finite() && n[1].is_finite() && n[2].is_finite() {
        let l2 = (n[0] as f64) * (n[0] as f64)
            + (n[1] as f64) * (n[1] as f64)
            + (n[2] as f64) * (n[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [
                (n[0] as f64 * inv) as f32,
                (n[1] as f64 * inv) as f32,
                (n[2] as f64 * inv) as f32,
            ];
        }
    }
    let fallback = fallback();
    if fallback[0].is_finite() && fallback[1].is_finite() && fallback[2].is_finite() {
        let l2 = (fallback[0] as f64) * (fallback[0] as f64)
            + (fallback[1] as f64) * (fallback[1] as f64)
            + (fallback[2] as f64) * (fallback[2] as f64);
        if l2 > 1e-12 {
            let inv = 1.0 / l2.sqrt();
            return [
                (fallback[0] as f64 * inv) as f32,
                (fallback[1] as f64 * inv) as f32,
                (fallback[2] as f64 * inv) as f32,
            ];
        }
    }
    if yup {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    }
}

struct PackedGlbPrim {
    gid: usize,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    tangents: Vec<[f32; 4]>,
    colors: Vec<[u16; 4]>,
    indices: Vec<u32>,
    tri_surfaces: Vec<Option<crate::analytic::SurfaceRef>>,
    quad_tri_starts: Vec<u32>,
    bmin: [f32; 3],
    bmax: [f32; 3],
}

impl PackedGlbPrim {
    fn buffer_bytes(&self) -> usize {
        fn bytes<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        bytes(&self.positions)
            + bytes(&self.normals)
            + bytes(&self.uvs)
            + bytes(&self.tangents)
            + bytes(&self.colors)
            + bytes(&self.indices)
            + bytes(&self.tri_surfaces)
            + bytes(&self.quad_tri_starts)
    }
}

// Keep only the previous export's packed geometry. A weak reference pins the
// allocation's identity against address reuse without retaining the source mesh.
struct CachedGeometry {
    source: Weak<PolyMesh>,
    unit: Unit,
    yup: bool,
    by_corner: bool,
    primitives: Vec<PackedGlbPrim>,
}

#[derive(Default)]
pub(crate) struct SceneGlbCache {
    packed: Mutex<std::collections::HashMap<usize, CachedGeometry>>,
}

impl std::fmt::Debug for SceneGlbCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneGlbCache").finish_non_exhaustive()
    }
}

#[test]
fn scene_glb_cache_does_not_pin_sources_or_block_concurrent_exports() {
    use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};

    let cache = SceneGlbCache::default();
    let export = |mesh: &Arc<PolyMesh>| {
        let node = SceneExportNode { name: "p", group: None, mesh, trs: Trs::IDENTITY };
        write_grouped_scene_glb(
            &[node],
            Unit::Meter,
            GlbSceneOptions::default(),
            &Default::default(),
            Some(&cache),
        )
        .unwrap()
    };
    let mesh = Arc::new(crate::primitives::make_box(1.0, 2.0, 3.0, 0));
    let source = Arc::downgrade(&mesh);
    let bytes = export(&mesh);
    {
        let locked = cache.packed.lock().unwrap();
        assert_eq!(locked.len(), 1);
        assert_eq!(export(&mesh), bytes);
    }
    drop(mesh);
    assert!(source.upgrade().is_none());
    let replacement = Arc::new(crate::primitives::make_box(4.0, 2.0, 3.0, 0));
    assert_ne!(export(&replacement), bytes);
    let locked = cache.packed.lock().unwrap();
    assert_eq!(locked.len(), 1);
    assert!(locked.contains_key(&(Arc::as_ptr(&replacement) as usize)));
}

fn build_glb_topology_extras(
    mesh: &PolyMesh,
    prims: &[PackedGlbPrim],
    yup: bool,
    scale: f64,
) -> (Option<serde_json::Value>, Vec<Option<serde_json::Value>>) {
    use crate::analytic::AnalyticSurface;
    use std::collections::HashMap;

    let conv_pt = |p: Vec3| -> [f64; 3] {
        let sp = p * scale;
        if yup {
            [sp.x, sp.z, -sp.y]
        } else {
            [sp.x, sp.y, sp.z]
        }
    };
    let conv_dir = |d: Vec3| -> [f64; 3] {
        let u = d.normalized();
        if yup {
            [u.x, u.z, -u.y]
        } else {
            [u.x, u.y, u.z]
        }
    };

    let mut surf_remap: HashMap<u32, i32> = HashMap::new();
    let mut surf_json: Vec<serde_json::Value> = Vec::new();
    for p in prims {
        for sr in p.tri_surfaces.iter().flatten() {
            if surf_remap.contains_key(&sr.id) {
                continue;
            }
            let Some(surf) = mesh.surfaces.get(sr.id as usize) else {
                continue;
            };
            if !surf.is_valid() {
                continue;
            }
            let val = match *surf {
                AnalyticSurface::Plane {
                    origin,
                    normal,
                    ref_dir,
                } => serde_json::json!({
                    "k": "plane",
                    "o": conv_pt(origin),
                    "n": conv_dir(normal),
                    "x": conv_dir(ref_dir),
                }),
                AnalyticSurface::Cylinder {
                    origin,
                    axis,
                    ref_dir,
                    radius,
                } => serde_json::json!({
                    "k": "cyl",
                    "o": conv_pt(origin),
                    "a": conv_dir(axis),
                    "x": conv_dir(ref_dir),
                    "r": radius * scale,
                }),
                AnalyticSurface::Cone {
                    origin,
                    axis,
                    ref_dir,
                    base_radius,
                    semi_angle,
                } => serde_json::json!({
                    "k": "cone",
                    "o": conv_pt(origin),
                    "a": conv_dir(axis),
                    "x": conv_dir(ref_dir),
                    "r": base_radius * scale,
                    "sa": semi_angle,
                }),
                AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                } => serde_json::json!({
                    "k": "sphere",
                    "c": conv_pt(center),
                    "a": conv_dir(axis),
                    "x": conv_dir(ref_dir),
                    "r": radius * scale,
                }),
                AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                } => serde_json::json!({
                    "k": "torus",
                    "c": conv_pt(center),
                    "a": conv_dir(axis),
                    "x": conv_dir(ref_dir),
                    "r": major_radius * scale,
                    "r2": minor_radius * scale,
                }),
            };
            let next_code = (surf_json.len() as i32) + 1;
            surf_json.push(val);
            surf_remap.insert(sr.id, next_code);
        }
    }

    let mesh_extras = if surf_json.is_empty() {
        None
    } else {
        Some(serde_json::json!({ "sculta_surfaces": surf_json }))
    };

    let mut prim_extras = Vec::with_capacity(prims.len());
    for p in prims {
        let mut obj = serde_json::Map::new();
        if !surf_remap.is_empty() && !p.tri_surfaces.is_empty() {
            let mut rle: Vec<[i32; 2]> = Vec::new();
            let mut any_nonzero = false;
            for sr_opt in &p.tri_surfaces {
                let code = match sr_opt {
                    Some(sr) => surf_remap
                        .get(&sr.id)
                        .copied()
                        .map(|c| if sr.same_sense { c } else { -c })
                        .unwrap_or(0),
                    None => 0,
                };
                if code != 0 {
                    any_nonzero = true;
                }
                if let Some(last) = rle.last_mut().filter(|last| last[1] == code) {
                    last[0] += 1;
                } else {
                    rle.push([1, code]);
                }
            }
            if any_nonzero {
                obj.insert("sculta_tri_surfaces".to_string(), serde_json::json!(rle));
            }
        }

        if !p.quad_tri_starts.is_empty() {
            let mut quad_runs: Vec<[u32; 2]> = Vec::new();
            for &start in &p.quad_tri_starts {
                if let Some(last) = quad_runs
                    .last_mut()
                    .filter(|last| last[0] + last[1] * 2 == start)
                {
                    last[1] += 1;
                } else {
                    quad_runs.push([start, 1]);
                }
            }
            obj.insert("quad_tris".to_string(), serde_json::json!(quad_runs));
        }

        if obj.is_empty() {
            prim_extras.push(None);
        } else {
            prim_extras.push(Some(serde_json::Value::Object(obj)));
        }
    }

    (mesh_extras, prim_extras)
}

#[inline]
fn ortho_unit_f32(n: [f32; 3]) -> [f32; 3] {
    let nx = n[0] as f64;
    let ny = n[1] as f64;
    let nz = n[2] as f64;
    let (ax, ay, az) = if nx.abs() < 0.9 {
        (1.0, 0.0, 0.0)
    } else {
        (0.0, 1.0, 0.0)
    };
    let tx = ay * nz - az * ny;
    let ty = az * nx - ax * nz;
    let tz = ax * ny - ay * nx;
    let len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-12);
    [(tx / len) as f32, (ty / len) as f32, (tz / len) as f32]
}

/// Compute glTF 2.0 `TANGENT` (`VEC4`, unit `xyz` orthogonal to `normals` + `±1.0` handedness)
/// using either analytic circumferential spun-metal tangents (`TangentMode::Radial`) or
/// MikkTSpace-style corner-angle-weighted UV derivatives.
fn compute_group_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    tangent_mode: Option<TangentMode>,
    yup: bool,
    scale: f64,
) -> Vec<[f32; 4]> {
    let v_cnt = positions.len();
    if v_cnt == 0 || uvs.len() != v_cnt || normals.len() != v_cnt {
        return Vec::new();
    }
    if let Some(TangentMode::Radial { origin, axis }) = tangent_mode {
        let conv = |p: Vec3| -> [f64; 3] {
            if yup {
                [p.x, p.z, -p.y]
            } else {
                [p.x, p.y, p.z]
            }
        };
        let g_orig = conv(origin * scale);
        let ax_raw = conv(axis);
        let ax_len = (ax_raw[0] * ax_raw[0] + ax_raw[1] * ax_raw[1] + ax_raw[2] * ax_raw[2]).sqrt();
        let g_ax = if ax_len > 1e-12 {
            [ax_raw[0] / ax_len, ax_raw[1] / ax_len, ax_raw[2] / ax_len]
        } else if yup {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let mut out = Vec::with_capacity(v_cnt);
        for k in 0..v_cnt {
            let p = [
                positions[k][0] as f64,
                positions[k][1] as f64,
                positions[k][2] as f64,
            ];
            let n = [
                normals[k][0] as f64,
                normals[k][1] as f64,
                normals[k][2] as f64,
            ];
            let rel = [p[0] - g_orig[0], p[1] - g_orig[1], p[2] - g_orig[2]];
            let circ = [
                g_ax[1] * rel[2] - g_ax[2] * rel[1],
                g_ax[2] * rel[0] - g_ax[0] * rel[2],
                g_ax[0] * rel[1] - g_ax[1] * rel[0],
            ];
            let ndotc = n[0] * circ[0] + n[1] * circ[1] + n[2] * circ[2];
            let tp = [
                circ[0] - n[0] * ndotc,
                circ[1] - n[1] * ndotc,
                circ[2] - n[2] * ndotc,
            ];
            let l2 = tp[0] * tp[0] + tp[1] * tp[1] + tp[2] * tp[2];
            if l2 > 1e-14 {
                let inv = 1.0 / l2.sqrt();
                out.push([
                    (tp[0] * inv) as f32,
                    (tp[1] * inv) as f32,
                    (tp[2] * inv) as f32,
                    1.0,
                ]);
            } else {
                let fb = ortho_unit_f32(normals[k]);
                out.push([fb[0], fb[1], fb[2], 1.0]);
            }
        }
        return out;
    }

    let mut tan1 = vec![[0.0f64; 3]; v_cnt];
    let mut tan2 = vec![[0.0f64; 3]; v_cnt];
    let corner_angle = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> f64 {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let l1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
        let l2 = (e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2]).sqrt();
        if l1 <= 1e-15 || l2 <= 1e-15 {
            return 0.0;
        }
        let cos_a = ((e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]) / (l1 * l2)).clamp(-1.0, 1.0);
        cos_a.acos()
    };

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = [
            positions[i0][0] as f64,
            positions[i0][1] as f64,
            positions[i0][2] as f64,
        ];
        let p1 = [
            positions[i1][0] as f64,
            positions[i1][1] as f64,
            positions[i1][2] as f64,
        ];
        let p2 = [
            positions[i2][0] as f64,
            positions[i2][1] as f64,
            positions[i2][2] as f64,
        ];
        let uv0 = [uvs[i0][0] as f64, uvs[i0][1] as f64];
        let uv1 = [uvs[i1][0] as f64, uvs[i1][1] as f64];
        let uv2 = [uvs[i2][0] as f64, uvs[i2][1] as f64];

        let dp1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let dp2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() <= 1e-14 {
            continue;
        }
        let inv_det = 1.0 / det;
        let mut sdir = [
            (dp1[0] * dv2 - dp2[0] * dv1) * inv_det,
            (dp1[1] * dv2 - dp2[1] * dv1) * inv_det,
            (dp1[2] * dv2 - dp2[2] * dv1) * inv_det,
        ];
        let mut tdir = [
            (dp2[0] * du1 - dp1[0] * du2) * inv_det,
            (dp2[1] * du1 - dp1[1] * du2) * inv_det,
            (dp2[2] * du1 - dp1[2] * du2) * inv_det,
        ];
        let sl = (sdir[0] * sdir[0] + sdir[1] * sdir[1] + sdir[2] * sdir[2]).sqrt();
        let tl = (tdir[0] * tdir[0] + tdir[1] * tdir[1] + tdir[2] * tdir[2]).sqrt();
        if sl > 1e-15 {
            sdir = [sdir[0] / sl, sdir[1] / sl, sdir[2] / sl];
        }
        if tl > 1e-15 {
            tdir = [tdir[0] / tl, tdir[1] / tl, tdir[2] / tl];
        }
        let w0 = corner_angle(p0, p1, p2);
        let w1 = corner_angle(p1, p2, p0);
        let w2 = corner_angle(p2, p0, p1);
        for (vi, w) in [(i0, w0), (i1, w1), (i2, w2)] {
            tan1[vi][0] += sdir[0] * w;
            tan1[vi][1] += sdir[1] * w;
            tan1[vi][2] += sdir[2] * w;
            tan2[vi][0] += tdir[0] * w;
            tan2[vi][1] += tdir[1] * w;
            tan2[vi][2] += tdir[2] * w;
        }
    }

    let mut out = Vec::with_capacity(v_cnt);
    for k in 0..v_cnt {
        let n = [
            normals[k][0] as f64,
            normals[k][1] as f64,
            normals[k][2] as f64,
        ];
        let t = tan1[k];
        let ndott = n[0] * t[0] + n[1] * t[1] + n[2] * t[2];
        let tp = [
            t[0] - n[0] * ndott,
            t[1] - n[1] * ndott,
            t[2] - n[2] * ndott,
        ];
        let l2 = tp[0] * tp[0] + tp[1] * tp[1] + tp[2] * tp[2];
        if l2 > 1e-16 {
            let inv = 1.0 / l2.sqrt();
            let tu = [tp[0] * inv, tp[1] * inv, tp[2] * inv];
            let n_cross_t = [
                n[1] * tu[2] - n[2] * tu[1],
                n[2] * tu[0] - n[0] * tu[2],
                n[0] * tu[1] - n[1] * tu[0],
            ];
            let b = tan2[k];
            let handed = n_cross_t[0] * b[0] + n_cross_t[1] * b[1] + n_cross_t[2] * b[2];
            let w = if handed < 0.0 { -1.0f32 } else { 1.0f32 };
            out.push([tu[0] as f32, tu[1] as f32, tu[2] as f32, w]);
        } else {
            let fb = ortho_unit_f32(normals[k]);
            out.push([fb[0], fb[1], fb[2], 1.0]);
        }
    }
    out
}

// Normalized components quantize to [-10000, 10000]. Pack their signed
// 16-bit representations without changing either rounding or weld equality.
#[inline]
fn pack_weld_normal(n: [f32; 3]) -> u64 {
    let q = |x: f32| (x as f64 * 1e4).round() as i16 as u16 as u64;
    q(n[0]) | (q(n[1]) << 16) | (q(n[2]) << 32)
}

/// Build per-material-group compacted, unconditionally welded triangle primitives with
/// strictly unit-length normals for compact, engine-clean glTF 2.0 export.
/// Positions are scaled by `scale` (`unit.meters_per_unit()`) to glTF metres.
fn pack_glb_primitives(mesh: &PolyMesh, yup: bool, scale: f64) -> Vec<PackedGlbPrim> {
    pack_glb_primitives_with_mode(mesh, yup, scale, false)
}

fn pack_glb_primitives_with_mode(
    mesh: &PolyMesh,
    yup: bool,
    scale: f64,
    by_corner: bool,
) -> Vec<PackedGlbPrim> {
    let pos_quant = 1e6 / scale.clamp(1e-12, 1.0);
    let conv = |p: Vec3| -> [f32; 3] {
        if yup {
            [p.x as f32, p.z as f32, (-p.y) as f32]
        } else {
            p.to_f32_array()
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let num_groups = if has_mats { mesh.materials.len() } else { 1 };
    let tm = mesh.tangent_mode();
    let force_tangents = tm.is_some();
    let radial_frame = match tm {
        Some(TangentMode::Radial { origin, axis }) => {
            let ax = if axis.len_sq() > 1e-18 {
                axis.normalized()
            } else {
                Vec3::Z
            };
            let e1 = ortho_ref_dir(ax, None);
            let e2 = ax.cross(e1).normalized();
            Some((origin * scale, ax, e1, e2))
        }
        _ => None,
    };
    let mut group_has_uvs = vec![force_tangents; num_groups];
    let mut group_has_colors = vec![false; num_groups];
    let mut group_tri_counts = vec![0usize; num_groups];
    let mut group_quad_counts = vec![0usize; num_groups];
    let has_surfaces = !mesh.surfaces.is_empty();
    for f in &mesh.faces {
        let gid = if has_mats {
            (f.mat_id as usize).min(num_groups - 1)
        } else {
            0
        };
        group_tri_counts[gid] += f.verts.len().saturating_sub(2);
        if f.verts.len() == 4 {
            group_quad_counts[gid] += 1;
        }
        if !f.uvs.is_empty() && f.uvs.len() == f.verts.len() {
            group_has_uvs[gid] = true;
        }
        if !f.colors.is_empty() && f.colors.len() == f.verts.len() {
            group_has_colors[gid] = true;
        }
    }
    let (corner_normals_flat, corner_offsets) = mesh.compute_corner_normals_flat();

    // Dedicated single-material plain-geometry fast path (no UVs, no vertex colors, no tangents,
    // welded vertices): uses a compact 32-byte weld key `([i64; 3], u64)` instead of 48 bytes,
    // hashes 4 words instead of 6, and removes all per-corner UV/color/material branches while
    // preserving byte-exact output including analytic surface and quad metadata.
    if !by_corner && num_groups == 1 && !group_has_uvs[0] && !group_has_colors[0] {
        type PlainKey = ([i64; 3], u64);
        #[inline]
        fn hash_plain_key(k: &PlainKey) -> u64 {
            let mut h = (k.0[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (k.0[1] as u64)
                    .rotate_left(17)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (k.0[2] as u64)
                    .rotate_left(34)
                    .wrapping_mul(0x94D0_49BB_1331_11EB);
            h ^= k.1.wrapping_mul(0xD6E8_FEB8_6659_FD93);
            h ^ (h >> 32)
        }
        let n_tris = group_tri_counts[0];
        let n_quads = group_quad_counts[0];
        let v_est = (n_tris / 2 + 2).min(mesh.verts.len().max(1)).max(4);
        let cap = (v_est * 2).next_power_of_two().max(64);
        let mut positions: Vec<[f32; 3]> = Vec::with_capacity(v_est);
        let mut normals: Vec<[f32; 3]> = Vec::with_capacity(v_est);
        let mut indices: Vec<u32> = Vec::with_capacity(n_tris * 3);
        let mut tri_surfaces: Vec<Option<crate::analytic::SurfaceRef>> = if has_surfaces {
            Vec::with_capacity(n_tris)
        } else {
            Vec::new()
        };
        let mut quad_tri_starts: Vec<u32> = Vec::with_capacity(n_quads);
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        let mut keys: Vec<PlainKey> = Vec::with_capacity(v_est);
        let mut slots: Vec<u32> = vec![u32::MAX; cap];
        let mut mask = cap - 1;
        let use_last_weld = mesh.verts.len() <= corner_normals_flat.len();
        let mut last_weld: Vec<[(Vec3, u32); 2]> = if use_last_weld {
            vec![[(Vec3::ZERO, u32::MAX); 2]; mesh.verts.len()]
        } else {
            Vec::new()
        };

        for (fi, f) in mesh.faces.iter().enumerate() {
            let cn = &corner_normals_flat[corner_offsets[fi]..corner_offsets[fi + 1]];
            let face_surf = if has_surfaces {
                f.surface.filter(|sr| {
                    mesh.surfaces
                        .get(sr.id as usize)
                        .is_some_and(crate::analytic::AnalyticSurface::is_valid)
                })
            } else {
                None
            };
            let tri_corners_buf;
            let tri_corners: &[[usize; 3]] = if f.verts.len() == 3 {
                &[[0, 1, 2]]
            } else {
                tri_corners_buf = mesh.triangulate_face_corners(fi);
                tri_corners_buf.as_slice()
            };
            let is_quad_face = f.verts.len() == 4 && tri_corners.len() == 2;
            let prim_tri_before = (indices.len() / 3) as u32;
            let mut emitted_for_face = 0u32;
            for &[ca, cb, cc] in tri_corners {
                let fallback_n = || {
                    let va = mesh.verts[f.verts[ca]];
                    let vb = mesh.verts[f.verts[cb]];
                    let vc = mesh.verts[f.verts[cc]];
                    let n = (vb - va).cross(vc - va).normalized();
                    conv(if n.len_sq() > 1e-18 {
                        n
                    } else {
                        mesh.face_normal(fi)
                    })
                };
                let mut tri_idx = [0u32; 3];
                for (slot, ci) in [ca, cb, cc].into_iter().enumerate() {
                    let vi = f.verts[ci];
                    let n_c = cn[ci];
                    if use_last_weld {
                        let [s0, s1] = last_weld[vi];
                        if s0.1 != u32::MAX && s0.0 == n_c {
                            tri_idx[slot] = s0.1;
                            continue;
                        }
                        if s1.1 != u32::MAX && s1.0 == n_c {
                            tri_idx[slot] = s1.1;
                            continue;
                        }
                    }
                    let v = mesh.verts[vi] * scale;
                    let p = conv(v);
                    let n = normalize_f32_unit(conv(n_c), fallback_n, yup);
                    let key: PlainKey = (
                        [
                            (p[0] as f64 * pos_quant).round() as i64,
                            (p[1] as f64 * pos_quant).round() as i64,
                            (p[2] as f64 * pos_quant).round() as i64,
                        ],
                        pack_weld_normal(n),
                    );
                    if (keys.len() + 1) * 2 > slots.len() {
                        let new_cap = (slots.len() * 2).max(64);
                        let new_mask = new_cap - 1;
                        let mut new_slots = vec![u32::MAX; new_cap];
                        for (id, k) in keys.iter().enumerate() {
                            let mut pos = (hash_plain_key(k) as usize) & new_mask;
                            while new_slots[pos] != u32::MAX {
                                pos = (pos + 1) & new_mask;
                            }
                            new_slots[pos] = id as u32;
                        }
                        slots = new_slots;
                        mask = new_mask;
                    }
                    let mut pos = (hash_plain_key(&key) as usize) & mask;
                    let idx = loop {
                        let entry = slots[pos];
                        if entry == u32::MAX {
                            let id = positions.len() as u32;
                            slots[pos] = id;
                            keys.push(key);
                            bmin[0] = bmin[0].min(p[0]);
                            bmax[0] = bmax[0].max(p[0]);
                            bmin[1] = bmin[1].min(p[1]);
                            bmax[1] = bmax[1].max(p[1]);
                            bmin[2] = bmin[2].min(p[2]);
                            bmax[2] = bmax[2].max(p[2]);
                            positions.push(p);
                            normals.push(n);
                            break id;
                        }
                        if keys[entry as usize] == key {
                            break entry;
                        }
                        pos = (pos + 1) & mask;
                    };
                    if use_last_weld {
                        let len = n_c.len_sq();
                        if (0.5..=1.5).contains(&len) {
                            let entry = &mut last_weld[vi];
                            entry[1] = entry[0];
                            entry[0] = (n_c, idx);
                        }
                    }
                    tri_idx[slot] = idx;
                }
                if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0]
                {
                    indices.extend_from_slice(&tri_idx);
                    if has_surfaces {
                        tri_surfaces.push(face_surf);
                    }
                    emitted_for_face += 1;
                }
            }
            if is_quad_face && emitted_for_face == 2 {
                quad_tri_starts.push(prim_tri_before);
            }
        }
        return if !indices.is_empty() && !positions.is_empty() {
            vec![PackedGlbPrim {
                gid: 0,
                positions,
                normals,
                uvs: Vec::new(),
                tangents: Vec::new(),
                colors: Vec::new(),
                indices,
                tri_surfaces,
                quad_tri_starts,
                bmin,
                bmax,
            }]
        } else {
            Vec::new()
        };
    }

    type WeldKey = ([i64; 3], u64, [u32; 2], [u16; 4]);

    #[inline]
    fn hash_weld_key(k: &WeldKey) -> u64 {
        let mut h = (k.0[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k.0[1] as u64)
                .rotate_left(17)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (k.0[2] as u64)
                .rotate_left(34)
                .wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= k.1.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^= ((k.2[0] as u64) | ((k.2[1] as u64) << 32)).wrapping_mul(0x8EBC_6AF0_9C88_C6E3);
        let col64 = (k.3[0] as u64)
            | ((k.3[1] as u64) << 16)
            | ((k.3[2] as u64) << 32)
            | ((k.3[3] as u64) << 48);
        h ^= col64.wrapping_mul(0x5899_65CC_7537_4CC3);
        h ^ (h >> 32)
    }

    struct GroupBuilder {
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        colors: Vec<[u16; 4]>,
        indices: Vec<u32>,
        tri_surfaces: Vec<Option<crate::analytic::SurfaceRef>>,
        quad_tri_starts: Vec<u32>,
        bmin: [f32; 3],
        bmax: [f32; 3],
        keys: Vec<WeldKey>,
        slots: Vec<u32>,
        mask: usize,
    }

    impl GroupBuilder {
        fn with_counts(
            n_tris: usize,
            n_quads: usize,
            mesh_verts: usize,
            has_uvs: bool,
            has_cols: bool,
            has_surfaces: bool,
        ) -> Self {
            // Right-size reservations from actual triangle/vertex counts instead of `4 * faces`,
            // avoiding ~2 GiB of empty weld-table/key capacity on multi-million-triangle meshes (#820).
            let v_est = (n_tris / 2 + 2).min(mesh_verts.max(1)).max(4);
            let cap = (v_est * 2).next_power_of_two().max(64);
            Self {
                positions: Vec::with_capacity(v_est),
                normals: Vec::with_capacity(v_est),
                uvs: if has_uvs {
                    Vec::with_capacity(v_est)
                } else {
                    Vec::new()
                },
                colors: if has_cols {
                    Vec::with_capacity(v_est)
                } else {
                    Vec::new()
                },
                indices: Vec::with_capacity(n_tris * 3),
                tri_surfaces: if has_surfaces {
                    Vec::with_capacity(n_tris)
                } else {
                    Vec::new()
                },
                quad_tri_starts: Vec::with_capacity(n_quads),
                bmin: [f32::INFINITY; 3],
                bmax: [f32::NEG_INFINITY; 3],
                keys: Vec::with_capacity(v_est),
                slots: vec![u32::MAX; cap],
                mask: cap - 1,
            }
        }

        fn grow_table(&mut self) {
            let new_cap = (self.slots.len() * 2).max(64);
            let new_mask = new_cap - 1;
            let mut new_slots = vec![u32::MAX; new_cap];
            for (id, key) in self.keys.iter().enumerate() {
                let mut pos = (hash_weld_key(key) as usize) & new_mask;
                while new_slots[pos] != u32::MAX {
                    pos = (pos + 1) & new_mask;
                }
                new_slots[pos] = id as u32;
            }
            self.slots = new_slots;
            self.mask = new_mask;
        }
    }

    let mut groups: Vec<GroupBuilder> = (0..num_groups)
        .map(|gid| {
            GroupBuilder::with_counts(
                group_tri_counts[gid],
                group_quad_counts[gid],
                mesh.verts.len(),
                group_has_uvs[gid],
                group_has_colors[gid],
                has_surfaces,
            )
        })
        .collect();

    // With a single primitive and no corner attributes, the vertex and its
    // shading normal determine the weld key. Keep an inline 2-slot LRU per
    // source vertex (64 B = 1 cache line) so sharp-edge vertices shared by
    // two faces (e.g. hole rims / box edges) hit directly without chasing
    // into `corner_normals_flat`.
    let mut last_weld: Vec<[(Vec3, u32); 2]> = if !by_corner
        && num_groups == 1
        && !group_has_uvs[0]
        && !group_has_colors[0]
        && mesh.verts.len() <= corner_normals_flat.len()
    {
        vec![[(Vec3::ZERO, u32::MAX); 2]; mesh.verts.len()]
    } else {
        Vec::new()
    };

    for (fi, f) in mesh.faces.iter().enumerate() {
        let gid = if has_mats {
            (f.mat_id as usize).min(num_groups - 1)
        } else {
            0
        };
        let emit_group_uvs = group_has_uvs[gid];
        let emit_group_colors = group_has_colors[gid];
        let grp = &mut groups[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let has_face_colors = f.colors.len() == f.verts.len();
        let cn = &corner_normals_flat[corner_offsets[fi]..corner_offsets[fi + 1]];
        let face_surf = f.surface.filter(|sr| {
            mesh.surfaces
                .get(sr.id as usize)
                .is_some_and(crate::analytic::AnalyticSurface::is_valid)
        });
        let project_uvs = emit_group_uvs && !has_face_uvs && radial_frame.is_none();
        let face_n = project_uvs.then(|| mesh.face_normal(fi));

        let tri_corners_buf;
        let tri_corners: &[[usize; 3]] = if f.verts.len() == 3 {
            &[[0, 1, 2]]
        } else {
            tri_corners_buf = mesh.triangulate_face_corners(fi);
            tri_corners_buf.as_slice()
        };
        let is_quad_face = f.verts.len() == 4 && tri_corners.len() == 2;
        let prim_tri_before = (grp.indices.len() / 3) as u32;
        let mut emitted_for_face = 0u32;

        for &[ca, cb, cc] in tri_corners {
            // Most corners already have valid shading normals and explicit
            // or absent UVs. Compute geometry only for fallback and projection.
            let triangle_normal = || {
                let va = mesh.verts[f.verts[ca]];
                let vb = mesh.verts[f.verts[cb]];
                let vc = mesh.verts[f.verts[cc]];
                (vb - va).cross(vc - va).normalized()
            };
            let fallback_n = || {
                let n = triangle_normal();
                conv(if n.len_sq() > 1e-18 {
                    n
                } else {
                    mesh.face_normal(fi)
                })
            };

            let proj_n = match face_n {
                Some(n) if n.len_sq() > 1e-18 => n,
                Some(_) => {
                    let tri = triangle_normal();
                    if tri.len_sq() > 1e-18 {
                        tri
                    } else {
                        cn[ca]
                    }
                }
                None => Vec3::ZERO,
            };
            let mut tri_idx = [0u32; 3];
            for (slot, ci) in [ca, cb, cc].into_iter().enumerate() {
                let vi = f.verts[ci];
                if let Some(&[s0, s1]) = last_weld.get(vi) {
                    let n_c = cn[ci];
                    if s0.1 != u32::MAX && s0.0 == n_c {
                        tri_idx[slot] = s0.1;
                        continue;
                    }
                    if s1.1 != u32::MAX && s1.0 == n_c {
                        tri_idx[slot] = s1.1;
                        continue;
                    }
                }
                let v = mesh.verts[vi] * scale;
                let p = conv(v);
                let n = normalize_f32_unit(conv(cn[ci]), fallback_n, yup);
                let uv_opt = if emit_group_uvs {
                    let uv = if has_face_uvs {
                        let u = f.uvs[ci];
                        [
                            if u[0].is_finite() { u[0] } else { 0.0 },
                            if u[1].is_finite() { u[1] } else { 0.0 },
                        ]
                    } else if let Some((r_orig, r_ax, e1, e2)) = radial_frame {
                        let rel = v - r_orig;
                        let x_loc = rel.dot(e1);
                        let y_loc = rel.dot(e2);
                        let z_loc = rel.dot(r_ax);
                        let r = x_loc.hypot(y_loc);
                        let theta = if r > 1e-9 {
                            (y_loc.atan2(x_loc) + PI) / (2.0 * PI)
                        } else {
                            0.0
                        };
                        [r as f32, (theta + z_loc) as f32]
                    } else {
                        triplanar_uv(v, proj_n)
                    };
                    // glTF's V axis points down; Sculta's unwrap is V-up, so flip it here
                    // (without this every UV triangle arrives mirrored in Blender and other glTF tools).
                    Some([uv[0], 1.0 - uv[1]])
                } else {
                    None
                };
                let col_opt = if emit_group_colors {
                    let rgba = if has_face_colors {
                        let c = f.colors[ci];
                        srgb_rgba_to_linear([
                            if c[0].is_finite() { c[0] } else { 1.0 },
                            if c[1].is_finite() { c[1] } else { 1.0 },
                            if c[2].is_finite() { c[2] } else { 1.0 },
                            if c[3].is_finite() { c[3] } else { 1.0 },
                        ])
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    };
                    let q = |x: f32| -> u16 { (x.clamp(0.0, 1.0) * 65535.0).round() as u16 };
                    Some([q(rgba[0]), q(rgba[1]), q(rgba[2]), q(rgba[3])])
                } else {
                    None
                };
                let uv_bits = |x: f32| -> u32 {
                    if x == 0.0 {
                        0
                    } else {
                        x.to_bits()
                    }
                };
                let uv_key = match uv_opt {
                    Some(uv) => [uv_bits(uv[0]), uv_bits(uv[1])],
                    None => [0, 0],
                };
                let col_key = col_opt.unwrap_or([0, 0, 0, 0]);
                let pos_key = if by_corner {
                    [fi as i64, ci as i64, 0]
                } else {
                    [
                        (p[0] as f64 * pos_quant).round() as i64,
                        (p[1] as f64 * pos_quant).round() as i64,
                        (p[2] as f64 * pos_quant).round() as i64,
                    ]
                };
                let key = (
                    pos_key,
                    pack_weld_normal(n),
                    uv_key,
                    col_key,
                );
                if (grp.keys.len() + 1) * 2 > grp.slots.len() {
                    grp.grow_table();
                }
                let mut pos = (hash_weld_key(&key) as usize) & grp.mask;
                let idx = loop {
                    let entry = grp.slots[pos];
                    if entry == u32::MAX {
                        let id = grp.positions.len() as u32;
                        grp.slots[pos] = id;
                        grp.keys.push(key);
                        for (k, &coord) in p.iter().enumerate() {
                            grp.bmin[k] = grp.bmin[k].min(coord);
                            grp.bmax[k] = grp.bmax[k].max(coord);
                        }
                        grp.positions.push(p);
                        grp.normals.push(n);
                        if let Some(uv) = uv_opt {
                            grp.uvs.push(uv);
                        }
                        if let Some(col) = col_opt {
                            grp.colors.push(col);
                        }
                        break id;
                    }
                    if grp.keys[entry as usize] == key {
                        break entry;
                    }
                    pos = (pos + 1) & grp.mask;
                };
                if let Some(entry) = last_weld.get_mut(vi) {
                    // Invalid normals can use a triangle-dependent fallback.
                    // Only reuse normals known to survive conversion to f32.
                    let n_c = cn[ci];
                    let len = n_c.len_sq();
                    if (0.5..=1.5).contains(&len) {
                        entry[1] = entry[0];
                        entry[0] = (n_c, idx);
                    }
                }
                tri_idx[slot] = idx;
            }
            if tri_idx[0] != tri_idx[1] && tri_idx[1] != tri_idx[2] && tri_idx[2] != tri_idx[0] {
                grp.indices.extend_from_slice(&tri_idx);
                if has_surfaces {
                    grp.tri_surfaces.push(face_surf);
                }
                emitted_for_face += 1;
            }
        }
        if is_quad_face && emitted_for_face == 2 {
            grp.quad_tri_starts.push(prim_tri_before);
        }
    }

    groups
        .into_iter()
        .enumerate()
        .filter(|(_, g)| !g.indices.is_empty() && !g.positions.is_empty())
        .map(|(gid, g)| {
            let tangents = if !g.uvs.is_empty() {
                compute_group_tangents(&g.positions, &g.normals, &g.uvs, &g.indices, tm, yup, scale)
            } else {
                Vec::new()
            };
            PackedGlbPrim {
                gid,
                positions: g.positions,
                normals: g.normals,
                uvs: g.uvs,
                tangents,
                colors: g.colors,
                indices: g.indices,
                tri_surfaces: g.tri_surfaces,
                quad_tri_starts: g.quad_tri_starts,
                bmin: g.bmin,
                bmax: g.bmax,
            }
        })
        .collect()
}

/// Indexed triangle buffer for direct GPU/viewer upload (positions in mesh vertex order +
/// triangulated `u32` triangle indices, #820).
#[derive(Clone, Debug, PartialEq)]
pub struct IndexedTriangles {
    /// Interleaved `x, y, z` vertex positions (`3 * vertex_count` elements).
    pub positions: Vec<f32>,
    /// Triangle corner vertex indices (`3 * triangle_count` elements).
    pub indices: Vec<u32>,
}

/// Export `mesh` as indexed triangles in its own vertex order with `map_pos` applied in `f64`
/// before narrowing to `f32` (e.g. to center/normalize large world coordinates for WebGL/WebGPU, #820).
pub fn export_indexed_triangles_mapped(
    mesh: &PolyMesh,
    mut map_pos: impl FnMut(Vec3) -> Vec3,
) -> IndexedTriangles {
    let nv = mesh.verts.len();
    let n_tris: usize = mesh
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum();
    let mut positions = Vec::with_capacity(nv * 3);
    for &p in &mesh.verts {
        let q = map_pos(p);
        positions.push(q.x as f32);
        positions.push(q.y as f32);
        positions.push(q.z as f32);
    }
    let mut indices = Vec::with_capacity(n_tris * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        if fv.len() == 3 {
            let (a, b, c) = (fv[0], fv[1], fv[2]);
            if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                indices.push(a as u32);
                indices.push(b as u32);
                indices.push(c as u32);
            }
        } else if fv.len() > 3 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                    indices.push(a as u32);
                    indices.push(b as u32);
                    indices.push(c as u32);
                }
            }
        }
    }
    IndexedTriangles { positions, indices }
}

/// Export `mesh` as indexed triangles in its own vertex order (`f32` positions + `u32` indices, #820).
pub fn export_indexed_triangles(mesh: &PolyMesh) -> IndexedTriangles {
    export_indexed_triangles_mapped(mesh, |p| p)
}

/// Pack `mesh` into one exact-size little-endian byte buffer for zero-overhead WASM/viewer transfer (#820):
/// `[vertex_count: u32, index_count: u32, positions: [f32; vertex_count * 3], indices: [u32; index_count]]`.
pub fn write_indexed_triangles_bytes(
    mesh: &PolyMesh,
    mut map_pos: impl FnMut(Vec3) -> Vec3,
) -> Result<Vec<u8>, String> {
    let nv = mesh.verts.len();
    if nv > u32::MAX as usize {
        return Err(format!("mesh has {nv} vertices, exceeding u32 index limit"));
    }
    let mut n_tris = 0usize;
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        if fv.len() == 3 {
            let (a, b, c) = (fv[0], fv[1], fv[2]);
            if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                n_tris += 1;
            }
        } else if fv.len() > 3 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                    n_tris += 1;
                }
            }
        }
    }
    let index_count = n_tris
        .checked_mul(3)
        .filter(|&c| c <= u32::MAX as usize)
        .ok_or_else(|| "mesh triangle index count exceeds u32".to_string())?;
    let total_bytes = 8usize
        .checked_add(nv.saturating_mul(12))
        .and_then(|b| b.checked_add(index_count.saturating_mul(4)))
        .ok_or_else(|| "indexed triangles byte size overflow".to_string())?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&(nv as u32).to_le_bytes());
    out.extend_from_slice(&(index_count as u32).to_le_bytes());
    for &p in &mesh.verts {
        let q = map_pos(p);
        out.extend_from_slice(&(q.x as f32).to_le_bytes());
        out.extend_from_slice(&(q.y as f32).to_le_bytes());
        out.extend_from_slice(&(q.z as f32).to_le_bytes());
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        if fv.len() == 3 {
            let (a, b, c) = (fv[0], fv[1], fv[2]);
            if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                out.extend_from_slice(&(a as u32).to_le_bytes());
                out.extend_from_slice(&(b as u32).to_le_bytes());
                out.extend_from_slice(&(c as u32).to_le_bytes());
            }
        } else if fv.len() > 3 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if a != b && b != c && c != a && a < nv && b < nv && c < nv {
                    out.extend_from_slice(&(a as u32).to_le_bytes());
                    out.extend_from_slice(&(b as u32).to_le_bytes());
                    out.extend_from_slice(&(c as u32).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O),
/// treating model coordinates as metres.
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    write_glb_bytes_with_unit(mesh, yup, Unit::Meter)
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes. glTF positions are defined in metres,
/// so vertex positions are scaled from `unit` to metres (normals are unaffected).
pub fn write_glb_bytes_with_unit(
    mesh: &PolyMesh,
    yup: bool,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    write_named_glb_bytes(mesh, yup, unit, "sculta_mesh")
}

#[inline]
fn extend_le_f32_arrays<const N: usize>(bin: &mut Vec<u8>, items: &[[f32; N]]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `[f32; N]` is a tightly packed array of `N` little-endian `f32`s with no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
        };
        bin.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for item in items {
            for &x in item {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

#[inline]
fn extend_le_u16_arrays<const N: usize>(bin: &mut Vec<u8>, items: &[[u16; N]]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `[u16; N]` is a tightly packed array of `N` little-endian `u16`s with no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
        };
        bin.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for item in items {
            for &x in item {
                bin.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

#[inline]
fn extend_le_u16_from_u32(bin: &mut Vec<u8>, indices: &[u32]) {
    let n = indices.len();
    if n == 0 {
        return;
    }
    let byte_len = n * 2;
    bin.reserve(byte_len);
    #[cfg(target_endian = "little")]
    {
        let start = bin.len();
        let spare = &mut bin.spare_capacity_mut()[..byte_len];
        let mut i = 0usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::{
                vcombine_u16, vld1q_u32, vmovn_u32, vreinterpretq_u8_u16, vst1q_u8,
            };
            let src_base = indices.as_ptr();
            let dst_base = spare.as_mut_ptr().cast::<u8>();
            while i + 8 <= n {
                // SAFETY: `i + 4 <= n` keeps pointer within `indices`.
                let p0 = unsafe { src_base.add(i) };
                // SAFETY: `i + 8 <= n` keeps pointer within `indices`.
                let p1 = unsafe { src_base.add(i + 4) };
                // SAFETY: `p0` points to 4 readable `u32`s.
                let v0 = unsafe { vld1q_u32(p0) };
                // SAFETY: `p1` points to 4 readable `u32`s.
                let v1 = unsafe { vld1q_u32(p1) };
                // SAFETY: baseline aarch64 NEON narrowing.
                let lo = unsafe { vmovn_u32(v0) };
                // SAFETY: baseline aarch64 NEON narrowing.
                let hi = unsafe { vmovn_u32(v1) };
                // SAFETY: baseline aarch64 NEON combine.
                let comb = unsafe { vcombine_u16(lo, hi) };
                // SAFETY: baseline aarch64 NEON reinterpret.
                let packed = unsafe { vreinterpretq_u8_u16(comb) };
                // SAFETY: `i * 2 + 16 <= byte_len` keeps pointer within `spare`.
                let dp = unsafe { dst_base.add(i * 2) };
                // SAFETY: `dp` points to 16 writable bytes in `spare`.
                unsafe { vst1q_u8(dp, packed) };
                i += 8;
            }
        }
        while i < n {
            let b = (indices[i] as u16).to_le_bytes();
            spare[i * 2].write(b[0]);
            spare[i * 2 + 1].write(b[1]);
            i += 1;
        }
        // SAFETY: all `byte_len` bytes in `start..start + byte_len` were initialized above.
        unsafe { bin.set_len(start + byte_len) };
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &ix in indices {
            bin.extend_from_slice(&(ix as u16).to_le_bytes());
        }
    }
}

pub(crate) fn write_named_glb_bytes(
    mesh: &PolyMesh,
    yup: bool,
    unit: Unit,
    name: &str,
) -> Result<Vec<u8>, String> {
    let has_mats = !mesh.materials.is_empty();
    let scale = unit.meters_per_unit();
    let prims = pack_glb_primitives(mesh, yup, scale);
    if prims.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }
    let (mesh_extras, prim_extras) = build_glb_topology_extras(mesh, &prims, yup, scale);

    let est_bytes: usize = prims
        .iter()
        .map(|p| {
            p.positions.len() * if p.uvs.is_empty() { 24 } else { 32 } + p.indices.len() * 4 + 16
        })
        .sum();
    let mut bin = Vec::with_capacity(est_bytes);
    let mut bviews_json = String::new();
    let mut accs_json = String::new();
    let mut prims_json = String::new();
    let mut bv_idx = 0usize;
    let mut acc_idx = 0usize;

    for (k, p) in prims.iter().enumerate() {
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }
        let pos_off = bin.len();
        extend_le_f32_arrays(&mut bin, &p.positions);
        let pos_blen = p.positions.len() * 12;

        let nrm_off = bin.len();
        extend_le_f32_arrays(&mut bin, &p.normals);
        let nrm_blen = p.normals.len() * 12;

        let has_uvs = !p.uvs.is_empty();
        let uv_slice = if has_uvs {
            let uv_off = bin.len();
            extend_le_f32_arrays(&mut bin, &p.uvs);
            Some((uv_off, p.uvs.len() * 8))
        } else {
            None
        };

        let tan_slice = if !p.tangents.is_empty() {
            let tan_off = bin.len();
            extend_le_f32_arrays(&mut bin, &p.tangents);
            Some((tan_off, p.tangents.len() * 16))
        } else {
            None
        };

        let col_slice = if !p.colors.is_empty() {
            let col_off = bin.len();
            extend_le_u16_arrays(&mut bin, &p.colors);
            Some((col_off, p.colors.len() * 8))
        } else {
            None
        };

        let idx_off = bin.len();
        let use_u16 = p.positions.len() < u16::MAX as usize;
        let (idx_ctype, idx_blen) = if use_u16 {
            extend_le_u16_from_u32(&mut bin, &p.indices);
            (5123u32, p.indices.len() * 2)
        } else {
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `u32` slice is tightly packed little-endian bytes with no padding.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        p.indices.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(p.indices.as_slice()),
                    )
                };
                bin.extend_from_slice(bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                for &ix in &p.indices {
                    bin.extend_from_slice(&ix.to_le_bytes());
                }
            }
            (5125u32, p.indices.len() * 4)
        };
        while (bin.len() & 3) != 0 {
            bin.push(0);
        }

        if k > 0 {
            bviews_json.push(',');
            accs_json.push(',');
            prims_json.push(',');
        }
        let pos_bv = bv_idx;
        let pos_acc = acc_idx;
        let nrm_bv = bv_idx + 1;
        let nrm_acc = acc_idx + 1;
        bv_idx += 2;
        acc_idx += 2;

        bviews_json.push_str(&format!(
            r#"{{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_blen},"target":34962}},{{"buffer":0,"byteOffset":{nrm_off},"byteLength":{nrm_blen},"target":34962}}"#
        ));
        accs_json.push_str(&format!(
            r#"{{"bufferView":{pos_bv},"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":{nrm_bv},"componentType":5126,"count":{},"type":"VEC3"}}"#,
            p.positions.len(),
            p.bmin[0], p.bmin[1], p.bmin[2],
            p.bmax[0], p.bmax[1], p.bmax[2],
            p.normals.len(),
        ));

        let uv_acc_opt = if let Some((uv_off, uv_blen)) = uv_slice {
            let uv_bv = bv_idx;
            let uv_acc = acc_idx;
            bv_idx += 1;
            acc_idx += 1;
            bviews_json.push_str(&format!(
                r#",{{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_blen},"target":34962}}"#
            ));
            accs_json.push_str(&format!(
                r#",{{"bufferView":{uv_bv},"componentType":5126,"count":{},"type":"VEC2"}}"#,
                p.uvs.len(),
            ));
            Some(uv_acc)
        } else {
            None
        };

        let tan_acc_opt = if let Some((tan_off, tan_blen)) = tan_slice {
            let tan_bv = bv_idx;
            let tan_acc = acc_idx;
            bv_idx += 1;
            acc_idx += 1;
            bviews_json.push_str(&format!(
                r#",{{"buffer":0,"byteOffset":{tan_off},"byteLength":{tan_blen},"target":34962}}"#
            ));
            accs_json.push_str(&format!(
                r#",{{"bufferView":{tan_bv},"componentType":5126,"count":{},"type":"VEC4"}}"#,
                p.tangents.len(),
            ));
            Some(tan_acc)
        } else {
            None
        };

        let col_acc_opt = if let Some((col_off, col_blen)) = col_slice {
            let col_bv = bv_idx;
            let col_acc = acc_idx;
            bv_idx += 1;
            acc_idx += 1;
            bviews_json.push_str(&format!(
                r#",{{"buffer":0,"byteOffset":{col_off},"byteLength":{col_blen},"target":34962}}"#
            ));
            accs_json.push_str(&format!(
                r#",{{"bufferView":{col_bv},"componentType":5123,"normalized":true,"count":{},"type":"VEC4"}}"#,
                p.colors.len(),
            ));
            Some(col_acc)
        } else {
            None
        };

        let idx_bv = bv_idx;
        let idx_acc = acc_idx;
        bv_idx += 1;
        acc_idx += 1;
        bviews_json.push_str(&format!(
            r#",{{"buffer":0,"byteOffset":{idx_off},"byteLength":{idx_blen},"target":34963}}"#
        ));
        accs_json.push_str(&format!(
            r#",{{"bufferView":{idx_bv},"componentType":{idx_ctype},"count":{},"type":"SCALAR"}}"#,
            p.indices.len(),
        ));

        let mut attrs = format!(r#"{{"POSITION":{pos_acc},"NORMAL":{nrm_acc}"#);
        if let Some(uv_acc) = uv_acc_opt {
            attrs.push_str(&format!(r#","TEXCOORD_0":{uv_acc}"#));
        }
        if let Some(tan_acc) = tan_acc_opt {
            attrs.push_str(&format!(r#","TANGENT":{tan_acc}"#));
        }
        if let Some(col_acc) = col_acc_opt {
            attrs.push_str(&format!(r#","COLOR_0":{col_acc}"#));
        }
        attrs.push('}');
        let p_ext = match prim_extras.get(k).and_then(Option::as_ref) {
            Some(ex) => format!(r#","extras":{ex}"#),
            None => String::new(),
        };
        if has_mats {
            prims_json.push_str(&format!(
                r#"{{"attributes":{attrs},"indices":{idx_acc},"material":{},"mode":4{p_ext}}}"#,
                p.gid
            ));
        } else if prim_has_translucent_vcolor(p) {
            prims_json.push_str(&format!(
                r#"{{"attributes":{attrs},"indices":{idx_acc},"material":0,"mode":4{p_ext}}}"#,
            ));
        } else {
            prims_json.push_str(&format!(
                r#"{{"attributes":{attrs},"indices":{idx_acc},"mode":4{p_ext}}}"#,
            ));
        }
    }

    let mesh_ext = match mesh_extras {
        Some(ref ex) => format!(r#","extras":{ex}"#),
        None => String::new(),
    };

    let mut used_extensions: BTreeSet<&'static str> = BTreeSet::new();
    let mut textures = GlbTextures::default();
    let any_vcolor_blend = !has_mats && prims.iter().any(prim_has_translucent_vcolor);
    let mats_json = if has_mats {
        // A material samples its images only if every primitive drawn with it has TEXCOORD_0.
        let mut gid_uvs: Vec<Option<bool>> = vec![None; mesh.materials.len()];
        let mut gid_vcolor_blend: Vec<bool> = vec![false; mesh.materials.len()];
        for p in &prims {
            let e = &mut gid_uvs[p.gid];
            *e = Some(e.unwrap_or(true) && !p.uvs.is_empty());
            if prim_has_translucent_vcolor(p) {
                gid_vcolor_blend[p.gid] = true;
            }
        }
        let mats: Vec<serde_json::Value> = mesh
            .materials
            .iter()
            .zip(&gid_uvs)
            .zip(&gid_vcolor_blend)
            .map(|((mat, uvs), &vcolor_blend)| {
                let mut obj = build_gltf_material(mat, &mut used_extensions);
                if vcolor_blend && obj.get("alphaMode").is_none() {
                    obj["alphaMode"] = serde_json::json!("BLEND");
                }
                textures.attach(&mut obj, mat, uvs.unwrap_or(false));
                obj
            })
            .collect();
        let mut json = format!(r#","materials":{}"#, serde_json::Value::Array(mats));
        if !textures.images.is_empty() {
            let [views, images, samplers, texs] = textures.write(&mut bin, bv_idx);
            for v in views.as_array().into_iter().flatten() {
                bviews_json.push_str(&format!(",{v}"));
            }
            json.push_str(&format!(r#","images":{images},"textures":{texs}"#));
            if !textures.samplers.is_empty() {
                json.push_str(&format!(r#","samplers":{samplers}"#));
            }
        }
        json
    } else if any_vcolor_blend {
        format!(r#","materials":[{}]"#, build_vcolor_blend_material())
    } else {
        String::new()
    };
    let exts_json = if used_extensions.is_empty() {
        String::new()
    } else {
        let list: Vec<&str> = used_extensions.into_iter().collect();
        format!(r#","extensionsUsed":{}"#, serde_json::json!(list))
    };

    let yup_flag = if yup { "true" } else { "false" };
    let name_json = serde_json::json!(name);
    let mpu = unit.meters_per_unit();
    let anchors = mesh.decal_anchors();
    let (asset_decals_json, node_extras_json) = if anchors.is_empty() {
        (String::new(), String::new())
    } else {
        let local_list: Vec<serde_json::Value> = anchors
            .iter()
            .map(|a| a.to_gltf_json(yup, mpu, None))
            .collect();
        let asset_list: Vec<serde_json::Value> = anchors
            .iter()
            .map(|a| a.to_gltf_json(yup, mpu, Some(name)))
            .collect();
        (
            format!(
                r#","sculta_decals":{}"#,
                serde_json::Value::Array(asset_list)
            ),
            format!(
                r#","extras":{{"sculta":{{"decal_anchors":{}}}}}"#,
                serde_json::Value::Array(local_list)
            ),
        )
    };
    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"sculta-core 0.4","extras":{{"sculta_yup":{}{}}}}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":{name_json}{}}}],"meshes":[{{"name":{name_json},"primitives":[{}]{mesh_ext}}}]{}{},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        yup_flag,
        asset_decals_json,
        node_extras_json,
        prims_json,
        mats_json,
        exts_json,
        bin.len(),
        bviews_json,
        accs_json,
    )
    .into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes()); // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing.
/// Multiple nodes referencing the same `Arc<PolyMesh>` share a single glTF mesh buffer.
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_scene_glb_bytes_with_unit(nodes, yup, Unit::Meter)
}

/// Multi-node glTF export with positions and node translations scaled from `unit` to metres.
/// Automatically runs O(V) structural/geometric deduplication (`deduplicate_scene_nodes`) so
/// translated, rotated, or scaled copies share a single glTF mesh buffer.
pub fn write_scene_glb_bytes_with_unit(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
    let wrapped: Vec<SceneExportNode<'_>> = nodes
        .iter()
        .map(|&(name, mesh, trans)| SceneExportNode {
            name,
            group: None,
            mesh,
            trs: Trs::from_translation(Vec3::new(trans[0], trans[1], trans[2])),
        })
        .collect();
    let opts = GlbSceneOptions {
        yup,
        ..Default::default()
    };
    write_scene_glb_bytes_with_options(&wrapped, unit, opts)
}

/// Hierarchical multi-node glTF 2.0 export with O(V) structural/geometric deduplication,
/// nested slash-path group nodes, and quantized `int4` packaging policy (`DataInstance`,
/// `EXT_mesh_gpu_instancing`, or spatial-cell GPU instancing).
pub fn write_scene_glb_bytes_with_options(
    nodes: &[crate::instancing::SceneExportNode<'_>],
    unit: Unit,
    opts: crate::instancing::GlbSceneOptions,
) -> Result<Vec<u8>, String> {
    write_grouped_scene_glb(nodes, unit, opts, &Default::default(), None)
}

pub(crate) fn write_grouped_scene_glb(
    nodes: &[crate::instancing::SceneExportNode<'_>],
    unit: Unit,
    opts: crate::instancing::GlbSceneOptions,
    frames: &std::collections::BTreeMap<&str, crate::instancing::Trs>,
    cache: Option<&SceneGlbCache>,
) -> Result<Vec<u8>, String> {
    use crate::instancing::{
        choose_scene_pack_strategy, deduplicate_scene_nodes, partition_spatial_cells,
        ClusterPackFeatures, DedupInstance, ScenePackStrategy,
    };
    use std::collections::{BTreeMap, HashMap};

    let k = unit.meters_per_unit();
    if nodes.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }

    let (prototypes, instances): (Vec<&std::sync::Arc<PolyMesh>>, Vec<DedupInstance<'_>>) =
        if opts.deduplicate {
            let dedup = deduplicate_scene_nodes(nodes);
            (dedup.prototypes, dedup.instances)
        } else {
            let mut protos: Vec<&std::sync::Arc<PolyMesh>> = Vec::new();
            let mut ptr_map: HashMap<usize, usize> = HashMap::new();
            let mut insts: Vec<DedupInstance<'_>> = Vec::with_capacity(nodes.len());
            for n in nodes {
                if n.mesh.faces.is_empty() || n.mesh.verts.is_empty() {
                    continue;
                }
                let ptr = std::sync::Arc::as_ptr(n.mesh) as usize;
                let proto_idx = *ptr_map.entry(ptr).or_insert_with(|| {
                    let id = protos.len();
                    protos.push(n.mesh);
                    id
                });
                insts.push(DedupInstance {
                    name: n.name,
                    group: n.group,
                    proto_idx,
                    trs: n.trs,
                });
            }
            (protos, insts)
        };

    if prototypes.is_empty() || instances.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }

    #[derive(Clone, Copy)]
    struct GlbBufferView {
        byte_offset: usize,
        byte_length: usize,
        target: Option<u32>,
    }
    #[derive(Clone, Copy)]
    struct GlbAccessor {
        buffer_view: usize,
        component_type: u32,
        count: usize,
        ty: &'static str,
        min_max: Option<([f32; 3], [f32; 3])>,
        normalized: bool,
    }
    struct GlbPrim {
        pos_acc: usize,
        nrm_acc: usize,
        uv_acc: Option<usize>,
        tan_acc: Option<usize>,
        col_acc: Option<usize>,
        indices_acc: usize,
        material: Option<usize>,
        extras: Option<serde_json::Value>,
    }
    struct GlbMesh<'a> {
        name: &'a str,
        primitives: Vec<GlbPrim>,
        extras: Option<serde_json::Value>,
    }
    struct GlbGpuExt {
        trans_acc: usize,
        rot_acc: Option<usize>,
        scale_acc: Option<usize>,
    }
    struct GlbNode {
        name: String,
        mesh: Option<usize>,
        children: Vec<usize>,
        translation: Option<[f32; 3]>,
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
        gpu_ext: Option<GlbGpuExt>,
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut bviews: Vec<GlbBufferView> = Vec::with_capacity(prototypes.len() * 4);
    let mut accessors: Vec<GlbAccessor> = Vec::with_capacity(prototypes.len() * 4);
    let mut gltf_materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_dedup: HashMap<String, usize> = HashMap::new();
    let mut textures = GlbTextures::default();
    let mut used_extensions: BTreeSet<&'static str> = BTreeSet::new();
    let mut gltf_meshes: Vec<GlbMesh<'_>> = Vec::with_capacity(prototypes.len());
    let mut proto_to_gltf_mesh: Vec<Option<usize>> = vec![None; prototypes.len()];

    let mut proto_clusters: Vec<Vec<usize>> = vec![Vec::new(); prototypes.len()];
    for (ii, inst) in instances.iter().enumerate() {
        proto_clusters[inst.proto_idx].push(ii);
    }

    // Concurrent exports can pack independently. Neither contention nor a
    // poisoned cache should prevent a scene from being written.
    let mut next = cache.and_then(|c| c.packed.try_lock().ok());
    let mut previous = next.as_deref_mut().map(std::mem::take).unwrap_or_default();
    let mut remaining = if cfg!(target_arch = "wasm32") { 4 } else { 16 } * 1024 * 1024;
    for (pi, arc_mesh) in prototypes.iter().enumerate() {
        let mesh = arc_mesh.as_ref();
        let has_mats = !mesh.materials.is_empty();
        // The prepared mesh already includes pivot and smoothing changes.
        // Placement, node names and material slots are resolved afresh below.
        let key = Arc::as_ptr(arc_mesh) as usize;
        let packed = previous
            .remove(&key)
            .filter(|entry| {
                entry.unit == unit
                    && entry.yup == opts.yup
                    && entry.by_corner == opts.by_corner
                    && entry.source.as_ptr() == Arc::as_ptr(arc_mesh)
            })
            .map_or_else(
                || pack_glb_primitives_with_mode(mesh, opts.yup, k, opts.by_corner),
                |entry| entry.primitives,
            );
        if packed.is_empty() {
            continue;
        }
        let (mesh_extras, prim_extras) = build_glb_topology_extras(mesh, &packed, opts.yup, k);

        let mut prims: Vec<GlbPrim> = Vec::with_capacity(packed.len());
        let est_bin: usize = packed
            .iter()
            .map(|p| {
                let idx_bytes = if p.positions.len() < u16::MAX as usize {
                    p.indices.len() * 2 + 4
                } else {
                    p.indices.len() * 4 + 4
                };
                p.positions.len() * 12
                    + p.normals.len() * 12
                    + p.uvs.len() * 8
                    + p.tangents.len() * 16
                    + p.colors.len() * 8
                    + idx_bytes
                    + 4
            })
            .sum();
        bin.reserve(est_bin);
        for (p_idx, p) in packed.iter().enumerate() {
            while (bin.len() & 3) != 0 {
                bin.push(0);
            }
            let pos_off = bin.len();
            push_le_f32_arrays(&mut bin, &p.positions);
            let pos_bv = bviews.len();
            bviews.push(GlbBufferView {
                byte_offset: pos_off,
                byte_length: p.positions.len() * 12,
                target: Some(34962),
            });
            let pos_acc = accessors.len();
            accessors.push(GlbAccessor {
                buffer_view: pos_bv,
                component_type: 5126,
                count: p.positions.len(),
                ty: "VEC3",
                min_max: Some((p.bmin, p.bmax)),
                normalized: false,
            });

            let nrm_off = bin.len();
            push_le_f32_arrays(&mut bin, &p.normals);
            let nrm_bv = bviews.len();
            bviews.push(GlbBufferView {
                byte_offset: nrm_off,
                byte_length: p.normals.len() * 12,
                target: Some(34962),
            });
            let nrm_acc = accessors.len();
            accessors.push(GlbAccessor {
                buffer_view: nrm_bv,
                component_type: 5126,
                count: p.normals.len(),
                ty: "VEC3",
                min_max: None,
                normalized: false,
            });

            let uv_acc = if !p.uvs.is_empty() {
                let uv_off = bin.len();
                push_le_f32_arrays(&mut bin, &p.uvs);
                let uv_bv = bviews.len();
                bviews.push(GlbBufferView {
                    byte_offset: uv_off,
                    byte_length: p.uvs.len() * 8,
                    target: Some(34962),
                });
                let acc = accessors.len();
                accessors.push(GlbAccessor {
                    buffer_view: uv_bv,
                    component_type: 5126,
                    count: p.uvs.len(),
                    ty: "VEC2",
                    min_max: None,
                    normalized: false,
                });
                Some(acc)
            } else {
                None
            };
            let tan_acc = if !p.tangents.is_empty() {
                let tan_off = bin.len();
                push_le_f32_arrays(&mut bin, &p.tangents);
                let tan_bv = bviews.len();
                bviews.push(GlbBufferView {
                    byte_offset: tan_off,
                    byte_length: p.tangents.len() * 16,
                    target: Some(34962),
                });
                let acc = accessors.len();
                accessors.push(GlbAccessor {
                    buffer_view: tan_bv,
                    component_type: 5126,
                    count: p.tangents.len(),
                    ty: "VEC4",
                    min_max: None,
                    normalized: false,
                });
                Some(acc)
            } else {
                None
            };
            let col_acc = if !p.colors.is_empty() {
                let col_off = bin.len();
                push_le_u16_arrays(&mut bin, &p.colors);
                let col_bv = bviews.len();
                bviews.push(GlbBufferView {
                    byte_offset: col_off,
                    byte_length: p.colors.len() * 8,
                    target: Some(34962),
                });
                let acc = accessors.len();
                accessors.push(GlbAccessor {
                    buffer_view: col_bv,
                    component_type: 5123,
                    count: p.colors.len(),
                    ty: "VEC4",
                    min_max: None,
                    normalized: true,
                });
                Some(acc)
            } else {
                None
            };

            let ioff = bin.len();
            let use_u16 = p.positions.len() < u16::MAX as usize;
            let (ictype, iblen) = if use_u16 {
                extend_le_u16_from_u32(&mut bin, &p.indices);
                (5123u32, p.indices.len() * 2)
            } else {
                push_le_u32_slice(&mut bin, &p.indices);
                (5125u32, p.indices.len() * 4)
            };
            while (bin.len() & 3) != 0 {
                bin.push(0);
            }
            let ibv = bviews.len();
            bviews.push(GlbBufferView {
                byte_offset: ioff,
                byte_length: iblen,
                target: Some(34963),
            });
            let iacc = accessors.len();
            accessors.push(GlbAccessor {
                buffer_view: ibv,
                component_type: ictype,
                count: p.indices.len(),
                ty: "SCALAR",
                min_max: None,
                normalized: false,
            });

            let vcolor_blend = prim_has_translucent_vcolor(p);
            let material = if has_mats {
                let mat = &mesh.materials[p.gid];
                let mut obj = build_gltf_material(mat, &mut used_extensions);
                if vcolor_blend && obj.get("alphaMode").is_none() {
                    obj["alphaMode"] = serde_json::json!("BLEND");
                }
                textures.attach(&mut obj, mat, !p.uvs.is_empty());
                // Same factors but different alpha mode or images (or none) must stay separate materials.
                let key = format!(
                    "{}:{}:{}:{}",
                    gltf_material_dedup_key(mat),
                    obj["alphaMode"],
                    obj["pbrMetallicRoughness"]["baseColorTexture"],
                    obj["emissiveTexture"]
                );
                let mslot = *mat_dedup.entry(key).or_insert_with(|| {
                    let idx = gltf_materials.len();
                    gltf_materials.push(obj);
                    idx
                });
                Some(mslot)
            } else if vcolor_blend {
                let mslot = *mat_dedup
                    .entry("__sculta_vcolor_blend__".to_string())
                    .or_insert_with(|| {
                        let idx = gltf_materials.len();
                        gltf_materials.push(build_vcolor_blend_material());
                        idx
                    });
                Some(mslot)
            } else {
                None
            };
            prims.push(GlbPrim {
                pos_acc,
                nrm_acc,
                uv_acc,
                tan_acc,
                col_acc,
                indices_acc: iacc,
                material,
                extras: prim_extras.get(p_idx).and_then(Clone::clone),
            });
        }

        let mesh_name = proto_clusters[pi]
            .first()
            .map(|&ii| instances[ii].name)
            .unwrap_or("mesh");
        let mid = gltf_meshes.len();
        gltf_meshes.push(GlbMesh {
            name: mesh_name,
            primitives: prims,
            extras: mesh_extras,
        });
        proto_to_gltf_mesh[pi] = Some(mid);
        if let Some(entries) = next.as_deref_mut().filter(|m| m.len() < 1024) {
            let size = packed.capacity() * std::mem::size_of::<PackedGlbPrim>()
                + packed.iter().map(PackedGlbPrim::buffer_bytes).sum::<usize>();
            if size <= remaining {
                remaining -= size;
                entries.insert(key, CachedGeometry {
                    source: Arc::downgrade(arc_mesh),
                    unit,
                    yup: opts.yup,
                    by_corner: opts.by_corner,
                    primitives: packed,
                });
            }
        }
    }
    drop(previous);
    drop(next);

    let mut gltf_nodes: Vec<GlbNode> = Vec::with_capacity(instances.len() + frames.len());
    let mut root_node_indices: Vec<usize> = Vec::with_capacity(instances.len());
    let mut group_node_map: HashMap<String, usize> = HashMap::new();
    let mut group_children: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    // Keep deduplication and spatial batching in world space. Only emitted TRS is local.
    let local = |world: crate::instancing::Trs, parent: Option<&str>| {
        parent
            .and_then(|path| frames.get(path))
            .map_or(world, |frame| world.relative_to_rigid(frame))
            .to_gltf_space(opts.yup, k)
    };
    let local_trs = |inst: &DedupInstance<'_>| local(inst.trs, inst.group);

    let ensure_group = |group_path: &str,
                        gltf_nodes: &mut Vec<GlbNode>,
                        root_nodes: &mut Vec<usize>,
                        group_map: &mut HashMap<String, usize>,
                        children_map: &mut BTreeMap<usize, Vec<usize>>|
     -> Option<usize> {
        let mut cur_path = String::new();
        let mut parent_idx: Option<usize> = None;
        for seg in group_path
            .split('/')
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !cur_path.is_empty() {
                cur_path.push('/');
            }
            cur_path.push_str(seg);
            let idx = if let Some(&existing) = group_map.get(&cur_path) {
                existing
            } else {
                let id = gltf_nodes.len();
                let mut translation = None;
                let mut rotation = None;
                if !frames.is_empty() {
                    let parent = cur_path.rsplit_once('/').map(|(path, _)| path);
                    let world = frames
                        .get(cur_path.as_str())
                        .copied()
                        .unwrap_or(crate::instancing::Trs::IDENTITY);
                    let trs = local(world, parent);
                    if trs.translation != [0.; 3] {
                        translation = Some(trs.translation.map(|v| v as f32));
                    }
                    if trs.has_rotation() {
                        rotation = Some(trs.rotation.map(|v| v as f32));
                    }
                }
                gltf_nodes.push(GlbNode {
                    name: seg.to_string(),
                    mesh: None,
                    children: Vec::new(),
                    translation,
                    rotation,
                    scale: None,
                    gpu_ext: None,
                });
                group_map.insert(cur_path.clone(), id);
                if let Some(pidx) = parent_idx {
                    children_map.entry(pidx).or_default().push(id);
                } else {
                    root_nodes.push(id);
                }
                id
            };
            parent_idx = Some(idx);
        }
        parent_idx
    };

    let push_child_node =
        |node_obj: GlbNode,
         group: Option<&str>,
         gltf_nodes: &mut Vec<GlbNode>,
         root_nodes: &mut Vec<usize>,
         group_map: &mut HashMap<String, usize>,
         children_map: &mut BTreeMap<usize, Vec<usize>>| {
            let parent = group
                .and_then(|g| ensure_group(g, gltf_nodes, root_nodes, group_map, children_map));
            let node_idx = gltf_nodes.len();
            gltf_nodes.push(node_obj);
            if let Some(pidx) = parent {
                children_map.entry(pidx).or_default().push(node_idx);
            } else {
                root_nodes.push(node_idx);
            }
        };

    let emit_trs_node = |name: &str, mesh_idx: usize, trs: crate::instancing::Trs| -> GlbNode {
        GlbNode {
            name: name.to_string(),
            mesh: Some(mesh_idx),
            children: Vec::new(),
            translation: trs.has_translation().then(|| {
                [
                    trs.translation[0] as f32,
                    trs.translation[1] as f32,
                    trs.translation[2] as f32,
                ]
            }),
            rotation: trs.has_rotation().then(|| {
                [
                    trs.rotation[0] as f32,
                    trs.rotation[1] as f32,
                    trs.rotation[2] as f32,
                    trs.rotation[3] as f32,
                ]
            }),
            scale: trs.has_scale().then(|| {
                [
                    trs.scale[0] as f32,
                    trs.scale[1] as f32,
                    trs.scale[2] as f32,
                ]
            }),
            gpu_ext: None,
        }
    };

    let mut used_gpu_instancing = false;

    let mut proto_strategies: Vec<ScenePackStrategy> =
        vec![ScenePackStrategy::Standalone; prototypes.len()];
    for (pi, idxs) in proto_clusters.iter().enumerate() {
        let Some(_) = proto_to_gltf_mesh[pi] else {
            continue;
        };
        let proto = prototypes[pi];
        let proto_bb = proto.aabb();
        let proto_diag = proto_bb.size().len().max(1e-6);
        let proto_center = (proto_bb.min + proto_bb.max) * 0.5;

        let mut cmin = [f64::INFINITY; 3];
        let mut cmax = [f64::NEG_INFINITY; 3];
        let mut has_rot = false;
        let mut has_nonunif = false;
        let mut group_counts: HashMap<Option<&str>, usize> = HashMap::new();
        for &ii in idxs {
            let inst = &instances[ii];
            let c = inst.trs.apply_point(proto_center);
            cmin[0] = cmin[0].min(c.x);
            cmin[1] = cmin[1].min(c.y);
            cmin[2] = cmin[2].min(c.z);
            cmax[0] = cmax[0].max(c.x);
            cmax[1] = cmax[1].max(c.y);
            cmax[2] = cmax[2].max(c.z);
            has_rot |= inst.trs.has_rotation();
            has_nonunif |= inst.trs.is_nonuniform_scale();
            *group_counts.entry(inst.group).or_insert(0) += 1;
        }
        let spread_diag = ((cmax[0] - cmin[0]).powi(2)
            + (cmax[1] - cmin[1]).powi(2)
            + (cmax[2] - cmin[2]).powi(2))
        .sqrt();
        let max_grp = group_counts.values().copied().max().unwrap_or(0);
        let feats = ClusterPackFeatures {
            instance_count: idxs.len(),
            faces_per_instance: proto.faces.len(),
            verts_per_instance: proto.verts.len(),
            material_count: proto.materials.len().max(1),
            has_uvs: proto.faces.iter().any(|f| !f.uvs.is_empty()),
            has_rotation: has_rot,
            has_nonuniform_scale: has_nonunif,
            spatial_spread_ratio: spread_diag / proto_diag,
            same_group_fraction: if idxs.is_empty() {
                0.0
            } else {
                max_grp as f64 / idxs.len() as f64
            },
            allow_gpu_instancing: opts.gpu_instancing,
            preserve_node_names: opts.preserve_node_names,
        };
        proto_strategies[pi] = choose_scene_pack_strategy(&feats);
    }

    let mut emitted_gpu_proto = vec![false; prototypes.len()];
    for inst in &instances {
        let Some(mesh_idx) = proto_to_gltf_mesh[inst.proto_idx] else {
            continue;
        };
        let strat = proto_strategies[inst.proto_idx];
        match strat {
            ScenePackStrategy::Standalone | ScenePackStrategy::DataInstance => {
                let gtrs = local_trs(inst);
                push_child_node(
                    emit_trs_node(inst.name, mesh_idx, gtrs),
                    inst.group,
                    &mut gltf_nodes,
                    &mut root_node_indices,
                    &mut group_node_map,
                    &mut group_children,
                );
            }
            ScenePackStrategy::GpuInstance | ScenePackStrategy::GpuInstanceSpatialCells => {
                if emitted_gpu_proto[inst.proto_idx] {
                    continue;
                }
                emitted_gpu_proto[inst.proto_idx] = true;
                let cluster = &proto_clusters[inst.proto_idx];
                let proto = prototypes[inst.proto_idx];
                let proto_center = {
                    let bb = proto.aabb();
                    (bb.min + bb.max) * 0.5
                };
                let mut by_group: BTreeMap<Option<&str>, Vec<usize>> = BTreeMap::new();
                for &ii in cluster {
                    by_group.entry(instances[ii].group).or_default().push(ii);
                }

                let world_centers: Vec<[f64; 3]> = instances
                    .iter()
                    .map(|it| {
                        let c = it.trs.apply_point(proto_center);
                        [c.x, c.y, c.z]
                    })
                    .collect();

                for (grp_opt, grp_idxs) in by_group {
                    let batches = if strat == ScenePackStrategy::GpuInstanceSpatialCells {
                        partition_spatial_cells(&world_centers, &grp_idxs)
                    } else {
                        vec![grp_idxs]
                    };
                    let multi_cell = batches.len() > 1;
                    for (cell_i, batch) in batches.into_iter().enumerate() {
                        if batch.len() == 1 {
                            let one = &instances[batch[0]];
                            let gtrs = local_trs(one);
                            push_child_node(
                                emit_trs_node(one.name, mesh_idx, gtrs),
                                grp_opt,
                                &mut gltf_nodes,
                                &mut root_node_indices,
                                &mut group_node_map,
                                &mut group_children,
                            );
                            continue;
                        }
                        let gtrs_list: Vec<crate::instancing::Trs> =
                            batch.iter().map(|&ii| local_trs(&instances[ii])).collect();
                        let any_rot = gtrs_list.iter().any(|t| t.has_rotation());
                        let any_scale = gtrs_list.iter().any(|t| t.has_scale());

                        while (bin.len() & 3) != 0 {
                            bin.push(0);
                        }
                        let t_off = bin.len();
                        for t in &gtrs_list {
                            for c in t.translation {
                                bin.extend_from_slice(&(c as f32).to_le_bytes());
                            }
                        }
                        let t_bv = bviews.len();
                        bviews.push(GlbBufferView {
                            byte_offset: t_off,
                            byte_length: gtrs_list.len() * 12,
                            target: None,
                        });
                        let t_acc = accessors.len();
                        accessors.push(GlbAccessor {
                            buffer_view: t_bv,
                            component_type: 5126,
                            count: gtrs_list.len(),
                            ty: "VEC3",
                            min_max: None,
                            normalized: false,
                        });

                        let rot_acc = if any_rot {
                            let r_off = bin.len();
                            for t in &gtrs_list {
                                for c in t.rotation {
                                    bin.extend_from_slice(&(c as f32).to_le_bytes());
                                }
                            }
                            let r_bv = bviews.len();
                            bviews.push(GlbBufferView {
                                byte_offset: r_off,
                                byte_length: gtrs_list.len() * 16,
                                target: None,
                            });
                            let acc = accessors.len();
                            accessors.push(GlbAccessor {
                                buffer_view: r_bv,
                                component_type: 5126,
                                count: gtrs_list.len(),
                                ty: "VEC4",
                                min_max: None,
                                normalized: false,
                            });
                            Some(acc)
                        } else {
                            None
                        };

                        let scale_acc = if any_scale {
                            let s_off = bin.len();
                            for t in &gtrs_list {
                                for c in t.scale {
                                    bin.extend_from_slice(&(c as f32).to_le_bytes());
                                }
                            }
                            let s_bv = bviews.len();
                            bviews.push(GlbBufferView {
                                byte_offset: s_off,
                                byte_length: gtrs_list.len() * 12,
                                target: None,
                            });
                            let acc = accessors.len();
                            accessors.push(GlbAccessor {
                                buffer_view: s_bv,
                                component_type: 5126,
                                count: gtrs_list.len(),
                                ty: "VEC3",
                                min_max: None,
                                normalized: false,
                            });
                            Some(acc)
                        } else {
                            None
                        };

                        let base_name = instances[batch[0]].name;
                        let node_name = if multi_cell {
                            format!("{base_name}_cell{cell_i}")
                        } else {
                            format!("{base_name}_instances")
                        };
                        push_child_node(
                            GlbNode {
                                name: node_name,
                                mesh: Some(mesh_idx),
                                children: Vec::new(),
                                translation: None,
                                rotation: None,
                                scale: None,
                                gpu_ext: Some(GlbGpuExt {
                                    trans_acc: t_acc,
                                    rot_acc,
                                    scale_acc,
                                }),
                            },
                            grp_opt,
                            &mut gltf_nodes,
                            &mut root_node_indices,
                            &mut group_node_map,
                            &mut group_children,
                        );
                        used_gpu_instancing = true;
                    }
                }
            }
        }
    }

    for (pidx, children) in group_children {
        if !children.is_empty() {
            gltf_nodes[pidx].children = children;
        }
    }

    if gltf_nodes.is_empty() || root_node_indices.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    let mut extra_bviews: Vec<serde_json::Value> = Vec::new();
    let texture_json = (!textures.images.is_empty()).then(|| {
        let [views, images, samplers, texs] = textures.write(&mut bin, bviews.len());
        extra_bviews.extend(views.as_array().into_iter().flatten().cloned());
        (images, samplers, texs)
    });
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    if used_gpu_instancing {
        used_extensions.insert("EXT_mesh_gpu_instancing");
    }

    // Serialize glTF JSON directly into `Vec<u8>` in exact alphabetical key order (byte-identical
    // to `serde_json::Value::to_string()`, avoiding hundreds of `BTreeMap<String, Value>` allocations).
    #[inline]
    fn push_json_f32_as_f64(out: &mut Vec<u8>, v: f32) {
        let f = f64::from(v);
        if f.is_finite() {
            let _ = serde_json::to_writer(&mut *out, &f);
        } else {
            out.extend_from_slice(b"null");
        }
    }
    #[inline]
    fn push_json_str(out: &mut Vec<u8>, s: &str) {
        let _ = serde_json::to_writer(&mut *out, s);
    }
    #[inline]
    fn push_json_f32_arr<const N: usize>(out: &mut Vec<u8>, arr: &[f32; N]) {
        out.push(b'[');
        for (i, &v) in arr.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            push_json_f32_as_f64(out, v);
        }
        out.push(b']');
    }

    let est_json =
        accessors.len() * 128 + bviews.len() * 72 + gltf_meshes.len() * 96 + gltf_nodes.len() * 96 + 256;
    let mut json_bytes: Vec<u8> = Vec::with_capacity(est_json);
    json_bytes.extend_from_slice(br#"{"accessors":["#);
    for (i, a) in accessors.iter().enumerate() {
        if i > 0 {
            json_bytes.push(b',');
        }
        json_bytes.extend_from_slice(br#"{"bufferView":"#);
        push_usize(&mut json_bytes, a.buffer_view);
        json_bytes.extend_from_slice(br#","componentType":"#);
        push_usize(&mut json_bytes, a.component_type as usize);
        json_bytes.extend_from_slice(br#","count":"#);
        push_usize(&mut json_bytes, a.count);
        if let Some((bmin, bmax)) = a.min_max {
            json_bytes.extend_from_slice(br#","max":"#);
            push_json_f32_arr(&mut json_bytes, &bmax);
            json_bytes.extend_from_slice(br#","min":"#);
            push_json_f32_arr(&mut json_bytes, &bmin);
        }
        if a.normalized {
            json_bytes.extend_from_slice(br#","normalized":true"#);
        }
        json_bytes.extend_from_slice(br#","type":""#);
        json_bytes.extend_from_slice(a.ty.as_bytes());
        json_bytes.extend_from_slice(br#""}"#);
    }
    json_bytes.extend_from_slice(br#"],"asset":{"extras":{"sculta_yup":"#);
    json_bytes.extend_from_slice(if opts.yup { b"true" } else { b"false" });
    json_bytes.extend_from_slice(br#"},"generator":"sculta-core 0.4","version":"2.0"},"bufferViews":["#);
    for (i, bv) in bviews.iter().enumerate() {
        if i > 0 {
            json_bytes.push(b',');
        }
        json_bytes.extend_from_slice(br#"{"buffer":0,"byteLength":"#);
        push_usize(&mut json_bytes, bv.byte_length);
        json_bytes.extend_from_slice(br#","byteOffset":"#);
        push_usize(&mut json_bytes, bv.byte_offset);
        if let Some(t) = bv.target {
            json_bytes.extend_from_slice(br#","target":"#);
            push_usize(&mut json_bytes, t as usize);
        }
        json_bytes.push(b'}');
    }
    for (i, ev) in extra_bviews.iter().enumerate() {
        if i > 0 || !bviews.is_empty() {
            json_bytes.push(b',');
        }
        let _ = serde_json::to_writer(&mut json_bytes, ev);
    }
    json_bytes.extend_from_slice(br#"],"buffers":[{"byteLength":"#);
    push_usize(&mut json_bytes, bin.len());
    json_bytes.extend_from_slice(br#"}]"#);
    if used_gpu_instancing {
        json_bytes.extend_from_slice(br#","extensionsRequired":["EXT_mesh_gpu_instancing"]"#);
    }
    if !used_extensions.is_empty() {
        json_bytes.extend_from_slice(br#","extensionsUsed":["#);
        for (i, ext) in used_extensions.iter().enumerate() {
            if i > 0 {
                json_bytes.push(b',');
            }
            push_json_str(&mut json_bytes, ext);
        }
        json_bytes.push(b']');
    }
    if let Some((ref images, _, _)) = texture_json {
        json_bytes.extend_from_slice(br#","images":"#);
        let _ = serde_json::to_writer(&mut json_bytes, images);
    }
    if !gltf_materials.is_empty() {
        json_bytes.extend_from_slice(br#","materials":"#);
        let _ = serde_json::to_writer(&mut json_bytes, &gltf_materials);
    }
    json_bytes.extend_from_slice(br#","meshes":["#);
    for (i, m) in gltf_meshes.iter().enumerate() {
        if i > 0 {
            json_bytes.push(b',');
        }
        json_bytes.push(b'{');
        if let Some(ref me) = m.extras {
            json_bytes.extend_from_slice(br#""extras":"#);
            let _ = serde_json::to_writer(&mut json_bytes, me);
            json_bytes.push(b',');
        }
        json_bytes.extend_from_slice(br#""name":"#);
        push_json_str(&mut json_bytes, m.name);
        json_bytes.extend_from_slice(br#","primitives":["#);
        for (pi, p) in m.primitives.iter().enumerate() {
            if pi > 0 {
                json_bytes.push(b',');
            }
            json_bytes.extend_from_slice(br#"{"attributes":{"#);
            if let Some(c) = p.col_acc {
                json_bytes.extend_from_slice(br#""COLOR_0":"#);
                push_usize(&mut json_bytes, c);
                json_bytes.push(b',');
            }
            json_bytes.extend_from_slice(br#""NORMAL":"#);
            push_usize(&mut json_bytes, p.nrm_acc);
            json_bytes.extend_from_slice(br#","POSITION":"#);
            push_usize(&mut json_bytes, p.pos_acc);
            if let Some(t) = p.tan_acc {
                json_bytes.extend_from_slice(br#","TANGENT":"#);
                push_usize(&mut json_bytes, t);
            }
            if let Some(u) = p.uv_acc {
                json_bytes.extend_from_slice(br#","TEXCOORD_0":"#);
                push_usize(&mut json_bytes, u);
            }
            json_bytes.push(b'}');
            if let Some(ref pe) = p.extras {
                json_bytes.extend_from_slice(br#","extras":"#);
                let _ = serde_json::to_writer(&mut json_bytes, pe);
            }
            json_bytes.extend_from_slice(br#","indices":"#);
            push_usize(&mut json_bytes, p.indices_acc);
            if let Some(mat) = p.material {
                json_bytes.extend_from_slice(br#","material":"#);
                push_usize(&mut json_bytes, mat);
            }
            json_bytes.extend_from_slice(br#","mode":4}"#);
        }
        json_bytes.extend_from_slice(br#"]}"#);
    }
    json_bytes.extend_from_slice(br#"],"nodes":["#);
    for (i, n) in gltf_nodes.iter().enumerate() {
        if i > 0 {
            json_bytes.push(b',');
        }
        json_bytes.push(b'{');
        let mut first_field = true;
        if !n.children.is_empty() {
            json_bytes.extend_from_slice(br#""children":["#);
            for (ci, &ch) in n.children.iter().enumerate() {
                if ci > 0 {
                    json_bytes.push(b',');
                }
                push_usize(&mut json_bytes, ch);
            }
            json_bytes.push(b']');
            first_field = false;
        }
        if let Some(ref ext) = n.gpu_ext {
            if !first_field {
                json_bytes.push(b',');
            }
            json_bytes.extend_from_slice(br#""extensions":{"EXT_mesh_gpu_instancing":{"attributes":{"#);
            let mut ea_first = true;
            if let Some(r) = ext.rot_acc {
                json_bytes.extend_from_slice(br#""ROTATION":"#);
                push_usize(&mut json_bytes, r);
                ea_first = false;
            }
            if let Some(s) = ext.scale_acc {
                if !ea_first {
                    json_bytes.push(b',');
                }
                json_bytes.extend_from_slice(br#""SCALE":"#);
                push_usize(&mut json_bytes, s);
                ea_first = false;
            }
            if !ea_first {
                json_bytes.push(b',');
            }
            json_bytes.extend_from_slice(br#""TRANSLATION":"#);
            push_usize(&mut json_bytes, ext.trans_acc);
            json_bytes.extend_from_slice(br#"}}}"#);
            first_field = false;
        }
        if let Some(mid) = n.mesh {
            if !first_field {
                json_bytes.push(b',');
            }
            json_bytes.extend_from_slice(br#""mesh":"#);
            push_usize(&mut json_bytes, mid);
            first_field = false;
        }
        if !first_field {
            json_bytes.push(b',');
        }
        json_bytes.extend_from_slice(br#""name":"#);
        push_json_str(&mut json_bytes, &n.name);
        if let Some(rot) = n.rotation {
            json_bytes.extend_from_slice(br#","rotation":"#);
            push_json_f32_arr(&mut json_bytes, &rot);
        }
        if let Some(sc) = n.scale {
            json_bytes.extend_from_slice(br#","scale":"#);
            push_json_f32_arr(&mut json_bytes, &sc);
        }
        if let Some(tr) = n.translation {
            json_bytes.extend_from_slice(br#","translation":"#);
            push_json_f32_arr(&mut json_bytes, &tr);
        }
        json_bytes.push(b'}');
    }
    json_bytes.push(b']');
    if let Some((_, ref samplers, _)) = texture_json {
        if samplers.as_array().is_some_and(|a| !a.is_empty()) {
            json_bytes.extend_from_slice(br#","samplers":"#);
            let _ = serde_json::to_writer(&mut json_bytes, samplers);
        }
    }
    json_bytes.extend_from_slice(br#","scene":0,"scenes":[{"nodes":["#);
    for (i, &ri) in root_node_indices.iter().enumerate() {
        if i > 0 {
            json_bytes.push(b',');
        }
        push_usize(&mut json_bytes, ri);
    }
    json_bytes.extend_from_slice(br#"]}]"#);
    if let Some((_, _, ref texs)) = texture_json {
        json_bytes.extend_from_slice(br#","textures":"#);
        let _ = serde_json::to_writer(&mut json_bytes, texs);
    }
    json_bytes.push(b'}');

    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat/smooth normals,
/// optional explicit `TEXCOORD_0` UVs (omitted when no UVs exist so smooth `(POSITION, NORMAL)` vertices weld cleanly),
/// and optional per-face PBR `materials`.
/// Note: `yup = true` emits glTF 2.0 spec-compliant Y-up coordinates (`(x,y,z) -> (x,z,-y)`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    write_glb_with_unit(mesh, path, yup, Unit::Meter)
}

/// Write a `.glb` file, scaling positions from `unit` to glTF metres.
pub fn write_glb_with_unit(
    mesh: &PolyMesh,
    path: &Path,
    yup: bool,
    unit: Unit,
) -> Result<(), String> {
    write_named_glb(mesh, path, yup, unit, "sculta_mesh")
}

fn write_named_glb(
    mesh: &PolyMesh,
    path: &Path,
    yup: bool,
    unit: Unit,
    name: &str,
) -> Result<(), String> {
    let bytes = write_named_glb_bytes(mesh, yup, unit, name)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

const DEC2: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

#[inline]
fn push_le_f32_arrays<const N: usize>(out: &mut Vec<u8>, data: &[[f32; N]]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(data);
        // SAFETY: `[f32; N]` is tightly packed with no padding bytes and native little-endian layout.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(std::mem::size_of_val(data));
        for v in data {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
}

#[inline]
fn push_le_u16_arrays<const N: usize>(out: &mut Vec<u8>, data: &[[u16; N]]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(data);
        // SAFETY: `[u16; N]` is tightly packed with no padding bytes and native little-endian layout.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(std::mem::size_of_val(data));
        for v in data {
            for &c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
}

#[inline]
fn push_le_u32_slice(out: &mut Vec<u8>, data: &[u32]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = std::mem::size_of_val(data);
        // SAFETY: `u32` has no padding bytes and native little-endian layout.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), byte_len) };
        out.extend_from_slice(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(std::mem::size_of_val(data));
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

#[inline(always)]
fn push_bytes_fixed8(out: &mut Vec<u8>, src: &[u8; 32], pos: usize, len: usize) {
    debug_assert!(len <= 8 && pos + 8 <= src.len());
    out.reserve(8);
    let old_len = out.len();
    let chunk = src[pos..pos + 8].as_ptr();
    // SAFETY: `out.reserve(8)` ensures at least 8 writable spare bytes starting at `old_len`.
    let out_ptr = unsafe { out.as_mut_ptr().add(old_len) };
    // SAFETY: `chunk` points to 8 initialized stack bytes, `out_ptr` has 8 writable spare bytes, non-overlapping.
    unsafe { std::ptr::copy_nonoverlapping(chunk, out_ptr, 8) };
    // SAFETY: `out[old_len..old_len + len]` has been initialized from `src[pos..pos + len]`.
    unsafe { out.set_len(old_len + len) };
}

#[inline(always)]
fn push_bytes_fixed16(out: &mut Vec<u8>, src: &[u8; 40], pos: usize, len: usize) {
    debug_assert!(len <= 16 && pos + 16 <= src.len());
    out.reserve(16);
    let old_len = out.len();
    let chunk = src[pos..pos + 16].as_ptr();
    // SAFETY: `out.reserve(16)` ensures at least 16 writable spare bytes starting at `old_len`.
    let out_ptr = unsafe { out.as_mut_ptr().add(old_len) };
    // SAFETY: `chunk` points to 16 initialized stack bytes, `out_ptr` has 16 writable spare bytes, non-overlapping.
    unsafe { std::ptr::copy_nonoverlapping(chunk, out_ptr, 16) };
    // SAFETY: `out[old_len..old_len + len]` has been initialized from `src[pos..pos + len]`.
    unsafe { out.set_len(old_len + len) };
}

#[inline]
fn push_usize(out: &mut Vec<u8>, mut n: usize) {
    if n < 10 {
        out.push(b'0' + n as u8);
        return;
    }
    if n < 100 {
        let pair = n * 2;
        out.extend_from_slice(&DEC2[pair..pair + 2]);
        return;
    }
    let mut buf = [0u8; 32];
    let mut pos = 24usize;
    while n >= 100 {
        let pair = (n % 100) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC2[pair];
        buf[pos + 1] = DEC2[pair + 1];
    }
    if n >= 10 {
        let pair = n * 2;
        pos -= 2;
        buf[pos] = DEC2[pair];
        buf[pos + 1] = DEC2[pair + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    let len = 24 - pos;
    if len <= 8 {
        push_bytes_fixed8(out, &buf, pos, len);
    } else {
        out.extend_from_slice(&buf[pos..24]);
    }
}

/// Format `v` with 6 fractional digits, byte-identical to `format!("{v:.6}")`.
#[inline]
fn push_fixed6(out: &mut Vec<u8>, v: f64) {
    let av = v.abs();
    if av < 1_000_000.0 {
        // For |v| < 1e6, exact |v| * 1e6 < 1e12 < 2^40, so the f64 product has
        // error <= 0.5 ULP <= 2^-14 (~6.1e-5). Any value more than 1e-3 away
        // from a half-integer cannot cross a rounding tie, so `scaled.round()`
        // is mathematically guaranteed to match Rust's `{:.6}` (Dragonbox).
        let scaled = av * 1_000_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-3 {
            let n = scaled.round() as u64;
            let int_part = (n / 1_000_000) as usize;
            let frac_part = (n % 1_000_000) as usize;
            let mut buf = [0u8; 40];
            let lo = (frac_part % 100) * 2;
            let rem = frac_part / 100;
            let mid = (rem % 100) * 2;
            let hi = (rem / 100) * 2;
            buf[22] = DEC2[lo];
            buf[23] = DEC2[lo + 1];
            buf[20] = DEC2[mid];
            buf[21] = DEC2[mid + 1];
            buf[18] = DEC2[hi];
            buf[19] = DEC2[hi + 1];
            buf[17] = b'.';
            let mut pos = 17usize;
            let mut x = int_part;
            while x >= 100 {
                let pair = (x % 100) * 2;
                x /= 100;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            }
            if x >= 10 {
                let pair = x * 2;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            } else {
                pos -= 1;
                buf[pos] = b'0' + x as u8;
            }
            if v.is_sign_negative() {
                pos -= 1;
                buf[pos] = b'-';
            }
            push_bytes_fixed16(out, &buf, pos, 24 - pos);
            return;
        }
    }
    let _ = write!(out, "{v:.6}");
}

/// Format `v` with 2 fractional digits into a `String`, byte-identical to `format!("{v:.2}")`.
#[inline]
pub(crate) fn push_fixed2_str(out: &mut String, v: f64) {
    let av = v.abs();
    if av < 10_000_000.0 {
        // For |v| < 1e7, exact |v| * 100 < 1e9 < 2^30, so the f64 product has
        // error <= 0.5 ULP <= 2^-23 (~1.2e-7). Values > 1e-4 from a half-integer
        // cannot cross a rounding tie and match Rust's `{:.2}` (Dragonbox).
        let scaled = av * 100.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-4 {
            let n = scaled.round() as u64;
            let mut x = (n / 100) as usize;
            let f = (n % 100) as usize;
            let mut buf = [0u8; 40];
            let pair = f * 2;
            buf[22] = DEC2[pair];
            buf[23] = DEC2[pair + 1];
            buf[21] = b'.';
            let mut pos = 21usize;
            while x >= 100 {
                let p = (x % 100) * 2;
                x /= 100;
                pos -= 2;
                buf[pos] = DEC2[p];
                buf[pos + 1] = DEC2[p + 1];
            }
            if x >= 10 {
                let p = x * 2;
                pos -= 2;
                buf[pos] = DEC2[p];
                buf[pos + 1] = DEC2[p + 1];
            } else {
                pos -= 1;
                buf[pos] = b'0' + x as u8;
            }
            if v.is_sign_negative() {
                pos -= 1;
                buf[pos] = b'-';
            }
            push_ascii_fixed16(out, &buf, pos, 24 - pos);
            return;
        }
    }
    let _ = std::fmt::Write::write_fmt(out, format_args!("{v:.2}"));
}

#[inline(always)]
fn push_ascii_fixed8(out: &mut String, src: &[u8; 32], pos: usize, len: usize) {
    debug_assert!(len <= 8 && pos + 8 <= src.len());
    // SAFETY: Caller guarantees `src[pos..pos + len]` contains strictly ASCII bytes (valid UTF-8).
    let dst = unsafe { out.as_mut_vec() };
    dst.reserve(8);
    let old_len = dst.len();
    let chunk = src[pos..pos + 8].as_ptr();
    // SAFETY: `dst.reserve(8)` ensures at least 8 bytes of spare capacity starting at `old_len`.
    let out_ptr = unsafe { dst.as_mut_ptr().add(old_len) };
    // SAFETY: `chunk` points to 8 initialized stack bytes, `out_ptr` has 8 writable spare bytes, non-overlapping.
    unsafe { std::ptr::copy_nonoverlapping(chunk, out_ptr, 8) };
    // SAFETY: `dst[old_len..old_len + len]` now holds valid ASCII/UTF-8 bytes.
    unsafe { dst.set_len(old_len + len) };
}

#[inline(always)]
fn push_ascii_fixed16(out: &mut String, src: &[u8; 40], pos: usize, len: usize) {
    debug_assert!(len <= 16 && pos + 16 <= src.len());
    // SAFETY: Caller guarantees `src[pos..pos + len]` contains strictly ASCII bytes (valid UTF-8).
    let dst = unsafe { out.as_mut_vec() };
    dst.reserve(16);
    let old_len = dst.len();
    let chunk = src[pos..pos + 16].as_ptr();
    // SAFETY: `dst.reserve(16)` ensures at least 16 bytes of spare capacity starting at `old_len`.
    let out_ptr = unsafe { dst.as_mut_ptr().add(old_len) };
    // SAFETY: `chunk` points to 16 initialized stack bytes, `out_ptr` has 16 writable spare bytes, non-overlapping.
    unsafe { std::ptr::copy_nonoverlapping(chunk, out_ptr, 16) };
    // SAFETY: `dst[old_len..old_len + len]` now holds valid ASCII/UTF-8 bytes.
    unsafe { dst.set_len(old_len + len) };
}

#[inline]
pub(crate) fn push_usize_str(out: &mut String, mut n: usize) {
    if n < 10 {
        // SAFETY: `b'0' + (n as u8)` is a single ASCII digit (`'0'..='9'`), which is valid UTF-8.
        let dst = unsafe { out.as_mut_vec() };
        dst.push(b'0' + n as u8);
        return;
    }
    let mut buf = [0u8; 32];
    let mut pos = 24usize;
    while n >= 100 {
        let pair = (n % 100) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC2[pair];
        buf[pos + 1] = DEC2[pair + 1];
    }
    if n >= 10 {
        let pair = n * 2;
        pos -= 2;
        buf[pos] = DEC2[pair];
        buf[pos + 1] = DEC2[pair + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    let len = 24 - pos;
    if len <= 8 {
        push_ascii_fixed8(out, &buf, pos, len);
    } else {
        // SAFETY: `buf[pos..24]` contains strictly ASCII digits (`'0'..='9'`), which is valid UTF-8.
        let dst = unsafe { out.as_mut_vec() };
        dst.extend_from_slice(&buf[pos..24]);
    }
}

/// Format `v` with 8 fractional digits into a `String`, byte-identical to `format!("{v:.8}")`.
#[inline]
pub(crate) fn push_fixed8_str(out: &mut String, v: f64) {
    let av = v.abs();
    if av < 10_000.0 {
        // For |v| < 1e4, exact |v| * 1e8 < 1e12 < 2^40, so the f64 product has error
        // <= 0.5 ULP <= 2^-14 (~6.1e-5). Values > 1e-3 from a half-integer cannot cross
        // a rounding tie and match Rust's `{:.8}` (Dragonbox round-half-even).
        let scaled = av * 100_000_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-3 {
            let n = scaled.round() as u64;
            let mut x = (n / 100_000_000) as usize;
            let mut f = (n % 100_000_000) as usize;
            let mut buf = [0u8; 40];
            let p0 = (f % 100) * 2;
            f /= 100;
            let p1 = (f % 100) * 2;
            f /= 100;
            let p2 = (f % 100) * 2;
            let p3 = (f / 100) * 2;
            buf[22] = DEC2[p0];
            buf[23] = DEC2[p0 + 1];
            buf[20] = DEC2[p1];
            buf[21] = DEC2[p1 + 1];
            buf[18] = DEC2[p2];
            buf[19] = DEC2[p2 + 1];
            buf[16] = DEC2[p3];
            buf[17] = DEC2[p3 + 1];
            buf[15] = b'.';
            let mut pos = 15usize;
            while x >= 100 {
                let pair = (x % 100) * 2;
                x /= 100;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            }
            if x >= 10 {
                let pair = x * 2;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            } else {
                pos -= 1;
                buf[pos] = b'0' + x as u8;
            }
            if v.is_sign_negative() {
                pos -= 1;
                buf[pos] = b'-';
            }
            let len = 24 - pos;
            push_ascii_fixed16(out, &buf, pos, len);
            return;
        }
    }
    let _ = std::fmt::Write::write_fmt(out, format_args!("{v:.8}"));
}

#[inline]
pub(crate) fn push_fixed10_str(out: &mut String, v: f64) {
    let av = v.abs();
    if av < 1_000.0 {
        // For |v| < 1e3, exact |v| * 1e10 < 1e13 < 2^44, so the f64 product has error
        // <= 0.5 ULP <= 2^-10 (~9.8e-4). Values > 2e-3 from a half-integer cannot cross
        // a rounding tie and match Rust's `{:.10}` (Dragonbox round-half-even).
        let scaled = av * 10_000_000_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 2e-3 {
            let n = scaled.round() as u64;
            let mut x = (n / 10_000_000_000) as usize;
            let mut f = n % 10_000_000_000;
            let mut buf = [0u8; 32];
            let p0 = (f % 100) as usize * 2;
            f /= 100;
            let p1 = (f % 100) as usize * 2;
            f /= 100;
            let p2 = (f % 100) as usize * 2;
            f /= 100;
            let p3 = (f % 100) as usize * 2;
            let p4 = (f / 100) as usize * 2;
            buf[24] = DEC2[p0];
            buf[25] = DEC2[p0 + 1];
            buf[22] = DEC2[p1];
            buf[23] = DEC2[p1 + 1];
            buf[20] = DEC2[p2];
            buf[21] = DEC2[p2 + 1];
            buf[18] = DEC2[p3];
            buf[19] = DEC2[p3 + 1];
            buf[16] = DEC2[p4];
            buf[17] = DEC2[p4 + 1];
            buf[15] = b'.';
            let mut pos = 15usize;
            while x >= 100 {
                let pair = (x % 100) * 2;
                x /= 100;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            }
            if x >= 10 {
                let pair = x * 2;
                pos -= 2;
                buf[pos] = DEC2[pair];
                buf[pos + 1] = DEC2[pair + 1];
            } else {
                pos -= 1;
                buf[pos] = b'0' + x as u8;
            }
            if v.is_sign_negative() {
                pos -= 1;
                buf[pos] = b'-';
            }
            if let Ok(s) = std::str::from_utf8(&buf[pos..26]) {
                out.push_str(s);
            }
            return;
        }
    }
    let _ = std::fmt::Write::write_fmt(out, format_args!("{v:.10}"));
}

/// Write one OBJ object's `v`, optional `vt`, `vn`, and `f` records using the same smoothing
/// angle and corner-normal policy as GLB export (#897).
fn write_obj_mesh_records(
    out: &mut Vec<u8>,
    mesh: &PolyMesh,
    yup: bool,
    v_offset: &mut usize,
    vt_offset: &mut usize,
    vn_offset: &mut usize,
) -> Result<(), String> {
    let base_v = *v_offset;
    for v in &mesh.verts {
        let (x, y, z) = if yup { (v.x, v.z, -v.y) } else { (v.x, v.y, v.z) };
        out.extend_from_slice(b"v ");
        push_fixed6(out, x);
        out.push(b' ');
        push_fixed6(out, y);
        out.push(b' ');
        push_fixed6(out, z);
        out.push(b'\n');
    }
    *v_offset += mesh.verts.len();

    let has_uvs = mesh
        .faces
        .iter()
        .any(|f| !f.uvs.is_empty() && f.uvs.len() == f.verts.len());

    let mut vt_map: std::collections::HashMap<[i64; 2], usize> = std::collections::HashMap::new();
    let mut vt_list: Vec<[f32; 2]> = Vec::new();
    let mut face_vt_idx: Vec<Vec<usize>> = Vec::new();
    if has_uvs {
        face_vt_idx.reserve(mesh.faces.len());
        for f in &mesh.faces {
            let mut row = Vec::with_capacity(f.verts.len());
            let use_f_uv = f.uvs.len() == f.verts.len();
            for ci in 0..f.verts.len() {
                let uv = if use_f_uv {
                    let u = f.uvs.get(ci).copied().unwrap_or([0.0, 0.0]);
                    [
                        if u[0].is_finite() { u[0] } else { 0.0 },
                        if u[1].is_finite() { u[1] } else { 0.0 },
                    ]
                } else {
                    [0.0, 0.0]
                };
                let key = [
                    (f64::from(uv[0]) * 1e6).round() as i64,
                    (f64::from(uv[1]) * 1e6).round() as i64,
                ];
                let idx = *vt_map.entry(key).or_insert_with(|| {
                    let id = vt_list.len();
                    vt_list.push(uv);
                    id
                });
                row.push(idx);
            }
            face_vt_idx.push(row);
        }
        for uv in &vt_list {
            writeln!(out, "vt {:.6} {:.6}", uv[0], uv[1]).map_err(|e| e.to_string())?;
        }
    }
    let base_vt = *vt_offset;
    *vt_offset += vt_list.len();

    let (corner_nrms, corner_offs) = mesh.compute_corner_normals_flat();
    let mut vn_map: std::collections::HashMap<[i64; 3], usize> = std::collections::HashMap::new();
    let mut vn_list: Vec<[f64; 3]> = Vec::new();
    let mut face_vn_idx: Vec<Vec<usize>> = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let mut row = Vec::with_capacity(f.verts.len());
        let off = corner_offs[fi];
        let fnrm_fallback = mesh.face_normal(fi);
        for ci in 0..f.verts.len() {
            let raw = corner_nrms[off + ci];
            let n = if raw.len_sq() > 1e-18 {
                raw.normalized()
            } else if fnrm_fallback.len_sq() > 1e-18 {
                fnrm_fallback.normalized()
            } else {
                Vec3::Z
            };
            let (nx, ny, nz) = if yup { (n.x, n.z, -n.y) } else { (n.x, n.y, n.z) };
            let key = [
                (nx * 1e5).round() as i64,
                (ny * 1e5).round() as i64,
                (nz * 1e5).round() as i64,
            ];
            let idx = *vn_map.entry(key).or_insert_with(|| {
                let id = vn_list.len();
                vn_list.push([nx, ny, nz]);
                id
            });
            row.push(idx);
        }
        face_vn_idx.push(row);
    }
    for &[nx, ny, nz] in &vn_list {
        out.extend_from_slice(b"vn ");
        push_fixed6(out, nx);
        out.push(b' ');
        push_fixed6(out, ny);
        out.push(b' ');
        push_fixed6(out, nz);
        out.push(b'\n');
    }
    let base_vn = *vn_offset;
    *vn_offset += vn_list.len();

    for (fi, face) in mesh.faces.iter().enumerate() {
        out.push(b'f');
        for (ci, &vi) in face.verts.iter().enumerate() {
            let v1 = base_v + vi + 1;
            let vn1 = base_vn + face_vn_idx[fi][ci] + 1;
            out.push(b' ');
            push_usize(out, v1);
            out.push(b'/');
            if has_uvs {
                let vt1 = base_vt + face_vt_idx[fi][ci] + 1;
                push_usize(out, vt1);
            }
            out.push(b'/');
            push_usize(out, vn1);
        }
        out.push(b'\n');
    }
    Ok(())
}

pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_obj_bytes_with_yup(mesh, false)
}

/// Export a single mesh to Wavefront `.obj` bytes with an explicit up-axis convention
/// (`yup = false` writes Z-up with `# up: Z`; `yup = true` converts `(x,y,z) -> (x,z,-y)` with `# up: Y`),
/// including corner normals (`vn`) and optional UVs (`vt`).
pub fn write_obj_bytes_with_yup(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 64 + mesh.faces.len() * 32 + 64);
    out.extend_from_slice(if yup {
        b"# Exported by sculta-core 0.4\n# up: Y\n"
    } else {
        b"# Exported by sculta-core 0.4\n# up: Z\n"
    });
    let (mut v_off, mut vt_off, mut vn_off) = (0usize, 0usize, 0usize);
    write_obj_mesh_records(&mut out, mesh, yup, &mut v_off, &mut vt_off, &mut vn_off)?;
    Ok(out)
}

/// Export a multi-object named scene to Wavefront `.obj` bytes with `o <name>` object groups.
pub fn write_scene_obj_bytes(parts: &[(&str, &PolyMesh)]) -> Result<Vec<u8>, String> {
    write_scene_obj_bytes_with_yup(parts, false)
}

/// Export a multi-object named scene to Wavefront `.obj` bytes with an explicit up-axis convention.
pub fn write_scene_obj_bytes_with_yup(
    parts: &[(&str, &PolyMesh)],
    yup: bool,
) -> Result<Vec<u8>, String> {
    if parts.is_empty() {
        return Err("cannot export empty scene to OBJ".into());
    }
    let total_v: usize = parts.iter().map(|(_, m)| m.verts.len()).sum();
    let total_f: usize = parts.iter().map(|(_, m)| m.faces.len()).sum();
    if total_v == 0 || total_f == 0 {
        return Err("scene had no non-empty meshes to export".into());
    }
    let mut out = Vec::with_capacity(total_v * 64 + total_f * 32 + parts.len() * 24 + 64);
    out.extend_from_slice(if yup {
        b"# Exported by sculta-core 0.4 (multi-object scene)\n# up: Y\n"
    } else {
        b"# Exported by sculta-core 0.4 (multi-object scene)\n# up: Z\n"
    });
    let (mut v_offset, mut vt_offset, mut vn_offset) = (0usize, 0usize, 0usize);
    for &(name, mesh) in parts {
        if mesh.verts.is_empty() || mesh.faces.is_empty() {
            continue;
        }
        out.extend_from_slice(b"o ");
        if name.is_empty() {
            out.extend_from_slice(b"part");
        } else {
            let mut ch_buf = [0u8; 4];
            for c in name.chars() {
                if c.is_whitespace() {
                    out.push(b'_');
                } else {
                    out.extend_from_slice(c.encode_utf8(&mut ch_buf).as_bytes());
                }
            }
        }
        out.push(b'\n');
        write_obj_mesh_records(
            &mut out,
            mesh,
            yup,
            &mut v_offset,
            &mut vt_offset,
            &mut vn_offset,
        )?;
    }
    Ok(out)
}

pub fn write_obj(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_obj_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

#[inline]
fn push_stl_tri(out: &mut Vec<u8>, n: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
    let mut rec = [0u8; 50];
    rec[0..4].copy_from_slice(&n[0].to_le_bytes());
    rec[4..8].copy_from_slice(&n[1].to_le_bytes());
    rec[8..12].copy_from_slice(&n[2].to_le_bytes());
    rec[12..16].copy_from_slice(&a[0].to_le_bytes());
    rec[16..20].copy_from_slice(&a[1].to_le_bytes());
    rec[20..24].copy_from_slice(&a[2].to_le_bytes());
    rec[24..28].copy_from_slice(&b[0].to_le_bytes());
    rec[28..32].copy_from_slice(&b[1].to_le_bytes());
    rec[32..36].copy_from_slice(&b[2].to_le_bytes());
    rec[36..40].copy_from_slice(&c[0].to_le_bytes());
    rec[40..44].copy_from_slice(&c[1].to_le_bytes());
    rec[44..48].copy_from_slice(&c[2].to_le_bytes());
    out.extend_from_slice(&rec);
}

pub fn write_stl_binary_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let est_tris: usize = mesh
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum();
    let mut out = Vec::with_capacity(84 + est_tris * 50);
    let mut header = [0u8; 80];
    let msg = b"sculta-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut tri_count = 0u32;
    for (fi, face) in mesh.faces.iter().enumerate() {
        let fv = &face.verts;
        let len = fv.len();
        if len < 3 {
            continue;
        }
        let normal = mesh.face_normal(fi);
        let n = normal.to_f32_array();
        if len == 3 {
            push_stl_tri(
                &mut out,
                n,
                mesh.verts[fv[0]].to_f32_array(),
                mesh.verts[fv[1]].to_f32_array(),
                mesh.verts[fv[2]].to_f32_array(),
            );
            tri_count += 1;
        } else if len == 4 {
            let v0 = mesh.verts[fv[0]];
            let v1 = mesh.verts[fv[1]];
            let v2 = mesh.verts[fv[2]];
            let v3 = mesh.verts[fv[3]];
            let split02_ok = (v1 - v0).cross(v2 - v0).dot(normal) >= 0.0
                && (v2 - v0).cross(v3 - v0).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            let p0 = v0.to_f32_array();
            let p1 = v1.to_f32_array();
            let p2 = v2.to_f32_array();
            let p3 = v3.to_f32_array();
            if use_02 {
                push_stl_tri(&mut out, n, p0, p1, p2);
                push_stl_tri(&mut out, n, p0, p2, p3);
            } else {
                push_stl_tri(&mut out, n, p1, p2, p3);
                push_stl_tri(&mut out, n, p1, p3, p0);
            }
            tri_count += 2;
        } else {
            for [a, b, c] in mesh.triangulate_face(fi) {
                push_stl_tri(
                    &mut out,
                    n,
                    mesh.verts[a].to_f32_array(),
                    mesh.verts[b].to_f32_array(),
                    mesh.verts[c].to_f32_array(),
                );
                tri_count += 1;
            }
        }
    }
    out[80..84].copy_from_slice(&tri_count.to_le_bytes());
    Ok(out)
}

pub fn write_stl_binary(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_stl_binary_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF bytes, declaring model coordinates as metres.
pub fn write_3mf_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_3mf_bytes_with_unit(mesh, Unit::Meter)
}

fn push_xml_escaped_attr(out: &mut Vec<u8>, s: &str) {
    let mut ch_buf = [0u8; 4];
    for ch in s.chars() {
        match ch {
            '&' => out.extend_from_slice(b"&amp;"),
            '<' => out.extend_from_slice(b"&lt;"),
            '>' => out.extend_from_slice(b"&gt;"),
            '"' => out.extend_from_slice(b"&quot;"),
            '\'' => out.extend_from_slice(b"&apos;"),
            c if c.is_control() => out.push(b' '),
            c => out.extend_from_slice(c.encode_utf8(&mut ch_buf).as_bytes()),
        }
    }
}

#[inline]
fn push_zip_local_header(zip: &mut Vec<u8>, name: &[u8], crc: u32, len: u32) {
    zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&crc.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&len.to_le_bytes());
    zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(name);
}

#[inline]
fn push_zip_central_entry(central: &mut Vec<u8>, name: &[u8], crc: u32, len: u32, off: u32) {
    central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    central.extend_from_slice(&20u16.to_le_bytes());
    central.extend_from_slice(&20u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&crc.to_le_bytes());
    central.extend_from_slice(&len.to_le_bytes());
    central.extend_from_slice(&len.to_le_bytes());
    central.extend_from_slice(&(name.len() as u16).to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u16.to_le_bytes());
    central.extend_from_slice(&0u32.to_le_bytes());
    central.extend_from_slice(&off.to_le_bytes());
    central.extend_from_slice(name);
}

fn package_3mf_zip_with(est_model_bytes: usize, write_model: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    const CONTENT_TYPES: &[u8] = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>"#,
        r#"</Types>"#
    )
    .as_bytes();
    const RELS: &[u8] = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>"#,
        r#"</Relationships>"#
    )
    .as_bytes();

    let mut zip = Vec::with_capacity(est_model_bytes + 1024);
    let mut central = Vec::with_capacity(256);

    for (name, data) in [
        (b"[Content_Types].xml".as_slice(), CONTENT_TYPES),
        (b"_rels/.rels".as_slice(), RELS),
    ] {
        let off = zip.len() as u32;
        let crc = crate::render::checksum::crc32_bytes(data);
        let len = data.len() as u32;
        push_zip_local_header(&mut zip, name, crc, len);
        zip.extend_from_slice(data);
        push_zip_central_entry(&mut central, name, crc, len, off);
    }

    let model_name = b"3D/3dmodel.model";
    let hdr_off = zip.len();
    push_zip_local_header(&mut zip, model_name, 0, 0);
    let data_start = zip.len();
    write_model(&mut zip);
    let model_len = (zip.len() - data_start) as u32;
    let model_crc = crate::render::checksum::crc32_bytes(&zip[data_start..]);
    zip[hdr_off + 14..hdr_off + 18].copy_from_slice(&model_crc.to_le_bytes());
    zip[hdr_off + 18..hdr_off + 22].copy_from_slice(&model_len.to_le_bytes());
    zip[hdr_off + 22..hdr_off + 26].copy_from_slice(&model_len.to_le_bytes());
    push_zip_central_entry(&mut central, model_name, model_crc, model_len, hdr_off as u32);

    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&3u16.to_le_bytes());
    zip.extend_from_slice(&3u16.to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

#[inline(always)]
fn write_usize_into(dst: &mut [u8], pos: &mut usize, mut n: usize) {
    let p = *pos;
    if n < 10 {
        dst[p] = b'0' + n as u8;
        *pos = p + 1;
        return;
    }
    if n < 100 {
        let pair = n * 2;
        dst[p] = DEC2[pair];
        dst[p + 1] = DEC2[pair + 1];
        *pos = p + 2;
        return;
    }
    if n < 10_000 {
        let hi = n / 100;
        let lo = (n % 100) * 2;
        if hi < 10 {
            dst[p] = b'0' + hi as u8;
            dst[p + 1] = DEC2[lo];
            dst[p + 2] = DEC2[lo + 1];
            *pos = p + 3;
        } else {
            let hp = hi * 2;
            dst[p] = DEC2[hp];
            dst[p + 1] = DEC2[hp + 1];
            dst[p + 2] = DEC2[lo];
            dst[p + 3] = DEC2[lo + 1];
            *pos = p + 4;
        }
        return;
    }
    let mut tmp = [0u8; 24];
    let mut tpos = 24usize;
    while n >= 100 {
        let pair = (n % 100) * 2;
        n /= 100;
        tpos -= 2;
        tmp[tpos] = DEC2[pair];
        tmp[tpos + 1] = DEC2[pair + 1];
    }
    if n >= 10 {
        let pair = n * 2;
        tpos -= 2;
        tmp[tpos] = DEC2[pair];
        tmp[tpos + 1] = DEC2[pair + 1];
    } else {
        tpos -= 1;
        tmp[tpos] = b'0' + n as u8;
    }
    let len = 24 - tpos;
    dst[p..p + len].copy_from_slice(&tmp[tpos..24]);
    *pos = p + len;
}

/// Write `v` with 6 fractional digits directly into `dst[*pos..]`; returns `false` if outside
/// the exact fast-path domain (caller falls back to `write!(out, "{v:.6}")`).
#[inline(always)]
fn try_write_fixed6_into(dst: &mut [u8], pos: &mut usize, v: f64) -> bool {
    let av = v.abs();
    if av < 1_000_000.0 {
        let scaled = av * 1_000_000.0;
        let frac = scaled - scaled.floor();
        if (frac - 0.5).abs() > 1e-3 {
            let n = scaled.round() as u64;
            let int_part = (n / 1_000_000) as usize;
            let frac_part = (n % 1_000_000) as usize;
            let mut p = *pos;
            if v.is_sign_negative() {
                dst[p] = b'-';
                p += 1;
            }
            write_usize_into(dst, &mut p, int_part);
            let lo = (frac_part % 100) * 2;
            let rem = frac_part / 100;
            let mid = (rem % 100) * 2;
            let hi = (rem / 100) * 2;
            dst[p] = b'.';
            dst[p + 1] = DEC2[hi];
            dst[p + 2] = DEC2[hi + 1];
            dst[p + 3] = DEC2[mid];
            dst[p + 4] = DEC2[mid + 1];
            dst[p + 5] = DEC2[lo];
            dst[p + 6] = DEC2[lo + 1];
            *pos = p + 7;
            return true;
        }
    }
    false
}

#[inline(always)]
fn write_3mf_tri_into(buf: &mut [u8], pos: &mut usize, a: usize, b: usize, c: usize) {
    let mut p = *pos;
    buf[p..p + 14].copy_from_slice(br#"<triangle v1=""#);
    p += 14;
    write_usize_into(buf, &mut p, a);
    buf[p..p + 6].copy_from_slice(br#"" v2=""#);
    p += 6;
    write_usize_into(buf, &mut p, b);
    buf[p..p + 6].copy_from_slice(br#"" v3=""#);
    p += 6;
    write_usize_into(buf, &mut p, c);
    buf[p..p + 3].copy_from_slice(br#""/>"#);
    *pos = p + 3;
}

#[inline]
fn push_3mf_mesh(out: &mut Vec<u8>, mesh: &PolyMesh) {
    // Format vertices and triangles into a 4 KB stack chunk buffer to cut `Vec::extend_from_slice`
    // capacity checks by ~80x while keeping exact byte-for-byte XML output.
    const CHUNK_CAP: usize = 4096;
    const MAX_REC: usize = 96;
    let mut chunk = [0u8; CHUNK_CAP];
    let mut pos = 0usize;

    for v in &mesh.verts {
        if pos + MAX_REC > CHUNK_CAP {
            out.extend_from_slice(&chunk[..pos]);
            pos = 0;
        }
        let saved = pos;
        chunk[pos..pos + 11].copy_from_slice(br#"<vertex x=""#);
        pos += 11;
        let ok = try_write_fixed6_into(&mut chunk, &mut pos, v.x) && {
            chunk[pos..pos + 5].copy_from_slice(br#"" y=""#);
            pos += 5;
            try_write_fixed6_into(&mut chunk, &mut pos, v.y)
        } && {
            chunk[pos..pos + 5].copy_from_slice(br#"" z=""#);
            pos += 5;
            try_write_fixed6_into(&mut chunk, &mut pos, v.z)
        };
        if ok {
            chunk[pos..pos + 3].copy_from_slice(br#""/>"#);
            pos += 3;
        } else {
            out.extend_from_slice(&chunk[..saved]);
            pos = 0;
            out.extend_from_slice(br#"<vertex x=""#);
            push_fixed6(out, v.x);
            out.extend_from_slice(br#"" y=""#);
            push_fixed6(out, v.y);
            out.extend_from_slice(br#"" z=""#);
            push_fixed6(out, v.z);
            out.extend_from_slice(br#""/>"#);
        }
    }
    if pos + 22 > CHUNK_CAP {
        out.extend_from_slice(&chunk[..pos]);
        pos = 0;
    }
    chunk[pos..pos + 22].copy_from_slice(b"</vertices><triangles>");
    pos += 22;

    for (fi, face) in mesh.faces.iter().enumerate() {
        let fv = &face.verts;
        let len = fv.len();
        if len == 3 {
            if pos + MAX_REC > CHUNK_CAP {
                out.extend_from_slice(&chunk[..pos]);
                pos = 0;
            }
            write_3mf_tri_into(&mut chunk, &mut pos, fv[0], fv[1], fv[2]);
        } else if len == 4 {
            let (i0, i1, i2, i3) = (fv[0], fv[1], fv[2], fv[3]);
            let v0 = mesh.verts[i0];
            let v1 = mesh.verts[i1];
            let v2 = mesh.verts[i2];
            let v3 = mesh.verts[i3];
            let c012 = (v1 - v0).cross(v2 - v0);
            let c023 = (v2 - v0).cross(v3 - v0);
            let c123 = (v2 - v1).cross(v3 - v1);
            let c130 = (v3 - v1).cross(v0 - v1);
            let n_approx = c012 + c023;
            let n_sq = n_approx.len_sq();
            let d0 = c012.dot(n_approx);
            let d1 = c023.dot(n_approx);
            let d2 = c123.dot(n_approx);
            let d3 = c130.dot(n_approx);
            let eps = 1e-12 * n_sq;
            let (split02_ok, split13_ok) = if n_sq > 1e-24
                && d0.abs() > eps
                && d1.abs() > eps
                && d2.abs() > eps
                && d3.abs() > eps
            {
                (d0 >= 0.0 && d1 >= 0.0, d2 >= 0.0 && d3 >= 0.0)
            } else {
                let normal = mesh.face_normal(fi);
                (
                    c012.dot(normal) >= 0.0 && c023.dot(normal) >= 0.0,
                    c123.dot(normal) >= 0.0 && c130.dot(normal) >= 0.0,
                )
            };
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            if pos + MAX_REC * 2 > CHUNK_CAP {
                out.extend_from_slice(&chunk[..pos]);
                pos = 0;
            }
            if use_02 {
                write_3mf_tri_into(&mut chunk, &mut pos, i0, i1, i2);
                write_3mf_tri_into(&mut chunk, &mut pos, i0, i2, i3);
            } else {
                write_3mf_tri_into(&mut chunk, &mut pos, i1, i2, i3);
                write_3mf_tri_into(&mut chunk, &mut pos, i1, i3, i0);
            }
        } else if len > 4 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if pos + MAX_REC > CHUNK_CAP {
                    out.extend_from_slice(&chunk[..pos]);
                    pos = 0;
                }
                write_3mf_tri_into(&mut chunk, &mut pos, a, b, c);
            }
        }
    }
    if pos > 0 {
        out.extend_from_slice(&chunk[..pos]);
    }
}

/// Export a PolyMesh to 3MF bytes (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
/// Vertices are written in model units and `model/@unit` declares `unit`, so slicers and CAD
/// tools interpret the coordinates at the right physical size.
pub fn write_3mf_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to 3MF".into());
    }
    let est_tris: usize = mesh
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum();
    let est_bytes = mesh.verts.len() * 54 + est_tris * 42 + 512;
    Ok(package_3mf_zip_with(est_bytes, |model| {
        model.extend_from_slice(br#"<?xml version="1.0" encoding="UTF-8"?><model unit=""#);
        model.extend_from_slice(unit.threemf_name().as_bytes());
        model.extend_from_slice(
            br#"" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>"#,
        );
        push_3mf_mesh(model, mesh);
        model.extend_from_slice(
            br#"</triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#,
        );
    }))
}

/// Export a multi-object named scene to 3MF bytes with separate named `<object>` entries.
pub fn write_scene_3mf_bytes_with_unit(
    parts: &[(&str, &PolyMesh)],
    unit: Unit,
) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to 3MF".into());
    }
    let est_v: usize = non_empty.iter().map(|(_, m)| m.verts.len()).sum();
    let est_tris: usize = non_empty
        .iter()
        .map(|(_, m)| {
            m.faces
                .iter()
                .map(|f| f.verts.len().saturating_sub(2))
                .sum::<usize>()
        })
        .sum();
    let est_bytes = est_v * 54 + est_tris * 42 + 512 + non_empty.len() * 128;
    Ok(package_3mf_zip_with(est_bytes, |model| {
        model.extend_from_slice(br#"<?xml version="1.0" encoding="UTF-8"?><model unit=""#);
        model.extend_from_slice(unit.threemf_name().as_bytes());
        model.extend_from_slice(
            br#"" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>"#,
        );
        for (idx, &(name, mesh)) in non_empty.iter().enumerate() {
            let oid = idx + 1;
            model.extend_from_slice(br#"<object id=""#);
            push_usize(model, oid);
            model.extend_from_slice(br#"" name=""#);
            push_xml_escaped_attr(model, name);
            model.extend_from_slice(br#"" type="model"><mesh><vertices>"#);
            push_3mf_mesh(model, mesh);
            model.extend_from_slice(b"</triangles></mesh></object>");
        }
        model.extend_from_slice(b"</resources><build>");
        for idx in 0..non_empty.len() {
            model.extend_from_slice(br#"<item objectid=""#);
            push_usize(model, idx + 1);
            model.extend_from_slice(br#""/>"#);
        }
        model.extend_from_slice(b"</build></model>");
    }))
}

/// Export a PolyMesh to 3MF (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
pub fn write_3mf(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_3mf_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to a 3MF file declaring `unit`.
pub fn write_3mf_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let zip = write_3mf_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&zip).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to faceted ISO 10303-21 STEP (AP214) bytes (watertight planar-face solid;
/// no analytic cylindrical/NURBS surfaces).
pub fn write_step_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    write_step_bytes_with_unit(mesh, Unit::Meter)
}

/// STEP `#9` LENGTH_UNIT entity (plus helper entities `#14..#17` for non-SI units such as inches).
/// Metric units use `SI_UNIT` with an SI prefix; imperial units use `CONVERSION_BASED_UNIT`
/// defined against millimetres.
fn step_length_unit_entities(unit: Unit) -> String {
    let si = |prefix: &str| format!("#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({prefix},.METRE.));\n");
    let imperial = |name: &str, mm: &str| {
        format!(
            "#9=(CONVERSION_BASED_UNIT('{name}',#14)LENGTH_UNIT()NAMED_UNIT(#15));\n\
             #14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({mm}),#16);\n\
             #15=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n\
             #16=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
        )
    };
    match unit {
        Unit::Meter => si("$"),
        Unit::Centimeter => si(".CENTI."),
        Unit::Millimeter => si(".MILLI."),
        Unit::Micrometer => si(".MICRO."),
        Unit::Inch => imperial("INCH", "25.4"),
        Unit::Foot => imperial("FOOT", "304.8"),
    }
}

fn step_escape_str(s: &str) -> std::borrow::Cow<'_, str> {
    if s.is_ascii() && !s.bytes().any(|b| b == b'\'' || b < 0x20 || b == 0x7f) {
        return std::borrow::Cow::Borrowed(s);
    }
    std::borrow::Cow::Owned(
        s.chars()
            .map(|c| if c == '\'' || c.is_control() { '_' } else { c })
            .collect(),
    )
}

/// Connected outer shells become solids; an inward shell belongs to the smallest
/// outer shell that contains it. The signed volume is computed about a local
/// origin so translating a small solid does not change its classification.
struct StepShell {
    faces: Vec<usize>,
    bounds: crate::math::Aabb,
    volume: f64,
}

impl StepShell {
    fn new(mesh: &PolyMesh, faces: Vec<usize>) -> Self {
        let mut bounds = crate::math::Aabb::empty();
        let mut volume = 0.0;
        let origin = faces
            .iter()
            .find_map(|&fi| mesh.faces[fi].verts.first())
            .map_or(Vec3::ZERO, |&vi| mesh.verts[vi]);
        for &fi in &faces {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let [a, b, c] = [a, b, c].map(|vi| mesh.verts[vi]);
                for p in [a, b, c] {
                    bounds.include(p);
                }
                volume += (a - origin).dot((b - origin).cross(c - origin)) / 6.0;
            }
        }
        Self {
            faces,
            bounds,
            volume,
        }
    }

    fn contains(&self, mesh: &PolyMesh, p: Vec3) -> bool {
        self.bounds
            .overlaps(&crate::math::Aabb { min: p, max: p }, 0.0)
            && crate::spatial::point_inside_triangles(
                self.faces
                    .iter()
                    .flat_map(|&fi| mesh.triangulate_face(fi))
                    .map(|indices| indices.map(|i| mesh.verts[i])),
                p,
            )
    }
}

fn extract_shell_submesh(mesh: &PolyMesh, face_indices: &[usize]) -> PolyMesh {
    let mut sub = PolyMesh::new();
    sub.materials = mesh.materials.clone();
    sub.surfaces = mesh.surfaces.clone();
    sub.smooth_angle_deg = mesh.smooth_angle_deg;
    sub.weighted_normals = mesh.weighted_normals;
    let has_spans = !mesh.smooth_spans().is_empty();
    let mut sub_spans: Vec<crate::mesh::SmoothSpan> = Vec::new();
    let mut vmap = std::collections::HashMap::new();
    for &fi in face_indices {
        let f = &mesh.faces[fi];
        let mut nf = f.clone();
        for vi in &mut nf.verts {
            let next_idx = sub.verts.len();
            let mapped = *vmap.entry(*vi).or_insert_with(|| {
                sub.verts.push(mesh.verts[*vi]);
                next_idx
            });
            *vi = mapped;
        }
        sub.faces.push(nf);
        if has_spans {
            let (ang, wt) = mesh.face_smooth_policy(fi);
            if let Some(last) = sub_spans.last_mut() {
                if crate::mesh::SmoothSpan::same_policy(
                    (last.smooth_angle_deg, last.weighted_normals),
                    (ang, wt),
                ) {
                    last.face_end = sub.faces.len();
                } else {
                    sub_spans.push(crate::mesh::SmoothSpan {
                        face_end: sub.faces.len(),
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            } else {
                sub_spans.push(crate::mesh::SmoothSpan {
                    face_end: sub.faces.len(),
                    smooth_angle_deg: ang,
                    weighted_normals: wt,
                });
            }
        }
    }
    if sub_spans.len() == 1 {
        sub.smooth_angle_deg = sub_spans[0].smooth_angle_deg;
        sub.weighted_normals = sub_spans[0].weighted_normals;
    } else if sub_spans.len() > 1 {
        sub.smooth_angle_deg = sub_spans[0].smooth_angle_deg;
        sub.weighted_normals = sub_spans[0].weighted_normals;
        sub.set_smooth_spans(sub_spans);
    }
    sub
}

fn append_step_solids(
    mesh: &PolyMesh,
    solid_name: &str,
    s: &mut String,
    next_id: &mut usize,
) -> Result<Vec<crate::step_brep::StepSolidInfo>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Ok(Vec::new());
    }
    // Collapse sub-STEP-precision micro-edges on a temporary copy before lifting or emitting
    // planar facets so OpenCASCADE and STEP importers never encounter zero-area faces (#358).
    let char_len = mesh.aabb().size().len().max(1e-6);
    let min_edge_tol = (char_len * 1e-7).clamp(1e-7, 1e-5);
    let min_edge_sq = min_edge_tol * min_edge_tol;
    let has_micro_feature = mesh.faces.iter().enumerate().any(|(fi, f)| {
        let n = f.verts.len();
        let short_edge = (0..n).any(|i| {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % n];
            a != b && (mesh.verts[b] - mesh.verts[a]).len_sq() < min_edge_sq
        });
        short_edge || mesh.face_area(fi) < min_edge_sq
    });
    let cleaned_copy;
    let mesh = if has_micro_feature {
        let mut c = mesh.clone();
        c.weld_and_clean(min_edge_tol);
        if crate::MeshInvariants::compute(&c).is_valid_solid() && !c.faces.is_empty() {
            cleaned_copy = c;
            &cleaned_copy
        } else {
            mesh
        }
    } else {
        mesh
    };
    if !mesh.surfaces.is_empty() {
        if let Some(info) =
            crate::step_brep::append_single_analytic_step_solid(mesh, solid_name, s, next_id)
        {
            return Ok(vec![info]);
        }
    }
    let shells: Vec<_> = crate::boolean::connected_face_groups(mesh)
        .into_iter()
        .map(|faces| StepShell::new(mesh, faces))
        .collect();
    if shells.len() == 1 && shells[0].volume > 0.0 {
        if let Some(info) =
            crate::step_brep::append_analytic_step_solid(mesh, solid_name, s, next_id)
        {
            return Ok(vec![info]);
        }
    } else if shells.len() > 1 && shells.iter().all(|sh| sh.volume > 0.0) {
        let saved_len = s.len();
        let saved_id = *next_id;
        let mut lifted = Vec::with_capacity(shells.len());
        let mut all_ok = true;
        for (idx, sh) in shells.iter().enumerate() {
            let sub = extract_shell_submesh(mesh, &sh.faces);
            let shell_name = format!("{solid_name}_{idx}");
            if let Some(info) =
                crate::step_brep::append_analytic_step_solid(&sub, &shell_name, s, next_id)
            {
                lifted.push(info);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && !lifted.is_empty() {
            return Ok(lifted);
        }
        s.truncate(saved_len);
        *next_id = saved_id;
    }
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    // Faceted STEP emits ~110 B/vertex + ~840 B/triangle (edges + oriented edges + planes).
    // Pre-reserving avoids mid-emission multi-MB `String` reallocations/memmoves.
    s.reserve(mesh.verts.len() * 115 + mesh.faces.len() * 860);

    let mut vp_ids = Vec::with_capacity(mesh.verts.len());
    let mut cp_ids = Vec::with_capacity(mesh.verts.len());
    for v in &mesh.verts {
        let cpid = alloc();
        let vpid = alloc();
        s.push('#');
        push_usize_str(s, cpid);
        s.push_str("=CARTESIAN_POINT('',(");
        push_fixed8_str(s, v.x);
        s.push(',');
        push_fixed8_str(s, v.y);
        s.push(',');
        push_fixed8_str(s, v.z);
        s.push_str("));\n#");
        push_usize_str(s, vpid);
        s.push_str("=VERTEX_POINT('',#");
        push_usize_str(s, cpid);
        s.push_str(");\n");
        cp_ids.push(cpid);
        vp_ids.push(vpid);
    }

    let mut planar_faces: Vec<(usize, SmallVec<[usize; 4]>, u16)> =
        Vec::with_capacity(mesh.faces.len());
    for (shell_id, shell) in shells.iter().enumerate() {
        for &fi in &shell.faces {
            let f = &mesh.faces[fi];
            let n = f.verts.len();
            if n < 3 {
                continue;
            }
            if n == 3 {
                planar_faces.push((shell_id, SmallVec::from_slice(&f.verts), f.mat_id));
                continue;
            }
            let fnrm = mesh.face_normal(fi);
            let p0 = mesh.verts[f.verts[0]];
            let max_dev = f.verts[1..]
                .iter()
                .map(|&vi| (mesh.verts[vi] - p0).dot(fnrm).abs())
                .fold(0.0_f64, f64::max);
            if fnrm.len_sq() >= 0.5 && max_dev <= 1e-6 {
                planar_faces.push((shell_id, SmallVec::from_slice(&f.verts), f.mat_id));
            } else {
                for [a, b, c] in mesh.triangulate_face(fi) {
                    planar_faces.push((shell_id, smallvec![a, b, c], f.mat_id));
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    struct FacetEdge {
        hi: u32,
        next: u32,
        ec: usize,
    }
    let mut edge_head = vec![u32::MAX; mesh.verts.len()];
    let mut edges: Vec<FacetEdge> = Vec::with_capacity(planar_faces.len() * 2);
    for (_, fv, _) in &planar_faces {
        let n = fv.len();
        for i in 0..n {
            let u = fv[i];
            let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
            if u == v {
                continue;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            let diff = mesh.verts[hi] - mesh.verts[lo];
            if diff.len_sq() <= 1e-18 {
                continue;
            }
            let hi32 = hi as u32;
            let mut cur = edge_head[lo];
            let mut found = false;
            while cur != u32::MAX {
                let e = edges[cur as usize];
                if e.hi == hi32 {
                    found = true;
                    break;
                }
                cur = e.next;
            }
            if !found {
                let d = diff.normalized();
                let dir_id = alloc();
                let vec_id = alloc();
                let line_id = alloc();
                let ec_id = alloc();
                s.push('#');
                push_usize_str(s, dir_id);
                s.push_str("=DIRECTION('',(");
                push_fixed8_str(s, d.x);
                s.push(',');
                push_fixed8_str(s, d.y);
                s.push(',');
                push_fixed8_str(s, d.z);
                s.push_str("));\n#");
                push_usize_str(s, vec_id);
                s.push_str("=VECTOR('',#");
                push_usize_str(s, dir_id);
                s.push_str(",1.0);\n#");
                push_usize_str(s, line_id);
                s.push_str("=LINE('',#");
                push_usize_str(s, cp_ids[lo]);
                s.push_str(",#");
                push_usize_str(s, vec_id);
                s.push_str(");\n#");
                push_usize_str(s, ec_id);
                s.push_str("=EDGE_CURVE('',#");
                push_usize_str(s, vp_ids[lo]);
                s.push_str(",#");
                push_usize_str(s, vp_ids[hi]);
                s.push_str(",#");
                push_usize_str(s, line_id);
                s.push_str(",.T.);\n");
                let slot = edges.len() as u32;
                edges.push(FacetEdge {
                    hi: hi32,
                    next: edge_head[lo],
                    ec: ec_id,
                });
                edge_head[lo] = slot;
            }
        }
    }

    let mut face_ids = vec![Vec::new(); shells.len()];
    let mut shell_face_mats: Vec<Vec<(usize, u16)>> = vec![Vec::new(); shells.len()];
    let mut oe_ids: SmallVec<[usize; 4]> = SmallVec::new();
    for (shell_id, fv, mat_id) in &mut planar_faces {
        // STEP voids reference an outward closed shell with reversed orientation.
        if shells[*shell_id].volume < 0.0 {
            fv.reverse();
        }
        let n = fv.len();
        if n < 3 {
            continue;
        }
        let v0 = mesh.verts[fv[0]];
        let mut nsum = Vec3::ZERO;
        for k in 1..(n - 1) {
            nsum += (mesh.verts[fv[k]] - v0).cross(mesh.verts[fv[k + 1]] - v0);
        }
        let fnrm = nsum.normalized();
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let mut ref_dir = None;
        for i in 0..n {
            let next_i = if i + 1 < n { i + 1 } else { 0 };
            let edge = mesh.verts[fv[next_i]] - mesh.verts[fv[i]];
            let ortho = edge - fnrm * edge.dot(fnrm);
            if ortho.len_sq() > 1e-20 {
                ref_dir = Some(ortho.normalized());
                break;
            }
        }
        let ref_dir = ref_dir.unwrap_or_else(|| {
            let fallback = if fnrm.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
            fnrm.cross(fallback).normalized()
        });
        oe_ids.clear();
        for i in 0..n {
            let u = fv[i];
            let v = if i + 1 < n { fv[i + 1] } else { fv[0] };
            if u == v {
                continue;
            }
            let ((lo, hi), same_sense) = if u < v {
                ((u, v), ".T.")
            } else {
                ((v, u), ".F.")
            };
            let hi32 = hi as u32;
            let mut cur = edge_head[lo];
            let mut ec_id = None;
            while cur != u32::MAX {
                let e = edges[cur as usize];
                if e.hi == hi32 {
                    ec_id = Some(e.ec);
                    break;
                }
                cur = e.next;
            }
            let Some(ec_id) = ec_id else {
                continue;
            };
            let oe_id = alloc();
            s.push('#');
            push_usize_str(s, oe_id);
            s.push_str("=ORIENTED_EDGE('',*,*,#");
            push_usize_str(s, ec_id);
            s.push(',');
            s.push_str(same_sense);
            s.push_str(");\n");
            oe_ids.push(oe_id);
        }
        if oe_ids.len() < 3 {
            continue;
        }
        let el_id = alloc();
        s.push('#');
        push_usize_str(s, el_id);
        s.push_str("=EDGE_LOOP('',(");
        for (idx, &id) in oe_ids.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push('#');
            push_usize_str(s, id);
        }
        s.push_str("));\n");
        let fb_id = alloc();
        let n_dir = alloc();
        let r_dir = alloc();
        let ax_id = alloc();
        let pl_id = alloc();
        let af_id = alloc();
        s.push('#');
        push_usize_str(s, fb_id);
        s.push_str("=FACE_OUTER_BOUND('',#");
        push_usize_str(s, el_id);
        s.push_str(",.T.);\n#");
        push_usize_str(s, n_dir);
        s.push_str("=DIRECTION('',(");
        push_fixed8_str(s, fnrm.x);
        s.push(',');
        push_fixed8_str(s, fnrm.y);
        s.push(',');
        push_fixed8_str(s, fnrm.z);
        s.push_str("));\n#");
        push_usize_str(s, r_dir);
        s.push_str("=DIRECTION('',(");
        push_fixed8_str(s, ref_dir.x);
        s.push(',');
        push_fixed8_str(s, ref_dir.y);
        s.push(',');
        push_fixed8_str(s, ref_dir.z);
        s.push_str("));\n#");
        push_usize_str(s, ax_id);
        s.push_str("=AXIS2_PLACEMENT_3D('',#");
        push_usize_str(s, cp_ids[fv[0]]);
        s.push_str(",#");
        push_usize_str(s, n_dir);
        s.push_str(",#");
        push_usize_str(s, r_dir);
        s.push_str(");\n#");
        push_usize_str(s, pl_id);
        s.push_str("=PLANE('',#");
        push_usize_str(s, ax_id);
        s.push_str(");\n#");
        push_usize_str(s, af_id);
        s.push_str("=ADVANCED_FACE('',(#");
        push_usize_str(s, fb_id);
        s.push_str("),#");
        push_usize_str(s, pl_id);
        s.push_str(",.T.);\n");
        face_ids[*shell_id].push(af_id);
        shell_face_mats[*shell_id].push((af_id, *mat_id));
    }

    let mut shell_ids = Vec::with_capacity(shells.len());
    for faces in face_ids {
        if faces.is_empty() {
            return Err(format!("empty STEP shell in '{solid_name}'"));
        }
        let id = alloc();
        s.push('#');
        push_usize_str(s, id);
        s.push_str("=CLOSED_SHELL('',(");
        for (idx, &f) in faces.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            s.push('#');
            push_usize_str(s, f);
        }
        s.push_str("));\n");
        shell_ids.push(id);
    }
    let mut voids = vec![Vec::new(); shells.len()];
    let mut void_mats: Vec<Vec<(usize, u16)>> = vec![Vec::new(); shells.len()];
    for (i, shell) in shells.iter().enumerate().filter(|(_, sh)| sh.volume < 0.0) {
        let sample = mesh.verts[mesh.faces[shell.faces[0]].verts[0]];
        let (owner, _) = shells
            .iter()
            .enumerate()
            .filter(|(_, outer)| outer.volume > 0.0 && outer.contains(mesh, sample))
            .min_by(|(_, a), (_, b)| a.volume.total_cmp(&b.volume))
            .ok_or_else(|| format!("orphan inward STEP shell in '{solid_name}'"))?;
        let id = alloc();
        s.push_str(&format!(
            "#{id}=ORIENTED_CLOSED_SHELL('',*,#{},.F.);\n",
            shell_ids[i]
        ));
        voids[owner].push(format!("#{id}"));
        void_mats[owner].extend_from_slice(&shell_face_mats[i]);
    }
    let pos_count = shells.iter().filter(|sh| sh.volume > 0.0).count();
    let mut pos_idx = 0usize;
    let mut solids = Vec::new();
    for (i, shell) in shells.iter().enumerate().filter(|(_, sh)| sh.volume >= 0.0) {
        if shell.volume == 0.0 {
            return Err(format!("zero-volume STEP shell in '{solid_name}'"));
        }
        let owned_name;
        let solid_label = if pos_count > 1 {
            owned_name = format!("{solid_name}_{pos_idx}");
            pos_idx += 1;
            step_escape_str(&owned_name)
        } else {
            step_escape_str(solid_name)
        };
        let id = alloc();
        let outer = shell_ids[i];
        if voids[i].is_empty() {
            s.push_str(&format!(
                "#{id}=MANIFOLD_SOLID_BREP('{solid_label}',#{outer});\n"
            ));
        } else {
            s.push_str(&format!(
                "#{id}=BREP_WITH_VOIDS('{solid_label}',#{outer},({}));\n",
                voids[i].join(",")
            ));
        }
        let mut fm = std::mem::take(&mut shell_face_mats[i]);
        fm.extend_from_slice(&void_mats[i]);
        solids.push(crate::step_brep::StepSolidInfo {
            msb_id: id,
            face_mats: fm,
        });
    }
    Ok(solids)
}

/// Emit ISO 10303-21 AP214 `COLOUR_RGB` / `STYLED_ITEM` /
/// `MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION` for all solids carrying materials.
fn emit_step_presentation_styles(
    solids: &[(crate::step_brep::StepSolidInfo, &PolyMesh)],
    s: &mut String,
    next_id: &mut usize,
) {
    use std::fmt::Write as _;
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    type StepStyleEntry = (String, i32, i32, i32, usize);
    let mut style_cache: SmallVec<[StepStyleEntry; 8]> = SmallVec::new();
    let mut styled_items: SmallVec<[usize; 32]> = SmallVec::new();

    let mut get_psa = |esc: &str,
                       rgb: [f32; 3],
                       s: &mut String,
                       alloc: &mut dyn FnMut() -> usize|
     -> usize {
        let r = f64::from(rgb[0]).clamp(0.0, 1.0);
        let g = f64::from(rgb[1]).clamp(0.0, 1.0);
        let b = f64::from(rgb[2]).clamp(0.0, 1.0);
        let rq = (r * 10000.0).round() as i32;
        let gq = (g * 10000.0).round() as i32;
        let bq = (b * 10000.0).round() as i32;
        for (cname, cr, cg, cb, psa_id) in &style_cache {
            if *cr == rq && *cg == gq && *cb == bq && cname == esc {
                return *psa_id;
            }
        }
        let col_id = alloc();
        let fasc_id = alloc();
        let fas_id = alloc();
        let ssfa_id = alloc();
        let sss_id = alloc();
        let ssu_id = alloc();
        let psa_id = alloc();
        s.push('#');
        push_usize_str(s, col_id);
        s.push_str("=COLOUR_RGB('");
        s.push_str(esc);
        s.push_str("',");
        let _ = write!(s, "{r:.6},{g:.6},{b:.6}");
        s.push_str(");\n#");
        push_usize_str(s, fasc_id);
        s.push_str("=FILL_AREA_STYLE_COLOUR('',#");
        push_usize_str(s, col_id);
        s.push_str(");\n#");
        push_usize_str(s, fas_id);
        s.push_str("=FILL_AREA_STYLE('',(#");
        push_usize_str(s, fasc_id);
        s.push_str("));\n#");
        push_usize_str(s, ssfa_id);
        s.push_str("=SURFACE_STYLE_FILL_AREA(#");
        push_usize_str(s, fas_id);
        s.push_str(");\n#");
        push_usize_str(s, sss_id);
        s.push_str("=SURFACE_SIDE_STYLE('',(#");
        push_usize_str(s, ssfa_id);
        s.push_str("));\n#");
        push_usize_str(s, ssu_id);
        s.push_str("=SURFACE_STYLE_USAGE(.BOTH.,#");
        push_usize_str(s, sss_id);
        s.push_str(");\n#");
        push_usize_str(s, psa_id);
        s.push_str("=PRESENTATION_STYLE_ASSIGNMENT((#");
        push_usize_str(s, ssu_id);
        s.push_str("));\n");
        style_cache.push((esc.to_owned(), rq, gq, bq, psa_id));
        psa_id
    };

    for (info, mesh) in solids {
        if mesh.materials.is_empty() || info.face_mats.is_empty() {
            continue;
        }
        let first_mid = info.face_mats[0].1;
        let uniform = info.face_mats.iter().all(|&(_, m)| m == first_mid);
        if uniform {
            let mat = &mesh.materials[(first_mid as usize).min(mesh.materials.len() - 1)];
            let esc = step_escape_str(&mat.name);
            let psa_id = get_psa(
                esc.as_ref(),
                [mat.color[0], mat.color[1], mat.color[2]],
                s,
                &mut alloc,
            );
            let si_id = alloc();
            s.push('#');
            push_usize_str(s, si_id);
            s.push_str("=STYLED_ITEM('");
            s.push_str(esc.as_ref());
            s.push_str("',(#");
            push_usize_str(s, psa_id);
            s.push_str("),#");
            push_usize_str(s, info.msb_id);
            s.push_str(");\n");
            styled_items.push(si_id);
        } else {
            for &(af_id, mid) in &info.face_mats {
                let mat = &mesh.materials[(mid as usize).min(mesh.materials.len() - 1)];
                let esc = step_escape_str(&mat.name);
                let psa_id = get_psa(
                    esc.as_ref(),
                    [mat.color[0], mat.color[1], mat.color[2]],
                    s,
                    &mut alloc,
                );
                let si_id = alloc();
                s.push('#');
                push_usize_str(s, si_id);
                s.push_str("=STYLED_ITEM('");
                s.push_str(esc.as_ref());
                s.push_str("',(#");
                push_usize_str(s, psa_id);
                s.push_str("),#");
                push_usize_str(s, af_id);
                s.push_str(");\n");
                styled_items.push(si_id);
            }
        }
    }

    if !styled_items.is_empty() {
        let mdgpr_id = alloc();
        s.push('#');
        push_usize_str(s, mdgpr_id);
        s.push_str("=MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',(");
        for (i, &id) in styled_items.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('#');
            push_usize_str(s, id);
        }
        s.push_str("),#13);\n");
    }
}

/// Export a multi-solid analytic B-Rep STEP (AP214) scene declaring `unit`.
///
/// Single-part exports emit one `ADVANCED_BREP_SHAPE_REPRESENTATION`; multi-part scenes emit a
/// true AP214 assembly hierarchy (`PRODUCT` + `NEXT_ASSEMBLY_USAGE_OCCURRENCE` per part). Any
/// part/face `mat(...)` colors are preserved via `COLOUR_RGB` / `STYLED_ITEM`.
pub fn write_scene_step_bytes_with_unit(
    parts: &[(&str, &PolyMesh)],
    unit: Unit,
) -> Result<Vec<u8>, String> {
    let grouped: Vec<(&str, Option<&str>, &PolyMesh)> =
        parts.iter().map(|&(n, m)| (n, None, m)).collect();
    write_grouped_scene_step_bytes_with_unit(&grouped, unit)
}

/// Export a multi-part scene to STEP AP214 preserving nested `group("a/b")` sub-assemblies as
/// intermediate `PRODUCT` + `NEXT_ASSEMBLY_USAGE_OCCURRENCE` nodes.
pub fn write_grouped_scene_step_bytes_with_unit(
    parts: &[(&str, Option<&str>, &PolyMesh)],
    unit: Unit,
) -> Result<Vec<u8>, String> {
    let non_empty: Vec<(&str, Option<&str>, &PolyMesh)> = parts
        .iter()
        .copied()
        .filter(|(_, _, m)| !m.verts.is_empty() && !m.faces.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err("cannot export empty scene to STEP".into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    let est_f: usize = non_empty.iter().map(|(_, _, m)| m.faces.len()).sum();
    let est_cap: usize = non_empty
        .iter()
        .map(|(_, _, m)| {
            if !m.surfaces.is_empty() {
                m.surfaces.len() * 1600 + 2048
            } else {
                m.verts.len() * 120 + m.faces.len() * 480
            }
        })
        .sum::<usize>()
        + 4096;
    let has_groups = non_empty.iter().any(|(_, g, _)| {
        g.is_some_and(|p| p.split('/').any(|seg| !seg.trim().is_empty()))
    });
    let is_assembly = non_empty.len() > 1 || has_groups;
    let rep_name = if is_assembly {
        "sculta_scene"
    } else {
        "sculta_part"
    };
    let mut s = String::with_capacity(est_cap);
    s.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Sculta Pure-Rust Manifold Solid B-Rep'),'2;1');\n\
         FILE_NAME('",
    );
    s.push_str(rep_name);
    s.push_str(
        ".step','2026-12-03T00:00:00',('sculta'),('sculta-core 0.4'),'sculta-core','sculta','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('",
    );
    s.push_str(rep_name);
    s.push_str("','");
    s.push_str(rep_name);
    s.push_str(
        "','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n",
    );
    s.push_str(&step_length_unit_entities(unit));
    {
        use std::fmt::Write as _;
        let _ = write!(
            s,
            "#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
             #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
             #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({:.6E}),#9,'distance_accuracy_value','');\n\
             #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n",
            1e-6 / unit.meters_per_unit()
        );
    }

    /// Append a locally numbered STEP solid chunk (entity IDs starting at `1`) into `dst`,
    /// shifting every non-quoted `#<digits>` reference by `+ offset` (byte-identical to sequential
    /// emission). Single-quote tracking handles STEP `''` string escapes automatically.
    #[cfg(not(target_arch = "wasm32"))]
    fn append_shifted_step_chunk(dst: &mut String, src: &str, offset: usize) {
        if offset == 0 {
            dst.push_str(src);
            return;
        }
        let bytes = src.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut copy_from = 0usize;
        let mut in_quote = false;
        while i < n {
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{
                    vceqq_u8, vdupq_n_u8, vld1q_u8, vmaxvq_u8, vorrq_u8,
                };
                // SAFETY: baseline aarch64 NEON dup.
                let vhash = unsafe { vdupq_n_u8(b'#') };
                // SAFETY: baseline aarch64 NEON dup.
                let vquot = unsafe { vdupq_n_u8(b'\'') };
                while i + 16 <= n {
                    // SAFETY: `i + 16 <= n` guarantees `ptr` is in bounds for 16 bytes.
                    let ptr = unsafe { bytes.as_ptr().add(i) };
                    // SAFETY: `ptr` points to 16 contiguous bytes inside `bytes`.
                    let chunk = unsafe { vld1q_u8(ptr) };
                    // SAFETY: lane-wise compare against `'#'`.
                    let eq_hash = unsafe { vceqq_u8(chunk, vhash) };
                    // SAFETY: lane-wise compare against `'\''`.
                    let eq_quot = unsafe { vceqq_u8(chunk, vquot) };
                    // SAFETY: lane-wise OR of the two match masks.
                    let m = unsafe { vorrq_u8(eq_hash, eq_quot) };
                    // SAFETY: horizontal max is 0 iff none of the 16 bytes is `'#'` or `'\''`.
                    if unsafe { vmaxvq_u8(m) } == 0 {
                        i += 16;
                    } else {
                        break;
                    }
                }
            }
            if i >= n {
                break;
            }
            let b = bytes[i];
            if (b != b'#') & (b != b'\'') {
                i += 1;
                continue;
            }
            if b == b'\'' {
                in_quote = !in_quote;
                i += 1;
            } else if !in_quote && i + 1 < n && bytes[i + 1].is_ascii_digit() {
                dst.push_str(&src[copy_from..i + 1]);
                i += 1;
                let mut val = 0usize;
                while i < n && bytes[i].is_ascii_digit() {
                    val = val * 10 + (bytes[i] - b'0') as usize;
                    i += 1;
                }
                push_usize_str(dst, val + offset);
                copy_from = i;
            } else {
                i += 1;
            }
        }
        if copy_from < n {
            dst.push_str(&src[copy_from..]);
        }
    }

    let mut next_id = 20usize;
    let mut emitted: Vec<(&str, Option<&str>, Vec<crate::step_brep::StepSolidInfo>, &PolyMesh)> =
        Vec::with_capacity(non_empty.len());
    #[cfg(not(target_arch = "wasm32"))]
    let ran_parallel_step = if non_empty.len() >= 4 && est_f >= 256 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n_parts = non_empty.len();
        // Schedule heaviest parts first (descending face count) so large flanges run concurrently
        // on separate threads while remaining threads sweep all lighter parts without tail stalls.
        let mut schedule: Vec<usize> = (0..n_parts).collect();
        schedule.sort_unstable_by(|&a, &b| non_empty[b].2.faces.len().cmp(&non_empty[a].2.faces.len()));
        let cursor = AtomicUsize::new(0);
        let parts_ref = &non_empty;
        let sched_ref = &schedule;
        type PartStepRes = Result<(String, Vec<crate::step_brep::StepSolidInfo>, usize), String>;
        type PartStepOut = (usize, PartStepRes);
        let worker = || -> Vec<PartStepOut> {
            let mut local = Vec::new();
            loop {
                let pos = cursor.fetch_add(1, Ordering::Relaxed);
                if pos >= n_parts {
                    break;
                }
                let idx = sched_ref[pos];
                let (name, _group, mesh) = parts_ref[idx];
                let buf_cap = if !mesh.surfaces.is_empty() {
                    mesh.surfaces.len() * 1600 + 2048
                } else {
                    mesh.verts.len() * 48 + mesh.faces.len() * 96 + 256
                };
                let mut buf = String::with_capacity(buf_cap);
                let start_id = if idx == 0 { 20usize } else { 1usize };
                let mut lid = start_id;
                let res = append_step_solids(mesh, name, &mut buf, &mut lid)
                    .map(|infos| (buf, infos, lid - start_id));
                local.push((idx, res));
            }
            local
        };
        let (b0, b1, b2, b3) = crate::boolean::csg_worker::join4(worker, worker, worker, worker);
        let mut slots: Vec<Option<PartStepRes>> = (0..n_parts).map(|_| None).collect();
        for batch in [b0, b1, b2, b3] {
            for (idx, res) in batch {
                slots[idx] = Some(res);
            }
        }
        for (idx, slot) in slots.into_iter().enumerate() {
            let (buf, mut infos, count) = slot.expect("every STEP part processed")?;
            if !infos.is_empty() {
                if idx == 0 {
                    next_id += count;
                    s.push_str(&buf);
                } else {
                    let offset = next_id - 1;
                    next_id += count;
                    append_shifted_step_chunk(&mut s, &buf, offset);
                    for info in &mut infos {
                        info.msb_id += offset;
                        for (fid, _) in &mut info.face_mats {
                            *fid += offset;
                        }
                    }
                }
                let (name, group, mesh) = non_empty[idx];
                emitted.push((name, group, infos, mesh));
            }
        }
        true
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_parallel_step = false;

    if !ran_parallel_step {
        for &(name, group, mesh) in &non_empty {
            let infos = append_step_solids(mesh, name, &mut s, &mut next_id)?;
            if !infos.is_empty() {
                emitted.push((name, group, infos, mesh));
            }
        }
    }
    if emitted.is_empty() {
        return Err("cannot export empty scene to STEP".into());
    }

    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    if emitted.len() == 1 && !has_groups {
        let rep_id = alloc();
        let sdr_id = alloc();
        let prpc_id = alloc();
        s.push('#');
        push_usize_str(&mut s, rep_id);
        s.push_str("=ADVANCED_BREP_SHAPE_REPRESENTATION('");
        s.push_str(rep_name);
        s.push_str("',(");
        for (i, info) in emitted[0].2.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('#');
            push_usize_str(&mut s, info.msb_id);
        }
        s.push_str("),#13);\n#");
        push_usize_str(&mut s, sdr_id);
        s.push_str("=SHAPE_DEFINITION_REPRESENTATION(#8,#");
        push_usize_str(&mut s, rep_id);
        s.push_str(");\n#");
        push_usize_str(&mut s, prpc_id);
        s.push_str("=PRODUCT_RELATED_PRODUCT_CATEGORY('part','',(#4));\n");
    } else {
        // Multi-part AP214 assembly hierarchy preserving nested `group("a/b")` sub-assemblies.
        let orig_cp = alloc();
        let dir_z = alloc();
        let dir_x = alloc();
        let root_ax = alloc();
        let root_rep = alloc();
        let root_sdr = alloc();
        s.reserve(emitted.len() * 820 + 640);
        s.push('#');
        push_usize_str(&mut s, orig_cp);
        s.push_str("=CARTESIAN_POINT('',(0.00000000,0.00000000,0.00000000));\n#");
        push_usize_str(&mut s, dir_z);
        s.push_str("=DIRECTION('',(0.00000000,0.00000000,1.00000000));\n#");
        push_usize_str(&mut s, dir_x);
        s.push_str("=DIRECTION('',(1.00000000,0.00000000,0.00000000));\n#");
        push_usize_str(&mut s, root_ax);
        s.push_str("=AXIS2_PLACEMENT_3D('world',#");
        push_usize_str(&mut s, orig_cp);
        s.push_str(",#");
        push_usize_str(&mut s, dir_z);
        s.push_str(",#");
        push_usize_str(&mut s, dir_x);
        s.push_str(");\n#");
        push_usize_str(&mut s, root_rep);
        s.push_str("=SHAPE_REPRESENTATION('");
        s.push_str(rep_name);
        s.push_str("',(#");
        push_usize_str(&mut s, root_ax);
        s.push_str("),#13);\n#");
        push_usize_str(&mut s, root_sdr);
        s.push_str("=SHAPE_DEFINITION_REPRESENTATION(#8,#");
        push_usize_str(&mut s, root_rep);
        s.push_str(");\n");

        let mut all_prod_ids = Vec::with_capacity(emitted.len() + 1);
        all_prod_ids.push(4usize);
        // Maps normalized group path (e.g. "asm", "asm/main") -> (pd_id, rep_id, ax_id).
        let mut group_nodes: std::collections::BTreeMap<String, (usize, usize, usize)> =
            std::collections::BTreeMap::new();

        for (part_name, group_opt, infos, _) in &emitted {
            let mut parent_pd = 7usize;
            let mut parent_rep = root_rep;
            let mut parent_ax = root_ax;

            if let Some(group_path) = group_opt {
                let mut prefix = String::new();
                for seg in group_path.split('/').map(str::trim).filter(|seg| !seg.is_empty()) {
                    if !prefix.is_empty() {
                        prefix.push('/');
                    }
                    prefix.push_str(seg);
                    if let Some(&(g_pd, g_rep, g_ax)) = group_nodes.get(&prefix) {
                        parent_pd = g_pd;
                        parent_rep = g_rep;
                        parent_ax = g_ax;
                    } else {
                        let g_esc = step_escape_str(seg);
                        let g_prod = alloc();
                        let g_pdf = alloc();
                        let g_pd = alloc();
                        let g_pds = alloc();
                        let g_ax = alloc();
                        let g_rep = alloc();
                        let g_sdr = alloc();
                        let g_idt = alloc();
                        let g_srr = alloc();
                        let g_nauo = alloc();
                        let g_npds = alloc();
                        let g_cdsr = alloc();
                        all_prod_ids.push(g_prod);
                        s.push('#');
                        push_usize_str(&mut s, g_prod);
                        s.push_str("=PRODUCT('");
                        s.push_str(&g_esc);
                        s.push_str("','");
                        s.push_str(&g_esc);
                        s.push_str("','',(#3));\n#");
                        push_usize_str(&mut s, g_pdf);
                        s.push_str("=PRODUCT_DEFINITION_FORMATION('','',#");
                        push_usize_str(&mut s, g_prod);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_pd);
                        s.push_str("=PRODUCT_DEFINITION('design','',#");
                        push_usize_str(&mut s, g_pdf);
                        s.push_str(",#6);\n#");
                        push_usize_str(&mut s, g_pds);
                        s.push_str("=PRODUCT_DEFINITION_SHAPE('','',#");
                        push_usize_str(&mut s, g_pd);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_ax);
                        s.push_str("=AXIS2_PLACEMENT_3D('");
                        s.push_str(&g_esc);
                        s.push_str("',#");
                        push_usize_str(&mut s, orig_cp);
                        s.push_str(",#");
                        push_usize_str(&mut s, dir_z);
                        s.push_str(",#");
                        push_usize_str(&mut s, dir_x);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_rep);
                        s.push_str("=SHAPE_REPRESENTATION('");
                        s.push_str(&g_esc);
                        s.push_str("',(#");
                        push_usize_str(&mut s, g_ax);
                        s.push_str("),#13);\n#");
                        push_usize_str(&mut s, g_sdr);
                        s.push_str("=SHAPE_DEFINITION_REPRESENTATION(#");
                        push_usize_str(&mut s, g_pds);
                        s.push_str(",#");
                        push_usize_str(&mut s, g_rep);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_idt);
                        s.push_str("=ITEM_DEFINED_TRANSFORMATION('','',#");
                        push_usize_str(&mut s, parent_ax);
                        s.push_str(",#");
                        push_usize_str(&mut s, g_ax);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_srr);
                        s.push_str("=(REPRESENTATION_RELATIONSHIP('','',#");
                        push_usize_str(&mut s, g_rep);
                        s.push_str(",#");
                        push_usize_str(&mut s, parent_rep);
                        s.push_str(")REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#");
                        push_usize_str(&mut s, g_idt);
                        s.push_str(")SHAPE_REPRESENTATION_RELATIONSHIP());\n#");
                        push_usize_str(&mut s, g_nauo);
                        s.push_str("=NEXT_ASSEMBLY_USAGE_OCCURRENCE('");
                        s.push_str(&g_esc);
                        s.push_str("','");
                        s.push_str(&g_esc);
                        s.push_str("','',#");
                        push_usize_str(&mut s, parent_pd);
                        s.push_str(",#");
                        push_usize_str(&mut s, g_pd);
                        s.push_str(",$);\n#");
                        push_usize_str(&mut s, g_npds);
                        s.push_str("=PRODUCT_DEFINITION_SHAPE('','',#");
                        push_usize_str(&mut s, g_nauo);
                        s.push_str(");\n#");
                        push_usize_str(&mut s, g_cdsr);
                        s.push_str("=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#");
                        push_usize_str(&mut s, g_srr);
                        s.push_str(",#");
                        push_usize_str(&mut s, g_npds);
                        s.push_str(");\n");
                        group_nodes.insert(prefix.clone(), (g_pd, g_rep, g_ax));
                        parent_pd = g_pd;
                        parent_rep = g_rep;
                        parent_ax = g_ax;
                    }
                }
            }
            let esc = step_escape_str(part_name);
            let p_id = alloc();
            let pdf_id = alloc();
            let pd_id = alloc();
            let pds_id = alloc();
            let p_ax = alloc();
            let p_rep = alloc();
            let p_sdr = alloc();
            let idt_id = alloc();
            let srr_id = alloc();
            let nauo_id = alloc();
            let npds_id = alloc();
            let cdsr_id = alloc();
            all_prod_ids.push(p_id);
            s.push('#');
            push_usize_str(&mut s, p_id);
            s.push_str("=PRODUCT('");
            s.push_str(&esc);
            s.push_str("','");
            s.push_str(&esc);
            s.push_str("','',(#3));\n#");
            push_usize_str(&mut s, pdf_id);
            s.push_str("=PRODUCT_DEFINITION_FORMATION('','',#");
            push_usize_str(&mut s, p_id);
            s.push_str(");\n#");
            push_usize_str(&mut s, pd_id);
            s.push_str("=PRODUCT_DEFINITION('design','',#");
            push_usize_str(&mut s, pdf_id);
            s.push_str(",#6);\n#");
            push_usize_str(&mut s, pds_id);
            s.push_str("=PRODUCT_DEFINITION_SHAPE('','',#");
            push_usize_str(&mut s, pd_id);
            s.push_str(");\n#");
            push_usize_str(&mut s, p_ax);
            s.push_str("=AXIS2_PLACEMENT_3D('");
            s.push_str(&esc);
            s.push_str("',#");
            push_usize_str(&mut s, orig_cp);
            s.push_str(",#");
            push_usize_str(&mut s, dir_z);
            s.push_str(",#");
            push_usize_str(&mut s, dir_x);
            s.push_str(");\n#");
            push_usize_str(&mut s, p_rep);
            s.push_str("=ADVANCED_BREP_SHAPE_REPRESENTATION('");
            s.push_str(&esc);
            s.push_str("',(");
            for info in infos {
                s.push('#');
                push_usize_str(&mut s, info.msb_id);
                s.push(',');
            }
            s.push('#');
            push_usize_str(&mut s, p_ax);
            s.push_str("),#13);\n#");
            push_usize_str(&mut s, p_sdr);
            s.push_str("=SHAPE_DEFINITION_REPRESENTATION(#");
            push_usize_str(&mut s, pds_id);
            s.push_str(",#");
            push_usize_str(&mut s, p_rep);
            s.push_str(");\n#");
            push_usize_str(&mut s, idt_id);
            s.push_str("=ITEM_DEFINED_TRANSFORMATION('','',#");
            push_usize_str(&mut s, parent_ax);
            s.push_str(",#");
            push_usize_str(&mut s, p_ax);
            s.push_str(");\n#");
            push_usize_str(&mut s, srr_id);
            s.push_str("=(REPRESENTATION_RELATIONSHIP('','',#");
            push_usize_str(&mut s, p_rep);
            s.push_str(",#");
            push_usize_str(&mut s, parent_rep);
            s.push_str(")REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#");
            push_usize_str(&mut s, idt_id);
            s.push_str(")SHAPE_REPRESENTATION_RELATIONSHIP());\n#");
            push_usize_str(&mut s, nauo_id);
            s.push_str("=NEXT_ASSEMBLY_USAGE_OCCURRENCE('");
            s.push_str(&esc);
            s.push_str("','");
            s.push_str(&esc);
            s.push_str("','',#");
            push_usize_str(&mut s, parent_pd);
            s.push_str(",#");
            push_usize_str(&mut s, pd_id);
            s.push_str(",$);\n#");
            push_usize_str(&mut s, npds_id);
            s.push_str("=PRODUCT_DEFINITION_SHAPE('','',#");
            push_usize_str(&mut s, nauo_id);
            s.push_str(");\n#");
            push_usize_str(&mut s, cdsr_id);
            s.push_str("=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#");
            push_usize_str(&mut s, srr_id);
            s.push_str(",#");
            push_usize_str(&mut s, npds_id);
            s.push_str(");\n");
        }
        let prpc_id = alloc();
        s.push('#');
        push_usize_str(&mut s, prpc_id);
        s.push_str("=PRODUCT_RELATED_PRODUCT_CATEGORY('part','',(");
        for (i, &id) in all_prod_ids.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('#');
            push_usize_str(&mut s, id);
        }
        s.push_str("));\n");
    }

    let style_inputs: Vec<(crate::step_brep::StepSolidInfo, &PolyMesh)> = emitted
        .into_iter()
        .flat_map(|(_, _, infos, mesh)| infos.into_iter().map(move |info| (info, mesh)))
        .collect();
    emit_step_presentation_styles(&style_inputs, &mut s, &mut next_id);

    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(s.into_bytes())
}

/// Export a PolyMesh to analytic B-Rep STEP (AP214), falling back to planar-face STEP on
/// untagged or non-manifold meshes. Coordinates are written in model units and the
/// geometric context declares `unit` as its length unit. The 1e-6 m distance accuracy is
/// converted into model units so it stays physically constant.
pub fn write_step_bytes_with_unit(mesh: &PolyMesh, unit: Unit) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    write_scene_step_bytes_with_unit(&[("sculta_solid", mesh)], unit)
}

/// Export a PolyMesh to ISO 10303-21 STEP (AP214) analytic B-Rep manifold solid (`.step` / `.stp`).
pub fn write_step(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    write_step_with_unit(mesh, path, Unit::Meter)
}

/// Export a PolyMesh to an analytic B-Rep STEP file declaring `unit`.
pub fn write_step_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    let bytes = write_step_bytes_with_unit(mesh, unit)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Known unsupported export requests, mapped to the closest format this build can write.
///
/// `.fbx` is the common DCC and game-engine ask: the documented route is to write `.glb`
/// and convert it in Blender or another DCC tool, so the error names that route.
const EXPORT_ROUTES: &[(&str, &str)] = &[
    ("3ds", "glb"),
    ("blend", "glb"),
    ("fbx", "glb"),
    ("usd", "usda"),
    ("vrml", "wrl"),
];

/// Build the error for an export extension this build cannot write.
///
/// Suggest a known route or a close spelling, keeping the list specific to the caller.
pub(crate) fn unsupported_export_extension(kind: &str, ext: &str, supported: &[&str]) -> String {
    let ext = ext.trim_start_matches('.').to_ascii_lowercase();
    let list = supported.join(", .");
    let mut msg = format!("unsupported {kind} extension '.{ext}' (supported: .{list})");
    if let Some(closest) = closest_export_extension(&ext, supported) {
        msg.push_str(&format!(". Closest supported format is .{closest}."));
        if ext == "fbx" {
            msg.push_str(" For FBX, export .glb and convert it in Blender or another DCC tool.");
        }
    }
    msg
}

fn closest_export_extension<'a>(ext: &str, supported: &[&'a str]) -> Option<&'a str> {
    if let Some((_, wanted)) = EXPORT_ROUTES.iter().find(|(from, _)| *from == ext) {
        return supported.iter().copied().find(|s| s == wanted);
    }
    // Only suggest a spelling correction when one unique extension is a single edit away.
    let mut matches = supported.iter().copied().filter(|s| one_edit_apart(ext, s));
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

fn one_edit_apart(a: &str, b: &str) -> bool {
    let (a, b) = if a.len() < b.len() {
        (b.as_bytes(), a.as_bytes())
    } else {
        (a.as_bytes(), b.as_bytes())
    };
    if a.len() - b.len() > 1 {
        return false;
    }
    let i = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    if a.len() == b.len() {
        i < b.len() && a[i + 1..] == b[i + 1..]
    } else {
        a[i + 1..] == b[i..]
    }
}

pub use crate::formats::{
    glb_to_gltf_bytes, write_amf_bytes_with_unit, write_dae_bytes_with_unit, write_dxf_mesh_bytes,
    write_dxf_section_bytes, write_off_bytes, write_ply_ascii_bytes, write_ply_bytes,
    write_scene_amf_bytes_with_unit, write_scene_dae_bytes_with_unit,
    write_scene_usda_bytes_with_unit, write_scene_usdz_bytes_with_unit, write_scene_wrl_bytes,
    write_scene_x3d_bytes, write_stl_ascii_bytes, write_svg_section_bytes,
    write_usda_bytes_with_unit, write_usdz_bytes_with_unit, write_vox_bytes, write_wrl_bytes,
    write_x3d_bytes,
};

/// Export a `PolyMesh` to self-contained glTF 2.0 JSON (`.gltf`) bytes with embedded base64 buffer.
pub fn write_gltf_bytes_with_unit(
    mesh: &PolyMesh,
    yup: bool,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    let glb = write_glb_bytes_with_unit(mesh, yup, unit)?;
    glb_to_gltf_bytes(&glb)
}

/// Export a `PolyMesh` to a self-contained glTF 2.0 JSON (`.gltf`) file.
pub fn write_gltf_with_unit(
    mesh: &PolyMesh,
    path: &Path,
    yup: bool,
    unit: Unit,
) -> Result<(), String> {
    let bytes = write_gltf_bytes_with_unit(mesh, yup, unit)?;
    std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
}

/// Export a `PolyMesh` to a binary little-endian Stanford `.ply` file.
pub fn write_ply(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_ply_bytes(mesh)?;
    std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
}

/// Export a `PolyMesh` to a Geomview `.off` file.
pub fn write_off(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_off_bytes(mesh)?;
    std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
}

/// Export by extension string (`glb`, `gltf`, `obj`, `stl`, `3mf`, `ply`, `off`, `step`, `stp`)
/// into memory bytes, treating model coordinates as metres.
pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    export_mesh_bytes_with_unit(mesh, ext, Unit::Meter)
}

/// Export by extension string into memory bytes for a model authored in `unit`.
///
/// - `3mf` / `step` / `stp`: coordinates are kept in model units and the unit is declared in the file.
/// - `glb` / `gltf`: glTF is defined in metres, so positions are scaled from `unit` to metres.
/// - `obj` / `stl` / `ply` / `off`: no unit field exists; coordinates are written in model units.
pub fn export_mesh_bytes_with_unit(
    mesh: &PolyMesh,
    ext: &str,
    unit: Unit,
) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes_with_unit(mesh, true, unit),
        "gltf" => write_gltf_bytes_with_unit(mesh, true, unit),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes_with_unit(mesh, unit),
        "ply" => write_ply_bytes(mesh),
        "off" => write_off_bytes(mesh),
        "usda" => write_usda_bytes_with_unit(mesh, unit, true),
        "usdz" => write_usdz_bytes_with_unit(mesh, unit, true),
        "dae" => write_dae_bytes_with_unit(mesh, unit, false),
        "amf" => write_amf_bytes_with_unit(mesh, unit),
        "x3d" => write_x3d_bytes(mesh, true),
        "wrl" => write_wrl_bytes(mesh, true),
        "vox" => write_vox_bytes(mesh, 32),
        "dxf" => write_dxf_mesh_bytes(&[("mesh", mesh)]),
        "pdf" => crate::render::render_blueprint_pdf_bytes_with_options(
            mesh,
            "sculta_part",
            unit,
            &crate::render::BlueprintOptions::default(),
        ),
        "step" | "stp" => write_step_bytes_with_unit(mesh, unit),
        other => Err(unsupported_export_extension(
            "export",
            other,
            &[
                "glb", "gltf", "obj", "stl", "3mf", "ply", "off", "usda", "usdz", "dae", "amf",
                "x3d", "wrl", "vox", "dxf", "step", "stp",
            ],
        )),
    }
}

/// Convert glTF 2.0 binary (`.glb`) bytes into a native Blender `.blend` file via Blender CLI.
///
/// Locates Blender via `BLENDER_BIN`, then `blender` on `PATH`, and on macOS falls back to
/// `/Applications/Blender.app/Contents/MacOS/Blender`.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_from_glb_bytes(glb_bytes: &[u8], out: &Path) -> Result<(), String> {
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let abs_out = if out.is_absolute() {
        out.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir: {e}"))?
            .join(out)
    };
    if let Some(parent) = abs_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
        }
    }

    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_glb = std::env::temp_dir().join(format!(
        "sculta_blend_bridge_{}_{}.glb",
        std::process::id(),
        seq
    ));
    std::fs::write(&tmp_glb, glb_bytes)
        .map_err(|e| format!("write temp glb {}: {e}", tmp_glb.display()))?;

    let py = format!(
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
         bpy.ops.import_scene.gltf(filepath={:?}); \
         bpy.ops.wm.save_as_mainfile(filepath={:?})",
        tmp_glb.to_string_lossy(),
        abs_out.to_string_lossy()
    );

    let candidates: Vec<String> = match std::env::var("BLENDER_BIN") {
        Ok(v) if !v.trim().is_empty() => vec![v],
        _ => {
            #[cfg(target_os = "macos")]
            {
                vec![
                    "blender".to_string(),
                    "/Applications/Blender.app/Contents/MacOS/Blender".to_string(),
                ]
            }
            #[cfg(not(target_os = "macos"))]
            {
                vec!["blender".to_string()]
            }
        }
    };

    let timeout_secs: u64 = std::env::var("BLENDER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60)
        .clamp(5, 600);
    let timeout = std::time::Duration::from_secs(timeout_secs);

    let mut last_not_found = false;
    let mut result = None;
    for bin in &candidates {
        match Command::new(bin)
            .args([
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python-expr",
                &py,
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                let start = std::time::Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            let output = child.wait_with_output().map_err(|e| {
                                let _ = std::fs::remove_file(&tmp_glb);
                                format!("failed to read Blender bridge output ({bin}): {e}")
                            })?;
                            result = Some((bin.as_str(), output));
                            break;
                        }
                        Ok(None) => {
                            if start.elapsed() >= timeout {
                                let _ = child.kill();
                                let _ = child.wait();
                                let _ = std::fs::remove_file(&tmp_glb);
                                return Err(format!(
                                    "Blender .blend export timed out after {timeout_secs}s ({bin})"
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                        Err(e) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            let _ = std::fs::remove_file(&tmp_glb);
                            return Err(format!("failed waiting on Blender bridge ({bin}): {e}"));
                        }
                    }
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_not_found = true;
                continue;
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_glb);
                return Err(format!("failed to invoke Blender bridge ({bin}): {e}"));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_glb);

    let Some((bin, output)) = result else {
        let tried = candidates.join(", ");
        let hint = if last_not_found {
            "install Blender or set BLENDER_BIN=/path/to/blender"
        } else {
            "set BLENDER_BIN=/path/to/blender"
        };
        return Err(format!(
            "Blender executable not found for .blend export (tried: {tried}; {hint})"
        ));
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(format!("Blender .blend export failed ({bin}): {detail}"));
    }
    Ok(())
}

/// Export a PolyMesh to a Blender `.blend` file via the optional Blender CLI bridge.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_blend_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    write_named_blend_with_unit(mesh, path, unit, "sculta_mesh")
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write_named_blend_with_unit(
    mesh: &PolyMesh,
    path: &Path,
    unit: Unit,
    name: &str,
) -> Result<(), String> {
    let glb_bytes = write_named_glb_bytes(mesh, true, unit, name)?;
    write_blend_from_glb_bytes(&glb_bytes, path)
}

/// Run a Python snippet inside headless local Blender (`BLENDER_BIN` or `blender` on `PATH`).
#[cfg(not(target_arch = "wasm32"))]
fn run_blender_python(py: &str, action_label: &str) -> Result<(), String> {
    use std::process::Command;

    let candidates: Vec<String> = match std::env::var("BLENDER_BIN") {
        Ok(v) if !v.trim().is_empty() => vec![v],
        _ => {
            #[cfg(target_os = "macos")]
            {
                vec![
                    "blender".to_string(),
                    "/Applications/Blender.app/Contents/MacOS/Blender".to_string(),
                ]
            }
            #[cfg(not(target_os = "macos"))]
            {
                vec!["blender".to_string()]
            }
        }
    };

    let timeout_secs: u64 = std::env::var("BLENDER_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60)
        .clamp(5, 600);
    let timeout = std::time::Duration::from_secs(timeout_secs);

    let mut last_not_found = false;
    let mut result = None;
    for bin in &candidates {
        match Command::new(bin)
            .args([
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python-expr",
                py,
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                let start = std::time::Instant::now();
                loop {
                    match child.try_wait() {
                        Ok(Some(_)) => {
                            let output = child.wait_with_output().map_err(|e| {
                                format!("failed to read Blender bridge output ({bin}): {e}")
                            })?;
                            result = Some((bin.as_str(), output));
                            break;
                        }
                        Ok(None) => {
                            if start.elapsed() >= timeout {
                                let _ = child.kill();
                                let _ = child.wait();
                                return Err(format!(
                                    "Blender {action_label} timed out after {timeout_secs}s ({bin})"
                                ));
                            }
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                        Err(e) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            return Err(format!("failed waiting on Blender bridge ({bin}): {e}"));
                        }
                    }
                }
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                last_not_found = true;
                continue;
            }
            Err(e) => {
                return Err(format!("failed to invoke Blender bridge ({bin}): {e}"));
            }
        }
    }

    let Some((bin, output)) = result else {
        let tried = candidates.join(", ");
        let hint = if last_not_found {
            "install Blender or set BLENDER_BIN=/path/to/blender"
        } else {
            "set BLENDER_BIN=/path/to/blender"
        };
        return Err(format!(
            "Blender executable not found for {action_label} (tried: {tried}; {hint})"
        ));
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(format!("Blender {action_label} failed ({bin}): {detail}"));
    }
    Ok(())
}

/// Convert glTF 2.0 binary (`.glb`) bytes into an Autodesk `.fbx` file via local Blender CLI.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_fbx_from_glb_bytes(glb_bytes: &[u8], out: &Path) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let abs_out = if out.is_absolute() {
        out.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir: {e}"))?
            .join(out)
    };
    if let Some(parent) = abs_out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create output dir {}: {e}", parent.display()))?;
        }
    }
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_glb = std::env::temp_dir().join(format!(
        "sculta_fbx_bridge_{}_{}.glb",
        std::process::id(),
        seq
    ));
    std::fs::write(&tmp_glb, glb_bytes)
        .map_err(|e| format!("write temp glb {}: {e}", tmp_glb.display()))?;
    let py = format!(
        "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
         bpy.ops.import_scene.gltf(filepath={:?}); \
         bpy.ops.export_scene.fbx(filepath={:?})",
        tmp_glb.to_string_lossy(),
        abs_out.to_string_lossy()
    );
    let res = run_blender_python(&py, ".fbx export");
    let _ = std::fs::remove_file(&tmp_glb);
    res
}

/// Convert an existing Blender `.blend` file into `.glb` bytes via local Blender CLI.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_blend_to_glb_bytes(blend_path: &Path) -> Result<Vec<u8>, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let abs_in = if blend_path.is_absolute() {
        blend_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("resolve current dir: {e}"))?
            .join(blend_path)
    };
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_glb = std::env::temp_dir().join(format!(
        "sculta_blend_import_{}_{}.glb",
        std::process::id(),
        seq
    ));
    let py = format!(
        "import bpy; bpy.ops.wm.open_mainfile(filepath={:?}); \
         bpy.ops.export_scene.gltf(filepath={:?}, export_format='GLB')",
        abs_in.to_string_lossy(),
        tmp_glb.to_string_lossy()
    );
    let res = run_blender_python(&py, ".blend import");
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp_glb);
        return Err(e);
    }
    let bytes = std::fs::read(&tmp_glb)
        .map_err(|e| format!("read Blender exported glb {}: {e}", tmp_glb.display()));
    let _ = std::fs::remove_file(&tmp_glb);
    bytes
}

const MESH_FILE_FORMATS: &[&str] = &[
    "glb",
    "gltf",
    "obj",
    "stl",
    "3mf",
    "ply",
    "off",
    "usda",
    "usdz",
    "dae",
    "amf",
    "x3d",
    "wrl",
    "vox",
    "dxf",
    "pdf",
    "step",
    "stp",
    #[cfg(not(target_arch = "wasm32"))]
    "blend",
];
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const SCENE_FILE_FORMATS: &[&str] = &[
    "glb", "gltf", "blend", "obj", "3mf", "stl", "ply", "off", "usda", "usdz", "dae", "amf", "x3d",
    "wrl", "vox", "dxf", "pdf", "step", "stp", "png", "svg",
];

/// Check a native mesh or scene file extension without opening the output path.
#[cfg(not(target_arch = "wasm32"))]
pub fn validate_export_path(path: &Path, scene: bool) -> Result<(), String> {
    let (kind, formats) = if scene {
        ("scene export", SCENE_FILE_FORMATS)
    } else {
        ("export", MESH_FILE_FORMATS)
    };
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    if formats.iter().any(|fmt| fmt.eq_ignore_ascii_case(ext)) {
        Ok(())
    } else {
        Err(unsupported_export_extension(kind, ext, formats))
    }
}

/// Export a mesh by any supported extension (`.glb`, `.gltf`, `.obj`, `.stl`, `.3mf`, `.ply`,
/// `.off`, `.usda`, `.usdz`, `.dae`, `.amf`, `.x3d`, `.wrl`, `.vox`, `.dxf`, `.step`, `.stp`,
/// and `.blend` on native), treating model coordinates as metres.
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    export_mesh_with_unit(mesh, path, Unit::Meter)
}

/// Export a mesh by any supported extension for a model authored in `unit`
/// (see [`export_mesh_bytes_with_unit`] for per-format behaviour).
pub fn export_mesh_with_unit(mesh: &PolyMesh, path: &Path, unit: Unit) -> Result<(), String> {
    export_mesh_with_name(mesh, path, unit, "sculta_mesh")
}

pub(crate) fn export_mesh_with_name(
    mesh: &PolyMesh,
    path: &Path,
    unit: Unit,
    name: &str,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_named_glb(mesh, path, true, unit, name),
        "gltf" => {
            let glb = write_named_glb_bytes(mesh, true, unit, name)?;
            let gltf = glb_to_gltf_bytes(&glb)?;
            std::fs::write(path, gltf).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf_with_unit(mesh, path, unit),
        "ply" => write_ply(mesh, path),
        "off" => write_off(mesh, path),
        "usda" => {
            let bytes = write_usda_bytes_with_unit(mesh, unit, true)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "usdz" => {
            let bytes = write_usdz_bytes_with_unit(mesh, unit, true)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "dae" => {
            let bytes = write_dae_bytes_with_unit(mesh, unit, false)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "amf" => {
            let bytes = write_amf_bytes_with_unit(mesh, unit)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "x3d" => {
            let bytes = write_x3d_bytes(mesh, true)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "wrl" => {
            let bytes = write_wrl_bytes(mesh, true)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "vox" => {
            let bytes = write_vox_bytes(mesh, 32)?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "dxf" => {
            let bytes = write_dxf_mesh_bytes(&[(name, mesh)])?;
            std::fs::write(path, bytes).map_err(|e| format!("create {}: {e}", path.display()))
        }
        "step" | "stp" => write_step_with_unit(mesh, path, unit),
        #[cfg(not(target_arch = "wasm32"))]
        "blend" => write_named_blend_with_unit(mesh, path, unit, name),
        _ => Err(unsupported_export_extension(
            "export",
            &ext,
            MESH_FILE_FORMATS,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_usize_matches_display() {
        let mut buf = Vec::new();
        for n in (0..=1050usize).chain([
            9_999,
            10_000,
            99_999,
            100_000,
            999_999,
            1_000_000,
            12_345_678,
            usize::MAX,
        ]) {
            buf.clear();
            push_usize(&mut buf, n);
            assert_eq!(std::str::from_utf8(&buf).unwrap(), n.to_string(), "n={n}");
        }
    }

    #[test]
    fn push_fixed6_matches_rust_fmt_exact() {
        let mut buf = Vec::new();
        let edge_cases: &[f64] = &[
            0.0,
            -0.0,
            1e-12,
            -1e-12,
            4e-7,
            -4e-7,
            5e-7,
            -5e-7,
            6e-7,
            -6e-7,
            1.5e-6,
            -1.5e-6,
            2.5e-6,
            0.000_000_499_9,
            0.000_000_500_0,
            0.000_000_500_1,
            0.999_999_4,
            0.999_999_5,
            0.999_999_9,
            -0.999_999_9,
            9.999_999_9,
            99.999_999_9,
            999_999.999_999_4,
            999_999.999_999_5,
            999_999.999_999_9,
            -999_999.999_999_9,
            1_000_000.0,
            -1_000_000.0,
            1e9,
            -1e12,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            std::f64::consts::PI,
            -std::f64::consts::E,
        ];
        for &v in edge_cases {
            buf.clear();
            push_fixed6(&mut buf, v);
            let expected = format!("{v:.6}");
            assert_eq!(
                std::str::from_utf8(&buf).unwrap(),
                expected,
                "edge v={v:?} bits={:#x}",
                v.to_bits()
            );
        }

        // Sweep 50,000 deterministic floats across multiple scales and near-ties.
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..50_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let unit = (rng as f64) / (u64::MAX as f64);
            let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
            let scale = match i % 7 {
                0 => 1e-5,
                1 => 1.0,
                2 => 100.0,
                3 => 10_000.0,
                4 => 999_999.0,
                5 => 1_000_001.0,
                _ => 1e-6,
            };
            let v = if i % 11 == 0 {
                // Deliberately probe around half-integer multiples of 1e-6.
                let k = (rng % 10_000_000) as f64;
                let jitter = ((rng >> 32) % 21) as f64 - 10.0;
                sign * (k + 0.5 + jitter * 1e-4) * 1e-6
            } else {
                sign * unit * scale
            };
            buf.clear();
            push_fixed6(&mut buf, v);
            let expected = format!("{v:.6}");
            assert_eq!(
                std::str::from_utf8(&buf).unwrap(),
                expected,
                "iter {i} v={v:?} bits={:#x}",
                v.to_bits()
            );
        }
    }

    #[test]
    fn push_xml_escaped_attr_handles_specials_and_utf8() {
        let mut buf = Vec::new();
        push_xml_escaped_attr(&mut buf, "a&b<c>d\"e'f\tg\u{00e9}");
        assert_eq!(
            std::str::from_utf8(&buf).unwrap(),
            "a&amp;b&lt;c&gt;d&quot;e&apos;f g\u{00e9}"
        );
    }

    #[test]
    fn push_fixed8_matches_rust_fmt_exact() {
        let mut out = String::new();
        for &v in &[
            0.0,
            -0.0,
            1e-12,
            -1e-12,
            5e-9,
            -5e-9,
            1.5e-8,
            0.999_999_994,
            0.999_999_995,
            0.999_999_999,
            -0.999_999_999,
            9_999.999_999_999,
            10_000.0,
            -10_000.0,
            1e9,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            std::f64::consts::PI,
            -std::f64::consts::E,
        ] {
            out.clear();
            push_fixed8_str(&mut out, v);
            assert_eq!(out, format!("{v:.8}"), "edge v={v:?}");
        }
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        for i in 0..50_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
            let unit = (rng as f64) / (u64::MAX as f64);
            let scale = match i % 5 {
                0 => 1e-6,
                1 => 1.0,
                2 => 100.0,
                3 => 9_999.0,
                _ => 10_001.0,
            };
            let v = if i % 9 == 0 {
                let k = (rng % 100_000_000) as f64;
                let jitter = ((rng >> 32) % 21) as f64 - 10.0;
                sign * (k + 0.5 + jitter * 1e-4) * 1e-8
            } else {
                sign * unit * scale
            };
            out.clear();
            push_fixed8_str(&mut out, v);
            assert_eq!(out, format!("{v:.8}"), "iter {i} v={v:?}");
        }
    }

    #[test]
    fn push_usize_str_matches_rust_fmt_exact() {
        let mut out = String::new();
        for &n in &[
            0usize,
            1,
            9,
            10,
            11,
            99,
            100,
            101,
            999,
            1_000,
            9_999,
            10_000,
            123_456_789,
            u32::MAX as usize,
            usize::MAX,
        ] {
            out.clear();
            push_usize_str(&mut out, n);
            assert_eq!(out, format!("{n}"), "n={n}");
            let mut b = Vec::new();
            push_usize(&mut b, n);
            assert_eq!(b, format!("{n}").as_bytes(), "bytes n={n}");
        }
    }

    #[test]
    fn push_fixed2_matches_rust_fmt_exact() {
        let mut out = String::new();
        for &v in &[
            0.0,
            -0.0,
            0.004,
            0.005,
            -0.005,
            0.015,
            0.994,
            0.995,
            0.999,
            -0.999,
            9_999_999.999,
            10_000_000.0,
            -10_000_000.0,
            1e9,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            std::f64::consts::PI,
            -std::f64::consts::E,
        ] {
            out.clear();
            push_fixed2_str(&mut out, v);
            assert_eq!(out, format!("{v:.2}"), "edge v={v:?}");
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..50_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
            let unit = (rng as f64) / (u64::MAX as f64);
            let scale = match i % 5 {
                0 => 1.0,
                1 => 100.0,
                2 => 1_200.0,
                3 => 9_999_999.0,
                _ => 10_000_001.0,
            };
            let v = if i % 9 == 0 {
                let k = (rng % 100_000) as f64;
                let jitter = ((rng >> 32) % 21) as f64 - 10.0;
                sign * (k + 0.5 + jitter * 1e-4) * 1e-2
            } else {
                sign * unit * scale
            };
            out.clear();
            push_fixed2_str(&mut out, v);
            assert_eq!(out, format!("{v:.2}"), "iter {i} v={v:?}");
        }
    }

    #[test]
    fn glb_bulk_le_pack_matches_scalar_bytes() {
        let f3 = [[1.0f32, -2.5, 0.0], [f32::MIN_POSITIVE, 42.125, -0.0]];
        let mut got_f3 = Vec::new();
        extend_le_f32_arrays(&mut got_f3, &f3);
        let mut exp_f3 = Vec::new();
        for a in &f3 {
            for &x in a {
                exp_f3.extend_from_slice(&x.to_le_bytes());
            }
        }
        assert_eq!(got_f3, exp_f3);

        let u4 = [[0u16, 1, 255, 65535], [1234, 5678, 9012, 34567]];
        let mut got_u4 = Vec::new();
        extend_le_u16_arrays(&mut got_u4, &u4);
        let mut exp_u4 = Vec::new();
        for a in &u4 {
            for &x in a {
                exp_u4.extend_from_slice(&x.to_le_bytes());
            }
        }
        assert_eq!(got_u4, exp_u4);
    }

    #[test]
    fn direct_glb_chunked_3mf_and_parallel_step_edge_cases() {
        use crate::instancing::{GlbSceneOptions, SceneExportNode, Trs};
        use crate::primitives::{make_box, make_cylinder, make_sphere};
        use std::collections::BTreeMap;
        use std::sync::Arc;

        // 1. Direct JSON `write_grouped_scene_glb` with groups, deduplicated instancing & yup modes.
        let proto = Arc::new(make_box(1.0, 1.0, 1.0, 1));
        let names: Vec<String> = (0..24).map(|i| format!("peg_{i}")).collect();
        let nodes: Vec<SceneExportNode<'_>> = names
            .iter()
            .enumerate()
            .map(|(i, name)| SceneExportNode {
                name: name.as_str(),
                group: Some("rig/pegs"),
                mesh: &proto,
                trs: Trs {
                    translation: [i as f64 * 2.5, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                },
            })
            .collect();
        for yup in [true, false] {
            let opts = GlbSceneOptions {
                yup,
                deduplicate: true,
                gpu_instancing: true,
                preserve_node_names: false,
                by_corner: false,
            };
            let glb = write_grouped_scene_glb(&nodes, Unit::Meter, opts, &BTreeMap::new(), None)
                .expect("direct grouped glb");
            assert_eq!(&glb[0..4], b"glTF");
            let json_len = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            assert_eq!(&glb[16..20], b"JSON");
            let doc: serde_json::Value =
                serde_json::from_slice(&glb[20..20 + json_len]).expect("valid glTF JSON");
            assert!(doc["extensionsUsed"]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v == "EXT_mesh_gpu_instancing")));
            assert!(doc["nodes"].as_array().is_some_and(|a| a.len() >= 3));
        }

        // 2. Chunked 4 KB 3MF writer covering fast path and fallback coordinates (>= 1e6 & .5 ties).
        let mut m3 = make_box(2.0, 2.0, 2.0, 1);
        m3.verts[0] = Vec3::new(1_234_567.890_123, -0.000_000_5, 0.123_456);
        let z3 = write_scene_3mf_bytes_with_unit(&[("edge_box", &m3)], Unit::Millimeter)
            .expect("chunked 3mf");
        let xml_pos = z3
            .windows(7)
            .position(|w| w == b"<model ")
            .expect("3mf xml payload");
        let xml_end = z3
            .windows(8)
            .position(|w| w == b"</model>")
            .expect("3mf xml end")
            + 8;
        let xml = std::str::from_utf8(&z3[xml_pos..xml_end]).expect("utf8 3mf xml");
        assert!(xml.contains(r#"x="1234567.890123""#));
        assert!(xml.contains(r#"z="0.123456""#));

        // 3. Parallel STEP assembly (>= 4 parts & >= 256 faces) with quotes and `#digits` in name.
        let s0 = make_sphere(0.8, 16, 12, 1);
        let c1 = make_cylinder(0.4, 2.0, 20, 2);
        let mut c2 = make_cylinder(0.3, 1.5, 20, 3);
        c2.translate(Vec3::new(2.0, 0.0, 0.0));
        let mut b3 = make_box(1.0, 1.0, 1.0, 4);
        b3.translate(Vec3::new(-2.0, 0.0, 0.0));
        let step_bytes = write_scene_step_bytes_with_unit(
            &[
                ("sphere_0", &s0),
                ("bolt#1's", &c1),
                ("pin#99", &c2),
                ("block_3", &b3),
            ],
            Unit::Millimeter,
        )
        .expect("parallel step");
        let step = std::str::from_utf8(&step_bytes).expect("utf8 step");
        // Quoted part names containing `#1` and `#99` must NOT be shifted (`'` escapes to `_`).
        assert!(step.contains("'bolt#1_s'"), "quoted #1's corrupted in STEP");
        assert!(step.contains("'pin#99'"), "quoted #99 corrupted in STEP");
        // Verify all entity ID definitions after #13 are contiguous starting at #20.
        let mut defs: Vec<usize> = step
            .lines()
            .filter_map(|l| l.strip_prefix('#')?.split_once('=')?.0.parse::<usize>().ok())
            .filter(|&id| id >= 20)
            .collect();
        defs.sort_unstable();
        assert!(!defs.is_empty());
        for (k, &id) in defs.iter().enumerate() {
            assert_eq!(id, 20 + k, "entity ID gap or duplicate at index {k}");
        }
    }

    #[test]
    fn push_fixed10_str_matches_std_format_across_edges_and_random() {
        let mut out = String::new();
        for &v in &[
            0.0,
            -0.0,
            1e-10,
            -1e-10,
            0.5e-10,
            1.5e-10,
            0.25,
            std::f64::consts::PI,
            -std::f64::consts::E,
            999.999_999_999_9,
            1_000.0,
            -1_000.0,
            12_345.678_901_234_5,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            out.clear();
            push_fixed10_str(&mut out, v);
            assert_eq!(out, format!("{v:.10}"), "edge v={v:?}");
        }
        let mut rng = 0x289E_3779_B97F_4A7Cu64;
        for i in 0..20_000u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
            let unit = (rng as f64) / (u64::MAX as f64);
            let scale = match i % 4 {
                0 => 1.0,
                1 => 100.0,
                2 => 999.9,
                _ => 2_500.0,
            };
            let v = if i % 7 == 0 {
                let k = (rng % 100_000) as f64;
                let jitter = ((rng >> 32) % 21) as f64 - 10.0;
                sign * (k + 0.5 + jitter * 1e-4) * 1e-10
            } else {
                sign * unit * scale
            };
            out.clear();
            push_fixed10_str(&mut out, v);
            assert_eq!(out, format!("{v:.10}"), "iter {i} v={v:?}");
        }
    }

    #[test]
    fn plain_single_material_glb_pack_handles_tris_quads_and_non_unit_normals() {
        // 1. Quad + n-gon cylinder exercises non-tri triangulation + 2-slot `last_weld` cache.
        let cyl = crate::primitives::make_cylinder(2.0, 5.0, 24, 1);
        let prims = pack_glb_primitives(&cyl, true, 1.0);
        assert_eq!(prims.len(), 1);
        assert!(prims[0].uvs.is_empty() && prims[0].colors.is_empty());
        assert!(!prims[0].indices.is_empty() && prims[0].indices.len() % 3 == 0);
        for &idx in &prims[0].indices {
            assert!((idx as usize) < prims[0].positions.len());
        }
        // 2. Boolean flange (all triangles, sharp hole rims) produces valid GLB bytes.
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 1);
        let hole = crate::primitives::make_cylinder(0.5, 1.0, 20, 2);
        let flange = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 3)
            .expect("flange");
        let glb = write_glb_bytes(&flange, true).expect("glb");
        assert!(glb.starts_with(b"glTF"));
    }

    #[test]
    fn glb_pack_scratch_generation_reuse_and_u16_narrowing_match_reference() {
        // 1. `extend_le_u16_from_u32` matches scalar `to_le_bytes()` across lengths 0..=33 and
        //    all byte alignment offsets 0..4 (covering NEON 8-wide chunks + scalar tails).
        for offset in 0..4usize {
            for len in 0..=33usize {
                let src: Vec<u32> = (0..len)
                    .map(|i| ((i as u32).wrapping_mul(1021) ^ 0xA55A) & 0xFFFF)
                    .collect();
                let mut got = vec![0xEEu8; offset];
                extend_le_u16_from_u32(&mut got, &src);
                let mut exp = vec![0xEEu8; offset];
                for &v in &src {
                    exp.extend_from_slice(&(v as u16).to_le_bytes());
                }
                assert_eq!(got, exp, "mismatch at offset={offset} len={len}");
            }
        }
        // 2. Repeated exports across alternating shapes exercise warm `GLB_PACK_SCRATCH`
        //    generation stamps, hash table growth, and byte-identical output.
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 1);
        let hole = crate::primitives::make_cylinder(0.4, 1.0, 20, 2);
        let flange = crate::boolean::boolean_op(&plate, &hole, crate::boolean::BoolOp::Difference, None, 3)
            .expect("flange");
        let sph = crate::primitives::make_sphere(1.0, 24, 16, 4);
        let bx = crate::primitives::make_box(1.0, 1.0, 1.0, 5);
        let g1 = write_glb_bytes(&flange, true).expect("g1");
        let _gs = write_glb_bytes(&sph, true).expect("gs");
        let _gb = write_glb_bytes(&bx, true).expect("gb");
        let g2 = write_glb_bytes(&flange, true).expect("g2");
        assert_eq!(g1, g2);
    }
}
