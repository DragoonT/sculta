//! Reuse object-space shading normals, triangulation and edges between whole-scene preview requests.

use super::{PreviewFormat, PreviewOptions, Scene, SceneError};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::render::{PreviewCommands, PreviewPart, PreviewTopology, ProjectionCache};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

struct Entry {
    // A weak reference keeps the allocation identity stable without retaining geometry.
    source: Weak<PolyMesh>,
    normals: Arc<[Vec3]>,
    topology: Option<Arc<PreviewTopology>>,
    commands: Option<Arc<PreviewCommands>>,
    projections: Option<Arc<ProjectionCache>>,
}

enum PreviewPlan<'a> {
    Direct(Vec<PreviewPart<'a>>),
    Merged(Vec<Vec3>),
}

#[derive(Default)]
pub(super) struct PreviewCache(Mutex<HashMap<usize, Entry>>);

impl std::fmt::Debug for PreviewCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewCache").finish_non_exhaustive()
    }
}

impl Scene {
    /// Render opaque parts in scene order into a shared depth buffer. Scenes
    /// needing global face connectivity still use the merged mesh.
    pub fn render_scene_preview(
        &self,
        size: usize,
        view: &str,
        options: PreviewOptions,
        format: PreviewFormat,
    ) -> Result<Vec<u8>, SceneError> {
        self.require_unperturbed_session()?;
        let render = |parts: &[PreviewPart<'_>]| {
            crate::render::render_view(parts, size, view, options, format)
                .map_err(SceneError::OpFailed)
        };
        let plan = self.preview_plan();
        if let Some(PreviewPlan::Direct(parts)) = plan {
            return render(&parts);
        }
        let mesh = self.scene_mesh_view()?;
        let mut part = PreviewPart::new(&mesh);
        if let Some(PreviewPlan::Merged(normals)) = plan {
            part.normals = Some(normals.into());
        }
        render(&[part])
    }

    fn preview_plan(&self) -> Option<PreviewPlan<'_>> {
        let first = &self.parts.values().next()?.mesh;
        if !(2..=1024).contains(&self.parts.len())
            || !self.instances.is_empty()
            || first.smooth_angle_deg.is_none()
            || self.parts.values().any(|p| {
                p.mesh.smooth_angle_deg != first.smooth_angle_deg
                    || p.mesh.weighted_normals != first.weighted_normals
            })
        {
            return None;
        }

        const MAX_BYTES: usize = if cfg!(target_arch = "wasm32") {
            2 << 20
        } else {
            8 << 20
        };
        let meshes = || self.parts.values().map(|part| part.mesh.as_ref());
        let corners: usize = meshes().flat_map(|m| &m.faces).map(|f| f.verts.len()).sum();
        if corners > MAX_BYTES / std::mem::size_of::<Vec3>() {
            return None;
        }

        // Per corner, reserve 24 bytes for the normal, up to 12 for triangle
        // indices and 16 for an edge. Each face adds 28 bytes for its normal
        // and triangle end, shared among at least three corners. The original
        // normals-only path remains available for larger and translucent scenes.
        // Leave irregular material references and potential u16 remapping
        // overflow to append_mesh. Allow one extra slot for the default.
        let vertices = meshes().map(|m| m.verts.len()).sum::<usize>();
        let direct = corners <= MAX_BYTES / 64
            && vertices <= u32::MAX as usize
            && meshes().map(|m| m.materials.len()).sum::<usize>() <= u16::MAX as usize
            && meshes().all(|m| {
                !m.faces.is_empty()
                    && m.materials
                        .iter()
                        .all(|mat| mat.color[3] >= 0.995 && mat.transmission <= 0.0001)
                    && m.faces.iter().all(|f| {
                        f.verts.len() >= 3
                            && f.colors.is_empty()
                            && (f.mat_id as usize) < m.materials.len().max(1)
                    })
            });
        // Keep the existing topology range even when the draw lists would
        // exceed the budget. An n-gon emits at most n - 2 triangles.
        let mut available = MAX_BYTES.saturating_sub(corners * 64);
        let cache_commands = direct && {
            let triangles = corners - 2 * meshes().map(|m| m.faces.len()).sum::<usize>();
            let bytes = triangles * 192;
            if bytes <= available {
                available -= bytes;
                true
            } else {
                false
            }
        };
        let cache_projections =
            direct && ProjectionCache::fits(self.parts.len(), vertices, available);
        let has_materials = cache_commands && meshes().any(|m| !m.materials.is_empty());
        let mut plan = if direct {
            PreviewPlan::Direct(Vec::with_capacity(self.parts.len()))
        } else {
            PreviewPlan::Merged(Vec::with_capacity(corners))
        };
        let cache = self.preview_cache.get_or_init(Arc::default);
        let mut next = cache.0.try_lock().ok()?;
        let mut previous = std::mem::take(&mut *next);
        // Named parts are appended in this order, without welding vertices.
        // Each corner's incident faces therefore stay entirely within its part.
        for part in self.parts.values() {
            let key = Arc::as_ptr(&part.mesh) as usize;
            let mut entry = previous
                .remove(&key)
                .filter(|entry| entry.source.as_ptr() == Arc::as_ptr(&part.mesh))
                .unwrap_or_else(|| Entry {
                    source: Arc::downgrade(&part.mesh),
                    normals: part.mesh.compute_corner_normals_flat().0.into(),
                    topology: None,
                    commands: None,
                    projections: None,
                });
            // A bare part inherits Material::default when any other part
            // supplies a material table. Its mesh identity alone misses that edit.
            if cache_commands {
                let implicit = has_materials && part.mesh.materials.is_empty();
                if entry
                    .commands
                    .as_ref()
                    .is_none_or(|c| c.implicit_material != implicit)
                {
                    entry.commands = Some(Arc::new(PreviewCommands::new(implicit)));
                }
            } else {
                entry.commands = None;
            }
            if cache_projections {
                entry.projections.get_or_insert_with(Arc::default);
            } else {
                entry.projections = None;
            }
            match &mut plan {
                PreviewPlan::Direct(parts) => {
                    let topology = entry.topology.get_or_insert_with(|| {
                        Arc::new(PreviewTopology::build(&part.mesh, entry.normals.len()))
                    });
                    parts.push(PreviewPart {
                        mesh: &part.mesh,
                        normals: Some(Arc::clone(&entry.normals)),
                        topology: Some(Arc::clone(topology)),
                        commands: entry.commands.clone(),
                        projections: entry.projections.clone(),
                    });
                }
                PreviewPlan::Merged(flat) => {
                    entry.topology = None;
                    flat.extend_from_slice(&entry.normals);
                }
            }
            next.insert(key, entry);
        }
        // The draw list owns references to the cached buffers. Release the
        // lock before rasterization so concurrent previews can reuse them.
        Some(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{instancing::Trs, mesh::Material, primitives, render};

    fn compare(scene: &Scene, view: &str) -> Vec<u8> {
        let mesh = scene.scene_mesh_view().unwrap();
        let expected = render::render_view_png_bytes(&mesh, 128, view).unwrap();
        assert_eq!(
            scene.render_preview_scene_view_bytes(128, view).unwrap(),
            expected
        );
        let options = PreviewOptions {
            transparent: true,
            hide_labels: true,
            ..PreviewOptions::default()
        };
        assert_eq!(
            scene
                .render_scene_preview(128, view, options, PreviewFormat::Png)
                .unwrap(),
            render::render_view_png_with_options(&mesh, 128, view, options).unwrap(),
        );
        #[cfg(fastlibjpeg)]
        assert_eq!(
            scene
                .render_scene_preview(128, view, PreviewOptions::default(), PreviewFormat::Jpeg)
                .unwrap(),
            render::render_view_bytes(&mesh, 128, view, PreviewFormat::Jpeg).unwrap(),
        );
        expected
    }

    #[test]
    fn local_projections_survive_reframing_and_quad_camera_swaps() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene
            .add_box("b", 1.0, 1.0, 1.0, Vec3::new(1.5, 0.0, 0.0))
            .unwrap();
        let projections = |scene: &Scene| {
            let Some(PreviewPlan::Direct(parts)) = scene.preview_plan() else {
                panic!("expected direct preview")
            };
            Arc::clone(parts[1].projections.as_ref().unwrap())
        };
        let unchanged = projections(&scene);
        assert_eq!(unchanged.populated_views(), 0);
        let original = compare(&scene, "quad");
        assert_eq!(unchanged.populated_views(), 4);
        for alias in ["f", "r", "t", "hero"] {
            compare(&scene, alias);
        }
        assert_eq!(unchanged.populated_views(), 4);
        scene.checkpoint("compact");

        // All three axis panels now need alternate isometric views.
        scene
            .add_box("a", 100.0, 10.0, 1.0, Vec3::new(5.0, 1.0, 0.0))
            .unwrap();
        assert_ne!(compare(&scene, "quad"), original);
        assert!(Arc::ptr_eq(&unchanged, &projections(&scene)));
        assert_eq!(unchanged.populated_views(), 7);
        for view in ["back", "left"] {
            compare(&scene, view);
        }
        assert_eq!(unchanged.populated_views(), 9);
        let mesh = scene.scene_mesh_view().unwrap();
        let options = PreviewOptions {
            transparent: true,
            hide_labels: true,
            ..PreviewOptions::default()
        };
        assert_eq!(
            scene
                .render_scene_preview(197, "all", options, PreviewFormat::Png)
                .unwrap(),
            render::render_view_png_with_options(&mesh, 197, "quad", options).unwrap()
        );
        scene.rollback("compact").unwrap();
        assert_eq!(compare(&scene, "quad"), original);
        assert!(Arc::ptr_eq(&unchanged, &projections(&scene)));
    }

    #[test]
    fn projection_budget_reserves_all_nine_views() {
        let bytes = 2 * 1024 + 9 * 24 * 17;
        assert!(ProjectionCache::fits(2, 17, bytes));
        assert!(!ProjectionCache::fits(2, 17, bytes - 1));
        assert!(!ProjectionCache::fits(2, 17, 1));
        assert!(!ProjectionCache::fits(2, usize::MAX, bytes));
    }

    #[test]
    fn command_reuse_survives_reindexing_but_tracks_implicit_color() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene
            .add_box("b", 1.0, 1.0, 1.0, Vec3::new(1.5, 0.0, 0.0))
            .unwrap();
        let commands = |scene: &Scene| {
            let Some(PreviewPlan::Direct(parts)) = scene.preview_plan() else {
                panic!("expected direct preview")
            };
            Arc::clone(parts[1].commands.as_ref().unwrap())
        };
        let bare = commands(&scene);
        assert!(!bare.is_ready());
        let original = compare(&scene, "iso");
        assert!(bare.is_ready());
        scene.checkpoint("bare");
        let mut cyl = primitives::make_cylinder(0.6, 1.5, 15, 3);
        scene.set_part("a", cyl.clone()).unwrap();
        compare(&scene, "quad");
        assert!(Arc::ptr_eq(&bare, &commands(&scene)));
        cyl.materials.push(Material::default());
        scene.set_part("a", cyl).unwrap();
        let implicit = commands(&scene);
        assert!(!Arc::ptr_eq(&bare, &implicit));
        compare(&scene, "iso");
        assert!(implicit.is_ready());
        scene.rollback("bare").unwrap();
        assert!(!Arc::ptr_eq(&implicit, &commands(&scene)));
        assert_eq!(compare(&scene, "iso"), original);
    }

    #[test]
    fn commands_yield_to_topology_at_the_cache_limit() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene.add_box("b", 1.0, 1.0, 1.0, Vec3::X).unwrap();
        scene.render_preview_scene_bytes(64).unwrap();
        let count = if cfg!(target_arch = "wasm32") { 1 } else { 4 };
        for i in 0..count {
            let mut part = primitives::make_sphere(0.5, 96, 48, 3);
            part.translate(Vec3::new(2.0 + i as f64, 0.0, 0.0));
            scene.set_part(format!("s{i}"), part).unwrap();
        }
        let Some(PreviewPlan::Direct(parts)) = scene.preview_plan() else {
            panic!("expected direct preview within topology budget")
        };
        assert!(parts
            .iter()
            .all(|p| p.commands.is_none() && p.topology.is_some()));
        let mesh = scene.scene_mesh_view().unwrap();
        assert_eq!(
            scene.render_preview_scene_view_bytes(64, "iso").unwrap(),
            render::render_view_png_bytes(&mesh, 64, "iso").unwrap()
        );
        for i in 0..count {
            scene.remove_part(&format!("s{i}")).unwrap();
        }
        let Some(PreviewPlan::Direct(parts)) = scene.preview_plan() else {
            panic!("expected direct preview after removing spheres")
        };
        assert!(parts.iter().all(|p| p.commands.is_some()));
    }

    #[test]
    fn direct_preview_preserves_implicit_material_and_shared_depth() {
        for (bare, painted) in [("a", "z"), ("z", "a")] {
            let mut scene = Scene::new();
            scene.add_box(bare, 1.5, 1.5, 1.5, Vec3::ZERO).unwrap();
            let mut cap = primitives::make_cylinder(0.65, 2.5, 17, 1);
            cap.translate(Vec3::new(0.5, -0.3, 0.0));
            cap.materials.push(Material {
                color: [0.25, 0.6, 0.4, 1.0],
                emissive: [0.1, 0.3, 0.0],
                double_sided: true,
                ..Material::default()
            });
            scene.set_part(painted, cap).unwrap();
            let Some(PreviewPlan::Direct(first)) = scene.preview_plan() else {
                panic!("mixed opaque materials should render directly")
            };
            for view in ["iso", "quad", "front", "back", "right", "left", "top"] {
                compare(&scene, view);
            }
            let Some(PreviewPlan::Direct(second)) = scene.preview_plan() else {
                panic!("expected reusable geometry")
            };
            for (a, b) in first.iter().zip(&second) {
                assert!(Arc::ptr_eq(
                    a.normals.as_ref().unwrap(),
                    b.normals.as_ref().unwrap()
                ));
                assert!(Arc::ptr_eq(
                    a.topology.as_ref().unwrap(),
                    b.topology.as_ref().unwrap()
                ));
            }
        }
    }

    #[test]
    fn direct_preview_respects_strict_scene_history() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene.add_box("b", 1.0, 1.0, 1.0, Vec3::X).unwrap();
        assert!(matches!(scene.preview_plan(), Some(PreviewPlan::Direct(_))));
        scene.boolean_approximate = true;
        scene.strict_manifold = true;
        assert!(matches!(
            scene.render_preview_scene_bytes(128),
            Err(SceneError::InvariantViolation { .. })
        ));
    }

    #[test]
    fn opaque_parts_rebase_edges_and_triangle_ranges_across_edits() {
        let mut scene = Scene::new();
        let mut cap = primitives::make_cylinder(0.5, 1.2, 11, 1);
        cap.translate(Vec3::new(2.0, 0.0, 0.0));
        scene.set_part("b", cap).unwrap();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene.checkpoint("box");
        let check = |scene: &Scene| {
            let Some(PreviewPlan::Direct(parts)) = scene.preview_plan() else {
                panic!("expected a direct preview")
            };
            for (part, cached) in parts.iter().zip(scene.parts.values()) {
                assert!(std::ptr::eq(part.mesh, cached.mesh.as_ref()));
                assert!(part.topology.is_some());
            }
            compare(scene, "quad")
        };
        let original = check(&scene);
        scene
            .set_part("a", primitives::make_sphere(0.8, 13, 7, 2))
            .unwrap();
        assert_ne!(check(&scene), original);
        scene.remove_part("a").unwrap();
        scene.add_box("c", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        check(&scene);
        scene.rollback("box").unwrap();
        assert_eq!(check(&scene), original);
    }

    #[test]
    fn transparency_and_vertex_colors_disable_edge_reuse_until_rollback() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        scene
            .add_box("b", 1.0, 1.0, 1.0, Vec3::new(1.5, 0.0, 0.0))
            .unwrap();
        scene.checkpoint("opaque");
        let has_topology =
            |scene: &Scene| matches!(scene.preview_plan(), Some(PreviewPlan::Direct(_)));
        assert!(has_topology(&scene));
        let original = compare(&scene, "iso");
        for mode in 0..3 {
            let mut part = primitives::make_box(1.0, 1.0, 1.0, 2);
            match mode {
                0 => part.materials.push(Material {
                    transmission: 0.85,
                    ..Material::default()
                }),
                1 => part.materials.push(Material {
                    color: [0.3, 0.5, 0.2, 0.5],
                    ..Material::default()
                }),
                _ => part.faces[0].colors = vec![[0.4, 0.2, 0.8, 0.25]; 4],
            }
            scene.set_part("a", part).unwrap();
            assert!(!has_topology(&scene));
            compare(&scene, "iso");
        }
        scene.rollback("opaque").unwrap();
        assert!(has_topology(&scene));
        assert_eq!(compare(&scene, "iso"), original);
    }

    #[test]
    fn edits_and_rollback_preserve_scene_shading() {
        let mut scene = Scene::new();
        let mut sphere = primitives::make_sphere(1.0, 15, 9, 1);
        sphere.materials.push(Material {
            color: [0.2, 0.5, 0.8, 0.45],
            ..Material::default()
        });
        let n = sphere.faces[0].verts.len();
        sphere.faces[0].colors = vec![[1.0, 0.5, 0.2, 0.7]; n];
        scene.set_part("sphere", sphere).unwrap();
        scene
            .add_box("box", 1.0, 1.0, 1.0, Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        scene.checkpoint("orig");
        let original = compare(&scene, "quad");
        let id = Arc::as_ptr(scene.get_part("sphere").unwrap()) as usize;
        let cache = Arc::clone(scene.preview_cache.get().unwrap());
        let normals = cache.0.lock().unwrap()[&id].normals.as_ptr();

        // A different number of preceding faces changes the sphere's corner offsets.
        scene
            .set_part("box", primitives::make_cylinder(0.75, 2.5, 12, 4))
            .unwrap();
        assert_ne!(compare(&scene, "quad"), original);
        {
            let entries = cache.0.lock().unwrap();
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[&id].normals.as_ptr(), normals);
            // A concurrent render can proceed while the cache is busy.
            compare(&scene, "iso");
        }
        scene.rollback("orig").unwrap();
        assert_eq!(compare(&scene, "quad"), original);
        scene.remove_part("box").unwrap();
        compare(&scene, "top");
    }

    #[test]
    fn mixed_smoothing_and_transformed_instances_use_merged_normals() {
        let mut scene = Scene::new();
        scene.add_box("a", 1.0, 1.0, 1.0, Vec3::ZERO).unwrap();
        let mut sphere = primitives::make_sphere(0.8, 12, 6, 3);
        sphere.weighted_normals = !scene.get_part("a").unwrap().weighted_normals;
        scene.set_part("b", sphere).unwrap();
        compare(&scene, "front");
        assert!(scene.preview_cache.get().is_none());
        scene.remove_part("b").unwrap();
        scene
            .add_instances(
                "copies",
                primitives::make_box(1.0, 1.0, 1.0, 4),
                vec![Trs {
                    translation: [1.0, 0.5, 0.0],
                    scale: [-2.0, 1.0, 1.0],
                    ..Trs::IDENTITY
                }],
                None,
            )
            .unwrap();
        compare(&scene, "iso");
        assert!(scene.preview_cache.get().is_none());
    }
}
