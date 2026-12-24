//! Cache model-to-camera coordinates, before the scene-wide fit to pixels.

use super::{OrthoCam, PreviewPart};
use crate::math::{Aabb, Vec3};
use std::sync::OnceLock;

const VIEWS: usize = 9;
const PART_BYTES: usize = 1024;
const VERTEX_BYTES: usize = VIEWS * std::mem::size_of::<Vec3>();

#[derive(Default)]
pub(crate) struct ProjectionCache {
    world: OnceLock<Aabb>,
    views: [OnceLock<Projection>; VIEWS],
}

struct Projection {
    bounds: Aabb,
    coordinates: Vec<Vec3>,
}

const _: () = assert!(std::mem::size_of::<ProjectionCache>() <= PART_BYTES);

impl ProjectionCache {
    // Reserve space for every orientation, even though they are filled lazily.
    pub(crate) fn fits(parts: usize, vertices: usize, available: usize) -> bool {
        let overhead = parts * PART_BYTES;
        available >= overhead && vertices <= (available - overhead) / VERTEX_BYTES
    }

    #[cfg(test)]
    pub(crate) fn populated_views(&self) -> usize {
        self.views
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }
}

pub(super) fn world_extents(parts: &[PreviewPart<'_>]) -> Vec3 {
    let mut bounds = Aabb::empty();
    for part in parts {
        if let Some(cache) = &part.projections {
            let local = cache.world.get_or_init(|| part.mesh.aabb());
            bounds.include(local.min);
            bounds.include(local.max);
        } else {
            for &vertex in &part.mesh.verts {
                bounds.include(vertex);
            }
        }
    }
    bounds.size()
}

// Quad panels can swap orientation after an edit. A slot identifies the
// named camera, independent of the panel number, image size and label visibility.
fn slot(label: &str) -> Option<usize> {
    match label {
        "F" | "FRONT" => Some(0),
        "R" | "RIGHT" => Some(1),
        "T" | "TOP" => Some(2),
        "ISO" => Some(3),
        "BACK" => Some(4),
        "LEFT" => Some(5),
        "ISO-B" => Some(6),
        "ISO-L" => Some(7),
        "ISO-F" => Some(8),
        _ => None,
    }
}

pub(super) fn collect<'a>(
    parts: &'a [PreviewPart<'_>],
    label: &str,
    cam: &OrthoCam,
    slices: &mut Vec<&'a [Vec3]>,
) -> Option<Aabb> {
    slices.clear();
    let index = slot(label)?;
    let mut bounds = Aabb::empty();
    for part in parts {
        let cache = part.projections.as_ref()?;
        let view = cache.views[index].get_or_init(|| {
            let mut local = Aabb::empty();
            let mut coordinates = Vec::with_capacity(part.mesh.verts.len());
            for &p in &part.mesh.verts {
                let q = Vec3::new(p.dot(cam.right), p.dot(cam.up), p.dot(cam.fwd));
                local.include(q);
                coordinates.push(q);
            }
            Projection {
                bounds: local,
                coordinates,
            }
        });
        bounds.include(view.bounds.min);
        bounds.include(view.bounds.max);
        slices.push(&view.coordinates);
    }
    Some(bounds)
}
