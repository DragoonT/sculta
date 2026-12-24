//! Cache-aligned 4-wide SoA AABB Bounding Volume Hierarchy (`Bvh4` / `BvhNode4`).
//!
//! Each [`BvhNode4`] packs 4 child AABBs in `[f32; 4]` Structure-of-Arrays layout (`128 B` = two
//! 64-byte cache lines) with IEEE-754 outward rounding (`min` rounded toward `-inf`, `max` toward
//! `+inf`). All 4 children are tested simultaneously in 128-bit [`F32x4`] registers (`aarch64`
//! NEON, `wasm32` `simd128`, `x86_64` SSE2, or scalar fallback) while leaf geometry continues to
//! evaluate in full `f64` precision.

use crate::math::{Aabb, Vec3};
use crate::simd::{F32x4, Mask32x4};
use smallvec::SmallVec;

/// Sentinel child index marking an unused lane in [`BvhNode4`].
pub const EMPTY_CHILD: u32 = u32::MAX;

/// Maximum leaf size stored inline in a parent [`BvhNode4`] lane.
const MAX_LEAF_SIZE: usize = 4;

/// Safe coordinate magnitude for `f32` squared-distance and slab arithmetic (`(2e18)^2 * 3 < f32::MAX`).
const F32_DIST_SAFE_LIMIT: f64 = 1.0e18;

/// 128-byte (2-cache-line) 4-wide Structure-of-Arrays BVH node.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BvhNode4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    /// For lane `k`:
    /// - `count[k] > 0`: leaf slice `indices[child[k] .. child[k] + count[k]]`.
    /// - `count[k] == 0 && child[k] != EMPTY_CHILD`: internal child node `nodes[child[k]]`.
    /// - `count[k] == 0 && child[k] == EMPTY_CHILD`: empty lane.
    pub child: [u32; 4],
    pub count: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<BvhNode4>() == 128);

impl BvhNode4 {
    pub const EMPTY: Self = Self {
        min_x: [f32::INFINITY; 4],
        max_x: [f32::NEG_INFINITY; 4],
        min_y: [f32::INFINITY; 4],
        max_y: [f32::NEG_INFINITY; 4],
        min_z: [f32::INFINITY; 4],
        max_z: [f32::NEG_INFINITY; 4],
        child: [EMPTY_CHILD; 4],
        count: [0; 4],
    };

    #[inline]
    fn set_bounds(&mut self, lane: usize, bb: &Aabb) {
        self.min_x[lane] = f64_to_f32_down(bb.min.x);
        self.max_x[lane] = f64_to_f32_up(bb.max.x);
        self.min_y[lane] = f64_to_f32_down(bb.min.y);
        self.max_y[lane] = f64_to_f32_up(bb.max.y);
        self.min_z[lane] = f64_to_f32_down(bb.min.z);
        self.max_z[lane] = f64_to_f32_up(bb.max.z);
    }
}

/// Round toward negative infinity, preserving exactly representable values.
#[inline]
pub fn f64_to_f32_down(v: f64) -> f32 {
    -f64_to_f32_up(-v)
}

/// Round toward positive infinity, preserving exactly representable values.
#[inline]
pub fn f64_to_f32_up(v: f64) -> f32 {
    let f = v as f32;
    let bits = f.to_bits();
    // Only use the adjacent value when the cast undershot. That rules out NaN,
    // +infinity and -0 (a negative input rounded to -0 already rounded up).
    // This also handles -infinity from overflow and +0 from underflow.
    let next = if f.is_sign_negative() {
        bits.wrapping_sub(1)
    } else {
        bits.wrapping_add(1)
    };
    f32::from_bits(if (f as f64) < v { next } else { bits })
}

/// Return the IEEE-754 `f32` bit pattern of the least float strictly greater than `x`
/// for finite values; preserves `±inf` and `NaN` unchanged, and maps `±0.0` to `0x0000_0001`.
#[inline(always)]
fn f32_next_up_bits(bits: u32) -> u32 {
    let abs = bits & 0x7fff_ffff;
    if abs == 0 {
        1
    } else if abs >= 0x7f80_0000 {
        bits
    } else if (bits as i32) < 0 {
        bits - 1
    } else {
        bits + 1
    }
}

/// Conservatively round `x + eps_up` toward `+inf` in `f32` for non-negative `eps_up`.
/// Adding 1 ULP after round-to-nearest ensures the result is `>= x + eps` in exact arithmetic
/// whenever `eps_up >= eps`, while keeping `EMPTY` lanes (`-inf`) untouched.
#[inline(always)]
fn f32_pad_up(x: f32, eps_up: f32) -> f32 {
    if eps_up == 0.0 {
        x
    } else {
        f32::from_bits(f32_next_up_bits((x + eps_up).to_bits()))
    }
}

/// Conservatively round `x - eps_up` toward `-inf` in `f32` for non-negative `eps_up`.
#[inline(always)]
fn f32_pad_down(x: f32, eps_up: f32) -> f32 {
    -f32_pad_up(-x, eps_up)
}

#[derive(Clone, Copy)]
struct BuildItem {
    k: [u64; 3],
    idx: u32,
}

#[inline]
fn coords_fit_f32(v: Vec3) -> bool {
    v.x.abs() <= F32_DIST_SAFE_LIMIT
        && v.y.abs() <= F32_DIST_SAFE_LIMIT
        && v.z.abs() <= F32_DIST_SAFE_LIMIT
}

#[inline]
fn aabb_fits_f32(bb: &Aabb) -> bool {
    bb.is_valid() && coords_fit_f32(bb.min) && coords_fit_f32(bb.max)
}

/// Each internal level quarters the primitive count (rounding up). With u32
/// indices there are at most 16 levels, each leaving up to three siblings
/// pending in depth-first order. The initial entry is the root at index 0.
struct NodeStack {
    nodes: [u32; 48],
    len: usize,
}

impl NodeStack {
    #[inline]
    fn root() -> Self {
        Self { nodes: [0; 48], len: 1 }
    }

    #[inline]
    fn push(&mut self, node: u32) {
        self.nodes[self.len] = node;
        self.len += 1;
    }

    // With no leaves, check for empty children only in selected lanes.
    // Push in ascending lane order to preserve depth-first visit order.
    #[inline]
    fn push_internal_children(&mut self, node: &BvhNode4, mask: u8) -> bool {
        if node.count != [0; 4] {
            return false;
        }
        for (lane, &child) in node.child.iter().enumerate() {
            if mask & (1 << lane) != 0 && child != EMPTY_CHILD {
                self.push(child);
            }
        }
        true
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        self.len = self.len.checked_sub(1)?;
        Some(self.nodes[self.len])
    }
}

/// Flat 4-wide SoA Bounding Volume Hierarchy over indexed primitives.
#[derive(Clone, Debug)]
pub struct Bvh4 {
    pub nodes: Vec<BvhNode4>,
    pub indices: Vec<u32>,
    pub root_aabb: Aabb,
    f32_dist_safe: bool,
}

/// Order-preserving bijection from IEEE-754 `f32` (`f32::total_cmp`) to unsigned `u32`.
#[inline(always)]
fn f32_to_ord_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    let mask = (((bits as i32) >> 31) as u32) | 0x8000_0000;
    bits ^ mask
}

#[inline(always)]
fn ord_u32_to_f32(k: u32) -> f32 {
    let mask = (((!k) as i32) >> 31) as u32 | 0x8000_0000;
    f32::from_bits(k ^ mask)
}

#[derive(Clone, Copy)]
#[repr(C)]
struct BuildItem32 {
    k: [u32; 3],
    idx: u32,
}

const MAX_POOLED_BUILD_ITEMS: usize = 16_384;
const MAX_POOLED_BUILD_ITEMS32: usize = 32_768;

thread_local! {
    static BUILD_ITEMS_POOL: std::cell::RefCell<Vec<BuildItem>> = const { std::cell::RefCell::new(Vec::new()) };
    static BUILD_ITEMS32_POOL: std::cell::RefCell<Vec<BuildItem32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn take_build_items(cap: usize) -> Vec<BuildItem> {
    let mut v = BUILD_ITEMS_POOL.with(|cell| cell.take());
    v.clear();
    if v.capacity() < cap {
        v.reserve(cap - v.len());
    }
    v
}

#[inline]
fn put_build_items(mut v: Vec<BuildItem>) {
    if v.capacity() <= MAX_POOLED_BUILD_ITEMS {
        v.clear();
        BUILD_ITEMS_POOL.with(|cell| {
            *cell.borrow_mut() = v;
        });
    }
}

#[inline]
fn take_build_items32(cap: usize) -> Vec<BuildItem32> {
    let mut v = BUILD_ITEMS32_POOL.with(|cell| cell.take());
    v.clear();
    if v.capacity() < cap {
        v.reserve(cap - v.len());
    }
    v
}

#[inline]
fn put_build_items32(mut v: Vec<BuildItem32>) {
    if v.capacity() <= MAX_POOLED_BUILD_ITEMS32 {
        v.clear();
        BUILD_ITEMS32_POOL.with(|cell| {
            *cell.borrow_mut() = v;
        });
    }
}

#[inline(always)]
fn centroid_fits_f32(c: Vec3) -> bool {
    c.x.abs().max(c.y.abs()).max(c.z.abs()) <= 1e30
}

/// Order-preserving bijection from IEEE-754 `f64` (`f64::total_cmp`) to unsigned `u64`.
#[inline(always)]
fn f64_to_ord_u64(v: f64) -> u64 {
    let bits = v.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

#[inline(always)]
fn ord_u64_to_f64(k: u64) -> f64 {
    let mask = (((!k) as i64) >> 63) as u64 | (1u64 << 63);
    f64::from_bits(k ^ mask)
}

/// Pre-split root partition state for overlapping two [`Bvh4`] builds across the 4-thread CSG pool.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct BvhSplitPrep {
    items: Vec<BuildItem>,
    mid: usize,
}

impl Bvh4 {
    /// Construct an empty [`Bvh4`].
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            indices: Vec::new(),
            root_aabb: Aabb::empty(),
            f32_dist_safe: true,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Override `root_aabb` (used by partial classification BVHs whose root box spans the full solid).
    pub fn with_root_aabb(mut self, full_bounds: Aabb) -> Self {
        if !self.nodes.is_empty() {
            self.f32_dist_safe = self.f32_dist_safe && aabb_fits_f32(&full_bounds);
            self.root_aabb = full_bounds;
        }
        self
    }

    /// Build a 4-wide [`Bvh4`] over `len` primitives using `aabb_of(i)` and `center_key_of(i)`
    /// (which may be any positive scalar multiple of the centroid, e.g. `v0 + v1 + v2` or `min + max`).
    pub fn build(
        len: usize,
        aabb_of: impl Fn(usize) -> Aabb,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Self {
        if len == 0 {
            return Self::empty();
        }
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(len / 8 + 2);
        let (indices, root_aabb) = if len <= MAX_LEAF_SIZE {
            let indices: Vec<u32> = (0..len as u32).collect();
            let mut node = BvhNode4::EMPTY;
            let mut union_bb = Aabb::empty();
            for lane in 0..len {
                node.child[lane] = lane as u32;
                node.count[lane] = 1;
                let bb = aabb_of(lane);
                node.set_bounds(lane, &bb);
                union_bb.min = union_bb.min.min(bb.min);
                union_bb.max = union_bb.max.max(bb.max);
            }
            nodes.push(node);
            (indices, union_bb)
        } else {
            // Keep all three order-preserving `u64` center keys inline with `idx` so every
            // recursive min/max scan and `select_nth_unstable_by` partition streams sequentially
            // without indirect gathers or a separate scratch allocation.
            let mut items = take_build_items(len);
            for i in 0..len {
                let c = center_key_of(i);
                items.push(BuildItem {
                    k: [f64_to_ord_u64(c.x), f64_to_ord_u64(c.y), f64_to_ord_u64(c.z)],
                    idx: i as u32,
                });
            }
            let (_, root_aabb) = Self::build_rec(&mut nodes, &mut items, 0, &aabb_of);
            let indices: Vec<u32> = items.iter().map(|it| it.idx).collect();
            put_build_items(items);
            (indices, root_aabb)
        };
        let f32_dist_safe = aabb_fits_f32(&root_aabb);
        Self {
            nodes,
            indices,
            root_aabb,
            f32_dist_safe,
        }
    }

    /// Build a [`Bvh4`] using compact 16-byte `f32` centroid keys for order-independent spatial
    /// queries (such as self-intersection detection), falling back to exact `f64` keys when any
    /// centroid exceeds `1e30` or is non-finite.
    pub(crate) fn build_f32(
        len: usize,
        aabb_of: impl Fn(usize) -> Aabb,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Self {
        if len <= MAX_LEAF_SIZE {
            return Self::build(len, aabb_of, center_key_of);
        }
        let mut items32 = take_build_items32(len);
        for i in 0..len {
            let c = center_key_of(i);
            if !centroid_fits_f32(c) {
                put_build_items32(items32);
                return Self::build(len, aabb_of, center_key_of);
            }
            items32.push(BuildItem32 {
                k: [
                    f32_to_ord_u32(c.x as f32),
                    f32_to_ord_u32(c.y as f32),
                    f32_to_ord_u32(c.z as f32),
                ],
                idx: i as u32,
            });
        }
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(len / 8 + 2);
        let (_, root_aabb) = Self::build_rec32(&mut nodes, &mut items32, 0, &aabb_of);
        let indices: Vec<u32> = items32.iter().map(|it| it.idx).collect();
        put_build_items32(items32);
        let f32_dist_safe = aabb_fits_f32(&root_aabb);
        Self {
            nodes,
            indices,
            root_aabb,
            f32_dist_safe,
        }
    }

    #[inline]
    fn item32_bounds(items: &[BuildItem32]) -> ([u32; 3], [u32; 3]) {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vgetq_lane_u32, vld1q_u32, vmaxq_u32, vminq_u32};
            // `BuildItem32` is `#[repr(C)]` with 4 contiguous `u32` lanes (`[k0, k1, k2, idx]`),
            // so one 128-bit NEON load + `vminq_u32`/`vmaxq_u32` tracks all 3 axes at once.
            let load = |it: &BuildItem32| {
                let ptr = (it as *const BuildItem32).cast::<u32>();
                // SAFETY: `BuildItem32` is `#[repr(C)]` (`4 * u32`) and baseline aarch64 has NEON.
                unsafe { vld1q_u32(ptr) }
            };
            let v0 = load(&items[0]);
            let mut vmin0 = v0;
            let mut vmax0 = v0;
            let rest = &items[1..];
            let mut chunks = rest.chunks_exact(2);
            let mut vmin1 = v0;
            let mut vmax1 = v0;
            for pair in chunks.by_ref() {
                let va = load(&pair[0]);
                let vb = load(&pair[1]);
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmin0 = unsafe { vminq_u32(vmin0, va) };
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmax0 = unsafe { vmaxq_u32(vmax0, va) };
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmin1 = unsafe { vminq_u32(vmin1, vb) };
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmax1 = unsafe { vmaxq_u32(vmax1, vb) };
            }
            // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
            let mut vmin = unsafe { vminq_u32(vmin0, vmin1) };
            // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
            let mut vmax = unsafe { vmaxq_u32(vmax0, vmax1) };
            for it in chunks.remainder() {
                let v = load(it);
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmin = unsafe { vminq_u32(vmin, v) };
                // SAFETY: baseline aarch64 NEON unsigned 32-bit lane min/max.
                vmax = unsafe { vmaxq_u32(vmax, v) };
            }
            let mins = [
                // SAFETY: lane 0 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<0>(vmin) },
                // SAFETY: lane 1 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<1>(vmin) },
                // SAFETY: lane 2 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<2>(vmin) },
            ];
            let maxs = [
                // SAFETY: lane 0 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<0>(vmax) },
                // SAFETY: lane 1 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<1>(vmax) },
                // SAFETY: lane 2 is a valid index for `uint32x4_t`.
                unsafe { vgetq_lane_u32::<2>(vmax) },
            ];
            (mins, maxs)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let first = items[0].k;
            let (mut min_x, mut max_x) = (first[0], first[0]);
            let (mut min_y, mut max_y) = (first[1], first[1]);
            let (mut min_z, mut max_z) = (first[2], first[2]);
            for it in &items[1..] {
                min_x = min_x.min(it.k[0]);
                max_x = max_x.max(it.k[0]);
                min_y = min_y.min(it.k[1]);
                max_y = max_y.max(it.k[1]);
                min_z = min_z.min(it.k[2]);
                max_z = max_z.max(it.k[2]);
            }
            ([min_x, min_y, min_z], [max_x, max_y, max_z])
        }
    }

    fn partition_2way32(items: &mut [BuildItem32]) -> usize {
        let ([min_x, min_y, min_z], [max_x, max_y, max_z]) = Self::item32_bounds(items);
        let ex = ord_u32_to_f32(max_x) - ord_u32_to_f32(min_x);
        let ey = ord_u32_to_f32(max_y) - ord_u32_to_f32(min_y);
        let ez = ord_u32_to_f32(max_z) - ord_u32_to_f32(min_z);
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        #[inline]
        fn select_axis32<const AXIS: usize>(items: &mut [BuildItem32], mid: usize) {
            #[inline(always)]
            fn key<const AXIS: usize>(it: &BuildItem32) -> u64 {
                (u64::from(it.k[AXIS]) << 32) | u64::from(it.idx)
            }
            macro_rules! cswap {
                ($s:expr, $a:expr, $b:expr) => {
                    if key::<AXIS>(&$s[$b]) < key::<AXIS>(&$s[$a]) {
                        $s.swap($a, $b);
                    }
                };
            }
            let mut slice = items;
            let mut target = mid;
            loop {
                match slice.len() {
                    0 | 1 => return,
                    2 => {
                        cswap!(slice, 0, 1);
                        return;
                    }
                    3 => {
                        cswap!(slice, 0, 1);
                        if key::<AXIS>(&slice[2]) < key::<AXIS>(&slice[1]) {
                            slice.swap(1, 2);
                            cswap!(slice, 0, 1);
                        }
                        return;
                    }
                    4 => {
                        cswap!(slice, 0, 1);
                        cswap!(slice, 2, 3);
                        cswap!(slice, 0, 2);
                        cswap!(slice, 1, 3);
                        cswap!(slice, 1, 2);
                        return;
                    }
                    5 if target == 2 => {
                        // Exact 8-comparator partition network at mid = 2 (verified over all 2^5 0-1 inputs).
                        cswap!(slice, 0, 1);
                        cswap!(slice, 3, 4);
                        cswap!(slice, 2, 4);
                        cswap!(slice, 2, 3);
                        cswap!(slice, 1, 4);
                        cswap!(slice, 0, 3);
                        cswap!(slice, 1, 3);
                        cswap!(slice, 1, 2);
                        return;
                    }
                    6 if target == 3 => {
                        // Exact 11-comparator partition network at mid = 3 (verified over all 2^6 0-1 inputs).
                        cswap!(slice, 1, 2);
                        cswap!(slice, 4, 5);
                        cswap!(slice, 0, 2);
                        cswap!(slice, 3, 5);
                        cswap!(slice, 0, 1);
                        cswap!(slice, 3, 4);
                        cswap!(slice, 2, 5);
                        cswap!(slice, 0, 3);
                        cswap!(slice, 1, 4);
                        cswap!(slice, 2, 4);
                        cswap!(slice, 2, 3);
                        return;
                    }
                    7 if target == 3 => {
                        // Exact 14-comparator partition network at mid = 3 (verified over all 2^7 0-1 inputs).
                        cswap!(slice, 1, 2);
                        cswap!(slice, 3, 4);
                        cswap!(slice, 5, 6);
                        cswap!(slice, 0, 2);
                        cswap!(slice, 3, 5);
                        cswap!(slice, 4, 6);
                        cswap!(slice, 0, 1);
                        cswap!(slice, 4, 5);
                        cswap!(slice, 2, 6);
                        cswap!(slice, 0, 4);
                        cswap!(slice, 1, 5);
                        cswap!(slice, 1, 3);
                        cswap!(slice, 2, 4);
                        cswap!(slice, 2, 3);
                        return;
                    }
                    8 if target == 4 => {
                        // Exact 17-comparator partition network at mid = 4 (verified over all 2^8 0-1 inputs).
                        cswap!(slice, 0, 1);
                        cswap!(slice, 2, 3);
                        cswap!(slice, 4, 5);
                        cswap!(slice, 6, 7);
                        cswap!(slice, 0, 2);
                        cswap!(slice, 1, 3);
                        cswap!(slice, 4, 6);
                        cswap!(slice, 5, 7);
                        cswap!(slice, 1, 2);
                        cswap!(slice, 5, 6);
                        cswap!(slice, 0, 4);
                        cswap!(slice, 3, 7);
                        cswap!(slice, 1, 5);
                        cswap!(slice, 2, 6);
                        cswap!(slice, 2, 4);
                        cswap!(slice, 3, 5);
                        cswap!(slice, 3, 4);
                        return;
                    }
                    n if n <= 64 => {
                        // Inline median-of-3 Lomuto partition on strict-total-order `u64` key
                        // (16-byte `BuildItem32` moves cheaply without `select_nth` setup overhead).
                        let last = n - 1;
                        let m = n >> 1;
                        cswap!(slice, 0, m);
                        cswap!(slice, m, last);
                        cswap!(slice, 0, m);
                        let pivot = key::<AXIS>(&slice[m]);
                        slice.swap(m, last);
                        let mut i = 0usize;
                        for j in 0..last {
                            if key::<AXIS>(&slice[j]) < pivot {
                                slice.swap(i, j);
                                i += 1;
                            }
                        }
                        slice.swap(i, last);
                        if target < i {
                            slice = &mut slice[..i];
                        } else if target > i {
                            slice = &mut slice[i + 1..];
                            target -= i + 1;
                        } else {
                            return;
                        }
                    }
                    _ => {
                        slice.select_nth_unstable_by_key(target, key::<AXIS>);
                        return;
                    }
                }
            }
        }
        match axis {
            0 => select_axis32::<0>(items, mid),
            1 => select_axis32::<1>(items, mid),
            _ => select_axis32::<2>(items, mid),
        }
        mid
    }

    fn range_aabb32(items: &[BuildItem32], aabb_of: &impl Fn(usize) -> Aabb) -> Aabb {
        let mut bb = Aabb::empty();
        for it in items {
            let tbb = aabb_of(it.idx as usize);
            bb.min = bb.min.min(tbb.min);
            bb.max = bb.max.max(tbb.max);
        }
        bb
    }

    fn build_rec32(
        nodes: &mut Vec<BvhNode4>,
        items: &mut [BuildItem32],
        base: usize,
        aabb_of: &impl Fn(usize) -> Aabb,
    ) -> (u32, Aabb) {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode4::EMPTY);

        let count = items.len();
        let mid = Self::partition_2way32(items);
        let lm = Self::partition_2way32(&mut items[..mid]);
        let rm = mid + Self::partition_2way32(&mut items[mid..]);
        let ends = [lm, mid, rm, count];

        let mut node = BvhNode4::EMPTY;
        let mut union_bb = Aabb::empty();
        let mut lo = 0;
        for (lane, &hi) in ends.iter().enumerate() {
            let len = hi - lo;
            let child_bb = if len <= MAX_LEAF_SIZE {
                node.child[lane] = (base + lo) as u32;
                node.count[lane] = len as u32;
                Self::range_aabb32(&items[lo..hi], aabb_of)
            } else {
                let (c_idx, c_bb) =
                    Self::build_rec32(nodes, &mut items[lo..hi], base + lo, aabb_of);
                node.child[lane] = c_idx;
                node.count[lane] = 0;
                c_bb
            };
            lo = hi;
            node.set_bounds(lane, &child_bb);
            union_bb.min = union_bb.min.min(child_bb.min);
            union_bb.max = union_bb.max.max(child_bb.max);
        }

        nodes[node_idx as usize] = node;
        (node_idx, union_bb)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_root_lane32(
        items: &mut [BuildItem32],
        base: usize,
        reserve_root: bool,
        cap_hint: usize,
        aabb_of: &(impl Fn(usize) -> Aabb + Sync),
    ) -> (Vec<BvhNode4>, (u32, u32, Aabb)) {
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(cap_hint);
        if reserve_root {
            nodes.push(BvhNode4::EMPTY);
        }
        let len = items.len();
        let lane = if len <= MAX_LEAF_SIZE {
            (base as u32, len as u32, Self::range_aabb32(items, aabb_of))
        } else {
            let (c_idx, c_bb) = Self::build_rec32(&mut nodes, items, base, aabb_of);
            (c_idx, 0, c_bb)
        };
        (nodes, lane)
    }

    fn partition_2way(items: &mut [BuildItem]) -> usize {
        let first = items[0].k;
        let (mut min_x0, mut max_x0) = (first[0], first[0]);
        let (mut min_y0, mut max_y0) = (first[1], first[1]);
        let (mut min_z0, mut max_z0) = (first[2], first[2]);
        let (mut min_x1, mut max_x1) = (first[0], first[0]);
        let (mut min_y1, mut max_y1) = (first[1], first[1]);
        let (mut min_z1, mut max_z1) = (first[2], first[2]);
        let mut chunks = items[1..].chunks_exact(2);
        for pair in &mut chunks {
            let a = pair[0].k;
            let b = pair[1].k;
            min_x0 = min_x0.min(a[0]);
            max_x0 = max_x0.max(a[0]);
            min_y0 = min_y0.min(a[1]);
            max_y0 = max_y0.max(a[1]);
            min_z0 = min_z0.min(a[2]);
            max_z0 = max_z0.max(a[2]);
            min_x1 = min_x1.min(b[0]);
            max_x1 = max_x1.max(b[0]);
            min_y1 = min_y1.min(b[1]);
            max_y1 = max_y1.max(b[1]);
            min_z1 = min_z1.min(b[2]);
            max_z1 = max_z1.max(b[2]);
        }
        let mut min_x = min_x0.min(min_x1);
        let mut max_x = max_x0.max(max_x1);
        let mut min_y = min_y0.min(min_y1);
        let mut max_y = max_y0.max(max_y1);
        let mut min_z = min_z0.min(min_z1);
        let mut max_z = max_z0.max(max_z1);
        if let Some(it) = chunks.remainder().first() {
            min_x = min_x.min(it.k[0]);
            max_x = max_x.max(it.k[0]);
            min_y = min_y.min(it.k[1]);
            max_y = max_y.max(it.k[1]);
            min_z = min_z.min(it.k[2]);
            max_z = max_z.max(it.k[2]);
        }
        let ex = ord_u64_to_f64(max_x) - ord_u64_to_f64(min_x);
        let ey = ord_u64_to_f64(max_y) - ord_u64_to_f64(min_y);
        let ez = ord_u64_to_f64(max_z) - ord_u64_to_f64(min_z);
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        #[inline]
        fn select_axis<const AXIS: usize>(items: &mut [BuildItem], mid: usize) {
            #[inline(always)]
            fn less<const AXIS: usize>(a: &BuildItem, b: &BuildItem) -> bool {
                let ka = a.k[AXIS];
                let kb = b.k[AXIS];
                ka < kb || (ka == kb && a.idx < b.idx)
            }
            macro_rules! cswap {
                ($a:expr, $b:expr) => {
                    if less::<AXIS>(&items[$b], &items[$a]) {
                        items.swap($a, $b);
                    }
                };
            }
            match items.len() {
                0 | 1 => {}
                2 => {
                    cswap!(0, 1);
                }
                3 => {
                    cswap!(0, 1);
                    if less::<AXIS>(&items[2], &items[1]) {
                        items.swap(1, 2);
                        cswap!(0, 1);
                    }
                }
                4 => {
                    cswap!(0, 1);
                    cswap!(2, 3);
                    cswap!(0, 2);
                    cswap!(1, 3);
                    cswap!(1, 2);
                }
                5 => {
                    cswap!(0, 1);
                    cswap!(3, 4);
                    cswap!(2, 4);
                    cswap!(2, 3);
                    cswap!(1, 4);
                    cswap!(0, 3);
                    cswap!(1, 3);
                    cswap!(1, 2);
                }
                6 => {
                    cswap!(1, 2);
                    cswap!(4, 5);
                    cswap!(0, 2);
                    cswap!(3, 5);
                    cswap!(0, 1);
                    cswap!(3, 4);
                    cswap!(2, 5);
                    cswap!(0, 3);
                    cswap!(1, 4);
                    cswap!(2, 4);
                    cswap!(2, 3);
                }
                7 => {
                    cswap!(1, 2);
                    cswap!(3, 4);
                    cswap!(5, 6);
                    cswap!(0, 2);
                    cswap!(3, 5);
                    cswap!(4, 6);
                    cswap!(0, 1);
                    cswap!(4, 5);
                    cswap!(2, 6);
                    cswap!(0, 4);
                    cswap!(1, 5);
                    cswap!(1, 3);
                    cswap!(2, 4);
                    cswap!(2, 3);
                }
                8 => {
                    cswap!(0, 1);
                    cswap!(2, 3);
                    cswap!(4, 5);
                    cswap!(6, 7);
                    cswap!(0, 2);
                    cswap!(1, 3);
                    cswap!(4, 6);
                    cswap!(5, 7);
                    cswap!(1, 2);
                    cswap!(5, 6);
                    cswap!(0, 4);
                    cswap!(3, 7);
                    cswap!(1, 5);
                    cswap!(2, 6);
                    cswap!(2, 4);
                    cswap!(3, 5);
                    cswap!(3, 4);
                }
                _ => {
                    items.select_nth_unstable_by(mid, |a, b| {
                        a.k[AXIS].cmp(&b.k[AXIS]).then_with(|| a.idx.cmp(&b.idx))
                    });
                }
            }
        }
        match axis {
            0 => select_axis::<0>(items, mid),
            1 => select_axis::<1>(items, mid),
            _ => select_axis::<2>(items, mid),
        }
        mid
    }

    fn range_aabb(items: &[BuildItem], aabb_of: &impl Fn(usize) -> Aabb) -> Aabb {
        let mut bb = Aabb::empty();
        for it in items {
            let tbb = aabb_of(it.idx as usize);
            bb.min = bb.min.min(tbb.min);
            bb.max = bb.max.max(tbb.max);
        }
        bb
    }

    fn build_rec(
        nodes: &mut Vec<BvhNode4>,
        items: &mut [BuildItem],
        base: usize,
        aabb_of: &impl Fn(usize) -> Aabb,
    ) -> (u32, Aabb) {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode4::EMPTY);

        let count = items.len();
        // `build_rec` is only entered with `count > 4`, so both halves have at least two entries.
        let mid = Self::partition_2way(items);
        let lm = Self::partition_2way(&mut items[..mid]);
        let rm = mid + Self::partition_2way(&mut items[mid..]);
        let ends = [lm, mid, rm, count];

        let mut node = BvhNode4::EMPTY;
        let mut union_bb = Aabb::empty();
        let mut lo = 0;
        for (lane, &hi) in ends.iter().enumerate() {
            let len = hi - lo;
            let child_bb = if len <= MAX_LEAF_SIZE {
                node.child[lane] = (base + lo) as u32;
                node.count[lane] = len as u32;
                Self::range_aabb(&items[lo..hi], aabb_of)
            } else {
                let (c_idx, c_bb) =
                    Self::build_rec(nodes, &mut items[lo..hi], base + lo, aabb_of);
                node.child[lane] = c_idx;
                node.count[lane] = 0;
                c_bb
            };
            lo = hi;
            node.set_bounds(lane, &child_bb);
            union_bb.min = union_bb.min.min(child_bb.min);
            union_bb.max = union_bb.max.max(child_bb.max);
        }

        nodes[node_idx as usize] = node;
        (node_idx, union_bb)
    }

    /// Build one of the 4 root lanes into a standalone node vector (optionally prefixed with an
    /// empty root slot at index `0` for lane 0 so its internal child indices require no shift or copy).
    #[cfg(not(target_arch = "wasm32"))]
    fn build_root_lane(
        items: &mut [BuildItem],
        base: usize,
        reserve_root: bool,
        cap_hint: usize,
        aabb_of: &(impl Fn(usize) -> Aabb + Sync),
    ) -> (Vec<BvhNode4>, (u32, u32, Aabb)) {
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(cap_hint);
        if reserve_root {
            nodes.push(BvhNode4::EMPTY);
        }
        let len = items.len();
        let lane = if len <= MAX_LEAF_SIZE {
            (base as u32, len as u32, Self::range_aabb(items, aabb_of))
        } else {
            let (c_idx, c_bb) = Self::build_rec(&mut nodes, items, base, aabb_of);
            (c_idx, 0, c_bb)
        };
        (nodes, lane)
    }

    /// Prepare `items` and perform the top-level 2-way split so two independent [`Bvh4`] trees
    /// can build all 4 half-subtrees concurrently in one `join4` barrier. Returns `None` when
    /// `len <= MAX_LEAF_SIZE`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn prep_split(
        len: usize,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Option<BvhSplitPrep> {
        if len <= MAX_LEAF_SIZE {
            return None;
        }
        let mut items = take_build_items(len);
        for i in 0..len {
            let c = center_key_of(i);
            items.push(BuildItem {
                k: [f64_to_ord_u64(c.x), f64_to_ord_u64(c.y), f64_to_ord_u64(c.z)],
                idx: i as u32,
            });
        }
        let mid = Self::partition_2way(&mut items);
        Some(BvhSplitPrep { items, mid })
    }

    /// Build one half (2 root lanes) of a [`BvhSplitPrep`] into a contiguous `Vec<BvhNode4>`.
    #[cfg(not(target_arch = "wasm32"))]
    fn build_half_lanes(
        slice: &mut [BuildItem],
        base: usize,
        reserve_root: bool,
        cap_hint: usize,
        aabb_of: &(impl Fn(usize) -> Aabb + Sync),
    ) -> (Vec<BvhNode4>, [(u32, u32, Aabb); 2]) {
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(cap_hint);
        if reserve_root {
            nodes.push(BvhNode4::EMPTY);
        }
        let m = Self::partition_2way(slice);
        let (s0, s1) = slice.split_at_mut(m);
        let build_lane = |nodes: &mut Vec<BvhNode4>, s: &mut [BuildItem], b: usize| {
            let len = s.len();
            if len <= MAX_LEAF_SIZE {
                (b as u32, len as u32, Self::range_aabb(s, aabb_of))
            } else {
                let (c_idx, c_bb) = Self::build_rec(nodes, s, b, aabb_of);
                (c_idx, 0, c_bb)
            }
        };
        let l0 = build_lane(&mut nodes, s0, base);
        let l1 = build_lane(&mut nodes, s1, base + m);
        (nodes, [l0, l1])
    }

    /// Assemble a [`Bvh4`] from its two half-lane builds, bit-identical to [`Bvh4::build`].
    #[cfg(not(target_arch = "wasm32"))]
    fn finish_two_halves(
        mut left_nodes: Vec<BvhNode4>,
        left_lanes: [(u32, u32, Aabb); 2],
        right_nodes: Vec<BvhNode4>,
        right_lanes: [(u32, u32, Aabb); 2],
        items: Vec<BuildItem>,
    ) -> Self {
        let off = left_nodes.len() as u32;
        let offs = [0u32, 0u32, off, off];
        let lanes = [left_lanes[0], left_lanes[1], right_lanes[0], right_lanes[1]];
        let mut root = BvhNode4::EMPTY;
        let mut root_aabb = Aabb::empty();
        for (lane, (child, cnt, bb)) in lanes.into_iter().enumerate() {
            root.child[lane] = if cnt == 0 && child != EMPTY_CHILD {
                child + offs[lane]
            } else {
                child
            };
            root.count[lane] = cnt;
            root.set_bounds(lane, &bb);
            root_aabb.min = root_aabb.min.min(bb.min);
            root_aabb.max = root_aabb.max.max(bb.max);
        }
        left_nodes[0] = root;
        left_nodes.reserve(right_nodes.len());
        for mut n in right_nodes {
            for k in 0..4 {
                if n.count[k] == 0 && n.child[k] != EMPTY_CHILD {
                    n.child[k] += off;
                }
            }
            left_nodes.push(n);
        }
        let indices: Vec<u32> = items.iter().map(|it| it.idx).collect();
        put_build_items(items);
        let f32_dist_safe = aabb_fits_f32(&root_aabb);
        Self {
            nodes: left_nodes,
            indices,
            root_aabb,
            f32_dist_safe,
        }
    }

    /// Build two independent [`Bvh4`] trees simultaneously across the 4-thread CSG pool in a
    /// single `join4` barrier (2 halves of A + 2 halves of B), each bit-identical to [`Bvh4::build`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn build_pair_from_splits(
        mut prep_a: BvhSplitPrep,
        aabb_a: &(impl Fn(usize) -> Aabb + Sync),
        mut prep_b: BvhSplitPrep,
        aabb_b: &(impl Fn(usize) -> Aabb + Sync),
    ) -> (Self, Self) {
        let len_a = prep_a.items.len();
        let mid_a = prep_a.mid;
        let len_b = prep_b.items.len();
        let mid_b = prep_b.mid;
        let (la, ra) = prep_a.items.split_at_mut(mid_a);
        let (lb, rb) = prep_b.items.split_at_mut(mid_b);
        let ((na_l, la_lanes), (na_r, ra_lanes), (nb_l, lb_lanes), (nb_r, rb_lanes)) =
            crate::boolean::csg_worker::join4(
                || Self::build_half_lanes(la, 0, true, len_a / 8 + 4, aabb_a),
                || Self::build_half_lanes(ra, mid_a, false, ra.len() / 8 + 2, aabb_a),
                || Self::build_half_lanes(lb, 0, true, len_b / 8 + 4, aabb_b),
                || Self::build_half_lanes(rb, mid_b, false, rb.len() / 8 + 2, aabb_b),
            );
        let (bvh_a, bvh_b) = (
            Self::finish_two_halves(na_l, la_lanes, na_r, ra_lanes, prep_a.items),
            Self::finish_two_halves(nb_l, lb_lanes, nb_r, rb_lanes, prep_b.items),
        );
        (bvh_a, bvh_b)
    }

    /// Like [`Bvh4::build`], splitting the 4 root lanes across the shared persistent 3-worker CSG
    /// pool (4 threads total) when `len >= 1_024`. Produces a bit-identical [`Bvh4`] (`nodes`,
    /// `indices`, `root_aabb`) to sequential [`Bvh4::build`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn build_parallel(
        len: usize,
        aabb_of: impl Fn(usize) -> Aabb + Sync,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Self {
        if len < 1_024 {
            return Self::build(len, aabb_of, center_key_of);
        }
        let mut items = take_build_items(len);
        {
            let spare = &mut items.spare_capacity_mut()[..len];
            for (i, slot) in spare.iter_mut().enumerate() {
                let c = center_key_of(i);
                slot.write(BuildItem {
                    k: [f64_to_ord_u64(c.x), f64_to_ord_u64(c.y), f64_to_ord_u64(c.z)],
                    idx: i as u32,
                });
            }
        }
        // SAFETY: the loop initialized every `MaybeUninit<BuildItem>` in `0..len`.
        unsafe {
            items.set_len(len);
        }
        let mid = Self::partition_2way(&mut items);
        let (left, right) = items.split_at_mut(mid);
        let (lm, rm) = crate::boolean::csg_worker::join(
            || Self::partition_2way(left),
            || Self::partition_2way(right),
        );
        let (s0, s1) = left.split_at_mut(lm);
        let (s2, s3) = right.split_at_mut(rm);
        let aabb_ref = &aabb_of;
        let ((nodes, l0), (n1, l1), (n2, l2), (n3, l3)) = crate::boolean::csg_worker::join4(
            || Self::build_root_lane(s0, 0, true, len / 8 + 4, aabb_ref),
            || Self::build_root_lane(s1, lm, false, s1.len() / 8 + 2, aabb_ref),
            || Self::build_root_lane(s2, mid, false, s2.len() / 8 + 2, aabb_ref),
            || Self::build_root_lane(s3, mid + rm, false, s3.len() / 8 + 2, aabb_ref),
        );
        let indices: Vec<u32> = items.iter().map(|it| it.idx).collect();
        put_build_items(items);
        Self::finish_parallel_root(nodes, n1, n2, n3, [l0, l1, l2, l3], indices)
    }

    /// Parallel 4-way [`Bvh4::build_f32`] using 16-byte `BuildItem32` keys for order-independent
    /// queries (self-intersection checks). Produces a bit-identical tree to [`Bvh4::build_f32`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn build_parallel_f32(
        len: usize,
        aabb_of: impl Fn(usize) -> Aabb + Sync,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Self {
        if len < 1_024 {
            return Self::build_f32(len, aabb_of, center_key_of);
        }
        let mut items32 = take_build_items32(len);
        {
            let spare = &mut items32.spare_capacity_mut()[..len];
            for (i, slot) in spare.iter_mut().enumerate() {
                let c = center_key_of(i);
                if !centroid_fits_f32(c) {
                    put_build_items32(items32);
                    return Self::build_parallel(len, aabb_of, center_key_of);
                }
                slot.write(BuildItem32 {
                    k: [
                        f32_to_ord_u32(c.x as f32),
                        f32_to_ord_u32(c.y as f32),
                        f32_to_ord_u32(c.z as f32),
                    ],
                    idx: i as u32,
                });
            }
        }
        // SAFETY: every slot in `0..len` was initialized when all centroids fit `f32`.
        unsafe {
            items32.set_len(len);
        }
        let mid = Self::partition_2way32(&mut items32);
        let (left, right) = items32.split_at_mut(mid);
        let (lm, rm) = crate::boolean::csg_worker::join(
            || Self::partition_2way32(left),
            || Self::partition_2way32(right),
        );
        let (s0, s1) = left.split_at_mut(lm);
        let (s2, s3) = right.split_at_mut(rm);
        let aabb_ref = &aabb_of;
        let ((nodes, l0), (n1, l1), (n2, l2), (n3, l3)) = crate::boolean::csg_worker::join4(
            || Self::build_root_lane32(s0, 0, true, len / 8 + 4, aabb_ref),
            || Self::build_root_lane32(s1, lm, false, s1.len() / 8 + 2, aabb_ref),
            || Self::build_root_lane32(s2, mid, false, s2.len() / 8 + 2, aabb_ref),
            || Self::build_root_lane32(s3, mid + rm, false, s3.len() / 8 + 2, aabb_ref),
        );
        let indices: Vec<u32> = items32.iter().map(|it| it.idx).collect();
        put_build_items32(items32);
        Self::finish_parallel_root(nodes, n1, n2, n3, [l0, l1, l2, l3], indices)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn finish_parallel_root(
        mut nodes: Vec<BvhNode4>,
        n1: Vec<BvhNode4>,
        n2: Vec<BvhNode4>,
        n3: Vec<BvhNode4>,
        lanes: [(u32, u32, Aabb); 4],
        indices: Vec<u32>,
    ) -> Self {
        let off1 = nodes.len() as u32;
        let off2 = off1 + n1.len() as u32;
        let off3 = off2 + n2.len() as u32;
        let offs = [0u32, off1, off2, off3];
        let mut root = BvhNode4::EMPTY;
        let mut root_aabb = Aabb::empty();
        for (lane, (child, cnt, bb)) in lanes.into_iter().enumerate() {
            root.child[lane] = if cnt == 0 && child != EMPTY_CHILD {
                child + offs[lane]
            } else {
                child
            };
            root.count[lane] = cnt;
            root.set_bounds(lane, &bb);
            root_aabb.min = root_aabb.min.min(bb.min);
            root_aabb.max = root_aabb.max.max(bb.max);
        }
        nodes[0] = root;
        nodes.reserve(n1.len() + n2.len() + n3.len());
        for (src, off) in [(n1, off1), (n2, off2), (n3, off3)] {
            for mut n in src {
                for k in 0..4 {
                    if n.count[k] == 0 && n.child[k] != EMPTY_CHILD {
                        n.child[k] += off;
                    }
                }
                nodes.push(n);
            }
        }
        let f32_dist_safe = aabb_fits_f32(&root_aabb);
        Self {
            nodes,
            indices,
            root_aabb,
            f32_dist_safe,
        }
    }

    /// Visit every leaf slice whose parent lane AABB overlaps `query` padded by `eps`.
    #[inline]
    pub fn for_each_aabb_overlap(
        &self,
        query: &Aabb,
        eps: f64,
        mut visit_leaf: impl FnMut(&[u32]),
    ) {
        if self.nodes.is_empty() || !query.is_valid() || eps.is_nan() {
            return;
        }
        let qmin = query.min - Vec3::splat(eps);
        let qmax = query.max + Vec3::splat(eps);
        if qmin.x > qmax.x || qmin.y > qmax.y || qmin.z > qmax.z {
            return;
        }
        let rb = &self.root_aabb;
        if rb.max.x < qmin.x
            || rb.min.x > qmax.x
            || rb.max.y < qmin.y
            || rb.min.y > qmax.y
            || rb.max.z < qmin.z
            || rb.min.z > qmax.z
        {
            return;
        }

        let qmin_x = F32x4::splat(f64_to_f32_down(qmin.x));
        let qmax_x = F32x4::splat(f64_to_f32_up(qmax.x));
        let qmin_y = F32x4::splat(f64_to_f32_down(qmin.y));
        let qmax_y = F32x4::splat(f64_to_f32_up(qmax.y));
        let qmin_z = F32x4::splat(f64_to_f32_down(qmin.z));
        let qmax_z = F32x4::splat(f64_to_f32_up(qmax.z));

        let mut stack = NodeStack::root();
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let hit_mask = F32x4::load_slice(&node.max_x)
                .ge(qmin_x)
                .and(qmax_x.ge(F32x4::load_slice(&node.min_x)))
                .and(F32x4::load_slice(&node.max_y).ge(qmin_y))
                .and(qmax_y.ge(F32x4::load_slice(&node.min_y)))
                .and(F32x4::load_slice(&node.max_z).ge(qmin_z))
                .and(qmax_z.ge(F32x4::load_slice(&node.min_z)));
            let mut mask = hit_mask.bitmask();
            if mask == 0 || stack.push_internal_children(node, mask) {
                continue;
            }
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    visit_leaf(&self.indices[s..s + cnt as usize]);
                } else {
                    stack.push(c);
                }
            }
        }
    }

    /// Collect candidate primitive indices whose leaf lane AABB overlaps `query` padded by `eps`.
    #[inline]
    pub fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<u32>) {
        out.clear();
        // Fixed lengths let the compiler inline these tiny copies instead
        // of calling memcpy for every matching leaf.
        self.for_each_aabb_overlap(query, eps, |leaf| match leaf {
            [a, b, c, d] => out.extend_from_slice(&[*a, *b, *c, *d]),
            [a, b, c] => out.extend_from_slice(&[*a, *b, *c]),
            [a, b] => out.extend_from_slice(&[*a, *b]),
            [a] => out.push(*a),
            _ => out.extend_from_slice(leaf),
        });
    }

    /// Visit every unordered pair `(i, j)` of distinct primitives whose leaf lane AABBs overlap
    /// when padded by `eps`, without visiting duplicate pairs or building a scratch `Vec`.
    ///
    /// `visit_pair` returns `true` to continue or `false` to abort early. Returns `false` iff
    /// `visit_pair` aborted early.
    /// Parallel 4-way dual-tree self-overlap across the root node's children using the shared
    /// persistent CSG worker. `visit_pair(i, j)` returns `true` to continue or `false` to abort
    /// early on a hit. Returns `(aborted, pairs_checked)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_each_self_overlap_parallel(
        &self,
        eps: f64,
        visit_pair: impl Fn(u32, u32) -> bool + Sync,
    ) -> (bool, u64) {
        let (hit, _, checked) =
            self.for_each_self_overlap_parallel_impl::<false>(eps, u64::MAX, visit_pair);
        (hit, checked)
    }

    /// Parallel 4-way dual-tree self-overlap across the root node's children using the shared
    /// persistent CSG worker, with an optional pair-visit budget.
    /// `visit_pair(i, j)` returns `true` to continue or `false` to abort early on a hit.
    /// Returns `(hit_found, budget_exceeded, pairs_checked)`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_each_self_overlap_parallel_budgeted(
        &self,
        eps: f64,
        pair_budget: u64,
        visit_pair: impl Fn(u32, u32) -> bool + Sync,
    ) -> (bool, bool, u64) {
        if pair_budget == u64::MAX {
            self.for_each_self_overlap_parallel_impl::<false>(eps, u64::MAX, visit_pair)
        } else {
            self.for_each_self_overlap_parallel_impl::<true>(eps, pair_budget, visit_pair)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn for_each_self_overlap_parallel_impl<const BUDGETED: bool>(
        &self,
        eps: f64,
        pair_budget: u64,
        visit_pair: impl Fn(u32, u32) -> bool + Sync,
    ) -> (bool, bool, u64) {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        if self.nodes.is_empty() || eps.is_nan() || eps < 0.0 || !self.root_aabb.is_valid() {
            return (false, false, 0);
        }
        let Some(eps_safe) = self.simd_pad_eps(eps) else {
            return self.for_each_self_overlap_budgeted(eps, pair_budget, visit_pair);
        };
        #[derive(Clone, Copy)]
        enum SelfTask {
            Empty,
            SelfNode(u32),
            SelfLeaf(u32, u32),
            Pair {
                parent_a: u32,
                lane_a: u8,
                parent_b: u32,
                lane_b: u8,
            },
        }
        let eps_v = F32x4::splat(eps_safe);
        let root = &self.nodes[0];
        let rb = Self::load_node_bounds(root);
        let rb_pad = Self::pad_node_bounds(&rb, eps_v);

        // Expand root lanes and overlapping root cross-pairs one level into fine-grained tasks
        // (max 4 * 10 + 6 * 16 = 136) and claim them dynamically via an atomic cursor so heavy
        // seam subtrees cannot stall the other threads at the final barrier.
        let mut tasks = [SelfTask::Empty; 136];
        let mut n_tasks = 0usize;
        let mut pair_tasks = [SelfTask::Empty; 120];
        let mut n_pairs = 0usize;

        for a in 0..4 {
            let ca = root.child[a];
            if ca == EMPTY_CHILD {
                continue;
            }
            let cnt_a = root.count[a];
            if cnt_a > 0 {
                tasks[n_tasks] = SelfTask::SelfLeaf(ca, cnt_a);
                n_tasks += 1;
                continue;
            }
            let na = &self.nodes[ca as usize];
            for x in 0..4 {
                let cx = na.child[x];
                if cx == EMPTY_CHILD {
                    continue;
                }
                let cnt_x = na.count[x];
                tasks[n_tasks] = if cnt_x > 0 {
                    SelfTask::SelfLeaf(cx, cnt_x)
                } else {
                    SelfTask::SelfNode(cx)
                };
                n_tasks += 1;
            }
            let na_pad = Self::pad_node_bounds(&Self::load_node_bounds(na), eps_v);
            for x in 0..4 {
                if na.child[x] == EMPTY_CHILD {
                    continue;
                }
                let mut m = Self::bounds_overlap_mask(&na_pad, &Self::splat_lane(na, x))
                    & (!0u8 << (x + 1));
                while m != 0 {
                    let y = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if na.child[y] != EMPTY_CHILD {
                        pair_tasks[n_pairs] = SelfTask::Pair {
                            parent_a: ca,
                            lane_a: x as u8,
                            parent_b: ca,
                            lane_b: y as u8,
                        };
                        n_pairs += 1;
                    }
                }
            }
        }
        for a in 0..4 {
            let ca = root.child[a];
            if ca == EMPTY_CHILD {
                continue;
            }
            let mut m = Self::bounds_overlap_mask(&rb_pad, &Self::splat_lane(root, a))
                & (!0u8 << (a + 1));
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                let cb = root.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                if root.count[a] == 0 && root.count[b] == 0 {
                    let na = &self.nodes[ca as usize];
                    let nb = &self.nodes[cb as usize];
                    let nb_pad = Self::pad_node_bounds(&Self::load_node_bounds(nb), eps_v);
                    for x in 0..4 {
                        if na.child[x] == EMPTY_CHILD {
                            continue;
                        }
                        let mut pm = Self::bounds_overlap_mask(&nb_pad, &Self::splat_lane(na, x));
                        while pm != 0 {
                            let y = pm.trailing_zeros() as usize;
                            pm &= pm - 1;
                            if nb.child[y] != EMPTY_CHILD {
                                pair_tasks[n_pairs] = SelfTask::Pair {
                                    parent_a: ca,
                                    lane_a: x as u8,
                                    parent_b: cb,
                                    lane_b: y as u8,
                                };
                                n_pairs += 1;
                            }
                        }
                    }
                } else {
                    pair_tasks[n_pairs] = SelfTask::Pair {
                        parent_a: 0,
                        lane_a: a as u8,
                        parent_b: 0,
                        lane_b: b as u8,
                    };
                    n_pairs += 1;
                }
            }
        }
        // Schedule larger `SelfNode` tasks first, followed by finer-grained `Pair` tasks.
        tasks[n_tasks..n_tasks + n_pairs].copy_from_slice(&pair_tasks[..n_pairs]);
        let total_tasks = n_tasks + n_pairs;
        let task_slice = &tasks[..total_tasks];

        let stop = AtomicBool::new(false);
        let hit_found = AtomicBool::new(false);
        let budget_hit = AtomicBool::new(false);
        let total_work = AtomicU64::new(0);
        let next = AtomicUsize::new(0);
        let worker = || -> u64 {
            let mut pairs = 0u64;
            let mut unflushed = 0u64;
            let mut visit = |i: u32, j: u32| -> bool {
                pairs += 1;
                if BUDGETED {
                    unflushed += 1;
                    if unflushed == 1024 {
                        unflushed = 0;
                        if total_work.fetch_add(1024, Ordering::Relaxed).saturating_add(1024)
                            > pair_budget
                        {
                            budget_hit.store(true, Ordering::Relaxed);
                            stop.store(true, Ordering::Relaxed);
                            return false;
                        }
                        if stop.load(Ordering::Relaxed) {
                            return false;
                        }
                    }
                } else if (pairs & 255) == 0 && stop.load(Ordering::Relaxed) {
                    return false;
                }
                if !visit_pair(i, j) {
                    if BUDGETED {
                        hit_found.store(true, Ordering::Relaxed);
                    }
                    stop.store(true, Ordering::Relaxed);
                    return false;
                }
                true
            };
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let ti = next.fetch_add(1, Ordering::Relaxed);
                if ti >= task_slice.len() {
                    break;
                }
                let ok = match task_slice[ti] {
                    SelfTask::Empty => true,
                    SelfTask::SelfNode(ni) => {
                        self.self_overlap_node_fast(ni, eps_safe, eps_v, &mut visit)
                    }
                    SelfTask::SelfLeaf(start, cnt) => {
                        let sa = &self.indices[start as usize..start as usize + cnt as usize];
                        let mut keep_going = true;
                        'leaf: for i in 0..sa.len() {
                            for j in (i + 1)..sa.len() {
                                if !visit(sa[i], sa[j]) {
                                    keep_going = false;
                                    break 'leaf;
                                }
                            }
                        }
                        keep_going
                    }
                    SelfTask::Pair {
                        parent_a,
                        lane_a,
                        parent_b,
                        lane_b,
                    } => {
                        let na = &self.nodes[parent_a as usize];
                        let nb = &self.nodes[parent_b as usize];
                        let la = lane_a as usize;
                        let lb = lane_b as usize;
                        self.dispatch_child_pair_fast(
                            na,
                            la,
                            na.child[la],
                            na.count[la],
                            nb,
                            lb,
                            nb.child[lb],
                            nb.count[lb],
                            eps_safe,
                            eps_v,
                            &mut visit,
                        )
                    }
                };
                if !ok {
                    break;
                }
            }
            if BUDGETED
                && unflushed > 0
                && total_work
                    .fetch_add(unflushed, Ordering::Relaxed)
                    .saturating_add(unflushed)
                    > pair_budget
            {
                budget_hit.store(true, Ordering::Relaxed);
            }
            pairs
        };
        let (p0, p1, p2, p3) = crate::boolean::csg_worker::join4(worker, worker, worker, worker);
        let checked = p0 + p1 + p2 + p3;
        if BUDGETED {
            let hit = hit_found.load(Ordering::Relaxed);
            let over = budget_hit.load(Ordering::Relaxed) || checked > pair_budget;
            (hit, over, checked)
        } else {
            (stop.load(Ordering::Relaxed), false, checked)
        }
    }

    /// Sequential dual-tree self-overlap with a pair-visit budget.
    /// Returns `(hit_found, budget_exceeded, pairs_checked)`.
    pub(crate) fn for_each_self_overlap_budgeted(
        &self,
        eps: f64,
        pair_budget: u64,
        mut visit_pair: impl FnMut(u32, u32) -> bool,
    ) -> (bool, bool, u64) {
        let mut pairs = 0u64;
        let mut hit = false;
        let mut over = false;
        self.for_each_self_overlap(eps, |i, j| {
            pairs += 1;
            if pairs > pair_budget {
                over = true;
                return false;
            }
            if !visit_pair(i, j) {
                hit = true;
                return false;
            }
            true
        });
        (hit, over, pairs)
    }

    pub fn for_each_self_overlap(
        &self,
        eps: f64,
        mut visit_pair: impl FnMut(u32, u32) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || eps.is_nan() || eps < 0.0 || !self.root_aabb.is_valid() {
            return true;
        }
        if let Some(eps_safe) = self.simd_pad_eps(eps) {
            return self.self_overlap_node_fast(0, eps_safe, F32x4::splat(eps_safe), &mut visit_pair);
        }
        let eps_up = f64_to_f32_up(eps);
        self.self_overlap_node(0, eps_up, &mut visit_pair)
    }

    /// Return a conservative `f32` padding `eps_safe` such that `x + eps_safe >= x + eps` and
    /// `x - eps_safe <= x - eps` in exact arithmetic for every finite node bound `x` in `self`
    /// without per-lane bit-manipulation (`f32_pad_up`/`f32_pad_down`). Returns `None` if bounds
    /// exceed `1e30` or `eps` is too large, falling back to exact ULP-stepped padding.
    #[inline]
    fn simd_pad_eps(&self, eps: f64) -> Option<f32> {
        if !self.f32_dist_safe || eps > 1e30 {
            return None;
        }
        let max_abs = self
            .root_aabb
            .min
            .x
            .abs()
            .max(self.root_aabb.min.y.abs())
            .max(self.root_aabb.min.z.abs())
            .max(self.root_aabb.max.x.abs())
            .max(self.root_aabb.max.y.abs())
            .max(self.root_aabb.max.z.abs());
        if !max_abs.is_finite() || max_abs > 1e30 {
            return None;
        }
        let bound = max_abs + eps;
        let ulp_margin = 2.0 * bound * f64::from(f32::EPSILON) + f64::from(f32::MIN_POSITIVE) * 2.0;
        let eps_safe = f64_to_f32_up(eps + ulp_margin);
        eps_safe.is_finite().then_some(eps_safe)
    }

    #[inline(always)]
    fn pad_node_bounds(b: &[F32x4; 6], eps_v: F32x4) -> [F32x4; 6] {
        [
            b[0] - eps_v,
            b[1] + eps_v,
            b[2] - eps_v,
            b[3] + eps_v,
            b[4] - eps_v,
            b[5] + eps_v,
        ]
    }

    #[inline(always)]
    fn splat_lane(node: &BvhNode4, lane: usize) -> [F32x4; 6] {
        [
            F32x4::splat(node.min_x[lane]),
            F32x4::splat(node.max_x[lane]),
            F32x4::splat(node.min_y[lane]),
            F32x4::splat(node.max_y[lane]),
            F32x4::splat(node.min_z[lane]),
            F32x4::splat(node.max_z[lane]),
        ]
    }

    #[inline(always)]
    fn padded_lane_fast(node: &BvhNode4, lane: usize, eps_safe: f32) -> [F32x4; 6] {
        [
            F32x4::splat(node.min_x[lane] - eps_safe),
            F32x4::splat(node.max_x[lane] + eps_safe),
            F32x4::splat(node.min_y[lane] - eps_safe),
            F32x4::splat(node.max_y[lane] + eps_safe),
            F32x4::splat(node.min_z[lane] - eps_safe),
            F32x4::splat(node.max_z[lane] + eps_safe),
        ]
    }

    fn self_overlap_node_fast(
        &self,
        ni: u32,
        eps_safe: f32,
        eps_v: F32x4,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let node = &self.nodes[ni as usize];
        // Precompute all 3 cross-lane overlap masks while `nb_pad` (6 SIMD registers = 96 B)
        // is live, so none of those vector registers need to spill across recursive calls.
        let cross_masks = {
            let nb = Self::load_node_bounds(node);
            let nb_pad = Self::pad_node_bounds(&nb, eps_v);
            let mut m = [0u8; 3];
            for (a, slot) in m.iter_mut().enumerate() {
                if node.child[a] != EMPTY_CHILD {
                    let qa_raw = Self::splat_lane(node, a);
                    *slot = Self::bounds_overlap_mask(&nb_pad, &qa_raw) & (0b1111u8 << (a + 1));
                }
            }
            m
        };
        for a in 0..4usize {
            let ca = node.child[a];
            if ca == EMPTY_CHILD {
                continue;
            }
            let cnt_a = node.count[a];
            if cnt_a > 0 {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                for i in 0..sa.len() {
                    for j in (i + 1)..sa.len() {
                        if !visit(sa[i], sa[j]) {
                            return false;
                        }
                    }
                }
            } else if !self.self_overlap_node_fast(ca, eps_safe, eps_v, visit) {
                return false;
            }
            if a == 3 {
                break;
            }
            let mut mask = cross_masks[a];
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cb = node.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                let cnt_b = node.count[b];
                if !self.dispatch_child_pair_fast(
                    node, a, ca, cnt_a, node, b, cb, cnt_b, eps_safe, eps_v, visit,
                ) {
                    return false;
                }
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dual-tree BVH4 dispatch carrying node/lane pairs"
    )]
    #[inline(always)]
    fn dispatch_child_pair_fast(
        &self,
        node_a: &BvhNode4,
        lane_a: usize,
        ca: u32,
        cnt_a: u32,
        node_b: &BvhNode4,
        lane_b: usize,
        cb: u32,
        cnt_b: u32,
        eps_safe: f32,
        eps_v: F32x4,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        match (cnt_a > 0, cnt_b > 0) {
            (true, true) => {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                let sb = &self.indices[cb as usize..cb as usize + cnt_b as usize];
                for &ia in sa {
                    for &ib in sb {
                        if !visit(ia, ib) {
                            return false;
                        }
                    }
                }
                true
            }
            (true, false) => {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                let qa = Self::padded_lane_fast(node_a, lane_a, eps_safe);
                self.leaf_vs_node(sa, &qa, cb, visit)
            }
            (false, true) => {
                let sb = &self.indices[cb as usize..cb as usize + cnt_b as usize];
                let qb = Self::padded_lane_fast(node_b, lane_b, eps_safe);
                self.leaf_vs_node(sb, &qb, ca, visit)
            }
            (false, false) => self.pair_overlap_nodes_fast(ca, cb, eps_safe, eps_v, visit),
        }
    }

    fn pair_overlap_nodes_fast(
        &self,
        na: u32,
        nb: u32,
        eps_safe: f32,
        eps_v: F32x4,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let node_a = &self.nodes[na as usize];
        let node_b = &self.nodes[nb as usize];
        // Compute all four 4-bit overlap masks up front so `bb_pad` (96 B of SIMD state)
        // is dead before any recursive `pair_overlap_nodes_fast` / `leaf_vs_node` call.
        let masks = {
            let bb_pad = Self::pad_node_bounds(&Self::load_node_bounds(node_b), eps_v);
            let mut m = [0u8; 4];
            for (a, slot) in m.iter_mut().enumerate() {
                if node_a.child[a] != EMPTY_CHILD {
                    let qa_raw = Self::splat_lane(node_a, a);
                    *slot = Self::bounds_overlap_mask(&bb_pad, &qa_raw);
                }
            }
            m
        };
        for (a, &m0) in masks.iter().enumerate() {
            let mut mask = m0;
            if mask == 0 {
                continue;
            }
            let ca = node_a.child[a];
            let cnt_a = node_a.count[a];
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cb = node_b.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                let cnt_b = node_b.count[b];
                if !self.dispatch_child_pair_fast(
                    node_a, a, ca, cnt_a, node_b, b, cb, cnt_b, eps_safe, eps_v, visit,
                ) {
                    return false;
                }
            }
        }
        true
    }

    #[inline(always)]
    fn load_node_bounds(node: &BvhNode4) -> [F32x4; 6] {
        [
            F32x4::load_slice(&node.min_x),
            F32x4::load_slice(&node.max_x),
            F32x4::load_slice(&node.min_y),
            F32x4::load_slice(&node.max_y),
            F32x4::load_slice(&node.min_z),
            F32x4::load_slice(&node.max_z),
        ]
    }

    #[inline(always)]
    fn padded_lane(node: &BvhNode4, lane: usize, eps_up: f32) -> [F32x4; 6] {
        [
            F32x4::splat(f32_pad_down(node.min_x[lane], eps_up)),
            F32x4::splat(f32_pad_up(node.max_x[lane], eps_up)),
            F32x4::splat(f32_pad_down(node.min_y[lane], eps_up)),
            F32x4::splat(f32_pad_up(node.max_y[lane], eps_up)),
            F32x4::splat(f32_pad_down(node.min_z[lane], eps_up)),
            F32x4::splat(f32_pad_up(node.max_z[lane], eps_up)),
        ]
    }

    #[inline(always)]
    fn bounds_overlap_mask(b: &[F32x4; 6], q: &[F32x4; 6]) -> u8 {
        b[1].ge(q[0])
            .and(q[1].ge(b[0]))
            .and(b[3].ge(q[2]))
            .and(q[3].ge(b[2]))
            .and(b[5].ge(q[4]))
            .and(q[5].ge(b[4]))
            .bitmask()
    }

    fn self_overlap_node(
        &self,
        ni: u32,
        eps_up: f32,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let node = &self.nodes[ni as usize];
        let nb = Self::load_node_bounds(node);
        for a in 0..4usize {
            let ca = node.child[a];
            if ca == EMPTY_CHILD {
                continue;
            }
            let cnt_a = node.count[a];
            if cnt_a > 0 {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                for i in 0..sa.len() {
                    for j in (i + 1)..sa.len() {
                        if !visit(sa[i], sa[j]) {
                            return false;
                        }
                    }
                }
            } else if !self.self_overlap_node(ca, eps_up, visit) {
                return false;
            }
            if a == 3 {
                break;
            }
            let qa = Self::padded_lane(node, a, eps_up);
            let mut mask = Self::bounds_overlap_mask(&nb, &qa) & (0b1111u8 << (a + 1));
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cb = node.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                let cnt_b = node.count[b];
                if !self.dispatch_child_pair(ca, cnt_a, &qa, node, b, cb, cnt_b, eps_up, visit) {
                    return false;
                }
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dual-tree BVH4 dispatch carrying pre-splatted SIMD lane bounds"
    )]
    #[inline(always)]
    fn dispatch_child_pair(
        &self,
        ca: u32,
        cnt_a: u32,
        qa: &[F32x4; 6],
        node_b: &BvhNode4,
        lane_b: usize,
        cb: u32,
        cnt_b: u32,
        eps_up: f32,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        match (cnt_a > 0, cnt_b > 0) {
            (true, true) => {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                let sb = &self.indices[cb as usize..cb as usize + cnt_b as usize];
                for &ia in sa {
                    for &ib in sb {
                        if !visit(ia, ib) {
                            return false;
                        }
                    }
                }
                true
            }
            (true, false) => {
                let sa = &self.indices[ca as usize..ca as usize + cnt_a as usize];
                self.leaf_vs_node(sa, qa, cb, visit)
            }
            (false, true) => {
                let sb = &self.indices[cb as usize..cb as usize + cnt_b as usize];
                let qb = Self::padded_lane(node_b, lane_b, eps_up);
                self.leaf_vs_node(sb, &qb, ca, visit)
            }
            (false, false) => self.pair_overlap_nodes(ca, cb, eps_up, visit),
        }
    }

    fn leaf_vs_node(
        &self,
        leaf: &[u32],
        q_leaf: &[F32x4; 6],
        nb: u32,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let q = *q_leaf;
        let mut stack = NodeStack { nodes: [0; 48], len: 1 };
        stack.nodes[0] = nb;
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let mut mask = Self::bounds_overlap_mask(&Self::load_node_bounds(node), &q);
            if mask == 0 || stack.push_internal_children(node, mask) {
                continue;
            }
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cb = node.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                let cnt_b = node.count[b];
                if cnt_b > 0 {
                    let sb = &self.indices[cb as usize..cb as usize + cnt_b as usize];
                    for &ia in leaf {
                        for &ib in sb {
                            if !visit(ia, ib) {
                                return false;
                            }
                        }
                    }
                } else {
                    stack.push(cb);
                }
            }
        }
        true
    }

    fn pair_overlap_nodes(
        &self,
        na: u32,
        nb: u32,
        eps_up: f32,
        visit: &mut impl FnMut(u32, u32) -> bool,
    ) -> bool {
        let node_a = &self.nodes[na as usize];
        let node_b = &self.nodes[nb as usize];
        let bb = Self::load_node_bounds(node_b);
        for a in 0..4usize {
            let ca = node_a.child[a];
            if ca == EMPTY_CHILD {
                continue;
            }
            let cnt_a = node_a.count[a];
            let qa = Self::padded_lane(node_a, a, eps_up);
            let mut mask = Self::bounds_overlap_mask(&bb, &qa);
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cb = node_b.child[b];
                if cb == EMPTY_CHILD {
                    continue;
                }
                let cnt_b = node_b.count[b];
                if !self.dispatch_child_pair(ca, cnt_a, &qa, node_b, b, cb, cnt_b, eps_up, visit) {
                    return false;
                }
            }
        }
        true
    }

    /// Positive-direction ray traversal taking precomputed outward-rounded `f32` inverse-direction
    /// bounds `(inv_lo, inv_hi)` so repeated queries along constant rays skip 6 `f64_to_f32` calls.
    #[inline]
    pub fn traverse_pos_ray_inv32(
        &self,
        p_lo: Vec3,
        p_hi: Vec3,
        inv_lo: [f32; 3],
        inv_hi: [f32; 3],
        mut visit_leaf: impl FnMut(&[u32]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let mut stack = NodeStack::root();
        if !self.f32_dist_safe || !coords_fit_f32(p_lo) || !coords_fit_f32(p_hi) {
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                            return false;
                        }
                    } else {
                        stack.push(c);
                    }
                }
            }
            return true;
        }

        let zero = F32x4::splat(0.0);
        let p_lo_x = F32x4::splat(f64_to_f32_up(p_lo.x));
        let p_lo_y = F32x4::splat(f64_to_f32_up(p_lo.y));
        let p_lo_z = F32x4::splat(f64_to_f32_up(p_lo.z));
        let p_hi_x = F32x4::splat(f64_to_f32_down(p_hi.x));
        let p_hi_y = F32x4::splat(f64_to_f32_down(p_hi.y));
        let p_hi_z = F32x4::splat(f64_to_f32_down(p_hi.z));

        let inv_dx_lo = F32x4::splat(inv_lo[0]);
        let inv_dy_lo = F32x4::splat(inv_lo[1]);
        let inv_dz_lo = F32x4::splat(inv_lo[2]);
        let inv_dx_hi = F32x4::splat(inv_hi[0]);
        let inv_dy_hi = F32x4::splat(inv_hi[1]);
        let inv_dz_hi = F32x4::splat(inv_hi[2]);

        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let tx0 = (F32x4::load_slice(&node.min_x) - p_lo_x) * inv_dx_lo;
            let ty0 = (F32x4::load_slice(&node.min_y) - p_lo_y) * inv_dy_lo;
            let tz0 = (F32x4::load_slice(&node.min_z) - p_lo_z) * inv_dz_lo;
            let tx1 = (F32x4::load_slice(&node.max_x) - p_hi_x) * inv_dx_hi;
            let ty1 = (F32x4::load_slice(&node.max_y) - p_hi_y) * inv_dy_hi;
            let tz1 = (F32x4::load_slice(&node.max_z) - p_hi_z) * inv_dz_hi;
            let tmin = tx0.max(ty0).max(tz0).max(zero);
            let tmax = tx1.min(ty1).min(tz1);
            let mask = tmax.ge(tmin).bitmask();
            if mask == 0 || stack.push_internal_children(node, mask) {
                continue;
            }
            for lane in 0..4 {
                if mask & (1 << lane) == 0 {
                    continue;
                }
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                        return false;
                    }
                } else {
                    stack.push(c);
                }
            }
        }
        true
    }

    /// Traverse all leaf slices hit by an axis-aligned ray starting at `origin` along `+axis`
    /// (`positive == true`) or `-axis` (`positive == false`), where `axis` is `0` (X), `1` (Y),
    /// or `2` (Z), with transverse AABB padding `pad >= 0`.
    ///
    /// `visit_leaf` returns `true` to continue traversal or `false` to abort early (e.g. on first
    /// occluding hit). Returns `false` iff `visit_leaf` aborted early.
    #[inline]
    pub fn traverse_axis_ray(
        &self,
        origin: Vec3,
        axis: usize,
        positive: bool,
        pad: f64,
        mut visit_leaf: impl FnMut(&[u32]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || pad.is_nan() {
            return true;
        }
        let rb = &self.root_aabb;
        let root_hit = match axis {
            0 => {
                origin.y >= rb.min.y - pad
                    && origin.y <= rb.max.y + pad
                    && origin.z >= rb.min.z - pad
                    && origin.z <= rb.max.z + pad
                    && if positive {
                        rb.max.x >= origin.x - pad
                    } else {
                        rb.min.x <= origin.x + pad
                    }
            }
            1 => {
                origin.x >= rb.min.x - pad
                    && origin.x <= rb.max.x + pad
                    && origin.z >= rb.min.z - pad
                    && origin.z <= rb.max.z + pad
                    && if positive {
                        rb.max.y >= origin.y - pad
                    } else {
                        rb.min.y <= origin.y + pad
                    }
            }
            _ => {
                origin.x >= rb.min.x - pad
                    && origin.x <= rb.max.x + pad
                    && origin.y >= rb.min.y - pad
                    && origin.y <= rb.max.y + pad
                    && if positive {
                        rb.max.z >= origin.z - pad
                    } else {
                        rb.min.z <= origin.z + pad
                    }
            }
        };
        if !root_hit {
            return true;
        }

        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        if !self.f32_dist_safe
            || !coords_fit_f32(origin)
            || !pad.is_finite()
            || pad.abs() > F32_DIST_SAFE_LIMIT
        {
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                            return false;
                        }
                    } else {
                        stack.push(c);
                    }
                }
            }
            return true;
        }

        let ox_lo = F32x4::splat(f64_to_f32_down(origin.x - pad));
        let ox_hi = F32x4::splat(f64_to_f32_up(origin.x + pad));
        let oy_lo = F32x4::splat(f64_to_f32_down(origin.y - pad));
        let oy_hi = F32x4::splat(f64_to_f32_up(origin.y + pad));
        let oz_lo = F32x4::splat(f64_to_f32_down(origin.z - pad));
        let oz_hi = F32x4::splat(f64_to_f32_up(origin.z + pad));

        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let hit_mask = match (axis, positive) {
                (0, true) => F32x4::load_slice(&node.max_x)
                    .ge(ox_lo)
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (0, false) => ox_hi
                    .ge(F32x4::load_slice(&node.min_x))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (1, true) => F32x4::load_slice(&node.max_y)
                    .ge(oy_lo)
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (1, false) => oy_hi
                    .ge(F32x4::load_slice(&node.min_y))
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (_, true) => F32x4::load_slice(&node.max_z)
                    .ge(oz_lo)
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y))),
                (_, false) => oz_hi
                    .ge(F32x4::load_slice(&node.min_z))
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y))),
            };
            let mut mask = hit_mask.bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                        return false;
                    }
                } else {
                    stack.push(c);
                }
            }
        }
        true
    }

    /// Walk the BVH against itself so every unordered pair of overlapping leaf slices (padded by
    /// `eps`) is visited exactly once (#823).
    ///
    /// Calls `visit(leaf_a, leaf_b, same_leaf)`. Returning `false` aborts traversal early.
    /// Returns `true` if traversal completed without aborting.
    pub fn for_each_self_overlap_leaf_pair(
        &self,
        eps: f64,
        mut visit: impl FnMut(&[u32], &[u32], bool) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || eps.is_nan() {
            return true;
        }
        #[derive(Clone, Copy)]
        struct LaneBox {
            min_x: f32,
            max_x: f32,
            min_y: f32,
            max_y: f32,
            min_z: f32,
            max_z: f32,
            child: u32,
            count: u32,
        }
        #[inline]
        fn load_lane(node: &BvhNode4, lane: usize) -> LaneBox {
            LaneBox {
                min_x: node.min_x[lane],
                max_x: node.max_x[lane],
                min_y: node.min_y[lane],
                max_y: node.max_y[lane],
                min_z: node.min_z[lane],
                max_z: node.max_z[lane],
                child: node.child[lane],
                count: node.count[lane],
            }
        }
        #[inline]
        fn lane_overlap_mask(a: LaneBox, node_b: &BvhNode4, eps: f64) -> u8 {
            let qmin_x = F32x4::splat(f64_to_f32_down(a.min_x as f64 - eps));
            let qmax_x = F32x4::splat(f64_to_f32_up(a.max_x as f64 + eps));
            let qmin_y = F32x4::splat(f64_to_f32_down(a.min_y as f64 - eps));
            let qmax_y = F32x4::splat(f64_to_f32_up(a.max_y as f64 + eps));
            let qmin_z = F32x4::splat(f64_to_f32_down(a.min_z as f64 - eps));
            let qmax_z = F32x4::splat(f64_to_f32_up(a.max_z as f64 + eps));
            F32x4::load_slice(&node_b.max_x)
                .ge(qmin_x)
                .and(qmax_x.ge(F32x4::load_slice(&node_b.min_x)))
                .and(F32x4::load_slice(&node_b.max_y).ge(qmin_y))
                .and(qmax_y.ge(F32x4::load_slice(&node_b.min_y)))
                .and(F32x4::load_slice(&node_b.max_z).ge(qmin_z))
                .and(qmax_z.ge(F32x4::load_slice(&node_b.min_z)))
                .bitmask()
        }
        enum Task {
            Same(u32),
            Pair(LaneBox, LaneBox),
        }

        let mut stack: Vec<Task> = Vec::with_capacity(64);
        stack.push(Task::Same(0));
        while let Some(task) = stack.pop() {
            match task {
                Task::Same(ni) => {
                    let node = &self.nodes[ni as usize];
                    for a in 0..4usize {
                        if node.child[a] == EMPTY_CHILD {
                            continue;
                        }
                        let la = load_lane(node, a);
                        if la.count > 0 {
                            let s = la.child as usize;
                            let sl = &self.indices[s..s + la.count as usize];
                            if !visit(sl, sl, true) {
                                return false;
                            }
                        } else {
                            stack.push(Task::Same(la.child));
                        }
                        let mut mask = lane_overlap_mask(la, node, eps) & (!((1u8 << (a + 1)) - 1));
                        while mask != 0 {
                            let b = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if node.child[b] != EMPTY_CHILD {
                                stack.push(Task::Pair(la, load_lane(node, b)));
                            }
                        }
                    }
                }
                Task::Pair(a, b) => match (a.count > 0, b.count > 0) {
                    (true, true) => {
                        let sa = a.child as usize;
                        let sb = b.child as usize;
                        let sla = &self.indices[sa..sa + a.count as usize];
                        let slb = &self.indices[sb..sb + b.count as usize];
                        if !visit(sla, slb, false) {
                            return false;
                        }
                    }
                    (true, false) => {
                        let nb = &self.nodes[b.child as usize];
                        let mut mask = lane_overlap_mask(a, nb, eps);
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if nb.child[j] != EMPTY_CHILD {
                                stack.push(Task::Pair(a, load_lane(nb, j)));
                            }
                        }
                    }
                    (false, true) => {
                        let na = &self.nodes[a.child as usize];
                        let mut mask = lane_overlap_mask(b, na, eps);
                        while mask != 0 {
                            let i = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if na.child[i] != EMPTY_CHILD {
                                stack.push(Task::Pair(load_lane(na, i), b));
                            }
                        }
                    }
                    (false, false) => {
                        let na = &self.nodes[a.child as usize];
                        let nb = &self.nodes[b.child as usize];
                        for i in 0..4usize {
                            if na.child[i] == EMPTY_CHILD {
                                continue;
                            }
                            let la = load_lane(na, i);
                            let mut mask = lane_overlap_mask(la, nb, eps);
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if nb.child[j] != EMPTY_CHILD {
                                    stack.push(Task::Pair(la, load_lane(nb, j)));
                                }
                            }
                        }
                    }
                },
            }
        }
        true
    }

    /// Traverse all leaf slices hit by a positive-octant ray (`inv_dir > 0` on all 3 axes) with
    /// pre-shifted origin bounds `p_lo = p + pad`, `p_hi = p - pad`.
    ///
    /// `visit_leaf` returns `true` to continue traversal or `false` to abort early (e.g. on a
    /// grazing ray hit). Returns `false` iff `visit_leaf` aborted early.
    #[inline]
    pub fn traverse_pos_ray(
        &self,
        p_lo: Vec3,
        p_hi: Vec3,
        inv_dir: Vec3,
        mut visit_leaf: impl FnMut(&[u32]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let mut stack = NodeStack::root();
        if !self.f32_dist_safe || !coords_fit_f32(p_lo) || !coords_fit_f32(p_hi) {
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                            return false;
                        }
                    } else {
                        stack.push(c);
                    }
                }
            }
            return true;
        }

        let zero = F32x4::splat(0.0);
        let p_lo_x = F32x4::splat(f64_to_f32_up(p_lo.x));
        let p_lo_y = F32x4::splat(f64_to_f32_up(p_lo.y));
        let p_lo_z = F32x4::splat(f64_to_f32_up(p_lo.z));
        let p_hi_x = F32x4::splat(f64_to_f32_down(p_hi.x));
        let p_hi_y = F32x4::splat(f64_to_f32_down(p_hi.y));
        let p_hi_z = F32x4::splat(f64_to_f32_down(p_hi.z));

        let inv_dx_lo = F32x4::splat(f64_to_f32_down(inv_dir.x * (1.0 - 2.0e-6)));
        let inv_dy_lo = F32x4::splat(f64_to_f32_down(inv_dir.y * (1.0 - 2.0e-6)));
        let inv_dz_lo = F32x4::splat(f64_to_f32_down(inv_dir.z * (1.0 - 2.0e-6)));
        let inv_dx_hi = F32x4::splat(f64_to_f32_up(inv_dir.x * (1.0 + 2.0e-6)));
        let inv_dy_hi = F32x4::splat(f64_to_f32_up(inv_dir.y * (1.0 + 2.0e-6)));
        let inv_dz_hi = F32x4::splat(f64_to_f32_up(inv_dir.z * (1.0 + 2.0e-6)));

        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            // Since `inv_d*_lo > 0`, clamping `tmin` to `0.0` once after the 3 multiplies is
            // bit-identical to clamping each `(min - p_lo)` before multiplying, saving 2 vector ops/node.
            let tx0 = (F32x4::load_slice(&node.min_x) - p_lo_x) * inv_dx_lo;
            let ty0 = (F32x4::load_slice(&node.min_y) - p_lo_y) * inv_dy_lo;
            let tz0 = (F32x4::load_slice(&node.min_z) - p_lo_z) * inv_dz_lo;
            let tx1 = (F32x4::load_slice(&node.max_x) - p_hi_x) * inv_dx_hi;
            let ty1 = (F32x4::load_slice(&node.max_y) - p_hi_y) * inv_dy_hi;
            let tz1 = (F32x4::load_slice(&node.max_z) - p_hi_z) * inv_dz_hi;
            let tmin = tx0.max(ty0).max(tz0).max(zero);
            let tmax = tx1.min(ty1).min(tz1);
            let mask = tmax.ge(tmin).bitmask();
            if mask == 0 || stack.push_internal_children(node, mask) {
                continue;
            }
            // Check the four lanes in order without repeatedly decoding the next hit.
            for lane in 0..4 {
                if mask & (1 << lane) == 0 {
                    continue;
                }
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                        return false;
                    }
                } else {
                    stack.push(c);
                }
            }
        }
        true
    }

    /// Branch-and-bound closest-distance traversal against `query`, ordered nearest-child-first.
    ///
    /// When `allow_equal` is `false`, prunes subtrees with lower-bound `d2 >= *best_d2`; when `true`,
    /// prunes subtrees with `d2 > *best_d2`. `visit_leaf` may tighten `*best_d2` and return `true`
    /// to stop immediately (e.g. exact `d2 == 0.0` contact or threshold hit).
    pub fn traverse_closest(
        &self,
        query: &Aabb,
        best_d2: &mut f64,
        allow_equal: bool,
        mut visit_leaf: impl FnMut(&[u32], &mut f64) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || !query.is_valid() {
            return false;
        }
        let root_d2 = aabb_dist_sq_f64(query, &self.root_aabb);
        if if allow_equal {
            root_d2 > *best_d2
        } else {
            root_d2 >= *best_d2
        } {
            return false;
        }

        let use_simd = self.f32_dist_safe && aabb_fits_f32(query);
        let zero = F32x4::splat(0.0);
        // Scale down by `1 - 8*eps_f32` so `(d2_f32 as f64)` is strictly a lower bound on exact `f64` squared distance.
        let lb_scale = F32x4::splat(1.0 - 8.0 * f32::EPSILON);
        let qmin_x = F32x4::splat(f64_to_f32_down(query.min.x));
        let qmax_x = F32x4::splat(f64_to_f32_up(query.max.x));
        let qmin_y = F32x4::splat(f64_to_f32_down(query.min.y));
        let qmax_y = F32x4::splat(f64_to_f32_up(query.max.y));
        let qmin_z = F32x4::splat(f64_to_f32_down(query.min.z));
        let qmax_z = F32x4::splat(f64_to_f32_up(query.max.z));

        let mut stack: SmallVec<[(u32, f64); 64]> = SmallVec::new();
        stack.push((0, root_d2));
        while let Some((ni, node_d2)) = stack.pop() {
            if if allow_equal {
                node_d2 > *best_d2
            } else {
                node_d2 >= *best_d2
            } {
                continue;
            }
            let node = &self.nodes[ni as usize];
            let d2_lanes: [f64; 4] = if use_simd {
                let dx = (F32x4::load_slice(&node.min_x) - qmax_x)
                    .max(qmin_x - F32x4::load_slice(&node.max_x))
                    .max(zero);
                let dy = (F32x4::load_slice(&node.min_y) - qmax_y)
                    .max(qmin_y - F32x4::load_slice(&node.max_y))
                    .max(zero);
                let dz = (F32x4::load_slice(&node.min_z) - qmax_z)
                    .max(qmin_z - F32x4::load_slice(&node.max_z))
                    .max(zero);
                let d2 = (dx * dx + dy * dy + dz * dz) * lb_scale;
                d2.to_array().map(f64::from)
            } else {
                [0.0; 4]
            };

            let mut internal: SmallVec<[(u32, f64); 4]> = SmallVec::new();
            for (lane, &lb) in d2_lanes.iter().enumerate() {
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                if if allow_equal {
                    lb > *best_d2
                } else {
                    lb >= *best_d2
                } {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if visit_leaf(&self.indices[s..s + cnt as usize], best_d2) {
                        return true;
                    }
                } else {
                    internal.push((c, lb));
                }
            }

            // Push farthest internal children first so the closest child pops next, re-filtering
            // against any `*best_d2` improvement discovered in sibling leaves above.
            sort_farthest_first(&mut internal);
            for (c, lb) in internal {
                if if allow_equal {
                    lb <= *best_d2
                } else {
                    lb < *best_d2
                } {
                    stack.push((c, lb));
                }
            }
        }
        false
    }

    /// Dual-tree branch-and-bound closest-pair traversal between `self` and `other`.
    /// Visits leaf pairs `(leaf_a, leaf_b)` in best-first lower-bound order, pruning any subtree
    /// pair whose conservative squared AABB distance is `>= *best_d2`. Stops immediately when
    /// `visit_leaves` returns `true` (e.g. exact contact `d2 == 0.0`) or the queue lower bound
    /// reaches `*best_d2`.
    pub fn traverse_closest_pair(
        &self,
        other: &Bvh4,
        best_d2: &mut f64,
        mut visit_leaves: impl FnMut(&[u32], &[u32], &mut f64) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || other.nodes.is_empty() {
            return false;
        }
        // Pack Ref4 into u64: Node(idx) has high 32 bits == 0; Leaf(start, cnt) has cnt > 0 in high 32 bits.
        // Parent reference `pa`/`pb`: `u32::MAX` for root, else `(parent_node << 2) | lane`.
        // Total Entry size = 32 bytes (down from 152 bytes) -> 2 entries per cache line!
        #[derive(Clone, Copy)]
        struct Entry {
            lb: f64,
            a: u64,
            b: u64,
            pa: u32,
            pb: u32,
        }
        impl PartialEq for Entry {
            fn eq(&self, other: &Self) -> bool {
                self.lb.to_bits() == other.lb.to_bits()
            }
        }
        impl Eq for Entry {}
        impl PartialOrd for Entry {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Entry {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.lb.total_cmp(&self.lb)
            }
        }

        #[inline(always)]
        fn pack_ref(c: u32, cnt: u32) -> u64 {
            (c as u64) | ((cnt as u64) << 32)
        }
        #[inline(always)]
        fn aabb_to_f32_outward(bb: &Aabb) -> [f32; 6] {
            [
                f64_to_f32_down(bb.min.x),
                f64_to_f32_down(bb.min.y),
                f64_to_f32_down(bb.min.z),
                f64_to_f32_up(bb.max.x),
                f64_to_f32_up(bb.max.y),
                f64_to_f32_up(bb.max.z),
            ]
        }
        #[inline(always)]
        fn get_bb32(bvh: &Bvh4, pref: u32, root32: [f32; 6]) -> [f32; 6] {
            if pref == u32::MAX {
                root32
            } else {
                let node = &bvh.nodes[(pref >> 2) as usize];
                let lane = (pref & 3) as usize;
                [
                    node.min_x[lane],
                    node.min_y[lane],
                    node.min_z[lane],
                    node.max_x[lane],
                    node.max_y[lane],
                    node.max_z[lane],
                ]
            }
        }
        #[inline(always)]
        fn bb_ext32(b: &[f32; 6]) -> f32 {
            (b[3] - b[0]) + (b[4] - b[1]) + (b[5] - b[2])
        }
        #[inline(always)]
        fn lanes_lb(node: &BvhNode4, obb: &[f32; 6], use_simd: bool, lb_scale: F32x4) -> [f64; 4] {
            if !use_simd {
                return [0.0; 4];
            }
            let zero = F32x4::splat(0.0);
            let qmin_x = F32x4::splat(obb[0]);
            let qmin_y = F32x4::splat(obb[1]);
            let qmin_z = F32x4::splat(obb[2]);
            let qmax_x = F32x4::splat(obb[3]);
            let qmax_y = F32x4::splat(obb[4]);
            let qmax_z = F32x4::splat(obb[5]);
            let dx = (F32x4::load_slice(&node.min_x) - qmax_x)
                .max(qmin_x - F32x4::load_slice(&node.max_x))
                .max(zero);
            let dy = (F32x4::load_slice(&node.min_y) - qmax_y)
                .max(qmin_y - F32x4::load_slice(&node.max_y))
                .max(zero);
            let dz = (F32x4::load_slice(&node.min_z) - qmax_z)
                .max(qmin_z - F32x4::load_slice(&node.max_z))
                .max(zero);
            ((dx * dx + dy * dy + dz * dz) * lb_scale)
                .to_array()
                .map(f64::from)
        }

        let root_lb = aabb_dist_sq_f64(&self.root_aabb, &other.root_aabb);
        if root_lb >= *best_d2 {
            return false;
        }
        let use_simd = self.f32_dist_safe
            && other.f32_dist_safe
            && aabb_fits_f32(&self.root_aabb)
            && aabb_fits_f32(&other.root_aabb)
            && self.nodes.len() < (u32::MAX >> 2) as usize
            && other.nodes.len() < (u32::MAX >> 2) as usize;
        let lb_scale = F32x4::splat(1.0 - 8.0 * f32::EPSILON);
        let root_a32 = aabb_to_f32_outward(&self.root_aabb);
        let root_b32 = aabb_to_f32_outward(&other.root_aabb);

        let mut heap = std::collections::BinaryHeap::with_capacity(64);
        heap.push(Entry {
            lb: if use_simd { root_lb } else { 0.0 },
            a: 0,
            b: 0,
            pa: u32::MAX,
            pb: u32::MAX,
        });

        while let Some(e) = heap.pop() {
            if e.lb >= *best_d2 {
                break;
            }
            let ca = (e.a >> 32) as u32;
            let cb = (e.b >> 32) as u32;
            let ia = e.a as u32;
            let ib = e.b as u32;
            if ca > 0 && cb > 0 {
                let la = &self.indices[ia as usize..(ia + ca) as usize];
                let lb_slice = &other.indices[ib as usize..(ib + cb) as usize];
                if visit_leaves(la, lb_slice, best_d2) {
                    return true;
                }
                continue;
            }
            let expand_a = if cb > 0 {
                true
            } else if ca > 0 {
                false
            } else {
                let bba = get_bb32(self, e.pa, root_a32);
                let bbb = get_bb32(other, e.pb, root_b32);
                bb_ext32(&bba) >= bb_ext32(&bbb)
            };
            if expand_a {
                let node = &self.nodes[ia as usize];
                let bbb = get_bb32(other, e.pb, root_b32);
                let lbs = lanes_lb(node, &bbb, use_simd, lb_scale);
                let p_base = ia << 2;
                for (lane, &lb) in lbs.iter().enumerate() {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD || lb >= *best_d2 {
                        continue;
                    }
                    let cnt = node.count[lane];
                    heap.push(Entry {
                        lb,
                        a: pack_ref(c, cnt),
                        b: e.b,
                        pa: p_base | (lane as u32),
                        pb: e.pb,
                    });
                }
            } else {
                let node = &other.nodes[ib as usize];
                let bba = get_bb32(self, e.pa, root_a32);
                let lbs = lanes_lb(node, &bba, use_simd, lb_scale);
                let p_base = ib << 2;
                for (lane, &lb) in lbs.iter().enumerate() {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD || lb >= *best_d2 {
                        continue;
                    }
                    let cnt = node.count[lane];
                    heap.push(Entry {
                        lb,
                        a: e.a,
                        b: pack_ref(c, cnt),
                        pa: e.pa,
                        pb: p_base | (lane as u32),
                    });
                }
            }
        }
        false
    }

    /// Nearest-hit ordered ray traversal for arbitrary normalized `dir` (positive, negative, or
    /// zero components) and AABB padding `pad`. `visit_leaf` updates `*best_t` when closer hits are found.
    pub fn traverse_ray_ordered(
        &self,
        origin: Vec3,
        dir: Vec3,
        pad: f64,
        best_t: &mut f64,
        mut visit_leaf: impl FnMut(&[u32], &mut f64),
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let Some(root_tmin) = ray_aabb_tmin_f64(origin, dir, &self.root_aabb, *best_t, pad) else {
            return;
        };

        let use_simd =
            self.f32_dist_safe && coords_fit_f32(origin) && pad.is_finite() && pad.abs() <= F32_DIST_SAFE_LIMIT;
        let zero = F32x4::splat(0.0);
        let all_true = zero.ge(zero);

        let axes = [
            RayAxisPrep::new(origin.x, dir.x, pad),
            RayAxisPrep::new(origin.y, dir.y, pad),
            RayAxisPrep::new(origin.z, dir.z, pad),
        ];

        let mut stack: SmallVec<[(u32, f64); 64]> = SmallVec::new();
        stack.push((0, root_tmin));
        while let Some((ni, node_tmin)) = stack.pop() {
            if node_tmin > *best_t {
                continue;
            }
            let node = &self.nodes[ni as usize];
            if !use_simd {
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        visit_leaf(&self.indices[s..s + cnt as usize], best_t);
                    } else {
                        stack.push((c, 0.0));
                    }
                }
                continue;
            }

            let best_f32 = if *best_t >= (f32::MAX as f64) {
                F32x4::splat(f32::INFINITY)
            } else {
                F32x4::splat(f64_to_f32_up(*best_t))
            };

            let mut tmin = zero;
            let mut tmax = best_f32;
            let mut ok_mask: Mask32x4 = all_true;

            for (axis_prep, (min_arr, max_arr)) in axes.iter().zip([
                (&node.min_x, &node.max_x),
                (&node.min_y, &node.max_y),
                (&node.min_z, &node.max_z),
            ]) {
                let bmin = F32x4::load_slice(min_arr);
                let bmax = F32x4::load_slice(max_arr);
                match *axis_prep {
                    RayAxisPrep::Planar { o_lo, o_hi } => {
                        ok_mask = ok_mask.and(bmax.ge(o_lo)).and(o_hi.ge(bmin));
                    }
                    RayAxisPrep::Pos {
                        o_near,
                        o_far,
                        inv_lo,
                        inv_hi,
                    } => {
                        let t0 = (bmin - o_near).max(zero) * inv_lo;
                        let t1 = (bmax - o_far) * inv_hi;
                        tmin = tmin.max(t0);
                        tmax = tmax.min(t1);
                    }
                    RayAxisPrep::Neg {
                        o_near,
                        o_far,
                        inv_lo,
                        inv_hi,
                    } => {
                        let t0 = (o_near - bmax).max(zero) * inv_lo;
                        let t1 = (o_far - bmin) * inv_hi;
                        tmin = tmin.max(t0);
                        tmax = tmax.min(t1);
                    }
                }
            }

            let hit_mask = ok_mask.and(tmax.ge(tmin)).and(best_f32.ge(tmin));
            let mut mask = hit_mask.bitmask();
            if mask == 0 {
                continue;
            }
            let tmin_lanes = tmin.to_array();
            let mut internal: SmallVec<[(u32, f64); 4]> = SmallVec::new();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let lb = tmin_lanes[lane] as f64;
                if lb > *best_t {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    visit_leaf(&self.indices[s..s + cnt as usize], best_t);
                } else {
                    internal.push((c, lb));
                }
            }
            sort_farthest_first(&mut internal);
            for (c, lb) in internal {
                if lb <= *best_t {
                    stack.push((c, lb));
                }
            }
        }
    }
}

/// Stable descending sort of at most four `(child, lower bound)` entries.
#[inline]
fn sort_farthest_first(lanes: &mut [(u32, f64)]) {
    for i in 1..lanes.len() {
        let mut j = i;
        while j > 0 && lanes[j].1.total_cmp(&lanes[j - 1].1).is_gt() {
            lanes.swap(j, j - 1);
            j -= 1;
        }
    }
}

#[derive(Clone, Copy)]
enum RayAxisPrep {
    Planar {
        o_lo: F32x4,
        o_hi: F32x4,
    },
    Pos {
        o_near: F32x4,
        o_far: F32x4,
        inv_lo: F32x4,
        inv_hi: F32x4,
    },
    Neg {
        o_near: F32x4,
        o_far: F32x4,
        inv_lo: F32x4,
        inv_hi: F32x4,
    },
}

impl RayAxisPrep {
    #[inline]
    fn new(o: f64, d: f64, pad: f64) -> Self {
        if d.abs() < 1e-15 {
            Self::Planar {
                o_lo: F32x4::splat(f64_to_f32_down(o - pad)),
                o_hi: F32x4::splat(f64_to_f32_up(o + pad)),
            }
        } else if d > 0.0 {
            let inv = 1.0 / d;
            Self::Pos {
                o_near: F32x4::splat(f64_to_f32_up(o + pad)),
                o_far: F32x4::splat(f64_to_f32_down(o - pad)),
                inv_lo: F32x4::splat(f64_to_f32_down(inv * (1.0 - 2.0e-6))),
                inv_hi: F32x4::splat(f64_to_f32_up(inv * (1.0 + 2.0e-6))),
            }
        } else {
            let neg_inv = 1.0 / (-d);
            Self::Neg {
                o_near: F32x4::splat(f64_to_f32_down(o - pad)),
                o_far: F32x4::splat(f64_to_f32_up(o + pad)),
                inv_lo: F32x4::splat(f64_to_f32_down(neg_inv * (1.0 - 2.0e-6))),
                inv_hi: F32x4::splat(f64_to_f32_up(neg_inv * (1.0 + 2.0e-6))),
            }
        }
    }
}

#[inline]
fn aabb_dist_sq_f64(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn ray_aabb_tmin_f64(origin: Vec3, dir: Vec3, bb: &Aabb, best_t: f64, pad: f64) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = best_t;
    for (o, d, bmin, bmax) in [
        (origin.x, dir.x, bb.min.x, bb.max.x),
        (origin.y, dir.y, bb.min.y, bb.max.y),
        (origin.z, dir.z, bb.min.z, bb.max.z),
    ] {
        if d.abs() < 1e-15 {
            if o < bmin - pad || o > bmax + pad {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (bmin - pad - o) * inv;
            let mut t1 = (bmax + pad - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    (tmin <= best_t).then_some(tmin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outward_rounding_is_tight_at_float_boundaries() {
        for f in [0.0f32, -0.0, f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(f64_to_f32_down(f as f64).to_bits(), f.to_bits());
            assert_eq!(f64_to_f32_up(f as f64).to_bits(), f.to_bits());
        }
        for (v, lo, hi) in [
            (1e-300, 0.0, f32::from_bits(1)),
            (1.0 + f64::EPSILON, 1.0, 1.0 + f32::EPSILON),
            (1e60, f32::MAX, f32::INFINITY),
        ] {
            assert_eq!(f64_to_f32_down(v).to_bits(), lo.to_bits());
            assert_eq!(f64_to_f32_up(v).to_bits(), hi.to_bits());
            assert_eq!(f64_to_f32_down(-v).to_bits(), (-hi).to_bits());
            assert_eq!(f64_to_f32_up(-v).to_bits(), (-lo).to_bits());
        }
    }

    #[test]
    fn overlap_and_ray_preserve_leaf_order_for_every_internal_hit_mask() {
        let bb = Aabb { min: Vec3::ZERO, max: Vec3::splat(1.0) };
        // Four internal children, each covering four consecutive four-index leaves.
        let mut bvh = Bvh4::build(64, |_| bb, |_| Vec3::ZERO);
        assert_eq!(bvh.nodes[0].count, [0; 4]);
        let mut hits = Vec::new();
        let check_ray = |tree: &Bvh4, expected: &[u32]| {
            let dir = Vec3::splat(1.0);
            let mut visited = Vec::new();
            let complete = tree.traverse_pos_ray(-dir, -dir, dir, |leaf| {
                visited.extend_from_slice(leaf);
                true
            });
            assert!(complete);
            assert_eq!(visited, expected);
            visited.clear();
            let complete = tree.traverse_pos_ray(-dir, -dir, dir, |leaf| {
                visited.extend_from_slice(leaf);
                false
            });
            assert_eq!(complete, expected.is_empty());
            assert_eq!(visited, &expected[..expected.len().min(4)]);
        };
        for mask in 0u8..16 {
            for lane in 0..4 {
                bvh.nodes[0].min_x[lane] = if mask & (1 << lane) != 0 { 0.0 } else { 2.0 };
                bvh.nodes[0].max_x[lane] = bvh.nodes[0].min_x[lane] + 1.0;
            }
            bvh.query_aabb(&bb, 0.0, &mut hits);
            let expected = bvh
                .indices
                .chunks_exact(16)
                .enumerate()
                .rev()
                .filter(|(lane, _)| mask & (1 << lane) != 0)
                .flat_map(|(_, indices)| indices.iter().copied());
            assert!(hits.iter().copied().eq(expected), "mask {mask:04b}");
            check_ray(&bvh, &hits);
        }
        // Even if the bounds hit, an empty child must never be pushed.
        bvh.nodes[0].child[2] = EMPTY_CHILD;
        bvh.query_aabb(&bb, 0.0, &mut hits);
        assert_eq!(
            hits,
            [&bvh.indices[48..], &bvh.indices[16..32], &bvh.indices[..16]].concat()
        );
        check_ray(&bvh, &hits);
    }

    #[test]
    fn ray_resumes_pending_sibling_after_single_child_descent() {
        let bb = Aabb {
            min: Vec3::ZERO,
            max: Vec3::splat(1.0),
        };
        let mut bvh = Bvh4::build(256, |_| bb, |_| Vec3::ZERO);
        // Visit root lane 3 first, leaving lane 0 pending. Each subtree
        // has just one hit, covering four leaves of four indices each.
        let first = bvh.nodes[0].child[3] as usize;
        let pending = bvh.nodes[0].child[0] as usize;
        for (node, mask) in [(0, 0b1001), (first, 0b0100), (pending, 0b0010)] {
            for lane in 0..4 {
                if mask & (1 << lane) == 0 {
                    bvh.nodes[node].min_x[lane] = 2.0;
                    bvh.nodes[node].max_x[lane] = 3.0;
                }
            }
        }
        let dir = Vec3::splat(1.0);
        let expected = [&bvh.indices[224..240], &bvh.indices[16..32]].concat();
        for limit in [4, 5, 9] {
            let mut visited = Vec::new();
            let complete = bvh.traverse_pos_ray(-dir, -dir, dir, |leaf| {
                visited.extend_from_slice(leaf);
                visited.len() < limit * 4
            });
            assert_eq!(complete, limit > 8);
            assert_eq!(visited, expected[..(limit * 4).min(expected.len())]);
        }
    }

    #[test]
    fn mixed_ray_lanes_preserve_leaf_order_and_early_exit() {
        let dir = Vec3::splat(1.0);
        let bb = Aabb { min: Vec3::ZERO, max: dir };
        let mut bvh = Bvh4::build(64, |_| bb, |_| Vec3::ZERO);
        // Replace two subtrees with their first leaf. Direct hits are visited
        // immediately, then the stack returns the remaining subtrees in reverse.
        for lane in [0, 2] {
            bvh.nodes[0].child[lane] = (lane * 16) as u32;
            bvh.nodes[0].count[lane] = 4;
        }
        for mask in 0u8..16 {
            for lane in 0..4 {
                bvh.nodes[0].min_x[lane] = if mask & (1 << lane) != 0 { 0.0 } else { 2.0 };
                bvh.nodes[0].max_x[lane] = bvh.nodes[0].min_x[lane] + 1.0;
            }
            let mut expected = Vec::new();
            for lane in [0, 2, 3, 1] {
                if mask & (1 << lane) != 0 {
                    let start = lane * 16;
                    let len = if lane % 2 == 0 { 4 } else { 16 };
                    expected.extend(bvh.indices[start..start + len].chunks_exact(4));
                }
            }
            for limit in 1..=expected.len() + 1 {
                let mut visits = 0;
                let complete = bvh.traverse_pos_ray(-dir, -dir, dir, |leaf| {
                    assert_eq!(leaf, expected[visits]);
                    visits += 1;
                    visits < limit
                });
                assert_eq!(visits, expected.len().min(limit));
                assert_eq!(complete, expected.len() < limit);
            }
        }
    }

    #[test]
    fn median_on_each_axis_orders_signed_zero_then_primitive_index() {
        for axis in 0..3 {
            let centers = [-0.0, 0.0, 1.0, -0.0, -1.0, 0.0, -0.0, 0.0].map(|value| {
                let mut coords = [0.0; 3];
                coords[axis] = value;
                Vec3::from_array(coords)
            });
            let mut items: Vec<BuildItem> = [7u32, 6, 5, 4, 3, 2, 1, 0]
                .into_iter()
                .map(|idx| {
                    let c = centers[idx as usize];
                    BuildItem {
                        k: [f64_to_ord_u64(c.x), f64_to_ord_u64(c.y), f64_to_ord_u64(c.z)],
                        idx,
                    }
                })
                .collect();
            let mid = Bvh4::partition_2way(&mut items);
            let mut indices: Vec<u32> = items.into_iter().map(|it| it.idx).collect();
            // The three negative zeros precede every positive zero. Index 1
            // wins the tie among positive zeros even with reversed input.
            assert_eq!(mid, 4);
            assert_eq!(indices[mid], 1);
            indices[..mid].sort_unstable();
            assert_eq!(indices[..mid], [0, 3, 4, 6]);
        }
    }

    #[test]
    fn tied_centers_visit_each_primitive_once_even_when_every_lane_hits() {
        let bb = Aabb { min: Vec3::ZERO, max: Vec3::splat(1.0) };
        // Trees of size 4, 8, 12 and 16 cover every leaf copy length.
        for len in [0, 1, 2, 3, 4, 5, 8, 12, 16, 17, 65, 4097] {
            let calls = std::cell::Cell::new(0);
            let bvh = Bvh4::build(len, |_| bb, |_| {
                calls.set(calls.get() + 1);
                Vec3::ZERO
            });
            assert_eq!(calls.get(), if len > 4 { len } else { 0 });
            let mut hits = Vec::new();
            bvh.query_aabb(&bb, 0.0, &mut hits);
            let mut ray_hits = Vec::new();
            let dir = Vec3::splat(1.0);
            assert!(bvh.traverse_pos_ray(-dir, -dir, dir, |leaf| {
                ray_hits.extend_from_slice(leaf);
                true
            }));
            assert_eq!(hits, ray_hits);
            hits.sort_unstable();
            assert!(hits.into_iter().eq(0..len as u32));
        }
    }

    #[test]
    fn outward_f32_rounding_encloses_exact_f64_across_scales() {
        let samples = [
            0.0,
            -0.0,
            1.0e-300,
            -1.0e-300,
            1.0e-45,
            -1.0e-45,
            1.0 / 3.0,
            -1.0 / 3.0,
            std::f64::consts::PI,
            -std::f64::consts::PI,
            1.0e20,
            -1.0e20,
            1.0e60,
            -1.0e60,
        ];
        for v in samples {
            let lo = f64_to_f32_down(v) as f64;
            let hi = f64_to_f32_up(v) as f64;
            assert!(lo <= v, "down({v}) = {lo} > {v}");
            assert!(hi >= v, "up({v}) = {hi} < {v}");
        }
    }

    #[test]
    fn bvh4_overlap_and_closest_match_brute_force() {
        let boxes: Vec<Aabb> = (0..97)
            .map(|i| {
                let x = ((i * 37) % 29) as f64 * 0.5 - 7.0;
                let y = ((i * 53) % 31) as f64 * 0.5 - 7.5;
                let z = ((i * 71) % 23) as f64 * 0.5 - 5.5;
                Aabb {
                    min: Vec3::new(x, y, z),
                    max: Vec3::new(x + 0.45, y + 0.35, z + 0.55),
                }
            })
            .collect();
        let bvh = Bvh4::build(
            boxes.len(),
            |i| boxes[i],
            |i| boxes[i].min + boxes[i].max,
        );

        let q = Aabb {
            min: Vec3::new(-2.1, -1.8, -3.0),
            max: Vec3::new(3.2, 2.4, 1.7),
        };
        let mut cands = Vec::new();
        bvh.query_aabb(&q, 1e-4, &mut cands);
        for (i, bb) in boxes.iter().enumerate() {
            if bb.overlaps(&q, 1e-4) {
                assert!(
                    cands.contains(&(i as u32)),
                    "Bvh4 missed overlapping box {i}"
                );
            }
        }

        let probe = Aabb {
            min: Vec3::new(4.123, -3.456, 2.789),
            max: Vec3::new(4.123, -3.456, 2.789),
        };
        let exact_best = boxes
            .iter()
            .map(|bb| aabb_dist_sq_f64(&probe, bb))
            .fold(f64::INFINITY, f64::min);
        let mut bvh_best = f64::INFINITY;
        bvh.traverse_closest(&probe, &mut bvh_best, false, |leaf, best| {
            for &idx in leaf {
                let d2 = aabb_dist_sq_f64(&probe, &boxes[idx as usize]);
                if d2 < *best {
                    *best = d2;
                }
            }
            false
        });
        assert!(
            (bvh_best - exact_best).abs() <= 1e-12,
            "bvh_best={bvh_best} exact_best={exact_best}"
        );
    }

    #[test]
    fn f64_to_ord_u64_matches_total_cmp() {
        let vals = [
            f64::from_bits(0xffff_ffff_ffff_ffff),
            f64::from_bits(0xfff8_0000_0000_0000),
            f64::NEG_INFINITY,
            -1e300,
            -1.0,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x8000_0000_0000_0001),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            1e300,
            f64::INFINITY,
            f64::NAN,
            f64::from_bits(0x7fff_ffff_ffff_ffff),
        ];
        for &a in &vals {
            assert_eq!(ord_u64_to_f64(f64_to_ord_u64(a)).to_bits(), a.to_bits());
            for &b in &vals {
                assert_eq!(
                    f64_to_ord_u64(a).cmp(&f64_to_ord_u64(b)),
                    a.total_cmp(&b),
                    "a={a:?} b={b:?}"
                );
            }
        }
    }

    #[test]
    fn bvh4_self_overlap_matches_brute_force_with_no_duplicates() {
        use std::collections::HashSet;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) * 10.0 - 5.0
        };
        let boxes: Vec<Aabb> = (0..180)
            .map(|_| {
                let x = next_f();
                let y = next_f();
                let z = next_f();
                let r = 0.25 + (next_f() + 5.0) * 0.04;
                Aabb {
                    min: Vec3::new(x - r, y - r, z - r),
                    max: Vec3::new(x + r, y + r, z + r),
                }
            })
            .collect();
        let bvh = Bvh4::build(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let eps = 1e-3;
        let mut seen = HashSet::new();
        let ok = bvh.for_each_self_overlap(eps, |i, j| {
            assert_ne!(i, j, "self-pair emitted");
            let pair = if i < j { (i, j) } else { (j, i) };
            assert!(seen.insert(pair), "duplicate pair {pair:?}");
            true
        });
        assert!(ok);
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                if boxes[i].overlaps(&boxes[j], eps) {
                    assert!(
                        seen.contains(&(i as u32, j as u32)),
                        "missed overlapping pair ({i}, {j})"
                    );
                }
            }
        }
    }

    #[test]
    fn f32_next_up_bits_and_pad_conservative() {
        assert_eq!(f32_next_up_bits(0x0000_0000), 0x0000_0001);
        assert_eq!(f32_next_up_bits(0x8000_0000), 0x0000_0001);
        assert_eq!(f32_next_up_bits(0x8000_0001), 0x8000_0000);
        assert_eq!(f32_next_up_bits(0x7f7f_ffff), 0x7f80_0000);
        assert_eq!(f32_next_up_bits(0x7f80_0000), 0x7f80_0000);
        assert_eq!(f32_next_up_bits(0xff80_0000), 0xff80_0000);
        assert_eq!(f32_next_up_bits(0x7fc0_1234), 0x7fc0_1234);
        assert_eq!(f32_next_up_bits(0xffc0_1234), 0xffc0_1234);

        let samples: [f32; 12] = [
            0.0, -0.0, 1.0, -1.0, 1e-30, -1e-30, 1e10, -1e10,
            f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::MAX, f32::MIN,
        ];
        let epsilons: [f64; 5] = [0.0, 1e-45, 1e-12, 1e-7, 0.25];
        for &x in &samples {
            for &eps in &epsilons {
                let eu = f64_to_f32_up(eps);
                let up = f32_pad_up(x, eu);
                let dn = f32_pad_down(x, eu);
                assert!(f64::from(up) >= f64::from(x) + eps, "x={x} eps={eps} up={up}");
                assert!(f64::from(dn) <= f64::from(x) - eps, "x={x} eps={eps} dn={dn}");
            }
        }
        assert_eq!(f32_pad_up(f32::NEG_INFINITY, 1e-3), f32::NEG_INFINITY);
        assert_eq!(f32_pad_down(f32::INFINITY, 1e-3), f32::INFINITY);
    }

    #[test]
    fn build_handles_small_and_exact_leaf_counts() {
        for n in 0..=9 {
            let boxes: Vec<Aabb> = (0..n)
                .map(|i| Aabb {
                    min: Vec3::new(i as f64, 0.0, 0.0),
                    max: Vec3::new(i as f64 + 0.5, 1.0, 1.0),
                })
                .collect();
            let bvh = Bvh4::build(n, |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
            assert_eq!(bvh.indices.len(), n);
            let mut hits = Vec::new();
            bvh.for_each_aabb_overlap(&bvh.root_aabb, 0.0, |leaf| hits.extend_from_slice(leaf));
            hits.sort_unstable();
            assert_eq!(hits, (0..n as u32).collect::<Vec<_>>());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn build_parallel_and_self_overlap_parallel_match_sequential() {
        let mut seed = 0x517cc1b727220a95u64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / ((1u64 << 31) as f64) * 10.0 - 5.0
        };
        let boxes: Vec<Aabb> = (0..1_600)
            .map(|_| {
                let x = next_f();
                let y = next_f();
                let z = next_f();
                let r = 0.2 + (next_f() + 5.0) * 0.02;
                Aabb {
                    min: Vec3::new(x - r, y - r, z - r),
                    max: Vec3::new(x + r, y + r, z + r),
                }
            })
            .collect();
        for n in [1_023usize, 1_024, 1_600] {
            let b = &boxes[..n];
            let seq = Bvh4::build(n, |i| b[i], |i| (b[i].min + b[i].max) * 0.5);
            let par = Bvh4::build_parallel(n, |i| b[i], |i| (b[i].min + b[i].max) * 0.5);
            assert_eq!(seq.indices, par.indices, "n={n}");
            assert_eq!(seq.nodes.len(), par.nodes.len(), "n={n}");
            assert_eq!(seq.root_aabb.min, par.root_aabb.min, "n={n}");
            assert_eq!(seq.root_aabb.max, par.root_aabb.max, "n={n}");
            for (a, b) in seq.nodes.iter().zip(par.nodes.iter()) {
                assert_eq!(a.child, b.child, "n={n}");
                assert_eq!(a.count, b.count, "n={n}");
                assert_eq!(a.min_x.map(f32::to_bits), b.min_x.map(f32::to_bits), "n={n}");
                assert_eq!(a.max_x.map(f32::to_bits), b.max_x.map(f32::to_bits), "n={n}");
                assert_eq!(a.min_y.map(f32::to_bits), b.min_y.map(f32::to_bits), "n={n}");
                assert_eq!(a.max_y.map(f32::to_bits), b.max_y.map(f32::to_bits), "n={n}");
                assert_eq!(a.min_z.map(f32::to_bits), b.min_z.map(f32::to_bits), "n={n}");
                assert_eq!(a.max_z.map(f32::to_bits), b.max_z.map(f32::to_bits), "n={n}");
            }
        }
        let seq = Bvh4::build(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let par =
            Bvh4::build_parallel(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);

        let eps = 1e-3;
        let mut seq_pairs = std::collections::HashSet::new();
        seq.for_each_self_overlap(eps, |i, j| {
            let p = if i < j { (i, j) } else { (j, i) };
            assert!(seq_pairs.insert(p));
            true
        });
        let par_pairs = std::sync::Mutex::new(std::collections::HashSet::new());
        let (aborted, count) = par.for_each_self_overlap_parallel(eps, |i, j| {
            let p = if i < j { (i, j) } else { (j, i) };
            assert!(par_pairs.lock().unwrap().insert(p), "duplicate parallel pair {p:?}");
            true
        });
        assert!(!aborted);
        assert_eq!(count as usize, seq_pairs.len());
        assert_eq!(par_pairs.into_inner().unwrap(), seq_pairs);
    }

    #[test]
    fn partition_2way_small_large_and_tied_keys_match_select_nth() {
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        for n in [2usize, 3, 4, 5, 6, 7, 8, 15, 64, 513] {
            for ties in [false, true] {
                let mut items: Vec<BuildItem> = (0..n)
                    .map(|i| {
                        let x = if ties { ((next() % 4) as f64) - 2.0 } else { ((next() >> 11) as f64) * 1e-12 };
                        let y = ((next() >> 11) as f64) * 1e-13;
                        let z = ((next() >> 11) as f64) * 1e-14;
                        BuildItem {
                            k: [f64_to_ord_u64(x), f64_to_ord_u64(y), f64_to_ord_u64(z)],
                            idx: i as u32,
                        }
                    })
                    .collect();
                let mut expected = items.clone();
                let ex = ord_u64_to_f64(items.iter().map(|it| it.k[0]).max().unwrap())
                    - ord_u64_to_f64(items.iter().map(|it| it.k[0]).min().unwrap());
                let ey = ord_u64_to_f64(items.iter().map(|it| it.k[1]).max().unwrap())
                    - ord_u64_to_f64(items.iter().map(|it| it.k[1]).min().unwrap());
                let ez = ord_u64_to_f64(items.iter().map(|it| it.k[2]).max().unwrap())
                    - ord_u64_to_f64(items.iter().map(|it| it.k[2]).min().unwrap());
                let axis = if ex >= ey && ex >= ez {
                    0
                } else if ey >= ez {
                    1
                } else {
                    2
                };
                let mid = Bvh4::partition_2way(&mut items);
                assert_eq!(mid, n / 2);
                expected.select_nth_unstable_by(mid, |a, b| {
                    a.k[axis].cmp(&b.k[axis]).then_with(|| a.idx.cmp(&b.idx))
                });
                let piv = (items[mid].k[axis], items[mid].idx);
                assert_eq!(piv, (expected[mid].k[axis], expected[mid].idx), "n={n} ties={ties}");
                for it in &items[..mid] {
                    assert!((it.k[axis], it.idx) <= piv, "n={n} ties={ties}");
                }
                for it in &items[mid + 1..] {
                    assert!((it.k[axis], it.idx) >= piv, "n={n} ties={ties}");
                }
            }
        }
    }

    #[test]
    fn partition_2way32_networks_and_quickselect_match_select_nth() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        for n in [2usize, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 31, 32, 63, 64, 65, 129, 513] {
            for ties in [false, true] {
                let mut items: Vec<BuildItem32> = (0..n)
                    .map(|i| {
                        let x = if ties {
                            ((next() % 3) as f32) - 1.0
                        } else {
                            ((next() >> 40) as f32) * 1e-4 - 500.0
                        };
                        let y = ((next() >> 40) as f32) * 1e-5;
                        let z = ((next() >> 40) as f32) * 1e-6;
                        BuildItem32 {
                            k: [f32_to_ord_u32(x), f32_to_ord_u32(y), f32_to_ord_u32(z)],
                            idx: i as u32,
                        }
                    })
                    .collect();
                let mut expected = items.clone();
                let ([min_x, min_y, min_z], [max_x, max_y, max_z]) = Bvh4::item32_bounds(&items);
                let ex = ord_u32_to_f32(max_x) - ord_u32_to_f32(min_x);
                let ey = ord_u32_to_f32(max_y) - ord_u32_to_f32(min_y);
                let ez = ord_u32_to_f32(max_z) - ord_u32_to_f32(min_z);
                let axis = if ex >= ey && ex >= ez {
                    0
                } else if ey >= ez {
                    1
                } else {
                    2
                };
                let mid = Bvh4::partition_2way32(&mut items);
                assert_eq!(mid, n / 2);
                let key = |it: &BuildItem32| (u64::from(it.k[axis]) << 32) | u64::from(it.idx);
                expected.select_nth_unstable_by_key(mid, key);
                let piv = key(&items[mid]);
                assert_eq!(piv, key(&expected[mid]), "n={n} ties={ties}");
                for it in &items[..mid] {
                    assert!(key(it) <= piv, "n={n} ties={ties}");
                }
                for it in &items[mid + 1..] {
                    assert!(key(it) >= piv, "n={n} ties={ties}");
                }
                let mut ids_got: Vec<u32> = items.iter().map(|it| it.idx).collect();
                ids_got.sort_unstable();
                assert_eq!(ids_got, (0..n as u32).collect::<Vec<_>>(), "n={n} ties={ties}");
            }
        }
    }

    #[test]
    fn f32_ord_roundtrip_and_build_parallel_f32_match_sequential() {
        let vals = [
            f32::NEG_INFINITY,
            -1e30,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            1e30,
            f32::INFINITY,
            f32::NAN,
        ];
        for &a in &vals {
            assert_eq!(ord_u32_to_f32(f32_to_ord_u32(a)).to_bits(), a.to_bits());
            for &b in &vals {
                assert_eq!(
                    f32_to_ord_u32(a).cmp(&f32_to_ord_u32(b)),
                    a.total_cmp(&b),
                    "a={a:?} b={b:?}"
                );
            }
        }
        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut next_f = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) * 10.0 - 5.0
        };
        let boxes: Vec<Aabb> = (0..1_200)
            .map(|_| {
                let (x, y, z) = (next_f(), next_f(), next_f());
                Aabb {
                    min: Vec3::new(x - 0.1, y - 0.1, z - 0.1),
                    max: Vec3::new(x + 0.1, y + 0.1, z + 0.1),
                }
            })
            .collect();
        let seq = Bvh4::build_f32(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let par = Bvh4::build_parallel_f32(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        assert_eq!(seq.indices, par.indices);
        assert_eq!(seq.nodes.len(), par.nodes.len());
        // Fallback path (> 1e30) also stays bit-identical between sequential and parallel.
        let big_seq = Bvh4::build_f32(boxes.len(), |i| boxes[i], |i| Vec3::new(i as f64 * 1e31, 0.0, 0.0));
        let big_par = Bvh4::build_parallel_f32(boxes.len(), |i| boxes[i], |i| Vec3::new(i as f64 * 1e31, 0.0, 0.0));
        assert_eq!(big_seq.indices, big_par.indices);

        // Concurrent pair build from splits must be bit-identical to sequential `Bvh4::build`.
        let boxes_b: Vec<Aabb> = boxes.iter().rev().copied().collect();
        let exp_a = Bvh4::build(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let exp_b = Bvh4::build(boxes_b.len(), |i| boxes_b[i], |i| (boxes_b[i].min + boxes_b[i].max) * 0.5);
        let sp_a = Bvh4::prep_split(boxes.len(), |i| (boxes[i].min + boxes[i].max) * 0.5).unwrap();
        let sp_b = Bvh4::prep_split(boxes_b.len(), |i| (boxes_b[i].min + boxes_b[i].max) * 0.5).unwrap();
        let (got_a, got_b) = Bvh4::build_pair_from_splits(sp_a, &|i| boxes[i], sp_b, &|i| boxes_b[i]);
        assert_eq!(got_a.indices, exp_a.indices);
        assert_eq!(got_b.indices, exp_b.indices);
        assert_eq!(got_a.nodes.len(), exp_a.nodes.len());
        assert_eq!(got_b.nodes.len(), exp_b.nodes.len());
        for (a, b) in got_a.nodes.iter().zip(exp_a.nodes.iter()) {
            assert_eq!(a.child, b.child);
            assert_eq!(a.count, b.count);
        }
    }

    #[test]
    fn simd_pad_eps_fast_self_overlap_covers_every_exact_pair_and_fallback() {
        use std::collections::HashSet;
        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let mut next_f = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) * 4.0 - 2.0
        };
        let boxes: Vec<Aabb> = (0..220)
            .map(|_| {
                let (x, y, z) = (next_f(), next_f(), next_f());
                let r = 0.08;
                Aabb {
                    min: Vec3::new(x - r, y - r, z - r),
                    max: Vec3::new(x + r, y + r, z + r),
                }
            })
            .collect();
        let bvh = Bvh4::build(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let eps = 2e-6;
        let eps_safe = bvh.simd_pad_eps(eps).expect("unit-scale boxes fit f32");
        let mut fast_pairs = HashSet::new();
        assert!(bvh.self_overlap_node_fast(0, eps_safe, F32x4::splat(eps_safe), &mut |i, j| {
            let p = if i < j { (i, j) } else { (j, i) };
            assert!(fast_pairs.insert(p), "duplicate fast pair {p:?}");
            true
        }));
        let mut exact_pairs = HashSet::new();
        assert!(bvh.self_overlap_node(0, f64_to_f32_up(eps), &mut |i, j| {
            let p = if i < j { (i, j) } else { (j, i) };
            exact_pairs.insert(p);
            true
        }));
        // Every exact overlapping pair must be visited by the conservative SIMD fast path.
        for p in &exact_pairs {
            assert!(fast_pairs.contains(p), "fast path missed exact pair {p:?}");
        }
        // Huge coordinates (>1e30) must cleanly fall back to `None`.
        let big = [
            Aabb { min: Vec3::splat(1e31), max: Vec3::splat(1e31 + 1.0) },
            Aabb { min: Vec3::splat(1e31 + 0.5), max: Vec3::splat(1e31 + 1.5) },
        ];
        let big_bvh = Bvh4::build(2, |i| big[i], |i| big[i].min);
        assert!(big_bvh.simd_pad_eps(eps).is_none());
    }

    #[test]
    fn item32_bounds_matches_scalar_across_lengths_and_extremes() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut nxt = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        for len in [1usize, 2, 3, 4, 5, 17, 64] {
            let mut items: Vec<BuildItem32> = (0..len)
                .map(|i| BuildItem32 {
                    k: [nxt(), nxt(), nxt()],
                    idx: i as u32,
                })
                .collect();
            if len >= 2 {
                items[0].k[0] = 0;
                items[len - 1].k[2] = u32::MAX;
            }
            let mut exp_min = items[0].k;
            let mut exp_max = items[0].k;
            for it in &items[1..] {
                for a in 0..3 {
                    exp_min[a] = exp_min[a].min(it.k[a]);
                    exp_max[a] = exp_max[a].max(it.k[a]);
                }
            }
            assert_eq!(Bvh4::item32_bounds(&items), (exp_min, exp_max), "len={len}");
        }
    }

    #[test]
    fn traverse_pos_ray_inv32_matches_traverse_pos_ray_exact() {
        let mut seed = 0x309e_3779_b97f_4a7cu64;
        let mut next_f = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed as f64 / u64::MAX as f64) * 4.0 - 2.0
        };
        let boxes: Vec<Aabb> = (0..180)
            .map(|_| {
                let (x, y, z) = (next_f(), next_f(), next_f());
                Aabb {
                    min: Vec3::new(x - 0.15, y - 0.15, z - 0.15),
                    max: Vec3::new(x + 0.15, y + 0.15, z + 0.15),
                }
            })
            .collect();
        let bvh = Bvh4::build(boxes.len(), |i| boxes[i], |i| (boxes[i].min + boxes[i].max) * 0.5);
        let inv_dir = Vec3::new(1.0 / 0.7310552815, 1.0 / 0.5178911243, 1.0 / 0.4442371891);
        let inv_lo = [
            f64_to_f32_down(inv_dir.x * (1.0 - 2.0e-6)),
            f64_to_f32_down(inv_dir.y * (1.0 - 2.0e-6)),
            f64_to_f32_down(inv_dir.z * (1.0 - 2.0e-6)),
        ];
        let inv_hi = [
            f64_to_f32_up(inv_dir.x * (1.0 + 2.0e-6)),
            f64_to_f32_up(inv_dir.y * (1.0 + 2.0e-6)),
            f64_to_f32_up(inv_dir.z * (1.0 + 2.0e-6)),
        ];
        for p in [
            Vec3::new(-1.5, -1.2, -0.8),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.1, -0.3, 0.4),
            Vec3::new(1e20, 0.0, 0.0), // triggers non-f32 fallback
        ] {
            let p_lo = p + Vec3::splat(1e-4);
            let p_hi = p - Vec3::splat(1e-4);
            let mut a = Vec::new();
            let mut b = Vec::new();
            assert!(bvh.traverse_pos_ray(p_lo, p_hi, inv_dir, |leaf| {
                a.extend_from_slice(leaf);
                true
            }));
            assert!(bvh.traverse_pos_ray_inv32(p_lo, p_hi, inv_lo, inv_hi, |leaf| {
                b.extend_from_slice(leaf);
                true
            }));
            assert_eq!(a, b, "leaf visit mismatch at p={p:?}");
        }
    }
}
