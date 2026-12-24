# Curvature-Aligned & Simple-Quad Retopology (`hullyeah` Integration)

- **Status:** Implemented across the `Sculta ↔ Hullyeah` pipeline
- **Engine Home:** [`Hullyeah`](https://github.com/wrong-nebula/hullyeah) (`quadrify(retopo=true, all_quads=true, quads=, size=)` + loop-simplicity contracts `assert sl >= ...`)
- **Core Impact on Sculta:** `0` new crates, `0` MCP schema tokens; lossless glTF 2.0 `extras` handshake (`sculta_surfaces` + `quad_tris`) and analytic/structured `unwrap()` in `sculta-core`

---

## 1. Division of Responsibility Across Engines

1. **Inside `sculta-core`:**
   - **Voxel Quad Remesh (`remesh(voxel_size=...)`, `remesh.rs`):** Pure-Rust Surface Nets voxel remesher emitting watertight, manifold **all-quad** meshes (`WT=ok NM=0`) in ~2–15 ms. Ideal for healing dirty imports, fusing overlapping solids, or establishing uniform grid density inside single-engine `Sculta-Pipe` scripts.
   - **Catmull-Clark Quad Subdivision (`subsurf`)** with crease weights + watertight **Link-Condition QEM Decimation (`decimate`)**.
   - **Analytic & Structured Quad-Grid UV Unwrapping (`unwrap()`, `uv.rs`):** Zero-distortion planar CAD projection, seamless `360°` & `180°` half-shell isometric cylinder/cone unrolling, single-sector polar paper-cone unrolling, 6-chart Cube-Sphere spherical unwrapping, 4-quadrant arc-length torus unwrapping, and structured `R × C` arc-length `(u, v)` unwrapping for open/periodic `loft`, `sweep`, and `sheet` quad grids (with LSCM fallback).
   - **Analytic Revolve & Sweep Surface Lifting (`primitives.rs`, `curves.rs`):** `make_revolve` lifts circular profile arcs on the Z axis to `AnalyticSurface::Sphere`, off-axis circular arcs (`r_c > r_arc`) to `AnalyticSurface::Torus`, and coalesces collinear `Plane`/`Cylinder`/`Cone` runs; `make_loft_ext`, `make_sweep`, and `make_sweep_advanced` tag planar end-caps and sharp prism walls with `AnalyticSurface::Plane`.
   - **Lossless `.glb` B-Rep & Quad Handshake (`export.rs` / `import.rs`):** `.glb` exports embed compact Khronos-compliant `mesh.extras.sculta_surfaces` (`Plane`, `Cylinder`, `Cone`, `Sphere`, `Torus` in mesh-local meters) and `primitive.extras.quad_tris` / `sculta_tri_surfaces` RLE runs. Standard glTF 2.0 viewers ignore `extras`, while `hullyeah` and `sculta` (`load` / `load_scene`) preserve exact analytic quadrics and 4-vertex quad faces across `.glb` round-trips.

2. **Inside `hullyeah` (`quadrify`):**
   - **SQuadGen-Inspired Loop Simplicity Telemetry:** Exact area-weighted face-loop ($S_{fl}$), edge-loop ($S_{el}$), and overall loop simplicity ($S_l = \min(S_{fl}, S_{el})$), base-complex chart count ($N_c$), irregular vertex count ($N_I$), and Scaled Jacobian (`assert sl >= 0.75`).
   - **Loop-Growing & Recursive Loop-Shifting Quad Recovery (`quadrify(retopo=false)`):** Recovers clean, non-spiraling quad loops from triangulated CAD/Objaverse meshes in milliseconds without external solvers.
   - **Analytic + Motorcycle-Graph 4-RoSy Chart Retopology (`quadrify(retopo=true, all_quads=true, quads=, size=)`):** Uses `sculta_surfaces` (or full `{Plane, Cylinder, Sphere, Cone, Torus}` quadric + $C^1$ tangent-fillet auto-detection on raw `.stl` meshes, authored `(u, v)` sweep mantle preservation + O-grid cap paving, and 4-RoSy motorcycle-graph patch paving on organic/scan meshes) with explicit `quads=` / `size=` density control, punctured Cube-Sphere UV chart welding (`<= 8` charts on punctured spheres) + 6-axis hemisphere organic UV coalescing, Winslow fairing, and exact `AnalyticSurface` / `TriBvh` projection to emit `100%` all-quad manifold meshes across multi-part PBR assemblies in `.obj`, `.ply`, `.usda`, `.usdz`, and `.glb` (`extras.quad_tris`).
