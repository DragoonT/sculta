# Language, units, and formats reference

Authoritative specification for Sculta's two modeling dialects, semantic selectors, progressive topic extensions, unit system, and import/export formats (`v0.5.0`). For the exact live compiled prompt text, run `sculta spec` or `npx sculta-3d spec`.

## Coordinate system and evaluation rules

- **Axes**: Right-handed Z-up internally. `glTF` (`.glb`) export automatically converts to Y-up (`[x, z, -y]`).
- **Default unit**: `1.0` equals one meter (`Unit::Meter`) unless overridden by `units("...")`, `--unit`, JS `{ unit }`, or HTTP `unit`.
- **Export target**: The last assigned or modified part exports by default unless a specific `part` or multi-part `scene` export/render (`scene: true` / `--scene` for `.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.png`, or `.svg`) is requested.
- **Variables & scope**: Scalar variables persist across stateful `eval` calls (such as MCP sessions) and roll back with `tx`. Mesh variables prefixed with `_` (for example `_tmp = ...`) stay local to the script and do not pollute `scene.parts` or `scene: true` exports. Use `del("name")` to delete a named part from `scene.parts`.
- **Comments** start with `#` and run to the end of the line in both dialects. Put one on its own line or after a statement such as `base = box(4, 2, 0.4)  # plate`. Sculta-Pipe keeps a quoted `#` as text, uses `//` for floor division and rejects `/* */` comments.
- **Undo and rollback** apply to the session. A successful edit creates one undo step for the entire `eval_script` call. Read-only queries and checkpoints leave the undo stack unchanged. If a statement fails or violates strict invariants, Sculta restores the previous geometry, scalar variables, units and history. To return to a point within a script, use `checkpoint("x")` before editing and `rollback("x")` to restore it. In Compact, use `ckpt x` and `rb x`.
- **Error fixes**: When a `Sculta-Pipe` script fails, the error ends with `; fix: <corrected line>`. Several fixed lines appear as `; fix line N: ...`, and an error that still remains further down appears as `; next: ...`. Fixes cover common foreign idioms, such as method chaining (`box(...).cut(...)`), mesh `+`/`-`, OpenSCAD `cube`/`difference`/`$fn`/`center=true`/vector arguments, `fillet`/`chamfer`, named colours, and misspelt names or keywords. A fix is shown only if the patched script evaluates past that line on a sandboxed scratch copy of the scene (with filesystem imports disabled), so the grammar is unchanged and working scripts behave as before. When nothing verifies, the error may end with `; hint: ...` instead.

## Dialects

| Dialect | CLI `--dialect` values | Structure | Formal grammar |
| --- | --- | --- | --- |
| `Sculta-Pipe` (default) | `pipe`, `sculta-pipe`, `a`, `default` | Expression pipeline: `name = prim \| op \| op` with multi-line `\|`, macros (`def name(p1, p2=default) = expr`), list comprehensions (`[expr for i in range(n)]`, 1/2/3-arg `range`, `[expr for x in xs]`, `[expr for (x,z) in pairs]`), list concatenation (`[..] + [..]`), arithmetic (`+ - * / // % sqrt sin cos tan asin acos atan atan2 abs deg rad floor ceil round min max clamp pow rand len sum pi`, see [Expression maths](#expression-maths)), keyword arguments, and coordinate lists `at=[(x,y,z), ...]`. | `grammar/sculta_pipe.gbnf` (`spec --gbnf`) |
| `Sculta-DSL` (compact) | `compact`, `dsl`, `sculta-dsl`, `b` | Line-oriented imperative statements (`new`, `add`, `sub`, `int`, `bev`, `shl`, `ext`, `ins`, `subdiv`, `mov`, `rot`, `scl`, `z0`, `mir`, `del`, `ckpt`, `rb`, `undo`, `units`). | Built-in EBNF (`spec --dialect compact`) |

## Expression maths

Every expression in `Sculta-Pipe` can use these, inside `at=[...]` comprehensions as well as in scalar assignments.

| Name | Meaning | Error |
| --- | --- | --- |
| `a // b` | Floor division has the same precedence as `*`, `/` and `%`. For example, `-7 // 2` gives `-4`. Start comments with `#`. | Zero divisor or non-finite result |
| `a % b` | Floored remainder, as in Python: the result has the sign of `b`, so `-1 % 3` is `2`. Binds like `*` and `/`. | `b` is `0` |
| `floor(x)`, `ceil(x)` | Largest whole number not above `x`, smallest not below it. | - |
| `round(x)` | Nearest whole number; halves go away from zero (`round(2.5)` is `3`, `round(-2.5)` is `-3`). | - |
| `min(a, b, ...)`, `max(a, b, ...)` | Smallest or largest of two or more numbers. Bare `min` and `max` are still selector keywords, as in `align(z, min)`. | Fewer than two numbers |
| `clamp(x, lo, hi)` | `x` held inside `[lo, hi]`. | `lo > hi` |
| `"tile_" + i` | When either operand is a string, join strings and numbers from left to right. Use parentheses for arithmetic, as in `"tile_" + (i + 1)`. | Invalid operand or more than 16 MiB of combined join results in one evaluation |
| `len(xs)` | Count the top-level items in a list or the Unicode scalar values in a string. | The input is neither a list nor a string |
| `sum(xs)` | Add the numbers in a list from left to right. An empty list gives zero. | The input is not a numeric list or the total is non-finite |
| `pow(base, exp)` | `base` raised to `exp`. | A result that is not finite, such as `pow(-8, 1/3)` |
| `rand(i, seed=0)` | A number in `[0, 1)` fixed by `i` and `seed`. It has no state, so the same whole-number arguments give the same number on every run, platform and call order; use the loop index and a literal seed, as in `rand(i, 7)`. | `i` or `seed` is not a whole number from `-2^32` to `2^32` |

A zero result is always `0`, never `-0`, and a result that is not finite is an error.
Pass one input to `len` or `sum`, either by position or with the keyword `xs=` or `list=`.
For example, `p = box(len([1,2,3]), sum([1,2,3]), len("abcd"))` builds a 3 × 6 × 4 box.

`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, and `pow` come from the platform maths library and can differ in the last bit (1 ULP) between native and WASM builds.
`floor`, `ceil`, `round` and `%` of such a value can therefore differ between the two when it sits exactly on a boundary, as in any language that uses the platform library.
`rand` takes whole numbers so that passing such a value straight in fails with an error on at least one of the two instead of moving a part; a whole number computed from it, for example with `round` or a subtraction, can still differ.
`rand` is SplitMix64 over the IEEE-754 bits of both arguments, with `-0` taken as `0`: `(mix(bits(i) ^ mix(bits(seed))) >> 11) / 2^53`.

```text
tiles  = box(0.9, 0.9, 0.1, at=[(i % 3, floor(i / 3), 0) for i in range(12)])
apples = sphere(0.04, at=[(0.3 * rand(i, 1), 0.2 * rand(i, 2), 0.04) for i in range(21)])
```

## Core `Sculta-Pipe` primitives

| Primitive | Signature | Notes |
| --- | --- | --- |
| `box` | `box(sx, sy, sz, at=, z0=)` | Centered at origin unless `at` or `z0` is given. |
| `cyl` | `cyl(r, h, segs=32, axis=z, at=, z0=)` | `segs=6` places vertices at `k * 60` degrees. |
| `cone` | `cone(r0, r1, h, segs=32)` | Tapered frustum or cone when `r1=0`. |
| `sphere` | `sphere(r, segs=32, rings=)` | Closed watertight UV/polyhedral sphere. `segs` sets the longitude sectors and `rings` the latitude bands (default `max(segs/2, 12)`, range 3-48), so `sphere(r, segs=6, rings=4)` gives a low-poly ball. |
| `icosphere` | `icosphere(r, subdiv=1)` | Closed watertight icosphere: an icosahedron with every triangle split into four per subdivision level and the new vertices pushed out to `r`. `subdiv` 0-5 gives `20 * 4^subdiv` near-equal triangles (20 to 20,480) with no poles. Compact syntax is `new p ico 1 2` for radius 1 and level 2. Both dialects reject negative, fractional and over-limit levels. |
| `torus` | `torus(R, r, segs=32, rings=)` | Major radius `R`, minor tube radius `r`. `segs` sets the segments around the ring (range 3-96) and `rings` the segments around the tube (default `max(segs/2, 12)`, range 3-48), so `torus(R, r, segs=6, rings=4)` gives a low-poly ring. |
| `revolve` | `revolve([(r, z), ...], segs=32)` | Lathe profile around Z. Open profiles close to `r = 0`. For a hollow ring, repeat the first point as in `revolve([(5,0),(10,0),(10,5),(5,5),(5,0)])`. `segs` ranges 3-128, so a low count gives a faceted solid (`segs=5` is five-sided). |
| `arc_tube` | `arc_tube(center=(x, y, z), rx=, rz=, start=-90, end=90, r=0.08)` | Swept tube along an XZ elliptical arc (degrees). |
| `tube` | `tube([(x, y, z), ...], r=0.08)` | Circular tube along a 3D polyline or `bezier()`/`nurbs()` path. |
| `extrude2d` | `extrude2d([(x, y), ...], z0, z1, holes=)` | Watertight 2D polygon extrusion with optional inner hole loops. |
| `pipe` | `pipe(ro, ri, h)` | Hollow cylinder (outer radius `ro`, inner radius `ri`); `segs=32`, range 3-128. |
| `gear` | `gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0)` | Involute spur gear with tooth 0 on `+X`. Use center distance `m*(z1+z2)/2` and rotate the second gear by `180/z2` degrees for even `z2` or zero for odd `z2`. The 32-sided bore rotates with the gear. For a flush fit, rotate `cyl(bore, h)` by the same angle. Offsets of a whole facet (11.25°) also align. Otherwise use a smaller shaft to avoid `PART_INTERSECTION`. |
| `loft` | `loft([(z, [(x, y), ...]), ...])` | Equal-size profiles connect their original corners directly. With different vertex counts, `segs` (default 24, range 8–128) sets the ring size. Shorter profiles gain points along edges, longer ones are resampled by perimeter and may lose corners. Use `exact=true` to reject mismatched counts. |
| `facets` | `facets(points, faces, t=, offset=0, tags=)` | Watertight faceted polyhedron or mitred thickened shell from explicit 3D corners and face index tuples. Validates consistent face winding across shared edges and optionally assigns one tag per face (`tags=["south", "north"]`). |
| `thread` | `thread(r0, r1, pitch, turns)` | Helical screw thread solid (`r0`/`r_minor`, `r1`/`r_major`). |
| `sweep` | `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` | Parallel-transport 3D rail sweep with optional taper and twist. |
| `text3d` | `text3d("TEXT", height=0.5, depth=0.1)` | Watertight 3D extruded vector text (`size=` alias; uppercase-only built-in font). |

> **Hollow `revolve()` bowl profile:** an open profile automatically caps to the `r = 0` axis, which fills the center. To build a hollow stadium bowl or open ring, trace both the outer and inner wall and repeat the starting `(r, z)` point to close the 2D loop:
> ```text
> bowl = revolve([(18, 0), (26, 0), (30, 8), (28, 8), (24, 1.5), (18, 1.5), (18, 0)], segs=48)
> assert section_loops(bowl, 4.0) == 2   # open interior cavity (genus 1)
> ```

## Core `Sculta-Pipe` operators and queries

| Category | Operators |
| --- | --- |
| Booleans & smooth SDF | `add(b, at=)`, `cut(b, at=)`, `intersect(b)` (`at` accepts `(x,y,z)` or `[(x,y,z), ...]`); `smooth_add(b, r)` (`sadd`), `smooth_cut(b, r)` (`scut`), `smooth_intersect(b, r)` (`sintersect`) for C¹ smooth-filleted booleans |
| 2D sketch & 2D booleans | `rect2d(w, h, at=, r=, segs=)`, `circle2d(r, at=, segs=)`, `ellipse2d(rx, ry, at=, segs=)`, `slot2d(length, width, at=, segs=)`, `regpoly2d(n, r, at=, rot=)`; pipeable/functional `fillet2d(r, segs=)`, `chamfer2d(d)`, `offset2d(d, join="miter"\|"round", segs=)`, `union2d(b)`, `cut2d(b)`, `intersect2d(b)` → `extrude2d(z0, z1)` |
| Patterns and symmetry | `mirror(x\|y\|z)`, `array(n, step)` / `pattern_linear(n, step)`, `radial(n, r=, axis=z)` / `pattern_radial(n, r=, axis=z)` |
| Topology modifiers & repair | `shell(t, open_top=true)`, `subsurf(levels=1, crease=false)`, `bevel(edges, w, segs=1, shape=0.5)`, `extrude(faces, d)`, `inset(faces, amt, depth=0)`, `grid_on(faces, du=, dv=, w=0.05, d=0.1, origin=(0,0,0), offset=1.0)`, `repair(weld_tol=0.0, fill_holes=true, fix_winding=true)` |
| Transforms and placement | `move(x, y, z)`, `rot(rx, ry, rz)`, `scale(sx, sy, sz)`, `align(x\|y\|z, min\|center\|max, val)`, `on(base, gap=0)`, `align_z0(z)` |
| Materials | `mat(name, color=(r, g, b[, a]), metallic=0.0, roughness=0.5, alpha=1.0, emissive=(r, g, b), emissive_strength=1.0, transmission=0.0, ior=1.5, double_sided=false, faces=)`, `color(r, g, b[, a], alpha=)` (display sRGB converted to linear RGB in glTF `.glb` export) |
| Export pivots & smoothing | `pivot("origin"\|"center"\|"base")` and `smooth(50)` / `flat()` as bare statements set scene export defaults (parts are auto-smoothed at 35 degrees otherwise); `part \| pivot("base")` or `part \| pivot((x, y, z))` sets one part's glTF node origin |
| Queries, contracts, state & units | `assert <expr> [, "msg"]` (`== != < <= > >=`; rolls back on failure), `clearance(a, b)`, `swing_clear(moving, obstacle, origin=, axis=, deg=, steps=24, tol=0)`, `slide_clear(moving, obstacle, dir=, dist=, steps=24, tol=0)`, `grounded(part, z=0, tol=1e-4)`, `connected([part], tol=1e-4)`, `section(part, z\|[z,...])` (also accepts `range(start, stop, step)` and emits a `sections` array in `--json`), `section_loops(part, z)`, `section_area(part, z)`, `volume(part)`, `size_x/y/z(part)`, `units("m\|cm\|mm\|um\|in\|ft")`, `chord_tol(d)`, `checkpoint(tag)`, `rollback(tag)`, `undo()`, `del(name)` |

> **`on(base, gap=0)` is a Z-only, absolute placement.** It sets the part's lowest point to `base`'s highest point plus `gap`, and leaves the part's own X/Y untouched — it does **not** centre the part on `base`. Chain `| move(x, y, 0)` afterwards to offset or centre it. Because the placement is absolute, a part authored at `z=100` and one authored at `z=-100` land in the same place.

## Group origins in scene GLBs

```text
stand = box(0.3,0.2,0.4, at=(2,0,0.2)) | group("desk/monitor", pivot="base")
screen = box(0.8,0.05,0.5, at=(2,0,0.65)) | group("desk/monitor")
```

Equivalently, assign both parts after creating them with `group("desk/monitor", ["stand", "screen"], pivot="base")`.
Export with `--scene` to turn the monitor around (2, 0, 0) in a viewer.
The last explicit `pivot=` sets the whole path until changed, even if members change.
Omitting it leaves the setting alone.

- `"origin"` clears the override, restoring the imported frame or the world origin for a plain group.
- `"center"` and `"base"` use the centre or bottom centre of the world-axis bounding box of all descendant parts and instances at export.
- `(x, y, z)` sets a world point in model units, for example a door hinge.

Group origins change only the exported translations.
Children keep their world positions and part pivots, and group pivots alone allow mesh sharing.
`load_scene()` bakes transforms into geometry.
To preserve rigid parent frames as well, use `load_scene("cabinet.glb", frames=true)`.
Mesh edits still use world coordinates.
A group pivot changes the world point while keeping the imported axes.
Use `pivot=(0,0,0)` to request the world origin explicitly.
Each placement is written relative to its current parent, so changing a hinge leaves other groups and meshes in place.
New groups start at the world origin with world axes.

Frames and pivot settings stay on empty paths for reuse until reset or rollback.
A default `load_scene` clears imported frames and their overrides on incoming group paths, including shared ancestors.
Plain authored pivots are unaffected.
A framed import with a conflicting frame on the same path fails.

Use distinct group paths of named, mesh-free parents with rigid TRS or matrix transforms.
Anonymous parents, names containing slashes, scaled, mirrored or sheared groups and GPU-instanced inputs are unsupported with `frames=true`.
Mesh origins and animation are not preserved.

## Semantic selectors

| Selector kind | Built-in selectors |
| --- | --- |
| Edge selectors (`bevel`) | `vertical`, `horizontal`, `top_rim`, `bottom_rim`, `outer_rim` (outer boundary rims only), `sharp`, `sharp:<deg>`, `seam`, `between(a, b)` (e.g. `between(top, sides)` to include hole rims), `on(face)`, `boundary`, `all` |
| Face selectors (`extrude`, `inset`, `mat`) | `top`, `bottom`, `front`, `back`, `left`, `right`, `sides`, `all` |

## Progressive `spec_topic` domains

Query via `sculta spec --topic <name>`, `npx sculta-3d spec --topic <name>`, `GET /spec?topic=<name>`, `getSpecTopic(name)`, or MCP `inspect({ topic })`.

| Topic | Aliases | Exposed operators / behavior |
| --- | --- | --- |
| `deform` | `deform` | `solidify(t, offset=-1.0, open_top=false)`, `deform("bend"\|"twist"\|"taper", axis=, angle=, factor=, subdivs=)`, `deform("curve", path=, axis=, subdivs=)`, `deform("lattice", corners=[8 Vec3 points in (x,y,z) bit order])`, `smooth_add`/`smooth_cut`/`smooth_intersect` |
| `curves` | `curves` | `rect2d`/`circle2d`/`ellipse2d`/`slot2d`/`regpoly2d`, `fillet2d`/`chamfer2d`/`offset2d`, `union2d`/`cut2d`/`intersect2d`, `bezier([(x,y,z), ...], segs=24)`, `nurbs([(x,y,z), ...], degree=3, segs=32, weights=)`, `extrude2d(profile_or_region, z0, z1, holes=...)`, `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` |
| `uv` | `uv`, `normals` | `smooth(angle=35, weighted=true)`, `flat()`, `unwrap(angle=45, margin=0.01)`, `decimate(ratio=0.5, faces=)` |
| `remesh` | `remesh` | `repair(weld_tol=0.0, fill_holes=true, fix_winding=true)`, `remesh(voxel_size=0.0)` (`0` = auto `diag/28`), `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)`, `load("path.glb\|obj\|stl", yup=)` |
| `scene` | `scene` | Declarative `assert` contracts (`grounded`, `connected`, `swing_clear`, `slide_clear`), multi-object scene graph export & rendering (`--scene` in CLI, `scene: true` in MCP `export` for `.glb`, `.blend`, `.obj`, `.3mf`, `.stl`, `.step`, `.png`, and `.svg`, `exportSceneBytes(format)` in JS/TS); `_`-prefixed locals and `del("name")`. |
| `stdlib` | `stdlib`, `lib`, `library`, `hardware`, `macros`, `idioms` | Lazy catalog of 8 verified strict-watertight industrial-design `def` macros (`cbore_hole`, `heatset_boss`, `snap_hook`, `gusset`, `pip_hinge_leaf`, `living_hinge_cuts`, `d_shaft`, `oring_groove`) at zero base-schema tokens. |

## Invariant metrics (`MeshInvariants`)

| Field | Observation key | Strict requirement |
| --- | --- | --- |
| `watertight` | `WT=ok` / `WT=OPEN` | Must be `true` (`boundary_edges == 0` and every undirected edge shared by 2 half-edges). |
| `non_manifold_edges` | `NM=0` | Must be `0`. |
| `boundary_edges` | `B=0` | Must be `0`. |
| `consistent_winding` | Included in `ok` | Opposite half-edge orientation across shared edges. |
| `nan_verts` | Included in `ok` | Must be `0` (all vertex coordinates finite). |
| `degenerate_faces` | Included in `ok` | Area below `1e-12` or fewer than 3 vertices. |
| `volume`, `surface_area` | `vol=...` | Positive volume; compactness `volume / surface_area^1.5 >= 1e-9` (`MIN_COMPACTNESS`). |
| `verts`, `faces`, `genus` | `V=`, `F=`, `g=` | Reported for every named part along with `bbox`, `size`, and `tags`. |

## Unit conversion table (`crates/sculta-core/src/units.rs`)

| Symbol | Accepted aliases (case-insensitive) | Meters per unit | 3MF `model/@unit` |
| --- | --- | --- | --- |
| `um` | `micron`, `microns`, `micrometer`, `micrometers`, `micrometre`, `micrometres` | `1e-6` | `micron` |
| `mm` | `millimeter`, `millimeters`, `millimetre`, `millimetres` | `1e-3` | `millimeter` |
| `cm` | `centimeter`, `centimeters`, `centimetre`, `centimetres` | `1e-2` | `centimeter` |
| `m` (default) | `meter`, `meters`, `metre`, `metres` | `1.0` | `meter` |
| `in` | `inch`, `inches` | `0.0254` | `inch` |
| `ft` | `foot`, `feet` | `0.3048` | `foot` |

## Export and import formats

Import and export support are tracked separately below for core Sculta (`sculta`, `sculta-mcp`, `sculta-3d`, `sculta-server`):

| Format | Extension | Import (core) | Export (core) | Unit handling | Axis / notes |
| --- | --- | --- | --- | --- | --- |
| Binary glTF 2.0 | `.glb` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Scaled to meters (`meters_per_unit()`) on export; converted back to scene unit on import | Y-up ↔ Z-up conversion, PBR material factors, optional `TEXCOORD_0` UVs generated via `unwrap()`; supports multi-node `--scene` / `scene: true`. See the round-trip matrix below. |
| JSON glTF 2.0 | `.gltf` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Scaled to meters (`meters_per_unit()`) on export; converted back to scene unit on import | Self-contained base64 data-URI export; imports embedded `data:` URIs and relative external `.bin`/image files with full multi-node hierarchy & PBR parity with `.glb`. |
| Wavefront OBJ | `.obj` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Raw model units (format has no unit field) | Z-up by default (`# up: Z` written on export; auto-detects `# up: Y` / `# up: Z`; pass `load("f.obj", yup=true)`, `inspect --yup`, or `convert --from-up y --to-up y` for Y-up OBJs from Blender/Maya/three.js). Polygons/triangles (`v`, `vt`, `vn`, `f`, `o`/`g` multi-part; writes corner normals `vn` honoring `smooth()`/`flat()` and optional `vt` UVs); supports multi-object `o <name>` `--scene` / `scene: true`. |
| Binary / ASCII STL | `.stl` | Yes (`load()`, `inspect`, `convert`) | Yes (binary default; `--ascii` supported) | Raw model units (format has no unit field) | Triangulated mesh; supports combined `--scene` / `scene: true`. |
| 3D Manufacturing Format | `.3mf` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Reads and declares `model/@unit` (defaults to mm on import per 3MF spec) | Pure-Rust OPC ZIP (Store + DEFLATE) reader/writer supporting multi-object builds, component transforms, and `<basematerials>`/`<colorgroup>` colors. |
| Stanford PLY | `.ply` | Yes (`load()`, `inspect`, `convert`) | Yes (binary LE default; `--ascii` supported) | Raw model units (format has no unit field) | Imports ASCII, binary little-endian, and binary big-endian PLY with polygon faces and optional vertex/face colors; exports compact binary LE or ASCII PLY. |
| Geomview OFF | `.off` | Yes (`load()`, `inspect`, `convert`) | Yes (`OFF` / `COFF`) | Raw model units (format has no unit field) | Imports `OFF`, `COFF`, `NOFF`, `CNOFF`, and `4OFF` with polygon faces and optional vertex/face colors; exports `OFF` or `COFF`. |
| OpenUSD ASCII | `.usda` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Reads and writes `metersPerUnit` | Pure-Rust parser & writer supporting `upAxis`, nested `Xform` transforms (`xformOp:transform`, translate/rotate/scale), multi-mesh scenes, and `UsdPreviewSurface` PBR materials. |
| Apple USDZ (AR / Quick Look) | `.usdz` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Reads and writes `metersPerUnit` via embedded `.usda` | Pure-Rust uncompressed Stored ZIP with Apple's 64-byte payload alignment (`0x1986` extra field); ready for iOS/macOS Quick Look & RealityKit. |
| Collada | `.dae` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Reads and writes `<asset><unit meter="..."/>` | Collada 1.4/1.5 pure-Rust XML reader/writer with `up_axis`, `<visual_scene>` node transforms, `<triangles>`/`<polylist>`/`<polygons>`, and material diffuse colors. |
| Additive Manufacturing Format | `.amf` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Reads and writes `unit="..."` | Imports both plain XML and ZIP-compressed `.amf` with multi-object volumes and `<material>`/`<color>` metadata. |
| X3D | `.x3d` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Raw model units (Y-up) | Pure-Rust XML reader/writer supporting nested `<Transform>`, `<IndexedFaceSet>`, and `<Material diffuseColor>`. |
| VRML 2.0 / VRML97 | `.wrl` | Yes (`load()`, `inspect`, `convert`) | Yes (`--out`, `--scene`, `convert`) | Raw model units (Y-up) | Pure-Rust tokenizer/parser and writer supporting `Transform`, `Shape`, `IndexedFaceSet`, and `Appearance`/`Material`. |
| Autodesk FBX | `.fbx` | Yes (pure-Rust Binary v7100–v7700+ & ASCII) | Optional (via local Blender bridge) | Reads `UnitScaleFactor` (defaults to `cm`) | Pure-Rust binary (32-bit/64-bit offsets, zlib-compressed arrays) and ASCII FBX mesh importer with `Objects`/`Connections`/Model TRS hierarchy; `.fbx` export uses local Blender (`BLENDER_BIN` or `blender` on `PATH`). |
| MagicaVoxel | `.vox` | Yes (`load()`, `inspect`, `convert`) | Yes (`convert` / `--voxel-res 4..=128`) | Voxel units (Z-up) | Pure-Rust RIFF `.vox` v150 importer (exposed-face watertight mesh + palette colors) and solid voxelizer exporter. |
| AutoCAD DXF (2D ↔ 3D) | `.dxf` | Yes (2D profiles via `--extrude`) | Yes (3D `3DFACE` or 2D `--section <z>`) | Raw model units | Imports 2D `LINE`, `LWPOLYLINE` (with bulge arcs), `POLYLINE`, `CIRCLE`, and `ARC` entities into watertight extruded solids with automatic hole nesting; exports 3D `3DFACE` meshes or 2D `LWPOLYLINE` laser/CNC cross-sections. |
| STEP AP214 | `.step`, `.stp` | Yes via `sculta-cad` (`sculta-cad convert` / `import`) | Yes (`--out`, `--scene`, `convert`) | Declares model unit in header | Lifts analytic B-Rep surfaces (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`) with exact analytic edges on tagged primitives/booleans, and falls back to watertight planar facets (`PLANE` faces) on untagged, imported, or deformed meshes; supports multi-solid `--scene` / `scene: true`. |
| SVG blueprint & 2D profiles | `.svg` | Yes (2D profiles via `--extrude`) | Yes (`--draw`, `sculta draw`, or 2D `--section <z>`) | Dimensioned in model units | Imports 2D `<path>` (M/L/H/V/C/S/Q/T/A/Z), `<rect>`, `<circle>`, `<ellipse>`, `<polygon>` with automatic hole nesting; exports 3-view orthographic blueprints or 2D `--section` cut paths. |
| PNG preview | `.png` | No | Yes (`--render`, `sculta render`, `convert`) | Scale-invariant framed view | Pure-Rust software rasterizer (4-view `quad` default; single views `front\|back\|right\|left\|top\|iso`); supports `--scene` / `scene: true`. |
| Blender scene | `.blend` | Optional (`sculta convert` via local Blender bridge) | Yes (CLI & MCP via local Blender bridge) | Scaled to meters via `.glb` bridge | Invokes a local Blender executable (`BLENDER_BIN` or `blender` on `PATH`) to convert `.blend` ↔ `.glb` cleanly. |

### What survives a `.glb` import → export round trip

Sculta exports `.3mf` for slicers. To load the geometry back into Sculta at the same scale, also export `.glb`. GLB stores positions in metres with 32-bit floating-point precision. Set the same scene unit before reloading (for example, `units("mm")`) to recover the original dimensions within rounding error.

`load("asset.glb")` imports geometry and supported material properties. The table shows which attributes survive a round trip and which Sculta regenerates.

| glTF 2.0 data | Imported on `load()` | Exported on `.glb` write | Notes |
| --- | --- | --- | --- |
| Positions & triangles (`POSITION`, `indices`, mode `4`) | Yes | Yes | Y-up converted to Z-up on import (legacy Z-up GLBs auto-detected; override with `yup=true\|false`), scaled between meters and `Scene.unit`, and vertices welded. |
| Node hierarchy, world transforms & `EXT_mesh_gpu_instancing` | Baked to world coordinates | Re-emitted per named part/instance | `load()` merges visual primitives into one part. `read_glb_parts()` splits them by visual node and skips `UCX_*` collision and `*_LOD1+` helper nodes. `load_scene()` keeps named ancestors as a `group()` path. A `--scene` export rebuilds those parents with identity transforms by default (see [group origins](#group-origins-in-scene-glbs)). Part names and generated instance names must be distinct. For example, a two-member `inst(..., name="peg")` reserves `peg_0` and `peg_1`. |
| PBR scalar/color factors (`name`, `baseColorFactor`, `metallicFactor`, `roughnessFactor`, `emissiveFactor`, `doubleSided`, `KHR_materials_emissive_strength`, `KHR_materials_transmission`, `KHR_materials_ior`) | Yes | Yes | Linear ↔ display sRGB conversion; `alpha < 1` exports `alphaMode: "BLEND"`. |
| Base-colour and emissive images (`baseColorTexture`, `emissiveTexture`, their `images` and `samplers`) | Yes, as PNG/JPEG bytes when sampled through `TEXCOORD_0` | Yes, unchanged | Images are copied, never decoded or resized. An image sampled through another UV set, stored outside the GLB, or in another format is dropped, and so is an emissive image whose `KHR_texture_transform` differs from the base-colour image's. A material none of whose faces has UVs is written without its images; faces without UVs in a material that has some get box-projected UVs. |
| Normal, metallic-roughness and occlusion maps | Dropped | Not exported | `load()`, `import()`, `load_scene()` and `load_solid()` warn about discarded maps, images and extra UV sets on imported primitives. |
| UV coordinates (`TEXCOORD_0`) | Yes | Yes | Imported UVs are kept, with the `KHR_texture_transform` of the material's images applied to them; `\| unwrap(...)` generates analytic `{Plane, Cylinder, Cone, Sphere, Torus}` (exact polar paper-cone sectors, 6-chart gnomonic Cube-Sphere, 4-quadrant torus strips), structured `R × C` sweep/loft/sheet, and LSCM UVs with `0` inverted UV triangles. |
| Analytic B-Rep & quad topology (`extras.sculta_surfaces`, `sculta_tri_surfaces`, `quad_tris`) | Yes | Yes | Preserves analytic surface tags (including revolved `Sphere` and `Torus` arcs) and polygonal quad pairs across Sculta ↔ Hullyeah `.glb` handoffs. |
| Normals (`NORMAL`) & tangents (`TANGENT`) | Dropped | Recomputed on export | By default, angle-weighted normals smooth edges under 35 degrees. Use `\| smooth(angle)` or `\| flat()` on a part. A standalone `smooth(...)` or `flat()` sets the scene default. Primitives with UVs get tangents, including those with imported UVs. Use `\| unwrap(...)` or `\| tangents(...)` to generate them. |
| Vertex colors (`COLOR_0`) | Yes | Yes, for parts that have them | `\| vcolor(...)` paints per-corner colors. Moving, rotating, scaling, `smooth()`, `mirror()`, `decimate()` and booleans (`add`, `cut`, `intersect`) preserve them. Booleans interpolate colors on split faces. Faces from an unpainted part keep their material color. |
| Skeletons, skin weights (`JOINTS_0`/`WEIGHTS_0`), morph targets, animations, cameras & lights | Dropped | Not exported | Handled downstream in Blender or dedicated companion tools. |

Import safety budgets (`crates/sculta-core/src/import.rs`): 32 MB max file size, 200,000 faces per import, 4,096 mesh instances, and 16,384 node visits.

Sculta-Pipe allows 512 items per `range()`, 8,192 comprehension steps and 2,048 macro calls per evaluation. The default statement limit is 4,096 (1,024 on the server). Macro calls can nest 16 deep. The parser allows 128 levels, or about 63 nested brackets or calls.

A primitive accepts up to 512 placements in `at=[...]`. Boolean batches allow 512 placed tools per call. For example, split a two-tool cut into calls with at most 256 placements each.

### Blender interoperability and companion boundaries

Sculta focuses on fast headless procedural solid/mesh modeling, strict-by-default manifold booleans, CAD/slicer exports, engineering blueprints, and lightweight studio previews:

- **Use Sculta** to construct parametric geometry, run CSG booleans/bevels/shells, verify watertightness and clearances, and export `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.png`, or hand-off `.blend` files.
- **Hand off to Blender or companion tools** for opening/editing existing `.blend` scenes, rigging and skinning, keyframe animation, organic sculpting, image texture painting / map baking, and final path-traced rendering. See [`ROADMAP.md`](../../ROADMAP.md) for the companion-app boundary and the [Goal Planner guide](../../examples/goal-planner/README.md) for multi-engine pipelines (`Hullyeah` for mesh conditioning/colliders, `BoneDry` for rigging/animation, `Jolteon` for lighting/rendering).
