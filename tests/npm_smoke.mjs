import assert from "node:assert/strict";
import { execFileSync, spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync, readFileSync, statSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadSculta, evalPipe, exportMesh, renderPng, drawSvg, getSpec, getSpecTopic } from "../lib/index.mjs";
import {
  loadSculta as loadEdgeSculta,
  evalPipe as evalEdgePipe,
  exportMesh as exportEdgeMesh,
  renderPng as renderEdgePng,
  drawSvg as drawEdgeSvg,
  getSpec as getEdgeSpec,
  getSpecTopic as getEdgeSpecTopic,
} from "../lib/edge.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const tmp = mkdtempSync(join(tmpdir(), "sculta-npm-test-"));

function sceneNodeNames(path) {
  const glb = readFileSync(path);
  const doc = JSON.parse(glb.toString("utf8", 20, 20 + glb.readUInt32LE(12)));
  return doc.scenes[doc.scene].nodes.map((index) => doc.nodes[index].name).sort();
}

try {
  await import("./wasm_loader_retry.mjs");

  // 1. JS / WASM ESM Library API
  const specPipe = await getSpec();
  assert.ok(specPipe.includes("Sculta-Pipe"), "specPipe contains Sculta-Pipe");
  const gbnf = await getSpec({ gbnf: true });
  assert.ok(/root\s+::=/.test(gbnf), "gbnf contains root rule");
  const deformTopic = await getSpecTopic("deform");
  assert.ok(deformTopic.includes("solidify"), "specTopic(deform) includes solidify");

  const flangeCode = `
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
`;
  const obs = await evalPipe(flangeCode, { strict: true });
  assert.equal(obs.ok, true);
  assert.ok(obs.text.includes("WT=ok") && obs.text.includes("NM=0"), obs.text);

  // #758: explicit sphere and torus rings= in WASM must stay watertight with exact face/vert counts.
  {
    const sphRings = await evalPipe("p = sphere(1, segs=6, rings=4)", { strict: true });
    assert.equal(sphRings.ok, true, sphRings.text);
    assert.equal(sphRings.parts.p.watertight, true);
    assert.equal(sphRings.parts.p.faces, 24);
    assert.equal(sphRings.parts.p.verts, 20);

    const torRings = await evalPipe("p = torus(2, 0.5, segs=6, rings=4)", { strict: true });
    assert.equal(torRings.ok, true, torRings.text);
    assert.equal(torRings.parts.p.watertight, true);
    assert.equal(torRings.parts.p.faces, 24);
    assert.equal(torRings.parts.p.verts, 24);

    const torDefault = await evalPipe("p = torus(2, 0.5, segs=6)", { strict: true });
    assert.equal(torDefault.ok, true, torDefault.text);
    assert.equal(torDefault.parts.p.faces, 72);
  }

  for (const fmt of ["glb", "step", "3mf", "stl", "obj"]) {
    const bytes = await exportMesh(flangeCode, fmt, { strict: true });
    assert.ok(bytes instanceof Uint8Array && bytes.length > 100, `export ${fmt} non-empty`);
  }
  // #808: implicit single-part export warns when other parts are omitted, and completeScene throws.
  {
    const twoParts = "a = box(1,1,1)\nb = box(1,1,1, at=(3,0,0))\n";
    const warns = [];
    const origWarn = console.warn;
    console.warn = (...a) => warns.push(a.join(" "));
    try {
      await exportMesh(twoParts, "glb", { strict: true });
      assert.equal(warns.length, 1, `expected 1 warning, got: ${warns}`);
      assert.match(warns[0], /only the last part 'b'/);
      assert.match(warns[0], /scene: true/);

      warns.length = 0;
      await exportMesh(twoParts, "glb", { strict: true, scene: true });
      await exportMesh(twoParts, "glb", { strict: true, part: "a" });
      assert.equal(warns.length, 0, `expected no warnings for explicit scene/part, got: ${warns}`);

      await assert.rejects(
        () => exportMesh(twoParts, "glb", { strict: true, completeScene: true }),
        /only the last part 'b'/
      );
    } finally {
      console.warn = origWarn;
    }
  }
  const weldedPlate = "p=box(2,2,0.4) | subsurf(4,crease=true) | cut(cyl(0.3,1,segs=32))";
  const welded = await evalPipe(weldedPlate, { strict: true });
  const weldedInv = welded.parts.p;
  assert.equal(welded.ok, true, welded.text);
  assert.equal(weldedInv.watertight, true);
  assert.equal(weldedInv.non_manifold_edges, 0);
  assert.equal(weldedInv.non_manifold_verts, 0);
  assert.equal(weldedInv.boundary_edges, 0);
  assert.equal(weldedInv.genus, 1);
  assert.ok(weldedInv.volume > 0, welded.text);
  assert.deepEqual(
    await exportMesh(weldedPlate, "glb", { strict: true }),
    await exportMesh(weldedPlate, "glb", { strict: true }),
    "welded boolean exports must remain deterministic"
  );
  const nativeWeldCli = join(ROOT, "target", "release", process.platform === "win32" ? "sculta.exe" : "sculta");
  if (existsSync(nativeWeldCli)) {
    const native = JSON.parse(execFileSync(nativeWeldCli, ["eval", "--strict", "--json"], {
      input: weldedPlate, encoding: "utf8",
    }));
    assert.equal(native.ok, true);
    for (const key of ["verts", "faces", "genus", "watertight", "non_manifold_edges", "non_manifold_verts", "boundary_edges"]) {
      assert.equal(weldedInv[key], native.parts.p[key], `native/WASM welded plate ${key}`);
    }
    assert.ok(Math.abs(weldedInv.volume - native.parts.p.volume) < 1e-9);
  }

  const png = await renderPng(flangeCode, 256, { strict: true });
  assert.equal(png[0], 0x89);
  assert.equal(png[1], 0x50); // PNG signature
  const svg = await drawSvg(flangeCode, { strict: true });
  assert.ok(svg.includes("<svg") && svg.includes("SCULTA"), "valid SVG blueprint");

  // Stateful session + tx checkpoint/rollback
  const engine = await loadSculta();
  const scaleSession = engine.createSession();
  try {
    scaleSession.eval("base = box(1,1,1)");
    const before = Buffer.from(scaleSession.exportSceneBytes("glb"));
    const place = scale => `_p = box(1,1,1)\ninst(_p, at=[(2*k,0,0) for k in range(3)], scale=${scale})`;
    assert.throws(() => scaleSession.eval(place("[0.5,0.7,0.9]")), /ambiguous/);
    assert.ok(before.equals(scaleSession.exportSceneBytes("glb")));
    assert.ok(scaleSession.eval(place("[(1,2,3)]")).ok);
  } finally {
    scaleSession.free();
  }

  const plateSession = engine.createSession();
  try {
    plateSession.eval("plate = box(4,4,2)");
    assert.throws(() => plateSession.eval("plate | cut(box(1,1,4))"), /plate = plate \| cut/);
    assert.equal(plateSession.inspect().parts.plate.volume, 32);
    assert.equal(plateSession.eval("plate = plate | cut(box(1,1,4))").parts.plate.volume, 30);
  } finally {
    plateSession.free();
  }

  const materialSession = engine.createSession();
  try {
    materialSession.eval('a = box(1,1,1) | mat("wood", color=(1,0,0))');
    const conflict = materialSession.eval('b = box(1,1,1,at=(2,0,0)) | mat("wood")', { strict: true });
    assert.equal(conflict.warnings.filter(w => w.includes('mat("wood")')).length, 1);
    const fixed = materialSession.eval('b = b | mat("wood", color=(1,0,0))');
    assert.ok(!fixed.warnings.some(w => w.includes('mat("wood")')));
  } finally {
    materialSession.free();
  }

  const booleanSession = engine.createSession();
  try {
    booleanSession.eval("base = box(2,2,2)");
    booleanSession.tx("checkpoint", "clean");
    const shifted = booleanSession.eval(
      "p = base | add(box(1,1,1) | rot(0,0,0.0000001), at=(1.499999,1,1.5))", { strict: false }
    );
    assert.equal(shifted.boolean_approximate, true);
    assert.match(shifted.text, /SCULTA_BOOLEAN_APPROXIMATE/);
    for (const data of [booleanSession.exportBytes("glb"), booleanSession.exportSceneBytes("glb")]) {
      const glb = Buffer.from(data);
      const doc = JSON.parse(glb.toString("utf8", 20, 20 + glb.readUInt32LE(12)));
      assert.equal(doc.asset.extras.boolean_approximate, true);
    }
    booleanSession.tx("rollback", "clean");
    const exact = booleanSession.eval("p = base | add(box(1,1,1), at=(1.5,1.5,1.5))");
    assert.equal(exact.boolean_approximate, false);
    assert.doesNotMatch(exact.text, /SCULTA_BOOLEAN_APPROXIMATE/);
  } finally {
    booleanSession.free();
  }
  const preview = engine.createSession();
  try {
    preview.eval("p = box(1,2,3)");
    const opts = { size: 128, view: "top" };
    const studio = preview.exportViewPngBytes(opts);
    assert.equal(studio[25], 2); // PNG truecolour
    const plain = preview.exportViewPngBytes({ ...opts, labels: false });
    assert.equal(plain[25], 2);
    assert.notDeepEqual(plain, studio);
    preview.exportViewPngBytes({ ...opts, transparent: true });
    assert.deepEqual(preview.exportViewPngBytes(opts), studio, "no alpha leaks into later previews");
    for (const scene of [false, true]) {
      preview.eval("p = p | move(1,0,0)");
      assert.equal(preview.syncStatus().stale_render, true);
      const cutout = preview.exportViewPngBytes({
        ...opts, scene, transparent: true, labels: false, markRendered: false,
      });
      assert.equal(cutout[25], 6); // PNG truecolour with alpha
      assert.equal(preview.syncStatus().stale_render, true, "deferred preview waits for the write");
      if (scene) preview.exportScenePngBytes(64, "iso");
      else preview.exportBytes("png", { size: 64, view: "iso" });
      assert.equal(preview.syncStatus().stale_render, false, "named preview refreshes the render");
    }
  } finally {
    preview.free();
  }

  const s = engine.createSession();
  s.eval("a = box(2, 2, 2)", { strict: true });
  assert.ok(s.tx("checkpoint", "v1").includes("OK checkpoint"));
  s.eval("b = cyl(0.5, 4)", { strict: true });
  assert.ok(s.inspect().text.includes("parts=2"));
  for (const [options, name] of [[{}, "b"], [{ part: "a" }, "a"]]) {
    const bytes = Buffer.from(s.exportBytes("glb", options));
    const gltf = JSON.parse(bytes.toString("utf8", 20, 20 + bytes.readUInt32LE(12)));
    assert.equal(gltf.nodes[0].name, name, "GLB node uses the exported part name");
    assert.equal(gltf.meshes[0].name, name, "GLB mesh uses the exported part name");
  }
  assert.throws(() => s.exportSceneBytes("blend"), (error) => {
    const [message, supported] = error.message.split("(supported: ");
    assert.match(message, /unsupported scene export extension '\.blend'/);
    assert.equal(
      supported,
      ".glb, .gltf, .obj, .stl, .3mf, .ply, .off, .usda, .usdz, .dae, .amf, .x3d, .wrl, .vox, .dxf, .step, .stp, .png, .svg). Closest supported format is .glb."
    );
    return true;
  });
  assert.ok(s.tx("rollback", "v1").includes("parts=1"));
  const glbMaxX = () => {
    const glb = Buffer.from(s.exportBytes("glb"));
    const doc = JSON.parse(glb.toString("utf8", 20, 20 + glb.readUInt32LE(12)));
    return doc.accessors[doc.meshes[0].primitives[0].attributes.POSITION].max[0];
  };
  const beforeSize = glbMaxX();
  const beforeUnitChange = s.syncStatus();
  assert.throws(() => s.eval("invalid(", { unit: "mm" }));
  assert.deepEqual(s.syncStatus(), beforeUnitChange);
  s.setUnit("mm");
  assert.equal(s.syncStatus().stale_export, true);
  const unitRevision = s.syncStatus().rev;
  s.setUnit("millimeters");
  assert.equal(s.syncStatus().rev, unitRevision);
  assert.ok(Math.abs(glbMaxX() / beforeSize - 0.001) < 1e-9);
  s.tx("undo");
  assert.equal(glbMaxX(), beforeSize);
  assert.doesNotMatch(s.inspect().text, /unit=mm/);
  s.eval("section(a,0)", { unit: "mm" });
  assert.match(s.inspect().text, /unit=mm/);
  s.tx("undo");
  assert.doesNotMatch(s.inspect().text, /unit=mm/);
  s.free();
  // JavaScript numbers must not wrap or truncate as they cross the WASM u32 boundary.
  const previewSession = engine.createSession();
  try {
    previewSession.eval("part = box(1,1,1)");
    assert.throws(() => previewSession.exportBytes("png", { size: 0x1_0000_0080 }), /32-bit integer/);
    assert.throws(() => previewSession.exportScenePngBytes(128.5), /32-bit integer/);
    assert.throws(() => previewSession.exportViewPngBytes({ size: -1, view: "iso" }), /32-bit integer/);
    const png = Buffer.from(previewSession.exportScenePngBytes(128));
    assert.equal(png.readUInt32BE(16), 128);
  } finally {
    previewSession.free();
  }
  console.log("PASS 1/5: JS/WASM ESM API (GLB/STEP/3MF/STL/OBJ/PNG/SVG + stateful tx)");

  // 1b. Cloudflare Workers / Edge / Browser compatibility (zero node:* imports + WebAssembly.Module + Response + trap recovery)
  const edgeSrc = readFileSync(join(ROOT, "lib", "edge.mjs"), "utf-8");
  const workerdSrc = readFileSync(join(ROOT, "lib", "workerd.mjs"), "utf-8");
  const indexSrc = readFileSync(join(ROOT, "lib", "index.mjs"), "utf-8");
  assert.ok(!edgeSrc.includes("node:"), "lib/edge.mjs must contain zero node:* references");
  assert.ok(!workerdSrc.includes("node:"), "lib/workerd.mjs must contain zero node:* references");
  assert.ok(
    workerdSrc.includes("../wasm/sculta.wasm"),
    "lib/workerd.mjs must statically import ../wasm/sculta.wasm (ending in .wasm for Wrangler)"
  );
  assert.ok(
    !/^\s*import\s+.*["']node:/m.test(indexSrc),
    "lib/index.mjs must have zero top-level node:* imports"
  );

  const wasmBytes = readFileSync(join(ROOT, "wasm", "sculta.wasm"));
  const wasmModule = new WebAssembly.Module(wasmBytes);
  const edgeEngine1 = await loadEdgeSculta(wasmModule);
  const edgeEngine2 = await loadEdgeSculta(wasmModule);
  assert.equal(edgeEngine1, edgeEngine2, "WebAssembly.Module engine is cached");
  const edgeFresh = await loadEdgeSculta(wasmModule, { fresh: true });
  assert.notEqual(edgeFresh, edgeEngine1, "{ fresh: true } allocates a distinct WASM instance");

  const edgeObs = await evalEdgePipe(flangeCode, { wasm: wasmModule, strict: true });
  assert.equal(edgeObs.ok, true);
  assert.ok(edgeObs.text.includes("WT=ok") && edgeObs.text.includes("NM=0"), edgeObs.text);

  // Unsigned wasm32 pointers (> 2 GiB return as negative i32 in JS) must be decoded with >>> 0 (#816).
  {
    const { ScultaEngine } = await import("../lib/edge.mjs");
    const highPtr = 0x8000_0010 | 0; // -2147483632 signed, 2147483664 unsigned
    let deallocPtr = null;
    const fakeInstance = {
      exports: {
        memory: new WebAssembly.Memory({ initial: 1 }),
        sculta_boolean_nudge_policy_version: () => 2,
        sculta_session_new: () => 1,
        sculta_alloc: () => highPtr,
        sculta_dealloc: (p) => { deallocPtr = p; },
        sculta_result_ptr: () => highPtr,
        sculta_result_len: () => 0,
        sculta_result_is_err: () => 0,
      },
    };
    const fakeEngine = new ScultaEngine(fakeInstance);
    let seenPtr = null;
    fakeEngine._withBytes(new Uint8Array(0), (p) => { seenPtr = p; });
    assert.equal(seenPtr, 0x8000_0010, "_withBytes must pass unsigned ptr > 2 GiB");
    assert.equal(deallocPtr, 0x8000_0010, "_withBytes must dealloc unsigned ptr > 2 GiB");
    // With signed i32, V8 reports "Start offset -2147483632 ..."; with >>> 0 it sees unsigned +2147483664.
    assert.throws(
      () => fakeEngine._readResultBytes(),
      (err) => err instanceof RangeError && !err.message.includes("-")
    );
    fakeInstance.exports.sculta_result_ptr = () => 0;
    fakeInstance.exports.sculta_result_len = () => (0x8000_0004 | 0);
    assert.throws(
      () => fakeEngine._readResultBytes(),
      (err) => err instanceof RangeError && err.message.includes("2147483652") && !err.message.includes("-")
    );
  }
  const edgeGlb = await exportEdgeMesh(flangeCode, "glb", { wasm: wasmModule, strict: true });
  assert.ok(edgeGlb instanceof Uint8Array && edgeGlb.length > 500, "edge GLB non-empty");
  const edgePng = await renderEdgePng(flangeCode, 128, { wasm: wasmModule, strict: true });
  assert.equal(edgePng[0], 0x89);
  assert.equal(edgePng[1], 0x50);
  const edgeSvg = await drawEdgeSvg(flangeCode, { wasm: wasmModule, strict: true });
  assert.ok(edgeSvg.includes("<svg"));
  assert.ok((await getEdgeSpec({ wasm: wasmModule })).includes("Sculta-Pipe"));
  assert.ok((await getEdgeSpecTopic("deform", { wasm: wasmModule })).includes("solidify"));

  const es = edgeEngine1.createSession();
  es.eval("a = box(1,1,1, z0=0)\nb = cyl(0.3, 2, z0=1)", { strict: true });
  const cleanLint = es.lint();
  assert.equal(cleanLint.clean, true, `expected clean lint, got ${JSON.stringify(cleanLint)}`);
  assert.equal(cleanLint.contacts.length, 1);
  assert.equal(cleanLint.contacts[0].kind, "FlushContact");
  es.eval("clash = box(1,1,1, at=(0.2,0,0.5))", { strict: true });
  const badLint = es.lint();
  assert.equal(badLint.clean, false);
  assert.ok(badLint.findings.some((f) => f.code === "PART_INTERSECTION"), JSON.stringify(badLint));
  const sceneGlb = es.exportSceneBytes();
  assert.ok(sceneGlb instanceof Uint8Array && sceneGlb.length > 200, "edge exportSceneBytes non-empty");
  es.free();

  // Browser Response + WebAssembly.Instance loading paths
  for (const contentType of ["application/wasm", "application/wasm; charset=utf-8", "Application/Wasm"]) {
    const response = new Response(wasmBytes, { headers: { "content-type": contentType } });
    const resEngine = await loadEdgeSculta(response, { fresh: true });
    const rs = resEngine.createSession();
    assert.equal(rs.eval("a = box(1,1,1)", { strict: true }).ok, true, contentType);
    rs.free();
  }

  const rawInstance = new WebAssembly.Instance(wasmModule, {});
  const instEngine = await loadSculta(rawInstance, { fresh: true });
  const is = instEngine.createSession();
  assert.equal(is.eval("a = cyl(0.5, 2)", { strict: true }).ok, true);
  is.free();

  // Trap recovery: WebAssembly.RuntimeError evicts cached engine cleanly
  const trapMod = new WebAssembly.Module(wasmBytes);
  const cachedBeforeTrap = await loadEdgeSculta(trapMod);
  cachedBeforeTrap.exports = {
    ...cachedBeforeTrap.exports,
    sculta_spec() {
      throw new WebAssembly.RuntimeError("unreachable");
    },
  };
  assert.throws(() => cachedBeforeTrap.spec(), WebAssembly.RuntimeError);
  const recoveredEngine = await loadEdgeSculta(trapMod);
  assert.notEqual(recoveredEngine, cachedBeforeTrap, "trapped WASM engine is evicted from cache");
  assert.ok(recoveredEngine.spec().includes("Sculta-Pipe"));
  console.log("PASS 2/5: Edge / Cloudflare Workers / Browser API (WebAssembly.Module, Response, trap recovery, zero node:*)");

  // 2. CLI bin/sculta.mjs
  const pkgVersion = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf-8")).version;
  const cli = join(ROOT, "bin", "sculta.mjs");
  const ver = execFileSync(process.execPath, [cli, "--version"], { encoding: "utf-8" }).trim();
  assert.equal(ver, `sculta ${pkgVersion}`, ver);

  const boxInput = { input: "p = box(1,1,1)\n", encoding: "utf-8" };
  const critique = execFileSync(process.execPath, [cli, "eval", "--critique", "--raw-box"], boxInput);
  assert.match(critique, /^lint\[INFO\|RAW_BOX\]: p: .+/m);
  const scalarInput = { input: "w = 5\n", encoding: "utf8" };
  const emptyLint = JSON.parse(execFileSync(process.execPath, [cli, "lint", "--json"], scalarInput));
  assert.equal(emptyLint.clean, false);
  assert.equal(emptyLint.findings[0].code, "EMPTY_SCENE");
  assert.equal(emptyLint.critique, null);
  const scalarEval = execFileSync(process.execPath, [cli, "eval", "--critique"], scalarInput);
  assert.doesNotMatch(scalarEval, /EMPTY_SCENE|lint\[/);
  const cleanCritique = execFileSync(process.execPath, [cli, "eval", "--critique"], boxInput);
  assert.doesNotMatch(cleanCritique, /lint/i);

  const cliGlb = join(tmp, "cli.glb");
  const cliPng = join(tmp, "cli.png");
  const cliSvg = join(tmp, "cli.svg");
  const cliOut = execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--out", cliGlb, "--render", cliPng, "--draw", cliSvg],
    { input: flangeCode, encoding: "utf-8" }
  );
  assert.ok(cliOut.includes("WT=ok") && cliOut.includes("NM=0"), cliOut);
  assert.ok(statSync(cliGlb).size > 500 && statSync(cliPng).size > 1000 && statSync(cliSvg).size > 500);

  // CLI --unit flag and unit-labeled SVG blueprints
  const mmSvg = join(tmp, "mm.svg");
  const mmOut = execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--unit", "mm", "--draw", mmSvg],
    { input: "p = box(100, 50, 20)\n", encoding: "utf-8" }
  );
  assert.ok(mmOut.includes("unit=mm"), mmOut);
  const mmSvgText = readFileSync(mmSvg, "utf-8");
  assert.ok(mmSvgText.includes("100.000 mm") && mmSvgText.includes("mm^3"), "SVG labels reflect --unit mm");

  // Multi-part CLI --scene parity (.glb/.obj/.3mf/.stl/.step + --render --view iso + --draw) and single-part NOTE
  const multiCode = `
    base = box(3, 3, 0.4, z0=0) | mat("wood", color=(0.25, 0.16, 0.10))
    steam = sphere(0.5, at=(0, 0, 1.2)) | mat("steam", color=(1, 1, 1), alpha=0.3, double_sided=true)
  `;
  const noSceneGlb = join(tmp, "no-scene.glb");
  const noSceneRun = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cli, "eval", "--out", noSceneGlb], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, out, err }));
    child.stdin.write(multiCode);
    child.stdin.end();
  });
  assert.equal(noSceneRun.code, 0, noSceneRun.err);
  assert.ok(noSceneRun.err.includes("--scene"), `expected --scene hint on stderr, got: ${noSceneRun.err}`);

  const multiSceneObj = join(tmp, "multi-scene.obj");
  const multiSceneGlb = join(tmp, "multi-scene.glb");
  const multiScene3mf = join(tmp, "multi-scene.3mf");
  const multiSceneStl = join(tmp, "multi-scene.stl");
  const multiSceneStep = join(tmp, "multi-scene.step");
  const multiSceneIsoPng = join(tmp, "multi-scene-iso.png");
  const multiSceneSvg = join(tmp, "multi-scene.svg");
  execFileSync(
    process.execPath,
    [cli, "eval", "--scene", "--out", multiSceneObj, "--render", multiSceneIsoPng, "--view", "iso", "--draw", multiSceneSvg],
    { input: multiCode, encoding: "utf-8" }
  );
  const sceneObjText = readFileSync(multiSceneObj, "utf-8");
  assert.ok(sceneObjText.includes("o base") && sceneObjText.includes("o steam"), "CLI --scene .obj exports all parts");
  assert.ok(statSync(multiSceneIsoPng).size > 500 && statSync(multiSceneSvg).size > 500);
  execFileSync(process.execPath, [
    cli, "eval", "--scene", "--out", multiSceneGlb, "-o", multiScene3mf,
    "--out", `${multiSceneStl}, ${multiSceneStep}`,
  ], { input: multiCode, encoding: "utf-8" });
  for (const p of [multiSceneGlb, multiScene3mf, multiSceneStl, multiSceneStep]) {
    assert.ok(statSync(p).size > 200, `CLI --scene export empty: ${p}`);
  }
  const preserved = join(tmp, "existing.GLB");
  writeFileSync(preserved, "previous export");
  for (const flags of [[], ["--scene"]]) {
    for (const bad of ["unsupported.fbx", "no-extension"]) {
      const path = join(tmp, bad);
      const result = spawnSync(process.execPath, [cli, "eval", ...flags, "--json", "-o", preserved, "-o", path], boxInput);
      assert.equal(result.status, 1);
      const { error } = JSON.parse(result.stdout);
      assert.ok(error.includes(path));
      if (bad.endsWith(".fbx")) assert.match(error, /\.glb/);
      assert.equal(readFileSync(preserved, "utf8"), "previous export");
      assert.equal(existsSync(path), false);
    }
  }
  const skipped = join(tmp, "skipped.glb");
  const empty = spawnSync(process.execPath, [cli, "eval", "--out", skipped, "-o", "bad.stl,"], boxInput);
  assert.equal(empty.status, 2);
  assert.equal(existsSync(skipped), false);
  for (const scene of [false, true]) {
    const direct = join(tmp, scene ? "direct-scene.png" : "direct-part.png");
    const rendered = join(tmp, scene ? "rendered-scene.png" : "rendered-part.png");
    const flags = scene ? ["--scene"] : [];
    execFileSync(process.execPath, [
      cli, "eval", ...flags, "--out", direct, "--render", rendered, "--size", "128", "--view", "iso",
    ], { input: multiCode, encoding: "utf-8" });
    const image = readFileSync(direct);
    assert.equal(image.readUInt32BE(16), 128);
    assert.deepEqual(image, readFileSync(rendered));
  }
  assert.deepEqual(sceneNodeNames(multiSceneGlb), ["base", "steam"]);
  const helpText = execFileSync(process.execPath, [cli, "--help"], { encoding: "utf-8" });
  assert.ok(helpText.includes("KEY OPTIONS:") && helpText.includes("--scene"), "CLI --help explains --scene");

  assert.equal(execFileSync(process.execPath, [cli, "help"], { encoding: "utf-8" }), helpText);
  assert.equal(execFileSync(process.execPath, [cli, "help", "help"], { encoding: "utf-8" }), helpText);
  for (const [args, command, expected] of [
    [["eval", "--help"], "eval", "--strict"],
    [["lint", "-h"], "lint", "--raw-box"],
    [["render", "--help"], "render", "--view"],
    [["draw", "missing.sculta", "--help"], "draw", "--out"],
    [["spec", "--help"], "spec", "--gbnf"],
    [["mcp", "--help"], "mcp", "--root"],
    [["version", "--help"], "version", "-V"],
    [["help", "eval"], "eval", "--strict"],
  ]) {
    const result = spawnSync(process.execPath, [cli, ...args], { encoding: "utf-8" });
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stderr, "");
    assert.ok(result.stdout.startsWith(`USAGE:\n  sculta ${command} `), result.stdout);
    assert.ok(result.stdout.includes(expected), result.stdout);
    assert.doesNotMatch(
      result.stdout,
      /--no-fs|--allow-import-dir|--fs-root|--contact-tolerance|--report-disjoint|--camera/
    );
    if (command === "eval" || command === "lint") {
      assert.ok(result.stdout.includes("--profile"), result.stdout);
      assert.ok(result.stdout.includes("visual"), result.stdout);
    }
  }
  {
    const seatedScript = "body = box(20, 20, 10, at=(0, 0, 5))\npin = cyl(1.2, 4, at=(0, 0, 9.5))\n";
    const genRes = spawnSync(process.execPath, [cli, "eval", "--critique"], {
      input: seatedScript,
      encoding: "utf-8",
    });
    assert.equal(genRes.status, 0, genRes.stderr);
    assert.ok(genRes.stdout.includes("PART_INTERSECTION"), genRes.stdout);
    const visRes = spawnSync(process.execPath, [cli, "eval", "--profile", "visual"], {
      input: seatedScript,
      encoding: "utf-8",
    });
    assert.equal(visRes.status, 0, visRes.stderr);
    assert.ok(!visRes.stdout.includes("PART_INTERSECTION"), visRes.stdout);
  }
  for (const [args, expected] of [
    [["help", "bogus"], ["unknown subcommand 'bogus'", "sculta --help"]],
    [["docs"], ["sculta spec", "sculta --help"]],
    [["help", "docs"], ["sculta spec", "sculta --help"]],
  ]) {
    const result = spawnSync(process.execPath, [cli, ...args], { encoding: "utf-8" });
    assert.equal(result.status, 2, result.stderr);
    assert.equal(result.stdout, "");
    for (const text of expected) assert.ok(result.stderr.includes(text), result.stderr);
  }

  // Unknown CLI flags exit with status 2 (usage error)
  let badFlagCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--bogus-flag"], { input: "p = box(1,1,1)\n", stdio: "pipe" });
  } catch (err) {
    badFlagCode = err.status;
  }
  assert.equal(badFlagCode, 2, "unknown flag must exit with code 2");

  // Empty shell substitutions must not disable previews or silently read stdin.
  const untouched = join(tmp, "blank-option.stl");
  for (const args of [["--render", ""], ["--draw", " "], [""], ["--", ""]]) {
    const result = spawnSync(process.execPath, [cli, "eval", "-o", untouched, ...args], boxInput);
    assert.equal(result.status, 2, result.stderr);
    assert.match(result.stderr, /requires|empty input path/);
    assert.equal(existsSync(untouched), false);
  }

  // An absent option value must not consume the next option.
  const missingOutPath = spawnSync(process.execPath, [cli, "eval", "--out", "--json"], boxInput);
  assert.equal(missingOutPath.status, 2, missingOutPath.stderr);
  assert.match(missingOutPath.stderr, /--out requires output path/);
  const oversized = spawnSync(process.execPath, [cli, "eval", "--size", "4294967296"], boxInput);
  assert.equal(oversized.status, 2, oversized.stderr);
  const dashScript = join(tmp, "-part.sculta");
  writeFileSync(dashScript, boxInput.input);
  const dashInput = spawnSync(process.execPath, [cli, "eval", "--json", "--", "-part.sculta"], {
    cwd: tmp,
    encoding: "utf-8",
  });
  assert.equal(dashInput.status, 0, dashInput.stderr);
  assert.equal(JSON.parse(dashInput.stdout).ok, true);

  // An invalid unit is discovered after stdin has been read and the WASM session opened.
  const invalidUnit = spawnSync(process.execPath, [cli, "eval", "--json", "--unit", "invalid", "-"], {
    input: "a = box(1,1,1)\n", encoding: "utf-8",
  });
  assert.equal(invalidUnit.status, 2, invalidUnit.stderr);
  assert.match(invalidUnit.stderr, /^ERR: .*invalid/m);
  assert.equal(invalidUnit.stdout, "", "usage errors are diagnostics on stderr even with --json");

  // Input I/O failures are operational errors, just like export I/O failures.
  const missingScript = join(tmp, "missing.sculta");
  for (const command of ["eval", "lint"]) {
    const missingJson = spawnSync(process.execPath, [cli, command, "--json", missingScript], {
      encoding: "utf-8",
    });
    assert.equal(missingJson.status, 1, missingJson.stderr);
    assert.equal(missingJson.stderr, "");
    const failure = JSON.parse(missingJson.stdout);
    assert.equal(failure.ok, false);
    assert.match(failure.error, /ENOENT.*missing\.sculta/u);
  }
  const missingText = spawnSync(process.execPath, [cli, "eval", missingScript], {
    encoding: "utf-8",
  });
  assert.equal(missingText.status, 1);
  assert.equal(missingText.stdout, "");
  assert.match(missingText.stderr, /^ERR: ENOENT.*missing\.sculta/mu);

  // Issue #846: exportViewPngBytes rejects non-empty part combined with scene=true without marking rendered.
  {
    const s846 = engine.createSession();
    try {
      s846.eval("a = box(2,3,4)\nb = sphere(1) | move(6,0,0)\n");
      const beforeSync = s846.syncStatus();
      for (const bad of [{ part: "a", scene: true }, { part: "missing", scene: true }]) {
        assert.throws(
          () => s846.exportViewPngBytes({ size: 128, ...bad }),
          /Choose 'part' or 'scene=true'/,
          `expected conflict error for ${JSON.stringify(bad)}`
        );
      }
      assert.equal(s846.syncStatus().render_stale, beforeSync.render_stale);
      assert.ok(s846.exportViewPngBytes({ part: "", scene: true, size: 128 }).length > 0);
    } finally {
      s846.free();
    }
  }

  // Issue #843: renderPng / exportMesh forward diagnostic mode for both single-part and scene renders.
  {
    const code843 = "a = box(2,3,4)\nb = sphere(1) | move(6,0,0)\n";
    const s843 = engine.createSession();
    try {
      s843.eval(code843);
      for (const scene of [false, true]) {
        const target = scene ? { scene: true } : { part: "a" };
        const shaded = await renderPng(code843, 128, target);
        for (const mode of ["wire", "section"]) {
          const oneShot = await renderPng(code843, 128, { ...target, mode });
          const fromSession = s843.exportViewPngBytes({ size: 128, ...target, mode });
          assert.notEqual(Buffer.compare(shaded, oneShot), 0, `renderPng mode=${mode} scene=${scene} must differ from shaded`);
          assert.equal(Buffer.compare(oneShot, fromSession), 0, `renderPng mode=${mode} scene=${scene} must match session`);
        }
      }
    } finally {
      s843.free();
    }
  }

  // Issue #844: npm CLI preloads local OBJ whose double-quoted filename contains an apostrophe.
  {
    const apoName = "O'Brien.obj";
    const apoObj = await exportMesh("a = box(2,3,4)\n", "obj");
    writeFileSync(join(tmp, apoName), apoObj);
    const apoRes = spawnSync(process.execPath, [cli, "eval", "--json"], {
      cwd: tmp,
      input: `b = load("${apoName}")\n`,
      encoding: "utf-8",
    });
    assert.equal(apoRes.status, 0, apoRes.stdout + apoRes.stderr);
    assert.equal(JSON.parse(apoRes.stdout).ok, true);
  }

  // Issue #842: npm CLI rejects an invalid --view before overwriting an earlier mesh output in either order.
  {
    const priorObj = join(tmp, "prior-842.obj");
    const previewPng = join(tmp, "preview-842.png");
    for (const args of [
      ["--out", `${priorObj},${previewPng}`, "--view", "sideways"],
      ["--out", `${previewPng},${priorObj}`, "--view", "sideways"],
      ["--out", priorObj, "--render", previewPng, "--view", "sideways"],
    ]) {
      writeFileSync(priorObj, "KEEP");
      const r = spawnSync(process.execPath, [cli, "eval", "--json", ...args], {
        input: "a = box(2,3,4)\n",
        encoding: "utf-8",
      });
      assert.equal(r.status, 1, r.stdout + r.stderr);
      const parsed = JSON.parse(r.stdout);
      assert.equal(parsed.ok, false);
      assert.match(parsed.error, /unknown render view 'sideways'/);
      assert.equal(readFileSync(priorObj, "utf-8"), "KEEP", `sentinel overwritten for ${args.join(" ")}`);
    }
  }

  // Issue #306: docs/agent-setup.md smoke test (including features(flange)) works on WASM CLI
  const setupSmoke = spawnSync(process.execPath, [cli, "eval", "--strict", "-"], {
    input: [
      "flange = box(4, 2, 0.4)",
      '  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)',
      "  | cut(cyl(0.5, 1))",
      "  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])",
      "section(flange, 0.0)",
      "features(flange)",
      "",
    ].join("\n"),
    encoding: "utf-8",
  });
  assert.equal(setupSmoke.status, 0, setupSmoke.stderr);
  assert.ok(
    setupSmoke.stdout.includes("WT=ok") &&
      setupSmoke.stdout.includes("g=5") &&
      setupSmoke.stdout.includes("loops=6") &&
      setupSmoke.stdout.includes("planes(6):") &&
      setupSmoke.stdout.includes("cylinders(5):"),
    setupSmoke.stdout
  );

  // Issue #84: strict invariant violation exits with status 3 (while syntax error exits 1)
  let strictFailCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "-"], { input: "a = revolve([(0.2, 0), (1, 0), (0.2, 1), (1, 1)])\n", stdio: "pipe" });
  } catch (err) {
    strictFailCode = err.status;
  }
  assert.equal(strictFailCode, 3, "strict invariant violation must exit with code 3");

  const shiftedOut = join(tmp, "shifted.stl");
  const shiftedCli = spawnSync(process.execPath, [cli, "eval", "--json", "--out", shiftedOut, "-"], {
    input: "p=box(2,2,2)|add(box(1,1,1)|rot(0,0,0.0000001),at=(1.499999,1,1.5))",
    encoding: "utf-8",
  });
  assert.equal(shiftedCli.status, 3, shiftedCli.stderr);
  assert.match(JSON.parse(shiftedCli.stdout).error, /invariant violation on 'p': SCULTA_BOOLEAN_APPROXIMATE/);
  assert.ok(!existsSync(shiftedOut));

  // A JSON caller should learn when only the last part was written, even with several outputs.
  for (const command of ["eval", "lint"]) {
    for (const scene of [false, true]) {
      const result = spawnSync(process.execPath, [
        cli, command, "--json", ...(scene ? ["--scene"] : []),
        "--out", join(tmp, "parts.glb"), "-o", join(tmp, "parts.stl"), "-",
      ], { input: "a = box(1,1,1)\nb = box(1,1,1, at=(3,0,0))\n", encoding: "utf-8" });
      assert.equal(result.status, 0, result.stderr);
      const warnings = JSON.parse(result.stdout).warnings ?? [];
      assert.equal(warnings.length, scene ? 0 : 1, result.stdout);
      if (!scene) assert.match(warnings[0], /only the last part.*--scene/);
    }
  }

  const strictJson = spawnSync(process.execPath, [cli, "eval", "--strict", "--json", "-"], {
    input: "a = revolve([(0.2, 0), (1, 0), (0.2, 1), (1, 1)])\n", encoding: "utf-8",
  });
  assert.equal(strictJson.status, 3, strictJson.stderr);
  const strictError = JSON.parse(strictJson.stdout);
  assert.equal(strictError.ok, false);
  assert.match(strictError.error, /invariant violation/);

  // Invalid dimensions fail before manifold checks, even in permissive mode.
  for (const [dialect, input, diagnostic] of [
    ["pipe", "p = torus(1,1)", /minor radius/],
    ["compact", "new p tor 1 2", /minor radius/],
    ["pipe", "p = box(1,1,1) | extrude(top,0)", /non-zero/],
    ["compact", "new p box 1 1 1\next p top -0", /non-zero/],
  ]) {
    const result = spawnSync(process.execPath, [cli, "eval", "--no-strict", "--dialect", dialect, "--json", "-"], {
      input, encoding: "utf-8",
    });
    assert.equal(result.status, 1, result.stdout);
    assert.match(JSON.parse(result.stdout).error, diagnostic);
  }

  let syntaxErrCode = 0;
  try {
    execFileSync(process.execPath, [cli, "eval", "--strict", "-"], { input: "a = box(1,\n", stdio: "pipe" });
  } catch (err) {
    syntaxErrCode = err.status;
  }
  assert.equal(syntaxErrCode, 1, "syntax error must exit with code 1");

  // pow's last bit can differ between native and WASM, so rand rejects such a value instead of moving
  // the part: 2^1.5 is not whole, and 3^33.2 is whole on both targets but a different number and beyond 2^32.
  // crates/sculta-lang/tests/expression_maths.rs pins the same text on native.
  for (const expr of ["pow(2,1.5)", "pow(3,33.2)"]) {
    let randErr = "";
    try {
      execFileSync(process.execPath, [cli, "eval", "--strict", "-"], {
        input: `_p = box(0.05,0.05,0.05)\ninst(_p, at=[(rand(${expr}),0,0)], name="sample")\n`,
        stdio: "pipe",
      });
    } catch (err) {
      randErr = String(err.stderr);
    }
    assert.equal(
      randErr.trim(),
      "ERR: line 2: rand(): i must be a whole number from -2^32 to 2^32, such as a loop index or a literal seed",
      `rand(${expr}) must fail the same way on every target`
    );
  }

  // --render always writes PNG and --draw always writes SVG: a path with another extension exits 2 and writes nothing
  for (const [args, msg, file] of [
    [["eval", "--render", join(tmp, "shot.jpg")], "--render expects a .png path", "shot.jpg"],
    [["eval", "--draw", join(tmp, "sheet.png")], "--draw expects a .svg path", "sheet.png"],
    [["render", "--out", join(tmp, "r.jpg")], "--out expects a .png path", "r.jpg"],
    [["draw", "--out", join(tmp, "d.png")], "--out expects a .svg path", "d.png"],
  ]) {
    let code = 0;
    let stderr = "";
    try {
      execFileSync(process.execPath, [cli, ...args, "-"], { input: "a = box(1, 1, 1)\n", stdio: "pipe" });
    } catch (err) {
      code = err.status;
      stderr = String(err.stderr);
    }
    assert.equal(code, 2, `${args.join(" ")} must exit with code 2`);
    assert.ok(stderr.includes(msg), `${args.join(" ")}: ${stderr}`);
    assert.throws(() => statSync(join(tmp, file)), `${args.join(" ")} must not write ${file}`);
  }

  // Issue #58: --scene renders & draws all named parts, and --view selects single-angle camera
  const twoPartCode = "a = box(1, 1, 1)\nb = sphere(0.5) | move(3, 0, 0)\n";
  const conflicting = { part: "a", scene: true };
  const conflict = /Choose 'part' or 'scene=true'/;
  await assert.rejects(exportMesh(twoPartCode, "glb", conflicting), conflict);
  await assert.rejects(renderPng(twoPartCode, 128, conflicting), conflict);
  await assert.rejects(drawSvg(twoPartCode, conflicting), conflict);
  assert.ok((await exportMesh(twoPartCode, "glb", { part: "a" })).length > 0);
  assert.ok((await exportMesh(twoPartCode, "glb", { scene: true })).length > 0);
  const singlePng = join(tmp, "single.png");
  const singleSvg = join(tmp, "single.svg");
  const scenePng = join(tmp, "scene.png");
  const sceneIsoPng = join(tmp, "scene-iso.png");
  const sceneSvg = join(tmp, "scene.svg");
  execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--render", singlePng, "--draw", singleSvg],
    { input: twoPartCode, encoding: "utf-8" }
  );
  execFileSync(
    process.execPath,
    [cli, "eval", "--strict", "--scene", "--render", scenePng, "--draw", sceneSvg],
    { input: twoPartCode, encoding: "utf-8" }
  );
  execFileSync(
    process.execPath,
    [cli, "render", "--scene", "--size", "256", "--view", "iso", "--out", sceneIsoPng],
    { input: twoPartCode, encoding: "utf-8" }
  );
  const singleSvgText = readFileSync(singleSvg, "utf-8");
  const sceneSvgText = readFileSync(sceneSvg, "utf-8");
  assert.ok(singleSvgText.includes("1.000 m"), "single-part SVG should span only sphere (1.000 m)");
  assert.ok(sceneSvgText.includes("4.000 m"), "scene SVG must span both box and shifted sphere (4.000 m)");
  const singlePngBytes = readFileSync(singlePng);
  const scenePngBytes = readFileSync(scenePng);
  const sceneIsoBytes = readFileSync(sceneIsoPng);
  assert.ok(!singlePngBytes.equals(scenePngBytes), "--scene --render PNG must differ from single-part PNG");
  assert.equal(sceneIsoBytes[0], 0x89);
  assert.equal(sceneIsoBytes[1], 0x50);
  const topViewBytes = await renderPng(twoPartCode, 128, { scene: true, view: "top", strict: true });
  assert.equal(topViewBytes[0], 0x89);
  assert.equal(topViewBytes[1], 0x50);

  // #794: `sculta inspect <file>` and CLI `load()` asset preloading in WASM CLI.
  {
    const fixtureStl = join(ROOT, "tests", "e2e", "fixtures", "cube_40mm.stl");
    const inspText = execFileSync(process.execPath, [cli, "inspect", fixtureStl], {
      encoding: "utf-8",
    });
    assert.ok(inspText.includes("WT=ok") && inspText.includes("vol="), `inspect output: ${inspText}`);
    const inspJson = JSON.parse(
      execFileSync(process.execPath, [cli, "inspect", "--json", fixtureStl], {
        encoding: "utf-8",
      })
    );
    assert.equal(inspJson.ok, true);
    assert.equal(inspJson.invariants.watertight, true);

    const loadedEval = execFileSync(process.execPath, [cli, "eval", "--strict", "-"], {
      input: `a = load(${JSON.stringify(fixtureStl)})\n`,
      encoding: "utf-8",
    });
    assert.ok(loadedEval.includes("WT=ok") && loadedEval.includes("NM=0"), `CLI load(): ${loadedEval}`);
  }
  console.log("PASS 3/5: CLI bin/sculta.mjs (eval --strict, inspect, load(), --unit mm, --scene, --view, exit codes, .glb/.png/.svg)");

  // 3. Test every recipe inside skills/sculta/SKILL.md via npm WASM CLI + verify packaged docs/llms.txt links (#102, #103, #790)
  const skillMd = readFileSync(join(ROOT, "skills", "sculta", "SKILL.md"), "utf-8");
  const recipes = [...skillMd.matchAll(/```sculta\r?\n([\s\S]*?)\r?\n```/g)].map((m) => m[1]);
  assert.equal(recipes.length, 6, "SKILL.md has 6 recipes");
  const docsReadme = readFileSync(join(ROOT, "docs", "README.md"), "utf-8");
  assert.ok(docsReadme.includes("six smoke-tested `Sculta-Pipe` recipes"), "docs/README.md recipe count matches SKILL.md");
  const pkgJson = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf-8"));
  assert.ok(pkgJson.files.includes("docs/"), "package.json files must include docs/ so llms.txt links resolve");
  const llmsTxt = readFileSync(join(ROOT, "llms.txt"), "utf-8");
  const docsLinks = [...llmsTxt.matchAll(/\]\((docs\/[^)]+)\)/g)].map((m) => m[1]);
  assert.ok(docsLinks.length >= 6, "llms.txt links docs/ pages");
  for (const rel of docsLinks) {
    assert.ok(statSync(join(ROOT, rel)).isFile(), `llms.txt link target missing: ${rel}`);
  }
  for (let i = 0; i < recipes.length; i++) {
    const out = execFileSync(process.execPath, [cli, "eval", "--strict"], {
      input: recipes[i],
      encoding: "utf-8",
    });
    assert.ok(out.includes("WT=ok") && out.includes("NM=0"), `SKILL.md recipe ${i + 1} failed: ${out}`);
  }
  console.log(`PASS 4/5: SKILL.md (${recipes.length}/${recipes.length} recipes verified on WASM CLI)`);

  // 4. MCP stdio server bin/sculta-mcp.mjs (full native parity: fused eval+out, batch paths[], view, inspect(part), delta-first, staleness, --log)
  const mcpGlb = join(tmp, "mcp.glb");
  const mcpSceneGlb = join(tmp, "mcp-scene.glb");
  const mcpPng = join(tmp, "nested", "mcp.png");
  const mcpIsoPng = join(tmp, "mcp-iso.png");
  const mcpSvg = join(tmp, "mcp-scene.svg");
  const completedExport = join(tmp, "partial-export.glb");
  const failedExport = join(tmp, "blocked-export.glb");
  const skippedExport = join(tmp, "skipped-export.glb");
  mkdirSync(failedExport);
  const mcpLog = join(tmp, "mcp-session.jsonl");
  const requests = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    {
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: {
        name: "eval",
        arguments: {
          code: "p0 = box(2,2,1) | bevel(vertical, 0.2)\np1 = box(1,1,1, at=(4,0,0))\np2 = cyl(0.5, 1, at=(8,0,0))",
          strict: true,
          out: [mcpIsoPng, mcpSceneGlb, mcpSvg],
          scene: true,
          size: 128,
          view: "iso",
        },
      },
    },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "inspect", arguments: { topic: "deform" } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "inspect", arguments: { part: "p2" } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", tag: "base" } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "eval", arguments: { code: "p1 = p1 | bevel(vertical, 0.1)", strict: true } } },
    { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "export", arguments: { paths: [mcpGlb, mcpPng], size: 256, view: "front" } } },
    { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "inspect", arguments: { lint: true } } },
    { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "eval", arguments: { code: "clash = box(2,2,2, at=(0.5,0,0))" } } },
    { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: "eval", arguments: { code: "bad = box(1,1,1) | solidify()" } } },
    { jsonrpc: "2.0", id: 12, method: "tools/call", params: { name: "eval", arguments: { code: "extra = box(1,1,1, at=(12,0,0))", out: [join(tmp, "bad.xyz")], scene: true } } },
    { jsonrpc: "2.0", id: 13, method: "tools/call", params: { name: "eval", arguments: { code: "tiny = box(0.012,0.01,0.008)", out: [join(tmp, "tiny.glb")] } } },
    { jsonrpc: "2.0", id: 14, method: "tools/call", params: { name: "export", arguments: { paths: [completedExport, failedExport, skippedExport] } } },
  ];
  const mcpResponses = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs"), "--log", mcpLog], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`MCP exited ${code}: ${err}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    child.stdin.write(requests.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });

  assert.equal(mcpResponses.length, requests.length);
  assert.equal(mcpResponses[1].result.tools.length, 4);
  assert.equal(mcpResponses[1].result.tools[0].inputSchema.properties.part.type, "string");
  const inspectTool = mcpResponses[1].result.tools.find((t) => t.name === "inspect");
  assert.ok(
    inspectTool.inputSchema.properties.topic.enum.includes("normals"),
    `inspect topic enum must advertise normals: ${JSON.stringify(inspectTool.inputSchema.properties.topic.enum)}`
  );
  for (let i = 2; i <= 9; i++) {
    assert.equal(
      mcpResponses[i].result.isError,
      false,
      `MCP tool call ${i} unexpectedly errored: ${JSON.stringify(mcpResponses[i])}`
    );
  }
  // Fused eval + out[] returned text + inline iso PNG (and 0 lint tokens on clean scene)
  assert.ok(mcpResponses[2].result.content[0].text.includes("WT=ok"));
  assert.ok(!mcpResponses[2].result.content[0].text.includes("lint["));
  assert.ok(mcpResponses[2].result.content[0].text.includes("scene iso preview"));
  assert.equal(mcpResponses[2].result.content.length, 2);
  assert.equal(mcpResponses[2].result.content[1].type, "image");
  assert.ok(mcpResponses[3].result.content[0].text.includes("solidify"));
  // Single-part drill-down omits p0/p1, reports sync status, and includes compiled CAD features
  const partText = mcpResponses[4].result.content[0].text;
  assert.ok(partText.includes("- p2:") && !partText.includes("- p0:") && partText.includes("sync: rev=r1"), partText);
  assert.ok(partText.includes("features(p2):") && partText.includes("boss axis=+z r=0.500") && partText.includes("wall_p01="), partText);
  // Delta-first incremental eval collapses unchanged p0, p2 and reports stale render/export
  const incText = mcpResponses[6].result.content[0].text;
  assert.ok(incText.includes("unchanged(2): p0, p2 (all WT=ok)"), incText);
  assert.ok(incText.includes("sync: rev=r2 render=r1(stale) export=r1(stale)"), incText);
  // Batched export(paths[]) auto-creates nested dirs, returns inline front PNG, and warns about single-part multi-part export
  const pngContent = mcpResponses[7].result.content;
  assert.equal(pngContent.length, 2, "PNG export must return text + inline MCP image block");
  assert.ok(pngContent[0].text.includes("NOTE: exported last part 'p1' only (parts=3); pass scene=true for all parts"), pngContent[0].text);
  assert.equal(pngContent[1].type, "image");
  assert.equal(pngContent[1].mimeType, "image/png");
  assert.deepEqual(sceneNodeNames(mcpSceneGlb), ["p0", "p1", "p2"]);
  assert.ok(Buffer.from(pngContent[1].data, "base64").subarray(0, 4).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47])));
  assert.ok(statSync(mcpGlb).size > 200 && statSync(mcpSceneGlb).size > 200 && statSync(mcpPng).size > 1000 && statSync(mcpIsoPng).size > 1000 && statSync(mcpSvg).size > 500);
  // Verify MCP inspect({ lint: true }) reports clean lint
  const lintText = mcpResponses[8].result.content[0].text;
  assert.ok(lintText.includes("OK lint: 0 findings"), lintText);
  // Verify auto-critique piggybacks onto MCP eval when an intersection is introduced
  const clashText = mcpResponses[9].result.content[0].text;
  assert.ok(clashText.includes("lint[WARN|PART_INTERSECTION]"), clashText);
  // Verify progressive-topic op error includes inline usage hint
  assert.equal(mcpResponses[10].result.isError, true);
  assert.ok(mcpResponses[10].result.content[0].text.includes("(usage: solidify(t, offset=-1.0, open_top=false))"), mcpResponses[10].result.content[0].text);
  // Verify partial eval(out=[...]) export failure preserves obs.text and reports committed revision
  assert.equal(mcpResponses[11].result.isError, true);
  const partialText = mcpResponses[11].result.content[0].text;
  assert.ok(partialText.includes("- extra:") && partialText.includes("failed after eval succeeded (scene at r"), partialText);
  assert.match(mcpResponses[12].result.content[0].text, /OK exported [^\n]+ vol=9\.60e-7/);
  const failedBatch = mcpResponses.find(({ id }) => id === 14).result;
  assert.equal(failedBatch.isError, true);
  assert.ok(statSync(completedExport).size > 200);
  assert.equal(existsSync(skippedExport), false);
  assert.ok(failedBatch.content[0].text.includes(`OK exported '${completedExport}'`), failedBatch.content[0].text);
  assert.ok(failedBatch.content[0].text.includes(`ERR: export '${failedExport}' failed`), failedBatch.content[0].text);
  // Verify JSONL session journal
  const journal = readFileSync(mcpLog, "utf-8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(journal.length, 12);
  assert.equal(journal[0].rec, "r1");
  assert.equal(journal[4].stale_render, true);
  assert.equal(journal[5].stale_render, false);

  // Verify DAG provenance (zero false-positive auto-lint), text3d, --scene helper note, and native parity
  const parityCode = [
    "raw = box(4, 2, 0.5)",
    "bev = raw | bevel(vertical, 0.2, segs=2)",
    "wall = box(4, 0.4, 2, z0=0)",
    "bracket = bev | add(wall)",
    'lbl = text3d("OK", height=0.8, depth=0.1) | move(6, 0, 0)',
  ].join("\n");
  const parityOut = join(tmp, "parity-scene.glb");
  const parityReqs = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "parity", version: "1.0" } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: parityCode, strict: true, out: [parityOut], scene: true } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "eval", arguments: { code: "clash = box(2, 2, 2, at=(0, 0, 0))", strict: true } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", tag: "parity" } } },
  ];
  const runMcpServer = (cmd, argv) =>
    new Promise((resolve, reject) => {
      const child = spawn(cmd, argv, { stdio: ["pipe", "pipe", "pipe"] });
      let out = "";
      let err = "";
      child.stdout.on("data", (d) => (out += d.toString()));
      child.stderr.on("data", (d) => (err += d.toString()));
      child.on("error", reject);
      child.on("close", (code) => {
        if (code !== 0) return reject(new Error(`${cmd} exited ${code}: ${err}`));
        resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
      });
      child.stdin.write(parityReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
      child.stdin.end();
    });

  const wasmParity = await runMcpServer(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")]);
  const w1 = wasmParity[1].result.content[0].text;
  assert.ok(!w1.includes("lint["), `expected 0 auto-lint warnings on clean DAG+text3d scene, got:\n${w1}`);
  assert.ok(w1.includes("note: scene includes") && w1.includes("consumed helper"), `expected --scene helper note, got:\n${w1}`);
  const w2 = wasmParity[2].result.content[0].text;
  assert.ok(w2.includes("lint[WARN|PART_INTERSECTION]"), `expected auto-lint clash, got:\n${w2}`);
  const w3 = wasmParity[3].result.content[0].text;
  assert.match(w3, /^OK checkpoint 'parity' saved \(parts=\d+, rev=r\d+\)$/, `checkpoint text must name the revision, got:\n${w3}`);

  const nativeMcp = join(ROOT, "target", "release", "sculta-mcp");
  if (existsSync(nativeMcp)) {
    const nativeParity = await runMcpServer(nativeMcp, []);
    const n1 = nativeParity[1].result.content[0].text;
    const n2 = nativeParity[2].result.content[0].text;
    assert.ok(!n1.includes("lint["), `native mismatch:\n${n1}`);
    assert.ok(n1.includes("note: scene includes") && n1.includes("consumed helper"), `native missing helper note:\n${n1}`);
    assert.ok(n2.includes("lint[WARN|PART_INTERSECTION]"), `native missing clash:\n${n2}`);
    assert.equal(w3, nativeParity[3].result.content[0].text, "native/WASM tx checkpoint text");
  }
  const invalidPreview = join(tmp, "invalid-preview.png");
  const invalidPreviewGlb = join(tmp, "invalid-preview.glb");
  const renderOptionsRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")], {
    encoding: "utf-8",
    input: [
      ["eval", { code: "base = box(1,1,1)" }],
      ["eval", { code: "extra = box(2,2,2)", view: "typo", out: [invalidPreviewGlb, invalidPreview] }],
      ["export", { size: 0x1_0000_0080, path: invalidPreview }],
      ["inspect", {}],
    ].map(([name, args], index) => JSON.stringify({
      jsonrpc: "2.0", id: index + 1, method: "tools/call", params: { name, arguments: args },
    })).join("\n") + "\n",
  });
  assert.equal(renderOptionsRun.status, 0, renderOptionsRun.stderr);
  const [, badView, badSize, afterBadView] = renderOptionsRun.stdout.trim().split("\n").map((line) => JSON.parse(line));
  assert.equal(badView.result.isError, true);
  assert.match(badView.result.content[0].text, /must name a preview angle/);
  assert.equal(badSize.result.isError, true);
  assert.match(badSize.result.content[0].text, /32-bit integer/);
  assert.doesNotMatch(afterBadView.result.content[0].text, /extra:/);
  assert.equal(existsSync(invalidPreviewGlb), false);
  assert.equal(existsSync(invalidPreview), false);

  // A wrong-typed argument is refused instead of meaning the default; null means "not given".
  const typesPng = join(tmp, "types.png");
  const typesReqs = [
    { name: "eval", arguments: { code: "a = box(1, 1, 1)\nb = sphere(0.5, at=(3, 0, 0))" } },
    { name: "export", arguments: { path: typesPng, scene: "true" } },
    { name: "export", arguments: { path: typesPng, size: "64" } },
    { name: "inspect", arguments: { lint: "true" } },
    { name: "tx", arguments: { action: "checkpoint", tag: 7 } },
    { name: "eval", arguments: { code: "r = box(4, 4, 4) | cut(box(3, 3, 3)) | add(sphere(0.5))", strict: "false" } },
    { name: "export", arguments: { path: typesPng, scene: null, size: null, view: null, part: null } },
  ].map((params, i) => ({ jsonrpc: "2.0", id: i + 1, method: "tools/call", params }));
  const runTypes = (cmd, argv) => {
    rmSync(typesPng, { force: true });
    const run = spawnSync(cmd, argv, {
      input: typesReqs.map((r) => JSON.stringify(r)).join("\n") + "\n",
      encoding: "utf-8",
    });
    return run.stdout.trim().split("\n").map((l) => JSON.parse(l).result);
  };
  const typesExpected = [
    `ERR: 'scene' must be a boolean, got "true"`,
    `ERR: 'size' must be an integer, got "64"`,
    `ERR: 'lint' must be a boolean, got "true"`,
    "ERR: 'tag' must be a string, got 7",
    `ERR: 'strict' must be a boolean, got "false"`,
  ];
  const wasmTypes = runTypes(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")]);
  assert.deepEqual(wasmTypes.slice(1, 6).map((r) => [r.isError, r.content[0].text]), typesExpected.map((t) => [true, t]));
  assert.equal(wasmTypes[6].isError, false, wasmTypes[6].content[0].text);
  assert.ok(wasmTypes[6].content[0].text.includes("512x512"), wasmTypes[6].content[0].text);
  if (existsSync(nativeMcp)) {
    const nativeTypes = runTypes(nativeMcp, []);
    assert.deepEqual(nativeTypes.map((r) => r.content[0].text.split("\n")[0].replace(/\[[\d.]+ms\]/, "")).slice(1),
      wasmTypes.map((r) => r.content[0].text.split("\n")[0].replace(/\[[\d.]+ms\]/, "")).slice(1));
  }
  const badJournalPath = join(tmp, "journal-directory");
  mkdirSync(badJournalPath);
  const checkJournalFailure = (cmd, argv) => {
    const journalFailure = spawnSync(cmd, [...argv, "--log", badJournalPath], {
      encoding: "utf-8",
      input: [
        ["eval", { code: "part = box(1,1,1)" }],
        ["inspect", {}],
      ].map(([name, args], index) => JSON.stringify({
        jsonrpc: "2.0", id: index + 1, method: "tools/call", params: { name, arguments: args },
      })).join("\n") + "\n",
    });
    assert.equal(journalFailure.status, 0, journalFailure.stderr);
    const journalFailureResponses = journalFailure.stdout.trim().split("\n").map((line) => JSON.parse(line));
    assert.equal(journalFailureResponses.length, 2);
    assert.ok(journalFailureResponses.every((reply) => !reply.result.isError));
    const journalWarnings = journalFailure.stderr.trim().split("\n");
    assert.equal(journalWarnings.length, 1);
    assert.match(journalWarnings[0], /could not write the MCP journal/);
    assert.ok(journalWarnings[0].includes(badJournalPath));
  };
  checkJournalFailure(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")]);
  if (existsSync(nativeMcp)) checkJournalFailure(nativeMcp, []);

  // Issue #144, #168, #171: tagless rollback, stale render preserved on PNG write error, clamped preview size text
  const mcpRegDir = join(tmp, "mcp-regressions");
  mkdirSync(mcpRegDir, { recursive: true });
  const regOldPng = join(mcpRegDir, "original.png");
  const regBlockedPng = join(mcpRegDir, "nested", "revised.png");
  mkdirSync(regBlockedPng, { recursive: true }); // directory blocks writeFile with EISDIR
  const regGlb = join(mcpRegDir, "revised.glb");
  const regClampedPng = join(mcpRegDir, "clamped.png");
  const regControlPng = join(mcpRegDir, "control.png");
  const regReqs = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    // #168 step 1: initial eval + PNG render at r1
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: 'units("mm")\nshim = box(12, 8, 2)', out: [regOldPng] } } },
    // #168 step 2: edit at r2 with GLB ok + blocked PNG write (EISDIR)
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "eval", arguments: { code: "shim = box(17, 8, 2)", out: [regGlb, regBlockedPng] } } },
    // #168 step 3: both inspect modes must report render=r1(stale) export=r2(ok)
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "inspect", arguments: {} } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "inspect", arguments: { part: "shim" } } },
    // #171: size=96 clamps to 128x128 in both text and PNG IHDR; size=192 stays 192x192
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "export", arguments: { paths: [regClampedPng], scene: true, view: "top", size: 96 } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "export", arguments: { paths: [regControlPng], scene: true, view: "top", size: 192 } } },
    // #144: tx rollback without tag restores latest named checkpoint ("before")
    { jsonrpc: "2.0", id: 8, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", tag: "before" } } },
    { jsonrpc: "2.0", id: 9, method: "tools/call", params: { name: "eval", arguments: { code: "extra = sphere(3)" } } },
    { jsonrpc: "2.0", id: 10, method: "tools/call", params: { name: "tx", arguments: { action: "rollback" } } },
  ];
  const regResps = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`MCP reg exited ${code}: ${err}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    child.stdin.write(regReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });
  assert.equal(regResps[1].result.isError, false, JSON.stringify(regResps[1]));
  assert.equal(regResps[2].result.isError, true, "blocked PNG write must error");
  assert.ok(readFileSync(regGlb).subarray(0, 4).equals(Buffer.from("glTF")), "GLB persisted before PNG failure");
  assert.ok(
    regResps[3].result.content[0].text.includes("sync: rev=r2 render=r1(stale) export=r2(ok)"),
    regResps[3].result.content[0].text
  );
  assert.ok(
    regResps[4].result.content[0].text.includes("sync: rev=r2 render=r1(stale) export=r2(ok)"),
    regResps[4].result.content[0].text
  );
  const clampedPngBuf = readFileSync(regClampedPng);
  assert.equal(clampedPngBuf.readUInt32BE(16), 128);
  assert.equal(clampedPngBuf.readUInt32BE(20), 128);
  assert.ok(
    regResps[5].result.content[0].text.includes("OK rendered 128x128 scene top preview"),
    regResps[5].result.content[0].text
  );
  const controlPngBuf = readFileSync(regControlPng);
  assert.equal(controlPngBuf.readUInt32BE(16), 192);
  assert.equal(controlPngBuf.readUInt32BE(20), 192);
  assert.ok(
    regResps[6].result.content[0].text.includes("OK rendered 192x192 scene top preview"),
    regResps[6].result.content[0].text
  );
  assert.equal(regResps[9].result.isError, false, JSON.stringify(regResps[9]));
  assert.ok(
    regResps[9].result.content[0].text.includes("OK rolled back to 'before'") &&
      regResps[9].result.content[0].text.includes("parts=1"),
    regResps[9].result.content[0].text
  );
  // An argument the tool does not declare is refused with the valid names, as on native.
  const argCam = join(tmp, "unknown-arg-cam.png");
  const argRequests = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "eval", arguments: { code: "b = box(1,1,1)" } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "export", arguments: { path: argCam, scene: true, camera: { eye: [3, -4, 2] } } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "eval", arguments: { code: "c = box(1,1,1)", stirct: false } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "inspect", arguments: { lnit: true } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "tx", arguments: { action: "checkpoint", name: "v1" } } },
    { jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "inspect", arguments: {} } },
  ];
  const runArgMcp = (command, args) =>
    new Promise((resolve, reject) => {
      const child = spawn(command, args, { stdio: ["pipe", "pipe", "pipe"] });
      let out = "";
      child.stdout.on("data", (d) => (out += d.toString()));
      child.on("error", reject);
      child.on("close", () => resolve(out.trim().split("\n").map((l) => JSON.parse(l))));
      child.stdin.write(argRequests.map((r) => JSON.stringify(r)).join("\n") + "\n");
      child.stdin.end();
    });
  const argResps = await runArgMcp(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")]);
  const argTexts = argResps.slice(2, 6).map((r) => [r.result.isError, r.result.content[0].text]);
  assert.deepEqual(argTexts, [
    [true, "ERR: export: unknown argument 'camera' (valid: inline, mode, part, path, paths, scene, size, view)"],
    [true, "ERR: eval: unknown argument 'stirct' (valid: code, inline, mode, out, part, scene, size, strict, view)"],
    [true, "ERR: inspect: unknown argument 'lnit' (valid: lint, part, topic)"],
    [true, "ERR: tx: unknown argument 'name' (valid: action, tag)"],
  ]);
  assert.ok(!existsSync(argCam), "a refused export must not write");
  assert.ok(argResps[6].result.content[0].text.includes("parts=1"), argResps[6].result.content[0].text);
  if (existsSync(nativeMcp)) {
    const nativeArgResps = await runArgMcp(nativeMcp, []);
    assert.deepEqual(
      nativeArgResps.slice(2, 6).map((r) => [r.result.isError, r.result.content[0].text]),
      argTexts
    );
  }

  const conflictPath = join(tmp, "conflicting-target.glb");
  const selectionRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")], {
    encoding: "utf-8",
    input: [
      ["eval", { code: "base = box(1,1,1)" }],
      ["eval", { code: "extra = box(2,2,2)", part: "base", scene: true, out: [conflictPath] }],
      ["export", { part: "base", scene: true, path: conflictPath }],
      ["inspect", {}],
    ].map(([name, arguments_], index) => JSON.stringify({
      jsonrpc: "2.0", id: index + 1, method: "tools/call", params: { name, arguments: arguments_ },
    })).join("\n") + "\n",
  });
  assert.equal(selectionRun.status, 0, selectionRun.stderr);
  const [, rejectedEval, rejectedExport, afterRejectedEval] = selectionRun.stdout.trim().split("\n").map((line) => JSON.parse(line));
  for (const rejected of [rejectedEval, rejectedExport]) {
    assert.equal(rejected.result.isError, true);
    assert.match(rejected.result.content[0].text, /Choose 'part' or 'scene=true'/);
  }
  assert.equal(existsSync(conflictPath), false);
  assert.doesNotMatch(afterRejectedEval.result.content[0].text, /extra:/);
  console.log("PASS 5/5: MCP stdio server bin/sculta-mcp.mjs (fused eval+out, auto-lint, DAG provenance, inline hints, batch paths[], view, inspect(part+features), delta-first, staleness, --log, native parity, #144/#168/#171)");

  // 6. Opt-in --root confinement: refuse writes/loads outside the root (all-or-nothing), follow symlinks (including dangling)
  const rootDir = join(tmp, "root");
  const outsideDir = join(tmp, "outside");
  mkdirSync(rootDir, { recursive: true });
  mkdirSync(outsideDir, { recursive: true });
  symlinkSync(outsideDir, join(rootDir, "link"));
  symlinkSync(join(outsideDir, "dangling-target.stl"), join(rootDir, "dangling.stl"));
  const rootReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "r = box(1,1,1)", out: [join(rootDir, "in.stl"), join(outsideDir, "out.stl")] } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "export", arguments: { path: join(rootDir, "link", "via-link.stl") } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "export", arguments: { path: join(rootDir, "..", "outside", "dotdot.stl") } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "eval", arguments: { code: `l = load("${join(outsideDir, "t.obj")}")` } } },
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "export", arguments: { path: join(rootDir, "dangling.stl") } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "export", arguments: { paths: [join(rootDir, "nested", "ok.glb")] } } },
  ];
  const rootResponses = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs"), "--root", rootDir], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d.toString()));
    child.stderr.on("data", (d) => (err += d.toString()));
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`MCP --root exited ${code}: ${err}`));
      resolve(out.trim().split("\n").map((l) => JSON.parse(l)));
    });
    child.stdin.write(rootReqs.map((r) => JSON.stringify(r)).join("\n") + "\n");
    child.stdin.end();
  });
  for (const i of [0, 1, 2, 3, 4]) {
    assert.equal(rootResponses[i].result.isError, true, rootResponses[i].result.content[0].text);
    assert.ok(rootResponses[i].result.content[0].text.includes("outside the allowed --root"), rootResponses[i].result.content[0].text);
  }
  assert.equal(existsSync(join(rootDir, "in.stl")), false, "mixed in/out request must write nothing");
  assert.equal(existsSync(join(outsideDir, "via-link.stl")), false);
  assert.equal(existsSync(join(outsideDir, "dangling-target.stl")), false);
  assert.equal(rootResponses[5].result.isError, true); // scene empty after refused eval, but path accepted
  assert.ok(rootResponses[5].result.content[0].text.includes("no parts"), rootResponses[5].result.content[0].text);
  // A .blend goes where the root check said it would: root/deep links to root/x/y/z, so
  // root/deep/../../newdir is root/x/newdir on disk, not tmp/newdir as read on paper.
  // A stand-in Blender writes the file named in save_as_mainfile.
  mkdirSync(join(rootDir, "x", "y", "z"), { recursive: true });
  symlinkSync(join(rootDir, "x", "y", "z"), join(rootDir, "deep"));
  const fakeBlender = join(tmp, "fake-blender.cjs");
  writeFileSync(
    fakeBlender,
    "#!/usr/bin/env node\nconst m = process.argv.at(-1).match(/save_as_mainfile\\(filepath=(\".*\")\\)/);\nrequire(\"fs\").writeFileSync(JSON.parse(m[1]), \"BLEND\");\n",
    { mode: 0o755 }
  );
  const fakeBrokenBlender = join(__dirname, "fixtures", "blender-python-error.sh");
  const failedBlend = join(rootDir, "failed.blend");
  const failedBlendRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta.mjs"), "eval", "--json", "--out", failedBlend], {
    input: "p = box(1,1,1)\n",
    env: { ...process.env, BLENDER_BIN: fakeBrokenBlender },
    encoding: "utf-8",
  });
  assert.equal(failedBlendRun.status, 1, failedBlendRun.stdout);
  assert.match(JSON.parse(failedBlendRun.stdout).error, /Simulated Blender Python exception/);
  assert.equal(existsSync(failedBlend), false);
  const blendReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "r = box(1,1,1)" } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "export", arguments: { path: rootDir + "/deep/../../newdir/b.blend" } } },
    // root/link/.. is tmp on disk, though it reads as root on paper.
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "export", arguments: { path: rootDir + "/link/../escape.stl" } } },
  ];
  const blendRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs"), "--root", rootDir], {
    input: blendReqs.map((r) => JSON.stringify(r)).join("\n") + "\n",
    env: { ...process.env, BLENDER_BIN: fakeBlender },
    encoding: "utf-8",
  });
  const [, blendResp, escapeResp] = blendRun.stdout.trim().split("\n").map((l) => JSON.parse(l));
  const blendText = blendResp.result.content[0].text;
  const escapeText = escapeResp.result.content[0].text;
  assert.ok(escapeText.includes("outside the allowed --root"), escapeText);
  assert.equal(existsSync(join(tmp, "escape.stl")), false, escapeText);
  assert.equal(existsSync(join(tmp, "newdir")), false, `.blend export left the root: ${blendText}`);
  assert.ok(existsSync(join(rootDir, "x", "newdir", "b.blend")), blendText);
  // Started from a folder outside the root, as an MCP client does, a relative path lands in the
  // root (the same as native); the journal stays where --log asked for it.
  const relReqs = [
    { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "eval", arguments: { code: "b = box(1,1,1)", out: ["rel.glb"] } } },
    { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "export", arguments: { paths: ["rel-parts/b.stl"] } } },
    { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "eval", arguments: { code: 'c = load("rel.glb")' } } },
    { jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: "export", arguments: { path: "../rel-escape.glb" } } },
    // #794: load_solid() / load_scene() preload and commented-out load() must not trip --root.
    { jsonrpc: "2.0", id: 5, method: "tools/call", params: { name: "eval", arguments: { code: 'd = load_solid("rel.glb")' } } },
    { jsonrpc: "2.0", id: 6, method: "tools/call", params: { name: "eval", arguments: { code: '# load("../outside.stl")\np = box(1,1,1)' } } },
  ];
  const relRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs"), "--root", rootDir, "--log", "rel.jsonl"], {
    cwd: outsideDir,
    input: relReqs.map((r) => JSON.stringify(r)).join("\n") + "\n",
    encoding: "utf-8",
    env: { ...process.env, SCULTA_MCP_ROOT: "", SCULTA_MCP_LOG: "" },
  });
  assert.equal(relRun.status, 0, relRun.stderr);
  const relResps = relRun.stdout.trim().split("\n").map((l) => JSON.parse(l));
  for (const i of [0, 1, 2, 4, 5]) {
    assert.equal(relResps[i].result.isError, false, relResps[i].result.content[0].text);
  }
  assert.ok(relResps[3].result.content[0].text.includes("outside the allowed --root"), relResps[3].result.content[0].text);
  assert.ok(existsSync(join(rootDir, "rel.glb")) && existsSync(join(rootDir, "rel-parts", "b.stl")));
  assert.equal(existsSync(join(outsideDir, "rel.glb")), false);
  assert.equal(existsSync(join(tmp, "rel-escape.glb")), false);
  assert.ok(existsSync(join(outsideDir, "rel.jsonl")), "the journal must stay in the launch folder");
  assert.equal(existsSync(join(rootDir, "rel.jsonl")), false);
  // #849: output failure after eval must still surface eval warnings (e.g. public mesh list -> empty scene).
  const warnErrOut = join(tmp, "warn-err.obj");
  const warnErrScript = "post = [cyl(0.2, 2, at=(x,0,0)) for x in range(3)]\n";
  const warnErrText = spawnSync(
    process.execPath,
    [join(ROOT, "bin", "sculta.mjs"), "eval", "--scene", "--out", warnErrOut],
    { input: warnErrScript, encoding: "utf-8" }
  );
  assert.equal(warnErrText.status, 1, warnErrText.stderr);
  assert.match(warnErrText.stderr, /WARN:.*holds a list of meshes.*union\(\[\.\.\.\]\)/);
  assert.match(warnErrText.stderr, /ERR:.*scene has no parts to export/);
  const warnErrJson = spawnSync(
    process.execPath,
    [join(ROOT, "bin", "sculta.mjs"), "eval", "--scene", "--json", "--out", warnErrOut],
    { input: warnErrScript, encoding: "utf-8" }
  );
  assert.equal(warnErrJson.status, 1, warnErrJson.stdout);
  const warnErrParsed = JSON.parse(warnErrJson.stdout);
  assert.equal(warnErrParsed.ok, false);
  assert.match(warnErrParsed.error, /scene has no parts to export/);
  assert.ok(
    Array.isArray(warnErrParsed.warnings) && warnErrParsed.warnings.some((w) => w.includes("holds a list of meshes")),
    warnErrJson.stdout
  );
  // #757: zero-token MCP prompts & resources parity on WASM sculta-mcp.
  const prReqs = [
    { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
    { jsonrpc: "2.0", id: 2, method: "tools/list", params: {} },
    { jsonrpc: "2.0", id: 3, method: "prompts/list", params: {} },
    { jsonrpc: "2.0", id: 4, method: "prompts/get", params: { name: "print-ready-part", arguments: { part: "flange" } } },
    { jsonrpc: "2.0", id: 5, method: "prompts/get", params: { name: "unknown-prompt" } },
    { jsonrpc: "2.0", id: 6, method: "resources/list", params: {} },
    { jsonrpc: "2.0", id: 7, method: "resources/read", params: { uri: "sculta://spec/deform" } },
    { jsonrpc: "2.0", id: 8, method: "resources/read", params: { uri: "sculta://spec/unknown" } },
  ];
  const prRun = spawnSync(process.execPath, [join(ROOT, "bin", "sculta-mcp.mjs")], {
    input: prReqs.map((r) => JSON.stringify(r)).join("\n") + "\n",
    encoding: "utf-8",
    env: { ...process.env, SCULTA_MCP_ROOT: "", SCULTA_MCP_LOG: "" },
  });
  assert.equal(prRun.status, 0, prRun.stderr);
  const prResps = prRun.stdout.trim().split("\n").map((l) => JSON.parse(l));
  assert.ok(prResps[0].result.capabilities.prompts && prResps[0].result.capabilities.resources);
  assert.equal(prResps[1].result.tools.length, 4);
  assert.deepEqual(
    prResps[2].result.prompts.map((p) => p.name),
    ["print-ready-part", "visual-review", "assembly-check"]
  );
  assert.ok(prResps[3].result.messages[0].content.text.includes("flange"));
  assert.equal(prResps[4].error.code, -32602);
  assert.equal(prResps[5].result.resources.length, 8);
  assert.ok(prResps[6].result.contents[0].text.includes("deform("));
  assert.equal(prResps[7].error.code, -32602);
  console.log("PASS 6/6: MCP --root confinement (writes, symlinks, dangling symlinks, '..' after a symlink, .blend, load())");
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
