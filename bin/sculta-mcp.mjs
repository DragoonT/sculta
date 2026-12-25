#!/usr/bin/env node
/**
 * sculta-mcp — Compact stdio JSON-RPC 2.0 MCP server (4 tools, ~1,000 o200k tokens).
 * Powered by Sculta's bundled pure-Rust WebAssembly engine (zero external dependencies).
 * Full parity with native `sculta-mcp`: fused `eval(out=[...])`, batched `export(paths=[...])`,
 * named `view`, single-part `inspect(part=...)`, staleness tracking, and `--log`/`SCULTA_MCP_LOG`.
 */

import { lstatSync, readFileSync, readlinkSync, realpathSync } from "node:fs";
import { appendFile, mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { delimiter, dirname, extname, isAbsolute, join, parse, sep } from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { loadSculta } from "../lib/index.mjs";
import { writeBlendFromGlbBytes } from "./blend-bridge.mjs";

const VERSION = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf-8")
).version;

const SPEC_RESOURCE_TOPICS = [
  ["patterns", "Multi-part hero prop decomposition, contoured profiles, and visual refinement"],
  ["deform", "Deform, solidify, map_surface, noise displacement, and smooth SDF booleans"],
  ["curves", "2D sketches, 2D booleans, bezier/NURBS paths, and sweeps"],
  ["uv", "Smooth normals, MikkTSpace/radial tangents, LSCM UVs, and vcolor"],
  ["normals", "Smooth normals, tangents, UVs, and vertex color baking"],
  ["remesh", "Voxel remesh, topology repair, plane bisect, and asset load"],
  ["scene", "Multi-part hierarchy, assertions, lint intents, and instancing"],
];

function buildPromptsList() {
  return [
    {
      name: "print-ready-part",
      description:
        "Design and verify a watertight 3D-printable part in mm with wall-thickness, lint, and .3mf/.png output.",
      arguments: [
        { name: "part", description: "Optional part description or name", required: false },
      ],
    },
    {
      name: "visual-review",
      description:
        "Inspect geometry invariants/features and render multi-angle quad, iso, and cutaway section previews.",
      arguments: [{ name: "part", description: "Optional target part name", required: false }],
    },
    {
      name: "assembly-check",
      description:
        "Verify a multi-part assembly with clearance/grounded/connected assertions, full lint, and scene export.",
      arguments: [
        { name: "parts", description: "Optional comma-separated part names", required: false },
      ],
    },
  ];
}

function getPrompt(name, args) {
  const target = (key, fallback) => {
    const v = args && typeof args[key] === "string" ? args[key].trim() : "";
    return v.length > 0 ? v : fallback;
  };
  if (name === "print-ready-part") {
    const part = target("part", "the target part");
    return {
      ok: true,
      result: {
        description: "Build and verify a 3D-printable part in millimetres",
        messages: [
          {
            role: "user",
            content: {
              type: "text",
              text: `Design ${part} in Sculta-Pipe using units("mm"). Enforce strict=true, verify WT=ok NM=0 B=0 and wall thickness via inspect(part=..., lint=true), and export both a studio preview PNG and a .3mf file in one eval(out=[...]) call.`,
            },
          },
        ],
      },
    };
  }
  if (name === "visual-review") {
    const part = target("part", "the current scene");
    return {
      ok: true,
      result: {
        description: "Render diagnostic views and inspect invariants/features",
        messages: [
          {
            role: "user",
            content: {
              type: "text",
              text: `Inspect ${part} with inspect(lint=true), render a quad shaded preview and a section cutaway (mode="section") via export(paths=[...]), and verify dimensions, features, and visual symmetry before final export.`,
            },
          },
        ],
      },
    };
  }
  if (name === "assembly-check") {
    const parts = target("parts", "all named parts");
    return {
      ok: true,
      result: {
        description: "Audit multi-part assembly contacts, clearances, and scene export",
        messages: [
          {
            role: "user",
            content: {
              type: "text",
              text: `Verify ${parts} as a multi-part assembly: check grounded(), connected(), and clearance() assertions, run inspect(lint=true) to confirm zero unintended PART_INTERSECTION or GRAZING_GAP findings, and export/render with scene=true.`,
            },
          },
        ],
      },
    };
  }
  return {
    ok: false,
    message: `unknown prompt '${name}' (valid: print-ready-part, visual-review, assembly-check)`,
  };
}

function buildResourcesList() {
  return [
    {
      uri: "sculta://spec",
      name: "Sculta-Pipe compact specification",
      description: "Compact zero-shot Sculta-Pipe language reference",
      mimeType: "text/plain",
    },
    ...SPEC_RESOURCE_TOPICS.map(([topic, description]) => ({
      uri: `sculta://spec/${topic}`,
      name: `Sculta-Pipe topic: ${topic}`,
      description,
      mimeType: "text/plain",
    })),
  ];
}

function readResource(uri, specPipe, engine) {
  if (uri === "sculta://spec") {
    return {
      ok: true,
      result: {
        contents: [{ uri, mimeType: "text/plain", text: specPipe }],
      },
    };
  }
  if (typeof uri === "string" && uri.startsWith("sculta://spec/")) {
    const topic = uri.slice("sculta://spec/".length);
    if (SPEC_RESOURCE_TOPICS.some(([t]) => t === topic)) {
      return {
        ok: true,
        result: {
          contents: [{ uri, mimeType: "text/plain", text: engine.specTopic(topic) }],
        },
      };
    }
  }
  const valid = ["sculta://spec", ...SPEC_RESOURCE_TOPICS.map(([t]) => `sculta://spec/${t}`)];
  return {
    ok: false,
    message: `unknown resource URI '${uri}' (valid: ${valid.join(", ")})`,
  };
}

function buildToolsSchema(specPipe) {
  return [
    {
      name: "eval",
      description: `Run Sculta-Pipe (strict=true auto-rolls back; auto-lints; out[] exports; inline=false skips PNG embed).\n${specPipe}`,
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          inline: { type: "boolean" },
          out: {
            type: "array",
            items: { type: "string" },
            description: "Export/render paths.",
          },
          part: { type: "string" },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer" },
          strict: { type: "boolean" },
          view: {
            type: "string",
            enum: ["quad", "front", "back", "right", "left", "top", "iso"],
          },
          mode: {
            type: "string",
            enum: ["shaded", "section", "wire", "scale"],
          },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description: "Scene invariants, single-part features, full lint/contacts, or topic spec.",
      inputSchema: {
        type: "object",
        properties: {
          lint: { type: "boolean" },
          part: { type: "string" },
          topic: {
            type: "string",
            enum: ["patterns", "deform", "curves", "uv", "normals", "remesh", "scene", "stdlib", "limits"],
            description: "Spec topic.",
          },
        },
      },
    },
    {
      name: "tx",
      description: "CoW snapshot (eval strict=true auto-rolls back errors).",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description: "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend/.png (inline=false skips PNG embed).",
      inputSchema: {
        type: "object",
        properties: {
          inline: { type: "boolean" },
          part: { type: "string" },
          path: { type: "string" },
          paths: { type: "array", items: { type: "string" } },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer", description: "PNG px." },
          view: { type: "string", description: "quad|front|back|right|left|top|iso" },
          mode: { type: "string", enum: ["shaded", "section", "wire", "scale"] },
        },
      },
    },
  ];
}

function parseRoots(argv, envRoot) {
  const roots = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--root" && i + 1 < argv.length) {
      roots.push(argv[++i]);
    } else if (argv[i].startsWith("--root=")) {
      roots.push(argv[i].slice("--root=".length));
    }
  }
  if (typeof envRoot === "string") roots.push(...envRoot.split(delimiter));
  const given = roots.map((r) => r.trim()).filter(Boolean);
  // A root that cannot be resolved allows nothing, as in the native server.
  return { limited: given.length > 0, dirs: given.map((r) => realPath(r)).filter((r) => r !== null) };
}

/** Most symlinks followed while resolving one path, as Linux's own limit. */
const MAX_LINK_HOPS = 40;

/**
 * Where `p` really points: symlinks (dangling ones too) resolved on the nearest existing
 * ancestor, then the missing tail appended. Returns null for a symlink loop, an unreadable
 * link, or a ".." after a missing folder: collapsing that on paper would skip any symlink
 * before it, so the caller refuses it rather than guess. Uses realpath(3), not Node's
 * JS realpath, which collapses ".." before looking at the disk.
 *
 * A path is checked, then opened again by name, so a symlink swapped inside a root between
 * the two can escape. Exploiting that needs a second writer inside the root.
 */
function realPath(p, hops = 0) {
  // A drive-relative path ("D:foo" on Windows) is relative to that drive's own folder, not ours.
  if (!isAbsolute(p) && parse(p).root !== "") return null;
  const abs = isAbsolute(p) ? p : process.cwd() + sep + p;
  // Split by hand: path.join and path.resolve would collapse ".." on paper.
  const top = parse(abs).root;
  const parts = abs
    .slice(top.length)
    .split(sep === "\\" ? /[\\/]/ : "/")
    .filter((s) => s !== "" && s !== ".");
  const tail = [];
  for (;;) {
    const cur = top + parts.join(sep);
    try {
      return join(realpathSync.native(cur), ...tail);
    } catch {
      // Not resolvable as it stands: a dangling link, or a part that does not exist yet.
    }
    let isLink = false;
    try {
      isLink = lstatSync(cur).isSymbolicLink();
    } catch {
      // Does not exist yet.
    }
    if (isLink) {
      if (hops >= MAX_LINK_HOPS) return null;
      let target;
      try {
        target = readlinkSync(cur);
      } catch {
        return null;
      }
      if (!isAbsolute(target) && parse(target).root !== "") return null;
      // A rooted target with no drive (\foo on Windows) stays on the link's drive.
      const noDrive = sep === "\\" && /^[\\/](?![\\/])/.test(target);
      const next = !isAbsolute(target)
        ? top + [...parts.slice(0, -1), target].join(sep)
        : noDrive
          ? top.replace(/[\\/]+$/, "") + target
          : target;
      return realPath([next, ...tail].join(sep), hops + 1);
    }
    if (parts.length === 0 || parts[parts.length - 1] === "..") return null;
    tail.unshift(parts.pop());
  }
}

// Opt-in file-access roots (`--root DIR`, repeatable, or `SCULTA_MCP_ROOT=DIR[:DIR]`).
// Empty = unrestricted (previous behaviour).
const ROOTS = parseRoots(process.argv.slice(2), process.env.SCULTA_MCP_ROOT);

function insideRoots(real) {
  return (
    real !== null &&
    ROOTS.dirs.some((root) => real === root || real.startsWith(root.endsWith(sep) ? root : root + sep))
  );
}

function assertInsideRoots(p, what) {
  if (!ROOTS.limited) return;
  if (insideRoots(realPath(p))) return;
  if (ROOTS.dirs.length === 0) throw new Error(`${what} '${p}' refused: no --root folder could be resolved`);
  throw new Error(`${what} '${p}' is outside the allowed --root folder(s): ${ROOTS.dirs.join(", ")}`);
}

function parseLogPath(argv, envLog) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--log" && i + 1 < argv.length) {
      const val = argv[i + 1].trim();
      if (val) return val;
    } else if (argv[i].startsWith("--log=")) {
      const val = argv[i].slice("--log=".length).trim();
      if (val) return val;
    }
  }
  const envVal = typeof envLog === "string" ? envLog.trim() : "";
  return envVal || null;
}

function collectEvalOutPaths(args) {
  if (args?.out == null) return [];
  if (typeof args.out === "string") {
    const s = args.out.trim();
    if (!s) throw new Error("'out' path must be non-empty");
    return [s];
  }
  if (!Array.isArray(args.out)) {
    throw new Error("'out' must be a path string or array of path strings");
  }
  const out = [];
  for (const item of args.out) {
    if (typeof item !== "string" || !item.trim()) {
      throw new Error("every entry in 'out' must be a non-empty string");
    }
    const s = item.trim();
    if (!out.includes(s)) out.push(s);
  }
  return out;
}

function collectExportPaths(args) {
  const out = [];
  if (args?.path !== undefined) {
    if (typeof args.path !== "string" || !args.path.trim()) {
      throw new Error("'path' must be a non-empty string");
    }
    out.push(args.path.trim());
  }
  if (args?.paths !== undefined) {
    if (!Array.isArray(args.paths)) {
      throw new Error("'paths' must be an array of non-empty strings");
    }
    for (const item of args.paths) {
      if (typeof item !== "string" || !item.trim()) {
        throw new Error("every entry in 'paths' must be a non-empty string");
      }
      const s = item.trim();
      if (!out.includes(s)) out.push(s);
    }
  }
  if (out.length === 0) {
    throw new Error("missing 'path' or non-empty 'paths'");
  }
  return out;
}

const ARG_KINDS = {
  boolean: ["a boolean", (v) => typeof v === "boolean"],
  string: ["a string", (v) => typeof v === "string"],
  size: ["an integer", Number.isInteger],
};

/**
 * An optional argument: absent or null is undefined; any other value must be of `kind`, so
 * `"scene": "true"` is an error instead of quietly meaning the default (as in the native server).
 */
function optArg(args, key, kind) {
  const v = args?.[key];
  if (v == null) return undefined;
  const [what, ok] = ARG_KINDS[kind];
  if (!ok(v)) throw new Error(`'${key}' must be ${what}, got ${JSON.stringify(v)}`);
  return v;
}

/** A non-empty trimmed string, or undefined. */
function optStr(args, key) {
  const s = optArg(args, key, "string")?.trim();
  return s ? s : undefined;
}

function pngDimensions(bytes, fallback) {
  if (
    bytes instanceof Uint8Array &&
    bytes.length >= 24 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[12] === 0x49 &&
    bytes[13] === 0x48 &&
    bytes[14] === 0x44 &&
    bytes[15] === 0x52
  ) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return [view.getUint32(16, false), view.getUint32(20, false)];
  }
  return [fallback, fallback];
}

async function exportSinglePath(session, p, { part, isScene, size, view, mode = "shaded" }) {
  const parent = dirname(p);
  if (parent && parent !== ".") {
    await mkdir(parent, { recursive: true });
  }
  const ext = extname(p).replace(/^\./, "").toLowerCase();
  const modeTag = mode === "shaded" ? "" : ` [${mode}]`;
  if (isScene) {
    const partsCount = Object.keys(session.inspect().parts ?? {}).length;
    if (ext === "png") {
      const t0 = performance.now();
      const deferMark = typeof session.canMarkRendered === "function" && session.canMarkRendered();
      const bytes = session.exportViewPngBytes({ size, view, mode, scene: true, markRendered: !deferMark });
      await writeFile(p, bytes);
      if (deferMark) session.markRendered();
      const [w, h] = pngDimensions(bytes, size);
      const ms = performance.now() - t0;
      return [
        `OK rendered ${w}x${h} scene ${view}${modeTag} preview '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        bytes,
      ];
    }
    if (ext === "svg") {
      const t0 = performance.now();
      const svg = session.exportSceneSvg();
      await writeFile(p, svg, "utf-8");
      const ms = performance.now() - t0;
      return [
        `OK drew scene engineering blueprint '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        null,
      ];
    }
    if (ext === "blend") {
      await writeBlendFromGlbBytes(session.exportSceneBytes("glb"), p);
      const byteLen = (await stat(p)).size;
      return [`OK exported multi-node scene '${p}' (${byteLen} bytes, parts=${partsCount})`, null];
    }
    const bytes = session.exportSceneBytes(ext);
    await writeFile(p, bytes);
    return [`OK exported multi-node scene '${p}' (${bytes.length} bytes, parts=${partsCount})`, null];
  }

  const t0 = performance.now();
  if (ext === "png") {
    const deferMark = typeof session.canMarkRendered === "function" && session.canMarkRendered();
    const bytes = session.exportViewPngBytes({ part, size, view, mode, scene: false, markRendered: !deferMark });
    await writeFile(p, bytes);
    if (deferMark) session.markRendered();
    const [w, h] = pngDimensions(bytes, size);
    const ms = performance.now() - t0;
    return [`OK rendered ${w}x${h} ${view}${modeTag} preview '${p}' [${ms.toFixed(2)}ms]`, bytes];
  }
  if (ext === "blend") {
    await writeBlendFromGlbBytes(session.exportBytes("glb", { part }), p);
  } else {
    const writtenBytes = session.exportBytes(ext, { part, size });
    await writeFile(p, writtenBytes);
  }
  const ms = performance.now() - t0;
  if (ext === "svg") {
    return [`OK drew engineering blueprint '${p}' [${ms.toFixed(2)}ms]`, null];
  }
  const inv = session.invariants(part);
  const volume = Number(inv.volume);
  const volumeText = volume > 0 && volume < 0.001 ? volume.toExponential(2) : volume.toFixed(3);
  return [
    `OK exported '${p}' V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} vol=${volumeText}`,
    null,
  ];
}

function formatOmittedList(omitted, totalOmitted) {
  if (!Array.isArray(omitted) || omitted.length === 0) return "";
  if (totalOmitted > omitted.length) {
    return `${omitted.join(", ")}, ... (+${totalOmitted - omitted.length} more)`;
  }
  return omitted.join(", ");
}

function multiPartSingleExportNote(session, part, isScene) {
  if (isScene || part) return null;
  const sync = session.syncStatus();
  const count = Number(sync.parts ?? 0);
  const insts = Number(sync.instances ?? 0);
  const last = sync.last_part;
  const totalOmitted = Number(sync.omitted_count ?? (last ? Math.max(0, count - 1) + insts : 0));
  if (!last || totalOmitted <= 0) return null;
  const omittedStr = formatOmittedList(sync.omitted_parts, totalOmitted);
  const suffix = omittedStr ? ` [omitted: ${omittedStr}]` : "";
  if (insts === 0) {
    return `NOTE: exported last part '${last}' only (parts=${count}); pass scene=true for all parts${suffix}`;
  }
  return `NOTE: exported last part '${last}' only (parts=${count}, instances=${insts}); pass scene=true for all parts${suffix}`;
}

function consumedHelperExportNote(session, isScene) {
  if (!isScene) return null;
  const helpers = session.syncStatus().consumed_helpers;
  if (!Array.isArray(helpers) || helpers.length === 0) return null;
  return `note: scene includes ${helpers.length} consumed helper(s) [${helpers.join(", ")}]; prefix with '_' or del() to omit`;
}

const MAX_IMPORT_BYTES = 32 * 1024 * 1024;

function stripPipeComments(code) {
  let out = "";
  let quote = null;
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (quote) {
      out += ch;
      if (ch === "\\" && i + 1 < code.length) {
        out += code[++i];
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      out += ch;
    } else if (ch === "#") {
      while (i < code.length && code[i] !== "\n") i++;
      if (i < code.length) out += "\n";
    } else {
      out += ch;
    }
  }
  return out;
}

async function preloadLocalAssets(session, code, seen = new Set(), depth = 0) {
  if (depth > 8) return;
  const cleaned = stripPipeComments(code);
  const re = /\b(load|import|load_scene|load_solid|include)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g;
  for (const m of cleaned.matchAll(re)) {
    const fnName = m[1];
    const key = m[2].trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    assertInsideRoots(key, `${fnName}() path`);
    try {
      const info = await stat(key);
      if (!info.isFile() || info.size > MAX_IMPORT_BYTES) continue;
      const bytes = await readFile(key);
      session.insertAsset(key, bytes);
      if (fnName === "include") {
        await preloadLocalAssets(session, bytes.toString("utf-8"), seen, depth + 1);
      }
    } catch {
      // Let Sculta's own load()/include() report missing/invalid files cleanly
    }
  }
}

const renderViews = new Set(["quad", "all", "front", "f", "back", "b", "right", "r", "left", "l", "top", "t", "iso", "hero"]);
const renderModes = new Map([
  ["shaded", "shaded"], ["default", "shaded"], ["studio", "shaded"],
  ["section", "section"], ["cutaway", "section"], ["cross", "section"],
  ["wire", "wire"], ["wireframe", "wire"], ["clay", "wire"],
  ["scale", "scale"], ["ruler", "scale"], ["dim", "scale"], ["dimensioned", "scale"],
]);

function exportOptions(args, paths) {
  const part = optStr(args, "part") ?? "";
  const isScene = optArg(args, "scene", "boolean") ?? false;
  const inline = optArg(args, "inline", "boolean") ?? true;
  if (paths.length && part && isScene) throw new Error("Choose 'part' or 'scene=true' for export, not both");
  const size = optArg(args, "size", "size") ?? 512;
  const view = optArg(args, "view", "string")?.trim() ?? "quad";
  const modeRaw = (optArg(args, "mode", "string")?.trim() ?? "shaded").toLowerCase();
  const mode = renderModes.get(modeRaw);
  if (!mode) {
    throw new Error(`unknown render mode '${modeRaw}' (expected shaded|section|wire|scale)`);
  }
  if (paths.some((path) => extname(path).toLowerCase() === ".png")) {
    if (size < 0 || size > 0xffffffff) {
      throw new Error(`'size' must be a non-negative 32-bit integer, got ${size}`);
    }
    if (!renderViews.has(view.toLowerCase())) {
      throw new Error("'view' must name a preview angle: quad, front, back, right, left, top, or iso");
    }
  }
  return { part, isScene, size, view, mode, inline };
}

/**
 * Refuse an argument the tool does not declare, so a typo (`stirct`) or an option the tool
 * does not have (`camera`) is an error instead of being ignored. Same text as native.
 */
function unknownArgumentError(tools, name, args) {
  const valid = tools.find((t) => t.name === name)?.inputSchema.properties;
  if (!valid) return null;
  if (typeof args !== "object" || Array.isArray(args)) return "ERR: tool arguments must be an object";
  const unknown = Object.keys(args).sort().find((k) => !Object.hasOwn(valid, k));
  if (unknown === undefined) return null;
  return `ERR: ${name}: unknown argument '${unknown}' (valid: ${Object.keys(valid).sort().join(", ")})`;
}

async function handleToolCall(engine, session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string", []];
      }
      const outPaths = collectEvalOutPaths(args);
      for (const p of outPaths) assertInsideRoots(p, "output path");
      const { part, isScene, size, view, mode, inline } = exportOptions(args, outPaths);
      const strict = optArg(args, "strict", "boolean") ?? true;
      await preloadLocalAssets(session, args.code);
      const obs = session.eval(args.code, { strict });
      const lines = [obs.text];
      const critique = session.lint().critique;
      if (typeof critique === "string" && critique.length > 0) {
        lines.push(critique);
      }
      if (outPaths.length === 0) {
        return [false, lines.join("\n"), []];
      }
      const pngs = [];
      for (const p of outPaths) {
        try {
          const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view, mode });
          lines.push(msg);
          if (inline && pngBytes) pngs.push(pngBytes);
        } catch (exportErr) {
          const detail = exportErr instanceof Error ? exportErr.message : String(exportErr);
          const rev = session.syncStatus().rev;
          lines.push(`ERR: export '${p}' failed after eval succeeded (scene at r${rev}): ${detail}`);
          return [true, lines.join("\n"), []];
        }
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      const helperNote = consumedHelperExportNote(session, isScene);
      if (helperNote) lines.push(helperNote);
      return [false, lines.join("\n"), pngs];
    }
    if (name === "inspect") {
      const topic = optStr(args, "topic");
      const lint = optArg(args, "lint", "boolean") ?? false;
      const partName = optStr(args, "part");
      if (topic) {
        return [false, engine.specTopic(topic), []];
      }
      if (lint) {
        return [false, session.lint().text, []];
      }
      if (partName) {
        const obsText = session.inspectPart(partName);
        const featText = session.features(partName).text;
        return [false, `${obsText}\n${featText}`, []];
      }
      const obs = session.inspect();
      return [false, obs.text, []];
    }
    if (name === "tx") {
      const action = optArg(args, "action", "string") ?? "";
      const tag = optStr(args, "tag") ?? "";
      const msg = session.tx(action, tag);
      return [false, msg, []];
    }
    if (name === "export") {
      const paths = collectExportPaths(args);
      for (const p of paths) assertInsideRoots(p, "output path");
      const { part, isScene, size, view, mode, inline } = exportOptions(args, paths);
      const lines = [];
      const pngs = [];
      for (const p of paths) {
        try {
          const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view, mode });
          lines.push(msg);
          if (inline && pngBytes) pngs.push(pngBytes);
        } catch (err) {
          const detail = err instanceof Error ? err.message : String(err);
          lines.push(`ERR: export '${p}' failed: ${detail}`);
          return [true, lines.join("\n"), []];
        }
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      const helperNote = consumedHelperExportNote(session, isScene);
      if (helperNote) lines.push(helperNote);
      return [false, lines.join("\n"), pngs];
    }
    return [true, `ERR: unknown tool '${name}' (valid: eval, inspect, tx, export)`, []];
  } catch (err) {
    return [true, `ERR: ${err instanceof Error ? err.message : String(err)}`, []];
  }
}

async function appendJournal(logPath, recSeq, tool, args, session, isError, text, pngs, ms, isRetry = false) {
  try {
    const parent = dirname(logPath);
    if (parent && parent !== ".") {
      await mkdir(parent, { recursive: true });
    }
    let sync = { rev: 0, stale_render: false, stale_export: false };
    try {
      sync = session.syncStatus();
    } catch {
      // Ignore if session trapped
    }
    const argsBytes = Buffer.byteLength(JSON.stringify(args ?? {}), "utf-8");
    const codeBytes = typeof args?.code === "string" ? Buffer.byteLength(args.code, "utf-8") : 0;
    const textStr = String(text || "");
    const respTextBytes = Buffer.byteLength(textStr, "utf-8");
    let imageBytes = 0;
    const imageDims = [];
    if (!isError && Array.isArray(pngs)) {
      for (const pngBytes of pngs) {
        if (pngBytes instanceof Uint8Array && pngBytes.length > 0) {
          imageBytes += pngBytes.length;
          imageDims.push(pngDimensions(pngBytes, 512));
        }
      }
    }
    const entry = {
      rec: `r${recSeq}`,
      tool,
      rev: sync.rev,
      ms: Math.round(ms * 100) / 100,
      ok: !isError,
      stale_render: sync.stale_render,
      stale_export: sync.stale_export,
      images: isError ? 0 : pngs.length,
      args,
      summary: textStr.split("\n")[0] || "",
      text,
      telemetry: {
        args_bytes: argsBytes,
        code_bytes: codeBytes,
        resp_text_bytes: respTextBytes,
        image_bytes: imageBytes,
        image_dims: imageDims,
        is_retry: Boolean(isRetry),
      },
    };
    await appendFile(logPath, JSON.stringify(entry) + "\n", "utf-8");
    return null;
  } catch (err) {
    return err instanceof Error ? err : new Error(String(err));
  }
}

async function runServer() {
  let logPath = parseLogPath(process.argv.slice(2), process.env.SCULTA_MCP_LOG);
  if (ROOTS.dirs.length > 0 && !insideRoots(realPath(process.cwd()))) {
    // Keep relative logs in the launch folder. Preserve symlinks followed by "..".
    if (logPath && !isAbsolute(logPath)) logPath = process.cwd() + sep + logPath;
    try {
      process.chdir(ROOTS.dirs[0]);
    } catch (err) {
      process.stderr.write(`ERR: cannot enter --root '${ROOTS.dirs[0]}': ${err.message}\n`);
      process.exit(2);
    }
  }
  let engine = await loadSculta();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  let session = engine.createSession();
  let recSeq = 0;
  let journalWarningShown = false;
  let prevCallFailed = false;

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      continue;
    }

    if (!req || typeof req !== "object" || Array.isArray(req)) continue;
    if (req.id === undefined) continue;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {}, prompts: {}, resources: {} },
          serverInfo: { name: "sculta-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ jsonrpc: "2.0", id, result: { tools } });
    } else if (method === "prompts/list") {
      send({ jsonrpc: "2.0", id, result: { prompts: buildPromptsList() } });
    } else if (method === "prompts/get") {
      const name = typeof req.params?.name === "string" ? req.params.name : "";
      const got = getPrompt(name, req.params?.arguments ?? {});
      if (got.ok) {
        send({ jsonrpc: "2.0", id, result: got.result });
      } else {
        send({ jsonrpc: "2.0", id, error: { code: -32602, message: got.message } });
      }
    } else if (method === "resources/list") {
      send({ jsonrpc: "2.0", id, result: { resources: buildResourcesList() } });
    } else if (method === "resources/read") {
      const uri = typeof req.params?.uri === "string" ? req.params.uri : "";
      const read = readResource(uri, specPipe, engine);
      if (read.ok) {
        send({ jsonrpc: "2.0", id, result: read.result });
      } else {
        send({ jsonrpc: "2.0", id, error: { code: -32602, message: read.message } });
      }
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      recSeq += 1;
      const t0 = performance.now();
      const argError = unknownArgumentError(tools, name, args);
      const [isError, text, pngs] = argError
        ? [true, argError, []]
        : await handleToolCall(engine, session, name, args);
      if (engine._trapped) {
        engine = await loadSculta(undefined, { fresh: true });
        session = engine.createSession();
      }
      const isRetry = prevCallFailed && !isError;
      prevCallFailed = Boolean(isError);
      if (logPath) {
        const error = await appendJournal(
          logPath,
          recSeq,
          name,
          args,
          session,
          isError,
          text,
          pngs,
          performance.now() - t0,
          isRetry
        );
        if (error && !journalWarningShown) {
          journalWarningShown = true;
          process.stderr.write(`WARN: Sculta could not write the MCP journal '${logPath}': ${error.message}\n`);
        }
      }
      const content = [{ type: "text", text }];
      if (!isError && Array.isArray(pngs)) {
        for (const pngBytes of pngs) {
          if (pngBytes instanceof Uint8Array && pngBytes.length > 0) {
            content.push({
              type: "image",
              data: Buffer.from(pngBytes).toString("base64"),
              mimeType: "image/png",
            });
          }
        }
      }
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content,
          isError,
        },
      });
    } else {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `method not found: ${method}` },
      });
    }
  }
  session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
