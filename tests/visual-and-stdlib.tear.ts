import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { open } from "./mcp-server";

const STDLIB_CASES = [
  { name: "cbore", body: `p = box(20, 20, 8, z0=0) | cut(cbore_hole(1.7, 3.2, 3.5, 8))` },
  { name: "heatset", body: `p = heatset_boss(4.0, 2.0, 8.0, 5.5)` },
  { name: "snap", body: `p = snap_hook(12, 5, 1.8, 1.5, 2.0)` },
  { name: "gusset", body: `p = gusset(10, 12, 2.5)` },
  { name: "hinge", body: `p = pip_hinge_leaf(2.0, 0.35, 1.8, 10, 14, 3.0)` },
  { name: "living", body: `p = box(24, 30, 2.0, z0=0) | cut(living_hinge_cuts(7, 2.2, 16, 0.8, 2.0))` },
  { name: "dshaft", body: `p = d_shaft(4.0, 1.2, 15.0)` },
  { name: "oring", body: `p = box(30, 30, 8, z0=0) | cut(oring_groove(8.0, 2.4, 2.2, z0=6.2))` },
] as const;

type StdlibCase = (typeof STDLIB_CASES)[number]["name"];
type DiagnosticMode = "section" | "wire" | "scale";

type Action =
  | { op: "stdlib_macro"; macro: StdlibCase }
  | { op: "render_modes"; mode: DiagnosticMode }
  | { op: "invalid_mode" }
  | { op: "grazing_diagnostic" };

type Reply =
  | { op: "stdlib_macro"; macro: string; defCount: number; failed: boolean; watertight: boolean; text: string }
  | { op: "render_modes"; mode: DiagnosticMode; failed: boolean; validPng: boolean; differsFromShaded: boolean }
  | { op: "invalid_mode"; rejected: boolean; fileAbsent: boolean; stateUnchanged: boolean }
  | { op: "grazing_diagnostic"; failed: boolean; hasSeam: boolean; hasFix: boolean; rolledBack: boolean; text: string };

const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

function isPng(path: string): Buffer | null {
  if (!existsSync(path)) return null;
  const buf = readFileSync(path);
  return buf.length > 64 && buf.subarray(0, 8).equals(PNG_MAGIC) ? buf : null;
}

const server = host<Awaited<ReturnType<typeof open>>, Action, Reply>({
  open,
  async act({ dir, call }, a) {
    if (a.op === "stdlib_macro") {
      const topic = await call("inspect", { topic: "stdlib" });
      const defs = topic.text
        .split("\n")
        .map(l => l.trim())
        .filter(l => l.startsWith("def "));
      const entry = STDLIB_CASES.find(c => c.name === a.macro)!;
      const code = ["units(\"mm\")", ...defs, entry.body].join("\n");
      const res = await call("eval", { code, strict: true });
      return {
        op: "stdlib_macro",
        macro: a.macro,
        defCount: defs.length,
        failed: res.failed,
        watertight: res.text.includes("WT=ok NM=0 B=0"),
        text: res.text,
      };
    }
    if (a.op === "render_modes") {
      const shadedPath = join(dir, `shaded-${a.mode}.png`);
      const diagPath = join(dir, `diag-${a.mode}.png`);
      const r1 = await call("export", { paths: [shadedPath], size: 160, view: "iso", mode: "shaded" });
      const r2 = await call("export", { paths: [diagPath], size: 160, view: "iso", mode: a.mode });
      const b1 = isPng(shadedPath);
      const b2 = isPng(diagPath);
      return {
        op: "render_modes",
        mode: a.mode,
        failed: r1.failed || r2.failed,
        validPng: b1 !== null && b2 !== null,
        differsFromShaded: b1 !== null && b2 !== null && !b1.equals(b2),
      };
    }
    if (a.op === "invalid_mode") {
      const png = join(dir, "bad-mode.png");
      const res = await call("eval", { code: "extra = box(2,2,2)", out: [png], mode: "xray" });
      const insp = await call("inspect");
      return {
        op: "invalid_mode",
        rejected: res.failed,
        fileAbsent: !existsSync(png),
        stateUnchanged: insp.text.includes("base:") && !insp.text.includes("extra:"),
      };
    }
    const res = await call("eval", {
      code: "bad = box(2, 2, 2) | add(box(1, 1, 1, at=(1.499999, 1.0, 1.5), rot=(0, 0, 1e-7)))",
      strict: true,
    });
    const insp = await call("inspect");
    return {
      op: "grazing_diagnostic",
      failed: res.failed,
      hasSeam: res.text.includes("Failing seam near ("),
      hasFix: res.text.includes("fix:") && res.text.includes("by +"),
      rolledBack: !insp.text.includes("bad:"),
      text: res.text,
    };
  },
  close: app => app.close(),
});

export default test<Action, undefined, { server: typeof server }>({
  id: "visual-and-stdlib",
  hosts: { server },
  maxSteps: 4,
  choices(): Choice<Action>[] {
    return [
      ...STDLIB_CASES.map(c => choice<Action>({ op: "stdlib_macro", macro: c.name }, 1)),
      choice<Action>({ op: "render_modes", mode: "section" }, 2),
      choice<Action>({ op: "render_modes", mode: "wire" }, 2),
      choice<Action>({ op: "render_modes", mode: "scale" }, 2),
      choice<Action>({ op: "invalid_mode" }, 2),
      choice<Action>({ op: "grazing_diagnostic" }, 2),
    ];
  },
  act(w, a) {
    w.hosts.server.send(a);
  },
  reply(_w, _sent, r) {
    if (r.op === "stdlib_macro") {
      expect(r.defCount, "stdlib-has-8-macros").toEqual(8);
      expect(r.failed, `stdlib-${r.macro}-eval-ok`).toEqual(false);
      assert(r.watertight, `stdlib-${r.macro}-watertight`, r.text);
      return;
    }
    if (r.op === "render_modes") {
      expect(r.failed, `render-${r.mode}-ok`).toEqual(false);
      expect(r.validPng, `render-${r.mode}-valid-png`).toEqual(true);
      expect(r.differsFromShaded, `render-${r.mode}-distinct-from-shaded`).toEqual(true);
      return;
    }
    if (r.op === "invalid_mode") {
      expect(r.rejected, "invalid-mode-rejected").toEqual(true);
      expect(r.fileAbsent, "invalid-mode-no-file").toEqual(true);
      expect(r.stateUnchanged, "invalid-mode-validates-before-edit").toEqual(true);
      return;
    }
    expect(r.failed, "grazing-strict-rejected").toEqual(true);
    assert(r.hasSeam, "grazing-reports-seam-centroid", r.text);
    assert(r.hasFix, "grazing-reports-concrete-fix", r.text);
    expect(r.rolledBack, "grazing-rolled-back-atomically").toEqual(true);
  },
});
