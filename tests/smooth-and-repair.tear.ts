import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

const encoder = new TextEncoder();

// Open cube OBJ (missing top face) — 8 vertices, 5 quad faces (10 tris).
const OPEN_CUBE_OBJ = encoder.encode([
  "v -1 -1 -1",
  "v  1 -1 -1",
  "v  1  1 -1",
  "v -1  1 -1",
  "v -1 -1  1",
  "v  1 -1  1",
  "v  1  1  1",
  "v -1  1  1",
  "f 1 4 3 2",
  "f 1 2 6 5",
  "f 2 3 7 6",
  "f 3 4 8 7",
  "f 4 1 5 8",
].join("\n") + "\n");

// Closed cube OBJ with an extra non-manifold stray fin attached along an edge.
const FIN_CUBE_OBJ = encoder.encode([
  "v -1 -1 -1",
  "v  1 -1 -1",
  "v  1  1 -1",
  "v -1  1 -1",
  "v -1 -1  1",
  "v  1 -1  1",
  "v  1  1  1",
  "v -1  1  1",
  "v  0  0  3",
  "f 1 4 3 2",
  "f 5 6 7 8",
  "f 1 2 6 5",
  "f 2 3 7 6",
  "f 3 4 8 7",
  "f 4 1 5 8",
  "f 5 6 9",
].join("\n") + "\n");

type Action =
  | { op: "smooth"; kind: "smooth_add" | "smooth_cut" | "smooth_intersect"; k: number }
  | { op: "repair_asset"; defect: "open" | "fin" }
  | { op: "cut_repaired" };

type Reply =
  | { op: "smooth"; kind: string; wt: boolean; vol: number }
  | { op: "repair_asset"; defect: string; rawRejected: boolean; wt: boolean; vol: number; signedVol: number }
  | { op: "cut_repaired"; wt: boolean; volBefore: number; volAfter: number };

interface Snap {
  parts: string[];
  allWatertight: boolean;
}

interface State {
  hasRepaired: boolean;
  repairedVol: number;
  cutCount: number;
}

const session = host<ScultaSession, Action, Reply, Snap>({
  async open() {
    const s = (await loadSculta()).createSession();
    s.insertAsset("open.obj", OPEN_CUBE_OBJ);
    s.insertAsset("fin.obj", FIN_CUBE_OBJ);
    return s;
  },
  act(s, a) {
    if (a.op === "smooth") {
      const expr =
        a.kind === "smooth_add"
          ? `blend = box(2, 2, 2) | smooth_add(cyl(0.7, 3.0), r=${a.k}, voxel_size=0.14)`
          : a.kind === "smooth_cut"
            ? `blend = box(2.4, 2.4, 2.4) | smooth_cut(sphere(0.9, at=(0.5, 0, 0)), r=${a.k}, voxel_size=0.14)`
            : `blend = box(2.2, 2.2, 2.2) | smooth_intersect(sphere(1.5), r=${a.k}, voxel_size=0.14)`;
      const obs = s.eval(expr, { strict: true });
      const p = obs.parts.blend;
      return {
        op: "smooth",
        kind: a.kind,
        wt: p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
        vol: p.volume,
      };
    }
    if (a.op === "repair_asset") {
      const file = a.defect === "open" ? "open.obj" : "fin.obj";
      let rawRejected = false;
      try {
        s.eval(`raw = load("${file}")`, { strict: true });
      } catch {
        rawRejected = true;
      }
      const obs = s.eval(`healed = load("${file}") | repair()`, { strict: true });
      const p = obs.parts.healed;
      return {
        op: "repair_asset",
        defect: a.defect,
        rawRejected,
        wt: p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
        vol: p.volume,
        signedVol: p.signed_volume,
      };
    }
    const before = s.invariants("healed").volume;
    const obs = s.eval(`healed = healed | cut(cyl(0.4, 3.0))`, { strict: true });
    const p = obs.parts.healed;
    return {
      op: "cut_repaired",
      wt: p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
      volBefore: before,
      volAfter: p.volume,
    };
  },
  observe(s) {
    const obs = s.inspect();
    return {
      parts: Object.keys(obs.parts).sort(),
      allWatertight: Object.values(obs.parts).every(
        p => p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
      ),
    };
  },
  close: s => s.free(),
});

export default test<Action, State, { session: typeof session }>({
  id: "smooth-and-repair",
  hosts: { session },
  maxSteps: 6,
  state: () => ({
    hasRepaired: false,
    repairedVol: 0,
    cutCount: 0,
  }),
  choices(w): Choice<Action>[] {
    const out: Choice<Action>[] = [
      choice<Action>({ op: "smooth", kind: "smooth_add", k: 0.25 }, 1),
      choice<Action>({ op: "smooth", kind: "smooth_cut", k: 0.2 }, 1),
      choice<Action>({ op: "smooth", kind: "smooth_intersect", k: 0.25 }, 1),
      choice<Action>({ op: "repair_asset", defect: "open" }, 2),
      choice<Action>({ op: "repair_asset", defect: "fin" }, 2),
    ];
    if (w.state.hasRepaired) {
      out.push(choice<Action>({ op: "cut_repaired" }, 2));
    }
    return out;
  },
  act(w, a) {
    w.hosts.session.send(a);
  },
  reply(w, _sent, r) {
    if (r.op === "smooth") {
      expect(r.wt, `smooth-${r.kind}-watertight`).toEqual(true);
      assert(r.vol > 0.5, `smooth-${r.kind}-positive-volume`, `vol=${r.vol}`);
      return;
    }
    if (r.op === "repair_asset") {
      expect(r.rawRejected, `corrupt-${r.defect}-detected`).toEqual(true);
      expect(r.wt, `repaired-${r.defect}-watertight`).toEqual(true);
      assert(Math.abs(r.vol - 8.0) < 1e-2, `repaired-${r.defect}-volume`, `vol=${r.vol}`);
      assert(r.signedVol > 0, `repaired-${r.defect}-outward-winding`, `signedVol=${r.signedVol}`);
      w.state.hasRepaired = true;
      w.state.repairedVol = r.vol;
      w.state.cutCount = 0;
      return;
    }
    expect(r.wt, "boolean-after-repair-watertight").toEqual(true);
    if (w.state.cutCount === 0) {
      assert(r.volAfter < r.volBefore - 0.1, "first-cut-after-repair-removes-material", `${r.volAfter} vs ${r.volBefore}`);
    } else {
      assert(Math.abs(r.volAfter - r.volBefore) < 1e-3, "repeat-cut-after-repair-idempotent", `${r.volAfter} vs ${r.volBefore}`);
    }
    w.state.repairedVol = r.volAfter;
    w.state.cutCount += 1;
  },
  check(w) {
    expect(w.snapshots.session.allWatertight, "session-all-watertight").toEqual(true);
  },
});
