import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Action =
  | { op: "extrude_plate"; shape: "fillet_hole" | "chamfer_slot" | "offset_poly"; h: number }
  | { op: "place_mate"; gap: number }
  | { op: "assert_fail_rollback"; kind: "grounded" | "clearance" }
  | { op: "checkpoint" }
  | { op: "rollback" };

type Reply =
  | { op: "extrude_plate"; ok: boolean; h: number; sizeZ: number; vol: number; wt: boolean }
  | { op: "place_mate"; ok: boolean; wt: boolean }
  | { op: "assert_fail_rollback"; kind: "grounded" | "clearance"; failed: boolean; hasDelta: boolean; message: string }
  | { op: "checkpoint"; rev: number; parts: string[] }
  | { op: "rollback"; rev: number; parts: string[] };

interface Snap {
  rev: number;
  parts: string[];
  allWatertight: boolean;
}

interface State {
  hasPlate: boolean;
  plateH: number;
  expectedParts: string[];
  saved: { rev: number; parts: string[]; hasPlate: boolean; plateH: number } | null;
}

function plateScript(shape: "fillet_hole" | "chamfer_slot" | "offset_poly", h: number): string {
  if (shape === "fillet_hole") {
    return [
      `_s = rect2d(10, 8) | fillet2d(1.2) | cut2d(circle2d(1.8))`,
      `plate = extrude2d(_s, 0, ${h})`,
      `assert grounded(plate, z=0), "plate must sit on z=0"`,
      `assert size_z(plate) == ${h}, "plate height must match"`,
      `assert section_loops(plate, ${h / 2}) == 2, "plate must have outer loop + bore"`,
    ].join("\n");
  }
  if (shape === "chamfer_slot") {
    return [
      `_s = rect2d(10, 6) | chamfer2d(1.0) | union2d(slot2d(4, 3, at=(3, 0)))`,
      `plate = extrude2d(_s, 0, ${h})`,
      `assert grounded(plate, z=0), "slot plate must sit on z=0"`,
      `assert size_z(plate) == ${h}, "slot plate height must match"`,
      `assert volume(plate) > 0, "positive volume"`,
    ].join("\n");
  }
  return [
    `_s = regpoly2d(6, 5) | offset2d(0.6) | cut2d(regpoly2d(6, 2))`,
    `plate = extrude2d(_s, 0, ${h})`,
    `assert grounded(plate, z=0), "hex plate must sit on z=0"`,
    `assert size_z(plate) == ${h}, "hex plate height must match"`,
    `assert section_loops(plate, ${h / 2}) == 2, "hex ring has 2 loops"`,
  ].join("\n");
}

const session = host<ScultaSession, Action, Reply, Snap>({
  async open() {
    return (await loadSculta()).createSession();
  },
  act(s, a) {
    if (a.op === "extrude_plate") {
      const obs = s.eval(plateScript(a.shape, a.h), { strict: true });
      const p = obs.parts.plate;
      return {
        op: "extrude_plate",
        ok: obs.ok,
        h: a.h,
        sizeZ: p.size[2],
        vol: p.volume,
        wt: p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
      };
    }
    if (a.op === "place_mate") {
      const x = 11 + a.gap;
      const code = [
        `mate = box(3, 3, 3, at=(${x}, 0, 1.5))`,
        `assert grounded(mate, z=0), "mate grounded"`,
        `assert clearance(plate, mate) >= ${a.gap - 0.5}, "mate clears plate"`,
        `assert slide_clear(mate, plate, dir=z, dist=10, steps=8) >= ${a.gap - 0.5}, "mate slides up freely"`,
      ].join("\n");
      const obs = s.eval(code, { strict: true });
      const m = obs.parts.mate;
      return {
        op: "place_mate",
        ok: obs.ok,
        wt: m.watertight && m.non_manifold_edges === 0 && m.boundary_edges === 0,
      };
    }
    if (a.op === "assert_fail_rollback") {
      const code =
        a.kind === "grounded"
          ? `intruder = box(2, 2, 2, z0=4)\nassert grounded(intruder, z=0), "intruder floating"`
          : `intruder = box(2, 2, 2, z0=0)\nassert clearance(plate, intruder) >= 5, "intruder overlaps plate"`;
      try {
        s.eval(code, { strict: true });
        return {
          op: "assert_fail_rollback",
          kind: a.kind,
          failed: false,
          hasDelta: false,
          message: "unexpectedly succeeded",
        };
      } catch (err) {
        const message = String(err);
        return {
          op: "assert_fail_rollback",
          kind: a.kind,
          failed: true,
          hasDelta: a.kind === "clearance" ? message.includes("delta=") : message.includes("intruder floating"),
          message,
        };
      }
    }
    if (a.op === "checkpoint") {
      s.tx("checkpoint", "cp");
      const snap = s.inspect();
      return {
        op: "checkpoint",
        rev: s.syncStatus().rev,
        parts: Object.keys(snap.parts).sort(),
      };
    }
    s.tx("rollback", "cp");
    const snap = s.inspect();
    return {
      op: "rollback",
      rev: s.syncStatus().rev,
      parts: Object.keys(snap.parts).sort(),
    };
  },
  observe(s) {
    const obs = s.inspect();
    const parts = Object.keys(obs.parts).sort();
    const allWatertight = Object.values(obs.parts).every(
      p => p.watertight && p.non_manifold_edges === 0 && p.boundary_edges === 0,
    );
    return { rev: s.syncStatus().rev, parts, allWatertight };
  },
  close: s => s.free(),
});

export default test<Action, State, { session: typeof session }>({
  id: "sketch2d-and-assert",
  hosts: { session },
  maxSteps: 8,
  state: () => ({
    hasPlate: false,
    plateH: 0,
    expectedParts: [],
    saved: null,
  }),
  choices(w): Choice<Action>[] {
    const out: Choice<Action>[] = [
      choice<Action>({ op: "extrude_plate", shape: "fillet_hole", h: 2 }, 2),
      choice<Action>({ op: "extrude_plate", shape: "chamfer_slot", h: 4 }, 2),
      choice<Action>({ op: "extrude_plate", shape: "offset_poly", h: 6 }, 2),
      choice<Action>({ op: "assert_fail_rollback", kind: "grounded" }, 2),
      choice<Action>({ op: "checkpoint" }, 1),
    ];
    if (w.state.hasPlate) {
      out.push(choice<Action>({ op: "place_mate", gap: 2 }, 2));
      out.push(choice<Action>({ op: "place_mate", gap: 5 }, 1));
      out.push(choice<Action>({ op: "assert_fail_rollback", kind: "clearance" }, 2));
    }
    if (w.state.saved !== null) {
      out.push(choice<Action>({ op: "rollback" }, 2));
    }
    return out;
  },
  act(w, a) {
    w.hosts.session.send(a);
  },
  reply(w, { action }, r) {
    if (r.op === "extrude_plate") {
      expect(r.ok, "extrude2d-ok").toEqual(true);
      expect(r.wt, "extrude2d-watertight").toEqual(true);
      assert(Math.abs(r.sizeZ - r.h) < 1e-4, "extrude2d-exact-height", `got ${r.sizeZ} vs ${r.h}`);
      assert(r.vol > 0, "extrude2d-positive-volume", `vol=${r.vol}`);
      w.state.hasPlate = true;
      w.state.plateH = r.h;
      if (!w.state.expectedParts.includes("plate")) {
        w.state.expectedParts = [...w.state.expectedParts, "plate"].sort();
      }
      return;
    }
    if (r.op === "place_mate") {
      expect(r.ok, "mate-assert-ok").toEqual(true);
      expect(r.wt, "mate-watertight").toEqual(true);
      if (!w.state.expectedParts.includes("mate")) {
        w.state.expectedParts = [...w.state.expectedParts, "mate"].sort();
      }
      return;
    }
    if (r.op === "assert_fail_rollback") {
      expect(r.failed, "failing-assert-rejected").toEqual(true);
      assert(r.hasDelta, `failing-${r.kind}-assert-diagnostic`, r.message);
      return;
    }
    if (r.op === "checkpoint") {
      w.state.saved = {
        rev: r.rev,
        parts: [...r.parts],
        hasPlate: w.state.hasPlate,
        plateH: w.state.plateH,
      };
      return;
    }
    if (r.op === "rollback" && action.op === "rollback") {
      const saved = w.state.saved!;
      expect(r.parts, "rollback-restores-parts").toEqual(saved.parts);
      assert(r.rev >= saved.rev, "rollback-rev-monotonic", `${r.rev} < ${saved.rev}`);
      w.state.expectedParts = [...saved.parts];
      w.state.hasPlate = saved.hasPlate;
      w.state.plateH = saved.plateH;
    }
  },
  check(w) {
    const snap = w.snapshots.session;
    expect(snap.allWatertight, "all-parts-watertight").toEqual(true);
    expect(snap.parts, "scene-parts-match-transactions").toEqual(w.state.expectedParts);
    assert(!snap.parts.includes("intruder"), "failed-assert-never-leaks-part", `parts=${snap.parts.join(",")}`);
  },
});
