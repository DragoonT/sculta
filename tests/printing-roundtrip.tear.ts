import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Action = { unit: "mm" | "cm" | "m"; scene: boolean };
const file = host<ScultaSession, Action, boolean>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { unit, scene }) {
    const before = s.eval(`units("${unit}")\np = box(21.3,7,4)`).parts.p;
    const write = (ext: "glb" | "3mf") => scene ? s.exportSceneBytes(ext) : s.exportBytes(ext);
    const bounds = (p: typeof before) => [...p.bbox_min, ...p.bbox_max];
    s.insertAsset("part.3mf", write("3mf"));
    const after3mf = s.eval('p = load("part.3mf")').parts.p;
    s.insertAsset("part.glb", write("glb"));
    const afterGlb = s.eval('p = load("part.glb")').parts.p;
    return after3mf.watertight && afterGlb.watertight
      && bounds(before).every((x, i) => Math.abs(x - bounds(after3mf)[i]) < 1e-4)
      && bounds(before).every((x, i) => Math.abs(x - bounds(afterGlb)[i]) < 1e-5);
  },
  close: s => s.free(),
});
export default test<Action, undefined, { file: typeof file }>({
  id: "printing-roundtrip",
  hosts: { file },
  maxSteps: 1,
  choices: () => (["mm", "cm", "m"] as const).flatMap(unit =>
    [true, false].map(scene => choice<Action>({ unit, scene }))),
  act(w, a) { w.hosts.file.send(a); },
  reply(_w, _event, ok) { expect(ok, "3mf-and-glb-unit-roundtrip").toEqual(true); },
});
