import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { drawSvg, exportMesh, renderPng } from "../lib/index.mjs";

type Action = { op: "glb" | "svg" | "png"; part: string; valid: boolean };
const exporter = host<undefined, Action, boolean>({
  open: () => undefined,
  async act(_, { op, part, valid }) {
    // Even a script error must not mask ambiguous export options.
    const code = valid ? "a = box(1,2,3)\nb = box(2,3,4,at=(5,0,0))" : "p =";
    const options = { scene: true, part };
    try {
      if (op === "png") await renderPng(code, 64, options);
      else if (op === "svg") await drawSvg(code, options);
      else await exportMesh(code, op, options);
      return false;
    } catch (err) {
      return String(err).includes("Choose 'part' or 'scene=true'");
    }
  },
});
export default test<Action, undefined, { exporter: typeof exporter }>({
  id: "export-target",
  hosts: { exporter },
  maxSteps: 1,
  choices: () => (["glb", "svg", "png"] as const).flatMap(op =>
    ["a", "missing"].flatMap(part => [true, false].map(valid => choice<Action>({ op, part, valid })))),
  act(w, a) { w.hosts.exporter.send(a); },
  reply(_w, _event, ok) { expect(ok, "unambiguous-export-target").toEqual(true); },
});
