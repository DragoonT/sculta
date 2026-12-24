import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Action = { op: "part" | "scene"; ext: "fbx" | "FBX" | "abc" };
const exporter = host<ScultaSession, Action, string>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { op, ext }) {
    s.eval("p = box(1,2,3)");
    const write = op === "scene" ? s.exportSceneBytes.bind(s) : s.exportBytes.bind(s);
    try {
      // @ts-expect-error Exercise unsupported extensions as supplied by JS callers.
      write(ext);
      return "accepted";
    } catch (error) {
      const msg = String(error);
      if (!msg.includes("unsupported") || !msg.includes("." + ext.toLowerCase())) return msg;
      if (!msg.includes("Blender")) return "plain error";
      const bytes = write("glb");
      return msg.includes("export .glb") && Buffer.from(bytes).toString("ascii", 0, 4) === "glTF"
        ? "glb route" : "invalid hint";
    }
  },
  close: s => s.free(),
});

export default test<Action, undefined, { exporter: typeof exporter }>({
  id: "fbx-export",
  hosts: { exporter },
  maxSteps: 1,
  choices: () => (["part", "scene"] as const).flatMap(op =>
    (["fbx", "FBX", "abc"] as const).map(ext => choice<Action>({ op, ext }))),
  act(w, a) { w.hosts.exporter.send(a); },
  reply(_w, { action }, result) {
    expect(result, "fbx-route-" + action.op).toEqual(action.ext === "abc" ? "plain error" : "glb route");
  },
});
