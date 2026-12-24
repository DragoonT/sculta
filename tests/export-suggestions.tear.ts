import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

const routes = { USD: "usda", vrml: "wrl", "3ds": "glb", stepp: "step", unrelated: "" } as const;
type Action = { ext: keyof typeof routes; scene: boolean };
const exporter = host<ScultaSession, Action, boolean>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { ext, scene }) {
    s.eval("p = box(2,3,4)");
    const write = scene ? s.exportSceneBytes.bind(s) : s.exportBytes.bind(s);
    try {
      // @ts-expect-error Deliberately exercise unsupported extensions.
      write(ext);
      return false;
    } catch (error) {
      const message = String(error);
      if (!message.includes("unsupported") || !message.includes("." + ext.toLowerCase())) return false;
      const format = routes[ext];
      if (!format) return !message.includes("Closest supported");
      return message.includes("Closest supported format is ." + format) && write(format).length > 0;
    }
  },
  close: s => s.free(),
});
export default test<Action, undefined, { exporter: typeof exporter }>({
  id: "export-suggestions",
  hosts: { exporter },
  maxSteps: 1,
  choices: () => (Object.keys(routes) as Action["ext"][]).flatMap(ext =>
    [true, false].map(scene => choice<Action>({ ext, scene }))),
  act(w, a) { w.hosts.exporter.send(a); },
  reply(_w, _event, ok) { expect(ok, "usable-export-route").toEqual(true); },
});
