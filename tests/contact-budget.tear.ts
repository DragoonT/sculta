import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Action = { cluster: number; pairs: number };
const scene = host<ScultaSession, Action, boolean>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { cluster, pairs }) {
    // The cluster contributes n choose 2 candidates. Each distant pair adds just one.
    const code = ["_p = box(1,1,1)", `inst(_p,at=[(0,0.001*i,0) for i in range(${cluster})])`];
    for (let i = 0; i < pairs; i++) {
      code.push(`a${i} = box(1,1,1,at=(4,${3*i},0))`, `b${i} = box(1,1,1,at=(5,${3*i},0))`);
    }
    s.eval(code.join("\n"));
    const { contacts, findings } = s.lint();
    const warnings = findings.filter(f => f.code === "CONTACT_CHECK_INCOMPLETE");
    const count = cluster * (cluster - 1) / 2 + pairs;
    if (contacts.length !== Math.min(count, 4096)) return false;
    if (count <= 4096) return warnings.length === 0;
    if (warnings.length !== 1 || warnings[0].part !== "scene" || warnings[0].severity !== "warn") return false;
    const message = warnings[0].message;
    if (cluster === 400) {
      // Every remaining pair overlaps, including the first skip and 65,536 more probes.
      return message.includes("4096 candidate pairs checked, at least 65537 skipped");
    }
    return message.includes(`4096 of ${count} candidate pairs checked, ${count - 4096} skipped`);
  },
  close: s => s.free(),
});

export default test<Action, undefined, { scene: typeof scene }>({
  id: "contact-budget",
  hosts: { scene },
  maxSteps: 1,
  choices: () => [
    ...[0, 1, 2, 5].map(pairs => choice<Action>({ cluster: 91, pairs })),
    ...[92, 373, 400].map(cluster => choice<Action>({ cluster, pairs: 0 })),
  ],
  act(w, a) { w.hosts.scene.send(a); },
  reply(_w, _event, ok) { expect(ok, "contact-budget-counts").toEqual(true); },
});
