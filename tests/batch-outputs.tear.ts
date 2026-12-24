import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { choice, expect, host, test } from "@anomaly/tear/mbt";

const cli = fileURLToPath(new URL("../bin/sculta.mjs", import.meta.url));
type Action = { op: "eval" | "lint"; scene: boolean; comma: boolean; bad: string };
const command = host<string, Action, boolean>({
  open: () => mkdtempSync(join(tmpdir(), "sculta-batch-")),
  act(cwd, { op, scene, comma, bad }) {
    const saved = join(cwd, "saved.STL");
    writeFileSync(saved, "previous export");
    const outputs = comma ? ["-o", `saved.STL,new.glb,${bad}`] : ["-o", "saved.STL", "-o", "new.glb", "-o", bad];
    const native = process.env.SCULTA_TEST_CLI;
    const r = spawnSync(native || "node", [
      ...(native ? [] : [cli]), op, "--json", ...(scene ? ["--scene"] : []), ...outputs,
    ], { cwd, encoding: "utf8", input: "p = box(1,2,3)\n" });
    if (r.error) throw r.error;
    if (r.status !== 1) return false;
    const { error } = JSON.parse(r.stdout);
    return readFileSync(saved, "utf8") === "previous export" && !existsSync(join(cwd, "new.glb"))
      && !existsSync(join(cwd, bad)) && error.includes(bad)
      && (!bad.endsWith(".fbx") || error.includes("export .glb"));
  },
  close: cwd => rmSync(cwd, { recursive: true, force: true }),
});

export default test<Action, undefined, { command: typeof command }>({
  id: "batch-outputs",
  hosts: { command },
  maxSteps: 1,
  choices: () => (["eval", "lint"] as const).flatMap(op =>
    [true, false].flatMap(scene => [true, false].flatMap(comma =>
      ["bad.fbx", "no-extension"].map(bad => choice<Action>({ op, scene, comma, bad }))))),
  act(w, a) { w.hosts.command.send(a); },
  reply(_w, _event, ok) { expect(ok, "preserve-batch-files").toEqual(true); },
});
