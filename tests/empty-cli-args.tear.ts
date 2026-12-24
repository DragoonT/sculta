import { spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { choice, expect, host, test } from "@anomaly/tear/mbt";

const cli = fileURLToPath(new URL("../bin/sculta.mjs", import.meta.url));
const args = {
  render: ["--render", ""],
  draw: ["--draw", ""],
  file: [""],
  literal: ["--", ""],
  view: ["--view", " "],
  pivot: ["--pivot", ""],
};
type Action = { op: keyof typeof args; lint: boolean };
const command = host<string, Action, boolean>({
  open: () => mkdtempSync(join(tmpdir(), "sculta-empty-")),
  act(cwd, { op, lint }) {
    const r = spawnSync("node", [cli, lint ? "lint" : "eval", "-o", "part.stl", ...args[op]],
      { cwd, encoding: "utf8", input: "p = box(1,2,3)\n" });
    if (r.error) throw r.error;
    return r.status === 2 && /requires|empty input path/.test(r.stderr) && !readdirSync(cwd).length;
  },
  close: cwd => rmSync(cwd, { recursive: true, force: true }),
});

export default test<Action, undefined, { command: typeof command }>({
  id: "empty-cli-args",
  hosts: { command },
  maxSteps: 1,
  choices: () => (Object.keys(args) as Action["op"][]).flatMap(op =>
    [true, false].map(lint => choice<Action>({ op, lint }))),
  act(w, a) { w.hosts.command.send(a); },
  reply(_w, _event, ok) { expect(ok, "empty-cli-no-output").toEqual(true); },
});
