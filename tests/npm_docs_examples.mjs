// Run the documented examples against the packed npm tarball, the way an agent on the
// zero-install path (`npx -y sculta-3d ...`) would. Catches docs that teach syntax the
// published package rejects (#372): it packs the package, installs nothing, and runs the
// tarball's own `bin/sculta.mjs` on every ```sculta block in SKILL.md plus the
// list-of-mesh forms SKILL.md documents.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const tmp = mkdtempSync(join(tmpdir(), "sculta-npm-docs-"));

function sculta(pkgDir, args, input) {
  const r = spawnSync(process.execPath, [join(pkgDir, "bin", "sculta.mjs"), ...args], {
    input,
    encoding: "utf8",
    cwd: tmp,
  });
  return { code: r.status, out: `${r.stdout}${r.stderr}` };
}

function fencedBlocks(markdown, lang) {
  const re = new RegExp("^```" + lang + "\\s*\\n([\\s\\S]*?)^```", "gm");
  return [...markdown.matchAll(re)].map((m) => m[1]);
}

try {
  // 1. Pack exactly what `npm publish` would ship, and unpack it.
  const tarball = process.env.SCULTA_TARBALL || join(tmp,
    execFileSync("npm", ["pack", "--silent", "--pack-destination", tmp], {
      cwd: ROOT,
      encoding: "utf8",
      shell: process.platform === "win32",
    }).trim()
  );
  execFileSync("tar", ["-xzf", tarball, "-C", tmp]);
  const pkgDir = join(tmp, "package");

  // 2. The packed version, the CLI's reported version, and Cargo.toml must agree.
  const pkgVersion = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8")).version;
  const cargoVersion = readFileSync(join(ROOT, "Cargo.toml"), "utf8").match(/^version\s*=\s*"([^"]+)"/m)[1];
  assert.equal(pkgVersion, cargoVersion, "package.json and Cargo.toml versions differ");
  const v = sculta(pkgDir, ["--version"]);
  assert.equal(v.code, 0, v.out);
  assert.equal(v.out.trim(), `sculta ${pkgVersion}`);
  // The CLI reads package.json. Check the compiled engine independently via its GLB stamp.
  const exported = sculta(pkgDir, ["eval", "--strict", "--out", "version.glb"], "a = box(1,1,1)");
  assert.equal(exported.code, 0, exported.out);
  const glb = readFileSync(join(tmp, "version.glb"));
  const { asset } = JSON.parse(glb.toString("utf8", 20, 20 + glb.readUInt32LE(12)));
  assert.equal(asset.extras.sculta_version, pkgVersion, "stale packed WASM engine");

  // 3. Every ```sculta recipe in the shipped skills/sculta/SKILL.md evaluates strictly.
  const skill = readFileSync(join(pkgDir, "skills", "sculta", "SKILL.md"), "utf8");
  const recipes = fencedBlocks(skill, "sculta");
  assert.ok(recipes.length >= 5, `expected >=5 sculta recipes in SKILL.md, found ${recipes.length}`);
  for (const [i, code] of recipes.entries()) {
    const r = sculta(pkgDir, ["eval", "--strict", "-"], code);
    assert.equal(r.code, 0, `SKILL.md recipe #${i + 1} failed:\n${code}\n---\n${r.out}`);
    assert.ok(r.out.startsWith("OK"), `SKILL.md recipe #${i + 1}:\n${r.out}`);
  }

  // 4. "A list of meshes acts as its boolean union wherever a mesh is expected" (SKILL.md, #372).
  const listForms = [
    "a = union([sphere(0.1, at=(k*0.15,0,0)) for k in range(3)])",
    "a = sphere(0.1) | add([sphere(0.1, at=(k*0.15,0,0)) for k in range(1,3)])",
    "a = [sphere(0.1, at=(k*0.15,0,0)) for k in range(3)] | flat()",
    "a = [cyl(0.1, 1, at=(i, 0, 0)) for i in range(5)] | flat()",
    "_holes = [cyl(0.2, 1, at=(-0.6,0,0)), box(0.3,0.3,1, at=(0.6,0,0))]\nplate = box(2, 1, 0.2) | cut(_holes)",
  ];
  for (const code of listForms) {
    const r = sculta(pkgDir, ["eval", "--strict", "-"], code);
    assert.equal(r.code, 0, `list-of-mesh form failed:\n${code}\n---\n${r.out}`);
  }

  // 5. Issue #859: site/example Pipe aliases (`bevel(..., select=...)`, `thread(major=..., length=...)`,
  //    `cut(..., rot=...)`) and `sculta lint --profile print` must all work on the packed npm CLI.
  const issue859Forms = [
    'units("mm")\nbody = box(90,60,32) | bevel(4, select="vertical")\n',
    'units("mm")\nshank = thread(major=10, pitch=1.5, length=24)\n',
    'units("mm")\nbody = box(90,60,32) | shell(3) | cut(cyl(6, 12), at=[(0, -30, 14)], rot=(90, 0, 0))\n',
  ];
  for (const code of issue859Forms) {
    const r = sculta(pkgDir, ["eval", "--strict", "-"], code);
    assert.equal(r.code, 0, `issue #859 example failed:\n${code}\n---\n${r.out}`);
    assert.ok(r.out.startsWith("OK"), `issue #859 example:\n${r.out}`);
  }
  const lintPrint = sculta(pkgDir, ["lint", "--profile", "print", "-"], 'units("mm")\np = box(40,40,10)\n');
  assert.equal(lintPrint.code, 0, `lint --profile print failed:\n${lintPrint.out}`);
  const lintBadProfile = sculta(pkgDir, ["lint", "--profile", "nope", "-"], 'p = box(1,1,1)\n');
  assert.equal(lintBadProfile.code, 2, `expected exit 2 on bad --profile, got ${lintBadProfile.code}`);

  console.log(`OK npm docs examples: sculta-3d@${pkgVersion}, ${recipes.length} SKILL.md recipes, ${listForms.length} list-of-mesh forms, ${issue859Forms.length} #859 forms + --profile`);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
