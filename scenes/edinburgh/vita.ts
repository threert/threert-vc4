// The street's materials for the PlayStation Vita: the ones of materials.ts and
// models.ts as Cg, compiled by the Vita of an EdinburghRT checkout.
//   bun scenes/edinburgh/vita.ts <EdinburghRT checkout> [material...] [--show]
// See vita/cg.ts there for how its compiler starts. Without names of materials it
// writes all of them to out/vita/edrt-materials.bin of the checkout.
import { mkdirSync } from "node:fs";
import { bundleCg, compileCg, type CgMaterial } from "../../compiler/src/cg.ts";
import { materials } from "./materials.ts";

const args = process.argv.slice(2), show = args.includes("--show");
const [root, ...only] = args.filter((a) => !a.startsWith("--"));
if (!root) throw new Error("An EdinburghRT checkout, please.");
const out = `${root}/out/vita`;

const made: CgMaterial[] = [];
for (const m of materials) if (!only.length || only.includes(m.name)) made.push(compileCg(m as any));
const sources = made.flatMap((m) => [
  { name: `${m.name}.v`, stage: "vertex", source: m.vertex.source },
  { name: `${m.name}.f`, stage: "fragment", source: m.fragment.source },
]);
mkdirSync(out, { recursive: true });
await Bun.write(`${out}/programs.json`, JSON.stringify(sources));
const child = Bun.spawn(["bun", `${root}/vita/cg.ts`, `${out}/programs.json`, `${out}/programs.gxp.json`], { stdout: "inherit", stderr: "inherit" });
if (await child.exited) process.exit(1);
const programs: { name: string; source: string; gxp: string; messages: string }[] = await Bun.file(`${out}/programs.gxp.json`).json();
/** Instructions of the part that runs per pixel or vertex, and of the part that
 *  runs once per draw. */
const lengths = (gxp: Buffer) => `${String(gxp.readUInt32LE(0x3c)).padStart(4)} +${String(gxp.readUInt32LE(0x44)).padStart(3)}`;
const bytes = (n: number) => Buffer.from(programs[n]!.gxp, "base64");
if (!only.length) {
  const file = bundleCg(made.map((material, n) => ({ material, vertex: bytes(2 * n), fragment: bytes(2 * n + 1) })));
  await Bun.write(`${out}/edrt-materials.bin`, file);
  console.log(`edrt-materials.bin ${(file.length / 1024).toFixed(0)} KiB, ${made.length} materials`);
}
made.forEach((m, n) => {
  const [v, f] = [programs[2 * n]!, programs[2 * n + 1]!];
  console.log(`${m.name.padEnd(14)} vertex ${lengths(bytes(2 * n))}  fragment ${lengths(bytes(2 * n + 1))}  (${m.vertex.cost}, ${m.fragment.cost} operations)`);
  for (const p of [v, f]) if (p.messages.trim()) console.log(p.messages.trim().split("\n").map((l) => `  ${l}`).join("\n"));
  if (show) console.log(v.source, f.source);
});
