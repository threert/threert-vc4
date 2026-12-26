// Programs that measure the hardware: what one more instruction, one more
// texture read and one more varying cost per pixel.
import { bundle, compileMaterial, type Material } from "../compiler/src/material.ts";
import type { Graph, Node } from "../compiler/src/hir.ts";
import { show } from "../compiler/src/isa.ts";

const vertex: Material["vertex"] = (g) => {
  const [x, y, z, u] = ["x", "y", "z", "u"].map((k) => g.attribute(k)) as [Node, Node, Node, Node];
  const v = g.attribute("v");
  return { clip: [x, y, z, g.f(1)], varyings: { u, v, c: g.add(u, v), s: g.mul(u, g.uniform("texScale")), t: g.mul(v, g.uniform("texScale")) } };
};
const attributes = ["x", "y", "z", "u", "v"];
const base = { attributes, clipWords: 3, vertex };
const alu = (name: string, steps: number): Material => ({
  ...base, name,
  fragment: (g: Graph) => {
    let a = g.varying("u"), b = g.varying("v");
    for (let n = 0; n < steps; n++) [a, b] = [g.add(g.mul(a, b), g.uniform("k")), a];
    return { color: g.pack8([a, b, g.f(0.25), g.f(1)]) };
  },
});
const tex = (name: string, reads: number): Material => ({
  ...base, name,
  fragment: (g: Graph) => {
    const s = g.varying("s"), t = g.varying("t");
    const texels = [...Array(reads).keys()].map((n) => g.tex("map", n ? g.add(s, g.f(n * 0.37)) : s, t));
    const sum = ["8a", "8b", "8c"].map((p) => texels.map((x) => g.unpack(x, p)).reduce((x, y) => g.add(x, y)));
    return { color: g.pack8([...sum.map((x) => g.mul(x, g.f(1 / reads))), g.f(1)]) };
  },
});
const materials: Material[] = [
  { ...base, name: "flat", fragment: (g) => ({ color: g.uniform("color") }) },
  { ...base, name: "ramp", fragment: (g) => ({ color: g.pack8([g.varying("u"), g.varying("v"), g.f(0.25), g.f(1)]) }) },
  alu("alu16", 16), alu("alu64", 64), alu("alu128", 128),
  tex("tex1", 1), tex("tex2", 2), tex("tex4", 4),
];
const made = materials.map((m) => compileMaterial(m, { trials: 200 }));
for (const m of made) console.log(`${m.name.padEnd(8)} fs ${m.fs.length} (${m.fs.estimate}) ${m.fs.threaded ? "threaded" : ""} ${m.fs.varyings.length} varyings, vs ${m.vs.length}, cs ${m.cs.length}`);
if (process.argv.includes("--show")) for (const m of made.filter((m) => process.argv.includes(m.name))) for (const k of ["fs", "vs", "cs"] as const) console.log(`${m.name}.${k}\n${m[k].code.map((i) => `  ${show(i)}`).join("\n")}\n  ${m[k].uniforms.join(" ")}`);
await Bun.write(new URL("../out/bench.qpu", import.meta.url).pathname, bundle(made));
