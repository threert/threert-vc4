import { expect, test } from "bun:test";
import { Graph, type Node } from "../src/hir.ts";
import { bits, encode, float, show } from "../src/isa.ts";
import { word as value } from "../src/once.ts";
import { fragment, vertex } from "../src/lir.ts";
import { compile, type Options } from "../src/sched.ts";
import { simulate } from "../src/sim.ts";

const lanes = [...Array(16).keys()];
/** Runs a fragment program with varyings `in(lane)`, uniforms and a texture. */
function run(g: Graph, color: Node, inputs: Record<string, (l: number) => number>, uniforms: Record<string, number>, options: Options, print = false) {
  const program = fragment(g, { color, depth: g.leaf("z") });
  const made = compile(program, { trials: 60, ...options });
  if (print) console.log(made.code.map((i, n) => `${n}: ${show(i)}`).join("\n"));
  made.code.forEach(encode);
  const word = (key: string) => (key.startsWith("tex") ? 0 : value(key, (name) => uniforms[name]!));
  const out = simulate(made.code, {
    uniforms: made.uniforms.map(word),
    varyings: made.varyings.map((key) => ({ vp: lanes.map((l) => (inputs[key]!(l) - 0.25) * 2), c: 0.25 })),
    w: lanes.map(() => 0.5),
    z: lanes.map((l) => 1000 + l),
    threaded: options.threaded,
    texture: (_, __, c) => Uint32Array.from(lanes, (l) => { const s = float(c.s[l]!), t = float(c.t![l]!); return (Math.round(s * 255) | (Math.round(t * 255) << 8) | (128 << 16) | (255 << 24)) >>> 0; }),
  });
  expect([...out.z!]).toEqual(lanes.map((l) => 1000 + l));
  return { out, made };
}
const byte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));

test("a lit, textured pixel", () => {
  for (const threaded of [false, true]) {
    const g = new Graph();
    const u = g.varying("u"), v = g.varying("v");
    const n = ["nx", "ny", "nz"].map((k) => g.varying(k));
    const l = ["lx", "ly", "lz"].map((k) => g.uniform(k));
    const dot = (a: Node[], b: Node[]) => a.map((x, i) => g.mul(x, b[i]!)).reduce((x, y) => g.add(x, y));
    const inv = g.sfu("recipsqrt", dot(n, n));
    const ndl = g.max(g.mul(dot(n, l), inv), g.f(0));
    const light = g.add(g.mul(ndl, g.f(0.8)), g.f(0.2));
    const texel = g.tex("map", u, v);
    const rgb = ["8a", "8b", "8c"].map((part) => g.mul(g.unpack(texel, part), light));
    const { out, made } = run(g, g.pack8(rgb), { u: (x) => x / 16, v: (x) => 1 - x / 16, nx: () => 0.3, ny: (x) => x / 8, nz: () => 1 }, { lx: 0.2, ly: 0.9, lz: 0.3 }, { threaded });
    for (const x of lanes) {
      const N = [0.3, x / 8, 1], len = Math.hypot(...N);
      const d = Math.max(0, (N[0]! * 0.2 + N[1]! * 0.9 + N[2]! * 0.3) / len) * 0.8 + 0.2;
      const want = [byte(x / 16) / 255, byte(1 - x / 16) / 255, 128 / 255].map((c) => byte(c * d));
      const got = [0, 8, 16].map((s) => (out.color![x]! >>> s) & 255);
      got.forEach((c, i) => expect(Math.abs(c - want[i]!)).toBeLessThanOrEqual(1));
    }
    console.log(`threaded ${threaded}: ${made.length} instructions, estimate ${made.estimate}, ${made.uniforms.length} uniforms`);
  }
});

test("requests with a level bias take three of a FIFO's slots", () => {
  for (const threaded of [false, true]) {
    const g = new Graph();
    const [u, v] = [g.varying("u"), g.varying("v")];
    // Nine slots in a phase of eight: the simulator stops at an overflow.
    const texels = ["a", "b", "c", "d"].map((key, n) => g.tex(key, u, g.mul(v, g.f(1 / (n + 1))), n === 1 ? g.f(1) : undefined));
    const first = g.unpack(texels[1]!, "8a"), late = g.tex("e", first, v);
    const sum = [...texels, late].map((t) => g.unpack(t, "8b")).reduce((a, b) => g.add(a, b));
    const { out, made } = run(g, g.pack8([g.mul(sum, g.f(0.2)), first, first]), { u: (x) => x / 16, v: (x) => x / 32 }, {}, { threaded });
    for (const x of lanes) expect(Math.abs((out.color![x]! & 255) - byte((x / 32) * (1 + 1 / 2 + 1 / 3 + 1 / 4 + 1) * 0.2))).toBeLessThanOrEqual(2);
    console.log(`biased, threaded ${threaded}: ${made.length} instructions`);
  }
});

const reaches = (roots: Node[], op: string): boolean => roots.some((n) => n.op === op || reaches(n.args, op));

test("random expressions give the simulator's and the reference's values", () => {
  let seed = 5;
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0), (seed >>> 8) / 2 ** 24);
  for (let round = 0; round < 60; round++) {
    const g = new Graph();
    const inputs: Record<string, (l: number) => number> = {};
    const uniforms: Record<string, number> = {};
    type P = { n: Node; f: (l: number) => number };
    const pool: P[] = [];
    for (let i = 0; i < 4; i++) { const s = rand(); inputs[`v${i}`] = (l) => Math.fround(s + l / 32); pool.push({ n: g.varying(`v${i}`), f: inputs[`v${i}`]! }); }
    for (let i = 0; i < 3; i++) { const s = Math.fround(rand()); uniforms[`u${i}`] = s; pool.push({ n: g.uniform(`u${i}`), f: () => s }); }
    const pick = () => pool[Math.floor(rand() * pool.length)]!;
    const size = 8 + Math.floor(rand() * 40);
    for (let i = 0; i < size; i++) {
      const a = pick(), b = pick(), c = pick();
      const k = Math.floor(rand() * 11);
      const half: P = { n: g.f(0.5), f: () => 0.5 };
      pool.push(
        k < 3 ? { n: g.mul(a.n, b.n), f: (l) => a.f(l) * b.f(l) }
        : k < 5 ? { n: g.mul(g.add(a.n, b.n), half.n), f: (l) => (a.f(l) + b.f(l)) * 0.5 }
        : k === 5 ? { n: g.sub(a.n, b.n), f: (l) => a.f(l) - b.f(l) }
        : k === 6 ? { n: g.max(a.n, b.n), f: (l) => Math.max(a.f(l), b.f(l)) }
        : k === 7 ? { n: g.sfu("recip", g.add(g.abs(a.n), half.n)), f: (l) => 1 / (Math.abs(a.f(l)) + 0.5) }
        : k === 8 ? { n: g.select(g.sub(a.n, b.n), "ns", c.n, a.n), f: (l) => (a.f(l) - b.f(l) < 0 ? c.f(l) : a.f(l)) }
        : k === 9 ? { n: g.fract(a.n), f: (l) => a.f(l) - Math.floor(a.f(l)) }
        : (() => {
          // The test's texture answers with its coordinates as colours.
          const texel = g.tex("map", g.sat(a.n), g.sat(b.n)), red = rand() < 0.5;
          const x = red ? a : b;
          return { n: g.unpack(texel, red ? "8a" : "8b"), f: (l: number) => Math.round(Math.max(0, Math.min(1, x.f(l))) * 255) / 255 };
        })(),
      );
    }
    const top = pool.slice(-3);
    const textures = g.nodes.some((n) => n.op === "tex");
    const { out } = run(g, g.pack8(top.map((p) => p.n)), inputs, uniforms, { trials: 40, seed: round, threaded: textures && round % 2 === 0 && reaches(top.map((p) => p.n), "tex") });
    for (const l of lanes) top.forEach((p, i) => {
      const got = (out.color![l]! >>> (8 * i)) & 255, want = byte(p.f(l));
      if (Math.abs(got - want) > 2) throw new Error(`round ${round} lane ${l} channel ${i}: ${got}, not ${want}`);
    });
  }
});

test("a vertex program writes its rows in order", () => {
  const g = new Graph();
  const p = ["px", "py", "pz"].map((k) => g.attribute(k));
  const m = (r: number) => [0, 1, 2].map((c) => g.mul(p[c]!, g.uniform(`m${r}${c}`))).reduce((a, b) => g.add(a, b));
  const w = g.add(m(3), g.uniform("m33"));
  const rows = [m(0), m(1), w, g.sfu("recip", w)];
  const made = compile(vertex(g, { rows, attributes: ["px", "py", "pz"] }), { trials: 100 });
  const mat: Record<string, number> = { m00: 1, m01: 2, m02: 3, m10: 0.5, m11: 1, m12: 0, m30: 0, m31: 1, m32: 1, m33: 4, "vpm:read": 0, "vpm:write": 0 };
  const pos = (l: number) => [l, l * 2, l * 3];
  const out = simulate(made.code, { uniforms: made.uniforms.map((k) => value(k, (name) => mat[name]!)), vpm: [0, 1, 2].map((c) => lanes.map((l) => bits(pos(l)[c]!))) });
  for (const l of lanes) {
    const [x, y, z] = pos(l) as [number, number, number];
    const W = y + z + 4;
    [x + 2 * y + 3 * z, 0.5 * x + y, W, 1 / W].forEach((want, r) => expect(float(out.vpm[r]![l]!)).toBeCloseTo(want, 4));
  }
  console.log(`vertex: ${made.length} instructions`);
});

test("a blended pixel mixes each sample with the tile", () => {
  for (const [share, samples, threaded] of [[true, 4, false], [true, 4, true], [false, 4, true], [true, 1, false]] as const) {
    const g = new Graph();
    const texel = g.tex("map", g.varying("u"), g.varying("v")), alpha = g.mul(g.unpack(texel, "8b"), g.uniform("opacity"));
    const color = g.pack8(["8a", "8b", "8c"].map((part) => g.mul(g.unpack(texel, part), alpha)));
    const rest = g.sub(g.f(1), alpha);
    const program = fragment(g, { color, depth: g.leaf("z"), blend: { samples, keep: share ? g.pack8([rest, rest, rest, rest]) : undefined } });
    const made = compile(program, { trials: 80, threaded });
    made.code.forEach(encode);
    const tile = [...Array(samples).keys()].map((n) => lanes.map((l) => (20 * n + l) * 0x010101));
    const [u, v] = [(l: number) => l / 16, (l: number) => 1 - l / 20];
    const out = simulate(made.code, {
      uniforms: made.uniforms.map((key) => (key.startsWith("tex") ? 0 : value(key, () => 0.75))),
      varyings: made.varyings.map((key) => ({ vp: lanes.map((l) => (key === "u" ? u(l) : v(l)) * 2), c: 0 })), w: lanes.map(() => 0.5), z: lanes, threaded, tile,
      texture: (_, __, c) => Uint32Array.from(lanes, (l) => (byte(float(c.s[l]!)) | (byte(float(c.t![l]!)) << 8) | (128 << 16)) >>> 0),
    });
    expect(out.samples.length).toBe(samples);
    out.samples.forEach((row, n) => lanes.forEach((l) => [u(l), v(l), 128 / 255].forEach((c, i) => {
      const a = v(l) * 0.75, there = (20 * n + l) / 255;
      const got = (row[l]! >>> (8 * i)) & 255, want = byte(c * a + there * (share ? 1 - a : 1));
      if (Math.abs(got - want) > 2) throw new Error(`sample ${n} lane ${l} channel ${i}: ${got}, not ${want}`);
    })));
    console.log(`blend ${share ? "alpha" : "add"} ${samples} samples, threaded ${threaded}: ${made.length} instructions`);
  }
});

test("what depends on uniforms alone is one uniform", () => {
  const g = new Graph(), x = g.varying("x"), [a, b] = [g.uniform("a"), g.uniform("b")];
  const f = g.add(g.mul(g.mul(x, a), g.f(2)), g.sfu("recip", g.add(g.mul(a, b), g.f(1))));
  const { made, out } = run(g, g.pack8([g.mul(f, b), g.f(0), g.f(0), g.f(0)]), { x: (l) => l / 16 }, { a: 0.5, b: 0.25 }, {});
  expect(made.uniforms.filter((key) => !key.startsWith("const:")).length).toBeLessThanOrEqual(3);
  for (const l of lanes) expect(Math.abs((out.color![l]! & 255) - byte((l / 16 + 1 / 1.125) * 0.25))).toBeLessThanOrEqual(1);
});
