import { expect, test } from "bun:test";
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { bits, encode, float } from "../src/isa.ts";
import { compileMaterial } from "../src/material.ts";
import { constant, material, type Layout } from "../src/tsl.ts";
import { simulate } from "../src/sim.ts";
import { word as value } from "../src/once.ts";

const { uv, vec2, vec3, vec4, float: f, uniform, Fn, If, mix, smoothstep, select, sin, cos, pow, texture, varying, attribute, normalWorld, positionWorld, Discard, dot, max, normalize, reflect, exp, fract } = TSL as any;
const lanes = [...Array(16).keys()];
const layout: Layout = { words: 7, attributes: { position: { word: 0, format: "f32", size: 3 }, normal: { word: 3, format: "i16n", size: 3 }, uv: { word: 5, format: "f32", size: 2 } } };
const U = (l: number) => 0.03 + l / 17, V = (l: number) => 0.9 - l / 23;

/** The colour a fragment expression of `uv()` gives in each lane. */
function run(color: any, threaded?: boolean) {
  const m = material({ name: "test", layout, color });
  const made = compileMaterial(m, { trials: 60, threaded });
  made.fs.code.forEach(encode);
  const word = (key: string): number => {
    if (key.startsWith("tex")) return 0;
    return value(key, (uniform) => {
      const [name, part] = uniform.split(".") as [string, string | undefined];
      return constant(m.link.uniforms.get(name).value)[part ? "xyzw".indexOf(part) : 0]!;
    });
  };
  const out = simulate(made.fs.code, {
    uniforms: made.fs.uniforms.map(word),
    varyings: made.fs.varyings.map((key) => ({ vp: lanes.map((l) => (key === "a:uv.0" ? U(l) : V(l)) * 2), c: 0 })),
    w: lanes.map(() => 0.5), z: lanes, threaded: made.fs.threaded,
    texture: (_, __, c) => Uint32Array.from(lanes, (l) => (Math.round(float(c.s[l]!) * 255) | (Math.round(float(c.t![l]!) * 255) << 8) | (64 << 16) | (255 << 24)) >>> 0),
  });
  return { out, made, at: (l: number) => [0, 8, 16].map((s) => ((out.color![l]! >>> s) & 255) / 255) };
}
const check = (name: string, color: any, want: (u: number, v: number) => number[], tolerance = 0.012) => test(name, () => {
  const { at, made } = run(color);
  for (const l of lanes) want(U(l), V(l)).forEach((w, i) => {
    const got = at(l)[i]!;
    if (!(Math.abs(got - Math.max(0, Math.min(1, w))) <= tolerance)) throw new Error(`lane ${l} channel ${i}: ${got}, not ${w}`);
  });
  expect(made.fs.length).toBeGreaterThan(5);
});
const step = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const [x, y] = [uv().x, uv().y];
check("arithmetic and swizzles", vec3(uv().yx, x.mul(y).add(0.1)), (u, v) => [v, u, u * v + 0.1]);
check("mix, smoothstep, clamp", vec3(mix(x, y, 0.3), smoothstep(0.2, 0.8, x), x.mul(3).sub(1).clamp(0.1, 0.7)), (u, v) => [u + (v - u) * 0.3, step(0.2, 0.8, u), Math.max(0.1, Math.min(0.7, u * 3 - 1))]);
check("division and roots", vec3(x.div(y.add(1)), x.sqrt(), pow(y, 3)), (u, v) => [u / (v + 1), Math.sqrt(u), v ** 3]);
check("transcendentals", vec3(sin(x.mul(9)).mul(0.5).add(0.5), cos(y.mul(20)).mul(0.5).add(0.5), exp(x.negate())), (u, v) => [Math.sin(u * 9) / 2 + 0.5, Math.cos(v * 20) / 2 + 0.5, Math.exp(-u)], 0.02);
check("comparison and select", vec3(select(x.lessThan(y), 0.25, 0.75), select(x.greaterThanEqual(0.5), y, 0), f(x.greaterThan(0.4))), (u, v) => [u < v ? 0.25 : 0.75, u >= 0.5 ? v : 0, u > 0.4 ? 1 : 0]);
check("vectors", vec3(dot(vec2(x, y), vec2(0.5, 0.25)), normalize(vec3(x, y, 1)).z, reflect(vec2(x, y.negate()), vec2(0, 1)).y), (u, v) => [u / 2 + v / 4, 1 / Math.hypot(u, v, 1), v]);
check("Fn, If and variables", Fn(() => {
  const c = vec3(x, y, 0).toVar();
  If(x.greaterThan(0.5), () => { c.x.assign(0.2); c.z.addAssign(0.4); }).ElseIf(y.lessThan(0.7), () => { c.assign(vec3(0.6)); });
  c.y.mulAssign(0.5);
  return c;
})(), (u, v) => (u > 0.5 ? [0.2, v / 2, 0.4] : v < 0.7 ? [0.6, 0.3, 0.6] : [u, v / 2, 0]));
check("uniforms", vec3(uniform(0.3).setName("a").mul(x), uniform(new THREE.Vector2(0.1, 0.7)).setName("b").y, fract(y.mul(5))), (u, v) => [0.3 * u, 0.7, (v * 5) % 1]);
const map = new THREE.Texture();
map.name = "map";
check("texture", texture(map, uv()).rgb.mul(y), (u, v) => [u * v, v * v, (64 / 255) * v]);
const root = new THREE.Texture();
root.name = "root";
root.userData.encoding = "sqrt";
check("a texture read at a colour of another", texture(root, texture(map, uv()).yx).rgb, (u, v) => [v * v, u * u, (64 / 255) ** 2]);

test("four textures at once keep two threads, on both TMUs", () => {
  const maps = [0, 1, 2, 3].map((n) => { const t = new THREE.Texture(); t.name = `map${n}`; return t; });
  const at4 = [uv(), uv().yx, uv().mul(0.5), uv().yx.mul(0.25)];
  const color = maps.map((m, n) => texture(m, at4[n]).xy).reduce((a, b) => a.add(b)).mul(0.5);
  const { made, at } = run(vec3(color, texture(root, texture(maps[0], uv()).yx).x), true);
  expect(made.fs.threaded).toBe(true);
  const signals = made.fs.code.map((i) => i.sig);
  expect(signals.includes("ldtmu0") && signals.includes("ldtmu1")).toBe(true);
  for (const l of lanes) {
    const [u, v] = [U(l), V(l)], want = [(u * 1.5 + v * 1.25) / 2, (v * 1.5 + u * 1.25) / 2, v * v];
    want.forEach((w, i) => expect(Math.abs(at(l)[i]! - Math.min(w, 1))).toBeLessThan(0.02));
  }
});

test("Discard leaves pixels alone", () => {
  const { out } = run(Fn(() => { Discard(x.greaterThan(0.5)); return vec3(x); })());
  expect(out.colorMask).toEqual(lanes.map((l) => U(l) <= 0.5));
});

test("a vertex stage computes what the fragment reads", () => {
  const wave = varying(attribute("position").y.mul(2), "wave");
  const m = material({ name: "vertex", layout, color: vec3(max(normalWorld.y, 0), wave, positionWorld.x) });
  const made = compileMaterial(m, { trials: 60 });
  const at = (l: number) => [l, l * 0.5, 2, [0.6, 0.8, 0] as const] as const;
  const pack = (a: number, b: number) => ((Math.round(a * 32767) & 65535) | ((Math.round(b * 32767) & 65535) << 16)) >>> 0;
  const vpm = [(l: number) => bits(at(l)[0]), (l: number) => bits(at(l)[1]), () => bits(2), () => pack(0.6, 0.8), () => pack(0, 0)].map((get) => lanes.map(get));
  // World turns x into y; clip scales.
  const matrix: Record<string, number> = { "normal.01": -1, "normal.10": 1, "normal.22": 1, "world.01": -1, "world.10": 1, "world.22": 1, "world.03": 7, "clip.00": 0.5, "clip.11": 0.5, "clip.22": 0.1, "clip.33": 4, viewX: 100, viewY: -200, viewZ: 0.5, viewZ0: 0.5 };
  const word = (key: string) => (key.startsWith("vpm") ? 0 : value(key, (name) => matrix[name] ?? 0));
  // Only what is read is fetched: no texture coordinates here.
  expect(made.vs.arrays).toEqual([[0, 5]]);
  expect(made.cs.arrays).toEqual([[0, 3]]);
  const out = simulate(made.vs.code, { uniforms: made.vs.uniforms.map(word), vpm });
  expect(out.vpm.length).toBe(3 + made.fs.varyings.length);
  for (const l of lanes) {
    const [px, py, pz] = at(l);
    const screen = out.vpm[0]![l]!;
    expect([(screen << 16) >> 16, screen >> 16]).toEqual([Math.trunc((px * 0.5 * 100) / 4), Math.trunc((py * 0.5 * -200) / 4) | 0]);
    expect(float(out.vpm[1]![l]!)).toBeCloseTo((pz * 0.1 * 0.5) / 4 + 0.5, 4);
    made.fs.varyings.forEach((key, i) => {
      const want = { "normalWorld.0": -0.8, "normalWorld.1": 0.6, "normalWorld.2": 0, "wave.0": py * 2, "positionWorld.0": 7 - py }[key]!;
      expect(float(out.vpm[3 + i]![l]!)).toBeCloseTo(want, 3);
    });
  }
});

test("parts of a word pass through a vertex stage as floats", () => {
  const halves: Layout = { words: 3, attributes: { position: { word: 0, format: "i16", size: 3 }, tint: { word: 1, part: 2, format: "u8n", size: 2 }, uv: { word: 2, format: "f16", size: 2 } } };
  const m = material({ name: "halves", layout: halves, color: vec4(uv(), attribute("tint")) });
  const { vs } = compileMaterial(m, { trials: 60 });
  // 1.5 and -0.375 as half floats; 51 and 204 of 255.
  const words = [0, 0 | (51 << 16) | ((204 << 24) >>> 0), 0x3e00 | (0xb600 << 16)].map((w) => w >>> 0);
  const { vpm } = simulate(vs.code, { uniforms: vs.uniforms.map((key) => (key.startsWith("vpm") ? 0 : value(key, (name) => (name === "clip.33" ? 1 : 0)))), vpm: words.map((w) => lanes.map(() => w)) } as any);
  const found = vpm!.map((row: ArrayLike<number>) => float(row[3]!));
  for (const want of [1.5, -0.375, 0.2, 0.8]) expect(found.some((x: number) => Math.abs(x - want) < 1e-3)).toBe(true);
});

test("channels of 8 bits go through one instruction together, where the source says that they fit", () => {
  const texel = (name: string, at: any) => { const map = new THREE.Texture(); map.name = name; return texture(map, at).rgb; };
  const seen = texel("seen", uv()), other = texel("other", uv().yx), own = vec3(x, y, x.mul(y)), much = x.mul(3), shade = y.mul(0.5);
  const mixed = (fit: (n: any) => any) => fit(fit(own).mul(fit(f(1).sub(f(1).sub(other).mul(fit(shade)))))).add(fit(mix(seen, other, fit(much))).mul(fit(shade)));
  const want = (u: number, v: number) => {
    const t = Math.min(1, u * 3), s = v * 0.5, a = [u, v, 64 / 255], b = [v, u, 64 / 255], o = [u, v, u * v];
    return o.map((c, k) => c * (1 - (1 - b[k]!) * s) + (a[k]! + (b[k]! - a[k]!) * t) * s);
  };
  const [packed, plain] = [mixed((n) => n.clamp(0, 1)), mixed((n) => n)].map((color) => run(color));
  for (const l of lanes) want(U(l), V(l)).forEach((w, k) => expect(Math.abs(packed!.at(l)[k]! - Math.min(1, w))).toBeLessThan(0.013));
  console.log(`together ${packed!.made.fs.length} instructions, apart ${plain!.made.fs.length}`);
  expect(packed!.made.fs.length).toBeLessThan(plain!.made.fs.length - 6);
  // Nobody says that this is no more than 1.
  expect(run(own.mul(2).mul(seen)).made.fs.code.some((i: any) => i.mul?.op === "v8muld")).toBe(false);
});
