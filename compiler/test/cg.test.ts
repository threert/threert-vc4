import { expect, test } from "bun:test";
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { compileCg, compileRsx, type CgStage } from "../src/cg.ts";
import { compileMaterial } from "../src/material.ts";
import { Graph } from "../src/hir.ts";
import { float } from "../src/isa.ts";
import { word } from "../src/once.ts";
import { material, type Layout } from "../src/tsl.ts";
import { materials } from "../../scenes/edinburgh/materials.ts";
import { reckon, run, type Sampler, type Value } from "./cg.ts";

const { attribute, dot, mix, normalize, positionLocal, texture, uniform, uv, varying, vec2, vec3, vec4, Discard, Fn } = TSL as any;
/** Numbers that depend on a name alone, 0 to 1. */
const chance = (text: string) => { let h = 0x811c9dc5; for (const c of text) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193) >>> 0; h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) >>> 0; return ((h ^ (h >>> 13)) >>> 0) / 2 ** 32; };

/** Runs both programs of `m` for one vertex, as if all its triangle were there, beside
 *  the graph they come from. The largest difference of a colour's channel. */
function compare(m: (typeof materials)[number], seed: number, uniforms: (name: string) => number, attributes: (key: string, format: string) => number, halves = false) {
  const made = compileCg(m as any), { layout } = (m as any).link;
  const sample: Sampler = (name, s, t, bias) => [0, 1, 2, 3].map((c) => 0.5 + 0.5 * Math.sin(s * 3 + t * (2 + c) + c + bias * 0.1 + chance(name.replace(/^s_/, "").replace(/\W/g, "_")) * 6));
  const values = (keys: CgStage["f"]): Value => keys.map((key) => (key === undefined ? 0 : float(word(key, uniforms))));
  const biased: Sampler = (name, s, t) => sample(name, s, t, made.samplers.find((x) => `s_${x.name.replace(/\W/g, "_")}` === name)!.bias);
  const stage = (s: CgStage, inputs: Record<string, Value>) => run(s.source, { ...inputs, f: values(s.f), h: values(s.h) }, biased, halves);
  const v = stage(made.vertex, Object.fromEntries(made.attributes.map((a) => [`a_${a.name}`, Array.from({ length: a.size }, (_, k) => attributes(`${a.name}.${k}`, a.format))])));
  const pixel = [240.5 + seed, 135.5, 0, 1], f = stage(made.fragment, { ...Object.fromEntries(made.slots.map((_, n) => [`v${n}`, v.out[`v${n}`]!])), pixel });
  // The graph itself.
  const g = new Graph(true), out = m.fragment(g), w = new Graph(true), first = m.vertex(w), memo = new Map(), pixels = new Map(), texels = new Map();
  const corner = (n: any): number => (n.op === "uniform" ? uniforms(n.key) : attributes(n.key, layout.attributes[n.key.split(".")[0]].format));
  const inside = (n: any): number => (n.op === "uniform" ? uniforms(n.key) : n.op === "varying" ? reckon(first.varyings[n.key]!, corner, sample, memo) : pixel["xy".indexOf(n.op)]!);
  const want = [0, 1, 2].map((c) => reckon(out.color!.args[out.color!.part === "*" ? 0 : c]!, inside, sample, pixels, texels));
  const clip = first.clip.map((n) => reckon(n, corner, sample, memo));
  const shown = (x: number) => Math.min(1, Math.max(0, x));
  return { made, colour: Math.max(...want.map((x, c) => Math.abs(shown(x) - shown(f.result![c]!)))), clip: Math.max(...clip.map((x, c) => Math.abs(x - v.out.clip![c]!) / Math.max(1, Math.abs(x)))), result: f.result!, want, discarded: f.discarded };
}
const vertex = (seed: number) => (key: string, format: string) => { const x = chance(`${key}/${seed}`); return format === "i16" ? Math.round((x - 0.5) * 9000) : format === "i16n" ? x * 1.6 - 0.8 : format === "f32" || format === "f16" ? x * 4 - 2 : Math.round(x * 255) / 255; };
/** Something like what the walk has: metres, light of about one. */
const scene = (seed: number) => (name: string): number => {
  const x = chance(`${name}/${seed}`), known: Record<string, number> = { unit: 0.001, fog: 0.00001 + x * 0.0001, "screen.invX": 1 / 960, "screen.invY": 1 / 544, basinOrigin: x * 100, wet: x, mapScale: 1 / 21, headTurn: x * 0.4, spread: x, keep: 1, shade: x, glowing: 1, beams: Math.round(x), brakes: x };
  const base = name.split(".")[0]!;
  if (known[base] ?? known[name]) return (known[base] ?? known[name])!;
  if (base === "weight") return x / 8192 / 2;
  if (base === "clip" || base === "frame") return x * 2 - 1;
  if (base === "offset") return x * 40 - 20;
  if (base === "sunDirection" || base === "keyFrom") return 0.577;
  if (/ripple|lowered|turn|lean|spot|roll|steer/.test(base)) return x * 0.2 - 0.1;
  if (base === "eyeAt" || base === "keyAt") return name.endsWith("w") ? Math.round(x) : x * 8 - 2;
  return 0.05 + x;
};

test("every material of the street gives in Cg what its graph gives", () => {
  let worst = 0;
  for (const m of materials) for (let seed = 0; seed < 6; seed++) {
    const { colour, clip, result, want } = compare(m, seed, scene(seed), vertex(seed));
    if (!(colour < 2e-3)) throw new Error(`${m.name}: ${result}, not ${want}`);
    expect(clip).toBeLessThan(1e-5);
    worst = Math.max(worst, colour);
  }
  expect(worst).toBeLessThan(2e-3);
});
test("half precision costs no more than two steps of the screen", () => {
  const off: string[] = [];
  for (const m of materials) for (let seed = 0; seed < 6; seed++) {
    const { colour, result, want } = compare(m, seed, scene(seed), vertex(seed), true);
    if (!(colour < 2.5 / 255)) off.push(`${m.name}: ${result}, not ${want}`);
  }
  expect(off).toEqual([]);
});

const layout: Layout = { words: 6, attributes: { position: { word: 0, format: "f32", size: 3 }, normal: { word: 3, format: "i16n", size: 3 }, uv: { word: 4, part: 1, format: "i16n", size: 2 } } };
const own = (color: any, more = {}) => compileCg(material({ name: "own", layout, color, ...more }));
const picture = (name: string) => { const t = new THREE.Texture(); t.name = name; return t; };
test("vectors come together again", () => {
  const n = normalize(varying(attribute("normal"), "n"));
  const { fragment, vertex } = own(mix(uniform(new THREE.Vector3()).setName("a"), uniform(new THREE.Vector3()).setName("b"), dot(n, uniform(new THREE.Vector3()).setName("up")).saturate()));
  // A dot product, a root, a scaling, a dot product, a clamp, a product and a sum.
  expect(fragment.source.match(/ = /g)!.length).toBe(7);
  expect(fragment.source.match(/dot\(/g)!.length).toBe(2);
  // Four columns.
  expect(vertex.source.match(/ = /g)!.length).toBe(8);
});
test("texture coordinates come from the vertex program", () => {
  const at = varying(attribute("uv"), "at"), scale = uniform(new THREE.Vector2()).setName("scale");
  const made = own(texture(picture("map"), at.mul(scale).add(0.5)).bias(2).rgb);
  expect(made.fragment.source).toContain("tex2D(s_map, v0.xy)");
  expect(made.samplers).toEqual([{ name: "map", bias: 2 }]);
  expect(made.fragment.f.length + made.fragment.h.length).toBe(0);
  // One that depends on a texel stays.
  const other = own(texture(picture("a"), at.add(texture(picture("b"), at).xy)).rgb);
  expect(other.fragment.source).toContain("tex2D(s_a, t");
});
test("attributes, blending and Discard", () => {
  const made = own(vec4(vec3(uv(), attribute("normal").z), 0.25), { blend: "alpha" });
  expect(made.attributes).toEqual([{ name: "position", stream: 0, offset: 0, format: "f32", size: 3 }, { name: "normal", stream: 0, offset: 12, format: "i16n", size: 3 }, { name: "uv", stream: 0, offset: 18, format: "i16n", size: 2 }]);
  expect([made.blend, made.strides]).toEqual(["premultiplied", [24]]);
  expect(own(vec3(1), { blend: "add" }).blend).toBe("add");
  expect(own(Fn(() => { Discard(uv().x.greaterThan(0.5)); return vec3(uv(), 0); })()).fragment.source).toMatch(/if \(t\d+ < 0.0\) discard;/);
});
void vec2;
test("the PS3 gets the same material with names of its own", () => {
  const unit = uniform(0).setName("unit"), offset = uniform(new THREE.Vector3()).setName("offset"), fromEye = positionLocal.mul(unit).add(offset);
  const far = varying(dot(fromEye, fromEye).mul(uniform(0).setName("fog")).exp2(), "far"), up = varying(attribute("normal"), "up");
  const light = uniform(new THREE.Vector3()).setName("sky").mul(up.y), small: Layout = { words: 3, attributes: { position: { word: 0, format: "i16", size: 3 }, normal: { word: 2, format: "u8n", size: 3 } } };
  const made = compileRsx(material({ name: "own", layout: small, color: light.mul(texture(picture("map"), up.xy).rgb).mul(far) }));
  expect(made.attributes).toEqual([{ name: "position", register: 0, key: 0, offset: 0, format: "i16", size: 3 }, { name: "normal", register: 1, key: 0, offset: 8, format: "u8n", size: 3 }]);
  expect([made.posed, made.stride, made.samplers, made.params.sort()]).toEqual([0, 12, { map: 0 }, ["fog", "sky"]]);
  expect(made.vertex).toContain("clip = project(part_position(a_position.xyz));");
  expect(made.vertex).toMatch(/a_position.xyz \* o\[0\].wwww.x;\n.* t0 \+ offset.xyz;/);
  expect(made.fragment).toContain("uniform sampler2D s_map : TEXUNIT0");
  // It says the same as the Vita's: the runtime of that one fills `f`, the app of this one p_NAME.
  const inputs = { v0: [0.2, 0.7, 0.1], v1: [0.5] }, sky = [0.3, 0.6, 0.9];
  const colour = run(made.fragment.replace(/^uniform.*\n/gm, ""), { ...inputs, p_sky: [...sky, 0] }, () => [0.5, 0.25, 1, 1], false).result!;
  colour.slice(0, 3).forEach((c, n) => expect(c).toBeCloseTo(sky[n]! * 0.7 * [0.5, 0.25, 1][n]! * 0.5, 5));
});
test("a node's material goes by the node's own axes", () => {
  const unit = uniform(0).setName("unit"), offset = uniform(new THREE.Vector3()).setName("offset"), fromEye = positionLocal.mul(unit).add(offset);
  const lit = uniform(new THREE.Vector4()).setName("node0"), open = uniform(new THREE.Vector4()).setName("node3");
  const small: Layout = { words: 3, attributes: { position: { word: 0, format: "i16", size: 3 }, normal: { word: 2, format: "u8n", size: 3 } } };
  const m = material({ name: "own", layout: small, color: vec3(varying(dot(attribute("normal"), lit.xyz).add(lit.w), "l")).mul(open.w).add(varying(dot(fromEye, fromEye), "far")) });
  const made = compileRsx(m, "node"), still = compileRsx(m);
  // The matrix moves the vertex, and where the eye is comes back through it: no program for the light has to know.
  expect(made.vertex).toContain("clip = project(node_point(part_position(a_position.xyz)));");
  expect(made.vertex).toContain("float3 offset = O_CENTER - node_own(e_eye.xyz);");
  // The four values follow a node's three rows and its fade, and are no parameters of the app's.
  expect(made.vertex).toContain("o[4]");
  expect(made.params).toEqual([]);
  // The renderer gives them to the vertex program alone, so that one hands on what a pixel reads of them.
  expect(made.vertex).toContain("o[7].w");
  expect(made.fragment).not.toMatch(/\bo\[|p_node/);
  expect(still.params.sort()).toEqual(["node0", "node3"]);
  expect(still.vertex).not.toContain("node_");
});
test("a material moves its vertices, and the renderer places them", () => {
  const small: Layout = { words: 3, attributes: { position: { word: 0, format: "i16", size: 3 }, streak: { word: 2, format: "u8n", size: 4 } } };
  const m = material({ name: "own", layout: small, position: positionLocal.add(vec3(0, attribute("streak").x, 0)), color: vec3(1) });
  const made = compileRsx(m, "node"), at = made.vertex.indexOf("float3 moved = ");
  expect(at).toBeGreaterThan(0);
  expect(made.vertex.indexOf("clip = project(node_point(part_position(moved)));")).toBeGreaterThan(at);
  expect(compileRsx(m).vertex).toContain("clip = project(part_position(moved));");
});
test("what bends has a stream for each pose on the PS3, and a node says how much of them", () => {
  const poses = uniform(new THREE.Vector4()).setName("poses"), posed: Layout = { words: 7, streams: [0, 3, 6], attributes: { position: { word: 0, format: "i16", size: 3 }, facing: { word: 2, format: "u8n", size: 4 }, position1: { word: 3, format: "i16", size: 3 }, facing1: { word: 5, format: "u8n", size: 4 }, own: { word: 6, format: "u8n", size: 4 } } };
  const bends = (layout: Layout) => material({ name: "own", layout, position: positionLocal.mul(poses.x).add(attribute("position1").mul(poses.y)), color: varying(attribute("facing").xyz.mul(poses.x).add(attribute("facing1").xyz.mul(poses.y)).mul(attribute("own").xyz), "c") });
  const made = compileRsx(bends(posed), "node");
  expect(made.attributes.map(({ name, register, key, offset }) => [name, register, key, offset])).toEqual([["position", 0, 1, 0], ["facing", 1, 1, 8], ["position1", 2, 2, 0], ["facing1", 3, 2, 8], ["own", 4, 0, 0]]);
  expect([made.posed, made.stride, made.params]).toEqual([12, 4, []]);
  expect(made.vertex).toContain("o[8].x");
  // What reads less of the same vertices finds it at the same numbers.
  const flat = compileRsx(material({ name: "own", layout: posed, position: positionLocal.mul(poses.x).add(attribute("position1").mul(poses.y)), color: vec3(1) }), "shadow");
  expect(flat.attributes.map(({ name, register }) => [name, register])).toEqual([["position", 0], ["position1", 2]]);
  expect(flat.vertex).toMatch(/a_position1 : ATTR2,/);
  expect(flat.vertex).toContain("float3 offset = O_CENTER + float3(0, o[9].x, 0);");
  // Of a part there is one shape, and poses are all alike.
  expect(() => compileRsx(bends(posed))).toThrow(/poses/);
  expect(() => compileRsx(bends({ ...posed, words: 8, streams: [0, 3, 7], attributes: { ...posed.attributes, own: { word: 7, format: "u8n", size: 4 } } }), "node")).toThrow(/alike/);
});
test("the picture of a mirror on the PS3", () => {
  const small: Layout = { words: 2, attributes: { position: { word: 0, format: "i16", size: 3 } } };
  const lowered = uniform(new THREE.Vector2()).setName("lowered"), screen = vec2(uniform(0).setName("screen.invX"), uniform(0).setName("screen.invY"));
  const shows = material({ name: "own", layout: small, color: texture(picture("map"), lowered).rgb.add(texture(picture("mirror"), screen.add(lowered)).rgb) }), made = compileRsx(shows);
  // The renderer brings the picture, in a unit of its own, and says which way is down in it.
  expect(made.samplers).toEqual({ map: 0 });
  expect(made.params).toEqual([]);
  expect(made.fragment).toContain("uniform sampler2D s_map : TEXUNIT0");
  expect(made.fragment).toContain("uniform sampler2D s_mirror : TEXUNIT9");
  expect(made.fragment).toContain("e_screen.zw");
  // What draws into it leaves out all that is below the plane; the sky is never below.
  const plain = material({ name: "own", layout: small, color: vec3(1) });
  expect(compileRsx(plain).vertex).not.toContain("CLP0");
  for (const [place, above] of [["part", "over_mirror(part_position(a_position.xyz))"], ["node", "over_mirror(node_point(part_position(a_position.xyz)))"], ["sky", "1"]] as const) {
    const { vertex } = compileRsx(plain, place, true);
    expect(vertex).toContain('#include "mirror.cg"');
    expect(vertex).toContain("out float above : CLP0");
    expect(vertex).toContain(`above = ${above};`);
  }
});
test("what the sun sees on the PS3, as a picture of depths", () => {
  const small: Layout = { words: 2, attributes: { position: { word: 0, format: "i16", size: 3 } } };
  const way = positionLocal.mul(uniform(0).setName("unit")).add(uniform(new THREE.Vector3()).setName("offset")), row = (n: number) => { const v = uniform(new THREE.Vector4()).setName(`cast${n}`) as any; return dot(way, v.xyz).add(v.w); };
  const at = varying(vec3(row(0), row(1), row(2)), "cast"), sees = material({ name: "own", layout: small, color: vec3((texture(picture("sunlit"), at.xy) as any).compare(at.z)) });
  const part = compileRsx(sees), node = compileRsx(sees, "node");
  // The renderer brings it and the rows that lead into it, along a node's own axes too.
  expect([part.samplers, part.params, node.params]).toEqual([{}, [], []]);
  expect(part.fragment).toContain("uniform sampler2D s_sunlit : TEXUNIT8");
  expect(part.fragment).toMatch(/tex2D\(s_sunlit, float3\(v\d\.xy, v\d\.\w\)\)/);
  expect(part.vertex).toContain("uniform float4 e_cast[5];");
  // An instruction reads one of its constants: each row is a dot product, and is not brought together from three.
  for (const k of [0, 1, 2]) { expect(part.vertex).toMatch(new RegExp(`dot\\(.*, e_cast\\[${k}\\]\\.xyzw\\)`)); expect(node.vertex).toMatch(new RegExp(`dot\\(.*, o\\[${10 + k}\\]\\.xyzw\\)`)); }
  // The others have no such pictures.
  expect(() => compileMaterial(sees)).toThrow(/depth/);
});
test("two textures share an interpolator on the PS3 where there is no other room", () => {
  const small: Layout = { words: 4, attributes: { position: { word: 0, format: "i16", size: 3 }, uv: { word: 2, format: "i16", size: 2 }, tint: { word: 3, format: "u8n", size: 4 } } };
  const one = (k: number) => texture(picture(`map${k}`), varying((attribute("uv") as any).mul(1 + k), `at${k}`)).rgb, full = (k: number) => varying((attribute("tint") as any).mul(k + 1), `t${k}`) as any;
  const many = (n: number) => { let sum: any = one(0).add(one(1)); for (let k = 0; k < n; k++) sum = sum.add(full(k).xyz.mul(full(k).w)); return material({ name: "own", layout: small, color: sum }); };
  const slots = (n: number) => compileRsx(many(n)).fragment.match(/\bv\d+ : TEXCOORD/g)!.length;
  expect([slots(5), slots(6), slots(7)]).toEqual([7, 8, 8]);
  expect(() => compileRsx(many(8))).toThrow(/interpolators/);
  // Something else that is short goes there as well, in the texture's precision.
  const beside = compileRsx(material({ name: "own", layout: small, color: [...Array(7).keys()].reduce((sum: any, k) => sum.add(full(k).xyz.mul(full(k).w)), one(0)).add(vec3(varying((attribute("tint") as any).zw, "more").x)) }));
  expect(beside.fragment).toMatch(/tex2D\(s_map0, v\d+\.xy\)/);
  expect(beside.fragment.match(/ v\d+ : TEXCOORD/g)).toHaveLength(8);
});
test("a still part has four values of its own on the PS3", () => {
  const small: Layout = { words: 2, attributes: { position: { word: 0, format: "i16", size: 3 } } }, part = uniform(new THREE.Vector4()).setName("part") as any;
  const made = compileRsx(material({ name: "own", layout: small, color: varying(part.xyz.mul(part.w), "seen") }));
  expect(made.params).toEqual([]);
  expect(made.vertex).toMatch(/o\[4\]\.xyz \* o\[4\]\.w/);
});
