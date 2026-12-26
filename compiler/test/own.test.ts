// Node materials of an app: lowered apart, written as JSON, put into a program.
import { expect, test } from "bun:test";
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { bits, float } from "../src/isa.ts";
import { compileMaterial } from "../src/material.ts";
import { word as value } from "../src/once.ts";
import { simulate } from "../src/sim.ts";
import { digest, type Layout, material, own } from "../src/tsl.ts";

const { acos, asin, atan, Break, Discard, faceDirection, float: f, Fn, frontFacing, If, instanceIndex, int, Loop, materialColor, mat3, normalLocal, output, positionLocal, positionWorld, property, rotate, tanh, time, triNoise3D, uniform, uniformArray, uv, varying, vec2, vec3, vec4 } = TSL as any;
const lanes = [...Array(16).keys()];
const layout: Layout = { words: 7, attributes: { position: { word: 0, format: "f32", size: 3 }, normal: { word: 3, format: "i16n", size: 3 }, uv: { word: 5, format: "f32", size: 2 } } };
const U = (l: number) => 0.03 + l / 17, V = (l: number) => 0.9 - l / 23;

/** Lowers the material's nodes and compiles the result `name` as a colour. */
function build(set: (m: any) => void, name = "color", object: any = new THREE.Mesh()) {
  const m = new THREE.MeshStandardNodeMaterial();
  set(m);
  const { own: graph, binding } = own(m, object, layout);
  const again = own(m, object, layout);
  // The device finds the program by what it lowers itself.
  expect(digest(again.own)).toBe(digest(graph));
  for (const node of binding.updates) { node.updateReference({ material: m, object }); node.update({ time: 2.5, material: m, object }); }
  const values = new Float32Array(binding.count);
  binding.values(values);
  const carried = JSON.parse(JSON.stringify(graph));
  const size = graph.results[name]!.length;
  const made = compileMaterial(material({ name: "own", layout, own: carried, output: vec4(0.5, 0.25, 0.125, 1), color: property(["float", "vec2", "vec3", "vec4"][size - 1], `node.${name}`) }), { trials: 40 });
  return { made, values, graph };
}
function run(set: (m: any) => void, name = "color", extra: Record<string, number> = {}, rev?: number[]) {
  const { made, values } = build(set, name);
  const word = (key: string) => value(key, (uniform) => (uniform.startsWith("node.") ? values[Number(uniform.slice(5))]! : (extra[uniform] ?? 0)));
  const out = simulate(made.fs.code, {
    uniforms: made.fs.uniforms.map(word),
    varyings: made.fs.varyings.map((key) => ({ vp: lanes.map((l) => (key === "a:uv.0" ? U(l) : V(l)) * 2), c: 0 })),
    w: lanes.map(() => 0.5), z: lanes, threaded: made.fs.threaded, rev,
  });
  return { out, at: (l: number) => [0, 8, 16].map((s) => ((out.color![l]! >>> s) & 255) / 255) };
}
const check = (title: string, color: any, want: (u: number, v: number) => number[], tolerance = 0.012) => test(title, () => {
  const { at } = run((m) => { m.colorNode = color; });
  for (const l of lanes) want(U(l), V(l)).forEach((w, i) => expect(Math.abs(at(l)[i]! - Math.max(0, Math.min(1, w)))).toBeLessThanOrEqual(tolerance));
});
const [x, y] = [uv().x, uv().y];

check("time, uniforms and their updates", vec3(time.mul(0.1), uniform(new THREE.Color(0.2, 0.4, 0.6)).g, uniform(0.7).mul(x)), (u) => [0.25, 0.4, 0.7 * u]);
check("inverse circular functions", vec3(atan(y, x.sub(0.5)).div(4), acos(x.mul(2).sub(1)).div(4), asin(x).div(2)), (u, v) => [Math.atan2(v, u - 0.5) / 4, Math.acos(u * 2 - 1) / 4, Math.asin(Math.min(1, u)) / 2]);
check("tanh and an integer cast", vec3(tanh(x.mul(2)), int(x.mul(4)).toFloat().div(4), f(0)), (u) => [Math.tanh(u * 2), Math.floor(u * 4) / 4, 0]);
check("a matrix of columns", mat3(vec3(1, 0, 0), vec3(0, 0, 1), vec3(0.5, 0, 0)).mul(vec3(x, y, 0.4)), (u, v) => [u + 0.2, 0, v]);
check("uniform matrices from both sides", vec3(uniform(new THREE.Matrix3().set(0, 1, 0, 1, 0, 0, 0, 0, 1)).mul(vec3(x, y, 0)).xy, vec3(x, y, 0).mul(uniform(new THREE.Matrix3().set(0, 0, 0.5, 0, 0, 0, 0, 0, 0))).z), (u, v) => [v, u, u / 2]);
check("rotation", vec3(rotate(vec2(x, y), 0.6), 0), (u, v) => [u * Math.cos(0.6) + v * Math.sin(0.6), v * Math.cos(0.6) - u * Math.sin(0.6)]);
check("a loop over an array", Fn(() => {
  const list = uniformArray([0.1, 0.2, 0.3]), sum = f(0).toVar();
  Loop(3, ({ i }: any) => { sum.addAssign(list.element(i).mul(x)); });
  return vec3(sum);
})(), (u) => [0.6 * u]);
check("Break keeps what the variables had", Fn(() => {
  const sum = f(0).toVar();
  Loop({ start: 0, end: 8 }, () => { If(sum.greaterThan(x), () => { Break(); }); sum.addAssign(0.2); });
  return vec3(sum.mul(0.5));
})(), (u) => { let s = 0; for (let i = 0; i < 8 && !(s > u); i++) s += 0.2; return [s / 2]; });
check("a loop inside a loop, downwards", Fn(() => {
  const sum = f(0).toVar();
  Loop({ start: 3, end: 0, condition: ">" }, { start: 0, end: 2 }, ({ i, j }: any) => { sum.addAssign(i.mul(0.05).add(j.mul(0.01))); });
  return vec3(sum);
})(), () => [0.63]);
const tri = (t: number) => Math.abs(t - Math.floor(t) - 0.5);
check("triNoise3D", vec3(triNoise3D(vec3(x, y, 0.3), 0.5, 1)), (u, v) => {
  let p = [u, v, 0.3], bp = [...p], z = 1.4, rz = 0;
  for (let i = 0; i < 4; i++) {
    const q = bp.map((c) => c * 2), dg = [tri(q[2]! + tri(q[1]!)), tri(q[2]! + tri(q[0]!)), tri(q[1]! + tri(q[0]!))];
    p = p.map((c, k) => (c + dg[k]! + 0.05) * 1.2);
    bp = bp.map((c) => c * 1.8 + 0.14);
    z *= 1.5;
    rz += tri(p[2]! + tri(p[0]! + tri(p[1]!))) / z;
  }
  return [rz];
});

test("a material's own colour and an output node", () => {
  const color = run((m) => { m.color = new THREE.Color(0.5, 0.25, 1); m.colorNode = materialColor.mul(x); });
  const last = run((m) => { m.outputNode = vec4(output.rgb.mul(2), 1); }, "output");
  for (const l of lanes) {
    [0.5, 0.25, 1].forEach((c, i) => expect(Math.abs(color.at(l)[i]! - c * U(l))).toBeLessThan(0.01));
    [1, 0.5, 0.25].forEach((c, i) => expect(Math.abs(last.at(l)[i]! - c)).toBeLessThan(0.01));
  }
});

test("the reverse side", () => {
  const rev = lanes.map((l) => l % 3 & 1);
  const { at } = run((m) => { m.side = THREE.DoubleSide; m.colorNode = vec3(frontFacing.select(0.75, 0.25), faceDirection.mul(0.4).add(0.5), 0); }, "color", { "facing.scale": 2, "facing.offset": -1 }, rev);
  for (const l of lanes) (rev[l] ? [0.75, 0.9] : [0.25, 0.1]).forEach((w, i) => expect(Math.abs(at(l)[i]! - w)).toBeLessThan(0.01));
});

test("Discard inside a colour, and a mask", () => {
  const { out } = run((m) => { m.maskNode = y.greaterThan(0.4); m.colorNode = Fn(() => { Discard(x.greaterThan(0.6)); return vec3(1); })(); });
  expect(out.colorMask).toEqual(lanes.map((l) => U(l) <= 0.6 && V(l) > 0.4));
});

test("vertices move, and a varying has the value from before", () => {
  const height = positionLocal.y.mul(2);
  const { made } = build((m) => { m.positionNode = positionLocal.add(normalLocal.mul(height)); m.colorNode = vec3(varying(height), positionWorld.x, varying(f(instanceIndex))); }, "color", new THREE.InstancedMesh(new THREE.BufferGeometry(), undefined, 2));
  const at = (l: number) => [l, l * 0.5, 2];
  const pack = (a: number, b: number) => ((Math.round(a * 32767) & 65535) | ((Math.round(b * 32767) & 65535) << 16)) >>> 0;
  const vpm = [(l: number) => bits(at(l)[0]!), (l: number) => bits(at(l)[1]!), () => bits(2), () => pack(1, 0), () => pack(0, 0)].map((get) => lanes.map(get));
  // The instance adds 10 to x before the node; the mesh turns x into y.
  const names: Record<string, number> = { "instance.00": 1, "instance.11": 1, "instance.22": 1, "instance.03": 10, "instanceNormal.00": 1, "object.01": -1, "object.10": 1, "object.22": 1, instanceIndex: 7, "objectClip.00": 0.5, "objectClip.11": 1, "objectClip.33": 1, viewX: 100, viewY: 100, viewZ: 0.5, viewZ0: 0.5 };
  const { vpm: out } = simulate(made.vs.code, { uniforms: made.vs.uniforms.map((key) => (key.startsWith("vpm") ? 0 : value(key, (name) => names[name] ?? 0))), vpm });
  for (const l of lanes) {
    const [px, py] = at(l) as [number, number], moved = px + 10 + py * 2;
    expect((out[0]![l]! << 16) >> 16).toBe(Math.trunc(moved * 0.5 * 100));
    made.fs.varyings.forEach((key, i) => expect(float(out[3 + i]![l]!)).toBeCloseTo({ "node0.0": py * 2, "positionWorld.0": -py, "node1.0": 7 }[key]!, 3));
  }
});

test("what is not translated says so", () => {
  expect(() => build((m) => { m.colorNode = (TSL as any).mx_noise_vec3(positionWorld); })).toThrow("TSL");
  expect(() => build((m) => { m.vertexNode = vec4(0); })).toThrow("vertexNode");
});
