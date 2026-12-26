// A material: the vertex and the fragment function over scalars, compiled to
// the three programs the hardware runs. The fragment program decides the order
// of the varyings, so it compiles first.
import { Graph, type Node } from "./hir.ts";
import { encode, type Cond } from "./isa.ts";
import { fragment, vertex } from "./lir.ts";
import { compile, type Compiled, type Options } from "./sched.ts";

export interface VertexResult {
  clip: [Node, Node, Node, Node];
  varyings: Record<string, Node>;
  /** z is `depthA` w + `depthB` for every vertex: a perspective camera. */
  perspective?: boolean;
}
export interface FragmentResult { color?: Node; depth?: boolean; keep?: { test: Node; cond: Cond } }
export interface Material {
  name: string;
  /** 32-bit words of one vertex; the coordinate program fetches the first
   *  `clipWords` of them. */
  attributes: string[];
  clipWords: number;
  vertex(g: Graph): VertexResult;
  fragment(g: Graph): FragmentResult;
}
export interface CompiledMaterial { name: string; attributes: number; clipWords: number; fs: Compiled; vs: Compiled; cs: Compiled }

/** Rows of the shaded vertex: XsYs, Zs, 1/Wc. The viewport's half size is in
 *  sixteenths of a pixel. */
function shaded(g: Graph, [x, y, z, w]: VertexResult["clip"], perspective = false): Node[] {
  const inv = g.sfu("recip", w);
  const xs = g.mul(g.mul(x, g.uniform("viewX")), inv), ys = g.mul(g.mul(y, g.uniform("viewY")), inv);
  // The SFU's reciprocal has an error near 2^-17 of its value. Times z that is
  // centimetres of depth at 40 m; times the small constant it is a hundredth.
  const zs = perspective ? g.add(g.mul(g.uniform("depthB"), inv), g.uniform("depthA")) : g.add(g.mul(g.mul(z, g.uniform("viewZ")), inv), g.uniform("viewZ0"));
  return [g.make("ftoi16", [xs, ys]), zs, inv];
}

export function compileMaterial(m: Material, options: Options = {}): CompiledMaterial {
  const g = new Graph();
  const out = m.fragment(g);
  const program = fragment(g, { color: out.color, depth: out.depth === false ? undefined : g.leaf("z"), keep: out.keep });
  let fs = compile(program, options);
  if (options.threaded === undefined && program.phases > 1) {
    try {
      // A texel is far from its request on a busy frame: 40 cycles and more.
      const threaded = compile(program, { ...options, threaded: true });
      if (threaded.length <= fs.estimate + 16) fs = threaded;
    } catch { /* Too many registers for two threads. */ }
  }
  const stage = (full: boolean): Compiled => {
    const v = new Graph();
    const { clip, varyings, perspective } = m.vertex(v);
    const rows = full
      ? [...shaded(v, clip, perspective), ...fs.varyings.map((key) => varyings[key] ?? fail(`${m.name}: no varying ${key}`))]
      : [...clip, ...shaded(v, clip, perspective)];
    return compile(vertex(v, { rows, attributes: full ? m.attributes : m.attributes.slice(0, m.clipWords) }), { trials: options.trials ?? 200 });
  };
  return { name: m.name, attributes: m.attributes.length, clipWords: m.clipWords, fs, vs: stage(true), cs: stage(false) };
}
function fail(text: string): never { throw new Error(text); }

/** The file the runtime reads: little-endian 32-bit words, strings padded.
 *  A uniform is a pair: kind (0 constant, 1 named value, 2.. texture words)
 *  and the constant or the name's index. */
export function bundle(materials: CompiledMaterial[]): Uint8Array {
  const words: number[] = [];
  const names: string[] = [];
  const name = (key: string) => { let at = names.indexOf(key); if (at < 0) at = names.push(key) - 1; return at; };
  const text = (s: string) => {
    const bytes = [...new TextEncoder().encode(s)];
    words.push(bytes.length);
    for (let n = 0; n < bytes.length; n += 4) words.push(((bytes[n] ?? 0) | ((bytes[n + 1] ?? 0) << 8) | ((bytes[n + 2] ?? 0) << 16) | ((bytes[n + 3] ?? 0) << 24)) >>> 0);
  };
  const program = (c: Compiled, vpm?: { read: number; write: number }) => {
    words.push(c.threaded ? 1 : 0, c.varyings.length, c.uniforms.length, c.code.length);
    for (const key of c.uniforms) {
      const tex = /^tex(\d):(.*)$/.exec(key);
      if (key === "vpm:read") words.push(0, vpm!.read);
      else if (key === "vpm:write") words.push(0, vpm!.write);
      else if (key.startsWith("const:")) words.push(0, Number(key.slice(6)));
      else if (tex) words.push(2 + Number(tex[1]), name(tex[2]!));
      else words.push(1, name(key));
    }
    for (const inst of c.code) words.push(...encode(inst));
  };
  const body: (() => void)[] = materials.map((m) => () => {
    text(m.name);
    words.push(m.attributes, m.clipWords);
    // 32-bit horizontal rows, one apart; the count of rows to read is 4 bits.
    program(m.fs);
    program(m.vs, { read: 0x1a00 | ((m.attributes & 15) << 20), write: 0x1a00 });
    program(m.cs, { read: 0x1a00 | ((m.clipWords & 15) << 20), write: 0x1a00 });
  });
  words.push(0x42344356, 1, materials.length);
  body.forEach((f) => f());
  const programs = words.splice(0);
  words.push(names.length);
  names.forEach(text);
  return new Uint8Array(new Uint32Array([...programs, ...words]).buffer);
}
