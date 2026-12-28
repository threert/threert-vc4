// A material: the vertex and the fragment function over scalars, compiled to
// the three programs the hardware runs. The fragment program decides the order
// of the varyings, so it compiles first.
import { Graph, hoist, type Node } from "./hir.ts";
import { encode, type Cond } from "./isa.ts";
import { fragment, vertex } from "./lir.ts";
import { type Argument, Steps } from "./once.ts";
import { compile, type Compiled, type Options } from "./sched.ts";

export interface VertexResult {
  clip: [Node, Node, Node, Node];
  varyings: Record<string, Node>;
  /** z is `depthA` w + `depthB` for every vertex: a perspective camera. */
  perspective?: boolean;
  /** Pixels across, for a material of points. */
  pointSize?: Node;
  /** Its place in local units, for a material that moves it. */
  position?: Node[];
}
export interface FragmentResult {
  color?: Node;
  depth?: boolean;
  keep?: { test: Node; cond: Cond };
  /** Adds the colour to the tile's times `keep`; `samples` is 4 for a
   *  multisampled target. */
  blend?: { keep?: Node; samples: 1 | 4 };
}
export interface Material {
  name: string;
  /** The words of one vertex. Each vertex program fetches those it reads. */
  attributes: string[];
  /** The first word of each buffer the words come from; one buffer has all when
   *  this is left out. */
  streams?: number[];
  /** What it draws. The rasteriser puts varyings of its own before a line's
   *  (one) and a point's (two): `line.x`, `point.x`, `point.y`. */
  shape?: "triangles" | "lines" | "points";
  vertex(g: Graph): VertexResult;
  fragment(g: Graph): FragmentResult;
}
/** Runs of vertex words: the first one and how many. */
export type Arrays = [first: number, count: number][];
export interface CompiledMaterial { name: string; sized: boolean; streams: number[]; fs: Compiled; vs: Compiled & { arrays: Arrays }; cs: Compiled & { arrays: Arrays } }
export const OWN: Record<string, string[]> = { triangles: [], lines: ["line.x"], points: ["point.x", "point.y"] };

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
  const own = OWN[m.shape ?? "triangles"]!;
  const program = fragment(g, { color: out.color, depth: out.depth === false ? undefined : g.leaf("z"), keep: out.keep, blend: out.blend, own });
  let fs = compile(program, options);
  if (options.threaded === undefined && program.phases > 1) {
    try {
      // A texel is far from its request on a busy frame: 40 cycles and more.
      const threaded = compile(program, { ...options, threaded: true });
      if (threaded.length <= fs.estimate + 16) fs = threaded;
    } catch { /* Too many registers for two threads. */ }
  }
  fs = { ...fs, varyings: fs.varyings.slice(own.length) };
  let sized = false;
  // The shader record holds eight arrays for both programs, which may share one.
  const LIMIT = 7;
  const stage = (full: boolean, others: Arrays = []): Compiled & { arrays: Arrays } => {
    const v = new Graph();
    const { clip, varyings, perspective, pointSize } = m.vertex(v);
    sized = !!pointSize;
    const position = [...shaded(v, clip, perspective), ...(pointSize ? [pointSize] : [])];
    const rows = hoist(v, full ? [...position, ...fs.varyings.map((key) => varyings[key] ?? fail(`${m.name}: no varying ${key}`))] : [...clip, ...position]);
    const read = new Set<Node>();
    const walk = (n: Node) => { if (!read.has(n)) { read.add(n); n.args.forEach(walk); } };
    rows.forEach(walk);
    const used = [...read].filter((n) => n.op === "attribute").map((n) => m.attributes.indexOf(n.key!)).sort((a, b) => a - b);
    if (!used.length) used.push(0);
    let arrays: Arrays = [];
    for (const word of used) {
      const last = arrays.at(-1);
      if (last && last[0] + last[1] === word && !m.streams?.includes(word)) last[1]++;
      else arrays.push([word, 1]);
    }
    if (arrays.length + others.length > LIMIT) arrays = others.filter(([first, count]) => used.some((w) => w >= first && w < first + count));
    const fetched = arrays.flatMap(([first, count]) => Array.from({ length: count }, (_, n) => m.attributes[first + n]!));
    return { ...compile(vertex(v, { rows, attributes: fetched }), { trials: options.trials ?? 200 }), arrays };
  };
  const vs = stage(true);
  return { name: m.name, fs, vs, cs: stage(false, vs.arrays), sized, streams: m.streams ?? [0] };
}
function fail(text: string): never { throw new Error(text); }

/** The file the runtime reads: little-endian 32-bit words, strings padded.
 *  A uniform is a pair: kind (0 constant, 1 named value, 2.. texture words,
 *  5 the result of a step) and the constant, the name's index or the step's. */
export function bundle(materials: CompiledMaterial[]): Uint8Array {
  const words: number[] = [];
  const names: string[] = [];
  const name = (key: string) => { let at = names.indexOf(key); if (at < 0) at = names.push(key) - 1; return at; };
  const text = (s: string) => {
    const bytes = [...new TextEncoder().encode(s)];
    words.push(bytes.length);
    for (let n = 0; n < bytes.length; n += 4) words.push(((bytes[n] ?? 0) | ((bytes[n + 1] ?? 0) << 8) | ((bytes[n + 2] ?? 0) << 16) | ((bytes[n + 3] ?? 0) << 24)) >>> 0);
  };
  const program = (c: Compiled & { arrays?: Arrays }) => {
    // 32-bit horizontal rows, one apart; the count of rows to read is 4 bits.
    const rows = (c.arrays ?? []).reduce((n, [, count]) => n + count, 0);
    const vpm = { read: 0x1a00 | ((rows & 15) << 20), write: 0x1a00 };
    const steps = new Steps(), argument = (a: Argument): [number, number] => ("word" in a ? [0, a.word] : "name" in a ? [1, name(a.name)] : [5, a.step]);
    words.push(c.threaded ? 1 : 0, c.varyings.length, c.uniforms.length, c.code.length);
    for (const key of c.uniforms) {
      const tex = /^tex(\d):(.*)$/.exec(key);
      if (key === "vpm:read") words.push(0, vpm.read);
      else if (key === "vpm:write") words.push(0, vpm.write);
      else if (key.startsWith("=")) words.push(...argument(steps.add(key.slice(1))));
      else if (key.startsWith("const:")) words.push(0, Number(key.slice(6)));
      else if (tex) words.push(2 + Number(tex[1]), name(tex[2]!));
      else words.push(1, name(key));
    }
    words.push(steps.list.length);
    for (const { op, args } of steps.list) words.push(op, args.length, ...args.flatMap(argument));
    words.push(c.arrays?.length ?? 0, ...(c.arrays ?? []).flat());
    for (const inst of c.code) words.push(...encode(inst));
  };
  const body: (() => void)[] = materials.map((m) => () => {
    text(m.name);
    words.push(m.sized ? 1 : 0, m.streams.length, ...m.streams);
    [m.fs, m.vs, m.cs].forEach(program);
  });
  words.push(0x42344356, 3, materials.length);
  body.forEach((f) => f());
  const programs = words.splice(0);
  words.push(names.length);
  names.forEach(text);
  return new Uint8Array(new Uint32Array([...programs, ...words]).buffer);
}
