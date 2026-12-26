// Three.js TSL to scalar expressions. The input is the live node graph that
// `three/tsl` calls build; no GLSL or WGSL is made on the way. Vectors become
// arrays of scalars, `If` becomes selects and `Fn` runs inline.
//
// The vertex stage computes what the fragment stage reads: an attribute, a
// `varying()` or a built-in like `normalWorld` in a fragment expression turns
// into one varying per component that the compiled program really uses.
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { Graph, type Node, type Sfu } from "./hir.ts";
import type { Cond } from "./isa.ts";
import type { Material } from "./material.ts";

// biome-ignore lint: three's node classes are not typed for this use.
type Any = any;
type Vec = Node[];

/** How a vertex attribute is stored: which word, and how to unpack it. */
export interface Attribute {
  /** 32-bit word of the vertex where it starts. */
  word: number;
  format: "f32" | "f16" | "i16" | "i16n" | "u8n" | "u8";
  /** The first component's part of its word: a half or a byte. */
  part?: number;
  size: number;
  /** Uniforms the stored value is multiplied by, and then added to. */
  scale?: string;
  offset?: string;
}
export interface Layout {
  words: number;
  attributes: Record<string, Attribute>;
}

const BUILTINS = new Map<Any, string>(
  Object.entries({
    positionLocal: TSL.positionLocal, positionGeometry: TSL.positionGeometry, positionWorld: TSL.positionWorld, positionView: TSL.positionView,
    normalLocal: TSL.normalLocal, normalGeometry: TSL.normalGeometry, normalWorld: TSL.normalWorld, normalView: TSL.normalView, cameraPosition: TSL.cameraPosition,
    positionWorldDirection: TSL.positionWorldDirection, screenUV: TSL.screenUV, screenCoordinate: TSL.screenCoordinate, positionViewDirection: TSL.positionViewDirection,
    normalWorldGeometry: TSL.normalWorldGeometry, transformedNormalWorld: (TSL as Any).transformedNormalWorld, tangentLocal: TSL.tangentLocal, frontFacing: TSL.frontFacing,
  }).filter(([, n]) => n).map(([name, n]) => [n, name]),
);
const COMPONENT: Record<string, number> = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3, s: 0, t: 1, p: 2, q: 3 };
/** `cameraPosition` and its kin are proxies; compare the nodes behind them. */
const builtin = (node: Any): string | undefined => {
  for (const [n, name] of BUILTINS) if (n === node || (n.uuid && n.uuid === node.uuid)) return name;
};

interface Varying { key: string; size: number; compute: (t: Tracer) => Vec }

/** What both stages of one material share. */
export class Link {
  readonly varyings = new Map<string, Varying>();
  readonly samplers = new Map<string, THREE.Texture>();
  /** The uniform nodes by the name the runtime sets them under. */
  readonly uniforms = new Map<string, Any>();
  constructor(readonly layout: Layout) {}
  uniform(node: Any): string {
    const name: string = node.name || `u${node.uuid ?? node.id}`;
    this.uniforms.set(name, node);
    return name;
  }
}

export class Tracer {
  /** Values of `toVar()` variables. */
  private vars = new Map<Any, Vec>();
  private memo = new Map<Any, Vec>();
  /** The test of `Discard`: the pixel stays where this value is not negative. */
  keep?: Node;
  private guard?: Node;
  constructor(readonly g: Graph, readonly stage: "vertex" | "fragment", readonly link: Link) {}

  one(n: unknown): Node { return this.trace(n)[0]!; }

  trace(input: unknown): Vec {
    if (typeof input === "number") return [this.g.f(input)];
    if (typeof input === "boolean") return [this.g.f(input ? 1 : 0)];
    const node = input as Any;
    if (!node || typeof node !== "object") throw new Error(`TSL: ${String(input)} is not a node`);
    // Results stay valid until a variable changes, so variables are not kept.
    const known = this.memo.get(node);
    if (known) return known;
    const { value, pure } = this.lower(node);
    if (pure) this.memo.set(node, value);
    return value;
  }

  private lower(node: Any): { value: Vec; pure: boolean } {
    const kind: string = node.constructor?.name ?? "";
    const { g } = this;
    const pure = (value: Vec) => ({ value, pure: true });
    const open = (value: Vec) => ({ value, pure: false });
    const name = builtin(node);
    if (name) return pure(this.builtin(name));

    if (node.isSplitNode) { const from = this.trace(node.node); return open([...node.components].map((c: string) => from[Math.min(COMPONENT[c]!, from.length - 1)]!)); }
    if (node.isConstNode || kind === "ConstNode") return pure(constant(node.value).map((v) => g.f(v)));
    if (!node.isNode) return pure(constant(node).map((v) => g.f(v)));
    if (node.isTextureNode) return pure(this.texture(node));
    if (node.isUniformNode) {
      const key = this.link.uniform(node);
      return pure(constant(node.value).map((_, i, all) => g.uniform(all.length === 1 ? key : `${key}.${"xyzw"[i]}`)));
    }
    if (kind === "AttributeNode" || kind === "VertexColorNode" || kind === "BufferAttributeNode") {
      const key = kind === "VertexColorNode" ? "color" : (node._attributeName ?? node.getAttributeName?.());
      return pure(this.attribute(key));
    }
    // Where in a point the pixel is, 0 to 1 across and down.
    if (kind === "PointUVNode") return pure([g.varying("point.x"), g.varying("point.y")]);
    if (node.isVaryingNode) {
      if (this.stage === "vertex") return open(this.trace(node.node));
      return pure(this.varying(node.name || `v${node.uuid ?? node.id}`, (t) => t.trace(node.node)));
    }
    if (node.isSubBuildNode || kind === "SubBuildNode") return open(this.trace(node.node));
    if (node.isVarNode) {
      const at = this.vars.get(node);
      if (at) return open(at);
      const value = this.trace(node.node);
      this.vars.set(node, value);
      return open(value);
    }
    if (kind === "AssignNode") { this.assign(node.targetNode, this.trace(node.sourceNode)); return open([g.f(0)]); }
    if (kind === "JoinNode") return open(node.nodes.flatMap((n: Any) => this.trace(n)).slice(0, size(node.nodeType) ?? 4));
    if (kind === "ConvertNode") return open(convert(this.trace(node.node), node.convertTo));
    if (node.isOperatorNode) return open(this.operator(node));
    if (node.isMathNode) return open(this.math(node.method, [node.aNode, node.bNode, node.cNode].filter((n) => n !== null && n !== undefined).map((n) => this.trace(n))));
    if (kind === "ConditionalNode") return open(this.conditional(node));
    if (kind === "StackNode") return open(this.stack(node.nodes, node.outputNode));
    if (kind === "BypassNode") { this.trace(node.callNode); return open(this.trace(node.outputNode)); }
    if (node.isShaderCallNodeInternal) return open(this.call(node.shaderNode.jsFunc, node.rawInputs ?? []));
    if (kind === "ExpressionNode" && String(node.snippet).startsWith("discard")) { this.discard(); return open([g.f(0)]); }
    if (node.node) return open(this.trace(node.node));
    throw new Error(`TSL: no translation for ${kind}${node.name ? ` ${node.name}` : ""}`);
  }

  private varying(key: string, compute: (t: Tracer) => Vec): Vec {
    let v = this.link.varyings.get(key);
    if (!v) {
      const size = compute(new Tracer(new Graph(), "vertex", this.link)).length;
      this.link.varyings.set(key, (v = { key, size, compute }));
    }
    return Array.from({ length: v.size }, (_, i) => this.g.varying(`${key}.${i}`));
  }

  private attribute(key: string): Vec {
    if (this.stage === "fragment") return this.varying(`a:${key}`, (t) => t.attribute(key));
    const { g } = this;
    const a = this.link.layout.attributes[key];
    if (!a) throw new Error(`TSL: the geometry has no attribute ${key}`);
    const placed = (value: Node, i: number): Node => {
      const c = "xyzw"[i];
      if (a.scale) value = g.mul(value, g.uniform(`${a.scale}.${c}`));
      return a.offset ? g.add(value, g.uniform(`${a.offset}.${c}`)) : value;
    };
    return Array.from({ length: a.size }, (_, i) => placed(((): Node => {
      const at = (a.part ?? 0) + i;
      const word = (per: number) => g.attribute(`w${a.word + Math.floor(at / per)}`);
      switch (a.format) {
        case "f32": return word(1);
        case "f16": return g.unpack(word(2), at % 2 ? "16b" : "16a");
        case "i16": return g.itof(g.unpack(word(2), at % 2 ? "16b" : "16a"));
        case "i16n": return g.mul(g.itof(g.unpack(word(2), at % 2 ? "16b" : "16a")), g.f(1 / 32767));
        case "u8n": return g.unpack(word(4), `8${"abcd"[at % 4]}`);
        case "u8": return g.itof(g.unpack(word(4), `8${"abcd"[at % 4]}`));
      }
    })(), i));
  }

  private matrix(key: string, rows: number, v: Vec, w: number): Vec {
    const { g } = this;
    return Array.from({ length: rows }, (_, r) => {
      const sum = [0, 1, 2].map((c) => g.mul(v[c]!, g.uniform(`${key}.${r}${c}`))).reduce((a, b) => g.add(a, b));
      return w ? g.add(sum, g.uniform(`${key}.${r}3`)) : sum;
    });
  }
  /** Clip coordinates of a local position. */
  clip(position: Vec): Vec { return this.matrix("clip", 4, position, 1); }

  private builtin(name: string): Vec {
    const { g } = this;
    if (name === "cameraPosition") return ["x", "y", "z"].map((c) => g.uniform(`camera.${c}`));
    if (name === "screenUV" || name === "screenCoordinate") {
      if (this.stage === "vertex") throw new Error("TSL: screen coordinates in the vertex stage");
      // The pixel's integer position plus its centre.
      const pixel = [g.leaf("x"), g.leaf("y")].map((n) => g.add(g.itof(n), g.f(0.5)));
      return name === "screenUV" ? pixel.map((p, i) => g.mul(p, g.uniform(`screen.inv${"XY"[i]}`))) : pixel;
    }
    if (this.stage === "fragment") {
      if (name === "normalWorld" || name === "transformedNormalWorld") return this.normalize(this.varying("normalWorld", (t) => t.builtin("normalWorld")));
      if (name === "positionWorldDirection") return this.normalize(this.varying("positionWorldDirection", (t) => t.builtin("toPixel")));
      return this.varying(name, (t) => t.builtin(name));
    }
    switch (name) {
      case "positionLocal": case "positionGeometry": return this.attribute("position");
      case "positionWorld": return this.matrix("world", 3, this.position(), 1);
      case "positionView": return this.matrix("view", 3, this.position(), 1);
      case "normalLocal": case "normalGeometry": return this.attribute("normal");
      case "normalWorld": case "normalWorldGeometry": case "transformedNormalWorld": return this.matrix("normal", 3, this.attribute("normal"), 0);
      case "toPixel": { const p = this.builtin("positionWorld"), c = this.builtin("cameraPosition"); return p.map((x, i) => g.sub(x, c[i]!)); }
      case "positionWorldDirection": return this.normalize(this.builtin("toPixel"));
      case "tangentLocal": return this.attribute("tangent");
    }
    throw new Error(`TSL: ${name} is not translated`);
  }
  /** The local position after the material's `positionNode`. */
  position(): Vec { return this.moved ?? this.attribute("position"); }
  moved?: Vec;

  private texture(node: Any): Vec {
    const { g } = this;
    if (this.stage === "vertex") throw new Error("TSL: texture reads in the vertex stage");
    const map: THREE.Texture = node.value;
    const key = map.name || `t${map.uuid}`;
    this.link.samplers.set(key, map);
    const at = node.uvNode ? this.trace(node.uvNode) : this.attribute("uv");
    const texel = g.tex(key, at[0]!, at[1]!, node.biasNode ? this.one(node.biasNode) : node.levelNode ? this.one(node.levelNode) : undefined, !!node.levelNode);
    const raw = ["8a", "8b", "8c", "8d"].map((part) => g.unpack(texel, part));
    // How the colours are stored: `sqrt` squares them, one multiply each.
    const encoding = map.userData.encoding ?? (map.colorSpace === THREE.SRGBColorSpace ? "srgb" : "linear");
    if (encoding === "linear") return raw;
    return raw.map((c, i) => {
      if (i === 3) return c;
      if (encoding === "sqrt") return g.mul(c, c);
      // c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878)
      return g.mul(c, g.add(g.mul(c, g.add(g.mul(c, g.f(0.305306011)), g.f(0.682171111))), g.f(0.012522878)));
    });
  }

  private assign(target: Any, value: Vec): void {
    if (target.isSplitNode) {
      const whole = target.node;
      const now = [...this.trace(whole)];
      [...target.components].forEach((c: string, i) => { now[COMPONENT[c]!] = value[Math.min(i, value.length - 1)]!; });
      return this.assign(whole, now);
    }
    if (!target.isVarNode) throw new Error(`TSL: an assignment to ${target.constructor.name}`);
    const old = this.trace(target);
    this.vars.set(target, old.map((_, i) => value[Math.min(i, value.length - 1)]!));
    this.memo.clear();
  }

  private stack(nodes: Any[], output: Any): Vec {
    for (const n of nodes) this.trace(n);
    return output ? this.trace(output) : [this.g.f(0)];
  }
  private call(f: (...inputs: Any[]) => Any, inputs: Any): Vec {
    const stack = (TSL as Any).stack();
    const outer = (TSL as Any).getCurrentStack();
    (TSL as Any).setCurrentStack(stack);
    let result: Any;
    try {
      // Fn passes its arguments as an array or an object of nodes, then the builder.
      const args = Array.isArray(inputs) ? inputs.map(asNode) : inputs;
      result = f.length > 1 && !Array.isArray(inputs) ? f(args, {}) : f(args as never);
    } finally {
      (TSL as Any).setCurrentStack(outer);
    }
    this.stack(stack.nodes, undefined);
    const last = result ?? stack.outputNode;
    return last === undefined || last === null ? [this.g.f(0)] : this.trace(last);
  }

  /** A comparison as the sign or zero of one value. */
  private test(node: Any): { value: Node; cond: Cond } {
    const { g } = this;
    if (node.isOperatorNode) {
      const sides = () => [this.one(node.aNode), this.one(node.bNode)] as const;
      switch (node.op) {
        case "<": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "ns" }; }
        case ">": { const [a, b] = sides(); return { value: g.sub(b, a), cond: "ns" }; }
        case ">=": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "nc" }; }
        case "<=": { const [a, b] = sides(); return { value: g.sub(b, a), cond: "nc" }; }
        case "==": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "zs" }; }
        case "!=": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "zc" }; }
      }
    }
    return { value: this.one(node), cond: "zc" };
  }
  private conditional(node: Any): Vec {
    const { g } = this;
    const { value: test, cond } = this.test(node.condNode);
    const pick = (a: Vec, b: Vec): Vec => Array.from({ length: Math.max(a.length, b.length) }, (_, i) => g.select(test, cond, a[Math.min(i, a.length - 1)]!, b[Math.min(i, b.length - 1)]!));
    const run = (branch: Any): Vec => {
      if (!branch) return [g.f(0)];
      const f = branch.jsFunc ?? branch.shaderNode?.jsFunc;
      return f && !branch.isShaderCallNodeInternal ? this.call(f, []) : this.trace(branch);
    };
    const before = new Map(this.vars), guard = this.guard;
    // One where the branch runs, zero elsewhere.
    const here = g.select(test, cond, g.f(1), g.f(0));
    this.guard = guard ? g.mul(guard, here) : here;
    const a = run(node.ifNode);
    const taken = this.vars;
    this.vars = new Map(before);
    this.memo.clear();
    this.guard = undefined;
    let b: Vec = [g.f(0)];
    if (node.elseNode) {
      const other = g.sub(g.f(1), here);
      this.guard = guard ? g.mul(guard, other) : other;
      b = run(node.elseNode);
    }
    this.guard = guard;
    for (const [key, value] of taken) {
      const other = this.vars.get(key);
      if (!other) { if (!before.has(key)) this.vars.set(key, value); continue; }
      if (value !== other) this.vars.set(key, pick(value, other));
    }
    this.memo.clear();
    return node.elseNode ? pick(a, b) : a;
  }
  private discard(): void {
    const { g } = this;
    // Negative where the guard is one.
    const stays = g.sub(g.f(0.5), this.guard ?? g.f(1));
    this.keep = this.keep ? g.min(this.keep, stays) : stays;
  }

  private zip(f: (...x: Node[]) => Node, ...v: Vec[]): Vec {
    const n = Math.max(...v.map((x) => x.length));
    return Array.from({ length: n }, (_, i) => f(...v.map((x) => x[x.length === 1 ? 0 : i]!)));
  }
  dot(a: Vec, b: Vec): Node { return this.zip((x, y) => this.g.mul(x, y), a, b).reduce((x, y) => this.g.add(x, y)); }
  normalize(a: Vec): Vec { const inv = this.g.sfu("recipsqrt", this.dot(a, a)); return a.map((x) => this.g.mul(x, inv)); }
  sqrt(a: Node): Node { const x = this.g.value(a); return x !== undefined ? this.g.f(Math.sqrt(x)) : this.g.mul(a, this.g.sfu("recipsqrt", this.g.max(a, this.g.f(1e-12)))); }
  /** sin from a parabola and its correction, within 0.001. */
  sin(a: Node, turn = 0): Node {
    const { g } = this;
    // In turns: x in -0.5..0.5 is a - round(a).
    const x = g.sub(g.fract(g.add(g.mul(a, g.f(1 / (2 * Math.PI))), g.f(0.5 + turn))), g.f(0.5));
    const p = g.sub(g.mul(x, g.f(8)), g.mul(g.mul(x, g.abs(x)), g.f(16)));
    return g.add(g.mul(p, g.f(0.775)), g.mul(g.mul(p, g.abs(p)), g.f(0.225)));
  }

  private operator(node: Any): Vec {
    const { g } = this;
    if (["<", ">", "<=", ">=", "==", "!="].includes(node.op)) {
      const { value, cond } = this.test(node);
      return [g.select(value, cond, g.f(1), g.f(0))];
    }
    const a = this.trace(node.aNode), b = this.trace(node.bNode);
    switch (node.op) {
      case "+": return this.zip((x, y) => g.add(x, y), a, b);
      case "-": return this.zip((x, y) => g.sub(x, y), a, b);
      case "*": return this.zip((x, y) => g.mul(x, y), a, b);
      case "/": {
        const inv = b.map((y) => g.sfu("recip", y));
        return this.zip((x, y) => g.mul(x, y), a, inv);
      }
      case "%": return this.zip((x, y) => g.mul(y, g.fract(g.mul(x, g.sfu("recip", y)))), a, b);
      case "&&": return this.zip((x, y) => g.mul(x, y), a, b);
      case "||": return this.zip((x, y) => g.max(x, y), a, b);
    }
    throw new Error(`TSL: operator ${node.op}`);
  }

  private math(method: string, args: Vec[]): Vec {
    const { g } = this;
    const [a, b, c] = args as [Vec, Vec, Vec];
    const each = (f: (x: Node) => Node) => a.map(f);
    const sfu = (op: Sfu) => each((x) => g.sfu(op, x));
    switch (method) {
      case "negate": return each((x) => g.neg(x));
      case "abs": return each((x) => g.abs(x));
      case "floor": return each((x) => g.floor(x));
      case "ceil": return each((x) => g.neg(g.floor(g.neg(x))));
      case "round": return each((x) => g.floor(g.add(x, g.f(0.5))));
      case "fract": return each((x) => g.fract(x));
      case "sign": return each((x) => g.select(x, "ns", g.f(-1), g.select(x, "zs", g.f(0), g.f(1))));
      case "sqrt": return each((x) => this.sqrt(x));
      case "inverseSqrt": case "inversesqrt": return sfu("recipsqrt");
      case "reciprocal": return sfu("recip");
      case "exp2": return sfu("exp");
      case "log2": return sfu("log");
      case "exp": return each((x) => g.sfu("exp", g.mul(x, g.f(Math.LOG2E))));
      case "log": return each((x) => g.mul(g.sfu("log", x), g.f(Math.LN2)));
      case "sin": return each((x) => this.sin(x));
      case "cos": return each((x) => this.sin(x, 0.25));
      case "oneMinus": return each((x) => g.sub(g.f(1), x));
      case "saturate": return each((x) => g.sat(x));
      case "min": return args.reduce((x, y) => this.zip((p, q) => g.min(p, q), x, y));
      case "max": return args.reduce((x, y) => this.zip((p, q) => g.max(p, q), x, y));
      case "clamp": return this.zip((x, lo, hi) => g.min(g.max(x, lo), hi), a, b, c);
      case "step": return this.zip((edge, x) => g.select(g.sub(x, edge), "ns", g.f(0), g.f(1)), a, b);
      case "mix": return this.zip((x, y, t) => g.add(x, g.mul(g.sub(y, x), t)), a, b, c);
      case "smoothstep": return this.zip((lo, hi, x) => {
        const t = g.sat(g.mul(g.sub(x, lo), g.sfu("recip", g.sub(hi, lo))));
        return g.mul(g.mul(t, t), g.sub(g.f(3), g.mul(t, g.f(2))));
      }, a, b, c);
      case "pow": return this.zip((x, y) => this.pow(x, y), a, b);
      case "dot": return [this.dot(a, b)];
      case "cross": return [0, 1, 2].map((i) => g.sub(g.mul(a[(i + 1) % 3]!, b[(i + 2) % 3]!), g.mul(a[(i + 2) % 3]!, b[(i + 1) % 3]!)));
      case "normalize": return this.normalize(a);
      case "length": return [this.sqrt(this.dot(a, a))];
      case "distance": { const d = this.zip((x, y) => g.sub(x, y), a, b); return [this.sqrt(this.dot(d, d))]; }
      case "reflect": { const k = g.mul(this.dot(a, b), g.f(2)); return a.map((x, i) => g.sub(x, g.mul(k, b[i]!))); }
    }
    throw new Error(`TSL: ${method}() is not translated`);
  }
  private pow(x: Node, y: Node): Node {
    const { g } = this;
    const n = g.value(y);
    if (n !== undefined && Number.isInteger(n) && n > 0 && n <= 16) {
      // By squaring, which is exact and needs no SFU.
      let power = x, out: Node | undefined;
      for (let left = n; left; left >>= 1) { if (left & 1) out = out ? g.mul(out, power) : power; if (left > 1) power = g.mul(power, power); }
      return out!;
    }
    if (n === 0.5) return this.sqrt(x);
    return g.sfu("exp", g.mul(g.sfu("log", g.max(x, g.f(1e-10))), y));
  }
}

const asNode = (v: Any) => (v && v.isNode ? v : (TSL as Any).nodeObject(v));
const size = (type?: string | null): number | undefined => (type ? { float: 1, vec2: 2, vec3: 3, vec4: 4, color: 3 }[type] : undefined);
function convert(v: Vec, to: string): Vec {
  const n = size(String(to).split("|")[0]);
  if (!n || n === v.length) return v;
  return v.length === 1 ? Array(n).fill(v[0]) : v.slice(0, n);
}
export function constant(v: Any): number[] {
  if (typeof v === "number") return [v];
  if (typeof v === "boolean") return [v ? 1 : 0];
  if (v?.isColor) return [v.r, v.g, v.b];
  if (v && "x" in v) return ["x", "y", "z", "w"].filter((k) => k in v).map((k) => v[k]);
  if (Array.isArray(v)) return v;
  throw new Error(`TSL: a constant of type ${v?.constructor?.name}`);
}

export interface Nodes {
  name: string;
  layout: Layout;
  /** Local position; the geometry's by default. */
  position?: Any;
  /** Clip coordinates, instead of the camera's transform of the position. */
  clip?: Any;
  /** The camera has perspective: the depth comes from w, which is more exact.
   *  Uniforms `depthA`, `depthB`: z/w scaled to 0..1 is depthA + depthB / w. */
  perspective?: boolean;
  /** The colour written to the frame buffer: vec3, or vec4 with coverage. */
  color: Any;
  depth?: boolean;
  /** How the colour joins the picture: `alpha` as three's NormalBlending, times
   *  its fourth component over the rest; `add` as AdditiveBlending;
   *  `premultiplied` takes the colour as it is. */
  blend?: "alpha" | "add" | "premultiplied";
  /** Samples of a pixel of the target; blended colours need to know. */
  samples?: 1 | 4;
  shape?: Material["shape"];
  /** Pixels across, for points. */
  pointSize?: Any;
}

/** A material whose stages are TSL expressions. */
export function material(m: Nodes): Material & { link: Link } {
  const link = new Link(m.layout);
  return {
    name: m.name,
    link,
    attributes: Array.from({ length: m.layout.words }, (_, n) => `w${n}`),
    shape: m.shape,
    fragment(g) {
      const t = new Tracer(g, "fragment", link);
      const color = t.trace(m.color);
      while (color.length < 3) color.push(color[0]!);
      const rest = { depth: m.depth, keep: t.keep ? { test: t.keep, cond: "nc" as const } : undefined };
      if (!m.blend) return { color: g.pack8([color[0], color[1], color[2], color[3]]), ...rest };
      const alpha = color[3] ?? g.f(1), left = g.sub(g.f(1), alpha);
      const rgb = color.slice(0, 3).map((c) => (m.blend === "premultiplied" ? c : g.mul(m.blend === "alpha" ? g.sat(c) : c, alpha)));
      return { color: g.pack8(rgb), ...rest, blend: { samples: m.samples ?? 4, keep: m.blend === "add" ? undefined : g.pack8([left, left, left, left]) } };
    },
    vertex(g) {
      const t = new Tracer(g, "vertex", link);
      if (m.position) t.moved = t.trace(m.position);
      const clip = (m.clip ? t.trace(m.clip) : t.clip(t.position())) as [Node, Node, Node, Node];
      const varyings: Record<string, Node> = {};
      for (const v of link.varyings.values()) v.compute(t).forEach((n, i) => { varyings[`${v.key}.${i}`] = n; });
      return { clip, varyings, perspective: m.perspective && !m.clip, pointSize: m.pointSize === undefined ? undefined : t.one(m.pointSize) };
    },
  };
}
