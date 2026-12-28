// The scalar expression graph a shader is before scheduling. Every node is one
// 32-bit value per pixel; vectors are arrays of nodes. Equal nodes are one node.
import { ADD_OPS, bits, float, MUL_OPS, type Cond } from "./isa.ts";

export type Leaf = "const" | "uniform" | "varying" | "flat" | "attribute" | "w" | "z" | "x" | "y" | "rev";
export type Sfu = "recip" | "recipsqrt" | "exp" | "log";
export interface Node {
  id: number;
  op: string;
  args: Node[];
  /** const: the 32-bit word. */
  word?: number;
  /** uniform, varying, attribute: the name; tex: the sampler. */
  key?: string;
  /** unpack: which part. */
  part?: string;
  cond?: Cond;
}

export class Graph {
  readonly nodes: Node[] = [];
  private seen = new Map<string, Node>();
  /** `native` is for hardware that unpacks vertices, rounds, and knows a pixel's
   *  centre: attributes are `name.component`, x and y are the centre's. */
  constructor(readonly native = false) {}
  /** Values that were vectors where the graph came from. */
  readonly vectors: Node[][] = [];

  make(op: string, args: Node[], rest: Partial<Node> = {}): Node {
    const key = `${op}|${args.map((a) => a.id).join(",")}|${rest.word ?? ""}|${rest.key ?? ""}|${rest.part ?? ""}|${rest.cond ?? ""}`;
    const found = this.seen.get(key);
    if (found) return found;
    const node: Node = { id: this.nodes.length, op, args, ...rest };
    this.nodes.push(node);
    this.seen.set(key, node);
    return node;
  }
  word(word: number): Node { return this.make("const", [], { word: word >>> 0 }); }
  f(value: number): Node { return this.word(bits(value)); }
  uniform(key: string): Node { return this.make("uniform", [], { key }); }
  varying(key: string): Node { return this.make("varying", [], { key }); }
  flat(key: string): Node { return this.make("flat", [], { key }); }
  attribute(key: string): Node { return this.make("attribute", [], { key }); }
  leaf(op: "w" | "z" | "x" | "y" | "rev"): Node { return this.make(op, []); }

  value(n: Node): number | undefined { return n.op === "const" ? float(n.word!) : undefined; }

  add(a: Node, b: Node): Node {
    const [x, y] = [this.value(a), this.value(b)];
    if (x !== undefined && y !== undefined) return this.f(x + y);
    if (x === 0) return b;
    if (y === 0) return a;
    if (b.op === "fsub" && this.value(b.args[0]!) === 0) return this.sub(a, b.args[1]!);
    if (a.op === "fsub" && this.value(a.args[0]!) === 0) return this.sub(b, a.args[1]!);
    return a.id <= b.id ? this.make("fadd", [a, b]) : this.make("fadd", [b, a]);
  }
  sub(a: Node, b: Node): Node {
    const [x, y] = [this.value(a), this.value(b)];
    if (x !== undefined && y !== undefined) return this.f(x - y);
    if (y === 0) return a;
    if (a === b) return this.f(0);
    if (b.op === "fsub" && this.value(b.args[0]!) === 0) return this.add(a, b.args[1]!);
    return this.make("fsub", [a, b]);
  }
  neg(a: Node): Node { return this.sub(this.f(0), a); }
  mul(a: Node, b: Node): Node {
    const [x, y] = [this.value(a), this.value(b)];
    if (x !== undefined && y !== undefined) return this.f(x * y);
    if (x === 0 || y === 0) return this.f(0);
    if (x === 1) return b;
    if (y === 1) return a;
    // Constants collect: (a * c1) * c2.
    if (y !== undefined && a.op === "fmul") { const c = this.value(a.args[1]!); if (c !== undefined) return this.mul(a.args[0]!, this.f(c * y)); }
    if (x !== undefined) return this.mul(b, a);
    return y !== undefined || a.id <= b.id ? this.make("fmul", [a, b]) : this.make("fmul", [b, a]);
  }
  min(a: Node, b: Node): Node { return this.fold2("fmin", a, b, Math.min); }
  max(a: Node, b: Node): Node { return this.fold2("fmax", a, b, Math.max); }
  private fold2(op: string, a: Node, b: Node, f: (x: number, y: number) => number): Node {
    const [x, y] = [this.value(a), this.value(b)];
    if (x !== undefined && y !== undefined) return this.f(f(x, y));
    if (a === b) return a;
    return this.make(op, [a, b]);
  }
  abs(a: Node): Node { const x = this.value(a); return x !== undefined ? this.f(Math.abs(x)) : this.make("fmaxabs", [a, a]); }
  sat(a: Node): Node { return this.min(this.max(a, this.f(0)), this.f(1)); }
  sfu(op: Sfu, a: Node): Node {
    const x = this.value(a);
    if (x !== undefined) return this.f({ recip: 1 / x, recipsqrt: 1 / Math.sqrt(x), exp: 2 ** x, log: Math.log2(x) }[op]);
    return this.make(op, [a]);
  }
  /** `cond(flags) ? a : b`; the flags come from `test`, an ADD result. */
  select(test: Node, cond: Cond, a: Node, b: Node): Node {
    const t = this.value(test);
    if (t !== undefined) return { ns: t < 0, nc: t >= 0, zs: t === 0, zc: t !== 0 }[cond as "ns"] ? a : b;
    return a === b ? a : this.make("select", [test, a, b], { cond });
  }
  itof(a: Node): Node { return this.make("itof", [a]); }
  ftoi(a: Node): Node { return this.make("ftoi", [a]); }
  floor(a: Node): Node {
    const x = this.value(a);
    if (x !== undefined) return this.f(Math.floor(x));
    if (this.native) return this.make("floor", [a]);
    const t = this.itof(this.ftoi(a));
    return this.select(this.sub(a, t), "ns", this.sub(t, this.f(1)), t);
  }
  fract(a: Node): Node {
    const x = this.value(a);
    if (x !== undefined) return this.f(x - Math.floor(x));
    if (this.native) return this.make("fract", [a]);
    const d = this.sub(a, this.itof(this.ftoi(a)));
    return this.select(d, "ns", this.add(d, this.f(1)), d);
  }
  /** A texel, raw: rgba8888 with red in the low byte. `args` are s, t and an
   *  optional level bias, or the level itself if `fixed`. */
  tex(sampler: string, s: Node, t: Node, bias?: Node, fixed = false): Node { return this.make("tex", bias ? [s, t, bias] : [s, t], { key: sampler, part: fixed ? "level" : undefined }); }
  /** A part of a packed value as a float: 8a..8d in 0..1, 16a, 16b. */
  unpack(a: Node, part: string): Node { return this.make("unpack", [a], { part }); }
  /** Floats in 0..1 (saturated) as rgba8888. Absent channels are undefined. */
  pack8(channels: (Node | undefined)[]): Node {
    // One value in all four bytes is one operation.
    if (channels.length === 4 && channels.every((c) => c && c === channels[0])) return this.make("pack8", [channels[0]!], { part: "*" });
    return this.make("pack8", channels.filter((c): c is Node => !!c), { part: channels.map((c, n) => (c ? "abcd"[n] : "")).join("") });
  }
  /** Two floats as halves of one word. */
  pack16(a: Node, b: Node): Node { return this.make("pack16", [a, b]); }
}

/** Expressions apart from a graph, as plain data: each node is its operation,
 *  the places of its arguments, and its word, key, part and condition. */
export type Portable = [op: string, args: number[], rest?: Pick<Node, "word" | "key" | "part" | "cond">][];
/** Writes what `roots` need into `out`; returns where the roots are. */
export function lift(roots: Node[], out: Portable, places: Map<Node, number>): number[] {
  const walk = (n: Node): number => {
    let at = places.get(n);
    if (at === undefined) {
      const { op, word, key, part, cond } = n, args = n.args.map(walk);
      const rest = Object.fromEntries(Object.entries({ word, key, part, cond }).filter(([, v]) => v !== undefined));
      at = out.push(Object.keys(rest).length ? [op, args, rest] : [op, args]) - 1;
      places.set(n, at);
    }
    return at;
  };
  return roots.map(walk);
}
/** The inverse: a function from places to nodes of `g`. `leaf` may put another
 *  node where a named one stood. */
export function plant(g: Graph, from: Portable, leaf: (op: string, key: string) => Node | undefined): (at: number) => Node {
  const made: Node[] = [];
  const get = (at: number): Node => {
    if (made[at]) return made[at]!;
    const [op, places, rest] = from[at]!;
    const own = rest?.key !== undefined && op !== "tex" ? leaf(op, rest.key) : undefined;
    if (own) return (made[at] = own);
    const args = places.map(get), [a, b] = args as [Node, Node];
    // The arguments' order and what folds depend on the graph.
    const again: Record<string, () => Node> = { fadd: () => g.add(a, b), fsub: () => g.sub(a, b), fmul: () => g.mul(a, b), fmin: () => g.min(a, b), fmax: () => g.max(a, b) };
    return (made[at] = again[op]?.() ?? g.make(op, args, rest));
  };
  return get;
}

/** Operations the CPU does as well. */
const ONCE = new Set(["fadd", "fsub", "fmul", "fmin", "fmax", "fmaxabs", "recip", "recipsqrt", "exp", "log", "select"]);
/** The graph with every value that depends on uniforms alone replaced by one
 *  uniform, whose key is the expression: the runtime computes it once per draw.
 *  `(a * u) * v` becomes `a * (u * v)`, and sums alike. */
export function hoist(g: Graph, roots: Node[]): Node[] {
  const pure = new Map<Node, boolean>(), text = new Map<Node, string>(), memo = new Map<Node, Node>();
  const isPure = (n: Node): boolean => {
    let known = pure.get(n);
    if (known === undefined) pure.set(n, (known = n.op === "const" || n.op === "uniform" || (ONCE.has(n.op) && n.args.every(isPure))));
    return known;
  };
  const show = (n: Node): string => {
    let known = text.get(n);
    if (known === undefined) {
      if (n.op === "const") known = `#${n.word}`;
      else if (n.op === "uniform") known = n.key!.startsWith("=") ? n.key!.slice(1) : `$${n.key}`;
      else known = `(${n.cond ? `${n.op}:${n.cond}` : n.op} ${n.args.map(show).join(" ")})`;
      text.set(n, known);
    }
    return known;
  };
  const walk = (n: Node): Node => {
    const known = memo.get(n);
    if (known) return known;
    let made = n;
    if (n.op !== "const" && n.op !== "uniform") {
      if (isPure(n)) made = g.uniform(`=${show(n)}`);
      else if (n.args.length) {
        const args = n.args.map(walk);
        const [a, b] = args as [Node, Node];
        const joins = n.op === "fmul" || n.op === "fadd";
        const inner = joins && isPure(b) ? a : joins && isPure(a) ? b : undefined, outer = inner === a ? b : a;
        const late = inner?.op === n.op ? inner.args.find(isPure) : undefined;
        if (late) {
          const both = n.op === "fmul" ? g.mul(late, outer) : g.add(late, outer);
          made = walk(g.make(n.op, [inner!.args.find((x) => x !== late)!, both]));
        } else made = args.every((x, i) => x === n.args[i]) ? n : g.make(n.op, args, { word: n.word, key: n.key, part: n.part, cond: n.cond });
      }
    }
    memo.set(n, made);
    return made;
  };
  return roots.map(walk);
}

export const isAdd = (op: string) => op in ADD_OPS && op !== "nop";
export const isMul = (op: string) => op in MUL_OPS && op !== "nop";
