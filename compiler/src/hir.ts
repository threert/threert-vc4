// The scalar expression graph a shader is before scheduling. Every node is one
// 32-bit value per pixel; vectors are arrays of nodes. Equal nodes are one node.
import { ADD_OPS, bits, float, MUL_OPS, type Cond } from "./isa.ts";

export type Leaf = "const" | "uniform" | "varying" | "flat" | "attribute" | "w" | "z" | "x" | "y";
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
  leaf(op: "w" | "z" | "x" | "y"): Node { return this.make(op, []); }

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
    const t = this.itof(this.ftoi(a));
    return this.select(this.sub(a, t), "ns", this.sub(t, this.f(1)), t);
  }
  fract(a: Node): Node {
    const x = this.value(a);
    if (x !== undefined) return this.f(x - Math.floor(x));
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
    return this.make("pack8", channels.filter((c): c is Node => !!c), { part: channels.map((c, n) => (c ? "abcd"[n] : "")).join("") });
  }
  /** Two floats as halves of one word. */
  pack16(a: Node, b: Node): Node { return this.make("pack16", [a, b]); }
}

export const isAdd = (op: string) => op in ADD_OPS && op !== "nop";
export const isMul = (op: string) => op in MUL_OPS && op !== "nop";
