// A material as two Cg programs, for GPUs whose instructions work on vectors: the
// PlayStation Vita's SGX543MP4+ through Sony's libshacccg, and the PlayStation 3's
// RSX through NVIDIA's cgc. The functions that a material brings are the ones
// `compileMaterial` in material.ts turns into QPU programs, so all three machines
// draw one set of materials.
//
// The graph is scalar. Isomorphic scalars come together again as vectors, from
// the results backwards ("superword level parallelism"): a pack of n nodes with
// one operation is one operation on n packs of arguments, down to components of
// one varying, texel or uniform. Sums of products become dot products.
import { Graph, hoist, lift, plant, type Node, type Portable } from "./hir.ts";
import type { Material } from "./material.ts";
import { type Argument, Steps } from "./once.ts";
import type { Attribute, Link } from "./tsl.ts";

export type Kind = "float" | "half";
export interface Slot { kind: Kind; keys: string[] }
export interface CgStage {
  source: string;
  /** What each component of `f`, vectors of floats, and of `h`, of halves, holds:
   *  a uniform's key as `hoist` makes them, or nothing. */
  f: (string | undefined)[];
  h: (string | undefined)[];
  /** Operations on vectors, a measure of the program's length. */
  cost: number;
}
export interface CgMaterial {
  name: string;
  vertex: CgStage;
  fragment: CgStage;
  /** Attributes the vertex program reads. */
  attributes: { name: string; stream: number; offset: number; format: Attribute["format"]; size: number }[];
  /** Bytes from one vertex to the next in each stream. */
  strides: number[];
  /** Samplers of the fragment program, and the bias their texture needs. */
  samplers: { name: string; bias: number }[];
  /** TEXCOORD n. */
  slots: Slot[];
  /** What the framebuffer's colour is multiplied by before this one is added: 0,
   *  one less alpha, or 1. */
  blend: "none" | "premultiplied" | "add";
  depth: boolean;
  shape: "triangles" | "lines" | "points";
}

const COMPONENTS = "xyzw";
/** A name with components, by itself or as part of an expression. */
interface Ref { name: string; size: number; parts: string; kind: Kind; values?: number[] }
const show = (r: Ref, kind = r.kind): string => (r.values ? (r.values.length > 1 ? `${vector(kind, r.values.length)}(${r.values.map((v) => literal(v, kind)).join(", ")})` : literal(r.values[0]!, kind)) : r.size === r.parts.length && COMPONENTS.startsWith(r.parts) ? r.name : `${r.name}.${r.parts}`);
const identifier = (name: string) => name.replace(/\W/g, "_");
const literal = (v: number, kind: Kind): string => {
  const text = String(Number(v.toPrecision(9)));
  return `${/[.e]/.test(text) ? text : `${text}.0`}${kind === "half" ? "h" : ""}`;
};
const vector = (kind: Kind, n: number) => (n === 1 ? kind : `${kind}${n}`);

/** The parts of a key that number a component: `a.x`, `m.01`, `=(fmul $a.x $b.y)`. */
const SHAPE = /\.([xyzw]|\d\d?)(?![\w.])/g;
interface Shape { base: string; at: string[] }
function shape(key: string): Shape {
  const at: string[] = [];
  return { base: key.replace(SHAPE, (_, c: string) => { at.push(c); return ".*"; }), at };
}
const rank = (c: string): number[] => (/[xyzw]/.test(c) ? [COMPONENTS.indexOf(c)] : [...c].map(Number));
/** Whether `b` names the component after `a` of the same thing. */
function follows(a: Shape, b: Shape): boolean {
  if (a.base !== b.base) return false;
  let steps = 0;
  for (let n = 0; n < a.at.length; n++) {
    if (a.at[n] === b.at[n]) continue;
    const [p, q] = [rank(a.at[n]!), rank(b.at[n]!)];
    if (p.length !== q.length || p.reduce((s, v, k) => s + Math.abs(q[k]! - v), 0) !== 1 || q.some((v, k) => v < p[k]!)) return false;
    steps++;
  }
  return steps > 0;
}

/** Which nodes need 32-bit floats in a fragment program; the rest are 16-bit. */
function precise(roots: Node[]): Set<Node> {
  const found = new Set<Node>(), order: Node[] = [], seen = new Set<Node>();
  const visit = (n: Node) => { if (!seen.has(n)) { seen.add(n); n.args.forEach(visit); order.push(n); } };
  roots.forEach(visit);
  // A texel has eight bits: what is made of it is no more exact.
  const texel = new Map<Node, boolean>();
  for (const n of order) texel.set(n, n.op === "tex" || n.args.some((a) => texel.get(a)));
  const place = (n: Node, sum: boolean) => {
    if (found.has(n) || (texel.get(n) && !sum)) return;
    found.add(n);
    for (const a of n.args) place(a, sum && (n.op === "fadd" || n.op === "fsub") && (a.op === "fadd" || a.op === "fsub"));
  };
  const small = (n: Node) => { const v = n.op === "const" ? new Float32Array(new Uint32Array([n.word!]).buffer)[0]! : 1; return v !== 0 && Math.abs(v) < 1e-4; };
  // By how much a relative error in each node grows on its way out.
  const grows = new Map<Node, number>(roots.map((r) => [r, 1]));
  for (const n of [...order].reverse()) {
    const own = grows.get(n) ?? 1;
    n.args.forEach((a, i) => {
      const by = n.op === "fmul" && n.args[0] === n.args[1] ? own * 2 : n.op === "exp" || n.op === "log" ? 64 : n.op === "tex" ? 1 : own;
      if (i === 0 || n.args[i] !== n.args[0]) grows.set(a, Math.max(grows.get(a) ?? 1, by));
    });
    if (n.op === "tex") n.args.slice(0, n.part === "depth" ? 3 : 2).forEach((a) => place(a, true));
    if ((n.op === "fadd" || n.op === "fsub") && n.args.some(small)) { found.add(n); n.args.forEach((a) => place(a, false)); }
  }
  // An eighth power turns an error of 2^-11 into one of 2^-8, a step on the screen.
  const users = new Map<Node, Node[]>();
  for (const n of order) for (const a of n.args) users.set(a, [...(users.get(a) ?? []), n]);
  for (const n of [...order].reverse()) {
    if (grows.get(n)! < 8 || texel.get(n) || found.has(n)) continue;
    // What only goes into a sum with a texel stays with it.
    if (users.get(n)?.every((u) => texel.get(u))) continue;
    found.add(n);
  }
  for (const n of order) if (n.op === "x" || n.op === "y") found.add(n);
  return found;
}

interface Choices { dots: boolean; hints: boolean; rows: boolean }
/** Writes statements that compute some nodes of a graph. */
class Writer {
  readonly lines: string[] = [];
  cost = 0;
  private count = 0;
  private readonly made = new Map<string, Ref>();
  /** Where single nodes are. */
  private readonly places = new Map<Node, Ref>();
  private readonly busy = new Set<string>();
  /** Packs an earlier pass made, by their nodes. */
  readonly packs = new Map<Node, Node[]>();
  readonly uniforms: { keys: string[]; kind: Kind }[] = [];
  private readonly uses = new Map<Node, number>();
  /** The vector each node was part of. */
  private readonly hints = new Map<Node, Node[]>();
  readonly samplers = new Set<string>();
  constructor(
    private readonly g: Graph, private readonly roots: Node[], private readonly floats: Set<Node> | undefined,
    /** Where a varying or an attribute is. */
    private readonly leaf: (n: Node) => { name: string; part: number; kind: Kind },
    private readonly choices: Choices, vectors: Node[][], private readonly before?: Map<Node, Node[]>, private readonly named?: Named,
  ) {
    const seen = new Set<Node>();
    const visit = (n: Node) => { for (const a of n.args) { this.uses.set(a, (this.uses.get(a) ?? 0) + 1); if (!seen.has(a)) { seen.add(a); visit(a); } } };
    for (const r of roots) { this.uses.set(r, (this.uses.get(r) ?? 0) + 1); if (!seen.has(r)) { seen.add(r); visit(r); } }
    if (!choices.hints) return;
    for (const v of vectors) {
      const some = [...new Set(v)].filter((n) => this.uses.has(n) && WORKS.has(n.op));
      if (some.length > 1) for (const n of some) if ((this.hints.get(n)?.length ?? 0) < some.length) this.hints.set(n, some);
    }
  }
  kind(nodes: Node[]): Kind { return !this.floats || nodes.some((n) => this.floats!.has(n)) ? "float" : "half"; }

  private put(kind: Kind, size: number, text: string, cost = 1): Ref {
    const name = `t${this.count++}`;
    this.lines.push(`${vector(kind, size)} ${name} = ${text};`);
    this.cost += cost;
    return { name, size, parts: COMPONENTS.slice(0, size), kind };
  }
  /** The text of a reference as an operand of an operation in `kind`. */
  private as(r: Ref, kind: Kind, size = r.parts.length, whole = false): string {
    if (r.values) return show(r.values.length === 1 && size > 1 && whole ? { ...r, values: Array(size).fill(r.values[0]) } : r, kind);
    let text = show(r);
    if (r.parts.length === 1 && size > 1 && whole) text = `${text}.${"x".repeat(size)}`;
    return kind === "half" && r.kind === "float" ? `${vector("half", r.parts.length === 1 && !whole ? 1 : size)}(${text})` : text;
  }
  private uniform(keys: string[], kind: Kind): Ref {
    const at = this.uniforms.push({ keys, kind }) - 1;
    // An instruction reads one of them, so those of several have to be brought together first.
    if (this.named) { const some = new Set(keys.map((key) => this.named!(key)[0])).size; if (some > 1) this.cost += some; }
    // Its place is known when all uniforms are.
    return { name: `@${at}@`, size: keys.length, parts: COMPONENTS.slice(0, keys.length), kind };
  }

  /** How well two nodes go into neighbouring lanes. */
  private match(a: Node, b: Node, depth = 3): number {
    if (a === b) return 3;
    if (a.op !== b.op) return 0;
    switch (a.op) {
      case "const": return 2;
      case "uniform": { const [p, q] = [shape(a.key!), shape(b.key!)]; return follows(p, q) ? 5 : p.base === q.base ? 3 : 1; }
      case "varying": case "attribute": { const [p, q] = [shape(a.key!), shape(b.key!)]; return follows(p, q) ? 5 : p.base === q.base ? 3 : 0; }
      case "unpack": return a.args[0] === b.args[0] ? (b.part!.charCodeAt(1) - a.part!.charCodeAt(1) === 1 ? 5 : 3) : 0.5;
      case "tex": case "x": case "y": return 0;
    }
    if (a.cond !== b.cond || a.part !== b.part) return 0;
    if (!depth) return 1;
    const pairs = (p: Node[], q: Node[]) => p.reduce((s, x, n) => s + this.match(x, q[n]!, depth - 1), 0) / p.length;
    const straight = pairs(a.args, b.args);
    return 1 + 0.6 * (COMMUTES.has(a.op) ? Math.max(straight, pairs(a.args, [b.args[1]!, b.args[0]!])) : straight);
  }
  /** The arguments of nodes with one operation, lane by lane. */
  private align(nodes: Node[]): Node[][] {
    const rows = [nodes[0]!.args];
    for (const n of nodes.slice(1)) {
      const last = rows.at(-1)!, [p, q] = n.args as [Node, Node];
      const swapped = COMMUTES.has(n.op) && this.match(last[0]!, q) + this.match(last[1]!, p) > this.match(last[0]!, p) + this.match(last[1]!, q);
      rows.push(swapped ? [q, p] : n.args);
    }
    return rows[0]!.map((_, k) => rows.map((r) => r[k]!));
  }
  /** Whether a pack is there already, or parts of one thing. */
  private ready(nodes: Node[]): boolean {
    if (nodes.every((n) => n.op === "const") || nodes.every((n) => n.op === "uniform")) return true;
    if (this.made.has(this.id(nodes))) return true;
    const pack = this.before?.get(nodes[0]!);
    if (pack && nodes.every((n) => pack.includes(n))) return true;
    return nodes.slice(1).every((n, k) => this.match(nodes[k]!, n) >= 3) && nodes.some((n) => n !== nodes[0]);
  }
  private id(nodes: Node[]): string { return nodes.map((n) => n.id).join(","); }

  /** One node by itself. */
  one(n: Node): Ref {
    const known = this.places.get(n);
    if (known) return known;
    const kind = this.kind([n]);
    if (n.op === "const") return { name: "", size: 1, parts: "x", kind, values: [this.g.value(n)!] };
    if (n.op === "uniform") return this.uniform([n.key!], kind);
    if (LEAVES.has(n.op)) { const { name, part, kind } = this.leaf(n); return { name, size: 0, parts: COMPONENTS[part]!, kind }; }
    if (n.op === "x" || n.op === "y") return { name: "pixel", size: 4, parts: n.op, kind: "float" };
    if (n.op === "unpack") { const texel = this.texel(n.args[0]!); return { ...texel, parts: COMPONENTS["abcd".indexOf(n.part![1]!)]! }; }
    for (const pack of [this.before?.get(n), this.hints.get(n)]) {
      if (!pack || this.busy.has(this.id(pack)) || pack.some((m) => this.places.has(m)) || !this.lanes(pack)) continue;
      this.pack(pack);
      const there = this.places.get(n);
      if (there) return there;
    }
    const made = this.row(n, kind) || (this.choices.dots && n.op === "fadd" && this.dot(n, kind)) || this.operate([n], kind);
    this.places.set(n, made);
    return made;
  }
  private texel(n: Node): Ref {
    const known = this.places.get(n);
    if (known) return known;
    if (n.op !== "tex") throw new Error(`parts of ${n.op}`);
    const [s, t, level] = n.args as [Node, Node, Node?];
    const at = this.as(this.pack([s, t]), "float", 2, true), name = `s_${identifier(n.key!)}`;
    this.samplers.add(n.key!);
    const text = n.part === "depth" ? `tex2D(${name}, float3(${at}, ${this.as(this.one(level!), "float")}))` : level === undefined ? `tex2D(${name}, ${at})` : `${n.part === "level" ? "tex2Dlod" : "tex2Dbias"}(${name}, float4(${at}, 0.0, ${this.as(this.one(level), "float")}))`;
    const made = this.put("half", 4, text);
    this.places.set(n, made);
    return made;
  }
  /** What a sum is of. */
  private terms(n: Node): Node[] {
    const terms: Node[] = [];
    const flat = (m: Node) => { for (const a of m.args) if (a.op === "fadd" && this.uses.get(a) === 1 && !this.places.has(a)) flat(a); else terms.push(a); };
    flat(n);
    return terms;
  }
  /** Of a sum, what is a dot product with a vector that the renderer has in its place: of each such vector the factors, by its
   *  components. And what is left. */
  private rowed(n: Node): { rows: Map<string, [part: string, key: string, by: Node, term: Node][]>; rest: Node[] } | undefined {
    if (!this.choices.rows || !this.named || n.op !== "fadd") return undefined;
    const rows = new Map<string, [string, string, Node, Node][]>(), rest: Node[] = [], one = this.g.f(1);
    for (const t of this.terms(n)) {
      const [a, b] = t.op === "uniform" ? [t, one] : t.op === "fmul" && this.uses.get(t) === 1 && !this.places.has(t) ? (t.args[0]!.op === "uniform" ? t.args : [t.args[1]!, t.args[0]!]) as [Node, Node] : [t, undefined];
      const [vector, part] = a.op === "uniform" && b ? this.named(a.key!) : ["", ""], row = rows.get(vector) ?? [];
      if (!b || !/^[xyzw]$/.test(part) || row.some(([p]) => p === part)) { rest.push(t); continue; }
      rows.set(vector, [...row, [part, a.key!, b, t]]);
    }
    for (const [vector, row] of rows) {
      row.sort(([p], [q]) => COMPONENTS.indexOf(p) - COMPONENTS.indexOf(q));
      // A number alone is no reason for one, and factors from here and there would have to be brought together.
      const by = row.map(([, , by]) => by).filter((by) => by !== one);
      if (by.length > 2 && this.ready(by)) continue;
      rows.delete(vector);
      rest.push(...row.map(([, , , term]) => term));
    }
    return rows.size ? { rows, rest } : undefined;
  }
  private row(n: Node, kind: Kind): Ref | undefined {
    const found = this.rowed(n);
    if (!found) return undefined;
    let sum: Ref | undefined;
    for (const row of found.rows.values()) {
      const by = this.as(this.pack(row.map(([, , b]) => b)), kind, row.length, true), one = this.put(kind, 1, `dot(${by}, ${this.as(this.uniform(row.map(([, key]) => key), kind), kind)})`);
      sum = sum ? this.put(kind, 1, `${show(sum)} + ${show(one)}`) : one;
    }
    for (const r of found.rest) sum = this.put(kind, 1, `${show(sum!)} + ${this.as(this.one(r), kind)}`);
    return sum;
  }
  /** A sum of products as a dot product, where its factors are vectors. */
  private dot(n: Node, kind: Kind): Ref | undefined {
    const terms = this.terms(n), products = terms.filter((t) => t.op === "fmul" && this.uses.get(t) === 1), rest = terms.filter((t) => !products.includes(t));
    if (products.length < 2 || products.length > 4) return undefined;
    let [a, b] = this.align(products) as [Node[], Node[]];
    // In the order of the components.
    for (const v of [a, b]) {
      const own = this.hints.get(v[0]!), rank = v.map((m) => (own ? own.indexOf(m) : LEAVES.has(m.op) ? Number(m.key!.split(".").at(-1)) : -1));
      if (rank.includes(-1) || new Set(rank).size < rank.length) continue;
      const order = rank.map((_, k) => k).sort((p, q) => rank[p]! - rank[q]!);
      [a, b] = [order.map((k) => a[k]!), order.map((k) => b[k]!)];
      break;
    }
    const vectors = [a, b].filter((v) => this.ready(v)).length;
    if (vectors < (products.length === 2 ? 2 : 1)) return undefined;
    const [p, q] = [a, b].map((v) => this.as(this.pack(v), kind, v.length, true)) as [string, string];
    let sum = this.put(kind, 1, `dot(${p}, ${q})`);
    for (const r of rest) sum = this.put(kind, 1, `${show(sum)} + ${this.as(this.one(r), kind)}`);
    return sum;
  }

  /** Several nodes as the components of one value. */
  pack(nodes: Node[]): Ref {
    if (nodes.length === 1) return this.one(nodes[0]!);
    if (nodes.every((n) => n === nodes[0])) return this.one(nodes[0]!);
    const id = this.id(nodes), known = this.made.get(id);
    if (known) return known;
    const made = this.vector(nodes, id);
    this.made.set(id, made);
    return made;
  }
  private vector(nodes: Node[], id: string): Ref {
    const kind = this.kind(nodes), first = nodes[0]!;
    if (nodes.every((n) => n.op === "const")) return { name: "", size: nodes.length, parts: COMPONENTS.slice(0, nodes.length), kind, values: nodes.map((n) => this.g.value(n)!) };
    if (nodes.every((n) => n.op === "uniform")) return this.uniform(nodes.map((n) => n.key!), kind);
    // Components of one thing that is there.
    const there = nodes.map((n) => (LEAVES.has(n.op) || n.op === "unpack" || n.op === "x" || n.op === "y" ? this.one(n) : this.places.get(n)));
    if (there.every((r) => r && r.name === there[0]!.name)) return { ...there[0]!, parts: there.map((r) => r!.parts).join("") };
    // Each different node once.
    const some = [...new Set(nodes)];
    if (some.length < nodes.length) {
      const from = this.pack(some);
      return { ...from, parts: nodes.map((n) => from.parts[some.indexOf(n)]!).join("") };
    }
    const lanes = there.every((r) => !r) && this.lanes(nodes);
    return lanes ? this.keep(nodes, id, () => this.operate(lanes, kind)) : this.gather(nodes, kind);
  }
  /** Nodes with one operation that give what `nodes` do. */
  private lanes(nodes: Node[]): Node[] | undefined {
    const first = nodes[0]!, alike = nodes.every((n) => n.op === first.op && n.cond === first.cond && n.part === first.part);
    // `x` beside `y * c` is `x * 1`.
    const some = alike ? (WORKS.has(first.op) ? nodes : undefined) : this.pad(nodes);
    if (nodes.some((n) => this.rowed(n))) return undefined;
    return some && !this.chained(nodes) ? some : undefined;
  }
  private keep(nodes: Node[], id: string, make: () => Ref): Ref {
    this.busy.add(id);
    const made = make();
    this.busy.delete(id);
    nodes.forEach((n, k) => { if (!this.places.has(n)) this.places.set(n, { ...made, parts: made.parts[k]! }); if (!this.packs.has(n)) this.packs.set(n, nodes); });
    return made;
  }
  /** Whether one lane needs another. */
  private chained(nodes: Node[]): boolean {
    const least = Math.min(...nodes.map((n) => n.id)), seen = new Set<Node>();
    const reaches = (n: Node): boolean => n.args.some((a) => a.id >= least && !seen.has(a) && (seen.add(a), nodes.includes(a) || reaches(a)));
    return nodes.some(reaches);
  }
  /** Lanes that lack the operation of the others get one that changes nothing. */
  private pad(nodes: Node[]): Node[] | undefined {
    for (const [op, other] of [["fmul", 1], ["fadd", 0]] as const) {
      const have = nodes.filter((n) => n.op === op);
      if (have.length * 2 <= nodes.length) continue;
      const lack = nodes.filter((n) => n.op !== op);
      const model = have[0]!.args.map((a) => a);
      if (!lack.every((n) => n.op !== "const" && model.some((m) => this.match(m, n, 1) >= 1))) continue;
      return nodes.map((n) => (n.op === op ? n : { id: -1 - n.id, op, args: [n, this.g.f(other)] }));
    }
    return undefined;
  }
  /** A value from pieces of others. */
  private gather(nodes: Node[], kind: Kind): Ref {
    const left = new Map<string, Node[]>();
    for (const n of nodes) {
      const place = this.places.get(n);
      const key = place ? `at ${place.name}` : n.op === "unpack" ? `texel ${n.args[0]!.id}` : LEAVES.has(n.op) ? shape(n.key!).base : n.op === "uniform" || n.op === "const" ? n.op : `${n.op} ${n.cond ?? ""}`;
      left.set(key, [...(left.get(key) ?? []), n]);
    }
    // Lanes alike are packs of their own first.
    const lane = new Map<Node, Ref>();
    for (const some of left.values()) {
      const from = some.length > 1 && left.size > 1 ? this.pack(some) : undefined;
      some.forEach((n, k) => lane.set(n, from && from.parts.length > 1 ? { ...from, parts: from.parts[k]! } : this.one(n)));
    }
    const pieces: Ref[] = [];
    for (const n of nodes) {
      const r = lane.get(n)!, last = pieces.at(-1);
      if (last && last.name === r.name && r.size !== 1) last.parts += r.parts;
      else pieces.push({ ...r });
    }
    return this.put(kind, nodes.length, `${vector(kind, nodes.length)}(${pieces.map((r) => show(r, kind)).join(", ")})`, Math.max(pieces.length - 1, 0.5));
  }
  private operate(nodes: Node[], kind: Kind): Ref {
    const n = nodes[0]!, size = nodes.length, { g } = this;
    const zero = (v: Node[], value: number) => v.every((a) => g.value(a) === value);
    // `min(max(x, 0), 1)`.
    if (n.op === "fmin" && nodes.every((m) => m.args[0]!.op === "fmax" && g.value(m.args[1]!) === 1 && g.value(m.args[0]!.args[1]!) === 0)) {
      return this.put(kind, size, `saturate(${this.as(this.pack(nodes.map((m) => m.args[0]!.args[0]!)), kind, size, true)})`);
    }
    // Floats the shader cuts to whole numbers and back.
    if (n.op === "itof" && nodes.every((m) => m.args[0]!.op === "ftoi")) return this.put(kind, size, `trunc(${this.as(this.pack(nodes.map((m) => m.args[0]!.args[0]!)), kind, size, true)})`);
    const args = this.align(nodes);
    const plain = (k: number) => this.as(this.pack(args[k]!), kind, size), whole = (k: number) => this.as(this.pack(args[k]!), kind, size, true);
    // Where both sides are one node in all lanes, the result still has `size`.
    const wide = (k: number) => (args.every((v) => v.every((a) => a === v[0])) ? whole(k) : plain(k));
    switch (n.op) {
      case "fadd": return this.put(kind, size, `${wide(0)} + ${plain(1)}`);
      case "fsub": return this.put(kind, size, zero(args[0]!, 0) ? `-${wide(1)}` : `${wide(0)} - ${plain(1)}`);
      case "fmul": return this.put(kind, size, `${wide(0)} * ${plain(1)}`);
      case "fmin": return this.put(kind, size, `min(${whole(0)}, ${whole(1)})`);
      case "fmax": return this.put(kind, size, `max(${whole(0)}, ${whole(1)})`);
      case "fmaxabs": return this.put(kind, size, nodes.every((m) => m.args[0] === m.args[1]) ? `abs(${whole(0)})` : `max(abs(${whole(0)}), abs(${whole(1)}))`);
      // These run lane after lane.
      case "recip": return this.put(kind, size, `${size > 1 ? `${vector(kind, size)}(${Array(size).fill(literal(1, kind)).join(", ")})` : literal(1, kind)} / ${whole(0)}`, size);
      case "recipsqrt": return this.put(kind, size, `rsqrt(${whole(0)})`, size);
      case "exp": return this.put(kind, size, `exp2(${whole(0)})`, size);
      case "log": return this.put(kind, size, `log2(${whole(0)})`, size);
      case "floor": return this.put(kind, size, `floor(${whole(0)})`);
      case "fract": return this.put(kind, size, `frac(${whole(0)})`);
      case "select": {
        const test = { ns: "<", nc: ">=", zs: "==", zc: "!=" }[n.cond as "ns"], same = args[0]!.every((a) => a === args[0]![0]);
        const test1 = this.kind(args[0]!);
        const sides = same ? `${this.as(this.one(args[0]![0]!), test1)} ${test} ${literal(0, test1)}` : `${this.as(this.pack(args[0]!), test1, size, true)} ${test} ${vector(test1, size)}(${Array(size).fill(literal(0, test1)).join(", ")})`;
        return this.put(kind, size, `(${sides}) ? ${whole(1)} : ${whole(2)}`, 2);
      }
    }
    throw new Error(`Cg: no operation ${n.op}`);
  }
}
const COMMUTES = new Set(["fadd", "fmul", "fmin", "fmax"]);
const LEAVES = new Set(["varying", "attribute"]);
const WORKS = new Set(["fadd", "fsub", "fmul", "fmin", "fmax", "fmaxabs", "recip", "recipsqrt", "exp", "log", "select", "floor", "fract", "itof"]);

/** Gives every uniform a component of a vector, those read together one vector. */
function allocate(asked: { keys: string[]; kind: Kind }[]): { f: (string | undefined)[]; h: (string | undefined)[]; at: string[] } {
  const files: Record<Kind, (string | undefined)[][]> = { float: [], half: [] };
  const order = asked.map((_, n) => n).sort((a, b) => new Set(asked[b]!.keys).size - new Set(asked[a]!.keys).size || a - b), at: string[] = [];
  for (const n of order) {
    const { keys, kind } = asked[n]!, own = [...new Set(keys)], file = files[kind];
    let best = -1, most = -1;
    file.forEach((v, k) => {
      const have = own.filter((key) => v.includes(key)).length, free = v.filter((key) => key === undefined).length;
      if (own.length - have > free) return;
      // What is there already; then the fullest.
      const score = have * 10 + (4 - free);
      if (score > most) [best, most] = [k, score];
    });
    if (best < 0) best = file.push([undefined, undefined, undefined, undefined]) - 1;
    const v = file[best]!;
    // A pack of one name begins where its components say, if that is free.
    for (const key of own) if (!v.includes(key)) v[v.indexOf(undefined)] = key;
    const parts = keys.map((key) => COMPONENTS[v.indexOf(key)]!).join("");
    at[n] = `${kind === "float" ? "f" : "h"}[${best}]${parts === "xyzw" ? "" : `.${parts}`}`;
  }
  return { f: files.float.flat(), h: files.half.flat(), at };
}

/** Where a uniform is that has a name in the program: a vector and one of its components. */
type Named = (key: string) => [vector: string, part: string];
/** The text of uniforms that are read together. */
function together(keys: string[], kind: Kind, named: Named): string {
  const all = keys.map(named), one = all.every(([v]) => v === all[0]![0]);
  const text = one ? `${all[0]![0]}.${all.map(([, p]) => p).join("")}` : `float${all.length}(${all.map((p) => p.join(".")).join(", ")})`;
  return kind === "half" ? `${vector("half", keys.length)}(${text})` : text;
}

/** Writes `roots`, a few ways, and keeps the shortest. Uniforms are in arrays, or where `named` says. */
function write(g: Graph, packs: Node[][], vectors: Node[][], floats: Set<Node> | undefined, leaf: ConstructorParameters<typeof Writer>[3], finish: (refs: string[], w: Writer) => string[], named?: Named) {
  let best: { w: Writer; lines: string[] } | undefined;
  for (const rows of named ? [true, false] : [false]) for (const [dots, hints] of [[true, true], [true, false], [false, true], [false, false]] as const) {
    let before: Map<Node, Node[]> | undefined;
    for (let pass = 0; pass < 3; pass++) {
      const w: Writer = new Writer(g, packs.flat(), floats, leaf, { dots, hints, rows }, vectors, before, named);
      const refs = packs.map((p) => { const r = w.pack(p); return p.length > 1 && r.parts.length === 1 ? `${show(r)}.${"x".repeat(p.length)}` : show(r); });
      const lines = [...w.lines, ...finish(refs, w)];
      if (!best || w.cost < best.w.cost) best = { w, lines };
      before = w.packs;
    }
  }
  const { w, lines } = best!, { f, h, at } = named ? { f: [], h: [], at: w.uniforms.map(({ keys, kind }) => together(keys, kind, named)) } : allocate(w.uniforms);
  return { lines: lines.map((l) => l.replace(/@(\d+)@/g, (_, n) => at[Number(n)]!)), f, h, cost: w.cost, samplers: w.samplers };
}
const arrays = (f: unknown[], h: unknown[]) => [...(f.length ? [`uniform float4 f[${f.length / 4}]`] : []), ...(h.length ? [`uniform half4 h[${h.length / 4}]`] : [])];

/** Texture coordinates that are linear in varyings, as varyings of their own: the
 *  Vita fetches those texels before the program starts. So are uniforms that only the vertex program can read. */
function forward(g: Graph, roots: Node[], carried?: RegExp): { roots: Node[]; more: Map<string, Portable> } {
  const more = new Map<string, Portable>(), memo = new Map<Node, Node>(), names = new Map<Node, Node>();
  const pure = (n: Node): boolean => n.op === "const" || n.op === "uniform" || (n.args.length > 0 && n.op !== "tex" && n.args.every(pure));
  const linear = (n: Node): boolean => n.op === "varying" || pure(n) || ((n.op === "fadd" || n.op === "fsub") && n.args.every(linear)) || (n.op === "fmul" && ((pure(n.args[0]!) && linear(n.args[1]!)) || (pure(n.args[1]!) && linear(n.args[0]!))));
  let pairs = 0;
  const walk = (n: Node): Node => {
    const known = memo.get(n);
    if (known) return known;
    if (n.op === "uniform" && carried?.test(n.key!)) {
      const from: Portable = [], own = g.varying(n.key!);
      lift([n], from, new Map());
      more.set(n.key!, from);
      memo.set(n, own);
      return own;
    }
    let args = n.args.map(walk);
    const [s, t] = args as [Node, Node];
    if (n.op === "tex" && [s, t].every(linear) && ![s, t].every((a) => a.op === "varying") && ![s, t].every(pure)) {
      const at = pairs;
      args = args.map((a, k) => {
        if (k > 1) return a;
        let own = names.get(a);
        if (!own) {
          const from: Portable = [];
          lift([a], from, new Map());
          pairs = at + 1;
          more.set(`place${at}.${k}`, from);
          names.set(a, (own = g.varying(`place${at}.${k}`)));
        }
        return own;
      });
    }
    const made = args.every((a, k) => a === n.args[k]) ? n : g.make(n.op, args, { word: n.word, key: n.key, part: n.part, cond: n.cond });
    memo.set(n, made);
    return made;
  };
  return { roots: roots.map(walk), more };
}

/** Puts what the fragment program reads into interpolators. */
function interpolators(roots: Node[], floats: Set<Node>, most: number): { slots: Slot[]; at: Map<string, { slot: number; part: number }> } {
  const read = new Set<Node>();
  const visit = (n: Node) => { if (!read.has(n)) { read.add(n); n.args.forEach(visit); } };
  roots.forEach(visit);
  const slots: Slot[] = [], at = new Map<string, { slot: number; part: number }>();
  const place = (slot: number, key: string) => at.set(key, { slot, part: slots[slot]!.keys.push(key) - 1 });
  // A texture's coordinates come first in a vector of their own.
  for (const n of read) {
    if (n.op !== "tex") continue;
    const [s, t] = n.args.map((a) => a.key!) as [string, string];
    if (n.args.slice(0, 2).every((a) => a.op === "varying") && s !== t && !at.has(s) && !at.has(t)) { slots.push({ kind: "float", keys: [] }); place(slots.length - 1, s); place(slots.length - 1, t); }
  }
  const groups = new Map<string, Node[]>();
  for (const n of [...read].filter((n) => n.op === "varying" && !at.has(n.key!)).sort((a, b) => (a.key! < b.key! ? -1 : 1))) {
    const key = shape(n.key!).base;
    groups.set(key, [...(groups.get(key) ?? []), n]);
  }
  const lone = slots.length;
  for (const group of [...groups.values()].sort((a, b) => b.length - a.length)) {
    const kind: Kind = group.some((n) => floats.has(n)) ? "float" : "half";
    let slot = slots.findIndex((s, k) => k >= lone && s.kind === kind && s.keys.length + group.length <= 4);
    if (slot < 0) slot = slots.push({ kind, keys: [] }) - 1;
    for (const n of group) place(slot, n.key!);
  }
  // Coordinates of a texture share one with others, or with whatever fits beside them, where there is no other room.
  while (slots.length > most) {
    const pairs = slots.flatMap((to, k) => slots.slice(k + 1).filter((from) => to.keys.length + from.keys.length <= 4).map((from) => ({ to, from })));
    const { to, from } = pairs.find(({ to, from }) => to.kind === from.kind) ?? pairs[0] ?? {};
    if (!to || !from) throw new Error(`Cg: ${slots.length} interpolators, not ${most}`);
    if (from.kind === "float") to.kind = "float";
    to.keys.push(...from.keys);
    slots.splice(slots.indexOf(from), 1);
    slots.forEach((s, slot) => s.keys.forEach((key, part) => at.set(key, { slot, part })));
  }
  return { slots, at };
}

/** Both programs before anybody wrote them down, with `most` interpolators. `alone`: nobody works out before the draw what
 *  depends on uniforms alone, nor sets a texture's bias, and the renderer knows by itself where a vertex goes. Of `carried`
 *  uniforms only the vertex program knows, that hands them on. */
function stages(m: Material & { link: Link }, most: number, alone = false, carried?: RegExp) {
  if (m.shape === "points") throw new Error(`${m.name}: points are not translated to Cg`);
  const settle = alone ? (_: Graph, roots: Node[]) => [...roots] : hoist;
  // The fragment program.
  const g = new Graph(true), out = m.fragment(g);
  if (!out.color || out.color.op !== "pack8") throw new Error(`${m.name}: no colour`);
  const channels: Node[] = out.color.part === "*" ? Array(4).fill(out.color.args[0]) : [..."abcd"].map((c) => { const k = out.color!.part!.indexOf(c); return k < 0 ? g.f(1) : out.color!.args[k]!; });
  const left = out.blend?.keep?.args[0];
  // Alpha is one less what stays of the colour behind.
  if (left) channels[3] = left.op === "fsub" && g.value(left.args[0]!) === 1 ? left.args[1]! : g.sub(g.f(1), left);
  const ends = [...channels, ...(out.keep ? [out.keep.test] : [])], kept = live(g, ends);
  const from = forward(g, [...ends, ...kept.flat()], carried);
  const biases = new Map<string, Set<number>>();
  // A bias that is a number belongs to the texture's own state.
  const steady = (n: Node, memo: Map<Node, Node>): Node => {
    if (alone) return n;
    const known = memo.get(n);
    if (known) return known;
    let args = n.args.map((a) => steady(a, memo));
    if (n.op === "tex") {
      const bias = n.part ? undefined : args[2] ? g.value(args[2]) : 0;
      if (bias !== undefined) { args = args.slice(0, 2); biases.set(n.key!, (biases.get(n.key!) ?? new Set()).add(bias)); }
    }
    const made = args.length === n.args.length && args.every((a, k) => a === n.args[k]) ? n : g.make(n.op, args, { word: n.word, key: n.key, part: n.part, cond: n.cond });
    memo.set(n, made);
    return made;
  };
  const memo = new Map<Node, Node>();
  const all = settle(g, from.roots.map((r) => steady(r, memo))), roots = all.splice(0, ends.length), vectors = kept.map((v) => all.splice(0, v.length));
  for (const [name, some] of biases) if (some.size > 1) throw new Error(`${m.name}: ${name} with several biases`);
  const floats = precise(roots), { slots, at } = interpolators(roots, floats, most);
  const colour = roots.slice(0, 4), test = roots[4];
  const pixels = [...new Set(roots.flatMap((r) => [...reach(r)]))].some((n) => n.op === "x" || n.op === "y");
  // The vertex program computes what that one reads.
  const v = new Graph(true), { clip, varyings, position } = m.vertex(v);
  const varying = (key: string): Node => {
    const own = from.more.get(key);
    if (own) return plant(v, own, (op, name) => (op === "varying" ? varying(name) : undefined))(own.length - 1);
    return varyings[key] ?? fail(`${m.name}: no varying ${key}`);
  };
  // Where a vertex goes: in clip space, or for a renderer that knows how to get there, in local units if the material moves it.
  const first = alone ? position && position.slice(0, 3) : clip;
  const packs = [...(first ? [first] : []), ...slots.map((s) => s.keys.map(varying))], parts = live(v, packs.flat()), flat = settle(v, [...packs, ...parts].flat());
  const [rows, hints] = [packs, parts].map((some) => some.map((p) => flat.splice(0, p.length))) as [Node[][], Node[][]];
  const read = new Set(rows.flat().flatMap((r) => [...reach(r)]).filter((n) => n.op === "attribute").map((n) => n.key!.split(".")[0]!));
  if (alone) read.add("position");
  const { layout } = m.link;
  // Numbered by all that a vertex has: programs that read less of the same vertices find it at the same numbers.
  const attributes = Object.keys(layout.attributes).map((name) => {
    const a = layout.attributes[name]!, streams = layout.streams ?? [0];
    const stream = streams.reduce((best, first, n) => (first <= a.word ? n : best), 0);
    return { name, stream, offset: (a.word - streams[stream]!) * 4 + (a.part ?? 0) * (a.format === "f32" ? 4 : a.format === "u8" || a.format === "u8n" ? 1 : 2), format: a.format, size: a.size };
  }).sort((a, b) => a.stream - b.stream || a.offset - b.offset).map((a, register) => ({ ...a, register })).filter((a) => read.has(a.name));
  const strides = (layout.streams ?? [0]).map((first, n, all) => ((all[n + 1] ?? layout.words) - first) * 4);
  // An alpha of one is a word of its own: three lanes are enough for the colour.
  const solid = g.value(colour[3]!) !== undefined;
  /** The statements of the two programs. */
  const fragment = (named?: Named) => write(g, [solid ? colour.slice(0, 3) : colour, ...(test ? [[test]] : [])], vectors, floats, (n) => { const { slot, part } = at.get(n.key!)!; return { name: `v${slot}`, part, kind: slots[slot]!.kind }; }, ([rgb, stay]) => [
    ...(stay ? [`if (${stay} < 0.0) discard;`] : []),
    solid ? `return half4(${rgb}, ${literal(g.value(colour[3]!)!, "half")});` : `return half4(${rgb});`,
  ], named);
  const vertex = (named?: Named) => write(v, rows, hints, undefined, (n) => { const [name, part] = n.key!.split(".") as [string, string]; return { name: `a_${name}`, part: Number(part), kind: "float" }; }, (refs) => refs.map((r, n) => `${first ? (n ? `v${n - 1}` : alone ? "float3 moved" : "clip") : `v${n}`} = ${r};`), named);
  const blend: CgMaterial["blend"] = !out.blend ? "none" : left ? "premultiplied" : "add";
  return { vertex, fragment, slots, pixels, attributes, strides, biases, blend, depth: out.depth !== false, shape: m.shape ?? "triangles", moved: alone && !!position };
}
const input = (s: Slot, n: number) => `${vector(s.kind, s.keys.length)} v${n} : TEXCOORD${n}`;
const program = (kind: string, inputs: string[], end: string, lines: string[]) => `${kind} main(\n    ${inputs.join(",\n    ")})${end} {\n${lines.map((l) => `    ${l}\n`).join("")}}\n`;

/** For the Vita. */
export function compileCg(m: Material & { link: Link }): CgMaterial {
  const { slots, pixels, strides, biases, blend, depth, shape, ...write } = stages(m, 10), attributes = write.attributes.map(({ register, ...a }) => a), fs = write.fragment(), vs = write.vertex();
  const inputs = [...slots.map(input), ...(pixels ? ["float4 pixel : WPOS"] : []), ...[...fs.samplers].map((s) => `uniform sampler2D s_${identifier(s)}`), ...arrays(fs.f, fs.h)];
  const outputs = [...attributes.map((a) => `${vector("float", a.size)} a_${a.name}`), ...arrays(vs.f, vs.h), "out float4 clip : POSITION", ...slots.map((s, n) => `out ${input(s, n)}`)];
  return {
    name: m.name, attributes, strides, slots, blend, depth, shape,
    vertex: { source: program("void", outputs, "", vs.lines), f: vs.f, h: vs.h, cost: vs.cost },
    fragment: { source: program("half4", inputs, " : COLOR", fs.lines), f: fs.f, h: fs.h, cost: fs.cost },
    samplers: [...fs.samplers].map((name) => ({ name, bias: [...(biases.get(name) ?? [0])][0]! })),
  };
}

export interface RsxMaterial {
  name: string;
  /** For ThreeRT's console/ps3, beside its engine.cg. */
  vertex: string;
  fragment: string;
  /** ATTR n of a vertex, and where it is in it: in its own bytes, or, for what bends, from 1 in one of the poses that the program
   *  goes between. */
  attributes: { name: string; register: number; key: number; offset: number; format: Attribute["format"]; size: number }[];
  stride: number;
  /** Bytes that a vertex has in each pose, 0 for what is stiff. */
  posed: number;
  /** The units of its textures, 0 to 7, by name. */
  samplers: Record<string, number>;
  /** The uniforms it reads, for all draws of a picture. The app sets p_NAME. */
  params: string[];
  blend: CgMaterial["blend"];
  depth: boolean;
  /** Operations on vectors, a measure of the programs' length. */
  cost: { vertex: number; fragment: number };
}
/** What ThreeRT's console/ps3 gives every program by itself: a pixel of the picture, and how far a metre above its mirror goes. */
const RENDERER: Record<string, [name: string, part: string]> = {
  // Rows from where the eye is to the picture of depths as the sun sees them, `sunlit` (scene.c, `draw_shadows`).
  ...Object.fromEntries([0, 1, 2, 3, 4].flatMap((row) => [..."xyzw"].map((part) => [`cast${row}.${part}`, [`e_cast[${row}]`, part]]))),
  "screen.invX": ["e_screen", "x"], "screen.invY": ["e_screen", "y"], "lowered.x": ["e_screen", "z"], "lowered.y": ["e_screen", "w"] };
/** The units of the pictures that the renderer itself draws. */
const PICTURES: Record<string, number> = { sunlit: 8, mirror: 9, soft: 10, over: 11 };
/** For the RSX. What the renderer knows of a part and of the eye is `unit`, `offset` and `camera`; everything else is a
 *  parameter of the app's. `place` says what the vertices are: those of a still part, that has four values of its own as `part`, of a sky all around the eye, or of a
 *  node, that has a matrix. Its materials go by its own axes, and find its four values as `node0` to `node3`. One that bends
 *  has a stream for each pose, all alike, before the one of what stays the same, and finds as `poses` how much it has of
 *  them. A texture
 *  called `over` is the one of all shadows around the eye, from above, and a node's program that draws a `shadow` into that counts
 *  `offset` from the ground below it: so far that is below the node's own origin. `sunlit` is what the sun sees, near the eye
 *  and farther, and `cast0` to `cast2` lead from a place as seen from the eye into it, along a node's own axes too. One
 *  called `mirror` is the picture of what the view's plane mirrors, and a program that is `mirrored` draws into that: it
 *  leaves out what is below the plane. `soft` is that picture as something rough mirrors it. A `sheet` is all of a picture, made
 *  from one other: the renderer has the vertices for that. A surface's own `map` has the first unit and its `relief` the last, so
 *  that its simpler programs find all in the same places. */
export function compileRsx(m: Material & { link: Link }, place: "part" | "sky" | "node" | "shadow" | "sheet" = "part", mirrored = false): RsxMaterial {
  const still = place === "part" || place === "sky" || place === "sheet";
  const { slots, pixels, attributes, strides, blend, depth, shape, moved, ...write } = stages(m, 8, true, !still ? /^(node[0-3]|poses)\./ : undefined);
  const stride = strides.pop()!, posed = strides[0] ?? 0;
  if (shape !== "triangles" || (posed && (still || strides.some((s) => s !== posed)))) throw new Error(`${m.name}: the PS3 draws triangles, of vertices in one row, or of a node with poses that are all alike`);
  const params = new Set<string>();
  const named = (own: Record<string, string>) => {
    const used = new Set<string>(), get: Named = (key) => {
      const [name, part = "x"] = key.split(".") as [string, string?], known = RENDERER[key];
      if (own[name]) return [own[name], part];
      if (known) { used.add(known[0]); return known; }
      if (!/^[xyzw]$/.test(part) || !/^\w+$/.test(name)) throw new Error(`${m.name}: the PS3 has no uniform ${key}`);
      params.add(name);
      used.add(`p_${name}`);
      return [`p_${name}`, part];
    };
    return { get, declared: () => [...new Set([...used].map((n) => n.replace(/^e_cast\[\d\]$/, "e_cast[5]")))].map((n) => `uniform float4 ${n};\n`).join("") };
  };
  const values: Record<string, string> = !still ? { ...Object.fromEntries([0, 1, 2, 3].map((k) => [`node${k}`, `o[${4 + k}]`])), poses: "o[8]", ...Object.fromEntries([0, 1, 2].map((k) => [`cast${k}`, `o[${10 + k}]`])) } : { part: "o[4]" };
  const v = named({ unit: "o[0].wwww", offset: "offset", camera: "e_eye", ...values }), f = named({});
  const vs = write.vertex(v.get), fs = write.fragment(f.get), all = [...fs.samplers], own = all.filter((s) => !(s in PICTURES) && s !== "relief").sort((a, b) => Number(b === "map") - Number(a === "map"));
  if (own.length > 7) throw new Error(`${m.name}: ${own.length} textures, not 7`);
  const samplers = Object.fromEntries([...own.map((s, n) => [s, n]), ...(all.includes("relief") ? [["relief", 7]] : [])]);
  // The place is worked out in one way in all programs, or the passes would not agree on what is in front.
  const local = `part_position(${moved ? "moved" : "a_position.xyz"})`, way = still ? local : `node_point(${local})`;
  const outputs = [...attributes.map((a) => `${a.name === "position" ? "float4" : vector("float", a.size)} a_${a.name} : ATTR${a.register}`), "out float4 clip : POSITION", ...slots.map((s, n) => `out ${input(s, n)}`), ...(mirrored ? ["out float above : CLP0"] : [])];
  const vertex = program("void", outputs, "", [
    place === "shadow" ? "float3 offset = O_CENTER + float3(0, o[9].x, 0);" : `float3 offset = O_CENTER - ${still ? "e_eye.xyz" : "node_own(e_eye.xyz)"};`, ...vs.lines,
    ...(place === "sky" ? [`clip = project(e_eye.xyz + ${way} * 100);`, "clip.z = clip.w * 0.99999;"] : [`clip = project(${way});`]),
    // The sky has no place that could be below it.
    ...(mirrored ? [place === "sky" ? "above = 1;" : `above = over_mirror(${way});`] : []),
  ]);
  if (place === "sheet" && (slots.length || all.length !== 1)) throw new Error(`${m.name}: more than one picture`);
  const inputs = [...slots.map(input), ...(pixels ? ["float4 pixel : WPOS"] : []), ...all.map((s) => `uniform sampler2D s_${identifier(s)} : TEXUNIT${place === "sheet" ? 0 : PICTURES[s] ?? samplers[s]}`)];
  return {
    name: m.name, stride, posed, samplers, blend, depth, cost: { vertex: vs.cost, fragment: fs.cost },
    vertex: place === "sheet" ? "" : `#define VERTEX\n#include "engine.cg"\n${mirrored ? '#include "mirror.cg"\n' : ""}${v.declared()}${vertex}`, fragment: `${f.declared()}${program("half4", inputs, " : COLOR", fs.lines)}`,
    attributes: attributes.map(({ name, stream, offset, format, size, register }) => ({ name, register, key: posed && stream < strides.length ? stream + 1 : 0, offset, format, size })), params: [...params],
  };
}
const FORMATS: Attribute["format"][] = ["f32", "f16", "i16", "i16n", "u8", "u8n"];
/** The file the Vita's runtime reads: little-endian 32-bit words, with text and
 *  GXP programs padded to whole ones. A component of a uniform is a pair as in
 *  `bundle` of material.ts: 0 and a constant, 1 and a name's index, 5 and a step's. */
export function bundleCg(materials: { material: CgMaterial; vertex: Uint8Array; fragment: Uint8Array }[]): Uint8Array {
  const words: number[] = [], names: string[] = [];
  const name = (key: string) => { let at = names.indexOf(key); if (at < 0) at = names.push(key) - 1; return at; };
  const bytes = (b: Uint8Array) => {
    words.push(b.length);
    for (let n = 0; n < b.length; n += 4) words.push(((b[n] ?? 0) | ((b[n + 1] ?? 0) << 8) | ((b[n + 2] ?? 0) << 16) | ((b[n + 3] ?? 0) << 24)) >>> 0);
  };
  const text = (s: string) => bytes(new TextEncoder().encode(s));
  const stage = ({ f, h }: CgStage, gxp: Uint8Array) => {
    const steps = new Steps(), argument = (a: Argument): [number, number] => ("word" in a ? [0, a.word] : "name" in a ? [1, name(a.name)] : [5, a.step]);
    for (const keys of [f, h]) {
      words.push(keys.length);
      for (const key of keys) {
        if (key === undefined) words.push(0, 0);
        else if (key.startsWith("=")) words.push(...argument(steps.add(key.slice(1))));
        else if (key.startsWith("const:")) words.push(0, Number(key.slice(6)));
        else words.push(1, name(key));
      }
    }
    words.push(steps.list.length);
    for (const { op, args } of steps.list) words.push(op, args.length, ...args.flatMap(argument));
    bytes(gxp);
  };
  words.push(0x314d5847, 1, materials.length);
  for (const { material: m, vertex, fragment } of materials) {
    text(m.name);
    words.push(["none", "premultiplied", "add"].indexOf(m.blend), m.depth ? 1 : 0, m.shape === "lines" ? 1 : 0, m.strides.length, ...m.strides, m.attributes.length);
    for (const a of m.attributes) { text(`a_${identifier(a.name)}`); words.push(a.stream, a.offset, FORMATS.indexOf(a.format), a.size); }
    words.push(m.samplers.length);
    for (const s of m.samplers) { text(`s_${identifier(s.name)}`); words.push(name(s.name), new Uint32Array(new Float32Array([s.bias]).buffer)[0]!); }
    stage(m.vertex, vertex);
    stage(m.fragment, fragment);
  }
  words.push(names.length);
  names.forEach(text);
  return new Uint8Array(new Uint32Array(words).buffer);
}
/** The graph's vectors of which all components matter to `roots`. */
function live(g: Graph, roots: Node[]): Node[][] {
  const seen = new Set<Node>();
  roots.forEach((r) => reach(r, seen));
  return [...new Map(g.vectors.filter((v) => v.every((n) => seen.has(n))).map((v) => [v.map((n) => n.id).join(), v])).values()];
}
function reach(n: Node, seen = new Set<Node>()): Set<Node> { if (!seen.has(n)) { seen.add(n); n.args.forEach((a) => reach(a, seen)); } return seen; }
function fail(text: string): never { throw new Error(text); }
