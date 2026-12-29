// Operations of the two ALUs over virtual registers, from the graph.
import { type AddOp, type Cond, type MulOp, type Sig, SMALL_IMM, type Unpack, W } from "./isa.ts";
import { Graph, hoist, isAdd, isMul, type Node } from "./hir.ts";

export type Operand =
  | { k: "v"; v: number; un?: Unpack }
  | { k: "c"; word: number }
  | { k: "u"; key: string }
  | { k: "vary"; key: string }
  | { k: "r5" }
  | { k: "x" } | { k: "y" } | { k: "rev" } | { k: "vpm" };

export interface Op {
  id: number;
  /** The ALUs that can do it, with the opcode there. */
  add?: AddOp;
  mul?: MulOp;
  src: Operand[];
  /** A virtual register, or a peripheral's write address. */
  dst?: number;
  out?: number;
  /** The write port, where the two ports of address `out` differ. */
  port?: "a" | "b";
  cond?: Cond;
  /** The flags it sets, and the flags its condition reads: ids of the setter. */
  sf?: boolean;
  flags?: number;
  /** Writes this byte or half of `dst`. */
  pack?: { mul: boolean; code: number };
  sig?: Sig;
  /** Texture operations: which request they belong to. Requests are written one
   *  after another, and their texels load in the same order. */
  request?: number;
  /** Uniform a texture write takes. */
  config?: string;
  /** Results arrive in r4. */
  r4?: boolean;
  after: number[];
  phase: number;
  note?: string;
}
export interface Program {
  ops: Op[];
  regs: number;
  /** Registers with a value at the start. */
  start: Map<number, { file: "a" | "b"; n: number }>;
  phases: number;
  kind: "fragment" | "vertex";
  /** Texture requests per phase, for the FIFO. */
  textures: number;
}

export interface FragmentOutputs {
  /** rgba8888. */
  color?: Node;
  /** Fixed point 24-bit; undefined writes no depth. */
  depth?: Node;
  /** The pixel stays when `cond` holds for the flags of `test`. */
  keep?: { test: Node; cond: Cond };
  /** Mixes `color` with the tile buffer, sample by sample: what is there times
   *  `keep` (four equal bytes; all of it if absent) plus the colour. */
  blend?: { keep?: Node; samples: 1 | 4 };
  /** Varyings that come before all others, read or not. */
  own?: string[];
}
export interface VertexOutputs { rows: Node[]; attributes: string[] }

/** `x op x = x`. A part of a register reads as a float only in a float operation. */
const copy = (src: Operand): { add: AddOp; mul?: MulOp } => (src.k === "v" && src.un ? { add: "fmax" } : { add: "or", mul: "v8min" });

class Builder {
  ops: Op[] = [];
  regs = 0;
  start = new Map<number, { file: "a" | "b"; n: number }>();
  private value = new Map<Node, Operand>();
  private uses = new Map<Node, number>();
  /** The last of the varyings that come first. */
  private first: number[] = [];
  textures = 0;
  constructor(readonly g: Graph, readonly kind: "fragment" | "vertex", readonly split = false) {}

  count(roots: Node[]): void {
    const walk = (n: Node) => {
      const seen = this.uses.get(n) ?? 0;
      this.uses.set(n, seen + 1);
      if (!seen) n.args.forEach(walk);
    };
    roots.forEach(walk);
  }
  reg(): number { return this.regs++; }
  /** An instruction reads one uniform, and a texture write takes one itself. */
  private legal(src: Operand[], config: boolean): Operand[] {
    const word = (s: Operand) => (s.k === "u" ? s.key : s.k === "c" && !SMALL_IMM.has(s.word) ? `const:${s.word}` : undefined);
    let taken: string | undefined;
    const small = src.filter((s) => s.k === "c" && SMALL_IMM.has(s.word)).map((s) => (s as { word: number }).word);
    let part: string | undefined;
    return src.map((s, index) => {
      // One unpack per instruction: a second one goes through a register.
      if (s.k === "v" && s.un) {
        const mine = `${s.v}.${s.un}`;
        if (part !== undefined && part !== mine) {
          const dst = this.reg();
          this.op({ mul: "fmul", src: [s, { k: "c", word: 0x3f800000 }], dst });
          return { k: "v", v: dst };
        }
        part = mine;
      }
      const key = word(s);
      const clash = key !== undefined ? config || (taken !== undefined && taken !== key) : index > 0 && s.k === "c" && small[0] !== s.word;
      if (key !== undefined && !clash) taken = key;
      if (!clash) return s;
      const dst = this.reg();
      this.mov(s, dst);
      return { k: "v", v: dst };
    });
  }
  /** Reads the varyings the rasteriser puts before a point's or a line's. */
  own(keys: string[]): void {
    for (const key of keys) {
      const n = this.g.varying(key);
      if (this.uses.has(n)) this.read(n);
      else this.op({ mul: "v8min", src: [{ k: "vary", key }, { k: "vary", key }], out: W.nop, after: this.first, note: "unread" });
      this.first = [this.ops.findLast((op) => op.src.some((s) => s.k === "vary"))!.id];
    }
  }
  op(o: Omit<Op, "id" | "after" | "phase"> & { after?: number[] }): Op {
    o = { ...o, src: this.legal(o.src, !!o.config) };
    const made: Op = { phase: 0, ...o, id: this.ops.length, after: o.after ?? [] };
    this.ops.push(made);
    return made;
  }
  mov(src: Operand, dst: number, rest: Partial<Op> = {}): Op {
    return this.op({ ...copy(src), src: [src, src], dst, ...rest });
  }
  /** A value the ALUs can read. */
  read(n: Node): Operand {
    const known = this.value.get(n);
    if (known) return known;
    const v = this.lower(n);
    this.value.set(n, v);
    return v;
  }
  /** `n` computed into the peripheral at `out`, in one operation if it can be. */
  write(n: Node, out: number, rest: Partial<Op> = {}): Op {
    if (!this.value.has(n) && (this.uses.get(n) ?? 0) <= 1 && (isAdd(n.op) || isMul(n.op))) {
      const src = n.args.map((a) => this.read(a));
      return this.op({ ...(isAdd(n.op) ? { add: n.op as AddOp } : { mul: n.op as MulOp }), src, out, ...rest });
    }
    const src = this.read(n);
    return this.op({ ...copy(src), src: [src, src], out, ...rest });
  }
  private lower(n: Node): Operand {
    switch (n.op) {
      case "const": return { k: "c", word: n.word! };
      case "uniform": return { k: "u", key: n.key! };
      case "x": case "y": case "rev": {
        const dst = this.reg();
        this.mov({ k: n.op }, dst);
        return { k: "v", v: dst };
      }
      case "w": case "z": {
        const dst = this.reg();
        this.start.set(dst, { file: n.op === "w" ? "a" : "b", n: 15 });
        return { k: "v", v: dst };
      }
      case "varying": {
        const w = this.read(this.g.leaf("w"));
        const part = this.reg(), dst = this.reg();
        const read = this.op({ mul: "fmul", src: [{ k: "vary", key: n.key! }, w], dst: part, after: this.first });
        this.op({ add: "fadd", src: [{ k: "v", v: part }, { k: "r5" }], dst, after: [read.id] });
        return { k: "v", v: dst };
      }
      case "flat": {
        const dst = this.reg();
        const read = this.op({ mul: "v8min", src: [{ k: "vary", key: n.key! }, { k: "vary", key: n.key! }], out: W.nop });
        this.mov({ k: "r5" }, dst, { after: [read.id] });
        return { k: "v", v: dst };
      }
      case "unpack": {
        const inner = this.read(n.args[0]!);
        if (inner.k !== "v") throw new Error("unpack of a value that is not a register");
        return { ...inner, un: n.part as Unpack };
      }
      case "tex": {
        const [s, t, b] = n.args;
        if (n.part === "depth") throw new Error(`${n.key}: this GPU compares no depths in a texture`);
        const requests: Op[] = [];
        const request = this.textures++;
        // The coordinates' configuration words follow the order of the writes.
        requests.push(this.write(t!, W.t0t, { request, config: `tex0:${n.key}` }));
        if (b) requests.push(this.write(b, W.t0b, { request, config: `tex1:${n.key}`, after: [requests[0]!.id] }));
        requests.push(this.write(s!, W.t0s, { request, config: b ? (n.part === "level" ? "const:1073741825" : `tex2:${n.key}`) : `tex1:${n.key}`, after: requests.map((r) => r.id) }));
        const dst = this.reg();
        this.op({ src: [], dst, sig: "ldtmu0", request, r4: true, after: [requests.at(-1)!.id], note: n.key });
        return { k: "v", v: dst };
      }
      case "recip": case "recipsqrt": case "exp": case "log": {
        const dst = this.reg();
        this.write(n.args[0]!, W[n.op], { dst, r4: true });
        return { k: "v", v: dst };
      }
      case "pack8": {
        const dst = this.reg();
        [...n.part!].forEach((part, index) => {
          const pack = { mul: true, code: part === "*" ? 3 : 4 + "abcd".indexOf(part) };
          const c = n.args[index]!;
          // The MUL ALU saturates as it packs, so a clamp before it is not needed.
          const bare = this.unclamped(c);
          if (bare.op === "fmul" && !this.value.has(bare) && (this.uses.get(bare) ?? 0) <= 1 && !(this.split && bare.args.some((a) => a.op === "unpack"))) this.op({ mul: "fmul", src: bare.args.map((a) => this.read(a)), dst, pack });
          else {
            let src = this.read(bare);
            if (this.split && src.k === "v" && src.un) {
              const whole = this.reg();
              this.op({ mul: "fmul", src: [src, { k: "c", word: 0x3f800000 }], dst: whole });
              src = { k: "v", v: whole };
            }
            this.op({ mul: "fmul", src: [src, { k: "c", word: 0x3f800000 }], dst, pack });
          }
        });
        return { k: "v", v: dst };
      }
      case "pack16": {
        const dst = this.reg();
        n.args.forEach((c, index) => {
          const pack = { mul: false, code: 1 + index };
          if ((isAdd(c.op) || isMul(c.op)) && !this.value.has(c) && (this.uses.get(c) ?? 0) <= 1) {
            this.op({ ...(isAdd(c.op) ? { add: c.op as AddOp } : { mul: c.op as MulOp }), src: c.args.map((a) => this.read(a)), dst, pack });
          } else this.op({ add: "fadd", src: [this.read(c), { k: "c", word: 0 }], dst, pack });
        });
        return { k: "v", v: dst };
      }
      case "ftoi16": {
        // Two integers as halves of one word.
        const dst = this.reg();
        n.args.forEach((c, index) => this.op({ add: "ftoi", src: [this.read(c), { k: "c", word: 0 }], dst, pack: { mul: false, code: 1 + index } }));
        return { k: "v", v: dst };
      }
      case "select": {
        const [test, a, b] = n.args;
        const dst = this.reg();
        const flags = this.flags(test!);
        const first = this.into(b!, dst);
        this.into(a!, dst, { cond: n.cond, flags, after: [first] });
        return { k: "v", v: dst };
      }
    }
    if (!isAdd(n.op) && !isMul(n.op)) throw new Error(`no lowering for ${n.op}`);
    const src = n.args.map((a) => this.read(a));
    if (src.length === 1) src.push({ k: "c", word: 0 });
    const dst = this.reg();
    this.op({ ...(isAdd(n.op) ? { add: n.op as AddOp } : {}), ...(isMul(n.op) ? { mul: n.op as MulOp } : {}), src, dst });
    return { k: "v", v: dst };
  }
  private unclamped(n: Node): Node {
    if (n.op === "fmin" && this.g.value(n.args[1]!) === 1 && !this.value.has(n)) return this.unclamped(n.args[0]!);
    if (n.op === "fmax" && this.g.value(n.args[1]!) === 0 && !this.value.has(n)) return this.unclamped(n.args[0]!);
    return n;
  }
  private into(n: Node, dst: number, rest: Partial<Op> = {}): number {
    if (!this.value.has(n) && (this.uses.get(n) ?? 0) <= 1 && (isAdd(n.op) || isMul(n.op))) {
      const src = n.args.map((a) => this.read(a));
      if (src.length === 1) src.push({ k: "c", word: 0 });
      return this.op({ ...(isAdd(n.op) ? { add: n.op as AddOp } : { mul: n.op as MulOp }), src, dst, ...rest }).id;
    }
    return this.mov(this.read(n), dst, rest).id;
  }
  flags(test: Node): number {
    if (isAdd(test.op) && !this.value.has(test) && (this.uses.get(test) ?? 0) <= 1) {
      const src = test.args.map((a) => this.read(a));
      if (src.length === 1) src.push({ k: "c", word: 0 });
      return this.op({ add: test.op as AddOp, src, out: W.nop, sf: true }).id;
    }
    const src = this.read(test);
    return this.op({ ...copy(src), src: [src, src], out: W.nop, sf: true }).id;
  }
}

/** A texel unpacked by operations that also pack has to stay in r4 until they
 *  are done, so the other users of r4 come before its load. False when one of
 *  them needs the texel itself. */
function orderR4(ops: Op[]): boolean {
  for (const load of ops) {
    if (!load.sig) continue;
    if (!ops.some((op) => op.pack?.mul && op.src.some((s) => s.k === "v" && s.v === load.dst && s.un))) continue;
    const below = new Set<Op>([load]);
    for (const op of ops) {
      if (op.after.some((id) => below.has(ops[id]!)) || (op.flags !== undefined && below.has(ops[op.flags]!)) || op.src.some((s) => s.k === "v" && [...below].some((b) => b.dst === s.v))) below.add(op);
    }
    for (const op of ops) {
      if (!op.r4 || op === load || op.sig === "loadc") continue;
      if (below.has(op)) return false;
      if (op.sig && op.id > load.id) return false;
      load.after.push(op.id);
    }
  }
  return true;
}

/** Operations after everything they need, numbered in that order. */
function sorted(ops: Op[]): Op[] {
  const defs = new Map<number, Op[]>();
  for (const op of ops) if (op.dst !== undefined) defs.set(op.dst, [...(defs.get(op.dst) ?? []), op]);
  const out: Op[] = [], state = new Map<Op, number>();
  const visit = (op: Op) => {
    if (state.get(op) === 2) return;
    if (state.get(op) === 1) throw new Error("operations depend on each other");
    state.set(op, 1);
    for (const id of op.after) visit(ops[id]!);
    if (op.flags !== undefined) visit(ops[op.flags]!);
    for (const s of op.src) if (s.k === "v") defs.get(s.v)?.forEach(visit);
    state.set(op, 2);
    out.push(op);
  };
  ops.forEach(visit);
  const id = new Map(out.map((op, n) => [op.id, n]));
  return out.map((op, n) => ({ ...op, id: n, after: op.after.map((x) => id.get(x)!), ...(op.flags !== undefined ? { flags: id.get(op.flags)! } : {}) }));
}

/** Phases: an operation runs as late as its users allow, so few values cross a
 *  thread switch. A texel loads one phase after its request. */
function assignPhases(ops: Op[]): number {
  const defs = new Map<number, Op[]>();
  for (const op of ops) if (op.dst !== undefined) defs.set(op.dst, [...(defs.get(op.dst) ?? []), op]);
  const before = (op: Op): Op[] => [
    ...op.after.map((id) => ops[id]!),
    ...(op.flags !== undefined ? [ops[op.flags]!] : []),
    ...op.src.flatMap((s) => (s.k === "v" ? defs.get(s.v) ?? [] : [])),
  ];
  const load = (op: Op) => (op.sig === "ldtmu0" || op.sig === "ldtmu1" ? 1 : 0);
  const early = new Map<Op, number>();
  for (const op of ops) early.set(op, before(op).reduce((phase, b) => Math.max(phase, early.get(b)! + load(op)), 0));
  const last = Math.max(0, ...early.values());
  for (const op of ops) op.phase = last;
  for (let n = ops.length - 1; n >= 0; n--) {
    const op = ops[n]!;
    for (const b of before(op)) b.phase = Math.min(b.phase, op.phase - load(op));
  }
  // Loads happen right after their request's phase, and results written in
  // parts stay together.
  spreadRequests(ops, ops.filter(load), early, last);
  for (const op of ops) if (load(op)) op.phase = early.get(op)!;
  for (let changed = true; changed; ) {
    changed = false;
    for (const op of ops) for (const b of before(op)) if (b.phase > op.phase - load(op)) { b.phase = op.phase - load(op); changed = true; }
  }
  return last + 1;
}

/** What a TMU's FIFO holds for one thread: requests, and slots for the s, t and
 *  b they write. More than that stops the block for good. One program alone on
 *  its QPU has twice as much. */
export const FIFO = { requests: 2, slots: 4 };
/** Slots each request takes. */
export const slotsOf = (ops: Op[]): Map<number, number> => {
  const slots = new Map<number, number>();
  for (const op of ops) if (op.request !== undefined && !op.sig) slots.set(op.request, (slots.get(op.request) ?? 0) + 1);
  return slots;
};
/** The TMU for each request of a phase, by its slots: one after the other from
 *  `first` on, or as evenly as it goes. Undefined when a FIFO would overflow. */
function units(slots: number[], first: number): number[] | undefined {
  const load = (way: number[]) => [0, 1].map((u) => {
    const mine = slots.filter((_, n) => way[n] === u);
    return mine.length > FIFO.requests ? Infinity : mine.reduce((a, b) => a + b, 0);
  });
  const worst = (way: number[]) => Math.max(...load(way));
  const turns = slots.map((_, n) => (n + first) % 2);
  if (worst(turns) <= FIFO.slots) return turns;
  if (slots.length > FIFO.requests * 2) return;
  const ways = Array.from({ length: 1 << slots.length }, (_, bits) => slots.map((_, n) => (bits >> n) & 1)).sort((a, b) => worst(a) - worst(b));
  return worst(ways[0]!) <= FIFO.slots ? ways[0] : undefined;
}
/** Requests that do not fit into a phase's FIFOs wait for the next one, if the
 *  users of their texels let them. `early` has the phase of each load. */
function spreadRequests(ops: Op[], loads: Op[], early: Map<Op, number>, last: number): void {
  const slots = slotsOf(ops);
  for (let phase = 1; phase <= last; phase++) {
    for (;;) {
      const here = loads.filter((op) => early.get(op) === phase);
      const need = here.map((op) => slots.get(op.request!)!);
      if (units(need, phase - 1)) break;
      const free = here.filter((op) => op.phase > phase);
      const enough = free.filter((op) => units(need.filter((_, n) => here[n] !== op), phase - 1));
      const next = enough[0] ?? free[0];
      if (!next) break;
      early.set(next, phase + 1);
    }
  }
}
/** Each of a slice's two TMUs has a FIFO and a cache of its own: the requests of
 *  a phase take turns. */
function shareUnits(ops: Op[]): void {
  const slots = slotsOf(ops), phases = new Map<number, number[]>(), second = new Set<number>();
  for (const op of ops) if (op.out === W.t0s) phases.set(op.phase, [...(phases.get(op.phase) ?? []), op.request!]);
  for (const [phase, requests] of phases) {
    const way = units(requests.map((r) => slots.get(r)!), phase) ?? requests.map((_, n) => (n + phase) % 2);
    requests.forEach((r, n) => way[n] && second.add(r));
  }
  for (const op of ops) {
    if (op.request === undefined || !second.has(op.request)) continue;
    if (op.sig) op.sig = "ldtmu1";
    else op.out = op.out! + W.t1s - W.t0s;
  }
}

export function fragment(g: Graph, all: FragmentOutputs): Program {
  const list = [all.color, all.depth, all.keep?.test, all.blend?.keep];
  const once = hoist(g, list.filter((n): n is Node => !!n));
  const [color, depth, test, keep] = list.map((n) => (n ? once.shift() : undefined));
  const out: FragmentOutputs = { own: all.own, color, depth, keep: all.keep && { ...all.keep, test: test! }, blend: all.blend && { ...all.blend, keep } };
  return build(g, out, false) ?? build(g, out, true)!;
}
function build(g: Graph, out: FragmentOutputs, split: boolean): Program | undefined {
  const b = new Builder(g, "fragment", split);
  const roots = [out.color, out.depth, out.keep?.test, out.blend?.keep].filter((n): n is Node => !!n);
  b.count(roots);
  b.own(out.own ?? []);
  const color = out.color ? b.read(out.color) : undefined;
  const share = out.blend?.keep ? b.read(out.blend.keep) : undefined;
  const depth = out.depth ? b.read(out.depth) : undefined;
  const keep = out.keep ? { flags: b.flags(out.keep.test), cond: out.keep.cond } : {};
  const after: number[] = [];
  if (depth) after.push(b.mov(depth, undefined as never, { out: W.z, dst: undefined, ...keep }).id);
  const source: Operand = color ?? { k: "c", word: 0 };
  if (out.blend) {
    // Samples are read in a fixed order and written in the same one. The first
    // read locks the pixel, so everything else is done before it.
    const made = b.ops.filter((op) => op.dst !== undefined && [source, share].some((s) => s?.k === "v" && s.v === op.dst)).map((op) => op.id);
    let read = [...after, ...made], written = after;
    for (let n = 0; n < out.blend.samples; n++) {
      const tile = b.reg();
      read = [b.op({ src: [], dst: tile, sig: "loadc", r4: true, after: read }).id];
      let there: Operand = { k: "v", v: tile };
      if (share) {
        const left = b.reg();
        b.op({ mul: "v8muld", src: [there, share], dst: left });
        there = { k: "v", v: left };
      }
      written = [b.op({ add: "v8adds", mul: "v8adds", src: [there, source], out: W.colorMs, ...keep, after: written }).id];
    }
  } else b.op({ add: "or", mul: "v8min", src: [source, source], out: W.color, ...keep, after });
  if (b.textures > 1) {
    // Two of a slice's QPUs would exchange the TMUs, and both caches hold every
    // texture. This keeps each texture in one.
    const one: Operand = { k: "c", word: 1 };
    const fixed = b.op({ add: "or", mul: "v8min", src: [one, one], out: W.noswap, note: "noswap" });
    for (const op of b.ops) if (op.out !== undefined && op.out >= W.t0s) op.after.push(fixed.id);
  }
  if (!orderR4(b.ops)) return;
  const ops = sorted(b.ops);
  const phases = assignPhases(ops);
  shareUnits(ops);
  return { ops, regs: b.regs, start: b.start, phases, kind: "fragment", textures: b.textures };
}

export function vertex(g: Graph, out: VertexOutputs): Program {
  const b = new Builder(g, "vertex");
  const rows = hoist(g, out.rows);
  b.count(rows);
  // The attributes come from the VPM in their order in memory.
  const setup = b.op({ add: "or", mul: "v8min", src: [{ k: "u", key: "vpm:read" }, { k: "u", key: "vpm:read" }], out: W.vpmSetup, port: "a", note: "read" });
  let last = setup.id;
  for (const key of out.attributes) {
    const node = g.attribute(key);
    const dst = b.reg();
    last = b.mov({ k: "vpm" }, dst, { after: [last], note: key }).id;
    (b as unknown as { value: Map<Node, Operand> }).value.set(node, { k: "v", v: dst });
  }
  let at = b.op({ add: "or", mul: "v8min", src: [{ k: "u", key: "vpm:write" }, { k: "u", key: "vpm:write" }], out: W.vpmSetup, port: "b", note: "write" }).id;
  for (const row of rows) at = b.write(row, W.vpm, { after: [at] }).id;
  return { ops: b.ops, regs: b.regs, start: b.start, phases: 1, kind: "vertex", textures: 0 };
}
