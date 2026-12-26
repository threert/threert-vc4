// Scheduling and register allocation in one pass, many times. A trial walks
// forward one instruction at a time, fills both ALUs with ready operations and
// gives each result a place: an accumulator, a register of file A or B. The
// order of the ready operations is their critical path plus noise; the shortest
// of all trials is the program. Compilation is offline, so trials are cheap.
import { type Inst, MUX_A, MUX_B, R, type Sig, SMALL_IMM, UNPACK, W } from "./isa.ts";
import { FIFO, slotsOf, type Op, type Operand, type Program } from "./lir.ts";

export interface Options {
  /** Two threads per QPU: 16 registers of each file, a switch per texture phase. */
  threaded?: boolean;
  trials?: number;
  seed?: number;
  /** Instructions between a texture request and its texel in the estimate for a
   *  program without threads. */
  textureLatency?: number;
}
export interface Compiled {
  code: Inst[];
  /** What each word of the uniform stream is, in the order the program reads. */
  uniforms: string[];
  varyings: string[];
  threaded: boolean;
  /** Instructions, and with the estimated texture stalls. */
  length: number;
  estimate: number;
}

interface Loc { file: "acc" | "a" | "b" | "r4"; n: number; ready: number }
interface Slot {
  inst: Inst;
  aPlain: boolean; aUn: number; r4Plain: boolean; r4Un: number;
  packMul: number; packA: number;
  uniform?: string;
  peripheral: number;
  config: string[];
  varies?: string;
  ops: Op[];
  dsts: [number, Loc][];
}

class Rng {
  constructor(private s: number) {}
  next(): number {
    this.s = (this.s + 0x6d2b79f5) | 0;
    let t = Math.imul(this.s ^ (this.s >>> 15), 1 | this.s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
}

/** Erratum HW-2806: the result of a depth test that comes as a new thread's data
 *  arrives is written to another quad. This many instructions, from the depth to
 *  the one that ends the thread, keep them apart. */
const Z_GAP = 4;
const isTlb = (op: Op) => op.out === W.z || op.out === W.color || op.out === W.colorMs || op.sig === "loadc";
const isTmuWrite = (out: number | undefined) => out !== undefined && out >= W.t0s;
const isSfu = (out: number | undefined) => out !== undefined && out >= W.recip && out <= W.log;
/** The TMU of a request or of a load. */
const unit = (op: Op) => (op.sig === "ldtmu1" || (op.out !== undefined && op.out >= W.t1s) ? 1 : 0);
const isPeripheral = (op: Op) => isTlb(op) || isTmuWrite(op.out) || isSfu(op.out) || !!op.sig;

class Trial {
  t = 0;
  slots: Slot[] = [];
  loc = new Map<number, Loc>();
  acc: (number | undefined)[] = [undefined, undefined, undefined, undefined];
  fa: (number | undefined)[];
  fb: (number | undefined)[];
  usesLeft: number[];
  defsLeft: number[];
  done: Uint8Array;
  issued: Int32Array;
  left: number;
  r4Owner?: number;
  r4Due = -1;
  /** The varying read whose C is still to be used. */
  r5Reader?: number;
  flagsOwner?: number;
  flagsLeft = 0;
  phase = 0;
  /** The request being written, and the ones whose texels are to load. */
  openRequest?: number;
  /** What each TMU's receive FIFO will give, in order. */
  requests: number[][] = [[], []];
  uniforms: string[] = [];
  varyings: string[] = [];
  switches: number[] = [];
  stalls = 0;
  lastTexture: number[][] = [[], []];

  constructor(readonly p: Program, readonly info: Info, readonly o: Required<Options>, readonly rng: Rng, readonly noise: number) {
    const size = o.threaded ? 16 : 32;
    this.fa = Array(size).fill(undefined);
    this.fb = Array(size).fill(undefined);
    this.usesLeft = info.uses.slice();
    this.defsLeft = info.defs.slice();
    this.done = new Uint8Array(p.ops.length);
    this.issued = new Int32Array(p.ops.length).fill(-1);
    this.left = p.ops.length;
    for (const [v, at] of p.start) {
      this.loc.set(v, { file: at.file, n: at.n, ready: 0 });
      (at.file === "a" ? this.fa : this.fb)[at.n] = v;
      this.defsLeft[v] = 0;
    }
  }

  run(): Compiled | undefined {
    const { p, o } = this;
    const limit = p.ops.length * 4 + 64;
    let idle = 0;
    while (this.left > 0) {
      if (this.t > limit) return;
      if (o.threaded && this.phaseDone()) { if (!this.switchThread()) return; continue; }
      const slot = this.instruction();
      if (slot.ops.length === 0 && !slot.dsts.length) { if (++idle > 24 + o.textureLatency) return; } else idle = 0;
      this.commit(slot);
    }
    this.end();
    const code = this.slots.map((s) => s.inst);
    return { code, uniforms: this.uniforms, varyings: this.varyings, threaded: o.threaded, length: code.length, estimate: code.length + this.stalls };
  }

  /** What a trial that got stuck was waiting for. */
  stuck(): string {
    const at = (v: number) => { const l = this.loc.get(v); return l ? `v${v}@${l.file}${l.n}` : `v${v}@none(defs ${this.defsLeft[v]})`; };
    const waiting = this.p.ops.filter((op) => !this.done[op.id] && (!this.o.threaded || op.phase === this.phase)).slice(0, 12)
      .map((op) => `#${op.id} ${op.add ?? ""}/${op.mul ?? ""}${op.sig ?? ""} out=${op.out ?? "-"} dst=${op.dst ?? "-"} after=${op.after.filter((i) => this.issued[i]! < 0)} flags=${op.flags ?? "-"}${op.sf ? " sf" : ""} src=${op.src.map((s) => (s.k === "v" ? at(s.v) + (s.un ? `.${s.un}` : "") : s.k)).join(",")}`);
    return `t=${this.t} phase=${this.phase}/${this.p.phases} acc=${this.acc} r4=${this.r4Owner} uses=${this.r4Owner === undefined ? "" : this.usesLeft[this.r4Owner]} r5=${this.r5Reader} flags=${this.flagsOwner}:${this.flagsLeft} a=${this.fa.filter((x) => x !== undefined).length} b=${this.fb.filter((x) => x !== undefined).length}\n  ${waiting.join("\n  ")}`;
  }

  empty(): Slot {
    return { inst: {}, aPlain: false, aUn: 0, r4Plain: false, r4Un: 0, packMul: 0, packA: 0, peripheral: 0, config: [], ops: [], dsts: [] };
  }

  priority(op: Op): number {
    let score = this.info.height[op.id]! + this.rng.next() * this.noise;
    if (op.sig) score -= 3;
    if (isTmuWrite(op.out)) score += 6;
    // Reading the last use of values makes room.
    const pressure = this.fa.filter((v) => v !== undefined).length + this.fb.filter((v) => v !== undefined).length;
    const tight = pressure / (this.fa.length * 2);
    for (const s of op.src) if (s.k === "v" && this.usesLeft[s.v] === 1) score += 1 + 14 * Math.max(0, tight - 0.5);
    if (op.dst !== undefined && !this.loc.has(op.dst)) score -= 10 * Math.max(0, tight - 0.6);
    return score;
  }

  ready(op: Op): boolean {
    if (this.done[op.id]) return false;
    const { o } = this;
    if (o.threaded && op.phase !== this.phase) return false;
    for (const id of op.after) {
      const before = this.issued[id]!;
      if (before < 0) return false;
      const b = this.p.ops[id]!;
      if (b.out === W.vpmSetup && b.note === "read" ? this.t < before + 4 : this.t <= before && !(isTlb(b) && false)) return false;
      if (b.out === W.noswap && this.t < before + 3) return false;
      if (op.sig && !o.threaded && b.out !== undefined && this.t < before + 1) return false;
    }
    for (const s of op.src) {
      if (s.k !== "v") continue;
      if (this.defsLeft[s.v]! > 0) return false;
      const at = this.loc.get(s.v);
      if (!at || at.ready > this.t) return false;
    }
    if (op.flags !== undefined) {
      const at = this.issued[op.flags]!;
      if (at < 0 || at >= this.t || this.flagsOwner !== op.flags) return false;
    }
    if (op.request !== undefined) {
      if (op.sig ? this.requests[unit(op)]![0] !== op.request : this.openRequest !== undefined && this.openRequest !== op.request) return false;
    }
    if (op.sf && this.flagsOwner !== undefined && this.flagsLeft > 0) return false;
    if (op.sf && this.info.flagsAhead[op.id]!.some((id) => this.issued[id]! < 0)) return false;
    if (isTlb(op) && this.t < 2) return false;
    if (op.out === W.z && this.left > this.info.tail + Z_GAP * 2) return false;
    return true;
  }

  /** The best instruction for this cycle: a first operation and a second that
   *  fits beside it. */
  instruction(): Slot {
    const ready = this.p.ops.filter((op) => this.ready(op)).map((op) => ({ op, score: this.priority(op) })).sort((x, y) => y.score - x.score);
    let slot = this.empty();
    for (const { op } of ready) {
      const next = this.place(slot, op);
      if (!next) continue;
      slot = next;
      if (slot.inst.add && slot.inst.mul && (slot.inst.sig || slot.inst.imm !== undefined)) break;
    }
    // Moves that unblock: out of r4, or away from a port two operands share.
    if (!slot.inst.add || !slot.inst.mul) {
      for (const [v, to] of this.moves(ready.map((r) => r.op), slot)) {
        const next = this.placeMove(slot, v, to);
        if (next) { slot = next; if (slot.inst.add && slot.inst.mul) break; }
      }
    }
    return slot;
  }

  moves(ready: Op[], slot: Slot): [number, "any" | "a" | "b" | "acc"][] {
    const list: [number, "any" | "a" | "b" | "acc"][] = [];
    const v = this.r4Owner;
    if (v !== undefined && !this.info.r4only[v] && this.r4Due <= this.t && this.usesLeft[v]! > 0 && !slot.dsts.some(([d]) => d === v)) {
      // Someone else waits for r4, or the users are not near.
      const wanted = this.p.ops.some((op) => !this.done[op.id] && op.r4 && (!this.o.threaded || op.phase === this.phase) && this.waitsOnlyForR4(op));
      if (wanted || this.rng.next() < 0.15) list.push([v, this.info.unpacked[v] ? "a" : "any"]);
    }
    if (slot.ops.length === 0) {
      for (const op of ready) {
        const files = op.src.filter((s): s is Operand & { k: "v" } => s.k === "v").map((s) => ({ v: s.v, un: s.un, at: this.loc.get(s.v)! }));
        const [x, y] = files;
        if (x && y && x.v !== y.v && x.at.file === y.at.file && (x.at.file === "a" || x.at.file === "b")) list.push([x.un ? y.v : x.v, "acc"], [x.un ? y.v : x.v, x.at.file === "a" ? "b" : "a"]);
      }
    }
    return list;
  }
  waitsOnlyForR4(op: Op): boolean {
    return op.after.every((id) => this.issued[id]! >= 0) && op.src.every((s) => s.k !== "v" || (this.defsLeft[s.v] === 0 && this.loc.has(s.v)));
  }

  placeMove(slot: Slot, v: number, to: "any" | "a" | "b" | "acc" | "file"): Slot | undefined {
    const at = this.loc.get(v);
    if (!at || at.ready > this.t) return;
    const op: Op = { id: -1, add: "or", mul: "v8min", src: [{ k: "v", v }, { k: "v", v }], after: [], phase: this.phase, note: "move" };
    const crossing = this.info.lastPhase[v]! > this.phase && this.o.threaded;
    const targets: Loc[] = [];
    if ((to === "any" || to === "acc") && !crossing) targets.push(...this.freeAcc(slot));
    if (to === "any" || to === "file" || to === "a") targets.push(...this.freeReg("a", slot));
    if (to === "any" || to === "file" || to === "b") targets.push(...this.freeReg("b", slot));
    for (const target of targets) {
      if (target.file === at.file && target.n === at.n) continue;
      const next = this.encode(slot, op, target, v);
      if (next) return next;
    }
  }

  freeAcc(slot: Slot): Loc[] {
    const taken = new Set(slot.dsts.filter(([, l]) => l.file === "acc").map(([, l]) => l.n));
    const out: Loc[] = [];
    for (let n = 0; n < 4; n++) if ((this.acc[n] === undefined || this.dies(this.acc[n]!, slot)) && !taken.has(n)) out.push({ file: "acc", n, ready: this.t + 1 });
    return out;
  }
  freeReg(file: "a" | "b", slot: Slot): Loc[] {
    const regs = file === "a" ? this.fa : this.fb;
    if (slot.dsts.some(([, l]) => l.file === file)) return [];
    for (let n = 0; n < regs.length; n++) if (regs[n] === undefined || this.dies(regs[n]!, slot)) return [{ file, n, ready: this.t + 2 }];
    return [];
  }
  /** The slot's reads are the last ones of `v`. */
  dies(v: number, slot: Slot): boolean {
    if (this.usesLeft[v]! === 0) return true;
    let reads = 0;
    for (const op of slot.ops) for (const s of op.src) if (s.k === "v" && s.v === v) reads++;
    return reads > 0 && reads >= this.usesLeft[v]!;
  }

  place(slot: Slot, op: Op): Slot | undefined {
    if (op.sf && slot.ops.some((x) => x.sf || x.flags !== undefined)) { if (slot.ops.some((x) => x.sf)) return; }
    // Peripherals: one access per instruction.
    if (isPeripheral(op) && slot.peripheral > 0) {
      // A sample of the tile can be read while another one is written.
      const other = slot.ops.find(isPeripheral)!;
      if (slot.peripheral > 1 || !((op.sig === "loadc" && other.out === W.colorMs) || (op.out === W.colorMs && other.sig === "loadc"))) return;
    }
    if (op.sf && this.flagsOwner !== undefined && this.flagsLeft > slot.ops.filter((x) => x.flags === this.flagsOwner).length) return;
    // The flags come from the ADD ALU when it works.
    if (op.r4) {
      if (this.r4Due > this.t) return;
      const owner = this.r4Owner;
      if (owner !== undefined && this.usesLeft[owner]! > 0 && !(this.dies(owner, slot))) {
        return;
      }
      if (slot.dsts.some(([, l]) => l.file === "r4")) return;
    }
    if (op.sig) {
      if (slot.inst.sig || slot.inst.imm !== undefined) return;
      if (!this.o.threaded && op.sig !== "loadc") {
        const asked = Math.max(...op.after.map((id) => this.issued[id]!));
        if (this.t < asked + 2) return;
      }
      const next = this.copy(slot);
      next.inst.sig = op.sig;
      next.peripheral++;
      next.ops.push(op);
      next.dsts.push([op.dst!, { file: "r4", n: 4, ready: this.t + 1 }]);
      return next;
    }
    if (op.out === W.t0t || op.out === W.t1t) {
      const waiting = this.requests[unit(op)]!, alone = this.o.threaded ? 1 : 2;
      const slots = [...waiting, op.request!].reduce((sum, r) => sum + this.info.slots.get(r)!, 0);
      if (waiting.length >= FIFO.requests * alone || slots > FIFO.slots * alone) return;
    }
    if (op.r4) {
      const next = this.encode(slot, op, undefined);
      if (next) next.dsts.push([op.dst!, { file: "r4", n: 4, ready: this.t + 3 }]);
      return next;
    }
    if (op.dst === undefined) return this.encode(slot, op, undefined);
    const known = this.loc.get(op.dst);
    if (known) return this.encode(slot, op, { ...known, ready: this.t + (known.file === "acc" ? 1 : 2) });
    if (slot.dsts.some(([d]) => d === op.dst)) return;
    const v = op.dst;
    const crossing = this.o.threaded && this.info.lastPhase[v]! > this.phase;
    const needsA = this.info.unpacked[v] || (op.pack && !op.pack.mul) || this.info.packedA[v];
    const acc = crossing || needsA ? [] : this.freeAcc(slot);
    const a = this.freeReg("a", slot), b = needsA ? [] : this.freeReg("b", slot);
    const preferB = this.info.partners[v]!.some((q) => this.loc.get(q)?.file === "a") ? 0.85 : this.info.partners[v]!.some((q) => this.loc.get(q)?.file === "b") ? 0.15 : 0.5;
    const regs = this.rng.next() < preferB ? [...b, ...a] : [...a, ...b];
    // Values read soon go to accumulators.
    const soon = this.info.near[v]! - this.noise * 0.2 * (this.rng.next() - 0.5);
    const accFree = acc.length;
    const useAcc = accFree > 0 && (soon < 3 || (accFree > 1 && soon < 8) || (accFree > 2 && soon < 16));
    for (const target of useAcc ? [...acc, ...regs] : [...regs, ...acc]) {
      const next = this.encode(slot, op, target);
      if (next) return next;
    }
  }

  copy(slot: Slot): Slot {
    const inst: Inst = { ...slot.inst };
    if (inst.add) inst.add = { ...inst.add };
    if (inst.mul) inst.mul = { ...inst.mul };
    return { ...slot, inst, config: [...slot.config], ops: [...slot.ops], dsts: [...slot.dsts] };
  }

  encode(slot: Slot, op: Op, target: Loc | undefined, moved?: number): Slot | undefined {
    const order: ("add" | "mul")[] = this.rng.next() < 0.5 ? ["mul", "add"] : ["add", "mul"];
    for (const side of order) {
      const opcode = op[side];
      if (!opcode || slot.inst[side]) continue;
      const next = this.copy(slot);
      const i = next.inst;
      if (op.sf) {
        if (side === "mul" ? i.add : false) continue;
        i.sf = true;
      }
      if (side === "add" && i.sf && !op.sf) continue; // The ADD ALU would take over the flags.
      const muxes: number[] = [];
      let ok = true;
      // Registers have one port each. Constants take the one that is left.
      for (const constant of [false, true]) {
        for (const [n, s] of op.src.entries()) {
          if ((s.k === "c") !== constant || !ok) continue;
          const mux = this.operand(next, s);
          if (mux === undefined) ok = false;
          else muxes[n] = mux;
        }
      }
      if (!ok) continue;
      // Destination.
      let address: number = op.out ?? W.nop;
      if (target) address = target.file === "acc" ? 32 + target.n : target.n;
      const port = op.port ?? (target && target.file !== "acc" ? target.file : undefined);
      if (port) {
        const ws = port === (side === "add" ? "b" : "a");
        if (i.ws !== undefined && i.ws !== ws) continue;
        i.ws = ws;
      }
      if (op.pack) {
        if (op.pack.mul) { if (side !== "mul" || next.packMul || next.packA) continue; next.packMul = op.pack.code; }
        else { if (!target || target.file !== "a" || next.packA || next.packMul) continue; next.packA = op.pack.code; }
      }
      const pmTrue = next.packMul > 0 || next.r4Un > 0, pmFalse = next.packA > 0 || next.aUn > 0;
      if (pmTrue && pmFalse) continue;
      if (next.r4Un && next.r4Plain) continue;
      if (next.aUn && next.aPlain) continue;
      i.pm = pmTrue;
      i.pack = pmTrue ? next.packMul : next.packA;
      i.unpack = pmTrue ? next.r4Un : next.aUn;
      // A pack in the A file applies to whichever ALU writes there.
      if (next.packA) {
        const other = i[side === "add" ? "mul" : "add"];
        if (other && other.dst < 32 && other.dst !== W.nop && next.dsts.some(([, l]) => l.file === "a")) continue;
      }
      if (next.config.length && next.uniform !== undefined) continue;
      if (op.config) { if (next.uniform !== undefined || next.config.length) continue; next.config.push(op.config); }
      if (isPeripheral(op)) next.peripheral++;
      // A result due from the SFU: nothing may write r4 for two instructions.
      i[side] = { op: opcode as never, dst: address, a: muxes[0]!, b: muxes[1]!, cond: op.cond };
      if (op.note) i.note = i.note ? `${i.note}, ${op.note}` : op.note;
      next.ops.push(op);
      if (target) next.dsts.push([moved ?? op.dst!, target]);
      return next;
    }
  }

  operand(slot: Slot, s: Operand): number | undefined {
    const i = slot.inst;
    const portA = (address: number): boolean => {
      if (i.raddrA !== undefined && i.raddrA !== address) return false;
      i.raddrA = address;
      return true;
    };
    const portB = (address: number): boolean => {
      if (i.imm !== undefined || (i.raddrB !== undefined && i.raddrB !== address)) return false;
      i.raddrB = address;
      return true;
    };
    const either = (address: number): number | undefined => {
      if (i.raddrA === address) { slot.aPlain = true; return MUX_A; }
      if (i.raddrB === address && i.imm === undefined) return MUX_B;
      if (i.raddrB === undefined && i.imm === undefined && (i.raddrA !== undefined || this.rng.next() < 0.5)) { i.raddrB = address; return MUX_B; }
      if (i.raddrA === undefined) { i.raddrA = address; slot.aPlain = true; return MUX_A; }
      return;
    };
    switch (s.k) {
      case "v": {
        const at = this.loc.get(s.v)!;
        const un = UNPACK[s.un ?? "none"];
        if (at.file === "acc") return un ? undefined : at.n;
        if (at.file === "r4") {
          if (this.r4Owner !== s.v) return;
          if (un) { if (slot.r4Un && slot.r4Un !== un) return; slot.r4Un = un; } else slot.r4Plain = true;
          return 4;
        }
        if (at.file === "a") {
          if (!portA(at.n)) return;
          if (un) { if (slot.aUn && slot.aUn !== un) return; slot.aUn = un; } else slot.aPlain = true;
          return MUX_A;
        }
        return un || !portB(at.n) ? undefined : MUX_B;
      }
      case "c": {
        const code = SMALL_IMM.get(s.word);
        if (code !== undefined && !i.sig && (i.raddrB === undefined) && (i.imm === undefined || i.imm === code)) { i.imm = code; return MUX_B; }
        if (i.imm !== undefined && i.imm === code) return MUX_B;
        return this.operand(slot, { k: "u", key: `const:${s.word}` });
      }
      case "u": {
        if (slot.uniform !== undefined && slot.uniform !== s.key) return;
        if (slot.config.length) return;
        const mux = either(R.unif);
        if (mux !== undefined) slot.uniform = s.key;
        return mux;
      }
      case "vary": {
        if (this.r5Reader !== undefined && !slot.ops.some((op) => op.after.includes(this.r5Reader!))) return;
        if (slot.varies !== undefined && slot.varies !== s.key) return;
        const mux = either(R.vary);
        if (mux !== undefined) slot.varies = s.key;
        return mux;
      }
      case "r5": return 5;
      case "x": return portA(R.x) ? ((slot.aPlain = true), MUX_A) : undefined;
      case "y": return portB(R.y) ? MUX_B : undefined;
      case "rev": return portB(R.rev) ? MUX_B : undefined;
      case "vpm": return either(R.vpm);
    }
  }

  commit(slot: Slot): void {
    const { t } = this;
    if (slot.uniform !== undefined) this.uniforms.push(slot.uniform);
    this.uniforms.push(...slot.config);
    if (slot.varies !== undefined) this.varyings.push(slot.varies);
    for (const op of slot.ops) {
      for (const s of op.src) {
        if (s.k !== "v" || op.id < 0) continue;
        if (--this.usesLeft[s.v]! === 0) this.release(s.v);
      }
      if (op.src.some((s) => s.k === "r5")) this.r5Reader = undefined;
    }
    for (const op of slot.ops) {
      if (op.id < 0) continue;
      this.done[op.id] = 1;
      this.issued[op.id] = t;
      this.left--;
      if (op.src.some((s) => s.k === "vary") && op.note !== "unread") this.r5Reader = op.id;
      if (op.sf) { this.flagsOwner = op.id; this.flagsLeft = this.info.flagUsers[op.id]!; }
      if (op.flags !== undefined) this.flagsLeft--;
      if (op.out === W.t0s || op.out === W.t1s) { this.requests[unit(op)]!.push(op.request!); this.openRequest = undefined; this.lastTexture[unit(op)]!.push(t); } else if (op.out === W.t0t || op.out === W.t1t) this.openRequest = op.request;
      if (op.sig === "ldtmu0" || op.sig === "ldtmu1") {
        this.requests[unit(op)]!.shift();
        const asked = this.lastTexture[unit(op)]!.shift()!;
        if (!this.o.threaded) this.stalls += Math.max(0, this.o.textureLatency - (t + this.stalls - asked));
      }
    }
    for (const [v, at] of slot.dsts) {
      const move = slot.ops.some((op) => op.id < 0 && op.src[0]!.k === "v" && (op.src[0] as { v: number }).v === v);
      if (move) this.release(v);
      else this.defsLeft[v]!--;
      this.loc.set(v, at);
      if (at.file === "acc") this.acc[at.n] = v;
      else if (at.file === "a") this.fa[at.n] = v;
      else if (at.file === "b") this.fb[at.n] = v;
      else { this.r4Owner = v; this.r4Due = at.ready; }
      if (this.usesLeft[v] === 0 && this.defsLeft[v]! <= 0) this.release(v);
    }
    this.slots.push(slot);
    this.t++;
  }
  release(v: number): void {
    const at = this.loc.get(v);
    if (!at) return;
    if (at.file === "acc" && this.acc[at.n] === v) this.acc[at.n] = undefined;
    if (at.file === "a" && this.fa[at.n] === v) this.fa[at.n] = undefined;
    if (at.file === "b" && this.fb[at.n] === v) this.fb[at.n] = undefined;
    if (at.file === "r4" && this.r4Owner === v) this.r4Owner = undefined;
  }

  phaseDone(): boolean {
    return this.phase < this.p.phases - 1 && this.p.ops.every((op) => op.phase > this.phase || this.done[op.id]);
  }
  nop(): void { this.commit(this.empty()); }
  switchThread(): boolean {
    while (this.r4Due > this.t) this.nop();
    for (let guard = 0; guard < 24; guard++) {
      const live = [...this.acc, this.r4Owner].filter((v): v is number => v !== undefined && this.usesLeft[v]! > 0);
      if (!live.length) break;
      let slot = this.empty();
      for (const v of live) slot = this.placeMove(slot, v, this.info.unpacked[v] ? "a" : "file") ?? slot;
      this.commit(slot);
    }
    if (this.acc.some((v) => v !== undefined) || (this.r4Owner !== undefined && this.usesLeft[this.r4Owner]! > 0) || this.r5Reader !== undefined) return false;
    while (this.r4Due > this.t) this.nop();
    const last = this.phase === this.p.phases - 2;
    const free = (s: Slot) => !s.inst.sig && s.inst.imm === undefined;
    let at = -1;
    const from = Math.max(0, this.switches.length ? this.switches.at(-1)! + 3 : 0);
    for (let n = Math.max(from, this.t - 3); n < this.t; n++) if (free(this.slots[n]!)) { at = n; break; }
    if (at < 0) { at = this.t; this.nop(); }
    this.slots[at]!.inst.sig = (last ? "lthrsw" : "thrsw") as Sig;
    while (this.t < at + 3) this.nop();
    this.switches.push(at);
    this.phase++;
    this.r4Owner = undefined;
    this.flagsOwner = undefined;
    return true;
  }
  end(): void {
    const last = this.slots.at(-1)!.inst;
    const registers = [last.add, last.mul].some((x) => x && x.dst < 32);
    const reads = [last.raddrA, last.imm === undefined ? last.raddrB : undefined].some((r) => r === 14 || r === R.unif || r === R.vary || r === R.vpm);
    const vpm = [last.add, last.mul].some((x) => x && x.dst >= W.vpm && x.dst <= W.vpmAddr);
    if (last.sig || last.imm !== undefined || registers || reads || vpm) this.nop();
    const z = this.slots.findLastIndex((slot) => slot.ops.some((op) => op.out === W.z));
    if (z >= 0) while (this.slots.length - 1 - z < Z_GAP) this.nop();
    this.slots.at(-1)!.inst.sig = "thrend";
    this.nop();
    this.nop();
    if (this.p.kind === "fragment") this.slots.at(-1)!.inst.sig = "sbdone";
  }
}

interface Info {
  uses: number[]; defs: number[]; height: number[]; near: number[]; lastPhase: number[];
  /** Read unpacked by an operation that packs in the MUL ALU: both use the pack
   *  field for r4, so the value has to stay there. */
  r4only: boolean[];
  unpacked: boolean[]; packedA: boolean[]; partners: number[][]; flagUsers: number[];
  /** Of an operation that sets the flags: the others that what waits for them
   *  waits for as well. There is one set of flags, so those have to go first. */
  flagsAhead: number[][];
  /** Operations from the depth test on. */
  tail: number;
  slots: Map<number, number>;
}
function analyze(p: Program, latency: number): Info {
  const uses = Array(p.regs).fill(0), defs = Array(p.regs).fill(0), lastPhase = Array(p.regs).fill(0);
  const unpacked = Array(p.regs).fill(false), packedA = Array(p.regs).fill(false);
  const r4only = Array(p.regs).fill(false);
  const partners: number[][] = Array.from({ length: p.regs }, () => []);
  const flagUsers = Array(p.ops.length).fill(0);
  const users: Op[][] = Array.from({ length: p.regs }, () => []);
  const followers: Op[][] = Array.from({ length: p.ops.length }, () => []);
  for (const op of p.ops) {
    const vs = op.src.filter((s): s is Operand & { k: "v" } => s.k === "v");
    for (const s of vs) {
      uses[s.v]++; users[s.v]!.push(op); lastPhase[s.v] = Math.max(lastPhase[s.v], op.phase);
      if (s.un) { unpacked[s.v] = true; if (op.pack?.mul) r4only[s.v] = true; }
      partners[s.v]!.push(...vs.filter((q) => q.v !== s.v).map((q) => q.v));
    }
    if (op.dst !== undefined) { defs[op.dst]++; if (op.pack && !op.pack.mul) packedA[op.dst] = true; }
    if (op.flags !== undefined) { flagUsers[op.flags]++; followers[op.flags]!.push(op); }
    for (const id of op.after) followers[id]!.push(op);
  }
  const late = new Set(p.ops.filter((op) => op.out === W.z));
  for (const op of late) for (const next of [...followers[op.id]!, ...(op.dst !== undefined ? users[op.dst]! : [])]) late.add(next);
  const tail = Math.max(late.size, p.ops.filter(isTlb).length);
  const height = Array(p.ops.length).fill(0);
  for (let n = p.ops.length - 1; n >= 0; n--) {
    const op = p.ops[n]!;
    const cost = op.r4 && !op.sig ? 3 : op.out === W.t0s || op.out === W.t1s ? latency : 1;
    let h = 0;
    if (op.dst !== undefined) for (const u of users[op.dst]!) h = Math.max(h, height[u.id]);
    for (const f of followers[op.id]!) h = Math.max(h, height[f.id]);
    height[n] = h + cost;
  }
  const near = users.map((list, v) => {
    const def = p.ops.find((op) => op.dst === v);
    if (!def || !list.length) return 99;
    return Math.max(...list.map((u) => Math.abs(height[def.id]! - height[u.id]!))) + (list.length - 1);
  });
  return { uses, defs, height, near, lastPhase, unpacked, r4only, packedA, partners, flagUsers, tail, flagsAhead: ahead(p), slots: slotsOf(p.ops) };
}
function ahead(p: Program): number[][] {
  const setters = p.ops.filter((op) => op.sf).map((op) => op.id), size = (setters.length + 31) >> 5;
  const writers: number[][] = Array.from({ length: p.regs }, () => []);
  // Bits of the setters that each operation comes after.
  const behind = p.ops.map(() => new Uint32Array(size));
  const place = new Map(setters.map((id, n) => [id, n]));
  const join = (into: Uint32Array, id: number): void => {
    behind[id]!.forEach((b, n) => { into[n]! |= b; });
    const n = place.get(id);
    if (n !== undefined) into[n >> 5]! |= 1 << (n & 31);
  };
  for (const op of p.ops) {
    const own = behind[op.id]!;
    for (const id of op.after) join(own, id);
    if (op.flags !== undefined) join(own, op.flags);
    for (const s of op.src) if (s.k === "v") for (const id of writers[s.v]!) join(own, id);
    if (op.dst !== undefined) writers[op.dst]!.push(op.id);
  }
  const out: number[][] = p.ops.map(() => []);
  for (const op of p.ops) if (op.flags !== undefined) setters.forEach((id, n) => { if (id !== op.flags && behind[op.id]![n >> 5]! >>> (n & 31) & 1 && !out[op.flags!]!.includes(id)) out[op.flags!]!.push(id); });
  // Two that wait for each other cannot be helped here.
  for (const id of setters) out[id] = out[id]!.filter((other) => !out[other]!.includes(id));
  return out;
}

export function compile(p: Program, options: Options = {}): Compiled {
  const o: Required<Options> = { threaded: false, trials: 400, seed: 1, textureLatency: 14, ...options };
  if (o.threaded && p.phases < 2) throw new Error("a threaded program needs a texture");
  const info = analyze(p, o.textureLatency);
  let best: Compiled | undefined;
  let failures = 0, stuck = "";
  for (let n = 0; n < o.trials; n++) {
    const rng = new Rng(o.seed * 7919 + n);
    const trial = new Trial(p, info, o, rng, n === 0 ? 0 : 1 + (n % 9));
    const made = trial.run();
    if (!made) { failures++; stuck = trial.stuck(); continue; }
    if (!best || made.estimate < best.estimate || (made.estimate === best.estimate && made.uniforms.length < best.uniforms.length)) best = made;
  }
  if (!best) throw new Error(`no schedule in ${o.trials} trials (${p.ops.length} operations, ${p.regs} values)\n${stuck}`);
  void failures;
  return best;
}
