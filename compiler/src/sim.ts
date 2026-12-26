// The QPU on this computer: 16 lanes, the instruction restrictions of
// VideoCoreIV-AG100-R ("Summary of Instruction Restrictions") as errors, and
// what fragment and vertex programs read and write around the core.
import { bits, COND, FLOAT_OPS, float, immValue, MUX_A, MUX_B, R, show, W, type Inst } from "./isa.ts";
import { FIFO } from "./lir.ts";

const LANES = 16;
type Vec = Uint32Array;
const vec = (fill: (lane: number) => number): Vec => Uint32Array.from({ length: LANES }, (_, lane) => fill(lane) >>> 0);

export interface Texture { (unit: number, config: number[], coords: { s: Vec; t?: Vec; r?: Vec; b?: Vec }): Vec }
export interface SimInput {
  uniforms: number[];
  /** Varying n: the partial result before `* W + C`, and C. */
  varyings?: { vp: number[]; c: number }[];
  w?: number[];
  z?: number[];
  x?: number[];
  y?: number[];
  /** One where the triangle shows its reverse side. */
  rev?: number[];
  texture?: Texture;
  /** Colour in the tile buffer, by sample. */
  tile?: number[][];
  /** Vertex attribute rows, in the order they are read. */
  vpm?: number[][];
  threaded?: boolean;
}
export interface SimOutput { color?: Vec; samples: Vec[]; colorMask: boolean[]; z?: Vec; vpm: Vec[]; cycles: number; uniformsRead: number }

/** Half floats the way the unpack unit converts them. */
export function half(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return sign * m * 2 ** -24;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}
export function toHalf(v: number): number {
  if (Number.isNaN(v)) return 0x7e00;
  const sign = v < 0 || Object.is(v, -0) ? 0x8000 : 0;
  const a = Math.abs(v);
  if (a >= 65504) return sign | 0x7bff;
  if (a < 2 ** -14) return sign | Math.round(a * 2 ** 24);
  const e = Math.floor(Math.log2(a));
  const m = Math.round((a / 2 ** e - 1) * 1024);
  return sign | (((e + 15) << 10) + m);
}
const flush = (v: number) => (Math.abs(v) < 2 ** -126 ? 0 : Math.fround(v));
const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
const bytes = (a: number, b: number, f: (x: number, y: number) => number) =>
  [0, 8, 16, 24].reduce((word, shift) => (word | ((f((a >>> shift) & 255, (b >>> shift) & 255) & 255) << shift)) >>> 0, 0);

function alu(op: string, a: number, b: number): number {
  switch (op) {
    case "fadd": return bits(flush(float(a) + float(b)));
    case "fsub": return bits(flush(float(a) - float(b)));
    case "fmul": return bits(flush(float(a) * float(b)));
    case "fmin": return bits(Math.min(float(a), float(b)));
    case "fmax": return bits(Math.max(float(a), float(b)));
    case "fminabs": return bits(Math.min(Math.abs(float(a)), Math.abs(float(b))));
    case "fmaxabs": return bits(Math.max(Math.abs(float(a)), Math.abs(float(b))));
    case "ftoi": return Math.trunc(float(a)) >>> 0;
    case "itof": return bits(a | 0);
    case "add": return (a + b) >>> 0;
    case "sub": return (a - b) >>> 0;
    case "shr": return a >>> (b & 31);
    case "asr": return (a | 0) >> (b & 31);
    case "ror": return ((a >>> (b & 31)) | (a << ((32 - (b & 31)) & 31))) >>> 0;
    case "shl": return (a << (b & 31)) >>> 0;
    case "min": return Math.min(a | 0, b | 0) >>> 0;
    case "max": return Math.max(a | 0, b | 0) >>> 0;
    case "and": return (a & b) >>> 0;
    case "or": return (a | b) >>> 0;
    case "xor": return (a ^ b) >>> 0;
    case "not": return ~a >>> 0;
    case "clz": return Math.clz32(a);
    case "v8adds": return bytes(a, b, (x, y) => Math.min(255, x + y));
    case "v8subs": return bytes(a, b, (x, y) => Math.max(0, x - y));
    case "mul24": return Number((BigInt(a & 0xffffff) * BigInt(b & 0xffffff)) & 0xffffffffn);
    case "v8muld": return bytes(a, b, (x, y) => Math.round((x * y) / 255));
    case "v8min": return bytes(a, b, Math.min);
    case "v8max": return bytes(a, b, Math.max);
  }
  throw new Error(`op ${op}`);
}

export function simulate(program: Inst[], input: SimInput): SimOutput {
  const files = [0, 1].map(() => Array.from({ length: 32 }, () => vec(() => 0xdeadbeef)));
  const acc = Array.from({ length: 6 }, () => vec(() => 0xdeadbeef));
  const flags = { z: Array(LANES).fill(false), n: Array(LANES).fill(false), c: Array(LANES).fill(false) };
  const w = vec((l) => bits(input.w?.[l] ?? 1));
  const z = vec((l) => (input.z?.[l] ?? 0) & 0xffffff);
  files[0]![15] = w;
  files[1]![15] = z;
  let vpmReadable = false, vpmWritable = false;
  let uniform = 0, vary = 0, vpmRead = 0, cycles = 0;
  const out: SimOutput = { samples: [], colorMask: Array(LANES).fill(false), vpm: [], cycles: 0, uniformsRead: 0 };
  let last: { a: number; b: number; accs: number[] } = { a: -1, b: -1, accs: [] };
  let sfu: { ready: number; value: Vec } | undefined;
  const tmu = [0, 1].map(() => ({ config: [] as number[], pending: {} as Record<string, Vec>, fifo: [] as Vec[], slots: [] as number[] }));
  let ended = -1, tileRead = 0;
  let switchAt = -1;
  let lastSwitch = !input.threaded, swapFixed: number | undefined;
  let discarded: boolean[] = Array(LANES).fill(false);
  const nextUniform = () => {
    if (uniform >= input.uniforms.length) throw new Error("reads past the uniforms");
    return input.uniforms[uniform++]! >>> 0;
  };

  for (let pc = 0; pc < program.length; pc++) {
    const i = program[pc]!;
    const fail = (why: string): never => { throw new Error(`${pc}: ${show(i)}\n  ${why}`); };
    cycles++;
    if (sfu && pc === sfu.ready) { acc[4] = sfu.value; sfu = undefined; }
    if (ended >= 0) {
      if (pc > ended + 2) fail("past the program's end");
      for (const [address, side] of [[i.raddrA, 0], [i.imm === undefined ? i.raddrB : undefined, 1]] as const) {
        if (address === undefined) continue;
        if ([R.unif, R.vary, R.vpm].includes(address as 32)) fail("uniform, varying or VPM read in the last instructions");
        if (address === 14) fail(`register 14 of file ${"ab"[side]} in the last instructions`);
      }
    }
    // Reads.
    const muxes = [i.add?.op !== "nop" ? i.add?.a : undefined, i.add?.op !== "nop" ? i.add?.b : undefined, i.mul?.op !== "nop" ? i.mul?.a : undefined, i.mul?.op !== "nop" ? i.mul?.b : undefined];
    const usesA = muxes.includes(MUX_A), usesB = muxes.includes(MUX_B);
    let regA = vec(() => 0), regB = vec(() => 0);
    let explicitUniform = false;
    const special = (address: number, side: 0 | 1): Vec => {
      switch (address) {
        case R.unif: {
          if (!explicitUniform) { explicitUniform = true; const v = nextUniform(); uniformValue = vec(() => v); }
          return uniformValue!;
        }
        case R.vary: {
          const v = input.varyings?.[vary++] ?? fail("no varying left");
          pendingC = bits(v.c);
          return vec((l) => bits(v.vp[l]!));
        }
        case R.elem: return vec((l) => (side ? 0 : l));
        case R.rev: return side ? vec((l) => input.rev?.[l] ?? 0) : vec(() => 15);
        case R.x: return side ? vec((l) => input.y?.[l] ?? 0) : vec((l) => input.x?.[l] ?? 0);
        case R.ms: return vec(() => (side ? 0 : 15));
        case R.vpm: { if (!vpmReadable) fail("VPM read before its setup"); const row = input.vpm?.[vpmRead++] ?? fail("no attribute row left"); return vec((l) => row[l]!); }
        case R.nop: return vec(() => 0);
      }
      return fail(`read address ${address}`);
    };
    let uniformValue: Vec | undefined;
    let pendingC: number | undefined;
    if (i.raddrA !== undefined && i.raddrA !== R.nop && (usesA || i.raddrA >= 32)) {
      if (i.raddrA < 32) {
        if (last.a === i.raddrA) fail(`a${i.raddrA} was written by the instruction before`);
        if (input.threaded && i.raddrA >= 16) fail("register above 15 in a threaded program");
        regA = files[0]![i.raddrA]!;
      } else regA = special(i.raddrA, 0);
    }
    if (i.imm !== undefined) regB = vec(() => immValue(i.imm!));
    else if (i.raddrB !== undefined && i.raddrB !== R.nop && (usesB || i.raddrB >= 32)) {
      if (i.raddrB < 32) {
        if (last.b === i.raddrB) fail(`b${i.raddrB} was written by the instruction before`);
        if (input.threaded && i.raddrB >= 16) fail("register above 15 in a threaded program");
        regB = files[1]![i.raddrB]!;
      } else if (i.raddrB === R.vary && i.raddrA === R.vary) regB = regA;
      else regB = special(i.raddrB, 1);
    }
    if (muxes.includes(4) && sfu) fail("r4 while an SFU result is due");
    const unpacked = (value: Vec, isFloat: boolean): Vec => {
      const u = i.unpack ?? 0;
      if (!u) return value;
      if (u === 1 || u === 2) return value.map((v) => { const h = (v >>> (u === 2 ? 16 : 0)) & 0xffff; return isFloat ? bits(half(h)) : ((h << 16) >> 16) >>> 0; });
      if (u === 3) return value.map((v) => ((v >>> 24) * 0x01010101) >>> 0);
      const shift = (u - 4) * 8;
      return value.map((v) => { const b = (v >>> shift) & 255; return isFloat ? bits(b / 255) : b; });
    };
    // "if any ALU consuming data executes float instruction"
    const floatReader = (mux: number) => [i.add, i.mul].some((x) => x && x.op !== "nop" && (x.a === mux || x.b === mux) && FLOAT_OPS.has(x.op));
    const read = (mux: number): Vec => {
      if (mux === MUX_A) return i.pm ? regA : unpacked(regA, floatReader(MUX_A));
      if (mux === MUX_B) return regB;
      if (mux === 4 && i.pm) return unpacked(acc[4]!, true);
      return acc[mux]!;
    };
    const results: { dst: number; file: 0 | 1; value: Vec; mask: boolean[]; mul: boolean; op: string }[] = [];
    const condMask = (cond: number) => Array.from({ length: LANES }, (_, l) => [false, true, flags.z[l], !flags.z[l], flags.n[l], !flags.n[l], flags.c[l], !flags.c[l]][cond]!);
    for (const [x, isMul] of [[i.add, false], [i.mul, true]] as const) {
      if (!x || (x.op === "nop" && i.ldi === undefined)) continue;
      const a = i.ldi === undefined ? read(x.a) : undefined, b = i.ldi === undefined ? read(x.b) : undefined;
      let value = i.ldi !== undefined ? vec(() => i.ldi!) : vec((l) => alu(x.op, a![l]!, b![l]!));
      if (isMul && i.pm && i.pack) {
        const packed = value.map((v) => clampByte(float(v) * 255));
        value = i.pack === 3 ? packed.map((v) => (v * 0x01010101) >>> 0) : packed;
      }
      results.push({ dst: x.dst, file: (i.ws ? !isMul : isMul) ? 1 : 0, value, mask: condMask(COND[x.cond ?? "always"]), mul: isMul, op: x.op });
    }
    if (i.sf) {
      const from = results[0] ?? fail("sf without a result");
      const x = from.mul ? i.mul! : i.add!;
      const a = i.ldi === undefined ? read(x.a) : undefined, b = i.ldi === undefined ? read(x.b) : undefined;
      for (let l = 0; l < LANES; l++) {
        const v = from.value[l]!;
        flags.z[l] = FLOAT_OPS.has(x.op) && x.op !== "ftoi" ? float(v) === 0 : v === 0;
        flags.n[l] = v >>> 31 === 1;
        flags.c[l] = x.op === "add" ? a![l]! + b![l]! > 0xffffffff : x.op === "sub" ? a![l]! < b![l]! : x.op === "fsub" ? float(a![l]!) < float(b![l]!) : false;
      }
    }
    if (pendingC !== undefined) { const c = pendingC; acc[5] = vec(() => c); }
    // Signals.
    let units = 0;
    const loadR4 = (value: Vec) => { if (sfu) fail("r4 is due from the SFU"); units++; acc[4] = value; };
    if (i.sig === "ldtmu0" || i.sig === "ldtmu1") {
      if (input.threaded && switchAt < 0) fail("a threaded program loads a texel without a thread switch");
      const unit = tmu[i.sig === "ldtmu0" ? 0 : 1]!;
      unit.slots.shift();
      loadR4(unit.fifo.shift() ?? fail("no texel requested"));
    }
    if (i.sig === "loadc") { if (pc < 2) fail("tile buffer access too early"); if (!lastSwitch) fail("tile buffer access before the last thread switch"); const at = tileRead++; loadR4(vec((l) => input.tile?.[at]?.[l] ?? 0)); }
    // Writes.
    const next = { a: -1, b: -1, accs: [] as number[] };
    for (const r of results) {
      const { dst, file, value, mask } = r;
      if (dst < 32) {
        if (input.threaded && dst >= 16) fail("register above 15 in a threaded program");
        if (ended === pc || i.sig === "thrend") fail("the thread end writes a register");
        const at = files[file]![dst]!.slice();
        const pack = !i.pm && file === 0 ? (i.pack ?? 0) : i.pm && r.mul ? (i.pack ?? 0) : 0;
        for (let l = 0; l < LANES; l++) if (mask[l]) at[l] = packInto(at[l]!, value[l]!, pack, !!i.pm, FLOAT_OPS.has(r.op) && r.op !== "ftoi");
        files[file]![dst] = at;
        if (file) next.b = dst; else next.a = dst;
        continue;
      }
      const pack = i.pm && r.mul ? (i.pack ?? 0) : 0;
      if (dst <= W.r3 || dst === W.r5) {
        const n = dst === W.r5 ? 5 : dst - 32;
        if (dst === W.r5) fail("writes to r5 are not modelled");
        const at = acc[n]!.slice();
        for (let l = 0; l < LANES; l++) if (mask[l]) at[l] = packInto(at[l]!, value[l]!, pack, true, true);
        acc[n] = at;
        next.accs.push(n);
        continue;
      }
      if (dst === W.nop) continue;
      if (pack && pack !== 3) fail("a byte pack to a peripheral");
      const all = mask.every(Boolean);
      if (dst >= W.recip && dst <= W.log) {
        units++;
        if (sfu) fail("an SFU result is due");
        if (!all) fail("conditional SFU write");
        const f = [(v: number) => 1 / v, (v: number) => 1 / Math.sqrt(Math.abs(v)), (v: number) => 2 ** v, (v: number) => Math.log2(Math.abs(v))][dst - W.recip]!;
        sfu = { ready: pc + 3, value: vec((l) => bits(f(float(value[l]!)))) };
        continue;
      }
      if (dst >= W.t0s) {
        units++;
        if (swapFixed !== undefined && pc < swapFixed + 3) fail("a texture request right after the swap was fixed");
        const unit = tmu[dst >= W.t1s ? 1 : 0]!, part = "strb"[(dst - W.t0s) & 3]!;
        if (part === "s" && Object.keys(unit.pending).length === 0) {
          unit.fifo.push(input.texture!(dst >= W.t1s ? 1 : 0, [], { s: value }));
          unit.slots.push(1);
        } else {
          if (explicitUniform) fail("a texture write and a uniform read");
          unit.config.push(nextUniform());
          if (part === "s") {
            unit.fifo.push(input.texture!(dst >= W.t1s ? 1 : 0, unit.config, { s: value, ...unit.pending }));
            unit.slots.push(1 + Object.keys(unit.pending).length);
            const alone = input.threaded ? 1 : 2;
            if (unit.fifo.length > FIFO.requests * alone || unit.slots.reduce((a, b) => a + b) > FIFO.slots * alone) fail("the texture FIFO overflows");
            unit.config = []; unit.pending = {};
          } else { if (unit.pending[part]) fail("a texture request over another one"); unit.pending[part] = value; }
        }
        continue;
      }
      if (dst === W.vpm) { if (!vpmWritable) fail("VPM write before its setup"); out.vpm.push(value); continue; }
      if (dst === W.vpmSetup) { if (file === 0) vpmReadable = true; else vpmWritable = true; continue; }
      if (dst === W.z) {
        units++;
        if (pc < 2) fail("tile buffer access too early");
        if (!lastSwitch) fail("tile buffer access before the last thread switch");
        out.z = value; discarded = mask.map((m) => !m);
        continue;
      }
      if (dst === W.color || dst === W.colorMs) {
        units++;
        if (pc < 2) fail("tile buffer access too early");
        if (!lastSwitch) fail("tile buffer access before the last thread switch");
        if (dst === W.colorMs) out.samples.push(value);
        out.color = value; out.colorMask = mask.map((m, l) => m && !discarded[l]);
        continue;
      }
      if (dst === W.noswap) { swapFixed = pc; continue; }
      if (dst === W.stencil || dst === W.ms) continue;
      fail(`write address ${dst}`);
    }
    if (units > 1 && !(units === 2 && i.sig === "loadc")) fail("two peripheral accesses");
    if (switchAt >= 0 && pc === switchAt + 2) {
      // The other thread runs now: accumulators and flags are its own.
      for (let n = 0; n < 6; n++) acc[n] = vec(() => 0xbadacc00 + n);
      flags.z.fill(false); flags.n.fill(false); flags.c.fill(false);
      if (sfu) fail("an SFU result across a thread switch");
    }
    if (i.sig === "thrsw" || i.sig === "lthrsw") { switchAt = pc; if (i.sig === "lthrsw") lastSwitch = true; }
    if (i.sig === "thrend" || i.sig === "ldcend") ended = pc;
    last = next;
  }
  if (ended < 0 || program.length !== ended + 3) throw new Error("the program does not end with two delay slots");
  if (vary !== (input.varyings?.length ?? 0)) throw new Error(`${vary} of ${input.varyings?.length} varyings read`);
  if (tmu.some((t) => t.fifo.length)) throw new Error("texels were not loaded");
  out.cycles = cycles;
  out.uniformsRead = uniform;
  return out;
}

function packInto(old: number, value: number, pack: number, mul: boolean, isFloat: boolean): number {
  if (!pack) return value;
  if (mul) {
    if (pack === 3) return value;
    const shift = (pack - 4) * 8;
    return ((old & ~(255 << shift)) | (value << shift)) >>> 0;
  }
  if (pack === 1 || pack === 2 || pack === 9 || pack === 10) {
    const h = isFloat ? toHalf(float(value)) : pack >= 9 ? Math.max(-32768, Math.min(32767, value | 0)) & 0xffff : value & 0xffff;
    return pack === 1 || pack === 9 ? ((old & 0xffff0000) | h) >>> 0 : ((old & 0xffff) | (h << 16)) >>> 0;
  }
  if (pack === 8) return value;
  const byte = pack >= 11 ? Math.max(0, Math.min(255, value | 0)) : value & 255;
  if (pack === 3 || pack === 11) return (byte * 0x01010101) >>> 0;
  const shift = (pack - (pack >= 12 ? 12 : 4)) * 8;
  return ((old & ~(255 << shift)) | (byte << shift)) >>> 0;
}
