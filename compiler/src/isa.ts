// QPU instruction encoding: VideoCoreIV-AG100-R, section 3.

export const SIG = { bkpt: 0, none: 1, thrsw: 2, thrend: 3, sbwait: 4, sbdone: 5, lthrsw: 6, loadcv: 7, loadc: 8, ldcend: 9, ldtmu0: 10, ldtmu1: 11, loadam: 12, smimm: 13, ldi: 14, bra: 15 } as const;
export type Sig = keyof typeof SIG;

export const ADD_OPS = {
  nop: 0, fadd: 1, fsub: 2, fmin: 3, fmax: 4, fminabs: 5, fmaxabs: 6, ftoi: 7, itof: 8, add: 12, sub: 13, shr: 14, asr: 15,
  ror: 16, shl: 17, min: 18, max: 19, and: 20, or: 21, xor: 22, not: 23, clz: 24, v8adds: 30, v8subs: 31,
} as const;
export const MUL_OPS = { nop: 0, fmul: 1, mul24: 2, v8muld: 3, v8min: 4, v8max: 5, v8adds: 6, v8subs: 7 } as const;
export type AddOp = keyof typeof ADD_OPS;
export type MulOp = keyof typeof MUL_OPS;
export const FLOAT_OPS = new Set(["fadd", "fsub", "fmin", "fmax", "fminabs", "fmaxabs", "ftoi", "fmul"]);

export const COND = { never: 0, always: 1, zs: 2, zc: 3, ns: 4, nc: 5, cs: 6, cc: 7 } as const;
export type Cond = keyof typeof COND;

/** Input muxes: accumulators r0..r5, register file A, register file B. */
export const MUX_A = 6;
export const MUX_B = 7;

/** Read addresses above the physical registers. */
export const R = { unif: 32, vary: 35, elem: 38, nop: 39, x: 41, y: 41, ms: 42, rev: 42, vpm: 48, ldBusy: 49, ldWait: 50, mutex: 51 } as const;
/** Write addresses above the physical registers. */
export const W = {
  r0: 32, r1: 33, r2: 34, r3: 35, noswap: 36, r5: 37, irq: 38, nop: 39, unifAddr: 40, ms: 42, stencil: 43, z: 44, colorMs: 45, color: 46,
  vpm: 48, vpmSetup: 49, vpmAddr: 50, mutex: 51, recip: 52, recipsqrt: 53, exp: 54, log: 55, t0s: 56, t0t: 57, t0r: 58, t0b: 59, t1s: 60, t1t: 61, t1r: 62, t1b: 63,
} as const;

/** `unpack` with pm=0 applies to register file A reads, with pm=1 to r4 reads. */
export const UNPACK = { none: 0, "16a": 1, "16b": 2, "8dr": 3, "8a": 4, "8b": 5, "8c": 6, "8d": 7 } as const;
export type Unpack = keyof typeof UNPACK;
/** pm=0: packs a register file A write. */
export const PACK_A = { none: 0, "16a": 1, "16b": 2, "8888": 3, "8a": 4, "8b": 5, "8c": 6, "8d": 7, s32: 8, s16a: 9, s16b: 10, s8888: 11, s8a: 12, s8b: 13, s8c: 14, s8d: 15 } as const;
/** pm=1: packs the MUL result, a float in 0..1, as unsigned 8-bit. */
export const PACK_MUL = { none: 0, "8888": 3, "8a": 4, "8b": 5, "8c": 6, "8d": 7 } as const;

/** Small immediates: 0..15, -16..-1, 1.0..128.0, 1/256..1/2. */
export const SMALL_IMM = new Map<number, number>();
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
export const bits = (value: number): number => ((f32[0] = value), u32[0]!);
export const float = (word: number): number => ((u32[0] = word), f32[0]!);
/** The 32-bit value of small immediate `code`. */
export function immValue(code: number): number {
  if (code < 16) return code;
  if (code < 32) return (code - 32) >>> 0;
  if (code < 40) return bits(2 ** (code - 32));
  if (code < 48) return bits(2 ** (code - 48));
  throw new Error(`small immediate ${code} rotates`);
}
for (let code = 0; code < 48; code++) if (!SMALL_IMM.has(immValue(code))) SMALL_IMM.set(immValue(code), code);

export interface Alu<Op> { op: Op; dst: number; a: number; b: number; cond?: Cond }
export interface Inst {
  sig?: Sig;
  add?: Alu<AddOp>;
  mul?: Alu<MulOp>;
  raddrA?: number;
  raddrB?: number;
  /** Small immediate code; takes raddrB's place and the signal. */
  imm?: number;
  /** The ADD result goes to file B and the MUL result to file A. */
  ws?: boolean;
  sf?: boolean;
  pm?: boolean;
  pack?: number;
  unpack?: number;
  /** Load immediate: `add.dst` and `mul.dst` receive it. */
  ldi?: number;
  note?: string;
}

export function encode(i: Inst): [low: number, high: number] {
  const ldi = i.ldi !== undefined;
  const sig = ldi ? SIG.ldi : i.imm !== undefined ? SIG.smimm : SIG[i.sig ?? "none"];
  if (i.imm !== undefined && (i.sig ?? "none") !== "none") throw new Error(`signal ${i.sig} with a small immediate`);
  const cond = (alu: Alu<string> | undefined) => (alu && (alu.op !== "nop" || ldi) ? COND[alu.cond ?? "always"] : COND.never);
  const high =
    ((sig << 28) >>> 0) + (ldi ? 0 : (i.unpack ?? 0) << 25) + ((i.pm ? 1 : 0) << 24) + ((i.pack ?? 0) << 20) + (cond(i.add) << 17) + (cond(i.mul) << 14) +
    ((i.sf ? 1 : 0) << 13) + ((i.ws ? 1 : 0) << 12) + ((i.add?.dst ?? W.nop) << 6) + (i.mul?.dst ?? W.nop);
  if (ldi) return [i.ldi! >>> 0, high >>> 0];
  const low =
    ((MUL_OPS[i.mul?.op ?? "nop"] << 29) >>> 0) + (ADD_OPS[i.add?.op ?? "nop"] << 24) + ((i.raddrA ?? R.nop) << 18) + ((i.imm ?? i.raddrB ?? R.nop) << 12) +
    ((i.add?.a ?? 0) << 9) + ((i.add?.b ?? 0) << 6) + ((i.mul?.a ?? 0) << 3) + (i.mul?.b ?? 0);
  return [low >>> 0, high >>> 0];
}

const name = (table: Record<string, number>, value: number) => Object.entries(table).find(([, v]) => v === value)?.[0] ?? `?${value}`;
export function show(i: Inst): string {
  const immText = i.imm === undefined ? "" : i.imm < 16 ? `${i.imm}` : i.imm < 32 ? `${i.imm - 32}` : i.imm < 48 ? `${float(immValue(i.imm))}f` : `rot${i.imm - 48}`;
  const un = i.unpack ? `.${name(UNPACK, i.unpack)}` : "";
  const src = (mux: number) =>
    mux < 6 ? `r${mux}${mux === 4 && i.pm ? un : ""}`
    : mux === MUX_A ? ((i.raddrA ?? 39) < 32 ? `a${i.raddrA}${i.pm ? "" : un}` : name(R, i.raddrA ?? 39))
    : i.imm !== undefined ? immText
    : (i.raddrB ?? 39) < 32 ? `b${i.raddrB}` : (i.raddrB === 41 ? "y" : i.raddrB === 42 ? "rev" : name(R, i.raddrB ?? 39));
  const dst = (d: number, file: "a" | "b", pack: string) => (d < 32 ? `${file}${d}` : name(W, d)) + pack;
  const packText = i.pack ? `.${name(i.pm ? PACK_MUL : PACK_A, i.pack)}` : "";
  const alu = (a: Alu<string> | undefined, file: "a" | "b", mul: boolean) => {
    if (!a || (a.op === "nop" && i.ldi === undefined)) return "nop";
    const pack = i.pm ? (mul ? packText : "") : file === "a" ? packText : "";
    const cond = a.cond && a.cond !== "always" ? `.${a.cond}` : "";
    if (i.ldi !== undefined) return `ldi${cond} ${dst(a.dst, file, pack)}, 0x${(i.ldi >>> 0).toString(16)}`;
    return `${a.op}${cond} ${dst(a.dst, file, pack)}, ${src(a.a)}, ${src(a.b)}`;
  };
  const sig = i.sig && i.sig !== "none" ? ` ; ${i.sig}` : "";
  return `${alu(i.add, i.ws ? "b" : "a", false).padEnd(34)} ; ${alu(i.mul, i.ws ? "a" : "b", true).padEnd(34)}${i.sf ? " ; sf" : ""}${sig}${i.note ? `  # ${i.note}` : ""}`;
}
