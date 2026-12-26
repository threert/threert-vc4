// Runs the Cg that src/cg.ts writes, for its tests: the declarations of one
// function, and statements over scalars and vectors.
import { toHalf, half } from "../src/sim.ts";
import type { Node } from "../src/hir.ts";
import { float } from "../src/isa.ts";

export type Value = number[];
const zip = (f: (a: number, b: number) => number) => (a: Value, b: Value): Value => {
  if (a.length !== b.length && a.length !== 1 && b.length !== 1) throw new Error(`${a.length} components with ${b.length}`);
  return Array.from({ length: Math.max(a.length, b.length) }, (_, n) => f(a[a.length === 1 ? 0 : n]!, b[b.length === 1 ? 0 : n]!));
};
/** Library functions take vectors of one size, as Sony's compiler does. */
const alike = (name: string, v: Value[]) => { if (v.some((x) => x.length !== v[0]!.length)) throw new Error(`${name} of ${v.map((x) => x.length)}`); };
export type Sampler = (name: string, s: number, t: number, bias: number, level?: number) => Value;

export function run(source: string, inputs: Record<string, Value>, sample: Sampler, halves = true): { out: Record<string, Value>; result?: Value; discarded: boolean } {
  const body = source.slice(source.indexOf("{\n") + 2, source.lastIndexOf("}")), vars: Record<string, Value> = { ...inputs };
  const head = source.slice(0, source.indexOf("{\n")), kinds = new Map([...head.matchAll(/(?:out )?(float|half)(\d?) (\w+)/g)].map((m) => [m[3]!, [m[1]!, Number(m[2] || 1)] as const]));
  const round = (kind: string, v: Value) => (kind === "half" && halves ? v.map((x) => half(toHalf(x))) : v.map(Math.fround));
  const evaluate = (text: string): Value => {
    const tokens = text.match(/\d[\d.]*(?:e[-+]?\d+)?h?|[A-Za-z_]\w*|<=|>=|==|!=|[-+*/()?:,.[\]<>]/g)!;
    let at = 0;
    const next = () => tokens[at++]!, peek = () => tokens[at], want = (t: string) => { const got = next(); if (got !== t) throw new Error(`${text}: ${got}, not ${t}`); };
    const list = (): Value[] => { const all = [expression()]; while (peek() === ",") { next(); all.push(expression()); } want(")"); return all; };
    const unary = (): Value => {
      const t = next();
      if (t === "-") return unary().map((x) => -x);
      let value: Value;
      if (t === "(") { value = expression(); want(")"); }
      else if (/^\d/.test(t)) value = [Number(t.replace("h", ""))];
      else if (peek() === "(") {
        next();
        if (t.startsWith("tex2D")) {
          const name = next();
          want(",");
          const [uv] = list() as [Value];
          if (uv.length !== (t === "tex2D" ? 2 : 4)) throw new Error(`${t} at ${uv.length} components`);
          value = round("half", sample(name, uv[0]!, uv[1]!, t === "tex2Dbias" ? uv[3]! : 0, t === "tex2Dlod" ? uv[3] : undefined));
        } else {
          const args = list(), made = /^(float|half)(\d?)$/.exec(t), size = Number(made?.[2] || 1);
          if (made) { value = round(made[1]!, args.flat()); if (value.length !== size) throw new Error(`${text}: ${value.length} components in ${t}`); }
          else { alike(t, args); value = CALLS[t]!(...args); }
        }
      } else if (peek() === "[") { next(); const n = Number(next()); want("]"); value = vars[t]!.slice(n * 4, n * 4 + 4); }
      else { value = vars[t]!; if (!value) throw new Error(`no ${t} for ${text}`); }
      while (peek() === ".") { next(); value = [...next()].map((c) => { const v = value["xyzw".indexOf(c)]; if (v === undefined) throw new Error(`${text}: no ${c} of ${value.length}`); return v; }); }
      return value;
    };
    const binary = (level: number): Value => {
      if (level === LEVELS.length) return unary();
      let a = binary(level + 1);
      while (peek() && LEVELS[level]!.includes(peek()!)) { const op = next(); a = OPERATORS[op]!(a, binary(level + 1)); }
      return a;
    };
    const expression = (): Value => {
      const test = binary(0);
      if (peek() !== "?") return test;
      next();
      const a = expression();
      want(":");
      const b = expression();
      return Array.from({ length: Math.max(a.length, b.length, test.length) }, (_, n) => (test[test.length === 1 ? 0 : n] ? a[a.length === 1 ? 0 : n]! : b[b.length === 1 ? 0 : n]!));
    };
    const value = expression();
    if (at !== tokens.length) throw new Error(`${text}: ${tokens.slice(at).join(" ")} is left`);
    return value;
  };
  let discarded = false;
  for (const line of body.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const [, stay] = /^if \((.*)\) discard;$/.exec(line) ?? [];
    if (stay) { discarded ||= !!evaluate(stay)[0]; continue; }
    const [, back] = /^return (.*);$/.exec(line) ?? [];
    if (back) return { out: vars, result: evaluate(back), discarded };
    const [, , kind, size, name, right] = /^((float|half)(\d?) )?(\w+) = (.*);$/.exec(line)!;
    const value = evaluate(right!), [as, many] = kind ? [kind, Number(size || 1)] : kinds.get(name!)!;
    if (value.length !== many && !(kind && value.length === 1)) throw new Error(`${line}: ${value.length} components`);
    vars[name!] = round(as, value.length === many ? value : Array(many).fill(value[0]));
  }
  return { out: vars, discarded };
}
const LEVELS = [["<", ">", "<=", ">=", "==", "!="], ["+", "-"], ["*", "/"]];
const OPERATORS: Record<string, (a: Value, b: Value) => Value> = {
  "+": zip((a, b) => a + b), "-": zip((a, b) => a - b), "*": zip((a, b) => a * b), "/": zip((a, b) => a / b),
  "<": zip((a, b) => Number(a < b)), ">": zip((a, b) => Number(a > b)), "<=": zip((a, b) => Number(a <= b)), ">=": zip((a, b) => Number(a >= b)), "==": zip((a, b) => Number(a === b)), "!=": zip((a, b) => Number(a !== b)),
};
const each = (f: (x: number) => number) => (v: Value) => v.map(f);
const CALLS: Record<string, (...v: Value[]) => Value> = {
  dot: (a, b) => [a!.reduce((s, x, n) => s + x * b![n]!, 0)], min: (a, b) => zip(Math.min)(a!, b!), max: (a, b) => zip(Math.max)(a!, b!),
  saturate: each((x) => Math.min(1, Math.max(0, x))), abs: each(Math.abs), rsqrt: each((x) => 1 / Math.sqrt(x)), exp2: each((x) => 2 ** x), log2: each(Math.log2),
  floor: each(Math.floor), frac: each((x) => x - Math.floor(x)), trunc: each(Math.trunc),
};

/** What a graph's node is, by itself: the reference. */
export function reckon(n: Node, leaf: (n: Node) => number, sample: Sampler, memo = new Map<Node, number>(), texels = new Map<Node, Value>()): number {
  const known = memo.get(n);
  if (known !== undefined) return known;
  const go = (a: Node) => reckon(a, leaf, sample, memo, texels);
  const v = ((): number => {
    if (n.op === "const") return float(n.word!);
    if (n.op === "unpack" && n.args[0]!.op === "tex") {
      const t = n.args[0]!;
      let texel = texels.get(t);
      if (!texel) texels.set(t, (texel = sample(t.key!, go(t.args[0]!), go(t.args[1]!), t.part || !t.args[2] ? 0 : go(t.args[2]), t.part ? go(t.args[2]!) : undefined)));
      return texel["abcd".indexOf(n.part![1]!)]!;
    }
    if (!n.args.length) return leaf(n);
    const [a, b, c] = n.args as [Node, Node, Node];
    switch (n.op) {
      case "fadd": return go(a) + go(b);
      case "fsub": return go(a) - go(b);
      case "fmul": return go(a) * go(b);
      case "fmin": return Math.min(go(a), go(b));
      case "fmax": return Math.max(go(a), go(b));
      case "fmaxabs": return Math.max(Math.abs(go(a)), Math.abs(go(b)));
      case "recip": return 1 / go(a);
      case "recipsqrt": return 1 / Math.sqrt(go(a));
      case "exp": return 2 ** go(a);
      case "log": return Math.log2(go(a));
      case "floor": return Math.floor(go(a));
      case "fract": return go(a) - Math.floor(go(a));
      case "itof": return go(a);
      case "ftoi": return Math.trunc(go(a));
      case "select": { const t = go(a); return { ns: t < 0, nc: t >= 0, zs: t === 0, zc: t !== 0 }[n.cond as "ns"] ? go(b) : go(c); }
    }
    throw new Error(`no ${n.op}`);
  })();
  memo.set(n, v);
  return v;
}
