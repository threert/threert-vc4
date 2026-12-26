// Values the CPU computes once per draw: the expressions `hoist` in hir.ts
// takes out of a program, as a list of steps the runtime runs in order.
import { bits, float, type Cond } from "./isa.ts";

export const STEPS = ["fadd", "fsub", "fmul", "fmin", "fmax", "fmaxabs", "recip", "recipsqrt", "exp", "log", "select:ns", "select:nc", "select:zs", "select:zc"] as const;
export type Argument = { word: number } | { name: string } | { step: number };
export interface Step { op: number; args: Argument[] }

/** Parses expressions into one list of steps, equal ones once. */
export class Steps {
  readonly list: Step[] = [];
  private seen = new Map<string, number>();
  /** The argument an expression's value is at. */
  add(expression: string): Argument {
    const tokens = expression.match(/[()]|[^() ]+/g)!;
    let at = 0;
    const parse = (): Argument => {
      const token = tokens[at++]!;
      if (token.startsWith("#")) return { word: Number(token.slice(1)) };
      if (token.startsWith("$")) return { name: token.slice(1) };
      const op = STEPS.indexOf(tokens[at++]! as (typeof STEPS)[number]);
      if (op < 0) throw new Error(`no step ${tokens[at - 1]}`);
      const args: Argument[] = [];
      while (tokens[at] !== ")") args.push(parse());
      at++;
      const key = JSON.stringify([op, args]);
      let step = this.seen.get(key);
      if (step === undefined) this.seen.set(key, (step = this.list.push({ op, args }) - 1));
      return { step };
    };
    return parse();
  }
}

/** The 32-bit word of a uniform's key, with `value` the named uniforms' values. */
export function word(key: string, value: (name: string) => number): number {
  if (key.startsWith("const:")) return Number(key.slice(6));
  if (!key.startsWith("=")) return bits(value(key));
  const steps = new Steps(), last = steps.add(key.slice(1)), done: number[] = [];
  const get = (a: Argument): number => ("word" in a ? float(a.word) : "name" in a ? value(a.name) : done[a.step]!);
  for (const { op, args } of steps.list) {
    const [a, b, c] = args.map(get) as [number, number, number];
    const [name, cond] = STEPS[op]!.split(":") as [string, Cond | undefined];
    done.push(Math.fround({
      fadd: () => a + b, fsub: () => a - b, fmul: () => a * b, fmin: () => Math.min(a, b), fmax: () => Math.max(a, b), fmaxabs: () => Math.max(Math.abs(a), Math.abs(b)),
      recip: () => 1 / a, recipsqrt: () => 1 / Math.sqrt(a), exp: () => 2 ** a, log: () => Math.log2(a),
      select: () => ({ ns: a < 0, nc: a >= 0, zs: a === 0, zc: a !== 0 }[cond as "ns"] ? b : c),
    }[name as "fadd"]()));
  }
  return bits(get(last));
}
