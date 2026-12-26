// Where the camera of EdinburghRT's walk can be, for `sight cell=...`: the
// ground's height at every sixteenth of a metre that the traveller's camera can
// reach from the start, and the height of the paving everywhere.
//   bun scenes/edinburgh/area.ts <EdinburghRT checkout>
import { resolve } from "node:path";

const root = resolve(process.argv[2]!);
process.env.EDINBURGH_VITA_OUT = resolve("out/edinburgh/record");
const { district } = await import(`${root}/vita/cook/survey.mjs`);
const { courtFloor } = await import(`${root}/walk/close-grade.ts`);
const [W, H, X, Y, SCALE] = [1984, 1120, -64, 295, 16];
// walk/play.ts: the room a body and a camera need, the highest step and the
// longest arm between the two.
const BODY = 0.415, CAMERA = 0.115, STEP = 0.237, ARM = 5.9;
const start = [-39.82, 315.92];

const at = (i: number, j: number): [number, number] => [X + i / SCALE, Y + j / SCALE];
const paving = new Float32Array(W * H), floor = new Float32Array(W * H);
for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
  const [x, y] = at(i, j);
  paving[j * W + i] = district.elevation(x, y);
  floor[j * W + i] = courtFloor(x, y) ?? paving[j * W + i]!;
}
/** Everything next to `from`, in steps to the four sides, that `may` be entered. */
function flood(from: number[], may: (to: number, back: number) => boolean): Uint8Array {
  const seen = new Uint8Array(W * H), next = from.slice();
  for (const n of next) seen[n] = 1;
  for (let n = next.pop(); n !== undefined; n = next.pop()) {
    for (const to of [n - 1, n + 1, n - W, n + W]) {
      if (to < 0 || to >= W * H || seen[to] || !may(to, n)) continue;
      seen[to] = 1;
      next.push(to);
    }
  }
  return seen;
}
const open = (n: number, r: number) => floor[n]! > 0 && district.inside(...at(n % W, (n / W) | 0), r) as boolean;
const first = Math.round((start[1]! - Y) * SCALE) * W + Math.round((start[0]! - X) * SCALE);
const body = flood([first], (to, back) => Math.abs(floor[to]! - floor[back]!) < STEP && open(to, BODY));
// A camera is no farther from some body than its arm.
const coarse = new Set<number>(), cell = 8;
for (let n = 0; n < W * H; n++) if (body[n]) coarse.add(((n / W / cell) | 0) * W + (((n % W) / cell) | 0));
const reach = Math.ceil((ARM * SCALE) / cell);
const near = (n: number) => {
  const i = ((n % W) / cell) | 0, j = (n / W / cell) | 0;
  for (let b = -reach; b <= reach; b++) for (let a = -reach; a <= reach; a++) if (a * a + b * b <= reach * reach && coarse.has((j + b) * W + i + a)) return true;
  return false;
};
const camera = flood([...body.keys()].filter((n) => body[n]), (to) => open(to, CAMERA) && near(to));
for (let n = 0; n < W * H; n++) if (!camera[n]) floor[n] = 0;
const count = (a: Uint8Array) => a.reduce((s, v) => s + v, 0) / SCALE ** 2;
console.log(`the traveller can stand on ${count(body).toFixed(0)} m2, the camera over ${count(camera).toFixed(0)} m2`);
for (const size of [1, 1.5, 2, 2.5, 3]) {
  const cells = new Set<number>();
  for (let n = 0; n < W * H; n++) if (camera[n]) cells.add(Math.floor((n / W | 0) / SCALE / size) * 4096 + Math.floor((n % W) / SCALE / size));
  console.log(`  ${cells.size} cells of ${size} m`);
}
const head = new Uint8Array(24), view = new DataView(head.buffer);
head.set(new TextEncoder().encode("EDA1"));
[X, Y, SCALE].forEach((v, n) => view.setFloat32(4 + n * 4, v, true));
[W, H].forEach((v, n) => view.setUint32(16 + n * 4, v, true));
await Bun.write("out/edinburgh/area.bin", new Blob([head, floor, paving]));
