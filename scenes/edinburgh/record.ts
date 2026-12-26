// The guided walk of EdinburghRT as a table: runs that project's own game code
// (walk/play.ts and the modules behind it) and writes the 144 floats it hands
// to a renderer, thirty times a second. bun record.ts <EdinburghRT checkout>
import { plugin } from "bun";
import { resolve } from "node:path";

const root = resolve(process.argv[2]!);
let tick: (...n: number[]) => void = () => {};
let state = new Float32Array();
plugin({
  name: "edinburgh-host",
  setup(build) {
    // The game imports its host calls from here.
    build.module("edinburgh:host", () => ({
      loader: "object",
      exports: {
        vita: {
          elevation: (x: number, y: number) => district.elevation(x, y),
          inside: (x: number, y: number, r: number) => district.inside(x, y, r),
          register: (f: typeof tick) => { tick = f; },
          emit: (s: Float32Array) => { state = s; },
        },
      },
    }));
    build.onLoad({ filter: /vita\/aot\/game\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: (await Bun.file(path).text()).replace("'./wasi.ts'", "'edinburgh:host'") }));
  },
});
process.env.EDINBURGH_VITA_OUT = resolve("out/edinburgh/record");
const { district } = await import(`${root}/vita/cook/survey.mjs`);
await import(`${root}/vita/aot/game.ts`);
const CROSS = 16384, HZ = 30;
const frames: Float32Array[] = [];
tick(1 / HZ, 0, 0, 0, 0, 0, 1);
tick(1 / HZ, CROSS, 0, 0, 0, 0, 0);
for (let n = 0; n < 60 * HZ; n++) {
  tick(1 / HZ, 0, 0, 0, 0, 0, 0);
  if (n > 30 && !(state[23]! > 0)) break;
  frames.push(state.slice());
}
await Bun.write("out/edinburgh/tour.bin", new Uint8Array(Buffer.concat(frames.map((f) => Buffer.from(f.buffer)))));
const round = (n: number, d = 2) => Number(n.toFixed(d));
console.log(frames.length, "frames");
for (let n = 0; n < frames.length; n += 150) {
  const s = frames[n]!;
  console.log(n / HZ, "eye", [0, 1, 2].map((i) => round(s[i]!)).join(" "), "yaw", round(s[3]!), "pitch", round(s[4]!), "fov", round(s[5]!), "hour", round(s[16]!), "rain", round(s[17]!), "wet", round(s[18]!), "lamps", round(s[20]!), "sun", [27, 28, 29].map((i) => round(s[i]!)).join(" "));
}
