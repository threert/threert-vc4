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
const { seasons, site } = await import(`${root}/walk/daylight.ts`);
const T = await import(Bun.resolveSync("three/webgpu", `${root}/walk`));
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

// The light of each frame, from the project's own model (walk/daylight.ts):
//   0 zenith, 3 horizon, 6 forward glare: factors of the cloud picture
//   9 the sun's irradiance, 12 haze, 15 its density
//   16 light from the sky on level ground, over pi (radiance of a white floor)
//   19 slope of the ground along x and y and its height below the eye
const LIGHT = 22;
const scene = new T.Scene(), sun = new T.DirectionalLight();
scene.environment = new T.Texture();
sun.userData.angularDiameter = 0.53;
const atmosphere = seasons(site.latitude, site.declination, site.heading)(scene, sun);
// The cloud picture at 64 by 32, for the integral over the sky.
const W = 2048, H = 1024, CW = 64, CH = 32;
const half = new Float16Array(await Bun.file(`${root}/walk/scene/clouds.bin`).arrayBuffer());
const clouds = new Float32Array(CW * CH * 3);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) clouds[(((y * CH) / H | 0) * CW + ((x * CW) / W | 0)) * 3 + c]! += half[(y * W + x) * 4 + c]! / ((W / CW) * (H / CH));
const light = new Float32Array(frames.length * LIGHT);
frames.forEach((s, n) => {
  atmosphere({ hour: s[16]!, rain: s[17]!, wet: s[18]!, cover: s[19]! });
  const at = n * LIGHT, g = scene.userData.threeRTEnvironmentGradient, b = scene.backgroundIntensity;
  const zenith = scene.userData.threeRTEnvironmentTint;
  zenith.toArray(light, at);
  g.horizon.toArray(light, at + 3);
  g.forward.toArray(light, at + 6);
  for (let i = 0; i < 9; i++) light[at + i]! *= b;
  sun.color.toArray(light, at + 9);
  for (let i = 9; i < 12; i++) light[at + i]! *= sun.intensity;
  scene.fog.color.toArray(light, at + 12);
  light[at + 15] = scene.fog.density;
  const area = (2 * Math.PI * Math.PI) / (CW * CH);
  for (let y = CH / 2; y < CH; y++) {
    const e = ((y + 0.5) / CH - 0.5) * Math.PI, up = Math.sin(e), h = Math.exp(-up * g.falloff);
    for (let x = 0; x < CW; x++) for (let c = 0; c < 3; c++) {
      const sky = light[at + c]! * (1 - h) + light[at + 3 + c]! * h;
      light[at + 16 + c]! += (clouds[(y * CW + x) * 3 + c]! * sky * up * Math.cos(e) * area) / Math.PI;
    }
  }
  const [x, y] = [s[0]!, s[1]!];
  const slope = (a: number, b: number) => {
    const p = district.elevation(x + a, y + b), q = district.elevation(x - a, y - b);
    return p && q ? Math.max(-0.12, Math.min(0.12, (p - q) / 16)) : 0;
  };
  light.set([slope(8, 0), slope(0, 8), district.elevation(x, y)], at + 19);
});
await Bun.write("out/edinburgh/light.bin", new Uint8Array(light.buffer));
await Bun.write("out/edinburgh/tour.bin", new Uint8Array(Buffer.concat(frames.map((f) => Buffer.from(f.buffer)))));
const round = (n: number, d = 2) => Number(n.toFixed(d));
console.log(frames.length, "frames");
for (let n = 0; n < frames.length; n += 150) {
  const s = frames[n]!;
  console.log(n / HZ, "eye", [0, 1, 2].map((i) => round(s[i]!)).join(" "), "yaw", round(s[3]!), "pitch", round(s[4]!), "fov", round(s[5]!), "hour", round(s[16]!), "rain", round(s[17]!), "wet", round(s[18]!), "cover", round(s[19]!), "lamps", round(s[20]!), round(s[21]!), "sun", [27, 28, 29].map((i) => round(s[i]!)).join(" "));
  const l = [...light.subarray(n * LIGHT, (n + 1) * LIGHT)].map((x) => round(x, 3));
  console.log("   zenith", l.slice(0, 3).join(" "), "horizon", l.slice(3, 6).join(" "), "sun", l.slice(9, 12).join(" "), "haze", l.slice(12, 16).join(" "), "sky", l.slice(16, 19).join(" "), "ground", l.slice(19).join(" "));
}
