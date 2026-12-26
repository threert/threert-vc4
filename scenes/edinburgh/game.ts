// EdinburghRT's own game code as one module, out/edinburgh/game.js: walk/play.ts
// and the modules behind it, through the entry its Vita build uses, the light of
// walk/daylight.ts and the controls of walk/controls.ts. Then app/main.tsx, which
// is that game and its HUD, as walk.js and walk.pak for vc4rt.
//   bun scenes/edinburgh/game.ts <EdinburghRT checkout>
// THREERT is a checkout of ThreeRT, beside this repository by default: the HUD is
// its packages/hud.
//
// The host gives `host.elevation(x, y)`, `host.inside(x, y, r)` and
// `host.emit(state, light)`; the module gives `tick(dt, buttons, lx, ly, rx, ry,
// jump)`, whose arguments vita/aot/game.ts reads, the game itself and its controls.
import { copyFileSync, cpSync, existsSync, mkdirSync, rmSync, symlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const root = resolve(process.argv[2]!), HERE = resolve(import.meta.dir, "../..");

// The sky over a white floor: the cloud picture over the upper half, times a
// gradient that is linear in its two colours. So two colours hold the integral.
const W = 2048, H = 1024, FALLOFF = 6.6;
const half = new Float16Array(await Bun.file(`${root}/walk/scene/clouds.bin`).arrayBuffer());
const overhead = [0, 0, 0], around = [0, 0, 0];
for (let y = H / 2; y < H; y++) {
  const e = ((y + 0.5) / H - 0.5) * Math.PI, up = Math.sin(e), h = Math.exp(-up * FALLOFF);
  const area = ((2 * Math.PI * Math.PI) / (W * H)) * Math.cos(e) * up / Math.PI;
  for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) {
    const v = half[(y * W + x) * 4 + c]! * area;
    overhead[c]! += v * (1 - h);
    around[c]! += v * h;
  }
}

/** What a renderer reads of the sky, 19 numbers:
 *   0 zenith, 3 horizon, 6 forward glare: factors of the cloud picture
 *   9 the sun's irradiance, 12 haze, 15 its density
 *   16 light from the sky on level ground, over pi */
const entry = `
import * as T from "three/webgpu";
import { seasons, site } from ${JSON.stringify(`${root}/walk/daylight.ts`)};
import { game as walk } from ${JSON.stringify(`${root}/vita/aot/game.ts`)};
import { walkControls } from ${JSON.stringify(`${root}/walk/controls.ts`)};
import { host, game } from "edinburgh:host";
export { walk };
export const { touch } = walkControls(walk);
const OVERHEAD = ${JSON.stringify(overhead)}, AROUND = ${JSON.stringify(around)};
const scene = { userData: {} }, sun = { color: new T.Color(), position: new T.Vector3(), intensity: 0, userData: { angularDiameter: 0.53 } };
const atmosphere = seasons(site.latitude, site.declination, site.heading)(scene, sun);
const light = new Float32Array(19), last = [NaN, NaN, NaN, NaN];
function sky(s) {
  // Nothing here depends on more than the hour and the weather.
  if (last.every((v, n) => v === s[16 + n])) return;
  for (let n = 0; n < 4; n++) last[n] = s[16 + n];
  atmosphere({ hour: s[16], rain: s[17], wet: s[18], cover: s[19] });
  const g = scene.userData.threeRTEnvironmentGradient, b = scene.backgroundIntensity;
  if (g.falloff !== ${FALLOFF}) throw new Error("the sky's falloff is another one");
  scene.userData.threeRTEnvironmentTint.toArray(light, 0);
  g.horizon.toArray(light, 3);
  g.forward.toArray(light, 6);
  for (let n = 0; n < 9; n++) light[n] *= b;
  sun.color.toArray(light, 9);
  for (let n = 9; n < 12; n++) light[n] *= sun.intensity;
  scene.fog.color.toArray(light, 12);
  light[15] = scene.fog.density;
  for (let n = 0; n < 3; n++) light[16 + n] = light[n] * OVERHEAD[n] + light[3 + n] * AROUND[n];
}
export const tick = (...input) => {
  game.tick(...input);
  sky(game.state);
  host.emit(game.state, light);
};
`;
/** three without its renderer: the arithmetic, and stand-ins for the rest. */
const three = `
export { Color } from ${JSON.stringify(`${root}/node_modules/three/src/math/Color.js`)};
export { Vector3 } from ${JSON.stringify(`${root}/node_modules/three/src/math/Vector3.js`)};
export * as MathUtils from ${JSON.stringify(`${root}/node_modules/three/src/math/MathUtils.js`)};
import { Color } from ${JSON.stringify(`${root}/node_modules/three/src/math/Color.js`)};
export class FogExp2 { constructor(color, density) { this.color = new Color(color); this.density = density; } }
export class PerspectiveCamera {
  constructor(fov, aspect) { this.fov = fov; this.aspect = aspect; this.rotation = { set() {} }; this.position = { set() {} }; }
  updateProjectionMatrix() {}
}`;
/** Whatever node a material would be made of. */
const tsl = `
const node = new Proxy(function () {}, { get: () => node, apply: () => node });
export const equirectUV = node, mix = node, positionWorldDirection = node, smoothstep = node, texture = node, uniform = node;`;
/** The part of a module that the game needs, without what builds its meshes. */
async function part(path: string, from: RegExp, rest = ""): Promise<string> {
  const found = (await Bun.file(path).text()).match(from);
  if (!found) throw new Error(`${path} is not what it was`);
  return found[0] + rest;
}
/** A module with one more thing to see of it. */
async function shown(path: string, before: string, more: string): Promise<string> {
  const text = await Bun.file(path).text();
  if (!text.includes(before)) throw new Error(`${path} is not what it was`);
  return text.replace(before, more + before);
}
const made = await Bun.build({
  entrypoints: ["edinburgh:entry"],
  format: "esm",
  target: "browser",
  minify: { syntax: true, whitespace: true, identifiers: false },
  plugins: [{
    name: "edinburgh",
    setup(build) {
      const modules: Record<string, string> = {
        "edinburgh:entry": entry, "three/webgpu": three, "three/tsl": tsl,
        "edinburgh:host": "export const host = globalThis.host; export const game = { tick: null, state: null }; export const vita = { elevation: host.elevation, inside: host.inside, register(f) { game.tick = f; }, emit(s) { game.state = s; } };",
      };
      build.onResolve({ filter: /^(edinburgh:|three\/(webgpu|tsl)$)/ }, ({ path }) => ({ path, namespace: "made" }));
      build.onResolve({ filter: /\/wasi\.ts$/ }, () => ({ path: "edinburgh:host", namespace: "made" }));
      build.onLoad({ filter: /.*/, namespace: "made" }, ({ path }) => ({ loader: "js", contents: modules[path]!, resolveDir: root }));
      build.onLoad({ filter: /\/walk\/play\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await shown(path, "get touring()", "get stage() { return stage },\n    ") }));
      build.onLoad({ filter: /\/vita\/aot\/game\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await shown(path, "vita.register(tick)", "export { game }\n") }));
      build.onLoad({ filter: /\/walk\/scene\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await part(path, /^export const origin = \[.*?\]/m) }));
      // The driving model needs each car's dimensions, not its mesh.
      build.onLoad({ filter: /\/walk\/vehicle\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await part(path, /^const modelY = [\s\S]*?(?=^export type Vehicle )/m, "\nexport const loadCars = 0;") }));
    },
  }],
});
if (!made.success) throw new AggregateError(made.logs, "the game does not build");
const OUT = join(HERE, "out/edinburgh"), text = await made.outputs[0]!.text();
await Bun.write(join(OUT, "game.js"), text);
await Bun.write(join(OUT, "game.d.ts"), `import type { Hud } from "@threert/hud";
export function tick(dt: number, buttons: number, lx: number, ly: number, rx: number, ry: number, jump: number): void;
export const walk: { tap(code: string): void; readonly touring: boolean; readonly stage: number; sky: { state: { headlights: boolean } } };
export const touch: Pick<Hud, "left" | "right" | "bottom"> & Required<Pick<Hud, "top">>;
`);

// PocketJS's compiler bakes letters and styles of the modules that are not in
// node_modules, and those find Solid and PocketJS in the directories above them.
const threert = resolve(process.env.THREERT ?? join(HERE, "../ThreeRT")), hud = join(threert, "packages/hud"), copy = join(HERE, "out/hud"), link = join(HERE, "node_modules/@threert/hud");
if (!existsSync(join(hud, "package.json"))) throw new Error(`${hud} is not there: THREERT names a checkout of ThreeRT with packages/hud`);
rmSync(copy, { recursive: true, force: true });
for (const part of ["package.json", "src"]) cpSync(join(hud, part), join(copy, part), { recursive: true });
mkdirSync(dirname(link), { recursive: true });
rmSync(link, { recursive: true, force: true });
symlinkSync(copy, link, "dir");
const compiled = Bun.spawnSync(
  [process.execPath, "x", "pocket", "compile", "--config", join(import.meta.dir, "app/pocket.host.config.ts"), "--target", join(HERE, "pocket.host.json"), "--outdir", join(OUT, "app")],
  { cwd: HERE, stdout: "inherit", stderr: "inherit" },
);
if (!compiled.success) throw new Error("the walk's app does not compile");
for (const end of ["js", "pak"]) copyFileSync(join(OUT, `app/walk.${end}`), join(OUT, `walk.${end}`));
console.log(`out/edinburgh/walk.js: ${(Bun.file(join(OUT, "walk.js")).size / 1024).toFixed(0)} KB, of which the game ${(text.length / 1024).toFixed(0)} KB`);
