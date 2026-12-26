// EdinburghRT's own game for vc4rt, as two scripts of one realm in out/edinburgh:
//   walk.js   walk/play.ts and the modules behind it, through the entry its Vita
//             build uses, and the light of walk/daylight.ts
//   hud.js    walk/hud.tsx, its HUD, with the letters and styles in hud.pak
//   bun scenes/edinburgh/game.ts <EdinburghRT checkout>
// THREERT is a checkout of ThreeRT with its packages installed, beside this
// repository by default: its cli/src/hud.ts compiles a HUD, here as for every host.
//
// The host gives `host.elevation(x, y)`, `host.inside(x, y, r)`, `host.leave()` and
// `host.emit(state, light)`, and calls `tick(dt, buttons, lx, ly, rx, ry, jump)`,
// whose arguments vita/aot/game.ts reads. A stick that is 0 is the thumb's.
import { copyFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(process.argv[2]!), HERE = resolve(import.meta.dir, "../.."), OUT = join(HERE, "out/edinburgh");
const THREERT = resolve(process.env.THREERT ?? join(HERE, "../ThreeRT"));
if (!existsSync(join(THREERT, "cli/src/hud.ts"))) throw new Error(`${THREERT} has no cli/src/hud.ts: THREERT names a checkout of ThreeRT`);
const { compileHud, shareSource } = await import(join(THREERT, "cli/src/hud.ts"));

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
import { session } from ${JSON.stringify(`${root}/walk/session.ts`)};
import { motor } from ${JSON.stringify(`${root}/walk/traffic.ts`)};
import { ultraRed, pearlWhite } from ${JSON.stringify(`${root}/walk/vehicle.ts`)};
import { host, game } from "edinburgh:host";
session.walk = walk;
session.leave = host.leave;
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
/** A picture that somebody sets up: the camera, where the traveller stands, x of
 * both cars in their lanes, and the hour. The street is empty but for them. */
let photo;
globalThis.photo = text => { photo = JSON.parse(text); walk.sky.key("Space"); };
function arrange(s) {
  const { eye, yaw, pitch, fov = 49, hero, head = 0, cars, steer = [0, 0] } = photo;
  s.set([...eye, yaw, pitch, fov, hero[0], hero[1], host.elevation(hero[0], hero[1]), hero[2], 0, 0, photo.pose ?? 0, 0, head, 0]);
  [ultraRed, pearlWhite].forEach((spec, n) => {
    const p = motor({ elevation: host.elevation }, spec, cars[n]).advance(0, { x: 1e6, y: 0 });
    s.set([p.x, p.y, p.z, p.yaw, p.pitch, p.roll, 0, photo.brakes ? 1 : 0], 32 + 8 * n);
    s[144 + n] = steer[n];
  });
  s.fill(0, 48, 144);
}
globalThis.tick = (dt, buttons, lx, ly, rx, ry, jump) => {
  const { move, look } = session;
  if (photo) Object.assign(walk.sky.state, photo.sky);
  game.tick(dt, buttons, lx || move.x, ly || move.y, rx || look.x, ry || look.y, jump);
  if (photo) arrange(game.state);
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
// A file, so that the HUD's compiler sees what the game is made of.
const file = join(OUT, "entry.js");
await Bun.write(file, entry);
const hud = await compileHud({ game: file, hud: join(root, "walk/hud.tsx"), host: join(HERE, "pocket.host.json"), packages: THREERT, work: join(THREERT, "out/hud/edinburgh-vc4") });
const made = await Bun.build({
  entrypoints: [file],
  format: "iife",
  target: "browser",
  minify: { syntax: true, whitespace: true, identifiers: false },
  plugins: [{
    name: "edinburgh",
    setup(build) {
      const modules: Record<string, string> = {
        "three/webgpu": three, "three/tsl": tsl,
        "edinburgh:host": "export const host = globalThis.host; export const game = { tick: null, state: null }; export const vita = { elevation: host.elevation, inside: host.inside, register(f) { game.tick = f; }, emit(s) { game.state = s; } };",
      };
      build.onResolve({ filter: /^(edinburgh:|three\/(webgpu|tsl)$)/ }, ({ path }) => ({ path, namespace: "made" }));
      build.onResolve({ filter: /\/wasi\.ts$/ }, () => ({ path: "edinburgh:host", namespace: "made" }));
      build.onLoad({ filter: /.*/, namespace: "made" }, ({ path }) => ({ loader: "js", contents: modules[path]!, resolveDir: root }));
      build.onLoad({ filter: /\/edinburgh\/entry\.js$/ }, () => ({ loader: "js", contents: shareSource(hud.shared) + entry }));
      build.onLoad({ filter: /\/vita\/aot\/game\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await shown(path, "vita.register(tick)", "export { game }\n") }));
      build.onLoad({ filter: /\/walk\/scene\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await part(path, /^export const origin = \[.*?\]/m) }));
      // The driving model needs each car's dimensions, not its mesh.
      build.onLoad({ filter: /\/walk\/vehicle\.ts$/ }, async ({ path }) => ({ loader: "ts", contents: await part(path, /^const modelY = [\s\S]*?(?=^export type Vehicle )/m, "\nexport const loadCars = 0;") }));
    },
  }],
});
if (!made.success) throw new AggregateError(made.logs, "the game does not build");
const text = await made.outputs[0]!.text();
await Bun.write(join(OUT, "walk.js"), text);
copyFileSync(hud.script, join(OUT, "hud.js"));
copyFileSync(hud.pak, join(OUT, "hud.pak"));
console.log(`out/edinburgh: walk.js ${(text.length / 1024).toFixed(0)} KB, hud.js ${(Bun.file(join(OUT, "hud.js")).size / 1024).toFixed(0)} KB`);
