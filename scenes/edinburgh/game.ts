// EdinburghRT's own game for vc4rt, as two scripts of one realm in out/edinburgh:
//   walk.js   the whole walk without its picture (walk/simulation.ts), through walk.ts beside this file
//   hud.js    walk/hud.tsx, its HUD, with the letters and styles in hud.pak
// and src/play/state.rs, the walk's state as structs. ThreeRT makes all three from the game as it is: console/state for the
// walk and its state, cli/src/hud.ts for the HUD.
//   bun scenes/edinburgh/game.ts <EdinburghRT, or the port that is linked to it>
// THREERT is a checkout of ThreeRT with its packages installed, beside this repository by default.
import { copyFileSync, existsSync, lstatSync, mkdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const HERE = resolve(import.meta.dir, "../.."), OUT = join(HERE, "out/edinburgh"), LINK = join(import.meta.dir, "game");
// A port has the game's folder as a link.
const game = dirname(realpathSync(join(resolve(process.argv[2]!), "walk")));
const THREERT = resolve(process.env.THREERT ?? join(HERE, "../ThreeRT"));
if (!existsSync(join(THREERT, "console/state/bundle.ts"))) throw new Error(`${THREERT} has no console/state: THREERT names a checkout of ThreeRT`);
const { bundle, layoutOf, factsOf, put } = await import(join(THREERT, "console/state/bundle.ts"));
const { rust } = await import(join(THREERT, "console/state/layout.ts"));
const { compileHud, shareSource } = await import(join(THREERT, "cli/src/hud.ts"));

if (lstatSync(LINK, { throwIfNoEntry: false })) rmSync(LINK);
symlinkSync(game, LINK);
mkdirSync(OUT, { recursive: true });

const of = join(import.meta.dir, "state.ts"), state = await layoutOf(of);
put(join(HERE, "src/play/state.rs"), rust(state, "EdinburghRT's walk") + await factsOf(of));

const walk = join(import.meta.dir, "walk.ts"), entry = join(OUT, "entry.ts");
const hud = await compileHud({ game: walk, hud: join(game, "walk/hud.tsx"), host: join(HERE, "pocket.host.json"), packages: THREERT, work: join(THREERT, "out/hud/edinburgh-vc4") });
// The HUD shares the game's modules: the game's script hands them over.
writeFileSync(entry, `${shareSource(hud.shared)}import ${JSON.stringify(walk)};\n`);
const { code, modules } = await bundle(entry, { state, format: "iife" });
writeFileSync(join(OUT, "walk.js"), code);
copyFileSync(hud.script, join(OUT, "hud.js"));
copyFileSync(hud.pak, join(OUT, "hud.pak"));
console.log(`out/edinburgh: walk.js ${(code.length / 1024).toFixed(0)} KB of ${modules.length} modules, a state of ${state.length} numbers; hud.js ${(Bun.file(join(OUT, "hud.js")).size / 1024).toFixed(0)} KB`);
