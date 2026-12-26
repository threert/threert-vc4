// Compiles an app of components for vc4rt with PocketJS: a script, and the fonts
// and styles it uses. The app imports ThreeRT's HUD as `@threert/hud`; THREERT is
// a checkout of ThreeRT, beside this repository by default.
import { copyFileSync, cpSync, existsSync, mkdirSync, rmSync, symlinkSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const HERE = resolve(import.meta.dir, "..");

/** `config` is the app's pocket.host.config.ts, whose `output` is `name`; writes
 *  `<out>/<name>.js` and `.pak`. The app has to lie in this repository: letters
 *  and styles are baked of modules outside node_modules, and those find Solid and
 *  PocketJS in the directories above them. So the HUD is copied to out/hud. */
export async function compile(config: string, name: string, out: string, threert = process.env.THREERT ?? join(HERE, "../ThreeRT")): Promise<void> {
  const hud = join(resolve(threert), "packages/hud"), copy = join(HERE, "out/hud"), link = join(HERE, "node_modules/@threert/hud");
  if (!existsSync(join(hud, "package.json"))) throw new Error(`${hud} is not there: THREERT names a checkout of ThreeRT with packages/hud`);
  rmSync(copy, { recursive: true, force: true });
  for (const part of ["package.json", "src"]) cpSync(join(hud, part), join(copy, part), { recursive: true });
  mkdirSync(dirname(link), { recursive: true });
  rmSync(link, { recursive: true, force: true });
  symlinkSync(copy, link, "dir");
  const made = join(out, "app");
  const { success } = Bun.spawnSync(
    [process.execPath, "x", "pocket", "compile", "--config", config, "--target", join(HERE, "pocket.host.json"), "--outdir", made],
    { cwd: HERE, stdout: "inherit", stderr: "inherit" },
  );
  if (!success) throw new Error(`${config} does not compile`);
  for (const end of ["js", "pak"]) copyFileSync(join(made, `${name}.${end}`), join(out, `${name}.${end}`));
}
