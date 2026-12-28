// EdinburghRT's walk for vc4rt. The game's walk/simulation.ts is all of it, as in the browser. This says what the panel and
// a script ask for, and hands the renderer the walk's state as a row of numbers, which src/play/state.rs reads by the same
// names. The HUD (walk/hud.tsx) is a script of its own in the same realm, and asks the game itself.
import { length, write } from "threert:state";
import { idle, type Action } from "./game/walk/actions.ts";
import { courtFloor } from "./game/walk/close-grade.ts";
import { session } from "./game/walk/session.ts";
import { simulate } from "./game/walk/simulation.ts";

/** src/play/game.rs. */
declare const host: {
  inside(x: number, y: number, r: number): boolean;
  elevation(x: number, y: number): number;
  leave(): void;
  emit(row: Float32Array): void;
};
type Some<T> = { [K in keyof T]?: T[K] extends object ? Some<T[K]> : T[K] };

const { state, game, press, advance } = simulate({ inside: host.inside, elevation: (x, y) => courtFloor(x, y) ?? host.elevation(x, y) });
session.walk = game;
session.leave = host.leave;
const row = new Float32Array(length), input = idle();

/** Writes what is there over what the walk says. */
function put(to: any, from: any) {
  for (const name in from) if (from[name] !== null && typeof from[name] === "object") put(to[name], from[name]);
    else if (name in to) to[name] = from[name];
    else throw new Error(`the walk's state has no ${name}`);
}
/** A picture that somebody sets up: any part of the state, in the walk's own words. Its sky follows from its weather. */
let photo: Some<typeof state> | undefined;
/** `asked`: actions of walk/actions.ts with a space between them, and `mood:3` for one with a number. Both sticks are
 * right and down, and one that is 0 is the thumb's on the HUD. */
function tick(dt: number, asked: string, lx: number, ly: number, rx: number, ry: number, run: boolean) {
  for (const one of asked ? asked.split(" ") : []) {
    const [action, n] = one.split(":");
    press(action as Action, n ? +n : 0);
  }
  if (photo?.weather) Object.assign(game.sky.state, photo.weather);
  const { move, look } = session;
  input.move.x = lx || move.x;
  input.move.y = ly || move.y;
  input.look.x = rx || look.x;
  input.look.y = ry || look.y;
  input.run = run;
  advance(dt, input);
  if (photo) put(state, photo);
  write(state, row);
  host.emit(row);
}
Object.assign(globalThis, {
  tick,
  photo(text: string) {
    photo = JSON.parse(text);
    if (!game.sky.paused) press("pause");
  },
});
