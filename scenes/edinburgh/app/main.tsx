// EdinburghRT's game under a HUD of components. The game says what its controls
// are, as it does on every other platform (walk/controls.ts); `@threert/hud`
// has their places and what a finger does on them.
import { mount } from "@pocketjs/framework";
import { onFrame } from "@pocketjs/framework/lifecycle";
import { Pad, type Hud } from "@threert/hud";
import { HudView } from "@threert/hud/components";
import { tick, touch, walk } from "../../../out/edinburgh/game.js";

/** What vc4rt gives a walk: src/play/game.rs. */
declare const host: {
  /** Seconds, buttons, both sticks and a stop to start over at: what a script presses (`do=` in src/play/mod.rs). */
  input(): [number, number, number, number, number, number, number];
  /** Whether the panel shows controls. */
  controls: boolean;
  leave(): void;
};

const STOPS = ["Royal Mile", "The arcade", "Parliament Square", "High Street", "Cathedral porch", "St Giles’ Cathedral", "Tron Kirk", "The east end", "The close"];
/** Keys that this panel's device has no keyboard for, and no way out of its own. */
const hud: Hud = {
  ...touch,
  top: [
    {
      label: "Tesla", icon: "M3 15v-2.5l2.6-1L8.4 8h6.4l3.6 3.4 2.6 1V15zM8.8 16a1.9 1.9 0 1 1-3.8 0 1.9 1.9 0 1 1 3.8 0M19 16a1.9 1.9 0 1 1-3.8 0 1.9 1.9 0 1 1 3.8 0",
      run: () => walk.tap("KeyH"),
    },
    { label: "Beams", icon: "M10 6c5 0 8 2.7 8 6s-3 6-8 6zM7 8.5L3 9.500M7 12H3M7 15.5l-4 1", run: () => walk.tap("KeyU"), pressed: () => walk.sky.state.headlights },
    ...touch.top,
  ],
  exit: { label: "Exit", icon: "M6 6l12 12M18 6L6 18", run: () => host.leave() },
  title: () => (walk.touring ? "Guided walk" : STOPS[walk.stage]!),
};
const pad = new Pad();
const either = (scripted: number, thumb: number) => scripted || thumb;

mount(() => {
  // Before the HUD's own, which shows what this frame has made of the game.
  onFrame(() => {
    const [dt, buttons, lx, ly, rx, ry, jump] = host.input();
    tick(dt, buttons, either(lx, pad.move.x), either(ly, pad.move.y), either(rx, pad.look.x), either(ry, pad.look.y), jump);
  });
  return host.controls ? <HudView hud={hud} pad={pad} /> : null;
});
