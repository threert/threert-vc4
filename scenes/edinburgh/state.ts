// What src/play/state.rs is made from: the walk's state as it is before the first frame (its shape does not depend on the
// ground), and what of the walk never changes.
import { statures } from "./game/walk/crowd.ts";
import { moods } from "./game/walk/forecast.ts";
import { simulate } from "./game/walk/simulation.ts";

export default simulate({ inside: () => true, elevation: () => 87 }).state;

export const facts = {
  /** The hours whose sun is baked into the street: of the dry one, and of the one after the rain. */
  baked: [moods[0]!.hour, moods[3]!.hour],
  statures,
};
