// What the walk can do with less of, as the game declares it for every device
// alike (walk/quality.json), for `src/play/stats.rs`: out/edinburgh/quality.json.
//   bun scenes/edinburgh/quality.ts <EdinburghRT checkout>
import { resolve } from "node:path";

// The street and its textures are decided here, on the build machine: cook.py
// makes one level of them, and the device shows which.
const COOKED: Record<string, number> = { street: 1, textures: 1 };

const plan = await Bun.file(resolve(process.argv[2]!, "walk/quality.json")).json();
for (const axis of plan.axes) if (axis.needs) Object.assign(axis, { fixed: true, level: COOKED[axis.name] ?? axis.steps.length - 1 });
await Bun.write(new URL("../../out/edinburgh/quality.json", import.meta.url).pathname, JSON.stringify(plan));
