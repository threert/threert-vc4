import { defineHostConfig } from "@pocketjs/framework/host-config";

/** The walk's script and HUD for vc4rt: `bun scenes/edinburgh/game.ts` compiles it. */
export default defineHostConfig({
  hosts: ["../../../pocket.host.json"],
  app: {
    id: "dev.threert.edinburgh",
    title: "EdinburghRT",
    version: "2.0.0",
    entry: "main.tsx",
    output: "walk",
    framework: "solid",
    viewport: { fixed: { logical: [[640, 360]], presentation: "native" } },
    tickHz: 30,
    features: ["input.touch", "text.glyphs.baked"],
  },
});
