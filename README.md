# threert-vc4

Three.js on VideoCore IV without OpenGL ES. `compiler/` turns **TSL node graphs into QPU machine code**; `src/` is a Rust runtime for Linux on the Raspberry Pi CM0 that writes the V3D block's control lists, starts them through its registers and shows the result through KMS.

| | |
|---|---|
| `compiler/src/tsl.ts` | three's live node graph to scalar expressions |
| `compiler/src/hir.ts`, `once.ts` | folding, common subexpressions, and uniform-only expressions moved to the CPU |
| `compiler/src/lir.ts`, `sched.ts` | instructions; a randomised list scheduler with register allocation, dual issue, texture phases, two threads and the chip's errata |
| `compiler/src/cg.ts` | **the same materials as Cg for the PlayStation Vita's GXM**: scalars gathered into vectors, half precision where the range allows it, attributes, samplers and uniforms by name |
| `compiler/src/sim.ts` | a QPU simulator the tests run every program on |
| `src/gpu.rs`, `cl.rs`, `v3d.rs` | binning and render lists, uniform streams, the block's registers |
| `src/soft.rs` | the V3D block in software: the same control lists and QPU programs on a computer without one |
| `src/mem.rs` | the GPU's memory, from the firmware's heap or from Linux's CMA region |
| `src/still/` | [the player of any scene that ThreeRT prepared](#prepared-scenes), a whole game among them |
| `src/replay.rs` | plays a game's recording in this program's script engine: ThreeRT's `console/state/replay.ts` compares the result with other devices |
| `src/ui/`, `pocket.host.json` | an app's own HUD of components over its scene, laid out by PocketJS: `ui.components` of ThreeRT's host contract |
| `src/three/` | ordinary three.js scenes and an app's own node materials: ThreeRT's console bridge (`console/vc4` in ThreeRT) |

```bash
sh tools/t.sh                                # compiler tests
cargo test --release                         # runtime tests; THREERT_APP is a build of ThreeRT's console/vc4
target/release/vc4rt replay replay.iife.js   # a game's recording, on this processor: nothing is drawn
FILES=1 sh tools/three.sh demo=0 still=12    # stills of ThreeRT's showcase, out/three.png
sh tools/play.sh still street                # leaves /opt/threert-vc4/street playing; `three` the showcase
```

Every still can be drawn without the device:

```bash
target/release/vc4rt still <a scene's folder> soft=1 out=out/still at=2,30 press=cross@0.2-0.3
target/release/vc4rt three <ThreeRT>/out/console-vc4 soft=1 still=8
```

The software block prints the QPU cycles of each pass as milliseconds of twelve QPUs at 300 MHz. It has an early Z test and no waits for SDRAM: ThreeRT's six scenes took **1.4 to 1.8 times as long on the device**, EdinburghRT's street 2 to 2.3 times: small triangles leave groups of pixels part empty, and binning runs beside the picture before.

The scripts reach the device as `zero` through the ssh configuration in `VC4_SSH_CONFIG` (default `/tmp/zssh.conf`). They stop Pocket Shell while a program runs and start it again.

What limits this chip: a pixel waits for SDRAM more often than for arithmetic, so textures are ETC1 or two bytes per texel, mipmapped, and read one phase after another. All lit materials run per pixel at 1280×720 with 4x multisampling. The tile buffer's 16x decimated store stops the block in multisample mode, whatever format it writes; the glow reads the finished picture instead, whose rows are a power of two apart (erratum HW-2898).

## Prepared scenes

`vc4rt still` plays any scene that [ThreeRT prepared](https://github.com/meshy-dev/ThreeRT/blob/main/docs/PREPARE.md): streets of millions of triangles with their light worked out before, and what moves in them. It knows none of them. The scene, the programs of its materials and the lists of what shows from each place are files, and the game's script is a C library that [tsn](https://github.com/typenoon/tsn) made of TypeScript. One command in a ThreeRT checkout makes all of it:

```sh
node console/still/make.ts videocore <prepared scene> <app.ts> <out>    # HERE=1 for this computer, else for the board
<out>/vc4rt still <out>/files
```

- **[EdinburghRT](https://github.com/threert/EdinburghRT)'s whole walk runs with it**: its rules, camera, weather, people, cars and its own HUD of components. The game has no line for this device, and this repository none for the game. There was a port made by hand before, of 5,000 lines: it is in the tag [`film-2026-12-28`](https://github.com/threert/threert-vc4/tree/film-2026-12-28).
- **The card holds the scene, the memory what is near.** Vertices come in portions of 256 KB on a thread, before the camera is there. Of 400 MB of geometry some 140 MB of memory for the GPU are enough.
- **Triangles that hardly show are drawn last.** The block tests depth for whole quads while a tile is shaded, so the bed of mortar under every paving stone would be shaded in vain.
- **A picture has several passes**: what wet ground mirrors, that picture small and blurred for a film of water, what bodies keep from the ground seen from above, and the view. Each has lists and a camera of its own.
- **A GPU that stops is started again.** Once in half an hour or so this one stops in the middle of a list that is as good as all others. As the kernel's own driver does, the player takes its power away and gives it back, and draws the pictures that were under way once more (`Turns` in `src/still/live.rs`). `stall=600` stops it on purpose at that picture.
- Linux keeps 6 MB free while a program runs, not the 16 MB of Raspberry Pi OS (`tools/play.sh`). With 16, a script's pages went to compressed swap and single ticks took 100 to 370 ms.

ThreeRT's materials for this are written once in TSL (`console/still/app/materials.ts` there). `compiler/` makes programs of them for this chip, and Cg for the PlayStation Vita (`compileCg`) and the PlayStation 3 (`compileRsx`): the back ends share the tracing, folding and moving of uniform expressions to the processor. `compiler/test/cg.test.ts` runs programs and Cg against the graph they come from.

## Statistics and adaptive quality

Four fingers at once show and hide ThreeRT's panel: what a frame costs, what limits it, and what was given up for its frame rate. The record, the judgement, the controller and the panel are the crate `threert-stats`, the same as in ThreeRT's desktop and Android clients (`docs/STATS.md` there). `src/still/stats.rs` brings what only this device knows:

| | |
|---|---|
| **Sensors** | the game's tick, the building of lists, binning (CT0) and each pass (CT1), the display's own flip times, temperature, throttling, clock and memory |
| **Hands** | `detail` of what moves, `samples` (4 or 1), `mirror`, the frame rate, and those of the game's own script |

What to give up, and in which order, is said by the game's `quality`, which every other device reads too. Binning and pixels are two stages: samples do nothing for a binner that is late.

The controller has a thread of its own, and so has the drawing of the panel. A frame waits for neither. With `pace=2` 30 frames a second are the most it tries.

```bash
sh tools/play.sh still street stats=1               # with the panel; hold=1 keeps every level
sh tools/play.sh still street log=out/stats.jsonl   # the record, a line a second
```

## Licence

The code is under the [MIT License](LICENSE). No scene is in this repository. What is made of [EdinburghRT](https://github.com/threert/EdinburghRT) keeps [the licences of its authors](https://github.com/threert/EdinburghRT/blob/main/notices/README.md): **its two cars are CC BY-NC 4.0**.
