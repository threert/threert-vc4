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
| `src/play/`, `scenes/edinburgh/`, `sight/` | EdinburghRT's walk "After the Rain" with its two cars |
| `src/ui/`, `pocket.host.json` | an app's own HUD of components over its scene, laid out by PocketJS: `ui.components` of ThreeRT's host contract |
| `src/three/` | ordinary three.js scenes and an app's own node materials: ThreeRT's console bridge (`console/vc4` in ThreeRT) |

```bash
sh tools/t.sh                                # compiler tests
cargo test --release                         # runtime tests; THREERT_APP is a build of ThreeRT's console/vc4, EDINBURGH the cooked walk
sh tools/edinburgh.sh $PORT                  # cooks the walk into out/edinburgh; THREERT is a checkout of ThreeRT
FILES=1 sh tools/shots.sh at=2,30 do=tour@0  # copies it, stills from the device in out/sheet.png
FILES=1 sh tools/three.sh demo=0 still=12    # stills of ThreeRT's showcase, out/three.png
sh tools/play.sh walk                        # or `three`: leaves it playing
```

`$PORT` is `console/ports/edinburgh` of a [ThreeRT](https://github.com/meshy-dev/ThreeRT) checkout, with [EdinburghRT](https://github.com/threert/EdinburghRT) linked into it (`node link.mjs`). **The game knows no device**: what this one, the PS3 and the Vita need of it beyond its own modules is there and here, never in the game ([the rule](https://github.com/meshy-dev/ThreeRT/blob/main/AGENTS.md)). `scenes/edinburgh` and `src/play` are a *hand port* in the words of that rule. `vc4rt still` is the other way: it plays any scene that ThreeRT prepared, and knows no game.

Every still can be drawn without the device:

```bash
EDINBURGH=out/edinburgh target/release/vc4rt walk soft=1 out=out/walk at=2,30 do=tour@0
target/release/vc4rt three <ThreeRT>/out/console-vc4 soft=1 still=8
```

The software block prints the QPU cycles of each pass as milliseconds of twelve QPUs at 300 MHz. It has an early Z test and no waits for SDRAM: ThreeRT's six scenes took **1.4 to 1.8 times as long on the device**, the walk's views 2 to 2.3 times: small triangles leave groups of pixels part empty, and binning runs beside the picture before.

The scripts reach the device as `zero` through the ssh configuration in `VC4_SSH_CONFIG` (default `/tmp/zssh.conf`). They stop Pocket Shell while a program runs and start it again.

What limits this chip: a pixel waits for SDRAM more often than for arithmetic, so textures are ETC1 or two bytes per texel, mipmapped, and read one phase after another. All lit materials run per pixel at 1280×720 with 4x multisampling. The tile buffer's 16x decimated store stops the block in multisample mode, whatever format it writes; the glow reads the finished picture instead, whose rows are a power of two apart (erratum HW-2898).

## One set of materials, two machines

`scenes/edinburgh/materials.ts` and `models.ts` describe every surface of the walk once, in TSL. `materials.ts` compiles them for the VideoCore IV and `vita.ts` for the PlayStation Vita; neither machine has a shader of its own. A material is a node graph, a layout of attributes and names of textures and uniforms. The two back ends share `tsl.ts`, `hir.ts` and `once.ts`: tracing, folding, and moving expressions of uniforms to the CPU.

```sh
bun scenes/edinburgh/vita.ts $PORT                             # programs, compiled by the Vita: edrt-materials.bin
uv run ... python scenes/edinburgh/vita.py $PORT               # vertices of 20 bytes and textures by name
bun scenes/edinburgh/vita.ts $PORT road --show                 # one material's Cg and its instruction counts
```

What differs is data: ETC1 or BC1 to BC5, 1280×720 or 960×544, budgets of triangles, and the bias of a texture's level of detail. The two pictures of one evening pose, with both cars and wet setts, have a mean colour within 1 % of each other.

## The walk

EdinburghRT's own `play.ts` runs in QuickJS: the traveller, the camera, pedestrians, both cars, the clock, the weather and the tour. The runtime draws what it says.

**The HUD is EdinburghRT's too** (`walk/hud.tsx`): sticks, buttons and the name of the stop, as components of PocketJS. `scenes/edinburgh/game.ts` compiles it with ThreeRT's `cli/src/hud.ts` into `hud.js`, a script in the realm of `walk.js` that shares the game's modules with it. PocketJS lays the tree out at 640×360 with two pixels to a logical one; `src/ui` makes triangles of its draw list over one atlas of 1024×512 texels, sends the 4 KB tiles of it that changed, and draws them last in the view's pass. **What the HUD painted takes a finger until it lifts**, and the scene gets the others: PocketJS's `hitTest` says which. This program knows no stick and no button.

The survey of the street has 4.3 million triangles, of which 2.5 million can be seen from where a camera can go. **What shows is decided on the build machine**: for every cell of 2 × 2 m, `sight` draws the street around 16 eyes on the host's GPU, picks a level of detail for each piece so that no picture shows more than 26,000 triangles of the street, and keeps the list of triangles that cover a pixel. The device reads the lists of the cells around the camera and draws them; it does no visibility tests of its own. Paving nearer than 7 m has one level in every cell, and two more up to 16 m: a camera that turns around a person crosses 12 to 20 cells, and each stone that changes its level at a crossing jumps. Slabs begin at their finest level, because the next one closes the joints between them; setts begin at their third, which is still one piece for each stone. The first levels take their light from the top of the same stone in the full survey. Wet ground has a list of its own for the mirror image, taken from eyes below the street. Triangles under the paving are left out there: one of the slabs below the setts would hide the whole street from an eye that a standing camera has mirrored.

Levels of detail follow what the thing is (`scenes/edinburgh/lods.py`): stones of a wall become the rectangle of their front and then join along their course, the sides of stones and setts end 2 to 4 cm behind the face, twigs become triangles that come to a point, letters keep their shape until they go, and everything else goes through meshoptimizer with the baked light as an attribute. A stone keeps its own light in every level that draws it alone; where stones join, a corner takes the mean light of the wall around it.

**The walk holds 30 fps on the panel along its whole tour**, with 13 to 25 ms of rendering for the view on average over 4 s and 30 ms at most; with rain from its first second, 29.5 fps for four seconds beside the cathedral and 30 after that. What keeps it there:

- The arithmetic of a pixel is the limit. Each street material has programs for what is there: lamps lit or none, wet ground or dry, shade of people and cars or none, beams of headlights or none. A wall by day takes 40 instructions of the 55 with lamps, wet paving 102 to 131.
- The mortar between stones is one sheet that goes on below them. `sight` finds the triangles that have other paving over them, and they are drawn after everything else; before that, each pixel of the ground was shaded twice.
- Linux keeps 6 MB free while a program runs, not the 16 MB of Raspberry Pi OS (`tools/play.sh`). With 16, the script's pages went to compressed swap and single ticks took 100 to 370 ms.
- When a picture takes too long, people and cars get coarser and rain thinner, and then more goes (see *Statistics and adaptive quality*). A frame that comes a refresh late is followed by one that comes earlier.

The cars' coat mirrors the street at every pixel, so their normals matter more than their shape. `scenes/edinburgh/cars.py` fits the normals of 13,500 triangles to the original 829,000 by least squares, and of the two levels after it, which have the same coat and glass.

## Statistics and adaptive quality

Four fingers at once show and hide ThreeRT's panel: what a frame costs, what limits it, and what the walk gave up for its frame rate. The record, the judgement, the controller and the panel are the crate `threert-stats`, the same as in ThreeRT's desktop and Android clients (`docs/STATS.md` there). `src/play/stats.rs` brings what only this player knows:

| | |
|---|---|
| **Sensors** | the game's tick, the building of lists, binning (CT0) and each pass (CT1), the display's own flip times, temperature, throttling, clock and memory |
| **Hands** | `detail` of people and cars, `edges` (4 samples or 1), `puddles` (the mirror image), `crowd`, and the frame rate |

What to give up, and in which order, is EdinburghRT's `walk/quality.json`, the file every other device reads. The street and its textures were decided when the walk was cooked, so they are shown and never move. Binning and pixels are two stages: samples do nothing for a binner that is late.

The controller has a thread of its own, and so has the drawing of the panel. A frame waits for neither.

`tools/play.sh` starts the walk with `pace=2`: 30 frames a second are the most the controller tries. On the device the whole tour runs at 30 fps with it (29.7 in the slowest four seconds after the start), and it never had to take anything away.

```bash
sh tools/play.sh walk stats=1                 # with the panel; adaptive=0 keeps every level
sh tools/play.sh walk log=out/stats.jsonl     # the record, a line a second
sh tools/play.sh walk stats=1 load=10:6:0,22:0:0,34:0:28,44:0:0
                                              # second : layers for the GPU to blend : ms of the game's thread
```

`rehearse=1` runs all of it without the device, on a clock made of the software block's cycles, 130 cycles a triangle in the binner, and guesses for the processor. It shows whether the loop works. Its numbers are not measurements.

```bash
EDINBURGH=out/edinburgh target/release/vc4rt walk rehearse=1 stats=1 at=3,13,24,33 do=tour@0 out=out/walk
```

## Licence

The code is under the [MIT License](LICENSE). No scene is in this repository. The walk is cooked from a checkout of [EdinburghRT](https://github.com/threert/EdinburghRT), whose street, people and cars keep [the licences of their authors](https://github.com/threert/EdinburghRT/blob/main/notices/README.md): **the two cars are CC BY-NC 4.0**, so a cooked walk with them may not be used commercially.
