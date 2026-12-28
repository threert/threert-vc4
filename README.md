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
| `src/play/`, `scenes/edinburgh/` | EdinburghRT's walk "After the Rain" with its two cars: a [hand port](#why-this-hand-port-still-exists) |
| `src/still/` | the player of any scene that ThreeRT prepared, and what the walk draws its street with |
| `src/replay.rs` | plays a game's recording in this program's script engine: ThreeRT's `console/state/replay.ts` compares the result with other devices |
| `src/ui/`, `pocket.host.json` | an app's own HUD of components over its scene, laid out by PocketJS: `ui.components` of ThreeRT's host contract |
| `src/three/` | ordinary three.js scenes and an app's own node materials: ThreeRT's console bridge (`console/vc4` in ThreeRT) |

```bash
sh tools/t.sh                                # compiler tests
cargo test --release                         # runtime tests; THREERT_APP is a build of ThreeRT's console/vc4, EDINBURGH the cooked walk
sh tools/edinburgh.sh $PORT                  # cooks the walk into out/edinburgh
target/release/vc4rt replay replay.iife.js   # a game's recording, on this processor: nothing is drawn
FILES=1 sh tools/shots.sh at=2,30 do=tour@0  # copies it, stills from the device in out/sheet.png
FILES=1 sh tools/three.sh demo=0 still=12    # stills of ThreeRT's showcase, out/three.png
sh tools/play.sh walk                        # or `three`: leaves it playing
```

`$PORT` is `console/ports/edinburgh` of a [ThreeRT](https://github.com/meshy-dev/ThreeRT) checkout, with [EdinburghRT](https://github.com/threert/EdinburghRT) linked into it. [Its README](https://github.com/meshy-dev/ThreeRT/blob/main/console/ports/edinburgh/README.md) says how to link it and has the two steps that come before `tools/edinburgh.sh`: the street that the game prepares once for every device, and people, cars and their light.

**The game knows no device**: what this one, the PS3 and the Vita need of it beyond its own modules is there and here, never in the game ([the rule](https://github.com/meshy-dev/ThreeRT/blob/main/AGENTS.md)). `vc4rt still` is the way without a port: it plays any scene that ThreeRT prepared, and knows no game.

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
sh tools/vita.sh $PORT                                         # programs, compiled by the Vita, textures and cars
bun scenes/edinburgh/vita.ts $PORT road --show                 # one material's Cg and its instruction counts
```

What differs is data: ETC1 or BC1 to BC5, 1280×720 or 960×544, budgets of triangles, and the bias of a texture's level of detail. The two pictures of one evening pose, with both cars and wet setts, have a mean colour within 1 % of each other.

## The walk

**What happens in the walk is EdinburghRT's own `walk/simulation.ts`**, as in the browser: the traveller, the camera, pedestrians, both cars, the clock, the weather and the tour. It runs in QuickJS, and nothing stands in for a module of it. `scenes/edinburgh/walk.ts` says what a finger or a script asks for, by the walk's own words (`do=tour@0,mood:3@5`), and `src/play/state.rs` has the walk's state as structs of the same names. ThreeRT makes that file from the state itself ([one simulation](https://github.com/meshy-dev/ThreeRT/blob/main/docs/SIMULATION.md)). A recorded visit of 3,690 frames gives the same 189 numbers here as in Node, on a PlayStation 3 and on a PS Vita.

**The HUD is EdinburghRT's too** (`walk/hud.tsx`): sticks, buttons and the name of the stop, as components of PocketJS. `scenes/edinburgh/game.ts` compiles it with ThreeRT's `cli/src/hud.ts` into `hud.js`, a script in the realm of `walk.js` that shares the game's modules with it. PocketJS lays the tree out at 640×360 with two pixels to a logical one; `src/ui` makes triangles of its draw list over one atlas of 1024×512 texels, sends the 4 KB tiles of it that changed, and draws them last in the view's pass. **What the HUD painted takes a finger until it lifts**, and the scene gets the others: PocketJS's `hitTest` says which. This program knows no stick and no button.

**The street is [prepared once](https://github.com/meshy-dev/ThreeRT/blob/main/docs/PREPARE.md) for every device**: its levels of detail, its light and how much of the scene can be seen. None of it is made here. `tools/edinburgh.sh` takes this device's share: 300 MB of geometry on the card, and 42,000, 40,000 and 9,000 triangles for a picture of dry ground, of wet, and of the mirror image. ThreeRT's `console/still/look` draws each place on the build machine and keeps the triangles that cover a pixel, so the device reads lists and does no visibility tests of its own. Of 180 MB of geometry about half fits in memory. The rest comes and goes in portions of 128 KiB as the camera moves (`src/play/city.rs`).

**The walk holds 30 fps on the panel along its whole tour**, with 13 to 25 ms of rendering for the view on average over 4 s and 30 ms at most; with rain from its first second, 29.5 fps for four seconds beside the cathedral and 30 after that. What keeps it there:

- The arithmetic of a pixel is the limit. Each street material has programs for what is there: lamps lit or none, wet ground or dry, shade of people and cars or none, beams of headlights or none. A wall by day takes 40 instructions of the 55 with lamps, wet paving 102 to 131.
- Linux keeps 6 MB free while a program runs, not the 16 MB of Raspberry Pi OS (`tools/play.sh`). With 16, the script's pages went to compressed swap and single ticks took 100 to 370 ms.
- When a picture takes too long, people and cars get coarser and rain thinner, and then more goes (see *Statistics and adaptive quality*). A frame that comes a refresh late is followed by one that comes earlier.

The cars' coat mirrors the street at every pixel, so their normals matter more than their shape. `scenes/edinburgh/cars.py` fits the normals of 13,500 triangles to the original 829,000 by least squares, and of the two levels after it, which have the same coat and glass.

## Why this hand port still exists

A hand port is an exception that is there to be taken down, piece by piece, until there is none ([the rule](https://github.com/meshy-dev/ThreeRT/blob/main/AGENTS.md#a-hand-port-is-there-to-be-taken-down)). The street has gone that way, and so have the walk's rules, its camera and its HUD. This is what is left. `src/still` with `vc4rt still` is what takes its place.

| Piece | Why it is still by hand | The capability that ThreeRT lacks | Goes when it is there | How to check |
| --- | --- | --- | --- | --- |
| **The ground, and the light on whoever stands on it**: `src/play/ground.rs`, `Field` in `light.rs`; `district`, `paths` and `light.bin` of the port's cook | The walk needs a step of the kerb to some centimetres, and the prepared file knows the floor in squares of 3 m | `prepare` keeps the ground that a game can stand on, as finely as it says, and the players answer `inside` and `elevation` from it | These, and three files | The recording with this ground: every number of the state as in the browser, to 1 cm |
| **People**: `src/play/people.rs`, `cloth.py`, `actors.bin`, `rig*.bin`, their half of `models.ts` | [What moves](https://github.com/meshy-dev/ThreeRT/blob/main/docs/PREPARE.md#what-moves) is prepared as it is, with levels and poses, and `vc4rt still` draws it. But a figure goes from one pose to the next, and along a line at one pace | Two poses blended in the vertex programs, or bones. Places, poses and steps from the state of a simulation | All of these | Stills of the sixteen people near and far, side by side |
| **Cars and umbrellas**: `src/play/cars.rs`, `cars.mjs`, `cars.py`, their half of `models.ts` | As above. Wheels do not turn there, and nothing holds an umbrella | A body that hangs on another and turns or opens there. Places from the state of a simulation | All of these | Both cars from eight sides, day and night |
| **Rain, wet ground, shade and headlights**: `src/play/weather.rs`, the mirror pass in `world.rs` | [Weather](https://github.com/meshy-dev/ThreeRT/blob/main/docs/PREPARE.md#rain-and-wet-ground) is there for prepared scenes now, and `vc4rt still` mirrors the street in wet ground. But it goes with the hour, and the walk has weather of its own | Weather from the state of a simulation, that comes and dries by itself. The shade of what moves, and headlights | All of these, and the mirror's triangle budget | Stills of the four wet moments of the tour. The slowest of them at the same frame rate |
| **Materials and textures of the street**: `materials.ts`, `cook.py`, `NAMES` in `city.rs` | They mix the light of hour, lamps and weather, with programs for what is there | The rows before this one, and textures in the prepared file | `materials.ts`, `cook.py`, `paint.rs`: the app of `console/still` has its own | The tour at 30 fps, and at most a tenth more time for the view |
| **Frames and threads**: `src/play/{stage,world,mod}.rs` | The player of prepared scenes has no thread for the game | The game a tick ahead in `src/still` | `src/play` | The tour: no frame late, as now |
| **Fingers and HUD**: `scenes/edinburgh/walk.ts`, `pocket.host.json` | `vc4rt still` has no HUD | `ui.components` for a prepared scene, which `src/ui` has already | `game.ts`, `walk.ts`, `state.ts` | Every button of the HUD on the panel |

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
