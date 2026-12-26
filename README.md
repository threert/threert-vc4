# threert-vc4

Three.js on VideoCore IV without OpenGL ES. `compiler/` turns **TSL node graphs into QPU machine code**; `src/` is a Rust runtime for Linux on the Raspberry Pi CM0 that writes the V3D block's control lists, starts them through its registers and shows the result through KMS.

| | |
|---|---|
| `compiler/src/tsl.ts` | three's live node graph to scalar expressions |
| `compiler/src/hir.ts`, `once.ts` | folding, common subexpressions, and uniform-only expressions moved to the CPU |
| `compiler/src/lir.ts`, `sched.ts` | instructions; a randomised list scheduler with register allocation, dual issue, texture phases, two threads and the chip's errata |
| `compiler/src/sim.ts` | a QPU simulator the tests run every program on |
| `src/gpu.rs`, `cl.rs`, `v3d.rs` | binning and render lists, uniform streams, the block's registers |
| `src/edinburgh.rs`, `scenes/edinburgh/` | the walk through Edinburgh, cooked from EdinburghRT |
| `src/three/` | ordinary three.js scenes: ThreeRT's console bridge (`console/vc4` in ThreeRT) |

```bash
sh tools/t.sh                                # compiler tests
sh tools/shots.sh at=16,40                   # stills of the walk from the device, out/sheet.png
FILES=1 sh tools/three.sh demo=0 still=12    # stills of ThreeRT's showcase, out/three.png
sh tools/play.sh edinburgh                   # or `three`: leaves it playing
```

The scripts reach the device as `zero` through the ssh configuration in `VC4_SSH_CONFIG` (default `/tmp/zssh.conf`). They stop Pocket Shell while a program runs and start it again.

What limits this chip: a pixel waits for SDRAM more often than for arithmetic, so textures are ETC1 or two bytes per texel, mipmapped, and read one phase after another. All lit materials run per pixel at 1280×720 with 4x multisampling. The tile buffer's 16x decimated store stops the block in multisample mode, whatever format it writes; the glow reads the finished picture instead, whose rows are a power of two apart (erratum HW-2898).
