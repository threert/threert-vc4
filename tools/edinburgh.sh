#!/bin/sh
# tools/edinburgh.sh <port>: makes everything the walk reads in
# out/edinburgh. The port is console/ports/edinburgh of ThreeRT, with the game linked
# into it and the output of its Vita cook (out/vita).
# Takes about 40 minutes on an M-series Mac; most of it is `sight`, which goes on
# where it stopped.
set -e
cd "$(dirname "$0")/.."
root=${1:?console/ports/edinburgh of a ThreeRT checkout}
python() { uv run -q --with numpy --with scipy --with pillow --with meshoptimizer --with resvg-py python "$@"; }
rt=target/release/vc4rt
out=out/edinburgh
cargo build --release
(cd sight && cargo build --release)
mkdir -p $out
for name in rig1 rig2 rig3 rig4 actors light district paths; do cp "$root/out/vita/edrt-$name.bin" $out/$name.bin; done

# The game's script, what it can do with less of, where a camera can be, and the
# programs.
bun scenes/edinburgh/game.ts "$root"
bun scenes/edinburgh/quality.ts "$root"
bun scenes/edinburgh/area.ts "$root"
# A longer search for a schedule saves 2 to 4 instructions of a hundred.
TRIALS=3000 bun scenes/edinburgh/materials.ts

# The cars, with normals for a coat that mirrors pixel by pixel.
node scenes/edinburgh/cars.mjs "$root"
python scenes/edinburgh/cars.py "$root"

# Textures.
python scenes/edinburgh/cook.py "$root" textures
python scenes/edinburgh/cloth.py "$root"
raw() { for name in "$@"; do printf '%s/%s.raw ' $out $name; done; }
$rt tex etc1 $(raw bed blocks cloth0 cloth1 cloth2 cloth3 cloth4 dome fabric flags fronts kirk paving plaster road roof rubble stone)
$rt tex la8 $(raw blocks-n kirk-n plaster-n roof-n rubble-n stone-n)
$rt tex rgb565 $(raw flags-n paving-n road-n)
$rt tex l8 $(raw basin metal)
$rt tex rgba8 $(raw clouds)

# The street: every piece, what of it shows at all, the pieces again without the
# rest, and what shows from each cell of two metres.
sight="sight/target/release/sight $out cell=2"
rm -f $out/seen.bin $out/shown.bin
python scenes/edinburgh/cook.py "$root" scene
$sight seen=1
python scenes/edinburgh/cook.py "$root" scene
$sight eyes=16 budget=26000 wet-budget=24000 mirror-budget=5000 price=12 off=4.7 mirror-off=8 speck=1.2 mirror-speck=6
$sight pack=1 draw=128
