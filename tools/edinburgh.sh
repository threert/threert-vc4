#!/bin/sh
# tools/edinburgh.sh <port>: makes everything the walk reads in out/edinburgh.
#
# The port is console/ports/edinburgh of ThreeRT, with the game linked into it. Two things have to be there first
# (its README.md): the street that the game prepared for every device (out/street), and what the Vita's cook made of
# people, cars and their light (out/vita).
set -e
root=$(cd "${1:?console/ports/edinburgh of a ThreeRT checkout}" && pwd)
cd "$(dirname "$0")/.."
threert=$(cd "$root/../../.." && pwd)
for file in out/street/prepared.json out/vita/edrt-rigid.bin; do
  [ -e "$root/$file" ] || { echo "$root/$file is missing: see README.md there"; exit 1; }
done
export THREERT="$threert"
python() { uv run -q --with numpy --with scipy --with pillow --with meshoptimizer python "$@"; }
rt=target/release/vc4rt
out=out/edinburgh
cargo build --release
mkdir -p $out out/street
for name in rig1 rig2 rig3 rig4 actors light district paths; do cp "$root/out/vita/edrt-$name.bin" $out/$name.bin; done

# The game's script, what it can do with less of, and the programs.
bun scenes/edinburgh/game.ts "$root"
bun scenes/edinburgh/quality.ts "$root"
# A longer search for a schedule saves 2 to 4 instructions of a hundred.
TRIALS=${TRIALS:-3000} bun scenes/edinburgh/materials.ts

# The cars, with normals for a coat that mirrors pixel by pixel.
node scenes/edinburgh/cars.mjs "$root"
python scenes/edinburgh/cars.py "$root"

# Textures.
python scenes/edinburgh/cook.py "$root"
python scenes/edinburgh/cloth.py "$root"
raw() { for name in "$@"; do printf '%s/%s.raw ' $out $name; done; }
$rt tex etc1 $(raw blocks cloth0 cloth1 cloth2 cloth3 cloth4 dome fabric flags fronts kirk paving plaster road roof rubble stone)
$rt tex la8 $(raw blocks-n kirk-n plaster-n roof-n rubble-n stone-n)
$rt tex rgb565 $(raw flags-n paving-n road-n)
$rt tex l8 $(raw basin metal)
$rt tex rgba8 $(raw clouds)

# The street: this device's share of the prepared one, what shows of it from each place, and the files. It affords 300 MB of
# geometry on the card, and 42,000, 40,000 and 9,000 triangles on dry ground, on wet, and in the mirror. Its memory holds a
# part, 84 MiB (STREET in src/play/mod.rs): levels of one stone come and go in portions of 128 KiB. A picture is 1280 x 720, 78 degrees wide.
radians=0.0019
street="$root/still/street.py"
(cd "$threert/console/still/look" && cargo build --release)
node --no-warnings "$threert/packages/three/src/prepare/fit-file.ts" "$root/out/street/prepared" out/street/fit \
  '{ "geometry": 300000000, "vertex": 24, "index": 2.05, "radians": '$radians', "light": ["sky", "lamps", "sun", "sun-sent", "lamp"] }'
uv run -q --script "$street" views out/street/fit out/street/views.json $radians 0.81 0.456 42000 40000 9000
"$threert/console/still/look/target/release/threert-look" out/street/fit out/street/shown out/street/views.json
rm -f $out/street*.bin
uv run -q --script "$street" pack out/street/fit "$root/still/street.layout.json" $out/street out/street/shown 4096 131072 88080384
