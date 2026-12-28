#!/bin/sh
# tools/vita.sh <port>: what the walk's Vita takes from here, in out/vita of the port: the materials of materials.ts and
# models.ts as programs (edrt-materials.bin), the textures they read (edrt-maps*.bin) and the cars (edrt-cars.bin).
#
# The port is console/ports/edinburgh of ThreeRT, with the game linked into it and its Vita cook done. A Vita on USB
# compiles the programs that it has not compiled before: vita/README.md there.
set -e
root=$(cd "${1:?console/ports/edinburgh of a ThreeRT checkout}" && pwd)
cd "$(dirname "$0")/.."
python() { uv run -q --with numpy --with scipy --with pillow --with meshoptimizer python "$@"; }
mkdir -p out/edinburgh
bun scenes/edinburgh/vita.ts "$root"
node scenes/edinburgh/cars.mjs "$root"
python scenes/edinburgh/cars.py "$root"
python scenes/edinburgh/cook.py "$root"
python scenes/edinburgh/cloth.py "$root"
python scenes/edinburgh/vita.py "$root"
