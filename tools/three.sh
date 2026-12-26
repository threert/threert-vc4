#!/bin/sh
# tools/three.sh <three arguments>: builds the runtime, runs `vc4rt three` on the
# device with ThreeRT's showcase, and puts its stills in out/three.png.
# FILES=1 also copies what console/vc4/tools/build.ts made.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
APP=${THREERT_APP:-../wt/ThreeRT-vc4/out/console-vc4}
if [ -n "$FILES" ]; then
  rsync -rtz --delete -e "ssh $SSH" "$APP/" zero:/opt/threert-vc4/showcase/
fi
VC4_KEEP=${VC4_KEEP-1} VC4_BEFORE='rm -f out/three-*.ppm' sh tools/dev.sh "three showcase $*"
[ -n "$NOSHOT" ] && exit
rm -f out/three-*.ppm
ssh $SSH zero 'cd /opt/threert-vc4/out && tar cf - three-*.ppm | zstd -q -3' | zstd -qd | tar xf - -C out || exit
uv run -q --with pillow python -I - <<'P'
import glob
from PIL import Image
images = [Image.open(f).convert("RGB").rotate(90, expand=True) for f in sorted(glob.glob("out/three-*.ppm"))]
across = 1 if len(images) < 2 else 2
w, h = images[0].size
sheet = Image.new("RGB", (across * (w + 8), -(-len(images) // across) * (h + 8)))
for n, i in enumerate(images):
    sheet.paste(i, (n % across * (w + 8), n // across * (h + 8)))
sheet.save("out/three.png")
P
