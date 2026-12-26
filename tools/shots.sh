#!/bin/sh
# tools/shots.sh <edinburgh arguments>: runs the street on the device, brings the
# pictures back and puts them side by side in out/sheet.png.
cd "$(dirname "$0")/.."
rm -f out/ed-*.ppm
VC4_FILES=${VC4_FILES:-} VC4_BEFORE='rm -f out/ed-*.ppm' VC4_RUN=${VC4_RUN:-55} VC4_TIMEOUT=80 sh tools/dev.sh "edinburgh $*"
[ -n "$NOSHOT" ] && exit
scp -q -F "${VC4_SSH_CONFIG:-/tmp/zssh.conf}" "zero:/opt/threert-vc4/out/ed-*.ppm" out/
uv run -q --with pillow python -I - <<'P'
import glob
from PIL import Image
files = sorted(glob.glob("out/ed-*.ppm"), key=lambda f: int(f.split("-")[1].split(".")[0]))
# The panel stands; the picture on it lies.
images = [Image.open(f).convert("RGB").rotate(90, expand=True) for f in files]
sheet = Image.new("RGB", (images[0].width, sum(i.height + 10 for i in images)))
y = 0
for i in images:
    sheet.paste(i, (0, y)); y += i.height + 10
sheet.save("out/sheet.png")
P
