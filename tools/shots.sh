#!/bin/sh
# tools/shots.sh at=<seconds>,... [do=...]: draws pictures of the walk on the
# device and puts them side by side in out/sheet.png. FILES=1 copies out/edinburgh
# there first.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
if [ -n "$FILES" ]; then
  rsync -rtz --partial --delete --exclude='*.raw' --exclude=pieces.bin --exclude=shown.bin --exclude=seen.bin --exclude=area.bin --exclude=record \
    -e "ssh $SSH" out/edinburgh/ zero:/opt/threert-vc4/edinburgh/
fi
VC4_BEFORE='rm -f out/walk-*.ppm' VC4_RUN=${VC4_RUN:-55} VC4_TIMEOUT=80 sh tools/dev.sh "walk $*"
[ -n "$NOSHOT" ] && exit
rm -f out/walk-*.ppm
ssh $SSH zero 'cd /opt/threert-vc4/out && tar cf - walk-*.ppm | zstd -q -3' | zstd -qd | tar xf - -C out || exit
uv run -q --with pillow python -I - <<'P'
import glob
from PIL import Image
files = sorted(glob.glob("out/walk-*.ppm"), key=lambda f: int(f.split("-")[1].split(".")[0]))
images = [Image.open(f).convert("RGB") for f in files]
sheet = Image.new("RGB", (images[0].width, sum(i.height + 10 for i in images)))
y = 0
for i in images:
    sheet.paste(i, (0, y)); y += i.height + 10
sheet.save("out/sheet.png")
P
