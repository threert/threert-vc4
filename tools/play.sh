#!/bin/sh
# tools/play.sh still <folder> | three [arguments]: leaves a prepared scene that lies in /opt/threert-vc4/<folder>, or ThreeRT's
# showcase, playing on the device. Pocket Shell comes back when it ends.
# While it plays, Linux keeps 6 MB free, not the 16 MB of Raspberry Pi OS: with
# those, the script's own pages are swapped out and a tick can take 0.3 s.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
FREE=/proc/sys/vm/min_free_kbytes
unit=${1:?still <folder> or three}
shift
[ "$unit" = three ] && set -- showcase "$@"
ssh $SSH zero "systemctl stop still three 2>/dev/null; systemd-run --quiet --collect --unit=$unit \
  --property=WorkingDirectory=/opt/threert-vc4 --property=TimeoutStopSec=5 --property=Conflicts=pocket-shell-zero.service --property=After=pocket-shell-zero.service \
  --property='ExecStartPre=+/bin/sh -c \"cat $FREE > /run/threert-vc4.free; echo 6144 > $FREE\"' \
  --property='ExecStopPost=+/bin/sh -c \"cat /run/threert-vc4.free > $FREE\"' \
  --property='ExecStopPost=/bin/systemctl --no-block start pocket-shell-zero.service' \
  /opt/threert-vc4/vc4rt $unit $* pace=2 seconds=1e9; sleep 12; systemctl is-active $unit; journalctl -u $unit -n 4 --no-pager -o cat"
