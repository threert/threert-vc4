#!/bin/sh
# tools/play.sh [walk | three] [arguments]: leaves the walk through Edinburgh or
# ThreeRT's showcase playing on the device. Pocket Shell comes back when it ends.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
unit=${1:-walk}
[ $# -gt 0 ] && shift
[ "$unit" = three ] && set -- showcase "$@"
ssh $SSH zero "systemctl stop walk three 2>/dev/null; systemd-run --quiet --collect --unit=$unit \
  --property=WorkingDirectory=/opt/threert-vc4 --property=Conflicts=pocket-shell-zero.service --property=After=pocket-shell-zero.service \
  --property='ExecStopPost=/bin/systemctl --no-block start pocket-shell-zero.service' \
  /opt/threert-vc4/vc4rt $unit $* pace=2 seconds=1e9; sleep 12; systemctl is-active $unit; journalctl -u $unit -n 4 --no-pager -o cat"
