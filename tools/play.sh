#!/bin/sh
# tools/play.sh [edinburgh | three] [arguments]: leaves the walk through Edinburgh
# or ThreeRT's showcase playing on the device. Holding a finger still goes back to
# Pocket Shell. A tap turns the walk's picture over; in the showcase a tap on the
# right or left third changes the scene, and dragging turns the view.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
unit=${1:-edinburgh}
[ $# -gt 0 ] && shift
[ "$unit" = three ] && set -- showcase "$@"
ssh $SSH zero "systemctl stop edinburgh three 2>/dev/null; systemd-run --quiet --collect --unit=$unit \
  --property=WorkingDirectory=/opt/threert-vc4 --property=Conflicts=pocket-shell-zero.service --property=After=pocket-shell-zero.service \
  --property='ExecStopPost=/bin/systemctl --no-block start pocket-shell-zero.service' \
  /opt/threert-vc4/vc4rt $unit $* pace=2 seconds=1e9; sleep 12; systemctl is-active $unit; journalctl -u $unit -n 4 --no-pager -o cat"
