#!/bin/sh
# tools/play.sh [edinburgh arguments]: leaves the walk playing on the device. A
# tap turns the picture over, a hold of one second goes back to Pocket Shell.
cd "$(dirname "$0")/.."
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
ssh $SSH zero "systemctl stop edinburgh 2>/dev/null; systemd-run --quiet --collect --unit=edinburgh \
  --property=WorkingDirectory=/opt/threert-vc4 --property=Conflicts=pocket-shell-zero.service --property=After=pocket-shell-zero.service \
  --property='ExecStopPost=/bin/systemctl --no-block start pocket-shell-zero.service' \
  /opt/threert-vc4/vc4rt edinburgh pace=2 seconds=1e9 $*; sleep 14; systemctl is-active edinburgh; journalctl -u edinburgh -n 4 --no-pager -o cat"
