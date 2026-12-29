#!/bin/sh
# tools/dev.sh <vc4rt arguments>: build, copy to the CardputerZero, run there
# with Pocket Shell stopped, and start Pocket Shell again.
set -e
cd "$(dirname "$0")/.."
VC4_BEFORE=${VC4_BEFORE:-true}
SSH="-F ${VC4_SSH_CONFIG:-/tmp/zssh.conf}"
cargo zigbuild --release --target aarch64-unknown-linux-gnu.2.36 2>&1 | grep -E "^(warning: unused|error|  *-->|.*Finished)" || true
ssh $SSH zero 'mkdir -p /opt/threert-vc4/out'
# Beside the old one, which may be running.
rsync -z --partial -e "ssh $SSH" target/aarch64-unknown-linux-gnu/release/vc4rt zero:/opt/threert-vc4/vc4rt.new
[ -z "$VC4_FILES" ] || scp -q $SSH $VC4_FILES zero:/opt/threert-vc4/
perl -e 'alarm shift; exec @ARGV' "${VC4_TIMEOUT:-90}" ssh $SSH zero "t() { echo \"[\$(cut -d' ' -f1 /proc/uptime) \$1]\"; }; t stop; systemctl stop still three 2>/dev/null; systemctl stop pocket-shell-zero; cd /opt/threert-vc4; cp vc4rt.new vc4rt.run; mv vc4rt.run vc4rt; $VC4_BEFORE; f=/proc/sys/vm/min_free_kbytes; free=\$(cat \$f); echo 6144 > \$f; t run; timeout ${VC4_RUN:-60} ./vc4rt $*; echo exit \$?; echo \$free > \$f; t start; [ -n '$VC4_KEEP' ] || systemctl start pocket-shell-zero; t done"
