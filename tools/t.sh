#!/bin/sh
# The compiler's tests without colour codes.
bun=$HOME/.cache/bun-1.4.2/bun
[ -x "$bun" ] || bun=bun
cd "$(dirname "$0")/.." && NO_COLOR=1 FORCE_COLOR=0 "$bun" test --timeout 60000 "${@:-compiler}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^[0-9 ]* |' | cut -c1-300 | head -${LINES_MAX:-60}
