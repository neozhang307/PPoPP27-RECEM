#!/bin/bash
# Stops a running search.
# Usage: ./killsafe.sh <outdir> [signal]   or   ./killsafe.sh --pid <pid> [signal]
set -u
SELF=$(cd "$(dirname "$0")" && pwd)
LIB="$SELF/campaign_lib.sh"
[ -r "$LIB" ] || { printf 'killsafe: cannot read %s - refusing to run\n' "$LIB" >&2; exit 1; }
. "$LIB" || { printf 'killsafe: failed to source %s - refusing to run\n' "$LIB" >&2; exit 1; }
for fn in recem_kill_tree recem_die; do
  command -v "$fn" >/dev/null 2>&1 \
    || { printf 'killsafe: %s undefined after sourcing %s - refusing to run\n' "$fn" "$LIB" >&2; exit 1; }
done

if [ "${1:-}" = "--pid" ]; then
  ROOTS=${2:?pid}; SIG=${3:-TERM}
else
  OUT=${1:?outdir}; SIG=${2:-TERM}
  ROOTS=""
  for f in "$OUT"/stage_a.pid "$OUT"/stage_b.pid "$OUT"/campaign.pid "$OUT"/stage_b.workers.pid; do
    [ -s "$f" ] && ROOTS="$ROOTS $(cat "$f")"
  done
  [ -n "${ROOTS// /}" ] || recem_die "no recorded PID under $OUT (nothing to kill)"
fi

for p in $ROOTS; do
  if ! kill -0 "$p" 2>/dev/null; then printf 'pid %s: not running\n' "$p"; continue; fi
  printf 'pid %s (%s): killing process tree\n' "$p" "$(ps -o cmd= -p "$p" 2>/dev/null | cut -c1-70)"
  recem_kill_tree "$p" "$SIG"
done

sleep 1
for p in $ROOTS; do
  kill -0 "$p" 2>/dev/null && printf 'pid %s STILL ALIVE - re-run with signal KILL\n' "$p"
done
exit 0
