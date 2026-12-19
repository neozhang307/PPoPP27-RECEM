#!/bin/bash
# Sweep of measure_cp_throughput over warps per SM.
# Usage: [RECEM_GPU=<n>] ./measure_sweep_cp.sh
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in
  ''|*[!0-9]*) echo "REFUSING: device '$CUDA_VISIBLE_DEVICES' is not a single non-negative integer" >&2; exit 2 ;;
esac
if [ -n "${RECEM_REQUIRE_GPU:-}" ] && [ "$RECEM_REQUIRE_GPU" != "$CUDA_VISIBLE_DEVICES" ]; then
  echo "REFUSING: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
DEV="$CUDA_VISIBLE_DEVICES"
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/build/cp_throughput"
OUT="$DIR/../../../bench/results/tmem_cp"
CSV="$OUT/results.csv"
RAW="$OUT/raw"
CLK="$RAW/clocks/sweep.clocks.csv"
REPS=7
TARGET_CY=30000000
mkdir -p "$RAW/clocks"

has_row(){
  [ -f "$CSV" ] || return 1
  local name; name=$([ "$1" = 0 ] && echo 4x256b || echo 128x256b)
  awk -F, -v s="$name" -v w="$2" -v k="$3" \
    'NR>1 && $1=="cp_stream" && $2==s && $3==w && $4==k {f=1} END{exit f?0:1}' "$CSV"
}

nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu \
  --format=csv -i "$DEV" -l 1 > "$CLK" 2>/dev/null &
CLKPID=$!
trap 'kill $CLKPID 2>/dev/null' EXIT

echo "=== cp W-scaling sweep (device $DEV) -> $CSV ==="
run_cell(){
  local S=$1 W=$2 K=$3
  if has_row "$S" "$W" "$K"; then echo "  skip S=$S W=$W K=$K (in csv)"; return; fi
  local it; it=$("$BIN" calibrate "$S" "$W" "$K" "$TARGET_CY" 2>/dev/null | grep -oP 'rec_iters=\K[0-9]+')
  [ -z "$it" ] && it=2000
  "$BIN" run "$CSV" "$S" "$W" "$K" "$it" "$REPS" 2>>"$RAW/sweep.stderr.log"
}
for W in 1 2 4 8; do run_cell 2 "$W" 64; done
for W in 1 2 4 8; do run_cell 2 "$W" 128; done
for W in 1 2 4 8; do run_cell 0 "$W" 64; done
echo "=== sweep done ==="
kill $CLKPID 2>/dev/null
tail -1 "$CLK"
