#!/bin/bash
# Timing runs for measure_shift_throughput.
set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in
  ''|*[!0-9]*) echo "REFUSING: device '$CUDA_VISIBLE_DEVICES' is not a single non-negative integer" >&2; exit 9 ;;
esac
if [[ -n "${RECEM_REQUIRE_GPU:-}" && "$RECEM_REQUIRE_GPU" != "$CUDA_VISIBLE_DEVICES" ]]; then
  echo "REFUSING: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 9
fi
DEV="$CUDA_VISIBLE_DEVICES"
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BIN="$HERE/build/shift_throughput"
RAW="$ROOT/bench/results/tmem_shift/raw"

run_clocked() {
  local family=$1 tag=$2
  shift 2
  local dir="$RAW/$family" log="$RAW/$family/${tag}.log"
  local clk="$RAW/$family/clocks_${tag}.log"
  local marker=MEASURE
  [[ "${1:-}" == "measure_envelope" ]] && marker=ENVELOPE
  mkdir -p "$dir"
  if [[ -s "$log" && -s "$clk" ]] && grep -q "^${marker}," "$log" && \
     awk -F, -v d="$DEV" 'NR>1 {gsub(/ /,"",$2); if($2!=d) bad=1; n++} END{exit !(n>0 && !bad)}' "$clk"; then
    cat "$log"; return
  fi
  nvidia-smi -i "$DEV" \
    --query-gpu=timestamp,index,clocks.sm,pstate,power.draw,temperature.gpu \
    --format=csv -lms 200 >"$clk" &
  local clk_pid=$!
  trap 'kill "$clk_pid" 2>/dev/null || true; wait "$clk_pid" 2>/dev/null || true' RETURN
  "$BIN" "$@" >"$log" 2>&1
  local rc=$?
  kill "$clk_pid" 2>/dev/null || true
  wait "$clk_pid" 2>/dev/null || true
  trap - RETURN
  sync -f "$log"; sync -f "$clk"
  cat "$log"
  return "$rc"
}

q2() {
  local gates="$RAW/gates/counts_q2.csv"
  [[ -f "$gates" && $(grep -c ',PASS$' "$gates") -eq 9 ]]
  run_clocked q2 ld_anchor measure_anchor
  local anchor
  anchor=$(sed -n 's/.*kind=ld_anchor,value_cy=\([0-9.]*\).*/\1/p' "$RAW/q2/ld_anchor.log")
  awk -v x="$anchor" 'BEGIN { if (x < 30.0 || x > 31.0) exit 1 }' || {
    echo "BROKEN HARNESS: ld anchor $anchor is outside 30.50+-0.5" >&2
    exit 7
  }
  run_clocked q2 shift_chain measure_chain
  printf 'Q2_MEASURE_COMPLETE,ld_anchor=%s\n' "$anchor"
}

q3_issue() {
  local gates="$RAW/gates/counts_q3_issue.csv"
  [[ -f "$gates" && $(grep -c ',PASS$' "$gates") -eq 9 ]]
  for d in 8 16 32; do
    run_clocked q3 "issue_d$d" measure_issue "$d"
  done
  printf 'Q3_ISSUE_MEASURE_COMPLETE\n'
}

q3_envelope() {
  local gates="$RAW/gates/counts_q3_envelope.csv"
  [[ -f "$gates" && $(grep -c ',PASS$' "$gates") -eq 3 ]]
  run_clocked q3 envelope_w1_d16 measure_envelope 1 16 100000 7 3968
  printf 'Q3_ENVELOPE_MEASURE_COMPLETE\n'
}

case "${1:-}" in
  q2) q2 ;;
  q3_issue) q3_issue ;;
  q3_envelope) q3_envelope ;;
  *) echo "usage: [RECEM_GPU=<n>] $0 q2|q3_issue|q3_envelope" >&2; exit 1 ;;
esac
