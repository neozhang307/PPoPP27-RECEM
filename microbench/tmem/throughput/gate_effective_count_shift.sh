#!/bin/bash
# Executed-count check with ncu for measure_shift_throughput.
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
NCU=${NCU:-$(ls /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu 2>/dev/null | head -1)}
RAW="$ROOT/bench/results/tmem_shift/raw/gates"
UTC=smsp__sass_inst_executed_op_tmem_utcshift.sum
LDT=smsp__sass_inst_executed_op_tmem_ldt.sum
UTC_READ_BYTES=smsp__mem_tensor_reads_op_utcshift.sum
UTC_WRITE_BYTES=smsp__mem_tensor_writes_op_utcshift.sum
mkdir -p "$RAW"

metric_value() {
  awk -F'","' 'NR>1 { gsub(/[",]/,"",$NF); if ($NF ~ /^[0-9]+$/) v=$NF }
               END { if (v=="") exit 3; print v+0 }' "$1"
}

run_pair() {
  local gate=$1 trial=$2 metric=$3 expected=$4
  shift 4
  local a_cmd=("$@")
  local split=-1
  for i in "${!a_cmd[@]}"; do
    if [[ "${a_cmd[$i]}" == "::RB::" ]]; then split=$i; break; fi
  done
  if (( split < 0 )); then echo "internal gate split missing" >&2; exit 8; fi
  local lhs=("${a_cmd[@]:0:split}")
  local rhs=("${a_cmd[@]:split+1}")
  local dir="$RAW/$gate"
  mkdir -p "$dir"
  local fa="$dir/trial${trial}_R.csv" fb="$dir/trial${trial}_3R.csv"
  local ca cb delta verdict
  if ! ca=$(metric_value "$fa" 2>/dev/null); then
    "$NCU" --csv --metrics "$metric" "$BIN" "${lhs[@]}" >"$fa" 2>&1
    sync -f "$fa"; ca=$(metric_value "$fa")
  fi
  if ! cb=$(metric_value "$fb" 2>/dev/null); then
    "$NCU" --csv --metrics "$metric" "$BIN" "${rhs[@]}" >"$fb" 2>&1
    sync -f "$fb"; cb=$(metric_value "$fb")
  fi
  delta=$((cb-ca))
  verdict=FAIL; [[ "$delta" -eq "$expected" ]] && verdict=PASS
  printf '%s,%d,%s,%d,%d,%d,%d,%s\n' "$gate" "$trial" "$metric" "$expected" "$ca" "$cb" "$delta" "$verdict"
}

gate_q1() {
  local sum="$RAW/counts_q1.csv"
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 3 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for trial in 1 2 3; do
    run_pair q1_semantics "$trial" "$UTC" 2 \
      q1_count 0 0 1 ::RB:: q1_count 0 0 3 >>"$sum"
    sync -f "$sum"
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 3 ]]
}

gate_q1_issue() {
  local sum="$RAW/counts_q1_issue_model.csv" a=1 b=3
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 9 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for mode in 0 1 2; do
    local expected=2
    [[ "$mode" -ne 0 ]] && expected=64
    for trial in 1 2 3; do
      run_pair "q1_issue_model_m$mode" "$trial" "$UTC" "$expected" \
        issue_model "$mode" "$a" ::RB:: issue_model "$mode" "$b" >>"$sum"
      sync -f "$sum"
    done
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 9 ]]
}

gate_q1_bytes() {
  local sum="$RAW/diagnostic_q1_byte_metric.csv" expected=32
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 6 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for metric in "$UTC_READ_BYTES" "$UTC_WRITE_BYTES"; do
    local suffix=read
    [[ "$metric" == "$UTC_WRITE_BYTES" ]] && suffix=write
    for trial in 1 2 3; do
      run_pair "q1_bytes_$suffix" "$trial" "$metric" "$expected" \
        q1_count 0 0 1 ::RB:: q1_count 0 0 3 >>"$sum"
      sync -f "$sum"
    done
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 6 ]]
}

gate_q2() {
  local sum="$RAW/counts_q2.csv" ra=1000 rb=3000 mult=8000
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 9 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for trial in 1 2 3; do
    run_pair q2_anchor_ld "$trial" "$LDT" "$mult" \
      count_dual anchor 1 "$ra" ::RB:: count_dual anchor 1 "$rb" >>"$sum"
    sync -f "$sum"
    run_pair q2_chain_shift "$trial" "$UTC" "$mult" \
      count_dual chain 1 "$ra" ::RB:: count_dual chain 1 "$rb" >>"$sum"
    sync -f "$sum"
    run_pair q2_chain_ld "$trial" "$LDT" "$mult" \
      count_dual chain 1 "$ra" ::RB:: count_dual chain 1 "$rb" >>"$sum"
    sync -f "$sum"
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 9 ]]
}

gate_q3_issue() {
  local sum="$RAW/counts_q3_issue.csv" ra=500 rb=1500 mult=4000
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 9 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for d in 8 16 32; do
    for trial in 1 2 3; do
      run_pair "q3_issue_d$d" "$trial" "$UTC" "$((mult*d))" \
        count_dual issue "$d" "$ra" ::RB:: count_dual issue "$d" "$rb" >>"$sum"
      sync -f "$sum"
    done
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 9 ]]
}

gate_q3_envelope() {
  local sum="$RAW/counts_q3_envelope.csv" grid=148 a=100 b=300 d=16
  if [[ -f "$sum" ]] && [[ $(grep -c ',PASS$' "$sum" || true) -eq 3 ]]; then
    cat "$sum"; return
  fi
  printf 'gate,trial,metric,expected_delta,count_R,count_3R,delta,verdict\n' >"$sum"
  sync -f "$sum"
  for nw in 1; do
    for trial in 1 2 3; do
      run_pair "q3_envelope_w$nw" "$trial" "$UTC" "$(((b-a)*grid*nw*d))" \
        count_envelope "$nw" "$d" "$grid" "$a" ::RB:: \
        count_envelope "$nw" "$d" "$grid" "$b" >>"$sum"
      sync -f "$sum"
    done
  done
  cat "$sum"
  [[ $(grep -c ',PASS$' "$sum") -eq 3 ]]
}

case "${1:-}" in
  q1) gate_q1 ;;
  q1_issue) gate_q1_issue ;;
  q1_bytes) gate_q1_bytes ;;
  q2) gate_q2 ;;
  q3_issue) gate_q3_issue ;;
  q3_envelope) gate_q3_envelope ;;
  *) echo "usage: [RECEM_GPU=<n>] $0 q1|q1_issue|q1_bytes|q2|q3_issue|q3_envelope" >&2; exit 1 ;;
esac
