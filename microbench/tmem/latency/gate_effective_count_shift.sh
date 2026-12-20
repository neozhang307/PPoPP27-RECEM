#!/bin/bash
# The same executed-count check for measure_shift_latency.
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
NCU=${NCU:-$(ls /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu 2>/dev/null | head -1)}
BIN="$(dirname "$0")/build/shift_latency"
OUT="${1:?outdir}"; mkdir -p "$OUT"
RA=1000; RB=3000; MULT=$(( 4*(RB-RA) ))
CSV="$OUT/counts_gate.csv"; LOG="$OUT/counts_gate.log"
echo "kind,d,metric,expect_delta,t1_d,t2_d,t3_d,gate" > "$CSV"
: > "$LOG"
UTCSHIFT=smsp__sass_inst_executed_op_tmem_utcshift.sum
LDT=smsp__sass_inst_executed_op_tmem_ldt.sum

runval() {
  local o; o=$("$NCU" --csv --metrics "$4" "$BIN" count "$1" "$2" "$3" 2>>"$LOG")
  echo "$o" | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) v=$NF} END{print v+0}'
}
gaterow() {
  local kind="$1" d="$2" met="$3" expect="$4"
  local vals=() allpass=1
  for t in 1 2 3; do
    local ca cb dd
    ca=$(runval "$kind" "$d" "$RA" "$met"); cb=$(runval "$kind" "$d" "$RB" "$met")
    dd=$(( cb - ca )); vals+=("$dd"); [ "$dd" != "$expect" ] && allpass=0
    echo "row $kind d$d $met t$t: a=$ca b=$cb delta=$dd expect=$expect" >> "$LOG"
  done
  local gate=FAIL; [ "$allpass" = 1 ] && gate=PASS
  echo "$kind,$d,$met,$expect,${vals[0]},${vals[1]},${vals[2]},$gate" >> "$CSV"
  echo "GATE $kind d$d $met: expect $expect deltas ${vals[0]}/${vals[1]}/${vals[2]} -> $gate"
}

gaterow ld_anchor 1 "$LDT" "$MULT"
gaterow chain 1 "$UTCSHIFT" "$MULT"
gaterow chain 1 "$LDT"      "$MULT"
gaterow issue 1 "$UTCSHIFT" "$MULT"
gaterow issue 2 "$UTCSHIFT" "$(( MULT*2 ))"
gaterow issue 4 "$UTCSHIFT" "$(( MULT*4 ))"
gaterow issue 8 "$UTCSHIFT" "$(( MULT*8 ))"
gaterow stream 1  "$UTCSHIFT" "$MULT"
gaterow stream 4  "$UTCSHIFT" "$(( MULT*4 ))"
gaterow stream 8  "$UTCSHIFT" "$(( MULT*8 ))"
gaterow stream 16 "$UTCSHIFT" "$(( MULT*16 ))"

BYTELOG="$OUT/shift_bytes.csv"
echo "metric,R,total_bytes,per_shift_bytes" > "$BYTELOG"
WB=smsp__mem_tensor_writes_op_utcshift.sum
RD=smsp__mem_tensor_reads_op_utcshift.sum
for met in "$WB" "$RD"; do
  R=1000
  o=$("$NCU" --csv --metrics "$met" "$BIN" count issue 1 "$R" 2>>"$LOG")
  tot=$(echo "$o" | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) v=$NF} END{print v+0}')
  per=$(awk "BEGIN{print $tot/(4*$R)}")
  echo "$met,$R,$tot,$per" >> "$BYTELOG"
  echo "BYTES $met: total=$tot per_shift=$per  (4R=$((4*R)) shifts)"
done
echo "== gate rows: $(( $(wc -l < "$CSV") - 1 )), FAIL: $(grep -c FAIL "$CSV" || true) =="
