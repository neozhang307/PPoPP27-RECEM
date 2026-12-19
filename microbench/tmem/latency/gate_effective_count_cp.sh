#!/bin/bash
# The same executed-count check for measure_cp_latency.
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
BIN="$(dirname "$0")/build/cp_latency"
OUT="${1:?outdir}"; mkdir -p "$OUT"
RA=1000; RB=3000; MULT=$(( 4*(RB-RA) ))
CSV="$OUT/counts_gate_cp.csv"; LOG="$OUT/counts_gate_cp.log"
echo "family,kind,shape,d,metric,expect_delta,t1_d,t2_d,t3_d,gate" > "$CSV"
: > "$LOG"
declare -A DESC_L=( [0]=16 [1]=16 [2]=2048 ); declare -A DESC_S=( [0]=256 [1]=128 [2]=128 )
FAM=( 4x256b 128x128b 128x256b )
UTCCP=smsp__sass_inst_executed_op_utccp.sum
LDT=smsp__sass_inst_executed_op_tmem_ldt.sum

runval() {
  local lbo=${DESC_L[$1]} sbo=${DESC_S[$1]} o
  o=$("$NCU" --csv --metrics "$5" "$BIN" count "$1" "$2" "$3" "$4" "$lbo" "$sbo" 2>>"$LOG")
  echo "$o" | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) v=$NF} END{print v+0}'
}
runval_anchor() {
  local o; o=$("$NCU" --csv --metrics "$2" "$BIN" count 0 ld_anchor 1 "$1" 16 256 2>>"$LOG")
  echo "$o" | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) v=$NF} END{print v+0}'
}

gaterow() {
  local fam="$1" kind="$2" sh="$3" d="$4" met="$5" expect="$6"
  local vals=() allpass=1
  for t in 1 2 3; do
    local ca cb dd
    if [ "$kind" = "ld_anchor" ]; then ca=$(runval_anchor "$RA" "$met"); cb=$(runval_anchor "$RB" "$met");
    else ca=$(runval "$sh" "$kind" "$d" "$RA" "$met"); cb=$(runval "$sh" "$kind" "$d" "$RB" "$met"); fi
    dd=$(( cb - ca )); vals+=("$dd"); [ "$dd" != "$expect" ] && allpass=0
    echo "row $fam $kind sh$sh d$d $met t$t: a=$ca b=$cb delta=$dd expect=$expect" >> "$LOG"
  done
  local gate=FAIL; [ "$allpass" = 1 ] && gate=PASS
  echo "$fam,$kind,$sh,$d,$met,$expect,${vals[0]},${vals[1]},${vals[2]},$gate" >> "$CSV"
  echo "GATE $fam $kind sh$sh d$d $met: expect $expect deltas ${vals[0]}/${vals[1]}/${vals[2]} -> $gate"
}

gaterow ld_anchor ld_anchor 0 1 "$LDT" "$MULT"
for s in 0 1 2; do
  gaterow "cp_${FAM[$s]}" chain "$s" 1 "$UTCCP" "$MULT"
  gaterow "cp_${FAM[$s]}" chain "$s" 1 "$LDT"   "$MULT"
  gaterow "cp_${FAM[$s]}" issue "$s" 4 "$UTCCP" "$(( MULT*4 ))"
  gaterow "cp_${FAM[$s]}" issue "$s" 8 "$UTCCP" "$(( MULT*8 ))"
done
echo "== gate rows: $(( $(wc -l < "$CSV") - 1 )), FAIL: $(grep -c FAIL "$CSV" || true) =="
