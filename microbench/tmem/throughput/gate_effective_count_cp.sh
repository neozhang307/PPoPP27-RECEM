#!/bin/bash
# Executed-count check with ncu for measure_cp_throughput.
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
BIN="$(cd "$(dirname "$0")" && pwd)/build/cp_throughput"
OUT="${1:?outdir}"; mkdir -p "$OUT"
NSM=148
UTCCP=smsp__sass_inst_executed_op_utccp.sum
SHLD=smsp__sass_inst_executed_op_shared_ld.sum
CSV="$OUT/counts_gate_cpbw.csv"; LOG="$OUT/counts_gate_cpbw.log"
echo "role,shape,W,K,metric,expect_delta,t1,t2,t3,gate" > "$CSV"
: > "$LOG"

readmetric(){
  local met="$1"; shift
  "$NCU" --csv --metrics "$met" "$BIN" "$@" 2>>"$LOG" \
    | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) s+=$NF} END{print s+0}'
}

gate_stream(){
  local S=$1 W=$2 K=$3 RA=20 RB=60
  local name; name=$([ "$S" = 0 ] && echo 4x256b || echo 128x256b)
  local expect=$(( NSM*W*(RB-RA)*K ))
  local vals=() pass=1
  for t in 1 2 3; do
    local a b d
    a=$(readmetric "$UTCCP" count "$S" "$W" "$K" "$RA")
    b=$(readmetric "$UTCCP" count "$S" "$W" "$K" "$RB")
    d=$(( b - a )); vals+=("$d"); [ "$d" != "$expect" ] && pass=0
    echo "stream $name W$W K$K t$t: a=$a b=$b delta=$d expect=$expect" >> "$LOG"
  done
  local g=FAIL; [ "$pass" = 1 ] && g=PASS
  echo "cp_stream,$name,$W,$K,utccp,$expect,${vals[0]},${vals[1]},${vals[2]},$g" >> "$CSV"
  echo "GATE cp_stream $name W$W K$K utccp: expect $expect deltas ${vals[0]}/${vals[1]}/${vals[2]} -> $g"
}

gate_discrim(){
  local S=$1 Wcp=$2 K=$3 RA=20 RB=60
  local name; name=$([ "$S" = 0 ] && echo 4x256b || echo 128x256b)
  local exp_cp=$(( NSM*Wcp*(RB-RA)*K ))
  local exp_ld=$(( NSM*8*(RB-RA) ))
  local vals=() pass=1
  for t in 1 2 3; do
    local a b d
    a=$(readmetric "$UTCCP" discrim_count "$S" "$Wcp" "$K" "$RA" "$RA" 1 1)
    b=$(readmetric "$UTCCP" discrim_count "$S" "$Wcp" "$K" "$RB" "$RB" 1 1)
    d=$(( b - a )); vals+=("$d"); [ "$d" != "$exp_cp" ] && pass=0
    echo "discrim-cp $name Wcp$Wcp K$K t$t: a=$a b=$b delta=$d expect=$exp_cp" >> "$LOG"
  done
  local g=FAIL; [ "$pass" = 1 ] && g=PASS
  echo "discrim_cp,$name,$Wcp,$K,utccp,$exp_cp,${vals[0]},${vals[1]},${vals[2]},$g" >> "$CSV"
  echo "GATE discrim_cp $name Wcp$Wcp K$K utccp: expect $exp_cp deltas ${vals[0]}/${vals[1]}/${vals[2]} -> $g"
  vals=(); pass=1
  for t in 1 2 3; do
    local a b d
    a=$(readmetric "$SHLD" discrim_count "$S" "$Wcp" "$K" "$RA" "$RA" 1 1)
    b=$(readmetric "$SHLD" discrim_count "$S" "$Wcp" "$K" "$RB" "$RB" 1 1)
    d=$(( b - a )); vals+=("$d"); [ "$d" != "$exp_ld" ] && pass=0
    echo "discrim-lds $name Wcp$Wcp K$K t$t: a=$a b=$b delta=$d expect=$exp_ld" >> "$LOG"
  done
  g=FAIL; [ "$pass" = 1 ] && g=PASS
  echo "discrim_lds,$name,$Wcp,$K,shared_ld,$exp_ld,${vals[0]},${vals[1]},${vals[2]},$g" >> "$CSV"
  echo "GATE discrim_lds $name Wcp$Wcp K$K shared_ld: expect $exp_ld deltas ${vals[0]}/${vals[1]}/${vals[2]} -> $g"
}

for W in 1 2 4 8; do gate_stream 2 "$W" 64; done
gate_stream 0 8 64
gate_stream 2 8 128
gate_discrim 2 4 64
gate_discrim 2 8 64
echo "== gate rows: $(( $(wc -l < "$CSV") - 1 )), FAIL: $(grep -c FAIL "$CSV" || true) =="
