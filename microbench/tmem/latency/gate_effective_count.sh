#!/bin/bash
# Checks with ncu that the ld/st latency kernels execute the expected number of
# operations: the count at 3R repetitions minus the count at R.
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
BIN="$(dirname "$0")/build/ldst_latency"
OUT="${1:?outdir}"; mkdir -p "$OUT"
RA=1000; RB=3000; MULT=$(( 4*(RB-RA) ))
CSV="$OUT/counts_gate.csv"; LOG="$OUT/counts_gate.log"
echo "family,op,kind,d,sassf,metric,expect_delta,t1_a,t1_b,t1_d,t2_a,t2_b,t2_d,t3_a,t3_b,t3_d,gate" > "$CSV"
: > "$LOG"

rows() {
  echo "0 ld issue 24 1 ldt"; echo "0 ld issue 32 1 ldt"; echo "0 st issue 24 1 stt"; echo "0 st issue 32 1 stt"
  echo "0 ld chain 1 1 ldt"; echo "0 st drain 1 1 stt"
  echo "0 st fence1 1 1 stt"; echo "0 st fence0 1 1 stt"; echo "0 st fence1 8 1 stt"; echo "0 st fence0 8 1 stt"
  echo "1 ld issue 24 1 ldt"; echo "1 ld issue 32 1 ldt"; echo "1 st issue 24 1 stt"; echo "1 st issue 32 1 stt"
  echo "1 ld chain 1 1 ldt"; echo "1 st drain 1 1 stt"
  echo "1 st fence1 1 1 stt"; echo "1 st fence0 1 1 stt"; echo "1 st fence1 8 1 stt"; echo "1 st fence0 8 1 stt"
  echo "2 ld issue 16 1 ldt"; echo "2 ld issue 24 1 ldt"; echo "2 st issue 16 1 stt"; echo "2 st issue 24 1 stt"
  echo "2 ld chain 1 1 ldt"; echo "2 st drain 1 1 stt"
  echo "2 st fence1 1 1 stt"; echo "2 st fence0 1 1 stt"; echo "2 st fence1 8 1 stt"; echo "2 st fence0 8 1 stt"
  echo "3 ld issue 12 1 ldt"; echo "3 ld issue 16 1 ldt"; echo "3 st issue 12 1 stt"; echo "3 st issue 16 1 stt"
  echo "3 ld chain 1 1 ldt"; echo "3 st drain 1 1 stt"
  echo "3 st fence1 1 1 stt"; echo "3 st fence0 1 1 stt"; echo "3 st fence1 8 1 stt"; echo "3 st fence0 8 1 stt"
  echo "4 ld issue 24 2 ldt"; echo "4 ld issue 32 2 ldt"; echo "4 st issue 24 2 stt"; echo "4 st issue 32 2 stt"
  echo "4 ld chain 1 2 ldt"; echo "4 st drain 1 2 stt"
  echo "4 st fence1 1 2 stt"; echo "4 st fence0 1 2 stt"; echo "4 st fence1 8 2 stt"; echo "4 st fence0 8 2 stt"
  echo "lds ld issue 16 1 shl"; echo "lds ld issue 32 1 shl"; echo "lds ld chain 1 1 shl"
  echo "shfl ld issue 16 1 lsu"; echo "shfl ld issue 32 1 lsu"; echo "shfl ld chain 1 1 lsu"
}

metric_of() { case "$1" in ldt) echo smsp__sass_inst_executed_op_tmem_ldt.sum;;
  stt) echo smsp__sass_inst_executed_op_tmem_stt.sum;;
  shl) echo smsp__sass_inst_executed_op_shared_ld.sum;;
  lsu) echo smsp__inst_executed_pipe_lsu.sum;; esac; }

runval() {
  local o
  o=$("$NCU" --csv --metrics "$6" "$BIN" count "$1" "$2" "$3" "$4" "$5" 2>>"$LOG")
  echo "$o" | awk -F'","' 'NR>1{gsub(/[",]/,"",$NF); if($NF ~ /^[0-9]+$/) v=$NF} END{print v+0}'
}

rows | while read -r fam op kind d sf mk; do
  met=$(metric_of "$mk")
  case "$kind" in
    chain|drain) expect=$(( MULT * 1 * sf )) ;;
    *)           expect=$(( MULT * d * sf )) ;;
  esac
  vals=(); allpass=1
  for t in 1 2 3; do
    ca=$(runval "$fam" "$op" "$kind" "$d" "$RA" "$met")
    cb=$(runval "$fam" "$op" "$kind" "$d" "$RB" "$met")
    dd=$(( cb - ca ))
    vals+=("$ca" "$cb" "$dd")
    [ "$dd" != "$expect" ] && allpass=0
    echo "row $fam $op $kind d$d sf$sf t$t: a=$ca b=$cb delta=$dd expect=$expect" >> "$LOG"
  done
  gate=FAIL; [ "$allpass" = 1 ] && gate=PASS
  echo "$fam,$op,$kind,$d,$sf,$mk,$expect,${vals[0]},${vals[1]},${vals[2]},${vals[3]},${vals[4]},${vals[5]},${vals[6]},${vals[7]},${vals[8]},$gate" >> "$CSV"
  echo "GATE $fam $op $kind d$d: expect $expect deltas ${vals[2]}/${vals[5]}/${vals[8]} -> $gate"
done
echo "== gate rows: $(( $(wc -l < "$CSV") - 1 )), FAIL: $(grep -c FAIL "$CSV" || true) =="
