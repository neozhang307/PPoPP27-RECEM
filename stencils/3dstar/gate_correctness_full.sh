#!/bin/bash
# Correctness tests of the 3dstar tree against the FP64 CPU reference.
# Usage: [RECEM_GPU=<n>] ./gate_correctness_full.sh <binlist-file> <outdir>
set -u
[ -z "${GATE_DEV:-}" ] || { echo "FATAL: GATE_DEV is retired - use RECEM_GPU=<n>" >&2; exit 2; }
[ -z "${TP_GPU:-}" ]   || { echo "FATAL: TP_GPU is retired - use RECEM_GPU=<n>" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in *,*)
  echo "FATAL: CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' names more than one device; this is a" >&2
  echo "       one-job-per-GPU workload.  Select exactly one." >&2; exit 2 ;; esac
[ -z "${RECEM_REQUIRE_GPU:-}" ] || [ "$RECEM_REQUIRE_GPU" = "$CUDA_VISIBLE_DEVICES" ] || {
  echo "FATAL: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2; }
DEV="$CUDA_VISIBLE_DEVICES"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-64}
echo "device CUDA_VISIBLE_DEVICES=$DEV (PCI_BUS_ID order)"
BIN=build
LIST=$1; OUT=$2
mkdir -p "$OUT"
SUM="$OUT/gates.tsv"
printf "binary\tcase\tnx\tny\tnz\tcset\tcseed\tiseed\trc\tmax_rel\tverdict\n" > "$SUM"

NPASS=0; NFAIL=0; NSERR=0; NGUARD=0; NVOID=0; FAILED=""; SERRS=""; VOIDED=""

run_case() {
  local b=$1 name=$2; shift 2
  local log="$OUT/${b}__${name}.log"
  ./$BIN/$b "$@" > "$log" 2>&1; local rc=$?
  local mr; mr=$(grep -oE 'max_rel_err=[0-9.e+-]+' "$log" | head -1 | cut -d= -f2)
  local vd; vd=$(grep -oE 'VERDICT: (PASS|FAIL)' "$log" | head -1 | cut -d' ' -f2)
  [ -z "$mr" ] && mr=NA; [ -z "$vd" ] && vd="rc$rc"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\t%s\n" \
     "$b" "$name" "$1" "$2" "$3" "${8:-}" "${9:-}" "${10:-}" "$rc" "$mr" "$vd" >> "$SUM"
  printf "  %-46s %-18s rc=%d %-8s rel=%s\n" "$b" "$name" "$rc" "$vd" "$mr"
  local vo; vo=$(grep -oE 'VOID-[A-Z]+' "$log" | head -1)
  if [ -n "$vo" ] && [ "$rc" != 0 ]; then
    NVOID=$((NVOID+1)); VOIDED="$VOIDED
    $b $name: $vo -- refused, as this configuration must on this device"
    return; fi
  case "$name" in
    guard_*)
      NGUARD=$((NGUARD+1))
      if [ "$rc" != 0 ]; then NPASS=$((NPASS+1))
      else NFAIL=$((NFAIL+1)); FAILED="$FAILED
    $b $name: THE GUARD DID NOT FIRE (rc=0 verdict=$vd) -- an illegal configuration was accepted"; fi ;;
    *)
      if [ "$rc" = 0 ] && [ "$vd" = PASS ]; then NPASS=$((NPASS+1))
      else NFAIL=$((NFAIL+1)); FAILED="$FAILED
    $b $name: rc=$rc verdict=$vd max_rel=$mr"; fi ;;
  esac
}

while read -r b; do
  [ -z "$b" ] && continue
  [ -x "$BIN/$b" ] || { echo "MISSING $b"; NSERR=$((NSERR+1)); SERRS="$SERRS
    $b: named by $LIST but no such binary -- no live build rule, or the build never ran"; continue; }
  hdr=$(./$BIN/$b 32 32 32 check 1 -1 2>&1 | grep -m1 '^config:')
  T=$(echo "$hdr" | grep -oE ' T=[0-9]+' | head -1 | tr -dc 0-9)
  R=$(echo "$hdr" | grep -oE ' RAD=[0-9]+' | head -1 | tr -dc 0-9)
  ER=$((R*T)); TINY=$((2*ER))
  echo "== $b  (RAD=$R T=$T ER=$ER)"
  run_case "$b" size1_asym     96  96  96 check 1 "$T" 0 asym   0     12345
  run_case "$b" size2_rand     132 97  83 check 1 "$T" 0 rand   7     999
  run_case "$b" size3_config   160 112 96 check 1 "$T" 0 config 0     4242
  run_case "$b" size4_rand2    100 100 100 check 1 "$T" 0 rand  31337 555
  run_case "$b" size5_unit     88  71 121 check 1 "$T" 0 unit   0     20260729
  run_case "$b" impulse_unit   96  96  96 impulse 1 "$T" 0 unit 0     1
  run_case "$b" impulse_asym   104 99  97 impulse 1 "$T" 0 asym 0     1
  run_case "$b" impulse_rand   92  85  79 impulse 1 "$T" 0 rand 4711  1
  run_case "$b" guard_tiny     "$TINY" "$TINY" "$TINY" check 1 "$T" 0 asym 0 1
  run_case "$b" guard_Tmismatch 96 96  96 check 1 99  0 asym 0 1
  run_case "$b" guard_shortz   96  96  "$TINY" check 1 "$T" 0 asym 0 1
done < "$LIST"

for wb in p_n12_rg_ser_o2_M_L1_le6_m1 p_n12_tm_ser_o2_M_L1_le6_m1; do
  if [ -x "$BIN/$wb" ]; then
    run_case "$wb" wave2_comparator_1024 1024 1024 492 check 1 2 0 asym 0 12345
  else
    echo "MISSING $wb (wave-boundary comparator)"; NSERR=$((NSERR+1)); SERRS="$SERRS
    $wb: named by the wave-boundary comparator case but not built"
  fi
done
echo "--- gate summary written to $SUM"

echo "===== 3dstar battery: $NPASS pass, $NFAIL fail, $NVOID void-refusal, $NSERR script-error ====="
[ "$NVOID" = 0 ] || echo "VOID REFUSALS (correct: the device cannot host these bills, nothing was measured):$VOIDED"
[ "$NSERR" = 0 ] || echo "SCRIPT-ERRORS (the GATE is broken, not necessarily the kernel):$SERRS"
[ "$NFAIL" = 0 ] || echo "FAILED:$FAILED"
[ "$NGUARD" -gt 0 ] || { echo "SCRIPT-ERROR: no guard_ case ran -- the negative controls are vacuous"; NSERR=$((NSERR+1)); }
[ "$NFAIL" = 0 ] && [ "$NSERR" = 0 ] || exit 1
echo "OK"
