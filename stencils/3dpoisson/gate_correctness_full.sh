#!/bin/bash
# Correctness tests of the 3dpoisson tree against the FP64 CPU reference.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=32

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
LOCK="/dev/shm/recem_gpu${DEV}.lock"

mkdir -p logs
OUT=logs/gate_t3.log; RAW=logs/gate_t3_raw.log; AUDIT=logs/audit_t3.log; CLOCKS=logs/clocks_t3.log
: > "$OUT"; : > "$RAW"; : > "$AUDIT"; : > "$CLOCKS"
cpass=0; cfail=0; mpass=0; mfail=0; mism=0; tmo=0; kil=0

{ echo "CUDA_VISIBLE_DEVICES=$DEV   lock=$LOCK"
  echo "GPU state and clock sample before the gate:"
  nvidia-smi --query-gpu=index,uuid,clocks.sm,memory.used,utilization.gpu --format=csv,noheader
} >> "$CLOCKS" 2>&1

meta() {
  if [ "$2" = 0 ]; then printf '%-24s %-64s PASS\n' "$1" "$3" | tee -a "$OUT"; mpass=$((mpass+1))
  else                  printf '%-24s %-64s *** FAIL\n' "$1" "$3" | tee -a "$OUT"; mfail=$((mfail+1)); fi }

echo "=== preconditions: make voids / audit / exitaudit / configtie ===" | tee -a "$OUT"
if make voids audit exitaudit >> "$AUDIT" 2>&1; then pc=0; else pc=1; cat "$AUDIT"; fi
meta "precond-voids-audit" "$pc" "VOID-A/COMPILE-ONLY/VOID-R + SASS audit (all built rows) + exit audit"
if make configtie >> "$AUDIT" 2>&1; then tc=0; else tc=1; fi
meta "precond-configtie" "$tc" "19 offsets + 19 config + 19 classic coefficients vs config.h"
if [ "$pc" != 0 ] || [ "$tc" != 0 ]; then
  echo "=== PRECONDITION FAILED - refusing to run the matrix (see $AUDIT) ===" | tee -a "$OUT"
  exit 1
fi

K="20 17 21"; Z="68 61 264"; G="96 80 72"

CASE_TIMEOUT=${CASE_TIMEOUT:-240}
TIMEOUT="timeout --kill-after=15 ${CASE_TIMEOUT}"
run() {
  local bin=$1 sz=$2 mode=$3 T=$4 cset=$5 seed=$6 place=$7 expect=$8 which=${9:-core}
  local o v e ap tag rc
  o=$(flock -x "$LOCK" $TIMEOUT ./build/"$bin" $sz "$mode" 1 "$T" 0 "$cset" 7 "$seed" "$place" 2>&1); rc=$?
  v=$(echo "$o" | grep -oE 'VERDICT: [A-Z]+' | awk '{print $2}'); [ -z "$v" ] && v=ERROR
  e=$(echo "$o" | grep -oE 'max_rel_err=[0-9.e+-]+' | cut -d= -f2)
  ap=$(echo "$o" | grep -oE 'PATH=[A-Z-]+' | head -1 | cut -d= -f2)
  tag=OK
  if [ "$rc" = 124 ]; then
    v=TIMEOUT; tag=TIMEOUT; tmo=$((tmo+1))
    o="$o
*** CASE DID NOT TERMINATE within ${CASE_TIMEOUT}s (rc=124, SIGTERM accepted) - TIMEOUT, never PASS"
  elif [ "$rc" = 137 ]; then
    v=KILLED; tag=KILLED; kil=$((kil+1))
    o="$o
*** CASE WAS SIGKILLed (rc=137) - either --kill-after escalation after SIGTERM was ignored, or an
*** EXTERNAL kill (OOM killer is the realistic one on this node).  Counted as KILLED, never PASS."
  elif [ "$ap" != "$expect" ]; then tag="PATH-MISMATCH"; mism=$((mism+1)); v=FAIL; fi
  printf '%-28s %-12s %-8s T=%s %-8s s=%-4s %-7s EXPECT=%-8s ACTUAL=%-8s %s relerr=%-10s %s\n' \
    "$bin" "${sz// /x}" "$mode" "$T" "$cset" "$seed" "$place" "$expect" "$ap" "$tag" "$e" "$v" | tee -a "$OUT"
  echo "$o" >> "$RAW"
  if [ "$v" = PASS ]; then
    if [ "$which" = core ]; then cpass=$((cpass+1)); else mpass=$((mpass+1)); fi
  else
    if [ "$which" = core ]; then cfail=$((cfail+1)); else mfail=$((mfail+1)); fi
    echo "$o" > "logs/T3FAIL_${bin}_${sz// /_}_${mode}_${cset}_${seed}_${place}.log"
  fi }

tol() { local bin=$1 T=$2 exp=$3; shift 3
  local imp sz cs sd pl; for sz in "$@"; do imp="$sz"; done
  for sz in "$@"; do for cs in config rand poisson; do for sd in 1 17 313; do
    run "$bin" "$sz" check "$T" "$cs" "$sd" center "$exp" core; done; done; done
  for sz in "$@"; do for sd in 1 17 313; do
    run "$bin" "$sz" check "$T" classic "$sd" center "$exp" core; done; done
  for pl in center quarter; do run "$bin" "$imp" impulse "$T" config 1 "$pl" "$exp" core; done
  for pl in center quarter; do run "$bin" "$imp" impulse "$T" classic 1 "$pl" "$exp" core; done
  run "$bin" "0 0 0" ewcheck "$T" config 1 center "$exp" core ; }

batreg() { run "$1" "68 61 37" check "$2" config 1 center TMA-CQ core ; }

echo "=== CORE matrix: 69 rows x 41 cases + 10 BAT regression cases = 2839 ===" | tee -a "$OUT"
echo "===   (50 o0 T3 reference rows, BYTE-IDENTICAL SASS; 4 new o0 P0-relay controls;  ===" | tee -a "$OUT"
echo "===    18 o4 rows; the 5 T=1 rows left with the rung)                             ===" | tee -a "$OUT"
for sc in ser bat serx; do for b in tm rg sm; do tol s_t2_n4_${b}_${sc} 2 TMA-CQ "$K" "$Z" "$G"; done; done
tol s_t2_n4_rg_ser_M0 2 TMA-CQ "$K" "$Z" "$G"
for n in n8 n12 n16; do for b in rg sm tm; do tol s_t2_${n}_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done; done
tol s_w5_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z" "$G"
for sc in ser bat; do for b in rg sm tm; do tol s_t5_n4_${b}_${sc} 5 TMA-CQ "$K" "$Z" "$G"; done; done
for sc in ser bat; do for b in rg tm; do tol s_t8_n8_${b}_${sc} 8 TMA-CQ "$K" "$Z" "$G"; done; done
tol s_t8_n8_tm_serx 8 TMA-CQ "$K" "$Z" "$G"
for sc in ser bat; do tol s_t8_n8_sm_${sc}_x1 8 TMA-CQ "$K" "$Z" "$G"; done
for k in bar2 nowait guard trim pool stack; do tol s_hyg_${k}_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z" "$G"; done
tol s_hyg_stack_t2_n8_tm_ser 2 TMA-CQ "$K" "$Z" "$G"
tol s_hyg_bar2_nowait_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z" "$G"
tol s_hyg_stack_trim_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z" "$G"
tol s_hyg_stack_pool_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z" "$G"
for b in rg tm sm; do tol p4_t2_n4_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
tol p4_t2_n4_rg_bat  2 TMA-CQ "$K" "$Z" "$G"
tol p4_t2_n4_tm_serx 2 TMA-CQ "$K" "$Z" "$G"
for b in rg tm; do tol p4_t2_n8_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for n in n12 n16; do tol p4_t2_${n}_rg_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol p4_t5_n4_${b}_ser 5 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol p4_t8_n8_${b}_ser 8 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol s_y8_t2_n4_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol p4_y8_t2_n4_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol s_t5_n12_${b}_ser 5 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol p4_t5_n12_${b}_ser 5 TMA-CQ "$K" "$Z" "$G"; done

for b in tm rg sm; do batreg s_t2_n4_${b}_bat 2; done
for b in rg sm tm; do batreg s_t5_n4_${b}_bat 5; done
for b in rg tm; do batreg s_t8_n8_${b}_bat 8; done
batreg s_t8_n8_sm_bat_x1 8
batreg p4_t2_n4_rg_bat 2

run s_t2_n12_sm_ser "1024 1024 492" check 2 config 1 center TMA-CQ core
run s_t2_n4_rg_ser  "1024 1024 492" check 2 config 1 center TMA-CQ core

echo "=== META assertions ===" | tee -a "$OUT"
hyg_echo() {
  local o; o=$(flock -x "$LOCK" $TIMEOUT ./build/"$1" 20 17 21 check 1 2 0 config 7 1 center 2>&1 \
               | grep -oE 'HYG bar2=[0-9]+ nowait=[0-9]+ guard=[0-9]+ trim=[0-9]+ pool=[0-9]+' | head -1)
  echo "  $1: $o" >> "$RAW"
  if [ "$o" = "$2" ]; then meta "$3" 0 "$o"; else meta "$3" 1 "got '$o' want '$2'"; fi }
hyg_echo s_t2_n8_rg_ser            "HYG bar2=0 nowait=0 guard=0 trim=0 pool=0" "hyg-defaults-off"
hyg_echo s_hyg_bar2_t2_n8_rg_ser   "HYG bar2=2 nowait=0 guard=0 trim=0 pool=0" "hyg-bar2-on"
hyg_echo s_hyg_nowait_t2_n8_rg_ser "HYG bar2=0 nowait=1 guard=0 trim=0 pool=0" "hyg-nowait-on"
hyg_echo s_hyg_guard_t2_n8_rg_ser  "HYG bar2=0 nowait=0 guard=1 trim=0 pool=0" "hyg-guard-on"
hyg_echo s_hyg_trim_t2_n8_rg_ser   "HYG bar2=0 nowait=1 guard=0 trim=1 pool=0" "hyg-trim-on"
hyg_echo s_hyg_pool_t2_n8_rg_ser   "HYG bar2=0 nowait=0 guard=0 trim=0 pool=1" "hyg-pool-on"
hyg_echo s_hyg_stack_t2_n8_rg_ser  "HYG bar2=2 nowait=1 guard=1 trim=0 pool=0" "hyg-stack-on"
hyg_echo s_hyg_stack_t2_n8_tm_ser  "HYG bar2=2 nowait=1 guard=1 trim=0 pool=0" "hyg-stack-tm-on"
hyg_echo s_hyg_bar2_nowait_t2_n8_rg_ser "HYG bar2=2 nowait=1 guard=0 trim=0 pool=0" "hyg-bar2nowait-on"
hyg_echo s_hyg_stack_trim_t2_n8_rg_ser  "HYG bar2=2 nowait=1 guard=1 trim=1 pool=0" "hyg-stack-trim-on"
hyg_echo s_hyg_stack_pool_t2_n8_rg_ser  "HYG bar2=2 nowait=1 guard=1 trim=0 pool=1" "hyg-stack-pool-on"

reach_probe() {
  local o m; o=$(flock -x "$LOCK" $TIMEOUT ./build/s_t2_n4_tm_ser 96 80 72 impulse 1 2 0 "$1" 7 1 center 2>&1)
  echo "$o" >> "$RAW"
  m=$(echo "$o" | grep -oE 'reach-mode: [A-Z]+' | awk '{print $2}'); [ -z "$m" ] && m=ABSENT
  if [ "$m" = "$2" ] && echo "$o" | grep -q 'VERDICT: PASS'; then meta "$3" 0 "cset=$1 -> reach-mode: $m (want $2), VERDICT PASS"
  else meta "$3" 1 "cset=$1 -> reach-mode: $m (want $2), $(echo "$o" | grep -oE 'VERDICT: [A-Z]+' | head -1)"; fi }
reach_probe config  STRONG  "reach-config"
reach_probe asym    STRONG  "reach-asym"
reach_probe classic RELAXED "reach-classic"

opform_echo() {
  local o; o=$(flock -x "$LOCK" $TIMEOUT ./build/"$1" 20 17 21 check 1 2 0 config 7 1 center 2>&1)
  echo "$o" >> "$RAW"
  if echo "$o" | grep -qE "OPFORM=$2( |\$|\|)" && echo "$o" | grep -q 'VERDICT: PASS'; then
    meta "$3" 0 "$1 echoes OPFORM=$2, VERDICT PASS"
  else
    meta "$3" 1 "$1 expected OPFORM=$2, got: $(echo "$o" | grep -oE 'OPFORM=[0-9]+' | head -1)"
  fi }
opform_echo s_t2_n8_rg_ser  0 "opform-control-o0"
opform_echo s_t2_n8_tm_ser  0 "opform-control-o0-tm"
opform_echo p4_t2_n8_rg_ser 4 "opform-o4-rg"
opform_echo p4_t2_n8_tm_ser 4 "opform-o4-tm"
o4win_echo() {
  local o; o=$(flock -x "$LOCK" $TIMEOUT ./build/"$1" 20 17 21 check 1 "$2" 0 config 7 1 center 2>&1)
  echo "$o" >> "$RAW"
  if echo "$o" | grep -qE "O4WIN=$3( |\$|\|)" && echo "$o" | grep -q 'VERDICT: PASS'; then
    meta "$4" 0 "$1 echoes O4WIN=$3, VERDICT PASS"
  else
    meta "$4" 1 "$1 expected O4WIN=$3, got: $(echo "$o" | grep -oE 'O4WIN=[0-9]+' | head -1)"
  fi }
o4win_echo p4_t5_n12_rg_ser 5 1 "o4win-B-on"
o4win_echo p4_t5_n12_tm_ser 5 0 "o4win-default-off"

if [ -x ./build/voidr_t8_n8_sm_x2_capacity ]; then
  po=$(flock -x "$LOCK" $TIMEOUT ./build/voidr_t8_n8_sm_x2_capacity 96 80 72 check 1 8 0 config 7 1 center 2>&1); prc=$?
  echo "$po" >> "$RAW"
  if [ "$prc" != 0 ] && echo "$po" | grep -q '^CUDA '; then cap=0; else cap=1; fi
  meta "void-smem-capacity" "$cap" "T8/n8/SMEM/RTX2 (294912 B) refused at launch: rc=$prc $(echo "$po" | grep -m1 '^CUDA ')"
else
  meta "void-smem-capacity" 1 "VOID-R binary missing - run 'make voids'"
fi

run s_t2_n4_tm_ser "64 64 64" check 2 config 1 center TMA-CQ meta
run s_t2_n4_rg_ser "64 64 64" check 2 config 1 center TMA-CQ meta
SA="${RECEM_STACKA:-}"
if [ -n "$SA" ] && [ -x "$SA" ]; then
  sa_out=$(flock -x "$LOCK" $TIMEOUT "$SA" 2>&1); echo "$sa_out" >> "$RAW"
  sa_line=$(echo "$sa_out" | grep -F 'variant=stream nx=64 ny=64 nz=64 T=2 seed=1 set=default' | head -1)
  sa_tot=$(echo "$sa_out" | grep -E '^=== 3dpoisson 3D tests:' | tail -1)
  echo "  $sa_line" | tee -a "$OUT"; echo "  $sa_tot" | tee -a "$OUT"
  if echo "$sa_line" | grep -q '^\[PASS\]' && echo "$sa_tot" | grep -q -- '-> PASS'; then sv=0; else sv=1; fi
else
  echo "  cross-stack comparison SKIPPED (set RECEM_STACKA=<reference binary> to enable)" | tee -a "$OUT"; sv=0
fi
meta "stackA-crosscheck" "$sv" "shared 64x64x64 T=2 config iseed=1 green on BOTH stacks"

{ echo "clock sample AFTER gate:"
  nvidia-smi --query-gpu=index,uuid,clocks.sm,memory.used,utilization.gpu --format=csv,noheader
} >> "$CLOCKS" 2>&1

echo "=== 3dpoisson CORE TALLY: $cpass passed / $((cpass+cfail)) counted, $cfail failed, $mism path-mismatch, $tmo timeout, $kil killed ===" | tee -a "$OUT"
echo "=== 3dpoisson META TALLY: $mpass passed / $((mpass+mfail)) counted, $mfail failed ===" | tee -a "$OUT"
[ "$cfail" -eq 0 ] && [ "$mfail" -eq 0 ]
