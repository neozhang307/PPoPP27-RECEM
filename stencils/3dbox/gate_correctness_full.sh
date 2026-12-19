#!/bin/bash
# Correctness tests of the 3dbox tree against the FP64 CPU reference.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=32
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
OUT=logs/gate_full.log; RAW=logs/gate_full_raw.log; : > "$OUT"; : > "$RAW"
echo "device CUDA_VISIBLE_DEVICES=$DEV (PCI_BUS_ID order)  lock=$LOCK" | tee -a "$OUT"
pass=0; fail=0; mism=0; serr=0; SERRS=""
K="20 17 21"; Z="68 61 264"; G="96 80 72"
run() {
  local bin=$1 sz=$2 mode=$3 T=$4 cset=$5 seed=$6 place=$7 expect=$8
  local o v e ap
  if [ ! -x "./build/$bin" ]; then
    serr=$((serr+1)); SERRS="$SERRS
    $bin: no such binary -- no live build rule, or the build never ran"
    printf '%-26s %-12s %-7s T=%s %-8s s=%-4s %-7s SCRIPT-ERROR: missing binary\n' \
      "$bin" "${sz// /x}" "$mode" "$T" "$cset" "$seed" "${place:--}" | tee -a "$OUT"
    return; fi
  o=$(flock -x "$LOCK" ./build/$bin $sz $mode 1 $T 0 $cset 7 $seed $place 2>&1)
  v=$(echo "$o" | grep -oE 'VERDICT: [A-Z]+' | awk '{print $2}'); [ -z "$v" ] && v=ERROR
  e=$(echo "$o" | grep -oE 'max_rel_err=[0-9.e+-]+' | cut -d= -f2)
  ap=$(echo "$o" | grep -oE 'PATH=[A-Z-]+' | head -1 | cut -d= -f2)
  local tag=OK; if [ "$ap" != "$expect" ]; then tag="PATH-MISMATCH"; mism=$((mism+1)); v=FAIL; fi
  printf '%-26s %-12s %-7s T=%s %-8s s=%-4s %-7s EXPECT=%-8s ACTUAL=%-8s %s relerr=%-10s %s\n' \
    "$bin" "${sz// /x}" "$mode" "$T" "$cset" "$seed" "${place:--}" "$expect" "$ap" "$tag" "$e" "$v" | tee -a "$OUT"
  echo "$o" >> "$RAW"
  if [ "$v" = PASS ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "$o" > "logs/FAIL_${bin}_${sz// /_}_${mode}_${cset}_${seed}.log"; fi }
tol() { local bin=$1 T=$2 exp=$3; shift 3
  local imp; for sz in "$@"; do imp="$sz"; done
  for sz in "$@"; do for cs in config rand poisson; do for sd in 1 17 313; do run "$bin" "$sz" check "$T" "$cs" "$sd" center "$exp"; done; done; done
  for pl in center quarter; do run "$bin" "$imp" impulse "$T" config 1 "$pl" "$exp"; done
  run "$bin" "0 0 0" ewcheck "$T" config 1 center "$exp" ; }
for b in rg sm tm; do for sc in ser bat; do tol s_t2_n4_${b}_${sc} 2 TMA-CQ "$K" "$Z" "$G"; done; done
tol s_t2_n4_rg_ser_M0 2 TMA-CQ "$K" "$Z" "$G"
for b in rg sm tm; do tol s_t2_n8_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol s_t5_n4_${b}_ser 5 TMA-CQ "$K" "$Z" "$G"; done
for b in rg tm; do tol s_t8_n8_${b}_ser 8 TMA-CQ "$K" "$Z" "$G"; done
for b in rg sm tm; do tol s_r2_t2_n8_${b}_ser 2 TMA-CQ "$K" "$Z" "$G"; done
for b in rg sm tm; do for sz in "$K" "$Z" "$G"; do for cs in config rand poisson; do
  run s_f64_t2_n4_${b}_ser "$sz" check 2 "$cs" 1 center TMA-CQ; done; done; done
for b in rg sm tm; do run s_t2_n4_${b}_bat "68 61 37" check 2 config 1 center TMA-CQ; done
spot() { local bin=$1 T=$2 exp=$3
  for cs in config rand poisson; do run "$bin" "$G" check "$T" "$cs" 1 center "$exp"; done
  run "$bin" "$G" impulse "$T" config 1 quarter "$exp"; }
spot s_t5_n4_sm_ser 5 TMA-CQ
for b in rg sm tm; do spot s_t5_n4_${b}_bat 5 TMA-CQ; done
for b in rg tm; do spot s_t8_n8_${b}_bat 8 TMA-CQ; done
spot s_t8_n8_sm_ser_x1 8 TMA-CQ
spot s_t8_n8_sm_bat_x1 8 TMA-CQ
for b in rg sm tm; do spot s_t2_n12_${b}_ser 2 TMA-CQ; done
for b in rg sm tm; do spot s_t2_n16_${b}_ser 2 TMA-CQ; done
for b in rg sm tm; do run s_t5_n4_${b}_bat "68 61 37" check 5 config 1 center TMA-CQ; done
for b in rg tm; do run s_t8_n8_${b}_bat "68 61 37" check 8 config 1 center TMA-CQ; done

for b in p4_t2_n16_rg_ser p4_t2_n12_rg_ser p4_t2_n8_rg_ser p4_t2_n4_rg_ser; do
  tol $b 2 TMA-CQ "$K" "$Z" "$G"; done
tol p4_t2_n16_tm_ser 2 TMA-CQ "$K" "$Z" "$G"
tol p4_t2_n8_tm_ser  2 TMA-CQ "$K" "$Z" "$G"
tol p4_t2_n12_tm_ser 2 TMA-CQ "$K" "$Z" "$G"
tol p4_t2_n4_sm_ser  2 TMA-CQ "$K" "$Z" "$G"
tol p4_t2_n4_rg_bat  2 TMA-CQ "$K" "$Z" "$G"
run p4_t2_n4_rg_bat "68 61 37" check 2 config 1 center TMA-CQ
tol p4_t5_n4_rg_ser  5 TMA-CQ "$K" "$Z" "$G"

Z154="68 61 320"
Z244="68 61 500"
Z488="68 61 984"
tol p4z100_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z"    "$G"
tol p4z102_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z"    "$G"
tol p4z122_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z"    "$G"
tol p4z154_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z154" "$G"
tol p4z244_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z244" "$G"
tol p4z488_t2_n8_rg_ser  2 TMA-CQ "$K" "$Z488" "$G"
tol p4z096_t2_n16_rg_ser 2 TMA-CQ "$K" "$Z"    "$G"
tol p4z125_t2_n12_rg_ser 2 TMA-CQ "$K" "$Z"    "$G"

Z340="68 61 340"
Z460="68 61 460"
Z480="68 61 480"
Z500="68 61 500"
Z992="68 61 992"
tol p4z162_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z340" "$G"
tol p4z163_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z340" "$G"
tol p4z222_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z460" "$G"
tol p4z225_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z460" "$G"
tol p4z226_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z460" "$G"
tol p4z227_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z460" "$G"
tol p4z230_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z480" "$G"
tol p4z233_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z480" "$G"
tol p4z236_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z480" "$G"
tol p4z243_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z500" "$G"
tol p4z246_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z500" "$G"
tol p4z486_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z992" "$G"
tol p4z492_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z992" "$G"

tol stk5_p4z226_bar2_nowait_guard_t2_n8_rg_ser 2 TMA-CQ "$K" "$Z460" "$G"

run s_t2_n12_sm_ser "1024 1024 492" check 2 rand 1 center TMA-CQ
run s_t2_n4_rg_ser  "1024 1024 492" check 2 rand 1 center TMA-CQ

echo "=== 3dbox full correctness battery TALLY: $pass passed / $((pass+fail)) total, $fail failed, $mism path-mismatch, $serr script-error ===" | tee -a "$OUT"
[ "$serr" = 0 ] || echo "SCRIPT-ERRORS (the GATE is broken, not necessarily the kernel):$SERRS" | tee -a "$OUT"
[ "$fail" = 0 ] && [ "$serr" = 0 ] || exit 1
echo "OK" | tee -a "$OUT"
