#!/bin/bash
# The cases of gate_correctness_full.sh, run either one process per case or one process
# per configuration.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=32

XPORT=${1:-batch}
case "$XPORT" in perproc|batch) ;; *) echo "usage: $0 {perproc|batch} [tag]"; exit 2;; esac
TAG=${2:-$XPORT}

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
OUT=logs/gatebatch_${TAG}.log; RAW=logs/gatebatch_${TAG}_raw.log
AUDIT=logs/gatebatch_${TAG}_audit.log; CLOCKS=logs/gatebatch_${TAG}_clocks.log
TRANS=logs/gatebatch_${TAG}_transport.log
SPL=logs/.batchsplit_${TAG}
: > "$OUT"; : > "$RAW"; : > "$AUDIT"; : > "$CLOCKS"; : > "$TRANS"
rm -rf "$SPL"; mkdir -p "$SPL"
rm -f logs/BFAIL_${TAG}_*.log
cpass=0; cfail=0; mpass=0; mfail=0; mism=0; tmo=0; kil=0; desync=0; babort=0
WALL0=$SECONDS

CASE_TIMEOUT=${CASE_TIMEOUT:-240}
TIMEOUT="timeout --kill-after=15 ${CASE_TIMEOUT}"

probe() {
  { echo "--- $1 ($(date +%H:%M:%S)) ---"
    nvidia-smi --query-gpu=index,uuid,clocks.sm,memory.used,utilization.gpu --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    echo "loadavg: $(cut -d' ' -f1-3 /proc/loadavg)"
  } >> "$CLOCKS" 2>&1 ; }

{ echo "transport=$XPORT tag=$TAG  CUDA_VISIBLE_DEVICES=$DEV  lock=$LOCK"
  echo "CASE_TIMEOUT=$CASE_TIMEOUT"; } >> "$CLOCKS"
probe "gate start"

meta() {
  if [ "$2" = 0 ]; then printf '%-24s %-64s PASS\n' "$1" "$3" | tee -a "$OUT"; mpass=$((mpass+1))
  else                  printf '%-24s %-64s *** FAIL\n' "$1" "$3" | tee -a "$OUT"; mfail=$((mfail+1)); fi }

judge() {
  local bin=$1 szd=$2 mode=$3 T=$4 cset=$5 seed=$6 place=$7 expect=$8 which=$9 o=${10} rc=${11}
  local v e ap tag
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
    "$bin" "$szd" "$mode" "$T" "$cset" "$seed" "$place" "$expect" "$ap" "$tag" "$e" "$v" | tee -a "$OUT"
  echo "$o" >> "$RAW"
  if [ "$v" = PASS ]; then
    if [ "$which" = core ]; then cpass=$((cpass+1)); else mpass=$((mpass+1)); fi
  else
    if [ "$which" = core ]; then cfail=$((cfail+1)); else mfail=$((mfail+1)); fi
    echo "$o" > "logs/BFAIL_${TAG}_${bin}_${szd//x/_}_${mode}_${cset}_${seed}_${place}.log"
  fi }

judge_reach() {
  local bin=$1 cset=$2 want=$3 label=$4 o=$5 rc=$6
  echo "$o" >> "$RAW"
  local m; m=$(echo "$o" | grep -oE 'reach-mode: [A-Z]+' | awk '{print $2}'); [ -z "$m" ] && m=ABSENT
  if [ "$m" = "$want" ] && echo "$o" | grep -q 'VERDICT: PASS'; then
    meta "$label" 0 "cset=$cset -> reach-mode: $m (want $want), VERDICT PASS"
  else
    meta "$label" 1 "cset=$cset -> reach-mode: $m (want $want), $(echo "$o" | grep -oE 'VERDICT: [A-Z]+' | head -1)"
  fi }

Q_BIN=""; Q_N=0
declare -a Q_LINE Q_JUDGE

queue() {
  local bin=$1 cl=$2; shift 2
  if [ "$XPORT" = perproc ]; then
    local o rc
    o=$(flock -x "$LOCK" $TIMEOUT ./build/"$bin" $cl 2>&1); rc=$?
    "$@" "$o" "$rc"
  else
    if [ -n "$Q_BIN" ] && [ "$Q_BIN" != "$bin" ]; then flush_batch; fi
    Q_BIN=$bin; Q_LINE[$Q_N]="$cl"; Q_JUDGE[$Q_N]="$*"; Q_N=$((Q_N+1))
  fi }

fallback_one() {
  local i=$1 o rc
  o=$(flock -x "$LOCK" $TIMEOUT ./build/"$Q_BIN" ${Q_LINE[$i]} 2>&1); rc=$?
  ${Q_JUDGE[$i]} "$o" "$rc" ; }

flush_batch() {
  if [ "$Q_N" = 0 ]; then Q_BIN=""; return 0; fi
  local cf="$SPL/${Q_BIN}.cases" of="$SPL/${Q_BIN}.out" idx="$SPL/${Q_BIN}.idx" d="$SPL/${Q_BIN}"
  local i bt brc n_rep
  rm -rf "$d"; mkdir -p "$d"; : > "$cf"; : > "$idx"
  for ((i = 0; i < Q_N; i++)); do echo "${Q_LINE[$i]}" >> "$cf"; done
  bt=${BATCH_TIMEOUT:-$((CASE_TIMEOUT + 6 * Q_N))}
  probe "batch start $Q_BIN ($Q_N cases)"
  flock -x "$LOCK" timeout --kill-after=30 "$bt" ./build/"$Q_BIN" batch "$cf" > "$of" 2>&1; brc=$?
  probe "batch end   $Q_BIN (rc=$brc)"
  awk -v d="$d" -v idxf="$idx" '
    /^##TBS-BATCH-BEGIN /{ i=$2; out=d "/case_" i ".out"; a="";
                           for (k = 3; k <= NF; k++) a = a (k > 3 ? " " : "") $k;
                           args[i]=a; printf "" > out; f=1; next }
    /^##TBS-BATCH-END /  { i=$2; rc=$3; sub(/^rc=/, "", rc);
                           print i "\t" rc "\t" args[i] >> idxf; close(out); f=0; next }
    f                    { print > out }' "$of"
  if ! grep -q "^##TBS-BATCH-DONE n=$Q_N " "$of"; then
    babort=$((babort+1))
    echo "*** BATCH ABORTED: $Q_BIN rc=$brc - no '##TBS-BATCH-DONE n=$Q_N' line; unreported cases" \
         "are re-run per-process below (see $of)" | tee -a "$OUT"
    echo "*** BATCH ABORTED: $Q_BIN rc=$brc (batch stdout tail follows)" >> "$TRANS"
    tail -20 "$of" >> "$TRANS"
  fi
  n_rep=0
  for ((i = 0; i < Q_N; i++)); do
    local k rc rep cofile o
    k=$((i + 1)); cofile="$d/case_$k.out"
    rc=$(awk -F'\t' -v k="$k" '$1 == k {print $2; exit}' "$idx")
    rep=$(awk -F'\t' -v k="$k" '$1 == k {print $3; exit}' "$idx")
    if [ -z "$rc" ] || [ ! -f "$cofile" ]; then
      echo "  [fallback] $Q_BIN case $k not reported by the batch -> per-process re-run" >> "$TRANS"
      fallback_one "$i"; continue
    fi
    if [ "$rep" != "${Q_LINE[$i]}" ]; then
      desync=$((desync+1))
      echo "*** BATCH DESYNC: $Q_BIN case $k reported tuple '$rep' but '${Q_LINE[$i]}' was queued" \
           "- judged by a per-process re-run instead" | tee -a "$OUT"
      fallback_one "$i"; continue
    fi
    n_rep=$((n_rep+1))
    o=$(cat "$cofile")
    ${Q_JUDGE[$i]} "$o" "$rc"
  done
  echo "  [batch] $Q_BIN: $Q_N queued, $n_rep judged from the batch, $((Q_N - n_rep)) re-run," \
       "batch rc=$brc" >> "$TRANS"
  Q_N=0; Q_BIN=""; }

if [ "${RECEM_PRECOND:-1}" = 1 ]; then
  echo "=== preconditions: make voids / audit / exitaudit / configtie ===" | tee -a "$OUT"
  if make voids audit exitaudit >> "$AUDIT" 2>&1; then pc=0; else pc=1; cat "$AUDIT"; fi
  meta "precond-voids-audit" "$pc" "VOID-A/COMPILE-ONLY/VOID-R + SASS audit + exit audit"
  if make configtie >> "$AUDIT" 2>&1; then tc=0; else tc=1; fi
  meta "precond-configtie" "$tc" "19 offsets + 19 config + 19 classic coefficients vs config.h"
  if [ "$pc" != 0 ] || [ "$tc" != 0 ]; then
    echo "=== PRECONDITION FAILED - refusing to run the matrix (see $AUDIT) ===" | tee -a "$OUT"
    exit 1
  fi
else
  echo "=== preconditions SKIPPED (RECEM_PRECOND=0) - NOT A GATE RUN ===" | tee -a "$OUT"
fi

K="20 17 21"; Z="68 61 264"; G="96 80 72"

case_add() {
  local bin=$1 sz=$2 mode=$3 T=$4 cset=$5 seed=$6 place=$7 expect=$8 which=$9
  queue "$bin" "$sz $mode 1 $T 0 $cset 7 $seed $place" \
        judge "$bin" "${sz// /x}" "$mode" "$T" "$cset" "$seed" "$place" "$expect" "$which" ; }

tol() { local bin=$1 T=$2 exp=$3; shift 3
  local imp sz cs sd pl; for sz in "$@"; do imp="$sz"; done
  for sz in "$@"; do for cs in config rand poisson; do for sd in 1 17 313; do
    case_add "$bin" "$sz" check "$T" "$cs" "$sd" center "$exp" core; done; done; done
  for sz in "$@"; do for sd in 1 17 313; do
    case_add "$bin" "$sz" check "$T" classic "$sd" center "$exp" core; done; done
  for pl in center quarter; do case_add "$bin" "$imp" impulse "$T" config 1 "$pl" "$exp" core; done
  for pl in center quarter; do case_add "$bin" "$imp" impulse "$T" classic 1 "$pl" "$exp" core; done
  case_add "$bin" "0 0 0" ewcheck "$T" config 1 center "$exp" core ; }

ROWS=${ROWS:-"s_t2_n4_tm_ser:2:TMA-CQ s_t2_n4_rg_ser:2:TMA-CQ s_t5_n4_tm_ser:5:TMA-CQ s_t8_n8_tm_ser:8:TMA-CQ"}
NROW=$(echo "$ROWS" | wc -w)
echo "=== CORE matrix [$XPORT]: $NROW rows x 41 cases = $((NROW * 41)) ===" | tee -a "$OUT"
for r in $ROWS; do
  IFS=: read -r rb rt re <<< "$r"
  tol "$rb" "$rt" "$re" "$K" "$Z" "$G"
  [ "$XPORT" = batch ] && flush_batch
done

echo "=== META assertions ===" | tee -a "$OUT"
for p in config:STRONG asym:STRONG classic:RELAXED; do
  IFS=: read -r pc pw <<< "$p"
  queue s_t2_n4_tm_ser "96 80 72 impulse 1 2 0 $pc 7 1 center" \
        judge_reach s_t2_n4_tm_ser "$pc" "$pw" "reach-$pc"
done

[ "$XPORT" = batch ] && flush_batch
probe "gate end"

WALL=$((SECONDS - WALL0))
echo "=== [$XPORT] CORE TALLY: $cpass passed / $((cpass+cfail)) counted, $cfail failed, $mism path-mismatch, $tmo timeout, $kil killed ===" | tee -a "$OUT"
echo "=== [$XPORT] META TALLY: $mpass passed / $((mpass+mfail)) counted, $mfail failed ===" | tee -a "$OUT"
echo "=== [$XPORT] TRANSPORT: $babort aborted batch(es), $desync desync(s) ===" | tee -a "$OUT"
echo "=== [$XPORT] WALL: ${WALL} s ===" | tee -a "$OUT"
[ "$cfail" -eq 0 ] && [ "$mfail" -eq 0 ] && [ "$babort" -eq 0 ] && [ "$desync" -eq 0 ]
