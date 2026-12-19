#!/usr/bin/env bash
# Correctness tests of the 2dstar tree against the FP64 CPU reference.
# Usage: ./gate_correctness_full.sh [--no-build] [--quick]
set -u -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

export CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda \
                                     /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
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
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-64}
GATE_ORACLE=${GATE_ORACLE:-gpu}
case "$GATE_ORACLE" in gpu|cpu|both) ;; *) echo "GATE_ORACLE must be gpu|cpu|both"; exit 2 ;; esac

BUILD=build; OUT=results/gates; SUM="$OUT/SUMMARY.txt"
DOBUILD=1; QUICK=0; COMPILE_ONLY=0
for a in "$@"; do case "$a" in
  --no-build) DOBUILD=0 ;; --quick) QUICK=1 ;; --compile-only) COMPILE_ONLY=1 ;;
  *) echo "unknown flag $a"; exit 2 ;; esac; done
rm -rf "$OUT"; mkdir -p "$OUT"
NPASS=0; NFAIL=0; NSERR=0; FAILED=""; SERRS=""
say()  { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$SUM"; }
pass() { say "  PASS  $*"; NPASS=$((NPASS+1)); }
fail() { say "  FAIL  $*"; NFAIL=$((NFAIL+1)); FAILED="$FAILED
    $*"; }
serr() { say "  SCRIPT-ERROR  $*"; NSERR=$((NSERR+1)); SERRS="$SERRS
    $*"; }

B=$BUILD/p5_n4_x8y8
run() {
  O=$(flock -x "$LOCK" "$@" --oracle=$GATE_ORACLE 2>&1); RC=$?
}
expect_pass() {
  local lbl="$1"; shift
  if [ ! -x "$1" ]; then serr "$lbl: missing binary $1 - the case never ran"; return; fi
  run "$@"
  if [ $RC = 0 ] && printf '%s' "$O" | grep -qE 'VERDICT.*(PASS|OK)'; then pass "$lbl"
  else fail "$lbl (rc $RC): $(printf '%s' "$O" | tail -2 | tr '\n' ' ' | cut -c1-160)"; fi
}
expect_fail() {
  local lbl="$1"; shift
  if [ ! -x "$1" ]; then serr "$lbl: missing binary $1 - the case never ran"; return; fi
  run "$@"
  if [ $RC != 0 ] || printf '%s' "$O" | grep -qE 'VERDICT.*FAIL'; then pass "$lbl (control fired)"
  else fail "$lbl: THE CONTROL DID NOT FIRE - this gate case is not sensitive to what it poisons"; fi
}
fingerprint() {
  run "$@"; printf '%s' "$O" | grep -E '^correctness:' | head -1
}

say "===== stencils/2dstar - correctness battery   $(date -Iseconds) ====="
say "device $DEV | oracle $GATE_ORACLE | quick=$QUICK | compile-only=$COMPILE_ONLY"

say ""; say "--- A  build, spill law, object audit, refusal records ---"
if [ $DOBUILD = 1 ]; then
  if make -j"${MAKEJ:-8}" all > "$OUT/build.log" 2>&1; then pass "A1 build: every gated cell compiles"
  else fail "A1 build FAILED (see $OUT/build.log)"; fi
  make -j"${MAKEJ:-8}" voids > "$OUT/voids.log" 2>&1 || true
fi
if ./analyze_ptxas_bill.sh > "$OUT/ptxas_bill.txt" 2>&1; then
  pass "A2 spill law: 0 spill bytes on every gated cell - $(grep -E '^SUMMARY:' "$OUT/ptxas_bill.txt")"
else fail "A2 spill law: $(grep -E 'SPILL|VACUOUS' "$OUT/ptxas_bill.txt" | head -2 | tr '\n' ' ')"; fi
VOIDR_EXPECT=n1_x8y3_t6_rg_ser_o2_U_S252_L0_m2_f64_war_spill
if [ -x "$BUILD/voidr_$VOIDR_EXPECT" ] && grep -q "VOID-R $VOIDR_EXPECT" "$OUT/ptxas_bill.txt"; then
  pass "A2b void record: $(grep "VOID-R $VOIDR_EXPECT" "$OUT/ptxas_bill.txt" | head -1 | tr -s ' ')"
else
  fail "A2b void record: the fp64 REG T=6 VOID-R ($VOIDR_EXPECT) is missing - the cell the CQ WAR guard pushed off the gated surface is no longer built or no longer recorded"
fi
if ./gate_effective_sass.sh > "$OUT/audit.txt" 2>&1; then pass "A3 object audit: $(tail -1 "$OUT/audit.txt")"
else fail "A3 object audit: $(grep FAIL "$OUT/audit.txt" | head -2 | tr '\n' ' ' | cut -c1-160)"; fi
ls $BUILD/void_*.log >/dev/null 2>&1 || make -j"${MAKEJ:-8}" voids > "$OUT/voids.log" 2>&1 || true
nv=0; nvbad=0
for l in $BUILD/void_*.log; do
  [ -e "$l" ] || continue; nv=$((nv+1))
  grep -qE 'static assertion failed|#error' "$l" || { nvbad=$((nvbad+1)); say "        non-refusing probe: $(basename "$l" .log)"; }
done
if [ "$nv" -gt 0 ] && [ "$nvbad" = 0 ]; then
  pass "A5 refusal records: $nv of $nv probes refuse"
else fail "A5 refusal records: $nvbad of $nv probes did not refuse (a probe that no longer refuses records nothing)"; fi
if grep -q 'RECEM_ALLOW_TEST_CONTROL' "$BUILD/void_poison_unauthorized.log" 2>/dev/null; then
  pass "A6 poison authorization: an unauthorized poison define is a hard compile error"
else fail "A6 poison authorization guard did not fire"; fi

if [ $COMPILE_ONLY = 1 ]; then
  say ""; say "===== compile-only: classes B..G NOT run ====="
  say "battery: $NPASS pass, $NFAIL fail, $NSERR script-error"
  [ "$NFAIL" = 0 ] && [ "$NSERR" = 0 ]; exit $?
fi

say ""; say "--- B  size x T x seed x coefficient set, per carrier ---"
SIZES="4096x4096 4097x3070"
CSETS="asym config poisson rand"
[ $QUICK = 1 ] && { SIZES="1024x1024"; CSETS="asym"; }
for tb in "t2_rg_ser_o0_L0_m2:2" "t3_rg_ser_o0_L0_m2:3" "t5_rg_ser_o0_L0_m1:5" \
          "t2_sm_ser_o0_L0_m2:2" "t5_sm_ser_o0_L0_m1:5" \
          "t2_tm_ser_o0_L0_m2:2" "t5_tm_ser_o0_L0_m1:5"; do
  bin="${B}_${tb%%:*}"; T="${tb##*:}"
  for sz in $SIZES; do for cs in $CSETS; do for seed in 1 7; do
    expect_pass "B ${tb%%:*} $sz $cs seed$seed" "$bin" ${sz%x*} ${sz#*x} check 1 "$T" 0 "$cs" 7 "$seed"
  done; done; done
done

say ""; say "--- B-XL  measurement-scale double-run comparator (16384^2) ---"
if [ $QUICK = 1 ]; then
  say "  (QUICK tier: B-XL skipped - not a delivery pass; the class exists because 4096^2 cannot"
  say "   see a second-wave-only failure)"
else
  expect_pass "B-XL x4y4_t6_tm 16384^2 (defect-derived)" "$BUILD/p5_n4_x4y4_t6_tm_ser_o0_L0_m2" 16384 16384 check 1 6 0 asym 7 1
  expect_pass "B-XL x4y4_t8_rg_S512 16384^2 (defect-derived)" "$BUILD/p5_n4_x4y4_t8_rg_ser_o0_S512_L0_m2" 16384 16384 check 1 8 0 asym 7 1
  expect_pass "B-XL x8y8_t8_rg 16384^2" "$BUILD/p5_n4_x8y8_t8_rg_ser_o0_L0_m1" 16384 16384 check 1 8 0 asym 7 1
  expect_pass "B-XL x8y8_t8_sm 16384^2" "$BUILD/p5_n4_x8y8_t8_sm_ser_o0_L0_m1" 16384 16384 check 1 8 0 asym 7 1
  expect_pass "B-XL x8y8_t8_tm 16384^2" "$BUILD/p5_n4_x8y8_t8_tm_ser_o0_L0_m1" 16384 16384 check 1 8 0 asym 7 1
fi

say ""; say "--- B64  fp64: size x T x seed x coefficient set, per carrier (gate 1e-12) ---"
S64="4096x4096 4097x3070"; C64="asym config poisson"
[ $QUICK = 1 ] && { S64="1024x1024"; C64="asym"; }
for tb in "t2_rg_ser_o0_L0_m2_f64:2" "t3_rg_ser_o0_L0_m2_f64:3" \
          "t2_sm_ser_o0_L0_m2_f64:2" "t3_sm_ser_o0_L0_m2_f64:3"; do
  bin="${B}_${tb%%:*}"; T="${tb##*:}"
  for sz in $S64; do for cs in $C64; do
    expect_pass "B64 ${tb%%:*} $sz $cs" "$bin" ${sz%x*} ${sz#*x} check 1 "$T" 0 "$cs" 7 1
  done; done
done
say ""; say "--- B64r  fp64 reference ladder (best geometry; the REG rung is a VOID-R) ---"
for c in "n1_x8y3_t6_tm_ser_o2_U_D4_S252_L0_m2_f64:6" \
         "n1_x8y3_t8_tm_ser_o2_U_S252_L0_m2_f64:8" \
         "n1_x4y3_t12_tm_ser_o2_U_S252_L0_m2_f64:12" \
         "n1_x4y3_t16_tm_ser_o2_U_S252_L0_m2_f64:16"; do
  expect_pass "B64r ${c%%:*}" "$BUILD/p5_${c%%:*}" 4096 4096 check 1 "${c##*:}" 0 asym 7 1
done

say ""; say "--- C  single-impulse support cone (Manhattan) ---"
for m in impulse impulse_corner impulse_corner00 impulse_edge impulse_warp; do
  expect_pass "C $m T3" "${B}_t3_rg_ser_o0_L0_m2" 2048 2048 "$m" 1 3 0 asym
  [ $QUICK = 1 ] || expect_pass "C $m T5 tmem" "${B}_t5_tm_ser_o0_L0_m1" 2048 2048 "$m" 1 5 0 asym
done

say ""; say "--- D  loud-fail guards ---"
expect_fail "D T mismatch"      "${B}_t3_rg_ser_o0_L0_m2" 2048 2048 check 1 4 0 asym
expect_fail "D domain too small" "${B}_t3_rg_ser_o0_L0_m2" 8 8 check 1 3 0 asym
expect_fail "D unknown cset"    "${B}_t3_rg_ser_o0_L0_m2" 2048 2048 check 1 3 0 nosuchset

say ""; say "--- E  negative controls (each MUST fail) ---"
C3=${B}_t3_rg_ser_o0_L0_m2
C3R=${B}_t3_rg_ser_o0_W0_L0_m2
expect_fail "E RINGPOISON"     "${C3R}_RINGPOISON" 2048 2048 check 1 3 0 asym
expect_fail "E SEAMPOISON"     "${C3R}_SEAMPOISON" 2048 2048 check 1 3 0 asym
expect_fail "E BUFPOISON reg"  "${C3}_BUFPOISON"  2048 2048 check 1 3 0 asym
expect_fail "E BUFPOISON smem" "${B}_t3_sm_ser_o0_L0_m2_BUFPOISON" 2048 2048 check 1 3 0 asym
expect_fail "E BUFPOISON tmem" "${B}_t3_tm_ser_o0_L0_m2_BUFPOISON" 2048 2048 check 1 3 0 asym
expect_fail "E BUFPOISON tmem/BAT" "${B}_t3_tm_bat_o0_L0_m2_BUFPOISON" 2048 2048 check 1 3 0 asym
expect_fail "E PARKALIAS smem" "${B}_t3_sm_ser_o0_L0_m2_PARKALIAS" 2048 2048 check 1 3 0 asym
expect_fail "E OVLWIDE"        "${C3}_OVLWIDE" 2048 2048 check 1 3 0 asym

say ""; say "--- F  carrier swap must not change the answer (error-metric identity) ---"
for T in 2 5; do
  case $T in 2) suf=L0_m2 ;; *) suf=L0_m1 ;; esac
  d_rg=$(fingerprint "${B}_t${T}_rg_ser_o0_$suf" 2048 2048 check 1 $T 0 asym 7 1)
  d_sm=$(fingerprint "${B}_t${T}_sm_ser_o0_$suf" 2048 2048 check 1 $T 0 asym 7 1)
  d_tm=$(fingerprint "${B}_t${T}_tm_ser_o0_$suf" 2048 2048 check 1 $T 0 asym 7 1)
  if [ -z "$d_rg" ] || [ -z "$d_sm" ] || [ -z "$d_tm" ]; then
    serr "F T$T: a carrier printed no correctness line (rg='$d_rg' sm='$d_sm' tm='$d_tm') - comparison against nothing"
  elif [ "$d_rg" = "$d_sm" ] && [ "$d_rg" = "$d_tm" ]; then pass "F T$T: REG = SMEM = TMEM ($d_rg)"
  else fail "F T$T: carriers differ\n        rg=$d_rg\n        sm=$d_sm\n        tm=$d_tm"; fi
done
d_bad=$(fingerprint "${C3}_BUFPOISON" 2048 2048 check 1 3 0 asym 7 1)
d_ok=$(fingerprint "$C3" 2048 2048 check 1 3 0 asym 7 1)
if [ -z "$d_ok" ] || [ -z "$d_bad" ]; then
  serr "F comparator control: a fingerprint was empty (clean='$d_ok' poisoned='$d_bad') - the control never ran"
elif [ "$d_bad" != "$d_ok" ]; then pass "F comparator control: a poisoned cell breaks the invariance"
else fail "F comparator control did not break the invariance - class F cannot detect anything"; fi

say ""; say "--- G  one knob at a time, same answer as the base cell ---"
base=$(fingerprint "${B}_t2_rg_ser_o0_L0_m2" 2048 2048 check 1 2 0 asym 7 1)
for v in "PIPELINE_UNROLL=0:${B}_t2_rg_ser_o0_U_L0_m2" \
         "NWARP=8:${B/_n4_/_n8_}_t2_rg_ser_o0_L0_m1" \
         "WARP_HALO=0 (RING):${B}_t2_rg_ser_o0_W0_L0_m2"; do
  lbl="${v%%:*}"; bin="${v#*:}"
  [ -x "$bin" ] || { serr "G $lbl: no such binary '$bin' - the comparison never ran"; continue; }
  d=$(fingerprint "$bin" 2048 2048 check 1 2 0 asym 7 1)
  if   [ -z "$base" ]; then serr "G $lbl: the BASE cell printed no correctness line - nothing to compare against"
  elif [ -z "$d" ];    then serr "G $lbl: '$bin' printed no correctness line - comparison against nothing"
  elif [ "$d" = "$base" ]; then pass "G $lbl: identical"
  else fail "G $lbl: the answer moved\n        got  $d\n        base $base"; fi
done

say ""; say "===== battery: $NPASS pass, $NFAIL fail, $NSERR script-error ====="
[ "$NSERR" = 0 ] || { say "SCRIPT-ERRORS (the GATE is broken, not necessarily the kernel):$SERRS"; }
[ "$NFAIL" = 0 ] || say "FAILED:$FAILED"
[ "$NFAIL" = 0 ] && [ "$NSERR" = 0 ] || exit 1
say "OK"
