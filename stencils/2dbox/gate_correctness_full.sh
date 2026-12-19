#!/usr/bin/env bash
# Correctness tests of the 2dbox tree against the FP64 CPU reference.
set -u -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

export CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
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
GATE_ORACLE=${GATE_ORACLE:-gpu}
case "$GATE_ORACLE" in
  gpu|cpu|both) ;;
  *) echo "GATE_ORACLE must be gpu | cpu | both (got '$GATE_ORACLE')"; exit 2 ;;
esac

BUILD=build
OUT=results/gates
SUM="$OUT/SUMMARY.txt"
DOBUILD=1
QUICK=0
for a in "$@"; do
  case "$a" in
    --no-build) DOBUILD=0 ;;
    --quick)    QUICK=1 ;;
    *) echo "unknown flag $a"; exit 2 ;;
  esac
done

rm -rf "$OUT"; mkdir -p "$OUT"
NPASS=0; NFAIL=0; NFLAG=0
FAILED_LIST=""

say() { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$SUM"; }

B_T2=$BUILD/p9_n4_x8y8_t2_rg_ser_o0_L0_m2
B_T3=$BUILD/p9_n4_x8y8_t3_rg_ser_o0_L0_m2
B_T5=$BUILD/p9_n4_x8y8_t5_rg_ser_o0_L0_m1
B_T8=$BUILD/p9_n4_x8y8_t8_rg_ser_o0_L0_m1
bin_for_T() { case "$1" in 2) echo "$B_T2";; 3) echo "$B_T3";; 5) echo "$B_T5";; 8) echo "$B_T8";; *) echo "";; esac; }
C3=$BUILD/p9_n4_x8y8_t3_rg_ser_o0_L0_m2
B_RINGP=${C3}_RINGPOISON
B_SEAMP=${C3}_SEAMPOISON
B_BUFP=${C3}_BUFPOISON
B_RAMPS=${C3}_RAMPSTAR
B_ORGS=${C3}_ORIGINSTAR
B_SFRK=${C3}_STARFORK
B_CQP=${C3}_CQPOISON
O4_T2=$BUILD/p9_n4_x8y8_t2_rg_ser_o4_L0_m2
O4_T3=$BUILD/p9_n4_x8y8_t3_rg_ser_o4_L0_m2
O4_T5=$BUILD/p9_n4_x8y8_t5_rg_ser_o4_L0_m1
O4_T8=$BUILD/p9_n4_x8y8_t8_rg_ser_o4_L0_m1
bin4_for_T() { case "$1" in 2) echo "$O4_T2";; 3) echo "$O4_T3";; 5) echo "$O4_T5";; 8) echo "$O4_T8";; *) echo "";; esac; }
O4C3=$O4_T3

run_case() {
  local cls="$1" name="$2" expect="$3" minkx="$4" minky="$5" bin="$6"; shift 6
  local lg="$OUT/${cls}_${name}.log"
  local nx="$1" ny="$2"
  set -- "$@" "--oracle=$GATE_ORACLE"
  if [ ! -x "$bin" ]; then
    say "  [FAIL] $cls/$name : binary $bin missing"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST $cls/$name"; return
  fi
  { echo "# cmd: $bin $*"; echo "# dev: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; } > "$lg"
  "$bin" "$@" >> "$lg" 2>&1
  local rc=$?
  local verdict; verdict=$(grep -oE 'VERDICT: (PASS|FAIL)' "$lg" | tail -1)
  local ok=0 why=""

  case "$expect" in
    pass)   [ "$rc" = "0" ] && [ "$verdict" = "VERDICT: PASS" ] && ok=1 || why="rc=$rc verdict='${verdict:-none}'" ;;
    fail)   [ "$rc" = "1" ] && [ "$verdict" = "VERDICT: FAIL" ] && ok=1 || why="negative control not caught: rc=$rc verdict='${verdict:-none}'" ;;
    cfgerr) if [ "$rc" = "3" ] && grep -q 'CONFIG ERROR' "$lg" && ! grep -q 'VERDICT: PASS' "$lg"; then ok=1;
            else why="rc=$rc (want 3 + 'CONFIG ERROR' + no PASS)"; fi ;;
    argerr) if [ "$rc" = "2" ] && ! grep -q 'VERDICT: PASS' "$lg"; then ok=1; else why="rc=$rc (want 2, no PASS)"; fi ;;
  esac

  local note=""
  if [ "$ok" = "1" ] && { [ "$minkx" != "0" ] || [ "$minky" != "0" ]; }; then
    local SX YSEG TT RADV kx ky
    SX=$(grep -oE 'SX=[0-9]+' "$lg" | head -1 | cut -d= -f2)
    YSEG=$(grep -oE 'YSEG=[0-9]+' "$lg" | head -1 | cut -d= -f2)
    TT=$(grep -oE 'mode=[a-z_0-9]+ T=[0-9]+' "$lg" | head -1 | grep -oE 'T=[0-9]+' | cut -d= -f2)
    RADV=$(grep -oE 'RAD=[0-9]+' "$lg" | head -1 | cut -d= -f2)
    local dom; dom=$(grep -oE '=== tbs2d [a-z0-9]+ : [0-9]+x[0-9]+' "$lg" | head -1 | awk '{print $5}')
    if [ -n "$dom" ]; then nx=${dom%x*}; ny=${dom#*x}; fi
    if [ -n "$SX" ] && [ -n "$YSEG" ] && [ -n "$TT" ] && [ -n "$RADV" ]; then
      local er=$((RADV*TT))
      kx=$(( (nx - 2*er + SX - 1) / SX ))
      ky=$(( (ny - 2*er + YSEG - 1) / YSEG ))
      note="kx=$kx ky=$ky"
      if [ "$minkx" != "0" ] && [ "$kx" -lt "$minkx" ]; then ok=0; why="VACUOUS: kx=$kx < required $minkx"; fi
      if [ "$minky" != "0" ] && [ "$ky" -lt "$minky" ]; then ok=0; why="VACUOUS: ky=$ky < required $minky"; fi
    else
      ok=0; why="could not parse strides for the non-vacuity assertion"
    fi
  fi

  local rel; rel=$(grep -oE 'max_rel_err=[0-9.e+-]+' "$lg" | head -1 | cut -d= -f2)
  local flag=""
  if [ "$expect" = "pass" ] && grep -q 'GATE-MARGIN FLAG' "$lg"; then
    flag=" *** GATE-MARGIN FLAG"; NFLAG=$((NFLAG+1)); fi

  if [ "$ok" = "1" ]; then
    NPASS=$((NPASS+1)); say "  [ ok ] $cls/$name ${rel:+rel=$rel }$note$flag"
  else
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST $cls/$name"
    say "  [FAIL] $cls/$name : $why  (log $lg)"
  fi
}

say "=============================================================================="
say " stencils/2dbox - GATE BATTERY (box rad1 row-scatter, all carriers, o0+o4)  $(date -Iseconds)"
say " device CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  (PCI_BUS_ID order)"
say " host  $(hostname)   OMP_NUM_THREADS=$OMP_NUM_THREADS   quick=$QUICK   oracle=$GATE_ORACLE"
say " CORRECTNESS-ONLY run: this script produces NO performance number."
say "=============================================================================="
nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm --format=csv,noheader >> "$SUM" 2>&1 || true

say ""
say "--- A. build + ptxas SPILL AUDIT + object-code audit (0 spills required per gated cell) ---"
if [ "$DOBUILD" = "1" ]; then
  make ${MAKEJ:--j8} all > "$OUT/A_build.log" 2>&1
  if [ $? -ne 0 ]; then say "  [FAIL] A/build : make all failed (see $OUT/A_build.log)";
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/build"; else say "  [ ok ] A/build : make all"; NPASS=$((NPASS+1)); fi
  make ${MAKEJ:--j8} rtvoid > "$OUT/A_build_rtvoid.log" 2>&1
  if [ $? -ne 0 ]; then say "  [FAIL] A/build-rtvoid : make rtvoid failed (see $OUT/A_build_rtvoid.log)";
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/build-rtvoid"; else say "  [ ok ] A/build-rtvoid : make rtvoid (the named VOID-S runtime-refusal cell)"; NPASS=$((NPASS+1)); fi
  make ${MAKEJ:--j8} perf > "$OUT/A_build_perf.log" 2>&1
  if [ $? -ne 0 ]; then say "  [FAIL] A/build-perf : make perf failed (see $OUT/A_build_perf.log)";
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/build-perf"; else say "  [ ok ] A/build-perf : make perf (timed rows, $(make -s perf-list | wc -l) targets)"; NPASS=$((NPASS+1)); fi
else
  say "  (build skipped: --no-build)"
fi
SPILLBAD=0; NSURF=0; REGMISS=0; NORPH=0; ORPHANS=""
KNOWN_F="$OUT/A_known_targets.txt"; HAVE_F="$OUT/A_have_logs.txt"; ORPH_F="$OUT/A_orphan_logs.txt"
{ make -s all-list; make -s perf-list; make -s rtvoid-list; } 2>/dev/null \
  | grep -v '^[[:space:]]*$' | sort -u > "$KNOWN_F"
ls $BUILD/ptxas_*.log 2>/dev/null | sed 's|.*/ptxas_||; s|\.log$||' | sort -u > "$HAVE_F"
NKNOWN=$(grep -c '' "$KNOWN_F"); NHAVE=$(grep -c '' "$HAVE_F")
if [ "$NKNOWN" -lt 50 ]; then
  echo "GUARD-BROKEN: declared-target list has only $NKNOWN entries - the Makefile list targets did not run; orphan verdict SUPPRESSED" >&2
  : > "$ORPH_F"; ORPH_BROKEN=1
else
  comm -23 "$HAVE_F" "$KNOWN_F" > "$ORPH_F"; ORPH_BROKEN=0
fi
NORPH=$(grep -c '' "$ORPH_F"); ORPHANS=$(tr '\n' ' ' < "$ORPH_F")
{
  printf "%-56s %-14s %s\n" TARGET REGS SPILL
  for f in $BUILD/ptxas_*.log; do
    t=$(basename "$f" .log); t=${t#ptxas_}
    if [ -s "$ORPH_F" ] && grep -qxF -- "$t" "$ORPH_F"; then
      printf "%-56s %s\n" "$t" "*** ORPHAN ptxas log (no such target in all/perf) - NOT bound"
      continue
    fi
    r=$(grep -oE 'Used [0-9]+ registers' "$f" | tail -1)
    s=$(grep -oE '[0-9]+ bytes spill stores' "$f" | tail -1)
    st=$(grep -oE '[0-9]+ bytes stack frame' "$f" | tail -1)
    case "$t" in
      *POISON*|*RAMPSTAR*|*ORIGINSTAR*|*STARFORK*|*PARKALIAS*)
                tag="  [TEST-ONLY control, never a measured row]"; bind=0 ;;
      *)        tag=""; bind=1; NSURF=$((NSURF+1)) ;;
    esac
    printf "%-56s %-14s %s / %s%s\n" "$t" "${r:-?}" "${st:-?}" "${s:-?}" "$tag"
    if [ -z "$r" ]; then
      echo "REGMISS-ROW $t (scoped ptxas log has no recem_stencil register line)"; REGMISS=$((REGMISS+1))
    fi
    case "$st" in ""|"0 bytes stack frame") ;; *)
      echo "SPILL-ROW $t $st"
      [ "$bind" = "1" ] && SPILLBAD=$((SPILLBAD+1)) ;;
    esac
  done
  echo "SCOPE: binding targets=$NSURF (gated p9_ + timed b9_; no VOID-R exemption class in this tree) ; orphan logs=$NORPH"
  echo "ORPHAN-SET: declared targets=$NKNOWN ; ptxas logs=$NHAVE ; set difference (logs \\ declared)=$NORPH"
} > "$OUT/A_spill_audit.txt"
cat "$OUT/A_spill_audit.txt" >> "$SUM"
if [ "$SPILLBAD" = "0" ]; then say "  [ ok ] A/spills : 0 spills on every binding target ($NSURF: gated surface + timed rows)"; NPASS=$((NPASS+1));
else say "  [FAIL] A/spills : $SPILLBAD target(s) spill"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/spills"; fi
if [ "$NORPH" = "0" ]; then say "  [ ok ] A/no-orphan-artifacts : every ptxas log in build/ belongs to a target the Makefile still declares (no stale artifact is being bound)"; NPASS=$((NPASS+1));
else say "  [FAIL] A/no-orphan-artifacts : $NORPH orphan ptxas log(s) -$ORPHANS ; a renamed/deleted target left artifacts behind (run make clean)"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/no-orphan-artifacts"; fi
if [ "$REGMISS" = "0" ]; then say "  [ ok ] A/ptxas-scope : every ptxas log carries a recem_stencil register line (scope is not vacuous)"; NPASS=$((NPASS+1));
else say "  [FAIL] A/ptxas-scope : $REGMISS log(s) lost their register line - the recem_stencil scope filter is wrong"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/ptxas-scope"; fi
if ./gate_effective_sass.sh $(make -s all-list) $(make -s perf-list) > "$OUT/A_object_audit.txt" 2>&1; then
  say "  [ ok ] A/object-audit : $(grep '^AUDIT SUMMARY' "$OUT/A_object_audit.txt")"; NPASS=$((NPASS+1));
else
  say "  [FAIL] A/object-audit : see $OUT/A_object_audit.txt"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/object-audit"; fi
cat "$OUT/A_object_audit.txt" >> "$SUM"
if [ -x "$BUILD/p9_n4_x8y8_t2_rg_ser_o0_L0_m1_f64" ]; then say "  [ ok ] A/f64-compile-only : binary present (not gated)"; NPASS=$((NPASS+1));
else say "  [FAIL] A/f64-compile-only : missing"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/f64"; fi
if [ "$DOBUILD" = "1" ]; then
  for k in RECEM_RING_POISON RECEM_SEAM_POISON RECEM_BUF_POISON RECEM_PARK_ALIAS RECEM_RAMP_STAR RECEM_CQ_POISON RECEM_ORIGIN_STAR; do
    kbuf=2; [ "$k" = "RECEM_PARK_ALIAS" ] && kbuf=1
    "$CUDA_HOME"/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -Xcompiler -fopenmp \
      -gencode arch=compute_103a,code=sm_103a -DRECEM_F64=0 -DRECEM_RAD=1 -DRECEM_RTX=8 -DRECEM_RTY=8 \
      -DRECEM_T=2 -DRECEM_NWARP=4 -DRECEM_BUF=$kbuf -DRECEM_SCHED=0 -DRECEM_OPFORM=0 \
      -DRECEM_MINCTA=2 -D${k}=1 main.cu -o /dev/null -lcuda -lgomp \
      > "$OUT/A_auth_$k.txt" 2>&1
    if [ $? -ne 0 ] && grep -q "TEST-ONLY negative controls" "$OUT/A_auth_$k.txt"; then
      say "  [ ok ] A/authorization/$k : an unauthorized -D$k=1 build is REFUSED"; NPASS=$((NPASS+1));
    else
      say "  [FAIL] A/authorization/$k : an unauthorized control build COMPILED"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/auth-$k"; fi
  done
  make voids > "$OUT/A_voids.txt" 2>&1
  for v in sched_reserved ful_rolltier parkalias_on_reg rolltier_on_reg \
           tmem_headroom_n8_t9 tmem_capacity_n16_t16 \
           opform_reserved opform_o4_f64 opform_o4_oddrtx; do
    if grep -q 'static assertion failed' "$BUILD/void_$v.log" 2>/dev/null; then
      say "  [ ok ] A/refusal/$v : compile-REFUSED as designed ($(grep -oE 'static assertion failed with \"[^.]*\.' "$BUILD/void_$v.log" | head -1 | cut -c37-96))"; NPASS=$((NPASS+1));
    else
      say "  [FAIL] A/refusal/$v : the cell COMPILED - a wrong schedule/op-form could ship"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST A/refusal-$v"; fi
  done
fi

say ""
say "--- B. size x T x input-seed x coefficient-set matrix (fp32 vs fp64 box oracle, valid region) ---"
TSET="2 3 5 8"
ISEEDS="12345 777"
if [ "$QUICK" = "1" ]; then ISEEDS="12345"; TSET="2 3"; fi
for T in $TSET; do
  BIN=$(bin_for_T $T); ER=$T
  KN=$((4*T+1)); KNY=$KN; [ $KNY -lt 13 ] && KNY=13
  KE=$((4*T));   KEY=$KE; [ $KEY -lt 13 ] && KEY=13
  si=0
  for iseed in $ISEEDS; do
    si=$((si+1)); cseed=$((20260730 + si))
    for cs in asym rand randpc poisson; do
      run_case B "std8192_T${T}_s${iseed}_${cs}"  pass 0 2 "$BIN" 8192 8192 check 1 $T 0 $cs $cseed $iseed
      run_case B "nonmult4097x3070_T${T}_s${iseed}_${cs}" pass 2 2 "$BIN" 4097 3070 check 1 $T 0 $cs $cseed $iseed
      run_case B "knife${KN}x${KNY}_T${T}_s${iseed}_${cs}" pass 1 1 "$BIN" $KN $KNY check 1 $T 0 $cs $cseed $iseed
      run_case B "knifeExact${KE}x${KEY}_T${T}_s${iseed}_${cs}" pass 1 1 "$BIN" $KE $KEY check 1 $T 0 $cs $cseed $iseed
    done
    if [ "$QUICK" = "0" ]; then
      run_case B "nonmult4097x3070_T${T}_s${iseed}_config" pass 2 2 "$BIN" 4097 3070 check 1 $T 0 config $cseed $iseed
    fi
  done
done

if [ "$QUICK" = "0" ]; then
  say ""; say "--- B-XL. measurement-scale double-run comparator (16384^2) ---"
  run_case B-XL "std16384_T8_rg" pass 0 2 "$B_T8" 16384 16384 check 1 8 0 asym 20260730 12345
  run_case B-XL "std16384_T8_sm" pass 0 2 "$BUILD/p9_n4_x8y8_t8_sm_ser_o0_L0_m1" 16384 16384 check 1 8 0 asym 20260730 12345
  run_case B-XL "std16384_T8_tm" pass 0 2 "$BUILD/p9_n4_x8y8_t8_tm_ser_o0_L0_m1" 16384 16384 check 1 8 0 asym 20260730 12345
fi

if [ "$QUICK" = "0" ]; then
  EWREP=$("$B_T2" 1 1 check 1 2 0 asym 2>/dev/null)
  SX_T2=$(printf '%s\n' "$EWREP" | sed -n '/^derived:/p' | tr ' ' '\n' | sed -n 's/^SX=//p' | head -1)
  YS_T2=$(printf '%s\n' "$EWREP" | sed -n '/^config:/p'  | tr ' ' '\n' | sed -n 's/^YSEG=//p' | head -1)
  if [ -n "$SX_T2" ] && [ -n "$YS_T2" ]; then
    say "  (EW strides read from the binary's own report: SX=$SX_T2 YSEG=$YS_T2)"
    run_case B "ew_kx1_ky148_T2" pass 1 148 "$B_T2" $((1*SX_T2)) $((148*YS_T2)) ewcheck 1 2 0 rand 20260730 555
    run_case B "ew_kx4_ky37_T2"  pass 4 37  "$B_T2" $((4*SX_T2)) $((37*YS_T2))  ewcheck 1 2 0 randpc 20260730 606
  else
    say "  [FAIL] B/EW : could not read SX/YSEG from the binary's report"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST B/EW-strides"
  fi
fi

say ""
say "--- C. CHEBYSHEV impulse cone: centre / literal (0,0) / edge midpoint / warp seam / extremes ---"
for T in $TSET; do
  BIN=$(bin_for_T $T)
  KN=$((4*T+1)); KNY=$KN; [ $KNY -lt 13 ] && KNY=13
  for cs in unit poisson; do
    run_case C "centre_T${T}_${cs}" pass 2 2 "$BIN" 2600 700 impulse        1 $T 0 $cs 1 1
    run_case C "corner00_LITERAL_T${T}_${cs}" pass 2 2 "$BIN" 2600 700 impulse_corner00 1 $T 0 $cs 1 1
    run_case C "corner_T${T}_${cs}" pass 2 2 "$BIN" 2600 700 impulse_corner 1 $T 0 $cs 1 1
    run_case C "edge_T${T}_${cs}"   pass 2 2 "$BIN" 2600 700 impulse_edge   1 $T 0 $cs 1 1
    run_case C "warpseam_T${T}_${cs}" pass 2 2 "$BIN" 2600 700 impulse_warp 1 $T 0 $cs 1 1
  done
  run_case C "knife_centre_T${T}_unit" pass 1 1 "$BIN" $KN $KNY impulse 1 $T 0 unit 1 1
  run_case C "centre_T${T}_rand"       pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 rand 20260730 1
  run_case C "centre_T${T}_randpc"     pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 randpc 20260730 1
  ER=$T
  run_case C "vcorner00_T${T}_unit"  pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 unit 1 1 $ER $ER
  run_case C "vcornerNN_T${T}_unit"  pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 unit 1 1 $((2599-ER)) $((699-ER))
  run_case C "vedgeW_T${T}_unit"     pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 unit 1 1 $ER 350
  run_case C "vedgeS_T${T}_unit"     pass 2 2 "$BIN" 2600 700 impulse 1 $T 0 unit 1 1 1300 $((699-ER))
done

say ""
say "--- D. y-seam class (ky ASSERTED >= 2/3/4) + RAMP-EXACTNESS at segment heads ---"
yseg_of() {
  "$1" 1 1 check 1 "$2" 0 asym 2>/dev/null | sed -n '/^config:/p' | tr ' ' '\n' \
    | sed -n 's/^YSEG=//p' | head -1; }
for T in $TSET; do
  BIN=$(bin_for_T $T); ER=$T
  YS=$(yseg_of "$BIN" "$T")
  if ! [ "${YS:-0}" -gt 0 ] 2>/dev/null; then
    say "  [FAIL] D/yseg-probe_T${T} : could not read YSEG from $BIN - the seam shapes would be unfounded"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST D/yseg-probe_T${T}"; continue
  fi
  NY_EXACT=$((2*YS + 2*ER))
  NY_OVER=$((2*YS + 2*ER + 3))
  NY_STUB1=$((YS + 2*ER + 1))
  NY_STUB2=$((2*YS + 2*ER + 1))
  say "  (D seam shapes for T=$T built from the binary's own YSEG=$YS: $NY_EXACT / $NY_OVER / $NY_STUB1 / $NY_STUB2)"
  run_case D "seam_ky2_T${T}"        pass 2 2 "$BIN" 2600 $NY_EXACT check 1 $T 0 asym 20260730 12345
  run_case D "seam_ky3_T${T}"        pass 2 3 "$BIN" 2600 $NY_OVER  check 1 $T 0 rand 20260730 999
  run_case D "seam_ky4_T${T}"        pass 2 4 "$BIN" 1500 1030      check 1 $T 0 poisson 20260730 42
  run_case D "rampexact_stub1_T${T}" pass 2 2 "$BIN" 2600 $NY_STUB1 check 1 $T 0 asym 20260730 4242
  run_case D "rampexact_stub2_T${T}" pass 2 3 "$BIN" 2600 $NY_STUB2 check 1 $T 0 randpc 20260730 4243
  run_case D "seam_impulse_T${T}"    pass 2 3 "$BIN" 2600 $NY_OVER impulse 1 $T 0 unit 1 1
done

say ""
say "--- E. loud-fail guards (must be a LOUD config error, never a vacuous PASS) ---"
run_case E "tiny_domain_T2"       cfgerr 0 0 "$B_T2" 4 4    check 1 2 0 asym
run_case E "tiny_domain_eq2RT_T5" cfgerr 0 0 "$B_T5" 10 10  check 1 5 0 asym
run_case E "T_mismatch"           cfgerr 0 0 "$B_T2" 512 512 check 1 3 0 asym
run_case E "short_stream_ny"      cfgerr 0 0 "$B_T2" 512 11  check 1 2 0 asym
run_case E "bad_cset"             argerr 0 0 "$B_T2" 512 512 check 1 2 0 nosuchcset
run_case E "bad_impulse_submode"  cfgerr 0 0 "$B_T2" 512 512 impulse_corner0 1 2 0 unit 1 1
run_case E "banned_filter118"     cfgerr 0 0 "$B_T2" 512 512 check 1 2 0 filter118

say ""
say "--- F. warp-seam targeted tests + TWO poisoned negative controls (ring / seam) ---"
run_case F "clean_check_2600x700"      pass 2 2 "$C3"      2600 700 check 1 3 0 asym 20260730 12345
run_case F "clean_impulse_warp"        pass 2 2 "$C3"      2600 700 impulse_warp 1 3 0 unit 1 1
run_case F "clean_impulse_2warp"       pass 2 2 "$C3"      2600 700 impulse 1 3 0 unit 1 1 512 350
run_case F "RINGPOISON_check"          fail 0 0 "$B_RINGP" 2600 700 check 1 3 0 asym 20260730 12345
run_case F "RINGPOISON_impulse_warp"   fail 0 0 "$B_RINGP" 2600 700 impulse_warp 1 3 0 unit 1 1
run_case F "RINGPOISON_impulse_2warp"  fail 0 0 "$B_RINGP" 2600 700 impulse 1 3 0 unit 1 1 512 350
run_case F "SEAMPOISON_check"          fail 0 0 "$B_SEAMP" 2600 700 check 1 3 0 asym 20260730 12345
run_case F "SEAMPOISON_impulse_warp"   fail 0 0 "$B_SEAMP" 2600 700 impulse_warp 1 3 0 unit 1 1
run_case F "SEAMPOISON_impulse_2warp"  fail 0 0 "$B_SEAMP" 2600 700 impulse 1 3 0 unit 1 1 512 350

say ""
say "--- G. the rest of the M1-box build surface (RTX/RTY/NWARP/MERGE_Y/ring-law) ---"
CELLS="p9_n4_x8y8_t2_rg_ser_o0_M_L0_m2 p9_n4_x4y8_t2_rg_ser_o0_L0_m2 p9_n4_x8y4_t2_rg_ser_o0_L0_m2 \
p9_n4_x4y4_t2_rg_ser_o0_L0_m2 p9_n8_x8y8_t2_rg_ser_o0_L0_m1 p9_n8_x4y8_t2_rg_ser_o0_L0_m1 \
p9_n4_x8y8_t2_rg_ser_o0_L1_m2"
for c in $CELLS; do
  run_case G "${c}__seam_asym"    pass 2 2 "$BUILD/$c" 2600 519  check 1 2 0 asym 20260730 12345
  run_case G "${c}__nonmult_rand" pass 2 2 "$BUILD/$c" 4097 3070 check 1 2 0 rand 20260731 777
  run_case G "${c}__poisson_9x13" pass 1 1 "$BUILD/$c" 9 13      check 1 2 0 poisson 20260730 12345
  run_case G "${c}__impulse_warp" pass 2 2 "$BUILD/$c" 2600 700  impulse_warp 1 2 0 unit 1 1
done
for c in p9_n4_x8y8_t8_rg_ser_o0_M_L0_m1 p9_n4_x8y4_t8_rg_ser_o0_L0_m1; do
  run_case G "${c}__seam_asym"    pass 2 2 "$BUILD/$c" 2600 1030 check 1 8 0 asym 20260730 12345
  run_case G "${c}__nonmult_rand" pass 2 2 "$BUILD/$c" 4097 3070 check 1 8 0 randpc 20260731 777
  run_case G "${c}__impulse_warp" pass 2 2 "$BUILD/$c" 2600 700  impulse_warp 1 8 0 unit 1 1
done

say ""
say "--- H. BOX-SPECIFIC controls: the 3-leg warm ramp (trap 12 + round B), ACCUMULATOR park, CQ ---"
run_case H "RAMPSTAR_check"        fail 0 0 "$B_RAMPS" 2600 700 check 1 3 0 asym 20260730 12345
run_case H "RAMPSTAR_seam_ky3"     fail 0 0 "$B_RAMPS" 2600 521 check 1 3 0 rand 20260730 999
run_case H "RAMPSTAR_rampexact"    fail 0 0 "$B_RAMPS" 2600 263 check 1 3 0 asym 20260730 4242
h_channel() {
  local nm="$1" wo="$2" wh="$3" wd="$4" wb="$5" bad=""
  local lg="$OUT/H_${nm}.log"
  local o hh d nb
  nb=$(grep -oE 'bad\(>[0-9.e+-]+\)=[0-9]+' "$lg" 2>/dev/null | head -1 | cut -d= -f2)
  o=$(grep -oE 'written_outside_valid=[0-9]+' "$lg" 2>/dev/null | head -1 | cut -d= -f2)
  hh=$(grep -oE 'holes_inside_valid=[0-9]+'   "$lg" 2>/dev/null | head -1 | cut -d= -f2)
  d=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$lg" 2>/dev/null | tail -1)
  local dc; dc=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/F_clean_check_2600x700.log" 2>/dev/null | tail -1)
  [ -n "${o:-}" ] && [ -n "${hh:-}" ] && [ -n "${d:-}" ] && [ -n "${dc:-}" ] && [ -n "${nb:-}" ] || bad="instrument did not print (outside='${o:-}' holes='${hh:-}' digest='${d:-}' clean='${dc:-}' bad='${nb:-}')"
  if [ -z "$bad" ]; then
    case "$wo" in zero) [ "$o" = "0" ] || bad="$bad want outside=0 got $o;";; nonzero) [ "$o" != "0" ] || bad="$bad want outside>0 got 0;";; esac
    case "$wh" in zero) [ "$hh" = "0" ] || bad="$bad want holes=0 got $hh;";; nonzero) [ "$hh" != "0" ] || bad="$bad want holes>0 got 0;";; esac
    case "$wd" in same) [ "$d" = "$dc" ] || bad="$bad want digest==clean, got $d vs $dc;";;
                  diff) [ "$d" != "$dc" ] || bad="$bad want digest!=clean, both $d;";; esac
    case "$wb" in zero) [ "$nb" = "0" ] || bad="$bad want bad=0 (error gate must PASS) got $nb;";;
                  nonzero) [ "$nb" != "0" ] || bad="$bad want bad>0 got 0;";; esac
  fi
  if [ -z "$bad" ]; then
    say "  [ ok ] H/${nm}-CHANNEL : outside=$o holes=$hh bad=$nb digest=$d (clean $dc)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] H/${nm}-CHANNEL : $bad"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST H/${nm}-CHANNEL"
  fi
}
h_channel RAMPSTAR_check   nonzero zero same nonzero
run_case H "ORIGINSTAR_check"      fail 0 0 "$B_ORGS" 2600 700 check 1 3 0 asym 20260730 12345
run_case H "ORIGINSTAR_seam_ky3"   fail 0 0 "$B_ORGS" 2600 521 check 1 3 0 rand 20260730 999
run_case H "ORIGINSTAR_rampexact"  fail 0 0 "$B_ORGS" 2600 263 check 1 3 0 asym 20260730 4242
run_case H "ORIGINSTAR_knife"      fail 0 0 "$B_ORGS" 13 13    check 1 3 0 poisson 20260730 12345
run_case H "ORIGINSTAR_impulse"    fail 0 0 "$B_ORGS" 2600 700 impulse_warp 1 3 0 unit 1 1
h_channel ORIGINSTAR_check zero nonzero diff zero
run_case H "STARFORK_check"        fail 0 0 "$B_SFRK" 2600 700 check 1 3 0 asym 20260730 12345
run_case H "STARFORK_seam_ky3"     fail 0 0 "$B_SFRK" 2600 521 check 1 3 0 rand 20260730 999
run_case H "STARFORK_rampexact"    fail 0 0 "$B_SFRK" 2600 263 check 1 3 0 asym 20260730 4242
h_channel STARFORK_check   zero zero diff nonzero
run_case H "ACCPOISON_check"       fail 0 0 "$B_BUFP"  2600 700 check 1 3 0 asym 20260730 12345
run_case H "ACCPOISON_impulse"     fail 0 0 "$B_BUFP"  2600 700 impulse_warp 1 3 0 unit 1 1
run_case H "ACCPOISON_knife"       fail 0 0 "$B_BUFP"  13 13    check 1 3 0 poisson 20260730 12345
run_case H "CQPOISON_check_mustpass" pass 2 2 "$B_CQP" 2600 700 check 1 3 0 asym 20260730 12345
run_case H "CQPOISON_warp_mustpass"  pass 2 2 "$B_CQP" 2600 700 impulse_warp 1 3 0 unit 1 1
digest_of_log() { grep -oE 'fnv1a64=0x[0-9a-f]+' "$1" 2>/dev/null | tail -1; }
DA=$(digest_of_log "$OUT/F_clean_check_2600x700.log")
DB=$(digest_of_log "$OUT/H_CQPOISON_check_mustpass.log")
RA=$(grep -oE 'max_rel_err=[0-9.e+-]+' "$OUT/F_clean_check_2600x700.log" 2>/dev/null | head -1 | cut -d= -f2)
RB=$(grep -oE 'max_rel_err=[0-9.e+-]+' "$OUT/H_CQPOISON_check_mustpass.log" 2>/dev/null | head -1 | cut -d= -f2)
if [ -n "${DA:-}" ] && [ -n "${DB:-}" ] && [ "$DA" = "$DB" ]; then
  NPASS=$((NPASS+1))
  say "  [ ok ] H/CQPOISON-bit-identical : clean=$DA poisoned=$DB (no unwritten-CQ read; rel $RA vs $RB)"
else
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST H/CQPOISON-bit-identical"
  say "  [FAIL] H/CQPOISON-bit-identical : clean='${DA:-none}' poisoned='${DB:-none}' - the CQ poison REACHED a result (or the digest instrument did not print)"
fi
for c in sm tm; do
  run_case H "ACCPOISON_${c}_check"   fail 0 0 "$BUILD/p9_n4_x8y8_t3_${c}_ser_o0_L0_m2_BUFPOISON" 2600 700 check 1 3 0 asym 20260730 12345
  run_case H "ACCPOISON_${c}_knife"   fail 0 0 "$BUILD/p9_n4_x8y8_t3_${c}_ser_o0_L0_m2_BUFPOISON" 13 13 check 1 3 0 poisson 20260730 12345
  run_case H "RINGPOISON_${c}_check"  fail 0 0 "$BUILD/p9_n4_x8y8_t3_${c}_ser_o0_L0_m2_RINGPOISON" 2600 700 check 1 3 0 asym 20260730 12345
  run_case H "SEAMPOISON_${c}_check"  fail 0 0 "$BUILD/p9_n4_x8y8_t3_${c}_ser_o0_L0_m2_SEAMPOISON" 2600 700 check 1 3 0 asym 20260730 12345
  run_case H "CQPOISON_${c}_mustpass" pass 2 2 "$BUILD/p9_n4_x8y8_t3_${c}_ser_o0_L0_m2_CQPOISON"  2600 700 check 1 3 0 asym 20260730 12345
  DC=$(digest_of_log "$OUT/H_CQPOISON_${c}_mustpass.log")
  if [ -n "${DC:-}" ] && [ "$DC" = "$DA" ]; then
    say "  [ ok ] H/CQPOISON_${c}-bit-identical : clean=$DA poisoned($c)=$DC (no unwritten-CQ read on the $c carrier)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] H/CQPOISON_${c}-bit-identical : clean='${DA:-none}' poisoned='${DC:-none}'"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST H/CQPOISON_${c}-bit"
  fi
done
run_case H "ACCPOISON_tm_bat_check" fail 0 0 "$BUILD/p9_n4_x8y8_t3_tm_bat_o0_L0_m2_BUFPOISON" 2600 700 check 1 3 0 asym 20260730 12345
run_case H "PARKALIAS_sm_check"     fail 0 0 "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS"  2600 700 check 1 3 0 asym 20260730 12345
run_case H "PARKALIAS_sm_narrow2w"  fail 0 0 "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS"  600 40 check 1 3 0 poisson 20260730 12345
run_case H "PARKALIAS_sm_narrow4w"  fail 0 0 "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS"  1000 40 check 1 3 0 asym 20260730 4242
run_case H "PARKALIAS_sm_impulse"   fail 0 0 "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS"  2600 700 impulse_warp 1 3 0 unit 1 1
run_case H "PARKALIAS_sm_singlewarp_vacuous" pass 0 0 "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2_PARKALIAS" 13 13 check 1 3 0 poisson 20260730 12345

say ""
say "--- I. o4 PACKED-FFMA2 op-form: gated rows + o0/o4 BIT-IDENTITY on every case ---"
run_ident() {
  local name="$1" mkx="$2" mky="$3" T="$4"; shift 4
  local b0 b4; b0=$(bin_for_T "$T"); b4=$(bin4_for_T "$T")
  run_case I "${name}_o0" pass "$mkx" "$mky" "$b0" "$@"
  run_case I "${name}_o4" pass "$mkx" "$mky" "$b4" "$@"
  local d0 d4
  d0=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_${name}_o0.log" 2>/dev/null | tail -1)
  d4=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_${name}_o4.log" 2>/dev/null | tail -1)
  if [ -n "${d0:-}" ] && [ -n "${d4:-}" ] && [ "$d0" = "$d4" ]; then
    say "  [ ok ] I/${name}-IDENT : o0 == o4 BITWISE ($d0)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] I/${name}-IDENT : o0='${d0:-none}' o4='${d4:-none}'"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST I/${name}-IDENT"
  fi
}
for T in $TSET; do
  KN=$((4*T+1)); KNY=$KN; [ $KNY -lt 13 ] && KNY=13
  ci=0
  for cs in asym rand randpc poisson; do
    ci=$((ci+1))
    run_ident "nonmult4097x3070_T${T}_${cs}" 2 2 "$T" 4097 3070 check 1 $T 0 $cs $((20260731 + ci)) 777
    run_ident "knife${KN}x${KNY}_T${T}_${cs}" 1 1 "$T" $KN $KNY check 1 $T 0 $cs $((20260740 + ci)) 12345
  done
  run_ident "std8192_T${T}_rand" 0 2 "$T" 8192 8192 check 1 $T 0 rand 20260731 4096
done
for T in 3 8; do
  for m in impulse impulse_corner00 impulse_edge impulse_warp; do
    run_ident "${m}_T${T}_unit" 2 2 "$T" 2600 700 $m 1 $T 0 unit 1 1
  done
done
for T in $TSET; do
  ER=$T
  YS=$(yseg_of "$(bin_for_T "$T")" "$T")
  if ! [ "${YS:-0}" -gt 0 ] 2>/dev/null; then
    say "  [FAIL] I/yseg-probe_T${T} : could not read YSEG - the I3 seam shapes would be unfounded"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST I/yseg-probe_T${T}"; continue
  fi
  run_ident "seam_ky3_T${T}"        2 3 "$T" 2600 $((2*YS + 2*ER + 3)) check 1 $T 0 rand 20260730 999
  run_ident "rampexact_stub1_T${T}" 2 2 "$T" 2600 $((YS + 2*ER + 1))   check 1 $T 0 asym 20260730 4242
done
run_case I "o4_RINGPOISON_check"       fail 0 0 "${O4C3}_RINGPOISON" 2600 700 check 1 3 0 asym 20260730 12345
run_case I "o4_RINGPOISON_impulse_warp" fail 0 0 "${O4C3}_RINGPOISON" 2600 700 impulse_warp 1 3 0 unit 1 1
run_case I "o4_SEAMPOISON_check"       fail 0 0 "${O4C3}_SEAMPOISON" 2600 700 check 1 3 0 asym 20260730 12345
run_case I "o4_SEAMPOISON_impulse_warp" fail 0 0 "${O4C3}_SEAMPOISON" 2600 700 impulse_warp 1 3 0 unit 1 1
run_case I "o4_ACCPOISON_check"        fail 0 0 "${O4C3}_BUFPOISON"  2600 700 check 1 3 0 asym 20260730 12345
run_case I "o4_ACCPOISON_knife"        fail 0 0 "${O4C3}_BUFPOISON"  13 13    check 1 3 0 poisson 20260730 12345
run_case I "o4_CQPOISON_check_mustpass" pass 2 2 "${O4C3}_CQPOISON"  2600 700 check 1 3 0 asym 20260730 12345
run_case I "o4_clean_2600x700"         pass 2 2 "$O4C3"              2600 700 check 1 3 0 asym 20260730 12345
DC=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_o4_clean_2600x700.log" 2>/dev/null | tail -1)
DP=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_o4_CQPOISON_check_mustpass.log" 2>/dev/null | tail -1)
if [ -n "${DC:-}" ] && [ "$DC" = "${DP:-}" ]; then
  say "  [ ok ] I/o4-CQPOISON-bit-identical : clean=$DC poisoned=$DP (no unwritten-CQ read under o4)"
  NPASS=$((NPASS+1))
else
  say "  [FAIL] I/o4-CQPOISON-bit-identical : clean='${DC:-none}' poisoned='${DP:-none}'"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST I/o4-CQPOISON-bit-identical"
fi
for c in $CELLS p9_n4_x8y8_t8_rg_ser_o0_M_L0_m1 p9_n4_x8y4_t8_rg_ser_o0_L0_m1; do
  c4=${c/_o0_/_o4_}
  TC=2; case "$c" in *_t8_*) TC=8 ;; esac
  for spec in "seam:2600:519:check:asym" "nonmult:4097:3070:check:rand" "warp:2600:700:impulse_warp:unit"; do
    IFS=: read -r tag NX NY MODE CS <<< "$spec"
    [ "$TC" = "8" ] && [ "$tag" = "seam" ] && NY=1030
    if [ "$MODE" = "impulse_warp" ]; then A0=(1 $TC 0 $CS 1 1); else A0=(1 $TC 0 $CS 20260731 777); fi
    run_case I "${c4}__${tag}_o4" pass 2 2 "$BUILD/$c4" $NX $NY $MODE "${A0[@]}"
    run_case I "${c4}__${tag}_o0" pass 2 2 "$BUILD/$c"  $NX $NY $MODE "${A0[@]}"
    d0=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_${c4}__${tag}_o0.log" 2>/dev/null | tail -1)
    d4=$(grep -oE 'fnv1a64=0x[0-9a-f]+' "$OUT/I_${c4}__${tag}_o4.log" 2>/dev/null | tail -1)
    if [ -n "${d0:-}" ] && [ "$d0" = "${d4:-}" ]; then
      say "  [ ok ] I/${c4}__${tag}-IDENT : o0 == o4 BITWISE ($d0)"; NPASS=$((NPASS+1))
    else
      say "  [FAIL] I/${c4}__${tag}-IDENT : o0='${d0:-none}' o4='${d4:-none}'"
      NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST I/${c4}__${tag}-IDENT"
    fi
  done
done

say ""
say "--- J. CROSS-CELL BITWISE INVARIANCE over the GATED OFAT KNOB LIST (round A absorption, round B scope) ---"
digest_of() { grep -oE 'fnv1a64=0x[0-9a-f]+' "$1" 2>/dev/null | tail -1; }
run_invariance() {
  local tag="$1" mkx="$2" mky="$3" minmem="$4"; shift 4
  local args=() bins=() seen_sep=0
  for a in "$@"; do
    if [ "$a" = "--" ]; then seen_sep=1; continue; fi
    if [ "$seen_sep" = "0" ]; then args+=("$a"); else bins+=("$a"); fi
  done
  local ref="" refbin="" n=0 nbad=0
  for b in "${bins[@]}"; do
    run_case J "${tag}__${b##*/}" pass "$mkx" "$mky" "$b" "${args[@]}"
    local d; d=$(digest_of "$OUT/J_${tag}__${b##*/}.log")
    if [ -z "${d:-}" ]; then nbad=$((nbad+1)); say "  [FAIL] J/${tag} : no digest from ${b##*/}"; continue; fi
    n=$((n+1))
    if [ -z "$ref" ]; then ref="$d"; refbin="${b##*/}";
    elif [ "$d" != "$ref" ]; then
      nbad=$((nbad+1)); say "  [FAIL] J/${tag} : ${b##*/} = $d  !=  $refbin = $ref"
    fi
  done
  if [ "$n" -lt "$minmem" ]; then
    nbad=$((nbad+1)); say "  [FAIL] J/${tag} : VACUOUS - only $n members compared, $minmem required"
  fi
  if [ "$nbad" = "0" ]; then
    say "  [ ok ] J/${tag} : $n knob cells BITWISE IDENTICAL ($ref)"; NPASS=$((NPASS+1))
  else
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST J/${tag}"
  fi
}
axis_cover() {
  local tag="$1" spec="$2"; shift 2
  [ "${1:-}" = "--" ] && shift
  local names="" b
  for b in "$@"; do names="$names ${b##*/}"; done
  local miss="" t tt n ok
  local oldifs="$IFS"; IFS=','; local toks=($spec); IFS="$oldifs"
  for t in "${toks[@]}"; do
    if [ "${t#!}" != "$t" ]; then
      tt=${t#!}; ok=0
      for n in $names; do case "$n" in *"$tt"*) ;; *) ok=1 ;; esac; done
      [ "$ok" = "1" ] || miss="$miss (no member without '$tt')"
    else
      case "$names" in *"$t"*) ;; *) miss="$miss '$t'" ;; esac
    fi
  done
  if [ -z "$miss" ]; then
    say "  [ ok ] J/${tag}-AXIS-COVERAGE : the OFAT list carries every named axis value [$spec]"
    NPASS=$((NPASS+1))
  else
    say "  [FAIL] J/${tag}-AXIS-COVERAGE : missing -$miss"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST J/${tag}-AXIS-COVERAGE"
  fi
}
T2CELLS=""
for c in p9_n4_x8y8_t2_rg_ser_o0_L0_m2 $CELLS; do T2CELLS="$T2CELLS $BUILD/$c $BUILD/${c/_o0_/_o4_}"; done
axis_cover "T2" "_n4_,_n8_,_x4,_x8,y4_,y8_,_M_,!_M_,_L0_,_L1_,_o0_,_o4_" -- $T2CELLS
run_invariance "T2_nonmult4097x3070_rand" 2 2 16 \
  4097 3070 check 1 2 0 rand 20260731 777 -- $T2CELLS
run_invariance "T2_seam2600x519_asym" 2 3 16 \
  2600 519 check 1 2 0 asym 20260730 12345 -- $T2CELLS
T8CELLS=""
for c in p9_n4_x8y8_t8_rg_ser_o0_L0_m1 p9_n4_x8y8_t8_rg_ser_o0_M_L0_m1 p9_n4_x8y4_t8_rg_ser_o0_L0_m1; do
  T8CELLS="$T8CELLS $BUILD/$c $BUILD/${c/_o0_/_o4_}"; done
axis_cover "T8" "_x8,y4_,y8_,_M_,!_M_,_o0_,_o4_" -- $T8CELLS
run_invariance "T8_nonmult4097x3070_randpc" 2 2 6 \
  4097 3070 check 1 8 0 randpc 20260731 777 -- $T8CELLS
run_invariance "T8_seam2600x1030_asym" 2 3 6 \
  2600 1030 check 1 8 0 asym 20260730 12345 -- $T8CELLS
run_case J "ctl_clean_T3" pass 2 2 "$C3"        2600 700 check 1 3 0 asym 20260730 12345
run_case J "ctl_ring_T3"  fail 0 0 "$B_RINGP"   2600 700 check 1 3 0 asym 20260730 12345
JD0=$(digest_of "$OUT/J_ctl_clean_T3.log"); JD1=$(digest_of "$OUT/J_ctl_ring_T3.log")
if [ -n "${JD0:-}" ] && [ -n "${JD1:-}" ] && [ "$JD0" != "$JD1" ]; then
  say "  [ ok ] J/comparator-can-fail : ring-poisoned cell breaks the digest ($JD0 vs $JD1)"
  NPASS=$((NPASS+1))
else
  say "  [FAIL] J/comparator-can-fail : clean='${JD0:-none}' poisoned='${JD1:-none}' - J cannot detect a defect"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST J/comparator-can-fail"
fi

say ""
say "--- K. oracle account (which reference gated each case + the oracle wall-clock ledger) ---"
ORAC_LINES=$(grep -l '^oracle: mode=' "$OUT"/*.log 2>/dev/null | wc -l)
ORAC_REFRUNS=$(grep -l '^correctness: refmax=' "$OUT"/*.log 2>/dev/null | wc -l)
if [ "$ORAC_LINES" = "$ORAC_REFRUNS" ] && [ "$ORAC_REFRUNS" -gt 0 ]; then
  say "  [ ok ] K/oracle-declared : all $ORAC_REFRUNS reference-computing cases record their oracle (mode=$GATE_ORACLE)"; NPASS=$((NPASS+1))
else
  say "  [FAIL] K/oracle-declared : $ORAC_LINES 'oracle:' lines vs $ORAC_REFRUNS cases that computed a reference"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST K/oracle-declared"
fi
ORAC_LEDGER=$(awk '/^oracle: mode=/ {
                     cpu = 0; gpu = 0
                     if (match($0, /cpu=[0-9.]+/)) cpu = substr($0, RSTART+4, RLENGTH-4)
                     if (match($0, /gpu=[0-9.]+/)) gpu = substr($0, RSTART+4, RLENGTH-4)
                     tc += cpu; tg += gpu; n++ }
                   END { printf "cases=%d cpu_total=%.1f s gpu_total=%.1f s", n, tc/1000, tg/1000 }' \
                 "$OUT"/*.log 2>/dev/null)
say "  (oracle wall-clock ledger: $ORAC_LEDGER)"
if [ "$GATE_ORACLE" = "both" ]; then
  OV_TOT=$(grep -h '^ORACLE-VALIDATION:' "$OUT"/*.log 2>/dev/null | wc -l)
  OV_BAD=$(grep -h '^ORACLE-VALIDATION:' "$OUT"/*.log 2>/dev/null | grep -c 'FAIL' || true)
  OV_MAX=$(grep -h '^ORACLE-VALIDATION:' "$OUT"/*.log 2>/dev/null \
           | grep -oE 'rel=[0-9.e+-]+' | cut -d= -f2 | sort -g | tail -1)
  OV_BITS=$(grep -h '^ORACLE-VALIDATION:' "$OUT"/*.log 2>/dev/null \
           | grep -oE 'bit_mismatch=[0-9]+' | cut -d= -f2 | sort -n | tail -1)
  if [ "$OV_TOT" = "$ORAC_REFRUNS" ] && [ "$OV_TOT" -gt 0 ] && [ "$OV_BAD" = "0" ]; then
    say "  [ ok ] K/ORACLE-VALIDATION : $OV_TOT/$ORAC_REFRUNS cases validated, 0 FAIL, worst rel=${OV_MAX:-?} (gate 1e-12), worst bit_mismatch=${OV_BITS:-?}"
    NPASS=$((NPASS+1))
  else
    say "  [FAIL] K/ORACLE-VALIDATION : lines=$OV_TOT of $ORAC_REFRUNS cases, FAIL rows=$OV_BAD, worst rel=${OV_MAX:-none}"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST K/ORACLE-VALIDATION"
  fi
else
  OV_STRAY=$(grep -h '^ORACLE-VALIDATION:' "$OUT"/*.log 2>/dev/null | grep -c 'FAIL' || true)
  if [ "$OV_STRAY" = "0" ]; then
    say "  [ ok ] K/no-stray-validation-failure : no ORACLE-VALIDATION FAIL anywhere (run GATE_ORACLE=both for the validation run)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] K/no-stray-validation-failure : $OV_STRAY ORACLE-VALIDATION FAIL row(s)"
    NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST K/stray-validation-failure"
  fi
fi

say ""
say "--- N. backend audits: store-buffer lifetime (source+SASS), TMEM capacity, SMEM one-account, VOID-S ---"
n1_ok=1; n1_why=""
n1_count() { grep -c -- "$1" kernel.cuh 2>/dev/null || true; }
n1_park_local_arrays() {
  sed -e 's://.*::' -- "$1" 2>/dev/null \
  | awk '/auto (buf_park|buf_restore_issue) *=/ { inb=1; depth=0 }
         inb { print; o=gsub(/\{/,"{"); c=gsub(/\}/,"}"); depth += o-c; if (depth<=0) inb=0 }' \
  | grep -cE '(^|[^[:alnum:]_])(uint32_t|uint64_t|unsigned|int|short|char|float|double|REAL|SU|Pay)[[:space:]]+[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\[' \
  || true
}
c_tmp=$(n1_park_local_arrays kernel.cuh)
n1_pc_dir=$(mktemp -d); n1_pc_why=""
awk '{print} /auto buf_park *=/ && !d { print "    uint32_t tmp[NPAY];   // SYNTHETIC DEFECT"; d=1 }' \
    kernel.cuh > "$n1_pc_dir/pc_hist.cuh"
awk '{print} /auto buf_restore_issue *=/ && !d { print "    Pay stage[4]; (void)stage;  // SYNTHETIC"; d=1 }' \
    kernel.cuh > "$n1_pc_dir/pc_gen.cuh"
pc_hist=$(n1_park_local_arrays "$n1_pc_dir/pc_hist.cuh")
pc_gen=$(n1_park_local_arrays "$n1_pc_dir/pc_gen.cuh")
rm -rf "$n1_pc_dir"
[ "${pc_hist:-0}" -ge 1 ] || n1_pc_why="$n1_pc_why historical-spelling synthetic NOT detected (count=$pc_hist);"
[ "${pc_gen:-0}"  -ge 1 ] || n1_pc_why="$n1_pc_why renamed/retyped synthetic NOT detected (count=$pc_gen);"
if [ -z "$n1_pc_why" ]; then
  say "  [ ok ] N/tmem_lifetime_source_tripwire_live : the regression term FIRES on both synthetic re-introductions (hist=$pc_hist, renamed=$pc_gen) and reads 0 on the real header whose comment quotes the defect verbatim - non-vacuous in both directions"; NPASS=$((NPASS+1))
else
  say "  [FAIL] N/tmem_lifetime_source_tripwire_live :$n1_pc_why the guard cannot trip"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/tmem_lifetime_source_tripwire_live"
fi
c_alloc=$(n1_count 'tm_alloc((uint32_t)__cvta_generic_to_shared')
c_relq=$(n1_count 'tm_relinquish();')
c_deall=$(n1_count 'tm_dealloc(tm_base,')
c_const=$(grep -c 'auto buf_park = \[&\](int tier, const Pay\* p)' kernel.cuh 2>/dev/null || true)
c_nonconst=$(grep -c 'auto buf_park = \[&\](int tier, Pay\* p)' kernel.cuh 2>/dev/null || true)
c_ret=$(grep -cE '^\s*return;' kernel.cuh 2>/dev/null || true)
c_stpin=$(n1_count 'recem_wait_st_pin<')
[ "$c_tmp"      = "0" ] || { n1_ok=0; n1_why="$n1_why a lambda-local store buffer is BACK inside buf_park/buf_restore_issue ($c_tmp array decl(s)) - the WAR hazard;"; }
[ "$c_alloc"    = "1" ] || { n1_ok=0; n1_why="$n1_why tcgen05.alloc call sites=$c_alloc (want 1);"; }
[ "$c_relq"     = "1" ] || { n1_ok=0; n1_why="$n1_why relinquish call sites=$c_relq (want 1);"; }
[ "$c_deall"    = "1" ] || { n1_ok=0; n1_why="$n1_why dealloc call sites=$c_deall (want 1);"; }
[ "$c_const"    = "0" ] || { n1_ok=0; n1_why="$n1_why buf_park took a const source again (the lifetime contract is in the type);"; }
[ "$c_nonconst" = "1" ] || { n1_ok=0; n1_why="$n1_why buf_park signature not found (want exactly 1 non-const form);"; }
[ "$c_ret"      = "0" ] || { n1_ok=0; n1_why="$n1_why $c_ret bare 'return;' in the kernel header - the single-exit dealloc law;"; }
[ "${c_stpin:-0}" -ge 3 ] || { n1_ok=0; n1_why="$n1_why only ${c_stpin:-0} recem_wait_st_pin site(s) - every park window must drain+pin;"; }
if [ "$n1_ok" = "1" ]; then
  say "  [ ok ] N/tmem_lifetime_source : R6 shape holds (0 lambda-local store buffers, 1 alloc / 1 relinquish / 1 dealloc, non-const park source, 0 bare returns, $c_stpin drain+pin sites)"; NPASS=$((NPASS+1))
else
  say "  [FAIL] N/tmem_lifetime_source :$n1_why"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/tmem_lifetime_source"
fi
NT_OK=$(grep -c 'tcgen05\[TMEM\]: alloc@' "$OUT/A_object_audit.txt" 2>/dev/null || true)
NT_BAD=$(grep -c 'tcgen05\[TMEM\]: FAIL' "$OUT/A_object_audit.txt" 2>/dev/null || true)
NT_NON=$(grep -c 'tcgen05\[\(REG\|SMEM\)\]: no tcgen05' "$OUT/A_object_audit.txt" 2>/dev/null || true)
if [ "${NT_OK:-0}" -gt 0 ] && [ "${NT_BAD:-1}" = "0" ] && [ "${NT_NON:-0}" -gt 0 ]; then
  say "  [ ok ] N/tmem_lifetime_sass : $NT_OK TMEM binary(ies) pass alloc<relinquish<STTM/LDTM<wait<dealloc<EXIT with the exit-path law; $NT_NON non-TMEM binaries carry NO tcgen05 (the audit is not vacuous in either direction)"; NPASS=$((NPASS+1))
else
  say "  [FAIL] N/tmem_lifetime_sass : TMEM ok=$NT_OK FAIL=$NT_BAD non-TMEM clean=$NT_NON (see $OUT/A_object_audit.txt)"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/tmem_lifetime_sass"
fi
acct_check() {
  local nm="$1" bin="$2" why=""
  local lg="$OUT/N_${nm}.log"
  "$bin" 1 1 check 1 0 > "$lg" 2>&1 || true
  local Tv RADv RTXv NW CW buf NC ALLOC MEM CLAIM
  buf=$(grep -oE 'BUF=[A-Z]+' "$lg" | head -1 | cut -d= -f2)
  Tv=$(grep -oE '^config:.*' "$lg" | head -1 | grep -oE ' T=[0-9]+' | head -1 | tr -dc 0-9)
  RADv=$(grep -oE 'RAD=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  RTXv=$(grep -oE 'RTX=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  NW=$(grep -oE 'NWARP=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  CW=$(grep -oE 'cw=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  NC=$(grep -oE 'TM_COLS=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  ALLOC=$(grep -oE 'TM_ALLOC=[0-9]+' "$lg" | head -1 | cut -d= -f2)
  MEM=$(grep -oE 'TM_COLS=[0-9]+\(x[0-9]+ members\)' "$lg" | head -1 | grep -oE 'x[0-9]+ ' | tr -dc 0-9)
  for v in buf Tv RADv RTXv NW CW NC ALLOC MEM; do
    eval "[ -n \"\${$v:-}\" ]" || why="$why $v unparsed;"; done
  if [ -z "$why" ]; then
    CLAIM=$((NC * MEM))
    local wantNC=$((Tv * 2 * RADv * RTXv * CW)) wantM=$((NW / 4)) p=32
    while [ "$p" -lt "$CLAIM" ]; do p=$((p * 2)); done
    [ "$NC"    = "$wantNC" ] || why="$why NCOLS=$NC != T*2R*RTX*cw=$wantNC;"
    [ "$MEM"   = "$wantM"  ] || why="$why members=$MEM != NWARP/4=$wantM;"
    [ "$ALLOC" = "$p"      ] || why="$why TM_ALLOC=$ALLOC != pow2ceil(max(32,$CLAIM))=$p;"
    [ "$ALLOC" -le 256     ] || why="$why TM_ALLOC=$ALLOC > 256 (headroom law) yet the cell compiled;"
    [ "$CLAIM" -le 512     ] || why="$why claimed=$CLAIM > 512 (capacity law) yet the cell compiled;"
    local PW; PW=$(grep -oE 'x [0-9]+ words x' "$lg" | head -1 | tr -dc 0-9)
    if [ "$buf" = "SMEM" ] && [ -n "${PW:-}" ] && [ "$PW" != "$wantNC" ]; then
      why="$why SMEM park charge $PW words/lane != the TMEM column count $wantNC;"; fi
    local cq rg pk dyn
    cq=$(grep -oE 'account\(ONE\): CQ=[0-9]+|smem-account\(ONE\): CQ=[0-9]+' "$lg" | head -1 | grep -oE '[0-9]+$')
    rg=$(grep -oE 'ring=[0-9]+ B' "$lg" | head -1 | tr -dc 0-9)
    pk=$(grep -oE 'park=[0-9]+ B' "$lg" | head -1 | tr -dc 0-9)
    dyn=$(grep -oE '= dyn [0-9]+ B|dyn [0-9]+ B \+ static' "$lg" | head -1 | tr -dc 0-9)
    if [ -n "${cq:-}" ] && [ -n "${rg:-}" ] && [ -n "${pk:-}" ] && [ -n "${dyn:-}" ]; then
      [ $((cq + rg + pk)) = "$dyn" ] || why="$why smem account does not sum: CQ $cq + ring $rg + park $pk != dyn $dyn;"
    else why="$why smem account line unparsed;"; fi
  fi
  if [ -z "$why" ]; then
    say "  [ ok ] N/${nm} : BUF=$buf NCOLS=$NC x M=$MEM = $CLAIM -> alloc $ALLOC (<=256), smem account sums, park charge consistent"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] N/${nm} :$why (log $lg)"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/${nm}"
  fi
}
acct_check acct_tmem_t2   "$BUILD/p9_n4_x8y8_t2_tm_ser_o0_L0_m2"
acct_check acct_tmem_t8   "$BUILD/p9_n4_x8y8_t8_tm_ser_o0_L0_m1"
acct_check acct_tmem_rad2 "$BUILD/p9_n4_x8y8_t2_tm_ser_o0_L0_m1_rad2"
acct_check acct_smem_t8   "$BUILD/p9_n4_x8y8_t8_sm_ser_o0_L0_m1"
acct_check acct_reg_t8    "$BUILD/p9_n4_x8y8_t8_rg_ser_o0_L0_m1"
if [ -x "$BUILD/s9_n16_x8y8_t2_sm_ser_o0_L0_m1" ]; then
  run_case N voidS_named cfgerr 0 0 "$BUILD/s9_n16_x8y8_t2_sm_ser_o0_L0_m1" 8200 700 check 1 2 0 asym
  if grep -qE 'CONFIG ERROR \(VOID-S/(CQ|park|ring)\)' "$OUT/N_voidS_named.log" 2>/dev/null \
     && grep -q 'binding term =' "$OUT/N_voidS_named.log" 2>/dev/null; then
    say "  [ ok ] N/voidS_named-CHANNEL : $(grep -oE 'CONFIG ERROR \(VOID-S/[a-zA-Z]+\)[^\\n]{0,70}' "$OUT/N_voidS_named.log" | head -1)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] N/voidS_named-CHANNEL : the refusal was not the NAMED VOID-S form"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/voidS_named-CHANNEL"
  fi
else
  say "  [FAIL] N/voidS_named : the n16/RTX8 SMEM refusal cell is missing (nothing to refuse)"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST N/voidS_named"
fi

say ""
say "--- L. trap-16 SENTINEL LAW: unreachable sentinels + INTERSECTION law, self-tested ---"
L_ARGS="2600 700 check 1 3 0 asym 20260730 12345"
tok_of() {
  grep -oE "$2=[0-9]+" "$1" 2>/dev/null | tail -1 | cut -d= -f2; }
l_channel() {
  local nm="$1" wh="$2" wo="$3" wm="$4" wb="$5" wx="$6"
  local lg="$OUT/L_${nm}.log"
  local H O M B X why=""
  H=$(tok_of "$lg" 'holes_inside_valid'); O=$(tok_of "$lg" 'one_sided_writes')
  M=$(tok_of "$lg" 'run_mismatch');       X=$(tok_of "$lg" 'written_outside_valid')
  B=$(grep -oE 'bad\(>[^)]*\)=[0-9]+' "$lg" 2>/dev/null | tail -1 | sed 's/.*=//')
  for p in "H:$wh:${H:-?}" "O:$wo:${O:-?}" "M:$wm:${M:-?}" "B:$wb:${B:-?}" "X:$wx:${X:-?}"; do
    local k=${p%%:*} rest=${p#*:} want got; want=${rest%%:*}; got=${rest#*:}
    case "$got" in ''|*[!0-9]*) why="$why $k=unparsed;"; continue;; esac
    if [ "$want" = "zero" ]    && [ "$got" != "0" ]; then why="$why $k=$got (want 0);"; fi
    if [ "$want" = "nonzero" ] && [ "$got" = "0" ];  then why="$why $k=0 (want >0);"; fi
  done
  if [ -z "$why" ]; then
    say "  [ ok ] L/${nm}-CHANNEL : holes=$H one_sided=$O mismatch=$M bad=$B outside=$X"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] L/${nm}-CHANNEL :$why (log $lg)"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST L/${nm}-CHANNEL"
  fi
}
run_case L trap16_symmetric_dual_sentinel pass 2 2 "$C3" $L_ARGS --sentinel-probe=0
l_channel trap16_symmetric_dual_sentinel zero zero zero zero zero
L1LOG="$OUT/L_trap16_symmetric_dual_sentinel.log"
LAW=$(grep -oE 'law=[^ ]+[^=]*' "$L1LOG" 2>/dev/null | head -1 | sed 's/ sentinelA.*//')
SOK=$(tok_of "$L1LOG" 'sentinels_ok')
SA=$(grep -oE 'sentinelA=0x[0-9a-f]+' "$L1LOG" 2>/dev/null | tail -1 | cut -d= -f2)
SB=$(grep -oE 'sentinelB=0x[0-9a-f]+' "$L1LOG" 2>/dev/null | tail -1 | cut -d= -f2)
if [ "${SOK:-0}" = "1" ] && [ -n "${SA:-}" ] && [ -n "${SB:-}" ] && [ "$SA" != "$SB" ] \
   && printf '%s' "$LAW" | grep -q 'INTERSECTION'; then
  say "  [ ok ] L/trap16_law_declared : $LAW ; sentinels $SA / $SB distinct, sentinels_ok=1 (unreachable NaN patterns, asserted by the binary)"; NPASS=$((NPASS+1))
else
  say "  [FAIL] L/trap16_law_declared : law='${LAW:-none}' sentinels_ok='${SOK:-none}' A='${SA:-none}' B='${SB:-none}'"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST L/trap16_law_declared"
fi
run_case L trap16_probe1_onesided_B fail 2 2 "$C3" $L_ARGS --sentinel-probe=1
l_channel trap16_probe1_onesided_B nonzero nonzero zero zero zero
run_case L trap16_probe2_onesided_A fail 2 2 "$C3" $L_ARGS --sentinel-probe=2
l_channel trap16_probe2_onesided_A nonzero nonzero zero zero zero
run_case L trap16_probe3_determinism fail 2 2 "$C3" $L_ARGS --sentinel-probe=3
l_channel trap16_probe3_determinism zero zero nonzero zero zero
PB_OK=1; PB_WHY=""
for p in 1 2 3; do
  case $p in 1) n=trap16_probe1_onesided_B ;; 2) n=trap16_probe2_onesided_A ;; *) n=trap16_probe3_determinism ;; esac
  lg="$OUT/L_${n}.log"
  grep -q "SENTINEL PROBE $p" "$lg" 2>/dev/null || { PB_OK=0; PB_WHY="$PB_WHY no banner in $n;"; }
  ci=$(grep -oE 'valid cell index [0-9]+' "$lg" 2>/dev/null | tail -1 | awk '{print $4}')
  [ -n "${ci:-}" ] || { PB_OK=0; PB_WHY="$PB_WHY $n resolved no cell;"; }
done
if [ "$PB_OK" = "1" ]; then
  say "  [ ok ] L/trap16_probe_is_real : all three probes announced themselves and resolved a both-written valid cell"; NPASS=$((NPASS+1))
else
  say "  [FAIL] L/trap16_probe_is_real :$PB_WHY"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST L/trap16_probe_is_real"
fi
UV_OK=1; UV_WHY=""; UV_MARGIN=""
for n in trap16_probe1_onesided_B trap16_probe2_onesided_A; do
  lg="$OUT/L_${n}.log"
  b=$(grep -oE 'bad\(>[^)]*\)=[0-9]+' "$lg" 2>/dev/null | tail -1 | sed 's/.*=//')
  x=$(tok_of "$lg" 'written_outside_valid'); m=$(tok_of "$lg" 'run_mismatch')
  o=$(tok_of "$lg" 'one_sided_writes');      h=$(tok_of "$lg" 'holes_inside_valid')
  UV_MARGIN="$UV_MARGIN $(grep -oE 'margin=[0-9.]+x' "$lg" 2>/dev/null | tail -1)"
  [ "${b:-x}" = "0" ] && [ "${x:-x}" = "0" ] && [ "${m:-x}" = "0" ] \
    && [ "${o:-0}" != "0" ] && [ "${h:-0}" != "0" ] \
    || { UV_OK=0; UV_WHY="$UV_WHY $n(bad=$b outside=$x mism=$m onesided=$o holes=$h);"; }
done
if [ "$UV_OK" = "1" ]; then
  say "  [ ok ] L/trap16_old_union_law_would_have_passed : probes 1+2 fail through COVERAGE ONLY (bad=0, outside=0, mismatch=0, gate margin$UV_MARGIN) - the one-sided-write class the union law absorbed is now the ONLY thing failing them"; NPASS=$((NPASS+1))
else
  say "  [FAIL] L/trap16_old_union_law_would_have_passed :$UV_WHY"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST L/trap16_old_union"
fi
run_case L trap16_probe_argguard argerr 0 0 "$C3" $L_ARGS --sentinel-probe=9

say ""
say "--- P. T-ladder per carrier + medium/schedule swap bit-identity ---"
sm_for_T() { case "$1" in 2) echo "$BUILD/p9_n4_x8y8_t2_sm_ser_o0_L0_m2";; 3) echo "$BUILD/p9_n4_x8y8_t3_sm_ser_o0_L0_m2";;
                          5) echo "$BUILD/p9_n4_x8y8_t5_sm_ser_o0_L0_m1";; 8) echo "$BUILD/p9_n4_x8y8_t8_sm_ser_o0_L0_m1";; esac; }
tm_for_T() { case "$1" in 2) echo "$BUILD/p9_n4_x8y8_t2_tm_ser_o0_L0_m2";; 3) echo "$BUILD/p9_n4_x8y8_t3_tm_ser_o0_L0_m2";;
                          5) echo "$BUILD/p9_n4_x8y8_t5_tm_ser_o0_L0_m1";; 8) echo "$BUILD/p9_n4_x8y8_t8_tm_ser_o0_L0_m1";; esac; }
PTSET="2 3 5 8"; [ "$QUICK" = "1" ] && PTSET="2 8"
for T in $PTSET; do
  ER=$T
  for cs in asym poisson; do
    run_case P "ladder_sm_T${T}_${cs}" pass 2 2 "$(sm_for_T $T)" 2600 700 check 1 $T 0 $cs 20260730 12345
    run_case P "ladder_tm_T${T}_${cs}" pass 2 2 "$(tm_for_T $T)" 2600 700 check 1 $T 0 $cs 20260730 12345
  done
  KN=$((4*T)); [ $KN -lt 13 ] && KN=13
  run_case P "ladder_sm_knife_T${T}" pass 0 0 "$(sm_for_T $T)" $KN $KN check 1 $T 0 poisson 20260730 4242
  run_case P "ladder_tm_knife_T${T}" pass 0 0 "$(tm_for_T $T)" $KN $KN check 1 $T 0 poisson 20260730 4242
  run_case P "ladder_sm_impulse_T${T}" pass 0 0 "$(sm_for_T $T)" 2600 700 impulse_warp 1 $T 0 unit 1 1
  run_case P "ladder_tm_impulse_T${T}" pass 0 0 "$(tm_for_T $T)" 2600 700 impulse_warp 1 $T 0 unit 1 1
done
swap_digest() { grep -oE 'fnv1a64=0x[0-9a-f]+' "$1" 2>/dev/null | tail -1; }
swap_rel()    { grep -oE 'max_rel_err=[0-9.e+-]+' "$1" 2>/dev/null | head -1 | cut -d= -f2; }
SWAP_ARGS="4097 3070 check 1 8 0 poisson 20260730 777"
run_case P swap_rg_ser pass 2 2 "$BUILD/p9_n4_x8y8_t8_rg_ser_o0_L0_m1"  $SWAP_ARGS
run_case P swap_sm_ser pass 2 2 "$BUILD/p9_n4_x8y8_t8_sm_ser_o0_L0_m1"  $SWAP_ARGS
run_case P swap_tm_ser pass 2 2 "$BUILD/p9_n4_x8y8_t8_tm_ser_o0_L0_m1"  $SWAP_ARGS
run_case P swap_rg_bat pass 2 2 "$BUILD/p9_n4_x8y8_t8_rg_bat_o0_L0_m1"  $SWAP_ARGS
run_case P swap_sm_bat pass 2 2 "$BUILD/p9_n4_x8y8_t8_sm_bat_o0_L0_m1"  $SWAP_ARGS
run_case P swap_tm_bat pass 2 2 "$BUILD/p9_n4_x8y8_t8_tm_bat_o0_L0_m1"  $SWAP_ARGS
run_case P swap_tm_ful pass 2 2 "$BUILD/p9_n4_x8y8_t8_tm_ful_o0_L0_m1"  $SWAP_ARGS
run_case P swap_sm_bat_roll pass 2 2 "$BUILD/p9_n4_x8y8_t8_sm_bat_o0_R_L0_m1" $SWAP_ARGS
SWAP_REF=$(swap_digest "$OUT/P_swap_rg_ser.log"); SWAP_RELREF=$(swap_rel "$OUT/P_swap_rg_ser.log")
sw_bad=""; sw_list=""
for n in swap_sm_ser swap_tm_ser swap_rg_bat swap_sm_bat swap_tm_bat swap_tm_ful swap_sm_bat_roll; do
  d=$(swap_digest "$OUT/P_${n}.log"); r=$(swap_rel "$OUT/P_${n}.log")
  sw_list="$sw_list $n=$d"
  [ -n "${d:-}" ] || { sw_bad="$sw_bad $n printed no digest;"; continue; }
  [ "$d" = "$SWAP_REF" ] || sw_bad="$sw_bad $n digest $d != REG/SER $SWAP_REF;"
  [ "$r" = "$SWAP_RELREF" ] || sw_bad="$sw_bad $n rel $r != $SWAP_RELREF;"
done
if [ -n "${SWAP_REF:-}" ] && [ -z "$sw_bad" ]; then
  say "  [ ok ] P/swap-IDENTITY : REG/SMEM/TMEM x SER/BAT/FUL(+rolled tier loop) all BITWISE equal on the valid region (fnv1a64=$SWAP_REF, max_rel_err=$SWAP_RELREF) - the placement and the schedule change WHERE and WHEN, never WHAT"
  NPASS=$((NPASS+1))
else
  say "  [FAIL] P/swap-IDENTITY :${sw_bad:- reference digest missing} (ref=${SWAP_REF:-none};$sw_list)"
  NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST P/swap-IDENTITY"
fi
for c in sm tm; do
  run_case P "o4ident_${c}_o0" pass 2 2 "$BUILD/p9_n4_x8y8_t8_${c}_ser_o0_L0_m1" $SWAP_ARGS
  run_case P "o4ident_${c}_o4" pass 2 2 "$BUILD/p9_n4_x8y8_t8_${c}_ser_o4_L0_m1" $SWAP_ARGS
  d0=$(swap_digest "$OUT/P_o4ident_${c}_o0.log"); d4=$(swap_digest "$OUT/P_o4ident_${c}_o4.log")
  if [ -n "${d0:-}" ] && [ "$d0" = "$d4" ]; then
    say "  [ ok ] P/o4ident_${c}-IDENT : o0 == o4 BITWISE on the $c carrier (fnv1a64=$d0)"; NPASS=$((NPASS+1))
  else
    say "  [FAIL] P/o4ident_${c}-IDENT : o0='${d0:-none}' o4='${d4:-none}'"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST P/o4ident_${c}"
  fi
done
for c in rg sm tm; do
  run_case P "rad2_${c}_check"   pass 2 2 "$BUILD/p9_n4_x8y8_t2_${c}_ser_o0_L0_m1_rad2" 2600 700 check 1 2 0 asym 20260730 12345
  run_case P "rad2_${c}_impulse" pass 0 0 "$BUILD/p9_n4_x8y8_t2_${c}_ser_o0_L0_m1_rad2" 2600 700 impulse_warp 1 2 0 unit 1 1
done
d2r=$(swap_digest "$OUT/P_rad2_rg_check.log"); d2s=$(swap_digest "$OUT/P_rad2_sm_check.log"); d2t=$(swap_digest "$OUT/P_rad2_tm_check.log")
if [ -n "${d2r:-}" ] && [ "$d2r" = "$d2s" ] && [ "$d2r" = "$d2t" ]; then
  say "  [ ok ] P/rad2-IDENTITY : the rad2 (25-coefficient) existence row agrees BITWISE on all three carriers (fnv1a64=$d2r)"; NPASS=$((NPASS+1))
else
  say "  [FAIL] P/rad2-IDENTITY : rg='${d2r:-none}' sm='${d2s:-none}' tm='${d2t:-none}'"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST P/rad2-IDENTITY"
fi
R2W=$(grep -cE '25/25 acct, 0 in GPR' "$OUT/A_object_audit.txt" 2>/dev/null || true)
if [ "${R2W:-0}" -ge 3 ]; then
  say "  [ ok ] P/rad2-cbank : $R2W rad2 binaries account 25/25 coefficient words width-weighted, 0 in GPR"; NPASS=$((NPASS+1))
else
  say "  [FAIL] P/rad2-cbank : only ${R2W:-0} rows show a 25/25 partition (want >= 3, one per carrier)"; NFAIL=$((NFAIL+1)); FAILED_LIST="$FAILED_LIST P/rad2-cbank"
fi

say ""
say "=============================================================================="
say " BATTERY SUMMARY   pass=$NPASS  FAIL=$NFAIL  gate-margin-flags=$NFLAG  oracle=$GATE_ORACLE"
say "   odd-T coverage: $(grep -c '_T3_\|_T3 ' "$SUM" || true) rows ; benchmark T=8: $(grep -c '_T8_\|_T8 \|_t8_' "$SUM" || true) rows"
if [ "$NFAIL" != "0" ]; then
  say " FAILED CASES:$FAILED_LIST"
  say " RESULT: *** BATTERY RED ***"
  say "=============================================================================="
  exit 1
fi
say " RESULT: BATTERY GREEN (100%)"
say " (no performance number is produced by this script - correctness/feasibility only)"
say "=============================================================================="
exit 0
