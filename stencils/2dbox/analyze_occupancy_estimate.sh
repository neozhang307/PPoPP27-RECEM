#!/usr/bin/env bash
# Estimates the CTAs per SM of a REG and TMEM pair from the register count and the TMEM
# allocation size, before the pair is built.
set -u -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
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
BUILD=build
QSDIR=$BUILD/qs
NVCC=$CUDA_HOME/bin/nvcc
usage() {
  echo "usage: ./analyze_occupancy_estimate.sh --tuple RAD RTX RTY T NWARP [OPFORM] [PIPELINE_UNROLL] [YSEG]" >&2
  echo "       ./analyze_occupancy_estimate.sh --bins <REG-binary> <TMEM-binary>" >&2
  echo "       ./analyze_occupancy_estimate.sh --cell n4/x6y2/T5[/o0][/M][/S192]" >&2
  exit 2
}

ceil8()   { echo $(( ( $1 + 7 ) / 8 * 8 )); }
pow2ceil(){ local n=$1 p=1; while [ $p -lt $n ]; do p=$((p*2)); done; echo $p; }

regs_of() {
  local t; t=$(basename "$1")
  local f="$BUILD/ptxas_$t.log"
  [ -f "$f" ] || f="$QSDIR/ptxas_$t.log"
  [ -f "$f" ] || { echo "?"; return; }
  grep -oE 'Used [0-9]+ registers' "$f" | tail -1 | tr -dc 0-9
}
report_of() { "$1" 1 1 check 1 0 2>/dev/null; }

screen() {
  local RB=$1 TB=$2 LBL=$3
  local rrep trep
  rrep=$(report_of "$RB"); trep=$(report_of "$TB")
  local THREADS TM_ALLOC TM_COLS RREG TREG
  THREADS=$(printf '%s\n' "$trep" | grep -oE 'threads=[0-9]+' | head -1 | cut -d= -f2)
  TM_ALLOC=$(printf '%s\n' "$trep" | grep -oE 'TM_ALLOC=[0-9]+' | head -1 | cut -d= -f2)
  TM_COLS=$(printf '%s\n' "$trep" | grep -oE 'TM_COLS=[0-9]+' | head -1 | cut -d= -f2)
  RREG=$(regs_of "$RB"); TREG=$(regs_of "$TB")
  [ -z "${RREG:-}" ] && RREG=$(printf '%s\n' "$rrep" | grep -oE 'regs/thread=[0-9]+' | head -1 | cut -d= -f2)
  [ -z "${TREG:-}" ] && TREG=$(printf '%s\n' "$trep" | grep -oE 'regs/thread=[0-9]+' | head -1 | cut -d= -f2)
  if [ -z "${THREADS:-}" ] || [ -z "${TM_ALLOC:-}" ] || [ -z "${RREG:-}" ] || [ -z "${TREG:-}" ]; then
    echo "REFUSED: could not read threads/TM_ALLOC/regs from the binaries themselves" >&2
    echo "  REG report head: $(printf '%s\n' "$rrep" | head -2)" >&2
    return 1
  fi
  local rc8 tc8 qreg qtm_reg qtm_col qtm
  rc8=$(ceil8 "$RREG"); tc8=$(ceil8 "$TREG")
  qreg=$(( 65536 / (rc8 * THREADS) ))
  qtm_reg=$(( 65536 / (tc8 * THREADS) ))
  qtm_col=$(( 512 / TM_ALLOC ))
  qtm=$qtm_col; [ "$qtm_reg" -lt "$qtm" ] && qtm=$qtm_reg
  local stair; stair=$(pow2ceil "$TM_COLS")
  local waste=$(( TM_ALLOC - TM_COLS ))

  echo "=============================================================================="
  echo " CTA-QUOTIENT PRE-SCREEN - $LBL"
  echo "=============================================================================="
  printf "  REG  binary : %s\n" "$RB"
  printf "  TMEM binary : %s\n" "$TB"
  printf "  threads/CTA = %s   (from the binaries' own printed accounts)\n" "$THREADS"
  echo
  printf "  REG   regs=%-4s ceil8=%-4s  ->  quotient_REG  = 65536/(%s*%s) = %d CTAs/SM\n" \
         "$RREG" "$rc8" "$rc8" "$THREADS" "$qreg"
  printf "  TMEM  regs=%-4s ceil8=%-4s  ->  by registers   = 65536/(%s*%s) = %d\n" \
         "$TREG" "$tc8" "$tc8" "$THREADS" "$qtm_reg"
  printf "        TM_COLS=%-4s TM_ALLOC=%-4s ->  by columns  = 512/%s = %d\n" \
         "$TM_COLS" "$TM_ALLOC" "$TM_ALLOC" "$qtm_col"
  printf "        quotient_TMEM = min(%d, %d) = %d CTAs/SM\n" "$qtm_col" "$qtm_reg" "$qtm"
  echo
  local acct_tm acct_rg
  acct_tm=$(printf '%s\n' "$trep" | grep -oE 'accounts: 1-reg=[0-9]+ 2-tmem=[0-9]+' | head -1 | grep -oE '2-tmem=[0-9]+' | cut -d= -f2)
  acct_rg=$(printf '%s\n' "$rrep" | grep -oE 'accounts: 1-reg=[0-9]+' | head -1 | cut -d= -f2)
  if [ -n "${acct_tm:-}" ] && [ -n "${acct_rg:-}" ]; then
    printf "  binaries' own accounts (with the one-unit TMEM headroom rule): TMEM=%s vs REG=%s\n" "$acct_tm" "$acct_rg"
    local dir_plain dir_acct
    dir_plain=$([ "$qtm"     -gt "$qreg"    ] && echo + || { [ "$qtm"     -eq "$qreg"    ] && echo 0 || echo -; })
    dir_acct=$( [ "$acct_tm" -gt "$acct_rg" ] && echo + || { [ "$acct_tm" -eq "$acct_rg" ] && echo 0 || echo -; })
    if [ "$dir_plain" != "$dir_acct" ]; then
      printf "  *** FORM DISAGREEMENT: plain 512/TM_ALLOC says '%s', the headroom account says '%s'.\n" "$dir_plain" "$dir_acct"
      printf "      This cell is MARGINAL by exactly one CTA unit - treat it as measure-only whatever\n      the verdict below says.\n"
    fi
  fi
  echo
  if [ "$waste" -gt 0 ]; then
    printf "  STAIRCASE : TM_COLS %s rounds up to %s (pow2ceil) - %d columns paid for and unused.\n" \
           "$TM_COLS" "$stair" "$waste"
    local nxt=$(( TM_ALLOC / 2 ))
    [ "$nxt" -ge 32 ] && printf "              the next step DOWN is %d columns: it needs TM_COLS <= %d (i.e. a smaller T,\n              RTX or NWARP) and would raise the column quotient to %d.\n" "$nxt" "$nxt" $(( 512 / nxt ))
  else
    printf "  STAIRCASE : TM_COLS = TM_ALLOC = %s - exactly on the pow2 lattice, nothing wasted.\n" "$TM_ALLOC"
  fi
  echo
  echo "  ---- SCREEN VERDICT -----------------------------------"
  if [ "$TM_ALLOC" -ge 256 ]; then
    echo "  TM_ALLOC = $TM_ALLOC >= 256  =>  *** TMEM LOSES ***  - this is an EXACT clause of the"
    echo "  rule (4/4 in the tested grid), not a probability.  Do not build the TMEM twin for a"
    echo "  frontier claim; if you build it, build it as a recorded negative."
  elif [ "$qtm" -gt "$qreg" ]; then
    echo "  quotient-FAVOURABLE ($qtm > $qreg)  =>  *** CANDIDATE - MEASURE ***"
    echo "  The screen is a NECESSARY-side filter, never a predictor: quotient-favourable means"
    echo "  only that the paper obstacle is absent.  Dynamic TMEM residency and YSEG interaction"
    echo "  can still move the sign either way, and the grid-wide win-direction accuracy of the"
    echo "  mechanical rule is 61-68%.  Run the equal-tuple twin on two dies before claiming."
  elif [ "$qtm" -eq "$qreg" ]; then
    echo "  quotient-NEUTRAL ($qtm = $qreg)  =>  *** CANDIDATE - MEASURE, and expect a small sign ***"
    echo "  Equal static quotients is exactly the regime where dynamic residency decides (the"
    echo "  measured x6y1/T10 cell has TMEM = REG = 3 statically and TMEM wins +26%).  It is also"
    echo "  the regime where the transport toll can eat the whole margin.  Measure."
  else
    echo "  quotient-UNFAVOURABLE ($qtm < $qreg)  =>  *** DO NOT EXPECT A TMEM WIN ***"
    echo "  This is the necessary side of the filter: parking does not buy CTAs at this tuple after"
    echo "  paying its own register cost and its pow2-rounded claim.  (This side is what"
    echo "  explains the 2dstar parity result.)  A win here would be a finding, so if you"
    echo "  measure one, re-check the accounts before believing it."
  fi
  echo "  ---------------------------------------------------------------------------"
  echo "  Reminder: the box TMEM carrier is full-park (P=T) BY CONSTRUCTION - every tier's carry is"
  echo "  parked.  Dose is not a tuning axis on this shape, so the claim algebra above is the"
  echo "  whole of the carrier's static cost."
  echo
}

MODE=""; case "${1:-}" in --tuple|--bins|--cell) MODE=$1; shift ;; *) usage ;; esac

if [ "$MODE" = "--bins" ]; then
  [ $# -eq 2 ] || usage
  screen "$1" "$2" "$(basename "$1")  vs  $(basename "$2")"
  exit $?
fi

if [ "$MODE" = "--cell" ]; then
  [ $# -ge 1 ] || usage
  spec=$1
  NW=$(printf '%s' "$spec" | grep -oE 'n[0-9]+'  | head -1 | tr -dc 0-9)
  RX=$(printf '%s' "$spec" | grep -oE 'x[0-9]+y' | head -1 | tr -dc 0-9)
  RY=$(printf '%s' "$spec" | grep -oE 'y[0-9]+'  | head -1 | tr -dc 0-9)
  TT=$(printf '%s' "$spec" | grep -oiE 't[0-9]+' | tail -1 | tr -dc 0-9)
  OF=0; printf '%s' "$spec" | grep -q 'o4' && OF=4
  SU=1; printf '%s' "$spec" | grep -qE '(^|/)M(/|$)' && SU=0
  YS=$(printf '%s' "$spec" | grep -oE 'S[0-9]+' | head -1 | tr -dc 0-9); YS=${YS:-256}
  [ -n "${NW:-}" ] && [ -n "${RX:-}" ] && [ -n "${RY:-}" ] && [ -n "${TT:-}" ] || usage
  set -- 1 "$RX" "$RY" "$TT" "$NW" "$OF" "$SU" "$YS"
  MODE=--tuple
fi

[ $# -ge 5 ] || usage
RAD=$1; RTX=$2; RTY=$3; T=$4; NWARP=$5
OPFORM=${6:-0}; PUNROLL=${7:-1}; YSEG=${8:-256}
TAG="qs_n${NWARP}_x${RTX}y${RTY}_t${T}_o${OPFORM}_pu${PUNROLL}_S${YSEG}"
DEF="-DRECEM_F64=0 -DRECEM_RAD=$RAD -DRECEM_RTX=$RTX -DRECEM_RTY=$RTY -DRECEM_T=$T -DRECEM_NWARP=$NWARP \
 -DRECEM_SCHED=0 -DRECEM_OPFORM=$OPFORM -DRECEM_PIPELINE_UNROLL=$PUNROLL -DRECEM_YSEG=$YSEG -DRECEM_MINCTA=1"
COMMON="-O3 -std=c++17 -Xptxas -v -lineinfo --expt-relaxed-constexpr -Xcompiler -fopenmp -Xcompiler -ffp-contract=off"
ARCH="-gencode arch=compute_103a,code=sm_103a"
PTXSCOPE="awk 'BEGIN{k=1} /Compiling entry function/{k=/recem_stencil/} k'"
mkdir -p "$QSDIR"
for c in rg:2 tm:0; do
  nm=${c%%:*}; bufv=${c##*:}
  out="$QSDIR/${TAG}_$nm"
  echo "building $out ..." >&2
  if ! $NVCC $COMMON $ARCH $DEF -DRECEM_BUF=$bufv main.cu -o "$out" -lcuda -lgomp \
       2> "$QSDIR/rawptx_${TAG}_$nm.log"; then
    echo "COMPILE REFUSAL on the $nm twin - that is itself a screen result:" >&2
    grep -oE 'static assertion failed with "[^"]{0,120}' "$QSDIR/rawptx_${TAG}_$nm.log" | head -1 >&2
    exit 3
  fi
  eval "$PTXSCOPE" "$QSDIR/rawptx_${TAG}_$nm.log" > "$QSDIR/ptxas_${TAG}_$nm.log"
done
screen "$QSDIR/${TAG}_rg" "$QSDIR/${TAG}_tm" \
       "tuple RAD=$RAD RTX=$RTX RTY=$RTY T=$T NWARP=$NWARP o$OPFORM PIPELINE_UNROLL=$PUNROLL YSEG=$YSEG"
echo "  (screen binaries kept at $QSDIR/${TAG}_{rg,tm} - outside the battery's audit scope by"
echo "   construction; 'make clean' removes them with the rest of build/.)"
