#!/bin/bash
# Checks each GPU before a search: CUDA context, the smoke plan, and the SM clock
# under load.
set -uo pipefail

SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

OUT=${1:?outdir}; shift
DIESPEC="0-7"
case "${1:-}" in ''|--*) ;; *) DIESPEC=$1; shift ;; esac

MODE=parallel
DRY=0
PLAN="$RECEM_ASSETS/plans/smoke_engine.plan"
CPAR=8
BOOSTFRAC=0.75
DEGMHZ=

while [ $# -gt 0 ]; do
  case "$1" in
    --sequential)   MODE=sequential ;;
    --parallel)     MODE=parallel ;;
    --dry-run)      DRY=1 ;;
    --plan)         PLAN=${2:?--plan needs a file}; shift ;;
    --compile-par)  CPAR=${2:?--compile-par needs a number}; shift ;;
    --boost-frac)   BOOSTFRAC=${2:?--boost-frac needs a fraction}; shift ;;
    --degraded-mhz) DEGMHZ=${2:?--degraded-mhz needs a number}; shift ;;
    *) recem_die "probe_dies: unknown argument '$1'" ;;
  esac
  shift
done

command -v nvidia-smi >/dev/null 2>&1 || recem_die "probe_dies: nvidia-smi not on PATH - cannot probe"
[ -x "$RECEM_NVCC" ] || recem_die "probe_dies: no nvcc at $RECEM_NVCC (pin CUDA_HOME; it is not on PATH)"
[ -r "$PLAN" ]   || recem_die "probe_dies: cannot read plan $PLAN"
[ -x "$SELF/campaign.sh" ] || recem_die "probe_dies: engine campaign.sh missing at $SELF"
case "$CPAR" in ''|*[!0-9]*) recem_die "probe_dies: --compile-par must be a positive integer, got '$CPAR'" ;; esac
[ "$CPAR" -ge 1 ] || recem_die "probe_dies: --compile-par must be >= 1"
case "$BOOSTFRAC" in ''|*[!0-9.]*) recem_die "probe_dies: --boost-frac must be a number, got '$BOOSTFRAC'" ;; esac
if [ -n "$DEGMHZ" ]; then
  case "$DEGMHZ" in ''|*[!0-9]*) recem_die "probe_dies: --degraded-mhz must be an integer, got '$DEGMHZ'" ;; esac
fi

expand_dies() {
  local spec=$1 out="" a b i
  spec=${spec//,/ }
  for tok in $spec; do
    case "$tok" in
      *-*) a=${tok%%-*}; b=${tok##*-}
           case "$a$b" in ''|*[!0-9]*) recem_die "probe_dies: bad die range '$tok'" ;; esac
           [ "$a" -le "$b" ] || recem_die "probe_dies: inverted die range '$tok'"
           i=$a; while [ "$i" -le "$b" ]; do out="$out $i"; i=$((i+1)); done ;;
      *)   case "$tok" in ''|*[!0-9]*) recem_die "probe_dies: bad die index '$tok'" ;; esac
           out="$out $tok" ;;
    esac
  done
  printf '%s' "${out# }"
}
DIES=$(expand_dies "$DIESPEC")
[ -n "$DIES" ] || recem_die "probe_dies: empty die list"

NVIS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
[ "$NVIS" -ge 1 ] || recem_die "probe_dies: nvidia-smi -L lists no GPU - nothing to probe"
for d in $DIES; do
  [ "$d" -lt "$NVIS" ] || recem_die "probe_dies: die $d named but nvidia-smi -L lists only $NVIS dies (0..$((NVIS-1)))"
done

mkdir -p "$OUT" || recem_die "probe_dies: cannot create $OUT"
OUT=$(cd "$OUT" && pwd)

LEDGER="$OUT/die_health.tsv"
LEDGER_HEADER=$'die\tpci_bus_id\tcontext_verdict\tsm_clock_during_run\tengine_smoke_result\tverdict\tts_iso\tsm_count'
if [ -s "$LEDGER" ]; then
  head -1 "$LEDGER" | grep -qx "$LEDGER_HEADER" \
    || recem_die "probe_dies: $LEDGER exists with a foreign header - refusing to append into it"
fi

SKIP=""
if [ -s "$LEDGER" ]; then
  SKIP=$(awk -F'\t' 'NR>1 && $6!="" && $6!="-" {print $1}' "$LEDGER" | sort -un | tr '\n' ' ')
fi
TODO=""
for d in $DIES; do
  case " $SKIP " in *" $d "*) ;; *) TODO="$TODO $d" ;; esac
done
TODO=${TODO# }

printf '=========================================================================\n'
printf ' DIE PROBE   out=%s\n' "$OUT"
printf ' plan        %s\n' "$PLAN"
printf ' toolchain   %s   arch %s\n' "$RECEM_NVCC" "$RECEM_ARCH"
printf ' dies asked  [%s]   already done [%s]   to probe [%s]\n' "$DIES" "${SKIP:-none}" "${TODO:-none}"
printf ' mode        %s, %s-way compile per die\n' "$MODE" "$CPAR"
printf ' degraded    below %s x the device max clock%s\n' "$BOOSTFRAC" \
       "$([ -n "$DEGMHZ" ] && printf ', or never above %s MHz' "$DEGMHZ")"
printf ' started     %s\n' "$(date -Is)"
printf '=========================================================================\n'

if [ -z "$TODO" ]; then
  echo "every named die already has a verdict - nothing to do (resume)"
  [ -s "$LEDGER" ] && { echo; cat "$LEDGER"; }
  exit 0
fi

if [ "$DRY" = 1 ]; then
  echo "--- DRY RUN: no GPU is touched, nothing is written ---"
  echo "would build the context probe: $RECEM_NVCC -O2 -std=c++17 $RECEM_ARCH $OUT/ctxprobe.cu -o $OUT/ctxprobe"
  for d in $TODO; do
    printf 'would probe die %s:\n' "$d"
    printf '   context : CUDA_VISIBLE_DEVICES=%s %s/ctxprobe\n' "$d" "$OUT"
    printf '   clocks  : nvidia-smi -i %s --query-gpu=clocks.sm (0.5 s samples during the run)\n' "$d"
    printf '   smoke   : %s/campaign.sh %s %s/smoke_die%s %s %s\n' "$SELF" "$PLAN" "$OUT" "$d" "$d" "$CPAR"
    printf '   row     : appended to %s\n' "$LEDGER"
  done
  exit 0
fi

[ -s "$LEDGER" ] || printf '%s\n' "$LEDGER_HEADER" > "$LEDGER"
echo $$ > "$OUT/probe_dies.pid"

CTXSRC="$OUT/ctxprobe.cu"
CTXBIN="$OUT/ctxprobe"
cat > "$CTXSRC" <<'CUEOF'
#include <cstdio>
#include <cuda_runtime.h>

static int fail(const char *what, cudaError_t e) {
  std::printf("REFUSED %s rc=%d %s\n", what, (int)e, cudaGetErrorString(e));
  return 2;
}

int main() {
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) return fail("cudaGetDeviceCount", e);
  if (n < 1) { std::printf("REFUSED no visible device\n"); return 2; }
  e = cudaSetDevice(0);
  if (e != cudaSuccess) return fail("cudaSetDevice", e);
  e = cudaFree(0);
  if (e != cudaSuccess) return fail("cudaFree(0)/context", e);
  void *p = nullptr;
  e = cudaMalloc(&p, 1 << 20);
  if (e != cudaSuccess) return fail("cudaMalloc", e);
  e = cudaFree(p);
  if (e != cudaSuccess) return fail("cudaFree", e);
  cudaDeviceProp pr;
  e = cudaGetDeviceProperties(&pr, 0);
  if (e != cudaSuccess) return fail("cudaGetDeviceProperties", e);
  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0) != cudaSuccess) clock_khz = 0;
  std::printf("OK name=%s cc=%d.%d sm_count=%d clock_khz=%d\n",
              pr.name, pr.major, pr.minor, pr.multiProcessorCount, clock_khz);
  return 0;
}
CUEOF

if [ ! -x "$CTXBIN" ] || [ "$CTXSRC" -nt "$CTXBIN" ]; then
  if ! $RECEM_NVCC -O2 -std=c++17 $RECEM_ARCH "$CTXSRC" -o "$CTXBIN" > "$OUT/ctxprobe.buildlog" 2>&1; then
    echo "probe_dies: the context probe FAILED TO COMPILE - this is a toolchain fault, not a die fault." >&2
    echo "--- $OUT/ctxprobe.buildlog ---" >&2
    cat "$OUT/ctxprobe.buildlog" >&2
    exit 3
  fi
fi

probe_one_die() {
  local die=$1
  local dir="$OUT/smoke_die$die"
  local bus ctxout ctxrc ctxv smcount maxclk devmax bar smoke verdict
  local clklog="$OUT/clk_die$die.log"

  bus=$(nvidia-smi -i "$die" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$bus" ] || bus="-"
  devmax=$(nvidia-smi -i "$die" --query-gpu=clocks.max.sm --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
  [ -n "$devmax" ] || devmax=0

  ctxout=$(CUDA_VISIBLE_DEVICES=$die "$CTXBIN" 2>&1); ctxrc=$?
  ctxout=$(printf '%s' "$ctxout" | tr '\t\n' '  ' | cut -c1-300)
  smcount=$(printf '%s' "$ctxout" | grep -oE 'sm_count=[0-9]+' | grep -oE '[0-9]+$')
  [ -n "$smcount" ] || smcount="-"

  if [ "$ctxrc" -ne 0 ]; then
    ctxv="$ctxout"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$die" "$bus" "$ctxv" "-" "SKIPPED (no context)" "refuser" "$(date -Is)" "$smcount" \
      | flock "$LEDGER.lock" -c "cat >> '$LEDGER'"
    printf '  [die %s] REFUSER: %s\n' "$die" "$ctxv"
    return 0
  fi
  ctxv="OK"

  : > "$clklog"
  ( while :; do
      nvidia-smi -i "$die" --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null \
        | tr -dc 0-9 >> "$clklog"
      printf '\n' >> "$clklog"
      sleep 0.5
    done ) &
  local sampler=$!

  mkdir -p "$dir"
  local t0 t1 rc
  t0=$(date +%s)
  "$SELF/campaign.sh" "$PLAN" "$dir" "$die" "$CPAR" > "$dir/campaign.out" 2>&1
  rc=$?
  t1=$(date +%s)

  kill "$sampler" 2>/dev/null
  wait "$sampler" 2>/dev/null

  maxclk=$(awk 'NF && $1+0>m {m=$1+0} END{print m+0}' "$clklog")

  local nclean nbench nvoid nfail
  nclean=$(awk -F'\t' 'NR>1 && $30=="CLEAN"{n++} END{print n+0}' "$dir/legality.tsv" 2>/dev/null)
  nbench=$(awk -F'\t' 'NR>1 && $30=="BENCH"{n++} END{print n+0}' "$dir/bench.tsv" 2>/dev/null)
  nvoid=$( awk -F'\t' 'NR>1 && $30=="VOID-S"{n++} END{print n+0}' "$dir/bench.tsv" 2>/dev/null)
  nfail=$( awk -F'\t' 'NR>1 && $30=="RUN-FAIL"{n++} END{print n+0}' "$dir/bench.tsv" 2>/dev/null)
  : "${nclean:=0}" "${nbench:=0}" "${nvoid:=0}" "${nfail:=0}"

  smoke="rc=$rc clean=$nclean bench=$nbench void-s=$nvoid run-fail=$nfail wall=$((t1-t0))s"

  if [ "$nclean" -eq 0 ] || [ ! -s "$dir/bench.tsv" ]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$die" "$bus" "$ctxv" "$maxclk" "ENGINE-FAIL $smoke" "engine-fail" "$(date -Is)" "$smcount" \
      | flock "$LEDGER.lock" -c "cat >> '$LEDGER'"
    : > "$OUT/.engine_fail.$die"
    printf '  [die %s] ENGINE-FAIL: %s  (see %s/campaign.out)\n' "$die" "$smoke" "$dir"
    return 0
  fi

  bar=$(awk -v m="$devmax" -v f="$BOOSTFRAC" 'BEGIN{printf "%d", m*f}')
  verdict=healthy
  if [ "$nbench" -eq 0 ]; then
    verdict=degraded
  elif [ "$devmax" -gt 0 ] && [ "$maxclk" -lt "$bar" ]; then
    verdict=degraded
  elif [ -n "$DEGMHZ" ] && [ "$maxclk" -le "$DEGMHZ" ]; then
    verdict=degraded
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$die" "$bus" "$ctxv" "$maxclk" "$smoke" "$verdict" "$(date -Is)" "$smcount" \
    | flock "$LEDGER.lock" -c "cat >> '$LEDGER'"
  printf '  [die %s] %-9s clock max %s MHz (device max %s, bar %s)  %s\n' \
    "$die" "$verdict" "$maxclk" "$devmax" "$bar" "$smoke"
}

rm -f "$OUT"/.engine_fail.*
T0=$(date +%s)
if [ "$MODE" = parallel ]; then
  PIDS=""
  for d in $TODO; do probe_one_die "$d" & PIDS="$PIDS $!"; done
  for p in $PIDS; do wait "$p"; done
else
  for d in $TODO; do probe_one_die "$d"; done
fi
T1=$(date +%s)

echo
echo "--- die_health.tsv ---"
cat "$LEDGER"
echo
printf 'probe wall clock: %d s\n' "$((T1-T0))"
awk -F'\t' 'NR>1{c[$6]++} END{printf "verdicts:"; for(k in c) printf " %s=%d", k, c[k]; print ""}' "$LEDGER"

if ls "$OUT"/.engine_fail.* >/dev/null 2>&1; then
  echo
  echo "ENGINE FAULT - one or more dies reported the machinery, not the hardware." >&2
  for f in "$OUT"/.engine_fail.*; do
    d=${f##*.engine_fail.}
    echo "--- die $d: last 40 lines of $OUT/smoke_die$d/campaign.out ---" >&2
    tail -40 "$OUT/smoke_die$d/campaign.out" >&2
  done
  exit 3
fi
exit 0
