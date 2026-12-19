#!/bin/bash
# Sweep for measure_smem_throughput: direction (load, store, mixed) x access width
# (32, 64, 128 bit) x warps per SM x operations in flight.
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
DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$DIR/build/smem_throughput"
OUT="${1:-$DIR/../../../bench/results/smem_throughput}"
MACHINE="${RECEM_MACHINE:-$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$DEV" 2>/dev/null \
  | tr 'A-Z' 'a-z' | grep -oE 'gb[0-9]+|b[0-9]+' | head -1)}"
: "${MACHINE:=unknown}"
CSV="$OUT/results_smem_${MACHINE}.csv"
RAW="$OUT/raw"
CLK="$RAW/sweep.clocks.csv"
REPS=${REPS:-7}
TARGET_CY=${TARGET_CY:-30000000}
GPU="$DEV"
mkdir -p "$RAW"

[ -x "$BIN" ] || { echo "build first: make SM_ARCH=100a NSM=152"; exit 2; }

tenants=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" | wc -l)
if [ "$tenants" -ne 0 ]; then
  echo "REFUSE: $tenants other compute process(es) on GPU $GPU"; nvidia-smi -i "$GPU"; exit 3
fi
"$BIN" probe || exit 3

nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu \
  --format=csv -i "$GPU" -l 1 > "$CLK" 2>/dev/null &
CLKPID=$!
trap 'kill $CLKPID 2>/dev/null' EXIT

if [ ! -f "$CSV" ]; then
  echo "kind,dir,width_b,d,nw,regs,local_b,iters,reps,env_med_Bcy_SM,env_min_Bcy_SM,env_max_Bcy_SM,env_cy_med,wall_ms,gbs_wall,implied_mhz,clk_sm_mhz,bytes_warp_iter,npose,cv_pct,covered_sm,verdict" > "$CSV"
fi

has_row(){
  awk -F, -v dd="$1" -v w="$2" -v d="$3" -v n="$4" \
    'NR>1 && $2==dd && $3==w && $4==d && $5==n {f=1} END{exit f?0:1}' "$CSV"
}
smclk(){ nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits -i "$GPU" | tr -d ' '; }

echo "=== smem bandwidth sweep (GPU $GPU, reps=$REPS, target ${TARGET_CY} cy) -> $CSV ==="
cells=0; skipped=0; absent=0
for op in 0 1 2; do
  dir=$([ "$op" = 0 ] && echo ld || { [ "$op" = 1 ] && echo st || echo mix; })
  for wb in 4 8 16; do
    echo "--- $dir  $((wb*8))-bit  (SM clock $(smclk) MHz) ---"
    for nw in 1 2 4 6 8; do
      for d in 1 2 4 8 16 32; do
        if has_row "$dir" "$((wb*8))" "$d" "$nw"; then skipped=$((skipped+1)); continue; fi
        it=$("$BIN" calibrate "$wb" "$d" "$op" "$nw" "$TARGET_CY" 2>>"$RAW/sweep.stderr.log" \
             | grep -oP 'rec=\K[0-9]+')
        [ -z "$it" ] && it=20000
        row=$("$BIN" run "$wb" "$d" "$op" "$nw" "$it" "$REPS" "$(smclk)" 2>>"$RAW/sweep.stderr.log")
        case "$row" in
          RUN,ABSENT*)
                 echo "  $dir $((wb*8))b nw$nw d$d: ABSENT (not instantiated)";
                 absent=$((absent+1)) ;;
          RUN,*) echo "${row/RUN,/run,}" >> "$CSV"; cells=$((cells+1));
                 echo "  $dir $((wb*8))b nw$nw d$d: $(cut -d, -f10 <<< "$row") B/cy/SM" ;;
          *)     echo "  $dir $((wb*8))b nw$nw d$d: NO ROW ($row)" ;;
        esac
      done
    done
    echo "--- $dir $((wb*8))-bit done (SM clock $(smclk) MHz) ---"
  done
done
echo "=== sweep done: $cells cells measured, $skipped already present, $absent absent (not instantiated) ==="
kill $CLKPID 2>/dev/null
echo "clocks: first $(sed -n 2p "$CLK"), last $(tail -1 "$CLK")"
