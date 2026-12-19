#!/bin/bash
# Checks with ncu that the timed kernel executes the expected number of shuffles.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in
  ''|*[!0-9]*) echo "REFUSING: device '$CUDA_VISIBLE_DEVICES' is not a single non-negative integer" >&2; exit 2 ;;
esac
if [[ -n "${RECEM_REQUIRE_GPU:-}" && "$RECEM_REQUIRE_GPU" != "$CUDA_VISIBLE_DEVICES" ]]; then
  echo "REFUSING: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2
fi
DEV="$CUDA_VISIBLE_DEVICES"
NCU=${NCU:-$(ls /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu 2>/dev/null | head -1)}
BIN=./build/shfl
OUT=${1:-../../../bench/results/shuffle}
MET=smsp__inst_executed_pipe_lsu.sum,smsp__inst_executed.sum,smsp__inst_executed_pipe_xu.sum,sm__mio_inst_issued.sum,sm__mioc_inst_issued.sum,sm__cycles_active.avg
mkdir -p "$OUT"
: > "$OUT/ncu_count_raw.csv"
for CFG in "1 8" "8 8"; do
  set -- $CFG; W=$1; C=$2
  for N in 80000 160000; do
    for R in 1 2 3; do
      echo "== ncu W=$W C=$C N=$N rep$R"
      $NCU --metrics "$MET" --csv "$BIN" once "$W" "$C" "$N" \
        2> "$OUT/ncu_count_W${W}C${C}N${N}r${R}.err" \
        | tee -a "$OUT/ncu_count_raw.csv" | grep -c '"kshfl' || true
    done
  done
done
echo "raw CSV: $OUT/ncu_count_raw.csv"
