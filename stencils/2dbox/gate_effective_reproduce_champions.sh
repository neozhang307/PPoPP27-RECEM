#!/bin/bash
# Times the best configurations of this tree again on one device.
# Usage: [RECEM_GPU=<n>] ./gate_effective_reproduce_champions.sh [device]
set -u
cd "$(dirname "$0")"
export CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
[ -z "${GATE_DEV:-}" ] || { echo "FATAL: GATE_DEV is retired - use RECEM_GPU=<n>" >&2; exit 2; }
[ -z "${TP_GPU:-}" ]   || { echo "FATAL: TP_GPU is retired - use RECEM_GPU=<n>" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${1:-${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}"
case "$CUDA_VISIBLE_DEVICES" in
  ''|*[!0-9]*) echo "FATAL: device '$CUDA_VISIBLE_DEVICES' is not a non-negative integer" >&2; exit 2 ;;
esac
[ -z "${RECEM_REQUIRE_GPU:-}" ] || [ "$RECEM_REQUIRE_GPU" = "$CUDA_VISIBLE_DEVICES" ] || {
  echo "FATAL: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2
  exit 2; }
DEV="$CUDA_VISIBLE_DEVICES"
echo "device CUDA_VISIBLE_DEVICES=$DEV (PCI_BUS_ID order)"

row() {
  TBS_EV=$1 ./measure_row.sh "$DEV" "$2" "build/$3" "$4" 16384 16384 5 "$5" asym
}

row 1709.5 std_b9_n4_x6y2_t5_tm_ser_o0_M_S192_L0_m1 b9_n4_x6y2_t5_tm_ser_o0_M_S192_L0_m1 anchor   5
row 1818.0 ew_b9_n4_x6y1_t6_rg_ser_o4_M_S384_L0_m1  b9_n4_x6y1_t6_rg_ser_o4_M_S384_L0_m1 ewanchor 6
row 1699.9 std_b9_n4_x6y1_t6_rg_ser_o4_M_S192_L0_m1 b9_n4_x6y1_t6_rg_ser_o4_M_S192_L0_m1 anchor   6
row 1796.3 ew_b9_n4_x6y2_t5_tm_ser_o0_M_S128_L0_m1  b9_n4_x6y2_t5_tm_ser_o0_M_S128_L0_m1 ewanchor 5
row 1705.2 std_b9_n4_x6y2_t5_tm_ser_o0_M_S128_L0_m1 b9_n4_x6y2_t5_tm_ser_o0_M_S128_L0_m1 anchor   5
row 1465.4 std_b9_n4_x6y2_t5_rg_ser_o0_M_S128_L0_m1 b9_n4_x6y2_t5_rg_ser_o0_M_S128_L0_m1 anchor   5
