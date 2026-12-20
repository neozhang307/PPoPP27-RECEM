#!/bin/bash
# Checks with ncu that the timed kernel executes the number of loads and stores the
# bandwidth is computed from.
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
NCU=${NCU:-$(ls /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu \
                /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/compilers/bin/ncu 2>/dev/null | head -1)}
OUT="${1:-$DIR/../../../bench/results/smem_throughput}"
NSM=${NSM:-148}
RA=20; RB=60
mkdir -p "$OUT"
CSV="$OUT/counts_gate_smem.csv"; LOG="$OUT/counts_gate_smem.log"
echo "width_b,d,dir,nw,metric,expect_delta,t1,t2,t3,gate" > "$CSV"
: > "$LOG"

METRICS=smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum

collect(){
  "$NCU" --csv --metrics "$METRICS" "$BIN" count "$1" "$2" "$3" "$4" "$5" 2>>"$LOG" \
    | awk -F'","' 'NF>3 { n=$(NF-2); v=$NF; gsub(/[",]/,"",v);
                          if (n ~ /^(smsp|l1tex)__/ && v ~ /^[0-9]+$/) print n, v }'
}
pick(){ awk -v m="$2" '$1==m {print $2}' <<< "$1"; }

fail=0
gate_cell(){
  local wb=$1 d=$2 op=$3 nw=$4
  local ew=$((wb/4))
  local nld=$d nst=$d
  [ "$op" = 1 ] && nld=0
  [ "$op" = 0 ] && nst=0
  local base=$(( NSM*nw*(RB-RA) ))
  local e_ld=$(( base*nld ))     e_st=$(( base*nst ))
  local e_ldwf=$(( e_ld*ew ))    e_stwf=$(( e_st*ew ))
  local -a dl=() ds=() wl=() ws=() cf=()
  local t a b
  for t in 1 2 3; do
    a=$(collect "$wb" "$d" "$op" "$nw" "$RA")
    b=$(collect "$wb" "$d" "$op" "$nw" "$RB")
    dl+=( $(( $(pick "$b" smsp__sass_inst_executed_op_shared_ld.sum) - $(pick "$a" smsp__sass_inst_executed_op_shared_ld.sum) )) )
    ds+=( $(( $(pick "$b" smsp__sass_inst_executed_op_shared_st.sum) - $(pick "$a" smsp__sass_inst_executed_op_shared_st.sum) )) )
    wl+=( $(( $(pick "$b" l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum) - $(pick "$a" l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum) )) )
    ws+=( $(( $(pick "$b" l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum) - $(pick "$a" l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum) )) )
    cf+=( $(( $(pick "$b" l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum) \
            + $(pick "$b" l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum) )) )
    echo "wb$wb d$d op$op nw$nw t$t: ld=${dl[-1]} st=${ds[-1]} ldwf=${wl[-1]} stwf=${ws[-1]} conflicts=${cf[-1]}" >> "$LOG"
  done
  local band=$(( (e_ldwf+e_stwf)/1000 ))
  emit(){
    local m=$1 e=$2 tol=$3 g=PASS v
    for v in "$4" "$5" "$6"; do
      [ "$v" -ge $(( e-tol )) ] && [ "$v" -le $(( e+tol )) ] || { g=FAIL; fail=1; }
    done
    echo "$wb,$d,$(case $op in 0) echo ld;; 1) echo st;; *) echo mix;; esac),$nw,$m,$e,$4,$5,$6,$g" >> "$CSV"
    printf 'GATE %3sb d%-2s nw%s %-16s expect %-9s got %s/%s/%s -> %s%s\n' \
           "$wb" "$d" "$nw" "$m" "$e" "$4" "$5" "$6" "$g" \
           "$([ "$tol" -gt 0 ] && echo " (band +-$tol)")"
  }
  emit shared_ld_ops   "$e_ld"   0      "${dl[@]}"
  emit shared_st_ops   "$e_st"   0      "${ds[@]}"
  emit shared_ld_wf    "$e_ldwf" "$band" "${wl[@]}"
  emit shared_st_wf    "$e_stwf" "$band" "${ws[@]}"
  emit bank_conflicts  0         "$band" "${cf[@]}"
}

echo "=== dynamic count gate (device $DEV, NSM=$NSM, iters $RA vs $RB) -> $CSV ==="
gate_cell 4 1 0 1
gate_cell 4 16 0 8
gate_cell 4 8 1 6
gate_cell 8 4 0 8
gate_cell 8 8 1 8
gate_cell 16 4 0 8
gate_cell 16 4 1 8
gate_cell 16 2 2 8
gate_cell 4 8 2 8
echo "== gate rows: $(( $(wc -l < "$CSV") - 1 )), FAIL: $(grep -c FAIL "$CSV" || true) =="
exit $fail
