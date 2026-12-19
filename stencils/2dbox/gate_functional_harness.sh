#!/usr/bin/env bash
# Runs the timing modes of the harness once to check that they work. Not a performance run.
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
OUT=results/smoke
rm -rf "$OUT"; mkdir -p "$OUT"
SUM="$OUT/SUMMARY.txt"
NP=0; NF=0; FAILED=""
say() { printf '%s\n' "$*"; printf '%s\n' "$*" >> "$SUM"; }

say "=============================================================================="
say " 2dbox functional smoke (bench/anchor/EW)   $(date -Iseconds)"
say " device CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (PCI_BUS_ID order)   host $(hostname)"
say " CORRECTNESS-ONLY run: the rates printed below are NOT deliverables."
say "=============================================================================="
nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm --format=csv,noheader >> "$SUM" 2>&1 || true

smoke() {
  local name="$1" bin="$2" mode="$3" nx="$4" ny="$5" reps="$6" T="$7" cs="$8"
  local lg="$OUT/${name}.log"
  if [ ! -x "$bin" ]; then say "  [FAIL] $name : binary $bin missing (run make all first)"; NF=$((NF+1)); FAILED="$FAILED $name"; return; fi
  { echo "# cmd: $bin $nx $ny $mode $reps $T 0 $cs"; echo "# dev: $CUDA_VISIBLE_DEVICES"; } > "$lg"
  "$bin" "$nx" "$ny" "$mode" "$reps" "$T" 0 "$cs" 20260730 12345 >> "$lg" 2>&1
  local rc=$? ok=1 why="" note=""
  [ "$rc" = "0" ] || { ok=0; why="rc=$rc"; }

  if [ "$ok" = "1" ] && [ "${mode:0:2}" = "ew" ]; then
    local ewl; ewl=$(grep -oE 'EW: SMs=[0-9]+ \(queried\) SX=[0-9]+ YSEG=[0-9]+ -> kx=[0-9]+ ky=[0-9]+ tiles=[0-9]+ \(%[0-9]+ = [0-9]+\) -> domain [0-9]+x[0-9]+' "$lg" | head -1)
    if [ -z "$ewl" ]; then ok=0; why="EW construction line missing";
    else
      local SX YS kx ky tiles mod dom dnx dny nsm
      SX=$(  sed -E 's/.*SX=([0-9]+).*/\1/'    <<<"$ewl"); YS=$(sed -E 's/.*YSEG=([0-9]+).*/\1/' <<<"$ewl")
      kx=$(  sed -E 's/.*kx=([0-9]+).*/\1/'    <<<"$ewl"); ky=$(sed -E 's/.*ky=([0-9]+).*/\1/'   <<<"$ewl")
      tiles=$(sed -E 's/.*tiles=([0-9]+).*/\1/' <<<"$ewl"); mod=$(sed -E 's/.*%[0-9]+ = ([0-9]+).*/\1/' <<<"$ewl")
      nsm=$(sed -E 's/.*SMs=([0-9]+).*/\1/' <<<"$ewl")
      dom=$(sed -E 's/.*domain ([0-9]+x[0-9]+).*/\1/' <<<"$ewl"); dnx=${dom%x*}; dny=${dom#*x}
      if [ "$mod" != "0" ];                 then ok=0; why="EW tiles=$tiles not a multiple of the queried $nsm SMs (%$nsm=$mod)"; fi
      if [ -z "$nsm" ] || [ "$nsm" -le 0 ] 2>/dev/null; then ok=0; why="EW line reports no queried SM count"; fi
      if [ $((kx*ky)) -ne "$tiles" ];       then ok=0; why="EW tiles!=kx*ky"; fi
      if [ $((kx*SX)) -ne "$dnx" ] || [ $((ky*YS)) -ne "$dny" ]; then ok=0; why="EW domain != kx*SX x ky*YSEG"; fi
      note="EW SMs=$nsm kx=$kx ky=$ky tiles=$tiles ${dnx}x${dny}"
    fi
  fi

  case "$mode" in
    *bench|*anchor)
      if [ "$ok" = "1" ]; then
        local dom rnx rny RADV TT er full valid vx vy
        dom=$(grep -oE '=== tbs2d [a-z0-9_]+ : [0-9]+x[0-9]+' "$lg" | head -1 | awk '{print $5}')
        rnx=${dom%x*}; rny=${dom#*x}
        RADV=$(grep -oE 'RAD=[0-9]+' "$lg" | head -1 | cut -d= -f2)
        TT=$(grep -oE 'mode=[a-z_0-9]+ T=[0-9]+' "$lg" | head -1 | grep -oE 'T=[0-9]+' | cut -d= -f2)
        full=$( grep -oE 'full-domain  GCells\*step/s: [0-9.]+'        "$lg" | head -1 | awk '{print $NF}')
        valid=$(grep -oE 'valid-region GCells\*step/s \([0-9]+x[0-9]+\): [0-9.]+' "$lg" | head -1 | awk '{print $NF}')
        vx=$(grep -oE 'valid-region GCells\*step/s \([0-9]+x[0-9]+\)' "$lg" | head -1 | grep -oE '\([0-9]+x[0-9]+\)' | tr -d '()')
        vy=${vx#*x}; vx=${vx%x*}
        if [ -z "$full" ] || [ -z "$valid" ] || [ -z "$rnx" ] || [ -z "$TT" ]; then ok=0; why="dual-metric lines missing/unparsable";
        else
          er=$((RADV*TT))
          [ "$vx" = "$((rnx-2*er))" ] || { ok=0; why="printed valid nx=$vx != n-2*R*T=$((rnx-2*er))"; }
          [ "$vy" = "$((rny-2*er))" ] || { ok=0; why="printed valid ny=$vy != n-2*R*T=$((rny-2*er))"; }
          if [ "$ok" = "1" ]; then
            local rel; rel=$(awk -v f="$full" -v v="$valid" -v a="$rnx" -v b="$rny" -v c="$vx" -v d="$vy" \
                             'BEGIN{ if(v<=0||c<=0||d<=0){print 9;exit} m=(a*b)/(c*d); r=f/v; print (r>m? r/m : m/r)-1 }')
            awk -v r="$rel" 'BEGIN{exit !(r<0.01)}' || { ok=0; why="dual-metric ratio off by $rel (want the cell-count ratio)"; }
            note="${note:+$note }valid=${vx}x${vy} ratio-ok"
          fi
        fi
      fi
      ;;
  esac
  if [ "$ok" = "1" ] && [ "${mode: -6}" = "anchor" ]; then
    local al inner ms1 nsp need sl smin slaw srz
    al=$(grep -oE 'anchor: single-launch [0-9.]+ ms -> inner=[0-9]+ launches/span \(>=100 ms\), spans=[0-9]+' "$lg" | head -1)
    sl=$(grep -oE 'anchor: spans_ms min=[0-9.]+ med=[0-9.]+ max=[0-9.]+ law>=[0-9.]+ resizes=[0-9]+ LAW=[A-Z]+' "$lg" | head -1)
    if [ -z "$al" ]; then ok=0; why="anchor span-sizing line missing";
    elif [ -z "$sl" ]; then ok=0; why="anchor MEASURED-span line missing (the >=100 ms law is unverifiable)";
    else
      ms1=$(sed -E 's/.*single-launch ([0-9.]+) ms.*/\1/' <<<"$al")
      inner=$(sed -E 's/.*inner=([0-9]+).*/\1/' <<<"$al"); nsp=$(sed -E 's/.*spans=([0-9]+).*/\1/' <<<"$al")
      smin=$(sed -E 's/.*spans_ms min=([0-9.]+).*/\1/' <<<"$sl")
      slaw=$(sed -E 's/.*LAW=([A-Z]+).*/\1/' <<<"$sl")
      srz=$(sed -E 's/.*resizes=([0-9]+).*/\1/' <<<"$sl")
      need=$(awk -v m="$ms1" 'BEGIN{printf "%d", (m*1<=0)?1:int(100.0/m)+((100.0/m)>int(100.0/m)?1:0)}')
      awk -v s="$smin" 'BEGIN{exit !(s+0 >= 100.0)}' || { ok=0; why="shortest MEASURED span ${smin} ms < 100 ms - protocol violation"; }
      [ "$slaw" = "PASS" ]    || { ok=0; why="binary reports anchor LAW=$slaw"; }
      [ "$inner" -ge "$((need-1))" ] || { ok=0; why="anchor inner=$inner << ceil(100ms/${ms1}ms)=$need - sizing broken, not rounding"; }
      [ "$nsp" -ge 5 ]        || { ok=0; why="anchor spans=$nsp < 5 (median-of-5 protocol)"; }
      note="${note:+$note }inner=$inner spans=$nsp span_min=${smin}ms resizes=$srz"
    fi
  fi
  case "$mode" in
    *check)
      if [ "$ok" = "1" ]; then
        grep -q 'VERDICT: PASS' "$lg" || { ok=0; why="no VERDICT: PASS on the constructed domain"; }
        note="${note:+$note }$(grep -oE 'max_rel_err=[0-9.e+-]+' "$lg" | head -1)"
      fi ;;
  esac

  if [ "$ok" = "1" ]; then NP=$((NP+1)); say "  [ ok ] $name : $mode rc=0 $note";
  else NF=$((NF+1)); FAILED="$FAILED $name"; say "  [FAIL] $name : $why  (log $lg)"; fi
}

O0_T2=$BUILD/p9_n4_x8y8_t2_rg_ser_o0_L0_m2
O0_T3=$BUILD/p9_n4_x8y8_t3_rg_ser_o0_L0_m2
O0_T5=$BUILD/p9_n4_x8y8_t5_rg_ser_o0_L0_m1
O0_T8=$BUILD/p9_n4_x8y8_t8_rg_ser_o0_L0_m1
O4_T2=$BUILD/p9_n4_x8y8_t2_rg_ser_o4_L0_m2
O4_T8=$BUILD/p9_n4_x8y8_t8_rg_ser_o4_L0_m1
MY_T8=$BUILD/p9_n4_x8y8_t8_rg_ser_o0_M_L0_m1

say ""
say "--- o0 base cell (T=2): all five non-check modes ------------------------------------------"
smoke o0t2_bench    "$O0_T2" bench    2048 2048 3 2 asym
smoke o0t2_anchor   "$O0_T2" anchor   2048 2048 5 2 asym
smoke o0t2_ewcheck  "$O0_T2" ewcheck  1024 4096 1 2 asym
smoke o0t2_ewbench  "$O0_T2" ewbench  1024 4096 3 2 asym
smoke o0t2_ewanchor "$O0_T2" ewanchor 1024 4096 5 2 asym

say ""
say "--- the remaining gate T cells (odd T=3, T=5, benchmark T=8) ------------------------------"
smoke o0t3_anchor   "$O0_T3" anchor   2048 2048 5 3 rand
smoke o0t3_ewcheck  "$O0_T3" ewcheck  1024 4096 1 3 rand
smoke o0t5_anchor   "$O0_T5" anchor   2048 2048 5 5 randpc
smoke o0t5_ewcheck  "$O0_T5" ewcheck  1024 4096 1 5 randpc
smoke o0t8_bench    "$O0_T8" bench    2048 2048 3 8 poisson
smoke o0t8_anchor   "$O0_T8" anchor   2048 2048 5 8 poisson
smoke o0t8_ewcheck  "$O0_T8" ewcheck  1024 4096 1 8 poisson

say ""
say "--- the o4 op-form on the same paths, plus MERGE_Y ---------------------------------"
smoke o4t2_bench    "$O4_T2" bench    2048 2048 3 2 asym
smoke o4t2_ewanchor "$O4_T2" ewanchor 1024 4096 5 2 asym
smoke o4t8_anchor   "$O4_T8" anchor   2048 2048 5 8 poisson
smoke o4t8_ewcheck  "$O4_T8" ewcheck  1024 4096 1 8 poisson
smoke myt8_anchor   "$MY_T8" anchor   2048 2048 5 8 asym
smoke myt8_ewcheck  "$MY_T8" ewcheck  1024 4096 1 8 asym

say ""
say "--- the rate lines, for the record ONLY (never a deliverable) -----------------------------"
NRATE=0
for f in "$OUT"/*.log; do
  r=$(grep -hoE '(full-domain|valid-region)[[:space:]]+GCells\*step/s[^:]*: [0-9.]+' "$f" | tr '\n' ' ')
  if [ -n "$r" ]; then
    NRATE=$((NRATE+1))
    n=$(grep -cE '(full-domain|valid-region)[[:space:]]+GCells\*step/s' "$f")
    [ "$n" = "2" ] || { say "  [FAIL] rate-listing/$(basename "$f" .log) : $n rate lines, expected 2 (dual metric)"; NF=$((NF+1)); FAILED="$FAILED rate-listing"; }
    say "  [not-a-deliverable] $(basename "$f" .log) : $r"
  fi
done
say "  ($NRATE bench/anchor logs listed; the check-only logs print no rate, as expected)"

say ""
say "=============================================================================="
say " SMOKE SUMMARY   pass=$NP  FAIL=$NF   ->  $([ "$NF" = "0" ] && echo 'FUNCTIONAL SMOKE GREEN' || echo "FAILED:$FAILED")"
say " Reminder: no number above is a performance result (correctness-only run)."
say "=============================================================================="
[ "$NF" = "0" ] || exit 1
