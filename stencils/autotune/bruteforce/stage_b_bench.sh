#!/bin/bash
# Stage B: benches the legal configurations of stage A on the GPU.
# Usage: ./stage_b_bench.sh <outdir-of-stage-A> [devices] [parallel-compile]
set -u
SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

OUT=${1:?outdir of stage A}
GPUS=${2:-${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}}
GPUS=${GPUS//,/ }
for _g in $GPUS; do
  case "$_g" in ''|*[!0-9]*) recem_die "device '$_g' is not a non-negative integer" ;; esac
done
PAR=${3:-48}
REPS=${4:-${REPS:-10}}
CSET=${CSET:-config}
KEEP_BINS=${KEEP_BINS:-0}

OUT=$(cd "$OUT" && pwd)
export RECEM_CACHE="$OUT/.cache"; mkdir -p "$RECEM_CACHE" "$OUT/bin"
LEG="$OUT/legality.tsv"; CELLS="$OUT/cells.tsv"
[ -s "$LEG" ]   || recem_die "no legality ledger at $LEG - run stage_a_legality.sh first"
[ -s "$CELLS" ] || recem_die "no cell list at $CELLS - run stage_a_legality.sh first"
BEN="$OUT/bench.tsv"
recem_ledger_init "$BEN"
echo $$ > "$OUT/stage_b.pid"

CLEANL="$OUT/stage_b.clean"; : > "$CLEANL"
DONE=$(recem_done_keys "$BEN")
read -r NC NNOTCLEAN NSKIP <<< "$(awk -F'\t' -v LEG="$LEG" -v DONEF="$DONE" -v OUTF="$CLEANL" '
  FILENAME==LEG  { if (FNR>1) { k=$1; for(i=2;i<=18;i++) k=k"|"$i; cls[k]=$30 } next }
  FILENAME==DONEF{ done[$0]=1; next }
  {
    if ($4 != "-")            { notclean++; next }
    if (cls[$7] != "CLEAN")   { notclean++; next }
    if (($7 "|" $6) in done)  { skip++; next }
    printf "%s\t%s\t%s\t%s\n", $1, $2, $3, $6 > OUTF
    n++
  }
  END { printf "%d %d %d\n", n+0, notclean+0, skip+0 }' "$LEG" "$DONE" "$CELLS")"

echo "=== STAGE B (tuning bench, GPU) ==="
printf "  clean cells to bench : %d   (%d not CLEAN, %d already benched at this domain)\n" \
       "$NC" "$NNOTCLEAN" "$NSKIP"
printf "  mode=bench reps=%s cset=%s  no per-cell gate\n" "$REPS" "$CSET"
printf "  devices              : %s   (ONE shared flock queue, not a static split)\n" "$GPUS"
[ "$NC" -eq 0 ] && { echo "nothing to do"; exit 0; }

recem_build_one() {
  local tree=$1 dt=$2 cell=$3 out=$4 dom=$5
  local d flags h bin log
  d=$(recem_tree_dir "$tree")
  flags=$(recem_cell_flags "$tree" "$dt" "$cell")
  h=$(printf '%s|%s|%s' "$tree" "$dt" "$flags" | md5sum | cut -c1-16)
  bin="$out/bin/$tree.$h"; log="$bin.ptxas.log"
  if [ ! -x "$bin" ] || [ ! -s "$log" ]; then
    ( cd "$d" && $RECEM_NVCC $RECEM_COMMON $RECEM_ARCH $flags main.cu -o "$bin.tmp.$$" $RECEM_LIBS ) \
        > "$log.$$" 2>&1 \
      && { mv -f "$log.$$" "$log"; mv -f "$bin.tmp.$$" "$bin"; } \
      || { rm -f "$bin.tmp.$$" "$log.$$"; return 1; }
  fi
  local st regs spill detail
  IFS=$'\t' read -r st regs spill detail < <(recem_classify_log "$log" 0)
  if [ "$st" != CLEAN ]; then
    recem_row "$tree" "$dt" "$cell" "$dom" - - "$regs" "$spill" - - - - - - "$st" "$detail" \
      | recem_append "$out/bench.tsv"
    return 0
  fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$tree" "$dt" "$cell" "$dom" "$bin" \
    | flock "$out/stage_b.queue.lock" -c "cat >> '$out/stage_b.queue'"
}
export -f recem_build_one recem_cell_flags recem_cell_get recem_cell_extra recem_cell_key recem_row recem_append \
          recem_tree_dir recem_tree_ndim recem_tree_knobs recem_tree_has_knob recem_buf_num recem_sched_num recem_die \
          recem_classify_log recem_ptxas_account
export RECEM_CACHE RECEM_LEDGER_HEADER

echo "  -- phase 1: precompiling $NC binaries at ${PAR}-way (queue built in the same pass) --"
Q="$OUT/stage_b.queue"; : > "$Q"
T0=$(date +%s)
awk -F'\t' -v o="$OUT" '{print $1, $2, $3, o, $4}' "$CLEANL" \
  | xargs -P "$PAR" -L1 bash -c 'recem_build_one "$0" "$1" "$2" "$3" "$4"'
T1=$(date +%s)
NBIN=$(find "$OUT/bin" -maxdepth 1 -type f ! -name '*.ptxas.log' | wc -l)
NVOIDR=$(awk -F'\t' 'NR>1 && $30=="VOID-R"' "$BEN" | wc -l)
printf "     built in %d s (%s binaries, %s)\n" "$((T1-T0))" "$NBIN" "$(du -sh "$OUT/bin" | cut -f1)"
printf "     0-spill law: %s ledger rows are VOID-R and were NOT queued\n" "$NVOIDR"

QSEED=${QSEED:-20260802}
shuf --random-source=<(while :; do printf '%s' "$QSEED"; done) "$Q" > "$Q.shuf" && mv -f "$Q.shuf" "$Q"
NQ=$(wc -l < "$Q")
printf '     queue shuffled with seed %s (breaks the worker/carrier phase lock)\n' "$QSEED"

recem_pop() {
  local q=$1 line
  {
    flock 9
    line=$(head -n1 "$q")
    [ -n "$line" ] && { tail -n +2 "$q" > "$q.next" && mv -f "$q.next" "$q"; }
    printf '%s' "$line"
  } 9>"$q.lock"
}

recem_worker() {
  local die=$1 q=$2 out=$3 line tree dt cell dom bin n=0
  while :; do
    line=$(recem_pop "$q"); [ -z "$line" ] && break
    IFS=$'\t' read -r tree dt cell dom bin <<< "$line"
    local args T o rc clk0 clk1 clk
    args=$(printf '%s' "$dom" | tr 'x' ' ')
    T=$(recem_cell_get "$cell" T 1)
    clk0=$(nvidia-smi -i "$die" --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
    o=$(CUDA_VISIBLE_DEVICES=$die "$bin" $args bench "$REPS" "$T" 0 "$CSET" 2>&1); rc=$?
    clk1=$(nvidia-smi -i "$die" --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9)
    clk=$(( ${clk0:-0} > ${clk1:-0} ? ${clk0:-0} : ${clk1:-0} )); [ "$clk" = 0 ] && clk=-
    local gcf gcv ctas warps rho smem regs spill cls det
    gcf=$( grep -oE 'full-domain +GCells\*step/s: *[0-9.]+'  <<< "$o" | grep -oE '[0-9.]+$' | tail -1)
    gcv=$( grep -oE 'valid-region GCells\*step/s [^:]*: *[0-9.]+' <<< "$o" | grep -oE '[0-9.]+$' | tail -1)
    ctas=$(grep -oE '\-> CTAs/SM>?=[0-9]+' <<< "$o" | grep -oE '[0-9]+$' | tail -1)
    warps=$(grep -oE 'warps/SM>?=[0-9]+'   <<< "$o" | grep -oE '[0-9]+$' | tail -1)
    rho=$(  grep -oE 'rho(_x)?=[0-9.]+'    <<< "$o" | grep -oE '[0-9.]+$' | head -1)
    smem=$( grep -oE 'dyn[= ][0-9]+ B'     <<< "$o" | head -1 | tr -dc 0-9)
    regs=$( grep -oE 'regs/thread=[0-9]+'  <<< "$o" | head -1 | grep -oE '[0-9]+$')
    spill=$(grep -oE 'local\(spill\)=[0-9]+ B' <<< "$o" | head -1 | tr -dc 0-9)
    if [ -n "${gcf:-}" ] && [ "${spill:-0}" -gt 0 ]; then
      cls=VOID-R
      det="0-spill law: runtime banner reports local(spill)=${spill}B on a build the ptxas account passed CLEAN - number recorded, NOT quotable"
    elif [ -n "${gcf:-}" ]; then
      cls=BENCH; det=-
    elif grep -q 'VOID-S' <<< "$o"; then
      cls=VOID-S
      det=$(grep -m1 -oE 'CONFIG ERROR \(VOID-S[^)]*\)[^|]*|\*\*\* VOID-S: OVER \*\*\*.*' <<< "$o" | tr '\t' ' ' | cut -c1-300)
    else
      cls=RUN-FAIL
      det="rc=$rc $(grep -m1 -iE 'error|assert|CUDA' <<< "$o" | tr '\t' ' ' | cut -c1-260)"
    fi
    recem_row "$tree" "$dt" "$cell" "$dom" "$die" "${clk:--}" "${regs:--}" "${spill:--}" \
           "${smem:--}" "${ctas:--}" "${warps:--}" "${rho:--}" "${gcf:--}" "${gcv:--}" \
           "$cls" "${det:--}" | recem_append "$out/bench.tsv"
    n=$((n+1))
    printf '  [die %s #%03d] %-9s f%-2s %-52s %-8s %s\n' \
      "$die" "$n" "$tree" "$([ "$dt" = 1 ] && echo 64 || echo 32)" "$cell" "$cls" "${gcf:-}"
  done
  printf '  [die %s] drained after %d cells\n' "$die" "$n"
}
export -f recem_pop recem_worker
export REPS CSET

recem_mt_append() {
  local f="$OUT/machine_time.tsv"
  [ -s "$f" ] || printf '%s\n%s\n%s\n' \
    '# machine_time.tsv - wall-clock accounting, append-only across resumes.' \
    '# gpu_hours = sum over stage=B rows of span_s * ndie / 3600.  killsafe stops never write campaign_end; stage rows are the accounting source, campaign_* rows are context only.' \
    $'ts_iso\tstage\tt_start\tt_end\tspan_s\tndie\tcells\tnote' >> "$f"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$1" "$2" "$3" "$(( $3 - $2 ))" "$4" "$5" "$6" >> "$f"
}

echo "  -- phase 2: $NQ cells through the shared queue on dies [$GPUS] --"
T2=$(date +%s)
PIDS=""
for g in $GPUS; do
  recem_worker "$g" "$Q" "$OUT" &
  PIDS="$PIDS $!"
done
printf '%s\n' $PIDS > "$OUT/stage_b.workers.pid"
wait $PIDS
T3=$(date +%s)
printf "     benched in %d s (%.2f s/cell wall, %d dies)\n" "$((T3-T2))" \
       "$(awk -v n="$NQ" -v t="$((T3-T2))" 'BEGIN{print (n>0)?t/n:0}')" "$(printf '%s\n' $GPUS | wc -l)"
recem_mt_append B "$T2" "$T3" "$(printf '%s\n' $GPUS | wc -l)" "$NQ" "$(basename "$OUT")"

[ "$KEEP_BINS" = 1 ] || rm -rf "$OUT/bin"

echo
echo "--- die balance (the shared queue keeps both dies fed) ---"
awk -F'\t' 'NR>1 && $20!="-"{n[$20]++;
    if($21!="-"){c[$20]+=$21; m[$20]++;
      if(!($20 in lo) || $21+0 < lo[$20]) lo[$20]=$21+0 }}
  END{for(d in n) printf "  die %s: %5d rows, mean SM clock %.0f MHz (min %d)\n", d, n[d], (m[d]?c[d]/m[d]:0), lo[d]}' "$BEN" | sort
echo
echo "--- carrier x die cross-tab (a static split would put a carrier entirely on one die) ---"
awk -F'\t' 'NR>1 && $20!="-"{k[$12]=1; d[$20]=1; c[$12,$20]++}
  END{printf "  %-8s","carrier"; for(g in d) printf " die%-6s",g; print "";
      for(b in k){printf "  %-8s",b; for(g in d) printf " %-9d",c[b,g]; print ""}}' "$BEN"
echo
echo "--- bench class distribution ---"
awk -F'\t' 'NR>1{c[$30]++} END{for(k in c) printf "  %-9s %6d\n", k, c[k]}' "$BEN" | sort -k2 -rn
echo
echo "--- best cell per (tree,dtype,rad,carrier,sched) ---"
awk -F'\t' 'NR>1 && $30=="BENCH"{k=sprintf("%-9s f%-2s rad%s %-3s %-4s",$1,($2==1?64:32),$3,$12,$13);
    if($28+0>b[k]){b[k]=$28+0; d[k]=sprintf("T%-2s n%-3s x%s y%s z%-3s lead%-3s regs=%-4s ctas=%-2s rho=%-7s dom=%s die%s",
      $4,$5,$6,$7,$8,$9,$22,$25,$27,$19,$20)}}
  END{for(k in b) printf "  %s %s  %10.1f GC*st/s\n", k, d[k], b[k]}' "$BEN" | sort
echo
echo "ledger: $BEN"
