#!/bin/bash
# Stage A: compiles every configuration of a plan and records which ones are legal.
# Usage: ./stage_a_legality.sh <plan-file> <outdir> [parallel]
set -u
SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

PLAN=${1:?plan file}
OUT=${2:?outdir}
PAR=${3:-48}
KEEP_LOGS=${KEEP_LOGS:-0}

mkdir -p "$OUT/logs"
OUT=$(cd "$OUT" && pwd)
export RECEM_CACHE="$OUT/.cache"; mkdir -p "$RECEM_CACHE"
LED="$OUT/legality.tsv"
recem_ledger_init "$LED"
echo $$ > "$OUT/stage_a.pid"

CELLS="$OUT/cells.tsv"
"$SELF/gen_cells.sh" "$PLAN" > "$CELLS" || recem_die "gen_cells failed"
NTOT=$(wc -l < "$CELLS")

DONE=$(recem_done_keys "$LED")
JOBS="$OUT/stage_a.jobs"; : > "$JOBS"
PREF="$OUT/stage_a.prefilter"; : > "$PREF"
read -r NJOB PRE SKIP <<< "$(awk -F'\t' -v OUT="$OUT" -v JOBS="$JOBS" -v PREF="$PREF" -v DONEF="$DONE" '
  FILENAME==DONEF { done[$0]=1; next }
  {
    if ((($7) "|-") in done) { skip++; next }
    if ($4 != "-") {
      n = split($7, a, "|"); row = a[1]
      for (i = 2; i <= 18; i++) row = row "\t" a[i]
      row = row "\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t-\t" $4 "\t" $5
      print row > PREF
      pre++; next
    }
    print $1, $2, $3, OUT > JOBS
    job++
  }
  END { printf "%d %d %d\n", job+0, pre+0, skip+0 }' "$DONE" "$CELLS")"
[ -s "$PREF" ] && recem_append "$LED" < "$PREF"
rm -f "$PREF"

MAXCELLS=${MAXCELLS:-60000}
if [ "$NJOB" -gt "$MAXCELLS" ]; then
  printf 'campaign: plan expands to %d compiles (~%.1f h at the measured 8.3 compiles/s).\n' \
         "$NJOB" "$(awk -v n="$NJOB" 'BEGIN{print n/8.3/3600}')" >&2
  printf '  Narrow the plan (phase it: geometry first, recipe knobs after - see plans/p1_*.plan)\n' >&2
  printf '  or re-run with MAXCELLS=%d to confirm you mean it.\n' "$NJOB" >&2
  exit 2
fi

recem_stage_a_one() {
  local tree=$1 dt=$2 cell=$3 out=$4
  local d; d=$(recem_tree_dir "$tree")
  local tag; tag="${tree}_f$([ "$dt" = 1 ] && echo 64 || echo 32)_$(printf '%s' "$cell" | tr ';=' '_-')"
  local log="$out/logs/$tag.log"
  local flags; flags=$(recem_cell_flags "$tree" "$dt" "$cell")
  ( cd "$d" && $RECEM_NVCC $RECEM_COMMON $RECEM_ARCH $flags main.cu -o /dev/null $RECEM_LIBS ) > "$log" 2>&1
  local rc=$?
  local st regs spill detail
  IFS=$'\t' read -r st regs spill detail < <(recem_classify_log "$log" "$rc")
  [ "$st" = CLEAN ] && [ "${KEEP_LOGS:-0}" != 1 ] && rm -f "$log"
  recem_row "$tree" "$dt" "$cell" - - - "$regs" "$spill" - - - - - - "$st" "$detail" | recem_append "$out/legality.tsv"
}
export -f recem_stage_a_one recem_cell_flags recem_cell_get recem_cell_extra recem_cell_key recem_row \
          recem_classify_log recem_ptxas_account recem_append recem_tree_dir recem_tree_ndim recem_tree_knobs \
          recem_tree_has_knob recem_buf_num recem_sched_num recem_die
export RECEM_CACHE KEEP_LOGS RECEM_LEDGER_HEADER

recem_mt_append() {
  local f="$OUT/machine_time.tsv"
  [ -s "$f" ] || printf '%s\n%s\n%s\n' \
    '# machine_time.tsv - wall-clock accounting, append-only across resumes.' \
    '# gpu_hours = sum over stage=B rows of span_s * ndie / 3600.  killsafe stops never write campaign_end; stage rows are the accounting source, campaign_* rows are context only.' \
    $'ts_iso\tstage\tt_start\tt_end\tspan_s\tndie\tcells\tnote' >> "$f"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$1" "$2" "$3" "$(( $3 - $2 ))" "$4" "$5" "$6" >> "$f"
}

echo "=== STAGE A (legality map, CPU only) ==="
printf "  plan        : %s\n  cells       : %d  (%d prefiltered, %d already in ledger)\n" \
       "$PLAN" "$NTOT" "$PRE" "$SKIP"
printf "  to compile  : %d  at %d-way parallel\n  arch        : %s\n  ledger      : %s\n" \
       "$NJOB" "$PAR" "$RECEM_ARCH" "$LED"
T0=$(date +%s)
[ "$NJOB" -gt 0 ] && xargs -a "$JOBS" -P "$PAR" -L1 bash -c 'recem_stage_a_one "$0" "$1" "$2" "$3"'
T1=$(date +%s)
printf "  wall clock  : %d s  (%s compiles, %.1f compiles/s)\n" \
       "$((T1-T0))" "$NJOB" "$(awk -v n="$NJOB" -v t="$((T1-T0))" 'BEGIN{print (t>0)?n/t:n}')"
recem_mt_append A "$T0" "$T1" 0 "$NJOB" "$(basename "$PLAN")"

echo
echo "--- class distribution (this ledger, all rows) ---"
awk -F'\t' 'NR>1{c[$30]++; n++} END{for(k in c) printf "  %-11s %6d  %5.1f%%\n", k, c[k], 100*c[k]/n}' "$LED" | sort -k2 -rn
echo
echo "--- CLEAN cells per (tree,dtype,carrier,radius): count / deepest T / min regs ---"
awk -F'\t' 'NR>1 && $30=="CLEAN"{k=$1" f"($2==1?64:32)" "$12" rad"$3; n[k]++;
    if($4+0>d[k]) d[k]=$4+0; if(!(k in r) || $22+0<r[k]) r[k]=$22+0}
  END{for(k in n) printf "  %-26s %5d cells  deepest T=%-3d  min regs=%d\n", k, n[k], d[k], r[k]}' "$LED" | sort
echo
echo "--- VOID-R (the register wall): spill bytes seen ---"
awk -F'\t' 'NR>1 && $30=="VOID-R"{k=$1" f"($2==1?64:32)" "$12" rad"$3; n[k]++; s+=$23;
    if($23+0>mx[k]) mx[k]=$23+0} END{for(k in n) printf "  %-26s %5d cells, max spill %d B\n", k, n[k], mx[k]}' "$LED" | sort
echo
echo "--- distinct refusal texts (VOID-T / VOID-ALLOC / VOID-S), top 12 ---"
awk -F'\t' 'NR>1 && $30 ~ /^VOID-(T|ALLOC|S)$/{c[$31]++} END{for(k in c) printf "%6d  %s\n", c[k], k}' "$LED" \
  | sort -rn | head -12
echo
echo "ledger: $LED"
