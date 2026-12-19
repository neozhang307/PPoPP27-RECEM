#!/bin/bash
# Benches the best configurations of a finished search again, each one on its own
# exact-fill domain.
set -uo pipefail

SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

OUT=${1:?outdir of a completed stage-B campaign}; shift
DEVS=""
case "${1:-}" in ''|--*) ;; *) DEVS=$1; shift ;; esac

BAND=0.10
METRIC=valid
SMS=
PROBEDIR=
TAG=xfill
PAR=48
DRY=0
DERIVE_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --band)      BAND=${2:?--band needs a fraction}; shift ;;
    --metric)    METRIC=${2:?--metric needs valid|full}; shift ;;
    --sms)       SMS=${2:?--sms needs a count}; shift ;;
    --probe-dir) PROBEDIR=${2:?--probe-dir needs a directory}; shift ;;
    --tag)       TAG=${2:?--tag needs a name}; shift ;;
    --parallel)  PAR=${2:?--parallel needs a number}; shift ;;
    --dry-run)     DRY=1 ;;
    --derive-only) DERIVE_ONLY=1 ;;
    *) recem_die "rebench_xfill: unknown argument '$1'" ;;
  esac
  shift
done

[ -d "$OUT" ] || recem_die "rebench_xfill: no such campaign dir: $OUT"
OUT=$(cd "$OUT" && pwd)
BEN="$OUT/bench.tsv"; LEG="$OUT/legality.tsv"
[ -s "$BEN" ] || recem_die "rebench_xfill: no bench ledger at $BEN - stage B has not run here"
[ -s "$LEG" ] || recem_die "rebench_xfill: no legality ledger at $LEG"
head -1 "$BEN" | grep -q '^tree' || recem_die "rebench_xfill: $BEN has a foreign header"
head -1 "$LEG" | grep -q '^tree' || recem_die "rebench_xfill: $LEG has a foreign header"
[ -x "$SELF/stage_b_bench.sh" ] || recem_die "rebench_xfill: engine stage_b_bench.sh missing at $SELF"
[ -r "$RECEM_ASSETS/exact_fill.py" ] || recem_die "rebench_xfill: exact_fill.py missing at $RECEM_ASSETS"
[ -x "$SELF/gen_cells.sh" ]     || recem_die "rebench_xfill: gen_cells.sh missing at $SELF"
command -v python3 >/dev/null 2>&1 || recem_die "rebench_xfill: python3 not on PATH (exact_fill.py needs it)"

case "$METRIC" in valid) MCOL=29 ;; full) MCOL=28 ;; *) recem_die "rebench_xfill: --metric must be valid or full, got '$METRIC'" ;; esac
case "$BAND" in ''|*[!0-9.]*) recem_die "rebench_xfill: --band must be a fraction, got '$BAND'" ;; esac
awk -v b="$BAND" 'BEGIN{ if (b+0 < 0 || b+0 >= 1) exit 1 }' \
  || recem_die "rebench_xfill: --band must satisfy 0 <= band < 1, got '$BAND'"
case "$PAR" in ''|*[!0-9]*) recem_die "rebench_xfill: --parallel must be an integer, got '$PAR'" ;; esac

if [ -s "$OUT/stage_b.pid" ] && kill -0 "$(cat "$OUT/stage_b.pid")" 2>/dev/null; then
  recem_die "rebench_xfill: the parent campaign's stage B (pid $(cat "$OUT/stage_b.pid")) is still running - wait for it"
fi

if [ -z "$SMS" ] && [ -n "$PROBEDIR" ]; then
  SMS=$(awk -F'\t' 'NR>1 && $8 ~ /^[0-9]+$/ {print $8}' "$PROBEDIR/die_health.tsv" 2>/dev/null | sort -un | tail -1)
  [ -n "$SMS" ] || recem_die "rebench_xfill: --probe-dir $PROBEDIR carries no sm_count - run probe_dies.sh there first"
  NDISTINCT=$(awk -F'\t' 'NR>1 && $8 ~ /^[0-9]+$/ {print $8}' "$PROBEDIR/die_health.tsv" | sort -u | wc -l)
  [ "$NDISTINCT" -le 1 ] || recem_die "rebench_xfill: $PROBEDIR reports $NDISTINCT different SM counts - name one with --sms"
fi
[ -n "$SMS" ] || recem_die "rebench_xfill: SM count unknown. Give --sms <n>, or --probe-dir <probe_dies.sh outdir>.
  It is NOT defaulted: exact_fill.py's own default is 152 (GB200), which is the wrong machine here
  and would silently produce domains that miss the wave law."
case "$SMS" in ''|*[!0-9]*) recem_die "rebench_xfill: --sms must be a positive integer, got '$SMS'" ;; esac

XD="$OUT/$TAG"
mkdir -p "$XD" || recem_die "rebench_xfill: cannot create $XD"

export RECEM_CACHE="$XD/.cache"; mkdir -p "$RECEM_CACHE"

BANDF="$XD/band.tsv"
awk -F'\t' -v OFS='\t' -v M="$MCOL" -v B="$BAND" '
  NR==1 { next }
  $30=="BENCH" && $M+0>0 {
    g = $1 "|" $2 "|" $3 "|" $12
    rows[++n] = $0; grp[n] = g; val[n] = $M+0
    if (!(g in best) || $M+0 > best[g]) best[g] = $M+0
  }
  END {
    for (i = 1; i <= n; i++)
      if (val[i] >= (1 - B) * best[grp[i]]) print grp[i], val[i], best[grp[i]], rows[i]
  }' "$BEN" | sort -t$'\t' -k1,1 -k2,2gr > "$BANDF"

NBAND=$(wc -l < "$BANDF")
NGRP=$(cut -f1 "$BANDF" | sort -u | wc -l)
NBENCH=$(awk -F'\t' 'NR>1 && $30=="BENCH"{n++} END{print n+0}' "$BEN")

printf '=========================================================================\n'
printf ' XFILL RE-BENCH   campaign=%s\n' "$OUT"
printf ' band             %s of the group best by %s (ledger column %s)\n' "$BAND" "$METRIC" "$MCOL"
printf ' groups           %d  (tree, dtype, rad, carrier)\n' "$NGRP"
printf ' band cells       %d of %d BENCH rows\n' "$NBAND" "$NBENCH"
printf ' exact_fill --sms %s%s\n' "$SMS" "$([ -n "$PROBEDIR" ] && printf ' (probed from %s)' "$PROBEDIR")"
printf ' side dir         %s\n' "$XD"
printf '=========================================================================\n'
[ "$NBAND" -gt 0 ] || recem_die "rebench_xfill: the band is empty - no BENCH row carries a positive $METRIC throughput"

DOMS="$XD/xfill_domains.tsv"
DOMH=$'key\ttree\tdtype\tdomain\tsms\tverdict\txf_args'
if [ -s "$DOMS" ]; then
  head -1 "$DOMS" | grep -qx "$DOMH" || recem_die "rebench_xfill: $DOMS has a foreign header"
elif [ "$DRY" != 1 ]; then
  printf '%s\n' "$DOMH" > "$DOMS"
fi

PLANDIR="$XD/plans"; mkdir -p "$PLANDIR"
CELLS="$XD/cells.tsv"; : > "$CELLS.new"

derive_one() {
  local grp=$1; shift
  local tree=$1 dtype=$2 rad=$3 T=$4 nwarp=$5 rtx=$6 rty=$7 rtz=$8 lead=$9
  shift 9
  local zseg=$1 yseg=$2 buf=$3 sched=$4 opform=$5 ring_pack=$6 tm_seg=$7 mincta=$8 extra=$9
  shift 9
  local ctas=$1 key=$2
  local _pair

  local A="--tree $tree --rad $rad --T $T --rtx $rtx --rty $rty --nwarp $nwarp --sms $SMS --top 1 --emit"
  [ "$rtz"  != "-" ] && A="$A --rtz $rtz"
  [ "$zseg" != "-" ] && A="$A --zseg $zseg"
  [ "$yseg" != "-" ] && A="$A --yseg $yseg"
  [ "$dtype" = 1 ]   && A="$A --f64"
  case "$extra" in *warp_halo=1*) A="$A --warp-halo 1" ;; esac
  [ "$ctas" != "-" ] && [ "$ctas" != "0" ] && A="$A --ctas $ctas"
  case "$tree" in
    3d*) A="$A --target-cube 640" ;;
    *)   A="$A --target-cube 16384 --max-n 40000" ;;
  esac

  local dom rc
  dom=$(python3 "$RECEM_ASSETS/exact_fill.py" $A 2>"$XD/xf_err.$$" | head -1); rc=$?
  dom=$(printf '%s' "$dom" | tr -s ' ' | sed 's/^ *//; s/ *$//' | tr ' ' 'x')
  if [ -z "$dom" ]; then
    local why; why=$(head -2 "$XD/xf_err.$$" | tr '\t\n' '  ' | cut -c1-200)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$key" "$tree" "$dtype" "-" "$SMS" "XF-NONE rc=$rc ${why:--}" "$A" >> "$DOMS"
    rm -f "$XD/xf_err.$$"
    printf '  [xf] %-9s f%-2s rad%s %-3s  NO DOMAIN (%s)\n' \
      "$tree" "$([ "$dtype" = 1 ] && echo 64 || echo 32)" "$rad" "$buf" "${why:-tool emitted nothing}" >&2
    return 0
  fi
  rm -f "$XD/xf_err.$$"

  local plan="$PLANDIR/$(printf '%s' "$key" | md5sum | cut -c1-16).plan"
  {
    printf '# generated by rebench_xfill.sh -- one band cell at its own exact-fill domain\n'
    printf '# source key: %s\n' "$key"
    printf 'TREE   %s\n' "$tree"
    printf 'DTYPE  %s\n' "$dtype"
    printf 'DOMAIN %s\n' "$dom"
    printf 'AXIS rad %s\n' "$rad"
    printf 'AXIS T %s\n' "$T"
    [ "$nwarp"     != "-" ] && printf 'AXIS nwarp %s\n' "$nwarp"
    [ "$rtx"       != "-" ] && printf 'AXIS rtx %s\n' "$rtx"
    [ "$rty"       != "-" ] && printf 'AXIS rty %s\n' "$rty"
    [ "$rtz"       != "-" ] && printf 'AXIS rtz %s\n' "$rtz"
    [ "$lead"      != "-" ] && printf 'AXIS lead %s\n' "$lead"
    [ "$zseg"      != "-" ] && printf 'AXIS zseg %s\n' "$zseg"
    [ "$yseg"      != "-" ] && printf 'AXIS yseg %s\n' "$yseg"
    [ "$buf"       != "-" ] && printf 'AXIS buf %s\n' "$buf"
    [ "$sched"     != "-" ] && printf 'AXIS sched %s\n' "$sched"
    [ "$opform"    != "-" ] && printf 'AXIS opform %s\n' "$opform"
    [ "$ring_pack" != "-" ] && printf 'AXIS ring_pack %s\n' "$ring_pack"
    [ "$tm_seg"    != "-" ] && printf 'AXIS tm_seg %s\n' "$tm_seg"
    [ "$mincta"    != "-" ] && printf 'AXIS mincta %s\n' "$mincta"
    if [ "$extra" != "-" ] && [ -n "$extra" ]; then
      for _pair in $(printf '%s' "$extra" | tr ';' ' '); do
        case "$_pair" in *=*) ;; *) continue ;; esac
        printf 'AXIS %s %s\n' "${_pair%%=*}" "${_pair#*=}"
      done
    fi
  } > "$plan"

  local row n
  row=$("$SELF/gen_cells.sh" "$plan" 2>"$XD/gc_err.$$")
  n=$(printf '%s\n' "$row" | grep -c .)
  if [ "$n" -ne 1 ]; then
    echo "rebench_xfill: one-cell plan $plan expanded to $n cells, expected exactly 1 - refusing" >&2
    head -3 "$XD/gc_err.$$" >&2; rm -f "$XD/gc_err.$$"
    return 1
  fi
  rm -f "$XD/gc_err.$$"
  local newkey; newkey=$(printf '%s' "$row" | cut -f7)
  if [ "$newkey" != "$key" ]; then
    echo "rebench_xfill: REGENERATED KEY MISMATCH for $tree - refusing (the cell would be unresumable)" >&2
    echo "  ledger key : $key" >&2
    echo "  gen_cells  : $newkey" >&2
    return 1
  fi
  local cls; cls=$(printf '%s' "$row" | cut -f4)
  if [ "$cls" != "-" ]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$key" "$tree" "$dtype" "$dom" "$SMS" "PREFILTERED $cls" "$A" >> "$DOMS"
    return 0
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$key" "$tree" "$dtype" "$dom" "$SMS" "OK" "$A" >> "$DOMS"
  printf '%s\n' "$row" >> "$CELLS.new"
}

DONEDOM="$XD/.domains.done"; : > "$DONEDOM"
[ -s "$DOMS" ] && awk -F'\t' 'NR>1{print $1}' "$DOMS" | sort -u > "$DONEDOM"

NDERIVE=0; NSKIPD=0
while IFS=$'\t' read -r grp val gbest \
      tree dtype rad T nwarp rtx rty rtz lead zseg yseg buf sched opform ring_pack tm_seg mincta \
      extra domain die smclk regs spills smem ctas warps rho gcf gcv cls det; do
  if grep -qxF "$(printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
        "$tree" "$dtype" "$rad" "$T" "$nwarp" "$rtx" "$rty" "$rtz" "$lead" "$zseg" "$yseg" \
        "$buf" "$sched" "$opform" "$ring_pack" "$tm_seg" "$mincta" "$extra")" "$DONEDOM" 2>/dev/null; then
    NSKIPD=$((NSKIPD+1)); continue
  fi
  key=$(printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
        "$tree" "$dtype" "$rad" "$T" "$nwarp" "$rtx" "$rty" "$rtz" "$lead" "$zseg" "$yseg" \
        "$buf" "$sched" "$opform" "$ring_pack" "$tm_seg" "$mincta" "$extra")
  if [ "$DRY" = 1 ]; then
    printf '  [dry] %-9s f%-2s rad%-2s %-3s T%-2s  %s=%s (group best %s)  ->  exact_fill --sms %s\n' \
      "$tree" "$([ "$dtype" = 1 ] && echo 64 || echo 32)" "$rad" "$buf" "$T" "$METRIC" "$val" "$gbest" "$SMS"
    NDERIVE=$((NDERIVE+1)); continue
  fi
  derive_one "$grp" "$tree" "$dtype" "$rad" "$T" "$nwarp" "$rtx" "$rty" "$rtz" "$lead" \
             "$zseg" "$yseg" "$buf" "$sched" "$opform" "$ring_pack" "$tm_seg" "$mincta" "$extra" \
             "$ctas" "$key" || exit 1
  NDERIVE=$((NDERIVE+1))
done < "$BANDF"

if [ "$DRY" = 1 ]; then
  echo
  printf 'DRY RUN: %d band cells would have a domain derived (%d already derived).  No GPU touched.\n' \
         "$NDERIVE" "$NSKIPD"
  printf 'Then the engine would run: %s/stage_b_bench.sh %s "%s" %s\n' "$SELF" "$XD" "${DEVS:-<engine default>}" "$PAR"
  exit 0
fi

printf '  derived %d domain(s) this run, %d already on file\n' "$NDERIVE" "$NSKIPD"

[ -s "$CELLS.new" ] && cat "$CELLS.new" >> "$CELLS"
rm -f "$CELLS.new"
sort -u -o "$CELLS" "$CELLS"
NCELLS=$(wc -l < "$CELLS" 2>/dev/null || echo 0)
[ "$NCELLS" -gt 0 ] || recem_die "rebench_xfill: no cell survived domain derivation - nothing to bench"

if [ "$DERIVE_ONLY" = 1 ]; then
  ln -sfn "$LEG" "$XD/legality.tsv"
  ln -sfn "$BEN" "$XD/bench.tsv"
  echo
  printf 'DERIVE-ONLY: %d cell(s) queued in %s\n' "$NCELLS" "$CELLS"
  printf '  domains  : %s\n' "$DOMS"
  printf '  re-run without --derive-only to bench them.\n'
  awk -F'\t' 'NR>1{c[$6]++} END{printf "  verdicts :"; for(k in c) printf " %s=%d", k, c[k]; print ""}' "$DOMS"
  exit 0
fi

ln -sfn "$LEG" "$XD/legality.tsv"
ln -sfn "$BEN" "$XD/bench.tsv"

echo $$ > "$XD/rebench_xfill.pid"
printf '  handing %d cell(s) to the engine stage B in %s\n\n' "$NCELLS" "$XD"
if [ -n "$DEVS" ]; then "$SELF/stage_b_bench.sh" "$XD" "$DEVS" "$PAR"
else                    "$SELF/stage_b_bench.sh" "$XD" "" "$PAR"; fi
RC=$?

echo
printf 'xfill re-bench finished (stage B rc=%d).  Domains: %s   Ledger: %s\n' "$RC" "$DOMS" "$BEN"
exit $RC
