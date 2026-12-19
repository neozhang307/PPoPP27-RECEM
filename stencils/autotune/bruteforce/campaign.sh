#!/bin/bash
# Runs one search: stage A (compile, CPU only), stage B (bench, GPU), then the ranking.
# Usage: ./campaign.sh <plan-file> <outdir> [devices] [parallel]
set -u
SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

PLAN=${1:?plan file}
OUT=${2:?outdir}
A3=${3:-}
STAGE=all
DEFGPUS=${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
if [ "$A3" = "--stage" ]; then STAGE=${4:?a|b}; GPUS="$DEFGPUS"; PAR=48
else GPUS=${3:-$DEFGPUS}; PAR=${4:-48}; fi
PLAN_TOPN=$(awk '$1=="TOPN"{print (NF>1 ? $2 : "?"); exit}' "$PLAN" 2>/dev/null)
if   [ -n "${TOPN:-}" ];  then TOPNSRC="TOPN env override"
elif [ -n "$PLAN_TOPN" ]; then TOPN=$PLAN_TOPN; TOPNSRC="plan TOPN line"
else                           TOPN=10;         TOPNSRC="default"; fi
TOPNBAD=
case "$TOPN" in ''|*[!0-9]*) TOPNBAD=1 ;; *) [ "$TOPN" -ge 1 ] || TOPNBAD=1 ;; esac
[ -z "$TOPNBAD" ] || recem_die "TOPN ($TOPNSRC) must be a positive integer, got '$TOPN'"

mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
echo $$ > "$OUT/campaign.pid"

recem_mt_append() {
  local f="$OUT/machine_time.tsv"
  [ -s "$f" ] || printf '%s\n%s\n%s\n' \
    '# machine_time.tsv - wall-clock accounting, append-only across resumes.' \
    '# gpu_hours = sum over stage=B rows of span_s * ndie / 3600.  killsafe stops never write campaign_end; stage rows are the accounting source, campaign_* rows are context only.' \
    $'ts_iso\tstage\tt_start\tt_end\tspan_s\tndie\tcells\tnote' >> "$f"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$1" "$2" "$3" "$(( $3 - $2 ))" "$4" "$5" "$6" >> "$f"
}

printf '=========================================================================\n'
printf ' CAMPAIGN  plan=%s  out=%s\n' "$PLAN" "$OUT"
printf ' toolchain %s   arch %s\n' "$RECEM_NVCC" "$RECEM_ARCH"
printf ' node      %s cores, devices [%s]\n' "$(nproc)" "${GPUS//,/ }"
printf ' top-N     K=%s   (%s)\n' "$TOPN" "$TOPNSRC"
printf ' started   %s\n' "$(date -Is)"
printf '=========================================================================\n'
MT_NOW=$(date +%s); recem_mt_append campaign_start "$MT_NOW" "$MT_NOW" 0 0 "$(basename "$PLAN")"

case "$STAGE" in
  all|a) "$SELF/stage_a_legality.sh" "$PLAN" "$OUT" "$PAR" ;;
esac
case "$STAGE" in
  all|b) "$SELF/stage_b_bench.sh" "$OUT" "$GPUS" "$PAR" ;;
esac
if [ -s "$OUT/bench.tsv" ] && [ "$(wc -l < "$OUT/bench.tsv")" -gt 1 ]; then
  "$SELF/rank.sh" "$OUT/bench.tsv" "$TOPN"
fi
printf '\nfinished  %s\n' "$(date -Is)"
MT_NOW=$(date +%s); recem_mt_append campaign_end "$MT_NOW" "$MT_NOW" 0 0 "$(basename "$PLAN")"
