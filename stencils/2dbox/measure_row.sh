#!/bin/bash
# Times one configuration and appends the row to the ledger.
# Usage: ./measure_row.sh <device> <tag> <binary> <mode> <nx> <ny> <reps> <T> <cset> [extra...]
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID

usage() {
  echo "usage: ./measure_row.sh <device> <tag> <binary> <mode> <nx> <ny> <reps> <T> <cset> [extra...]" >&2
  echo "       TBS_EV=<number> ./measure_row.sh ...   sets the expected value of the row" >&2
  exit 2
}
[ $# -ge 9 ] || usage

DIE=$1; TAG=$2; BIN=$3; MODE=$4; NX=$5; NY=$6; REPS=$7; TT=$8; CSET=$9; shift 9
EXTRA="$*"

OUT=${TBS_OUT:-results/perf}
LEDGER=${TBS_LEDGER:-build/ledger_tbs.tsv}
mkdir -p "$OUT"

TIMED=0; case "$MODE" in *anchor|*bench) TIMED=1 ;; esac
case "$DIE" in
  '') echo "REFUSED: no device index given" >&2; exit 9 ;;
  *[!0-9]*) echo "REFUSED: device '$DIE' is not a non-negative integer" >&2; exit 9 ;;
esac
[ -x "$BIN" ] || { echo "REFUSED: no such binary: $BIN" >&2; exit 9; }

LOCK=/dev/shm/recem_gpu${DIE}.lock
MYLOCK=/dev/shm/recem_gpu${DIE}.$(id -un).lock
STALE_S=${TBS_LOCK_STALE_S:-1800}
HELD=""; BYPASS=""
die_busy() { nvidia-smi -i "$DIE" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q '[0-9]'; }
waited=0
while :; do
  if ( set -o noclobber; : > "$LOCK" ) 2>/dev/null; then HELD=$LOCK; break; fi
  own=$(stat -c %U "$LOCK" 2>/dev/null || echo '?')
  age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
  if [ "$own" != "$(id -un)" ] && [ "$age" -ge "$STALE_S" ] && ! die_busy; then
    if ( set -o noclobber; : > "$MYLOCK" ) 2>/dev/null; then
      HELD=$MYLOCK; BYPASS=1
      echo "STALE-LOCK-BYPASS: $LOCK is uid=$own age=${age}s with no compute app on die $DIE - holding $MYLOCK instead" >&2
      break
    fi
  fi
  [ $waited = 0 ] && echo "waiting for $LOCK (uid=$own age=${age}s) ..." >&2
  waited=1; sleep 5
done
cleanup() { [ -n "$HELD" ] && rm -f "$HELD"; }
trap cleanup EXIT INT TERM
[ -n "$BYPASS" ] && EXTRA="${EXTRA:+$EXTRA }STALE-LOCK-BYPASS"

clk() { nvidia-smi -i "$DIE" --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -1; }
CLK0=$(clk)

LG="$OUT/${TAG}.log"
if [ -e "$LG" ]; then
  n=2; while [ -e "$OUT/${TAG}.r${n}.log" ]; do n=$((n+1)); done
  LG="$OUT/${TAG}.r${n}.log"
  echo "note: tag '$TAG' already has a log - this row writes $LG (append-suffix)" >&2
fi

CSEED=${TBS_CSEED:-20260730}; ISEED=${TBS_ISEED:-12345}
set -- "$NX" "$NY" "$MODE" "$REPS" "$TT" 0 "$CSET" "$CSEED" "$ISEED" $EXTRA
{ echo "# tag: $TAG"; echo "# die: $DIE"; echo "# lock: $HELD held${BYPASS:+ (STALE-LOCK-BYPASS of $LOCK)}"; echo "# clk_pre_MHz: $CLK0"
  echo "# EV: ${TBS_EV:-<unregistered>}"; echo "# cmd: $BIN $*"; } > "$LG"

( sleep 2; echo "# clk_mid_MHz: $(clk)" >> "$LG" ) &
SAMPLER=$!

CUDA_VISIBLE_DEVICES=$DIE "$BIN" "$@" >> "$LG" 2>&1
RC=$?
wait $SAMPLER 2>/dev/null
CLK1=$(clk)
echo "# clk_post_MHz: $CLK1" >> "$LG"
echo "# rc: $RC" >> "$LG"

g() { grep -oE "$1" "$LG" 2>/dev/null | head -1; }
FULL=$( g 'full-domain  GCells\*step/s: [0-9.]+' | awk '{print $NF}')
VALID=$(g 'valid-region GCells\*step/s \([0-9]+x[0-9]+\): [0-9.]+' | awk '{print $NF}')
VDOM=$( g 'valid-region GCells\*step/s \([0-9]+x[0-9]+\)' | grep -oE '\([0-9]+x[0-9]+\)' | tr -d '()')
RDOM=$( g '=== tbs2d [a-z0-9_]+ : [0-9]+x[0-9]+' | awk '{print $5}')
SPMIN=$(g 'spans_ms min=[0-9.]+' | cut -d= -f2)
SPMED=$(g 'spans_ms min=[0-9.]+ med=[0-9.]+' | sed -E 's/.*med=//')
NSPAN=$(g 'spans=[0-9]+' | cut -d= -f2)
INNER=$(g 'inner=[0-9]+' | cut -d= -f2)
RESZ=$( g 'resizes=[0-9]+' | cut -d= -f2)
LAW=$(  g 'LAW=[A-Z]+' | cut -d= -f2)
TMED=$( g 't_med=[0-9.]+' | cut -d= -f2)
SPREAD=$(g 'spread=\[[0-9.]+,[0-9.]+\] ms \([0-9.]+%\)' | grep -oE '\([0-9.]+%\)' | tr -d '()')
CLKMID=$(grep -oE '# clk_mid_MHz: [0-9]+' "$LG" | awk '{print $NF}')

DEGRADED=${RECEM_DEGRADED_CLK_MHZ:-}
if [ "$TIMED" = 1 ] && [ -n "$DEGRADED" ] && [ "${CLKMID:-0}" = "$DEGRADED" ]; then
  echo "*** CLOCK-CLASS FLAG: device $DIE reported $DEGRADED MHz mid-run (degraded class) - row is NOT comparable" >&2
  EXTRA="${EXTRA:+$EXTRA }CLOCKCLASS-FLAG-$DEGRADED"
fi

EV=${TBS_EV:--}
EVNOTE=""
if [ "$TIMED" = 1 ]; then
  if [ "$EV" = "-" ]; then
    EXTRA="${EXTRA:+$EXTRA }EV-UNREGISTERED"
    EVNOTE=" EV=<unregistered>"
  elif [ -n "${FULL:-}" ]; then
    EVR=$(awk -v m="$FULL" -v e="$EV" 'BEGIN{ if (e+0==0) print "-"; else printf "%.3f", m/e }')
    EVNOTE=" EV=$EV meas/EV=$EVR"
    case "$EVR" in
      -) ;;
      *) if awk -v r="$EVR" 'BEGIN{exit !(r<0.5 || r>2.0)}'; then
           echo "*** EV-DEVIATION: measured $FULL vs pre-registered EV $EV (ratio $EVR) - the >2x stop rule fires: STOP AND INVESTIGATE, do not sweep" >&2
           EXTRA="${EXTRA:+$EXTRA }EV-DEVIATION-$EVR"
         fi ;;
    esac
  fi
fi

if [ ! -s "$LEDGER" ]; then
  printf 'tag\tdie\tclk_pre\tclk_mid\tclk_post\tmode\trun_dom\tvalid_dom\tT\tcset\tinner\tspans\tspan_min_ms\tspan_med_ms\tlaw\tresizes\tt_med_ms\tspread\tfull_GCs\tvalid_GCs\tEV\trc\tlog\textra\n' > "$LEDGER"
fi
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$TAG" "$DIE" "${CLK0:-?}" "${CLKMID:-?}" "${CLK1:-?}" "$MODE" "${RDOM:-?}" "${VDOM:--}" "$TT" "$CSET" \
  "${INNER:--}" "${NSPAN:--}" "${SPMIN:--}" "${SPMED:--}" "${LAW:--}" "${RESZ:--}" "${TMED:--}" "${SPREAD:--}" \
  "${FULL:--}" "${VALID:--}" "$EV" "$RC" "$LG" "${EXTRA:--}" >> "$LEDGER"

echo "[$TAG] device=$DIE clk=${CLK0}/${CLKMID:-?}/${CLK1} MHz  full=${FULL:--} valid=${VALID:--} GC*st/s  span_min=${SPMIN:--}ms law=${LAW:--}${EVNOTE} rc=$RC"
exit $RC
