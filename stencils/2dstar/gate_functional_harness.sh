#!/usr/bin/env bash
# Runs the timing modes of the harness once to check that they work. Not a performance run.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
[ -z "${GATE_DEV:-}" ] || { echo "FATAL: GATE_DEV is retired - use RECEM_GPU=<n>" >&2; exit 2; }
[ -z "${TP_GPU:-}" ]   || { echo "FATAL: TP_GPU is retired - use RECEM_GPU=<n>" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${RECEM_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
case "$CUDA_VISIBLE_DEVICES" in *,*)
  echo "FATAL: CUDA_VISIBLE_DEVICES names more than one device; this is one job per GPU." >&2; exit 2 ;; esac
[ -z "${RECEM_REQUIRE_GPU:-}" ] || [ "$RECEM_REQUIRE_GPU" = "$CUDA_VISIBLE_DEVICES" ] || {
  echo "FATAL: RECEM_REQUIRE_GPU=$RECEM_REQUIRE_GPU but the selected device is $CUDA_VISIBLE_DEVICES" >&2; exit 2; }
DEV="$CUDA_VISIBLE_DEVICES"; LOCK="/dev/shm/recem_gpu${DEV}.lock"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-64}

BUILD=build; NP=0; NF=0
CELLS="${*:-p5_n4_x8y8_t2_rg_ser_o0_L0_m2 p5_n4_x8y8_t5_tm_ser_o0_L0_m1 p5_n4_x8y8_t5_sm_ser_o0_L0_m1}"
say(){ printf '%s\n' "$*"; }
chk(){ local lbl="$1" pat="$2"; shift 2
  local o; o=$(flock -x "$LOCK" "$@" 2>&1); local rc=$?
  if [ $rc = 0 ] && printf '%s' "$o" | grep -qE "$pat"; then say "  PASS  $lbl"; NP=$((NP+1))
  else say "  FAIL  $lbl (rc $rc): $(printf '%s' "$o" | tail -2 | tr '\n' ' ' | cut -c1-150)"; NF=$((NF+1)); fi; }

say "harness functional gate - device $DEV"
for c in $CELLS; do
  b="$BUILD/$c"
  [ -x "$b" ] || { say "  FAIL  $c: missing binary (make all)"; NF=$((NF+1)); continue; }
  T=$(printf '%s' "$c" | sed -n 's/.*_t\([0-9]*\)_.*/\1/p')
  say "-- $c (T=$T)"
  chk "$c config report non-degenerate" 'derived:.*SX=[1-9]'          "$b" 2048 2048 check 1 "$T" 0 asym
  chk "$c check"                        'VERDICT'                      "$b" 1024 1024 check 1 "$T" 0 asym
  chk "$c impulse cone"                 'impulse cone'                 "$b" 1024 1024 impulse 1 "$T" 0 asym
  chk "$c bench dual metric"            'valid'                        "$b" 2048 2048 bench 3 "$T" 0 config
  chk "$c anchor protocol line"         'anchor:'                      "$b" 2048 2048 anchor 5 "$T" 0 config
done
say ""; say "harness: $NP pass, $NF fail"
[ "$NF" = 0 ] || exit 1
