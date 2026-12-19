#!/bin/bash
# Reads registers, spill bytes and shared memory of each configuration from the ptxas -v logs.
set -u

bill() {
  local log=$1 rec rg sp sm
  [ -f "$log" ] || { echo "VACUOUS: no such log: $log" >&2; return 2; }
  rec=$(awk '/Compiling entry function .*recem_stencil/{f=1} f{print} f&&/Used [0-9]+ registers/{exit}' "$log")
  [ -n "$rec" ] || { echo "VACUOUS: no recem_stencil entry in $log" >&2; return 2; }
  rg=$(echo "$rec" | grep -oE 'Used [0-9]+ registers' | grep -oE '[0-9]+')
  sp=$(echo "$rec" | grep -oE '[0-9]+ bytes spill stores' | grep -oE '^[0-9]+')
  sm=$(echo "$rec" | grep -oE '[0-9]+ bytes smem' | grep -oE '^[0-9]+')
  [ -n "$rg" ] && [ -n "$sp" ] || { echo "VACUOUS: fields missing in $log" >&2; return 2; }
  echo "$rg $sp ${sm:-0}"
}

if [ $# -eq 1 ]; then bill "$1"; exit $?; fi

rc=0
printf '%-46s %-6s %-6s %s\n' CELL REGS SPILL SMEM

if [ $# -gt 0 ]; then
  for log in "$@"; do
    cell=$(basename "$log" .log); cell=${cell#ptxas_}
    if out=$(bill "$log"); then
      read -r rg sp sm <<<"$out"
      printf '%-46s %-6s %-6s %s\n' "$cell" "$rg" "$sp" "$sm"
      [ "$sp" = 0 ] || { printf '  *** SPILL %s: %s bytes spill stores\n' "$cell" "$sp"; rc=1; }
    else
      printf '%-46s %s\n' "$cell" "VACUOUS"; rc=2
    fi
  done
  exit $rc
fi

CELLS=$(make -s all-list 2>/dev/null) || CELLS=""
[ -n "$CELLS" ] || { echo "VACUOUS: 'make all-list' named no targets - the declared gated set is" \
  "empty, or the Makefile did not run.  A law asserted over an empty set is not a pass." >&2; exit 2; }
NG=0
for cell in $CELLS; do
  NG=$((NG+1))
  if out=$(bill "build/ptxas_${cell}.log"); then
    read -r rg sp sm <<<"$out"
    printf '%-46s %-6s %-6s %s\n' "$cell" "$rg" "$sp" "$sm"
    [ "$sp" = 0 ] || { printf '  *** SPILL %s: %s bytes spill stores - the gated p5_ surface is\n' "$cell" "$sp"
                       printf '      0-spill by law and this tree has no spill-tolerant bucket.\n'; rc=1; }
  else
    printf '%-46s %s\n' "$cell" "VACUOUS"; rc=2
  fi
done

shopt -s nullglob
VLOGS=(build/ptxas_voidr_*.log)
shopt -u nullglob
NV=0
if [ ${#VLOGS[@]} -gt 0 ]; then
  echo
  echo "VOID RECORDS (VOID-R) - these BUILD and are deliberately NOT counted rows; their spill is"
  echo "the recorded reason they are out of the gated set, so the 0-spill law does not bind them:"
  for log in "${VLOGS[@]}"; do
    NV=$((NV+1))
    cell=$(basename "$log" .log); cell=${cell#ptxas_voidr_}
    if out=$(bill "$log"); then
      read -r rg sp sm <<<"$out"
      printf '  VOID-R %-39s %-6s %-6s %s\n' "$cell" "$rg" "$sp" "$sm"
      if [ "$sp" = 0 ]; then
        printf '  *** VOID-R %s NO LONGER SPILLS - the exclusion has lost the\n' "$cell"
        printf '      ground it left the gated surface on; the cell belongs back on p5_.\n'
        printf '      Review required: a void record must never silently un-void itself.\n'
        rc=1
      fi
    else
      printf '  VOID-R %-39s %s\n' "$cell" "VACUOUS"; rc=2
    fi
  done
fi

shopt -s nullglob
ALOGS=(build/ptxas_*.log)
shopt -u nullglob
NO=0; ORPH=""
for log in "${ALOGS[@]}"; do
  cell=$(basename "$log" .log); cell=${cell#ptxas_}
  case "$cell" in voidr_*) continue ;; esac
  printf '%s\n' $CELLS | grep -qxF -- "$cell" && continue
  NO=$((NO+1)); ORPH="$ORPH $cell"
done
if [ "$NO" != 0 ]; then
  echo
  echo "ORPHAN LOGS ($NO) - a ptxas log with no declared target behind it: a renamed, reclassified"
  echo "or deleted cell left it in build/.  Informational, NOT a verdict; 'make clean' clears them."
  for o in $ORPH; do printf '  ORPHAN %s\n' "$o"; done
fi

echo
printf 'SUMMARY: gated=%d void-r=%d orphan-logs=%d  verdict=%s\n' \
       "$NG" "$NV" "$NO" "$([ "$rc" = 0 ] && echo OK || echo FAIL)"
exit $rc
