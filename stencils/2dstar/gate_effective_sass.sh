#!/usr/bin/env bash
# Checks on the SASS of the built binaries. No GPU is used.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1

CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda \
                              /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
CUOBJDUMP="$CUDA_HOME/bin/cuobjdump"
[ -x "$CUOBJDUMP" ] || { echo "FATAL: cuobjdump not found (set CUDA_HOME)" >&2; exit 2; }

BUILD=build
OUT=results/audit
mkdir -p "$OUT"

BINS=("$@")
if [ ${#BINS[@]} -eq 0 ]; then
  mapfile -t BINS < <(make -s all-list 2>/dev/null)
fi
[ ${#BINS[@]} -gt 0 ] || { echo "FATAL: no declared targets - 'make all-list' named none" >&2; exit 2; }

NF=0; NP=0
printf "%-56s %6s %5s %5s %5s %5s %6s  %s\n" TARGET INSTR LDL/STL LDG STTM LDTM FENCE VERDICT
for n in "${BINS[@]}"; do
  b="$BUILD/$n"
  if [ ! -x "$b" ]; then printf "%-56s %s\n" "$n" "*** MISSING BINARY -> FAIL"; NF=$((NF+1)); continue; fi
  sass="$OUT/$n.sass"
  "$CUOBJDUMP" -sass "$b" > "$sass.full" 2>/dev/null
  awk 'BEGIN{k=0} /Function : /{k=/recem_stencil/} k' "$sass.full" > "$sass"

  nins=$(grep -cE '^\s+/\*[0-9a-f]{4,}\*/' "$sass" || true)
  cnt() { grep -oE "\\b$1\\b" "$sass" 2>/dev/null | wc -l | tr -d ' '; }
  nspill=$(( $(cnt 'LDL') + $(cnt 'STL') ))
  nldg=$(cnt 'LDG'); nst=$(cnt 'STTM'); nld=$(cnt 'LDTM')
  nfen=$(grep -oE 'FENCE\.VIEW\.ASYNC\.T' "$sass" 2>/dev/null | wc -l | tr -d ' ')
  ndea=$(cnt 'DEALLOC')

  fails=""
  [ "$nins" -gt 0 ]  || fails="$fails A:empty-scope(audit-would-be-vacuous)"
  [ "$nspill" = 0 ]  || fails="$fails B:spill($nspill LDL/STL)"
  [ "$nldg" = 0 ]    || fails="$fails C:LDG($nldg - a tap left the TMA path)"
  case "$n" in
    *_tm_*_BUFPOISON)
      [ "$nst" -gt 0 ] || fails="$fails D:no-tcgen05-store(STTM=$nst; the poison deletes only the restore)"
      [ "$nfen" -ge "$nst" ] || fails="$fails F:unjoined-store(FENCE $nfen < STTM $nst)"
      [ "$ndea" = 1 ]  || fails="$fails G:dealloc=$ndea(want 1 - TMEM leak law)" ;;
    *_tm_*)
      [ "$nst" -gt 0 ] && [ "$nld" -gt 0 ] || fails="$fails D:no-tcgen05-transfer(STTM=$nst LDTM=$nld)"
      [ "$nfen" -ge "$nst" ] || fails="$fails F:unjoined-store(FENCE $nfen < STTM $nst)"
      [ "$ndea" = 1 ]  || fails="$fails G:dealloc=$ndea(want 1 - TMEM leak law)" ;;
    *)
      [ $((nst + nld + ndea)) = 0 ] || fails="$fails E:carrier-not-compiled-out(STTM=$nst LDTM=$nld DEALLOC=$ndea)" ;;
  esac

  if [ -z "$fails" ]; then
    printf "%-56s %6s %7s %5s %5s %5s %6s  PASS\n" "$n" "$nins" "$nspill" "$nldg" "$nst" "$nld" "$nfen"
    NP=$((NP+1))
  else
    printf "%-56s %6s %7s %5s %5s %5s %6s  *** FAIL:%s\n" "$n" "$nins" "$nspill" "$nldg" "$nst" "$nld" "$nfen" "$fails"
    NF=$((NF+1))
  fi
done
echo ""
echo "object audit: $NP pass, $NF fail  (streams kept under $OUT/)"
[ "$NF" = 0 ] || exit 1
