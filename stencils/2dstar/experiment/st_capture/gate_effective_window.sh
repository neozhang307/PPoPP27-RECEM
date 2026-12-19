#!/usr/bin/env bash
# Checks in the SASS that the probe overwrites the source registers of tcgen05.st
# before the wait.
set -u -o pipefail
cd "$(dirname "$0")" || exit 1
CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda \
                              /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
CUOBJ="$CUDA_HOME/bin/cuobjdump"
BIN=${1:-build/measure_st_capture}
[ -x "$BIN" ] || { echo "FATAL: no probe binary at $BIN (make)" >&2; exit 2; }

mkdir -p build
"$CUOBJ" -sass "$BIN" > build/probe.sass 2>/dev/null

printf '%-44s %-8s %-8s %s\n' KERNEL STORES "IN-WIN" VERDICT
awk '
  /Function : /         { fn = $NF; if (cur != "") emit(); cur = fn; stores = 0; inwin = 0; pending = 0 }
  /\/\*[0-9a-f]{4}\*\// {
    txt = $0
    if (pending) {
      if (txt ~ /FENCE\.VIEW\.ASYNC/) { pending = 0 }
      else {
        line = txt
        sub(/^[[:space:]]*\/\*[0-9a-f]+\*\/[[:space:]]*/, "", line)
        sub(/^@!?[[:alnum:]]+[[:space:]]+/, "", line)
        if (match(line, /^[A-Z][A-Z0-9._]*[[:space:]]+R[0-9]+[,[:space:]]/)) {
          t = substr(line, RSTART, RLENGTH); sub(/^[^R]*R/, "", t); sub(/[^0-9].*$/, "", t)
          d = t + 0
          if (d >= base && d < base + width) inwin++
        }
      }
    }
    if (match(txt, /STTM[.]x[0-9]+[^;]*,[[:space:]]*R[0-9]+/)) {
      t = substr(txt, RSTART, RLENGTH)
      w = t; sub(/^.*STTM[.]x/, "", w); sub(/[^0-9].*$/, "", w); width = w + 0
      b = t; sub(/^.*,[[:space:]]*R/, "", b); base = b + 0
      pending = 1; stores++
    }
  }
  function emit(   v) {
    if (stores == 0) return
    v = (inwin > 0) ? "OK (window non-empty)" : "*** VOID -- window EMPTY, tests nothing"
    printf "%-44s %-8d %-8d %s\n", substr(cur, 1, 44), stores, inwin, v
  }
  END { if (cur != "") emit() }
' build/probe.sass | tee build/window.txt

nvoid=$(grep -c 'VOID' build/window.txt || true)
nok=$(grep -c 'OK (window' build/window.txt || true)
echo ""
echo "window gate: $nok valid, $nvoid VOID"
if [ "$nvoid" != 0 ]; then
  echo ""
  echo "The probe's capture verdict MUST NOT be quoted for the VOID variants, in either direction."
  echo "An empty window means ptxas renamed the store's destination rather than recycling the tuple,"
  echo "so nothing overwrote the sources and 'ORIGINAL read back' says only that nothing was written."
  exit 1
fi
