#!/usr/bin/env bash
# Checks on the SASS of the built binaries. No GPU is used.
set -u
CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
CUOBJDUMP=$CUDA_HOME/bin/cuobjdump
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
cd "$(dirname "$0")" || exit 1
BUILD=build
OUT=results/audit
mkdir -p "$OUT"

BINS=("$@")
if [ ${#BINS[@]} -eq 0 ]; then
  mapfile -t BINS < <(ls $BUILD/p9_* 2>/dev/null | grep -v '\.sass$' | grep -v '\.log$' \
                      | sed "s|$BUILD/||")
fi

NF=0; NP=0
echo "device: CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES=$DEV"
printf "%-52s %-11s %-26s %s\n" TARGET LDG/LDL/STL "COEFF-PARTITION(w-weighted)" VERDICT
for n in "${BINS[@]}"; do
  b="$BUILD/$n"
  if [ ! -x "$b" ]; then printf "%-52s %s\n" "$n" "*** MISSING BINARY -> FAIL"; NF=$((NF+1)); continue; fi
  sass="$OUT/$n.sass"; $CUOBJDUMP -sass "$b" > "$sass.full" 2>/dev/null
  awk 'BEGIN{k=0} /Function : /{k=/recem_stencil/} k' "$sass.full" > "$sass"
  nins=$(grep -cE '^\s+/\*[0-9a-f]{4,}\*/' "$sass")
  if [ "$nins" = "0" ]; then
    printf "%-52s %s\n" "$n" "*** recem_stencil SASS scope is EMPTY (audit would be vacuous) -> FAIL"
    NF=$((NF+1)); continue; fi
  repall=$("$b" 1 1 check 1 0 2>/dev/null)
  rep=$(printf '%s\n' "$repall" | grep '^coeff-cbank:')
  off=$(printf '%s\n' "$rep" | grep -oE 'coeff_off=0x[0-9a-f]+' | cut -d= -f2)
  nw=$(printf  '%s\n' "$rep" | grep -oE 'words=[0-9]+'          | cut -d= -f2)
  wb=$(printf  '%s\n' "$rep" | grep -oE 'word_bytes=[0-9]+'     | cut -d= -f2)
  carrier=$(printf '%s\n' "$repall" | grep -oE '^config:.*BUF=[A-Z]+' | grep -oE 'BUF=[A-Z]+' | cut -d= -f2)
  if [ -z "${off:-}" ] || [ -z "${nw:-}" ] || [ -z "${wb:-}" ] || [ -z "${carrier:-}" ]; then
    printf "%-52s %s\n" "$n" "*** could not read coeff-cbank / config line from the binary -> FAIL"; NF=$((NF+1)); continue; fi
  lo=$((off)); hi=$((lo + (nw-1)*wb))
  ldg=$(grep -cE '\bLDG\b' "$sass");  ldl=$(grep -cE '\bLDL\b' "$sass");  stl=$(grep -cE '\bSTL\b' "$sass")
  cov=$(awk -v lo="$lo" -v hi="$hi" -v wb="$wb" '
    function hex2dec(s,   i,c,d,v){ v=0; s=tolower(s);
      for(i=1;i<=length(s);i++){ c=substr(s,i,1); d=index("0123456789abcdef",c)-1;
        if(d<0) return -1; v=v*16+d } return v }
    {
      line=$0
      while (match(line, /c\[0x0\]\[0x[0-9a-f]+\]/)) {
        ref=substr(line, RSTART, RLENGTH); line=substr(line, RSTART+RLENGTH)
        hexs=ref; sub(/.*\]\[0x/,"",hexs); sub(/\]$/,"",hexs)
        o=hex2dec(hexs)
        w=1; gpr=0
        if ($0 ~ /LDCU?\.128/) w=4; else if ($0 ~ /LDCU?\.64/) w=2
        if ($0 ~ /\bLDC(\.[0-9]+)?[ \t]/ && $0 !~ /LDCU/) gpr=1
        for (k=0;k<w;k++) { oo=o+k*wb; if (oo>=lo && oo<=hi) { seen[oo]=1; if (gpr) g[oo]=1 } }
      }
    }
    END { c=0; gg=0; for (o in seen) c++; for (o in g) gg++; printf "%d %d", c, gg }' "$sass")
  ncov=${cov% *}; ngpr=${cov#* }
  tml=$(awk -v want="$carrier" '
    function hex2dec(s,   i,c,d,v){ v=0; s=tolower(s);
      for(i=1;i<=length(s);i++){ c=substr(s,i,1); d=index("0123456789abcdef",c)-1;
        if(d<0) return -1; v=v*16+d } return v }
    match($0, /\/\*[0-9a-f]{4,}\*\//) {
      off = hex2dec(substr($0, RSTART+2, RLENGTH-4))
      pred = ($0 ~ /\/\*[0-9a-f]+\*\/[ \t]+@!?U?P[0-9]/)
      if ($0 ~ /UTCATOMSWS\.FIND_AND_SET/) { na++; if (!fa) fa = off+1 }
      else if ($0 ~ /UVIRTCOUNT\.DEALLOC\.SMPOOL/) { nr++; rel = off+1 }
      else if ($0 ~ /UTCATOMSWS\.AND/) { nd++; dea = off+1 }
      else if ($0 ~ /(STTM|LDTM)\./) { nt++; if (!ft) ft = off+1; lt = off+1 }
      else if ($0 ~ /FENCE\.VIEW\.ASYNC\.T/) { nw++; lw = off+1 }
      else if ($0 ~ /[ \t]EXIT[ \t]*;/) { ne++; if (pred) { npe++; if (!fpe) fpe = off+1 }
                                          else { nue++; if (!fue) fue = off+1; } }
    }
    END {
      if (want != "TMEM") {
        if (na+nr+nd+nt > 0) { printf "FAIL:non-TMEM cell emits tcgen05 (alloc=%d relinq=%d dealloc=%d xfer=%d)", na, nr, nd, nt }
        else printf "ok:no tcgen05 (carrier %s)", want
        exit
      }
      if (na < 1 || nr != 1 || nd != 1 || nt < 1)
        { printf "FAIL:count alloc=%d relinq=%d dealloc=%d xfer=%d (want >=1/1/1/>=1)", na, nr, nd, nt; exit }
      if (!(fa < rel))      { printf "FAIL:order alloc@%x >= relinquish@%x", fa-1, rel-1; exit }
      if (!(rel < ft))      { printf "FAIL:order relinquish@%x >= first STTM/LDTM@%x", rel-1, ft-1; exit }
      if (!(lt < dea))      { printf "FAIL:order last STTM/LDTM@%x >= dealloc@%x", lt-1, dea-1; exit }
      if (!(lw > lt && lw < dea)) { printf "FAIL:no tcgen05 WAIT between the last transfer@%x and the dealloc@%x", lt-1, dea-1; exit }
      if (fue && fue < dea) { printf "FAIL:UNPREDICATED EXIT@%x before the dealloc@%x (TMEM leak)", fue-1, dea-1; exit }
      if (!nue || !(fue > dea)) { printf "FAIL:no unpredicated EXIT after the dealloc@%x", dea-1; exit }
      printf "ok:alloc@%x<relinq@%x<xfer[%x,%x](%d)<wait@%x<dealloc@%x<exit@%x; %d predicated exit(s) after the drain",
             fa-1, rel-1, ft-1, lt-1, nt, lw-1, dea-1, fue-1, npe
    }' "$sass")
  vd="ok"; why=""
  case "$tml" in FAIL:*) vd="FAIL"; why="$why tcgen05-lifetime: ${tml#FAIL:};" ;; esac
  [ "$ncov" = "0" ]      && { vd="FAIL"; why="$why coeff window EMPTY (cbank base moved?);"; }
  [ "$ncov" != "$nw" ]   && { vd="FAIL"; why="$why partition does not sum: $ncov of $nw words accounted;"; }
  [ "$ngpr" != "0" ]     && { vd="FAIL"; why="$why $ngpr coefficient word(s) loaded into GPRs;"; }
  [ "$ldg" != "0" ]      && { vd="FAIL"; why="$why LDG=$ldg (trap 14 PATH purity);"; }
  case "$n" in
    f9_*) : ;;
    *)    if [ "$ldl" != "0" ] || [ "$stl" != "0" ]; then vd="FAIL"; why="$why LDL=$ldl STL=$stl (spill);"; fi ;;
  esac
  printf "%-52s %-11s %-26s %s%s\n" "$n" "$ldg/$ldl/$stl" \
         "$ncov/$nw acct, $ngpr in GPR [$(printf '0x%x-0x%x' $lo $hi)]" "$vd" \
         "${why:+ :$why}"
  printf "    tcgen05[%s]: %s\n" "$carrier" "${tml#ok:}"
  if [ "$vd" = "ok" ]; then NP=$((NP+1)); else NF=$((NF+1)); fi
done
echo "AUDIT SUMMARY: ok=$NP FAIL=$NF   (laws: coeff partition sums + 0 in GPR; LDG=0; LDL/STL=0 on p9_*; tcgen05 lifetime order + exit-path dealloc)"
[ "$NF" = "0" ] || exit 1
exit 0
