#!/usr/bin/env bash
# Checks on the SASS of the built binaries. No GPU is used.
set -u
cd "$(dirname "$0")"
BUILD=build

COEF_BASE_DEFAULT=1152
COEF_N_DEFAULT=19
coef_partition() {
  awk -v f="$1" -v base="${COEF_BASE:-$COEF_BASE_DEFAULT}" -v n="${COEF_N:-$COEF_N_DEFAULT}" '
    function hex2dec(s,   i,c,d,v){ v=0; s=tolower(s);
      for(i=1;i<=length(s);i++){ c=substr(s,i,1); d=index("0123456789abcdef",c)-1;
        if(d<0) return -1; v=v*16+d } return v }
  BEGIN{
    cmd="grep -oE \"\\\\b(LDC|LDCU)[A-Z0-9._]* U?R[0-9]+, c\\\\[0x0\\\\]\\\\[0x[0-9a-f]+\\\\]\" " f;
    while ((cmd|getline L)>0){
      op=L; sub(/ .*/,"",op);
      off=L; sub(/.*\[0x/,"",off); sub(/\].*/,"",off);
      byte=hex2dec(off);
      w=1; if (op ~ /\.64$/) w=2; else if (op ~ /\.128$/) w=4;
      path=(op ~ /^LDCU/) ? "u" : "g";
      for (j=0; j<w; ++j){
        a = byte + 4*j;
        if (a < base) continue;
        if (a >= base + 4*n) continue;
        if ((a - base) % 4 != 0) continue;
        seen[path ":" a] = 1;
        ++total;
      }
    }
    for (k in seen) { if (k ~ /^u:/) ++ur; else ++gpr; }
    uniq = gpr + ur;
    regions = (uniq > 0) ? int(total / uniq) : 0;
    printf "%d/%d/%d", gpr+0, ur+0, regions;
  }'
}

if [ $# -gt 0 ]; then BINS="$*"; else
  BINS=$(ls $BUILD/*.sass 2>/dev/null | sed "s|^$BUILD/||; s|\.sass$||")
fi
[ -n "${BINS// /}" ] || { echo "gate_effective_sass: no .sass files in $BUILD - run 'make sass' first"; exit 2; }

fail=0
for b in $BINS; do
  f=$BUILD/$b.sass
  [ -f "$f" ] || { echo "*** MISSING $f"; fail=1; continue; }
  ldl=$(grep -cE "[[:space:]](LDL|STL)[.[:space:]]" "$f" || true)
  ur=$(grep -cE "\b(FFMA|FFMA2|FMUL|DFMA|DMUL)\b[^;]*(UR[0-9]+|c\[0x0\]\[0x[0-9a-f]+\])" "$f" || true)
  part=$(coef_partition "$f")
  gpr=$(echo "$part" | cut -d/ -f1)
  sum=$(echo "$part" | awk -F/ '{print $1+$2}')
  reg=$(echo "$part" | cut -d/ -f3)
  printf "%-30s LDL/STL=%-3s coefFMA=%-6s coefGPR/UR/reg=%-10s" "$b" "$ldl" "$ur" "$part"
  if [ "$ldl" != 0 ]; then printf "  *** FAIL LDL/STL"; fail=1; fi
  if [ "$ur" -lt 1 ]; then printf "  *** FAIL coefficient path"; fail=1; fi
  if [ "$sum" != 19 ]; then printf "  *** FAIL unique coefficient words %s != 19" "$sum"; fail=1
  elif [ "$reg" != 1 ]; then printf "  (x%s lowering regions)" "$reg"; fi
  f2=$(grep -cE "[[:space:]]FFMA2[.[:space:]]" "$f" || true)
  fs=$(grep -cE "[[:space:]](FFMA|FMUL|FADD)[.[:space:]]" "$f" || true)
  case "$b" in p4_*|p3_*) printf " | OPFORM=4 FFMA2=%-4s scalarFP=%-4s" "$f2" "$fs"
      if [ "$f2" -lt 1 ]; then printf "  *** FAIL o4 row emits NO FFMA2 (did -DRECEM_OPFORM=4 reach this row?)"; fail=1; fi
      if [ "$fs" != 0 ]; then printf "  *** FAIL o4 row still emits %s scalar FFMA/FMUL/FADD (packed chain incomplete)" "$fs"; fail=1; fi;;
    *) printf " | OPFORM=0 FFMA2=%-4s scalarFP=%-4s" "$f2" "$fs"
      if [ "$f2" != 0 ]; then printf "  *** FAIL o0 CONTROL row emits %s FFMA2 (op-form leaked into the control)" "$f2"; fail=1; fi
      if [ "$fs" -lt 1 ]; then printf "  *** FAIL o0 row emits no scalar FP at all"; fail=1; fi;; esac
  ldg=$(grep -cE "[[:space:]]LDG" "$f" || true)
  if [ "$ldg" != 0 ]; then printf "  *** FAIL transport purity: row emits %s LDG (the input must arrive by TMA)" "$ldg"; fail=1; fi
  if [ "$gpr" != 0 ]; then printf "  *** FAIL coef GPR residency (rad1/19 words must be fully uniform)"; fail=1; fi
  case "$b" in *_tm_*)
    a=$(grep -n -m1 "UTCATOMSWS.FIND_AND_SET.ALIGN" "$f" | cut -d: -f1)
    r=$(grep -n -m1 "UVIRTCOUNT.DEALLOC.SMPOOL" "$f" | cut -d: -f1)
    t=$(grep -n -m1 "STTM" "$f" | cut -d: -f1)
    l=$(grep -n -m1 "LDTM" "$f" | cut -d: -f1)
    d=$(grep -n -m1 "UTCATOMSWS.AND" "$f" | cut -d: -f1)
    printf " | alloc=%s relinq=%s STTM=%s LDTM=%s dealloc=%s" "$a" "$r" "$t" "$l" "$d"
    if [ -z "$a" ] || [ -z "$r" ] || [ -z "$t" ] || [ -z "$l" ] || [ -z "$d" ]; then
      printf "  *** FAIL tcgen05 op missing (a *_tm_* row that is not actually TMEM - has the RECEM_BUF DEFAULT regressed?)"; fail=1
    elif [ "$a" -ge "$r" ] || [ "$r" -ge "$t" ] || [ "$l" -ge "$d" ]; then
      printf "  *** FAIL tcgen05 lifetime order"; fail=1; fi;; esac
  echo
done
if [ $fail != 0 ]; then echo "AUDIT FAILED"; exit 1; fi
echo "AUDIT PASSED"
