#!/bin/bash
# Builds this tree at a given commit and compares the SASS with the working tree.
# Usage: ./gate_effective_sass_identity.sh <git-ref>
set -u
cd "$(dirname "$0")"
BASE=${1:-}
if [ -z "$BASE" ]; then
  echo "usage: $0 <baseline-git-ref>" >&2
  echo "  Rebuilds this tree at <baseline-git-ref> in an isolated temporary checkout and" >&2
  echo "  compares canonicalized SASS row-for-row against the working tree." >&2
  echo "  There is no default: the ref must name a commit in THIS repository's history." >&2
  exit 2
fi
if ! git rev-parse --verify --quiet "$BASE^{commit}" >/dev/null; then
  echo "*** FATAL: '$BASE' is not a commit in this repository." >&2
  echo "    (Baseline refs from another repository's history do not resolve here.)" >&2
  exit 2
fi
CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
NVCC=$CUDA_HOME/bin/nvcc; CUOBJ=$CUDA_HOME/bin/cuobjdump
COMMON="-O3 -std=c++17 -lineinfo --expt-relaxed-constexpr -Xcompiler -fopenmp"
ARCH="-gencode arch=compute_103a,code=sm_103a"
JOBS=${JOBS:-12}
mkdir -p logs
OUT=logs/p3_sass_identity.log; PRE=logs/p3_sass_pre.txt; POST=logs/p3_sass_post.txt
: > "$OUT"; : > "$PRE"; : > "$POST"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
echo "SASS identity: base=$BASE  tree=$(git rev-parse --short HEAD)  $(date -Is)" | tee -a "$OUT"

ROOT=$(git rev-parse --show-toplevel)
git -C "$ROOT" archive "$BASE" stencils/3dpoisson common | tar -x -C "$TMP"
BASEDIR="$TMP/stencils/3dpoisson"
[ -f "$BASEDIR/kernel.cuh" ] || { echo "*** FATAL: pristine checkout failed"; exit 2; }

rows=$(grep -oE 'RECEM_RULE,[A-Za-z0-9_]+' "$BASEDIR/Makefile" | sed 's/RECEM_RULE,//' | sort -u)
n=$(echo "$rows" | wc -l)
echo "base row set: $n rows" | tee -a "$OUT"

flags_of() {
  sed -n "s/.*RECEM_RULE,$2,\(.*\)))\s*$/\1/p" "$1/Makefile" | head -1; }
expand() {
  local d=$1 t=$2 v
  while [[ "$t" =~ \$\(([A-Za-z0-9_]+)\) ]]; do
    v=$(sed -n "s/^${BASH_REMATCH[1]}[[:space:]]*:\?=[[:space:]]*//p" "$d/Makefile" | head -1)
    t=${t//\$\(${BASH_REMATCH[1]}\)/$v}
  done
  echo "$t"; }

build_hash() {
  local d=$1 r=$2 tag=$3 f
  f=$(expand "$d" "$(flags_of "$d" "$r")")
  ( cd "$d" && $NVCC $COMMON $ARCH $f main.cu -o "$TMP/$tag.$r" -lcuda -lgomp ) 2>/dev/null || { echo "$r BUILD-FAIL"; return; }
  local h
  h=$($CUOBJ -sass "$TMP/$tag.$r" | grep -vE '^\s*$|Fatbin|compressed|arch =|code version|host =|compile_size|identifier' | sha256sum | cut -c1-32)
  local g
  g=$(echo "$f" | grep -oE 'RECEM_BUF=[0-9]+' | head -1); [ -z "$g" ] && g="RECEM_BUF=0(TMEM default)"
  echo "$r $h $g"
  rm -f "$TMP/$tag.$r"; }
export -f build_hash flags_of expand; export NVCC CUOBJ COMMON ARCH TMP

echo "$rows" | xargs -P "$JOBS" -I{} bash -c 'build_hash "$0" "{}" pre' "$BASEDIR" | sort > "$PRE"
echo "$rows" | xargs -P "$JOBS" -I{} bash -c 'build_hash "$0" "{}" post' "$PWD"    | sort > "$POST"

same_nt=0; diff_nt=0; same_tm=0; diff_tm=0; fail=0
while read -r r h g; do
  ph=$(awk -v k="$r" '$1==k{print $2}' "$POST")
  [ -z "$ph" ] && { echo "  *** $r missing from POST" | tee -a "$OUT"; fail=1; continue; }
  case "$h$ph" in *BUILD-FAIL*) echo "  *** $r BUILD-FAIL" | tee -a "$OUT"; fail=1; continue;; esac
  if [ "$g" = "RECEM_BUF=0(TMEM default)" ]; then
    if [ "$h" = "$ph" ]; then same_tm=$((same_tm+1)); echo "  TMEM UNCHANGED (hoist did not reach): $r" | tee -a "$OUT"
    else diff_tm=$((diff_tm+1)); fi
  else
    if [ "$h" = "$ph" ]; then same_nt=$((same_nt+1))
    else diff_nt=$((diff_nt+1)); echo "  *** NON-TMEM ROW MOVED (the hoist leaked): $r" | tee -a "$OUT"; fail=1; fi
  fi
done < "$PRE"
{ echo "=== PARTITION ==="
  echo "  non-TMEM identical : $same_nt   (REQUIRED: all)"
  echo "  non-TMEM MOVED     : $diff_nt   (REQUIRED: 0)"
  echo "  TMEM re-baselined  : $diff_tm   (expected: the hoist)"
  echo "  TMEM unchanged     : $same_tm   (hoist did not reach these)"
  echo "=== VERDICT: $([ "$fail" = 0 ] && [ "$diff_nt" = 0 ] && echo PASS || echo FAIL) ==="
} | tee -a "$OUT"
[ "$fail" = 0 ] && [ "$diff_nt" = 0 ]
