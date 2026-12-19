#!/bin/bash
# Print the build and run commands of one configuration in paper_configs.tsv.
# Nothing is compiled or run.
# Usage: ./configs/commands.sh <cfgtag> [common-domain|exact-fill] [gb200|b300]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
TSV="$HERE/paper_configs.tsv"
TAG=${1:?usage: commands.sh <cfgtag> [common-domain|exact-fill] [gb200|b300]}
SET=${2:-}; MACH=${3:-}

rows=$(awk -F'\t' -v t="$TAG" -v s="$SET" -v m="$MACH" \
  '$1 !~ /^#/ && $15 == t && (s == "" || $1 == s) && (m == "" || $3 == m)' "$TSV")
n=$(printf '%s' "$rows" | grep -c . || true)
[ "$n" -ge 1 ] || { echo "commands.sh: no row for cfgtag '$TAG'${SET:+ in set $SET}${MACH:+ on $MACH}" >&2; exit 1; }
if [ "$n" -gt 1 ]; then
  echo "commands.sh: '$TAG' matches $n rows; name the set and the machine:" >&2
  printf '%s\n' "$rows" | awk -F'\t' '{ printf "  %s %s %s\n", $15, $1, $3 }' >&2
  exit 1
fi

IFS=$'\t' read -r set fig mach arch prec wl tree backend T nwarp dom rate reps cset tag flags <<< "$rows"
args=$(printf '%s' "$dom" | tr 'x' ' ')
COMMON="-O3 -std=c++17 -Xptxas -v --expt-relaxed-constexpr -Xcompiler -fopenmp"
GENCODE="-gencode arch=compute_${arch},code=sm_${arch}"

echo "# $wl, $prec, $backend, T=$T on $mach ($set, Fig. $fig): $rate GStencil/s as measured"
if [ "$set" = common-domain ]; then
  echo "cd stencils/compare"
  echo "make SM_ARCH=$arch CFG_NAME=$tag CFG_FLAGS=\"$flags -DRECEM_CMP_TAG='\\\"$tag\\\"'\" build/c_${tree}_${tag}"
  echo "./build/c_${tree}_${tag} $args --tsv=compare.tsv --die-label=die0 --cset=$cset"
else
  echo "cd stencils/$tree && mkdir -p build"
  echo "\$CUDA_HOME/bin/nvcc $COMMON $GENCODE $flags main.cu -o build/$tag -lcuda -lgomp"
  echo "./build/$tag $args check 1 $T 0 $cset        # correctness gate"
  echo "./build/$tag $args anchor $reps $T 0 $cset   # raise the count if a timed span is under 100 ms"
fi
