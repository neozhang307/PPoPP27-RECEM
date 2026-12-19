#!/bin/bash
# Functions shared by the search scripts: toolchain, configuration key, compile flags.
# Source this file; it runs nothing.
set -u

RECEM_ENGINE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECEM_ASSETS=${RECEM_ASSETS:-$([ -d "$RECEM_ENGINE/plans" ] && printf '%s' "$RECEM_ENGINE" || (cd "$RECEM_ENGINE/.." && pwd))}
recem_probe_trees() {
  local d=$1 c
  while :; do
    for c in "$d/src" "$d/stencils"; do
      [ -d "$c" ] && [ -n "$(find "$c" -maxdepth 2 -name kernel.cuh -print -quit 2>/dev/null)" ] \
        && { printf '%s' "$c"; return 0; }
    done
    [ "$d" = "/" ] && return 1
    d=$(cd "$d/.." && pwd)
  done
}
RECEM_STENCILS=${RECEM_TREES_DIR:-$(recem_probe_trees "$RECEM_ENGINE")}
[ -n "$RECEM_STENCILS" ] || {
  printf 'campaign: no stencil trees found in src/ or stencils/ at or above %s\n' "$RECEM_ENGINE" >&2
  printf '          set RECEM_TREES_DIR to the directory holding the trees\n' >&2
  exit 1
}
RECEM_ROOT=${RECEM_ROOT:-$(cd "$RECEM_STENCILS/.." && pwd)}
CUDA_HOME=${CUDA_HOME:-$(ls -d /shared/software/hpc_sdk/Linux_$(uname -m)/26.3/cuda \
                              /opt/nvidia/hpc_sdk/Linux_$(uname -m)/26.3/cuda 2>/dev/null | head -1)}
RECEM_NVCC="$CUDA_HOME/bin/nvcc"
RECEM_SM_ARCH=${RECEM_SM_ARCH:-100a}
RECEM_ARCH="-gencode arch=compute_${RECEM_SM_ARCH},code=sm_${RECEM_SM_ARCH}"
RECEM_LINEINFO=${RECEM_LINEINFO:-0}
RECEM_COMMON="-O3 -std=c++17 -Xptxas -v --expt-relaxed-constexpr -Xcompiler -fopenmp"
[ "$RECEM_LINEINFO" = 1 ] && RECEM_COMMON="$RECEM_COMMON -lineinfo"
RECEM_LIBS="-lcuda -lgomp"
export RECEM_ROOT RECEM_STENCILS RECEM_ENGINE RECEM_ASSETS CUDA_HOME RECEM_NVCC RECEM_SM_ARCH RECEM_ARCH RECEM_COMMON RECEM_LIBS

RECEM_LEDGER_HEADER=$'tree\tdtype\trad\tT\tnwarp\trtx\trty\trtz\tlead\tzseg\tyseg\tbuf\tsched\topform\tring_pack\ttm_seg\tmincta\textra\tdomain\tdie\tsm_clock\tregs\tspills\tsmem_bytes\tctas_per_sm\twarps_per_sm\trho\tgcells_full\tgcells_valid\tclass\tdetail'
export RECEM_LEDGER_HEADER

recem_die() { printf 'campaign: %s\n' "$*" >&2; exit 1; }

recem_tree_dir()  { printf '%s/%s' "$RECEM_STENCILS" "$1"; }
recem_tree_ndim() { case "$1" in 2d*) echo 2 ;; 3d*) echo 3 ;; *) echo 3 ;; esac; }

recem_tree_knobs() {
  local tree=$1 d; d=$(recem_tree_dir "$tree")
  local cache="${RECEM_CACHE:-/tmp}/knobs.$tree"
  [ -s "$cache" ] && { cat "$cache"; return; }
  mkdir -p "$(dirname "$cache")"
  local src_main="$d/main.cu" src_kern="$d/kernel.cuh"
  [ -r "$src_main" ] || recem_die "knob discovery: cannot read $src_main (tree '$tree')"
  [ -r "$src_kern" ] || recem_die "knob discovery: cannot read $src_kern (tree '$tree')"
  local denied; denied=$(awk '
      /^[[:space:]]*#[[:space:]]*ifdef[[:space:]]+RECEM_/ { k=$0; sub(/.*ifdef[[:space:]]+/,"",k); sub(/[^A-Za-z0-9_].*/,"",k); pend=k; n=0; next }
      pend != "" { n++; if ($0 ~ /^[[:space:]]*#[[:space:]]*error/) { print pend; pend="" } else if (n > 3) pend="" }
    ' "$src_main" "$src_kern" | sort -u)
  grep -ohE 'RECEM_[A-Z0-9_]+' "$src_main" "$src_kern" | sort -u \
    | grep -vxF "${denied:-__none__}" > "$cache"
  [ -s "$cache" ] || { rm -f "$cache"; recem_die "knob discovery for '$tree' produced an EMPTY set - broken discovery, not a clean tree"; }
  cat "$cache"
}

recem_tree_has_knob() { recem_tree_knobs "$1" | grep -qx "$2"; }

recem_cell_get() {
  local v; v=$(printf '%s;' "$1" | tr ';' '\n' | awk -F= -v k="$2" '$1==k{print $2; exit}')
  printf '%s' "${v:-${3:-}}"
}

recem_buf_num()  { case "$1" in rg) echo 2 ;; sm) echo 1 ;; tm) echo 0 ;; *) echo "$1" ;; esac; }
recem_sched_num(){ case "$1" in SER) echo 0 ;; BAT) echo 1 ;; SERX) echo 2 ;; FUL) echo 3 ;; HPF) echo 4 ;; *) echo "$1" ;; esac; }

recem_cell_flags() {
  local tree=$1 dt=$2 cell=$3 f k v knobs
  knobs=$(recem_tree_knobs "$tree")
  f="-DRECEM_F64=$dt"
  _emit() {
    [ -z "$2" ] && return
    printf '%s\n' "$knobs" | grep -qx "$1" && f="$f -D$1=$2"
  }
  _emit RECEM_RAD       "$(recem_cell_get "$cell" rad)"
  _emit RECEM_T         "$(recem_cell_get "$cell" T)"
  _emit RECEM_NWARP     "$(recem_cell_get "$cell" nwarp)"
  _emit RECEM_RTX       "$(recem_cell_get "$cell" rtx)"
  local _rty; _rty=$(recem_cell_get "$cell" rty)
  _emit RECEM_RTY       "$_rty"
  _emit RECEM_GROUP_Y   "$_rty"
  if [ -n "$_rty" ] && ! printf '%s' "$f" | grep -qE ' -DRECEM_(RTY|GROUP_Y)='; then
    echo "FATAL: tree '$tree' accepts neither RECEM_RTY nor RECEM_GROUP_Y, so the" >&2
    echo "       ledger's rty=$_rty would be silently dropped from the build line." >&2
    return 2
  fi
  _emit RECEM_RTZ       "$(recem_cell_get "$cell" rtz)"
  _emit RECEM_TMA_DEPTH      "$(recem_cell_get "$cell" lead)"
  _emit RECEM_ZSEG      "$(recem_cell_get "$cell" zseg)"
  _emit RECEM_YSEG      "$(recem_cell_get "$cell" yseg)"
  _emit RECEM_BUF       "$(recem_buf_num   "$(recem_cell_get "$cell" buf rg)")"
  _emit RECEM_SCHED     "$(recem_sched_num "$(recem_cell_get "$cell" sched SER)")"
  _emit RECEM_OPFORM    "$(recem_cell_get "$cell" opform)"
  _emit RECEM_HALO_PACK "$(recem_cell_get "$cell" ring_pack)"
  _emit RECEM_TM_SEG    "$(recem_cell_get "$cell" tm_seg)"
  _emit RECEM_MINCTA    "$(recem_cell_get "$cell" mincta)"
  local pair
  for pair in $(printf '%s' "$cell" | tr ';' ' '); do
    k=${pair%%=*}; v=${pair#*=}
    case "$k" in rad|T|nwarp|rtx|rty|rtz|lead|zseg|yseg|buf|sched|opform|ring_pack|tm_seg|mincta) continue ;; esac
    _emit "RECEM_$(printf '%s' "$k" | tr '[:lower:]' '[:upper:]')" "$v"
  done
  unset -f _emit
  printf '%s' "$f"
}

recem_cell_extra() {
  local out="" pair k
  for pair in $(printf '%s' "$1" | tr ';' ' '); do
    k=${pair%%=*}
    case "$k" in rad|T|nwarp|rtx|rty|rtz|lead|zseg|yseg|buf|sched|opform|ring_pack|tm_seg|mincta) continue ;; esac
    out="${out:+$out;}$pair"
  done
  printf '%s' "${out:--}"
}

recem_cell_key() {
  printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
    "$1" "$2" \
    "$(recem_cell_get "$3" rad -)"  "$(recem_cell_get "$3" T -)"      "$(recem_cell_get "$3" nwarp -)" \
    "$(recem_cell_get "$3" rtx -)"  "$(recem_cell_get "$3" rty -)"    "$(recem_cell_get "$3" rtz -)" \
    "$(recem_cell_get "$3" lead -)" "$(recem_cell_get "$3" zseg -)"   "$(recem_cell_get "$3" yseg -)" \
    "$(recem_cell_get "$3" buf rg)" "$(recem_cell_get "$3" sched SER)" "$(recem_cell_get "$3" opform -)" \
    "$(recem_cell_get "$3" ring_pack -)" "$(recem_cell_get "$3" tm_seg -)" "$(recem_cell_get "$3" mincta -)" \
    "$(recem_cell_extra "$3")" "$4"
}

recem_row() {
  local tree=$1 dt=$2 cell=$3
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$tree" "$dt" \
    "$(recem_cell_get "$cell" rad -)"  "$(recem_cell_get "$cell" T -)"   "$(recem_cell_get "$cell" nwarp -)" \
    "$(recem_cell_get "$cell" rtx -)"  "$(recem_cell_get "$cell" rty -)" "$(recem_cell_get "$cell" rtz -)" \
    "$(recem_cell_get "$cell" lead -)" "$(recem_cell_get "$cell" zseg -)" "$(recem_cell_get "$cell" yseg -)" \
    "$(recem_cell_get "$cell" buf rg)" "$(recem_cell_get "$cell" sched SER)" "$(recem_cell_get "$cell" opform -)" \
    "$(recem_cell_get "$cell" ring_pack -)" "$(recem_cell_get "$cell" tm_seg -)" "$(recem_cell_get "$cell" mincta -)" \
    "$(recem_cell_extra "$cell")" \
    "${4:--}" "${5:--}" "${6:--}" "${7:--}" "${8:--}" "${9:--}" "${10:--}" "${11:--}" "${12:--}" \
    "${13:--}" "${14:--}" "${15:--}" "${16:--}"
}

recem_ptxas_account() {
  awk '
    function shortname(s) {
      if (s ~ /recem_stencil/) return "recem_stencil"
      return (length(s) > 60) ? substr(s, 1, 57) "..." : s
    }
    function note(k) { if (!(k in seen)) { seen[k] = 1; order[++nsym] = k } cur = k }
    /Compiling entry function/ {
      n = split($0, q, "\047")
      if (n >= 2 && q[2] != "") note(q[2])
      next
    }
    /Function properties for/ {
      t = $0; sub(/^.*Function properties for[ \t]*/, "", t); sub(/[ \t]+$/, "", t)
      if (t != "") note(t)
      next
    }
    /bytes stack frame/ {
      if (cur == "") note("(unnamed)")
      for (i = 2; i <= NF; i++) {
        if ($i != "bytes") continue
        if      ($(i+1) == "stack")                          stack[cur] += $(i-1) + 0
        else if ($(i+1) == "spill" && $(i+2) ~ /^stores/)    sst[cur]   += $(i-1) + 0
        else if ($(i+1) == "spill" && $(i+2) ~ /^loads/)     sld[cur]   += $(i-1) + 0
      }
      next
    }
    /Used [0-9]+ registers/ {
      if (cur == "") next
      for (i = 1; i < NF; i++)
        if ($i == "Used" && $(i+2) ~ /^registers/ && $(i+1) + 0 > regs[cur] + 0) regs[cur] = $(i+1) + 0
      next
    }
    END {
      for (i = 1; i <= nsym; i++) if (order[i] ~ /recem_stencil/) sel[++nsel] = order[i]
      if (nsel == 0) { fb = 1; for (i = 1; i <= nsym; i++) sel[++nsel] = order[i] }
      if (nsel == 0) { print "-\t0\t0\t-"; exit }
      bspill = -1; bstack = 0; bsym = ""; bregs = 0
      for (i = 1; i <= nsel; i++) {
        k = sel[i]; sp = sst[k] + sld[k]
        if (sp > bspill || (sp == bspill && stack[k] + 0 > bstack)) { bspill = sp; bsym = k }
        if (stack[k] + 0 > bstack) bstack = stack[k] + 0
        if (regs[k]  + 0 > bregs)  bregs  = regs[k]  + 0
      }
      printf "%s\t%d\t%d\t%s%s\n", (bregs > 0 ? bregs "" : "-"), bspill, bstack,
             (fb ? "ALL:" : ""), shortname(bsym)
    }
  ' "$1" 2>/dev/null
}

recem_classify_log() {
  local log=$1 rc=$2 regs spill stack kern st detail
  IFS=$'\t' read -r regs spill stack kern < <(recem_ptxas_account "$log")
  : "${regs:=-}"; : "${spill:=0}"; : "${stack:=0}"; : "${kern:=-}"
  if [ "$rc" -ne 0 ]; then
    regs=-; spill=-
    detail=$(grep -oE 'static assertion failed with "[^"]*"|static assertion failed[^"]*|#error[^\n]*|error: "[^"]*"' "$log" \
             | head -1 | tr '\t' ' ' | cut -c1-400)
    [ -z "$detail" ] && detail=$(grep -m1 -E '\berror\b' "$log" | tr '\t' ' ' | cut -c1-400)
    st=VOID-T
    local probe=$detail; [ -z "$probe" ] && probe=$(tr '\n' ' ' < "$log")
    case "$probe" in
      *'headroom-unit law'*|*'tcgen05.alloc'*|*'TMEM segment'*) st=VOID-ALLOC ;;
      *erosion*|*VOID-G*)                                      st=VOID-GEOM ;;
      *VOID-S*|*sharedMemPerBlockOptin*)                       st=VOID-S ;;
    esac
  elif [ "$spill" -gt 0 ] || [ "$stack" -gt 0 ]; then
    st=VOID-R; detail="spill=${spill}B (stores+loads) stack=${stack}B kern=${kern}"
  else
    st=CLEAN; detail=-
  fi
  printf '%s\t%s\t%s\t%s' "$st" "${regs:--}" "$spill" "${detail:--}"
}

recem_ledger_init() {
  if [ -s "$1" ]; then
    head -1 "$1" | grep -q '^tree' || recem_die "ledger $1 exists but has a foreign header"
  else
    printf '%s\n' "$RECEM_LEDGER_HEADER" > "$1"
  fi
}

recem_append() {
  local lk="$1.lock"
  flock "$lk" -c "cat >> '$1'"
}

recem_done_keys() {
  local led=$1; local out="${led%.tsv}.done.keys"
  awk -F'\t' 'NR>1{printf "%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s\n",
      $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19}' "$led" 2>/dev/null \
    | sort -u > "$out"
  printf '%s' "$out"
}

recem_kill_tree() {
  local root=$1 sig=${2:-TERM} gen kids all
  all=$root; gen=$root
  while [ -n "$gen" ]; do
    kids=$(ps -eo pid,ppid --no-headers | awk -v P="$(printf '%s' "$gen" | tr ' ' '|')" \
            'BEGIN{n=split(P,a,"|"); for(i=1;i<=n;i++) want[a[i]]=1}
             want[$2]{printf "%s ", $1}')
    [ -z "$kids" ] && break
    all="$all $kids"; gen=$kids
  done
  local p; for p in $(printf '%s\n' $all | tac); do kill -"$sig" "$p" 2>/dev/null; done
  printf 'killed (signal %s) pids: %s\n' "$sig" "$all"
}

recem_sm_clock() {
  nvidia-smi -i "$1" --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | tr -dc 0-9
}
