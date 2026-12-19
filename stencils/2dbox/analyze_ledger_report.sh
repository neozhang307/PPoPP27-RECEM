#!/bin/bash
# Prints tables from a ledger written by measure_row.sh.
set -u
LED=${TBS_LEDGER:-${M2B_LEDGER:-build/ledger_tbs.tsv}}
[ -r "$LED" ] || { echo "no ledger: $LED" >&2; exit 2; }

AWKLIB='
function cell(tag,   s) { s=tag; sub(/^(std|ew|bstd|bew)_/,"",s); return s }
function geom(c,   m) { m=c; if (match(m,/_x[0-9]+y[0-9]+_/)) return substr(m,RSTART+1,RLENGTH-2); return "?" }
function nw(c,     m) { m=c; if (match(m,/^b9_n[0-9]+_/))     return substr(m,RSTART+4,RLENGTH-5); return "?" }
function carr(c)      { if (c ~ /_rg_/) return "rg"; if (c ~ /_tm_/) return "tm"; if (c ~ /_sm_/) return "sm"; return "?" }
function sch(c)       { if (c ~ /_ser_/) return "ser"; if (c ~ /_bat_/) return "bat"; if (c ~ /_ful_/) return "ful"; return "?" }
function op(c)        { if (c ~ /_o4_/) return "o4"; if (c ~ /_o0_/) return "o0"; return "?" }
function mrg(c)       { return (c ~ /_M_(L0|S[0-9]+)_/) ? "M" : "-" }
function yseg(c,   m) { m=c; if (match(m,/_S[0-9]+_/)) return substr(m,RSTART+2,RLENGTH-3); return "256" }
function ok(rc,law,mode,extra) {
  if (rc+0 != 0) return 0
  if (mode ~ /anchor/ && law != "PASS") return 0
  if (extra ~ /CLOCKCLASS/) return 0
  return 1
}
'
WHAT=${1:-top}; shift || true

case "$WHAT" in
top)
  N=${1:-25}; MD=${2:-anchor}
  awk -F'\t' -v N="$N" -v MD="$MD" "$AWKLIB"'
    NR==1{next} $6!=MD{next} !ok($22,$15,$6,$24){next}
    { printf "%9.1f  %9.1f  d%s %s  %s\n", $19, $20, $2, $6, cell($1) }
  ' "$LED" | sort -rn | head -"$N"
  ;;
cell)
  RE=${1:?regex}
  awk -F'\t' -v RE="$RE" "$AWKLIB"'
    NR==1{next} cell($1) !~ RE {next}
    { printf "%-52s %-9s d%s %4s MHz  T%-3s dom=%-11s full=%8.1f valid=%8.1f  span_min=%-8s law=%-5s spread=%-7s inner=%-5s rc=%s %s\n",
             cell($1), $6, $2, $4, $9, $7, $19, $20, $13, $15, $18, $11, $22, ($24=="-"?"":$24) }
  ' "$LED"
  ;;
grid)
  C=${1:?carrier}; MD=${2:-anchor}
  awk -F'\t' -v C="$C" -v MD="$MD" "$AWKLIB"'
    NR==1{next} $6!=MD{next} !ok($22,$15,$6,$24){next}
    { c=cell($1); if (carr(c)!=C) next
      k=nw(c)"/"geom(c)"/"op(c)"/"mrg(c)"/S"yseg(c)"/"sch(c)
      t=$9+0; if ($19+0 > v[k,t]) { v[k,t]=$19+0; d[k,t]=$2 }
      ks[k]=1; ts[t]=1 }
    END{ n=0; for (t in ts) tl[n++]=t+0; asort(tl)
         printf "%-30s", "nw/geom/op/M/YSEG/sched"; for(i=1;i<=n;i++) printf "%9s", "T"tl[i]; print ""
         for (k in ks) { printf "%-30s", k; for(i=1;i<=n;i++) printf "%9s", (v[k,tl[i]]?sprintf("%.1f",v[k,tl[i]]):"-"); print "" } }
  ' "$LED" | { read -r h; echo "$h"; sort; }
  ;;
twin)
  T=${1:?T}; MD=${2:-anchor}
  awk -F'\t' -v T="$T" -v MD="$MD" "$AWKLIB"'
    NR==1{next} $6!=MD{next} !ok($22,$15,$6,$24){next} $9+0!=T+0{next}
    { c=cell($1); k=nw(c)"/"geom(c)"/"op(c)"/"mrg(c)"/S"yseg(c)"/"sch(c)
      if ($19+0>v[k,carr(c)]) { v[k,carr(c)]=$19+0; d[k,carr(c)]=$2 }
      ks[k]=1 }
    END{ printf "%-32s %10s %10s %10s %10s %10s\n","nw/geom/op/M/YSEG/sched","REG","TMEM","SMEM","tm/rg","sm/rg"
         for (k in ks) printf "%-32s %10s %10s %10s %10s %10s\n", k,
           (v[k,"rg"]?sprintf("%.1f",v[k,"rg"]):"-"), (v[k,"tm"]?sprintf("%.1f",v[k,"tm"]):"-"),
           (v[k,"sm"]?sprintf("%.1f",v[k,"sm"]):"-"),
           (v[k,"rg"]&&v[k,"tm"]?sprintf("%.3f",v[k,"tm"]/v[k,"rg"]):"-"),
           (v[k,"rg"]&&v[k,"sm"]?sprintf("%.3f",v[k,"sm"]/v[k,"rg"]):"-") }
  ' "$LED" | { read -r h; echo "$h"; sort; }
  ;;
xdie)
  RE=${1:-.}
  awk -F'\t' -v RE="$RE" "$AWKLIB"'
    NR==1{next} !ok($22,$15,$6,$24){next} cell($1) !~ RE {next}
    { k=$6"  "cell($1); if ($19+0>v[k,$2]) v[k,$2]=$19+0; ks[k]=1 }
    END{ printf "%-58s %10s %10s %8s\n","mode  cell","die1","die2","d2/d1"
         for (k in ks) if (v[k,1] && v[k,2])
           printf "%-58s %10.1f %10.1f %8.4f%s\n", k, v[k,1], v[k,2], v[k,2]/v[k,1],
                  ((v[k,2]/v[k,1] < 0.98 || v[k,2]/v[k,1] > 1.02) ? "  *** CROSS-DIE FLAG (>2%)" : "") }
  ' "$LED" | { read -r h; echo "$h"; sort; }
  ;;
void)
  awk -F'\t' "$AWKLIB"'
    NR==1{next} ok($22,$15,$6,$24){next}
    { printf "UNQUOTABLE  %-52s mode=%-9s rc=%s law=%s extra=%s  %s\n", cell($1), $6, $22, $15, $24, $23 }
  ' "$LED"
  ;;
*) echo "unknown: $WHAT" >&2; exit 2 ;;
esac
