#!/bin/bash
# Sorts a bench ledger by throughput and keeps the top N of each group.
set -u
BEN=${1:?bench.tsv}
N=${2:-10}
OUT=${3:-${BEN%.tsv}.top${N}.tsv}

head -1 "$BEN" | sed 's/^/rank\tgroup\t/' > "$OUT"
awk -F'\t' -v OFS='\t' -v N="$N" '
  NR==1 { next }
  $30=="BENCH" && $28+0>0 {
    g = $1 "/f" ($2==1?64:32) "/rad" $3 "/" $12 "/" $13
    rows[g, ++cnt[g]] = $0
    perf[g, cnt[g]]   = $28+0
  }
  END {
    for (g in cnt) {
      n = cnt[g]
      for (i = 1; i <= (n < N ? n : N); i++) {
        best = i
        for (j = i+1; j <= n; j++) if (perf[g,j] > perf[g,best]) best = j
        tr = rows[g,i]; rows[g,i] = rows[g,best]; rows[g,best] = tr
        tp = perf[g,i]; perf[g,i] = perf[g,best]; perf[g,best] = tp
        print i, g, rows[g,i]
      }
    }
  }' "$BEN" | sort -t$'\t' -k2,2 -k1,1n >> "$OUT"

echo "=== top-$N per (tree,dtype,rad,carrier,sched) ==="
awk -F'\t' 'NR>1{
    if ($2 != last) { if (last != "") print ""; printf "  %s\n", $2; last=$2 }
    printf "   %2s. %10.1f GC*st/s  T%-2s n%-3s x%-2s y%-2s z%-3s lead%-3s zseg/yseg=%s/%s o%-2s pack%-2s tmseg%-2s minc%-2s | regs=%-4s spill=%-4s smem=%-7s ctas=%-2s warps=%-3s rho=%-7s | dom=%s die%s @%sMHz\n",
      $1, $30, $6, $7, $8, $9, $10, $11, $12, $13, $16, $17, $18, $19, $24, $25, $26, $27, $28, $29, $21, $22, $23
  }' "$OUT"
echo
echo "top-N file: $OUT"
