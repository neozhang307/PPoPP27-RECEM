#!/bin/bash
# Expands a plan file into the list of configurations.
# Usage: ./gen_cells.sh <plan-file> [--count]
set -u
PLAN=${1:?plan file}
MODE=${2:-}
SELF=$(cd "$(dirname "$0")" && pwd)
. "$SELF/campaign_lib.sh"

[ -r "$PLAN" ] || recem_die "no such plan: $PLAN"

TREES=$(awk '$1=="TREE"{for(i=2;i<=NF;i++) printf "%s ",$i}' "$PLAN")
DTYPES=$(awk '$1=="DTYPE"{for(i=2;i<=NF;i++) printf "%s ",$i}' "$PLAN")
[ -n "$TREES" ]  || recem_die "plan has no TREE line"
[ -n "$DTYPES" ] || recem_die "plan has no DTYPE line"

OUT=$(mktemp "${TMPDIR:-/tmp}/gencells.XXXXXX")
trap 'rm -f "$OUT"' EXIT

for tree in $TREES; do
  [ -d "$(recem_tree_dir "$tree")" ] || recem_die "no tbs tree at $(recem_tree_dir "$tree")"
  ND=$(recem_tree_ndim "$tree")
  DOM=$(awk -v t="DOMAIN@$tree" '$1==t{print $2}' "$PLAN")
  [ -z "$DOM" ] && DOM=$(awk '$1=="DOMAIN"{print $2}' "$PLAN")
  [ -z "$DOM" ] && DOM=$([ "$ND" = 3 ] && echo 512x512x512 || echo 8192x8192)
  HAS_TMSEG=$(recem_tree_has_knob "$tree" RECEM_TM_SEG    && echo 1 || echo 0)
  HAS_PACK=$( recem_tree_has_knob "$tree" RECEM_HALO_PACK && echo 1 || echo 0)
  for dt in $DTYPES; do
    awk -v TREE="$tree" -v ND="$ND" -v DT="$dt" -v DOMAIN="$DOM" \
        -v HAS_TMSEG="$HAS_TMSEG" -v HAS_PACK="$HAS_PACK" '
      { sub(/[[:space:]]*#.*$/, "") }
      /^[[:space:]]*$/ { next }
      $1=="TOPN" { next }
      $1=="AXIS" || $1=="AXIS@" TREE {
        vals=""; for (i=3;i<=NF;i++) vals = vals (vals==""?"":" ") $i
        if ($1=="AXIS") { if (!(($2) in base)) { border[++nb]=$2 }; base[$2]=vals }
        else            { if (!(($2) in base)) { border[++nb]=$2 }; ovr[$2]=vals }
        next
      }
      END {
        for (b=1;b<=nb;b++) {
          k=border[b]; v=(k in ovr) ? ovr[k] : base[k]
          if (v=="" || v=="NONE") continue
          na++; aname[na]=k; ac[na]=split(v, tmpv, " ")
          for (i=1;i<=ac[na];i++) av[na,i]=tmpv[i]
        }
        if (na==0) { print "gen_cells: plan has no AXIS line" > "/dev/stderr"; exit 1 }
        norder=split("rad T nwarp rtx rty rtz lead zseg yseg buf sched opform ring_pack tm_seg mincta", ord, " ")
        for (i=1;i<=norder;i++) canon[ord[i]]=i
        for (i=1;i<=na;i++) idx[i]=1
        while (1) {
          for (i=1;i<=na;i++) raw[aname[i]] = av[i,idx[i]]
          emit()
          k=na
          while (k>=1) { idx[k]++; if (idx[k]<=ac[k]) break; idx[k]=1; k-- }
          if (k<1) break
        }
      }
      function gcd_(a, b,   t) { while (b) { t = a % b; a = b; b = t } return a }
      function lcm_(a, b) { return a / gcd_(a, b) * b }
      function slab_monolithic(rad, rty) { return lcm_(2*rad+1, rty<1 ? 1 : rty) }
      function floor_of(k, rad, rty, rtz,   f) {
        if (k=="rtz")  return 2*rad+1
        if (k=="rty")  return (ND==3 ? (rad>1?rad:1) : 1)
        if (k=="rtx")  return 1
        if (k=="lead") return (ND==3 ? rtz \
                              : (TREE=="2dstar-monolithic" ? 2*slab_monolithic(rad, rty) - 1 : 2*rad+rty))
        return 1
      }
      function resolve(k, v, rad, rty, rtz,   n) {
        if (v=="auto") return floor_of(k, rad, rty, rtz)
        if (v ~ /^f\+[0-9]+$/) { n=substr(v,3)+0; return floor_of(k, rad, rty, rtz)+n }
        return v
      }
      function emit(   cell, i, k, v, rad, T, nw, rtx, rty, rtz, lead, yseg, sch, cls, det, o, vals, nk, keys) {
        rad = raw["rad"]+0; if (rad<1) rad=1
        T   = raw["T"]+0;   if (T<1) T=1
        nw  = ("nwarp" in raw) ? raw["nwarp"]+0 : 4
        rtx = ("rtx" in raw) ? resolve("rtx", raw["rtx"], rad,0,0)+0 : 1
        rty = ("rty" in raw) ? resolve("rty", raw["rty"], rad,0,0)+0 : (ND==3?rad:1)
        rtz = (ND==3 && ("rtz" in raw)) ? resolve("rtz", raw["rtz"], rad,rty,0)+0 : 0
        lead= ("lead" in raw) ? resolve("lead", raw["lead"], rad,rty,rtz)+0 : 0
        yseg= ("yseg" in raw) ? raw["yseg"]+0 : 0
        sch = ("sched" in raw) ? raw["sched"] : "SER"
        cls="-"; det="-"
        if (32*rtx - 2*rad*T <= 0) { cls="VOID-GEOM"; det="prefilter: SX=32*RTX-2*RAD*T<=0 (x erosion exhausts the tile)" }
        else if (ND==3 && nw*rty - 2*rad*T <= 0) { cls="VOID-GEOM"; det="prefilter: SY=NWARP*RTY-2*RAD*T<=0 (y erosion exhausts the tile)" }
        else if (ND==2 && 32*rtx < rad) { cls="VOID-GEOM"; det="prefilter: 32*RTX<RAD (x halo would reach past one warp)" }
        else if (ND==3 && rtz < 2*rad+1) { cls="VOID-GEOM"; det="prefilter: RTZ<2*RAD+1 (window shallower than the star)" }
        else if (ND==3 && lead>0 && lead < rtz) { cls="VOID-T"; det="prefilter: LEAD<RTZ (CQ residency depth law)" }
        else if (ND==2 && TREE!="2dstar-monolithic" && yseg>0 && rty>0 && yseg % rty != 0) { cls="VOID-T"; det="prefilter: YSEG%RTY!=0 (YSEG must be a whole number of visits)" }
        else if (TREE=="2dstar-monolithic" && lead>0 && lead+1 < 2*slab_monolithic(rad, rty)) { cls="VOID-T"; det="prefilter: LEAD+1 < 2*S (slab ring needs NRES>=2; S=lcm(2*RAD+1,RTY))" }
        else if (TREE=="2dstar-monolithic" && rty>1 && raw["opform"]+0 != 2) { cls="VOID-T"; det="prefilter: GROUP_Y>1 needs OPFORM=2 (the merged group body is chained-only)" }
        else if (sch=="FUL" && (TREE=="3dbox" || TREE=="3dpoisson")) { cls="VOID-T"; det="prefilter: " TREE " static_assert-REFUSES SCHED_FUL" }
        else if (sch=="FUL" && T%2 != 0) { cls="VOID-T"; det="prefilter: SCHED_FUL needs even T (odd T needs global-phase lz parity)" }
        vals["rad"]=rad; vals["T"]=T
        if ("nwarp" in raw) vals["nwarp"]=nw
        if ("rtx"   in raw) vals["rtx"]=rtx
        if ("rty"   in raw) vals["rty"]=rty
        if (ND==3 && ("rtz" in raw)) vals["rtz"]=rtz
        if ("lead"  in raw) vals["lead"]=lead
        if (ND==3 && ("zseg" in raw)) vals["zseg"]=raw["zseg"]
        if (ND==2 && ("yseg" in raw)) vals["yseg"]=yseg
        if ("buf"    in raw) vals["buf"]=raw["buf"]
        if ("sched"  in raw) vals["sched"]=sch
        if ("opform" in raw) vals["opform"]=raw["opform"]
        if ("mincta" in raw) vals["mincta"]=raw["mincta"]
        if (("ring_pack" in raw) && HAS_PACK)  vals["ring_pack"]=raw["ring_pack"]
        if (("tm_seg"    in raw) && HAS_TMSEG) vals["tm_seg"]=raw["tm_seg"]
        for (i=1;i<=na;i++) { k=aname[i]; if (!(k in canon)) vals[k]=raw[k] }
        cell=""; xtra=""
        for (i=1;i<=norder;i++) { k=ord[i]; if (k in vals) cell = cell (cell==""?"":";") k "=" vals[k] }
        for (i=1;i<=na;i++) { k=aname[i]; if (!(k in canon)) {
            cell = cell (cell==""?"":";") k "=" vals[k]
            xtra = xtra (xtra==""?"":";") k "=" vals[k] } }
        if (xtra=="") xtra="-"
        key = TREE "|" DT
        for (i=1;i<=norder;i++) { k=ord[i]
          key = key "|" ((k in vals) ? vals[k] : (k=="buf" ? "rg" : (k=="sched" ? "SER" : "-"))) }
        key = key "|" xtra
        printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", TREE, DT, cell, cls, det, DOMAIN, key
      }
    ' "$PLAN" >> "$OUT"
  done
done

sort -u -t$'\t' -k1,1 -k2,2 -k3,3 "$OUT" > "$OUT.u"
if [ "$MODE" = "--count" ]; then
  awk -F'\t' '{n++; if($4!="-") p[$4]++} END{printf "cells: %d\n", n;
    for(k in p) printf "  prefiltered %-11s %d\n", k, p[k]}' "$OUT.u"
else
  cat "$OUT.u"
fi
rm -f "$OUT.u"
