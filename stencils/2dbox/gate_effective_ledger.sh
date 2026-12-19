#!/usr/bin/env bash
# Checks that every timed row of a ledger has its device, clock and span fields.
# Usage: ./gate_effective_ledger.sh [ledger.tsv]
set -u
LEDGER=${1:-${TBS_LEDGER:-build/ledger_tbs.tsv}}
[ -f "$LEDGER" ] || { echo "LEDGER-MISSING: $LEDGER"; exit 2; }

awk -F'\t' -v F="$LEDGER" '
function fail(law, msg) { printf "  [FAIL] %-4s %s\n", law, msg; nf++ }
function ok(law, msg)   { printf "  [ ok ] %-4s %s\n", law, msg; np++ }
BEGIN {
  split("tag die clk_pre clk_mid clk_post mode run_dom valid_dom T cset inner spans span_min_ms " \
        "span_med_ms law resizes t_med_ms spread full_GCs valid_GCs EV rc log extra", want, " ")
  NW=24
  n=0; nt=0; nuntimed=0; np=0; nf=0; nfield=0
  l2=0; l3=0; l4=0; l5=0; l6=0; nev_ok=0; nev_unreg=0
}
NR==1 {
  bad=0
  if (NF != NW) { fail("L1", "header has " NF " columns, want " NW); bad=1 }
  for (i=1; i<=NW && !bad; i++) if ($i != want[i]) { fail("L1", "column " i " is \"" $i "\", want \"" want[i] "\""); bad=1 }
  if (!bad) ok("L1", "schema header = the 24 canonical columns, in order")
  next
}
{
  n++
  if (NF != NW) { fail("L1", "row " NR " (" $1 ") has " NF " fields, want " NW); nfield++ }
  tag=$1; die=$2; cpre=$3; cmid=$4; cpost=$5; mode=$6; spans=$12; smin=$13; law=$15
  full=$19; ev=$21; rc=$22; lg=$23; extra=$24
  timed = (mode ~ /anchor$/ || mode ~ /bench$/)
  if (lg == "" || lg == "-")      { fail("L6", tag ": no log column"); l6++ }
  else {
    if (seenlog[lg]++)            { fail("L6", tag ": log " lg " is claimed by " seenlog[lg] " rows (append-suffix lost)"); l6++ }
    if (system("test -f \"" lg "\"") != 0) { fail("L6", tag ": log file " lg " does not exist"); l6++ }
  }
  if (!timed) { nuntimed++; next }
  nt++
  if (rc+0 != 0)                  { fail("L2", tag ": rc=" rc " - not a number"); l2++ }
  if (law != "PASS")              { fail("L2", tag ": law=" law " - the anchor span law did not pass"); l2++ }
  if (spans+0 < 5)                { fail("L2", tag ": spans=" spans " < 5"); l2++ }
  if (smin+0 < 100)               { fail("L2", tag ": span_min_ms=" smin " < 100 (protocol floor)"); l2++ }
  if (full == "" || full == "-")  { fail("L2", tag ": no full-domain rate on a timed row"); l2++ }
  if (die != "1" && die != "2")   { fail("L3", tag ": timed row on die " die " (0 = degraded, 3 = reserved)"); l3++ }
  if (cpre=="?"||cmid=="?"||cpost=="?"||cpre==""||cmid==""||cpost=="") { fail("L3", tag ": missing clock sample(s) " cpre "/" cmid "/" cpost); l3++ }
  if (cmid+0 == 1095 && extra !~ /CLOCKCLASS-FLAG/) { fail("L4", tag ": mid-run clock 1095 MHz (degraded class) and NO stamp"); l4++ }
  if (ev == "-" || ev == "") {
    if (extra !~ /EV-UNREGISTERED/) { fail("L5", tag ": empty EV and no EV-UNREGISTERED stamp"); l5++ }
    else nev_unreg++
  } else if (ev+0 > 0 && full+0 > 0) {
    r = (full+0)/(ev+0)
    if ((r < 0.5 || r > 2.0) && extra !~ /EV-DEVIATION/) { fail("L5", tag ": measured/EV = " sprintf("%.3f", r) " outside [0.5,2] and NOT stamped EV-DEVIATION"); l5++ }
    else nev_ok++
  }
  key = tag SUBSEP die
  if (!(key in seen)) { seen[key]=1; tags[tag]=1; rate[key]=full+0 }
  else if (full+0 > 0) { rate[key] = (rate[key] + full) / 2 }
}
END {
  if (nfield==0 && NR>1) ok("L1", n " data row(s), all with " NW " fields")
  if (l6==0)             ok("L6", "every row names an existing, uniquely-owned log file (append-suffix law holds)")
  if (nt==0) { fail("L8", "the ledger has NO timed rows - every other law would pass vacuously"); }
  else {
    ok("L8", nt " timed row(s) (+" nuntimed " untimed)")
    if (l2==0) ok("L2", "every timed row is quotable: rc=0, LAW=PASS, spans>=5, span_min>=100 ms")
    if (l3==0) ok("L3", "every timed row is on a perf die (1 or 2) with all three clock samples")
    if (l4==0) ok("L4", "no unstamped degraded-clock row")
    if (l5==0) ok("L5", "EV accounted on every timed row (" nev_ok " with a value, " nev_unreg " explicitly unregistered)")
    npair=0; nflag=0
    for (t in tags) {
      k1 = t SUBSEP "1"; k2 = t SUBSEP "2"
      if ((k1 in rate) && (k2 in rate) && rate[k1] > 0 && rate[k2] > 0) {
        npair++
        d = rate[k2]/rate[k1]; if (d < 1) d = 1/d
        if (d > 1.02) { fail("L7", t ": die1=" rate[k1] " die2=" rate[k2] " ratio " sprintf("%.4f", d) " > 2%"); nflag++ }
        else printf "         L7   %-46s die1=%-8s die2=%-8s ratio %.4f\n", t, rate[k1], rate[k2], rate[k2]/rate[k1]
      }
    }
    if (npair == 0) printf "  [note] L7   no tag was measured on BOTH dies - cross-die replication is NOT demonstrated by this ledger\n"
    else if (nflag == 0) ok("L7", npair " cross-die pair(s), every ratio within 2%")
  }
  printf "\nLEDGER VALIDATION (%s): pass=%d FAIL=%d over %d row(s)\n", F, np, nf, n
  exit (nf == 0 ? 0 : 1)
}' "$LEDGER"
