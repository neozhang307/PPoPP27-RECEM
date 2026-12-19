#!/usr/bin/env python3
# Appends the cp latency rows and their executed-count check result to results.csv.
import csv, os
D = os.path.dirname(os.path.abspath(__file__))
RES  = os.path.join(D, '../../../bench/results/tmem_latency/results.csv')
CPR  = os.path.join(D, '../../../bench/results/tmem_latency/raw/cp/results_cp.csv')
GATE = os.path.join(D, '../../../bench/results/tmem_latency/raw/cp/gate/counts_gate_cp.csv')

gp = {}
with open(GATE) as f:
    for r in csv.DictReader(f):
        key = (r['family'], r['kind'])
        gp[key] = gp.get(key, True) and (r['gate'] == 'PASS')

def verdict(family, kind):
    if family == 'ld_anchor':
        return 'PASS' if gp.get(('ld_anchor','ld_anchor'), False) else 'FAIL'
    if kind in ('cp_chain_raw','cp_lat_minus_ld'):
        return 'PASS' if gp.get((family,'chain'), False) else 'FAIL'
    if kind == 'cp_issue':
        return 'PASS' if gp.get((family,'issue'), False) else 'FAIL'
    return 'NA'

with open(RES) as f:
    rd = csv.reader(f); hdr = next(rd); rows = [row for row in rd]
hi = {h:i for i,h in enumerate(hdr)}
assert 'count_gate' in hi, 'results.csv missing count_gate column'
rows = [r for r in rows if not (r[hi['family']].startswith('cp_') or r[hi['family']]=='ld_anchor')]

with open(CPR) as f:
    rd = csv.reader(f); ch = next(rd)
    ci = {h:i for i,h in enumerate(ch)}
    for r in rd:
        fam, kind = r[ci['family']], r[ci['kind']]
        newrow = [''] * len(hdr)
        for h in ch:
            if h in hi: newrow[hi[h]] = r[ci[h]]
        newrow[hi['count_gate']] = verdict(fam, kind)
        rows.append(newrow)

with open(RES, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(hdr)
    for r in rows: w.writerow(r)
ncp = sum(1 for r in rows if r[hi['family']].startswith('cp_') or r[hi['family']]=='ld_anchor')
npass = sum(1 for r in rows if (r[hi['family']].startswith('cp_') or r[hi['family']]=='ld_anchor') and r[hi['count_gate']]=='PASS')
print(f"merged: {len(rows)} total rows, {ncp} cp/anchor rows appended, {npass} count_gate=PASS")
