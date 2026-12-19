#!/usr/bin/env python3
# Adds the result of the executed-count check to each row of results.csv.
import csv, os, sys
D = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(D, '../../../bench/results/tmem_latency/results.csv')
GATE = os.path.join(D, '../../../bench/results/tmem_latency/raw/gate/counts_gate.csv')

gv = {}
famname = {'0':'32x32b','1':'16x64b','2':'16x128b','3':'16x256b','4':'16x32bx2',
           'lds':'LDS','shfl':'SHFL'}
with open(GATE) as f:
    for r in csv.DictReader(f):
        fam = famname.get(r['family'], r['family'])
        gv[(fam, r['op'], r['kind'], r['d'])] = r['gate']

def verdict(fam, op, kind, d):
    if fam in ('LDS','SHFL'): op='ld'
    keys = []
    if kind == 'issue_cyop':
        if fam in ('32x32b','16x64b','16x32bx2'): dd=['24','32']
        elif fam=='16x128b': dd=['16','24']
        elif fam=='16x256b': dd=['12','16']
        elif fam in ('LDS','SHFL'): dd=['16','32']
        else: dd=[d]
        keys=[(fam,op,'issue',x) for x in dd]
    elif kind=='sync_chain':  keys=[(fam,op,'chain','1')]
    elif kind=='sync_drain':  keys=[(fam,op,'drain','1')]
    elif kind=='fence_tax_d1':keys=[(fam,op,'fence1','1'),(fam,op,'fence0','1')]
    elif kind=='fence_tax_d8':keys=[(fam,op,'fence1','8'),(fam,op,'fence0','8')]
    vs=[gv.get(k,'NA') for k in keys]
    if not vs: return 'NA'
    if all(v=='PASS' for v in vs): return 'PASS'
    if any(v=='FAIL' for v in vs): return 'FAIL'
    return 'PARTIAL('+','.join(vs)+')'

rows=[]
with open(RES) as f:
    rd=csv.reader(f); hdr=next(rd)
    for row in rd: rows.append(row)
hi={h:i for i,h in enumerate(hdr)}
out_hdr = hdr + (['count_gate'] if 'count_gate' not in hdr else [])
out=[]
for row in rows:
    fam=row[hi['family']]; op=row[hi['op']]; kind=row[hi['kind']]; d=row[hi['d']]
    v=verdict(fam,op,kind,d)
    if 'count_gate' in hi:
        row[hi['count_gate']]=v
    else:
        row=row+[v]
    out.append(row)
with open(RES,'w',newline='') as f:
    w=csv.writer(f); w.writerow(out_hdr)
    for row in out: w.writerow(row)
npass=sum(1 for r in out if r[-1]=='PASS')
print(f"merged: {len(out)} rows, {npass} count_gate=PASS")
