#!/usr/bin/env python3
# Merges the ld/st sweeps into one results table and prints the summary.
import csv, glob, os, collections

HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"../../../bench/results/tmem_throughput")
shards=sorted(glob.glob(os.path.join(OUT,"results_v3_gpu*.csv")))
v2csv=os.path.join(OUT,"results_v2.csv")
numcsv=os.path.join(OUT,"results_num_raw.csv")
EXTRA=["marginal_cyop","fixed_cy_outer","asymptote_Bcy_warp"]

def rd(path,kinds):
    out=[]
    if not os.path.exists(path): return out
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("kind") in kinds: out.append(row)
    return out

rows=[]
for s in shards: rows+=rd(s,{"v3grid","v3calib","v3void"})
rows+=rd(v2csv,{"v3cell"})
numrows=rd(numcsv,{"num","numvoid"})
rows+=numrows

if not rows:
    raise SystemExit(
        "no input rows found. Looked for:\n"
        f"  {os.path.join(OUT,'results_v3_gpu*.csv')}  (shard mode)\n"
        f"  {v2csv}  (anchor / cells)\n"
        f"  {numcsv}  (--num preset)\n"
        "An analyzer that finds nothing has analyzed nothing: run a sweep first.")

def num(x):
    try: return float(x)
    except: return None

def gate_passed(verdict):
    return verdict=="PASS" or "rotverify+SASS-static" in verdict

fam=collections.defaultdict(list)
for r in rows:
    if not gate_passed(r["gate_verdict"]): continue
    cy=num(r["env_cy_med"]); it=num(r["iters"]); d=num(r["d"]); bpo=num(r["bytes_per_op"])
    if None in (cy,it,d,bpo) or it*d==0: continue
    fam[(r["cfg"],r["op"],r["place"],r["nsel"])].append((d,cy/(it*d),bpo))

def fit(points):
    pts=sorted(set((d,c) for d,c,_ in points))
    if len(pts)<2: return None,None
    xs=[1.0/d for d,_ in pts]; ys=[c for _,c in pts]
    n=len(xs); sx=sum(xs); sy=sum(ys); sxx=sum(x*x for x in xs); sxy=sum(x*y for x,y in zip(xs,ys))
    den=n*sxx-sx*sx
    if abs(den)<1e-12: return None,None
    slope=(n*sxy-sx*sy)/den
    inter=(sy-slope*sx)/n
    return inter,slope

famfit={}
for k,pts in fam.items():
    marg,fixed=fit(pts)
    bpo=pts[0][2]
    asym=(bpo/marg) if (marg and marg>0) else None
    famfit[k]=(marg,fixed,asym)

fmt=lambda v: ("%.3f"%v) if v is not None else "NA"

merged=os.path.join(OUT,"results_v3.csv")
base=[c for c in rows[0].keys() if c not in EXTRA]
with open(merged,"w",newline="") as f:
    w=csv.writer(f); w.writerow(base+EXTRA)
    for r in rows:
        marg,fixed,asym=famfit.get((r["cfg"],r["op"],r["place"],r["nsel"]),(None,None,None))
        w.writerow([r.get(c,"") for c in base]+[fmt(marg),fmt(fixed),fmt(asym)])
print("wrote",merged,"rows=",len(rows))

print("\n=== CALIBRATION cross-GPU variance (kind=v3calib) ===")
cal=collections.defaultdict(dict)
for r in rows:
    if r["kind"]!="v3calib": continue
    cal[(r["family"],r["d"],r["op"],r["place"],r["nsel"])][r["gpu"]]=num(r["env_med_Bcy_SM"])
for key,g in sorted(cal.items()):
    vals=[v for v in g.values() if v is not None]
    if not vals: continue
    mn,mx,mean=min(vals),max(vals),sum(vals)/len(vals)
    spread=100.0*(mx-mn)/mean if mean else 0
    perg=" ".join(f"g{k}={v:.1f}" for k,v in sorted(g.items()))
    print(f"{key}: n={len(vals)} mean={mean:.2f} min={mn:.2f} max={mx:.2f} spread={spread:.2f}%  [{perg}]")

print("\n=== grid summary (PASS rows): family/op/place/nsel/d -> env avg B/cy/SM | marginal cy/op | asymptote ===")
for r in sorted(rows,key=lambda r:(r["cfg"],r["op"],r["place"],r["nsel"],int(r["d"]) if r["d"].isdigit() else 0)):
    if not gate_passed(r["gate_verdict"]) or r["kind"] in ("num","numvoid"): continue
    marg,fixed,asym=famfit.get((r["cfg"],r["op"],r["place"],r["nsel"]),(None,None,None))
    ph="stack" if r["place"]=="0" else "spread"
    print(f"  {r['family']:14s} {('st' if r['op']=='1' else 'ld')} {ph}{r['nsel']:>2s} d{r['d']}: "
          f"env={float(r['env_med_Bcy_SM']):8.2f}  marg={('%.1f'%marg) if marg else 'NA':>6s} cy/op  "
          f"asym={('%.0f'%asym) if asym else 'NA'}")

nvoid=sum(1 for r in rows if r["kind"] in ("v3void","numvoid"))
print(f"\nVOID rows (register-capacity / slot / gate-fail): {nvoid}")

NAME={"6":"x1","7":"x2","8":"x4","9":"x8","0":"x16","1":"x32"}
ORDER={"6":0,"7":1,"8":2,"9":3,"0":4,"1":5}
passing=[r for r in numrows if r["kind"]=="num" and gate_passed(r["gate_verdict"])]
if passing:
    print("\n=== .32x32b NUM CURVE (per-instruction multiplicity) - envelope average ===")
    for place,nsel,label in [("1","8","SPREAD8, 8 warps/SM (B/cy/SM)"),
                             ("0","1","STACK1, single warp (B/cy/warp)")]:
        sel=[r for r in passing if r["place"]==place and r["nsel"]==nsel and r["op"]=="0"]
        if not sel: continue
        print(f"\n-- {label} --")
        print(f"  {'num':>4} {'bestd':>5} {'env@best':>9} {'marg cy/op':>10} {'asym':>8}   depth-sweep env(d)")
        for cfg in sorted(set(r["cfg"] for r in sel),key=lambda c:ORDER.get(c,9)):
            pts=sorted((int(r["d"]),float(r["env_med_Bcy_SM"])) for r in sel if r["cfg"]==cfg)
            if not pts: continue
            best=max(pts,key=lambda x:x[1])
            marg,fixed,asym=famfit.get((cfg,"0",place,nsel),(None,None,None))
            sweep=" ".join(f"d{d}:{e:.1f}" for d,e in pts)
            print(f"  {NAME.get(cfg,cfg):>4} {best[0]:>5} {best[1]:>9.1f} "
                  f"{('%.2f'%marg) if marg else 'NA':>10} {('%.0f'%asym) if asym else 'NA':>8}   {sweep}")
