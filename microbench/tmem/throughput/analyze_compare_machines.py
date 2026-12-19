#!/usr/bin/env python3
# Puts the ld/st results of a second machine next to the reference table.
import csv, os, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../../bench/results/tmem_throughput")
RAWB = os.path.join(OUT, "raw/b200")
SWEEP = os.path.join(RAWB, "results_B200_sweep.csv")
B300 = os.path.join(OUT, "results_v3.csv")
MERGED = os.path.join(RAWB, "results_B200_full.csv")

FAM = {0: "32x32b.x16", 1: "32x32b.x32", 2: "16x64b.x16", 3: "16x128b.x8",
       4: "16x256b.x4", 5: "16x32bx2.x16"}
PLACES = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (1, 8), (1, 16)]
def plabel(p, n): return (f"stack{n}" if p == 0 else f"spread{n}")
def num(x):
    try: return float(x)
    except Exception: return None

def read_rows(path, kinds):
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get("kind") in kinds: out.append(row)
    return out

b200 = read_rows(SWEEP, {"v3grid", "v3calib", "v3void"})
dropped = [r for r in b200 if r["kind"] == "v3void" and r["gate_verdict"] != "register-capacity"]
b200 = [r for r in b200 if r not in dropped]
print(f"B200 sweep rows kept={len(b200)}  count-gate-FAIL voids dropped={len(dropped)}"
      " (same cleaning as the B300 shard CSVs; raw sweep CSV keeps them)")
for r in dropped:
    print(f"  dropped: c{r['cfg']} d{r['d']} o{r['op']} p{r['place']} n{r['nsel']} [{r['gate_verdict']}]")

fam = collections.defaultdict(list)
for r in b200:
    if r["gate_verdict"] != "PASS": continue
    cy = num(r["env_cy_med"]); it = num(r["iters"]); d = num(r["d"]); bpo = num(r["bytes_per_op"])
    if None in (cy, it, d, bpo) or it * d == 0: continue
    fam[(r["cfg"], r["op"], r["place"], r["nsel"])].append((d, cy / (it * d), bpo))

def fit(points):
    pts = sorted(set((d, c) for d, c, _ in points))
    if len(pts) < 2: return None, None
    xs = [1.0 / d for d, _ in pts]; ys = [c for _, c in pts]
    n = len(xs); sx = sum(xs); sy = sum(ys)
    sxx = sum(x * x for x in xs); sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    if abs(den) < 1e-12: return None, None
    slope = (n * sxy - sx * sy) / den
    return (sy - slope * sx) / n, slope

famfit = {}
for k, pts in fam.items():
    marg, fixed = fit(pts)
    famfit[k] = (marg, fixed, (pts[0][2] / marg) if (marg and marg > 0) else None)

with open(B300) as f:
    base = [c for c in csv.DictReader(f).fieldnames
            if c not in ("marginal_cyop", "fixed_cy_outer", "asymptote_Bcy_warp")]
extra = ["marginal_cyop", "fixed_cy_outer", "asymptote_Bcy_warp"]
with open(MERGED, "w", newline="") as f:
    w = csv.writer(f); w.writerow(base + extra)
    for r in b200:
        marg, fixed, asym = famfit.get((r["cfg"], r["op"], r["place"], r["nsel"]), (None, None, None))
        fmt = lambda v: ("%.3f" % v) if v is not None else "NA"
        w.writerow([r.get(c, "") for c in base] + [fmt(marg), fmt(fixed), fmt(asym)])
print(f"wrote {MERGED} rows={len(b200)}")

def matrix_text(rows, title_lines):
    grid = [r for r in rows if r["kind"] in ("v3grid",) and r["gate_verdict"] == "PASS"]
    def cell(cfg, op, p, n):
        cand = [r for r in grid if int(r["cfg"]) == cfg and int(r["op"]) == op
                and int(r["place"]) == p and int(r["nsel"]) == n]
        return max(cand, key=lambda x: int(x["d"])) if cand else None
    L = list(title_lines) + [""]
    L.append("=== PLACEMENT SCALING (per_sm B/cy/SM at deepest fitting depth) ===")
    for op in (0, 1):
        L.append(""); L.append(f"-- op={'ld' if op == 0 else 'st'} --")
        L.append("family".ljust(14) + "".join(plabel(p, n).rjust(11) for p, n in PLACES))
        for cfg in range(6):
            cells = []
            for p, n in PLACES:
                r = cell(cfg, op, p, n)
                cells.append(f"{float(r['env_med_Bcy_SM']):.0f}(d{r['d']})" if r else "VOID")
            L.append(FAM[cfg].ljust(14) + "".join(c.rjust(11) for c in cells))
    L.append(""); L.append("=== SINGLE-SMSP STACKING (per_smsp B/cy/SMSP, deepest fitting)"
                           " - does stacking add up? ===")
    for op in (0, 1):
        L.append(""); L.append(f"-- op={'ld' if op == 0 else 'st'} -- (stack1..4 per_smsp; ideal=linear x N)")
        for cfg in range(6):
            cells = []
            for n in (1, 2, 3, 4):
                r = cell(cfg, op, 0, n)
                cells.append(f"{float(r['env_med_Bcy_SM']):.0f}" if r else "VOID")
            L.append(FAM[cfg].ljust(14) + "".join(c.rjust(9) for c in cells))
    for op, hdr in ((1, "=== ST WRITE WALL (max per_sm over ALL placements, op=st) ==="),
                    (0, "=== LD SM CEILING (max per_sm over ALL placements, op=ld) ===")):
        L.append(""); L.append(hdr)
        for cfg in range(6):
            cand = [r for r in grid if int(r["cfg"]) == cfg and int(r["op"]) == op]
            if cand:
                b = max(cand, key=lambda x: float(x["env_med_Bcy_SM"]))
                L.append(f"{FAM[cfg].ljust(14)} max_per_sm={float(b['env_med_Bcy_SM']):.0f}"
                         f" B/cy/SM at {plabel(int(b['place']), int(b['nsel']))} d{b['d']}")
    L.append(""); L.append("=== FINE SWEEP x32 ld - warp axis @ d4 (per_sm, envelope) ===")
    fw = sorted([r for r in grid if int(r["cfg"]) == 1 and int(r["op"]) == 0 and int(r["d"]) == 4],
                key=lambda x: (int(x["place"]), int(x["nsel"])))
    for r in fw:
        cyb = num(r["env_cy_med"]) / num(r["iters"])
        L.append(f"  {plabel(int(r['place']), int(r['nsel'])).ljust(10)} d4  "
                 f"per_warp={float(r['perwarp_mean_Bcy']):.1f}  "
                 f"per_sm={float(r['env_med_Bcy_SM']):.1f}  cy/batch={cyb:.2f}")
    L.append("=== FINE SWEEP x32 ld - depth axis @ spread8 (marginal slope => wall vs pacing) ===")
    fd = sorted([r for r in grid if int(r["cfg"]) == 1 and int(r["op"]) == 0
                 and int(r["place"]) == 1 and int(r["nsel"]) == 8], key=lambda x: int(x["d"]))
    ds = [int(r["d"]) for r in fd]
    cyb = [num(r["env_cy_med"]) / num(r["iters"]) for r in fd]
    for d, c, r in zip(ds, cyb, fd):
        L.append(f"  d{d}  per_sm={float(r['env_med_Bcy_SM']):.1f}  cy/batch={c:.2f}")
    if len(ds) >= 2:
        n = len(ds); mx = sum(ds) / n; my = sum(cyb) / n
        sxx = sum((x - mx) ** 2 for x in ds); sxy = sum((x - mx) * (y - my) for x, y in zip(ds, cyb))
        m = sxy / sxx; b = my - m * mx
        sst = sum((y - my) ** 2 for y in cyb); ssr = sum((y - (m * x + b)) ** 2 for x, y in zip(ds, cyb))
        r2 = 1 - ssr / sst if sst > 0 else 1.0
        L.append(f"  depth-axis marginal slope = {m:.3f} cy/op (R2={r2:.4f});"
                 " 16.0 => issue-pacing, rising => path wall")
    return "\n".join(L) + "\n"

b300_all = read_rows(B300, {"v3grid", "v3calib", "v3void"})
open(os.path.join(RAWB, "shape_placement_matrix_B200.txt"), "w").write(matrix_text(
    b200,
    ["# TMEM shape x placement matrix - B200-NATIVE (GB200 die, sm_100a, 152 SMs, GPU 0)",
     "# Envelope accounting (measure_ldst_throughput.cu fold-join ring).",
     "# Layout identical to the B300 matrix; NOTE shape_placement_matrix_B300.txt is the",
     "# retired v1 net-accounting archive - the envelope-to-envelope B300 comparison is in",
     "# THROUGHPUT.md and matrix_B300_envelope.txt."]))
open(os.path.join(RAWB, "matrix_B300_envelope.txt"), "w").write(matrix_text(
    b300_all,
    ["# B300 matrix re-projected under the SAME v3 ENVELOPE accounting (results_v3.csv",
     "# v3grid rows) - the like-for-like counterpart of shape_placement_matrix_B200.txt."]))
print("wrote", os.path.join(RAWB, "shape_placement_matrix_B200.txt"))
print("wrote", os.path.join(RAWB, "matrix_B300_envelope.txt"))

def keyof(r): return (int(r["cfg"]), int(r["d"]), int(r["op"]), int(r["place"]), int(r["nsel"]))
def collect(rows):
    g, v, c = {}, {}, collections.defaultdict(list)
    for r in rows:
        k = keyof(r)
        if r["kind"] == "v3grid" and r["gate_verdict"] == "PASS": g[k] = r
        elif r["kind"] == "v3void": v[k] = r["gate_verdict"]
        elif r["kind"] == "v3calib" and r["gate_verdict"] == "PASS": c[k].append(r)
    return g, v, c

g3, v3, c3 = collect(b300_all)
g2, v2, c2 = collect(b200)
dev, exact, close, problems = [], 0, 0, []
print("\n=== PER-CELL COMPARISON (env_med_Bcy_SM, B300 -> B200) ===")
for k in sorted(set(g3) | set(g2)):
    tag = f"c{k[0]} d{k[1]} {'st' if k[2] else 'ld'} {plabel(k[3], k[4])}"
    if k in g3 and k in g2:
        e3 = float(g3[k]["env_med_Bcy_SM"]); e2 = float(g2[k]["env_med_Bcy_SM"])
        dp = 100.0 * (e2 - e3) / e3 if e3 else 0.0
        if abs(e2 - e3) < 0.0005: exact += 1
        elif abs(dp) <= 2.0: close += 1; print(f"  {tag}: {e3:.3f} -> {e2:.3f}  ({dp:+.3f}%)")
        else: dev.append((tag, e3, e2, dp))
        if g3[k]["regs"] != g2[k]["regs"]:
            problems.append(f"REGS differ {tag}: B300 {g3[k]['regs']} vs B200 {g2[k]['regs']}")
        b3u = int(g3[k]["gate_body_unit"]); b2u = int(g2[k]["gate_body_unit"])
        if b2u * 148 != b3u * 152:
            problems.append(f"BODY ratio wrong {tag}: {b3u} vs {b2u} (need x152/148)")
    elif k in g3: problems.append(f"MISSING on B200: {tag} (B300 env={float(g3[k]['env_med_Bcy_SM']):.3f})")
    else: problems.append(f"EXTRA on B200: {tag} (env={float(g2[k]['env_med_Bcy_SM']):.3f})")
print(f"grid cells compared={len(set(g3) & set(g2))}  exact(<0.0005)={exact}  "
      f"within2pct={close}  DEVIATING(>2%)={len(dev)}")
for t, e3, e2, dp in dev: print(f"  DEVIATION {t}: {e3:.3f} -> {e2:.3f}  ({dp:+.3f}%)")
print("\n=== VOID PARITY (register-capacity prunes) ===")
if set(v3) == set(v2): print(f"identical: {len(v3)} voids on both, same cells")
else:
    for k in sorted(set(v3) ^ set(v2)):
        problems.append(f"VOID mismatch c{k[0]} d{k[1]} {'st' if k[2] else 'ld'} "
                        f"{plabel(k[3], k[4])}: B300={v3.get(k, 'absent')} B200={v2.get(k, 'absent')}")
print("\n=== CALIB CELLS ===")
for k in sorted(set(c3) | set(c2)):
    e3s = [float(r["env_med_Bcy_SM"]) for r in c3.get(k, [])]
    e2s = [float(r["env_med_Bcy_SM"]) for r in c2.get(k, [])]
    if e3s and e2s:
        m3 = sum(e3s) / len(e3s); m2 = sum(e2s) / len(e2s)
        print(f"  c{k[0]} d{k[1]} {'st' if k[2] else 'ld'} {plabel(k[3], k[4])}: "
              f"B300(x{len(e3s)} gpus)={m3:.3f} -> B200={m2:.3f} ({100 * (m2 - m3) / m3:+.4f}%)")
print("\n=== PROBLEMS ===" if problems else "\n=== PROBLEMS: none ===")
for p in problems: print("  " + p)
print(f"\nSUMMARY: deviating_cells={len(dev)} problems={len(problems)}")
