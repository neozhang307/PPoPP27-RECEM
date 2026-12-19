#!/usr/bin/env python3
# Prints the tables of the shared-memory sweep.
import collections
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "../../../bench/results/smem_throughput/results_smem_gb200.csv")

PRIOR = {("ld", 32): 128.0, ("ld", 64): 128.0, ("ld", 128): 128.0,
         ("st", 32): 128.0, ("st", 64): 128.0, ("st", 128): 112.0}
PRIOR_NOTE = "B300 record: ~128 B/cy/SM per direction; 128-bit stores cap ~112"
DIRS = ["ld", "st", "mix"]
WIDTHS = [32, 64, 128]


def load(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f)]
    for r in rows:
        for k in ("width_b", "d", "nw", "regs", "local_b", "covered_sm"):
            r[k] = int(r[k])
        for k in ("env_med_Bcy_SM", "cv_pct", "implied_mhz", "clk_sm_mhz"):
            r[k] = float(r[k])
    return rows


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    if not os.path.exists(path):
        print(f"no results at {path} - run ./measure_sweep_smem.sh first")
        sys.exit(2)
    rows = load(path)
    cell = {(r["dir"], r["width_b"], r["nw"], r["d"]): r for r in rows}
    nws = sorted({r["nw"] for r in rows})
    ds = sorted({r["d"] for r in rows})
    void = [r for r in rows if r["verdict"] != "OK"]

    print(f"=== {len(rows)} cells from {os.path.basename(path)} ===")
    print(f"SM clock during the sweep: {min(r['clk_sm_mhz'] for r in rows):.0f}"
          f"-{max(r['clk_sm_mhz'] for r in rows):.0f} MHz reported, "
          f"{min(r['implied_mhz'] for r in rows):.0f}-{max(r['implied_mhz'] for r in rows):.0f} MHz "
          "implied by envelope cycles over wall time")
    print(f"worst rep-to-rep CV: {max(r['cv_pct'] for r in rows):.3f}%   "
          f"SM coverage: {min(r['covered_sm'] for r in rows)}-{max(r['covered_sm'] for r in rows)}")
    print(f"non-OK cells: {len(void)}" + (f" -> {[r['verdict'] for r in void]}" if void else ""))

    print("\n=== 1. ILP ladder - sustained B/cy/SM (rows: warps/SM, columns: ops in flight) ===")
    for direction in DIRS:
        for w in WIDTHS:
            sub = [r for r in rows if r["dir"] == direction and r["width_b"] == w]
            if not sub:
                continue
            tot = " (read+write)" if direction == "mix" else ""
            print(f"\n  {direction} {w}-bit{tot}")
            print("    W\\D " + "".join(f"{d:>10}" for d in ds))
            for nw in nws:
                line = f"    {nw:<4}"
                for d in ds:
                    r = cell.get((direction, w, nw, d))
                    line += f"{'-':>10}" if not r else (
                        f"{'VOID-R':>10}" if r["verdict"] == "VOID-R"
                        else f"{r['env_med_Bcy_SM']:>10.1f}")
                print(line)

    print("\n=== 2. walls - best sustained rate per direction and width ===")
    print("  direction  width   wall B/cy/SM   at (warps, ILP)   B300 prior   deviation")
    walls = {}
    for direction in DIRS:
        for w in WIDTHS:
            sub = [r for r in rows if r["dir"] == direction and r["width_b"] == w
                   and r["verdict"] == "OK"]
            if not sub:
                continue
            best = max(sub, key=lambda r: r["env_med_Bcy_SM"])
            walls[(direction, w)] = best
            p = PRIOR.get((direction, w))
            dev = f"{100.0 * (best['env_med_Bcy_SM'] - p) / p:+.1f}%" if p else "-"
            print(f"  {direction:<10} {w:>3}b   {best['env_med_Bcy_SM']:>10.1f}   "
                  f"({best['nw']:>2}, {best['d']:>2})          {p if p else '-':>7}   {dev:>9}")

    print("\n=== 3. register cost of the ILP ladder (regs/thread, local bytes) ===")
    print("  direction  width " + "".join(f"     D={d}" for d in ds))
    for direction in DIRS:
        for w in WIDTHS:
            line = f"  {direction:<10} {w:>3}b "
            for d in ds:
                r = cell.get((direction, w, 8, d)) or cell.get((direction, w, nws[-1], d))
                if not r:
                    line += f"{'-':>8}"
                else:
                    line += f"{str(r['regs']) + ('*' if r['local_b'] else ''):>8}"
            print(line)
    spilled = [r for r in rows if r["local_b"]]
    print(f"  * = local memory in use (spill).  Rungs with spill: {len(spilled)}"
          + (" - none, so no rung is VOID-R on register grounds" if not spilled else ""))

    print("\n=== 4. what each warp count can reach (best over the ILP ladder) ===")
    print("  The 6-warp column is the one to read: 6 warps do not divide evenly over the")
    print("  four sub-partitions, and the B300 record carries a 32-bit-store dip there.")
    print("  A shortfall against W=8 alone is just a ladder that has not topped out yet;")
    print("  a DIP is W=6 landing below W=4 as well, which no monotone effect explains.")
    print("  direction  width " + "".join(f"     W={nw}" for nw in nws) + "   6 vs 8   6 vs 4")
    for direction in DIRS:
        for w in WIDTHS:
            best = {}
            for nw in nws:
                sub = [cell[(direction, w, nw, d)] for d in ds
                       if (direction, w, nw, d) in cell
                       and cell[(direction, w, nw, d)]["verdict"] == "OK"]
                if sub:
                    best[nw] = max(r["env_med_Bcy_SM"] for r in sub)
            if not {4, 6, 8} <= set(best):
                continue
            line = f"  {direction:<10} {w:>3}b " + "".join(f"{best[nw]:>8.1f}" for nw in nws)
            v8 = 100.0 * (best[6] - best[8]) / best[8]
            v4 = 100.0 * (best[6] - best[4]) / best[4]
            print(line + f"  {v8:+6.1f}%  {v4:+6.1f}%" + ("   DIP" if v4 < -0.5 else ""))

    print("\n=== 5. mixed 1:1 - do reads and writes sustain concurrently? ===")
    print("  width   mixed total   per direction   ld wall   st wall   total vs ld+st")
    for w in WIDTHS:
        m = walls.get(("mix", w))
        ld = walls.get(("ld", w))
        st = walls.get(("st", w))
        if not (m and ld and st):
            continue
        tot = m["env_med_Bcy_SM"]
        print(f"  {w:>3}b   {tot:>11.1f}   {tot / 2:>13.1f}   {ld['env_med_Bcy_SM']:>7.1f}   "
              f"{st['env_med_Bcy_SM']:>7.1f}   "
              f"{100.0 * tot / (ld['env_med_Bcy_SM'] + st['env_med_Bcy_SM']):>6.1f}%")
    print(f"\n  prior: {PRIOR_NOTE}")

    print("\n=== 6. how much traffic must be in flight before the port saturates ===")
    print("  direction  width   first cell within 0.5% of the wall   bytes in flight per SM")
    for direction in DIRS:
        for w in WIDTHS:
            wall = walls.get((direction, w))
            if not wall:
                continue
            at = [(r["nw"] * r["d"] * 32 * (w // 8), r) for r in rows
                  if r["dir"] == direction and r["width_b"] == w and r["verdict"] == "OK"
                  and r["env_med_Bcy_SM"] >= 0.995 * wall["env_med_Bcy_SM"]]
            if not at:
                continue
            b, r = min(at, key=lambda x: x[0])
            print(f"  {direction:<10} {w:>3}b   W={r['nw']}, ILP={r['d']:<2} "
                  f"at {r['env_med_Bcy_SM']:>6.1f} B/cy/SM      {b:>8} B")

    gate = os.path.join(os.path.dirname(os.path.abspath(path)), "counts_gate_smem.csv")
    if os.path.exists(gate):
        with open(gate) as f:
            g = [r for r in csv.DictReader(f)]
        bad = [r for r in g if r["gate"] != "PASS"]
        by = collections.Counter(r["metric"] for r in g)
        print(f"\n=== 7. dynamic count gate: {len(g)} rows, {len(bad)} FAIL "
              f"({', '.join(f'{k} x{v}' for k, v in sorted(by.items()))}) ===")
        for r in bad:
            print(f"  FAIL {r['width_b']}b d{r['d']} {r['dir']} nw{r['nw']} {r['metric']}: "
                  f"expect {r['expect_delta']} got {r['t1']}/{r['t2']}/{r['t3']}")
    else:
        print(f"\n(no count gate results at {gate} - run ./gate_effective_count_smem.sh)")


if __name__ == "__main__":
    main()
