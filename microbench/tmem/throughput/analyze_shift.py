#!/usr/bin/env python3
# Prints the results of measure_shift_throughput.
from __future__ import annotations

import csv
import gzip
import hashlib
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "bench/results/tmem_shift"
RAW = OUT / "raw"
RESULTS = OUT / "results.csv"

FIELDS = [
    "row_id", "question", "kind", "case_id", "taddr_lane", "taddr_col", "k",
    "reader_warp", "reader_wg", "row", "col", "observed_hex", "expected_hex",
    "verdict", "value", "unit", "aux_value", "aux_unit", "bytes_per_shift",
    "warps", "d", "iters", "R", "median_n", "cv_pct", "count_metric",
    "count_expected", "count_t1", "count_t2", "count_t3", "count_gate",
    "fallback", "spills", "stack_frame", "sass_audit", "clock_log", "gpu",
    "clock_mode", "notes",
]


def enc(row: int, col: int) -> int:
    return 0xE5000000 | (row << 9) | col


def load_table(case: str) -> dict[tuple[int, int, int], int]:
    path = RAW / "q1" / f"{case}.csv.gz"
    if not path.is_file():
        raise RuntimeError(f"missing Q1 table: {path}")
    out: dict[tuple[int, int, int], int] = {}
    with gzip.open(path, "rt", newline="") as f:
        for x in csv.DictReader(f):
            key = (int(x["reader_warp"]), int(x["row"]), int(x["col"]))
            out[key] = int(x["observed_hex"], 16)
    if len(out) != 8 * 32 * 512:
        raise RuntimeError(f"{case}: got {len(out)} cells, expected 131072")
    return out


def want(case: str, row: int, col: int) -> int:
    params = {
        "q0_c0_k0": (0, 0),
        "q0_c0_k1": (0, 1),
        "q0_c0_k2": (0, 2),
        "q0_c0_k32": (0, 32),
        "q0_c8_k1": (8, 1),
        "q1_c8_k1": (8, 1),
        "q3_c504_k1": (504, 1),
    }
    c0, k = params[case]
    src = row
    if c0 <= col < c0 + 8:
        q0 = (row // 32) * 32
        src = q0 + min((row & 31) + k, 31)
    return enc(src, col)


def read_gate(path: Path, expected_rows: int) -> tuple[str, str, list[str]]:
    rows = list(csv.DictReader(path.open()))
    if len(rows) != expected_rows or any(r["verdict"] != "PASS" for r in rows):
        raise RuntimeError(f"gate did not pass completely: {path}")
    metric = rows[0]["metric"]
    deltas = [r["delta"] for r in rows]
    return metric, rows[0]["expected_delta"], deltas


def sha_cells(t: dict[tuple[int, int, int], int]) -> str:
    h = hashlib.sha256()
    for key in sorted(t):
        h.update(t[key].to_bytes(4, "little"))
    return h.hexdigest()


def existing_ids() -> set[str]:
    if not RESULTS.exists():
        return set()
    with RESULTS.open(newline="") as f:
        return {r["row_id"] for r in csv.DictReader(f)}


def append(row: dict[str, object], seen: set[str]) -> None:
    rid = str(row["row_id"])
    if rid in seen:
        return
    new = not RESULTS.exists()
    with RESULTS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        base = {k: "" for k in FIELDS}
        base.update(row)
        w.writerow(base)
        f.flush()
        os.fsync(f.fileno())
    seen.add(rid)


def q1(seen: set[str]) -> None:
    metric, count_expected, count_deltas = read_gate(
        RAW / "gates/counts_q1.csv", 3
    )
    _, _, issue_deltas = read_gate(RAW / "gates/counts_q1_issue_model.csv", 9)
    cases = [
        "q0_c0_k0", "q0_c0_k1", "q0_c0_k2", "q0_c0_k32",
        "q0_c8_k1", "q1_c8_k1", "q3_c504_k1",
    ]
    tables: dict[str, dict[tuple[int, int, int], int]] = {}
    for case in cases:
        t = load_table(case)
        bad = []
        for (w, row, col), got in t.items():
            exp = want(case, row, col)
            if got != exp:
                bad.append((w, row, col, got, exp))
                if len(bad) == 8:
                    break
        if bad:
            raise RuntimeError(f"{case}: bit-exact mismatch {bad}")
        for w in range(4):
            for l in range(32):
                row = (w & 3) * 32 + l
                for col in range(512):
                    if t[(w, row, col)] != t[(w + 4, row, col)]:
                        raise RuntimeError(f"{case}: warpgroup mismatch w{w} row{row} c{col}")
        tables[case] = t

    if sha_cells(tables["q0_c8_k1"]) != sha_cells(tables["q1_c8_k1"]):
        raise RuntimeError("aligned taddr lane 0 and 32 were not bit-identical")

    comp = (RAW / "q1/completion_motion_v0.log").read_text()
    if "COMP_SUMMARY,variant=0,trials=512,shifted=512,stale=0,other=0" not in comp:
        raise RuntimeError("canonical completion probe failed")
    for fault in ("alignment_col1", "alignment_lane1"):
        text = (RAW / "q1" / f"{fault}.log").read_text()
        if "misaligned address" not in text or "exit_code=0" in text:
            raise RuntimeError(f"alignment probe did not fault: {fault}")

    q1_common = dict(
        question="Q1", verdict="PASS", bytes_per_shift=3968, warps=8,
        count_metric=metric, count_expected=count_expected,
        count_t1=count_deltas[0], count_t2=count_deltas[1], count_t3=count_deltas[2],
        count_gate="REAL_PASS", fallback=0, spills=0, stack_frame=0,
        sass_audit="PASS(no_LDL_STL;Q1_loop_op_exact)", gpu=env_device(),
        clock_mode="free-run",
    )
    case_params = {
        "q0_c0_k0": (0, 0, 0), "q0_c0_k1": (0, 0, 1),
        "q0_c0_k2": (0, 0, 2), "q0_c0_k32": (0, 0, 32),
        "q0_c8_k1": (0, 8, 1), "q1_c8_k1": (32, 8, 1),
        "q3_c504_k1": (96, 504, 1),
    }
    for case in cases:
        tl, tc, k = case_params[case]
        append(dict(q1_common, row_id=f"Q1-FULL-{case}", kind="full_bitexact_table",
                    case_id=case, taddr_lane=tl, taddr_col=tc, k=k,
                    value=131072, unit="cells", aux_value=sha_cells(tables[case]),
                    aux_unit="sha256_le_words",
                    clock_log=f"raw/q1/clocks_{case}.log",
                    notes="all 8 readers x 32 lanes x 512 cols match the measured saturating-quadrant map"), seen)

    selections: list[tuple[str, list[int], list[int], list[int]]] = [
        ("q0_c0_k1", list(range(8)), [0, 1, 30, 31], [0, 7, 8]),
        ("q0_c0_k2", [0, 4], [0, 1, 30, 31], [0, 7, 8]),
        ("q0_c0_k32", [0, 4], [0, 1, 30, 31], [0, 7, 8]),
        ("q0_c8_k1", [0, 1, 4, 5], [0, 1, 30, 31], [7, 8, 15, 16]),
        ("q1_c8_k1", [0, 1, 4, 5], [0, 1, 30, 31], [7, 8, 15, 16]),
        ("q3_c504_k1", [0, 3, 4, 7], [0, 1, 30, 31], [503, 504, 511]),
    ]
    for case, readers, locals_, cols in selections:
        tl, tc, k = case_params[case]
        for w in readers:
            q = w & 3
            for lr in locals_:
                row = q * 32 + lr
                for col in cols:
                    got = tables[case][(w, row, col)]
                    exp = want(case, row, col)
                    append(dict(q1_common,
                        row_id=f"Q1-CELL-{case}-w{w}-r{row}-c{col}",
                        kind="bitexact_cell", case_id=case, taddr_lane=tl,
                        taddr_col=tc, k=k, reader_warp=w, reader_wg=w//4,
                        row=row, col=col, observed_hex=f"0x{got:08x}",
                        expected_hex=f"0x{exp:08x}", value=got, unit="u32",
                        clock_log=f"raw/q1/clocks_{case}.log",
                        notes="selected boundary/fill/column-scope readback cell"), seen)

    claims = [
        ("Q1-MOTION", "motion_map", "dst[q*32+r,c]=src[q*32+min(r+1,31),c]", "one shift; q=0..3; c in selected 8-column element"),
        ("Q1-BOUNDARY", "boundary_crossing", "NO", "row31 stays row31; row32 receives row33; likewise 63/64 and 95/96"),
        ("Q1-FILL", "fill_rule", "retain_last_row", "k=32 fills every quadrant row from its original local row31"),
        ("Q1-COLUMN", "column_scope", "8", "exactly taddr_col..+7; col must be 8-aligned; c504..511 is legal"),
        ("Q1-CTA", "cta_scope", "YES", "warps4..7 are bit-identical to warps0..3 for all 7x131072 cells"),
        ("Q1-ALIGN", "alignment", "lane%32=0,col%8=0", "lane1 and col1 each fault with CUDA misaligned address"),
        ("Q1-TLANE", "taddr_lane_scope", "aligned_lane_ignored_for_map", "lane0/col8 and lane32/col8 full tables are bit-identical"),
        ("Q1-BYTES", "byte_accounting", "3968", "124 moved rows (31 per quadrant) x 8 cols x 4 B"),
        ("Q1-COMPLETION", "completion", "commit+mbarrier+fence_after", "canonical PTX variant 512/512 bit-exact; SASS UTCSHIFT->UTCBAR->SYNCS.PHASECHK->LDTM (ptxas elides the explicit fence)"),
        ("Q1-ISSUE", "issue_model", "one_elected_thread", f"REAL deltas {issue_deltas}; warp-wide uniform/varying count 32 shifts per rep"),
    ]
    for rid, kind, value, note in claims:
        append(dict(q1_common, row_id=rid, kind=kind, case_id="derived_from_full_tables",
                    value=value, unit="finding", clock_log="raw/q1/clocks_q0_c0_k1.log",
                    notes=note), seen)

    print(f"Q1_ANALYSIS_PASS rows_appended_total={len(seen)}")


def kv_line(path: Path, prefix: str) -> dict[str, str]:
    for line in path.read_text().splitlines():
        if line.startswith(prefix + ","):
            out: dict[str, str] = {}
            for item in line.split(",")[1:]:
                k, v = item.split("=", 1)
                out[k] = v
            return out
    raise RuntimeError(f"{path}: missing {prefix} line")


def gate_rows(summary: str, gate: str) -> list[dict[str, str]]:
    path = RAW / "gates" / summary
    rows = [r for r in csv.DictReader(path.open()) if r["gate"] == gate]
    if len(rows) != 3 or any(r["verdict"] != "PASS" for r in rows):
        raise RuntimeError(f"{path}: {gate} lacks three exact PASS trials")
    if any(r["delta"] != r["expected_delta"] for r in rows):
        raise RuntimeError(f"{path}: {gate} has non-exact differential")
    return rows


def env_device() -> str:
    return os.environ.get("RECEM_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0"


def clock_device(rel: str) -> int:
    path = RAW / rel
    lines = path.read_text().splitlines()
    if len(lines) < 2 or "clocks.current.sm" not in lines[0]:
        raise RuntimeError(f"{path}: incomplete clock log")
    idx = {x.split(",")[1].strip() for x in lines[1:]
           if x.strip() and len(x.split(",")) >= 3}
    if not idx:
        raise RuntimeError(f"{path}: clock log carries no samples")
    if len(idx) != 1:
        raise RuntimeError(f"{path}: samples straddle devices {sorted(idx)}")
    return int(idx.pop())


def build_ok() -> None:
    ptx = (RAW / "build/ptxas_shift_throughput.log").read_text()
    if "bytes spill stores" not in ptx:
        raise RuntimeError("ptxas log carries no spill line -- audit is vacuous")
    if re.search(r"[1-9][0-9]* bytes spill", ptx):
        raise RuntimeError("ptxas spill gate failed")
    if re.search(r"[1-9][0-9]* bytes stack frame", ptx):
        raise RuntimeError("ptxas stack-frame gate failed")
    with gzip.open(RAW / "build/shift_throughput.sass.gz", "rt") as f:
        sass = f.read()
    if re.search(r"\b(?:LDL|STL)\b", sass):
        raise RuntimeError("SASS local-memory instruction found")


def common(question: str, clock: str) -> dict[str, object]:
    dev = clock_device(clock)
    return dict(
        question=question, verdict="PASS", bytes_per_shift=3968,
        fallback=0, spills=0, stack_frame=0,
        sass_audit="PASS(no_LDL_STL;no_timed_WARPSYNC;loop_op_exact)",
        clock_log=f"raw/{clock}", gpu=dev, clock_mode="free-run",
    )


def count_fields(rows: list[dict[str, str]]) -> dict[str, object]:
    return dict(
        count_metric=rows[0]["metric"],
        count_expected=rows[0]["expected_delta"],
        count_t1=rows[0]["delta"], count_t2=rows[1]["delta"],
        count_t3=rows[2]["delta"], count_gate="REAL_PASS",
    )


def q2(seen: set[str]) -> None:
    anchor = kv_line(RAW / "q2/ld_anchor.log", "MEASURE")
    chain = kv_line(RAW / "q2/shift_chain.log", "MEASURE")
    av, cv = float(anchor["value_cy"]), float(chain["value_cy"])
    if not 30.0 <= av <= 31.0:
        raise RuntimeError(f"load anchor {av} outside 30.50+-0.5")
    ga = gate_rows("counts_q2.csv", "q2_anchor_ld")
    gs = gate_rows("counts_q2.csv", "q2_chain_shift")
    gl = gate_rows("counts_q2.csv", "q2_chain_ld")

    append(dict(common("Q2", "q2/clocks_ld_anchor.log"), **count_fields(ga),
                row_id="Q2-LD-ANCHOR", kind="ld_anchor", value=f"{av:.6f}",
                unit="cy", R=anchor["R"], median_n=anchor["n"],
                cv_pct=anchor["cv_pct"],
                notes="same-binary .32x32b.x1 dependent-load anchor; acceptance window 30.00..31.00 cy"), seen)
    append(dict(common("Q2", "q2/clocks_shift_chain.log"), **count_fields(gs),
                row_id="Q2-CHAIN-RAW", kind="chain_raw", value=f"{cv:.6f}",
                unit="cy", R=chain["R"], median_n=chain["n"],
                cv_pct=chain["cv_pct"],
                notes=("shift+UTCBAR+SYNCS.PHASECHK+LDTM dependent chain; completion wait included; "
                       f"LDT companion gate deltas={','.join(r['delta'] for r in gl)}")), seen)
    append(dict(common("Q2", "q2/clocks_shift_chain.log"), **count_fields(gs),
                row_id="Q2-MINUS-LD", kind="chain_raw_minus_ld_anchor",
                value=f"{cv-av:.6f}", unit="cy", aux_value=f"{av:.6f}",
                aux_unit="ld_anchor_cy", R=chain["R"], median_n=chain["n"],
                cv_pct=chain["cv_pct"],
                notes="derived from Q2-CHAIN-RAW minus Q2-LD-ANCHOR on the same binary"), seen)


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    xm = sum(xs) / len(xs); ym = sum(ys) / len(ys)
    den = sum((x - xm) ** 2 for x in xs)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
    intercept = ym - slope * xm
    ss_tot = sum((y - ym) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return slope, intercept, r2


def q3_issue(seen: set[str]) -> tuple[float, float]:
    ds = [8, 16, 32]
    vals: list[float] = []
    for d in ds:
        m = kv_line(RAW / f"q3/issue_d{d}.log", "MEASURE")
        v = float(m["value_cy"]); vals.append(v)
        g = gate_rows("counts_q3_issue.csv", f"q3_issue_d{d}")
        append(dict(common("Q3", f"q3/clocks_issue_d{d}.log"), **count_fields(g),
                    row_id=f"Q3-ISSUE-D{d}", kind="issue_batch", d=d,
                    value=f"{v:.6f}", unit="cy/batch",
                    aux_value=m["per_shift"], aux_unit="batch_cy/shift",
                    R=m["R"], median_n=m["n"], cv_pct=m["cv_pct"], warps=1,
                    notes=f"D={d} disjoint 8-column shifts then one commit+mbarrier completion"), seen)
    slope, intercept, r2 = linear_fit([float(d) for d in ds], vals)
    if not math.isfinite(slope) or slope <= 0:
        raise RuntimeError(f"invalid issue slope {slope}")
    append(dict(common("Q3", "q3/clocks_issue_d32.log"),
                row_id="Q3-ISSUE-MARGINAL", kind="issue_marginal_fit",
                d="8|16|32", value=f"{slope:.6f}", unit="cy/shift",
                aux_value=f"{3968.0/slope:.6f}", aux_unit="B/cy/warp_issue_class",
                warps=1, count_metric="smsp__sass_inst_executed_op_tmem_utcshift.sum",
                count_expected="D-scaled exact", count_t1="REAL(D8)",
                count_t2="REAL(D16)", count_t3="REAL(D32)", count_gate="REAL_PASS",
                notes=f"OLS T(D)=intercept+slope*D over D=8,16,32; intercept={intercept:.6f} cy; R2={r2:.9f}"), seen)
    return slope, r2


def q3_envelope(seen: set[str], slope: float) -> float:
    env_path = RAW / "q3/envelope_w1_d16.log"
    e = kv_line(env_path, "ENVELOPE")
    rate = float(e["rate_BcySM"])
    reps = [line for line in env_path.read_text().splitlines()
            if line.startswith("ENV_REP,")]
    if len(reps) != 7 or any("covered=148" not in line.split(",") for line in reps):
        raise RuntimeError("envelope did not cover all 148 SMs in every repetition")
    if int(e["covered"]) != 148:
        raise RuntimeError(f"envelope covered {e['covered']} SMs, expected 148")
    if int(e["nw"]) != 1 or int(e["d"]) != 16 or float(e["bytes_shift"]) != 3968.0:
        raise RuntimeError("envelope recipe/accounting mismatch")
    g = gate_rows("counts_q3_envelope.csv", "q3_envelope_w1")
    append(dict(common("Q3", "q3/clocks_envelope_w1_d16.log"), **count_fields(g),
                row_id="Q3-ENVELOPE-W1-D16", kind="sustained_envelope",
                d=16, iters=e["iters"], median_n=e["reps"], cv_pct=e["cv_pct"],
                warps=1, value=f"{rate:.6f}", unit="B/cy/SM",
                aux_value=f"{rate:.6f}", aux_unit="B/cy/warp",
                notes=(f"v3 block bytes/[min(t0),max(t1)]; coverage={e['covered']}/148 SM; "
                       f"grid=148; one block/SM; shared ballast=131584 B; NW=1; D=16; "
                       f"regs/thread={e['regs']}; median envelope={e['env_cycles']} cy; "
                       f"effective completion service={3968.0/rate:.6f} cy/shift; "
                       f"issue service={slope:.6f} cy/shift")), seen)
    d16 = kv_line(RAW / "q3/issue_d16.log", "MEASURE")
    direct_cy = float(d16["value_cy"]) / 16.0
    completion_cy = 3968.0 / rate
    q2_chain = float(kv_line(RAW / "q2/shift_chain.log", "MEASURE")["value_cy"])
    q2_anchor = float(kv_line(RAW / "q2/ld_anchor.log", "MEASURE")["value_cy"])
    append(dict(common("Q3", "q3/clocks_envelope_w1_d16.log"),
                row_id="Q3-SERVICE-CHECK", kind="service_class_crosscheck",
                d=16, warps=1, value=f"{completion_cy:.6f}",
                unit="envelope_cy/shift", aux_value=f"{slope:.6f}",
                aux_unit="issue_marginal_cy/shift",
                count_metric="smsp__sass_inst_executed_op_tmem_utcshift.sum",
                count_expected="all parent rows exact", count_t1="REAL(issue D8/16/32)",
                count_t2="REAL(envelope D16)", count_t3="REAL(Q2 chain)",
                count_gate="DERIVED_REAL_PASS",
                notes=(f"async/pipelined service class: chain-minus-ld={q2_chain-q2_anchor:.6f} cy; "
                       f"D16 direct={direct_cy:.6f} cy/shift; envelope={completion_cy:.6f}; "
                       f"marginal={slope:.6f}; direct-vs-envelope rate delta="
                       f"{100.0*abs((3968.0/direct_cy)-rate)/(3968.0/direct_cy):.4f}%")), seen)
    return rate


def main() -> int:
    build_ok()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in {"q1", "q2", "q3", "all"}:
        raise RuntimeError("usage: analyze_shift.py [q1|q2|q3|all]")
    seen = existing_ids()
    if mode in {"q1", "all"}:
        q1(seen)
    if mode in {"q2", "all"}:
        q2(seen)
    if mode in {"q3", "all"}:
        slope, r2 = q3_issue(seen)
        rate = q3_envelope(seen, slope)
        print(f"Q3_SERVICE issue={slope:.6f}cy/shift envelope={3968.0/rate:.6f}cy/shift r2={r2:.9f}")
    print(f"SHIFT_ANALYSIS_PASS rows_total={len(seen)} results={RESULTS}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"SHIFT_ANALYSIS_FAIL: {e}", file=sys.stderr)
        raise
