#!/usr/bin/env python3
# Checks in the SASS that the timed loop holds the loads and stores the bandwidth is computed from.
import re
import sys
from collections import Counter

FUN_RE = re.compile(r"\t\tFunction : (\S+)")
INS_RE = re.compile(r"/\*([0-9a-f]+)\*/\s+(@!?U?P\d+\s+)?([A-Z0-9@._]+)([^;]*);")
NAME_RE = re.compile(r"smem_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
BRA_RE = re.compile(r"(0x[0-9a-f]+)")
ADDR_RE = re.compile(r"\[([^\]]*)\]")
BAD_MEM = re.compile(r"^(LDG|STG|LDL|STL|ATOM|ATOMS|RED|SULD|SUST|LD|ST|LDGSTS|LDSM|STSM)$")

OPNAME = {0: "ld", 1: "st", 2: "mix"}
WIDTH_SUFFIX = {4: "", 8: ".64", 16: ".128"}
HALF_B = 10240


def parse(path):
    funcs, cur = {}, None
    for line in open(path):
        m = FUN_RE.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is None:
            continue
        m = INS_RE.search(line)
        if m:
            funcs[cur].append((int(m.group(1), 16), m.group(3), m.group(4).strip()))
    return funcs


def shared_op(op):
    head = op.split(".")[0]
    if head not in ("LDS", "STS"):
        return None
    suffix = op[len(head):]
    width = 16 if ".128" in suffix else (8 if ".64" in suffix else 4)
    return ("ld" if head == "LDS" else "st", width)


MUTATE = False


def audit(name, ins, verbose):
    m = NAME_RE.search(name)
    if not m:
        return None
    wb, d, op, nw = (int(x) for x in m.groups())
    if MUTATE:
        wb = {4: 8, 8: 16, 16: 4}[wb]
    tag = f"wb{wb}b d{d} {OPNAME[op]} nw{nw}"
    fails = []

    if any(i[1].startswith(("LDL", "STL")) for i in ins):
        fails.append("LDL/STL present (register spill into shared memory)")

    clocks = [i[0] for i in ins if i[1].startswith("CS2R") and "SR_CLOCKLO" in i[2]]
    if len(clocks) < 2:
        fails.append(f"expected two clock64 reads bracketing the loop, found {len(clocks)}")
        return tag, fails, {}
    lo_win, hi_win = clocks[0], clocks[-1]

    best = None
    for addr, o, rest in ins:
        if not o.startswith("BRA") or not (lo_win <= addr <= hi_win):
            continue
        t = BRA_RE.search(rest)
        if not t:
            continue
        tgt = int(t.group(1), 16)
        if tgt >= addr or tgt < lo_win:
            continue
        n = sum(1 for a, oo, _ in ins if tgt <= a <= addr and shared_op(oo))
        if best is None or n > best[2]:
            best = (tgt, addr, n)
    if best is None or best[2] == 0:
        fails.append("no backward branch with shared accesses inside the timed window")
        return tag, fails, {}
    lo, hi, _ = best
    body = [i for i in ins if lo <= i[0] <= hi]

    counts, imms, bases = Counter(), {"ld": set(), "st": set()}, {"ld": set(), "st": set()}
    for _, o, rest in body:
        s = shared_op(o)
        if not s:
            continue
        direction, width = s
        counts[(direction, width)] += 1
        a = ADDR_RE.search(rest)
        if a:
            txt = a.group(1)
            off = re.search(r"\+(0x[0-9a-f]+|\d+)\s*$", txt.replace(" ", ""))
            imms[direction].add(int(off.group(1), 0) if off else 0)
            bases[direction].update(re.findall(r"\bU?R\d+\b", txt))

    want_ld = d if op != 1 else 0
    want_st = d if op != 0 else 0
    step = 32 * wb
    const = {}
    for direction, want in (("ld", want_ld), ("st", want_st)):
        got = sum(n for (dd, _), n in counts.items() if dd == direction)
        right = counts.get((direction, wb), 0)
        if want == 0:
            if got:
                fails.append(f"{got} unexpected {direction} accesses in the loop")
            continue
        if got == 0 or got % want:
            fails.append(f"{direction} count {got} is not a whole multiple of D={d}")
        if right != got:
            wrong = {f"{k[1]*8}b": n for k, n in counts.items() if k[0] == direction and k[1] != wb}
            fails.append(f"{direction} width: {right}/{got} at the designed {wb*8}b, others {wrong}")
        c = min(imms[direction]) if imms[direction] else 0
        const[direction] = c
        want_imm = {c + j * step for j in range(d)}
        if imms[direction] != want_imm:
            fails.append(f"{direction} offsets {sorted(imms[direction])} != designed "
                         f"{sorted(want_imm)} (stride {step} B)")
        rewritten = {r for _, o, rest in body
                     if o.split(".")[0] in ("IADD3", "UIADD3", "IMAD", "USEL", "SEL", "LOP3", "ULOP3")
                     for r in re.findall(r"\bU?R\d+\b", rest.split(",")[0])}
        if not (bases[direction] & rewritten):
            fails.append(f"{direction} address base {sorted(bases[direction])} is loop-invariant "
                         "(the rotation was folded away)")

    if op == 2:
        if bases["ld"] == bases["st"] and const["st"] - const["ld"] != HALF_B:
            fails.append(f"read/write halves {const['st'] - const['ld']} B apart on a shared "
                         f"base register, designed {HALF_B} B - the halves are not disjoint")
    elif const.get(OPNAME[op], 0) != 0:
        fails.append(f"unexpected constant {const[OPNAME[op]]} B on a solo-direction access")

    other = Counter()
    for _, o, _ in body:
        head = o.split(".")[0]
        if shared_op(o) or head in ("BRA", "BSSY", "BSYNC", "NOP"):
            continue
        if BAD_MEM.match(head):
            fails.append(f"forbidden memory op {head} in the timed loop")
        other[head] += 1

    stats = {"loop": (lo, hi), "n": len(body), "ld": counts.get(("ld", wb), 0),
             "st": counts.get(("st", wb), 0), "other": dict(other)}
    if verbose:
        print(f"   {tag}: loop [{lo:#x},{hi:#x}] {len(body)} ins, "
              f"{stats['ld']} LDS{WIDTH_SUFFIX[wb]}, {stats['st']} STS{WIDTH_SUFFIX[wb]}, "
              f"other={dict(other)}")
    return tag, fails, stats


def main():
    global MUTATE
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    verbose = "-v" in sys.argv
    path = args[0] if args else "build/smem_throughput.sass"
    expect = int(args[1]) if len(args) > 1 else 225
    funcs = parse(path)
    kernels = {n: i for n, i in funcs.items() if NAME_RE.search(n)}

    if "--self-test" in sys.argv:
        MUTATE = True
        bad = sum(1 for n in kernels if audit(n, kernels[n], False)[1])
        MUTATE = False
        ok = bad == len(kernels) and len(kernels) == expect
        print(f"SELF-TEST: {bad}/{len(kernels)} kernels rejected under a mutated width "
              f"expectation - {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)

    print(f"=== SASS audit: {path} - {len(kernels)} smem_kernel instantiations ===")
    if len(kernels) != expect:
        print(f"FAIL: expected {expect} instantiations, found {len(kernels)} - the dump or the "
              "matcher is wrong, and a gate that matches nothing has verified nothing")
        sys.exit(1)
    nfail = 0
    total_ld = total_st = 0
    for name in sorted(kernels):
        tag, fails, stats = audit(name, kernels[name], verbose)
        total_ld += stats.get("ld", 0)
        total_st += stats.get("st", 0)
        if fails:
            nfail += 1
            print(f"  FAIL {tag}")
            for f in fails:
                print(f"        {f}")
    if total_ld + total_st == 0:
        print("FAIL: no shared accesses found in any timed loop - broken parser")
        sys.exit(1)
    print(f"in-loop accesses at the designed width: {total_ld} LDS + {total_st} STS")
    print(f"=== SASS AUDIT {'PASS' if nfail == 0 else 'FAIL'} "
          f"({len(kernels) - nfail}/{len(kernels)} kernels) ===")
    sys.exit(0 if nfail == 0 else 1)


if __name__ == "__main__":
    main()
