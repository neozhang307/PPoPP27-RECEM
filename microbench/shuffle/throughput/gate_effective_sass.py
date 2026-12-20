#!/usr/bin/env python3
# Checks in the SASS of measure_shfl that every shuffle chain is present.
import re
import sys

EXPECTED_C = [1, 2, 4, 8, 16, 32]
MIN_SLOTS = 8

ins_re = re.compile(r"/\*([0-9a-f]+)\*/\s+(@!?U?P\d+\s+)?([A-Z0-9@._]+)([^;]*);")
shfl_re = re.compile(
    r"SHFL\.IDX\s+(?:U?P[T\d]+)\s*,\s*(R\d+|RZ)\s*,\s*(R\d+|RZ)\s*,\s*([^,]+)\s*,\s*(.+)")
fun_re = re.compile(r"\t\tFunction : (\S+)")
bra_re = re.compile(r"BRA(?:\.U)?\s+(?:!?UP\d+,\s*)?(?:`?\(?\.?L?[\w.]*\)?\s*)?(0x[0-9a-f]+)")

MEM_FP_BAD = re.compile(
    r"^(LD|ST|ATOM|RED|MEMBAR|FADD|FMUL|FFMA|FSEL|FSETP|MUFU|HADD|HMUL|HFMA|"
    r"DADD|DMUL|DFMA|HMMA|IMMA|QMMA|BMMA|LDS|STS|LDL|STL|LDG|STG|LDSM|STSM|TLD|SULD|SUST)")


def parse(path):
    funcs = {}
    cur = None
    for line in open(path):
        m = fun_re.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur is None:
            continue
        m = ins_re.search(line)
        if m:
            addr = int(m.group(1), 16)
            pred = (m.group(2) or "").strip()
            op = m.group(3)
            rest = m.group(4).strip()
            funcs[cur].append((addr, pred, op, rest))
    return funcs


def audit_kernel(name, ins):
    print(f"\n== {name} ==")
    cm = re.search(r"kshflILi(\d+)E", name)
    if not cm:
        print("   cannot extract C from mangled name - FAIL")
        return False
    C = int(cm.group(1))
    ok = True

    ldlstl = [i for i in ins if re.match(r"^(LDL|STL)\b", i[2])]
    print(f"   C={C}  total_ins={len(ins)}  LDL/STL={len(ldlstl)} (gate: 0)")
    if ldlstl:
        ok = False

    shfl_addrs = [i[0] for i in ins if i[2].startswith("SHFL")]
    if not shfl_addrs:
        print("   NO SHFL - FAIL")
        return False
    best = None
    for addr, pred, op, rest in ins:
        if not op.startswith("BRA"):
            continue
        m = bra_re.search(op + " " + rest)
        if not m:
            continue
        tgt = int(m.group(1), 16)
        if tgt >= addr:
            continue
        n = sum(1 for a in shfl_addrs if tgt <= a < addr)
        if best is None or n > best[2]:
            best = (tgt, addr, n)
    if best is None or best[2] == 0:
        print("   no backward branch around SHFLs - loop hoisted/collapsed? FAIL")
        return False
    lo, hi, nshfl = best
    body = [i for i in ins if lo <= i[0] <= hi]
    print(f"   hot loop [{lo:#x},{hi:#x}]: {len(body)} ins, {nshfl} SHFL")

    if nshfl % C != 0:
        print(f"   SHFL count {nshfl} not a multiple of C={C} - FAIL")
        ok = False
    slots = nshfl // C
    print(f"   slots (effective unroll) = {slots}  (gate: >= {MIN_SLOTS}, exactly C SHFL/slot)")
    if slots < MIN_SLOTS:
        ok = False

    shfls = []
    for addr, pred, op, rest in body:
        if not op.startswith("SHFL"):
            continue
        m = shfl_re.search(op + " " + rest)
        if not m:
            print(f"   unparsable SHFL at {addr:#x}: {op} {rest} - FAIL")
            ok = False
            continue
        rd, ra, rb = m.group(1), m.group(2), m.group(3).strip()
        shfls.append((addr, rd, ra, rb))
    owner = {}
    lanereg = {}
    advances = {}
    entry_regs = []
    chain_fail = 0
    for k, (addr, rd, ra, rb) in enumerate(shfls):
        if ra in owner:
            ch = owner.pop(ra)
        else:
            ch = len(lanereg)
            if ch >= C or k >= C:
                chain_fail += 1
                ch = None
            else:
                lanereg[ch] = rb
                entry_regs.append(ra)
        if ch is not None:
            if lanereg[ch] != rb:
                print(f"   chain {ch}: lane operand changed {lanereg[ch]} -> {rb} at {addr:#x} - FAIL")
                ok = False
            owner[rd] = ch
            advances[ch] = advances.get(ch, 0) + 1
    if chain_fail:
        print(f"   {chain_fail} SHFLs broke chain dataflow (source reg not a live chain) - FAIL")
        ok = False
    adv = sorted(advances.values())
    if len(advances) != C or adv[0] != adv[-1] or adv[0] != slots:
        print(f"   chain advance counts {adv} != {C} chains x {slots} slots - FAIL")
        ok = False
    else:
        print(f"   chains intact: {C} chains x {slots} advances, per-chain lane reg constant")
    closure = set(owner.keys()) == set(entry_regs)
    print(f"   loop-carried closure (live-out regs == live-in regs): {'OK' if closure else 'FAIL'}")
    if not closure:
        ok = False

    seq = []
    owner2 = {}
    nxt = 0
    for addr, rd, ra, rb in shfls:
        if ra in owner2:
            ch = owner2.pop(ra)
        else:
            ch = nxt
            nxt += 1
        owner2[rd] = ch
        seq.append(ch)
    slot_ok = all(sorted(seq[s * C:(s + 1) * C]) == list(range(C)) for s in range(slots)) \
        if nxt == C and len(seq) == slots * C else False
    print(f"   per-slot composition (each chain exactly once per C-group): {'OK' if slot_ok else 'FAIL'}")
    if not slot_ok:
        ok = False

    hist = {}
    for addr, pred, op, rest in body:
        if op.startswith("SHFL"):
            continue
        base = op.split(".")[0]
        hist[base] = hist.get(base, 0) + 1
    print(f"   non-SHFL in-loop opcodes: {hist if hist else '{}'}")
    for base, n in hist.items():
        if MEM_FP_BAD.match(base):
            print(f"   FORBIDDEN in-loop opcode {base} x{n} (mem/FP) - FAIL")
            ok = False
    if hist.get("WARPSYNC", 0):
        print(f"   NOTE: WARPSYNC x{hist['WARPSYNC']} in loop (issue-slot tax; copipe anchor "
              f"kernel used the same __shfl_sync intrinsic - comparable, but record it)")
    nonshfl = sum(hist.values())
    print(f"   loop body: {nshfl} SHFL + {nonshfl} other = "
          f"{100.0 * nshfl / (nshfl + nonshfl):.1f}% SHFL issue share")
    print(f"   VERDICT: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "build/shfl.sass"
    funcs = parse(path)
    kernels = {n: i for n, i in funcs.items() if "kshfl" in n}
    if len(kernels) != len(EXPECTED_C):
        print(f"expected {len(EXPECTED_C)} kshfl instantiations, found {list(kernels)}")
        sys.exit(1)
    allok = True
    for name in sorted(kernels, key=lambda n: int(re.search(r"ILi(\d+)E", n).group(1))):
        allok &= audit_kernel(name, kernels[name])
    print(f"\n=== SASS AUDIT {'PASS' if allok else 'FAIL'} (gate: chains intact, >=8 slots, "
          f"exactly C SHFL/slot, pure loop, 0 LDL/STL) ===")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
