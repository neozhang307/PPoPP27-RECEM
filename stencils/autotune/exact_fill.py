#!/usr/bin/env python3
# Computes the exact-fill domain of a configuration: whole tiles and full waves only.

import argparse
import math
import sys

SMS_DEFAULT = 152
LANES = 32

TREES_3D = ("3dstar", "3dbox", "3dpoisson")
TREES_2D = ("2dstar", "2dstar-monolithic", "2dbox")
TREES_STAR_2D = ("2dstar", "2dstar-monolithic")


def strides(a):
    e = 2 * a.rad * a.T
    info = {"erosion(2*RAD*T)": e}

    if a.tree in TREES_3D:
        tile_x = LANES * a.rtx
        tile_y = a.nwarp * a.rty
        sx = (tile_x - e) & ~3
        sy = tile_y - e
        sz = a.zseg
        info.update({"TILE_X": tile_x, "TILE_Y": tile_y,
                     "SX=(TILE_X-2RT)&~3": sx, "SY=TILE_Y-2RT": sy, "SZ=ZSEG": sz,
                     "A=RTZ-2RAD": a.rtz - 2 * a.rad})
        return [sx, sy, sz], e, info

    warp_x = LANES * a.rtx
    if a.tree in TREES_STAR_2D:
        ovl = bool(a.warp_halo)
        strip = (warp_x - e) if ovl else warp_x
        tile_x = a.nwarp * strip + (e if ovl else 0)
        info.update({"seam": "OVERLAP" if ovl else "RING", "WARP_X": warp_x, "STRIP": strip})
    else:
        strip = warp_x
        tile_x = a.nwarp * warp_x
        info.update({"seam": "n/a", "WARP_X": warp_x})
    sx = (tile_x - e) & ~3
    sy = a.yseg
    info.update({"TILE_X": tile_x, "SX=(TILE_X-2RT)&~3": sx, "SY=YSEG": sy})
    return [sx, sy], e, info


def grid_of(n, stride, e):
    return (n - e + stride - 1) // stride


def guards_ok(a, dims):
    e = 2 * a.rad * a.T
    if any(n <= e for n in dims):
        return False
    if a.tree in TREES_3D:
        if dims[2] < a.rtz + 2 * a.rad:
            return False
    else:
        adv = 1 if a.tree == "2dstar-monolithic" else a.rty
        if dims[1] < (2 * a.rad + adv) + 2 * a.rad:
            return False
    return True


def evaluate(a, dims, st, e, wave):
    g = [grid_of(n, s, e) for n, s in zip(dims, st)]
    blocks = 1
    for v in g:
        blocks *= v
    cells = 1
    for n in dims:
        cells *= n
    waves = blocks / wave
    whole = math.ceil(blocks / wave)
    wave_eff = blocks / (whole * wave)
    fill = 1.0
    for n, s, gi in zip(dims, st, g):
        fill *= (n - e) / (gi * s)
    aspect = max(dims) / min(dims)
    return {
        "dims": tuple(dims), "grid": tuple(g), "blocks": blocks, "cells": cells,
        "waves": waves, "wave_eff": wave_eff, "fill": fill, "aspect": aspect,
        "exact_fill": all((n - e) % s == 0 for n, s in zip(dims, st)),
        "exact_wave": blocks % wave == 0,
        "tail": blocks % wave,
        "score": wave_eff * fill,
    }


def shape_penalty(dims):
    n = len(dims)
    vol = 1.0
    for d in dims:
        vol *= d
    iso = vol ** (1.0 / n)
    return sum(math.log(d / iso) ** 2 for d in dims)


def search(a, st, e, wave, target, dev, max_n, xalign, aspect_max):
    lo, hi = target * (1 - dev), target * (1 + dev)
    out = []

    def bmax(s):
        return max(0, (max_n - e) // s)

    nax = len(st)
    bx_max = bmax(st[0])
    for bx in range(1, bx_max + 1):
        nx = e + bx * st[0]
        nx -= nx % xalign
        if nx <= e + (bx - 1) * st[0]:
            continue
        by_max = bmax(st[1])
        for by in range(1, by_max + 1):
            ny = e + by * st[1]
            if nx * ny > hi and nax == 2:
                break
            if nax == 2:
                if nx * ny < lo:
                    continue
                dims = [nx, ny]
                if not guards_ok(a, dims) or max(dims) / min(dims) > aspect_max:
                    continue
                out.append(evaluate(a, dims, st, e, wave))
                continue
            plane = nx * ny
            if plane * (e + st[2]) > hi:
                break
            bz_lo = max(1, math.ceil(((lo / plane) - e) / st[2]))
            bz_hi = min(bmax(st[2]), int(((hi / plane) - e) // st[2]))
            for bz in range(bz_lo, bz_hi + 1):
                dims = [nx, ny, e + bz * st[2]]
                if not guards_ok(a, dims) or max(dims) / min(dims) > aspect_max:
                    continue
                out.append(evaluate(a, dims, st, e, wave))

    for r in out:
        r["dev"] = abs(r["cells"] - target) / target
        r["shape"] = shape_penalty(r["dims"])
    out.sort(key=lambda r: (-round(r["score"], 6), round(r["shape"], 3), r["dev"]))
    return out


def diversify(cands, top):
    seen, keep = set(), []
    for c in cands:
        key = c["grid"][:2]
        if key in seen:
            continue
        seen.add(key)
        keep.append(c)
        if len(keep) >= top:
            break
    for c in cands:
        if len(keep) >= top:
            break
        if c not in keep:
            keep.append(c)
    return keep


def fmt(r):
    dom = "x".join(str(v) for v in r["dims"])
    gr = "x".join(str(v) for v in r["grid"])
    flags = ("F" if r["exact_fill"] else "-") + ("W" if r["exact_wave"] else "-")
    return ("%-20s %-12s %9d %7.3f %6.4f %6.4f %6.4f %4d %5.2f  %s"
            % (dom, gr, r["blocks"], r["waves"], r["fill"], r["wave_eff"],
               r["score"], r["tail"], r["aspect"], flags))


def main():
    p = argparse.ArgumentParser(description="exact-fill domain calculator for tbs launchers")
    p.add_argument("--tree", required=True, choices=list(TREES_3D) + list(TREES_2D))
    p.add_argument("--rad", type=int, required=True)
    p.add_argument("--T", type=int, required=True)
    p.add_argument("--rtx", type=int, required=True)
    p.add_argument("--rty", type=int, default=0,
                   help="not a knob on 2dstar-monolithic (its y advance is fixed at A=1; the feed "
                        "width there is RECEM_GROUP_Y)")
    p.add_argument("--rtz", type=int, default=0, help="3D trees only")
    p.add_argument("--nwarp", type=int, required=True)
    p.add_argument("--zseg", type=int, default=123, help="RECEM_ZSEG (3D trees, default 123)")
    p.add_argument("--yseg", type=int, default=256, help="RECEM_YSEG (2D trees, default 256)")
    p.add_argument("--warp-halo", type=int, default=-1,
                   help="2D star trees, RECEM_WARP_HALO: 0 RING, 1 OVERLAP.  Default = the tree's "
                        "own (2dstar: 1 OVERLAP)"
                        "")
    p.add_argument("--f64", action="store_true", help="fp64 (RECEM_F64=1); default fp32")
    p.add_argument("--sms", type=int, default=SMS_DEFAULT)
    p.add_argument("--ctas", type=int, default=1, help="CTAs/SM the binary reports (occupancy)")
    p.add_argument("--target", type=int, default=0, help="target cell count")
    p.add_argument("--target-cube", type=int, default=512, help="target = c^3 (3D) / c^2 (2D)")
    p.add_argument("--dev", type=float, default=0.15, help="allowed |cells-target|/target")
    p.add_argument("--max-n", type=int, default=8192, help="cap on any single axis")
    p.add_argument("--aspect-max", type=float, default=8.0,
                   help="reject domains with max(n)/min(n) above this (default 8; the winning "
                        "shape on the validated cell had aspect 5.0, so do not tighten blindly)")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--reference", default="", help="'nx,ny,nz' baseline to audit (default the cube)")
    p.add_argument("--emit", action="store_true", help="print bare 'nx ny nz' lines only")
    a = p.parse_args()

    if a.warp_halo < 0:
        a.warp_halo = 1 if a.tree == "2dstar" else 0

    if a.tree in TREES_3D and a.rtz <= 0:
        p.error("--rtz is required for the 3D trees")

    if a.tree == "2dstar-monolithic":
        if a.rty:
            p.error("2dstar-monolithic has no RTY; its y "
                    "advance is fixed at A=1 and the feed width is RECEM_GROUP_Y")
    elif a.rty <= 0:
        p.error("--rty is required for %s" % a.tree)

    st, e, info = strides(a)
    nax = len(st)
    if min(st) <= 0:
        print("CONFIG ERROR: erosion exhausts the tile -- strides %s" % st, file=sys.stderr)
        return 3

    itemsize = 8 if a.f64 else 4
    xalign = (16 // itemsize) if a.tree in TREES_3D else 1
    wave = a.sms * a.ctas
    target = a.target if a.target else (a.target_cube ** (3 if nax == 3 else 2))

    if a.reference:
        ref_dims = [int(v) for v in a.reference.replace("x", ",").split(",")]
    else:
        ref_dims = [a.target_cube] * nax
    ref = evaluate(a, ref_dims, st, e, wave)
    ref["dev"] = abs(ref["cells"] - target) / target

    cands = search(a, st, e, wave, target, a.dev, a.max_n, xalign, a.aspect_max)
    best = diversify(cands, a.top)

    if a.emit:
        for r in best:
            print(" ".join(str(v) for v in r["dims"]))
        return 0

    if not best:
        print("NO CANDIDATE: no exact-fill domain in +/-%.0f%% of %d cells with "
              "aspect <= %.1f and n <= %d.  Widen --dev / --aspect-max / --max-n."
              % (100 * a.dev, target, a.aspect_max, a.max_n), file=sys.stderr)
        return 1

    print("== cell: %s rad%d T%d RT=%dx%sx%s nwarp=%d %s=%d %s ==" %
          (a.tree, a.rad, a.T, a.rtx, "-" if a.tree == "2dstar-monolithic" else a.rty,
           a.rtz if nax == 3 else "-", a.nwarp,
           "ZSEG" if nax == 3 else "YSEG", a.zseg if nax == 3 else a.yseg,
           "fp64" if a.f64 else "fp32"))
    print("   law: " + "  ".join("%s=%s" % (k, v) for k, v in info.items()))
    print("   strides %s   exact-fill: n_a = %d + b_a*stride_a   %s"
          % (st, e, ("nx %% %d == 0 (TMA 16 B)" % xalign) if xalign > 1
             else "x unconstrained (this tree pads the pitch)"))
    print("   wave = %d SMs x %d CTA/SM = %d blocks;  target %d cells (+/-%.0f%%)"
          % (a.sms, a.ctas, wave, target, 100 * a.dev))
    if e % xalign:
        print("   !! X-EXACT-FILL IMPOSSIBLE for this cell: SX is a multiple of 4, so every")
        print("      exact-fill nx == 2*RAD*T == %d (mod %d), but the TMA needs nx == 0 (mod %d)."
              % (e % xalign, xalign, xalign))
        print("      (fp32 needs RAD*T even; here RAD*T = %d.)  x is trimmed to the aligned"
              % (a.rad * a.T))
        print("      value below, costing %d columns of fill; y and z stay exact.  Rows show F=- ."
              % (e % xalign))
    print()
    hdr = ("%-20s %-12s %9s %7s %6s %6s %6s %4s %5s  %s"
           % ("domain", "grid", "blocks", "waves", "fill", "waveff", "score", "tail",
              "asp", "FW"))
    print(hdr)
    print("-" * len(hdr))
    for i, r in enumerate(best):
        print("%2d " % (i + 1) + fmt(r) + " %+6.1f%% cells" % (100 * (r["cells"] / target - 1)))
    print("-" * len(hdr))
    print("REF" + fmt(ref) + " %+6.1f%% cells" % (100 * (ref["cells"] / target - 1)))
    print()
    print("F = exact fill on every axis, W = whole waves.  fill = valid/worked region,")
    print("waveff = blocks/(wave*ceil(blocks/wave)), score = fill*waveff = the work-model")
    print("upper bound on the gain.  Predicted best-vs-reference: %+.2f%% (BOUND -- measure it)"
          % (100 * (best[0]["score"] / ref["score"] - 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
