#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
startable.py — read a Siril `findstar -out=` CSV and pick out elongated sources.

Why this exists
---------------
Siril's Dynamic PSF / findstar already fits a PSF to every source and reports the two
axes separately, so "is this a meteor" becomes "is this ellipse very eccentric".
No second detector is needed; the only thing that must change is findstar's own
roundness filter, which otherwise removes exactly the answer:

    roundness = min_axis / max_axis >= 0.5   =>   axis ratio <= 2

So run findstar with roundness ~0.05 first, then filter here.

    python startable.py stars.csv --ratio 3 --min-fwhm 8
"""
from __future__ import annotations

import argparse
import csv
import sys


def read_findstar_csv(path):
    """Parse Siril's findstar CSV. First line: count + parameters, then two # lines."""
    rows, meta = [], {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                key, _, val = line.lstrip("# ").partition(":")
                if "=" in val or "=" in key:
                    for tok in (key + val).split():
                        if "=" in tok:
                            k, _, v = tok.partition("=")
                            meta[k.strip()] = v.strip()
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 15:
                continue
            f = lambda i: float(p[i]) if p[i].strip() not in ("", "nan") else float("nan")
            fx, fy = f(7), f(8)
            lo, hi = min(fx, fy), max(fx, fy)
            rows.append(dict(n=int(p[0]), layer=int(p[1]), b=f(2), amp=f(3), beta=f(4),
                             x=f(5), y=f(6), fwhm_x=fx, fwhm_y=fy,
                             fwhm_maj=hi, fwhm_min=lo,
                             ratio=(hi / lo) if lo > 0 else float("inf"),
                             angle=f(11), rmse=f(12), mag=f(13), sat=f(14),
                             profile=p[15].strip() if len(p) > 15 else ""))
    return rows, meta


def elongated(rows, ratio_min=3.0, min_major=8.0, rmse_max=None, drop_sat=False):
    out = []
    for r in rows:
        if r["ratio"] < ratio_min:
            continue
        if r["fwhm_maj"] < min_major:
            continue
        if rmse_max is not None and r["rmse"] > rmse_max:
            continue
        if drop_sat and r["sat"] > 0:
            continue
        out.append(r)
    out.sort(key=lambda r: -r["ratio"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="pick elongated sources out of a findstar CSV")
    ap.add_argument("csv")
    ap.add_argument("--ratio", type=float, default=3.0, help="min major/minor axis ratio")
    ap.add_argument("--min-fwhm", type=float, default=8.0, help="min major axis, px")
    ap.add_argument("--rmse-max", type=float, default=None)
    ap.add_argument("--limit", type=int, default=25)
    a = ap.parse_args(argv)

    rows, meta = read_findstar_csv(a.csv)
    if not rows:
        print("no data rows")
        return 1
    import numpy as np
    ratios = np.array([r["ratio"] for r in rows])
    print(f"{len(rows)} sources   params: " + "  ".join(
        f"{k}={v}" for k, v in meta.items() if k in
        ("sigma", "roundness", "radius", "relax", "minbeta", "max_stars", "layer")))
    print("axis-ratio: median %.2f  p90 %.2f  p99 %.2f  max %.2f"
          % (np.median(ratios), np.percentile(ratios, 90),
             np.percentile(ratios, 99), ratios.max()))
    if ratios.max() <= 2.01:
        print("\n!! every ratio sits at or below 2.0: findstar's roundness filter removed")
        print("   the elongated sources. Re-run with a low roundness, e.g.")
        print("   setfindstar -roundness=0.05   (or use the Dynamic PSF dialog)")
    picked = elongated(rows, a.ratio, a.min_fwhm, a.rmse_max)
    print(f"\n{len(picked)} sources with ratio >= {a.ratio} and major >= {a.min_fwhm} px")
    print("%-7s %-7s %-6s %-8s %-8s %-7s %-6s" %
          ("ratio", "major", "minor", "x", "y", "angle", "mag"))
    for r in picked[:a.limit]:
        print("%-7.2f %-7.1f %-6.1f %-8.0f %-8.0f %-7.1f %-6.2f" %
              (r["ratio"], r["fwhm_maj"], r["fwhm_min"], r["x"], r["y"],
               r["angle"], r["mag"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
