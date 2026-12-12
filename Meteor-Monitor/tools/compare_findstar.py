#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
compare_findstar.py — does our port agree with Siril's own findstar?

Run Siril first, then the port, then this:

    siril-cli -d . -s run_findstar.ssf          # writes stars_siril.csv
    python starfind.py frame.fit --radius 5 --roundness 0.5 --csv stars_py.csv
    python tools/compare_findstar.py stars_siril.csv stars_py.csv --height 3280

Siril's CSV uses FITS coordinates (y grows upwards), starfind.py uses image coordinates
(y grows downwards), hence --height.

Exit status is 0 when at least 95 % of Siril's stars are matched within 2 px, so the
script can be used as a regression check after changing the detector.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def read_siril(path, height):
    rows = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 15:
            continue
        rows.append((float(f[5]), height - 1 - float(f[6]), float(f[7]), float(f[8])))
    return np.array(rows)


def read_port(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            f = line.split(",")
            rows.append((float(f[0]), float(f[1]), float(f[3]), float(f[4])))
    return np.array(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="compare a findstar CSV with the port's")
    ap.add_argument("siril_csv")
    ap.add_argument("port_csv")
    ap.add_argument("--height", type=int, required=True, help="frame height, for the y flip")
    ap.add_argument("--tol", type=float, default=2.0)
    a = ap.parse_args(argv)

    s = read_siril(a.siril_csv, a.height)
    m = read_port(a.port_csv)
    if len(s) == 0 or len(m) == 0:
        print("empty table")
        return 2

    d = np.sqrt(((s[:, None, :2] - m[None, :, :2]) ** 2).sum(-1))
    j = d.argmin(1)
    dist = d[np.arange(len(s)), j]

    print(f"siril={len(s)}  port={len(m)}")
    for tol in (1, 2, 3, 5):
        n = int((dist <= tol).sum())
        print(f"  matched within {tol:2d} px: {n:5d} / {len(s):5d}  ({100 * n / len(s):.1f} %)")

    ok = dist <= a.tol
    if ok.sum():
        pf, ps = m[j[ok], 2], m[j[ok], 3]
        sf, ss = s[ok, 2], s[ok, 3]
        print(f"\noffset  median {np.median(dist[ok]):.2f} px  "
              f"p90 {np.percentile(dist[ok], 90):.2f} px")
        print(f"FWHM    major  siril {np.median(sf):.2f}  port {np.median(pf):.2f}")
        print(f"FWHM    minor  siril {np.median(ss):.2f}  port {np.median(ps):.2f}")
        print(f"axis ratio     siril {np.median(sf / ss):.2f}  "
              f"port {np.median(pf / ps):.2f}")
    seen = np.zeros(len(m), bool)
    seen[j[ok]] = True
    print(f"\nport-only sources: {int((~seen).sum())}")
    return 0 if ok.mean() >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
