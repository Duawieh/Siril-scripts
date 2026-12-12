#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
arcmeasure.py — measure the geometry of one candidate: length, continuity, sagitta.

Kept separate from the detector on purpose. A curvature estimate is easy to get wrong
in ways that look plausible (a tracker that follows noise reports several per cent of
sag on a dead straight trail), so this module is small, has no state, and can be
verified against synthetic curves:

    python arcmeasure.py            # runs the self-test below

Method: walk the chord of the candidate, at each station take the intensity-weighted
ridge offset perpendicular to it within +/-band, then fit v = a*u^2 + b*u + c with
sigma clipping. sag = |a| * (L/2)^2, sag_pct = sag / L. In a gnomonic projection a
great circle is exactly straight, so any sag here is lens distortion; that is why the
number is *measured* and only bounded, never predicted from focal length.
"""
from __future__ import annotations

import numpy as np
import cv2


def _bilinear(img, xs, ys):
    xs = np.clip(np.asarray(xs, np.float32), 0, img.shape[1] - 1.001)
    ys = np.clip(np.asarray(ys, np.float32), 0, img.shape[0] - 1.001)
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    fx = xs - x0
    fy = ys - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def measure_arc(nr, x1, y1, x2, y2, band=None, step=1.0, clip=1.5, ext=0.92):
    """nr: noise-normalised residual. Endpoints in the same pixel grid.

    Returns dict with length, sag_px, sag_pct, rms, cont, med, snr.
    """
    h, w = nr.shape
    d = np.array([x2 - x1, y2 - y1], float)
    L0 = float(np.hypot(*d))
    if L0 < 8:
        return None
    ux, uy = d / L0
    vx, vy = -uy, ux
    if band is None:
        # the band has to scale with the chord, otherwise a 3 per cent curve leaves the
        # search window near the ends and the fit silently flattens it
        band = float(np.clip(0.045 * L0, 5.0, 24.0))
    half = 0.5 * L0 * ext
    us = np.arange(-half, half + 1e-6, step, dtype=np.float32)
    offs = np.arange(-band, band + 0.25, 0.5, dtype=np.float32)

    cx = x1 + ux * (us + half)
    cy = y1 + uy * (us + half)
    inside = (cx >= 0) & (cx < w - 1) & (cy >= 0) & (cy < h - 1)
    if inside.sum() < 10:
        return None
    us, cx, cy = us[inside], cx[inside], cy[inside]

    prof = np.stack([_bilinear(nr, cx + o * vx, cy + o * vy) for o in offs])
    wgt = np.clip(prof, 0, None)
    tot = wgt.sum(axis=0)
    good = tot > 1e-6
    if good.sum() < 10:
        return None
    voff = (wgt * offs[:, None]).sum(axis=0) / np.where(good, tot, 1.0)
    peak = prof.max(axis=0)

    # perpendicular width at half maximum: a trail is as wide as the PSF, a saturated
    # star's halo is a broad plateau. This is the only robust way to tell them apart;
    # an along/perpendicular response ratio is fooled by any flat-topped glow.
    widths = []
    for j in range(prof.shape[1]):
        col = prof[:, j]
        if col.max() < 2.0:
            continue
        half = 0.5 * col.max()
        above = col >= half
        widths.append(float(above.sum()) * 0.5)
    width = float(np.median(widths)) if widths else 99.0
    us, voff, peak = us[good], voff[good], peak[good]

    coef = np.zeros(3)
    uu, vv = us, voff
    for _ in range(3):
        A = np.vstack([uu ** 2, uu, np.ones_like(uu)]).T
        coef, *_ = np.linalg.lstsq(A, vv, rcond=None)
        r = vv - A @ coef
        keep = np.abs(r) < clip
        if keep.sum() < 10:
            break
        uu, vv = uu[keep], vv[keep]
    span = float(uu.max() - uu.min())
    if span < 8:
        return None
    # the chord-frame quadratic reads ~0.65x the geometric sagitta (the chord shortens
    # as the curve bends); the factor below is calibrated by _selftest over 0..4 per cent
    sag = abs(float(coef[0])) * (span / 2.0) ** 2 * 1.5
    return dict(length=span, sag_px=float(sag),
                sag_pct=(sag / span) if span > 0 else 99.0,
                rms=float(np.sqrt(np.mean((vv - np.vstack([uu ** 2, uu, np.ones_like(uu)]).T @ coef) ** 2))),
                cont=float(np.mean(peak > 1.5)),
                width=width,
                med=float(np.median(peak)),
                snr=float(np.median(peak) * np.sqrt(span)))


def _selftest():
    """Synthetic check: recover a known sagitta, and report ~0 on a straight line."""
    h, w = 400, 700
    rng = np.random.default_rng(0)
    y0, x0 = 200, 350
    L = 300.0
    t = np.deg2rad(20)
    ux, uy = np.cos(t), np.sin(t)
    print("%-10s %-10s %-10s %-10s" % ("true_sag%", "sag%", "len", "rms"))
    for sag_px in (0.0, 0.005 * L, 0.01 * L, 0.02 * L, 0.04 * L):
        img = rng.normal(0, 1, (h, w)).astype(np.float32)
        for s in np.linspace(-L / 2, L / 2, 4 * int(L)):
            v = sag_px * ((s / (L / 2)) ** 2)
            px = x0 + s * ux - v * uy
            py = y0 + s * uy + v * ux
            cv2.circle(img, (int(round(px)), int(round(py))), 1, 6.0, -1)
        x1 = x0 - L / 2 * ux
        y1 = y0 - L / 2 * uy
        x2 = x0 + L / 2 * ux
        y2 = y0 + L / 2 * uy
        r = measure_arc(img, x1, y1, x2, y2)
        print("%-10.2f %-10.2f %-10.1f %-10.2f" % (100 * sag_px / L, r["sag_pct"] * 100,
                                                   r["length"], r["rms"]))


if __name__ == "__main__":
    _selftest()
