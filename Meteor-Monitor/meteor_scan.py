#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
meteor_scan.py — find meteor / satellite trails in stacks of raw light frames.

Why another detector
--------------------
Most "find the meteor" scripts either eyeball every frame or subtract a stack.
On long unguided sessions a stack is useless: the field drifts AND rotates, so a
temporal median smears the stars and leaves a gradient that a line detector happily
turns into hundreds of false trails. This tool works frame-by-frame with a local
background model, so drift, rotation, twilight gradients and a rising sky background
are all irrelevant.

Two sub-commands
----------------
scan        single-frame linear detection (fast, ~0.25 s/frame at 16 MP). With
            --sequence, candidates that repeat in an adjacent frame are marked
            "static" (a roof edge, a laser beam, sensor glow) or "ray" (a satellite,
            a plane, a bird that moved on between two exposures) in the CSV's `seq`
            column. Only for a real time series: a folder of hand-picked layers is
            not one, and two meteors on the same ray in two nights are not a
            satellite.
transient   group-median search after ECC registration (slow, catches *any* shape,
            not just lines — use it to cross-check a negative result)

Requirements: numpy, opencv-python.  No astropy, no scipy.

    pip install numpy opencv-python

Usage
-----
    python meteor_scan.py scan  X:/data/lights --min-len-px 320 --annotate 10
    python meteor_scan.py scan  X:/data/nightscape --sequence
    python meteor_scan.py transient X:/data/lights --group 20
    python meteor_scan.py selftest X:/data/lights/Light_0001.fit

Results go to results.csv (one row per candidate) plus optional annotated PNGs.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import threading
import time
from dataclasses import dataclass, asdict

import numpy as np
import cv2

# ----------------------------------------------------------------------------- FITS

_DTYPE = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}


def read_header(path: str, max_blocks: int = 64) -> dict:
    """Minimal FITS header reader: returns keyword -> string value, plus '_DATA_START'."""
    hdr: dict = {}
    with open(path, "rb") as fh:
        raw = fh.read(2880 * max_blocks)
    pos = 0
    while pos + 80 <= len(raw):
        card = raw[pos:pos + 80].decode("ascii", "replace")
        pos += 80
        key = card[:8].strip()
        if key == "END":
            break
        if card[8:10] == "= ":
            val = card[10:].split("/")[0].strip()
            if val.startswith("'"):
                val = val.strip("'").strip()
            hdr[key] = val
    hdr["_DATA_START"] = ((pos + 2879) // 2880) * 2880
    return hdr


def read_fits(path: str):
    """Read a FITS image. 3-D data (RGB) is averaged to 2-D. Returns float32 array + header."""
    hdr = read_header(path)
    if "BITPIX" not in hdr:
        with open(path, "rb") as fh:
            head = fh.read(16)
        raise ValueError(f"not a FITS file (first bytes: {head!r})")
    bitpix = int(hdr["BITPIX"])
    naxis = int(hdr["NAXIS"])
    dims = [int(hdr[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
    dt = np.dtype(_DTYPE[bitpix])
    npx = int(np.prod(dims))
    with open(path, "rb") as fh:
        fh.seek(hdr["_DATA_START"])
        buf = np.fromfile(fh, dtype=dt, count=npx)
    if buf.size != npx:
        raise IOError(f"short read: {path} ({buf.size}/{npx} px)")
    # FITS is column-major: the first axis varies fastest.
    arr = buf.reshape(dims[::-1])
    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], arr.shape[1], -1).mean(axis=2)
    bscale = float(hdr.get("BSCALE", 1) or 1)
    bzero = float(hdr.get("BZERO", 0) or 0)
    if bscale != 1 or bzero != 0:
        arr = arr.astype(np.float32) * bscale + bzero
    return np.asarray(arr, dtype=np.float32), hdr


# ------------------------------------------------------------------- frame preparation

@dataclass
class Params:
    binning: int = 4          # CFA-safe: every 4x4 block holds equal R/G/B pixels
    block: int = 64           # background block size, binned px
    pad: int = 96             # reflect padding for the background model
    smooth: float = 1.0       # gaussian sigma before thresholding, binned px
    sigma: float = 3.5        # detection threshold, in units of the robust sigma
    edge_top: int = 4         # Border band kept out of the Hough MASK only, binned px
    edge_bottom: int = 4      # (4 = 16 original px). Not sensor specific. Every
    edge_left: int = 4        # measurement (profile, flank, width, arc) still reads
    edge_right: int = 4       # the full frame, so a meteor that leaves through an
                              # edge is measured along its whole visible length.
                              # These used to be 20/45/24/24, which hid 76% of
                              # starfalls001. The diffuse corner patch the old bands
                              # were hiding is now rejected by the flank gate in
                              # detect_lines(). The result does not depend on the
                              # band width: measured at 0, 2, 4, 6 and 8 binned px,
                              # the faint preset finds the same 11 trails at every
                              # width, and on all 600 lights it returns 1 candidate
                              # at 0 and at 4 (a real satellite trail).
    max_gap: int = 3          # allowed gap between collinear segments, binned px
    dedup: int = 25
    med_min: float = 3.5      # median SNR along the candidate
    p10_min: float = 2.0      # 10th percentile SNR along the candidate
    cont_min: float = 0.90    # fraction of samples above 1.5 sigma

    @classmethod
    def faint(cls, **kw):
        """Preset for dim trails: lower every gate, not just the seeding threshold.

        Measured at min_len 160 on the nine pic_starfalls layers (truth in
        tools/trail_truth.json): this preset finds all 11 gated trails plus the
        aircraft band, with 0 other candidates. The standard preset finds 7 of the
        11. The other 4 are below its brightness floor, not lost to an accident:
        measured along the trail, their median is 2.2-3.6 sigma and their 10th
        percentile 0.3-1.7 sigma, against gates of 3.5 and 2.0 (see "faint_only" in
        the truth file).

        Cost, on 600 deep-sky lights of one night: standard 0 candidates, this
        preset 1, and that one is a real satellite trail (frame 0263). On the two
        finished JPEGs: 8 -> 16 candidates, most of them noise, because an 8-bit
        stretched composite has no Gaussian noise left for the gates to lean on.
        Keep the standard preset for anything that is not a raw frame.

        Do not lower sigma further. At 1.6 the mask fills with noise, the Hough
        vote is satisfied by background, and the brightest meteor in the set
        (starfalls004, 23 sigma) is lost.
        """
        d = dict(sigma=2.0, snr_min=20.0, cont_min=0.70, med_min=2.0, p10_min=0.8,
                 width_max=5.0, sag_max=0.10, max_gap=10)
        d.update(kw)
        return cls(**d)
    snr_min: float = 45.0     # integrated SNR = med * sqrt(length)
    width_max: float = 5.0    # ridge half width at half maximum, binned px.
                              # A trail is 1-4 px here; a dark railing or a wide
                              # roof 6-30. Measured, not guessed: the two real
                              # meteors in the test stack come out at 3.5 and 4.0,
                              # the two building edges above 5. A reflective roof
                              # edge or a lit drainpipe is NOT wide: measured on
                              # eleven nightscape frames, 2.0-3.2, as narrow as a
                              # trail and passing every gate. Only the sequence
                              # filter (filter_sequence) tells those apart.
    sag_max: float | None = 0.03   # max sagitta / chord, None disables the arc gate


def bin_array(a: np.ndarray, binning: int = 4) -> np.ndarray:
    """Block-average a 2-D array. Used for both FITS files and arrays handed over by Siril."""
    hh, ww = a.shape[:2]
    if binning <= 1:
        return np.asarray(a, dtype=np.float32)
    hh -= hh % binning
    ww -= ww % binning
    b = a[:hh, :ww].reshape(hh // binning, binning, ww // binning, binning).mean(axis=(1, 3))
    return b.astype(np.float32)


def load_binned(path: str, binning: int = 4) -> tuple[np.ndarray, dict]:
    a, hdr = read_fits(path)
    return bin_array(a, binning), hdr


def load_any(path: str, binning: int = 4) -> tuple[np.ndarray, dict, str]:
    """FITS first, then any image OpenCV can read (16-bit TIFF, PNG, ...).

    Siril sequences are usually FITS, but a sequence built from exported TIFFs is
    perfectly legal and used to (validly) kill the whole scan with KeyError: BITPIX.
    """
    try:
        a, hdr = read_fits(path)
        return bin_array(a, binning), hdr, "fits"
    except Exception as fits_err:  # noqa: BLE001 - any failure means "try something else"
        # cv2.imread() cannot open a non-ASCII path on Windows (it returns None and only
        # warns). Decoding bytes works for Chinese directory and file names.
        img = None
        try:
            buf = np.fromfile(path, dtype=np.uint8)
            if buf.size:
                img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except Exception:               # noqa: BLE001
            img = None
        if img is None:
            raise IOError(f"{os.path.basename(path)}: not FITS ({fits_err}) and not a "
                          f"readable image") from fits_err
        a = img.astype(np.float32)
        if a.ndim == 3:
            a = a[..., :3].mean(axis=2)
        # 8-bit input: the noise model is not Gaussian any more (quantisation, JPEG,
        # an already stretched stack). Say so instead of returning confident nonsense.
        bit8 = float(a.max()) <= 255.5
        return bin_array(a, binning), {"_BIT8": "1" if bit8 else "0"}, "image"


def background(b: np.ndarray, block: int, pad: int) -> np.ndarray:
    """Block median, reflected padding, cubic upsample.

    A block median (not a morphological opening) keeps steep vignetting gradients
    smooth. An opening over a strong gradient produces a residuals ridge that the
    Hough transform turns into hundreds of arcs.
    """
    H, W = b.shape
    p = cv2.copyMakeBorder(b, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    Hp, Wp = p.shape
    bh, bw = max(Hp // block, 1), max(Wp // block, 1)
    sub = cv2.resize(p, (bw, bh), interpolation=cv2.INTER_AREA)
    up = cv2.resize(sub, (Wp, Hp), interpolation=cv2.INTER_CUBIC)
    return up[pad:pad + H, pad:pad + W]


def residual(b: np.ndarray, p: Params) -> tuple[np.ndarray, float]:
    """Background-subtracted, noise-normalised frame. Returns (clean, sigma).

    The clean frame has NO border bands zeroed. detect_lines() zeroes the band on
    its own copy for the Hough mask only and keeps this one for every measurement,
    so a meteor that runs into the border is measured along its full length.
    """
    r = b - background(b, p.block, p.pad)
    r = cv2.GaussianBlur(r, (0, 0), p.smooth)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    sig = float(sig) if sig > 0 else 1.0
    return (r / sig).astype(np.float32), sig


def _masked(nr: np.ndarray, p: Params) -> np.ndarray:
    """Copy of nr with the border bands zeroed, for seeding only."""
    m = nr.copy()
    # A zero-width band must be a no-op. `m[-0:]` is the WHOLE array, so a 0
    # here used to zero the entire frame and the detector then found nothing.
    if p.edge_top > 0:
        m[:p.edge_top, :] = 0
    if p.edge_bottom > 0:
        m[-p.edge_bottom:, :] = 0
    if p.edge_left > 0:
        m[:, :p.edge_left] = 0
    if p.edge_right > 0:
        m[:, -p.edge_right:] = 0
    return m


def _profile(nr: np.ndarray, x1, y1, x2, y2):
    n = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
    xs = np.linspace(x1, x2, n).astype(int).clip(0, nr.shape[1] - 1)
    ys = np.linspace(y1, y2, n).astype(int).clip(0, nr.shape[0] - 1)
    v = nr[ys, xs]
    m = float(np.mean(v))
    return (float(np.median(v)), float(np.percentile(v, 10)), float(v.max()), m,
            float(np.std(v) / m) if m > 0 else 99.0, float(np.mean(v > 1.5)))


def _ridge_width(nr: np.ndarray, x1, y1, x2, y2, band: int = 12, n: int = 60) -> float:
    """Median half width at half maximum across the candidate, in binned pixels.

    This separates a trail from a wide building edge. Both are long, straight and
    bright along their length; a trail is as wide as the PSF (1-2 px here), a dark
    roof line or a railing is 5-30 px wide. Length, integrated SNR and continuity
    all pass for the architecture — width does not. A reflective edge is narrow
    enough to pass this too; see filter_sequence().
    """
    h, w = nr.shape
    d = np.array([x2 - x1, y2 - y1], float)
    L = float(np.hypot(*d))
    if L < 8:
        return 99.0
    ux, uy = d / L
    vx, vy = -uy, ux
    ts = np.linspace(0.1, 0.9, n)
    widths = []
    for t in ts:
        cx = x1 + (x2 - x1) * t
        cy = y1 + (y2 - y1) * t
        offs = np.arange(-band, band + 0.5, 0.5)
        # clip to w-1.001, not w-1: the bilinear tap below reads x0+1 / y0+1, and a
        # sample pinned exactly on the last column made that read go out of bounds.
        # This crashed on a real light whose candidate ended on the right border.
        xs = np.clip(cx + offs * vx, 0, w - 1.001).astype(np.float32)
        ys = np.clip(cy + offs * vy, 0, h - 1.001).astype(np.float32)
        x0 = xs.astype(np.int32)
        y0 = ys.astype(np.int32)
        fx, fy = xs - x0, ys - y0
        prof = (nr[y0, x0] * (1 - fx) * (1 - fy) + nr[y0, x0 + 1] * fx * (1 - fy)
                + nr[y0 + 1, x0] * (1 - fx) * fy + nr[y0 + 1, x0 + 1] * fx * fy)
        peak = float(prof.max())
        if peak < 1.5:
            continue
        above = prof >= 0.5 * peak
        # longest run of samples above half maximum, in pixels
        best = cur = 0
        for a in above:
            cur = cur + 1 if a else 0
            best = max(best, cur)
        widths.append(best * 0.5)
    if not widths:
        return 99.0
    return float(np.median(widths))


def _merge_collinear(kept: list[dict], ang_tol: float = 6.0,
                     perp_tol: float = 12.0, gap_tol: float = 80.0) -> list[dict]:
    """Collapse segments that are really one trail cut into pieces by noise."""
    merged: list[dict] = []
    for c in sorted(kept, key=lambda d: -d["length"]):
        dx, dy = c["x2"] - c["x1"], c["y2"] - c["y1"]
        n = np.hypot(dx, dy)
        if n < 1e-6:
            continue
        ux, uy = dx / n, dy / n
        same = False
        for k in merged:
            kx, ky = k["x2"] - k["x1"], k["y2"] - k["y1"]
            kn = np.hypot(kx, ky)
            kux, kuy = kx / kn, ky / kn
            cosang = abs(ux * kux + uy * kuy)
            if cosang < np.cos(np.deg2rad(ang_tol)):
                continue
            mx, my = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
            perp = abs((mx - k["x1"]) * (-kuy) + (my - k["y1"]) * kux)
            if perp > perp_tol:
                continue
            # along-track gap between the two segments
            t = sorted([(c["x1"] - k["x1"]) * kux + (c["y1"] - k["y1"]) * kuy,
                        (c["x2"] - k["x1"]) * kux + (c["y2"] - k["y1"]) * kuy])
            gap = max(t[0] - kn, -t[1], 0.0)
            if gap <= gap_tol:
                same = True
                break
        if not same:
            merged.append(c)
    return merged


def _refit_ridge(nr: np.ndarray, x1: float, y1: float, x2: float, y2: float,
                 band: float = 2.0) -> tuple[float, float, float, float]:
    """Re-centre a Hough segment on the ridge crest, within +-band px. Never extends it.

    HoughLinesP returns integer endpoints on a 1 px grid. For a trail 2-3 px wide
    whose peak is 3 sigma, a segment that runs 1-2 px beside the crest reads mostly
    noise along its length, and the profile gates then reject a real trail. At each
    station along the segment the brightest sample across +-band is found, and a
    straight line is fitted through those offsets (intensity-weighted, clipped). The
    endpoints keep their along-track position and only move perpendicular.

    Returns the input unchanged when there are too few stations above 1.5 sigma.
    """
    h, w = nr.shape
    dx, dy = x2 - x1, y2 - y1
    L = float(np.hypot(dx, dy))
    if L < 8.0:
        return x1, y1, x2, y2
    ux, uy = dx / L, dy / L
    vx, vy = -uy, ux
    n = max(int(round(L)), 12)
    us = np.linspace(0.0, L, n, dtype=np.float32)
    offs = np.arange(-band, band + 0.01, 0.5, dtype=np.float32)
    cx = x1 + ux * us[:, None]
    cy = y1 + uy * us[:, None]
    xs = np.clip(cx + offs[None, :] * vx, 0.0, w - 1.001).astype(np.float32)
    ys = np.clip(cy + offs[None, :] * vy, 0.0, h - 1.001).astype(np.float32)
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    fx, fy = xs - x0, ys - y0
    prof = (nr[y0, x0] * (1 - fx) * (1 - fy) + nr[y0, x0 + 1] * fx * (1 - fy)
            + nr[y0 + 1, x0] * (1 - fx) * fy + nr[y0 + 1, x0 + 1] * fx * fy)
    idx = np.argmax(prof, axis=1)
    pk = prof[np.arange(n), idx]
    good = pk > 1.5
    if int(good.sum()) < max(8, int(0.4 * n)):
        return x1, y1, x2, y2
    uu, vv, ww = us[good], offs[idx[good]], pk[good]
    a = b = 0.0
    for _ in range(2):
        wgt = np.clip(ww, 0.1, 10.0)
        sw = float(wgt.sum())
        mu = float((wgt * uu).sum() / sw)
        mv = float((wgt * vv).sum() / sw)
        du = uu - mu
        den = float((wgt * du * du).sum())
        if den < 1e-6:
            return x1, y1, x2, y2
        a = float((wgt * du * (vv - mv)).sum() / den)
        b = mv - a * mu
        keep = np.abs(vv - (a * uu + b)) <= 1.25
        if int(keep.sum()) < max(6, int(0.3 * n)):
            break
        uu, vv, ww = uu[keep], vv[keep], ww[keep]
    v0 = float(np.clip(b, -band, band))
    v1 = float(np.clip(a * L + b, -band, band))
    return (float(np.clip(x1 + v0 * vx, 0.0, w - 1.0)),
            float(np.clip(y1 + v0 * vy, 0.0, h - 1.0)),
            float(np.clip(x2 + v1 * vx, 0.0, w - 1.0)),
            float(np.clip(y2 + v1 * vy, 0.0, h - 1.0)))


def _flank_max(nr: np.ndarray, x1, y1, x2, y2, inner: float = 5.0, outer: float = 10.0,
               n: int = 32) -> float:
    """Higher of the two side-flank medians, in sigma. 0.0 if both sides are at sky level.

    At stations along the middle 80% of the segment, the median of `nr` is taken
    `inner..outer` px to the left and to the right, perpendicular to the segment.
    A trail sits on sky (about 0 on both sides). A diffuse patch that the
    background model did not follow - measured: 1-2 sigma, bottom-right corner of
    steeply vignetted lights - is high on BOTH sides, and a step edge on one. The
    caller subtracts max(0, this) from the trail's own median.

    Cost: a trail that really lies on nebulosity finer than the background block
    loses exactly that background from its margin.
    """
    h, w = nr.shape
    dx, dy = x2 - x1, y2 - y1
    L = float(np.hypot(dx, dy))
    if L < 4.0:
        return 0.0
    ux, uy = dx / L, dy / L
    vx, vy = -uy, ux
    ts = np.linspace(0.1, 0.9, n, dtype=np.float32)
    offs = np.arange(inner, outer + 0.1, 1.0, dtype=np.float32)
    cx = x1 + dx * ts[:, None]
    cy = y1 + dy * ts[:, None]
    out = []
    for sgn in (-1.0, 1.0):
        xs = np.rint(cx + sgn * offs[None, :] * vx).astype(np.int32)
        ys = np.rint(cy + sgn * offs[None, :] * vy).astype(np.int32)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.any(ok):
            out.append(float(np.median(nr[ys[ok], xs[ok]])))
    return max(out) if out else 0.0


def detect_lines(nr: np.ndarray, min_len: int, p: Params) -> list[dict]:
    """Hough on the thresholded residual, then continuity / SNR gating.

    The continuity gate is what separates a trail from a chain of stars: a real
    trail keeps ~all of its samples above the noise, a star chain does not.

    Four things below are measured, not assumed (nine pic_starfalls layers, truth
    in tools/trail_truth.json, and 600 deep-sky lights):

    * Seeding and verification do not see the same frame. The Hough mask is built
      from a copy with the border band zeroed, every gate reads `nr` itself. A
      meteor that leaves through an edge is seeded by the part inside the frame
      and measured along its whole visible length.
    * The Hough transform runs twice, the second time on the point-mirrored mask.
      With one pass the same trail came back whole at one band width and in two or
      three pieces at another, everything else equal, and the pieces each failed
      the SNR gate (it grows with sqrt(length)).
    * Each segment is re-centred on the ridge before it is measured
      (_refit_ridge, at most 2 px, never extended).
    * Flank gate (_flank_max): a candidate whose own median is not at least
      `med_min` above its brighter flank is rejected. This is what removes the
      diffuse corner patch; without it, shrinking the border band costs 2-3 false
      trails on the 600 lights.
    """
    m = (_masked(nr, p) > p.sigma).astype(np.uint8) * 255
    thr = max(int(min_len * 0.5), 10)
    found = []
    ls = cv2.HoughLinesP(m, 1, np.pi / 720, threshold=thr,
                         minLineLength=min_len, maxLineGap=p.max_gap)
    if ls is not None:
        found.append(np.asarray(ls).reshape(-1, 4))
    # Second pass on the mirrored mask. cv2.flip(-1) maps (x, y) to (w-1-x, h-1-y).
    h, w = m.shape
    ls = cv2.HoughLinesP(cv2.flip(m, -1), 1, np.pi / 720, threshold=thr,
                         minLineLength=min_len, maxLineGap=p.max_gap)
    if ls is not None:
        a = np.asarray(ls).reshape(-1, 4).copy()
        a[:, [0, 2]] = (w - 1) - a[:, [0, 2]]
        a[:, [1, 3]] = (h - 1) - a[:, [1, 3]]
        found.append(a)
    if not found:
        return []
    cand = []
    for x1, y1, x2, y2 in np.vstack(found):
        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
        ln = float(np.hypot(fx2 - fx1, fy2 - fy1))
        if ln < min_len:
            continue
        med, p10, mx, mean, cv_, cont = _profile(nr, fx1, fy1, fx2, fy2)
        # Re-centre only segments that already carry some signal, and keep the
        # result only when it did not lower the median (a bright star beside the
        # trail would otherwise pull the segment onto itself).
        if med >= p.med_min * 0.45 and cont >= 0.35:
            rx1, ry1, rx2, ry2 = _refit_ridge(nr, fx1, fy1, fx2, fy2)
            ln_r = float(np.hypot(rx2 - rx1, ry2 - ry1))
            if ln_r >= min_len:
                pr = _profile(nr, rx1, ry1, rx2, ry2)
                if pr[0] >= med:
                    fx1, fy1, fx2, fy2, ln = rx1, ry1, rx2, ry2, ln_r
                    med, p10, mx, mean, cv_, cont = pr
        if med < p.med_min or p10 < p.p10_min or cont < p.cont_min:
            continue
        snr_int = med * np.sqrt(ln)
        if snr_int < p.snr_min:
            continue
        flank = _flank_max(nr, fx1, fy1, fx2, fy2)
        if med - max(0.0, flank) < p.med_min:
            continue
        wd = _ridge_width(nr, fx1, fy1, fx2, fy2) if p.width_max else 0.0
        if p.width_max and wd > p.width_max:
            continue
        cand.append(dict(length=ln, x1=int(round(fx1)), y1=int(round(fy1)),
                         x2=int(round(fx2)), y2=int(round(fy2)),
                         med=med, p10=p10, peak=mx, cv=cv_, cont=cont,
                         snr_int=float(snr_int), width=float(wd), flank=float(flank)))
    cand.sort(key=lambda c: -c["length"])
    kept: list[dict] = []
    for c in cand:
        dup = False
        for k in kept:
            d1 = (np.hypot(c["x1"] - k["x1"], c["y1"] - k["y1"]) +
                  np.hypot(c["x2"] - k["x2"], c["y2"] - k["y2"]))
            d2 = (np.hypot(c["x1"] - k["x2"], c["y1"] - k["y2"]) +
                  np.hypot(c["x2"] - k["x1"], c["y2"] - k["y1"]))
            if min(d1, d2) < p.dedup:
                dup = True
                break
        if not dup:
            kept.append(c)
    kept = _merge_collinear(kept)

    if p.sag_max is not None and kept:
        try:
            from arcmeasure import measure_arc
            for c in kept:
                a = measure_arc(nr, c["x1"], c["y1"], c["x2"], c["y2"])
                if a is None:
                    c["sag_pct"] = None
                    continue
                c["sag_pct"] = a["sag_pct"]
                c["arc_len"] = a["length"]
            kept = [c for c in kept if c.get("sag_pct") is not None
                    and c["sag_pct"] <= p.sag_max]
        except ImportError:
            pass
    return kept


def prepare_frame(path: str, p: Params) -> dict:
    """Load one file and reduce it to the noise-normalised residual the gates read.

    Split out of scan_frame() so a sequence scan can keep the residual of a frame
    that has candidates and hand it to filter_sequence() as a neighbour, instead
    of reading the file a second time.
    """
    b, hdr, kind = load_any(path, p.binning)
    nr, sig = residual(b, p)
    return dict(path=path, header=hdr, kind=kind, sigma=sig, shape=b.shape, nr=nr)


def prepare_array(arr, p: Params) -> dict:
    """prepare_frame() for pixel data handed over by Siril (FITSEQ / SER)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a.reshape(a.shape[0], a.shape[1], -1).mean(axis=2)
    b = bin_array(a, p.binning)
    nr, sig = residual(b, p)
    return dict(path=None, header={}, kind="ipc", sigma=sig, shape=b.shape, nr=nr)


def scan_frame(path: str, min_len_px: int = 320, p: Params | None = None,
               prep: dict | None = None) -> dict:
    """Run the linear detector on one file. Lengths in the output are original pixels.

    `prep` is what prepare_frame() returned for the same file and parameters, to
    skip reading it again.
    """
    p = p or Params()
    if prep is None:
        prep = prepare_frame(path, p)
    nr, sig, hdr, kind = prep["nr"], prep["sigma"], prep["header"], prep["kind"]
    min_len = max(int(round(min_len_px / p.binning)), 8)
    cands = detect_lines(nr, min_len, p)
    for c in cands:
        c["length_px"] = c["length"] * p.binning
        for k in ("x1", "y1", "x2", "y2"):
            c[k] *= p.binning
    warn = None
    if kind == "image" and hdr.get("_BIT8") == "1":
        warn = "8-bit bitmap: quantisation and JPEG artefacts break the noise model"
    return dict(path=path, header=hdr, kind=kind, warn=warn, sigma=sig,
                shape=prep["shape"], candidates=cands)


# ------------------------------------------------------------------- sequence filter
# A single frame cannot tell a meteor from a roof edge, a laser beam, a satellite
# or an aeroplane: all of them are a straight, narrow, continuous ridge. What
# separates them is time. A meteor lasts well under one exposure, so it is seen in
# one frame and neither in the same place nor further along its ray in the next.
# Everything else repeats.

@dataclass
class SeqParams:
    """Thresholds of filter_sequence(). Sigmas are in units of each frame's own robust
    noise; lengths are binned pixels."""
    static_frac: float = 0.5   # same spot on an adjacent frame reads >= this x own median
    static_min: float = 1.5    # ... and at least this many sigma
    ray_min: float = 1.5       # continuation on an adjacent frame: median at least
    ray_frac: float = 0.4      # ... this x own median, and
    ray_cont: float = 0.6      # ... this fraction of its samples above 1.5 sigma
    perp: float = 5.0          # +- px across the ray, for a slightly different angle
    win_min: float = 40.0      # shortest continuation window (160 original px)


def _ray_median(nr: np.ndarray, x1, y1, x2, y2, s0: float, s1: float,
                perp: float = 5.0) -> tuple[float, float]:
    """Median of `nr` along the ray P1 + s*u for s in [s0, s1] (s = 0 at P1, s = L at
    P2), at the best of several offsets across the ray. Returns (median, fraction of
    samples above 1.5 sigma), or (-99, 0) when under 80 % of the window is in the frame."""
    h, w = nr.shape
    dx, dy = x2 - x1, y2 - y1
    L = float(np.hypot(dx, dy))
    if L < 1e-6:
        return -99.0, 0.0
    ux, uy = dx / L, dy / L
    vx, vy = -uy, ux
    n = max(int(round(abs(s1 - s0))), 12)
    ts = np.linspace(s0, s1, n, dtype=np.float32)
    bx, by = x1 + ux * ts, y1 + uy * ts
    best = (-99.0, 0.0)
    for dp in np.arange(-perp, perp + 0.01, 1.0):
        px = np.rint(bx + dp * vx).astype(np.int32)
        py = np.rint(by + dp * vy).astype(np.int32)
        ok = (px >= 1) & (px < w - 1) & (py >= 1) & (py < h - 1)
        if ok.sum() < 0.8 * n:
            continue
        v = nr[py[ok], px[ok]]
        m = float(np.median(v))
        if m > best[0]:
            best = (m, float(np.mean(v > 1.5)))
    return best


def filter_sequence(cands: dict, get_nr, p: Params, sp: SeqParams | None = None) -> int:
    """Mark every candidate that repeats in an ADJACENT frame. In place.

    Only frames t-1 and t+1 are consulted, never anything further: a sequence can
    hold two meteors at the same place or on the same ray in different nights, and
    those must survive. A candidate found to repeat gets `c["seq"]` set to

      "static"  the same segment reads at least max(static_min, static_frac x its
                own median) on a neighbour: a roof edge, a laser beam, sensor
                glow, a hot column. Measured on eleven nightscape frames: every
                roof, drainpipe and railing candidate reads its own median again
                (+-3 %) on both neighbours; the one real trail in that set reads 0.
      "ray"     beyond either end of the segment, on a neighbour, a window at
                least win_min long reads at least max(ray_min, ray_frac x its own
                median) with ray_cont of its samples above noise: a satellite, a
                plane, a bird that moved on between two exposures. The same window
                must NOT read on the candidate's own frame: a continuation is
                something that was not there before and will not be there after,
                whereas a roof edge that happens to lie on the ray is there in
                every frame (measured: the one real trail in the nightscape set
                points straight at the roof line 400 px below it, which reads
                3.1 sigma on every frame, itself included).

    and nothing else is touched. `cands` maps frame index -> the candidates of that
    frame as scan_frame() returned them (original pixels). `get_nr(i)` returns the
    binned, noise-normalised residual of frame i, or None when it is unavailable
    (first or last frame of the set, an unreadable file); such a neighbour is
    skipped. Returns the number of candidates marked.
    """
    sp = sp or SeqParams()
    b = float(p.binning)
    n_marked = 0
    for i, cl in cands.items():
        if not cl:
            continue
        neighbours = []
        for j in (i - 1, i + 1):
            if j in cands:
                nr = get_nr(j)
                if nr is not None:
                    neighbours.append(nr)
        own = get_nr(i)
        for c in cl:
            x1, y1 = c["x1"] / b, c["y1"] / b
            x2, y2 = c["x2"] / b, c["y2"] / b
            L = float(np.hypot(x2 - x1, y2 - y1))
            if L < 8.0:
                continue
            need = max(sp.static_min, sp.static_frac * c["med"])
            for nr in neighbours:
                m, _ = _ray_median(nr, x1, y1, x2, y2, 0.1 * L, 0.9 * L, perp=2.0)
                if m >= need:
                    c["seq"] = "static"
                    c["seq_at"] = m
                    break
            if c.get("seq"):
                n_marked += 1
                continue
            win = max(0.5 * L, sp.win_min)
            need = max(sp.ray_min, sp.ray_frac * c["med"])
            # Windows of `win` length step outward from each end: [L, L+win],
            # [L+win, L+2*win], ... and the same on the other side. Two windows per
            # side is enough: a satellite that moved three trail-lengths between two
            # exposures is faster than anything a meteor watch needs to catch, and a
            # longer reach only raises the chance of reading a star chain.
            for nr in neighbours:
                hit = None
                for side in (1.0, -1.0):
                    for k in range(2):
                        s0 = side * (L + k * win)
                        s1 = side * (L + (k + 1) * win)
                        lo, hi = min(s0, s1), max(s0, s1)
                        m, cont = _ray_median(nr, x1, y1, x2, y2, lo, hi, perp=sp.perp)
                        if m < -90.0:            # window has left the frame
                            break
                        if m >= need and cont >= sp.ray_cont:
                            # A continuation is new in that frame. If the same window
                            # is already lit in the candidate's own frame, it is a
                            # fixed feature the ray happens to cross, not something
                            # that moved on.
                            if own is not None:
                                m0, c0 = _ray_median(own, x1, y1, x2, y2, lo, hi, perp=sp.perp)
                                if m0 >= sp.ray_min and c0 >= sp.ray_cont:
                                    continue
                            hit = m
                            break
                    if hit is not None:
                        break
                if hit is not None:
                    c["seq"] = "ray"
                    c["seq_at"] = hit
                    break
            if c.get("seq"):
                n_marked += 1
    return n_marked


class ResidualCache:
    """Keeps the last few prepared frames so filter_sequence() does not read a
    neighbour that was just scanned. Thread-safe; loading happens under the lock so
    three workers never decode the same file twice."""

    def __init__(self, maxsize: int = 6, loader=None):
        self.maxsize = maxsize
        self.loader = loader or prepare_frame
        self._d: dict = {}
        self._lock = threading.Lock()

    def get_prep(self, key, p: Params):
        with self._lock:
            hit = self._d.get(key)
            if hit is not None and hit[0] is p:
                self._d[key] = self._d.pop(key)       # most recent last
                return hit[1]
        prep = self.loader(key, p)
        if prep is None:
            return None
        with self._lock:
            self._d[key] = (p, prep)
            while len(self._d) > self.maxsize:
                self._d.pop(next(iter(self._d)))
        return prep

    def get_nr(self, key, p: Params):
        prep = self.get_prep(key, p)
        return None if prep is None else prep["nr"]


# ------------------------------------------------------------------------ annotation

def _stretch(img: np.ndarray, lo_pct=15, hi_pct=99.9, gain=5.0) -> np.ndarray:
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, None)
    x = np.arcsinh(x * gain) / np.arcsinh(gain)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def annotate(path: str, cands: list[dict], outdir: str, index: int,
             half: int = 220, limit: int = 3) -> list[str]:
    a = load_any(path, 1)[0]
    os.makedirs(outdir, exist_ok=True)
    made = []
    for j, c in enumerate(cands[:limit]):
        cx = (c["x1"] + c["x2"]) // 2
        cy = (c["y1"] + c["y2"]) // 2
        y0, y1 = max(0, cy - half), min(a.shape[0], cy + half)
        x0, x1 = max(0, cx - half), min(a.shape[1], cx + half)
        g = cv2.cvtColor(_stretch(a[y0:y1, x0:x1]), cv2.COLOR_GRAY2BGR)
        p1 = (c["x1"] - x0, c["y1"] - y0)
        p2 = (c["x2"] - x0, c["y2"] - y0)
        cv2.line(g, p1, p2, (0, 0, 255), 1, cv2.LINE_AA)
        txt = f"{os.path.basename(path)}  len={c['length_px']:.0f}px  med={c['med']:.1f}s"
        cv2.putText(g, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        fn = os.path.join(outdir, f"{index:04d}_{j}_cand.png")
        cv2.imwrite(fn, g)
        made.append(fn)
    return made


# ---------------------------------------------------------------------- transient mode

def _prep_small(x: np.ndarray, scale: float) -> np.ndarray:
    s = cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), 1.5)
    return ((s - np.median(s)) / max(np.std(s), 1e-6)).astype(np.float32)


def _ecc(ref_small: np.ndarray, img_small: np.ndarray) -> np.ndarray:
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            ref_small, img_small, warp, cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5), None, 3)
    except cv2.error:
        pass
    return warp


def transient_scan(files: list[str], group: int = 20, binning: int = 4,
                   sigma: float = 5.0, min_area: int = 20, scale: float = 0.5,
                   progress=print) -> list[dict]:
    """Align each frame to a running group median (rotation + translation) and report
    every extended residual. Shape-agnostic: catches trails, aircraft, big flares."""
    out = []
    t0 = time.time()
    for g0 in range(0, len(files), group):
        chunk = files[g0:g0 + group]
        # load per group only: a full 600-frame cache would be ~2.4 GB at 16 MP
        frames = [load_binned(f, binning)[0] for f in chunk]
        stack = np.stack(frames)
        ref = np.median(stack, axis=0).astype(np.float32)
        H, W = ref.shape
        ref_s = _prep_small(ref, scale)
        warps = {}
        for _ in range(2):
            aligned = []
            for i, f in enumerate(chunk):
                warps[i] = _ecc(ref_s, _prep_small(frames[i], scale))
                aligned.append(cv2.warpAffine(frames[i], warps[i], (W, H),
                                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                              borderMode=cv2.BORDER_REFLECT))
            ref = np.median(np.stack(aligned), axis=0).astype(np.float32)
            ref_s = _prep_small(ref, scale)
        for i, f in enumerate(chunk):
            d = cv2.warpAffine(frames[i], warps[i], (W, H),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT) - ref
            sig = 1.4826 * np.median(np.abs(d - np.median(d)))
            z = d / max(sig, 1e-9)
            z[:14, :] = 0; z[-14:, :] = 0; z[:, :14] = 0; z[:, -14:] = 0
            m = (z > sigma).astype(np.uint8)
            if not m.any():
                continue
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            for k in range(1, n):
                area = int(stats[k, cv2.CC_STAT_AREA])
                if area < min_area:
                    continue
                x0, y0 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
                w, h = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
                sub = z[y0:y0 + h, x0:x0 + w] * (lab[y0:y0 + h, x0:x0 + w] == k)
                out.append(dict(frame=g0 + i + 1, file=os.path.basename(f),
                                x=int((x0 + w / 2) * binning), y=int((y0 + h / 2) * binning),
                                w=int(w * binning), h=int(h * binning), area=area,
                                peak=float(sub.max())))
        progress(f"  {min(g0 + group, len(files))}/{len(files)} frames, "
                 f"{len(out)} anomalies, {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------------------- selftest

def selftest(path: str, length_px: int = 1500, amp_sigma: float = 8.0, binning: int = 4) -> int:
    """Inject a synthetic trail into a copy of a real file and run the whole pipeline.

    This is the only honest way to report a negative result: prove the detector
    reacts to a trail of known brightness in *your* data.
    """
    p = Params(binning=binning)
    a, hdr = read_fits(path)
    hh, ww = a.shape
    mask = np.zeros((hh, ww), np.float32)
    L = min(length_px, int(0.7 * min(hh, ww)))
    ang = np.deg2rad(30)
    cx, cy = ww // 2, hh // 2
    x1 = int(cx - L / 2 * np.cos(ang)); y1 = int(cy - L / 2 * np.sin(ang))
    x2 = int(cx + L / 2 * np.cos(ang)); y2 = int(cy + L / 2 * np.sin(ang))
    cv2.line(mask, (x1, y1), (x2, y2), 1.0, 9)
    b0, _ = load_binned(path, binning)
    nr0, sig = residual(b0, p)
    z = nr0 + cv2.resize(mask, (b0.shape[1], b0.shape[0]), interpolation=cv2.INTER_AREA) * amp_sigma
    min_len = max(int(round(L * 0.8 / binning)), 8)
    cands = detect_lines(z, min_len, p)
    print(f"sigma={sig:.1f} ADU (binned)   injected: {L} px, {amp_sigma:.0f} sigma/pixel, 9 px wide")
    if not cands:
        print("FAIL - nothing detected. Lower --amp / check the edge masks.")
        return 1
    best = max(cands, key=lambda c: c["length"])
    # A segment has no direction: the mirrored Hough pass returns trails reversed.
    # Score both pairings by the WORST of the two endpoints, then keep the better
    # pairing. (The old min(err1, err2) compared same-order endpoints only and
    # passed when ONE endpoint was close, failed when the segment came back reversed.)
    bx1, by1, bx2, by2 = (best["x1"] * binning, best["y1"] * binning,
                          best["x2"] * binning, best["y2"] * binning)
    err_fwd = max(np.hypot(bx1 - x1, by1 - y1), np.hypot(bx2 - x2, by2 - y2))
    err_rev = max(np.hypot(bx2 - x1, by2 - y1), np.hypot(bx1 - x2, by1 - y2))
    err = min(err_fwd, err_rev)
    ok = best["length"] * binning > 0.8 * L and err < 0.15 * L
    print(f"detected: len={best['length'] * binning:.0f} px  med={best['med']:.1f} sigma  "
          f"endpoint error={err:.0f} px")
    print("PASS" if ok else "FAIL - detected something, but geometry is off")
    return 0 if ok else 1


# -------------------------------------------------------------------------------- CLI

CSV_FIELDS = ["frame", "file", "length_px", "angle_deg", "med_sigma", "p10_sigma",
              "cont", "cv", "x1", "y1", "x2", "y2", "sigma_adu"]


def _worker_scan(task):
    """Module-level so ProcessPoolExecutor can pickle it."""
    path, min_len_px, params = task
    return scan_frame(path, min_len_px, params)


def _cli_sequence_filter(results: list[dict], p: Params) -> tuple[int, int]:
    """scan --sequence: mark candidates that repeat on an adjacent frame, in place.

    results[] only carries the candidates; the residuals are re-read for the frames
    that sit next to a frame with candidates (a few per night), not for all of them.
    Returns (n_static, n_ray).
    """
    idx_cands = {i: r["candidates"] for i, r in enumerate(results) if r["candidates"]}
    want = {j for i in idx_cands for j in (i - 1, i + 1) if 0 <= j < len(results)}
    nrs = {}
    for j in sorted(want):
        try:
            nrs[j] = prepare_frame(results[j]["path"], p)["nr"]
        except Exception:                   # noqa: BLE001 - an unreadable neighbour is skipped
            nrs[j] = None
    filter_sequence(idx_cands, lambda i: nrs.get(i), p)
    return (sum(1 for cl in idx_cands.values() for c in cl if c.get("seq") == "static"),
            sum(1 for cl in idx_cands.values() for c in cl if c.get("seq") == "ray"))


def _collect(target: str, pattern: str) -> list[str]:
    if os.path.isdir(target):
        files = []
        for ext in pattern.split(","):
            files += glob.glob(os.path.join(target, ext.strip()))
        return sorted(files)
    return sorted(glob.glob(target))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="meteor / satellite trail detector for raw light frames")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("target", help="directory or glob of FITS files")
        sp.add_argument("--pattern", default="*.fit,*.fits,*.fts", help="extensions inside a directory")
        sp.add_argument("--bin", type=int, default=4, help="binning (4 is CFA-safe, 1 = none)")
        sp.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                        help="parallel worker processes")
        sp.add_argument("--out", default="results.csv")

    sp = sub.add_parser("scan", help="per-frame linear detection (fast)")
    add_common(sp)
    sp.add_argument("--min-len-px", type=int, default=320, help="shortest trail, original pixels")
    sp.add_argument("--sigma", type=float, default=3.5, help="pixel threshold in robust sigma")
    sp.add_argument("--med-sigma", type=float, default=3.5, help="min median SNR along the line")
    sp.add_argument("--cont", type=float, default=0.70, help="min fraction of line above noise")
    sp.add_argument("--sequence", action="store_true",
                    help="drop candidates that repeat in an adjacent frame (static "
                         "features, satellites, planes). Only for a real time series.")
    sp.add_argument("--annotate", type=int, default=0, help="write crops for this many hit frames")
    sp.add_argument("--annotate-dir", default="candidates")

    tp = sub.add_parser("transient", help="group-median, shape-agnostic (slower, cross-check)")
    add_common(tp)
    tp.add_argument("--group", type=int, default=20)
    tp.add_argument("--sigma", type=float, default=5.0)
    tp.add_argument("--min-area", type=int, default=20, help="binned pixels")

    st = sub.add_parser("selftest", help="inject a synthetic trail and verify detection")
    st.add_argument("target", help="one real FITS file")
    st.add_argument("--length-px", type=int, default=1500)
    st.add_argument("--amp", type=float, default=8.0, help="trail brightness, sigma per pixel")
    st.add_argument("--bin", type=int, default=4)

    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        return selftest(args.target, args.length_px, args.amp, args.bin)

    files = _collect(args.target, args.pattern)
    if not files:
        print("no files matched", args.target)
        return 2
    print(f"{len(files)} files")

    if args.cmd == "scan":
        p = Params(binning=args.bin, sigma=args.sigma,
                   med_min=args.med_sigma, cont_min=args.cont)
        t0 = time.time()
        rows = []
        hits = 0

        def work(path):
            return scan_frame(path, args.min_len_px, p)

        if args.jobs > 1:
            from concurrent.futures import ProcessPoolExecutor
            tasks = [(f, args.min_len_px, p) for f in files]
            with ProcessPoolExecutor(max_workers=args.jobs) as ex:
                results = []
                for i, r in enumerate(ex.map(_worker_scan, tasks, chunksize=4)):
                    results.append(r)
                    if (i + 1) % 50 == 0:
                        print(f"  {i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
        else:
            results = []
            for i, f in enumerate(files):
                results.append(work(f))
                if (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(files)}  {time.time() - t0:.0f}s")

        # The sequence filter marks the candidate dicts in place, so it runs before
        # the rows are built from them.
        if args.sequence:
            n_st, n_ray = _cli_sequence_filter(results, p)
            print(f"sequence filter: {n_st} static + {n_ray} ray-continuation marked, "
                  f"{sum(len(r['candidates']) for r in results) - n_st - n_ray} kept")

        for idx, r in enumerate(results):
            if not r["candidates"]:
                continue
            hits += 1
            if args.annotate and hits <= args.annotate:
                annotate(r["path"], r["candidates"], args.annotate_dir, idx)
            for c in r["candidates"]:
                ang = np.degrees(np.arctan2(c["y2"] - c["y1"], c["x2"] - c["x1"])) % 180
                rows.append(dict(frame=idx + 1, file=os.path.basename(r["path"]),
                                 length_px=round(c["length_px"], 1), angle_deg=round(ang, 1),
                                 med_sigma=round(c["med"], 2), p10_sigma=round(c["p10"], 2),
                                 cont=round(c["cont"], 3), cv=round(c["cv"], 3),
                                 x1=c["x1"], y1=c["y1"], x2=c["x2"], y2=c["y2"],
                                 sigma_adu=round(r["sigma"], 2),
                                 seq=c.get("seq", ""), seq_at=round(c.get("seq_at", 0.0), 2)))

        kept_rows = [r for r in rows if not r["seq"]]
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS + (["seq", "seq_at"] if args.sequence else []))
            w.writeheader()
            # the removed rows are kept in the CSV with their tag, so a wrongly
            # removed meteor can be found again; the `seq` column says which.
            w.writerows(rows)
        if args.sequence:
            print(f"{hits} of {len(files)} frames have candidates, {len(rows)} rows "
                  f"({len(kept_rows)} kept, {len(rows) - len(kept_rows)} marked) -> {args.out}")
        else:
            print(f"\n{hits} of {len(files)} frames have candidates, {len(rows)} rows -> {args.out}")
        print(f"{time.time() - t0:.0f}s total, {1000 * (time.time() - t0) / len(files):.0f} ms/frame")
        if hits == 0:
            print("nothing found. Run `selftest` on one of these files to prove the "
                  "detector reacts, and try --min-len-px 160 for shorter trails.")
        return 0

    if args.cmd == "transient":
        rows = transient_scan(files, args.group, args.bin, args.sigma, args.min_area)
        if rows:
            with open(args.out, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print(f"{len(rows)} anomalies -> {args.out}")
        big = [r for r in rows if max(r["w"], r["h"]) >= 100]
        print(f"{len(big)} of them are >= 100 px across (the rest are star residuals)")
        return 0

    return 1


if __name__ == "__main__":
    if len(sys.argv) == 1:      # e.g. when Siril lists this file in the Scripts menu
        print("meteor_scan.py - meteor / satellite trail detector")
        print("usage: meteor_scan.py {scan,transient,selftest} <target> [options]")
        print("       meteor_scan.py selftest <one .fit>")
        sys.exit(0)
    sys.exit(main())

def overlay_candidates(path: str, cands: list[dict], out_png: str, max_n: int = 400) -> str:
    """Write a display copy of the frame with every candidate drawn on it.

    Siril can only draw a selection box from a script, one at a time, so a picture with
    all candidates marked is the practical way to eyeball a scan. The stretch is for
    display only; the geometry is untouched.
    """
    import cv2
    a = load_any(path, 1)[0]
    vis = cv2.cvtColor(_stretch(a), cv2.COLOR_GRAY2BGR)
    for i, c in enumerate(cands[:max_n]):
        p1 = (int(c["x1"]), int(c["y1"]))
        p2 = (int(c["x2"]), int(c["y2"]))
        cv2.line(vis, p1, p2, (60, 60, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, p1, 18, (60, 60, 255), 2, cv2.LINE_AA)
        cv2.circle(vis, p2, 18, (60, 60, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, str(i + 1), (p1[0] + 22, p1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    # JPEG, not PNG: the overlay exists to be looked at, and a 24 MB lossless PNG per
    # click is not worth it. Depth of the source is unaffected — this is a display copy.
    # cv2.imwrite cannot write a non-ASCII path on Windows either — it returns False and
    # says nothing, which reads exactly like "the file was never created".
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise IOError("PNG encoding failed")
    buf.tofile(out_png)
    if not os.path.isfile(out_png):
        raise IOError(f"could not write {out_png}")
    return out_png

