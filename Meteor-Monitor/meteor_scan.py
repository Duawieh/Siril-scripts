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
scan        single-frame linear detection (fast, ~0.25 s/frame at 16 MP)
transient   group-median search after ECC registration (slow, catches *any* shape,
            not just lines — use it to cross-check a negative result)

Requirements: numpy, opencv-python.  No astropy, no scipy.

    pip install numpy opencv-python

Usage
-----
    python meteor_scan.py scan  X:/data/lights --min-len-px 320 --annotate 10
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
    edge_top: int = 20
    edge_bottom: int = 45
    edge_left: int = 24
    edge_right: int = 24
    max_gap: int = 3          # allowed gap between collinear segments, binned px
    dedup: int = 25
    med_min: float = 3.5      # median SNR along the candidate
    p10_min: float = 2.0      # 10th percentile SNR along the candidate
    cont_min: float = 0.90    # fraction of samples above 1.5 sigma
    snr_min: float = 45.0     # integrated SNR = med * sqrt(length)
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
    """Background-subtracted, noise-normalised frame with sensor borders zeroed."""
    r = b - background(b, p.block, p.pad)
    r = cv2.GaussianBlur(r, (0, 0), p.smooth)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    sig = float(sig) if sig > 0 else 1.0
    nr = (r / sig).astype(np.float32)
    nr[:p.edge_top, :] = 0
    nr[-p.edge_bottom:, :] = 0
    nr[:, :p.edge_left] = 0
    nr[:, -p.edge_right:] = 0
    return nr, sig


def _profile(nr: np.ndarray, x1, y1, x2, y2):
    n = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
    xs = np.linspace(x1, x2, n).astype(int).clip(0, nr.shape[1] - 1)
    ys = np.linspace(y1, y2, n).astype(int).clip(0, nr.shape[0] - 1)
    v = nr[ys, xs]
    m = float(np.mean(v))
    return (float(np.median(v)), float(np.percentile(v, 10)), float(v.max()), m,
            float(np.std(v) / m) if m > 0 else 99.0, float(np.mean(v > 1.5)))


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


def detect_lines(nr: np.ndarray, min_len: int, p: Params) -> list[dict]:
    """Hough on the thresholded residual, then continuity / SNR gating.

    The continuity gate is what separates a trail from a chain of stars: a real
    trail keeps ~all of its samples above the noise, a star chain does not.
    """
    m = (nr > p.sigma).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(m, 1, np.pi / 720, threshold=max(int(min_len * 0.5), 10),
                            minLineLength=min_len, maxLineGap=p.max_gap)
    if lines is None:
        return []
    cand = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ln = float(np.hypot(x2 - x1, y2 - y1))
        if ln < min_len:
            continue
        med, p10, mx, mean, cv_, cont = _profile(nr, x1, y1, x2, y2)
        if med < p.med_min or p10 < p.p10_min or cont < p.cont_min:
            continue
        snr_int = med * np.sqrt(ln)
        if snr_int < p.snr_min:
            continue
        cand.append(dict(length=ln, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                         med=med, p10=p10, peak=mx, cv=cv_, cont=cont,
                         snr_int=float(snr_int)))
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


def scan_frame(path: str, min_len_px: int = 320, p: Params | None = None) -> dict:
    """Run the linear detector on one file. Lengths in the output are original pixels."""
    p = p or Params()
    b, hdr, kind = load_any(path, p.binning)
    nr, sig = residual(b, p)
    min_len = max(int(round(min_len_px / p.binning)), 8)
    cands = detect_lines(nr, min_len, p)
    for c in cands:
        c["length_px"] = c["length"] * p.binning
        for k in ("x1", "y1", "x2", "y2"):
            c[k] *= p.binning
    warn = None
    if kind == "image" and hdr.get("_BIT8") == "1":
        warn = "8-bit bitmap: quantisation and JPEG artefacts break the noise model"
    return dict(path=path, header=hdr, kind=kind, warn=warn, sigma=sig, shape=b.shape,
                candidates=cands)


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
    err1 = np.hypot(best["x1"] * binning - x1, best["y1"] * binning - y1)
    err2 = np.hypot(best["x2"] * binning - x2, best["y2"] * binning - y2)
    err = min(err1, err2)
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
                                 sigma_adu=round(r["sigma"], 2)))

        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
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
    scale = min(1.0, 2400.0 / vis.shape[1])
    if scale < 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_png, vis)
    return out_png

