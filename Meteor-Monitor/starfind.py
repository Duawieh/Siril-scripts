#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
starfind.py — Python re-implementation of Siril's star finder.

Source of truth: src/algos/star_finder.c (Siril 1.4.x). The pipeline is

    1. copy the frame; if it is an undebayered CFA image, replace every non-green
       pixel by a weighted mean of its green neighbours (src/io/image_format_fits.c,
       interpolate_nongreen) — Siril detects on "green only, interpolated";
    2. gaussian smoothing, KERNEL_SIZE = 2 px;
    3. threshold = median + 5 * ksigma * bgnoise, bgnoise being the MAD-based
       background sigma of the whole (green) frame;
    4. local maxima, then an elliptical PSF fit inside a box of `radius`;
    5. reject if r = fwhm_minor / fwhm_major falls outside [roundness, max_r], or if
       rmse * ksigma / A > 0.2 (saturated sources exempt).

Faithfulness notes
------------------
* Step 1 is mirrored including its asymmetry: the C code weights a neighbour by 1
  when dx+dy == 1 and by 1/sqrt(2) otherwise, so left/top neighbours get the smaller
  weight. That is a quirk of the original and is kept on purpose — the point of this
  file is to reproduce findstar, not to improve it.
* Step 5 is where findstar loses meteors: roundness = 0.5 means r >= 0.5, i.e. an axis
  ratio <= 2, so nothing elongated can ever be reported. The gate is a parameter here
  (default 0.03) so the same code answers both questions.
* `flatten` is OFF by default. The C original never subtracts a background; the option
  exists for the modified detector, not for the port.

    python starfind.py frame.fit                    # faithful port, default params
    python starfind.py frame.fit --roundness 0.03 --radius 20
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np
import cv2
from scipy.optimize import least_squares

import meteor_scan as M

KERNEL_SIGMA = 2.0          # Siril's KERNEL_SIZE
FWHM_PER_SIGMA = 2.354820045
RECIPSQRT2 = 0.70710678


# ------------------------------------------------------------------------- CFA
def cfa_green_mask(bayerpat: str, roworder: str | None = None):
    """2x2 boolean mask of the green sites of a Bayer pattern.

    RGGB / BGGR put green on the anti-diagonal, GRBG / GBRG on the diagonal;
    ROWORDER=BOTTOM-UP flips the rows, as get_compiled_pattern does.
    """
    p = (bayerpat or "").strip().upper()
    if p in ("RGGB", "BGGR"):
        m = np.array([[False, True], [True, False]])
    elif p in ("GRBG", "GBRG"):
        m = np.array([[True, False], [False, True]])
    else:
        return None
    if roworder and str(roworder).strip().upper().startswith("BOTTOM"):
        m = m[::-1]
    return m


def interpolate_nongreen(a: np.ndarray, gmask: np.ndarray) -> np.ndarray:
    """Replace non-green pixels by a weighted mean of green neighbours.

    Port of interpolate_nongreen_float(): 3x3 neighbourhood, weights copied verbatim
    including the `distance = dx + dy` asymmetry of the original.
    """
    a = a.astype(np.float32, copy=True)
    h, w = a.shape
    g = np.tile(gmask, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
    acc = np.zeros_like(a)
    wsum = np.zeros_like(a)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            src = np.roll(np.roll(a, dy, axis=0), dx, axis=1)
            srcg = np.roll(np.roll(g, dy, axis=0), dx, axis=1)
            valid = np.ones_like(g)
            if dy == 1:
                valid[0, :] = False
            elif dy == -1:
                valid[-1, :] = False
            if dx == 1:
                valid[:, 0] = False
            elif dx == -1:
                valid[:, -1] = False
            wgt = 1.0 if (dx + dy) == 1 else RECIPSQRT2
            take = srcg & valid
            acc += np.where(take, src * wgt, 0.0)
            wsum += np.where(take, wgt, 0.0)
    todo = (~g) & (wsum > 0)
    a[todo] = acc[todo] / wsum[todo]
    return a


def cfa_from_header(hdr: dict):
    if not hdr:
        return None
    pat = hdr.get("BAYERPAT") or hdr.get("BAYERPAT ", "")
    if not pat:
        return None
    return cfa_green_mask(str(pat).strip().strip("'\""), hdr.get("ROWORDER"))


# ----------------------------------------------------------------------- noise
def fn_noise1(img, clip=3.0, niter=3):
    """Port of FnNoise1_float() (src/algos/quantize.c) — Siril's `bgnoise`.

    Per row: sigma of the first differences with iterative 3-sigma clipping; then the
    median of those per-row sigmas, times 1/sqrt(2). Being a difference statistic it is
    immune to gradients and vignetting, which is exactly why Siril can threshold a raw
    light at 5 sigma while a plain MAD cannot.
    """
    d = np.diff(img.astype(np.float32), axis=1)
    if d.shape[1] < 2:
        return 1e-6
    keep = np.ones_like(d, dtype=bool)
    sd = np.zeros(d.shape[0], dtype=np.float32)
    for _ in range(niter):
        n = np.maximum(keep.sum(axis=1), 1)
        m = np.where(keep, d, 0.0).sum(axis=1) / n
        var = np.where(keep, (d - m[:, None]) ** 2, 0.0).sum(axis=1) / n
        sd = np.sqrt(var)
        newkeep = np.abs(d - m[:, None]) < clip * np.maximum(sd, 1e-6)[:, None]
        if (newkeep == keep).all():
            break
        keep = newkeep
    return float(np.median(sd)) * 0.70710678


def _noise(img, mode="fn1"):
    """Background sigma and median.

    mode='fn1'  : Siril's own estimator (FnNoise1). Default — this is the port.
    mode='mad'  : 1.4826 * MAD about the median. Simple, but a smooth gradient inflates
                  it badly, so the threshold ends up above every star.
    """
    med = float(np.median(img))
    if mode == "mad":
        sig = 1.4826 * float(np.median(np.abs(img - med)))
    else:
        sig = fn_noise1(img)
    return med, max(sig, 1e-6)


# ------------------------------------------------------------ candidate checks
def _four_dir_check(sm, x, y, bg, thr_local, limit):
    """Siril's "quality checks" in peaker(), reduced to what it actually decides.

    The C code walks each of the four directions to the half-maximum point, estimates
    a width s and an amplitude A from the derivatives there, and rejects the candidate if

        max(Ar, Ac) / min(Ar, Ac) > 2      left/right and up/down must roughly agree
        max(Ar, Ac) < locthreshold         and it must be bright enough

    That is what removes the 19 800 box maxima of a 16 MP frame down to about 1 200
    real candidates; the halo around a bright star fails the symmetry test.

    Returns (keep, s_est) where s_est is the half width at half maximum, used to bound
    the fitted FWHM later (crit 2 in reject_star).
    """
    h, w = sm.shape
    peak = float(sm[y, x])
    if peak <= bg:
        return False, 0.0
    half = bg + 0.5 * (peak - bg)
    widths, amps = [], []
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        i = 1
        while i <= limit:
            xx, yy = x + dx * i, y + dy * i
            if not (0 <= xx < w and 0 <= yy < h):
                break
            if sm[yy, xx] < half:
                break
            i += 1
        xx, yy = x + dx * i, y + dy * i
        edge = float(sm[yy, xx]) if (0 <= xx < w and 0 <= yy < h) else bg
        widths.append(float(i))
        amps.append((peak - edge) * i)
    ar, al, au, ad = amps[1], amps[0], amps[3], amps[2]
    sr, sl, su, sd = widths[1], widths[0], widths[3], widths[2]
    a_r, a_c = max(al, ar), max(au, ad)
    s_r, s_c = max(sl, sr), max(su, sd)
    if min(a_r, a_c) <= 1e-6 or min(s_r, s_c) <= 1e-6:
        return False, 0.0
    if a_r / a_c > 2.0 or s_r / s_c > 2.0:
        return False, 0.0
    if max(a_r, a_c) < thr_local * limit * 0.5:
        return False, 0.0
    return True, float(max(s_r, s_c))


# ------------------------------------------------------------------------- fit
def _fit_gaussian(sub, x0, y0, radius, sat=None):
    """Elliptical Gaussian: B + A exp(-0.5 ((u/sx)^2 + (v/sy)^2)), u,v rotated.

    Pixels at or above `sat` are excluded, as psf_fit() does with its saturation mask:
    a saturated core is a flat plateau, and fitting a Gaussian to a plateau lets the
    width run away (a bright star comes out with FWHM 21 px instead of 5).
    """
    h, w = sub.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx - x0
    yy = yy - y0
    r2 = xx ** 2 + yy ** 2
    sel = r2 <= (radius + 0.5) ** 2
    if sat is not None:
        sel &= sub < sat
    if sel.sum() < 10:
        return None
    zx, zy, zv = xx[sel], yy[sel], sub[sel]
    B0 = float(np.percentile(zv, 10))
    A0 = float(zv.max() - B0)
    if A0 <= 0:
        return None
    wgt = np.clip(zv - B0, 0, None)
    sxx = float((wgt * zx ** 2).sum() / max(wgt.sum(), 1e-9))
    syy = float((wgt * zy ** 2).sum() / max(wgt.sum(), 1e-9))
    sx0 = float(np.clip(np.sqrt(max(sxx, 0.09)), 0.5, radius))
    sy0 = float(np.clip(np.sqrt(max(syy, 0.09)), 0.5, radius))
    p0 = np.array([B0, A0, 0.0, 0.0, sx0, sy0, 0.0])

    def model(p):
        B, A, dx, dy, sx, sy, th = p
        sx = max(sx, 0.3)
        sy = max(sy, 0.3)
        c, s = np.cos(th), np.sin(th)
        u = (zx - dx) * c + (zy - dy) * s
        v = -(zx - dx) * s + (zy - dy) * c
        return B + A * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))

    # LM without bounds, as in psf_fit(). Bounded TRF is stopped by the box wall on a
    # bright star (sx hits the limit and FWHM comes out as 20 px), which is why the
    # first version reported a median FWHM of 23 px instead of Siril's 3.6.
    p0 = np.array([B0, max(A0, 1e-3), 0.0, 0.0,
                   min(max(sx0, 0.4), 2.0 * radius),
                   min(max(sy0, 0.4), 2.0 * radius), 0.0])
    try:
        r = least_squares(lambda p: model(p) - zv, p0, method="lm", max_nfev=100)
    except Exception:                    # noqa: BLE001
        return None
    B, A, dx, dy, sx, sy, th = r.x
    if not (np.isfinite(A) and A > 0):
        return None
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return None
    if max(abs(sx), abs(sy)) > 2.0 * radius or min(abs(sx), abs(sy)) < 0.3:
        return None
    rmse = float(np.sqrt(np.mean((model(r.x) - zv) ** 2)))
    fmaj = FWHM_PER_SIGMA * max(abs(sx), abs(sy))
    fmin = FWHM_PER_SIGMA * min(abs(sx), abs(sy))
    ang = float(np.degrees(th)) % 180.0
    if abs(sy) > abs(sx):                # keep the angle tied to the major axis
        ang = float(np.degrees(th) + 90.0) % 180.0
    return dict(B=float(B), A=float(A), x=float(x0 + dx), y=float(y0 + dy),
                fwhm_maj=float(fmaj), fwhm_min=float(fmin),
                ratio=float(fmaj / max(fmin, 1e-6)), angle=ang, rmse=rmse,
                r=float(min(fmaj, fmin) / max(fmaj, fmin, 1e-6)))



# ------------------------------------------------------------------ native backend
_HERE = os.path.dirname(os.path.abspath(__file__))


def native_exe():
    """Path to mmdetect.exe if it has been built, else None."""
    import glob
    cand = os.path.join(_HERE, "native", "mmdetect.exe")
    if os.path.isfile(cand):
        return cand
    hits = sorted(glob.glob(os.path.join(_HERE, "native", "mmdetect*", "mmdetect.exe")))
    return hits[0] if hits else None


def find_stars_native(path, ksigma=1.0, radius=5, roundness=0.5, max_r=1.0,
                      use_gpu=False, iters=30, exe=None, cfa=None):
    """Run the compiled detector and parse its output.

    The exe prints key=value lines and (optionally) a CSV; the CSV is read back so the
    results are identical in shape to the pure-Python path.
    """
    exe = exe or native_exe()
    if not exe:
        raise FileNotFoundError("mmdetect.exe not built (see native/build.bat)")
    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    tmp.close()
    try:
        return _run_native(exe, path, tmp.name, ksigma, radius, roundness, max_r,
                           iters, use_gpu, cfa)
    finally:
        try:
            os.unlink(tmp.name)          # leaked one file per call before: the exe path
        except OSError:                  # raised before we ever reached the unlink
            pass


def _run_native(exe, path, csv_path, ksigma, radius, roundness, max_r, iters,
                use_gpu, cfa):
    args = [exe, "--image", os.path.abspath(path), "--csv", csv_path,
            "--radius", str(int(radius)), "--sigma", str(float(ksigma)),
            "--roundness", str(float(roundness)), "--max-r", str(float(max_r)),
            "--iters", str(int(iters)), "--gpu" if use_gpu else "--cpu"]
    if cfa is True:
        args.append("--cfa-on")
    elif cfa is False:
        args.append("--cfa-off")
    # bytes, not text: the exe prints the path in the console codepage (GBK on a
    # Chinese Windows), and decoding that as UTF-8 raises before we ever parse it
    proc = subprocess.run(args, capture_output=True)
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    meta = {}
    for line in out.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            meta[k.strip()] = v.strip()
    if proc.returncode != 0:
        raise RuntimeError(err.strip() or f"{exe} exited {proc.returncode}")

    stars = []
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stars.append(dict(x=float(row["x"]), y=float(row["y"]),
                              A=float(row["A"]),
                              fwhm_maj=float(row["fwhm_maj"]),
                              fwhm_min=float(row["fwhm_min"]),
                              ratio=float(row["ratio"]),
                              angle=float(row["angle"]),
                              rmse=float(row["rmse"]),
                              r=1.0 / max(float(row["ratio"]), 1e-6),
                              s_est=0.0))
    m = dict(noise=float(meta.get("noise", 0) or 0),
             median=float(meta.get("median", 0) or 0),
             threshold=float(meta.get("threshold", 0) or 0),
             shape=(int(meta.get("shape", "0x0").split("x")[1]),
                    int(meta.get("shape", "0x0").split("x")[0])),
             candidates=int(meta.get("candidates", 0) or 0),
             cfa=meta.get("cfa") == "1",
             kind=meta.get("kind", "fits"),
             device=meta.get("device", "cpu"),
             backend="native",
             ms=dict(read=float(meta.get("ms_read", 0) or 0),
                     candidates=float(meta.get("ms_candidates", 0) or 0),
                     fit=float(meta.get("ms_fit", 0) or 0),
                     reject=float(meta.get("ms_reject", 0) or 0)))
    return stars, m


# ---------------------------------------------------------------------- driver
_POOL = {}


def _init_pool(img, sat=None):
    _POOL["img"] = img
    _POOL["sat"] = sat


def _fit_chunk(jobs):
    """Worker: fit a list of (x, y) in the shared frame."""
    img = _POOL["img"]
    sat = _POOL.get("sat")
    h, w = img.shape
    out = []
    for job in jobs:
        x, y, r, se = job
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        f = _fit_gaussian(img[y0:y1, x0:x1], x - x0, y - y0, r, sat)
        if f is not None:
            f["x"] += x0                 # the fit returns patch-local coordinates
            f["y"] += y0
            f["s_est"] = se
            out.append(f)
    return out


def _fit_chunk_inline(img, jobs, sat=None):
    """Same as _fit_chunk but without the process-pool indirection."""
    h, w = img.shape
    out = []
    for job in jobs:
        x, y, r, se = job
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        f = _fit_gaussian(img[y0:y1, x0:x1], x - x0, y - y0, r, sat)
        if f is not None:
            f["x"] += x0
            f["y"] += y0
            f["s_est"] = se
            out.append(f)
    return out


def find_stars(img, ksigma=1.0, radius=5, roundness=0.5, max_r=1.0,
               rmse_max=0.2, max_stars=0, max_candidates=200000, premask=None,
               min_a=0.0, max_a=0.0, min_sep=None, n_jobs=1, box="fixed",
               flatten=False, flatten_sigma=None, noise_mode="fn1",
               cfa=None, header=None, backend="python", use_gpu=False, path=None):
    """Detect sources. Returns (list of dicts, meta), strongest amplitude first.

    cfa: optional 2x2 green mask; if None it is taken from `header` when given.
    backend="native" runs native/mmdetect.exe instead and ignores the rest of the
    numeric arguments (they are forwarded).
    """
    if backend == "native" and path:
        return find_stars_native(path, ksigma, radius, roundness, max_r,
                                 use_gpu=use_gpu)
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2) if img.shape[2] >= 3 else img[..., 0]

    gmask = cfa if cfa is not None else cfa_from_header(header or {})
    interpolated = False
    if gmask is not None:
        img = interpolate_nongreen(img, gmask)
        interpolated = True

    if flatten:
        sg = flatten_sigma if flatten_sigma else max(min(img.shape) / 40.0, 8.0)
        img = img - cv2.GaussianBlur(img, (0, 0), sg)

    med, sig = _noise(img, noise_mode)
    sm = cv2.GaussianBlur(img, (0, 0), KERNEL_SIGMA)
    thr = med + 5.0 * ksigma * sig

    # Candidates are the maximum of the whole (2r+1)^2 box, not of a 3x3: the C loop
    # rejects a pixel if ANY neighbour in the fitting box is brighter, which is a much
    # stronger suppression (20016 candidates instead of 38823 on a real 16 MP frame).
    k = 2 * radius + 1
    mx = cv2.dilate(sm, np.ones((k, k), np.uint8))
    ys, xs = np.where((sm >= thr) & (sm >= mx))
    h, w = img.shape
    edge = radius + 1
    inside = (xs >= edge) & (xs < w - edge) & (ys >= edge) & (ys < h - edge)
    xs, ys = xs[inside], ys[inside]
    if premask is not None:
        ok = ~premask[ys, xs]
        xs, ys = xs[ok], ys[ok]
    order = np.argsort(-sm[ys, xs])[:max_candidates]
    xs, ys = xs[order], ys[order]

    # candidate-level quality checks, as in peaker() before any PSF is fitted
    locthreshold = 5.0 * ksigma * sig
    # saturation level: SAT_THRESHOLD of the dynamic range above the background
    sat_level = med + 0.7 * (float(np.nanmax(img)) - med)
    checked = [_four_dir_check(sm, int(x), int(y), med, locthreshold, radius)
               for x, y in zip(xs, ys)]
    s_est = np.array([c[1] for c in checked], dtype=np.float32)
    good = np.array([c[0] for c in checked], dtype=bool)
    xs, ys, s_est = xs[good], ys[good], s_est[good]

    # Fitting box. "fixed" uses `radius` exactly as the Findstar dialog's radius field.
    # "auto" reproduces peaker()'s adaptive R = ceil(3.7169 * s_est). On a real frame
    # fixed keeps every Siril star plus ~500 fainter ones; auto loses ~40 % of the faint
    # half because the derivative-based width estimate is only approximate here.
    if box == "auto":
        S_FACTOR = np.sqrt(-2.0 * np.log(0.001))
        r_use = np.clip(np.ceil(S_FACTOR * np.maximum(s_est, 1e-3)).astype(int),
                        radius, 200)
    else:
        r_use = np.full(len(xs), int(radius))
    jobs = [(int(x), int(y), int(r), float(se))
            for x, y, r, se in zip(xs, ys, r_use, s_est)]
    if jobs == []:
        fits = []
    elif n_jobs > 1 and len(jobs) > 200:
        from concurrent.futures import ProcessPoolExecutor
        step = int(np.ceil(len(jobs) / (n_jobs * 4)))
        chunks = [jobs[i:i + step] for i in range(0, len(jobs), step)]
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_pool,
                                 initargs=(img, sat_level)) as ex:
            fits = [f for part in ex.map(_fit_chunk, chunks) for f in part]
    else:
        fits = _fit_chunk_inline(img, jobs, sat_level)

    out = []
    taken = []
    sep2 = float(min_sep if min_sep is not None else max(2.0, radius * 0.6)) ** 2
    for f in fits:
        if not (roundness <= f["r"] <= max_r):
            continue
        if min_a and f["A"] < min_a * sig:
            continue
        if max_a and f["A"] > max_a * sig:
            continue
        # crit 2: a fitted FWHM far beyond the width seen at candidate time means the fit
        # ran away (usually on a halo); the tolerance loosens with the guessed width
        se = float(f.get("s_est") or 0.0)
        if se > 0:
            lim = se * FWHM_PER_SIGMA * (1.0 + 0.5 * np.log(max(se, 1e-3) / KERNEL_SIGMA))
            if f["fwhm_maj"] > lim:
                continue
        # crit 3: rmse against the amplitude, saturated sources exempt
        if (f["rmse"] * ksigma / max(f["A"], 1e-9) > rmse_max) and not (
                f["A"] > 0.7 * (float(np.nanmax(img)) - med)):
            continue
        if any((f["x"] - tx) ** 2 + (f["y"] - ty) ** 2 < sep2 for tx, ty in taken):
            continue
        taken.append((f["x"], f["y"]))
        out.append(f)
    out.sort(key=lambda d: -d["A"])
    if max_stars:
        out = out[:max_stars]
    return out, dict(noise=sig, median=med, threshold=thr, shape=img.shape,
                     candidates=len(jobs), cfa=interpolated,
                     noise_mode=noise_mode, flatten=flatten)


def load_frame(path):
    """FITS via the local reader, anything else via imdecode (non-ASCII safe)."""
    try:
        a, hdr = M.read_fits(path)
        return a, hdr
    except Exception:                    # noqa: BLE001
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
        if img is None:
            raise
        return img.astype(np.float32), {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Python port of Siril's star finder")
    ap.add_argument("image")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--roundness", type=float, default=0.5)
    ap.add_argument("--max-r", type=float, default=1.0)
    ap.add_argument("--flatten", action="store_true",
                    help="subtract a large-scale background (not in the C original)")
    ap.add_argument("--noise-mode", choices=("fn1", "mad"), default="fn1")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--backend", choices=("python", "native"), default="native")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--box", choices=("fixed", "auto"), default="fixed",
                    help="fitting box: fixed = radius, auto = Siril's adaptive R")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--csv", default=None, help="write the star table")
    a = ap.parse_args(argv)
    if a.backend == "native":
        stars, meta = find_stars_native(a.image, a.sigma, a.radius, a.roundness,
                                        a.max_r, use_gpu=a.gpu, exe=a.exe)
        print("%s  shape=%s  cfa=%s  noise=%.2f  threshold=%.1f  candidates=%d  "
              "device=%s" % (a.image, meta["shape"], meta["cfa"], meta["noise"],
                             meta["threshold"], meta["candidates"], meta["device"]))
        print("%d 星点   (%.0f ms)" % (len(stars), sum(meta["ms"].values())))
    else:
        img, hdr = load_frame(a.image)
        stars, meta = find_stars(img, a.sigma, a.radius, a.roundness, a.max_r,
                                 flatten=a.flatten, noise_mode=a.noise_mode,
                                 header=hdr, n_jobs=a.jobs, box=a.box)
        print("%s  shape=%s  cfa=%s  noise=%.2f  threshold=%.1f  candidates=%d"
              % (a.image, meta["shape"], meta["cfa"], meta["noise"],
                 meta["threshold"], meta["candidates"]))
        print("%d 星点" % len(stars))
    print("%s  shape=%s  cfa=%s  noise=%.2f  threshold=%.1f  candidates=%d"
          % (a.image, meta["shape"], meta["cfa"], meta["noise"],
             meta["threshold"], meta["candidates"]))
    print("%d 星点" % len(stars))
    if a.csv:
        import csv as _csv
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            wtr = _csv.writer(fh)
            wtr.writerow(["x", "y", "A", "fwhm_maj", "fwhm_min", "ratio",
                          "angle", "rmse", "peak_snr"])
            for st in stars:
                wtr.writerow([f"{st['x']:.2f}", f"{st['y']:.2f}", f"{st['A']:.1f}",
                              f"{st['fwhm_maj']:.3f}", f"{st['fwhm_min']:.3f}",
                              f"{st['ratio']:.3f}", f"{st['angle']:.1f}",
                              f"{st['rmse']:.2f}",
                              f"{st['A']/max(meta['noise'],1e-6):.1f}"])
        print("csv ->", a.csv)
    if stars:
        print("FWHM 中位 %.2f px   ratio 中位 %.2f"
              % (float(np.median([s["fwhm_maj"] for s in stars])),
                 float(np.median([s["ratio"] for s in stars]))))
    print("%-8s %-7s %-7s %-8s %-8s %-7s %-7s"
          % ("ratio", "maj", "min", "x", "y", "angle", "A/noise"))
    for s in stars[:a.limit]:
        print("%-8.2f %-7.2f %-7.2f %-8.1f %-8.1f %-7.1f %-7.1f"
              % (s["ratio"], s["fwhm_maj"], s["fwhm_min"], s["x"], s["y"],
                 s["angle"], s["A"] / max(meta["noise"], 1e-6)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
