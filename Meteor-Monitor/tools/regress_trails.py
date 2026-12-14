#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
regress_trails.py — does the trail detector still find what it should, and only that?

Ground truth lives in trail_truth.json next to this file. Every trail in it was read by
eye; the images are not in the repository (see the "_about" block in the JSON).

    python tools/regress_trails.py                      # everything in the JSON
    python tools/regress_trails.py --preset faint       # one preset
    python tools/regress_trails.py --preset std --min-len 160
    python tools/regress_trails.py --param sigma=1.6 --param max_gap=6
    python tools/regress_trails.py --truth path/to/other_truth.json --param x=1

Output is a table, one row per file, then per-set totals. A trail counts as found when
matched candidates (perpendicular error <= tol_px, angle <= 8 deg) cover >= 30% of its
length; "cover" is the union span fraction along the trail. Three kinds of trail are
reported but not gated, each labelled in the table:

  FIXED       a line in the same place in every frame (dust on the window)
  OPTIONAL    a real feature a meteor detector may miss (a curving aircraft band)
  FAINT-ONLY  a dim trail the standard preset is not required to find; the faint
              preset must find it

A crash is reported as a crash and never as an empty result, because an empty result
looks exactly like "nothing there".

Exit status: 1 if any gated positive-set trail is missed, the standard preset returns a
candidate on any negative-set file, anything crashes, or --sequence finds a sequence
set whose static / ray / kept counts differ from the truth. The faint preset reports the
negative set without gating it (see "_lights_note" in the truth file). Use --no-fail to
run it as a report only.

    python tools/regress_trails.py --sequence         # only the sequence sets
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import meteor_scan as M                      # noqa: E402

DEFAULT_TRUTH = os.path.join(HERE, "trail_truth.json")


# --------------------------------------------------------------------- presets
# The same Params the plugin's Plugin.params() builds, so a change here and a change
# there cannot drift apart. Keep the two in sync.
def preset(name: str, min_len: int, **over) -> M.Params:
    kw = dict(dataclasses.asdict(M.Params.faint(sag_max=0.03, snr_min=20.0))) if name == "faint" \
        else dict(dataclasses.asdict(M.Params(sigma=3.0, cont_min=0.90, snr_min=45.0, sag_max=0.03)))
    kw.update(over)
    return M.Params(**kw)


# ------------------------------------------------------------------ geometry
def _line_proj(px, py, ax, ay, bx, by):
    """Perpendicular distance to infinite line AB, and normalized parameter t along AB."""
    dx, dy = bx - ax, by - ay
    L = float(np.hypot(dx, dy))
    if L < 1e-6:
        return float(np.hypot(px - ax, py - ay)), 0.0
    ux, uy = dx / L, dy / L
    rx, ry = px - ax, py - ay
    t = (rx * ux + ry * uy) / L
    perp = abs(rx * (-uy) + ry * ux)
    return float(perp), float(t)


def _cand_on_segment(c: dict, seg: list, tol: float, ang_tol: float = 8.0) -> tuple[bool, float, float]:
    """Check if candidate c lies along segment `seg` and overlaps it.

    Returns (matched, lo, hi) where [lo, hi] is the clamped overlap interval in [0, 1].
    A candidate matches when both endpoints are within `tol` perpendicular to the
    infinite line through `seg`, its direction is within `ang_tol` degrees, and its
    along-track projection overlaps [0, 1] by at least 20% of the segment (or 80 px).
    """
    (ax, ay), (bx, by) = seg
    dx, dy = bx - ax, by - ay
    L = float(np.hypot(dx, dy))
    cdx, cdy = c["x2"] - c["x1"], c["y2"] - c["y1"]
    cL = float(np.hypot(cdx, cdy))
    if L < 1e-6 or cL < 1e-6:
        return False, 0.0, 0.0
    cosang = abs((dx * cdx + dy * cdy) / (L * cL))
    if cosang < np.cos(np.deg2rad(ang_tol)):
        return False, 0.0, 0.0
    p1, t1 = _line_proj(c["x1"], c["y1"], ax, ay, bx, by)
    p2, t2 = _line_proj(c["x2"], c["y2"], ax, ay, bx, by)
    if max(p1, p2) > tol:
        return False, 0.0, 0.0
    lo_raw, hi_raw = min(t1, t2), max(t1, t2)
    lo, hi = max(0.0, lo_raw), min(1.0, hi_raw)
    ov_px = max(0.0, hi - lo) * L
    # reject candidates that barely touch or extend wildly past the trail
    if ov_px < min(80.0, 0.25 * L):
        return False, 0.0, 0.0
    overhang_px = (max(0.0, -lo_raw) + max(0.0, hi_raw - 1.0)) * L
    if overhang_px > max(120.0, 0.5 * L):
        return False, 0.0, 0.0
    return True, lo, hi


def match(cands: list[dict], trail: list, tol: float) -> dict:
    """Which candidates lie on this trail, and what fraction of it do they cover."""
    (ax, ay), (bx, by) = trail
    L = float(np.hypot(bx - ax, by - ay))
    hits, spans = [], []
    for c in cands:
        ok, lo, hi = _cand_on_segment(c, trail, tol)
        if not ok:
            continue
        hits.append(c)
        spans.append((lo, hi))
    # union length of the matched spans, as a fraction in [0, 1] of the trail
    covered = reach = 0.0
    for lo, hi in sorted(spans):
        lo2, hi2 = max(lo, reach), hi
        if hi2 > lo2:
            covered += hi2 - lo2
            reach = hi2
    return dict(n=len(hits), found=covered >= 0.30, cover=covered, L=L,
                best=max(hits, key=lambda c: c["length"]) if hits else None)


def on_fixed(c: dict, fixed: list, tol: float) -> bool:
    """Is this candidate one of the known fixed sensor patterns of its file?"""
    for seg in fixed:
        ok, _, _ = _cand_on_segment(c, seg, tol)
        if ok:
            return True
    return False


# ---------------------------------------------------------------------- run
def run_file(path: str, min_len: float, p: M.Params) -> tuple[list[dict] | None, str | None]:
    try:
        r = M.scan_frame(path, min_len, p)
        return r["candidates"], None
    except Exception:                       # noqa: BLE001 - a crash must be visible
        return None, traceback.format_exc(limit=3).strip().splitlines()[-1]


# ------------------------------------------------------------------ sequence
def run_sequence(folder: str, pattern: str, min_len: float, p: M.Params, keep_all: bool):
    """Scan a set as a time series and run filter_sequence() over it.

    keep_all=True keeps every residual (a nightscape set is a dozen files). Otherwise
    only the neighbours of frames with candidates are loaded afterwards, which is what
    the 600 lights need: all of them would be ~1.5 GB.
    """
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        return None
    cands, nrs = {}, {}
    for i, f in enumerate(files):
        prep = M.prepare_frame(f, p)
        cands[i] = M.scan_frame(f, min_len, p, prep=prep)["candidates"]
        if keep_all:
            nrs[i] = prep["nr"]
    if not keep_all:
        for j in {j for i, cl in cands.items() if cl for j in (i - 1, i + 1)
                  if 0 <= j < len(files)}:
            try:
                nrs[j] = M.prepare_frame(files[j], p)["nr"]
            except Exception:                 # noqa: BLE001
                pass
    M.filter_sequence(cands, lambda i: nrs.get(i), p)
    return dict(files=files, cands=cands)


def sequence_report(name: str, res: dict, spec: dict, pname: str = "faint") -> tuple[str, bool]:
    n_st = sum(1 for cl in res["cands"].values() for c in cl if c.get("seq") == "static")
    n_ray = sum(1 for cl in res["cands"].values() for c in cl if c.get("seq") == "ray")
    kept = [(i, c) for i, cl in res["cands"].items() for c in cl if not c.get("seq")]
    total = sum(len(cl) for cl in res["cands"].values())
    per = spec.get("expect_by_preset", {}).get(pname)
    want = ((per["expect_static"], per["expect_ray"], per["expect_kept"]) if per
            else (spec.get("expect_static"), spec.get("expect_ray"), spec.get("expect_kept")))
    ok = (n_st, n_ray, len(kept)) == want
    line = (f"  [{name}] {len(res['files'])} files: {total} candidates -> "
            f"static {n_st}, ray {n_ray}, kept {len(kept)}"
            f" (want {want[0]} / {want[1]} / {want[2]})")
    for i, c in kept:
        line += (f"\n        KEPT {os.path.basename(res['files'][i]):<16} len {c['length_px']:.0f} "
                 f"med {c['med']:.1f}s ({c['x1']},{c['y1']})->({c['x2']},{c['y2']})")
    for i, cl in res["cands"].items():
        for c in cl:
            if c.get("seq") == "ray":
                line += (f"\n        RAY  {os.path.basename(res['files'][i]):<16} len {c['length_px']:.0f} "
                         f"med {c['med']:.1f}s -> {c['seq_at']:.1f}s on a neighbour")
    return line, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", default=DEFAULT_TRUTH)
    ap.add_argument("--preset", choices=("std", "faint", "both"), default="both")
    ap.add_argument("--min-len", type=int, default=None,
                    help="shortest trail in px; default = the plugin's slider default (160)")
    ap.add_argument("--param", action="append", default=[],
                    help="override one Params field, e.g. --param sigma=1.6 (repeatable)")
    ap.add_argument("--sets", default=None, help="comma list of set names to run; default all")
    ap.add_argument("--sequence", action="store_true",
                    help="run the sequence_sets through filter_sequence() and gate the counts")
    ap.add_argument("--no-fail", action="store_true", help="always exit 0")
    ap.add_argument("--quiet", action="store_true", help="only print totals and problems")
    args = ap.parse_args(argv)

    truth = json.load(open(args.truth, encoding="utf-8"))
    tol = float(truth.get("tol_px", 30))
    trails = truth["trails"]

    if args.sequence:
        failed = False
        seq_sets = truth.get("sequence_sets", {})
        seq_min_len = args.min_len if args.min_len is not None else 320
        for pname in (("std", "faint") if args.preset == "both" else (args.preset,)):
            p = preset(pname, seq_min_len)
            print(f"\n=== sequence filter, preset {pname}, min_len {seq_min_len} ===")
            for sname, spec in seq_sets.items():
                if not os.path.isdir(spec["path"]):
                    print(f"  [{sname}] no folder at {spec['path']!r} - skipped")
                    continue
                res = run_sequence(spec["path"], spec["pattern"], seq_min_len, p, keep_all=True)
                if res is None:
                    print(f"  [{sname}] no files matched {spec['pattern']!r} - skipped")
                    continue
                line, ok = sequence_report(sname, res, spec, pname)
                print(line)
                failed |= not ok
        # the real satellite trail in the lights must survive the filter unmarked
        lights = truth["sets"].get("lights")
        if lights and os.path.isdir(lights["path"]):
            light_min_len = args.min_len if args.min_len is not None else 160
            p = preset("faint", light_min_len)
            res = run_sequence(lights["path"], lights["pattern"], light_min_len, p, keep_all=False)
            if res is None:
                print("\n  [lights] no files - skipped")
            else:
                marked = [(i, c) for i, cl in res["cands"].items() for c in cl if c.get("seq")]
                n = sum(len(cl) for cl in res["cands"].values())
                print(f"\n  [lights] {len(res['files'])} files, faint: {n} candidate(s), "
                      f"{len(marked)} marked by the sequence filter (want 0: 0263 is a "
                      f"single-frame satellite trail)")
                for i, c in marked:
                    print(f"        MARKED {os.path.basename(res['files'][i])} {c.get('seq')} - regression")
                failed |= bool(marked)
        if failed and not args.no_fail:
            print("\nFAIL")
            return 1
        print("\nOK" if not failed else "\n(report only)")
        return 0

    # fixed patterns: lines that are in every frame at the same place (dust on the
    # window). The detector finds them, correctly; they are neither hits nor false
    # positives, so they are taken out before either is counted.
    fixed = {}
    for fp in truth.get("fixed_patterns", []):
        for f in fp["files"]:
            fixed.setdefault(f, []).extend(fp["segments"])
    # optional trails: real features a meteor detector is allowed to miss (an
    # aircraft band that really curves). Reported, never part of the pass/fail.
    optional = truth.get("optional", {})
    # dim trails only the faint preset is required to find. Gated for "faint",
    # reported as FAINT-ONLY for "std".
    faint_only = truth.get("faint_only", {})
    over = {}
    for kv in args.param:
        k, v = kv.split("=", 1)
        try:
            over[k] = int(v)
        except ValueError:
            try:
                over[k] = float(v)
            except ValueError:
                over[k] = None if v.lower() in ("none", "null") else v
    min_len = args.min_len if args.min_len is not None else 160
    names = [s for s in ("pic_starfalls", "lights", "jpeg") if truth["sets"].get(s)]
    if args.sets:
        names = [s for s in args.sets.split(",") if s]
    presets = ("std", "faint") if args.preset == "both" else (args.preset,)

    failed = False
    for pname in presets:
        p = preset(pname, min_len, **over)
        if not args.quiet:
            print(f"\n=== preset {pname}, min_len {min_len}" + (f", overrides {over}" if over else "") + " ===")
        for sname in names:
            spec = truth["sets"][sname]
            folder = spec.get("path")
            files = sorted(glob.glob(os.path.join(folder, spec["pattern"]))) if folder and os.path.isdir(folder) else []
            if spec.get("limit"):
                files = files[:spec["limit"]]
            kind = spec["kind"]
            if not files:
                print(f"  [{sname}] no files at {folder!r} - skipped")
                continue
            trails_now = trails
            n_tr = n_found = 0
            n_opt = n_opt_found = 0
            n_fo = n_fo_found = 0
            fp = n_fixed = crash = 0
            t0 = time.time()
            rows = []
            for f in files:
                base = os.path.basename(f)
                cands, err = run_file(f, min_len, p)
                if err is not None:
                    crash += 1
                    rows.append(f"    {base:<24} CRASH: {err}")
                    continue
                exp = trails_now.get(base, [])
                opt = set(optional.get(base, []))
                # known fixed patterns go first: not a hit, not a false positive
                keep, hit_fix = [], []
                for c in cands:
                    (hit_fix if on_fixed(c, fixed.get(base, []), tol) else keep).append(c)
                n_fixed += len(hit_fix)
                cands = keep
                marks = []
                fo = set(faint_only.get(base, []))
                for ti, tr in enumerate(exp):
                    m = match(cands, tr, tol)
                    is_opt = ti in opt
                    is_fo = pname == "std" and ti in fo and not is_opt
                    if is_opt:
                        n_opt += 1
                        n_opt_found += m["found"]
                    elif is_fo:
                        n_fo += 1
                        n_fo_found += m["found"]
                    else:
                        n_tr += 1
                        n_found += m["found"]
                    b = m["best"]
                    tag = "OPTIONAL-" if is_opt else ("FAINT-ONLY-" if is_fo else "")
                    marks.append(tag + ("FOUND  " if m["found"] else "MISSED ") + f"{m['cover']:4.0%} cover"
                                 + (f" (len {b['length_px']:.0f}, med {b['med']:.1f}s, w {b['width']:.1f})" if b else ""))
                fp += max(0, len(cands) - sum(match(cands, tr, tol)["n"] for tr in exp))
                if kind == "positive":
                    head = f"    {base:<24} {len(cands)} cand" + (f" + {len(hit_fix)} fixed" if hit_fix else "")
                    if not exp:
                        head += "  (no truth for this file: every candidate counts as other)"
                    rows.append(head)
                    rows += [f"        {mk}" for mk in marks]
                    # list candidates that are on no trail
                    for c in cands:
                        if not any(match([c], tr, tol)["n"] for tr in exp):
                            rows.append(f"        OTHER  len {c['length_px']:.0f} med {c['med']:.1f}s w {c['width']:.1f} "
                                        f"({c['x1']},{c['y1']})->({c['x2']},{c['y2']})")
                elif cands:
                    tag = "FP  " if kind == "negative" else "CAND"
                    suffix = " (should be 0)" if kind == "negative" else ""
                    rows.append(f"    {base:<24} {len(cands)} cand{suffix}")
                    for c in cands:
                        rows.append(f"        {tag}   len {c['length_px']:.0f} med {c['med']:.1f}s w {c['width']:.1f} "
                                    f"({c['x1']},{c['y1']})->({c['x2']},{c['y2']})")
            if not args.quiet or crash or (kind == "negative" and fp) or (kind == "positive" and n_found < n_tr):
                print(f"  [{sname}] {kind}")
                for r in rows:
                    print(r)
            dt = time.time() - t0
            line = f"  [{sname}] {len(files)} files, {dt:.1f}s: "
            if kind == "positive":
                line += (f"trails found {n_found}/{n_tr}, other candidates {fp}, "
                         f"fixed patterns {n_fixed}")
                if n_fo:
                    line += f", faint-only found {n_fo_found}/{n_fo} (not gated for std)"
                if n_opt:
                    line += f", optional found {n_opt_found}/{n_opt} (not gated)"
                line += f", crashes {crash}"
                failed |= (n_found < n_tr) or crash > 0
            elif kind == "negative":
                # The night the lights come from holds a real satellite trail that the
                # faint preset is right to find, so only the standard preset gates here.
                gate = pname != "faint"
                line += f"candidates {fp} (want 0{'' if gate else ', reported only for faint'}), crashes {crash}"
                failed |= (gate and fp > 0) or crash > 0
            else:
                line += f"candidates {fp} (informational, not gated), crashes {crash}"
                failed |= crash > 0
            print(line)
    if failed and not args.no_fail:
        print("\nFAIL")
        return 1
    print("\nOK" if not failed else "\n(report only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
