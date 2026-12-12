#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
gui.py — browser front-end for meteor_scan.py.

Why a browser and not Qt/Tk: the residual map depends only on the binning and the
background model, so it is computed once per frame and the four detection knobs are
re-evaluated in ~30 ms. All the UI has to do is move sliders and re-render one image.
A desktop toolkit buys nothing here and costs a dependency.

    python gui.py --target X:/data/lights --port 8765

Only listens on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import cv2

import meteor_scan as M

STATE = dict(files=[], params=M.Params(), cache=OrderedDict(), batch=None, batch_lock=threading.Lock())
HITS: list = []


# ---------------------------------------------------------------------------- rendering

def _stretch(img, lo_pct=20, hi_pct=99.9, gain=6.0):
    """Percentile + asinh stretch for a raw frame (used only for crops)."""
    lo, hi = np.percentile(img, [lo_pct, hi_pct])
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, None)
    x = np.arcsinh(x * gain) / np.arcsinh(gain)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def _show(z, top=60.0):
    """Display a sigma-normalised residual: background -> black, sources log-scaled.

    Showing the raw frame is useless behind heavy vignetting - the gradient eats the
    whole dynamic range. The residual is already background-free, so this is both a
    flatter and a more honest view for spotting trails.
    """
    v = np.clip(z, 0, None)
    g = np.log1p(v / 2.0) / np.log1p(top / 2.0)
    return (np.clip(g, 0, 1) * 255).astype(np.uint8)


def _jpeg(bgr, quality=78):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def residual_for(idx: int) -> np.ndarray:
    """Residual depends only on bin/block/smooth, so cache it across slider moves."""
    cache = STATE["cache"]
    if idx in cache:
        cache.move_to_end(idx)
        return cache[idx]
    path = STATE["files"][idx]
    b, _ = M.load_binned(path, STATE["params"].binning)
    nr, sig = M.residual(b, STATE["params"])
    item = (nr, sig, b.shape)
    cache[idx] = item
    while len(cache) > 6:
        cache.popitem(last=False)
    return item


def frame_view(idx: int, q: dict):
    p = STATE["params"]
    p.sigma = float(q.get("sigma", p.sigma))
    p.med_min = float(q.get("med", p.med_min))
    p.cont_min = float(q.get("cont", p.cont_min))
    min_len_px = float(q.get("minlen", 320))

    nr, sig, shape = residual_for(idx)
    t0 = time.time()
    min_len = max(int(round(min_len_px / p.binning)), 8)
    cands = M.detect_lines(nr, min_len, p)
    for c in cands:
        c["length_px"] = c["length"] * p.binning
        for k in ("x1", "y1", "x2", "y2"):
            c[k] *= p.binning
    ms = (time.time() - t0) * 1000

    H, W = shape
    disp_w = 1180
    scale = disp_w / W
    g = _show(nr)
    g = cv2.resize(g, (disp_w, int(H * scale)), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    s = scale * p.binning
    for c in cands:
        cv2.line(img, (int(c["x1"] * s), int(c["y1"] * s)),
                 (int(c["x2"] * s), int(c["y2"] * s)), (0, 0, 255), 1, cv2.LINE_AA)
    return dict(index=idx, n=len(STATE["files"]), name=os.path.basename(STATE["files"][idx]),
                img=_jpeg(img), ms=round(ms, 1), sigma_adu=round(sig, 1),
                cands=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()}
                       for c in cands],
                scale=s)


# ------------------------------------------------------------------------------- batch

def run_batch(q: dict):
    # snapshot: the user may keep dragging sliders while the batch runs
    p = replace(STATE["params"])
    p.sigma = float(q.get("sigma", p.sigma))
    p.med_min = float(q.get("med", p.med_min))
    p.cont_min = float(q.get("cont", p.cont_min))
    min_len_px = float(q.get("minlen", 320))
    job = dict(total=len(STATE["files"]), done=0, hits=[], running=True, t0=time.time())
    STATE["batch"] = job

    def work():
        files = STATE["files"]
        for i, f in enumerate(files):
            try:
                r = M.scan_frame(f, min_len_px, p)
                if r["candidates"]:
                    job["hits"].append(dict(i=i, name=os.path.basename(f),
                                            n=len(r["candidates"]),
                                            longest=max(c["length_px"] for c in r["candidates"])))
            except Exception as e:  # noqa: BLE001 - keep scanning the rest
                job["hits"].append(dict(i=i, name=os.path.basename(f), n=-1, longest=0, err=str(e)))
            job["done"] = i + 1
        job["running"] = False
        job["secs"] = round(time.time() - job["t0"], 1)

    threading.Thread(target=work, daemon=True).start()
    return job


# ------------------------------------------------------------------------------ server

PAGE = """<!doctype html>
<meta charset=utf-8><title>meteor_scan</title>
<style>
:root{--bg:#0f1115;--fg:#dfe3ea;--dim:#8b93a3;--line:#232833;--acc:#e0432f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 -apple-system,'Segoe UI',system-ui,sans-serif}
.wrap{display:flex;height:100vh}
aside{width:270px;flex:0 0 270px;border-right:1px solid var(--line);padding:14px;overflow:auto}
main{flex:1;padding:14px;overflow:auto}
h1{font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:var(--dim);margin:0 0 14px}
label{display:block;margin:10px 0 2px;color:var(--dim);font-size:11px;letter-spacing:.05em}
input[type=range]{width:100%;accent-color:var(--acc)}
.val{float:right;color:var(--fg);font-variant-numeric:tabular-nums}
button{background:#1b1f27;color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:5px 9px;cursor:pointer;font:inherit}
button:hover{border-color:#3a4150}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff}
.row{display:flex;gap:6px;margin-top:10px}
#img{width:100%;border:1px solid var(--line);border-radius:3px;display:block}
#meta{color:var(--dim);margin:8px 0 4px;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;margin-top:10px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:3px 8px;border-bottom:1px solid var(--line);font-weight:400}
th{color:var(--dim);font-size:11px;letter-spacing:.05em}
tbody tr{cursor:pointer}
tbody tr:hover{background:#171b23}
.hit{color:#ff7a5c}
#crop{margin-top:12px;max-width:520px;border:1px solid var(--line);display:none}
.note{color:var(--dim);font-size:11px;margin-top:14px;line-height:1.6}
.bar{height:3px;background:var(--line);margin-top:6px;border-radius:2px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--acc);width:0}
</style>
<div class=wrap>
<aside>
  <h1>meteor scan</h1>
  <label>最短长度 <span class=val id=v_minlen>320</span> px</label>
  <input type=range id=minlen min=80 max=1200 step=10 value=320>
  <label>像素阈值 <span class=val id=v_sigma>3.5</span> σ</label>
  <input type=range id=sigma min=2.5 max=6 step=0.1 value=3.5>
  <label>沿线中位 SNR <span class=val id=v_med>3.5</span> σ</label>
  <input type=range id=med min=2 max=12 step=0.1 value=3.5>
  <label>沿线连续性 <span class=val id=v_cont>0.70</span></label>
  <input type=range id=cont min=0.3 max=1 step=0.01 value=0.7>
  <div class=row>
    <button id=prev>← 上一帧</button>
    <button id=next>下一帧 →</button>
  </div>
  <div class=row><button class=pri id=run style="flex:1">跑全部（当前参数）</button></div>
  <div class=bar><i id=prog></i></div>
  <div id=progtxt class=note></div>
  <div class=note>
    快捷键：← → 翻帧，Enter 重算。<br>
    红线=候选。点表格某行看原始分辨率裁剪。
  </div>
</aside>
<main>
  <div id=meta>loading…</div>
  <img id=img alt="">
  <table><thead><tr><th>#</th><th>长度 px</th><th>角度°</th><th>中位 σ</th><th>P10 σ</th><th>连续性</th><th>CV</th></tr></thead><tbody id=tb></tbody></table>
  <img id=crop alt="">
</main>
</div>
<script>
const $ = s => document.querySelector(s);
let idx = 0, n = 1, scale = 1, cands = [], timer = null;
const P = () => `minlen=${$('#minlen').value}&sigma=${$('#sigma').value}&med=${$('#med').value}&cont=${$('#cont').value}`;
for (const id of ['minlen','sigma','med','cont']) {
  $('#'+id).addEventListener('input', e => {
    $('#v_'+id).textContent = id==='cont' ? (+e.target.value).toFixed(2) : (+e.target.value).toFixed(id==='minlen'?0:1);
    clearTimeout(timer); timer = setTimeout(() => load(), 220);
  });
}
$('#prev').onclick = () => { if (idx>0){ idx--; load(); } };
$('#next').onclick = () => { if (idx<n-1){ idx++; load(); } };
document.onkeydown = e => {
  if (e.key==='ArrowLeft') $('#prev').click();
  if (e.key==='ArrowRight') $('#next').click();
  if (e.key==='Enter') load();
};
$('#run').onclick = async () => {
  $('#progtxt').textContent = '启动…';
  await fetch('/api/batch?'+P());
  poll();
};
async function poll(){
  const r = await (await fetch('/api/batch_progress')).json();
  if (!r.running && r.done===0){ setTimeout(poll,600); return; }
  $('#prog').style.width = (100*r.done/Math.max(r.total,1))+'%';
  $('#progtxt').textContent = `${r.done}/${r.total}  ${r.hits.length} 帧有候选`+(r.secs?`  ${r.secs}s`:'');
  if (r.running) setTimeout(poll, 500);
}
async function load(){
  const j = await (await fetch(`/api/frame?i=${idx}&`+P())).json();
  n = j.n; scale = j.scale; cands = j.cands;
  $('#img').src = j.img;
  $('#meta').innerHTML = `<b>#${j.index+1}</b> / ${j.n} &nbsp; ${j.name} &nbsp; 噪声 ${j.sigma_adu} ADU &nbsp; ${j.ms} ms &nbsp; <span class="${j.cands.length?'hit':''}">${j.cands.length} 个候选</span>`;
  $('#tb').innerHTML = cands.map((c,i)=>`<tr data-i="${i}"><td>${i+1}</td><td>${c.length_px.toFixed(0)}</td>
    <td>${(Math.atan2(c.y2-c.y1,c.x2-c.x1)*180/Math.PI+180)%180|0}</td>
    <td>${c.med.toFixed(1)}</td><td>${c.p10.toFixed(1)}</td><td>${c.cont.toFixed(2)}</td><td>${c.cv.toFixed(2)}</td></tr>`).join('');
  [...document.querySelectorAll('#tb tr')].forEach(tr => tr.onclick = () => crop(+tr.dataset.i));
  $('#crop').style.display = 'none';
}
async function crop(i){
  const c = cands[i];
  const cx = Math.round((c.x1+c.x2)/2), cy = Math.round((c.y1+c.y2)/2);
  const j = await (await fetch(`/api/crop?i=${idx}&x=${cx}&y=${cy}&half=260`)).json();
  $('#crop').src = j.img; $('#crop').style.display = 'block';
}
(async () => {
  const m = await (await fetch('/api/meta')).json();
  n = m.n; idx = m.first_hit ?? 0;
  load();
})();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep the console clean
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/meta":
                first = HITS[0]["i"] if HITS else 0
                return self._send(200, json.dumps(dict(n=len(STATE["files"]), first_hit=first,
                                                       files=[os.path.basename(f) for f in STATE["files"]])))
            if u.path == "/api/frame":
                return self._send(200, json.dumps(frame_view(int(q.get("i", 0)), q)))
            if u.path == "/api/crop":
                # full resolution: the binned residual is 4x blocky and useless for
                # deciding whether a candidate is a trail or a chain of stars
                i = int(q["i"]); cx = int(q["x"]); cy = int(q["y"]); half = int(q.get("half", 260))
                a = M.load_any(STATE["files"][i], 1)[0]
                y0, y1 = max(0, cy - half), min(a.shape[0], cy + half)
                x0, x1 = max(0, cx - half), min(a.shape[1], cx + half)
                c = a[y0:y1, x0:x1].copy()
                bg = cv2.GaussianBlur(c, (0, 0), 25)
                r = c - bg
                sig = 1.4826 * np.median(np.abs(r - np.median(r))) or 1.0
                g = cv2.cvtColor(_show(r / sig, top=40.0), cv2.COLOR_GRAY2BGR)
                return self._send(200, json.dumps(dict(img=_jpeg(g, 88), w=g.shape[1], h=g.shape[0])))
            if u.path == "/api/batch":
                job = run_batch(q)
                return self._send(200, json.dumps(dict(total=job["total"])))
            if u.path == "/api/batch_progress":
                j = STATE["batch"] or dict(total=0, done=0, hits=[], running=False)
                HITS.clear(); HITS.extend(sorted(j["hits"], key=lambda h: -h["longest"]))
                return self._send(200, json.dumps(j))
            return self._send(404, "{}")
        except Exception as e:  # noqa: BLE001 - surface the error in the page
            return self._send(500, json.dumps(dict(error=str(e))))


def main():
    ap = argparse.ArgumentParser(description="browser tuner for meteor_scan")
    ap.add_argument("--target", required=True, help="directory or glob of FITS files")
    ap.add_argument("--pattern", default="*.fit,*.fits,*.fts")
    ap.add_argument("--bin", type=int, default=4)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    files = M._collect(args.target, args.pattern)
    if not files:
        raise SystemExit(f"no files in {args.target}")
    STATE["files"] = files
    STATE["params"] = M.Params(binning=args.bin)
    print(f"{len(files)} frames.  open http://127.0.0.1:{args.port}/  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
