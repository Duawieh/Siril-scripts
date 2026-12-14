#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
siril_meteor_plugin.py — meteor / satellite trail scanner as a Siril script.

Runs inside Siril (Scripts menu) and works on whatever Siril already has open:
a loaded sequence, or a single image. No re-picking of folders.

Design notes
------------
* Siril's own dialogs (e.g. the GraXpert one) are C/GTK widgets inside Siril's
  window; a Python script can never do that. This is a separate top-level
  window that borrows Siril's theme, which is the closest thing available.
* Reading frames by filename (get_seq_frame_filename) is much faster than
  pulling pixel data over the sirilpy socket, and it sees the ORIGINAL file
  rather than the possibly-stretched/processed buffer. Filename mode is used
  whenever the sequence maps 1:1 to files; otherwise it falls back to
  get_seq_frame_pixeldata().
* All scanning happens in worker threads; Tk is only touched from the main
  thread via root.after(). Closing the window while scanning is safe.
* Read-only: nothing is written back to Siril, so no image_lock() and no undo
  pollution.
* Two scopes. "仅单帧" runs the detector on every frame on its own; a few false
  candidates on a single frame are the user's to untick. "应用到序列" adds
  meteor_scan.filter_sequence(): a candidate that reads again at the same spot
  in the adjacent frame is a fixed feature (roof edge, laser, glow) and one that
  continues along its ray in the adjacent frame is a satellite or a plane. Only
  t-1 and t+1 are consulted, never anything further, so two meteors at the same
  place in different nights both survive. Removed rows stay in the table, greyed
  out and unchecked, so a wrongly removed one is a click away.
* Every row has a keep mark. Export writes the checked rows to CSV and JSON.

Place next to meteor_scan.py:
    %APPDATA%\\siril\\scripts\\siril_meteor_plugin.py
    %APPDATA%\\siril\\scripts\\meteor_scan.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
import csv
import dataclasses
import json

import numpy as np

try:
    import sirilpy as s
    from sirilpy import tksiril
    HAVE_SIRIL = True
except ImportError:                      # standalone / testing
    s = None
    tksiril = None
    HAVE_SIRIL = False

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import meteor_scan as M                 # noqa: E402

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    HAVE_TK = True
except ImportError:                     # some minimal python builds ship without Tk
    tk = None
    ttk = None
    filedialog = None
    messagebox = None
    HAVE_TK = False

VERSION = "0.2.0"
MAX_WORKERS = 3
# Candidates removed by the sequence filter are kept in the table, unchecked and
# greyed, so a wrongly removed meteor is one click away. This colour is used for
# both the tag text and the row.
SEQ_REMOVED_FG = "#888888"


# ------------------------------------------------------------------------ targets

# Everything meteor_scan.load_any() can read: FITS first, then whatever OpenCV
# decodes. Same list as the "选目录" picker, so a folder of exported TIFFs is a
# valid target exactly like a folder of FITS.
IMAGE_EXTS = (".fit", ".fits", ".fts", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


class Target:
    """What we are about to scan: a sequence, a single image, or a folder."""

    def __init__(self, kind, label, paths, frames=None, siril_index=None):
        self.kind = kind                # 'sequence' | 'image' | 'folder'
        self.label = label
        self.paths = paths              # list[str] or None if IPC fallback
        self.frames = frames            # list[int] sequence indices, parallel to paths
        self.siril_index = siril_index  # index of the loaded image inside the seq

    def __len__(self):
        return len(self.paths) if self.paths else 0


def resolve_target(siril) -> Target | None:
    """Ask Siril what is open. Sequence wins over a single image."""
    seq = None
    try:
        seq = siril.get_seq()
    except Exception:                   # noqa: BLE001 - older sirilpy
        seq = None

    if seq is not None and getattr(seq, "number", 0) > 0:
        n = seq.number
        paths, frames = [], []
        for i in range(n):
            fn = None
            try:
                fn = siril.get_seq_frame_filename(i)
            except Exception:           # noqa: BLE001
                fn = None
            paths.append(fn)
            frames.append(i)
        if all(paths) and len({os.path.basename(p) for p in paths}) == len(paths):
            name = getattr(seq, "seqname", None) or "sequence"
            return Target("sequence", f"sequence «{name}» · {n} frames", paths, frames, 0)
        # FITSEQ / SER: no per-frame files -> pixel-data fallback
        return Target("sequence", f"sequence · {n} frames (pixel mode)", None, frames, 0)

    fn = None
    try:
        fn = siril.get_image_filename()
    except Exception:                   # noqa: BLE001
        fn = None
    if fn:
        return Target("image", os.path.basename(fn), [fn], [0], 0)
    return None


# --------------------------------------------------------------------------- scan

def scan_one(job):
    """Worker: one file -> (index, result dict). Never raises: one unreadable frame
    must not abort a 600-frame scan."""
    i, path, min_len_px, params = job
    try:
        prep = M.prepare_frame(path, params)
        r = M.scan_frame(path, min_len_px, params, prep=prep)
        r["nr"] = prep["nr"]
        return i, r
    except Exception as e:              # noqa: BLE001
        return i, dict(path=path, sigma=0.0, candidates=[], error=f"{type(e).__name__}: {e}")


def scan_frame_array(job):
    """Fallback worker: pixel data handed over by Siril (FITSEQ / SER)."""
    i, arr, min_len_px, params = job
    prep = M.prepare_array(arr, params)
    nr, sig = prep["nr"], prep["sigma"]
    min_len = max(int(round(min_len_px / params.binning)), 8)
    cands = M.detect_lines(nr, min_len, params)
    for c in cands:
        c["length_px"] = c["length"] * params.binning
        for k in ("x1", "y1", "x2", "y2"):
            c[k] *= params.binning
    return i, dict(path=None, sigma=sig, candidates=cands, nr=nr)


# ----------------------------------------------------------------------------- UI

def _fallback_dark(root):
    """Minimal dark palette, so a plain tk.Tk() does not glare next to a dark Siril."""
    try:
        st = ttk.Style(root)
        st.theme_use("clam")
        bg, fg, field, head = "#1d1f24", "#dcdcdc", "#14161a", "#2b2f37"
        for name, kw in (("TFrame", dict(background=bg)),
                         ("TLabel", dict(background=bg, foreground=fg)),
                         ("TCheckbutton", dict(background=bg, foreground=fg)),
                         ("TLabelframe", dict(background=bg)),
                         ("TLabelframe.Label", dict(background=bg, foreground=fg)),
                         ("TButton", dict(background=head, foreground=fg)),
                         ("Treeview", dict(background=field, fieldbackground=field,
                                           foreground=fg)),
                         ("Treeview.Heading", dict(background=head, foreground=fg)),
                         ("TScale", dict(background=bg)),
                         ("TProgressbar", dict(background=bg))):
            st.configure(name, **kw)
        root.configure(background=bg)
    except Exception:                   # noqa: BLE001 - purely cosmetic
        pass


class Plugin:
    def __init__(self, root, themed=False):
        self.root = root
        self.themed = themed
        self.root.title(f"Meteor Scan - v{VERSION}")
        self.root.resizable(True, True)
        self.siril = None
        self.target: Target | None = None
        self.cancel = threading.Event()
        self.q: queue.Queue = queue.Queue()
        self.rows: list[tuple] = []       # (frame idx, cand, path, tree item id)
        self.keep: dict[str, bool] = {}   # tree item id -> checked
        self._results: dict[int, dict] = {}
        self._n_seq_removed = 0
        self.failed: list[str] = []
        self.warned: list[str] = []
        self.busy = False

        if HAVE_SIRIL:
            # SirilInterface() itself raises when the script was not launched by
            # Siril (MY_PIPE is unset), so the constructor has to be inside the try.
            try:
                self.siril = s.SirilInterface()
                self.siril.connect()
            except Exception:           # noqa: BLE001
                self.siril = None
            if self.siril is not None:
                try:
                    self.siril.cmd("requires", "1.3.6")
                except Exception:       # noqa: BLE001
                    pass

        style = tksiril.standard_style() if HAVE_SIRIL else None
        self.create_widgets()
        if not themed:
            _fallback_dark(self.root)
        elif HAVE_SIRIL and self.siril is not None:
            # match_theme_to_siril() calls themed_tk.configure(theme=...), so it only
            # works on a ttkthemes.ThemedTk. Never let a cosmetic step kill the script.
            try:
                tksiril.match_theme_to_siril(self.root, self.siril)
            except Exception:           # noqa: BLE001
                _fallback_dark(self.root)
        self.refresh_target()

    # -- layout ------------------------------------------------------------

    def create_widgets(self):
        pad = dict(padx=8, pady=3)
        frm = ttk.Frame(self.root, padding=10)
        frm.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(4, weight=1)

        self.lbl_target = ttk.Label(frm, text="…", font=("", 9, "bold"))
        self.lbl_target.grid(row=0, column=0, sticky="w", **pad)

        bar = ttk.Frame(frm)
        bar.grid(row=1, column=0, sticky="we", **pad)
        self.btn_refresh = ttk.Button(bar, text="读取 Siril", command=self.refresh_target)
        self.btn_refresh.pack(side="left")
        self.btn_dir = ttk.Button(bar, text="选目录…", command=self.pick_folder)
        self.btn_dir.pack(side="left", padx=4)
        self.btn_scan = ttk.Button(bar, text="开始扫描", command=self.start_scan)
        self.btn_scan.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(bar, text="停止", command=self.stop_scan, state="disabled")
        self.btn_stop.pack(side="left")

        # a Tk top-level cannot be owned by Siril's GTK window, so it does not follow
        # Siril's stacking order. Keep it pinned above unless the user opts out.
        self.var_top = tk.BooleanVar(value=True)
        self.chk_top = ttk.Checkbutton(bar, text="置顶", variable=self.var_top,
                                       command=self._toggle_top)
        self.chk_top.pack(side="right")
        self._toggle_top()

        self._seq_hint_shown = False

        pf = ttk.LabelFrame(frm, text="参数", padding=6)
        pf.grid(row=2, column=0, sticky="we", **pad)
        pf.columnconfigure(1, weight=1)
        self.vars = {}
        specs = [("minlen", "最短长度 px", 80, 1200, 160, 10),
                 ("snr", "亮度（积分 SNR）", 20, 200, 45, 1),
                 ("sag", "最大弯曲 %", 0.5, 8.0, 3.0, 0.1)]
        for r, (key, label, lo, hi, dflt, step) in enumerate(specs):
            ttk.Label(pf, text=label, width=14).grid(row=r, column=0, sticky="w")
            v = tk.DoubleVar(value=dflt)
            self.vars[key] = v
            sc = ttk.Scale(pf, from_=lo, to=hi, variable=v, orient="horizontal",
                           command=lambda _=None, k=key: self._sync_label(k))
            sc.grid(row=r, column=1, sticky="we", padx=6)
            lbl = ttk.Label(pf, width=7, anchor="e")
            lbl.grid(row=r, column=2, sticky="e")
            setattr(self, f"lbl_{key}", lbl)
            self._sync_label(key)
        ttk.Label(pf, text="连续性固定为 0.90（真轨迹恒为 1.00，星点链 0.3–0.6，不需要调）。",
                  foreground="#888", wraplength=660, justify="left").grid(
            row=len(specs), column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(pf, text="弯曲度在针孔投影下应为 0，实测值来自镜头畸变。",
                  foreground="#888", wraplength=660, justify="left").grid(
            row=len(specs) + 1, column=0, columnspan=3, sticky="w", pady=(0, 0))

        ttk.Label(pf, text="灵敏度", width=14).grid(row=len(specs) + 2, column=0,
                                                    sticky="w", pady=(6, 0))
        self.var_sens = tk.StringVar(value="标准")
        ttk.Combobox(pf, textvariable=self.var_sens, state="readonly", width=14,
                     values=("标准", "暗弱优先")).grid(row=len(specs) + 2, column=1,
                                                       sticky="w", pady=(6, 0))
        ttk.Label(pf, text="暗弱优先会整体降低门槛：2σ 的轨迹过不了 3σ 掩膜，"
                           "后面怎么放宽都没用。9 张流星图层实测：标准 7 条，暗弱 11 条；"
                           "600 张深空原图上标准 0 候选、暗弱 1 条（真卫星轨迹）。"
                           "只对线性原始帧用；8 位成品图上会多出噪声候选。",
                  foreground="#888", wraplength=660, justify="left").grid(
            row=len(specs) + 3, column=0, columnspan=3, sticky="w", pady=(2, 0))

        ttk.Label(pf, text="应用范围", width=14).grid(row=len(specs) + 4, column=0,
                                                    sticky="w", pady=(6, 0))
        self.var_mode = tk.StringVar(value="仅单帧")
        self.cmb_mode = ttk.Combobox(pf, textvariable=self.var_mode, state="readonly", width=14,
                                     values=("仅单帧", "应用到序列"))
        self.cmb_mode.grid(row=len(specs) + 4, column=1, sticky="w", pady=(6, 0))
        self.cmb_mode.bind("<<ComboboxSelected>>", self._on_mode_change)
        self.lbl_mode_hint = ttk.Label(
            pf, text="仅单帧：每张图独立检测，适合精选图层或人工挑出的合集；少量误报可手工取消勾选。"
                     "应用到序列：剔除相邻帧同位置重复的静止信号（地景、激光、辉光）和沿射线延续的"
                     "信号（卫星、飞机、飞鸟）。只看相邻两帧，不会误删同一位置只出现一次的流星。",
            foreground="#888", wraplength=660, justify="left")
        self.lbl_mode_hint.grid(row=len(specs) + 5, column=0, columnspan=3, sticky="w", pady=(2, 0))

        self.pb = ttk.Progressbar(frm, mode="determinate")
        self.pb.grid(row=3, column=0, sticky="we", **pad)
        self.lbl_status = ttk.Label(frm, text="就绪", foreground="#888")
        self.lbl_status.grid(row=3, column=0, sticky="e", padx=12)

        cols = ("keep", "frame", "file", "len", "ang", "med", "cont", "w", "seq")
        self.tree = ttk.Treeview(frm, columns=cols, show="headings", height=12)
        for c, t, w in (("keep", "保留", 44), ("frame", "帧", 50), ("file", "文件", 300),
                        ("len", "长度 px", 80), ("ang", "角度", 60), ("med", "中位 σ", 70),
                        ("cont", "连续性", 70), ("w", "宽度 px", 70), ("seq", "序列判定", 90)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, minwidth=w, stretch=(c == "file"),
                             anchor="center" if c in ("keep", "seq") else ("w" if c == "file" else "e"))
        self.tree.grid(row=4, column=0, sticky="nsew", **pad)
        self.tree.bind("<Double-1>", lambda e: self.open_selected())
        # single click on the first column toggles the keep mark
        self.tree.bind("<Button-1>", self._on_tree_click)

        bar2 = ttk.Frame(frm)
        bar2.grid(row=5, column=0, sticky="we", **pad)
        self.btn_sel_all = ttk.Button(bar2, text="全选", command=lambda: self._set_all_keep(True))
        self.btn_sel_all.pack(side="left")
        self.btn_sel_none = ttk.Button(bar2, text="全不选", command=lambda: self._set_all_keep(False))
        self.btn_sel_none.pack(side="left", padx=4)
        self.btn_sel_pass = ttk.Button(bar2, text="仅选通过项",
                                       command=lambda: self._set_all_keep(None))
        self.btn_sel_pass.pack(side="left")
        self.var_show_removed = tk.BooleanVar(value=True)
        self.chk_show_removed = ttk.Checkbutton(
            bar2, text="显示被序列过滤剔除的项", variable=self.var_show_removed,
            command=self._apply_filter)
        self.chk_show_removed.pack(side="left", padx=12)
        self.btn_export = ttk.Button(bar2, text="导出勾选项…", command=self.export_selected)
        self.btn_export.pack(side="right")

        self.btn_overlay = ttk.Button(frm, text="叠加勾选候选", command=self.overlay_all)
        self.btn_overlay.grid(row=7, column=0, sticky="w", padx=8, pady=3)

        self.btn_stars = ttk.Button(frm, text="星表（findstar 移植版）", command=self.open_star_window)
        self.btn_stars.grid(row=6, column=0, sticky="w", padx=8, pady=3)
        if not HAVE_SIRIL or self.siril is None:
            self.btn_stars.configure(state="disabled")

        self.btn_open = ttk.Button(frm, text="在 Siril 中打开所选", command=self.open_selected)
        self.btn_open.grid(row=6, column=0, sticky="e", **pad)
        if not HAVE_SIRIL or self.siril is None:
            self.btn_open.configure(state="disabled")

    def _toggle_top(self):
        try:
            self.root.attributes("-topmost", bool(self.var_top.get()))
        except Exception:               # noqa: BLE001 - not supported everywhere
            pass

    def _sync_label(self, key):
        v = self.vars[key].get()
        txt = f"{v:.0f}" if key in ("minlen", "snr") else f"{v:.1f}"
        getattr(self, f"lbl_{key}").configure(text=txt)

    # -- target ------------------------------------------------------------

    def refresh_target(self):
        self.target = None
        if self.siril is not None:
            try:
                self.target = resolve_target(self.siril)
            except Exception:           # noqa: BLE001
                self.target = None
        if self.target is None:
            self.lbl_target.configure(text="Siril 没有打开图像或序列，请用“选目录…”按钮")
        else:
            self.lbl_target.configure(text=f"{self.target.label}")

    def pick_folder(self):
        d = filedialog.askdirectory(title="选择图像目录")
        if not d:
            return
        files = [os.path.join(d, f) for f in os.listdir(d)
                 if f.lower().endswith(IMAGE_EXTS)]
        files.sort()
        if not files:
            messagebox.showwarning("Meteor Scan", "该目录没有可读的图像文件")
            return
        self.target = Target("folder", f"目录 {os.path.basename(d)} · {len(files)} 张", files)
        self.lbl_target.configure(text=self.target.label)

    # -- scan --------------------------------------------------------------

    def params(self):
        """Detection parameters.

        暗弱优先 switches the whole seeding stage, not just the gates: a 2 sigma trail
        never clears a 3 sigma mask, so no later threshold can bring it back.

        These two constructions are mirrored field by field by preset() in
        tools/regress_trails.py, so the regression numbers are measured on exactly
        what this window runs. Any change here needs the same change there.
        """
        if self.var_sens.get() == "暗弱优先":
            return M.Params.faint(sag_max=float(self.vars["sag"].get()) / 100.0,
                                  snr_min=min(20.0, float(self.vars["snr"].get())))
        return M.Params(sigma=3.0,                       # seeding only, not a decision
                        cont_min=0.90,                   # fixed: not worth a knob
                        snr_min=float(self.vars["snr"].get()),
                        sag_max=float(self.vars["sag"].get()) / 100.0)

    def start_scan(self):
        if self.busy:
            return
        if self.target is None or not len(self.target):
            messagebox.showwarning("Meteor Scan", "没有可扫描的目标")
            return
        p = self.params()
        min_len = float(self.vars["minlen"].get())
        seq_mode = self.var_mode.get() == "应用到序列"
        if seq_mode and self.target.kind == "image":
            messagebox.showwarning("Meteor Scan", "当前只有一张图，序列过滤需要至少两帧。请改用“仅单帧”。")
            return
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        self.failed.clear()
        self.warned.clear()
        self.keep: dict[str, bool] = {}
        self._results: dict[int, dict] = {}
        self.busy = True
        self.cancel.clear()
        self.btn_scan.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.pb.configure(maximum=len(self.target), value=0)
        self.lbl_status.configure(text=f"扫描 {len(self.target)} 帧…")

        paths = self.target.paths
        use_ipc = paths is None
        if use_ipc:
            self.lbl_status.configure(text="像素模式：需要逐帧从 Siril 取数据，较慢")

        def work():
            done = 0
            try:
                if use_ipc:
                    for f in self.target.frames:
                        if self.cancel.is_set():
                            break
                        arr = self.siril.get_seq_frame_pixeldata(f, preview=False)
                        _, r = scan_frame_array((f, arr, min_len, p))
                        done += 1
                        self.q.put(("row", f, r, done))
                else:
                    jobs = [(i, path, min_len, p) for i, path in enumerate(paths)]
                    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                        for i, r in ex.map(scan_one, jobs):
                            if self.cancel.is_set():
                                break
                            done += 1
                            self.q.put(("row", i, r, done))
            except Exception:           # noqa: BLE001
                self.q.put(("error", traceback.format_exc()))
            finally:
                self.q.put(("done", done))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(80, self._poll)

    def _on_mode_change(self, _event=None):
        mode = self.var_mode.get()
        self.lbl_mode_hint.configure(
            text=("仅单帧：每张图独立检测，适合精选图层或人工挑出的合集；少量误报可手工取消勾选。"
                  "应用到序列：剔除相邻帧同位置重复的静止信号（地景、激光、辉光）和沿射线延续的"
                  "信号（卫星、飞机、飞鸟）。只看相邻两帧，不会误删同一位置只出现一次的流星。"
                  if mode == "仅单帧" else
                  "应用到序列：剔除相邻帧同位置重复的静止信号（地景、激光、辉光）和沿射线延续的"
                  "信号（卫星、飞机、飞鸟）。只看相邻两帧，不会误删同一位置只出现一次的流星。"
                  "被剔除项保留在表中（灰色、默认不勾选），可随时勾回。"))
        # the mode only matters once results exist: a finished scan cannot be
        # re-filtered without the residuals, so tell the user to rescan.
        if self.rows:
            self.lbl_status.configure(text="应用范围已更改，请重新扫描以生效")

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "row":
                    _, i, r, done = msg
                    self._results[i] = r
                    self._add_rows(i, r)
                    self.pb.configure(value=done)
                elif msg[0] == "done":
                    self.busy = False
                    self.btn_scan.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    if self.var_mode.get() == "应用到序列" and not self.cancel.is_set():
                        self._run_sequence_filter()
                    self._finish_status()
                    return
                elif msg[0] == "error":
                    self.busy = False
                    self.btn_scan.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    messagebox.showerror("Meteor Scan", msg[1][-1500:])
                    return
        except queue.Empty:
            pass
        if self.busy:
            self.root.after(80, self._poll)

    def _run_sequence_filter(self):
        """filter_sequence() on everything the scan found, then re-populate the table.

        scan_one() hands back the residual of every frame that has candidates; the
        neighbours of those frames are loaded here (a few per night), on the main
        thread, which takes a second and keeps the code simple.
        """
        if not self._results:
            return
        p = self.params()
        cands = {i: r["candidates"] for i, r in self._results.items() if r["candidates"]}
        nrs = {i: r["nr"] for i, r in self._results.items() if r.get("nr") is not None}
        n_total = len(self.target)
        paths = self.target.paths
        for j in {i for c in cands for i in (c - 1, c + 1)}:
            if j in nrs or not (0 <= j < n_total):
                continue
            try:
                if paths:
                    nrs[j] = M.prepare_frame(paths[j], p)["nr"]
                elif self.siril is not None:
                    arr = self.siril.get_seq_frame_pixeldata(self.target.frames[j], preview=False)
                    nrs[j] = M.prepare_array(arr, p)["nr"]
            except Exception:               # noqa: BLE001 - an unreadable neighbour is skipped
                pass
        try:
            n = M.filter_sequence(cands, lambda i: nrs.get(i), p)
        except Exception as e:              # noqa: BLE001
            self.lbl_status.configure(text=f"序列过滤失败：{e}")
            return
        # Rebuild the rows from the (now annotated) results.
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        self.keep.clear()
        for i in sorted(self._results):
            self._add_rows(i, self._results[i])
        self._n_seq_removed = n

    def _finish_status(self):
        hits = len({row[0] for row in self.rows})
        n_kept = sum(1 for k in self.keep.values() if k)
        n_rm = sum(1 for row in self.rows if row[1].get("seq"))
        msg = f"完成：{hits} 帧有候选" if hits else "完成：没有候选"
        if self.var_mode.get() == "应用到序列" and n_rm:
            msg += f"；序列过滤剔除 {n_rm} 条，保留 {n_kept} 条（可勾回）"
        if self.failed:
            msg += f"；{len(self.failed)} 帧读取失败"
        if self.warned:
            msg += f"；{len(self.warned)} 帧是 8 位位图（噪声模型失配，仅供参考）"
        self.lbl_status.configure(text=msg)

    def _add_rows(self, i, r):
        if r.get("warn"):
            self.warned.append(os.path.basename(r.get("path") or "?"))
        if r.get("error"):
            self.failed.append(f"{os.path.basename(r.get('path') or '?')}: {r['error']}")
            return
        if not r["candidates"]:
            return
        name = os.path.basename(r["path"]) if r.get("path") else f"frame {i}"
        for c in r["candidates"]:
            ang = float(np.degrees(np.arctan2(c["y2"] - c["y1"], c["x2"] - c["x1"])) % 180)
            seq = c.get("seq") or ""
            tag = {"static": "静止", "ray": "连续轨迹"}.get(seq, "")
            item = self.tree.insert("", "end", values=(
                "", i, name, f"{c['length_px']:.0f}", f"{ang:.0f}",
                f"{c['med']:.1f}", f"{c['cont']:.2f}", f"{c.get('width', 0):.1f}", tag))
            self.keep[item] = not seq
            self.rows.append((i, c, r.get("path"), item))
            if seq:
                self.tree.item(item, tags=("seq",))
        try:
            self.tree.tag_configure("seq", foreground=SEQ_REMOVED_FG)
        except Exception:                   # noqa: BLE001 - cosmetic
            pass
        self._refresh_keep_marks()

    def _refresh_keep_marks(self):
        for item, k in self.keep.items():
            if self.tree.exists(item):
                vals = list(self.tree.item(item, "values"))
                if vals:
                    vals[0] = "☑" if k else "☐"
                    self.tree.item(item, values=vals)

    def _on_tree_click(self, event):
        if self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#1":
            return
        item = self.tree.identify_row(event.y)
        if item and item in self.keep:
            self.keep[item] = not self.keep[item]
            self._refresh_keep_marks()

    def _set_all_keep(self, value):
        """True = all, False = none, None = only what the sequence filter kept."""
        for item in self.keep:
            if value is None:
                self.keep[item] = not self.tree.item(item, "tags")
            else:
                self.keep[item] = value
        self._refresh_keep_marks()

    def _apply_filter(self):
        """Hide or show the rows the sequence filter removed."""
        for (i, c, path, item) in self.rows:
            if not self.tree.exists(item):
                continue
            if c.get("seq") and not self.var_show_removed.get():
                self.tree.detach(item)
            else:
                self.tree.reattach(item, "", "end")

    def _selected_cands(self):
        return [(i, c, path) for (i, c, path, item) in self.rows
                if self.keep.get(item) and self.tree.exists(item)]

    def export_selected(self, _event=None):
        """Write the checked rows to CSV and JSON, next to each other."""
        sel = self._selected_cands()
        if not sel:
            messagebox.showinfo("Meteor Scan", "没有勾选任何候选")
            return
        base = filedialog.asksaveasfilename(
            title="导出勾选的候选", defaultextension=".csv",
            filetypes=[("CSV 文件", "*.csv")], initialfile="meteor_candidates.csv")
        if not base:
            return
        p = self.params()
        meta = dict(plugin_version=VERSION, mode=self.var_mode.get(),
                    min_len_px=float(self.vars["minlen"].get()), params=dataclasses.asdict(p))
        rows = []
        for i, c, path in sel:
            rows.append(dict(frame=i, file=os.path.basename(path) if path else f"frame {i}",
                             x1=int(c["x1"]), y1=int(c["y1"]), x2=int(c["x2"]), y2=int(c["y2"]),
                             length_px=round(float(c["length_px"]), 1),
                             angle_deg=round(float(np.degrees(np.arctan2(c["y2"] - c["y1"], c["x2"] - c["x1"])) % 180), 2),
                             med_sigma=round(float(c["med"]), 3), p10_sigma=round(float(c["p10"]), 3),
                             cont=round(float(c["cont"]), 3), width_px=round(float(c.get("width", 0)), 2),
                             snr_int=round(float(c.get("snr_int", 0)), 1),
                             sag_pct=c.get("sag_pct"), seq=c.get("seq") or ""))
        try:
            with open(base, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            js = base[:-4] + ".json" if base.lower().endswith(".csv") else base + ".json"
            with open(js, "w", encoding="utf-8") as fh:
                json.dump(dict(meta=meta, candidates=rows), fh, ensure_ascii=False, indent=1)
        except Exception as e:              # noqa: BLE001
            messagebox.showerror("Meteor Scan", f"导出失败：\n{e}")
            return
        self.lbl_status.configure(text=f"已导出 {len(rows)} 条 -> {os.path.basename(base)} (+ .json)")

    # -- overlay -----------------------------------------------------------
    # sirilpy exposes the display overlay: siril.overlay_add_polygon() draws on top of
    # the image in Siril itself. Nothing is written to disk, and the user can toggle
    # or clear it with the overlay button in the GUI. That is the answer to "let Siril
    # draw it" — no need to shell out a marked copy of the frame.

    def _cand_polygon(self, cand, pad=7.0, color=0xFFAA00FF, legend=None):
        from sirilpy.models import FPoint, Polygon
        x1, y1 = float(cand["x1"]), float(cand["y1"])
        x2, y2 = float(cand["x2"]), float(cand["y2"])
        dx, dy = x2 - x1, y2 - y1
        n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        nx, ny = -dy / n * pad, dx / n * pad
        pts = [(x1 - nx, y1 - ny), (x2 - nx, y2 - ny),
               (x2 + nx, y2 + ny), (x1 + nx, y1 + ny)]
        return Polygon(points=[FPoint(float(x), float(y)) for x, y in pts],
                       color=color, fill=False, legend=legend)

    def _draw_candidates(self, cands, highlight=None):
        """Draw every candidate on Siril's overlay; highlight one in red.

        Coordinates are top-down image pixels, same as boxselect — verified by
        cropping a candidate's own box and getting that feature back.
        """
        try:
            self.siril.overlay_clear_polygons()
        except Exception:                   # noqa: BLE001
            return False
        # Siril's own star overlay (the green dots and labels from findstar / Dynamic
        # PSF) is cleared as well: the request was for our boxes only.
        try:
            self.siril.cmd("clearstar")
        except Exception:                   # noqa: BLE001
            pass
        # keep the highlighted one inside the 200-polygon budget
        if highlight is not None:
            cands = [highlight] + [c for c in cands if c is not highlight]
        for i, c in enumerate(cands[:200]):
            sel = highlight is not None and c is highlight
            try:
                self.siril.overlay_add_polygon(self._cand_polygon(
                    c, pad=9.0 if sel else 7.0,
                    color=0xFF3322FF if sel else 0xFFAA00FF,
                    legend=f"{i + 1}"))
            except Exception as e:          # noqa: BLE001
                self.lbl_status.configure(text=f"叠加失败：{e}")
                return False
        return True

    def overlay_all(self):
        """Mark every checked candidate of the first checked frame on Siril's overlay."""
        if self.siril is None or not self.rows:
            messagebox.showinfo("Meteor Scan", "先跑一次扫描")
            return
        sel = self._selected_cands()
        if not sel:
            messagebox.showinfo("Meteor Scan", "没有勾选任何候选")
            return
        path = sel[0][2]
        if not path or not os.path.isfile(path):
            messagebox.showwarning("Meteor Scan", "找不到该帧文件")
            return
        cands = [c for (_, c, pth) in sel if pth == path]
        try:
            cur = None
            try:
                cur = self.siril.get_image_filename()
            except Exception:               # noqa: BLE001
                cur = None
            if not (cur and os.path.normcase(os.path.abspath(cur))
                    == os.path.normcase(os.path.abspath(path))):
                self.siril.cmd("load", f'"{path}"')
            if self._draw_candidates(cands):
                self.lbl_status.configure(
                    text=f"已在 Siril 叠加层标出 {len(cands)} 条勾选候选（不写文件）")
        except Exception as e:              # noqa: BLE001
            messagebox.showerror("Meteor Scan", f"叠加失败：\n{e}")

    def open_star_window(self):
        try:
            from starwindow import StarWindow
        except Exception as e:           # noqa: BLE001
            messagebox.showerror("星表", f"无法加载 starwindow.py：{e}")
            return
        StarWindow(self.root, self.siril,
                   on_status=lambda t: self.lbl_status.configure(text=t))

    def stop_scan(self):
        self.cancel.set()
        self.lbl_status.configure(text="正在停止…")

    # -- actions -----------------------------------------------------------

    def open_selected(self):
        sel = self.tree.selection()
        if not sel or self.siril is None:
            return
        item = sel[0]
        row = next((r for r in self.rows if r[3] == item), None)
        if row is None:                      # tree and rows can drift apart mid-scan
            return
        i, cand, path, _ = row
        if path is None:
            messagebox.showinfo("Meteor Scan", "该帧没有对应文件，无法在 Siril 中打开")
            return
        if not os.path.isfile(path):
            messagebox.showwarning("Meteor Scan", f"文件已不在这里：\n{path}")
            return
        try:
            self._open_and_mark(path, cand)
        except Exception as e:              # noqa: BLE001
            messagebox.showerror("Meteor Scan", f"无法打开：\n{e}\n\n{path}")

    def _open_and_mark(self, path, cand):
        """Load the frame if needed, then box the candidate so it shows up in Siril.

        Two things this has to get right:

        * the path must be quoted. Siril splits the command line on spaces and sirilpy
          joins arguments without quoting, so "load I:/DCIM/2026.08.12 英仙座流星雨/..."
          arrives as two arguments and Siril reports the folder as missing.
        * boxselect takes top-down image coordinates, the same as the detector.
        """
        cur = None
        try:
            cur = self.siril.get_image_filename()
        except Exception:                   # noqa: BLE001
            cur = None
        same = bool(cur) and (os.path.normcase(os.path.abspath(cur))
                              == os.path.normcase(os.path.abspath(path)))
        if not same:
            self.siril.cmd("load", f'"{path}"')

        try:
            hdr = self.siril.get_image_fits_header("dict") or {}
            h = int(hdr.get("NAXIS2", 0) or 0)
            w_img = int(hdr.get("NAXIS1", 0) or 0)
        except Exception:                   # noqa: BLE001
            h = w_img = 0

        pad = 15
        x0 = max(0, int(min(cand["x1"], cand["x2"])) - pad)
        x1 = int(max(cand["x1"], cand["x2"])) + pad
        y0 = max(0, int(min(cand["y1"], cand["y2"])) - pad)
        y1 = int(max(cand["y1"], cand["y2"])) + pad
        w = max(30, x1 - x0)
        hh = max(30, y1 - y0)
        # No y flip: boxselect/crop use the same top-down rows as the detector.
        # Verified by cropping a candidate's own box with siril-cli: the crop shows
        # exactly that feature. The earlier flip (copied from the FITS CSV convention,
        # where findstar reports bottom-up) put the box at the mirrored position.
        y_sel = y0
        # boxselect rejects a box that leaves the frame, so clamp to the image
        if w_img:
            x0 = min(x0, max(0, w_img - 1))
            w = min(w, w_img - x0)
        if h:
            y_sel = min(max(0, y_sel), max(0, h - 1))
            hh = min(hh, h - y_sel)
        try:
            self.siril.cmd("boxselect", str(x0), str(y_sel), str(max(1, w)), str(max(1, hh)))
        except Exception:                   # noqa: BLE001 - older siril may not have it
            pass
        # mark the whole frame's checked candidates, the picked one in red
        others = [c for (i, c, pth, item) in self.rows
                  if pth == path and (self.keep.get(item) or c is cand)]
        self._draw_candidates(others, highlight=cand)


def main():
    if not HAVE_TK:
        raise SystemExit("this python has no tkinter; Siril's own venv does")

    try:
        import ttkthemes                    # noqa: F401
    except ImportError:
        # Siril's helper pip-installs into its own venv; harmless if it fails.
        if HAVE_SIRIL:
            try:
                s.ensure_installed("ttkthemes")
            except Exception:               # noqa: BLE001 - offline, no pip, ...
                pass

    themed = False
    try:
        from ttkthemes import ThemedTk
        root = ThemedTk(theme="arc")
        themed = True
    except Exception:                       # noqa: BLE001 - ttkthemes is optional
        root = tk.Tk()
    Plugin(root, themed=themed)
    root.mainloop()


if __name__ == "__main__":
    main()
