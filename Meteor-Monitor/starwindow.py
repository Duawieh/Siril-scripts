#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
starwindow.py — the findstar-port window: runs on the image Siril has open right now.

Siril only launches us and hands over the pixels (get_image_pixeldata), so the window,
the detection and the criteria are all ours. Results are sorted by axis ratio, which is
the quantity that separates a round star from a streak.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

import starfind as SF


try:
    import gpufit as _GP
    _GPU_INFO = _GP.gpu_info()
except Exception:                     # noqa: BLE001
    _GPU_INFO = dict(available=False, name="", reason="gpufit unavailable")


def _to_2d(data):
    """Siril hands back (H,W) or (H,W,C); tolerate both and a channel-first layout."""
    a = np.asarray(data)
    if a.ndim == 3:
        if a.shape[2] in (1, 3, 4):
            a = a[..., :3].mean(axis=2) if a.shape[2] >= 3 else a[..., 0]
        else:
            a = a[0]
    return a.astype(np.float32)


class StarWindow(tk.Toplevel):
    def __init__(self, master, siril, on_status=None):
        super().__init__(master)
        self.title("星表 · findstar 移植版")
        self.siril = siril
        self.on_status = on_status
        self.rows = []
        self._path = None
        self.geometry("760x620")
        try:
            self.attributes("-topmost", True)
        except Exception:                # noqa: BLE001
            pass
        self.create_widgets()

    def create_widgets(self):
        pad = dict(padx=8, pady=4)
        frm = ttk.Frame(self, padding=8)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(4, weight=1)

        bar = ttk.Frame(frm)
        bar.grid(row=0, column=0, sticky="we", **pad)
        ttk.Button(bar, text="检测当前图像", command=self.run).pack(side="left")
        self.btn_again = ttk.Button(bar, text="重新检测", command=self.run)
        self.lbl_info = ttk.Label(bar, text="", foreground="#888")
        self.lbl_info.pack(side="left", padx=10)

        pf = ttk.LabelFrame(frm, text="参数", padding=6)
        pf.grid(row=1, column=0, sticky="we", **pad)
        pf.columnconfigure(1, weight=1)
        self.vars = {}
        specs = [("radius", "拟合半径 px", 3, 40, 8, 1),
                 ("round", "圆度下限（短/长）", 0.01, 1.0, 0.05, 0.01),
                 ("sigma", "阈值 kσ", 0.5, 8.0, 1.0, 0.1),
                 ("ratio", "只显示 长短轴比 ≥", 1.0, 50.0, 1.5, 0.5)]
        for r, (k, label, lo, hi, dflt, step) in enumerate(specs):
            ttk.Label(pf, text=label, width=18).grid(row=r, column=0, sticky="w")
            v = tk.DoubleVar(value=dflt)
            self.vars[k] = v
            ttk.Scale(pf, from_=lo, to=hi, variable=v, orient="horizontal",
                      command=lambda _=None, kk=k: self._sync(kk)).grid(row=r, column=1, sticky="we", padx=6)
            lbl = ttk.Label(pf, width=6, anchor="e")
            lbl.grid(row=r, column=2, sticky="e")
            setattr(self, f"lbl_{k}", lbl)
            self._sync(k)

        ttk.Label(pf, text="半径决定能测多长的轨迹：11×11 的窗口装不下长条纹，"
                           "轨迹会被量成短的。圆度 0.05 才允许 20:1 的椭圆。",
                  foreground="#888", wraplength=620, justify="left").grid(
            row=len(specs), column=0, columnspan=3, sticky="w", pady=(4, 0))

        adv = ttk.LabelFrame(frm, text="Advanced", padding=6)
        adv.grid(row=2, column=0, sticky="we", **pad)
        adv.columnconfigure(1, weight=1)
        self.var_gpu = tk.BooleanVar(value=_GPU_INFO["available"])
        self.chk_gpu = ttk.Checkbutton(adv, text="GPU 加速（如果有）",
                                       variable=self.var_gpu)
        self.chk_gpu.grid(row=0, column=0, sticky="w")
        if not _GPU_INFO["available"]:
            self.chk_gpu.configure(state="disabled")
        ttk.Label(adv, text=f"设备：{_GPU_INFO['name'] or 'CPU'}",
                  foreground="#888").grid(row=0, column=2, sticky="e")
        ttk.Label(adv, text="并行线程", width=18).grid(row=1, column=0, sticky="w")
        self.var_threads = tk.IntVar(value=max(1, (os.cpu_count() or 4) // 2))
        ttk.Spinbox(adv, from_=1, to=max(1, os.cpu_count() or 1),
                    textvariable=self.var_threads, width=6).grid(row=1, column=1, sticky="w")
        ttk.Label(adv, text="GraXpert 的 Batch Size 是图像批次；这里一次只处理一张图，"
                            "所以对应的是拟合线程数。",
                  foreground="#888", wraplength=620, justify="left").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self.pb = ttk.Progressbar(frm, mode="indeterminate")
        self.pb.grid(row=3, column=0, sticky="we", **pad)

        cols = ("ratio", "maj", "min", "x", "y", "angle", "amp", "rmse")
        self.tree = ttk.Treeview(frm, columns=cols, show="headings")
        for c, t, w in (("ratio", "长短轴比", 80), ("maj", "长轴 px", 70), ("min", "短轴 px", 70),
                        ("x", "X", 70), ("y", "Y", 70), ("angle", "角度", 60),
                        ("amp", "峰值/噪声", 80), ("rmse", "拟合 RMSE", 80)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="e")
        self.tree.grid(row=4, column=0, sticky="nsew", **pad)
        self.tree.bind("<Double-1>", lambda e: self._zoom())

    def _sync(self, k):
        v = self.vars[k].get()
        txt = f"{v:.0f}" if k == "radius" else f"{v:.2f}"
        getattr(self, f"lbl_{k}").configure(text=txt)

    def run(self):
        if self.siril is None:
            messagebox.showwarning("星表", "没有连接 Siril")
            return
        self.pb.start(12)
        self.lbl_info.configure(text="读取当前图像…")
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        try:
            data = self.siril.get_image_pixeldata()
            img = _to_2d(data)
            if img.size == 0:
                raise RuntimeError("当前没有图像")
            try:
                self._path = self.siril.get_image_filename()
            except Exception:            # noqa: BLE001
                self._path = None
            # CFA handling follows Siril: interpolate the non-green pixels and detect on
            # the resulting "green" frame at full resolution. No binning — that would be
            # a different algorithm, and PSF widths would no longer be comparable.
            hdr = {}
            try:
                hdr = self.siril.get_image_fits_header("dict") or {}
            except Exception:            # noqa: BLE001
                hdr = {}
            use_gpu = bool(self.var_gpu.get()) and _GPU_INFO["available"]
            stars = meta = None
            if SF.native_exe() and self._path and os.path.isfile(self._path):
                try:
                    stars, meta = SF.find_stars_native(
                        self._path, ksigma=float(self.vars["sigma"].get()),
                        radius=int(self.vars["radius"].get()),
                        roundness=float(self.vars["round"].get()),
                        use_gpu=use_gpu)
                except Exception:        # noqa: BLE001 - fall back to the pure Python path
                    stars = None
            if stars is None:
                stars, meta = SF.find_stars(
                    img, ksigma=float(self.vars["sigma"].get()),
                    radius=int(self.vars["radius"].get()),
                    roundness=float(self.vars["round"].get()),
                    header=hdr, box="fixed",
                    n_jobs=int(self.var_threads.get()),
                    max_candidates=200000)
            self.after(0, self._fill, stars, meta, img.shape)
        except Exception as e:           # noqa: BLE001
            self.after(0, lambda: (self.pb.stop(), messagebox.showerror("星表", str(e))))

    def _fill(self, stars, meta, shape):
        self.pb.stop()
        self.tree.delete(*self.tree.get_children())
        self.rows = stars
        need = float(self.vars["ratio"].get())
        shown = [s for s in stars if s["ratio"] >= need]
        for s in shown:
            self.tree.insert("", "end", values=(
                f"{s['ratio']:.2f}", f"{s['fwhm_maj']:.1f}", f"{s['fwhm_min']:.1f}",
                f"{s['x']:.0f}", f"{s['y']:.0f}", f"{s['angle']:.0f}",
                f"{s['A']/max(meta['noise'],1e-6):.1f}", f"{s['rmse']:.2f}"))
        self.lbl_info.configure(
            text=f"{len(stars)} 源，其中 {len(shown)} 个 ratio ≥ {need:.1f}"
                 f"（{shape[1]}×{shape[0]}，{'CFA 绿色插值' if meta.get('cfa') else '单色'}，"
                 f"阈值 {meta['threshold']:.1f}，{meta.get('device', 'cpu')}"
                 f"{'，%.0f ms' % sum(meta['ms'].values()) if meta.get('ms') else ''}）")
        if self.on_status:
            self.on_status(f"星表：{len(stars)} 源 / {len(shown)} 个细长")

    def _zoom(self):
        sel = self.tree.selection()
        if not sel:
            return
        vals = self.tree.item(sel[0], "values")
        messagebox.showinfo("星表",
                            f"ratio {vals[0]}  长轴 {vals[1]} px  角度 {vals[5]}°\n"
                            f"位置 ({vals[3]}, {vals[4]})")
