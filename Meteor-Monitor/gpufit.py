#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
gpufit.py — CUDA availability probe, used by the UI to enable or grey out the GPU box.

The fitting itself lives in native/ (fit_cpu.cpp / fit_gpu.cu): a Python-level batch fit
costs ~2.8 ms per star, the compiled one 0.04 ms. This module only answers
"is there a usable CUDA device, and what is it called".
"""
from __future__ import annotations

import numpy as np

_CACHE: dict = {}


def gpu_info() -> dict:
    """Returns {available, name, mem_mb, free_mb, reason}."""
    if _CACHE:
        return dict(_CACHE)
    info = dict(available=False, name="", mem_mb=0, free_mb=0, reason="")
    try:
        import cupy as cp
    except Exception as e:                       # noqa: BLE001
        info["reason"] = f"cupy not installed ({type(e).__name__})"
        _CACHE.update(info)
        return dict(_CACHE)
    try:
        n = cp.cuda.runtime.getDeviceCount()
        if n < 1:
            info["reason"] = "no CUDA device"
        else:
            props = cp.cuda.runtime.getDeviceProperties(0)
            free, total = cp.cuda.Device(0).mem_info
            info.update(available=True,
                        name=props["name"].decode(errors="replace"),
                        mem_mb=int(total / 2 ** 20),
                        free_mb=int(free / 2 ** 20))
    except Exception as e:                       # noqa: BLE001
        info["reason"] = f"CUDA probe failed: {e}"
    _CACHE.update(info)
    return dict(_CACHE)


def backend(on_gpu: bool):
    """(module, label) — numpy for CPU, cupy for GPU when one is present."""
    if on_gpu and gpu_info()["available"]:
        import cupy as cp
        return cp, f"GPU ({gpu_info()['name']})"
    return np, "CPU"


if __name__ == "__main__":
    print(gpu_info())
