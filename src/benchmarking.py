"""Environment capture and latency / training-time benchmarks (Section 4.8).

Latency = wall time for 1,000 sequential single-origin predictions from an
already fitted model (AAPL, primary window, initial training origin).
GPU timings call torch.cuda.synchronize() before reading the clock and each
prediction calls .item()/.cpu(), which forces synchronisation. Neural models
are timed on both GPU and CPU; ARIMA and Prophet run on CPU only, so CPU and
GPU figures are not directly comparable.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np
import pandas as pd

from . import config as C

PKGS = ["numpy", "pandas", "scipy", "statsmodels", "pmdarima", "prophet", "cmdstanpy", "torch",
        "transformers", "optuna", "yfinance", "matplotlib", "pyarrow", "scikit-learn"]


def _ver(p):
    try:
        return metadata.version(p)
    except Exception:
        return None


def _sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def environment_metadata(P) -> dict:
    env = {"captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "python": sys.version.split()[0], "platform": platform.platform(),
           "os_release": _sh("cat /etc/os-release | grep PRETTY_NAME"),
           "cpu_model": _sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
           "logical_cpus": os.cpu_count(),
           "ram_gb": None, "gpu": None, "gpu_memory_mb": None, "cuda": None, "cudnn": None,
           "nvidia_driver": _sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
           "packages": {p: _ver(p) for p in PKGS},
           "patchtst_implementation": "transformers.PatchTSTForPrediction (Hugging Face; IBM Research contribution)"}
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
    except Exception:
        pass
    try:
        import torch
        env["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_memory_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
            env["cuda"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    (P["metadata"] / "environment_metadata.json").write_text(json.dumps(env, indent=2))
    return env


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return np.nan


def run_latency(R, ticker="AAPL", window="primary"):
    import torch

    from . import arima_model, lstm_model, patchtst_model, prophet_model
    from .nn_training import fit
    from .preprocessing import build_xy, input_at, return_scale, train_val_anchors

    environment_metadata(R.P)          # records the hardware the timings refer to
    sp = R.split(ticker, window)
    n = C.LATENCY_N if not R.smoke else 20
    rows = []
    origins = sp.origins(1)
    # ---- ARIMA
    t0 = time.perf_counter()
    m = arima_model._auto(sp.logp[: sp.n_train], R.cfg.arima, R.cfg.seed)
    tf = time.perf_counter() - t0
    lat = arima_model.latency(m, n)
    rows.append({"model": "arima", "device": "cpu", "initial_fit_s": tf, "latency_total_ms": lat * 1e3 * C.LATENCY_N / n,
                 "latency_per_pred_ms": lat * 1e3 / n, "rss_mb": _rss_mb()})
    R.log(f"latency arima: fit {tf:.1f}s, {lat * 1e3 / n:.2f} ms/pred")
    # ---- Prophet (both configs)
    for name, pc in C.prophet_configs().items():
        df = pd.DataFrame({"ds": sp.dates[: sp.n_train], "y": sp.logp[: sp.n_train]})
        t0 = time.perf_counter()
        pm = prophet_model._fit(df, pc, R.cfg.seed)
        tf = time.perf_counter() - t0
        lat = prophet_model.latency(pm, sp.dates[sp.n_train:], n)
        rows.append({"model": f"prophet_{name}", "device": "cpu", "initial_fit_s": tf,
                     "latency_total_ms": lat * 1e3 * C.LATENCY_N / n, "latency_per_pred_ms": lat * 1e3 / n,
                     "rss_mb": _rss_mb()})
        R.log(f"latency prophet_{name}: fit {tf:.1f}s, {lat * 1e3 / n:.2f} ms/pred")
    # ---- neural
    tc = R.cfg.train
    for kind in ("lstm", "patchtst"):
        f = R.P["optuna"] / f"best_{kind}__{ticker}__{window}.json"
        if not f.exists():
            continue
        hp = json.loads(f.read_text())["params"]
        W = hp["window"]
        avail = sp.n_train
        s = return_scale(sp.logp[:avail])
        tr, va = train_val_anchors(avail, 1, W, tc.val_frac)
        path = kind == "patchtst"
        Xtr, ytr = build_xy(sp, tr, W, 1, s, path=path)
        Xva, yva = build_xy(sp, va, W, 1, s, path=path)
        trained = None                       # weights fitted on the first device
        for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
            if kind == "lstm":
                build = lambda: lstm_model.build(hp["hidden_units"], hp["num_layers"], hp["dropout"])
                fwd, lr = None, hp["learning_rate"]
            else:
                build = lambda: patchtst_model.build(W, hp["patch_length"], 1, R.cfg.patchtst)
                fwd, lr = patchtst_model.forward, R.cfg.patchtst.learning_rate
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if trained is not None:
                # When a GPU is present, training is timed on the GPU only; CPU inference
                # is then measured with the same trained weights moved to the CPU.
                model = trained.to(dev)
                tf = np.nan
            else:
                model, _ = fit(build, Xtr, ytr, Xva, yva, lr, tc, R.cfg.seed, dev, forward=fwd)
                tf = time.perf_counter() - t0
                trained = model
            nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
            X = input_at(sp, origins[np.arange(n) % len(origins)], W, s)
            ff = fwd or (lambda mm, x: mm(x))
            with torch.no_grad():
                xs = [torch.as_tensor(X[i:i + 1], device=dev) for i in range(n)]
                for i in range(5):
                    ff(model, xs[i]).cpu()              # warm-up
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for x in xs:
                    ff(model, x).cpu()
                if dev == "cuda":
                    torch.cuda.synchronize()
                lat = time.perf_counter() - t0
                tb = time.perf_counter()
                ff(model, torch.as_tensor(X, device=dev)).cpu()
                if dev == "cuda":
                    torch.cuda.synchronize()
                lat_b = time.perf_counter() - tb
            rows.append({"model": kind, "device": dev, "initial_fit_s": tf,
                         "latency_total_ms": lat * 1e3 * C.LATENCY_N / n,
                         "latency_per_pred_ms": lat * 1e3 / n,
                         "batched_1000_ms": lat_b * 1e3 * C.LATENCY_N / n, "n_params": nparams,
                         "gpu_peak_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else np.nan,
                         "rss_mb": _rss_mb()})
            R.log(f"latency {kind}/{dev}: fit {tf}s, {lat * 1e3 / n:.3f} ms/pred")
    out = pd.DataFrame(rows)
    out.insert(0, "ticker", ticker)
    out.to_csv(R.P["metrics"] / "latency_raw.csv", index=False)
