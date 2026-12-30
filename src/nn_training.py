"""Shared PyTorch training loop (LSTM and PatchTST).

Adam, MSE loss, batch size 64, gradient-norm clipping 1.0, at most 100 epochs,
early stopping with patience 10 on a chronological validation block, best
validation-loss weights restored. Each call re-seeds and builds a fresh model
and a fresh optimiser, i.e. every (re)training starts from scratch.
"""
from __future__ import annotations

import os
import random
import time

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def torch():
    import torch as _t
    return _t


def device():
    t = torch()
    return "cuda" if t.cuda.is_available() else "cpu"


def set_seed(seed: int):
    t = torch()
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    if t.cuda.is_available():
        t.cuda.manual_seed_all(seed)
    try:
        t.use_deterministic_algorithms(True, warn_only=True)
        t.backends.cudnn.benchmark = False
    except Exception:
        pass


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def fit(build_fn, Xtr, ytr, Xva, yva, lr: float, tc, seed: int, dev: str | None = None,
        forward=None):
    """Train a freshly built model; returns (model, history dict)."""
    t = torch()
    dev = dev or device()
    set_seed(seed)
    model = build_fn().to(dev)
    fwd = forward or (lambda m, x: m(x))
    opt = t.optim.Adam(model.parameters(), lr=lr)
    lossf = t.nn.MSELoss()
    T = lambda a: t.as_tensor(a, dtype=t.float32, device=dev)
    Xtr_t, ytr_t, Xva_t, yva_t = T(Xtr), T(ytr), T(Xva), T(yva)
    g = t.Generator(device="cpu").manual_seed(seed)
    hist = {"train_loss": [], "val_loss": [], "val_dir_acc": []}
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    t0 = time.perf_counter()
    n = len(ytr_t)
    for ep in range(1, tc.max_epochs + 1):
        model.train()
        perm = t.randperm(n, generator=g).to(dev)     # shuffle within the training block only
        tot = 0.0
        for s in range(0, n, tc.batch_size):
            b = perm[s:s + tc.batch_size]
            if len(b) < 2:          # BatchNorm needs >1 sample
                continue
            opt.zero_grad(set_to_none=True)
            loss = lossf(fwd(model, Xtr_t[b]), ytr_t[b])
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with t.no_grad():
            pv = fwd(model, Xva_t)
            vl = lossf(pv, yva_t).item()
            last_p = pv if pv.ndim == 1 else pv[:, -1]
            last_y = yva_t if yva_t.ndim == 1 else yva_t[:, -1]
            vda = float(((last_p > 0) == (last_y > 0)).float().mean().item())
        hist["train_loss"].append(tot / max(n, 1))
        hist["val_loss"].append(vl)
        hist["val_dir_acc"].append(vda)
        if vl < best - 1e-9:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    hist.update(best_epoch=best_ep, epochs_run=ep, best_val_loss=float(best),
                n_train=int(n), n_val=int(len(yva_t)), train_time_s=time.perf_counter() - t0,
                n_params=count_params(model))
    return model, hist


def predict(model, X, dev=None, forward=None, batch=4096):
    t = torch()
    dev = dev or device()
    fwd = forward or (lambda m, x: m(x))
    out = []
    with t.no_grad():
        for s in range(0, len(X), batch):
            out.append(fwd(model, t.as_tensor(X[s:s + batch], dtype=t.float32, device=dev)).cpu().numpy())
    return np.concatenate(out, axis=0)
