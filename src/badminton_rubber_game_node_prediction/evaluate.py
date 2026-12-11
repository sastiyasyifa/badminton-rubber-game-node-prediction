from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

from .train import best_threshold


def b0(prior: float, n: int) -> np.ndarray:
    return np.full(n, prior)


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    fns = {"roc_auc": lambda yy, pp: roc_auc_score(yy, pp),
           "brier": lambda yy, pp: brier_score_loss(yy, pp),
           "f1": lambda yy, pp: f1_score(yy, pp >= threshold, zero_division=0)}
    res = {}
    for name, fn in fns.items():
        boot = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                boot.append(fn(y[i], prob[i]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[name], res[f"{name}_lo"], res[f"{name}_hi"] = fn(y, prob), lo, hi
    return res


def metrics_table(preds: dict[str, dict[str, np.ndarray]], y_val: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        thr = best_threshold(p["val"], y_val)
        rows.append({"model": name, "threshold": thr, **metrics(y_test, p["test"], thr)})
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False, ignore_index=True)


def paired_delta_auc(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": roc_auc_score(y, a) - roc_auc_score(y, b), "lo": lo, "hi": hi}
