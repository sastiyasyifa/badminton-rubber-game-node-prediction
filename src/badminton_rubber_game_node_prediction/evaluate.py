"""Baselines B0-B2 on the same split and features, metrics with bootstrap CI."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import MATCH_PRE, SIDE_PRE, build_features, visible_for_phase
from .train import best_threshold

ELO = SIDE_PRE.index("elo_z")


def tabular_features(df: pl.DataFrame, phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Pre-match match features + symmetric (sum, |diff|) player features, rows of split `phase`.

    Same visibility rule as the GNN: train/val rows see train outcomes, test rows train + val.
    """
    split = df["split"].to_numpy()
    mx, sx = build_features(df, visible_for_phase(split, phase))
    side = sx[:, :, : len(SIDE_PRE)]
    x = np.concatenate([mx[:, : len(MATCH_PRE)], side.sum(1), np.abs(side[:, 0] - side[:, 1])], 1)
    rows = split == phase
    return x[rows], df["y"].to_numpy()[rows]


def baselines(df: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """{name: {'val': prob, 'test': prob}} for B0 majority, B1 |ΔElo| logistic, B2 tabular."""
    data = {s: tabular_features(df, s) for s in ("train", "val", "test")}
    elo_col = len(MATCH_PRE) + len(SIDE_PRE) + ELO  # |Δ elo_z|
    out = {"B0 prevalensi": {s: np.full(len(data[s][1]), data["train"][1].mean()) for s in ("val", "test")}}
    models = {
        "B1 logistik |ΔElo|": (make_pipeline(StandardScaler(), LogisticRegression()), [elo_col]),
        "B2 logistik tabular": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), slice(None)),
        "B2 GBDT tabular": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0), slice(None)),
    }
    for name, (model, cols) in models.items():
        model.fit(data["train"][0][:, cols], data["train"][1])
        out[name] = {s: model.predict_proba(data[s][0][:, cols])[:, 1] for s in ("val", "test")}
    return out


def metrics(y: np.ndarray, prob: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """ROC-AUC, Brier, F1 at a frozen threshold, each with a 95% bootstrap CI."""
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


def metrics_table(preds: dict[str, dict[str, np.ndarray]], y_val: np.ndarray, y_test: np.ndarray) -> pl.DataFrame:
    """One row per model; threshold picked on val (max F1), applied to test."""
    rows = []
    for name, p in preds.items():
        thr = best_threshold(p["val"], y_val)
        rows.append({"model": name, "threshold": thr, **metrics(y_test, p["test"], thr)})
    return pl.DataFrame(rows).sort("roc_auc", descending=True)
