"""Training loop, 16-run grid, temperature scaling and F1 threshold (all fitted on val)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import precision_recall_curve, roc_auc_score
from torch_geometric.data import HeteroData

from .graph import PLAYED, make_loader
from .model import RubberGNN

GRID = {"k": [2, 3], "d": [32, 64], "lr": [1e-3, 5e-3], "dropout": [0.1, 0.3]}


def build_model(g: HeteroData, k: int, d: int, dropout: float, message_passing: bool = True) -> RubberGNN:
    return RubberGNN(g["match"].x.size(1), g[PLAYED].edge_attr.size(1), g["tier"].num_nodes,
                     g["country"].num_nodes, d=d, k=k, dropout=dropout, message_passing=message_passing)


@torch.no_grad()
def predict(model: RubberGNN, g: HeteroData, split: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Logits and labels for the matches of `split`, in graph order."""
    model.eval()
    logits, ys = [], []
    for batch in make_loader(g, split, k=k, batch_size=512):
        logits.append(model(batch))
        ys.append(batch["match"].y[: batch["match"].batch_size])
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def train_one(graphs: dict[str, HeteroData], k: int, d: int, lr: float, dropout: float,
              message_passing: bool = True, epochs: int = 200, patience: int = 20,
              batch_size: int = 256, seed: int = 0, log=print) -> dict:
    """Train on G_train, early-stop on ROC-AUC of val matches in G_val."""
    torch.manual_seed(seed)
    model = build_model(graphs["train"], k, d, dropout, message_passing)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loader = make_loader(graphs["train"], "train", k=k, batch_size=batch_size, shuffle=True)
    n_train = int((graphs["train"]["match"].split == 0).sum())
    best, best_state, wait, history = -math.inf, None, 0, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in loader:
            b = batch["match"].batch_size
            loss = loss_fn(model(batch), batch["match"].y[:b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * b
        val_logit, val_y = predict(model, graphs["val"], "val", k)
        auc = roc_auc_score(val_y, val_logit)
        history.append({"epoch": epoch, "train_loss": total / n_train, "val_auc": auc})
        if auc > best:
            best, wait = auc, 0
            best_state = {n: t.detach().clone() for n, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    log(f"k={k} d={d} lr={lr} dropout={dropout} mp={message_passing}: val AUC {best:.4f} ({epoch + 1} epochs)")
    return {"model": model, "val_auc": best, "history": history,
            "config": {"k": k, "d": d, "lr": lr, "dropout": dropout, "message_passing": message_passing}}


def tune(graphs: dict[str, HeteroData], grid: dict = GRID, **kw) -> list[dict]:
    """All grid combinations, best (highest val AUC) first."""
    keys = list(grid)
    runs = [train_one(graphs, **dict(zip(keys, vals)), **kw) for vals in itertools.product(*grid.values())]
    return sorted(runs, key=lambda r: -r["val_auc"])


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """T minimising val NLL of sigmoid(logit / T) (Guo et al., 2017). Ranking, so AUC, unchanged."""
    def nll(log_t):
        z = logits / math.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    return math.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)


def best_threshold(prob: np.ndarray, y: np.ndarray) -> float:
    """Threshold with maximum F1 on val; then frozen for test."""
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
