"""Point-in-time (as-of) features and the masked outcome block.

Rule: a match at time t only uses matches with time < t. Facts that are public
before a match (it took place, when, against whom) are always usable; outcomes
(winner, rubber, duration) only when the earlier match is `visible`.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import polars as pl

ELO_START, ELO_K = 1500.0, 32.0
REST_CAP_DAYS = 365.0

# Match node: pre-match block, then outcome block (masked unless visible).
MATCH_PRE = ["tahap", "is_kualifikasi", "is_female", "n_home", "n_seeded",
             "h2h_log_n", "h2h_known", "h2h_rubber_rate"]
MATCH_OUT = ["label_known", "is_rubber", "duration_z"]
# PLAYED edge (one per side): pre-match player state, then outcome block.
SIDE_PRE = ["is_seeded", "seed_inv", "at_home", "elo_z", "log_n_prev", "has_history",
            "rest_z", "known_frac", "win_rate", "rubber_rate"]
SIDE_OUT = ["label_known", "won"]


def build_features(df: pl.DataFrame, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (match_x [n, |MATCH_PRE|+|MATCH_OUT|], side_x [n, 2, |SIDE_PRE|+|SIDE_OUT|]).

    `df` must be sorted by time. `visible[i]` says whether match i's outcome may be
    used as history and shown in its own outcome block. z-scores use train rows only.
    """
    n = df.height
    t = df["time"].to_numpy()
    p = np.stack([df["p1"].to_numpy(), df["p2"].to_numpy()], axis=1)
    country = np.stack([df["country1"].to_numpy(), df["country2"].to_numpy()], axis=1)
    host = df["country_host"].to_numpy()
    seed = np.stack([df["seed1"].to_numpy(), df["seed2"].to_numpy()], axis=1).astype(float)
    y = df["y"].to_numpy()
    win_side = df["winner_side"].to_numpy()
    tahap, qual, female = (df[c].to_numpy() for c in ("tahap", "is_kualifikasi", "is_female"))
    is_train = (df["split"] == "train").to_numpy()

    elo = defaultdict(lambda: ELO_START)
    n_prev, n_known, n_won, n_rubber = (defaultdict(int) for _ in range(4))
    last_t: dict[str, int] = {}
    h2h_n, h2h_known, h2h_rubber = (defaultdict(int) for _ in range(3))

    m = np.zeros((n, len(MATCH_PRE)))
    s = np.zeros((n, 2, len(SIDE_PRE)))
    start = 0
    while start < n:  # one block of identical timestamps at a time -> strict "< t"
        end = start
        while end < n and t[end] == t[start]:
            end += 1
        for i in range(start, end):
            pair = tuple(sorted(p[i]))
            hk = h2h_known[pair]
            m[i] = [tahap[i], qual[i], female[i],
                    (country[i] == host[i]).sum(), (~np.isnan(seed[i])).sum(),
                    math.log1p(h2h_n[pair]), float(hk > 0), h2h_rubber[pair] / hk if hk else 0.0]
            for side in range(2):
                q = p[i, side]
                k, prev = n_known[q], n_prev[q]
                rest = (t[i] - last_t[q]) / 1440 if q in last_t else REST_CAP_DAYS
                sd = seed[i, side]
                s[i, side] = [float(not np.isnan(sd)), 0.0 if np.isnan(sd) else 1.0 / sd,
                              float(country[i, side] == host[i]), elo[q],
                              math.log1p(prev), float(prev > 0), min(rest, REST_CAP_DAYS),
                              k / prev if prev else 0.0,
                              n_won[q] / k if k else 0.0, n_rubber[q] / k if k else 0.0]
        for i in range(start, end):  # update history after the whole block
            pair = tuple(sorted(p[i]))
            h2h_n[pair] += 1
            for q in p[i]:
                n_prev[q] += 1
                last_t[q] = t[i]
            if not visible[i]:
                continue
            h2h_known[pair] += 1
            h2h_rubber[pair] += int(y[i])
            a, b = p[i]
            delta = ELO_K * (float(win_side[i] == 1) - 1.0 / (1.0 + 10 ** ((elo[b] - elo[a]) / 400)))
            elo[a] += delta
            elo[b] -= delta
            for side, q in enumerate(p[i]):
                n_known[q] += 1
                n_rubber[q] += int(y[i])
                n_won[q] += int(win_side[i] == side + 1)
        start = end

    # z-score with train statistics only
    for col in ("elo_z", "rest_z"):
        j = SIDE_PRE.index(col)
        ref = s[is_train, :, j]
        s[:, :, j] = (s[:, :, j] - ref.mean()) / (ref.std() + 1e-8)
    dur = df["duration_min"].fill_null(df["duration_min"].median()).to_numpy().astype(float)
    dur_z = (dur - dur[is_train].mean()) / (dur[is_train].std() + 1e-8)

    vis = visible.astype(float)
    m_out = np.stack([vis, vis * y, vis * dur_z], axis=1)
    won = np.stack([win_side == 1, win_side == 2], axis=1).astype(float)
    s_out = np.stack([np.repeat(vis[:, None], 2, axis=1), vis[:, None] * won], axis=2)
    return np.concatenate([m, m_out], 1).astype(np.float32), np.concatenate([s, s_out], 2).astype(np.float32)


def visible_for_phase(split: np.ndarray, phase: str) -> np.ndarray:
    """Outcomes usable as history: train phase -> train; val -> train; test -> train + val."""
    allowed = {"train": ["train"], "val": ["train"], "test": ["train", "val"]}[phase]
    return np.isin(split, allowed)


if __name__ == "__main__":
    from badminton_rubber_game_node_prediction.data import clean, synthetic_matches

    df = clean(synthetic_matches())
    split = df["split"].to_numpy()
    mx, sx = build_features(df, visible_for_phase(split, "val"))
    out = len(MATCH_PRE)
    assert (mx[split != "train", out:] == 0).all(), "val/test outcomes must be masked in val phase"
    assert (sx[split != "train"][:, :, len(SIDE_PRE):] == 0).all()
    mx_t, sx_t = build_features(df, visible_for_phase(split, "test"))
    assert np.allclose(mx[split == "train"], mx_t[split == "train"]), "train rows must not see later splits"
    assert np.allclose(sx[split == "train"], sx_t[split == "train"])
    assert (mx_t[split == "val", out] == 1).all()
    print(mx.shape, sx.shape, "features.py self-check ok")
