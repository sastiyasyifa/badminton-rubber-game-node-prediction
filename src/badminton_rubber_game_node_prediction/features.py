from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .data import PHASES, add_split, load

MATCH_PRE = ["tahap", "is_group", "is_female", "n_home", "same_country",
             "abs_elo_diff_z", "h2h_log_n", "h2h_known", "h2h_rubber_rate",
             "abs_pt_share_diff", "h2h_margin_z", "h2h_close_rate"]
MATCH_OUT = ["label_known", "is_rubber", "duration_z", "duration_known", "margin_z", "close_frac"]
SIDE_PRE = ["at_home", "elo_z", "log_n_prev", "has_history", "rest_z", "known_frac",
            "win_rate", "rubber_rate", "n_match_14d", "rubber_rate_last10", "elo_change_last10",
            "pt_share", "pt_share_last10", "game_win_rate", "close_rate", "close_rate_last10",
            "min_per_game_z_last10"]
SIDE_OUT = ["label_known", "won", "pt_share_out"]

MATCH_PROPS = MATCH_PRE + MATCH_OUT + ["y", "split", "round", "event"]
PLAYED_PROPS = SIDE_PRE + SIDE_OUT


def build_features(df, visible):
    elo = defaultdict(lambda: 1500.0)
    times = defaultdict(list)
    seen = defaultdict(list)
    h2h = defaultdict(lambda: [0, 0, 0, 0.0, 0, 0])
    rows = []

    for t, group in df.groupby("t", sort=True):
        for r in group.itertuples():
            pair = h2h[frozenset((r.p1, r.p2))]
            row = {
                "idx": r.Index,
                "h2h_log_n": np.log1p(pair[0]),
                "h2h_known": int(pair[1] > 0),
                "h2h_rubber_rate": pair[2] / pair[1] if pair[1] else 0.0,
                "h2h_margin": pair[3] / pair[5] if pair[1] else np.nan,
                "h2h_close_rate": pair[4] / pair[5] if pair[1] else 0.0,
                "abs_elo_diff": abs(elo[r.p1] - elo[r.p2]),
            }
            for s, p, country in (("p1", r.p1, r.country1), ("p2", r.p2, r.country2)):
                past, vis = times[p], seen[p]
                n, last10 = len(past), deque(vis, maxlen=10)
                n14 = 0
                mpg = [v[7] for v in last10 if not np.isnan(v[7])]
                for x in reversed(past):
                    if t - x > pd.Timedelta(days=14):
                        break
                    n14 += 1
                row.update({
                    f"{s}_at_home": int(country == r.country_host),
                    f"{s}_elo": elo[p],
                    f"{s}_log_n_prev": np.log1p(n),
                    f"{s}_has_history": int(n > 0),
                    f"{s}_rest": (t - past[-1]).total_seconds() / 86400 if n else np.nan,
                    f"{s}_known_frac": len(vis) / n if n else 0.0,
                    f"{s}_win_rate": np.mean([v[0] for v in vis]) if vis else 0.0,
                    f"{s}_rubber_rate": np.mean([v[1] for v in vis]) if vis else 0.0,
                    f"{s}_n_match_14d": n14,
                    f"{s}_rubber_rate_last10":
                        np.mean([v[1] for v in last10]) if vis else 0.0,
                    f"{s}_elo_change_last10": elo[p] - last10[0][2] if vis else 0.0,
                    f"{s}_pt_share": np.mean([v[3] for v in vis]) if vis else 0.5,
                    f"{s}_pt_share_last10": np.mean([v[3] for v in last10]) if vis else 0.5,
                    f"{s}_game_win_rate": sum(v[4] for v in vis) / sum(v[5] for v in vis) if vis else 0.5,
                    f"{s}_close_rate": sum(v[6] for v in vis) / sum(v[5] for v in vis) if vis else 0.0,
                    f"{s}_close_rate_last10":
                        sum(v[6] for v in last10) / sum(v[5] for v in last10) if vis else 0.0,
                    f"{s}_min_per_game_last10": np.mean(mpg) if mpg else np.nan,
                })
            rows.append(row)

        for r in group.itertuples():
            pair = h2h[frozenset((r.p1, r.p2))]
            pair[0] += 1
            times[r.p1].append(t)
            times[r.p2].append(t)
            if r.split not in visible:
                continue
            rubber, won1 = int(r.jumlah_set == 3), int(r.winner_side == 1)
            n_games, share1 = r.jumlah_set, r.pts1 / (r.pts1 + r.pts2)
            games1 = 2 if won1 else n_games - 2
            mpg_now = r.duration_min / n_games
            r1, r2 = elo[r.p1], elo[r.p2]
            delta = 32 * (won1 - 1 / (1 + 10 ** ((r2 - r1) / 400)))
            elo[r.p1], elo[r.p2] = r1 + delta, r2 - delta
            seen[r.p1].append((won1, rubber, r1, share1, games1, n_games, r.close_games, mpg_now))
            seen[r.p2].append((1 - won1, rubber, r2, 1 - share1, n_games - games1, n_games, r.close_games, mpg_now))
            pair[1] += 1
            pair[2] += rubber
            pair[3] += r.margin_mean * n_games
            pair[4] += r.close_games
            pair[5] += n_games

    return df.join(pd.DataFrame(rows).set_index("idx"))


def prepare(path, phase):
    in_graph, visible = PHASES[phase]
    df = add_split(load(path))
    df = build_features(df[df["split"].isin(in_graph)].copy(), visible)
    train = df[df["split"] == "train"]

    def z(cols, name):
        ref = pd.concat([train[c] for c in cols])
        for c, out in zip(cols, name):
            df[out] = ((df[c] - ref.mean()) / ref.std()).fillna(0.0)

    z(["p1_elo", "p2_elo"], ["p1_elo_z", "p2_elo_z"])
    z(["p1_rest", "p2_rest"], ["p1_rest_z", "p2_rest_z"])
    z(["abs_elo_diff"], ["abs_elo_diff_z"])
    z(["duration_min"], ["duration_z"])
    z(["h2h_margin"], ["h2h_margin_z"])
    z(["margin_mean"], ["margin_z"])
    z(["p1_min_per_game_last10", "p2_min_per_game_last10"],
      ["p1_min_per_game_z_last10", "p2_min_per_game_z_last10"])

    known = df["split"].isin(visible)
    df["label_known"] = known.astype(int)
    df["y"] = (df["jumlah_set"] == 3).astype(int)
    df["is_rubber"] = df["y"] * known
    df["duration_known"] = (known & df["duration_min"].notna()).astype(int)
    df["duration_z"] = df["duration_z"] * df["duration_known"]
    df["margin_z"] = df["margin_z"] * known
    df["close_frac"] = df["close_games"] / df["jumlah_set"] * known
    share1 = df["pts1"] / (df["pts1"] + df["pts2"])
    df["p1_pt_share_out"] = share1 * known
    df["p2_pt_share_out"] = (1 - share1) * known
    df["abs_pt_share_diff"] = (df["p1_pt_share"] - df["p2_pt_share"]).abs()
    df["h2h_margin_z"] = df["h2h_margin_z"] * df["h2h_known"]
    df["p1_won"] = ((df["winner_side"] == 1) & known).astype(int)
    df["p2_won"] = ((df["winner_side"] == 2) & known).astype(int)

    df["p1_label_known"] = df["p2_label_known"] = df["label_known"]

    df["is_female"] = (df["event"] == "WS").astype(int)
    df["n_home"] = df["p1_at_home"] + df["p2_at_home"]
    df["same_country"] = (df["country1"] == df["country2"]).astype(int)

    draw = {}
    for tid, g in df.groupby("tournament_id"):
        sizes = []
        for _, e in g.groupby("event"):
            first = e["round"].map({"R64": 64, "R32": 32, "R16": 16}).max()
            if e["is_group"].any() or pd.isna(first):
                first = len(set(e["p1"]) | set(e["p2"]))
            sizes.append(first)
        draw[tid] = float(np.log2(max(sizes)))
    df["log_draw_size"] = df["tournament_id"].map(draw)
    df["has_group"] = df.groupby("tournament_id")["is_group"].transform("max")
    df["tournament_time"] = (
        df.groupby("tournament_id")["t"].transform("min").dt.normalize()
        - pd.Timedelta(minutes=1)
    )
    return df
