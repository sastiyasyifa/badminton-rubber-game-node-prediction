from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
PHASES = {
    "train": (["train"], ["train"]),
    "val": (["train", "val"], ["train"]),
    "test": (["train", "val", "test"], ["train", "val"]),
}


def parse_round(label):
    if "Group" in label:
        return 0, 1, 0.0
    if label in ("R1", "R2", "R3"):
        return 0, 1, int(label[1]) / 10
    table = {
        "R64": 1, "R32": 2, "R16": 3, "Round of 16": 3, "QF": 4,
        "Quarterfinals": 4, "SF": 5, "Semi-finals": 5, "3/4": 5, "Final": 6,
    }
    stage = table[label]
    return stage, 0, 5.5 if label == "3/4" else float(stage)


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"match_code": str})
    for i in ("1", "2"):
        df[f"p{i}"] = df[f"player{i}"].str.strip().str.lower()
    df = df[df["p1"] != df["p2"]]
    df = df.drop_duplicates(["tournament_id", "event", "round", "p1", "p2"]).copy()
    for c in ("country1", "country2", "country_host"):
        df[c] = df[c].fillna("UNK").str.strip().str.upper()

    df[["tahap", "is_group", "order"]] = [parse_round(r) for r in df["round"]]
    df["match_uid"] = df["tournament_id"].astype(str) + "_" + df["match_code"]
    assert df["match_uid"].is_unique
    return fix_time(df)


def fix_time(df):
    t = pd.to_datetime(df["match_time"])
    day = t.dt.normalize()
    midnight = t == day
    mixed = midnight.groupby([df["tournament_id"], day]).transform("any")
    df["t"] = t.where(~mixed, day)

    last, fixed = {}, {}
    for r in df.sort_values(["tournament_id", "order", "t", "match_uid"]).itertuples():
        keys = [(r.tournament_id, r.p1), (r.tournament_id, r.p2)]
        prev = [last[k] + pd.Timedelta(minutes=1) for k in keys if k in last]
        fixed[r.Index] = max([r.t, *prev])
        for k in keys:
            last[k] = fixed[r.Index]
    df["t"] = pd.Series(fixed)
    return df.sort_values(["t", "match_uid"]).reset_index(drop=True)


def add_split(df):
    g = df.groupby("tournament_id")["t"].agg(["min", "size"]).sort_values("min")
    mid = (g["size"].cumsum() - g["size"] / 2) / len(df)
    split = pd.Series(
        np.select([mid <= 0.70, mid <= 0.85], ["train", "val"], "test"),
        index=g.index,
    )
    df["split"] = df["tournament_id"].map(split)
    return df


if __name__ == "__main__":
    df = add_split(load("data/badminton-match.csv"))
    print(len(df), df["split"].value_counts().to_dict())
    assert df.groupby("tournament_id")["split"].nunique().max() == 1
    long = df.melt(["tournament_id", "t"], ["p1", "p2"])
    assert not long.duplicated(["tournament_id", "value", "t"]).any(), "a player has two matches at one minute"
    print("data.py self-check ok")
