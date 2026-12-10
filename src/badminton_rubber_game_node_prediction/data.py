"""Load, clean, label and split BWF singles matches.

One row = one singles match. Output columns used downstream:
match_id, tournament_id, category, country_host, event, is_female, tahap,
is_kualifikasi, time (minutes since epoch), p1/p2 (player keys), country1/2,
seed1/2, y (1 = rubber), duration_min, winner_side, split (train/val/test).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import polars as pl

SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)


def player_key(name: str, event: str) -> str:
    """Event + sorted lowercase tokens: 'Leong Jun Hao' == 'jun hao leong'."""
    tokens = re.sub(r"[^\w\s-]", " ", name.lower()).replace("-", " ").split()
    return f"{event}:{' '.join(sorted(tokens))}"


def parse_round(raw: str) -> tuple[int, int]:
    """Round label -> (tahap = log2 players left, is_kualifikasi)."""
    s = raw.strip().upper()
    qual = int(s.startswith("Q") and s != "QF")
    core = re.sub(r"^(Q-|Q |QUAL(IFICATION)?\s*)", "", s) if qual else s
    named = {"F": 1, "FINAL": 1, "SF": 2, "SEMI FINAL": 2, "QF": 3, "QUARTER FINAL": 3}
    if core in named:
        return named[core], qual
    m = re.fullmatch(r"R(?:OUND OF )?(\d+)", core)
    if m and int(m.group(1)) >= 16:
        return int(math.log2(int(m.group(1)))), qual
    if re.fullmatch(r"(RR|GROUP|ROUND \d)", core):  # World Tour Finals groups, 8 players
        return 3, qual
    raise ValueError(f"Unknown round label {raw!r}: extend parse_round()")


def load_matches(path: str | Path) -> pl.DataFrame:
    """Read the preprocessed CSV and keep completed singles matches with a label."""
    raw = pl.read_csv(path, infer_schema_length=10_000)
    return clean(raw)


def clean(raw: pl.DataFrame) -> pl.DataFrame:
    df = raw.filter(
        (pl.col("score_status").str.to_lowercase() == "normal")
        & pl.col("jumlah_set").is_in([2, 3])
        & pl.col("event").is_in(["MS", "WS"])
    )
    rounds = [parse_round(r) for r in df["round"].to_list()]
    df = df.with_columns(
        pl.col("match_time").str.to_datetime(strict=False).alias("match_time"),
        pl.col("category").str.to_lowercase().str.strip_chars(),
        pl.Series("tahap", [r[0] for r in rounds], dtype=pl.Int8),
        pl.Series("is_kualifikasi", [r[1] for r in rounds], dtype=pl.Int8),
        (pl.col("event") == "WS").cast(pl.Int8).alias("is_female"),
        (pl.col("jumlah_set") == 3).cast(pl.Int8).alias("y"),
        pl.Series("p1", [player_key(n, e) for n, e in zip(df["player1"], df["event"])]),
        pl.Series("p2", [player_key(n, e) for n, e in zip(df["player2"], df["event"])]),
    )
    if df["match_time"].null_count():
        raise ValueError("match_time has unparsable values")
    df = df.with_columns(
        (pl.col("match_time").dt.epoch("s") // 60).alias("time"),
        pl.concat_str("tournament_id", "event", "match_code", separator="-").alias("match_id"),
    )
    dup = df["match_id"].is_duplicated().sum()
    if dup:
        raise ValueError(f"{dup} duplicated match_id rows")
    return df.sort("time", "match_id").pipe(chronological_split)


def chronological_split(df: pl.DataFrame) -> pl.DataFrame:
    """70:15:15 by time; whole tournaments stay in one split (ordered by start)."""
    starts = (
        df.group_by("tournament_id")
        .agg(pl.col("time").min().alias("start"), pl.len().alias("n"))
        .sort("start", "tournament_id")
    )
    frac = (starts["n"].cum_sum() - starts["n"] / 2) / starts["n"].sum()  # tournament midpoint
    cuts = np.cumsum(RATIOS)[:-1]
    idx = np.searchsorted(cuts, frac.to_numpy(), side="right")
    split = pl.DataFrame({"tournament_id": starts["tournament_id"], "split": [SPLITS[i] for i in idx]})
    return df.join(split, on="tournament_id", how="left")


def synthetic_matches(n_tournaments: int = 60, players_per_event: int = 48, seed: int = 0) -> pl.DataFrame:
    """Fake data with the real CSV schema, for tests and the demo mode of the notebooks.

    Latent strength drives winners; rubber is likelier when strengths are close,
    so a working model must reach ROC-AUC clearly above 0.5.
    """
    rng = np.random.default_rng(seed)
    countries = ["INA", "MAS", "THA", "JPN", "CHN", "DEN", "IND", "KOR"]
    categories = ["super 300", "super 500", "super 750", "super 1000"]
    rows, t0 = [], np.datetime64("2015-01-05T09:00")
    for event in ("MS", "WS"):
        strength = rng.normal(0, 1, players_per_event)
        nat = rng.choice(countries, players_per_event)
        for k in range(n_tournaments):
            strength += rng.normal(0, 0.05, players_per_event)  # slow drift over time
            start = t0 + np.timedelta64(14 * k, "D")
            host = countries[k % len(countries)]
            draw = list(rng.choice(players_per_event, 16, replace=False))
            seeds = {p: i + 1 for i, p in enumerate(sorted(draw, key=lambda p: -strength[p])[:4])}
            code = 0
            for day, rnd in enumerate(["R16", "QF", "SF", "F"]):
                nxt = []
                for a, b in zip(draw[::2], draw[1::2]):
                    code += 1
                    gap = strength[a] - strength[b]
                    rubber = rng.random() < 0.15 + 0.45 * math.exp(-abs(gap))
                    winner = a if rng.random() < 1 / (1 + math.exp(-1.5 * gap)) else b
                    nxt.append(winner)
                    when = start + np.timedelta64(day, "D") + np.timedelta64(int(code * 40), "m")
                    rows.append({
                        "year": int(str(start)[:4]), "tournament_id": 1000 + k,
                        "tournament": f"Synthetic Open {k}", "category": categories[k % 4],
                        "country_host": host, "event": event, "round": rnd, "match_code": code,
                        "match_time": str(when).replace("T", " ") + ":00",
                        "player1": f"player {event.lower()} {a}", "country1": nat[a], "seed1": seeds.get(a),
                        "player2": f"player {event.lower()} {b}", "country2": nat[b], "seed2": seeds.get(b),
                        "score": None, "jumlah_set": 3 if rubber else 2,
                        "winner_side": 1 if winner == a else 2,
                        "winner": f"player {event.lower()} {winner}", "score_status": "normal",
                        "duration_min": float(rng.normal(75 if rubber else 45, 8)),
                        "source_file": "synthetic",
                    })
                draw = nxt
    return pl.DataFrame(rows, infer_schema_length=None)


if __name__ == "__main__":
    df = clean(synthetic_matches())
    print(df["split"].value_counts().sort("split"))
    assert df.group_by("tournament_id").agg(pl.col("split").n_unique())["split"].max() == 1
    assert df.filter(pl.col("split") == "train")["time"].max() < df.filter(pl.col("split") == "test")["time"].min()
    assert parse_round("R32") == (5, 0) and parse_round("Q-R16") == (4, 1) and parse_round("F") == (1, 0)
    assert player_key("Leong Jun Hao", "MS") == player_key("jun hao leong", "MS")
    sample = load_matches("data/raw/bwf_preprocessed_sample.csv")
    print(sample.select("match_id", "tahap", "p1", "p2", "y", "split").head(3))
    print("data.py self-check ok")
