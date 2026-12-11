from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from .data import SPLITS, add_split, load
from .features import MATCH_OUT, MATCH_PRE, SIDE_OUT, SIDE_PRE, prepare

DATA = Path(__file__).resolve().parents[2] / "data" / "badminton-match.csv"

PLAYED = ("player", "played", "match")
REV_PLAYED = ("match", "rev_played", "player")
EDGE_TYPES = [
    PLAYED, REV_PLAYED,
    ("match", "part_of", "tournament"), ("tournament", "rev_part_of", "match"),
    ("tournament", "has_tier", "tier"), ("tier", "rev_has_tier", "tournament"),
    ("tournament", "hosted_in", "country"), ("country", "rev_hosted_in", "tournament"),
    ("player", "represents", "country"), ("country", "rev_represents", "player"),
]
FANOUT = {et: -1 for et in EDGE_TYPES}
FANOUT[REV_PLAYED] = 10
for hub in [("match", "part_of", "tournament"), ("tournament", "has_tier", "tier"),
            ("tournament", "hosted_in", "country"), ("player", "represents", "country")]:
    FANOUT[hub] = 20


def minutes(t) -> np.ndarray:
    return ((pd.Series(t) - pd.Timestamp(0)) // pd.Timedelta(minutes=1)).to_numpy(np.int64, copy=True)


def _index(values) -> dict:
    return {v: i for i, v in enumerate(sorted(set(values)))}


@cache
def base(path: str = str(DATA)) -> dict:
    df = add_split(load(path))
    tour = df.groupby("tournament_id").agg(start=("t", "min"), tier=("tier", "first"),
                                           host=("country_host", "first"))
    tour["time"] = tour["start"].dt.normalize() - pd.Timedelta(minutes=1)
    long = pd.concat([
        df[["p1", "country1", "tournament_id", "t", "event"]].set_axis(["p", "c", "tid", "t", "event"], axis=1),
        df[["p2", "country2", "tournament_id", "t", "event"]].set_axis(["p", "c", "tid", "t", "event"], axis=1),
    ]).sort_values("t", kind="stable")
    first = long.drop_duplicates("p").set_index("p").sort_index()
    first["time"] = first["tid"].map(tour["time"])
    return {
        "players": _index(first.index), "tours": _index(tour.index), "tiers": _index(tour["tier"]),
        "countries": _index(pd.concat([df["country1"], df["country2"], df["country_host"]])),
        "tour": tour.sort_index(), "first": first,
    }


def to_heterodata(df: pd.DataFrame, path: str = str(DATA)) -> HeteroData:
    b = base(path)
    players, tours, tiers, countries = b["players"], b["tours"], b["tiers"], b["countries"]
    tour, first = b["tour"], b["first"]
    present = df.groupby("tournament_id")[["has_group", "log_draw_size"]].first()

    g = HeteroData()
    g["player"].x = torch.tensor((first["event"] == "WS").to_numpy(), dtype=torch.float32)[:, None]
    g["player"].time = torch.from_numpy(minutes(first["time"]))
    g["tournament"].x = torch.tensor(present.reindex(tour.index).fillna(0.0).to_numpy(), dtype=torch.float32)
    g["tournament"].time = torch.from_numpy(minutes(tour["time"]))
    for name, vocab in (("tier", tiers), ("country", countries)):
        g[name].x = torch.arange(len(vocab))
        g[name].time = torch.zeros(len(vocab), dtype=torch.long)
    g["match"].x = torch.tensor(df[MATCH_PRE + MATCH_OUT].to_numpy(np.float32))
    g["match"].time = torch.from_numpy(minutes(df["t"]))
    g["match"].y = torch.tensor(df["y"].to_numpy(), dtype=torch.float32)
    g["match"].split = torch.tensor(df["split"].map(SPLITS.index).to_numpy())

    n = len(df)
    m_idx = torch.arange(n)
    p_idx = torch.tensor(np.stack([df["p1"].map(players), df["p2"].map(players)], 1))
    side = np.stack([df[[f"p{i}_{c}" for c in SIDE_PRE + SIDE_OUT]].to_numpy(np.float32) for i in (1, 2)], 1)
    tour_idx = torch.arange(len(tour))
    edges = {
        PLAYED: (torch.stack([p_idx.reshape(-1), m_idx.repeat_interleave(2)]),
                 torch.from_numpy(side.reshape(2 * n, -1))),
        ("match", "part_of", "tournament"): (torch.stack([m_idx, torch.tensor(df["tournament_id"].map(tours).to_numpy())]), None),
        ("tournament", "has_tier", "tier"): (torch.stack([tour_idx, torch.tensor(tour["tier"].map(tiers).to_numpy())]), None),
        ("tournament", "hosted_in", "country"): (torch.stack([tour_idx, torch.tensor(tour["host"].map(countries).to_numpy())]), None),
        ("player", "represents", "country"): (
            torch.stack([torch.arange(len(first)), torch.tensor(first["c"].map(countries).to_numpy())]), None),
    }
    for (src, rel, dst), (ei, ea) in edges.items():
        g[src, rel, dst].edge_index = ei
        g[dst, f"rev_{rel}", src].edge_index = ei.flip(0)
        if ea is not None:
            g[src, rel, dst].edge_attr = ea
            g[dst, f"rev_{rel}", src].edge_attr = ea
    return g


def load_phase(phase: str, source: str = "heterodata", path: str = str(DATA), driver=None) -> HeteroData:
    df = prepare(path, phase)
    if source == "neo4j":
        from .neo4j_io import import_graph, read_graph

        import_graph(df, driver=driver, reset=True)
        df = read_graph(driver, phase)
    elif source != "heterodata":
        raise ValueError(f"unknown source {source!r}")
    return to_heterodata(df, path)


def make_loader(g: HeteroData, split_name: str, k: int, batch_size: int = 256, shuffle: bool = False) -> NeighborLoader:
    seeds = (g["match"].split == SPLITS.index(split_name)).nonzero().view(-1)
    return NeighborLoader(
        g, num_neighbors={et: [f] * k for et, f in FANOUT.items()},
        input_nodes=("match", seeds), input_time=g["match"].time[seeds] - 1,
        time_attr="time", temporal_strategy="last", batch_size=batch_size, shuffle=shuffle,
    )


if __name__ == "__main__":
    g = load_phase("train")
    assert (g["match"].split == 0).all(), "train graph must not contain val/test matches"
    batch = next(iter(make_loader(g, "train", k=3, batch_size=64)))
    print(g)
    print("graph.py self-check ok")
