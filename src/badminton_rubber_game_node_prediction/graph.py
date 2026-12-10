"""Knowledge graph per phase (inductive): HeteroData + temporal neighbor loader.

Node types: player, match, tournament, tier, country.
Relations (each with a manual reverse): played, part_of, has_tier, hosted_in, represents.

Phase graphs hold the matches of that phase and earlier splits only, so val/test
matches do not exist while training. Static nodes (player, tournament, tier,
country) use global ids so indices are stable across phases; a player or
tournament gets the time its first draw became public, so temporal sampling
never reaches one from the future.
"""

from __future__ import annotations

import os

import numpy as np
import polars as pl
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from .data import SPLITS
from .features import build_features, visible_for_phase

PLAYED = ("player", "played", "match")
REV_PLAYED = ("match", "rev_played", "player")
EDGE_TYPES = [
    PLAYED, REV_PLAYED,
    ("match", "part_of", "tournament"), ("tournament", "rev_part_of", "match"),
    ("tournament", "has_tier", "tier"), ("tier", "rev_has_tier", "tournament"),
    ("tournament", "hosted_in", "country"), ("country", "rev_hosted_in", "tournament"),
    ("player", "represents", "country"), ("country", "rev_represents", "player"),
]
# Neighbours sampled per hop, keyed by edge type (message src -> dst).
FANOUT = {et: -1 for et in EDGE_TYPES}
FANOUT[REV_PLAYED] = 10                                # a player's 10 most recent matches
for hub in [("match", "part_of", "tournament"), ("tournament", "has_tier", "tier"),
            ("tournament", "hosted_in", "country"), ("player", "represents", "country")]:
    FANOUT[hub] = 20                                   # cap hubs


def _index(values) -> dict:
    return {v: i for i, v in enumerate(sorted(set(values)))}


def _day(minutes: np.ndarray) -> np.ndarray:
    """Start of the day, minus one minute: when a draw is public."""
    return (minutes // 1440) * 1440 - 1


def build_graph(df: pl.DataFrame, phase: str) -> HeteroData:
    """Graph for `phase` in {'train','val','test'} from the full cleaned frame `df`."""
    present = df.filter(pl.col("split").is_in(SPLITS[: SPLITS.index(phase) + 1]))
    split = present["split"].to_numpy()
    mx, sx = build_features(present, visible_for_phase(split, phase))

    players = _index(df["p1"].to_list() + df["p2"].to_list())
    tours = _index(df["tournament_id"].to_list())
    tiers = _index(df["category"].to_list())
    countries = _index(df["country1"].to_list() + df["country2"].to_list() + df["country_host"].to_list())

    # Static node attributes from the full frame: all public before the draw.
    tour = (df.group_by("tournament_id").agg(
        pl.col("time").min().alias("start"), pl.col("category").first(), pl.col("country_host").first(),
        pl.col("is_kualifikasi").max(), (pl.len() + 1).log(2).alias("log_draw"))
        .with_columns(pl.col("tournament_id").replace_strict(tours).alias("idx")).sort("idx"))
    long = pl.concat([
        df.select(pl.col("p1").alias("p"), pl.col("country1").alias("c"), "tournament_id", "time", "is_female"),
        df.select(pl.col("p2").alias("p"), pl.col("country2").alias("c"), "tournament_id", "time", "is_female"),
    ]).sort("time")
    first = (long.group_by("p", maintain_order=True).first()
             .join(tour.select("tournament_id", "start"), on="tournament_id")
             .with_columns(pl.col("p").replace_strict(players).alias("idx")).sort("idx"))

    g = HeteroData()
    g["player"].x = torch.tensor(first["is_female"].to_numpy(), dtype=torch.float32)[:, None]
    g["player"].time = torch.tensor(_day(first["start"].to_numpy()))
    g["tournament"].x = torch.tensor(tour.select("is_kualifikasi", "log_draw").to_numpy(), dtype=torch.float32)
    g["tournament"].time = torch.tensor(_day(tour["start"].to_numpy()))
    for name, vocab in (("tier", tiers), ("country", countries)):
        g[name].x = torch.arange(len(vocab))           # ids for nn.Embedding (closed sets)
        g[name].time = torch.zeros(len(vocab), dtype=torch.long)
    g["match"].x = torch.from_numpy(mx)
    g["match"].time = torch.tensor(present["time"].to_numpy())
    g["match"].y = torch.tensor(present["y"].to_numpy(), dtype=torch.float32)
    g["match"].split = torch.tensor([SPLITS.index(s) for s in split])

    n = present.height
    m_idx = torch.arange(n)
    p_idx = torch.tensor([[players[a], players[b]] for a, b in zip(present["p1"], present["p2"])])
    t_idx = torch.tensor(present["tournament_id"].replace_strict(tours).to_numpy())
    tour_idx = torch.tensor(tour["idx"].to_numpy())
    edges = {
        PLAYED: (torch.stack([p_idx.reshape(-1), m_idx.repeat_interleave(2)]),
                 torch.from_numpy(sx.reshape(n * 2, -1))),
        ("match", "part_of", "tournament"): (torch.stack([m_idx, t_idx]), None),
        ("tournament", "has_tier", "tier"): (
            torch.stack([tour_idx, torch.tensor(tour["category"].replace_strict(tiers).to_numpy())]), None),
        ("tournament", "hosted_in", "country"): (
            torch.stack([tour_idx, torch.tensor(tour["country_host"].replace_strict(countries).to_numpy())]), None),
        # nationality at first appearance (public, stable across phases)
        ("player", "represents", "country"): (
            torch.stack([torch.tensor(first["idx"].to_numpy()),
                         torch.tensor(first["c"].replace_strict(countries).to_numpy())]), None),
    }
    for (src, rel, dst), (ei, ea) in edges.items():
        g[src, rel, dst].edge_index = ei
        g[dst, f"rev_{rel}", src].edge_index = ei.flip(0)
        if ea is not None:
            g[src, rel, dst].edge_attr = ea
            g[dst, f"rev_{rel}", src].edge_attr = ea
    return g


def make_loader(g: HeteroData, split_name: str, k: int, batch_size: int = 256, shuffle: bool = False) -> NeighborLoader:
    """Temporal loader over the matches of `split_name`; neighbours strictly earlier than each seed."""
    seeds = (g["match"].split == SPLITS.index(split_name)).nonzero().view(-1)
    return NeighborLoader(
        g, num_neighbors={et: [f] * k for et, f in FANOUT.items()},
        input_nodes=("match", seeds), input_time=g["match"].time[seeds] - 1,
        time_attr="time", temporal_strategy="last", batch_size=batch_size, shuffle=shuffle,
    )


def export_neo4j(df: pl.DataFrame, uri: str | None = None, user: str | None = None,
                 password: str | None = None) -> None:
    """Optional: write the full KG to Neo4j for exploration with Cypher (credentials via env)."""
    from neo4j import GraphDatabase

    uri = uri or os.environ["NEO4J_URI"]
    auth = (user or os.environ.get("NEO4J_USER", "neo4j"), password or os.environ["NEO4J_PASSWORD"])
    rows = df.select("match_id", "tournament_id", "tournament", "category", "country_host", "event", "round",
                     "match_time", "p1", "p2", "country1", "country2", "y", "split").with_columns(
        pl.col("match_time").cast(pl.String)).to_dicts()
    query = """
    UNWIND $rows AS r
    MERGE (t:Tournament {id: r.tournament_id}) SET t.name = r.tournament
    MERGE (tier:Tier {name: r.category}) MERGE (t)-[:HAS_TIER]->(tier)
    MERGE (h:Country {code: r.country_host}) MERGE (t)-[:HOSTED_IN]->(h)
    MERGE (m:Match {id: r.match_id})
      SET m.event = r.event, m.round = r.round, m.time = r.match_time, m.is_rubber = r.y, m.split = r.split
    MERGE (m)-[:PART_OF]->(t)
    WITH r, m
    UNWIND [[r.p1, r.country1], [r.p2, r.country2]] AS pc
    MERGE (p:Player {key: pc[0]})
    MERGE (c:Country {code: pc[1]}) MERGE (p)-[:REPRESENTS]->(c)
    MERGE (p)-[:PLAYED]->(m)
    """
    with GraphDatabase.driver(uri, auth=auth) as driver:
        for i in range(0, len(rows), 1000):
            driver.execute_query(query, rows=rows[i:i + 1000])


if __name__ == "__main__":
    from .data import clean, synthetic_matches

    df = clean(synthetic_matches())
    g = build_graph(df, "train")
    assert (g["match"].split == 0).all(), "train graph must not contain val/test matches"
    batch = next(iter(make_loader(g, "train", k=3, batch_size=64)))
    print(g)
    print(batch)
    print("graph.py self-check ok")
