import os
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from badminton_rubber_game_node_prediction.data import add_split, load, parse_score
from badminton_rubber_game_node_prediction.features import MATCH_PRE, SIDE_PRE, prepare
from badminton_rubber_game_node_prediction.graph import DATA, PLAYED, load_phase, make_loader
from badminton_rubber_game_node_prediction.model import RubberGNN, mask_seeds

warnings.filterwarnings("ignore")
OUT = len(MATCH_PRE)
PRE_COLS = MATCH_PRE + [f"p{i}_{c}" for i in (1, 2) for c in SIDE_PRE]


@pytest.fixture(scope="module")
def csv(tmp_path_factory):
    raw = pd.read_csv(DATA, dtype={"match_code": str})
    first = raw.groupby("tournament_id")["match_time"].min().sort_values().index[:30]
    path = tmp_path_factory.mktemp("data") / "subset.csv"
    raw[raw["tournament_id"].isin(first)].to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def graphs(csv):
    return {p: load_phase(p, path=str(csv)) for p in ("train", "val", "test")}


def make_model(g, k=3):
    torch.manual_seed(0)
    return RubberGNN(g["match"].x.size(1), g[PLAYED].edge_attr.size(1),
                     g["tier"].num_nodes, g["country"].num_nodes, d=16, k=k).eval()


def synthetic_score(n_games, winner_side, rng):
    order = [True, True] if n_games == 2 else [True, False, True]
    games = []
    for winner_wins in order:
        w, l = 21, int(rng.integers(0, 20))
        a, b = (w, l) if winner_wins == (winner_side == 1) else (l, w)
        games.append(f"{a}-{b}")
    return ", ".join(games)


def test_parse_score_orientation_and_deuce():
    assert parse_score("21-18, 18-21, 21-11", 1) == [(21, 18), (18, 21), (21, 11)]
    assert parse_score("21-14, 21-12", 2) == [(14, 21), (12, 21)]
    assert parse_score("30-29, 15-21, 22-20", 1) == [(30, 29), (15, 21), (22, 20)]
    with pytest.raises(AssertionError):
        parse_score("21-18, 18-21", 1)


def test_full_data_scores_and_duplicates():
    df = load(DATA)
    games = [parse_score(s, w) for s, w in zip(df["score"], df["winner_side"])]
    assert (pd.Series([len(g) for g in games], index=df.index) == df["jumlah_set"]).all()
    pair = np.sort(df[["p1", "p2"]].to_numpy(), axis=1)
    key = df[["tournament_id", "event", "match_time"]].assign(a=pair[:, 0], b=pair[:, 1])
    assert not key.duplicated().any()


def test_phase_graphs_hold_only_allowed_matches(graphs):
    assert set(graphs["train"]["match"].split.tolist()) == {0}
    assert set(graphs["val"]["match"].split.tolist()) == {0, 1}
    assert set(graphs["test"]["match"].split.tolist()) == {0, 1, 2}


def test_outcomes_visible_only_from_allowed_splits(graphs):
    for phase, hidden in (("train", []), ("val", [1]), ("test", [2])):
        x, split = graphs[phase]["match"].x, graphs[phase]["match"].split
        for s in hidden:
            assert (x[split == s, OUT:] == 0).all(), f"{phase}: split {s} outcomes leak"
    x, split = graphs["test"]["match"].x, graphs["test"]["match"].split
    assert (x[split == 1, OUT] == 1).all(), "test phase must see val outcomes"


def test_features_ignore_hidden_outcomes(csv, tmp_path):
    raw = pd.read_csv(csv, dtype={"match_code": str})
    split = add_split(load(csv)).set_index("match_uid")["split"]
    uid = raw["tournament_id"].astype(str) + "_" + raw["match_code"]
    flip = uid.map(split).isin(["val", "test"])
    raw.loc[flip, "jumlah_set"] = 5 - raw.loc[flip, "jumlah_set"]
    raw.loc[flip, "winner_side"] = 3 - raw.loc[flip, "winner_side"]
    raw.loc[flip, "duration_min"] = 999.0
    rng = np.random.default_rng(0)
    raw.loc[flip, "score"] = [synthetic_score(n, w, rng)
                              for n, w in zip(raw.loc[flip, "jumlah_set"], raw.loc[flip, "winner_side"])]
    path = tmp_path / "flipped.csv"
    raw.to_csv(path, index=False)

    a, b = prepare(str(csv), "val"), prepare(str(path), "val")
    val = a["split"] == "val"
    assert val.any() and (a["match_uid"] == b["match_uid"]).all()
    assert np.allclose(a.loc[val, PRE_COLS].to_numpy(float), b.loc[val, PRE_COLS].to_numpy(float))


@pytest.mark.parametrize("phase", ["train", "val", "test"])
def test_neighbours_strictly_earlier_and_seed_masked(graphs, phase):
    g = graphs[phase]
    for batch in make_loader(g, phase, k=3, batch_size=128):
        b = batch["match"].batch_size
        seed_t = batch["match"].time[:b]
        sub = batch["match"].batch[b:]
        assert (batch["match"].time[b:] < seed_t[sub]).all(), "a neighbour is not earlier than its seed"
        x, ea = mask_seeds(batch)
        assert (x["match"][:b, OUT:] == 0).all()
        own = batch[PLAYED].edge_index[1] < b
        assert (ea[PLAYED][own, len(SIDE_PRE):] == 0).all()


def test_inductive_equivalence(graphs):
    model = make_model(graphs["train"])
    with torch.no_grad():
        a = torch.cat([model(b) for b in make_loader(graphs["train"], "train", k=3)])
        b = torch.cat([model(b) for b in make_loader(graphs["test"], "train", k=3)])
    assert torch.allclose(a, b, atol=1e-5)


def test_readout_symmetry(graphs):
    model = make_model(graphs["train"])
    h, zu, zv = torch.randn(3, 8, 16).unbind(0)
    assert (model.readout(h, zu, zv) - model.readout(h, zv, zu)).abs().max() < 1e-6


@pytest.mark.skipif(os.getenv("NEO4J_TEST") != "1",
                    reason="set NEO4J_TEST=1 to allow resetting the Neo4j database for this check")
def test_neo4j_source_matches_heterodata(csv, graphs):
    from badminton_rubber_game_node_prediction.neo4j_io import connect

    with connect() as driver:
        g = load_phase("val", source="neo4j", path=str(csv), driver=driver)
    ref = graphs["val"]
    assert torch.allclose(g["match"].x, ref["match"].x, atol=1e-6)
    assert torch.equal(g[PLAYED].edge_index, ref[PLAYED].edge_index)
    assert torch.allclose(g[PLAYED].edge_attr, ref[PLAYED].edge_attr, atol=1e-6)
