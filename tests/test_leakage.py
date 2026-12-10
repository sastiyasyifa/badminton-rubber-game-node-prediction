"""Leakage and design guarantees, checked on synthetic data with the real schema."""

import warnings

import pytest
import torch

from badminton_rubber_game_node_prediction.data import clean, synthetic_matches
from badminton_rubber_game_node_prediction.features import MATCH_PRE, SIDE_PRE
from badminton_rubber_game_node_prediction.graph import PLAYED, build_graph, make_loader
from badminton_rubber_game_node_prediction.model import RubberGNN, mask_seeds

warnings.filterwarnings("ignore")
OUT = len(MATCH_PRE)


@pytest.fixture(scope="module")
def df():
    return clean(synthetic_matches(n_tournaments=30))


@pytest.fixture(scope="module")
def graphs(df):
    return {p: build_graph(df, p) for p in ("train", "val", "test")}


def make_model(g, k=3):
    torch.manual_seed(0)
    return RubberGNN(g["match"].x.size(1), g[PLAYED].edge_attr.size(1),
                     g["tier"].num_nodes, g["country"].num_nodes, d=16, k=k).eval()


def test_phase_graphs_hold_only_allowed_matches(graphs):
    assert set(graphs["train"]["match"].split.tolist()) == {0}
    assert set(graphs["val"]["match"].split.tolist()) == {0, 1}


def test_outcomes_visible_only_from_allowed_splits(graphs):
    for phase, hidden in (("train", []), ("val", [1]), ("test", [2])):
        x, split = graphs[phase]["match"].x, graphs[phase]["match"].split
        for s in hidden:
            assert (x[split == s, OUT:] == 0).all(), f"{phase}: split {s} outcomes leak"
    x, split = graphs["test"]["match"].x, graphs["test"]["match"].split
    assert (x[split == 1, OUT] == 1).all(), "test phase must see val outcomes"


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
    """Train logits are identical whether or not later matches exist in the graph."""
    model = make_model(graphs["train"])
    with torch.no_grad():
        a = torch.cat([model(b) for b in make_loader(graphs["train"], "train", k=3)])
        b = torch.cat([model(b) for b in make_loader(graphs["test"], "train", k=3)])
    assert torch.allclose(a, b, atol=1e-5)


def test_readout_symmetry(graphs):
    model = make_model(graphs["train"])
    h, zu, zv = torch.randn(3, 8, 16).unbind(0)
    assert (model.readout(h, zu, zv) - model.readout(h, zv, zu)).abs().max() < 1e-6
