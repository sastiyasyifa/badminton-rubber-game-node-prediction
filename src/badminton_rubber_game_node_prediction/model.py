"""Hetero TransformerConv GNN (A3) and its no-message-passing ablation (A1).

Both share pre-processing, readout and inputs; A1 only swaps each message
passing layer for a per-type Linear, so A3 - A1 isolates message passing.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import HeteroConv, TransformerConv

from .features import MATCH_PRE, SIDE_PRE
from .graph import EDGE_TYPES, PLAYED, REV_PLAYED

NODE_TYPES = ("player", "match", "tournament", "tier", "country")


def mask_seeds(batch) -> tuple[dict, dict]:
    """Copy features and hide the outcome block of the seed matches (the ones predicted)."""
    b = batch["match"].batch_size
    x = {nt: batch[nt].x for nt in NODE_TYPES}
    x["match"] = x["match"].clone()
    x["match"][:b, len(MATCH_PRE):] = 0
    ea = {}
    for et, end in ((PLAYED, 1), (REV_PLAYED, 0)):
        attr = batch[et].edge_attr.clone()
        attr[batch[et].edge_index[end] < b, len(SIDE_PRE):] = 0
        ea[et] = attr
    return x, ea


class RubberGNN(nn.Module):
    def __init__(self, match_in: int, edge_in: int, n_tier: int, n_country: int,
                 d: int = 64, k: int = 3, dropout: float = 0.1, message_passing: bool = True):
        super().__init__()
        self.k, self.message_passing = k, message_passing
        self.pre = nn.ModuleDict({
            "player": nn.Linear(1, d), "match": nn.Linear(match_in, d), "tournament": nn.Linear(2, d),
        })
        self.emb = nn.ModuleDict({"tier": nn.Embedding(n_tier, d), "country": nn.Embedding(n_country, d)})
        if message_passing:
            self.layers = nn.ModuleList(HeteroConv({
                et: TransformerConv((d, d), d, heads=1, root_weight=True,
                                    edge_dim=edge_in if et in (PLAYED, REV_PLAYED) else None)
                for et in EDGE_TYPES}, aggr="sum") for _ in range(k))
        else:
            self.layers = nn.ModuleList(nn.ModuleDict({nt: nn.Linear(d, d) for nt in NODE_TYPES}) for _ in range(k))
        self.norms = nn.ModuleList(nn.ModuleDict({nt: nn.LayerNorm(d) for nt in NODE_TYPES}) for _ in range(k))
        self.drop = nn.Dropout(dropout)
        self.side = nn.Linear(edge_in, d)  # the seed's own pre-match player state, same for A1 and A3
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def readout(self, h_match: torch.Tensor, zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        """Symmetric in (u, v): p(u, v) == p(v, u)."""
        return self.head(torch.cat([h_match, zu + zv, (zu - zv).abs(), zu * zv], -1)).squeeze(-1)

    def forward(self, batch) -> torch.Tensor:
        b = batch["match"].batch_size
        x, ea = mask_seeds(batch)
        h = {nt: torch.relu(self.pre[nt](x[nt])) for nt in self.pre}
        h |= {nt: self.emb[nt](x[nt]) for nt in self.emb}
        z_player = h["player"]
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            if self.message_passing:
                out = layer(h, batch.edge_index_dict, edge_attr_dict=ea)
            else:
                out = {nt: layer[nt](h[nt]) for nt in NODE_TYPES}
            h = {nt: self.drop(torch.relu(norm[nt](out[nt]))) if nt in out else h[nt] for nt in h}
            if i == self.k - 2:
                z_player = h["player"]  # layer K-1: exact receptive field inside the sampled subgraph

        ei = batch[PLAYED].edge_index
        sel = (ei[1] < b).nonzero().view(-1)
        sel = sel[torch.argsort(ei[1, sel], stable=True)]
        if sel.numel() != 2 * b:
            raise RuntimeError("every seed match needs exactly two players")
        z = (z_player[ei[0, sel]] + self.side(ea[PLAYED][sel])).view(b, 2, -1)
        return self.readout(h["match"][:b], z[:, 0], z[:, 1])
