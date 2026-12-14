from __future__ import annotations
import torch
from torch import nn, Tensor
from ..ranker.model import WaterRanker
from ...common.graph_ops import knn_graph_xy


class OrderNet(WaterRanker):
    """Same invariant trunk as WaterRanker; head regresses y = log(B_w / median B_prot)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        HB = int(cfg.ranker_hidden)
        self.order_head = nn.Sequential(nn.Linear(HB, HB), nn.GELU(), nn.Linear(HB, 1))

    def forward(self, node_feats: Tensor, xyz: Tensor, nrm_nn: Tensor) -> Tensor:  # type: ignore[override]
        M = xyz.shape[0]
        h = self.node0(node_feats)
        if M > 1:
            e = knn_graph_xy(xyz.float(), xyz.float(), min(int(self.cfg.ranker_knn), M))
            dx = xyz[e[0]] - xyz[e[1]]
            d = dx.norm(dim=-1)
            ndot = (dx * nrm_nn[e[1]]).sum(-1, keepdim=True)
            edge_attr = torch.cat([self._rbf(d, self.rbf_dim, 8.0), ndot], dim=-1)
            for layer in self.layers:
                h = layer(h, e, edge_attr)
        return self.order_head(h).squeeze(-1)
