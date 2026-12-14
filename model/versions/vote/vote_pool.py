"""Geodesic vote pooling (GeodesicVotePool)."""
from __future__ import annotations
from typing import Optional, Tuple
import torch
from torch import Tensor, nn

from ...common.heads import MLP
from ...common.graph_ops import knn_graph, scatter_sum


class GeodesicVotePool(nn.Module):
    """On-surface context pool over geodesic kNN edges.

    For every surface vertex, Gaussian-weighted mean of neighbour features over
    the precomputed 1-hop geodesic kNN edge set, at each sigma in `sigmas`
    (fine + coarse, both within the edge set's ~5.5 A range for k=16).
    Geodesic distance keeps information on the surface instead of crossing
    cleft walls. Self is excluded (the caller concatenates h separately).
    Without geodesic edges, a Euclidean kNN graph is built on the fly.
    """

    def __init__(self, hidden: int, sigmas: Tuple[float, float] = (2.0, 4.5),
                 fallback_knn: int = 16):
        super().__init__()
        self.sigmas = tuple(sigmas)
        self.fallback_knn = fallback_knn
        self.proj = MLP([hidden * len(self.sigmas), hidden * 2, hidden], last_act=True)

    def forward(self, h: Tensor, xyz: Tensor,
                geo_edges: Optional[Tensor] = None,
                geo_dist: Optional[Tensor] = None) -> Tensor:
        """
        h         : [N_s, H]
        xyz       : [N_s, 3]
        geo_edges : [2, E] (src, dst) geodesic kNN edges, or None -> Euclidean fallback
        geo_dist  : [E]    geodesic edge length (matches geo_edges)
        Returns   : [N_s, H]  on-surface multi-sigma context
        """
        N = h.shape[0]
        if geo_edges is not None and geo_edges.numel() > 0:
            src, dst = geo_edges[0], geo_edges[1]
            d = geo_dist
        else:
            # Euclidean fallback: build kNN graph
            edge_index = knn_graph(xyz, min(self.fallback_knn, max(1, N - 1)))
            src, dst = edge_index[0], edge_index[1]
            d = (xyz[src] - xyz[dst]).norm(dim=-1)

        d2 = (d * d).to(h.dtype)                                   # [E]
        h_src = h[src]                                             # [E, H]
        pools = []
        for sigma in self.sigmas:
            w = torch.exp(-d2 / (2.0 * sigma * sigma)).unsqueeze(-1)   # [E, 1]
            num = scatter_sum(w * h_src, dst, dim_size=N)             # [N, H]
            den = scatter_sum(w, dst, dim_size=N).clamp_min(1e-8)     # [N, 1]
            pools.append(num / den)                                   # [N, H]
        return self.proj(torch.cat(pools, dim=-1))                    # [N, H]
