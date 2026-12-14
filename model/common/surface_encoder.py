"""Surface graph encoder: Graph Transformer on the MaSIF surface vertices.

One protein at a time (batch_size == 1). Edges are geodesic kNN when provided,
else Euclidean kNN; a distance-RBF edge bias is added to the attention scores.
Output: vertex embedding h [N_s, hidden] and per-vertex patch occupancy logit.
"""
from __future__ import annotations
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .graph_ops import knn_graph, gaussian_rbf
from .heads import MLP


class GraphTransformerLayer(nn.Module):
    """Multi-head attention over a sparse graph, with an additive edge bias
    computed from edge distance via a small MLP on Gaussian RBF features.

    Pre-LayerNorm transformer block (norm → attn → residual → norm → MLP → residual).
    """

    def __init__(self, hidden: int, n_heads: int, dropout: float, edge_dim: int):
        super().__init__()
        assert hidden % n_heads == 0, "hidden must be divisible by n_heads"
        self.h = hidden
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(hidden)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.o = nn.Linear(hidden, hidden, bias=False)
        self.edge_bias = MLP([edge_dim, hidden, n_heads])
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = MLP([hidden, hidden * 2, hidden], dropout=dropout)

    def forward(self, h: Tensor, edge_index: Tensor, edge_feat: Tensor) -> Tensor:
        """h: [N, H]  edge_index: [2, E] (src, dst)  edge_feat: [E, edge_dim]."""
        N = h.shape[0]
        src, dst = edge_index[0], edge_index[1]

        x = self.norm1(h)
        q = self.q(x).view(N, self.n_heads, self.head_dim)              # [N, H_h, D_h]
        k = self.k(x).view(N, self.n_heads, self.head_dim)
        v = self.v(x).view(N, self.n_heads, self.head_dim)

        # per-edge scaled dot-product score, plus per-head edge bias
        q_dst = q[dst]                                                   # [E, H_h, D_h]
        k_src = k[src]
        v_src = v[src]
        score = (q_dst * k_src).sum(-1) * self.scale                     # [E, H_h]
        score = score + self.edge_bias(edge_feat)                        # [E, H_h]

        # softmax over the inbound edges of each destination, per head
        # (segment-softmax: subtract max per dst, exp, then divide by per-dst sum)
        with torch.no_grad():
            score_max = torch.full((N, self.n_heads), float("-inf"),
                                   device=h.device, dtype=score.dtype)
            score_max.scatter_reduce_(0, dst.unsqueeze(-1).expand_as(score),
                                      score, reduce="amax", include_self=True)
        score_shift = score - score_max[dst]
        exp = score_shift.exp()
        denom = torch.zeros(N, self.n_heads, device=h.device, dtype=exp.dtype)
        denom.scatter_add_(0, dst.unsqueeze(-1).expand_as(exp), exp)
        denom = denom.clamp_min(1e-12)
        attn = exp / denom[dst]                                          # [E, H_h]
        attn = self.attn_drop(attn)

        contrib = attn.unsqueeze(-1) * v_src                              # [E, H_h, D_h]
        # out takes contrib's dtype: scatter_add_ rejects mixed dtypes under autocast
        out = torch.zeros(N, self.n_heads, self.head_dim,
                          device=h.device, dtype=contrib.dtype)
        idx = dst[:, None, None].expand_as(contrib)
        out.scatter_add_(0, idx, contrib)
        h = h + self.o(out.reshape(N, self.h))

        h = h + self.ffn(self.norm2(h))
        return h


class SurfaceGraphEncoder(nn.Module):
    """Linear input projection + N Graph Transformer layers + patch occupancy head."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H = cfg.surface_hidden
        self.input_proj = nn.Linear(cfg.surface_emb_dim, H)
        # dual-distance: edge feature = [RBF(d_geo) ‖ RBF(d_euc) ‖ n·n], which
        # separates on-surface neighbours (geo≈euc) from pairs across a cleft
        # (geo≫euc). Default: single distance, [RBF(d) ‖ n·n].
        self.dual_distance = getattr(cfg, "encoder_dual_distance", False)
        edge_dim = cfg.surface_edge_rbf_dim + 1  # rbf + 1 for normal-dot
        if self.dual_distance:
            edge_dim = 2 * cfg.surface_edge_rbf_dim + 1
        self.layers = nn.ModuleList([
            GraphTransformerLayer(H, cfg.surface_heads, cfg.surface_dropout, edge_dim)
            for _ in range(cfg.surface_layers)
        ])
        self.norm = nn.LayerNorm(H)
        self.occupancy_head = MLP([H, H, 1], dropout=cfg.surface_dropout)

    def build_edges(self, xyz: Tensor, normals: Tensor,
                    geo_edges: Tensor = None, geo_dist: Tensor = None):
        """Edges + edge features (Gaussian RBF on distance, normal-dot product).

        Uses `geo_edges`/`geo_dist` (precomputed geodesic kNN) when given, else
        Euclidean kNN. Edge features are SE(3)-invariant.
        """
        if geo_edges is not None and geo_edges.numel() > 0:
            edge_index = geo_edges
            src, dst = edge_index[0], edge_index[1]
            d = geo_dist                                    # geodesic edge length
        else:
            edge_index = knn_graph(xyz, self.cfg.surface_knn)
            src, dst = edge_index[0], edge_index[1]
            d = (xyz[src] - xyz[dst]).norm(dim=-1)
        rbf = gaussian_rbf(d, self.cfg.surface_edge_rbf_dim, max_d=10.0)
        ndot = (normals[src] * normals[dst]).sum(-1, keepdim=True)
        if self.dual_distance:
            # second channel = Euclidean distance (≡ geodesic for the kNN
            # fallback, but distinct when geo_edges are real geodesic edges).
            d_euc = (xyz[src] - xyz[dst]).norm(dim=-1)
            rbf_euc = gaussian_rbf(d_euc, self.cfg.surface_edge_rbf_dim, max_d=10.0)
            edge_feat = torch.cat([rbf, rbf_euc, ndot], dim=-1)
        else:
            edge_feat = torch.cat([rbf, ndot], dim=-1)
        return edge_index, edge_feat

    def forward(self, surface_xyz: Tensor, surface_normal: Tensor,
                surface_feat: Tensor, geo_edges: Tensor = None,
                geo_dist: Tensor = None):
        """Returns (h [N_s, H], patch_logit [N_s])."""
        edge_index, edge_feat = self.build_edges(
            surface_xyz, surface_normal, geo_edges, geo_dist)
        h = self.input_proj(surface_feat)
        for layer in self.layers:
            h = layer(h, edge_index, edge_feat)
        h = self.norm(h)
        patch_logit = self.occupancy_head(h).squeeze(-1)                  # [N_s]
        return h, patch_logit
