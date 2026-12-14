"""Local heterogeneous EGNN — surface (fixed) + water (moveable) nodes.

  • cfg.egnn_layers EGNN layers, hidden cfg.egnn_hidden.
  • Surface nodes are projected to the EGNN hidden size; their coords are frozen.
  • Water/anchor node coords are updated each layer.

EGNN equation (Satorras et al. 2021):
    m_ij = phi_e( h_i, h_j, ||x_i - x_j||^2, e_ij )
    h_i  = h_i + phi_h( h_i, sum_j m_ij )
    x_i  = x_i + sum_j (x_i - x_j) * phi_x(m_ij)         (only if i is water)

Output:
  v_field   [N_w, 3]  per-anchor vector field (flow-matching prediction).
  q_logit   [N_w]      per-anchor occupancy/confidence.
"""
from __future__ import annotations
from typing import Tuple
import torch
from torch import Tensor, nn

from ...common.graph_ops import knn_graph, radius_graph, knn_graph_xy, scatter_sum
from ...common.heads import MLP, fourier_time_embed


class EGNNLayer(nn.Module):
    def __init__(self, hidden: int, edge_attr_dim: int = 0):
        super().__init__()
        # phi_e: (h_i + h_j + ||x_i - x_j||^2 + edge_attr) -> hidden
        in_dim = 2 * hidden + 1 + edge_attr_dim
        self.phi_e = MLP([in_dim, hidden, hidden], last_act=True)
        # phi_h: (h_i + sum_j m_ij) -> hidden
        self.phi_h = MLP([2 * hidden, hidden, hidden])
        # phi_x: scalar weight per edge for coord update
        self.phi_x = MLP([hidden, hidden, 1])

    def forward(
        self,
        h: Tensor, x: Tensor, edge_index: Tensor,
        is_moveable: Tensor,
        edge_attr: Tensor = None,
    ) -> Tuple[Tensor, Tensor]:
        """h:[N, H]  x:[N, 3]  edge_index:[2, E] (src, dst).
        Messages flow src → dst; both h and x of `dst` are updated.
        `is_moveable` [N] bool: only moveable nodes have x updated.
        """
        src, dst = edge_index[0], edge_index[1]
        dx = x[dst] - x[src]                                       # [E, 3]
        d2 = (dx * dx).sum(-1, keepdim=True)                       # [E, 1]
        edge_in = [h[dst], h[src], d2]
        if edge_attr is not None:
            edge_in.append(edge_attr)
        m = self.phi_e(torch.cat(edge_in, dim=-1))                 # [E, H]
        # aggregate messages per dst
        agg = scatter_sum(m, dst, dim_size=h.shape[0])             # [N, H]
        h_new = h + self.phi_h(torch.cat([h, agg], dim=-1))

        # coord update on moveable nodes only.
        # tanh-bound the per-edge weight so coordinate updates stay bounded
        # across layers (unbounded updates can diverge to inf/NaN).
        w = torch.tanh(self.phi_x(m))                              # [E, 1] in [-1, 1]
        dx_scaled = dx * w                                          # [E, 3]
        coord_update = scatter_sum(dx_scaled, dst, dim_size=h.shape[0])
        # normalise by neighbor count to keep update O(1) regardless of degree
        deg = scatter_sum(torch.ones_like(dst, dtype=h.dtype),
                          dst, dim_size=h.shape[0]).clamp_min(1.0)
        coord_update = coord_update / deg.unsqueeze(-1)
        x_new = x + coord_update * is_moveable.float().unsqueeze(-1)
        return h_new, x_new


class LocalHeteroEGNN(nn.Module):
    """Builds the (surface-active ∪ water) graph and runs the EGNN stack."""

    def __init__(self, cfg, n_anchor_kinds: int):
        super().__init__()
        self.cfg = cfg
        H = cfg.egnn_hidden
        # input dim for water init: surface_hidden + 1 (patch_logit) +
        #   anchor_kind_embed_dim + time_embed_dim + 1 (r_normal scalar)
        init_in = cfg.surface_hidden + 1 + cfg.anchor_kind_embed_dim + cfg.time_embed_dim + 1
        self.water_init = MLP([init_in, H, H], last_act=True)
        # surface_proj mirrors water_init (2-layer MLP + SiLU) so both node
        # types have comparable feature distributions.
        self.surface_proj = MLP([cfg.surface_hidden, H, H], last_act=True)
        self.kind_embed = nn.Embedding(n_anchor_kinds, cfg.anchor_kind_embed_dim)

        # heterogeneous-graph type awareness:
        #   node type (0=surface, 1=water) injected additively into node features;
        #   edge type (0=ss, 1=ws, 2=ww) passed as edge_attr to the message MLP
        #   so the shared phi_e can tell which kind of edge it is processing.
        self.node_type_embed = nn.Embedding(2, cfg.node_type_embed_dim)
        self.node_type_proj = nn.Linear(cfg.node_type_embed_dim, H)
        self.edge_type_embed = nn.Embedding(3, cfg.edge_type_embed_dim)
        self.in_norm = nn.LayerNorm(H)            # align water/surface scales pre-message-passing

        self.layers = nn.ModuleList([
            EGNNLayer(H, edge_attr_dim=cfg.edge_type_embed_dim)
            for _ in range(cfg.egnn_layers)
        ])

        # output heads (on water-only sub-tensor at the end)
        # The vector field v(x, t, ctx) is read out as (x_final - x_input),
        # which keeps it equivariant to rotations of the input coordinates.
        self.norm = nn.LayerNorm(H)
        self.confidence_head = MLP([H, H, 1])

    def forward(
        self,
        h_surface: Tensor, surface_xyz: Tensor,
        anchor_xyz: Tensor, anchor_patch_idx: Tensor, anchor_kind: Tensor,
        patch_logit: Tensor, active_surface_idx: Tensor,
        t: Tensor,
    ):
        """All inputs for ONE protein.

        h_surface        [N_s, H_surf]
        surface_xyz      [N_s, 3]
        anchor_xyz       [N_w, 3]   <- moveable (will be updated by EGNN)
        anchor_patch_idx [N_w]      source vertex index into FULL surface
        anchor_kind      [N_w]      0..K_tang
        patch_logit      [N_s]
        active_surface_idx [k]      surface indices that participate in local graph
        t                [N_w]      flow-matching time per anchor in [0, 1]

        Returns
        -------
        v_field [N_w, 3]  vector field (predicted displacement at time t)
        q_logit [N_w]
        x_final [N_w, 3]  final EGNN-evolved anchor coords (for inference/sample)
        """
        device = anchor_xyz.device
        N_w = anchor_xyz.shape[0]
        N_s_act = active_surface_idx.shape[0]

        # ---- initialise water node features ----
        t_emb = fourier_time_embed(t, dim=self.cfg.time_embed_dim)            # [N_w, T]
        kind_emb = self.kind_embed(anchor_kind)                                # [N_w, Ke]
        h_src_surf = h_surface[anchor_patch_idx]                               # [N_w, H_surf]
        u_in = torch.cat([
            h_src_surf,
            patch_logit[anchor_patch_idx].unsqueeze(-1),                       # [N_w, 1]
            kind_emb,
            t_emb,
            torch.full((N_w, 1), self.cfg.anchor_r_normal,
                       device=device, dtype=h_src_surf.dtype),
        ], dim=-1)
        u = self.water_init(u_in)                                              # [N_w, H]

        # ---- active surface features projected into EGNN hidden ----
        h_surf_active = self.surface_proj(h_surface[active_surface_idx])       # [N_s_act, H]
        x_surf_active = surface_xyz[active_surface_idx]                        # [N_s_act, 3]

        # ---- concatenate surface + water into one node set ----
        # node order: [surface(0..N_s_act-1), water(N_s_act..N_s_act+N_w-1)]
        h_all = torch.cat([h_surf_active, u], dim=0)
        x_all = torch.cat([x_surf_active, anchor_xyz], dim=0)
        is_moveable = torch.cat([
            torch.zeros(N_s_act, dtype=torch.bool, device=device),
            torch.ones(N_w, dtype=torch.bool, device=device),
        ])

        # inject node-type info (0=surface, 1=water) and normalise so the two
        # node types share a comparable feature scale before message passing.
        node_type_id = is_moveable.long()                                      # [N]
        h_all = h_all + self.node_type_proj(self.node_type_embed(node_type_id))
        h_all = self.in_norm(h_all)

        # ---- edges ----
        # 1) water ↔ water within radius
        if N_w > 1:
            ww = radius_graph(anchor_xyz, self.cfg.egnn_ww_radius_A,
                              max_neighbors=32, exclude_self=True)
            ww = ww + N_s_act                                                  # offset into combined indices
        else:
            ww = torch.zeros((2, 0), dtype=torch.long, device=device)

        # 2) water -> nearest active surface (bipartite kNN)
        if N_s_act > 0:
            ws = knn_graph_xy(x_surf_active, anchor_xyz, self.cfg.egnn_ws_knn)  # (src∈surf, dst∈water_local)
            ws_src = ws[0]                                                     # ∈ [0, N_s_act)
            ws_dst = ws[1] + N_s_act                                           # ∈ [N_s_act, N_s_act+N_w)
            # add reverse direction so messages flow both ways
            ws_full = torch.stack([
                torch.cat([ws_src, ws_dst]),
                torch.cat([ws_dst, ws_src]),
            ])
        else:
            ws_full = torch.zeros((2, 0), dtype=torch.long, device=device)

        # 3) surface ↔ surface within active subset (k-NN, lightweight)
        if N_s_act > 1:
            ss = knn_graph(x_surf_active, min(self.cfg.egnn_ss_knn, N_s_act - 1))
        else:
            ss = torch.zeros((2, 0), dtype=torch.long, device=device)
        edges = torch.cat([ss, ws_full, ww], dim=1)

        # edge-type ids (0=ss, 1=ws, 2=ww) -> embedding -> edge_attr for phi_e.
        # constant across layers, so build once.
        edge_type_id = torch.cat([
            torch.zeros(ss.shape[1], dtype=torch.long, device=device),
            torch.ones(ws_full.shape[1], dtype=torch.long, device=device),
            torch.full((ww.shape[1],), 2, dtype=torch.long, device=device),
        ])
        edge_attr = self.edge_type_embed(edge_type_id)                          # [E, edge_type_embed_dim]

        # ---- message passing ----
        h_run, x_run = h_all, x_all
        for layer in self.layers:
            h_run, x_run = layer(h_run, x_run, edges, is_moveable, edge_attr=edge_attr)

        # ---- read out water-only sub-tensor ----
        h_water = h_run[N_s_act:]
        x_water = x_run[N_s_act:]
        h_water = self.norm(h_water)
        # SE(3)-equivariant vector field: residual coord update.
        v_field = x_water - anchor_xyz                                           # [N_w, 3]
        q_logit = self.confidence_head(h_water).squeeze(-1)                     # [N_w]
        return v_field, q_logit, x_water
