"""Protein heavy-atom branch: AtomGraphEncoder + AtomToSurfaceFusion.

The FC80 surface fingerprint is spatially smooth and does not resolve the
~2.8 A donor/acceptor geometry that positions a bound water. This branch adds
that signal as extra context: `h_atom2surf` is concatenated into the fusion,
and the surface features `h` remain the primary representation.

  AtomGraphEncoder     element-keyed atom features + entity-type token, then
                       EGNN message passing on a radius graph with the
                       coordinate update disabled. Returns h_atom[N_a, H_a].
  AtomToSurfaceFusion  each surface vertex attends over its k nearest atoms
                       with edge feature [gaussian_rbf(d) || (atom - vertex)·n̂].
                       Returns h_atom2surf[N_s, H_a].

Entity types: {0=water, 1=protein atom, 2=ligand atom, 3=ion}. Atom features
are keyed on element, not residue, so ligand atoms use the same path.
Both outputs are SE(3)-invariant (distances and normal projections only).
"""
from __future__ import annotations
from typing import Optional

import torch
from torch import Tensor, nn

from ...common.graph_ops import radius_graph, knn_graph_xy, gaussian_rbf, scatter_sum
from ...common.heads import MLP
from ..egnn.local_egnn import EGNNLayer


# ---------------------------------------------------------------------------
# AtomGraphEncoder
# ---------------------------------------------------------------------------
class AtomGraphEncoder(nn.Module):
    """Typed-entity protein heavy-atom encoder.

    in  : atom_xyz[N_a, 3], atom_feat[N_a, F=cfg.atom_feat_dim],
          atom_entity_type[N_a] (long, in [0, n_entity_types))
    out : h_atom[N_a, H_a], H_a = cfg.atom_hidden

    node init  = chem_proj(atom_feat) + entity_proj(entity_embed(type))
    self graph = radius_graph(atom_xyz, atom_self_radius_A, atom_self_max_nbr)
    atom_layers x EGNNLayer with is_moveable all-False (only h updates).
    Returns zeros[0, H_a] when N_a == 0.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H_a = cfg.atom_hidden
        self.hidden = H_a
        self.entity_embed_dim = cfg.entity_embed_dim
        self.radius_A = cfg.atom_self_radius_A
        self.max_nbr = cfg.atom_self_max_nbr

        # element-keyed chemistry features -> H_a (not residue-keyed, so ligand
        # and protein atoms of the same element share this projection).
        self.chem_proj = MLP([cfg.atom_feat_dim, H_a, H_a], last_act=True)
        # typed-entity token {0=water,1=protein,2=ligand,3=ion} summed into init.
        self.entity_embed = nn.Embedding(cfg.n_entity_types, cfg.entity_embed_dim)
        self.entity_proj = nn.Linear(cfg.entity_embed_dim, H_a)
        self.in_norm = nn.LayerNorm(H_a)

        # EGNN passes with coords frozen (is_moveable all-False).
        self.layers = nn.ModuleList([
            EGNNLayer(H_a, edge_attr_dim=0) for _ in range(cfg.atom_layers)
        ])
        # φ_x (coord-update MLP) receives no gradient when coords are frozen;
        # freeze it so it is excluded from optimisation.
        for layer in self.layers:
            for p in layer.phi_x.parameters():
                p.requires_grad_(False)
        self.out_norm = nn.LayerNorm(H_a)

    def forward(
        self,
        atom_xyz: Tensor,            # [N_a, 3]
        atom_feat: Tensor,           # [N_a, F]
        atom_entity_type: Tensor,    # [N_a] long
    ) -> Tensor:
        """Returns h_atom [N_a, H_a]. Empty -> zeros[0, H_a]."""
        device = atom_xyz.device if atom_xyz.numel() else next(self.parameters()).device
        N_a = atom_xyz.shape[0]
        if N_a == 0:
            return torch.zeros(0, self.hidden, device=device)

        # ---- node init: element chemistry + typed-entity token ----
        h = self.chem_proj(atom_feat)                                   # [N_a, H_a]
        ent = self.entity_proj(self.entity_embed(atom_entity_type.long()))
        h = self.in_norm(h + ent)

        # ---- atom self graph (radius, capped) ----
        if N_a > 1:
            edges = radius_graph(
                atom_xyz, self.radius_A,
                max_neighbors=min(self.max_nbr, N_a - 1),
                exclude_self=True,
            )
        else:
            edges = torch.zeros((2, 0), dtype=torch.long, device=device)

        # ---- frozen-coordinate message passing (coord update is a no-op) ----
        is_moveable = torch.zeros(N_a, dtype=torch.bool, device=device)
        x = atom_xyz
        for layer in self.layers:
            # x_new == x because is_moveable is all-False; keep only h.
            h, _ = layer(h, x, edges, is_moveable, edge_attr=None)
        return self.out_norm(h)


# ---------------------------------------------------------------------------
# AtomToSurfaceFusion
# ---------------------------------------------------------------------------
class AtomToSurfaceFusion(nn.Module):
    """Atom -> surface cross-attention.

    in  : h_atom[N_a, H_a], atom_xyz[N_a, 3],
          surface_xyz[N_s, 3], surface_normal[N_s, 3]
    out : h_atom2surf[N_s, H_a]   (concatenated into the fusion by the model)

    Each surface vertex (dst) attends over its k nearest atoms (src) with edge
    feature [gaussian_rbf(d) || (atom_xyz - surf_xyz)·n̂], n̂ the unit vertex
    normal; the normal projection separates atoms above the surface from
    in-plane ones. Score and value are MLPs of [atom feature || edge feature],
    softmax-normalised per vertex. N_a == 0 -> zeros[N_s, H_a].
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H_a = cfg.atom_hidden
        self.hidden = H_a
        self.k = cfg.atom_to_surface_knn
        self.rbf_dim = cfg.surface_edge_rbf_dim
        self.rbf_max_d = float(getattr(cfg, "atom_to_surface_max_d_A", 8.0))
        edge_dim = self.rbf_dim + 1                      # RBF(d) + (Δ·n̂) scalar

        # value = projection of [atom feature ‖ edge geometry] -> H_a
        self.value_proj = MLP([H_a + edge_dim, H_a, H_a], last_act=True)
        # attention score (pre-softmax) from the same [atom feature ‖ edge geom]
        self.score_proj = MLP([H_a + edge_dim, H_a, 1])
        self.out_norm = nn.LayerNorm(H_a)

    def forward(
        self,
        h_atom: Tensor,          # [N_a, H_a]
        atom_xyz: Tensor,        # [N_a, 3]
        surface_xyz: Tensor,     # [N_s, 3]
        surface_normal: Tensor,  # [N_s, 3]
    ) -> Tensor:
        """Returns h_atom2surf [N_s, H_a]. N_a == 0 -> zeros[N_s, H_a]."""
        N_s = surface_xyz.shape[0]
        device = surface_xyz.device
        N_a = atom_xyz.shape[0]
        if N_a == 0:
            return torch.zeros(N_s, self.hidden, device=device, dtype=h_atom.dtype
                               if h_atom.numel() else surface_xyz.dtype)

        # ---- bipartite kNN: for each surface vertex, its k nearest atoms ----
        # knn_graph_xy(x=atoms, y=surface) -> (src ∈ atoms, dst ∈ surface).
        edge_index = knn_graph_xy(atom_xyz, surface_xyz, min(self.k, N_a))
        src, dst = edge_index[0], edge_index[1]                    # src=atom, dst=surf

        # ---- INVARIANT per-edge geometry ----
        delta = atom_xyz[src] - surface_xyz[dst]                   # [E, 3]
        d = delta.norm(dim=-1)                                     # [E]
        rbf = gaussian_rbf(d, self.rbf_dim, max_d=self.rbf_max_d)  # [E, rbf_dim]
        n = surface_normal[dst]
        n_hat = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ndot = (delta * n_hat).sum(-1, keepdim=True)               # [E, 1] H-bond dir
        edge_feat = torch.cat([rbf, ndot], dim=-1).to(h_atom.dtype)  # [E, edge_dim]

        msg_in = torch.cat([h_atom[src], edge_feat], dim=-1)       # [E, H_a+edge_dim]
        value = self.value_proj(msg_in)                            # [E, H_a]
        score = self.score_proj(msg_in).squeeze(-1)                # [E]

        # ---- segment softmax over each vertex's inbound atom edges ----
        with torch.no_grad():
            score_max = torch.full((N_s,), float("-inf"), device=device, dtype=score.dtype)
            score_max.scatter_reduce_(0, dst, score, reduce="amax", include_self=True)
        # vertices with no inbound edge keep -inf max -> guard before exp
        safe_max = torch.where(torch.isfinite(score_max), score_max,
                               torch.zeros_like(score_max))
        exp = (score - safe_max[dst]).exp()                        # [E]
        denom = scatter_sum(exp, dst, dim_size=N_s).clamp_min(1e-12)  # [N_s]
        attn = exp / denom[dst]                                    # [E]

        h_surf = scatter_sum(attn.unsqueeze(-1) * value, dst, dim_size=N_s)  # [N_s, H_a]
        return self.out_norm(h_surf)
