"""EquivariantRefiner: SE(3)-equivariant EGNN refinement of candidate waters.

Moveable candidate points (entity_type 0 = water) are connected to frozen
context nodes (surface vertices, heavy atoms); `refine_rounds` EGNN layers move
only the candidates and a head emits a per-candidate confidence logit. The
coordinate output v = x_final - x_input is SE(3)-equivariant.

Graph (one protein per call), node order [candidates | surface | atoms]:
  water ↔ water    radius_graph(cand_xyz, egnn_ww_radius_A, cap refine_ww_max_nbr)
  water ↔ surface  knn_graph_xy(surface_xyz, cand_xyz, k=refine_w_surf_knn)
  water ↔ atom     knn_graph_xy(atom_xyz,    cand_xyz, k=refine_w_atom_knn)
Cross edges are added in both directions. Edge types index an
n_entity_types**2 embedding table over (src_entity, dst_entity).

`noise_scale > 0` perturbs the candidates with Gaussian noise inside forward()
and `t` in [0, 1] is fed through a Fourier time embedding, so the same module
serves as a denoiser for noise-conditioned / generative callers.
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from ...common.graph_ops import radius_graph, knn_graph_xy, gaussian_rbf
from ...common.heads import MLP, fourier_time_embed
from ..egnn.local_egnn import EGNNLayer


# Entity-type ids (same scheme as AtomGraphEncoder).
ENTITY_WATER = 0
ENTITY_PROTEIN = 1
ENTITY_LIGAND = 2
ENTITY_ION = 3


def _edge_type_id(src_entity: int, dst_entity: int, n_entity_types: int) -> int:
    """Map an ordered (src_entity, dst_entity) pair to a flat id in
    [0, n_entity_types**2)."""
    return src_entity * n_entity_types + dst_entity


class EquivariantRefiner(nn.Module):
    """Equivariant refinement of candidate waters with frozen surface + atom
    context, plus a learned per-candidate confidence head.

    Deterministic by default; `noise_scale` / `t` enable noise-conditioned use.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        H = cfg.surface_hidden                     # refiner hidden width (== trunk H)
        H_a = getattr(cfg, "atom_hidden", 64)      # atom-encoder hidden width
        n_ent = getattr(cfg, "n_entity_types", 4)
        ent_dim = getattr(cfg, "entity_embed_dim", 16)
        et_dim = getattr(cfg, "edge_type_embed_dim", 8)
        self.n_entity_types = n_ent
        self.rbf_dim = getattr(cfg, "refine_edge_rbf_dim", 16)
        self.rbf_max = getattr(cfg, "refine_edge_rbf_max_A", 8.0)
        self.refine_rounds = int(getattr(cfg, "refine_rounds", 1))
        self.w_atom_knn = int(getattr(cfg, "refine_w_atom_knn", 8))
        self.w_surf_knn = int(getattr(cfg, "refine_w_surf_knn", 8))
        self.ww_radius = float(getattr(cfg, "egnn_ww_radius_A", 3.2))
        self.ww_max_nbr = int(getattr(cfg, "refine_ww_max_nbr", 32))
        self.time_dim = int(getattr(cfg, "time_embed_dim", 32))

        # ---- typed-entity embedding (water=0, protein=1, ligand=2, ion=3) ----
        # Same id scheme as AtomGraphEncoder; candidate waters use entity 0.
        self.entity_embed = nn.Embedding(n_ent, ent_dim)

        # ---- per-node-source projections into the common refiner hidden H ----
        # Candidate init: pooled context (cand_ctx, dim H) + entity embed + time embed.
        self.cand_init = MLP([H + ent_dim + self.time_dim, H, H], last_act=True)
        # Surface context node: trunk feature (dim H) + entity embed (entity 1).
        self.surf_proj = MLP([H + ent_dim, H, H], last_act=True)
        # Atom context node: atom feature (dim H_a) + entity embed (typed).
        self.atom_proj = MLP([H_a + ent_dim, H, H], last_act=True)

        # align the three node-type feature scales before message passing
        self.in_norm = nn.LayerNorm(H)

        # ---- edge featurisation -----------------------------------------------
        # edge_attr = [edge_type_embed ‖ RBF(d) ‖ (Δx·n̂)] where the normal-dot is
        # a rotation-INVARIANT H-bond-direction cue for water↔surface edges (0 for
        # edges with no associated direction).
        self.edge_type_embed = nn.Embedding(n_ent * n_ent, et_dim)
        edge_attr_dim = et_dim + self.rbf_dim + 1

        self.layers = nn.ModuleList([
            EGNNLayer(H, edge_attr_dim=edge_attr_dim)
            for _ in range(max(1, self.refine_rounds))
        ])

        # ---- learned per-candidate confidence ----
        self.norm = nn.LayerNorm(H)
        self.confidence_head = MLP([H, H, 1])

    # ------------------------------------------------------------------
    def forward(
        self,
        cand_xyz: Tensor,              # [M, 3]   moveable candidate centroids
        cand_ctx: Tensor,              # [M, H]   pooled trunk feature per candidate
        h_surf: Tensor,                # [N_s, H] frozen surface trunk features
        surface_xyz: Tensor,           # [N_s, 3]
        surface_normal: Tensor,        # [N_s, 3]
        h_atom: Tensor,                # [N_a, H_a] frozen atom features (may be empty)
        atom_xyz: Tensor,              # [N_a, 3]   (may be empty)
        atom_entity_type: Optional[Tensor] = None,  # [N_a] long (protein/ligand/ion)
        atom_hbond_dir: Optional[Tensor] = None,    # [N_a,3] per-atom H-bond direction;
                                                    # None -> water<->atom edges carry no direction
        cand_entity_type: Optional[Tensor] = None,   # [M] long; default all water(0)
        noise_scale: float = 0.0,      # >0 -> Gaussian perturbation of cand_xyz
        t: Optional[Tensor] = None,    # [M] in [0,1] noise/flow time, else 0
        generator: Optional[torch.Generator] = None,
        return_hidden: bool = False,   # also return the per-candidate final embedding
    ) -> Tuple[Tensor, Tensor]:
        """Returns (cand_xyz_ref [M, 3], cand_conf_logit [M]).

        With return_hidden=True also returns h_cand_final [M, H].
        cand_xyz_ref is differentiable w.r.t. cand_ctx, h_surf and h_atom.
        """
        device = cand_xyz.device
        dtype = h_surf.dtype if h_surf.numel() else cand_ctx.dtype
        M = cand_xyz.shape[0]
        N_s = surface_xyz.shape[0]
        N_a = atom_xyz.shape[0] if atom_xyz is not None else 0

        # Degenerate: no candidates -> empty, but keep the graph valid.
        if M == 0:
            empty2 = (torch.zeros(0, 3, device=device, dtype=cand_xyz.dtype),
                      torch.zeros(0, device=device, dtype=dtype))
            if return_hidden:
                H = self.norm.normalized_shape[0]
                return empty2 + (torch.zeros(0, H, device=device, dtype=dtype),)
            return empty2

        if cand_entity_type is None:
            cand_entity_type = torch.full((M,), ENTITY_WATER, dtype=torch.long,
                                          device=device)

        # ---- optional Gaussian perturbation (noise_scale == 0 -> no-op) ----
        x_cand = cand_xyz
        if noise_scale and noise_scale > 0.0:
            eps = torch.randn(x_cand.shape, device=device, dtype=x_cand.dtype,
                              generator=generator)
            x_cand = x_cand + noise_scale * eps
        x_input = x_cand                                   # for the residual readout

        # time embedding (t = 0 when not given), injected into the candidate init.
        if t is None:
            t = torch.zeros(M, device=device, dtype=dtype)
        t_emb = fourier_time_embed(t.to(dtype), dim=self.time_dim)   # [M, T]

        # ---- node features ----
        ent_cand = self.entity_embed(cand_entity_type)               # [M, ent]
        h_cand = self.cand_init(torch.cat([cand_ctx.to(dtype), ent_cand, t_emb], dim=-1))

        # surface context nodes (entity = protein) — frozen coords.
        surf_ent_id = torch.full((N_s,), ENTITY_PROTEIN, dtype=torch.long, device=device)
        h_surf_node = self.surf_proj(
            torch.cat([h_surf.to(dtype), self.entity_embed(surf_ent_id)], dim=-1))

        # atom context nodes (typed: protein/ligand/ion) — frozen coords.
        if N_a > 0:
            if atom_entity_type is None:
                atom_entity_type = torch.full((N_a,), ENTITY_PROTEIN,
                                              dtype=torch.long, device=device)
            h_atom_node = self.atom_proj(
                torch.cat([h_atom.to(dtype), self.entity_embed(atom_entity_type)], dim=-1))
        else:
            h_atom_node = torch.zeros(0, h_surf_node.shape[-1], device=device, dtype=dtype)
            atom_entity_type = torch.zeros(0, dtype=torch.long, device=device)

        # ---- combined node tensors ----
        # node order: [candidates(0..M) | surface(M..M+N_s) | atoms(M+N_s..end)]
        off_surf = M
        off_atom = M + N_s
        h_all = torch.cat([h_cand, h_surf_node, h_atom_node], dim=0)
        h_all = self.in_norm(h_all)
        x_all = torch.cat([x_cand, surface_xyz.to(x_cand.dtype),
                           atom_xyz.to(x_cand.dtype) if N_a > 0
                           else torch.zeros(0, 3, device=device, dtype=x_cand.dtype)],
                          dim=0)
        N_tot = h_all.shape[0]
        is_moveable = torch.zeros(N_tot, dtype=torch.bool, device=device)
        is_moveable[:M] = True                                       # candidates only

        # ---- edges (built from the input coords; see refine_reknn below) ----
        edges, edge_type_id, edge_normal, is_atom_edge = self._build_edges(
            x_cand, surface_xyz, surface_normal, atom_xyz,
            cand_entity_type, atom_entity_type,
            off_surf, off_atom, N_a, device, atom_hbond_dir,
        )

        # ---- message passing rounds ----
        # cfg.refine_reknn: rebuild the edge set from the moved candidate coords
        # before each round after the first, so candidates that travel several A
        # connect to their new neighbourhood (still equivariant; no extra params).
        reknn = bool(getattr(self.cfg, "refine_reknn", False))
        h_run, x_run = h_all, x_all
        for li, layer in enumerate(self.layers):
            if reknn and li > 0:
                edges, edge_type_id, edge_normal, is_atom_edge = self._build_edges(
                    x_run[:M], surface_xyz, surface_normal, atom_xyz,
                    cand_entity_type, atom_entity_type,
                    off_surf, off_atom, N_a, device, atom_hbond_dir)
            # edge_attr from current coords (RBF(‖Δx‖) and Δx·n̂ are invariant).
            edge_attr = self._edge_attr(x_run, edge_type_id, edge_normal, edges, dtype, is_atom_edge)
            h_run, x_run = layer(h_run, x_run, edges, is_moveable, edge_attr=edge_attr)

        # ---- read out candidate-only sub-tensor ----
        h_cand_final = self.norm(h_run[:M])
        x_cand_final = x_run[:M]
        # equivariant residual coord readout (v = x_final - x_input).
        cand_xyz_ref = x_input + (x_cand_final - x_input)            # == x_cand_final
        cand_conf_logit = self.confidence_head(h_cand_final).squeeze(-1)   # [M]
        if return_hidden:
            return cand_xyz_ref, cand_conf_logit, h_cand_final
        return cand_xyz_ref, cand_conf_logit

    # ------------------------------------------------------------------
    def _build_edges(self, x_cand, surface_xyz, surface_normal, atom_xyz,
                     cand_entity_type, atom_entity_type,
                     off_surf, off_atom, N_a, device, atom_hbond_dir=None):
        """Build the hetero edge set. Returns (edges [2, E], edge_type_id [E],
        edge_normal [E, 3] (zero where no direction applies), is_atom_edge [E]).

        Cross edges are added in both directions; indices are in the combined
        node space [candidates | surface | atoms].
        """
        M = x_cand.shape[0]
        N_s = surface_xyz.shape[0]
        n_ent = self.n_entity_types

        edge_list, type_list, normal_list, atom_list = [], [], [], []

        def _add(src, dst, src_ent_default, dst_ent_default, src_normal=None, is_atom=False):
            """src, dst are GLOBAL node indices [E]; entity ids resolved per edge."""
            if src.numel() == 0:
                return
            edge_list.append(torch.stack([src, dst], dim=0))
            # edge type from (src_entity, dst_entity).
            te = torch.full((src.numel(),),
                            _edge_type_id(src_ent_default, dst_ent_default, n_ent),
                            dtype=torch.long, device=device)
            type_list.append(te)
            if src_normal is None:
                normal_list.append(torch.zeros(src.numel(), 3, device=device,
                                               dtype=surface_xyz.dtype))
            else:
                normal_list.append(src_normal)
            # flag water<->atom edges (fine banded RBF in _edge_attr).
            atom_list.append(torch.full((src.numel(),), bool(is_atom),
                                        dtype=torch.bool, device=device))

        # candidate entity for edge typing: assumed homogeneous (default water);
        # per-node entity is in the node features.
        cand_ent = int(cand_entity_type[0].item()) if M > 0 else ENTITY_WATER

        # 1) water ↔ water radius edges (relax toward ~2.8 Å H-bond spacing)
        if M > 1:
            ww = radius_graph(x_cand, self.ww_radius, max_neighbors=self.ww_max_nbr,
                              exclude_self=True)                       # local cand idx
            _add(ww[0], ww[1], cand_ent, cand_ent)

        # 2) water ↔ surface (bipartite kNN: each candidate's k nearest verts)
        if N_s > 0:
            ws = knn_graph_xy(surface_xyz, x_cand, self.w_surf_knn)    # (src∈surf, dst∈cand)
            ws_surf = ws[0]                                            # local surface idx
            ws_cand = ws[1]                                            # local cand idx
            n_hat = surface_normal / surface_normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            # surface -> candidate (carries the surface normal for the dot cue)
            _add(ws_surf + off_surf, ws_cand, ENTITY_PROTEIN, cand_ent,
                 src_normal=n_hat[ws_surf])
            # candidate -> surface (reverse; same normal so the invariant cue is
            # available on both directions)
            _add(ws_cand, ws_surf + off_surf, cand_ent, ENTITY_PROTEIN,
                 src_normal=n_hat[ws_surf])

        # 3) water ↔ atom (H-bond geometry, including atoms away from the surface)
        if N_a > 0:
            wa = knn_graph_xy(atom_xyz, x_cand, self.w_atom_knn)       # (src∈atom, dst∈cand)
            wa_atom = wa[0]
            wa_cand = wa[1]
            atom_ent_src = atom_entity_type[wa_atom]
            # edge type uses each atom's entity id (protein / ligand / ion).
            for ent_val in torch.unique(atom_ent_src):
                m = atom_ent_src == ent_val
                # the atom's H-bond direction (if given) is attached to both edge
                # directions, making Δx·n̂ an angular H-bond cue; None -> zeros.
                hb = atom_hbond_dir[wa_atom[m]] if atom_hbond_dir is not None else None
                _add(wa_atom[m] + off_atom, wa_cand[m], int(ent_val.item()), cand_ent, src_normal=hb, is_atom=True)
                _add(wa_cand[m], wa_atom[m] + off_atom, cand_ent, int(ent_val.item()), src_normal=hb, is_atom=True)

        if not edge_list:
            empty = torch.zeros((2, 0), dtype=torch.long, device=device)
            return (empty,
                    torch.zeros(0, dtype=torch.long, device=device),
                    torch.zeros(0, 3, device=device, dtype=surface_xyz.dtype),
                    torch.zeros(0, dtype=torch.bool, device=device))

        edges = torch.cat(edge_list, dim=1)
        edge_type_id = torch.cat(type_list, dim=0)
        edge_normal = torch.cat(normal_list, dim=0)
        is_atom_edge = torch.cat(atom_list, dim=0)
        return edges, edge_type_id, edge_normal, is_atom_edge

    @staticmethod
    def _banded_rbf(d: Tensor, n: int, lo: float, hi: float) -> Tensor:
        """Gaussian RBF with n centers in [lo, hi] (sub-A resolution in the H-bond band)."""
        centers = torch.linspace(lo, hi, n, device=d.device, dtype=d.dtype)
        width = (hi - lo) / max(n - 1, 1)
        return torch.exp(-((d.unsqueeze(-1) - centers) ** 2) / (2.0 * width ** 2))

    def _edge_attr(self, x_all, edge_type_id, edge_normal, edges, dtype, is_atom_edge=None):
        """edge_attr = [edge_type_embed ‖ RBF(‖Δx‖) ‖ (Δx·n̂)]; all invariant, so
        the EGNN coordinate update stays equivariant.

        With cfg.atom_anchor_rbf, water<->atom edges use a banded RBF over
        [atom_rbf_min_A, atom_rbf_max_A] instead of [0, rbf_max]; the width
        rbf_dim is the same, so edge_attr size is unchanged.
        """
        if edges.shape[1] == 0:
            return None
        src, dst = edges[0], edges[1]
        dx = x_all[dst] - x_all[src]                                  # [E, 3]
        d = dx.norm(dim=-1)                                           # [E]
        rbf = gaussian_rbf(d.to(dtype), self.rbf_dim, self.rbf_max)   # [E, rbf_dim]
        if (bool(getattr(self.cfg, "atom_anchor_rbf", False)) and is_atom_edge is not None
                and is_atom_edge.any()):
            fine = self._banded_rbf(d.to(dtype), self.rbf_dim,
                                    float(getattr(self.cfg, "atom_rbf_min_A", 1.2)),
                                    float(getattr(self.cfg, "atom_rbf_max_A", 4.5)))
            rbf = torch.where(is_atom_edge.unsqueeze(-1), fine, rbf)
        # normal-dot: invariant H-bond-direction cue (0 where edge has no normal)
        ndot = (dx.to(dtype) * edge_normal.to(dtype)).sum(-1, keepdim=True)  # [E, 1]
        te = self.edge_type_embed(edge_type_id)                       # [E, et_dim]
        return torch.cat([te, rbf, ndot], dim=-1)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
