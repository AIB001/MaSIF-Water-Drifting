"""MaSIFWaterQuery: surface-extrusion query field + iterative equivariant convergence.

  1. Emit a dense off-surface query cloud (normal + polar + cavity fans; query_emit.py).
  2. Converge the queries onto water modes with the tanh-bounded, degree-normalized EGNN
     coordinate update of self.refiner (EquivariantRefiner), iterated K rounds; context and
     edges are rebuilt from the current coordinates each round.
  3. Score with the refiner's confidence head as an occupancy field trained on the same cloud
     as at inference: p_q = sigmoid(occ_logit).
  4. Decode (query/decode.py): cap filter -> single-link cluster -> confidence-weighted
     centroid -> global NMS at 2.2 A.

Trunk: FC80 + geodesic SurfaceGraphEncoder (via MaSIFWaterAtomGraph._heads: trunk + atom branch +
fused h_v). Atom features carry no residue identity (query/atom_features.py). Coordinates are
centered per protein for bf16 numerics and un-centered at predict() exit.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from ..atomgraph.model import MaSIFWaterAtomGraph
from ...common.graph_ops import knn_graph_xy, scatter_mean
from .query_emit import emit_query_field
from .decode import find_centroids


class MaSIFWaterQuery(MaSIFWaterAtomGraph):
    """Surface-extrusion query field + iterative equivariant convergence."""

    def __init__(self, cfg):
        super().__init__(cfg)
        # current epoch (set by trainer; reserved for an optional R_max anneal).
        self.register_buffer("_epoch", torch.zeros((), dtype=torch.long),
                             persistent=False)

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(int(epoch))

    # ------------------------------------------------------------------
    # centering (bf16 numerics); shared centroid, undone at predict exit.
    # ------------------------------------------------------------------
    def _center_batch(self, batch: Dict[str, Tensor]):
        if not getattr(self.cfg, "query_center", True):
            return torch.zeros(3, device=batch["surface_xyz"].device), batch
        c = batch["surface_xyz"].float().mean(0)
        cb = dict(batch)
        cb["surface_xyz"] = batch["surface_xyz"].float() - c
        ax = batch.get("atom_xyz")
        if ax is not None and ax.shape[0] > 0:
            cb["atom_xyz"] = ax.float() - c
        wx = batch.get("water_xyz")
        if wx is not None and wx.shape[0] > 0:
            cb["water_xyz"] = wx.float() - c
        return c, cb

    # ------------------------------------------------------------------
    def _cand_ctx_knn(self, pts: Tensor, h_v: Tensor, surface_xyz: Tensor,
                      k: int) -> Tensor:
        """cand_ctx[m] = mean fused trunk feature over point m's k nearest surface
        vertices, computed from the current coordinates."""
        M = pts.shape[0]
        if M == 0:
            return torch.zeros(0, h_v.shape[-1], device=h_v.device, dtype=h_v.dtype)
        e = knn_graph_xy(surface_xyz.float(), pts.float(), min(k, surface_xyz.shape[0]))
        src, dst = e[0], e[1]
        return scatter_mean(h_v[src], dst, dim_size=M)

    def _encode_cond(self, cbatch: Dict[str, Tensor]):
        """Run the trunk + atom branch once. Returns (cond, patch_logit)."""
        (patch_logit, vote_xyz, vote_obj, vote_logvar,
         h_v, h_surf, h_atom, atom_xyz) = self._heads(cbatch)
        cond = {
            "h_v": h_v, "h_surf": h_surf,
            "surface_xyz": cbatch["surface_xyz"],
            "surface_normal": cbatch["surface_normal"],
            "h_atom": h_atom, "atom_xyz": atom_xyz,
            "atom_entity_type": cbatch.get("atom_entity_type"),
            "atom_feat": cbatch.get("atom_feat"),   # donor/acceptor cols for H-bond geometry
        }
        if bool(getattr(self.cfg, "_surface_branch_off", False)) and atom_xyz is not None and atom_xyz.shape[0] > 0:
            # Atom-only mode. Nothing computed from the surface reaches the candidates: the atoms
            # take the place of the vertices everywhere downstream. Candidate context = mean embedding of the nearest
            # atoms (zero-padded to the trunk width); the candidate-"surface" edges of the refiner go to atoms and
            # carry no normal; the ranker's distance-to-surface becomes the distance to the nearest atom. The seeds
            # along surface normals must be switched off in the config (query_emit_normal=False).
            pad = torch.zeros(h_atom.shape[0], h_v.shape[-1] - h_atom.shape[-1], device=h_atom.device, dtype=h_atom.dtype)
            hv_a = torch.cat([h_atom, pad], dim=-1).to(h_v.dtype)
            cond.update({"h_v": hv_a, "h_surf": hv_a, "surface_xyz": atom_xyz.to(cbatch["surface_xyz"].dtype),
                         "surface_normal": torch.zeros_like(atom_xyz, dtype=cbatch["surface_normal"].dtype)})
        return cond, patch_logit

    def _converge(self, queries: Tensor, cond: Dict[str, Tensor], n_rounds: int
                  ) -> Tuple[List[Tensor], Tensor]:
        """Iterate the equivariant refiner K rounds. Returns (positions after each
        round, final occupancy logit). cand_ctx and edges are rebuilt from the
        current coordinates each round."""
        h_v = cond["h_v"]; surf = cond["surface_xyz"]
        k = int(getattr(self.cfg, "refine_w_surf_knn", 8))
        x = queries
        per_round: List[Tensor] = []
        conf = torch.zeros(x.shape[0], device=x.device, dtype=h_v.dtype)
        nr = max(int(n_rounds), 1)
        for r in range(nr):
            cand_ctx = self._cand_ctx_knn(x, h_v, surf, k)
            t = torch.full((x.shape[0],), r / max(nr - 1, 1),
                           device=x.device, dtype=cand_ctx.dtype)
            x, conf = self.refiner(
                cand_xyz=x, cand_ctx=cand_ctx,
                h_surf=cond["h_surf"], surface_xyz=surf,
                surface_normal=cond["surface_normal"],
                h_atom=cond["h_atom"], atom_xyz=cond["atom_xyz"],
                atom_entity_type=cond["atom_entity_type"],
                noise_scale=0.0, t=t,
            )
            per_round.append(x)
        return per_round, conf

    # ------------------------------------------------------------------
    # training forward.
    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        device = cond["surface_xyz"].device
        water = cb.get("water_xyz")
        nw = 0 if water is None else int(water.shape[0])

        # ---- emit + (train) water-aware subsample of the query cloud ----
        q_all = emit_query_field(
            cond["surface_xyz"], cond["surface_normal"],
            cond["atom_xyz"], cb.get("atom_feat"), cfg,
            max_q=int(getattr(cfg, "query_infer_max_q", 20000)), device=device)
        r_cap = float(getattr(cfg, "query_r_cap_A", 1.5))
        max_q = int(getattr(cfg, "query_train_max_q", 6000))
        if nw > 0 and q_all.shape[0] > 0:
            d0 = torch.cdist(q_all.float(), water.float()).min(dim=1).values  # [Qall]
            pos_idx = torch.nonzero(d0 < (1.5 * r_cap), as_tuple=False).squeeze(-1)
            neg_idx = torch.nonzero(d0 >= (1.5 * r_cap), as_tuple=False).squeeze(-1)
            # Total capped at max_q. If positives overflow, subsample positives
            # (no negatives); else keep all positives + negatives up to the
            # neg:pos ratio and the remaining budget.
            if pos_idx.numel() >= max_q:
                sel = torch.randperm(pos_idx.numel(), device=device)[:max_q]
                keep = pos_idx[sel]
            else:
                n_pos = pos_idx.numel()
                neg_budget = min(int(neg_idx.numel()),
                                 max(1, int(getattr(cfg, "query_neg_per_pos", 3.0) * max(n_pos, 1))),
                                 max_q - n_pos)
                if neg_budget > 0 and neg_idx.numel() > 0:
                    nsel = torch.randperm(neg_idx.numel(), device=device)[:neg_budget]
                    keep = torch.cat([pos_idx, neg_idx[nsel]])
                else:
                    keep = pos_idx
            queries = q_all[keep]
        else:
            queries = q_all[:max_q]

        per_round, occ_logit = self._converge(
            queries, cond, int(getattr(cfg, "query_rounds", 4)))
        final_x = per_round[-1]
        Q = final_x.shape[0]

        # ---- targets from the final converged positions ----
        if nw > 0 and Q > 0:
            d = torch.cdist(final_x.float(), water.float())          # [Q, Nw]
            d_q, nn_idx = d.min(dim=1)                                # [Q]
            s = float(getattr(cfg, "query_soft_label_s_A", 0.7))
            occ_target = torch.exp(-(d_q / s) ** 2)                   # [Q] in (0,1]
            off_gate = d_q < r_cap                                    # [Q] bool
            off_target = water[nn_idx]                                # [Q, 3]
            # K nearest queries per true water (support of the recall term)
            kk = min(int(getattr(cfg, "query_k_rec", 8)), Q)
            rec_q_idx = torch.topk(d, kk, dim=0, largest=False).indices  # [K, Nw]
        else:
            d_q = torch.zeros(Q, device=device)
            occ_target = torch.zeros(Q, device=device)
            off_gate = torch.zeros(Q, dtype=torch.bool, device=device)
            off_target = final_x.detach()
            rec_q_idx = torch.zeros(0, 0, dtype=torch.long, device=device)

        # ---- saliency target: vertex has a water in [lo,hi] ----
        sal_target = torch.zeros(patch_logit.shape[0], device=device)
        if nw > 0:
            lo = float(getattr(cfg, "query_sal_lo_A", 1.0))
            hi = float(getattr(cfg, "query_sal_hi_A", 3.5))
            dv = torch.cdist(cond["surface_xyz"].float(), water.float()).min(dim=1).values
            sal_target = ((dv >= lo) & (dv <= hi)).float()

        return {
            "occ_logit": occ_logit,
            "occ_target": occ_target,
            "d_q": d_q,
            "per_round": per_round,              # list of [Q,3] (after each round)
            "off_target": off_target,            # [Q,3]
            "off_gate": off_gate,                # [Q] bool
            "rec_q_idx": rec_q_idx,              # [K, Nw]
            "saliency_logit": patch_logit,       # [N_s]
            "sal_target": sal_target,            # [N_s]
            "water_xyz": water,                  # centered
            "n_query": torch.tensor(float(Q), device=device),
        }

    # ------------------------------------------------------------------
    # predict: emit -> converge -> occupancy -> decode -> un-center.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        device = cond["surface_xyz"].device

        queries = emit_query_field(
            cond["surface_xyz"], cond["surface_normal"],
            cond["atom_xyz"], cb.get("atom_feat"), cfg,
            max_q=int(getattr(cfg, "query_infer_max_q", 20000)),
            device=device, generator=generator)
        if queries.shape[0] == 0:
            empty = torch.zeros(0, 3, device=device)
            return {"water_xyz": empty, "confidence": torch.zeros(0, device=device),
                    "patch_logit": patch_logit, "all_preds": empty,
                    "all_conf": torch.zeros(0, device=device)}

        per_round, occ_logit = self._converge(
            queries, cond, int(getattr(cfg, "query_rounds", 4)))
        final_x = per_round[-1].float()
        p_q = torch.sigmoid(occ_logit.float())                       # [Q]

        cents, conf = find_centroids(
            final_x, p_q,
            cap=float(getattr(cfg, "query_cap", 0.10)),
            cluster_distance=float(getattr(cfg, "query_cluster_distance_A", 1.52)),
            clash_distance=float(getattr(cfg, "query_clash_distance_A", 2.2)),
        )
        # un-center back to the original PDB frame
        cents = cents + center
        all_preds = final_x + center
        return {
            "water_xyz": cents,
            "confidence": conf,
            "patch_logit": patch_logit,
            "all_preds": all_preds,
            "all_conf": p_q,
        }
