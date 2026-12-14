"""MaSIFWaterAtomGraph: surface vote model with a protein-atom branch.

  * SurfaceGraphEncoder (model/common/surface_encoder.py): FC80 features on the
    geodesic surface graph, SE(3)-invariant; the primary trunk.
  * GeodesicVotePool (model/versions/vote/vote_pool.py): on-surface context.
  * AtomGraphEncoder + AtomToSurfaceFusion (atom_encoder.py): heavy-atom
    context concatenated into the per-vertex fusion.
  * VoteHead: per-vertex world-coordinate vote
    vote_xyz = xyz + normal_prior_A * n̂ + disp, plus objectness and log-variance
    (not rotation-equivariant; training data is not rotation-augmented).
  * EquivariantRefiner (refiner.py): EGNN rounds over DBSCAN vote-cluster
    centroids with frozen surface/atom context; outputs refined positions and
    a per-candidate confidence.

Training and inference use the same DBSCAN-then-refine candidate operator; the
refined set is trained with a Hungarian set loss. Inference keeps candidates
with confidence > set_det_threshold after NMS.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from ...config import MaSIFWaterConfig
from ...common.surface_encoder import SurfaceGraphEncoder
from ..vote.vote_pool import GeodesicVotePool
from .atom_encoder import AtomGraphEncoder, AtomToSurfaceFusion
from .refiner import EquivariantRefiner


class MaSIFWaterAtomGraph(nn.Module):
    """Vote backbone + atom branch + atom→surface fusion + equivariant
    candidate refiner with learned confidence."""

    def __init__(self, cfg: MaSIFWaterConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.surface_hidden
        H_a = getattr(cfg, "atom_hidden", 64)
        self.H = H
        self.H_a = H_a

        # _atom_branch_off: atom encoder / fusion are not built; the refiner gets
        # an empty atom set and h_atom2surf is a zero block of width H_a, so the
        # fusion input width is unchanged.
        self._atom_branch_off = bool(getattr(cfg, "_atom_branch_off", False))

        # Module 1: geodesic surface encoder (primary trunk).
        # encoder_dual_distance=True -> edge feature [RBF(geo)‖RBF(euc)‖n·n].
        self.surface_encoder = SurfaceGraphEncoder(cfg)

        # Module 2: on-surface geodesic context pool.
        self.vote_pool = GeodesicVotePool(hidden=H, sigmas=cfg.pool_geo_sigma)

        # Module 2b: protein-atom encoder + atom→surface cross-attention.
        if not self._atom_branch_off:
            self.atom_encoder = AtomGraphEncoder(cfg)
            self.atom_to_surface = AtomToSurfaceFusion(cfg)
        else:
            self.atom_encoder = None
            self.atom_to_surface = None

        # Module 3: fuse self-feature (encoder h) + pooled neighbour context
        # (h_pool) + atom→surface context (h_atom2surf). Input width = H*2 + H_a.
        self.fusion = nn.Sequential(
            nn.Linear(H * 2 + H_a, H * 2),
            nn.SiLU(),
            nn.Linear(H * 2, H),
            nn.SiLU(),
            nn.LayerNorm(H),
        )

        # Module 4: per-vertex VoteHead -> [disp(3), objectness(1), logvar(1)].
        # World-coordinate displacement (see module docstring).
        self.vote_head = nn.Sequential(
            nn.Linear(H, H),
            nn.SiLU(),
            nn.Linear(H, 5),
        )
        # Warm start: disp ≈ 0, objectness prior negative.
        with torch.no_grad():
            self.vote_head[-1].weight.mul_(0.1)
            self.vote_head[-1].bias.zero_()
            self.vote_head[-1].bias[3] = -2.0

        # Module 5: equivariant refiner + learned confidence. Consumes cand_ctx
        # (mean of fused h_v over each cluster's voters, width H), surface
        # context (H) and atom context (H_a).
        self.refiner = EquivariantRefiner(cfg)

    # ------------------------------------------------------------------
    # encode / head path (shared by forward + predict)
    # ------------------------------------------------------------------
    def _encode(self, batch: Dict[str, Tensor]):
        return self.surface_encoder(
            batch["surface_xyz"], batch["surface_normal"], batch["surface_feat"],
            geo_edges=batch.get("surface_geo_edges"),
            geo_dist=batch.get("surface_geo_dist"),
        )

    def _atom_context(self, batch: Dict[str, Tensor], h_dtype: torch.dtype,
                      device: torch.device, n_surf: int):
        """Run the atom branch. Returns (h_atom, atom_xyz, h_atom2surf).

        Returns empty atoms and a zero [n_surf, H_a] block when the branch is
        off or the sample has no atoms.
        """
        H_a = self.H_a
        atom_xyz = batch.get("atom_xyz")
        have_atoms = (not self._atom_branch_off) and (atom_xyz is not None) \
            and (atom_xyz.shape[0] > 0)
        if not have_atoms:
            empty_h = torch.zeros(0, H_a, device=device, dtype=h_dtype)
            empty_x = torch.zeros(0, 3, device=device, dtype=batch["surface_xyz"].dtype)
            h_a2s = torch.zeros(n_surf, H_a, device=device, dtype=h_dtype)
            return empty_h, empty_x, h_a2s

        h_atom = self.atom_encoder(
            atom_xyz, batch["atom_feat"], batch["atom_entity_type"],
        )                                                                  # [N_a, H_a]
        h_atom2surf = self.atom_to_surface(
            h_atom, atom_xyz, batch["surface_xyz"], batch["surface_normal"],
        )                                                                  # [N_s, H_a]
        return h_atom, atom_xyz, h_atom2surf

    def _heads(self, batch: Dict[str, Tensor]):
        """Shared forward path. Returns
        (patch_logit, vote_xyz, vote_obj, vote_logvar, h_v, h_surf,
         h_atom, atom_xyz)."""
        h, patch_logit = self._encode(batch)                               # [N_s,H], [N_s]
        xyz = batch["surface_xyz"]

        h_pool = self.vote_pool(
            h, xyz,
            geo_edges=batch.get("surface_geo_edges"),
            geo_dist=batch.get("surface_geo_dist"),
        )                                                                  # [N_s, H]

        h_atom, atom_xyz, h_atom2surf = self._atom_context(
            batch, h_dtype=h.dtype, device=h.device, n_surf=xyz.shape[0])

        # fuse surface self-feature, pooled context and atom context.
        h_v = self.fusion(torch.cat([h, h_pool, h_atom2surf.to(h.dtype)], dim=-1))

        raw = self.vote_head(h_v)                                          # [N_s, 5]
        disp = raw[:, 0:3]
        vote_obj = raw[:, 3]
        vote_logvar = raw[:, 4]

        n = batch["surface_normal"]
        n_hat = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        vote_xyz = xyz + self.cfg.normal_prior_A * n_hat + disp            # [N_s, 3]
        return patch_logit, vote_xyz, vote_obj, vote_logvar, h_v, h, h_atom, atom_xyz

    # ------------------------------------------------------------------
    # candidate proposer: DBSCAN on the kept votes (non-diff, CPU/float32).
    # Returns (cand_xyz[M,3], cluster_member_idx: list of LongTensor of the
    # surface-vertex ids that fed each cluster). Used for both train and eval.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _propose(self, vote_xyz: Tensor, vote_obj: Tensor,
                 ) -> Tuple[Tensor, List[Tensor]]:
        from sklearn.cluster import DBSCAN
        cfg = self.cfg
        device = vote_xyz.device
        obj = torch.sigmoid(vote_obj.float())                              # [N_s]
        keep = obj > cfg.vote_obj_threshold
        kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)         # [K]
        if kept_idx.numel() == 0:
            return (torch.zeros(0, 3, device=device), [])

        x_keep = vote_xyz[kept_idx].detach().float().cpu().numpy()
        labels = DBSCAN(
            eps=cfg.vote_cluster_eps_A,
            min_samples=cfg.vote_cluster_min_samples,
        ).fit(x_keep).labels_
        kept_idx_cpu = kept_idx.cpu()

        cents: List[np.ndarray] = []
        members: List[Tensor] = []
        for lab in np.unique(labels):
            if lab == -1:
                continue                                                   # DBSCAN noise
            m = labels == lab
            cents.append(x_keep[m].mean(0))
            members.append(kept_idx_cpu[torch.from_numpy(np.nonzero(m)[0])].to(device))
        if not cents:
            return (torch.zeros(0, 3, device=device), [])
        cand_xyz = torch.tensor(np.asarray(cents), dtype=torch.float32, device=device)
        return cand_xyz, members

    def _cand_ctx(self, h_v: Tensor, members: List[Tensor]) -> Tensor:
        """cand_ctx[m] = mean of fused h_v over the surface vertices that fed
        cluster m. Differentiable: re-attaches gradient from the refiner back
        into h_v (and thence into the encoder + atom branch)."""
        if not members:
            return torch.zeros(0, self.H, device=h_v.device, dtype=h_v.dtype)
        ctx = torch.stack([h_v.index_select(0, idx).mean(0) for idx in members], dim=0)
        return ctx                                                         # [M, H]

    # ------------------------------------------------------------------
    # forward (TRAIN): deterministic, no noise.
    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        (patch_logit, vote_xyz, vote_obj, vote_logvar,
         h_v, h_surf, h_atom, atom_xyz) = self._heads(batch)

        # Candidate set from the same operator as inference. DBSCAN centroids
        # are detached; gradient flows through cand_ctx and the refiner.
        cand_xyz, members = self._propose(vote_xyz, vote_obj)
        cand_ctx = self._cand_ctx(h_v, members)                            # [M, H]

        # Equivariant refinement; cand_xyz_ref carries gradient through the
        # EGNN coord channel back into h_v / h_atom.
        cand_xyz_ref, cand_conf_logit = self.refiner(
            cand_xyz=cand_xyz, cand_ctx=cand_ctx,
            h_surf=h_surf, surface_xyz=batch["surface_xyz"],
            surface_normal=batch["surface_normal"],
            h_atom=h_atom, atom_xyz=atom_xyz,
            atom_entity_type=batch.get("atom_entity_type"),
        )

        return {
            # per-vertex terms (auxiliary losses)
            "patch_logit": patch_logit,
            "vote_xyz": vote_xyz,
            "vote_obj": vote_obj,
            "vote_logvar": vote_logvar,
            "voter_mask": batch.get("voter_mask"),
            "vote_target": batch.get("vote_target"),
            # refined candidate set (Hungarian set loss target)
            "cand_xyz_ref": cand_xyz_ref,         # [M, 3]
            "cand_conf_logit": cand_conf_logit,   # [M]
            "water_xyz": batch.get("water_xyz"),  # GT for the set matcher
        }

    # ------------------------------------------------------------------
    # predict (INFERENCE): returns the exact eval dict.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        cfg = self.cfg
        (patch_logit, vote_xyz, vote_obj, vote_logvar,
         h_v, h_surf, h_atom, atom_xyz) = self._heads(batch)
        device = vote_xyz.device

        # Propose: same DBSCAN operator as forward.
        cand_xyz, members = self._propose(vote_xyz, vote_obj)
        if cand_xyz.shape[0] == 0:
            empty = torch.zeros(0, 3, device=device)
            return {
                "water_xyz": empty,
                "confidence": torch.zeros(0, device=device),
                "patch_logit": patch_logit,
                "all_preds": empty,
                "all_conf": torch.zeros(0, device=device),
            }
        cand_ctx = self._cand_ctx(h_v, members)

        # Refine (frozen surface+atom context) + learned confidence.
        cand_xyz_ref, cand_conf_logit = self.refiner(
            cand_xyz=cand_xyz, cand_ctx=cand_ctx,
            h_surf=h_surf, surface_xyz=batch["surface_xyz"],
            surface_normal=batch["surface_normal"],
            h_atom=h_atom, atom_xyz=atom_xyz,
            atom_entity_type=batch.get("atom_entity_type"),
        )
        cand_xyz_ref = cand_xyz_ref.float()
        confidence = torch.sigmoid(cand_conf_logit.float())                # [M]

        # Confidence-ordered NMS at a small radius (default 0.5 A) to drop
        # near-duplicates while keeping closely spaced waters.
        keep_nms = self._nms(cand_xyz_ref, confidence,
                              radius=getattr(cfg, "set_nms_radius_A", 0.5))
        cand_xyz_ref = cand_xyz_ref[keep_nms]
        confidence = confidence[keep_nms]

        # Cardinality: keep candidates with confidence > τ (set on validation).
        tau = getattr(cfg, "set_det_threshold", cfg.vote_det_threshold)
        sel = confidence > tau

        return {
            "water_xyz": cand_xyz_ref[sel],
            "confidence": confidence[sel],
            "patch_logit": patch_logit,
            "all_preds": cand_xyz_ref,
            "all_conf": confidence,
        }

    @staticmethod
    def _nms(xyz: Tensor, conf: Tensor, radius: float) -> Tensor:
        """Greedy NMS: keep highest-confidence points, suppress any within
        `radius`. Returns a LongTensor of kept indices into `xyz`."""
        n = xyz.shape[0]
        if n == 0 or radius <= 0:
            return torch.arange(n, device=xyz.device)
        order = torch.argsort(conf, descending=True)
        d = torch.cdist(xyz, xyz)                                          # [n, n]
        suppressed = torch.zeros(n, dtype=torch.bool, device=xyz.device)
        keep: List[int] = []
        for i in order.tolist():
            if suppressed[i]:
                continue
            keep.append(i)
            near = d[i] < radius
            near[i] = False
            suppressed |= near
        return torch.tensor(keep, dtype=torch.long, device=xyz.device)

    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =====================================================================
# Noise-augmented iterative refiner. Same pipeline (encode -> atom -> fuse ->
# vote -> DBSCAN propose); only candidate placement differs:
#   * train: one random VE noise level perturbs the proposed centroids; the
#     refiner predicts the matched water (x0) in one call.
#   * predict: annealed x0-predict / renoise loop with the same refiner over a
#     decreasing sigma schedule, seeded on the proposed centroids.
# The number of candidates is still bounded by the DBSCAN proposer.
# =====================================================================
class MaSIFWaterAtomGraphDiff(MaSIFWaterAtomGraph):
    """VE-noise iterative candidate refinement on top of MaSIFWaterAtomGraph.

    Sigma schedule: geometric from diff_sigma_max to diff_sigma_min over
    diff_n_steps_infer steps.
    """

    def _sigma_schedule(self):
        cfg = self.cfg
        try:
            from .diffusion import ve_sigma_schedule  # type: ignore
            return ve_sigma_schedule(cfg)
        except Exception:                                              # noqa: BLE001
            n = int(getattr(cfg, "diff_n_steps_infer", 20))
            s_min = float(getattr(cfg, "diff_sigma_min", 0.1))
            s_max = float(getattr(cfg, "diff_sigma_max", 3.0))
            ramp = torch.linspace(0.0, 1.0, n)
            return s_max * (s_min / s_max) ** ramp                     # [n] decreasing

    # ---- TRAIN: one random noise level per forward ----
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        (patch_logit, vote_xyz, vote_obj, vote_logvar,
         h_v, h_surf, h_atom, atom_xyz) = self._heads(batch)
        cand_xyz, members = self._propose(vote_xyz, vote_obj)
        cand_ctx = self._cand_ctx(h_v, members)

        # sample one VE noise level (log-uniform in [s_min, s_max]); the refiner
        # perturbs internally and denoises toward the matched water.
        device = cand_xyz.device
        s_max = float(getattr(self.cfg, "diff_sigma_max", 3.0))
        s_min = float(getattr(self.cfg, "diff_sigma_min", 0.1))
        u = torch.rand(1, device=device)
        sigma = (s_max * (s_min / s_max) ** u).item()
        M = cand_xyz.shape[0]
        t = torch.full((M,), float(u.item()), device=device)

        cand_xyz_ref, cand_conf_logit = self.refiner(
            cand_xyz=cand_xyz, cand_ctx=cand_ctx,
            h_surf=h_surf, surface_xyz=batch["surface_xyz"],
            surface_normal=batch["surface_normal"],
            h_atom=h_atom, atom_xyz=atom_xyz,
            atom_entity_type=batch.get("atom_entity_type"),
            noise_scale=sigma, t=t,
        )
        return {
            "patch_logit": patch_logit,
            "vote_xyz": vote_xyz,
            "vote_obj": vote_obj,
            "vote_logvar": vote_logvar,
            "voter_mask": batch.get("voter_mask"),
            "vote_target": batch.get("vote_target"),
            "cand_xyz_ref": cand_xyz_ref,
            "cand_conf_logit": cand_conf_logit,
            "water_xyz": batch.get("water_xyz"),
        }

    # ---- PREDICT: annealed x0-predict / renoise loop ----
    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        cfg = self.cfg
        (patch_logit, vote_xyz, vote_obj, vote_logvar,
         h_v, h_surf, h_atom, atom_xyz) = self._heads(batch)
        device = vote_xyz.device

        cand_xyz, members = self._propose(vote_xyz, vote_obj)
        if cand_xyz.shape[0] == 0:
            empty = torch.zeros(0, 3, device=device)
            return {"water_xyz": empty, "confidence": torch.zeros(0, device=device),
                    "patch_logit": patch_logit, "all_preds": empty,
                    "all_conf": torch.zeros(0, device=device)}
        cand_ctx = self._cand_ctx(h_v, members)
        M = cand_xyz.shape[0]

        # The refiner is an x0-predictor. Seed at sigma_max; at each step run a
        # pure denoise (noise_scale=0) and re-noise the prediction to the next,
        # lower sigma.
        sigmas = self._sigma_schedule().to(device)
        n_steps = sigmas.shape[0]
        eps0 = torch.randn(cand_xyz.shape, device=device, dtype=cand_xyz.dtype,
                           generator=generator)
        x = cand_xyz + float(sigmas[0].item()) * eps0          # seed at sigma_max
        cand_conf_logit = torch.zeros(M, device=device)
        for k in range(n_steps):
            t = torch.full((M,), k / max(n_steps - 1, 1), device=device)
            x0, cand_conf_logit = self.refiner(
                cand_xyz=x, cand_ctx=cand_ctx,
                h_surf=h_surf, surface_xyz=batch["surface_xyz"],
                surface_normal=batch["surface_normal"],
                h_atom=h_atom, atom_xyz=atom_xyz,
                atom_entity_type=batch.get("atom_entity_type"),
                noise_scale=0.0, t=t, generator=generator,       # pure x0 predict
            )
            if k < n_steps - 1:
                eps = torch.randn(x0.shape, device=device, dtype=x0.dtype,
                                  generator=generator)
                x = x0 + float(sigmas[k + 1].item()) * eps       # renoise to next level
            else:
                x = x0

        cand_xyz_ref = x.float()
        confidence = torch.sigmoid(cand_conf_logit.float())
        keep_nms = self._nms(cand_xyz_ref, confidence,
                             radius=getattr(cfg, "set_nms_radius_A", 0.5))
        cand_xyz_ref = cand_xyz_ref[keep_nms]
        confidence = confidence[keep_nms]
        tau = getattr(cfg, "set_det_threshold", cfg.vote_det_threshold)
        sel = confidence > tau
        return {
            "water_xyz": cand_xyz_ref[sel],
            "confidence": confidence[sel],
            "patch_logit": patch_logit,
            "all_preds": cand_xyz_ref,
            "all_conf": confidence,
        }
