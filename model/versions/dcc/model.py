"""Diffuse-Converge-Calibrate (DCC) decoder.

A conditional coordinate-diffusion decoder: the emitter cloud is the high-recall seed; the
tanh-bounded EGNN (self.refiner) is the SE(3)-equivariant x0-denoiser; a pLDDT-style binned
self-correctness head (targets from the metrics.py matcher) scores the candidates.

Subclass of MaSIFWaterQuery; inherits its trunk, emitter, refiner and centering.
"""
from __future__ import annotations
from typing import Dict, Optional

import torch
from torch import nn, Tensor

from ..query.model import MaSIFWaterQuery
from ..query.query_emit import emit_query_field
from .decode import find_centroids_dcc
from .diffusion import ve_sigma_ladder


class MaSIFWaterDCC(MaSIFWaterQuery):
    def __init__(self, cfg):
        super().__init__(cfg)
        H = int(cfg.surface_hidden)
        self.conf_bins = tuple(getattr(cfg, "dcc_conf_bins", (0.5, 1.0, 1.5, 2.0, 3.0)))
        self.n_bins = len(self.conf_bins) + 1                 # +1 overflow / null bin
        self.conf_head = nn.Sequential(
            nn.Linear(H, H), nn.GELU(), nn.LayerNorm(H), nn.Linear(H, self.n_bins))
        self.count_head = nn.Sequential(nn.Linear(H, 64), nn.GELU(), nn.Linear(64, 1))
        self.fuse_a = nn.Parameter(torch.tensor(1.0))         # self-conf weight
        self.fuse_b = nn.Parameter(torch.tensor(0.0))         # agreement weight
        # _epoch buffer + set_epoch inherited from MaSIFWaterQuery (drives stage_lambdas)

    # ---- helpers ----
    def _bin_edges(self, device):
        return torch.tensor(self.conf_bins, device=device, dtype=torch.float32)

    def all_conf_from_logits(self, bin_logits: Tensor) -> Tensor:
        """P(d_near <= dcc_conf_pos_cutoff_A) = softmax mass over bins within the cutoff."""
        edges = self._bin_edges(bin_logits.device)
        cutoff = float(self.cfg.dcc_conf_pos_cutoff_A)
        nle = int((edges <= cutoff + 1e-6).sum().item())
        p = torch.softmax(bin_logits.float(), dim=-1)
        return p[:, :nle].sum(-1).clamp(1e-6, 1 - 1e-6)

    def _emit(self, cond, cb, max_q, generator=None):
        return emit_query_field(
            cond["surface_xyz"], cond["surface_normal"], cond["atom_xyz"],
            cb.get("atom_feat"), self.cfg, max_q=max_q,
            device=cond["surface_xyz"].device, generator=generator)

    def _train_subsample(self, X0: Tensor, water: Tensor) -> Tensor:
        cfg = self.cfg
        maxq = int(getattr(cfg, "dcc_train_max_q", 3000))
        if X0.shape[0] == 0 or water.shape[0] == 0:
            return X0[:maxq]
        d = torch.cdist(X0.float(), water.float()).min(1).values
        r = float(getattr(cfg, "query_r_cap_A", 1.5))
        pos = torch.nonzero(d < r, as_tuple=False).squeeze(-1)
        neg = torch.nonzero(d >= r, as_tuple=False).squeeze(-1)
        keep = int(float(getattr(cfg, "dcc_neg_per_pos", 3.0)) * max(pos.numel(), 1))
        if neg.numel() > keep:
            neg = neg[torch.randperm(neg.numel(), device=X0.device)[:keep]]
        idx = torch.cat([pos, neg])
        if idx.numel() > maxq:
            idx = idx[torch.randperm(idx.numel(), device=X0.device)[:maxq]]
        return X0[idx]

    def _refine(self, x, cond, t_frac, generator=None):
        ctx = self._cand_ctx_knn(x, cond["h_v"], cond["surface_xyz"], 8)
        t = torch.full((x.shape[0],), float(t_frac), device=x.device)
        x0, _, h = self.refiner(
            cand_xyz=x, cand_ctx=ctx, h_surf=cond["h_surf"],
            surface_xyz=cond["surface_xyz"], surface_normal=cond["surface_normal"],
            h_atom=cond["h_atom"], atom_xyz=cond["atom_xyz"],
            atom_entity_type=cond["atom_entity_type"],
            noise_scale=0.0, t=t, return_hidden=True, generator=generator)
        return x0.float(), h

    # ---- training forward (single-step x0 denoise + optional 2-step rollout) ----
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        device = cond["surface_xyz"].device
        water = cb["water_xyz"].float()
        X0 = self._emit(cond, cb, max_q=int(getattr(cfg, "dcc_n_samples", 8000)))
        X0 = self._train_subsample(X0, water)
        if X0.shape[0] == 0:
            z = torch.zeros(0, device=device)
            return {"x0_hat": torch.zeros(0, 3, device=device), "bin_logits": torch.zeros(0, self.n_bins, device=device),
                    "all_conf": z, "count_logit": torch.zeros(1, device=device),
                    "patch_logit": patch_logit, "water_xyz": water,
                    "patch_has_water": cb.get("patch_has_water")}

        s_min = float(cfg.dcc_sigma_min); s_max = float(cfg.dcc_sigma_max)
        u = torch.rand(1, device=device)
        sigma = float((s_max * (s_min / s_max) ** u).item())
        x_noised = X0 + sigma * torch.randn(X0.shape, device=device)
        x0_hat, h_final = self._refine(x_noised, cond, float(u.item()))

        # 2-step rollout (reduces train/infer shift): re-noise own prediction, predict again
        if torch.rand(1, device=device).item() < float(getattr(cfg, "dcc_p_roll", 0.5)):
            x1 = x0_hat.detach() + (sigma * 0.5) * torch.randn(x0_hat.shape, device=device)
            x0_hat, h_final = self._refine(x1, cond, float(u.item()))

        bin_logits = self.conf_head(h_final)
        count_logit = self.count_head(cond["h_v"].mean(0, keepdim=True)).squeeze(-1)   # [1]
        return {
            "x0_hat": x0_hat, "h_final": h_final, "bin_logits": bin_logits,
            "all_conf": self.all_conf_from_logits(bin_logits),
            "count_logit": count_logit, "patch_logit": patch_logit,
            "water_xyz": water, "patch_has_water": cb.get("patch_has_water"),
        }

    # ---- ensemble agreement (invariant radius count) ----
    @staticmethod
    def _agreement(X: Tensor, radius: float) -> Tensor:
        from scipy.spatial import cKDTree
        xs = X.detach().float().cpu().numpy()
        if xs.shape[0] == 0:
            return torch.zeros(0, device=X.device)
        cnt = cKDTree(xs).query_ball_point(xs, radius, return_length=True)
        return torch.tensor(cnt, device=X.device, dtype=torch.float32) / max(xs.shape[0], 1)

    # ---- PREDICT (K-draw annealed x0-predict/renoise loop) ----
    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        device = cond["surface_xyz"].device
        X0 = self._emit(cond, cb, max_q=int(getattr(cfg, "dcc_n_samples", 8000)), generator=generator)
        if X0.shape[0] == 0:
            empty = torch.zeros(0, 3, device=device)
            return {"water_xyz": empty, "confidence": torch.zeros(0, device=device),
                    "patch_logit": patch_logit, "all_preds": empty, "all_conf": torch.zeros(0, device=device)}
        sigmas = ve_sigma_ladder(cfg, device); T = sigmas.shape[0]
        K = int(getattr(cfg, "dcc_K", 3))
        draws_x, draws_h = [], []
        for d in range(K):
            g = torch.Generator(device=device); g.manual_seed(1234 + d)
            x = X0 + float(sigmas[0]) * torch.randn(X0.shape, device=device, generator=g)
            h_final = None
            for k in range(T):
                x0, h_final = self._refine(x, cond, k / max(T - 1, 1), generator=g)
                x = x0 + float(sigmas[k + 1]) * torch.randn(x0.shape, device=device, generator=g) if k < T - 1 else x0
            draws_x.append(x); draws_h.append(h_final)
        Xall = torch.cat(draws_x, 0); Hall = torch.cat(draws_h, 0)
        c_self = self.all_conf_from_logits(self.conf_head(Hall))
        agree = self._agreement(Xall, radius=1.0)
        az = (agree - agree.mean()) / (agree.std() + 1e-6)
        all_conf = torch.sigmoid(self.fuse_a * torch.logit(c_self) + self.fuse_b * az)
        cents, conf = find_centroids_dcc(
            Xall, all_conf, cap=float(getattr(cfg, "dcc_cap", 0.0)),
            cluster_distance=float(cfg.dcc_cluster_distance_A),
            clash_distance=float(cfg.dcc_clash_distance_A),
            max_keep=int(getattr(cfg, "dcc_decode_max_keep", 8000)))
        return {"water_xyz": cents + center, "confidence": conf, "patch_logit": patch_logit,
                "all_preds": Xall + center, "all_conf": all_conf}
