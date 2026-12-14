"""One-step drifting generator (MaSIFWaterDrift).

Subclasses MaSIFWaterHbond and reuses its trunk, emitter, SE(3) refiner, H-bond edges, ranker features and
predict(). Two methods are overridden:

  * forward()  - training: emit -> prior a = X0 + sigma * eps -> one refiner pass -> x. The drifting field
                 V(x) is computed against this structure's waters (positives) and x itself (negatives);
                 losses.py regresses x onto stopgrad(x + V).
  * _rollout() - inference: K draws, each one refiner pass from a prior of width sigma_d. Returns the same
                 4-tuple as MaSIFWaterFlow._rollout, so predict() and ranker_features apply unchanged.

The refiner's time input t carries the noise level: t = (sigma - sigma_min) / (sigma_max - sigma_min)
(drift_sigma_cond), so one network serves every prior width.

Ranker cue `tvar`: spread of the K draws from the same seed (draw d of seed i is x_i^d), i.e. how sensitive
the seed's destination is to the noise.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from ..hbond.model import MaSIFWaterHbond
from ..flow.flow import widen_prior
from .drift import drift_field


class MaSIFWaterDrift(MaSIFWaterHbond):

    def __init__(self, cfg):
        super().__init__(cfg)
        if bool(getattr(cfg, "drift_train_conf_only", False)):     # train only refiner.confidence_head
            for n, p in self.named_parameters():
                p.requires_grad_(n.startswith("refiner.confidence_head."))

    @torch.no_grad()
    def _conf_target(self, xd: Tensor, water: Tensor) -> Tensor:
        """Per-point target of the conf head (float in [0,1]); see drift_conf_label in model/config.py."""
        cfg = self.cfg
        D = torch.cdist(xd, water)                                          # [M, W]
        rule = str(getattr(cfg, "drift_conf_label", "within"))
        if rule == "shell":
            r_w = D.min(0).values + float(getattr(cfg, "drift_conf_shell_b", 0.2))   # per water: nearest point + b
            return (D <= r_w.unsqueeze(0)).any(1).float()
        if rule == "share":
            R = float(getattr(cfg, "drift_conf_share_R", 1.5)); T = float(getattr(cfg, "drift_conf_share_T", 0.3))
            logit = (-D / T).masked_fill(D > R, float("-inf"))
            w = torch.softmax(logit, dim=0)                                 # over points, per water
            w = torch.nan_to_num(w, nan=0.0)                                # a water with no point within R
            return w.sum(1).clamp(max=1.0)
        return (D.min(1).values <= float(getattr(cfg, "drift_pos_cutoff_A", 1.0))).float()

    def _sigma_range(self) -> Tuple[float, float]:
        return (float(getattr(self.cfg, "flow_prior_sigma_min", 0.5)),
                float(getattr(self.cfg, "flow_prior_sigma_max", 4.0)))

    def _sigma_to_t(self, sigma: float) -> float:
        if not bool(getattr(self.cfg, "drift_sigma_cond", True)):
            return 0.0
        s_min, s_max = self._sigma_range()
        return min(max((sigma - s_min) / max(s_max - s_min, 1e-6), 0.0), 1.0)

    def _one_step(self, a: Tensor, sigma: float, cond: Dict, return_hidden: bool, generator=None):
        cand_ctx = self._cand_ctx_knn(a, cond["h_v"], cond["surface_xyz"],
                                      int(getattr(self.cfg, "refine_w_surf_knn", 8)))
        t = torch.full((a.shape[0],), self._sigma_to_t(sigma), device=a.device, dtype=cand_ctx.dtype)
        return self.refiner(
            cand_xyz=a, cand_ctx=cand_ctx, h_surf=cond["h_surf"],
            surface_xyz=cond["surface_xyz"], surface_normal=cond["surface_normal"],
            h_atom=cond["h_atom"], atom_xyz=cond["atom_xyz"],
            atom_entity_type=cond["atom_entity_type"],
            noise_scale=0.0, t=t, return_hidden=return_hidden, generator=generator,
            **self._refiner_extra_kwargs(cond))

    def _drift_subsample(self, X0: Tensor, water: Tensor) -> Tensor:
        if str(getattr(self.cfg, "drift_train_subsample", "uniform")) == "water":
            return self._train_subsample(X0, water)          # water-aware 1:3 budget
        maxq = int(getattr(self.cfg, "drift_train_max_q", 3000))
        if X0.shape[0] <= maxq:
            return X0
        return X0[torch.randperm(X0.shape[0], device=X0.device)[:maxq]]

    # ------------------------------------------------------------------
    # inference: K one-step draws. Signature/return identical to MaSIFWaterFlow._rollout.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _rollout(self, X0: Tensor, cond: Dict, generator=None
                 ) -> Tuple[Tensor, List[Tensor], Tensor, Tensor]:
        dev = X0.device
        K = int(getattr(self.cfg, "flow_K", 3))
        s_min, s_max = self._sigma_range()
        sig = torch.linspace(s_min, s_max, K).tolist() if K > 1 else [s_max]
        draws, confs = [], []
        for d in range(K):
            g = torch.Generator(device=dev); g.manual_seed(1234 + d)
            a = widen_prior(X0, float(sig[d]), generator=g)
            x, conf_logit, _ = self._one_step(a, float(sig[d]), cond, return_hidden=True, generator=g)
            draws.append(x.float()); confs.append(conf_logit)
        if K > 1:
            spread = torch.stack(draws, 0).std(0).norm(dim=-1)          # [Q] same seed across draws
            tvar = spread.repeat(K)
        else:
            tvar = torch.zeros(draws[0].shape[0], device=dev)
        return torch.cat(draws, 0), draws, tvar, torch.cat(confs, 0)

    # ------------------------------------------------------------------
    # training forward
    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        dev = cond["surface_xyz"].device
        water = cb.get("water_xyz")
        water = water.float() if (water is not None and water.shape[0] > 0) \
            else torch.zeros(0, 3, device=dev)

        X0 = self._emit(cond, cb, max_q=int(getattr(cfg, "flow_n_samples", 8000)))
        X0 = self._drift_subsample(X0, water)

        if X0.shape[0] == 0 or water.shape[0] == 0:
            z3 = torch.zeros(0, 3, device=dev); z = torch.zeros(0, device=dev)
            return {"x": z3, "V": z3, "is_pos": torch.zeros(0, dtype=torch.bool, device=dev),
                    "conf_logit": z, "patch_logit": patch_logit,
                    "patch_has_water": cb.get("patch_has_water"), "water_xyz": water, "diag": {}}

        s_min, s_max = self._sigma_range()
        sigma0 = s_min + float(torch.rand(1, device=dev).item()) * (s_max - s_min)
        a = X0.float() + sigma0 * torch.randn(X0.shape, device=dev, dtype=torch.float32)
        x, conf_logit = self._one_step(a, sigma0, cond, return_hidden=False)

        # drifting field + diagnostics in fp32, outside autocast, without gradient
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            xd = x.detach().float()
            V, diag = drift_field(xd, water, tuple(getattr(cfg, "drift_taus", (0.3, 0.7, 1.5))),
                                  normalize=bool(getattr(cfg, "drift_normalize", True)),
                                  clamp_A=float(getattr(cfg, "drift_clamp_A", 0.0)))
            d = torch.cdist(xd, water)
            is_pos = d.min(1).values <= float(getattr(cfg, "drift_pos_cutoff_A", 1.0))
            conf_target = self._conf_target(xd, water)
            diag["cov@1.0"] = float((d.min(0).values <= 1.0).float().mean())
            diag["cov@0.5"] = float((d.min(0).values <= 0.5).float().mean())
            diag["sigma"] = sigma0

        return {"x": x.float(), "V": V, "is_pos": is_pos, "conf_target": conf_target, "conf_logit": conf_logit,
                "patch_logit": patch_logit, "patch_has_water": cb.get("patch_has_water"),
                "water_xyz": water, "diag": diag}
