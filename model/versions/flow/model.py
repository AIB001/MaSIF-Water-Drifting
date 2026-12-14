"""Conditional flow-matching water generator (MaSIFWaterFlow).

Subclasses MaSIFWaterRanker and reuses its trunk (`_encode_cond`), emitter (`_emit`), train subsample
(`_train_subsample`), WaterRanker + `ranker_features` and decode. Overrides:

  * forward()   - flow-matching training: emit -> widen to a broad prior -> couple to crystal waters ->
                  sample x_t on the straight path -> refiner predicts the endpoint x1_hat
                  (endpoint SmoothL1 loss in flow/losses.py).
  * _rollout()  - inference: one Euler ODE per draw from the widened prior;
                  returns (Xall, draws, tvar, conf_logit).
  * predict()   - uses the 4-tuple rollout; in gen mode ranks by the refiner's confidence head.

The refiner is the SE(3)-equivariant EGNN refiner, conditioned on a continuous `t`.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from ..ranker.model import MaSIFWaterRanker
from .flow import widen_prior, ode_sample, assign_targets_per_water_knn, FlowMatchingHead


class MaSIFWaterFlow(MaSIFWaterRanker):
    """Flow-matching generator on the MaSIF trunk and refiner."""

    # Hook for subclasses to pass extra refiner kwargs (e.g. atom_hbond_dir); none here.
    def _refiner_extra_kwargs(self, cond: Dict) -> Dict:
        return {}

    # ------------------------------------------------------------------
    # inference rollout: K Euler-ODE draws from a widened prior.
    # returns (Xall, draws, tvar, conf_logit).
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _rollout(self, X0: Tensor, cond: Dict, generator=None
                 ) -> Tuple[Tensor, List[Tensor], Tensor]:
        cfg = self.cfg
        dev = X0.device
        K = int(getattr(cfg, "flow_K", 3))
        n_steps = int(getattr(cfg, "flow_n_steps", 10))
        t_eps = float(getattr(cfg, "flow_t_eps", 0.05))
        s_min = float(getattr(cfg, "flow_prior_sigma_min", 0.5))
        s_max = float(getattr(cfg, "flow_prior_sigma_max", 4.0))
        k_ctx = int(getattr(cfg, "refine_w_surf_knn", 8))
        # per-draw prior width spans [s_min, s_max] -> a transport-scale ensemble
        sig = (torch.linspace(s_min, s_max, K).tolist() if K > 1 else [s_max])
        h_v = cond["h_v"]; surf = cond["surface_xyz"]

        def make_refine_fn(g):
            def refine_fn(x, t):
                cand_ctx = self._cand_ctx_knn(x, h_v, surf, k_ctx)
                tv = torch.full((x.shape[0],), float(t), device=dev, dtype=cand_ctx.dtype)
                x1, conf, h = self.refiner(
                    cand_xyz=x, cand_ctx=cand_ctx, h_surf=cond["h_surf"],
                    surface_xyz=surf, surface_normal=cond["surface_normal"],
                    h_atom=cond["h_atom"], atom_xyz=cond["atom_xyz"],
                    atom_entity_type=cond["atom_entity_type"],
                    noise_scale=0.0, t=tv, return_hidden=True, generator=g,
                    **self._refiner_extra_kwargs(cond))
                return x1.float(), conf, h
            return refine_fn

        draws, tvars, confs = [], [], []
        for d in range(K):
            g = torch.Generator(device=dev); g.manual_seed(1234 + d)
            a = widen_prior(X0, float(sig[d]), generator=g)
            x_final, conf_logit, _, x1_stack = ode_sample(make_refine_fn(g), a, n_steps, t_eps)
            draws.append(x_final)
            confs.append(conf_logit)                        # refiner's trained "near-water" logit
            # per-point endpoint trajectory spread -> ranker 'tvar' cue
            tvars.append(x1_stack.std(0).norm(dim=-1))
        Xall = torch.cat(draws, 0)
        return Xall, draws, torch.cat(tvars, 0), torch.cat(confs, 0)

    # ------------------------------------------------------------------
    # predict: uses the 4-tuple _rollout; in gen mode the cloud is scored by the
    # refiner's confidence head, otherwise by the WaterRanker.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        from ..dcc.decode import find_centroids_dcc as _find_centroids
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        dev = cond["surface_xyz"].device
        X0 = self._emit(cond, cb, max_q=int(getattr(cfg, "flow_n_samples", 8000)), generator=generator)
        if X0.shape[0] == 0:
            empty = torch.zeros(0, 3, device=dev)
            return {"water_xyz": empty, "confidence": torch.zeros(0, device=dev),
                    "patch_logit": patch_logit, "all_preds": empty,
                    "all_conf": torch.zeros(0, device=dev)}
        Xall, draws, tvar, conf_logit = self._rollout(X0, cond, generator)
        if self.gen_mode:
            all_conf = torch.sigmoid(conf_logit.float())          # refiner-head confidence
        else:
            feats, nrm_nn = self.ranker_features(Xall, draws, tvar, cond)
            bin_logits, rep_logit = self.ranker(feats, Xall, nrm_nn)
            all_conf = torch.nan_to_num(self.ranker.score(bin_logits, rep_logit), nan=0.0)
        all_conf = torch.nan_to_num(all_conf, nan=0.0)
        cents, conf = _find_centroids(
            Xall, all_conf, cap=float(getattr(cfg, "ranker_cap", 0.0)),
            cluster_distance=float(cfg.ranker_cluster_distance_A),
            clash_distance=float(cfg.ranker_clash_distance_A),
            max_keep=int(getattr(cfg, "ranker_decode_max_keep", 24000)))
        return {"water_xyz": cents + center, "confidence": conf, "patch_logit": patch_logit,
                "all_preds": Xall + center, "all_conf": all_conf}

    # ------------------------------------------------------------------
    # TRAIN forward: conditional flow matching (endpoint parameterisation).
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
        X0 = self._train_subsample(X0, water)            # water-aware budget

        if X0.shape[0] == 0 or water.shape[0] == 0:
            z3 = torch.zeros(0, 3, device=dev); z = torch.zeros(0, device=dev)
            return {"x1_hat": z3, "target": z3,
                    "is_pos": torch.zeros(0, dtype=torch.bool, device=dev),
                    "conf_logit": z, "patch_logit": patch_logit,
                    "patch_has_water": cb.get("patch_has_water"), "water_xyz": water}

        # ---- widen the emitter points to a broad prior anchor a ----
        s_min = float(getattr(cfg, "flow_prior_sigma_min", 0.5))
        s_max = float(getattr(cfg, "flow_prior_sigma_max", 4.0))
        u = float(torch.rand(1, device=dev).item())
        sigma0 = s_min + u * (s_max - s_min)
        a = (X0.float() + sigma0 * torch.randn(X0.shape, device=dev, dtype=torch.float32))

        # ---- coupling a -> nearby crystal water (positives) / self (negatives) ----
        target, is_pos = assign_targets_per_water_knn(
            a, water, cutoff=float(getattr(cfg, "flow_match_cutoff_A", 2.0)),
            k_per_water=int(getattr(cfg, "flow_k_per_water", 8)))

        # ---- sample a point x_t on the straight path; refiner predicts endpoint ----
        fm = FlowMatchingHead(sigma_min=float(getattr(cfg, "flow_sigma_min_path", 0.01)))
        t, x_t, _ = fm.sample_t_and_xt(a, target)
        cand_ctx = self._cand_ctx_knn(
            x_t, cond["h_v"], cond["surface_xyz"], int(getattr(cfg, "refine_w_surf_knn", 8)))
        x1_hat, conf_logit = self.refiner(
            cand_xyz=x_t, cand_ctx=cand_ctx, h_surf=cond["h_surf"],
            surface_xyz=cond["surface_xyz"], surface_normal=cond["surface_normal"],
            h_atom=cond["h_atom"], atom_xyz=cond["atom_xyz"],
            atom_entity_type=cond["atom_entity_type"],
            noise_scale=0.0, t=t.to(cand_ctx.dtype), return_hidden=False,
            **self._refiner_extra_kwargs(cond))

        return {"x1_hat": x1_hat.float(), "target": target, "is_pos": is_pos,
                "conf_logit": conf_logit, "patch_logit": patch_logit,
                "patch_has_water": cb.get("patch_has_water"), "water_xyz": water}
