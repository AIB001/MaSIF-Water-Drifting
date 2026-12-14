"""Ranker and generator losses.

Stage 1 (generator): loss_gen_ranker = FAPE denoise (matched anchors) + saliency. No confidence or
coverage term reaches the generator, so it acts as a high-recall sampler.

Stage 2 (ranker): loss_ranker_base = binned-distance CE (nearest-water distance, pLDDT-style)
+ rep BCE (is-Hungarian-winner) + entropy floor, trained on a cached cloud with the generator frozen.
"""
from __future__ import annotations
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor

from ..dcc.losses import _hungarian, _focal_bce


def loss_gen_ranker(cfg, out: Dict[str, Tensor], batch, epoch: int, lambdas: Optional[dict] = None):
    dev = out["x0_hat"].device
    x0 = out["x0_hat"].float(); water = out["water_xyz"].float()
    Q, W = x0.shape[0], water.shape[0]
    zero = torch.zeros((), device=dev)
    if Q == 0 or W == 0:
        L = zero + 0.0
        return L, {"L_total": L, "L_denoise": 0.0, "L_sal": 0.0, "n_query": int(Q)}
    clamp = float(getattr(cfg, "dcc_fape_clamp_A", 4.0))
    r, c = _hungarian(x0, water, cap=float(getattr(cfg, "dcc_match_cutoff_A", 4.0)))
    diff = (x0[r] - water[c]).norm(dim=-1).clamp(max=clamp)
    L_denoise = torch.nn.functional.smooth_l1_loss(diff, torch.zeros_like(diff), beta=1.0)
    L_sal = zero
    phw, pl = out.get("patch_has_water"), out.get("patch_logit")
    if phw is not None and pl is not None and pl.numel() == phw.numel() and pl.numel() > 0:
        L_sal = _focal_bce(pl.float(), phw.float())
    # match recall diagnostic (how many GT waters got a matched anchor within 1.0A)
    md = (x0[r] - water[c]).norm(dim=-1)
    rec = float((md <= 1.0).sum() / max(W, 1))
    L = float(cfg.lambda_denoise_ranker) * L_denoise + float(cfg.lambda_sal_ranker) * L_sal
    return L, {"L_total": L, "L_denoise": float(L_denoise),
               "L_sal": float(L_sal if torch.is_tensor(L_sal) else 0.0),
               "n_query": int(Q), "match_recall@1.0": rec}


def loss_ranker_base(cfg, bin_logits: Tensor, rep_logit: Tensor, d_near: Tensor,
                   is_winner: Tensor):
    """Stage-2 ranker loss on a cached cloud. bin_logits [M,n_bins], rep_logit/d_near/is_winner [M]."""
    edges = torch.tensor(tuple(cfg.ranker_conf_bins), device=bin_logits.device)
    bin_target = torch.bucketize(d_near.detach(), edges)
    L_plddt = torch.nn.functional.cross_entropy(bin_logits, bin_target)
    # pos_weight: winners are ~1% of anchors; it keeps the rep head from collapsing to all-negative.
    wf = is_winner.float().mean().clamp(min=1e-3)
    pw = ((1.0 - wf) / wf).clamp(max=100.0)
    L_rep = torch.nn.functional.binary_cross_entropy_with_logits(
        rep_logit, is_winner.float(), pos_weight=pw)
    # entropy floor (anti-collapse): keep the bin distribution from saturating to one bin
    p = torch.softmax(bin_logits, -1)
    ent = -(p * (p.clamp_min(1e-9)).log()).sum(-1).mean()
    L = (float(cfg.lambda_plddt_ranker) * L_plddt + float(cfg.lambda_rep_ranker) * L_rep
         - float(cfg.lambda_ent_ranker) * ent)
    return L, {"L_total": L, "L_plddt": float(L_plddt), "L_rep": float(L_rep),
               "entropy": float(ent), "winner_frac": float(is_winner.float().mean())}


def loss_ranker_sharp(cfg, bin_logits: Tensor, rep_logit: Tensor, d_near: Tensor,
                    is_winner: Tensor):
    """Sharp stage-2 loss = base ranker loss (bin CE + winner BCE + entropy) + SmoothL1 of the
    bin distribution's expected distance E[d] onto the true d_near. Matches the sharp score
    (WaterRanker.score with sharp_score), which ranks by E[d] and P(d<=0.5). Same cache as the base ranker."""
    edges = torch.tensor(tuple(cfg.ranker_conf_bins), device=bin_logits.device)
    bin_target = torch.bucketize(d_near.detach(), edges)
    L_plddt = torch.nn.functional.cross_entropy(bin_logits, bin_target)
    # E[d] from the bin centers WaterRanker uses ([bins] + [bins[-1]+1]).
    centers = torch.cat([edges, edges[-1:] + 1.0])
    exp_d = (torch.softmax(bin_logits.float(), -1) * centers).sum(-1)
    d_clamp = d_near.detach().clamp(max=float(centers[-1]))
    L_reg = torch.nn.functional.smooth_l1_loss(exp_d, d_clamp, beta=0.5)
    # winner BCE (dedup prior; low weight)
    wf = is_winner.float().mean().clamp(min=1e-3)
    pw = ((1.0 - wf) / wf).clamp(max=100.0)
    L_rep = torch.nn.functional.binary_cross_entropy_with_logits(
        rep_logit, is_winner.float(), pos_weight=pw)
    p = torch.softmax(bin_logits, -1)
    ent = -(p * (p.clamp_min(1e-9)).log()).sum(-1).mean()
    L = (float(cfg.lambda_plddt_sharp) * L_plddt + float(cfg.lambda_reg_sharp) * L_reg
         + float(cfg.lambda_rep_sharp) * L_rep - float(cfg.lambda_ent_sharp) * ent)
    return L, {"L_total": L, "L_plddt": float(L_plddt), "L_reg": float(L_reg),
               "L_rep": float(L_rep), "exp_d_mae": float((exp_d - d_clamp).abs().mean()),
               "entropy": float(ent), "winner_frac": float(is_winner.float().mean())}
