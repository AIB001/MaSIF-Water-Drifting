"""Drifting field (Deng et al., "Generative Modeling via Drifting", arXiv 2602.04770).

Per structure, in raw 3-D coordinates (Angstrom):
  * positives  y+ = the crystallographic water oxygens of the structure (training targets),
  * negatives  y- = the generator's own samples x of the same structure (detached),
  * V(x)          = attraction by the waters - repulsion by the other samples (mean-shift form),
  * loss          = || x - stopgrad(x + V(x)) ||^2  (its value is ||V||^2).

`compute_drift` is Alg. 2 of the paper verbatim: kernel exp(-||x - y|| / tau), one logit matrix over
[positives | negatives], softmax over the y axis AND over the x axis, A = sqrt(A_row * A_col); self-pairs
masked when the negatives are x itself. V is anti-symmetric in (p, q), so V = 0 when the two sets have
the same distribution (paper Prop. 3.1); tests/test_drift.py checks both properties.

Multiple temperatures (paper A.6): each tau gives a drift V_tau; with `normalize=True` every V_tau is
divided by its RMS over the structure (paper eq. 23-25, so that each tau contributes equally) and the
normalised drifts are summed; with `normalize=False` the V_tau are averaged and V stays in Angstrom.
"""
from __future__ import annotations
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor


@torch.no_grad()
def compute_drift(x: Tensor, y_pos: Tensor, y_neg: Tensor, tau: float, neg_is_x: bool = True) -> Tensor:
    """Alg. 2 of the paper. x [N,3], y_pos [P,3], y_neg [Nn,3] -> V [N,3] (float32)."""
    x, y_pos, y_neg = x.float(), y_pos.float(), y_neg.float()
    N = x.shape[0]
    d_pos = torch.cdist(x, y_pos)                                   # [N, P]
    d_neg = torch.cdist(x, y_neg)                                   # [N, Nn]
    if neg_is_x:
        d_neg = d_neg + torch.eye(N, device=x.device, dtype=d_neg.dtype) * 1e6   # ignore self
    logit = torch.cat([-d_pos / tau, -d_neg / tau], dim=1)          # [N, P + Nn]
    a_row = logit.softmax(dim=-1)
    a_col = logit.softmax(dim=-2)
    a = (a_row * a_col).sqrt()
    a_pos, a_neg = a[:, : y_pos.shape[0]], a[:, y_pos.shape[0]:]
    w_pos = a_pos * a_neg.sum(dim=1, keepdim=True)
    w_neg = a_neg * a_pos.sum(dim=1, keepdim=True)
    return w_pos @ y_pos - w_neg @ y_neg


@torch.no_grad()
def drift_field(x: Tensor, y_pos: Tensor, taus: Sequence[float], normalize: bool = True,
                clamp_A: float = 0.0) -> Tuple[Tensor, Dict[str, float]]:
    """Multi-temperature drift on one structure; negatives = x itself. Returns (V [N,3], diagnostics)."""
    x = x.detach().float()
    vs, raw_rms = [], []
    for tau in taus:
        v = compute_drift(x, y_pos, x, float(tau), neg_is_x=True)
        rms = v.pow(2).sum(-1).mean().sqrt()
        raw_rms.append(float(rms))
        vs.append(v / rms.clamp_min(1e-8) if normalize else v)
    V = torch.stack(vs, 0).sum(0) if normalize else torch.stack(vs, 0).mean(0)
    if clamp_A and clamp_A > 0:                                     # optional per-point cap on the step
        n = V.norm(dim=-1, keepdim=True)
        V = V * (float(clamp_A) / n.clamp_min(float(clamp_A)))
    return V, {f"V_rms_tau{t:g}": r for t, r in zip(taus, raw_rms)}


def drifting_loss(x: Tensor, V: Tensor) -> Tensor:
    """|| x - stopgrad(x + V) ||^2, summed over xyz, mean over points (gradient = -2V/N per point)."""
    target = (x.detach().float() + V).detach()
    return (x.float() - target).pow(2).sum(-1).mean()
