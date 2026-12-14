"""Conditional Flow Matching (CFM) head and anchor-to-water target assignment.

Path: linear interpolant between anchor a and matched water x*:
    x_t = (1 - t) * a + t * x*     (+ optional sigma_min*t*(1-t)*ε)
Target velocity: v_target = x* - a. v_θ(x_t, t, context) is the local EGNN;
loss = MSE on positive anchors.

Inference: Euler ODE solver (default 10 steps):
    x_0 = a (anchor)
    x_{i+1} = x_i + dt * v_θ(x_i, t_i, context)
    -> x_N ≈ predicted water position
"""
from __future__ import annotations
from typing import Dict, Tuple, Optional
import torch
from torch import Tensor


def assign_targets_nearest(
    anchor_xyz: Tensor, water_xyz: Tensor, cutoff: float
) -> Tuple[Tensor, Tensor]:
    """For each anchor, return (target_xyz, is_positive).

    target_xyz = nearest water within `cutoff`, or the anchor itself if none.
    is_positive = bool per anchor (any water within cutoff).
    """
    N_w = water_xyz.shape[0]
    if N_w == 0 or anchor_xyz.shape[0] == 0:
        is_pos = torch.zeros(anchor_xyz.shape[0], dtype=torch.bool,
                             device=anchor_xyz.device)
        return anchor_xyz.clone(), is_pos
    d = torch.cdist(anchor_xyz, water_xyz)            # [N_a, N_w]
    nearest = d.argmin(dim=1)
    nearest_d = d.gather(1, nearest.unsqueeze(-1)).squeeze(-1)
    is_pos = nearest_d <= cutoff
    target = torch.where(
        is_pos.unsqueeze(-1),
        water_xyz[nearest],
        anchor_xyz,
    )
    return target, is_pos


def assign_targets_per_water_knn(
    anchor_xyz: Tensor, water_xyz: Tensor, cutoff: float, k_per_water: int,
) -> Tuple[Tensor, Tensor]:
    """OT-style coupling: each water claims at most its `k_per_water` nearest
    anchors as positives.

    Anchor i is positive iff its nearest water is within `cutoff` and i is
    among the `k_per_water` nearest anchors of that water. Positive anchors
    target their nearest water; the rest target themselves. Bounding
    positives per water keeps the coupling close to one-to-one.
    """
    N_a = anchor_xyz.shape[0]
    N_w = water_xyz.shape[0]
    if N_w == 0 or N_a == 0:
        is_pos = torch.zeros(N_a, dtype=torch.bool, device=anchor_xyz.device)
        return anchor_xyz.clone(), is_pos

    d = torch.cdist(anchor_xyz, water_xyz)                 # [N_a, N_w]
    nearest = d.argmin(dim=1)                              # [N_a] nearest water per anchor
    nearest_d = d.gather(1, nearest.unsqueeze(-1)).squeeze(-1)

    # the k nearest anchors of each water are "claimable"
    k = min(k_per_water, N_a)
    topk_anchor = torch.topk(d, k, dim=0, largest=False).indices   # [k, N_w] anchor idx per water
    elig = torch.zeros(N_a, N_w, dtype=torch.bool, device=anchor_xyz.device)
    cols = torch.arange(N_w, device=anchor_xyz.device).repeat(k)   # j fastest, matches reshape(-1)
    elig[topk_anchor.reshape(-1), cols] = True

    elig_for_nearest = elig[torch.arange(N_a, device=anchor_xyz.device), nearest]  # [N_a]
    is_pos = (nearest_d <= cutoff) & elig_for_nearest
    target = torch.where(is_pos.unsqueeze(-1), water_xyz[nearest], anchor_xyz)
    return target, is_pos


def assign_targets_top1_ignore(
    anchor_xyz: Tensor, water_xyz: Tensor, cutoff: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Hard top-1 OT with an ignore mask.

    For each water, only its nearest anchor (within `cutoff`) is positive.
    Anchors within `cutoff` of a water but not selected as any water's top-1
    are ignored (excluded from L_occ / L_cal rather than labelled negative).
    All other anchors are negative.

    Returns (target_xyz [N_a,3], is_positive [N_a], is_ignore [N_a]).
    Positive anchors target their assigned water; non-positives target self.
    """
    N_a = anchor_xyz.shape[0]
    N_w = water_xyz.shape[0]
    if N_w == 0 or N_a == 0:
        is_pos = torch.zeros(N_a, dtype=torch.bool, device=anchor_xyz.device)
        is_ign = torch.zeros(N_a, dtype=torch.bool, device=anchor_xyz.device)
        return anchor_xyz.clone(), is_pos, is_ign

    d = torch.cdist(anchor_xyz, water_xyz)                       # [N_a, N_w]
    # each water's single nearest anchor (top-1)
    top1_anchor = d.argmin(dim=0)                                # [N_w]
    top1_dist = d.gather(0, top1_anchor.unsqueeze(0)).squeeze(0) # [N_w]

    is_pos = torch.zeros(N_a, dtype=torch.bool, device=anchor_xyz.device)
    valid = top1_dist <= cutoff                                  # [N_w] only count waters with a usable anchor
    pos_anchor_idx = top1_anchor[valid]
    pos_water_idx = torch.arange(N_w, device=anchor_xyz.device)[valid]
    is_pos[pos_anchor_idx] = True

    # ignore: near any water (within cutoff) but not selected as top-1
    nearest_water_dist = d.min(dim=1).values                     # [N_a]
    near_any = nearest_water_dist <= cutoff
    is_ign = near_any & (~is_pos)

    target = anchor_xyz.clone()
    target[pos_anchor_idx] = water_xyz[pos_water_idx]
    return target, is_pos, is_ign


class FlowMatchingHead:
    """Stateless CFM helper: path sampling and Euler-ODE inference."""

    def __init__(self, sigma_min: float = 0.01):
        self.sigma_min = sigma_min

    def sample_t_and_xt(
        self,
        anchor_xyz: Tensor,
        target_xyz: Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Sample t ~ U(0, 1) per anchor and compute x_t plus the target velocity.

        Returns (t [N_a], x_t [N_a, 3], v_target [N_a, 3]).
        """
        N = anchor_xyz.shape[0]
        t = torch.rand(N, device=anchor_xyz.device, dtype=anchor_xyz.dtype,
                       generator=generator)
        t_ = t.unsqueeze(-1)
        x_t = (1.0 - t_) * anchor_xyz + t_ * target_xyz
        if self.sigma_min > 0:
            noise = torch.randn(anchor_xyz.shape, device=anchor_xyz.device,
                                dtype=anchor_xyz.dtype, generator=generator)
            x_t = x_t + self.sigma_min * t_ * (1 - t_) * noise
        v_target = target_xyz - anchor_xyz
        return t, x_t, v_target

    @torch.no_grad()
    def sample(
        self,
        model,
        prepared: Dict[str, Tensor],
        n_steps: int = 10,
    ) -> Tuple[Tensor, Tensor]:
        """Euler-ODE inference: iterate `model.egnn` (LocalHeteroEGNN) on x.
        `prepared` holds the encoded surface and the `generate_anchors` output.

        Returns (x_final [N_a, 3], q_conf [N_a] in [0, 1]).
        """
        x = prepared["anchor_xyz"].clone()
        dt = 1.0 / n_steps
        q_logit_last = None
        for step in range(n_steps):
            t = torch.full((x.shape[0],), step * dt,
                           device=x.device, dtype=x.dtype)
            v, q_logit, _ = model.egnn(
                h_surface=prepared["h_surface"],
                surface_xyz=prepared["surface_xyz"],
                anchor_xyz=x,
                anchor_patch_idx=prepared["anchor_patch_idx"],
                anchor_kind=prepared["anchor_kind"],
                patch_logit=prepared["patch_logit"],
                active_surface_idx=prepared["active_surface_idx"],
                t=t,
            )
            x = x + dt * v
            q_logit_last = q_logit
        return x, torch.sigmoid(q_logit_last)
