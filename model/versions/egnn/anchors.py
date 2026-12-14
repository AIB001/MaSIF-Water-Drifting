"""Anchor generation — deterministic given (patch_logit, seed).

For every active surface patch we emit 1 + K_tang candidates: one along the
outward normal at radius r_normal, plus K_tang tangentially-jittered copies.
Active patches = top-k by σ(patch_logit), additionally thresholded.
"""
from __future__ import annotations
from typing import Optional, Tuple

import torch
from torch import Tensor

from ...common.graph_ops import orthonormal_tangent_basis


def generate_anchors(
    surface_xyz: Tensor,
    surface_normal: Tensor,
    patch_logit: Tensor,
    *,
    r_normal: float = 1.8,
    k_tang: int = 4,
    sigma_tang: float = 0.7,
    topk_ratio: float = 0.25,
    max_active: int = 2048,
    threshold: float = 0.15,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Deterministic anchor placement (given the same `generator`).

    Returns
    -------
    anchor_xyz       [N_a, 3]
    anchor_patch_idx [N_a]  source vertex in the FULL surface set
    anchor_kind      [N_a]  0 = center, 1..k_tang = tangential
    active_idx       [k]    index into the FULL surface set of selected patches
    """
    n_s = surface_xyz.shape[0]
    probs = torch.sigmoid(patch_logit)
    k = min(max_active, max(1, int(topk_ratio * n_s)))
    topk_vals, topk_idx = torch.topk(probs, k)
    mask = topk_vals > threshold
    if mask.any():
        active_idx = topk_idx[mask]
    else:
        # graceful fallback: always emit at least the single top patch
        active_idx = topk_idx[:1]
    k_active = active_idx.shape[0]

    centers = surface_xyz[active_idx]                         # [k, 3]
    norms = surface_normal[active_idx]                        # [k, 3]
    norms = norms / norms.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # center anchor along outward normal
    a_center = centers + r_normal * norms                     # [k, 3]

    # tangential jitter
    t1, t2 = orthonormal_tangent_basis(norms)                 # each [k, 3]
    if k_tang > 0:
        g = torch.randn(k_active, k_tang, 2,
                        device=surface_xyz.device,
                        dtype=surface_xyz.dtype,
                        generator=generator) * sigma_tang     # [k, K, 2]
        a_tang = (a_center.unsqueeze(1)
                  + g[..., 0:1] * t1.unsqueeze(1)
                  + g[..., 1:2] * t2.unsqueeze(1))            # [k, K, 3]
        anchor_xyz = torch.cat([a_center.unsqueeze(1), a_tang], dim=1)  # [k, 1+K, 3]
    else:
        anchor_xyz = a_center.unsqueeze(1)                    # [k, 1, 3]

    n_per_patch = 1 + k_tang
    anchor_xyz = anchor_xyz.reshape(-1, 3)                    # [k*(1+K), 3]
    anchor_patch_idx = active_idx.repeat_interleave(n_per_patch)
    anchor_kind = (torch.arange(n_per_patch, device=surface_xyz.device)
                   .repeat(k_active))                          # [k*(1+K)]
    return anchor_xyz, anchor_patch_idx, anchor_kind, active_idx
