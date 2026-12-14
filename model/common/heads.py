"""Small reusable bits: MLP, sinusoidal time embedding, focal BCE."""
from __future__ import annotations
from typing import Sequence
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Simple MLP, optional dropout, SiLU between hidden layers."""

    def __init__(self, dims: Sequence[int], dropout: float = 0.0, last_act: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or last_act:
                layers.append(nn.SiLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def fourier_time_embed(t: Tensor, dim: int = 32, max_freq: float = 64.0) -> Tensor:
    """Sinusoidal embedding for scalar `t ∈ [0, 1]` (flow-matching time).

    Returns [N, dim] with half cos / half sin.
    """
    assert dim % 2 == 0, "dim must be even"
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(0.0, math.log(max_freq), half, device=t.device, dtype=t.dtype)
    )                                                       # [half]
    angles = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2 * math.pi)   # [N, half]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def focal_bce(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> Tensor:
    """Binary focal loss (Lin et al. 2017). `logits` are pre-sigmoid."""
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.where(targets > 0.5, p, 1 - p)
    alpha_t = torch.where(targets > 0.5, torch.full_like(p, alpha),
                          torch.full_like(p, 1 - alpha))
    loss = alpha_t * (1 - pt) ** gamma * bce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
