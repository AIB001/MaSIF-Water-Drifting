"""Flow-matching prior and ODE sampler helpers.

The conditional-flow path and the target couplings come from `model/versions/egnn/flow_matching.py`:
    x_t = (1-t)*a + t*x*      v_target = x* - a
This module adds (a) a wide Gaussian prior around the emitter cloud, so the refiner learns long-range
transport, and (b) an Euler ODE sampler that calls the refiner.
"""
from __future__ import annotations
from typing import Callable, Tuple

import torch
from torch import Tensor

# couplings + path sampler
from ..egnn.flow_matching import (  # noqa: F401
    assign_targets_nearest,
    assign_targets_per_water_knn,
    FlowMatchingHead,
)


def widen_prior(X0: Tensor, sigma: float, generator=None) -> Tensor:
    """Anchor a = emitter point + sigma * N(0, I); sigma <= 0 returns the emitter points unchanged."""
    if sigma <= 0.0 or X0.shape[0] == 0:
        return X0
    eps = torch.randn(X0.shape, device=X0.device, dtype=X0.dtype, generator=generator)
    return X0 + float(sigma) * eps


@torch.no_grad()
def ode_sample(
    refine_fn: Callable[[Tensor, float], Tuple[Tensor, Tensor, Tensor]],
    a: Tensor,
    n_steps: int,
    t_eps: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Euler ODE on x from the anchor `a` to a predicted water position.

    `refine_fn(x, t_scalar) -> (x1_hat, conf_logit, h)` is the endpoint-
    parameterised flow field: the refiner predicts the clean endpoint x1, and the
    instantaneous velocity is v = (x1_hat - x_t) / (1 - t) (floored by `t_eps` so
    the final rung is finite). The last step lands exactly on x1_hat.

    Returns (x_final [M,3], conf_logit [M], h_final [M,H], x1_stack [n_steps,M,3]).
    `x1_stack` is the per-step endpoint trajectory; its std is the ranker's `tvar` feature.
    """
    x = a.clone()
    dt = 1.0 / max(int(n_steps), 1)
    x1_stack = []
    conf_logit = h_final = None
    for step in range(max(int(n_steps), 1)):
        t = step * dt
        x1_hat, conf_logit, h_final = refine_fn(x, t)
        x1_stack.append(x1_hat)
        denom = max(1.0 - t, float(t_eps))
        v = (x1_hat - x) / denom
        x = x + dt * v
    return x, conf_logit, h_final, torch.stack(x1_stack, 0)
