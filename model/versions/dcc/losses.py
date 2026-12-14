"""Loss helpers shared by the generator and ranker losses: focal BCE and the
one-to-one Hungarian assignment with the model/common/metrics.py cost."""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from scipy.optimize import linear_sum_assignment


def _focal_bce(logit: Tensor, target: Tensor, alpha=0.5, gamma=2.0) -> Tensor:
    p = torch.sigmoid(logit)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    w = alpha * target + (1 - alpha) * (1 - target)
    return (w * (1 - pt).pow(gamma) * ce).mean()


@torch.no_grad()
def _hungarian(pred: Tensor, true: Tensor, cap: float):
    """Same cost as metrics.py: where(d<=cap, d, 1e6+d); one-to-one assignment."""
    d = torch.cdist(pred.float(), true.float()).cpu().numpy()
    cost = np.where(d <= cap, d, 1e6 + d)
    r, c = linear_sum_assignment(cost)
    return torch.as_tensor(r, device=pred.device), torch.as_tensor(c, device=pred.device)

