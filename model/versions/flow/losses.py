"""Flow-matching loss for the stage-1 generator.

Endpoint parameterisation: the refiner sees x_t on the straight path (anchor a -> coupled target x*)
and predicts the endpoint x1_hat; the loss pulls x1_hat -> x*. This is equivalent to regressing the
velocity x* - a but with a bounded target, avoiding the 1/(1-t) variance of a raw velocity MSE.
Positives target their coupled crystal water; non-positives target themselves (v = 0). Precision is
left to the downstream ranker and decoding.

Auxiliary terms: focal BCE on the refiner's confidence logit and on the trunk's patch saliency.
"""
from __future__ import annotations
from typing import Dict, Optional

import torch
from torch import Tensor
import torch.nn.functional as F

from ..dcc.losses import _focal_bce


def loss_gen_flow(cfg, out: Dict[str, Tensor], batch, epoch: int,
                 lambdas: Optional[dict] = None):
    dev = out["x1_hat"].device
    x1 = out["x1_hat"].float()                 # [M,3] predicted endpoint
    tgt = out["target"].float()                # [M,3] coupled target (GT or self)
    M = x1.shape[0]
    zero = torch.zeros((), device=dev)
    if M == 0:
        return zero, {"L_total": zero, "L_flow": 0.0, "L_conf": 0.0, "L_sal": 0.0,
                      "n_query": 0, "frac_pos": 0.0, "transport_recall@1.0": 0.0}

    # ---- L_flow: FAPE-clamped endpoint regression over ALL kept anchors ----
    clamp = float(getattr(cfg, "dcc_fape_clamp_A", 4.0))
    err = (x1 - tgt).norm(dim=-1)
    L_flow = F.smooth_l1_loss(err.clamp(max=clamp),
                              torch.zeros_like(err), beta=1.0)

    # ---- L_conf: aux focal-BCE on the refiner logit vs is_positive ----
    L_conf = zero
    is_pos = out.get("is_pos")
    cl = out.get("conf_logit")
    if is_pos is not None and cl is not None and cl.numel() == is_pos.numel() and cl.numel() > 0:
        L_conf = _focal_bce(cl.float(), is_pos.float())

    # ---- L_sal: trunk saliency stabilizer ----
    L_sal = zero
    phw, pl = out.get("patch_has_water"), out.get("patch_logit")
    if phw is not None and pl is not None and pl.numel() == phw.numel() and pl.numel() > 0:
        L_sal = _focal_bce(pl.float(), phw.float())

    # ---- diagnostics ----
    if is_pos is not None and is_pos.any():
        frac_pos = float(is_pos.float().mean())
        transport_rec = float((err[is_pos] <= 1.0).float().mean())  # positives snapped <=1A
    else:
        frac_pos = 0.0
        transport_rec = 0.0

    L = (float(getattr(cfg, "lambda_flow", 1.0)) * L_flow
         + float(getattr(cfg, "lambda_conf_flow", 0.1)) * (L_conf if torch.is_tensor(L_conf) else 0.0)
         + float(getattr(cfg, "lambda_sal_flow", 0.2)) * (L_sal if torch.is_tensor(L_sal) else 0.0))

    return L, {"L_total": L, "L_flow": float(L_flow.detach()),
               "L_conf": float(L_conf.detach() if torch.is_tensor(L_conf) else 0.0),
               "L_sal": float(L_sal.detach() if torch.is_tensor(L_sal) else 0.0),
               "n_query": int(M), "frac_pos": frac_pos,
               "transport_recall@1.0": transport_rec}
