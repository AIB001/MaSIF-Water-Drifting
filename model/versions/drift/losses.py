"""Drifting loss: regression onto the drifted target + the auxiliary terms (refiner conf logit, trunk saliency)."""
from __future__ import annotations
from typing import Dict, Optional

import torch
from torch import Tensor

from ..dcc.losses import _focal_bce
from .drift import drifting_loss


def loss_gen_drift(cfg, out: Dict[str, Tensor], batch, epoch: int, lambdas: Optional[dict] = None):
    x = out["x"]
    dev = x.device
    zero = torch.zeros((), device=dev)
    if x.shape[0] == 0:
        return zero, {"L_total": zero, "L_drift": 0.0, "L_conf": 0.0, "L_sal": 0.0, "n_query": 0,
                      "frac_pos": 0.0, "cov@1.0": 0.0, "cov@0.5": 0.0}

    L_drift = drifting_loss(x, out["V"])

    L_conf = zero
    is_pos, cl = out.get("is_pos"), out.get("conf_logit")
    tgt = out.get("conf_target", is_pos.float() if is_pos is not None else None)
    if tgt is not None and cl is not None and cl.numel() == tgt.numel() and cl.numel() > 0:
        if str(getattr(cfg, "drift_conf_label", "within")) == "share":       # soft targets: plain BCE (focal weighting assumes 0/1)
            L_conf = torch.nn.functional.binary_cross_entropy_with_logits(cl.float(), tgt.float())
        else:
            L_conf = _focal_bce(cl.float(), tgt.float())

    L_sal = zero
    phw, pl = out.get("patch_has_water"), out.get("patch_logit")
    if phw is not None and pl is not None and pl.numel() == phw.numel() and pl.numel() > 0:
        L_sal = _focal_bce(pl.float(), phw.float())

    L = (float(getattr(cfg, "lambda_drift", 1.0)) * L_drift
         + float(getattr(cfg, "lambda_conf_drift", 0.1)) * L_conf
         + float(getattr(cfg, "lambda_sal_drift", 0.2)) * L_sal)

    comps = {"L_total": L, "L_drift": float(L_drift.detach()), "L_conf": float(L_conf.detach()),
             "L_sal": float(L_sal.detach()), "n_query": int(x.shape[0]),
             "frac_pos": float(is_pos.float().mean()) if is_pos is not None else 0.0}
    comps.update({k: float(v) for k, v in (out.get("diag") or {}).items()})
    return L, comps
