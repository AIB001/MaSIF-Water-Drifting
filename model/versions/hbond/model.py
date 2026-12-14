"""Flow generator + explicit H-bond direction on water<->atom edges.

Distance features (RBF) on water<->atom edges encode only how far a polar atom is, not the H-bond
angle. Each polar atom therefore gets an H-bond direction (anti-bond proxy, residue-free), fed onto the
water<->atom edge so the refiner's (dx . n) term acts as an H-bond angular cue. Adds no parameters, so
the parameter set is identical to MaSIFWaterFlow.
"""
from __future__ import annotations
from typing import Dict

import torch
from torch import Tensor

from ..flow.model import MaSIFWaterFlow
from ..query.atom_features import DON_IDX, ACC_IDX, WEAK_IDX


@torch.no_grad()
def compute_atom_hbond_dir(atom_xyz: Tensor, atom_feat: Tensor,
                           neighbor_A: float = 1.9) -> Tensor:
    """Per-atom H-bond direction (unit), residue-free, from heavy-atom geometry.

      dir = -normalize( sum of unit vectors to covalent neighbours within neighbor_A )

    i.e. the "anti-bond" direction -- it points away from the bonded atoms, roughly
    where the H-bond partner (a water) sits. Computed only for polar atoms
    (donor N / acceptor O / weak S); zero elsewhere. Translation-invariant.
    Returns [N_a, 3].
    """
    dev = atom_xyz.device
    N = atom_xyz.shape[0]
    if N == 0:
        return torch.zeros(0, 3, device=dev)
    x = atom_xyz.float()
    polar = (atom_feat[:, DON_IDX] + atom_feat[:, ACC_IDX]
             + atom_feat[:, WEAK_IDX]) > 0.5                          # [N]
    r2 = float(neighbor_A) ** 2
    acc = torch.zeros(N, 3, device=dev)
    CH = 1024                                                            # chunk to bound memory
    for i in range(0, N, CH):
        q = x[i:i + CH]                                                  # [c,3]
        diff = x.unsqueeze(0) - q.unsqueeze(1)                           # [c,N,3] neighbour - self
        d2 = (diff * diff).sum(-1)                                       # [c,N]
        mask = (d2 <= r2) & (d2 > 1e-4)                                  # covalent neighbours
        u = diff / d2.clamp_min(1e-8).sqrt().unsqueeze(-1)              # unit self->neighbour
        acc[i:i + q.shape[0]] = (u * mask.unsqueeze(-1)).sum(1)
    dirs = -acc / acc.norm(dim=-1, keepdim=True).clamp_min(1e-6)         # anti-bond, unit
    dirs = dirs * polar.float().unsqueeze(-1)                            # polar atoms only
    return torch.nan_to_num(dirs, 0.0)


class MaSIFWaterHbond(MaSIFWaterFlow):
    """Flow generator + H-bond-direction edges; same parameter set as MaSIFWaterFlow."""

    def _encode_cond(self, cbatch: Dict[str, Tensor]):
        cond, patch_logit = super()._encode_cond(cbatch)
        ax = cond.get("atom_xyz")
        af = cbatch.get("atom_feat")
        if ax is not None and ax.shape[0] > 0 and af is not None:
            cond["atom_hbond_dir"] = compute_atom_hbond_dir(
                ax, af.to(ax.device),
                float(getattr(self.cfg, "hbond_neighbor_A", 1.9)))
        else:
            cond["atom_hbond_dir"] = None
        return cond, patch_logit

    def _refiner_extra_kwargs(self, cond: Dict) -> Dict:
        d = cond.get("atom_hbond_dir")
        return {"atom_hbond_dir": d} if d is not None else {}
