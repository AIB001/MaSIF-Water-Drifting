"""Decode: cap filter -> single-link clustering -> confidence-weighted centroid -> NMS.

Points below `cap` are removed before clustering so they never enter a centroid. Single-link
components (scipy connected_components) at cluster_distance give one centroid per converged water
mode; centroid confidence = mean member occupancy. Greedy global NMS at clash_distance (e.g. 2.2 A,
below the ~2.8 A water-water spacing) removes duplicates. Runs on CPU; returns tensors on the input device.
"""
from __future__ import annotations
from typing import Tuple

import numpy as np
import torch
from torch import Tensor


@torch.no_grad()
def find_centroids(xyz: Tensor, p: Tensor, cap: float,
                   cluster_distance: float, clash_distance: float,
                   max_keep: int = 8000) -> Tuple[Tensor, Tensor]:
    """xyz [Q,3], p [Q] in [0,1]. Returns (centroids [M,3], conf [M])."""
    device = xyz.device
    empty = (torch.zeros(0, 3, device=device), torch.zeros(0, device=device))

    keep = p >= cap
    if int(keep.sum().item()) == 0:
        return empty
    x = xyz[keep]
    pp = p[keep]
    # bound the clustering cost (occupancy can be diffuse early in training)
    if x.shape[0] > max_keep:
        top = torch.topk(pp, max_keep).indices
        x, pp = x[top], pp[top]

    xs = x.detach().float().cpu().numpy()
    ps = pp.detach().float().cpu().numpy().astype(np.float64)
    n = xs.shape[0]

    # ---- single-link connected components @cluster_distance ----
    if n == 1:
        labels = np.zeros(1, dtype=np.int64); ncomp = 1
    else:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        d = np.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=-1)
        adj = csr_matrix(d < cluster_distance)
        ncomp, labels = connected_components(adj, directed=False)

    cents = np.zeros((ncomp, 3), dtype=np.float64)
    confs = np.zeros(ncomp, dtype=np.float64)
    for c in range(ncomp):
        m = labels == c
        w = ps[m]
        wsum = max(float(w.sum()), 1e-8)
        cents[c] = (xs[m] * w[:, None]).sum(0) / wsum     # confidence-weighted centroid
        confs[c] = float(w.mean())                         # member-mean aggregate

    # ---- global NMS @clash_distance (conf-desc greedy) ----
    order = np.argsort(-confs)
    suppressed = np.zeros(ncomp, dtype=bool)
    taken = []
    for i in order:
        if suppressed[i]:
            continue
        taken.append(i)
        dd = np.linalg.norm(cents - cents[i], axis=1)
        near = dd < clash_distance
        near[i] = False
        suppressed |= near
    taken = np.asarray(taken, dtype=np.int64)
    if taken.size == 0:
        return empty
    return (torch.tensor(cents[taken], dtype=torch.float32, device=device),
            torch.tensor(confs[taken], dtype=torch.float32, device=device))
