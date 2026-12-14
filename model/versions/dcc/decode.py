"""Decode: rank-then-suppress clustering of a scored candidate cloud.

  * candidates with conf < cap are dropped; at most max_keep highest-confidence points are kept.
  * single-link clusters via cKDTree.query_pairs (O(n log n)) at cluster_distance (below H-bond spacing).
  * centroid = confidence-weighted mean; centroid confidence = member max.
  * greedy confidence-descending NMS at clash_distance (physical water spacing, e.g. 2.2 A).
"""
from __future__ import annotations
from typing import Tuple

import numpy as np
import torch
from torch import Tensor


@torch.no_grad()
def find_centroids_dcc(xyz: Tensor, conf: Tensor, cap: float,
                      cluster_distance: float, clash_distance: float,
                      max_keep: int = 8000) -> Tuple[Tensor, Tensor]:
    """xyz [Q,3], conf [Q] in [0,1]. Returns (centroids [M,3], conf [M])."""
    device = xyz.device
    empty = (torch.zeros(0, 3, device=device), torch.zeros(0, device=device))
    keep = conf >= cap
    if int(keep.sum().item()) == 0:
        return empty
    x = xyz[keep]; p = conf[keep]
    if x.shape[0] > max_keep:                       # keep the highest-conf anchors
        top = torch.topk(p, max_keep).indices
        x, p = x[top], p[top]
    xs = x.detach().float().cpu().numpy()
    ps = p.detach().float().cpu().numpy().astype(np.float64)
    n = xs.shape[0]

    # ---- single-link components via KD-tree pairs (sparse, ~O(n log n)) ----
    if n == 1:
        labels = np.zeros(1, dtype=np.int64); ncomp = 1
    else:
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tree = cKDTree(xs)
        pairs = tree.query_pairs(r=cluster_distance, output_type="ndarray")  # [P,2]
        if pairs.shape[0] == 0:
            labels = np.arange(n, dtype=np.int64); ncomp = n
        else:
            data = np.ones(pairs.shape[0], dtype=np.int8)
            adj = coo_matrix((data, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            ncomp, labels = connected_components(adj, directed=False)

    # ---- conf-weighted centroid; confidence = member max ----
    cents = np.zeros((ncomp, 3), dtype=np.float64)
    confs = np.zeros(ncomp, dtype=np.float64)
    order = np.argsort(labels, kind="stable")
    ls = labels[order]; xo = xs[order]; po = ps[order]
    bounds = np.searchsorted(ls, np.arange(ncomp + 1))
    for c in range(ncomp):
        sl = slice(bounds[c], bounds[c + 1])
        w = po[sl]; wsum = max(float(w.sum()), 1e-8)
        cents[c] = (xo[sl] * w[:, None]).sum(0) / wsum
        confs[c] = float(w.max())                   # member max

    # ---- global NMS @clash_distance (conf-desc greedy) ----
    tree2 = None
    from scipy.spatial import cKDTree
    ctree = cKDTree(cents) if ncomp > 1 else None
    nms_order = np.argsort(-confs)
    suppressed = np.zeros(ncomp, dtype=bool)
    taken = []
    for i in nms_order:
        if suppressed[i]:
            continue
        taken.append(i)
        if ctree is not None:
            near = ctree.query_ball_point(cents[i], clash_distance)
            for j in near:
                if j != i:
                    suppressed[j] = True
    taken = np.asarray(taken, dtype=np.int64)
    if taken.size == 0:
        return empty
    return (torch.tensor(cents[taken], dtype=torch.float32, device=device),
            torch.tensor(confs[taken], dtype=torch.float32, device=device))
