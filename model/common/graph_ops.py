"""Pure-torch graph utilities (knn / radius graph / scatter / tangent basis).

No torch_cluster / torch_scatter dependency. Graphs use O(N²) cdist (chunked
for kNN), adequate for N ≤ ~30k surface vertices and ~10k candidates.
"""
from __future__ import annotations
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# kNN / radius graphs
# ---------------------------------------------------------------------------
def knn_graph(x: Tensor, k: int, *, exclude_self: bool = True,
              chunk: int = 2048) -> Tensor:
    """k-nearest-neighbour graph in Euclidean space.

    x:           [N, 3]
    Returns:     edge_index [2, N*k] (src, dst) where dst is the central node
                 and src are its k neighbours. Self-loops excluded by default.

    Chunked over the query dim: peak memory O(chunk·N) instead of O(N²).
    """
    n = x.shape[0]
    kk = min(k, n - (1 if exclude_self else 0))
    nbr_chunks = []
    for i in range(0, n, chunk):
        q = x[i:i + chunk]                                 # [c, 3]
        d = torch.cdist(q, x)                              # [c, N]
        if exclude_self:
            rows = torch.arange(q.shape[0], device=x.device)
            d[rows, i + rows] = float("inf")
        nbr_chunks.append(d.topk(kk, dim=-1, largest=False).indices)  # [c, k]
    nbr = torch.cat(nbr_chunks, dim=0)                     # [N, k]
    dst = torch.arange(n, device=x.device).unsqueeze(-1).expand_as(nbr)
    edge_index = torch.stack([nbr.reshape(-1), dst.reshape(-1)], dim=0)
    return edge_index


def knn_graph_xy(x: Tensor, y: Tensor, k: int) -> Tensor:
    """Bipartite kNN: for each row in y, find its k nearest rows in x.

    Returns:     edge_index [2, N_y*k] = (src_in_x, dst_in_y).
    """
    d = torch.cdist(y, x)                                  # [N_y, N_x]
    kk = min(k, x.shape[0])
    nbr = d.topk(kk, dim=-1, largest=False).indices        # [N_y, k]
    dst = torch.arange(y.shape[0], device=x.device).unsqueeze(-1).expand_as(nbr)
    return torch.stack([nbr.reshape(-1), dst.reshape(-1)], dim=0)


def radius_graph(x: Tensor, r: float, *, max_neighbors: int = 64,
                 exclude_self: bool = True) -> Tensor:
    """Edges between points within Euclidean distance r.

    Caps per-node neighbours at `max_neighbors` for memory safety.
    Returns edge_index [2, E].
    """
    n = x.shape[0]
    d = torch.cdist(x, x)
    if exclude_self:
        d.fill_diagonal_(float("inf"))
    mask = d < r
    # cap neighbours per node
    if max_neighbors and max_neighbors < n:
        # for each row, keep only the top-max_neighbors smallest distances that pass the mask
        d_masked = torch.where(mask, d, torch.full_like(d, float("inf")))
        nbr = d_masked.topk(min(max_neighbors, n), dim=-1, largest=False).indices  # [N, K]
        keep = torch.gather(mask, 1, nbr)
        dst = torch.arange(n, device=x.device).unsqueeze(-1).expand_as(nbr)
        src_flat = nbr[keep]
        dst_flat = dst[keep]
        return torch.stack([src_flat, dst_flat], dim=0)
    src, dst = torch.where(mask)
    return torch.stack([src, dst], dim=0)


# ---------------------------------------------------------------------------
# scatter wrappers (torch native; avoids torch_scatter dep)
# ---------------------------------------------------------------------------
def scatter_sum(values: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Sum `values` rows into out[index[i]] += values[i]. index is 1-D [E].

    Works with values [E, D] or [E].
    """
    if values.dim() == 1:
        out = torch.zeros(dim_size, device=values.device, dtype=values.dtype)
        return out.scatter_add_(0, index, values)
    out_shape = (dim_size,) + tuple(values.shape[1:])
    out = torch.zeros(out_shape, device=values.device, dtype=values.dtype)
    idx = index.unsqueeze(-1).expand_as(values)
    return out.scatter_add_(0, idx, values)


def scatter_mean(values: Tensor, index: Tensor, dim_size: int) -> Tensor:
    s = scatter_sum(values, index, dim_size)
    count = scatter_sum(torch.ones_like(index, dtype=values.dtype), index, dim_size).clamp_min_(1)
    if s.dim() == 1:
        return s / count
    return s / count.unsqueeze(-1)


# ---------------------------------------------------------------------------
# distance featurisers / tangent basis
# ---------------------------------------------------------------------------
def gaussian_rbf(d: Tensor, n_basis: int, max_d: float) -> Tensor:
    """Expand scalar distances into a soft 1-hot over `n_basis` evenly-spaced centres.

    d:  [E]
    Returns [E, n_basis] float.
    """
    centres = torch.linspace(0.0, max_d, n_basis, device=d.device, dtype=d.dtype)
    sigma = max_d / max(n_basis - 1, 1)
    return torch.exp(-((d.unsqueeze(-1) - centres) ** 2) / (2 * sigma ** 2))


def orthonormal_tangent_basis(normals: Tensor) -> tuple[Tensor, Tensor]:
    """Build two unit tangent vectors per row of `normals` [N, 3].

    Uses a Householder-style construction (numerically stable, no special-case
    branches that would break autograd / vectorisation).
    """
    n = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # pick a non-degenerate reference axis per row: avoid (1,0,0) when n ≈ ±x
    ref = torch.zeros_like(n); ref[..., 0] = 1.0
    swap = (n[..., 0].abs() > 0.9).unsqueeze(-1)
    alt = torch.zeros_like(n); alt[..., 1] = 1.0
    ref = torch.where(swap, alt, ref)
    t1 = torch.cross(n, ref, dim=-1)
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    t2 = torch.cross(n, t1, dim=-1)
    return t1, t2
