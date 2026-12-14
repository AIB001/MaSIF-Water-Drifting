"""Query emission: candidate seed cloud around the structure.

`emit_query_field` fills the solvent shell with off-surface query points from residue-free sources:

  * normal fan    - every surface vertex extruded along its +normal (solvent side) at radial
    offsets {1.6..4.0} A; optional tangential cone (query_angular_per_cone > 1).
  * polar fan     - each donor/acceptor heavy atom (N/O, element-keyed, so ligand atoms seed
    identically) projected ~2.8 A along an open lone-pair direction (away from its heavy
    neighbours); reaches buried/cavity waters the surface fan misses.
  * atom cone     - (atom_emit) seeds at several H-bond radii on a cone around each polar atom's
    lone-pair axis.
  * cavity bridge - midpoints of donor/acceptor pairs 4-6 A apart (a water bridging two polar groups).

The cloud is voxel-deduplicated at query_grid_dedup_A and randomly capped at `max_q`. Pure torch;
SE(3)-covariant (all directions derive from the structure's own coordinates).
"""
from __future__ import annotations
from typing import Optional

import torch
from torch import Tensor

from ...common.graph_ops import knn_graph_xy, orthonormal_tangent_basis
from .atom_features import DON_IDX, ACC_IDX


def _open_directions(atom_xyz: Tensor, idx: Tensor, k: int = 6) -> Tensor:
    """Outward unit direction per selected atom = away from the mean of its k
    nearest heavy atoms (approx lone-pair / solvent-exposed axis). Radial-from-
    centroid fallback where the neighbour mean coincides with the atom."""
    pts = atom_xyz[idx].float()                                   # [m, 3]
    e = knn_graph_xy(atom_xyz.float(), pts, min(k + 1, atom_xyz.shape[0]))
    src, dst = e[0], e[1]
    m = pts.shape[0]
    summ = torch.zeros(m, 3, device=pts.device)
    cnt = torch.zeros(m, 1, device=pts.device)
    summ.index_add_(0, dst, atom_xyz.float()[src])
    cnt.index_add_(0, dst, torch.ones(src.shape[0], 1, device=pts.device))
    nbr_mean = summ / cnt.clamp_min(1.0)
    d = pts - nbr_mean
    n = d.norm(dim=-1, keepdim=True)
    cen = atom_xyz.float().mean(0, keepdim=True)
    radial = pts - cen
    radial = radial / radial.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(n > 1e-3, d / n.clamp_min(1e-6), radial)


def _grid_dedup(q: Tensor, edge_A: float) -> Tensor:
    """Keep one query per `edge_A` voxel (earliest index wins). Pure torch."""
    if q.shape[0] == 0:
        return q
    vox = torch.floor(q / edge_A).long()                          # [Q, 3]
    uniq, inv = torch.unique(vox, dim=0, return_inverse=True)     # [M,3], [Q]
    M = uniq.shape[0]
    rep = torch.full((M,), q.shape[0], dtype=torch.long, device=q.device)
    order = torch.arange(q.shape[0], device=q.device)
    # earliest-index representative per voxel via scatter-min
    rep = rep.scatter_reduce(0, inv, order, reduce="amin", include_self=True)
    return q[rep]


@torch.no_grad()
def emit_query_field(surface_xyz: Tensor, surface_normal: Tensor,
                     atom_xyz: Optional[Tensor], atom_feat: Optional[Tensor],
                     cfg, max_q: int, device=None,
                     generator: Optional[torch.Generator] = None) -> Tensor:
    """Returns query_xyz [Q, 3] float on `device` (the protein's frame)."""
    device = device or surface_xyz.device
    surf = surface_xyz.float()
    n_hat = surface_normal.float()
    n_hat = n_hat / n_hat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    offsets = torch.tensor(list(getattr(cfg, "query_radial_offsets",
                                        (1.6, 2.2, 2.8, 3.4, 4.0))),
                           device=device)                          # [R]
    g = generator
    surf_chunks, atom_chunks = [], []          # separate so atom seeds can be prioritised
    chunks = surf_chunks                        # normal fan appends here (surface source)

    # ---- normal fan ----
    if getattr(cfg, "query_emit_normal", True) and surf.shape[0] > 0:
        a = int(getattr(cfg, "query_angular_per_cone", 1))
        base = surf.unsqueeze(1) + offsets.view(1, -1, 1) * n_hat.unsqueeze(1)   # [N,R,3]
        chunks.append(base.reshape(-1, 3))
        if a > 1:
            # tangential cone: a directions per (vertex, radius) at the cone half-angle
            t1, t2 = orthonormal_tangent_basis(n_hat)             # [N,3] each
            half = torch.deg2rad(torch.tensor(
                float(getattr(cfg, "query_cone_half_angle_deg", 35.0)), device=device))
            phis = torch.linspace(0, 2 * 3.141592653589793, a + 1, device=device)[:-1]
            for r in offsets.tolist():
                for phi in phis.tolist():
                    dirv = (torch.cos(half) * n_hat
                            + torch.sin(half) * (torch.cos(torch.tensor(phi, device=device)) * t1
                                                 + torch.sin(torch.tensor(phi, device=device)) * t2))
                    chunks.append(surf + r * dirv)

    chunks = atom_chunks                        # polar fan / atom cone / cavity bridge append here (atom source)
    have_atoms = atom_xyz is not None and atom_xyz.shape[0] > 0 and atom_feat is not None
    da_idx = None
    if have_atoms:
        donor = atom_feat[:, DON_IDX] > 0.5
        acceptor = atom_feat[:, ACC_IDX] > 0.5
        da_idx = torch.nonzero(donor | acceptor, as_tuple=False).squeeze(-1)

    # ---- polar fan (donor/acceptor lone-pair direction) ----
    if getattr(cfg, "query_emit_polar", True) and da_idx is not None and da_idx.numel() > 0:
        hbond = float(getattr(cfg, "query_hbond_len_A", 2.8))
        dirs = _open_directions(atom_xyz, da_idx)
        chunks.append(atom_xyz.float()[da_idx] + hbond * dirs)

    # ---- atom-anchored seeds in each polar atom's H-bond cone ----
    # Seeds are anchored on the donor/acceptor atom (protein or ligand, element-keyed) at several
    # H-bond radii, on the lone-pair axis and on a cone around it.
    if getattr(cfg, "atom_emit", False) and da_idx is not None and da_idx.numel() > 0:
        dirs = _open_directions(atom_xyz, da_idx)                       # [P,3] lone-pair axis
        p0 = atom_xyz.float()[da_idx]                                   # [P,3]
        t1, t2 = orthonormal_tangent_basis(dirs)
        half = torch.deg2rad(torch.tensor(float(getattr(cfg, "atom_emit_cone_deg", 30.0)), device=device))
        radii = list(getattr(cfg, "atom_emit_radii", (2.5, 2.8, 3.1)))
        n_phi = int(getattr(cfg, "atom_emit_cone_n", 4))
        phis = torch.linspace(0, 2 * 3.141592653589793, n_phi + 1, device=device)[:-1]
        for rr in radii:
            chunks.append(p0 + rr * dirs)                              # on-axis seed
            for phi in phis.tolist():
                dv = (torch.cos(half) * dirs
                      + torch.sin(half) * (torch.cos(torch.tensor(phi, device=device)) * t1
                                           + torch.sin(torch.tensor(phi, device=device)) * t2))
                chunks.append(p0 + rr * dv)                            # cone seeds

    # ---- cavity bridge (polar-pair midpoints in [lo,hi]) ----
    if getattr(cfg, "query_emit_cavity", True) and da_idx is not None and da_idx.numel() > 1:
        lo = float(getattr(cfg, "query_cavity_pair_lo_A", 4.0))
        hi = float(getattr(cfg, "query_cavity_pair_hi_A", 6.0))
        p = atom_xyz.float()[da_idx]
        # cap the polar set so the O(P^2) midpoint scan stays cheap
        if p.shape[0] > 1500:
            sel = torch.randperm(p.shape[0], device=device, generator=g)[:1500]
            p = p[sel]
        d = torch.cdist(p, p)                                      # [P, P]
        iu = torch.triu_indices(p.shape[0], p.shape[0], offset=1, device=device)
        dd = d[iu[0], iu[1]]
        band = (dd >= lo) & (dd <= hi)
        if band.any():
            i, j = iu[0][band], iu[1][band]
            mid = 0.5 * (p[i] + p[j])
            chunks.append(mid)

    if not surf_chunks and not atom_chunks:
        return torch.zeros(0, 3, device=device)
    dedup = float(getattr(cfg, "query_grid_dedup_A", 0.7))

    # ---- atom-anchored seeds take priority; surface seeds fill the remaining budget ----
    # All deduplicated atom seeds are kept (randomly capped only if they alone exceed max_q).
    if bool(getattr(cfg, "atom_emit", False)) and atom_chunks:
        aq = _grid_dedup(torch.cat(atom_chunks, dim=0), dedup)
        sq = _grid_dedup(torch.cat(surf_chunks, dim=0), dedup) if surf_chunks else torch.zeros(0, 3, device=device)
        if aq.shape[0] >= max_q:
            return aq[torch.randperm(aq.shape[0], device=device, generator=g)[:max_q]]
        room = max_q - aq.shape[0]
        if sq.shape[0] > room:
            sq = sq[torch.randperm(sq.shape[0], device=device, generator=g)[:room]]
        return torch.cat([aq, sq], dim=0)

    # ---- default (no atom-anchored seeds): pool everything, dedup, random cap ----
    q = _grid_dedup(torch.cat(surf_chunks + atom_chunks, dim=0), dedup)
    if q.shape[0] > max_q:
        q = q[torch.randperm(q.shape[0], device=device, generator=g)[:max_q]]
    return q
