#!/usr/bin/env python3
"""09_compute_geodesic_edges.py — geodesic kNN edges from the surface mesh.

For each protein npz (surface_xyz + faces), build the mesh edge graph (triangle
edges weighted by Euclidean length) and compute, per vertex, its k nearest
vertices by geodesic (on-surface) distance via chunked Dijkstra with a distance
limit. Writes a sidecar npz per protein:
    surface_geo_edges [2, E]  (src, dst)  — src is a geodesic neighbour of dst
    surface_geo_dist  [E]      geodesic distance (Å)

Unlike Euclidean kNN, geodesic neighbours do not cross clefts or cavities.
Water-related edges stay Euclidean and are not computed here. CPU only (scipy).

Usage (one shard of a split):
  python scripts/09_compute_geodesic_edges.py --split train_final \
      --out-dir data/masif_water/surfaces_geo --k 16 --limit 8.0 \
      --shard 0 --nshards 64
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from model import MaSIFWaterConfig, PROJECT_ROOT as _PR


def mesh_graph(xyz: np.ndarray, faces: np.ndarray) -> csr_matrix:
    """Undirected weighted adjacency from triangle edges (weight = edge length)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)               # symmetric
    d = np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1)
    n = xyz.shape[0]
    g = csr_matrix((d, (e[:, 0], e[:, 1])), shape=(n, n))
    g.data = np.maximum(g.data, 1e-6)
    return g


def geodesic_knn(xyz, faces, k=16, limit=8.0, chunk=400):
    """Per-vertex geodesic kNN. Returns edge_index [2,E] (src=nbr, dst=center)
    and geo_dist [E]. Chunked Dijkstra with a distance `limit` to bound cost."""
    n = xyz.shape[0]
    g = mesh_graph(xyz, faces)
    src_all, dst_all, dist_all = [], [], []
    for i0 in range(0, n, chunk):
        idx = np.arange(i0, min(i0 + chunk, n))
        D = dijkstra(g, directed=False, indices=idx, limit=limit)   # [c, n]
        for r, center in enumerate(idx):
            row = D[r]
            row[center] = np.inf                                    # exclude self
            finite = np.where(np.isfinite(row))[0]
            if finite.size == 0:
                continue
            kk = min(k, finite.size)
            nb = finite[np.argpartition(row[finite], kk - 1)[:kk]]
            src_all.append(nb)
            dst_all.append(np.full(kk, center))
            dist_all.append(row[nb])
    if not src_all:
        return np.zeros((2, 0), np.int64), np.zeros(0, np.float32)
    src = np.concatenate(src_all); dst = np.concatenate(dst_all)
    return np.stack([src, dst]).astype(np.int64), np.concatenate(dist_all).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="train_final")
    ap.add_argument("--out-dir", default="data/masif_water/surfaces_geo")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--limit", type=float, default=8.0, help="max geodesic distance (Å)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    cfg = MaSIFWaterConfig()
    surf_dir = _PR / cfg.data_root / cfg.surfaces_dirname
    out_dir = _PR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = [ln.strip() for ln in open(_PR / cfg.splits_dirname / f"{args.split}.txt") if ln.strip()]
    ids = ids[args.shard::args.nshards]                              # interleaved shard
    print(f"[geo] split={args.split} shard {args.shard}/{args.nshards} -> {len(ids)} proteins")

    ok = skip = fail = 0
    t0 = time.time()
    for j, pid in enumerate(ids):
        outp = out_dir / f"{pid}.npz"
        if outp.exists():
            skip += 1; continue
        try:
            d = np.load(surf_dir / f"{pid}.npz", allow_pickle=True)
            ei, gd = geodesic_knn(d["surface_xyz"], d["faces"], k=args.k, limit=args.limit)
            np.savez_compressed(outp, surface_geo_edges=ei, surface_geo_dist=gd)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  FAIL {pid}: {type(e).__name__}: {e}", flush=True)
        if (j + 1) % 50 == 0:
            print(f"  [{j+1}/{len(ids)}] ok={ok} skip={skip} fail={fail} "
                  f"({(time.time()-t0)/max(j+1,1):.2f}s/protein)", flush=True)
    print(f"[geo] DONE ok={ok} skip={skip} fail={fail} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
