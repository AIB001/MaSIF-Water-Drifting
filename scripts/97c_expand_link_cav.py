#!/usr/bin/env python3
"""97c_expand_link_cav.py — link the all-component ("cavity") surfaces into the data tree.

For every surface file in SRC (default work/expand/surfaces_npz_cav; MW_CAV_SURF_DIR):
  1. checks as scripts/97b (keys, finite values, lengths, face indices, truth file) plus comp_id / comp_kind per vertex;
     failures -> lists/cav_surface_bad.tsv
  2. geodesic sidecar -> expand/surfaces_geo_cav/<id>.npz   (scripts/09: k = 16, limit 8 A; neighbours never cross components)
  3. symlinks data/masif_water/surfaces_npz_cav/<id>.npz and surfaces_geo_cav/<id>.npz (truth files must already be linked
     into data/masif_water/clean_npz)
  4. split file cav_all (complete entries) and, for every list given with --lists, <list>_cav = its complete entries
Idempotent. usage: python scripts/97c_expand_link_cav.py [--workers 32] [--lists train_l1 val_lig ...]"""
import argparse, importlib, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
X = Path(os.environ.get("MW_EXPAND_DIR", "work/expand"))
SRC = Path(os.environ.get("MW_CAV_SURF_DIR", str(X / "surfaces_npz_cav"))); GEO = X / "surfaces_geo_cav"; D = ROOT / "data/masif_water"
KEYS = ("surface_xyz", "surface_normal", "faces", "feat_charge", "feat_hbond", "feat_hphob", "feat_curv_mean", "feat_curv_gauss", "feat_shape_idx", "comp_id", "comp_kind")


def one(pid):
    try:
        z = np.load(SRC / f"{pid}.npz", allow_pickle=True)
        miss = [k for k in KEYS if k not in z.files]
        if miss: return pid, f"BAD missing {miss}", 0, 0
        n = z["surface_xyz"].shape[0]
        if n < 500: return pid, f"BAD only {n} vertices", 0, 0
        for k in KEYS:
            if z[k].dtype.kind == "f" and not np.isfinite(z[k]).all(): return pid, f"BAD non-finite {k}", 0, 0
            if k != "faces" and z[k].shape[0] != n: return pid, f"BAD length of {k}", 0, 0
        if int(z["faces"].max()) >= n: return pid, "BAD face index out of range", 0, 0
        if not (D / "clean_npz" / f"{pid}.npz").exists(): return pid, "BAD no truth file", 0, 0
        out = GEO / f"{pid}.npz"
        if not out.exists():
            g = importlib.import_module("09_compute_geodesic_edges")
            ei, gd = g.geodesic_knn(z["surface_xyz"], z["faces"], k=16, limit=8.0)
            tmp = out.with_suffix(".tmp.npz"); np.savez_compressed(tmp, surface_geo_edges=ei, surface_geo_dist=gd); os.replace(tmp, out)
        return pid, "ok", n, int((z["comp_kind"] > 0).sum() + (z["comp_id"] > 0).sum() - ((z["comp_kind"] > 0) & (z["comp_id"] > 0)).sum())
    except Exception as e:  # noqa: BLE001
        return pid, f"BAD {type(e).__name__}: {str(e)[:80]}", 0, 0


def link(dst, src):
    if dst.is_symlink() or dst.exists(): return 0
    os.symlink(Path(src).resolve(), dst); return 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=32); ap.add_argument("--lists", nargs="*", default=[])
    a = ap.parse_args()
    GEO.mkdir(parents=True, exist_ok=True); (D / "surfaces_npz_cav").mkdir(parents=True, exist_ok=True); (D / "surfaces_geo_cav").mkdir(parents=True, exist_ok=True)
    ids = sorted(f.stem for f in SRC.glob("*.npz") if not f.name.startswith("."))
    with Pool(a.workers) as p: res = p.map(one, ids, chunksize=4)
    bad = [(i, m) for i, m, _, _ in res if m != "ok"]; good = [i for i, m, _, _ in res if m == "ok"]
    (X / "lists/cav_surface_bad.tsv").write_text("".join(f"{i}\t{m}\n" for i, m in bad))
    n = sum(link(D / "surfaces_npz_cav" / f"{i}.npz", SRC / f"{i}.npz") + link(D / "surfaces_geo_cav" / f"{i}.npz", GEO / f"{i}.npz") for i in good)
    (ROOT / "data/splits/cav_all.txt").write_text("\n".join(good) + ("\n" if good else ""))
    nv = sum(x[2] for x in res); nx = sum(x[3] for x in res)
    print(f"[link-cav] files {len(ids)}, ok {len(good)}, rejected {len(bad)} {bad[:3]}; new links {n}; vertices {nv:,}, outside the first body {100 * nx / max(nv, 1):.1f} %")
    gs = set(good)
    for l in a.lists:
        w = [x.strip() for x in open(ROOT / f"data/splits/{l}.txt") if x.strip()]; k = [i for i in w if i in gs]
        (ROOT / f"data/splits/{l}_cav.txt").write_text("\n".join(k) + ("\n" if k else "")); print(f"[link-cav] {l}_cav: {len(k)} of {len(w)}")


if __name__ == "__main__":
    main()
