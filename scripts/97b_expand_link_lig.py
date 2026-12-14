#!/usr/bin/env python3
"""97b_expand_link_lig.py — link the ligand-including surfaces (inputs from scripts/93) into the data tree.

For every surface file in SRC (default work/expand/surfaces_npz_lig):
  1. check: loads, required keys present, arrays finite, at least 500 vertices, a clean file exists
     (entries <id>r: expand/clean_npz; waterbind (17k) entries: data/masif_water/clean_npz); failures -> lists/lig_surface_bad.tsv
  2. geodesic sidecar -> expand/surfaces_geo_lig/<id>.npz   (scripts/09: k = 16, limit 8 A)
  3. symlinks: data/masif_water/surfaces_npz_lig/<id>.npz, surfaces_geo_lig/<id>.npz, and clean_npz/<id>r.npz for <id>r entries
  4. split files (complete entries only): x_lig_all (<id>r entries), sw_lig_all (waterbind entries)
--stats N   mean / s.d. over the vertices of N random files for the eight features of the "raw8" input (written to
            expand/lists/raw8_stats.json; source of the constants in model/common/dataset.py)
--shard k/n geodesic sidecars only, for every n-th file starting at k
Idempotent. usage: python scripts/97b_expand_link_lig.py [--workers 16] [--stats 2000] [--no-geo]
Environment: MW_EXPAND_DIR, MW_LIG_SURF_DIR.
"""
import argparse, importlib, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
X = Path(os.environ.get("MW_EXPAND_DIR", "work/expand"))
SRC = Path(os.environ.get("MW_LIG_SURF_DIR", str(X / "surfaces_npz_lig")))
GEO = X / "surfaces_geo_lig"
D = ROOT / "data/masif_water"
KEYS = ("surface_xyz", "surface_normal", "faces", "feat_charge", "feat_hbond", "feat_hphob", "feat_curv_mean", "feat_curv_gauss",
        "feat_shape_idx", "feat_charge_w14", "feat_charge_w28")
F8 = KEYS[3:]


def clean_of(pid):
    a = X / "clean_npz" / f"{pid}.npz"
    return a if a.exists() else (D / "clean_npz" / f"{pid}.npz")


def one(job):
    pid, do_geo = job
    try:
        z = np.load(SRC / f"{pid}.npz", allow_pickle=True)
        miss = [k for k in KEYS if k not in z.files]
        if miss: return pid, f"BAD missing {miss}"
        n = z["surface_xyz"].shape[0]
        if n < 500: return pid, f"BAD only {n} vertices"
        for k in KEYS:
            if z[k].dtype.kind == "f" and not np.isfinite(z[k]).all(): return pid, f"BAD non-finite {k}"
        if any(z[k].shape[0] != n for k in F8) or z["surface_normal"].shape[0] != n: return pid, "BAD array lengths differ"
        if int(z["faces"].max()) >= n: return pid, "BAD face index out of range"
        if not clean_of(pid).exists(): return pid, "BAD no clean file"
        out = GEO / f"{pid}.npz"
        if do_geo and not out.exists():
            g = importlib.import_module("09_compute_geodesic_edges")
            ei, gd = g.geodesic_knn(z["surface_xyz"], z["faces"], k=16, limit=8.0)
            tmp = out.with_suffix(".tmp.npz"); np.savez_compressed(tmp, surface_geo_edges=ei, surface_geo_dist=gd); os.replace(tmp, out)
        return pid, "ok"
    except Exception as e:  # noqa: BLE001
        return pid, f"BAD {type(e).__name__}: {str(e)[:80]}"


def stat_one(pid):
    z = np.load(SRC / f"{pid}.npz", allow_pickle=True)
    v = np.stack([z[k].astype(np.float64) for k in F8], 1)
    return v.shape[0], v.sum(0), (v ** 2).sum(0), np.abs(v).max(0)


def link(dst, src):
    if dst.is_symlink() or dst.exists(): return 0
    os.symlink(Path(src).resolve(), dst); return 1


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--stats", type=int, default=0)
    ap.add_argument("--no-geo", action="store_true")
    ap.add_argument("--shard", default="", help="k/n: geodesic sidecars only, for every n-th file starting at k (no checks of the others, no links, no splits)")
    a = ap.parse_args()
    GEO.mkdir(parents=True, exist_ok=True); (D / "surfaces_npz_lig").mkdir(parents=True, exist_ok=True); (D / "surfaces_geo_lig").mkdir(parents=True, exist_ok=True)
    ids = sorted(f.stem for f in SRC.glob("*.npz"))
    print(f"[link-lig] surface files: {len(ids)}", flush=True)
    if a.stats:
        rng = np.random.default_rng(0); sub = list(rng.choice(ids, min(a.stats, len(ids)), replace=False))
        with Pool(a.workers) as p: r = p.map(stat_one, sub, chunksize=8)
        n = sum(x[0] for x in r); s1 = sum(x[1] for x in r); s2 = sum(x[2] for x in r); mx = np.max([x[3] for x in r], 0)
        mu = s1 / n; sd = np.sqrt(s2 / n - mu ** 2)
        st = {k: dict(mean=float(mu[i]), sd=float(sd[i]), absmax=float(mx[i])) for i, k in enumerate(F8)}
        st["n_files"] = len(sub); st["n_vertices"] = int(n)
        json.dump(st, open(X / "lists/raw8_stats.json", "w"), indent=1)
        for k in F8: print(f"  {k:18s} mean {st[k]['mean']:+.3f}  sd {st[k]['sd']:.3f}  |max| {st[k]['absmax']:.1f}")
        return
    if a.shard:
        k, n_ = (int(x) for x in a.shard.split("/")); mine = ids[k::n_]
        with Pool(a.workers) as p: res = p.map(one, [(i, True) for i in mine], chunksize=4)
        print(f"[link-lig] shard {a.shard}: {len(mine)} files, ok {sum(m == 'ok' for _, m in res)}, bad {sum(m != 'ok' for _, m in res)}"); return
    with Pool(a.workers) as p: res = p.map(one, [(i, not a.no_geo) for i in ids], chunksize=4)
    bad = [(i, m) for i, m in res if m != "ok"]; good = [i for i, m in res if m == "ok"]
    (X / "lists/lig_surface_bad.tsv").write_text("".join(f"{i}\t{m}\n" for i, m in bad))
    n = dict(surf=0, geo=0, clean=0); full = []
    for pid in good:
        n["surf"] += link(D / "surfaces_npz_lig" / f"{pid}.npz", SRC / f"{pid}.npz")
        g = GEO / f"{pid}.npz"
        if g.exists(): n["geo"] += link(D / "surfaces_geo_lig" / f"{pid}.npz", g)
        if (X / "clean_npz" / f"{pid}.npz").exists(): n["clean"] += link(D / "clean_npz" / f"{pid}.npz", X / "clean_npz" / f"{pid}.npz")
        if g.exists() or a.no_geo: full.append(pid)
    new = sorted(p for p in full if (X / "clean_npz" / f"{p}.npz").exists()); old = sorted(set(full) - set(new))
    (ROOT / "data/splits/x_lig_all.txt").write_text("\n".join(new) + ("\n" if new else ""))
    (ROOT / "data/splits/sw_lig_all.txt").write_text("\n".join(old) + ("\n" if old else ""))
    import collections
    print(f"[link-lig] ok {len(good)}, bad {len(bad)} {collections.Counter(m.split(':')[0][:28] for _, m in bad).most_common(4)}; new links {n}; "
          f"complete: {len(new)} new entries (x_lig_all), {len(old)} entries of the 17k set (sw_lig_all)")


if __name__ == "__main__":
    main()
