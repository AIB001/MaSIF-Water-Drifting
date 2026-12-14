#!/usr/bin/env python3
"""97_expand_link.py — link the PDB-REDO entries (protein-only surfaces) into the data tree.

For every entry <id>r that has a clean npz (expand/clean_npz) and a protein-only surface npz
(expand/surfaces_npz_fc80):
  1. geodesic sidecar -> work/expand/surfaces_geo/<id>r.npz   (scripts/09: k = 16, limit 8 A; parallel)
  2. symlinks into data/masif_water/{clean_npz,surfaces_npz_fc80,surfaces_geo}/
  3. split files in data/splits/ (<id>r ids, complete entries only):
       x_protonly_all     every linked entry
       t2026_late         ligand-containing entries released on or after 2026-06-17 (temporal hold-out)
       t2026              all 2026 releases of the ligand union (reserved pool; never used for training)
       wf_holdout_x       the benchmark hold-out list minus entries of the waterbind set and of the protein-ligand complexes
       wf_validation_x    the benchmark validation list, same rule
Idempotent. usage: python scripts/97_expand_link.py [--workers 16] [--no-geo]
"""
import argparse, importlib, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import os as _os
# base folder of the expansion data (MW_EXPAND_DIR; surfaces: MW_SURF_DIR)
X = Path(_os.environ.get("MW_EXPAND_DIR", "work/expand"))
D = ROOT / "data/masif_water"
SRC = dict(clean_npz=X / "clean_npz", surfaces_npz_fc80=Path(_os.environ.get("MW_SURF_DIR", str(X / "surfaces_npz_fc80"))), surfaces_geo=X / "surfaces_geo")


def geo_one(pid):
    out = SRC["surfaces_geo"] / f"{pid}.npz"
    if out.exists(): return pid, "have"
    try:
        g = importlib.import_module("09_compute_geodesic_edges")
        d = np.load(SRC["surfaces_npz_fc80"] / f"{pid}.npz", allow_pickle=True)
        ei, gd = g.geodesic_knn(d["surface_xyz"], d["faces"], k=16, limit=8.0)
        tmp = out.with_suffix(".tmp.npz"); np.savez_compressed(tmp, surface_geo_edges=ei, surface_geo_dist=gd); os.replace(tmp, out)
        return pid, "ok"
    except Exception as e:  # noqa: BLE001
        return pid, f"FAIL {type(e).__name__}: {e}"


def link(kind, pid):
    dst = D / kind / f"{pid}.npz"; src = SRC[kind] / f"{pid}.npz"
    if dst.is_symlink() or dst.exists(): return 0
    os.symlink(Path(src).resolve(), dst); return 1


def rd(f):
    return [l.strip().lower() for l in open(f) if l.strip()] if os.path.exists(f) else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--no-geo", action="store_true")
    a = ap.parse_args()
    SRC["surfaces_geo"].mkdir(parents=True, exist_ok=True)
    surf = {f.stem for f in SRC["surfaces_npz_fc80"].glob("*.npz")}
    ids = sorted(p for p in surf if (SRC["clean_npz"] / f"{p}.npz").exists())
    print(f"[link] surfaces {len(surf)}, with clean file {len(ids)}")
    if not a.no_geo:
        todo = [p for p in ids if not (SRC["surfaces_geo"] / f"{p}.npz").exists()]
        if todo:
            with Pool(a.workers) as p: res = p.map(geo_one, todo, chunksize=2)
            bad = [r for r in res if r[1].startswith("FAIL")]
            print(f"[link] geodesic sidecars: computed {sum(r[1] == 'ok' for r in res)}, failed {len(bad)} {bad[:3]}")
    n = {k: 0 for k in SRC}; full = []
    for p in ids:
        n["clean_npz"] += link("clean_npz", p); n["surfaces_npz_fc80"] += link("surfaces_npz_fc80", p)
        if (SRC["surfaces_geo"] / f"{p}.npz").exists():
            n["surfaces_geo"] += link("surfaces_geo", p); full.append(p)
        elif a.no_geo: full.append(p)
    print(f"[link] new links {n}; complete entries {len(full)}")
    have = set(full)
    ours = set()
    for s in ("train_final", "val_final", "test_final"): ours |= {x[:4] for x in rd(ROOT / f"data/splits/{s}.txt")}
    ours |= {x.lower()[:4] for x in open(X / "lists/prolig_usable_ids.txt" if (X / "lists/prolig_usable_ids.txt").exists() else ROOT / "data/prolig_usable_ids.txt").read().split()}
    L = X / "lists"
    lists = dict(x_protonly_all=None, t2026_late=rd(L / "ligunion_2026_late.txt"), t2026=rd(L / "ligunion_2026.txt"),
                 wf_holdout_x=[i for i in rd(L / "wf_holdout.txt") if i[:4] not in ours],
                 wf_validation_x=[i for i in rd(L / "wf_validation.txt") if i[:4] not in ours])
    for name, want in lists.items():
        got = full if want is None else [i[:4] + "r" for i in want if i[:4] + "r" in have]
        (ROOT / f"data/splits/{name}.txt").write_text("\n".join(sorted(set(got))) + ("\n" if got else ""))
        print(f"[link] split {name}: {len(set(got))}" + ("" if want is None else f" of {len(set(want))}"))


if __name__ == "__main__":
    main()
