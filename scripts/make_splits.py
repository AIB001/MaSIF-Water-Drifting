#!/usr/bin/env python3
"""make_splits.py - rebuild the id lists used for training, validation and development.

Inputs (data/splits/): train_l1, train_e1, val_lig, t2026_lig, t2026_late_lig, wf_validation_lig, wf_fair, test_q4_lig.
Every draw uses numpy.random.default_rng(42), once, on sorted ids.

  val_x27        val_lig + a random share of the entries of train_e1 that are not in train_l1
  train_x27      train_l1 + the remaining entries of that kind
  dev_early26    t2026_lig minus t2026_late_lig
  dev_x27        wf_validation_lig + dev_early26
  val_x27_800    the first 800 of a permutation of the sorted ids of val_x27
  x27_sa         the first 30 % of a permutation of the sorted ids of train_x27
  x27_mon1024    1,024 of the rest (second draw of the same generator)
  x27_rk         the remaining ids; x27_off = train_x27 minus x27_mon1024
  dev_x27_q1..q4 dev_x27 split by the quartiles of waters per residue (needs data/masif_water/clean_npz)

usage: python scripts/make_splits.py [--check] [--out DIR] [--no-ruler]
  --check   compare with the lists in --out instead of writing them; exit 1 on any difference
"""
import argparse, ast, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/masif_water/clean_npz"


def rd(d, n):
    return [l.split()[0] for l in open(d / f"{n}.txt") if l.strip()]


def draw(d):
    l1 = rd(d, "train_l1"); s1 = set(l1)
    new = sorted(i for i in rd(d, "train_e1") if i not in s1)
    vo = rd(d, "val_lig")
    nv = round(len(new) * len(vo) / (len(l1) + len(vo)))
    perm = np.random.default_rng(42).permutation(len(new))
    vn = sorted(new[j] for j in perm[:nv]); tn = sorted(new[j] for j in perm[nv:])
    early = sorted(set(rd(d, "t2026_lig")) - set(rd(d, "t2026_late_lig")))
    out = dict(val_x27=vo + vn, train_x27=l1 + tn, dev_early26=early, dev_x27=rd(d, "wf_validation_lig") + early)
    v = sorted(out["val_x27"]); p = np.random.default_rng(42).permutation(len(v))
    out["val_x27_800"] = sorted(v[j] for j in p[:800])
    tr = sorted(out["train_x27"]); rng = np.random.default_rng(42)
    p1 = rng.permutation(len(tr)); n_sa = round(0.30 * len(tr))
    out["x27_sa"] = sorted(tr[j] for j in p1[:n_sa])
    rest = sorted(tr[j] for j in p1[n_sa:]); p2 = rng.permutation(len(rest))
    out["x27_mon1024"] = sorted(rest[j] for j in p2[:1024]); out["x27_rk"] = sorted(rest[j] for j in p2[1024:])
    out["x27_off"] = sorted(set(tr) - set(out["x27_mon1024"]))
    A = {k: set(v) for k, v in out.items()}
    assert all(len(A[k]) == len(out[k]) for k in out), "duplicate ids"
    assert not (A["train_x27"] & A["val_x27"]) and not (A["train_x27"] & A["dev_x27"]) and not (A["val_x27"] & A["dev_x27"])
    assert not (A["x27_sa"] & A["x27_mon1024"]) and not (A["x27_rk"] & A["x27_sa"]) and not (A["x27_rk"] & A["x27_mon1024"])
    test = set(rd(d, "wf_fair")) | set(rd(d, "t2026_late_lig")) | set(rd(d, "test_q4_lig"))
    for k in ("train_x27", "val_x27", "dev_x27"):
        assert not (A[k] & test), f"{k} holds a test id"
    return out


def waters_per_residue(pid):
    try:
        z = np.load(CLEAN / f"{pid}.npz", allow_pickle=True)
        meta = {}
        if "meta" in z.files:
            try: meta = json.loads(str(z["meta"]))
            except Exception: meta = ast.literal_eval(str(z["meta"]))
        nres = meta.get("n_res") or len(np.unique(np.c_[z["prot_chain"], z["prot_resnum"]].astype(str), axis=0))
        return pid, len(z["water_xyz"]) / max(nres, 1)
    except Exception:
        return pid, float("nan")


def quartiles(dev, workers):
    with Pool(workers) as p:
        T = dict(p.map(waters_per_residue, dev, chunksize=100))
    bad = [i for i in dev if not np.isfinite(T[i])]
    assert not bad, f"{len(bad)} dev entries unreadable, e.g. {bad[:3]}"
    cut = np.percentile([T[i] for i in dev], [25, 50, 75])
    print("waters per residue, cut points of dev_x27:", np.round(cut, 4).tolist())
    b = np.searchsorted(cut, [T[i] for i in dev], side="right")
    return {f"dev_x27_q{k + 1}": [i for i, x in zip(dev, b) if x == k] for k in range(4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data/splits")); ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-ruler", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); d = Path(a.out)
    out = draw(d)
    if a.no_ruler:
        print("dev_x27_q1..q4 skipped (--no-ruler)")
    elif not CLEAN.is_dir():
        print(f"dev_x27_q1..q4 skipped: {CLEAN} not found (needs the cleaned structures)")
    else:
        out.update(quartiles(out["dev_x27"], a.workers))
    bad = 0
    for k, v in out.items():
        f = d / f"{k}.txt"
        if a.check:
            same = f.exists() and rd(d, k) == v
            print(f"{k:14s} {len(v):6d}  {'identical' if same else 'DIFFERENT'}"); bad += not same
        else:
            f.write_text("\n".join(v) + "\n", newline="\n"); print(f"{k:14s} {len(v):6d}  written")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
