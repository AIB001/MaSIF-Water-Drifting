#!/usr/bin/env python3
"""select_epoch.py - choose the epoch of a trained model with the pipeline's own decode.

  generator  --name P [--split val_x27_800] [--results-dir work/results]
      Reads decring_<P>_eNNN_<split>.json, one file per epoch, each written by
        python scripts/123_decode_ring.py --ckpt ckpts/gen/epNNN.pt --name <P>_eNNN --split <split> --n 800 --rules peak_m1.5
      and prints the epoch (three digits) with the highest mean parity F1 at 1.0 A plus 0.5 A over the
      structures scored in every epoch. Ties go to the later epoch.
  sa-score   --site-dir D --out FILE [--n 1024]
      Parity F1 (1.0 / 0.5 A) of the ranker's order on a directory of site caches written by
        python scripts/139_site_ranker.py --phase sites ...   (one cloud)
      against the crystal waters; writes FILE. Stops if fewer than 97 % of N structures are present.
  sa-pick    --dir DIR --prefix P
      Reads DIR/<P>NN.json (the sa-score output of every epoch) and prints the best epoch (two digits)
      by the same rule.
"""
from __future__ import annotations
import argparse, importlib, json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def best_epoch(per):
    """per: {epoch: {pid: (F1@1.0, F1@0.5)}} -> best epoch over the common structures; per-epoch means go to stderr"""
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    if not common:
        sys.exit("no structure is scored in every epoch")
    m = {e: tuple(float(np.mean([per[e][i][k] for i in common])) for k in (0, 1)) for e in per}
    best = max(per, key=lambda e: (round(m[e][0] + m[e][1], 6), e))
    for e in sorted(m):
        print(f"epoch {e}: F1@1.0 {m[e][0]:.4f}  F1@0.5 {m[e][1]:.4f}  sum {m[e][0] + m[e][1]:.4f}", file=sys.stderr)
    print(f"{len(common)} structures common to all epochs", file=sys.stderr)
    return best


def cmd_generator(a):
    rd = Path(a.results_dir) if a.results_dir else ROOT / "work/results"
    per = {}
    for p in sorted(rd.glob(f"decring_{a.name}_e[0-9][0-9][0-9]_{a.split}.json")):
        e = int(re.search(r"_e(\d{3})_", p.name).group(1))
        d = json.load(open(p))
        if d.get("epoch") != e:
            print(f"skipped {p.name}: it holds epoch {d.get('epoch')}", file=sys.stderr)
            continue
        per[e] = {r["pid"]: (r["peak_m1.5"]["all"]["f1@1.0"], r["peak_m1.5"]["all"]["f1@0.5"])
                  for r in d["rows"] if (r.get("peak_m1.5") or {}).get("all")}
    if not per:
        sys.exit(f"no decring_{a.name}_eNNN_{a.split}.json in {rd}")
    print(f"{best_epoch(per):03d}")


def cmd_sa_score(a):
    from scipy.spatial import cKDTree
    S139 = importlib.import_module("139_site_ranker")
    clean = ROOT / "data/masif_water/clean_npz"
    per = {}
    for p in sorted(Path(a.site_dir).glob("*.npz")):
        z = np.load(p); cz = np.load(clean / p.name, allow_pickle=True)
        w = cz["water_xyz"].astype(np.float64); n = len(w)
        if n == 0:
            continue
        c = z["site_xyz"].astype(np.float64) + z["center"].astype(np.float64); s = z["site_s"].astype(np.float64)
        if len(c) == 0:
            per[p.stem] = [0.0, 0.0]
            continue
        px = cz["prot_xyz"].astype(np.float64); el = np.array([str(e).strip().upper() for e in cz["prot_elem"]])
        keep = cKDTree(px[el != "H"]).query(c)[0] <= S139.SOLUTE_A
        per[p.stem] = [float(v) for v in S139.f1_sites(c[keep][np.argsort(-s[keep], kind="stable")], w, n)]
    v = np.array(list(per.values())) if per else np.zeros((0, 2))
    print(f"{a.site_dir}: {len(per)} structures, F1 {v[:, 0].mean() if len(v) else 0:.4f} / {v[:, 1].mean() if len(v) else 0:.4f}", file=sys.stderr)
    if len(per) < 0.97 * a.n:
        sys.exit(f"only {len(per)} of {a.n} structures: not written")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(site_dir=str(a.site_dir), n=len(per), per=per)))


def cmd_sa_pick(a):
    per = {}
    for p in sorted(Path(a.dir).glob(f"{a.prefix}[0-9][0-9].json")):
        per[p.stem[len(a.prefix):]] = {k: tuple(v) for k, v in json.load(open(p))["per"].items()}
    if not per:
        sys.exit(f"no {a.prefix}NN.json in {a.dir}")
    print(best_epoch(per))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generator"); g.add_argument("--name", required=True); g.add_argument("--split", default="val_x27_800"); g.add_argument("--results-dir", default=""); g.set_defaults(f=cmd_generator)
    s = sp.add_parser("sa-score"); s.add_argument("--site-dir", required=True); s.add_argument("--out", required=True); s.add_argument("--n", type=int, default=1024); s.set_defaults(f=cmd_sa_score)
    k = sp.add_parser("sa-pick"); k.add_argument("--dir", required=True); k.add_argument("--prefix", required=True); k.set_defaults(f=cmd_sa_pick)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
