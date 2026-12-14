#!/usr/bin/env python3
"""123_decode_ring.py — decode rules applied to the same candidate cloud of a generator; per-epoch scoring of a generator.

The generator places candidates on a ring of ~0.5-1 A around each water rather than on it. This script runs the generator
once per structure (model.predict: K draws, generator conf head) and decodes that one cloud with several rules:
  link        the trainer's validation decode (single-linkage 0.7 A, conf-weighted centroid, NMS 2.2 A; model/versions/dcc/decode.py)
  peak_mR     most confident remaining candidate -> conf-weighted mean of candidates within R -> site;
              remove candidates within 2.2 A of the site; repeat
  ms_bB       mean-shift: every candidate moves to the conf-weighted mean of the cloud within B (flat kernel, 15 iterations), so a
              ring contracts onto its centre; modes within 0.3 A are merged (site conf = max member conf), then NMS 2.2 A
Metrics per rule (all waters and B < 40 waters): parity F1 within 1.0 / 0.5 A (the N most confident sites, N = number of waters,
one-to-one Hungarian matching as scripts/64), and recall of all decoded sites within 0.5 / 1.0 A (cov).
Sites are not restricted to 5 A of the solute.
  python scripts/123_decode_ring.py --ckpt ckpts/gen/ep037.pt --name gen_e037 --split val_x27_800 --n 800 --rules peak_m1.5
  python scripts/123_decode_ring.py --compare A.json B.json      -> paired bootstrap per rule
  --rules R1[,...]   decode with these rules only (default: all); the result of a rule does not depend on the other rules.
-> work/results/decring_<name>_<split>.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); R = ROOT / "work/results"
RULES = ["link", "peak_m0.5", "peak_m0.7", "peak_m1.0", "peak_m1.2", "peak_m1.5", "peak_m2.0", "ms_b0.8", "ms_b1.0",
         "peaksum_m1.2", "peakecc_m1.2", "link@oracle", "peak_m1.2@oracle"]
# peaksum_mR : as peak_mR, but the site score is the SUM of conf of the candidates within R (cluster mass) instead of the seed's conf
# peakecc_mR : as peak_mR, site score = seed conf x (1 - 0.5 * resultant), resultant = |mean unit vector site->members| (0 = members
#              surround the site evenly, a full shell; 1 = all on one side, an arc)
# <rule>@oracle : conf replaced by exp(-d/0.35), d = true distance to the nearest water: the ceiling of a perfect confidence
EX = 2.2


def nms(S, s, ex=EX):
    if len(S) == 0: return S, s
    o = np.argsort(-s); t = cKDTree(S); dead = np.zeros(len(S), bool); keep = []
    for i in o:
        if dead[i]: continue
        keep.append(i); dead[t.query_ball_point(S[i], ex)] = True
    keep = np.array(keep); return S[keep], s[keep]


def link(X, c):
    from model.versions.dcc.decode import find_centroids_dcc
    S, s = find_centroids_dcc(torch.from_numpy(X).float(), torch.from_numpy(c).float(), cap=0.0, cluster_distance=0.7,
                             clash_distance=EX, max_keep=24000)
    return S.numpy().astype(np.float64), s.numpy().astype(np.float64)


def peak(X, c, rm, n_max, score="seed"):
    tree = cKDTree(X); alive = np.ones(len(X), bool); S, sc = [], []
    for i in np.argsort(-c):
        if not alive[i]: continue
        nb = np.array(tree.query_ball_point(X[i], rm)); w = c[nb]; s = (X[nb] * w[:, None]).sum(0) / max(w.sum(), 1e-12)
        if score == "sum":
            v = float(w.sum())
        elif score == "ecc":
            u = X[nb] - s; n = np.linalg.norm(u, axis=1); u = u[n > 1e-6] / n[n > 1e-6, None]
            res = float(np.linalg.norm(u.mean(0))) if len(u) >= 3 else 1.0
            v = c[i] * (1.0 - 0.5 * res)
        else:
            v = c[i]
        S.append(s); sc.append(v); alive[tree.query_ball_point(s, EX)] = False; alive[i] = False
        if len(S) >= n_max: break
    return np.array(S).reshape(-1, 3), np.array(sc)


def meanshift(X, c, bw, iters=15):
    tree = cKDTree(X); Y = X.copy(); n = len(X)
    for _ in range(iters):
        M = cKDTree(Y).sparse_distance_matrix(tree, bw, output_type="coo_matrix")
        W = csr_matrix((c[M.col], (M.row, M.col)), shape=(n, n))
        den = np.asarray(W.sum(1)).ravel(); ok = den > 0
        Yn = Y.copy(); Yn[ok] = (W @ X)[ok] / den[ok, None]
        if np.abs(Yn - Y).max() < 1e-3: Y = Yn; break
        Y = Yn
    # merge modes within 0.3 A (greedy by conf), site conf = max member conf
    o = np.argsort(-c); t = cKDTree(Y); used = np.zeros(n, bool); S, sc = [], []
    for i in o:
        if used[i]: continue
        nb = np.array(t.query_ball_point(Y[i], 0.3)); nb = nb[~used[nb]]; used[nb] = True
        S.append(Y[nb].mean(0)); sc.append(c[nb].max())
    return nms(np.array(S).reshape(-1, 3), np.array(sc))


def decode(rule, X, c, n_w, W=None):
    if rule.endswith("@oracle"):
        c = np.exp(-cKDTree(W).query(X)[0] / 0.35) if len(W) else np.zeros(len(X)); rule = rule[:-7]
    if rule == "link": return link(X, c)
    if rule.startswith("peaksum"): return peak(X, c, float(rule.split("_m")[1]), 6 * n_w + 50, score="sum")
    if rule.startswith("peakecc"): return peak(X, c, float(rule.split("_m")[1]), 6 * n_w + 50, score="ecc")
    if rule.startswith("peak"): return peak(X, c, float(rule.split("_m")[1]), 6 * n_w + 50)
    return meanshift(X, c, float(rule.split("_b")[1]))


def score(S, s, W):
    n = len(W); out = {}
    if n == 0: return None
    for r in (0.5, 1.0):
        out[f"cov@{r}"] = float((cKDTree(S).query(W)[0] <= r).mean()) if len(S) else 0.0
    top = S[np.argsort(-s)[:n]] if len(S) else S
    if len(top) == 0:
        out.update({"f1@1.0": 0.0, "f1@0.5": 0.0}); return out
    D = np.linalg.norm(top[:, None] - W[None], axis=-1); ri, ci = linear_sum_assignment(D); d = D[ri, ci]
    for r in (0.5, 1.0):
        tp = int((d <= r).sum()); out[f"f1@{r}"] = 2 * tp / (len(top) + n)      # parity F1 (= recall = precision when len(top)=n)
    out["n_sites"] = int(len(S)); return out


def run(a):
    from model import MaSIFWaterConfig, registry
    from model.common.dataset import WaterBindDataset, masif_collate
    from model.common.trainer import to_device
    from torch.utils.data import DataLoader
    rules = [r for r in a.rules.split(",") if r] if a.rules else RULES
    bad = [r for r in rules if r not in RULES]
    if bad: sys.exit(f"[123] unknown rule(s) {bad}; known: {RULES}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / a.ckpt if not Path(a.ckpt).is_absolute() else a.ckpt, map_location="cpu", weights_only=False)
    cfg_all = MaSIFWaterConfig.from_dict({**ck["cfg"], "water_bfac_max": 0.0, "water_edia_min": 0.0})
    model = registry.get(ck["version"]).build_model(MaSIFWaterConfig.from_dict(ck["cfg"])).to(dev)
    model.load_state_dict(ck["ema_state"]); model.eval()
    ds = WaterBindDataset(cfg_all, a.split); dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, collate_fn=masif_collate)
    print(f"[123] {a.name}: {a.ckpt} epoch {ck['epoch']} | {a.split} {min(a.n, len(ds))} structures | rules {rules}", flush=True)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for i, b in enumerate(dl):
            if i >= a.n: break
            torch.manual_seed(i); np.random.seed(i)
            pr = model.predict(to_device(b, dev))
            X = pr["all_preds"].float().cpu().numpy().astype(np.float64); c = pr["all_conf"].float().cpu().numpy().astype(np.float64)
            W_all = b["water_xyz"].float().numpy().reshape(-1, 3).astype(np.float64)
            from model import PROJECT_ROOT; cl = np.load(Path(PROJECT_ROOT) / cfg_all.data_root / cfg_all.clean_dirname / f"{ds.pdb_ids[i]}.npz")
            bf = cl["water_bfac"] if "water_bfac" in cl.files else None
            row = {"pid": ds.pdb_ids[i], "n_cloud": int(len(X)), "n_w": int(len(W_all))}
            for rule in rules:
                S, s = decode(rule, X, c, len(W_all), W_all)
                row[rule] = {"all": score(S, s, W_all)}
                if bf is not None and len(bf) == len(W_all):
                    Wb = W_all[np.asarray(bf) < 40.0]
                    if len(Wb): row[rule]["b40"] = score(S, s, Wb)
            rows.append(row)
            if (i + 1) % 25 == 0: print(f"  {i + 1} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    out = dict(name=a.name, ckpt=a.ckpt, split=a.split, epoch=ck["epoch"], n=len(rows), rows=rows, summary={})
    for rule in rules:
        for t in ("all", "b40"):
            vals = [r[rule][t] for r in rows if t in r[rule] and r[rule][t]]
            if not vals: continue
            out["summary"][f"{rule}|{t}"] = {k: float(np.mean([v[k] for v in vals])) for k in ("f1@1.0", "f1@0.5", "cov@1.0", "cov@0.5")}
    print(f"[123] {a.name}: mean over {len(rows)} structures", flush=True)
    for k, v in out["summary"].items():
        print(f"  {k:18s} " + "  ".join(f"{m} {x:.3f}" for m, x in v.items()), flush=True)
    R.mkdir(parents=True, exist_ok=True); json.dump(out, open(R / f"decring_{a.name}_{a.split}.json", "w"))


def compare(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb)); rng = np.random.default_rng(0)
    ra, rb = {r["pid"]: r for r in A["rows"]}, {r["pid"]: r for r in B["rows"]}; ids = sorted(set(ra) & set(rb))
    print(f"[123] {A['name']} - {B['name']} on {len(ids)} common structures (paired bootstrap, 2000 resamples)")
    rules = [r for r in RULES if ids and r in ra[ids[0]] and r in rb[ids[0]]]            # a file written with --rules holds a subset
    if not (ids and "link" in rb[ids[0]]):      # B has no link decode: each rule against the same rule, with its interval
        for t in ("all", "b40"):
            for m in ("f1@1.0", "f1@0.5"):
                for rule in rules:
                    x = np.array([(ra[p][rule][t][m], rb[p][rule][t][m]) for p in ids if ra[p][rule].get(t) and rb[p][rule].get(t)]); d = x[:, 0] - x[:, 1]
                    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                    print(f"  {t:3s} {m}  A:{rule:10s} {x[:, 0].mean():.3f}  vs B:{rule} {x[:, 1].mean():.3f}  diff {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}]")
        return
    for t in ("all", "b40"):
        for m in ("f1@1.0", "f1@0.5"):
            ref = np.array([rb[p]["link"][t][m] for p in ids if t in rb[p]["link"]])
            for rule in rules:
                xs = [(ra[p][rule][t][m], rb[p]["link"][t][m], rb[p][rule][t][m]) for p in ids if t in ra[p][rule] and t in rb[p]["link"]]
                x = np.array(xs); d = x[:, 0] - x[:, 1]; dd = x[:, 0] - x[:, 2]
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                print(f"  {t:3s} {m}  A:{rule:10s} {x[:, 0].mean():.3f}  vs B:link {x[:, 1].mean():.3f}  diff {d.mean():+.4f} "
                      f"[{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}]  | vs B:{rule} {x[:, 2].mean():.3f} ({dd.mean():+.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--name"); ap.add_argument("--split", default="val_lig"); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--rules", default="", help="comma-separated subset of the decode rules (default: all), e.g. peak_m1.5")
    a = ap.parse_args()
    compare(*a.compare) if a.compare else run(a)
