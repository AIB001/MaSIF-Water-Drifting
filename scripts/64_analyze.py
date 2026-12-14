#!/usr/bin/env python3
"""64_analyze.py — CPU-only analysis of dumped candidate clouds (scripts/65 --phase dump).

  --phase match : per protein, decode at a tau grid, Hungarian-match to ALL true waters and store
                  per-prediction (conf, matched distance, matched water index, pocket flag, order)
                  and per-water attributes (B, burial, polar contacts, pocket flag, local protein B).
                  -> $MW_ANALYSIS_DIR/<name>.pkl
  --phase stats : macro-averaged precision / coverage / MAD with protein-level bootstrap CIs
                  -> work/results/<name>_summary.json
  --phase both  : match, then stats
"""
from __future__ import annotations
import argparse, collections, json, os, pickle, sys
from pathlib import Path
import numpy as np
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
CLEAN = PROJECT_ROOT / "data/masif_water/clean_npz"
TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
ADIR = Path(os.environ.get("MW_ANALYSIS_DIR", os.path.join(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work")), "analysis")))
DEC = dict(cluster=0.7, clash=2.2, region=0.0, centroid=True)     # decode radii; region>0: sites within region A of the solute; centroid False: best member

# real-ligand atom selection (residue names of standard residues, buffers / ions, modified residues)
STD = {'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE','LEU','LYS','MET','PHE',
       'PRO','SER','THR','TRP','TYR','VAL','SEC','PYL'}
BUF = {'HOH','WAT','DOD','GOL','EDO','PEG','PG4','PG0','PGE','1PE','2PE','P6G','PG6','DMS','MPD','MRD',
       'FMT','ACT','ACY','EPE','TRS','BME','DTT','BTB','MES','IMD','CIT','FLC','TLA','MLA','SIN','SO4',
       'PO4','PI','NO3','CO3','BCT','IOD','BR','CL','NA','K','MG','CA','ZN','MN','FE','FE2','NI','CO',
       'CU','CD','HG','SR','BA','CS','RB','LI','NH4','OH','OXY','URE','UNL','UNX','UNK','ACE','NH2',
       'EOH','IPA','TAR','BU3','1PG','12P','15P','XPE','7PE','OLC','OLA','MYR','PLM','STE'}
MODAA = {'MSE','SEP','TPO','PTR','MLY','M3L','HYP','PCA','CSO','CSD','KCX','LLP','CME','OCS','CGU',
         'CAS','CSX','SNC','ALY','NLE','ABA','AYA','FME','DAL','DLE','DTR','DVA','DSN','HIC','FTR',
         'MED','MLZ','M2L','SCY','CSS','SMC','CAF','OMT','TYS','PHD','DDE','NEP','MEN','SAC'}


def ligand_atoms(z):
    import numpy as np
    het = z['prot_is_het'].astype(bool); rn = z['prot_resname']; rnum = z['prot_resnum']
    ch = z['prot_chain']; xyz = z['prot_xyz']
    std_res = collections.defaultdict(set)
    for i in range(len(rn)):
        if str(rn[i]).strip() in STD:
            std_res[str(ch[i])].add(int(rnum[i]))
    grp = collections.defaultdict(list)
    for i in np.where(het)[0]:
        grp[(str(ch[i]), int(rnum[i]), str(rn[i]).strip())].append(xyz[i])
    out = []
    for (c, r, name), v in grp.items():
        if name in BUF or name in MODAA or name in STD or len(v) < 8:
            continue
        if (r - 1 in std_res[c]) and (r + 1 in std_res[c]):   # embedded modified AA -> protein
            continue
        out.extend(v)
    return np.asarray(out, np.float64) if out else np.zeros((0, 3))



def decode(xyz, conf, cap, cluster=0.7, clash=2.2, max_keep=24000, centroid=True):
    """numpy port of model/versions/dcc/decode.py:find_centroids_dcc (+ returns member index of the
    max-confidence candidate of every kept cluster)."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.where(conf >= cap)[0]
    if idx.size == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    if idx.size > max_keep:
        idx = idx[np.argsort(-conf[idx])[:max_keep]]
    xs = xyz[idx].astype(np.float64); ps = conf[idx].astype(np.float64); n = len(idx)
    if n == 1:
        labels = np.zeros(1, int); ncomp = 1
    else:
        pairs = cKDTree(xs).query_pairs(r=cluster, output_type="ndarray")
        if pairs.shape[0] == 0:
            labels = np.arange(n); ncomp = n
        else:
            adj = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            ncomp, labels = connected_components(adj, directed=False)
    wsum = np.maximum(np.bincount(labels, ps, ncomp), 1e-8)
    cents = np.stack([np.bincount(labels, ps * xs[:, k], ncomp) / wsum for k in range(3)], 1)
    order = np.lexsort((-ps, labels))
    first = order[np.searchsorted(labels[order], np.arange(ncomp))]
    confs = ps[first]; top = idx[first]
    if not centroid:                                   # control: position of the most confident member instead of the weighted centroid
        cents = xs[first]
    tree = cKDTree(cents); sup = np.zeros(ncomp, bool); taken = []
    for i in np.argsort(-confs):
        if sup[i]: continue
        taken.append(i)
        for j in tree.query_ball_point(cents[i], clash):
            if j != i: sup[j] = True
    taken = np.asarray(taken, int)
    return cents[taken], confs[taken], top[taken]


def decode_peak(xyz, conf, cap, rmean=1.0, clash=2.2, max_keep=24000):
    """Decode without linkage: repeatedly take the most confident
    remaining candidate, place the site at the confidence-weighted mean of the candidates within rmean of it, and remove every
    candidate within clash of the site. Single-linkage clusters can chain through the clouds of neighbouring waters; this cannot.
    Returns sites, their confidence (that of the seed candidate) and the index of the seed candidate."""
    from scipy.spatial import cKDTree
    idx = np.where(conf >= cap)[0]
    if idx.size == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    if idx.size > max_keep:
        idx = idx[np.argsort(-conf[idx])[:max_keep]]
    xs = xyz[idx].astype(np.float64); ps = conf[idx].astype(np.float64); tree = cKDTree(xs); alive = np.ones(len(xs), bool); S, sc, top = [], [], []
    for i in np.argsort(-ps):
        if not alive[i]: continue
        nb = np.asarray(tree.query_ball_point(xs[i], rmean)); w = ps[nb]; site = (xs[nb] * w[:, None]).sum(0) / w.sum()
        S.append(site); sc.append(ps[i]); top.append(idx[i]); alive[tree.query_ball_point(site, clash)] = False; alive[i] = False
    return np.asarray(S).reshape(-1, 3), np.asarray(sc), np.asarray(top, int)


def match(pred, true, cap=2.0):
    """Hungarian (standard convention). returns matched distance and water index per prediction."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    md = np.full(len(pred), np.inf); wi = np.full(len(pred), -1)
    if len(pred) == 0 or len(true) == 0:
        return md, wi
    # restrict to predictions with any water within cap (others can never be matched within cap)
    near = cKDTree(true).query(pred, k=1)[0] <= cap
    pi = np.where(near)[0]
    if pi.size == 0:
        return md, wi
    d = np.linalg.norm(pred[pi][:, None] - true[None], axis=-1)
    r, c = linear_sum_assignment(np.where(d <= cap, d, 1e6 + d))
    ok = d[r, c] <= cap
    md[pi[r[ok]]] = d[r, c][ok]; wi[pi[r[ok]]] = c[ok]
    return md, wi


def one(job):
    name, f = job[:2]
    if len(job) > 2: DEC.update(job[2])
    try:
        from scipy.spatial import cKDTree
        pid = f.stem
        z = np.load(f); cz = np.load(CLEAN / f"{pid}.npz", allow_pickle=True)
        true = z["water_xyz"].astype(np.float64); bf = cz["water_bfac"].astype(np.float32)
        if len(true) == 0 or len(bf) != len(true):
            return None
        _te = os.environ.get("MW_TRUTH_EDIA", "")
        if _te:   # density-supported truth: waters with EDIAm below the threshold become don't-care at every B cut-off
            if "water_edia" not in cz.files: return None              # (their B is set above every cut-off; entries without EDIA are skipped)
            ed = cz["water_edia"].astype(np.float32)
            if len(ed) != len(bf): return None
            bf = np.where(np.isfinite(ed) & (ed >= float(_te)), bf, np.float32(1e4))
        px = cz["prot_xyz"].astype(np.float64); el = np.array([str(e).strip().upper() for e in cz["prot_elem"]])
        het = cz["prot_is_het"].astype(bool); pb = cz["prot_bfac"].astype(np.float32)
        heavy = el != "H"; px, el, het, pb = px[heavy], el[heavy], het[heavy], pb[heavy]
        lig = ligand_atoms(cz)
        pt = cKDTree(px)
        burial = np.array([len(a) for a in pt.query_ball_point(true, 8.0)])
        polar = cKDTree(px[np.isin(el, ["N", "O"])]) if np.isin(el, ["N", "O"]).any() else None
        npol = np.array([len(a) for a in polar.query_ball_point(true, 3.5)]) if polar else np.zeros(len(true), int)
        wt = cKDTree(true)
        nwat = np.array([len(a) - 1 for a in wt.query_ball_point(true, 3.5)])
        locb = np.array([pb[a].mean() if len(a) else np.nan for a in pt.query_ball_point(true, 5.0)])
        dlig = cKDTree(lig).query(true)[0] if len(lig) else np.full(len(true), np.inf)
        prot_med = float(np.median(pb[~het])) if (~het).sum() > 10 else float(np.median(pb))
        rec = dict(pid=pid, n_true=len(true), bfac=bf, burial=burial, npol=npol, nwat=nwat, locb=locb,
                   dlig=dlig.astype(np.float32), bmed=prot_med, n_lig=len(lig), n_res_atoms=int((~het).sum()), tau={})
        P = z["preds"].astype(np.float64); C = z["conf"].astype(np.float64)
        O = z["order"] if "order" in z.files else None
        pre = sorted(k for k in z.files if k.startswith("cents_"))
        taus = [float(k.split("_")[1]) for k in pre] if pre else TAUS
        rec["taus"] = taus
        ltree = cKDTree(lig) if len(lig) else None
        for t in taus:
            if pre:
                c = z[f"cents_{t:.2f}"].astype(np.float64).reshape(-1, 3); s = z[f"cconf_{t:.2f}"].astype(np.float64).reshape(-1); top = None
            else:
                if DEC.get("kind", "link") == "peak": c, s, top = decode_peak(P, C, t, rmean=DEC.get("rmean", 1.0), clash=DEC["clash"])
                else: c, s, top = decode(P, C, t, cluster=DEC["cluster"], clash=DEC["clash"], centroid=DEC.get("centroid", True))
            if DEC.get("region", 0) > 0 and len(c):                  # same solute rule for every decode
                keep = pt.query(c)[0] <= DEC["region"]; c, s = c[keep], s[keep]; top = top[keep] if top is not None else None
            md, wi = match(c, true)
            dn = wt.query(c)[0].astype(np.float32) if len(c) else np.zeros(0, np.float32)
            r = dict(conf=s.astype(np.float32), md=md.astype(np.float32), wi=wi.astype(np.int32), dn=dn,
                     plig=(ltree.query(c)[0].astype(np.float32) if (ltree is not None and len(c)) else np.full(len(c), np.inf, np.float32)))
            if O is not None and top is not None:
                r["order"] = O[top].astype(np.float32)
            # B-blind geometric descriptors at the predicted site (baselines for the order head)
            if len(c):
                r["burial"] = np.array([len(a) for a in pt.query_ball_point(c, 8.0)], np.int32)
                r["npol"] = np.array([len(a) for a in polar.query_ball_point(c, 3.5)], np.int32) if polar else np.zeros(len(c), np.int32)
                r["locb"] = np.array([pb[a].mean() if len(a) else np.nan for a in pt.query_ball_point(c, 5.0)], np.float32)
            else:
                r["burial"] = np.zeros(0, np.int32); r["npol"] = np.zeros(0, np.int32); r["locb"] = np.zeros(0, np.float32)
            rec["tau"][t] = r
            if t == taus[0] and len(c):                              # parity: the N most confident sites at the lowest threshold
                tp_ = true if not _te else true[bf < 1e4]               # density-supported truth: parity against those waters only
                o = np.argsort(-s)[: len(tp_)]; mdp, _ = match(c[o], tp_)
                rec["parity"] = dict(npred=int(len(o)), h10=int((mdp <= 1.0).sum()), h05=int((mdp <= 0.5).sum()), n_true=int(len(tp_)))
        return rec
    except Exception as e:  # noqa
        return ("ERR", f.stem, repr(e))


def phase_match(args):
    from multiprocessing import Pool
    files = sorted(Path(args.dump).glob("*.npz"))
    if args.ids:
        keep = {l.strip() for l in open(args.ids) if l.strip()}
        files = [f for f in files if f.stem in keep]
    with Pool(args.workers) as p:
        out = p.map(one, [(args.name, f, dict(DEC)) for f in files], chunksize=4)
    errs = [o for o in out if isinstance(o, tuple)]
    recs = [o for o in out if isinstance(o, dict)]
    ADIR.mkdir(parents=True, exist_ok=True)
    pickle.dump(recs, open(ADIR / f"{args.name}.pkl", "wb"))
    print(f"[match] {args.name}: {len(recs)} proteins, {len(errs)} errors {errs[:3]}")


def prf(rec, t, bcut, cut, sel_true=None, sel_pred=None):
    """'fair' convention on precomputed matches. sel_true/sel_pred restrict to a region."""
    r = rec["tau"][t]; bf = rec["bfac"]
    low = bf < bcut
    if sel_true is not None: low = low & sel_true
    n_low = int(low.sum())
    md, wi = r["md"], r["wi"]
    pm = np.ones(len(md), bool) if sel_pred is None else sel_pred(r)
    within = (md <= cut) & (wi >= 0)
    tgt_low = np.zeros(len(md), bool); tgt_low[within] = low[wi[within]]
    tgt_any = np.zeros(len(md), bool)
    if sel_true is not None:
        tgt_any[within] = sel_true[wi[within]]
    tp = within & tgt_low
    if sel_true is None:
        dc = within & ~tgt_low; npred = int(pm.sum())
    else:  # regional: predictions in region; a match to a high-B water in region is don't-care
        dc = within & tgt_any & ~tgt_low; npred = int((pm | tp).sum())
    ntp = int(tp.sum())
    prec = ntp / max(npred - int((dc & (pm | tp)).sum()), 1) if npred else np.nan
    cov = ntp / n_low if n_low else np.nan
    mad = float(md[tp].mean()) if ntp else np.nan
    return prec, cov, mad, n_low, npred


def boot(x, n=1000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def phase_stats(args):
    recs = pickle.load(open(ADIR / f"{args.name}.pkl", "rb"))
    out = {"name": args.name, "n": len(recs), "frontier": {}}
    TA = recs[0].get("taus", TAUS)
    for cut in (0.5, 1.0):   # precision: prediction within r of ANY crystal water
        rows = []
        for t in TA:
            pa = [float((r["tau"][t]["dn"] <= cut).mean()) if len(r["tau"][t]["dn"]) else np.nan for r in recs]
            cv = [prf(r, t, 999, cut)[1] for r in recs]
            rows.append(dict(tau=t, prec=boot(pa), cov=boot(cv)))
        out["frontier"][f"any_c{cut}"] = rows
    for bcut in (999, 40, 30):
        for cut in (0.5, 1.0):
            rows = []
            for t in TA:
                v = np.array([prf(r, t, bcut, cut)[:3] for r in recs], float)
                npred = np.mean([len(r["tau"][t]["md"]) / max(r["n_true"], 1) for r in recs])
                rows.append(dict(tau=t, prec=boot(v[:, 0]), cov=boot(v[:, 1]), mad=boot(v[:, 2]), ratio=float(npred)))
            out["frontier"][f"B{bcut}_c{cut}"] = rows
    (PROJECT_ROOT / "work/results").mkdir(parents=True, exist_ok=True); json.dump(out, open(PROJECT_ROOT / "work/results" / f"{args.name}_summary.json", "w"), indent=1)
    for key in ("B999_c1.0", "B40_c1.0", "B40_c0.5", "B30_c0.5"):
        print(f"== {args.name} {key}  (n={len(recs)})")
        for row in out["frontier"][key]:
            print(f"  tau {row['tau']:.2f}  prec {row['prec'][0]:.3f} [{row['prec'][1]:.3f},{row['prec'][2]:.3f}]  cov {row['cov'][0]:.3f}  MAD {row['mad'][0]:.3f}  pred/true {row['ratio']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["match", "stats", "both"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--dump", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cluster", type=float, default=0.7)
    ap.add_argument("--clash", type=float, default=2.2)
    ap.add_argument("--region", type=float, default=0.0)
    ap.add_argument("--no-centroid", action="store_true")
    ap.add_argument("--decode", default="link", choices=["link", "peak"], help="link = reported rule (single linkage + centroid); peak = peak picking without linkage")
    ap.add_argument("--peak-mean", type=float, default=1.0, help="peak decode: radius of the confidence-weighted mean around the seed candidate")
    args = ap.parse_args()
    DEC.update(cluster=args.cluster, clash=args.clash, region=args.region, centroid=not args.no_centroid, kind=args.decode, rmean=args.peak_mean)
    if args.phase in ("match", "both"): phase_match(args)
    if args.phase in ("stats", "both"): phase_stats(args)


if __name__ == "__main__":
    main()
