#!/usr/bin/env python3
"""139_site_ranker.py — site-level models applied after the point-wise ranker: site caches, offset and rank models, evaluation.

Sites come from peak decode (scripts/64 decode_peak, lowest cap, R 1.5) of the sa ranker scores (scripts/110). One token per
site = pooled sa node embedding of its candidates + scalars of the point group (score, point counts, spread, atoms and sites
around). L blocks; in each, a site reads its Ka nearest protein atoms (generator atom embedding + distance) and its Ks nearest
sites (their tokens + distance). Two heads:
  rank    r = g * (site score z-scored in the structure) + head(token); the head starts at zero, so the initial order is sa's.
          Loss: pairwise softplus between sites within POS_A of a crystal water and sites farther than NEG_A, + 0.5 BCE.
  offset  delta = sum_j a_j u_j: invariant scalar weights on the unit vectors to the nearest atoms and on three point-group
          vectors (centroid, score-weighted centroid within 0.8 A, top candidate), so it rotates with the structure; starts at
          zero. Loss: Huber(delta - (nearest water - site)) on the sites within POS_A. |delta| <= 1 A.
The offset model is trained with --rank-w 0, the rank model with --off-w 0; --offset-tag T makes the rank model read the sites
moved by offset model T.

phases
  sites   site caches. --split train: from the cloud / surface / atom / water caches of scripts/65 and 110; other splits:
          through the generator, as scripts/110 --phase dump
  train   train on one or more site-cache directories (comma-separated --site-dir); --val-ids or a hashed --val-frac is monitored;
          --select keeps the best monitored epoch (best.pt, last epoch in last.pt); --ids-train restricts to an id list.
          --atoms-only: a net that reads only the protein atoms around a position, so it can also be trained on points scattered
          around the true waters (--scatter, --scatter-r) and applied repeatedly (--steps)
  eval    parity F1 of sa order / new order / new order + offset / sa order + offset on --site-dir (and --ids subsets);
          writes the decoded sites as preds / conf under PRED and the per-structure F1 to --out-json
  tree    gradient-boosting ranker on the site scalars + neighbour-site scores (tree.pkl), read by eval --tree
"""
from __future__ import annotations
import argparse, importlib, json, os, sys, time, zlib
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
S110 = importlib.import_module("110_atom_readout_ranker"); P92 = S110.P92
s64 = importlib.import_module("64_analyze")
PRED = Path(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work"))) / "preds"
GROUP_R = 1.2; POS_A = 1.0; NEG_A = 1.5; SOLUTE_A = 5.0; N_SC = 26; N_GEO = 6


# ---------------------------------------------------------------- sites of one structure (numpy)
def site_tokens(X, conf, h, A, apol, tau, rmean=1.5, clash=2.2, max_sites=1500, copies=1, max_keep=24000):
    """decode the sites as the analysis does (decode_peak at the lowest cap, 5 A solute rule) and describe each one.
    X [M,3] candidates, conf [M] sa score, h [M,HB] sa node embedding, A [Na,3] heavy atoms, apol [Na] polar.
    copies: X is that many independent clouds pooled (--copies); the point counts are divided by it, so the scalars keep the scale
    of a single cloud.
    max_keep: decode_peak keeps at most this many candidates above the cap (the most confident ones); 0 = no limit.
    phase_sites passes 24000 for one cloud and 0 for pooled clouds unless --max-keep is given.
    -> dict: site_xyz [S,3], site_s [S], sc [S,N_SC] scalars, hp [S,2 HB] pooled embedding, V [S,3,3] group vectors."""
    import numpy as np
    from scipy.spatial import cKDTree
    c, s, _ = s64.decode_peak(X.astype(np.float64), conf.astype(np.float64), tau, rmean=rmean, clash=clash, max_keep=int(max_keep) if max_keep else len(X) + 1)
    at = cKDTree(A)
    if len(c): keep = at.query(c)[0] <= SOLUTE_A; c, s = c[keep], s[keep]
    o = np.argsort(-s, kind="stable")[:max_sites]; c, s = c[o], s[o]; S = len(c); HB = h.shape[1]
    out = dict(site_xyz=c.astype(np.float32), site_s=s.astype(np.float32), sc=np.zeros((S, N_SC), np.float32), hp=np.zeros((S, 2 * HB), np.float16), V=np.zeros((S, 3, 3), np.float32))
    if S == 0: return out
    xt = cKDTree(X); cnt = [xt.query_ball_point(c, r, return_length=True).astype(np.float64) / copies for r in (0.5, 0.8, 1.2, 2.0)]
    pt = cKDTree(A[apol]) if apol.any() else at; st = cKDTree(c)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9); sc = out["sc"]
    sc[:, 0] = s; sc[:, 1] = z(s); sc[:, 2] = np.arange(S) / S
    for k in range(4): sc[:, 3 + k] = np.log1p(cnt[k])
    sc[:, 7] = z(cnt[2])
    for j, mem in enumerate(xt.query_ball_point(c, GROUP_R)):
        mem = np.asarray(mem if mem else [xt.query(c[j])[1]]); v = X[mem] - c[j]; r = np.linalg.norm(v, axis=1); w = conf[mem] + 1e-9; m8 = r <= 0.8
        sc[j, 8:14] = [w.mean(), w.max(), w.std(), r.mean(), r.std(), np.linalg.norm((v / np.maximum(r[:, None], 1e-6)).mean(0))]
        out["V"][j, 0] = v.mean(0); out["V"][j, 1] = (v[m8] * w[m8, None]).sum(0) / w[m8].sum() if m8.any() else v.mean(0); out["V"][j, 2] = v[np.argmax(w)]
        out["hp"][j, :HB] = (h[mem] * w[:, None]).sum(0) / w.sum(); out["hp"][j, HB:] = h[mem].max(0)
    sc[:, 14] = at.query(c)[0]; sc[:, 15] = pt.query(c)[0]
    for k, r in enumerate((4.0, 6.0, 8.0, 10.0)): sc[:, 16 + k] = np.log1p(at.query_ball_point(c, r, return_length=True))
    for k, r in enumerate((3.2, 5.0, 8.0)): sc[:, 20 + k] = np.log1p(st.query_ball_point(c, r, return_length=True) - 1)
    sc[:, 23:26] = np.linalg.norm(out["V"], axis=2)
    return out


def save_sites(path, tok, A, ha, af, apol, W, wb, center, meta=None):
    """meta (optional): [copies, max_keep] of the decode, stored as key `meta` (0 = no limit)"""
    import numpy as np
    extra = {} if meta is None else {"meta": np.asarray(meta, np.int64)}
    np.savez_compressed(path, **tok, atom_xyz=A.astype(np.float32), ha=ha.astype(np.float16), af=af.astype(np.float16), apol=apol.astype(bool),
                        water_xyz=W.astype(np.float32), water_b=wb.astype(np.float32), center=np.asarray(center, np.float32).reshape(3), **extra)


def load_sa(a, cfg, dev):
    """the stage-1 ranker (a scripts/110 'sa' checkpoint without shell features or water context)"""
    import torch
    ck = torch.load(a.sa_ckpt, map_location="cpu", weights_only=False); ar = ck["args"]
    if ar.get("shell_feats") or ar.get("water_ctx"): raise SystemExit("139: the stage-1 checkpoint must be a plain sa arm")
    arm = S110.Arm(ar["arm"], ar["K"], ar["K_atom"], ck["d_h"], ck["d_f"], dev); rk = S110.make_ranker(cfg, arm.dim, dev, int(ar.get("rk_layers", 0) or 0))
    arm.load(ck["readout"]); rk.load_state_dict(ck["ranker"]); return arm.eval(), rk.eval()


def phase_sites(a, dev):
    import numpy as np, torch
    m, cfg, R = P92.load(dev); arm, rk = load_sa(a, cfg, dev); OUT = Path(a.site_dir); OUT.mkdir(parents=True, exist_ok=True)
    sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time(); n = 0; tau = float(s64.TAUS[0]); npf = lambda v: v.float().cpu().numpy()
    T = lambda arr: torch.tensor(np.asarray(arr), device=dev, dtype=torch.float32)
    mk = int(a.max_keep) if a.max_keep >= 0 else (24000 if a.copies == 1 else 0)      # candidates kept by the peak decode; 0 = no limit
    if a.split != "train": print(f"[139 sites] {a.split} shard {a.shard}: copies {a.copies}, decode keeps {'all candidates above the cap' if mk == 0 else f'at most {mk} candidates'}", flush=True)
    with torch.no_grad():
        if a.split == "train":                              # from the cloud caches of the rank stage (the frame of the cache)
            WAT = Path(a.water_dir); ATOM = Path(a.atom_dir)
            paths = [p for p in sorted(Path(a.cache_dir).glob("*.npz")) if (P92.SURF / p.name).exists() and (ATOM / p.name).exists() and (WAT / p.name).exists()]
            for i, p in enumerate(paths):
                if i % sn != sk or (OUT / p.name).exists(): continue
                z = np.load(p); s = np.load(P92.SURF / p.name); q = np.load(ATOM / p.name); wz = np.load(WAT / p.name)
                X = T(z["xyz"]); A = T(s["atom_xyz"])
                if q["ha"].shape[0] != A.shape[0]: continue
                apol = torch.tensor(s["atom_pol"], device=dev, dtype=torch.bool)
                ex = arm(X, T(s["surf"]), T(s["normal"]), T(s["hv"]), T(s["raw6"]), A, apol, T(q["ha"]), T(q["af"]))
                bl, rl, h = S110.ranker_forward(rk, torch.cat([T(z["feats"]), ex], 1), X, T(z["nrm"]), with_h=True); conf = torch.nan_to_num(rk.score(bl, rl), nan=0.0)
                tok = site_tokens(npf(X), npf(conf), npf(h), npf(A), s["atom_pol"].astype(bool), tau, max_sites=a.max_sites)
                save_sites(OUT / p.name, tok, npf(A), q["ha"], q["af"], s["atom_pol"], wz["xyz"], wz["b"], np.zeros(3)); n += 1
                if n % 100 == 0: print(f"  [139 sites train {a.shard}] {n} ({time.time() - t0:.0f}s), last {p.stem}: {len(tok['site_s'])} sites", flush=True)
        else:                                               # through the generator, as scripts/110 phase_dump
            from model.common.dataset import WaterBindDataset
            ds = WaterBindDataset(cfg, split=a.split)
            for i in range(len(ds)):
                pid = ds.pdb_ids[i]
                if i % sn != sk or (OUT / f"{pid}.npz").exists(): continue
                it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
                center, cb = m._center_batch(b); cond, _ = m._encode_cond(cb)
                af = cb.get("atom_feat"); apol = ((af[:, 1] > 0.5) | (af[:, 2] > 0.5)); r6 = torch.tensor(P92.raw6_of(pid), device=dev); XS, CS, HS = [], [], []
                for _ in range(a.copies):                   # independent clouds of the same structure, pooled before decoding
                    X0 = m._emit(cond, cb, max_q=int(cfg.dcc_n_samples))
                    if X0.shape[0] == 0: break
                    ro_ = m._rollout(X0, cond); Xall = ro_[0]; feats, nrm = m.ranker_features(Xall, ro_[1], ro_[2], cond)
                    ex = arm(Xall.float(), cond["surface_xyz"].float(), cond["surface_normal"].float(), cond["h_v"].float(), r6, cond["atom_xyz"].float(), apol, cond["h_atom"].float(), af.float())
                    bl, rl, h = S110.ranker_forward(rk, torch.cat([feats, ex], 1), Xall, nrm, with_h=True)
                    XS.append(npf(Xall)); CS.append(npf(torch.nan_to_num(rk.score(bl, rl), nan=0.0))); HS.append(npf(h))
                if len(XS) < a.copies: continue
                tok = site_tokens(np.concatenate(XS), np.concatenate(CS), np.concatenate(HS), npf(cond["atom_xyz"]), apol.cpu().numpy(), tau, max_sites=a.max_sites, copies=a.copies, max_keep=mk)
                W = npf(cb["water_xyz"]); wb = np.asarray(R.bfac_of(pid)[0], dtype=np.float32)
                if wb.shape[0] != W.shape[0]: wb = np.full(W.shape[0], np.nan, np.float32)
                save_sites(OUT / f"{pid}.npz", tok, npf(cond["atom_xyz"]), npf(cond["h_atom"]), npf(af), apol.cpu().numpy(), W, wb, npf(center).reshape(-1)[:3], meta=[a.copies, mk]); n += 1
                del cond, cb, b, it
                if torch.cuda.is_available(): torch.cuda.empty_cache()      # release cached memory of a large structure for other shards
                if n % 50 == 0: print(f"  [139 sites {a.split} {a.shard}] {n} ({time.time() - t0:.0f}s), last {pid}: {len(tok['site_s'])} sites", flush=True)
    print(f"[139 sites] {a.split} shard {a.shard} DONE {n} ({time.time() - t0:.0f}s) -> {OUT}", flush=True)


# ---------------------------------------------------------------- the site model
def build_site_net(d_hp, d_ha, d_af, dev, D=128, L=3, Ka=32, Ks=16, drop=0.0, no_emb=False, atoms_only=False):
    import torch, torch.nn as nn

    def rbf(d, lo, hi, n=16):
        cen = torch.linspace(lo, hi, n, device=d.device); return torch.exp(-((d[..., None] - cen) ** 2) / (2 * ((hi - lo) / n) ** 2))

    class Read(nn.Module):
        """a site token q [S,D] reads K neighbours (tokens k [S,K,D] at distances d [S,K]) through 4 attention heads"""
        def __init__(s, lo, hi):
            super().__init__(); s.lo, s.hi = lo, hi; s.e = nn.Linear(16, D)
            s.m = nn.Sequential(nn.Linear(3 * D, D), nn.SiLU(), nn.Linear(D, D)); s.a = nn.Linear(D, 4)
            s.o = nn.Sequential(nn.Linear(4 * D, D), nn.SiLU(), nn.Linear(D, D)); s.n = nn.LayerNorm(D)

        def forward(s, q, k, d):
            z = s.m(torch.cat([q[:, None].expand(-1, k.shape[1], -1), k, s.e(rbf(d, s.lo, s.hi))], -1)); w = torch.softmax(s.a(z), dim=1)
            return s.n(q + s.o(torch.einsum("skh,skc->shc", w, z).reshape(q.shape[0], -1))), z

    class SiteNet(nn.Module):
        def __init__(s):
            super().__init__(); s.Ka, s.Ks, s.no_emb, s.atoms_only = Ka, Ks, no_emb, atoms_only; s.dp = nn.Dropout(drop)
            s.inp = nn.Sequential(nn.Linear(N_GEO if atoms_only else N_SC + d_hp, D), nn.SiLU(), nn.Linear(D, D), nn.LayerNorm(D)); s.atom = nn.Sequential(nn.Linear(d_ha + d_af, D), nn.SiLU(), nn.Linear(D, D))
            s.ra = nn.ModuleList([Read(1.5, 10.0) for _ in range(L)]); zero = []
            if not atoms_only:
                s.rs = nn.ModuleList([Read(1.5, 9.0) for _ in range(L)])
                s.rank = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 1)); s.gate = nn.Parameter(torch.ones(1)); zero.append(s.rank[-1])
            s.oa = nn.Linear(D, 1); zero.append(s.oa)
            if not atoms_only: s.og = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 3)); zero.append(s.og[-1])
            for lin in zero: nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)                             # start: sa's order, no move

        def forward(s, sc, hp, V, S, A, ha, af):
            """sc [S,N_SC], hp [S,d_hp], V [S,3,3], S [S,3] sites, A [Na,3], ha, af atom embeddings -> rank logit [S], offset [S,3].
            atoms_only: sc / hp / V are not read (the rank logit is sc[:, 1] unchanged), so S may be any positions."""
            DA = torch.cdist(S, A); ka = min(s.Ka, A.shape[0]); da, ia = DA.topk(ka, largest=False)
            if s.atoms_only:
                near = torch.cat([da[:, :3], da.new_full((S.shape[0], max(0, 3 - ka)), 10.0)], 1)
                q = s.inp(torch.cat([near] + [torch.log1p((DA <= r).sum(1, keepdim=True).float()) for r in (4.0, 6.0, 8.0)], -1))
            else: q = s.inp(torch.cat([sc, hp * 0.0 if s.no_emb else hp], -1))
            q = s.dp(q); at = s.atom(torch.cat([ha, af], -1))[ia]; n = S.shape[0]; ks = 0 if s.atoms_only else min(s.Ks, n - 1)
            if ks > 0: ds, js = torch.cdist(S, S).topk(ks + 1, largest=False); ds, js = ds[:, 1:], js[:, 1:]
            for l, ra in enumerate(s.ra):
                q, za = ra(q, at, da)
                if ks > 0: q, _ = s.rs[l](q, q[js], ds)
                q = s.dp(q)
            u = (A[ia] - S[:, None]) / da.clamp_min(1e-4)[..., None]
            delta = (s.oa(za).squeeze(-1)[..., None] * u).mean(1)
            if s.atoms_only: r = sc[:, 1]
            else: delta = delta + (s.og(q)[..., None] * V).sum(1); r = s.gate * sc[:, 1] + s.rank(q).squeeze(-1)
            delta = delta * (1.0 / delta.norm(dim=-1, keepdim=True).clamp_min(1.0))                          # |delta| <= 1 A
            return r, delta
    return SiteNet().to(dev)


def site_loss(r, delta, d, off_t, off_w, rank_w=1.0, off_a=None):
    """pairwise softplus between the sites within POS_A of a water and those farther than NEG_A, + 0.5 BCE on both groups,
    + off_w Huber(delta - (water - site)) on the sites within off_a (default POS_A; --off-a). Terms without samples are left out."""
    import torch, torch.nn.functional as F
    pos, neg = d <= POS_A, d > NEG_A; L = r.sum() * 0.0; c = {}
    if rank_w > 0 and pos.any() and neg.any():
        lp = F.softplus(-(r[pos][:, None] - r[neg][None])).mean(); use = pos | neg; lb = F.binary_cross_entropy_with_logits(r[use], pos[use].float())
        L = L + rank_w * (lp + 0.5 * lb); c["L_pair"] = float(lp); c["L_bce"] = float(lb)
    po = pos if off_a is None else d <= off_a
    if po.any() and off_w > 0:
        lo = F.huber_loss(delta[po], off_t[po], delta=0.3); L = L + off_w * lo; c["L_off"] = float(lo)
        c["off_err"] = float((delta[po] - off_t[po]).norm(dim=-1).mean()); c["off_err0"] = float(off_t[po].norm(dim=-1).mean())
    return L, c


def net_of(ck, dev):
    """the site net of a checkpoint (options missing from its args take their defaults)"""
    ar = ck["args"]; net = build_site_net(*ck["dims"], dev, D=ar["D"], L=ar["layers"], Ka=ar["Ka"], Ks=ar["Ks"], drop=ar.get("dropout", 0.0), no_emb=ar.get("no_emb", False), atoms_only=ar.get("atoms_only", False))
    net.load_state_dict(ck["net"]); return net.eval()


def load_pre(a, dev):
    """--offset-tag: the offset model whose moved sites the rank model reads (a+b+c: the mean offset of several models);
    -> list of (net, steps) or None"""
    import torch
    if not a.offset_tag: return None
    out = []
    for t in a.offset_tag.split("+"):
        ck = torch.load(Path(f"{a.ckpt_prefix}{t}") / "best.pt", map_location="cpu", weights_only=False)
        out.append((net_of(ck, dev), int(ck["args"].get("steps", 1)) if ck["args"].get("atoms_only") else 1))
    return out


def move(net, b, steps=1):
    """apply the net `steps` times (more than once only makes sense for an atoms-only net) -> rank logit, total offset"""
    S = b["S"]
    for _ in range(max(1, steps)): r, dl = net(b["sc"], b["hp"], b["V"], S, b["A"], b["ha"], b["af"]); S = S + dl
    return r, S - b["S"]


def load_struct(p, dev, pre=None):
    import numpy as np, torch
    z = np.load(p); T = lambda k: torch.tensor(z[k].astype(np.float32), device=dev)
    S, W = T("site_xyz"), T("water_xyz")
    if S.shape[0] < 2 or W.shape[0] == 0: return None
    b = dict(sc=T("sc"), hp=T("hp"), V=T("V"), S=S, S0=S, A=T("atom_xyz"), ha=T("ha"), af=T("af"), W=W, s=T("site_s"), center=z["center"].astype(np.float64))
    if pre is not None:
        with torch.no_grad(): b["S"] = S + torch.stack([move(n_, b, st_)[1] for n_, st_ in pre]).mean(0)
    D = torch.cdist(b["S"], W); b["d"], i = D.min(1); b["off"] = W[i] - b["S"]
    return b


def f1_sites(c, w, n, RS=(1.0, 0.5)):
    """parity F1: the first n sites c (ordered) against the waters w, one-to-one (scripts/64 match)"""
    sel = c[:n]
    if len(sel) == 0: return [0.0, 0.0]
    md, wi = s64.match(sel, w); m_ = wi >= 0
    return [2.0 * int((m_ & (md <= r)).sum()) / (len(sel) + n) for r in RS]


def quick_val(net, paths, dev, steps=1, pre=None):
    """monitoring only: parity F1 against the waters stored in the site cache; sa order / new order / new order + offset / sa order + offset"""
    import numpy as np, torch
    out = []
    with torch.no_grad():
        for p in paths:
            b = load_struct(p, dev, pre)
            if b is None: continue
            r, dl = move(net, b, steps); o = torch.argsort(-r).cpu().numpy(); S = b["S0"].cpu().numpy().astype(np.float64); S2 = (b["S"] + dl).cpu().numpy().astype(np.float64); W = b["W"].cpu().numpy().astype(np.float64); n = len(W)
            out.append(f1_sites(S, W, n) + f1_sites(S[o], W, n) + f1_sites(S2[o], W, n) + f1_sites(S2, W, n))
    return np.asarray(out).mean(0) if out else np.zeros(8)


def train_lists(a):
    paths = sorted(p for d in a.site_dir.split(",") if d for p in Path(d).glob("*.npz"))          # several site-cache dirs: comma-separated
    val = []
    if a.val_ids: vs = set(Path(a.val_ids).read_text().split()); val = [p for p in paths if p.stem in vs]       # monitored: an id list (never trained on)
    if a.ids_train: keep = set(Path(a.ids_train).read_text().split()); paths = [p for p in paths if p.stem in keep]
    if not a.val_ids: val = [p for p in paths if zlib.crc32(p.stem.encode()) % 1000 < 1000 * a.val_frac]
    vs = set(val); return [p for p in paths if p not in vs], val


def phase_train(a, dev):
    import numpy as np, torch, torch.nn.functional as F
    from torch import optim
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    if a.scatter and not a.atoms_only: raise SystemExit("139: --scatter needs --atoms-only (a site token exists only at decoded sites)")
    tr, val = train_lists(a); pre = load_pre(a, dev); steps = a.steps if a.atoms_only else 1; new = a.select != "last" or a.atoms_only or a.rank_w != 1.0
    z0 = np.load(tr[0]); dims = [int(z0["hp"].shape[1]), int(z0["ha"].shape[1]), int(z0["af"].shape[1])]
    net = build_site_net(*dims, dev, D=a.D, L=a.layers, Ka=a.Ka, Ks=a.Ks, drop=a.dropout, no_emb=a.no_emb, atoms_only=a.atoms_only)
    params = list(net.parameters()); nst = a.epochs * len(tr); opt = optim.AdamW(params, lr=a.lr, weight_decay=a.wd); sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(nst, 2), pct_start=0.05)
    out = Path(f"{a.ckpt_prefix}{a.tag}"); out.mkdir(parents=True, exist_ok=True)
    print(f"[139 train {a.tag}] {len(tr)} structures (+ {len(val)} monitored) | site net {sum(p.numel() for p in params) / 1e6:.3f}M (D {a.D}, L {a.layers}, Ka {a.Ka}, Ks {a.Ks}) | epochs {a.epochs} | off-w {a.off_w}"
          + (f" | rank-w {a.rank_w}" if a.rank_w != 1.0 else "") + (" | atoms only" if a.atoms_only else "") + (" | no sa embedding" if a.no_emb else "") + (f" | dropout {a.dropout}" if a.dropout else "") + (f" | wd {a.wd}" if a.wd != 1e-4 else "")
          + (f" | scatter {a.scatter} within {a.scatter_r} A" if a.scatter else "") + (f" | steps {steps}" if steps > 1 else "") + (f" | sites moved by {a.offset_tag}" if pre else "") + (f" | offset loss within {a.off_a} A" if a.off_a > 0 else "") + (f" | select {a.select}" if a.select != "last" else "")
          + (f" | monitored: {Path(a.val_ids).name}" if a.val_ids else ""), flush=True)
    fmt = lambda v: f"monitored F1 sa {v[0]:.4f} / {v[1]:.4f} | new order {v[2]:.4f} / {v[3]:.4f} | + offset {v[4]:.4f} / {v[5]:.4f}" + (f" | sa order + offset {v[6]:.4f} / {v[7]:.4f}" if new else "")
    v = quick_val(net, val, dev, steps, pre); print(f"[139 train {a.tag}] start | " + fmt(v), flush=True)
    score = lambda v: {"rank": v[2] + v[3], "offset": v[6] + v[7], "both": v[4] + v[5]}[a.select]; best = (-1.0, -1)
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); tl = {}; nl = {}
        for idx in np.random.permutation(len(tr)):
            b = load_struct(tr[idx], dev, pre)
            if b is None: continue
            r, dl = net(b["sc"], b["hp"], b["V"], b["S"], b["A"], b["ha"], b["af"]); L, c = site_loss(r, dl, b["d"], b["off"], a.off_w, a.rank_w, a.off_a if a.off_a > 0 else None)
            if a.scatter:                                 # points scattered around the true waters; target = the vector to the nearest water
                W = b["W"]; n_ = a.scatter; j = torch.randint(len(W), (n_,), device=W.device); u = torch.randn(n_, 3, device=W.device); u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                Pn = W[j] + u * (a.scatter_r * torch.rand(n_, 1, device=W.device)); i2 = torch.cdist(Pn, W).argmin(1)
                _, d2 = net(b["sc"].new_zeros(n_, N_SC), b["hp"].new_zeros(n_, b["hp"].shape[1]), b["V"].new_zeros(n_, 3, 3), Pn, b["A"], b["ha"], b["af"])
                ls = F.huber_loss(d2, W[i2] - Pn, delta=0.3); L = L + a.off_w * ls; c["L_sc"] = float(ls)
            if not L.requires_grad: continue
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
            for k, x in c.items(): tl[k] = tl.get(k, 0.0) + x; nl[k] = nl.get(k, 0) + 1
        net.eval(); v = quick_val(net, val, dev, steps, pre); ck = {"epoch": ep, "args": vars(a), "net": net.state_dict(), "dims": dims}
        if a.select == "last": torch.save(ck, out / "best.pt")
        else:
            torch.save(ck, out / "last.pt")
            if score(v) > best[0]: best = (float(score(v)), ep); torch.save(ck, out / "best.pt")
        print(f"[139 train {a.tag}] ep{ep} ({time.time() - t0:.0f}s) | " + " ".join(f"{k}={tl[k] / nl[k]:.3f}" for k in tl) + (f" gate={float(net.gate):.2f}" if not a.atoms_only else "")
              + " | " + fmt(v) + (f" | best ep{best[1]}" if a.select != "last" else ""), flush=True)
    print(f"[139 train {a.tag}] saved -> {out / 'best.pt'}" + (f" (epoch {best[1]}, the best on the monitored structures by '{a.select}'; the last epoch is last.pt)" if a.select != "last" else ""), flush=True)


# ---------------------------------------------------------------- tree reference for the rank model
def tree_feats(z, m=None):
    """site scalars + scores of the neighbouring sites within 3.5 A + nearest-site distance; numpy, no label, no N"""
    import numpy as np
    from scipy.spatial import cKDTree
    c = z["site_xyz"].astype(np.float64); s = z["site_s"].astype(np.float64); S = len(s); st = cKDTree(c); X = np.zeros((S, 5))
    for j, q in enumerate(st.query_ball_point(c, 3.5)):
        q = [i for i in q if i != j]
        if q: X[j, :4] = [s[q].max(), s[q].mean(), (s[q] > s[j]).sum(), len(q)]
    X[:, 4] = st.query(c, k=2)[0][:, 1] if S > 1 else 9.0
    F_ = np.concatenate([z["sc"].astype(np.float64), X], 1); return F_ if m is None else F_[:m]


def phase_tree(a, dev):
    import numpy as np, pickle
    from scipy.spatial import cKDTree
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    tr, val = train_lists(a); Xs, ys = [], []
    for p in tr:
        z = np.load(p)
        if len(z["site_s"]) < 2 or len(z["water_xyz"]) == 0: continue
        m = min(len(z["site_s"]), a.tree_sites); d = cKDTree(z["water_xyz"].astype(np.float64)).query(z["site_xyz"][:m].astype(np.float64))[0]
        Xs.append(tree_feats(z, m)); ys.append(d <= POS_A)
    X = np.concatenate(Xs); y = np.concatenate(ys); g = H(max_iter=a.tree_iter, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=a.seed).fit(X, y)
    out = Path(f"{a.ckpt_prefix}{a.tag}"); out.mkdir(parents=True, exist_ok=True)
    with open(out / "tree.pkl", "wb") as f: pickle.dump({"model": g, "args": vars(a)}, f)
    print(f"[139 tree {a.tag}] {len(Xs)} structures, {len(y)} sites (first {a.tree_sites} per structure), share true {y.mean():.3f} -> {out / 'tree.pkl'}", flush=True)


def phase_eval(a, dev):
    """parity F1 on the evaluation truth (clean_npz waters, heavy protein atoms for the 5 A rule), as the evaluation of dumped predictions does.
    Columns: sa order | new order | new order + offset | sa order + offset. With --offset-tag the positions come from that model
    (and the rank model reads the moved sites); with --tree the order comes from tree.pkl."""
    import numpy as np, torch
    from scipy.spatial import cKDTree
    pre = load_pre(a, dev); tree = None; nets = []
    if a.tree:
        import pickle
        with open(Path(f"{a.ckpt_prefix}{a.tag}") / "tree.pkl", "rb") as f: tree = pickle.load(f)["model"]
    else:
        for t in a.tag.split("+"):                      # a+b+c: the mean rank logit and the mean offset of several models
            ck = torch.load(Path(f"{a.ckpt_prefix}{t}") / "best.pt", map_location="cpu", weights_only=False); nets.append((net_of(ck, dev), int(ck["args"].get("steps", 1)) if ck["args"].get("atoms_only") else 1))
    CL = PROJECT_ROOT / "data/masif_water/clean_npz"; SD = Path(a.site_dir); outs = {k: PRED / f"{a.pred_prefix}{a.tag}{k}_{a.split}" for k in ("", "o")}
    for o in outs.values(): o.mkdir(parents=True, exist_ok=True)
    res = {}
    with torch.no_grad():
        for p in sorted(SD.glob("*.npz")):
            b = load_struct(p, dev, pre)
            if b is None or not (CL / p.name).exists(): continue
            cz = np.load(CL / p.name, allow_pickle=True); w = cz["water_xyz"].astype(np.float64); n = len(w)
            px = cz["prot_xyz"].astype(np.float64); el = np.array([str(e).strip().upper() for e in cz["prot_elem"]]); px = px[el != "H"]
            if tree is not None: pr = np.clip(tree.predict_proba(tree_feats(np.load(p)))[:, 1], 1e-6, 1 - 1e-6); r = np.log(pr / (1 - pr)); dl = np.zeros((len(r), 3))
            else: rd = [move(n_, b, st_) for n_, st_ in nets]; r = torch.stack([x[0] for x in rd]).mean(0).cpu().numpy().astype(np.float64); dl = torch.stack([x[1] for x in rd]).mean(0).cpu().numpy()
            S = b["S0"].cpu().numpy().astype(np.float64) + b["center"]; S2 = b["S"].cpu().numpy().astype(np.float64) + b["center"] + dl; keep = cKDTree(px).query(S)[0] <= SOLUTE_A
            s0 = b["s"].cpu().numpy()[keep]; o0 = np.argsort(-s0, kind="stable"); o1 = np.argsort(-r[keep], kind="stable")
            res[p.stem] = f1_sites(S[keep][o0], w, n) + f1_sites(S[keep][o1], w, n) + f1_sites(S2[keep][o1], w, n) + f1_sites(S2[keep][o0], w, n)
            conf = (0.06 + 0.94 / (1.0 + np.exp(-r))).astype(np.float32)
            np.savez_compressed(outs[""] / p.name, preds=S.astype(np.float32), conf=conf, water_xyz=w.astype(np.float32)); np.savez_compressed(outs["o"] / p.name, preds=S2.astype(np.float32), conf=conf, water_xyz=w.astype(np.float32))
    def boot(d, nb=2000):
        g = np.random.default_rng(0); i = g.integers(0, len(d), (nb, len(d))); mm = d[i].mean(1); return f"{d.mean():+.4f} [{np.percentile(mm, 2.5):+.4f},{np.percentile(mm, 97.5):+.4f}]"
    rows = {}; tg = a.tag + (f" after {a.offset_tag}" if pre else "")
    for lst in [None] + [x for x in a.ids.split(",") if x]:
        ps = sorted(res) if lst is None else [q for q in Path(lst).read_text().split() if q in res]
        if not ps: continue
        v = np.array([res[q] for q in ps]); name = a.split if lst is None else Path(lst).stem
        print(f"[139 eval {tg}] {name} (n={len(ps)}): sa order {v[:, 0].mean():.4f} / {v[:, 1].mean():.4f} | new order {v[:, 2].mean():.4f} / {v[:, 3].mean():.4f}  diff {boot(v[:, 2] - v[:, 0])} / {boot(v[:, 3] - v[:, 1])}"
              f" | new order + offset {v[:, 4].mean():.4f} / {v[:, 5].mean():.4f}  diff {boot(v[:, 4] - v[:, 0])} / {boot(v[:, 5] - v[:, 1])} | sa order + offset diff {boot(v[:, 6] - v[:, 0])} / {boot(v[:, 7] - v[:, 1])}", flush=True)
        rows[name] = dict(n=len(ps), mean=v.mean(0).tolist())
    rd = PROJECT_ROOT / "work/results"; rd.mkdir(parents=True, exist_ok=True); (rd / f"site_{a.tag}{'_after_' + a.offset_tag if pre else ''}_{a.split}.json").write_text(json.dumps(rows, indent=1))
    if a.out_json:                                        # per-structure F1 (sa order | new order | new order + offset | sa order + offset, each 1.0 / 0.5 A)
        Path(a.out_json).write_text(json.dumps(dict(tag=tg, split=a.split, site_dir=str(a.site_dir), rows=rows, per={q: res[q] for q in sorted(res)})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["sites", "train", "eval", "tree"]); ap.add_argument("--split", default="train"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tag", default="site"); ap.add_argument("--site-dir", required=True); ap.add_argument("--sa-ckpt", default="")
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--surf-dir", default=""); ap.add_argument("--atom-dir", default=""); ap.add_argument("--water-dir", default="")
    ap.add_argument("--ref-ckpt", default="ckpts/ranker_ref/best.pt"); ap.add_argument("--ckpt-prefix", default="ckpts/site_"); ap.add_argument("--pred-prefix", default="site_")
    ap.add_argument("--max-sites", type=int, default=1500); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--off-w", dest="off_w", type=float, default=1.0); ap.add_argument("--D", type=int, default=128); ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--Ka", type=int, default=32); ap.add_argument("--Ks", type=int, default=16); ap.add_argument("--val-frac", dest="val_frac", type=float, default=0.05)
    ap.add_argument("--rank-w", dest="rank_w", type=float, default=1.0, help="weight of the rank loss (0 = offset model)"); ap.add_argument("--atoms-only", dest="atoms_only", action="store_true")
    ap.add_argument("--scatter", type=int, default=0); ap.add_argument("--scatter-r", dest="scatter_r", type=float, default=1.0); ap.add_argument("--steps", type=int, default=1, help="atoms-only net: apply it this many times")
    ap.add_argument("--select", default="last", choices=["last", "rank", "offset", "both"], help="keep the epoch that is best on the monitored structures"); ap.add_argument("--val-ids", dest="val_ids", default="")
    ap.add_argument("--dropout", type=float, default=0.0); ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--no-emb", dest="no_emb", action="store_true")
    ap.add_argument("--offset-tag", dest="offset_tag", default="", help="train / eval on the sites moved by this offset model (same --ckpt-prefix)")
    ap.add_argument("--tree", action="store_true", help="eval: order from tree.pkl (--phase tree)"); ap.add_argument("--tree-sites", dest="tree_sites", type=int, default=600); ap.add_argument("--tree-iter", dest="tree_iter", type=int, default=300)
    ap.add_argument("--off-a", dest="off_a", type=float, default=0.0, help="train: the offset loss uses the sites within this distance of a water (0 = POS_A, 1.0 A)")
    ap.add_argument("--copies", type=int, default=1, help="sites through the generator: pool this many independent clouds before decoding")
    ap.add_argument("--max-keep", dest="max_keep", type=int, default=-1, help="sites through the generator: candidates kept by the peak decode. -1 (default) = 24000 for one cloud, "
                    "no limit for pooled clouds (--copies > 1); 0 = no limit; N = at most N")
    ap.add_argument("--ids-train", dest="ids_train", default="", help="train: only the structures of this id list (data-size experiments)")
    ap.add_argument("--ids", default="", help="eval: comma-separated id lists (subsets) to report besides all structures"); ap.add_argument("--out-json", dest="out_json", default="", help="eval: also write the per-structure F1 of the four readouts to this file"); ap.add_argument("--device", default="")
    a = ap.parse_args()
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.phase == "sites":
        if not a.sa_ckpt: ap.error("--phase sites needs --sa-ckpt")
        if a.split == "train" and not (a.cache_dir and a.surf_dir and a.atom_dir and a.water_dir): ap.error("--phase sites --split train needs --cache-dir, --surf-dir, --atom-dir, --water-dir")
        if a.surf_dir: P92.SURF = Path(a.surf_dir)
        P92.REF_CKPT = a.ref_ckpt
    {"sites": phase_sites, "train": phase_train, "eval": phase_eval, "tree": phase_tree}[a.phase](a, dev)


if __name__ == "__main__":
    main()
