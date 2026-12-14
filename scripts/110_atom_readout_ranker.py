#!/usr/bin/env python3
"""110_atom_readout_ranker.py — point-wise ranker that also reads the solute atoms around each candidate.

Every candidate reads its K nearest atoms (generator atom-stream embedding, 26 atom features, distance, and direction relative
to the centroid of the neighbours, whose length measures how enclosed the site is) by an attention read-out, in addition to the
surface read-out of scripts/92. This describes enclosed sites, where no surface vertex is nearby.

arms (--arm):  sa = surface read-out + point values + atom read-out;   a = point values + atom read-out
phases
  atomcache   atom embedding + features of every cached structure -> <atom-dir>/<pid>.npz   (surface cache: scripts/92)
  train       --tag T --arm sa|a -> <ckpt-prefix><T>/best.pt
  dump        --tags T1,T2 [--d1-tags ...]: one generator pass per structure; the reference ranker, the scripts/92 rankers named in
              --d1-tags and every tagged ranker score the same candidates -> preds/<pred-prefix>{ref,<d1 tag>,<T>}_<split>
  waters      all crystal waters (xyz, b) of every cached structure in the frame of the cloud cache -> <water-dir>/<pid>.npz;
              checked against the cached d_all. Needed by train --water-ctx
  labels      shell / share / site / win labels from the cloud cache and the ranker target waters -> <label-dir>/<pid>.npz;
              checks that the recomputed d_near equals the cached one
train options (all default off):
  --order-target   head on the final node embedding predicting y = log(max(B_w, 2) / median B_prot), clamped to +-2.5, of the
                   nearest crystal water; Huber (beta 0.5) on candidates with d_all <= --order-R, weight --order-w.
                   Checkpoint key order_head; dump stores it as key 'order' of that tag (instead of --order-out)
  --rank-loss      + --rank-w x mean softplus(-(s_pos - s_neg) / --rank-T) on s = WaterRanker.score; pos = distance to the
                   nearest target water <= 0.5 A (random <= --rank-k), neg = > 1.0 A (the top --rank-k by s)
  --rank2          separate rank head (logit r; distance heads and score are not pushed); pos = within 0.5 A of any crystal
                   water, weighted 0.5 + sigmoid(-2 y); neg = farther than 1.5 A, the --rank2-k highest by r plus as many random;
                   + --rank2-ord-w x the same loss between positives whose y differ by > 0.3. Weight --rank2-w. Dump stores r as 'rank'
  --water-ctx      masked-water modelling: candidates also read the K nearest context waters (distance, side, enclosure).
                   Training shows a random part of the crystal waters (none in 30 % of the steps, else a fraction U(0.1, 0.9),
                   ordered first, 0.2 A jitter, 15 % decoys from candidates > 2 A from every water). Dump: pass 1 without context;
                   its top peak-decode sites (--ctx-fracs x heavy atoms / 8) are the context of pass 2 -> tags <tag>p1, <tag>cNN
  --ctx-oracle F   (dump) pass 2 with the lowest-B fraction F of the true waters as context -> <tag>oNN; --ctx-oracle-rand:
                   a random fraction -> <tag>rNN. The shown waters are stored as ctx_xyz
  --label          winner target: win = Hungarian representative per water (<= 1 A); shell = candidates within (nearest + b)
                   of a water and <= 1 A; share = each water spreads 1 over candidates within R by softmax(-d/T)
  --dist-target    distance-head target: near = own distance to the nearest water; site = distance of the mean of the
                   candidates within --site-R (the site peak decode places when this candidate is the seed)
  --targets        ranker = waters with EDIA >= --edia-min (B < --bfac-max where EDIA is missing); all = every crystal water,
                   as counted by parity F1. labels --targets all writes labels against all waters (use a new --label-dir)
  --n-train N      nested random subset of N structures (first N of one fixed permutation, seed 0); 0 = all
  --rk-layers N    message-passing rounds of the ranker trunk (0 = cfg.ranker_layers); stored in the checkpoint args
  --keep-epochs    also save every epoch as epNN.pt (best.pt is the last epoch)
  --shell-feats    5 inputs per candidate from its 1.5 A cloud neighbourhood (count, offset from the local centroid, radius,
                   thickness, eccentricity)
"""
from __future__ import annotations
import argparse, importlib, os, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
P92 = importlib.import_module("92_patch_ranker")
DATA_ROOT = Path(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work")))
ATOM = DATA_ROOT / "atom_cache"; PRED = DATA_ROOT / "preds"


def build_atom_readout(K, d_h, d_f, dev):
    import torch, torch.nn as nn

    class AtomReadout(nn.Module):
        def __init__(s):
            super().__init__()
            s.K = K; s.ph = nn.Linear(d_h, 26); s.pf = nn.Linear(d_f, 6)                     # channels read from an atom: 32 (as for a surface vertex)
            s.geo = nn.Sequential(nn.Linear(16 + 2, 32), nn.SiLU(), nn.Linear(32, 32))
            s.att = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))
            s.out = nn.Sequential(nn.Linear(4 * 64, 128), nn.SiLU(), nn.LayerNorm(128)); s.dim = 128

        def forward(s, X, A, ha, af):
            M = X.shape[0]
            if A.shape[0] == 0: return X.new_zeros(M, s.dim)
            k = min(s.K, A.shape[0])
            idx = torch.cat([torch.cdist(X[i:i + 6000], A).topk(k, largest=False).indices for i in range(0, M, 6000)])   # [M,k]
            dx = A[idx] - X[:, None]; d = dx.norm(dim=-1).clamp_min(1e-4)
            c = dx.mean(1); cn = c.norm(dim=-1, keepdim=True).clamp_min(1e-4)                 # vector to the centroid of the neighbours: short = enclosed site
            cosc = (dx * (c / cn)[:, None]).sum(-1) / d                                       # on which side of the candidate the atom lies
            cen = torch.linspace(1.5, 9.0, 16, device=X.device)
            g = s.geo(torch.cat([torch.exp(-((d[..., None] - cen) ** 2) / (2 * 0.5 ** 2)), cosc[..., None], (cn / 4.0).expand(M, k)[..., None]], -1))
            z = torch.cat([s.ph(ha[idx].float()), s.pf(af[idx].float()), g], -1)             # [M,k,64]
            w = torch.softmax(s.att(z), dim=1)                                                # [M,k,4]
            return s.out(torch.einsum("mkh,mkc->mhc", w, z).reshape(M, -1))
    return AtomReadout().to(dev)


class Arm:
    """surface read-out of scripts/92 (mode attn / none, with point values) + atom read-out; one object so that train and dump agree"""
    def __init__(s, arm, K_surf, K_atom, d_h, d_f, dev):
        s.arm = arm; s.surf = P92.build_readout("attn" if arm == "sa" else "none", True, K_surf, dev); s.atom = build_atom_readout(K_atom, d_h, d_f, dev)
        s.dim = s.surf.dim + s.atom.dim
    def parameters(s): return list(s.surf.parameters()) + list(s.atom.parameters())
    def train(s): s.surf.train(); s.atom.train()
    def eval(s): s.surf.eval(); s.atom.eval(); return s
    def __call__(s, X, V, Nv, hv, raw6, A, Apol, ha, af):
        import torch
        return torch.cat([s.surf(X, V, Nv, hv, raw6, A, Apol), s.atom(X, A, ha, af)], -1)
    def state(s): return {"surf": s.surf.state_dict(), "atom": s.atom.state_dict()}
    def load(s, st): s.surf.load_state_dict(st["surf"]); s.atom.load_state_dict(st["atom"])


SHELL_R = 1.5; N_SHELL = 5


def shell_feats(X, R=SHELL_R, chunk=1024):
    """[M,5] per candidate, from the candidates within R of it (itself included): log count, distance from the local
    centroid (on a hollow shell ~ its radius, at a blob centre ~ 0), shell radius (mean distance of the neighbours from the
    centroid), thickness (their std), eccentricity (norm of the mean unit vector from the centroid: 0 = closed shell)."""
    import torch
    out = []
    for i in range(0, X.shape[0], chunk):
        xi = X[i:i + chunk]; msk = (torch.cdist(xi, X) <= R).float()                 # [c,M]
        cnt = msk.sum(1, keepdim=True).clamp_min(1.0); c = msk @ X / cnt             # local centroid [c,3]
        dv = X[None] - c[:, None]; dn = dv.norm(dim=-1)                               # [c,M,3], [c,M]
        rad = (msk * dn).sum(1, keepdim=True) / cnt
        thick = ((msk * (dn - rad) ** 2).sum(1, keepdim=True) / cnt).sqrt()
        ecc = ((msk[..., None] * dv / dn.clamp_min(1e-3)[..., None]).sum(1) / cnt).norm(dim=-1, keepdim=True)
        off = (xi - c).norm(dim=-1, keepdim=True)
        out.append(torch.cat([cnt.log() / 5.0, off / R, rad / R, thick, ecc], 1))
    return torch.cat(out) if out else X.new_zeros(0, N_SHELL)


def winner_labels(X, W, b=0.2, cap=1.0, R=1.5, T=0.3):
    """shell / share winner targets of candidates X [M,3] for target waters W [n,3] (same definitions as the drifting conf head;
    shell additionally capped at `cap` A so that a water without a near candidate labels nothing far away)."""
    import torch
    D = torch.cdist(X, W)
    shell = ((D <= (D.min(0).values + b)[None]) & (D <= cap)).any(1).float()
    w = torch.nan_to_num(torch.softmax((-D / T).masked_fill(D > R, float("-inf")), dim=0), nan=0.0)
    return shell, w.sum(1).clamp(max=1.0)


def site_dist(X, W, R=1.5, chunk=1024):
    """[M] distance from the mean of the candidates within R of each candidate (itself included) to the nearest water W."""
    import torch
    out = []
    for i in range(0, X.shape[0], chunk):
        msk = (torch.cdist(X[i:i + chunk], X) <= R).float()
        c = msk @ X / msk.sum(1, keepdim=True).clamp_min(1.0)
        out.append(torch.cdist(c, W).min(1).values)
    return torch.cat(out) if out else X.new_zeros(0)


def make_ranker(cfg, dim, dev, layers=0):
    """layers > 0 (--rk-layers): that many message-passing rounds instead of cfg.ranker_layers; the shared cfg is not changed"""
    import torch
    from model.versions.ranker.model import WaterRanker
    if layers and int(layers) != int(cfg.ranker_layers):
        import copy
        cfg = copy.copy(cfg); cfg.ranker_layers = int(layers)
    rk = WaterRanker(cfg).to(dev); lin = rk.node0[0]
    rk.node0[0] = torch.nn.Linear(lin.in_features + dim, lin.out_features).to(dev); return rk


# ---- default-off training options: --order-target (order head on the ranker trunk), --rank-loss (pairwise top-of-list) ----
RANK_POS_A = 0.5; RANK_NEG_A = 1.0          # rank loss: positive = within 0.5 A of a target water, negative = farther than 1.0 A from every one
ORDER_KEYS = ("b_near", "bmed", "d_all")    # cloud-cache keys the order target needs (scripts/65 phase_cache)


def make_order_head(cfg, dev):
    """small head on the ranker's per-candidate node embedding (the input of WaterRanker.bin_head, width ranker_hidden);
    predicts y = log(B_w / median B_prot) of the nearest crystal water (low = ordered), as the OrderNet target."""
    import torch.nn as nn
    HB = int(cfg.ranker_hidden)
    return nn.Sequential(nn.Linear(HB, HB // 2), nn.GELU(), nn.Linear(HB // 2, 1)).to(dev)


def ranker_forward(rk, x_in, X, nrm, with_h=False):
    """rk(x_in, X, nrm) -> (bin_logits, rep_logit, h); h = the final node embedding [M, HB] (captured by a temporary forward
    pre-hook on rk.bin_head, so WaterRanker itself is unchanged), or None when with_h is False."""
    if not with_h:
        bl, rl = rk(x_in, X, nrm); return bl, rl, None
    box = {}
    hd = rk.bin_head.register_forward_pre_hook(lambda mod, inp: box.__setitem__("h", inp[0]))
    try:
        bl, rl = rk(x_in, X, nrm)
    finally:
        hd.remove()
    return bl, rl, box["h"]


def y_order(b_near, bmed):
    """the order target of scripts/65 (y_order): log(B_w / median B_prot), B_w floored at 2, clamped to [-2.5, 2.5]"""
    import torch
    return torch.log(b_near.clamp(min=2.0) / max(float(bmed), 1.0)).clamp(-2.5, 2.5)


def order_loss(yp, d_all, b_near, bmed, R):
    """Huber (beta 0.5, as scripts/65) of the predicted order on the candidates within R of any crystal water; None if there is none"""
    import torch
    m = d_all <= R
    if int(m.sum()) == 0: return None, 0
    return torch.nn.functional.smooth_l1_loss(yp[m], y_order(b_near, bmed)[m], beta=0.5), int(m.sum())


def rank_loss(s, d_tgt, k, T):
    """within-structure pairwise loss on the ranker score s [M] (WaterRanker.score, sharp, differentiable):
    positives = d_tgt <= 0.5 A (random sample of <= k), negatives = d_tgt > 1.0 A (the k highest-scoring ones);
    mean softplus(-(s_pos - s_neg) / T) over all pos x neg pairs. None if the structure has no positive or no negative."""
    import torch
    pos = (d_tgt <= RANK_POS_A).nonzero(as_tuple=True)[0]; neg = (d_tgt > RANK_NEG_A).nonzero(as_tuple=True)[0]
    if pos.numel() == 0 or neg.numel() == 0: return None
    if pos.numel() > k: pos = pos[torch.randperm(pos.numel(), device=pos.device)[:k]]
    sn = s[neg].topk(min(k, neg.numel())).values
    return torch.nn.functional.softplus(-(s[pos][:, None] - sn[None, :]) / T).mean()


# ---- default-off: --rank2 (rank head; positives = any crystal water, graded by order) and --water-ctx (masked-water modelling) ----
RANK2_POS_A = 0.5; RANK2_NEG_A = 1.5; RANK2_ORD_MARGIN = 0.3; N_WCTX = 32
CTX_NONE_P = 0.3; CTX_FRAC = (0.1, 0.9); CTX_JITTER_A = 0.2; CTX_DECOY = 0.15; CTX_ORDER_NOISE = 0.5


def make_rank_head(cfg, dev):
    """small head on the ranker's node embedding giving the ranking logit r (higher = ranked first)"""
    import torch.nn as nn
    HB = int(cfg.ranker_hidden)
    return nn.Sequential(nn.Linear(HB, HB // 2), nn.GELU(), nn.Linear(HB // 2, 1)).to(dev)


def rank2_loss(r, d_all, y, k, ord_w):
    """ranking loss on the logit r [M] of the rank head. Positives: d_all <= 0.5 A (random <= k), weight 0.5 + sigmoid(-2 y) (y [M] = order
    of the nearest crystal water, low = ordered). Negatives: d_all > 1.5 A, the k highest by r plus k random ones.
    L = weighted mean softplus(-(r_pos - r_neg)) + ord_w x mean softplus(-(r_i - r_j)) over positive pairs with y_i < y_j - 0.3.
    Returns (L, L_pn, L_pp) or None if the structure has no positive or no negative."""
    import torch
    F = torch.nn.functional
    pos = (d_all <= RANK2_POS_A).nonzero(as_tuple=True)[0]; neg = (d_all > RANK2_NEG_A).nonzero(as_tuple=True)[0]
    if pos.numel() == 0 or neg.numel() == 0: return None
    if pos.numel() > k: pos = pos[torch.randperm(pos.numel(), device=pos.device)[:k]]
    hard = neg[r.detach()[neg].topk(min(k, neg.numel())).indices]
    rnd = neg[torch.randint(0, neg.numel(), (min(k, neg.numel()),), device=neg.device)]
    rn = r[torch.cat([hard, rnd])]; rp = r[pos]; yp = y[pos]; wp = 0.5 + torch.sigmoid(-2.0 * yp)
    L_pn = (wp[:, None] * F.softplus(-(rp[:, None] - rn[None, :]))).sum() / (wp.sum() * rn.numel())
    pair = yp[:, None] < yp[None, :] - RANK2_ORD_MARGIN                       # [i, j]: i is the more ordered one
    L_pp = F.softplus(-(rp[:, None] - rp[None, :]))[pair].mean() if bool(pair.any()) else r.new_zeros(())
    return L_pn + float(ord_w) * L_pp, L_pn, L_pp


def build_water_readout(K, dev):
    import torch, torch.nn as nn

    class WaterReadout(nn.Module):
        """per candidate, an attention read-out of the K nearest context waters C: distance (RBF 0-8 A), side relative to the centroid
        of these neighbours and its length (as the atom read-out, without embeddings). Zeros when there is no context water."""
        def __init__(s):
            super().__init__()
            s.K = K; s.dim = N_WCTX
            s.geo = nn.Sequential(nn.Linear(16 + 2, 32), nn.SiLU(), nn.Linear(32, 32))
            s.att = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 4))
            s.out = nn.Sequential(nn.Linear(4 * 32, N_WCTX), nn.SiLU(), nn.LayerNorm(N_WCTX))

        def forward(s, X, C):
            M = X.shape[0]
            if C is None or C.shape[0] == 0: return X.new_zeros(M, s.dim)
            k = min(s.K, C.shape[0])
            idx = torch.cat([torch.cdist(X[i:i + 6000], C).topk(k, largest=False).indices for i in range(0, M, 6000)])   # [M,k]
            dx = C[idx] - X[:, None]; d = dx.norm(dim=-1).clamp_min(1e-4)
            c = dx.mean(1); cn = c.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            cosc = (dx * (c / cn)[:, None]).sum(-1) / d
            cen = torch.linspace(0.0, 8.0, 16, device=X.device)
            z = s.geo(torch.cat([torch.exp(-((d[..., None] - cen) ** 2) / (2 * 0.5 ** 2)), cosc[..., None], (cn / 4.0).expand(M, k)[..., None]], -1))
            w = torch.softmax(s.att(z), dim=1)                                                # [M,k,4]
            return s.out(torch.einsum("mkh,mkc->mhc", w, z).reshape(M, -1))
    return WaterReadout().to(dev)


def sample_ctx(W, yw, X, d_all, gen=None):
    """training context of one step: a random part of the crystal waters W [n,3] (yw [n] = their order, low = ordered).
    With probability CTX_NONE_P nothing; else a fraction U(CTX_FRAC) of the waters, those with the lowest yw + N(0, CTX_ORDER_NOISE)
    (a sparse model keeps the ordered waters), jittered by N(0, CTX_JITTER_A) per coordinate, plus CTX_DECOY x as many decoys:
    random candidates X farther than 2 A from every crystal water. Returns [c,3]."""
    import torch
    rnd = lambda *sh: torch.rand(*sh, generator=gen).to(W.device)
    nrm = lambda *sh: torch.randn(*sh, generator=gen).to(W.device)
    n = W.shape[0]
    if n == 0 or float(rnd(1)) < CTX_NONE_P: return W.new_zeros(0, 3)
    f = CTX_FRAC[0] + (CTX_FRAC[1] - CTX_FRAC[0]) * float(rnd(1)); m = max(1, int(round(f * n)))
    sel = (yw + CTX_ORDER_NOISE * nrm(n)).topk(m, largest=False).indices
    C = W[sel] + CTX_JITTER_A * nrm(m, 3)
    far = (d_all > 2.0).nonzero(as_tuple=True)[0]; nd = int(round(CTX_DECOY * m))
    if nd and far.numel():
        C = torch.cat([C, X[far[(rnd(nd) * far.numel()).long().clamp(max=far.numel() - 1)]]])
    return C


def oracle_ctx_idx(wb, f, mode, pid):
    """(--ctx-oracle) which of the n true waters are shown as context: round(f n) of them (at least 1), mode 'o' = the lowest B
    (stable order), mode 'r' = a random subset fixed by the structure id. Returns sorted indices."""
    import numpy as np, zlib
    n = len(wb); m = min(n, max(1, int(round(f * n))))
    order = np.argsort(wb, kind="stable") if mode == "o" else np.random.default_rng(zlib.crc32(str(pid).encode())).permutation(n)
    return np.sort(order[:m])


def peak_sites(X, conf, m, R=1.5, clash=2.2, max_keep=24000):
    """the first m sites of peak decode (scripts/64 decode_peak: most confident remaining candidate, site = confidence-weighted mean
    of the candidates within R, candidates within clash of the site removed), in torch. Returns [<= m, 3]."""
    import torch
    if m <= 0 or X.shape[0] == 0: return X.new_zeros(0, 3)
    o = torch.argsort(conf, descending=True)[:max_keep]; xs = X[o].float(); ps = conf[o].float().clamp_min(1e-9)
    alive = torch.ones(xs.shape[0], dtype=torch.bool, device=X.device); S = []
    while len(S) < m:
        nz = alive.nonzero(as_tuple=True)[0]
        if nz.numel() == 0: break
        i = int(nz[0]); nb = (xs - xs[i]).norm(dim=-1) <= R; w = ps[nb]
        site = (xs[nb] * w[:, None]).sum(0) / w.sum(); S.append(site)
        alive &= (xs - site).norm(dim=-1) > clash; alive[i] = False
    return torch.stack(S) if S else X.new_zeros(0, 3)


def ranker_loss(a, cfg, rk, ohead, x_in, X, nrm, dt, win, d_tgt=None, ordt=None, rhead=None):
    """the training loss of one structure. With all options off this is exactly loss_ranker_sharp(rk(x_in, X, nrm), dt, win).
    d_tgt: [M] distance of each candidate to the nearest TARGET water (rank loss); ordt: (d_all [M], b_near [M], bmed) (order head,
    rank head)."""
    from model.versions.ranker.losses import loss_ranker_sharp
    bl, rl, h = ranker_forward(rk, x_in, X, nrm, with_h=ohead is not None or rhead is not None)
    L, comps = loss_ranker_sharp(cfg, bl, rl, dt, win); extra = {}
    if rhead is not None:
        out = rank2_loss(rhead(h).squeeze(-1), ordt[0], y_order(ordt[1], ordt[2]), int(a.rank2_k), float(a.rank2_ord_w))
        if out is not None:
            L = L + float(a.rank2_w) * out[0]; extra["L_rank2"] = float(out[1]); extra["L_rank2_ord"] = float(out[2])
    if ohead is not None:
        Lo, n = order_loss(ohead(h).squeeze(-1), *ordt, float(a.order_R))
        if Lo is not None:
            L = L + float(a.order_w) * Lo; extra["L_order"] = float(Lo); extra["n_order"] = float(n)
    if getattr(a, "rank_loss", False):
        assert bool(getattr(cfg, "sharp_score", False)), "--rank-loss: the score must be the sharp score"
        Lr = rank_loss(rk.score(bl, rl), d_tgt, int(a.rank_k), float(a.rank_T))
        if Lr is not None:
            L = L + float(a.rank_w) * Lr; extra["L_rank"] = float(Lr)
    comps["L_total"] = L
    return L, comps, extra


def phase_atomcache(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = P92.load(dev); ATOM.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(a.cache_dir).glob("*.npz")}
    ds = WaterBindDataset(cfg, split=a.split); sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time(); n = 0
    with torch.no_grad():
        for i in range(len(ds)):
            pid = ds.pdb_ids[i]
            if i % sn != sk or pid not in have or (ATOM / f"{pid}.npz").exists(): continue
            it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
            center, cb = m._center_batch(b); cond, _ = m._encode_cond(cb); af = cb["atom_feat"]
            assert cond["h_atom"].shape[0] == cond["atom_xyz"].shape[0] == af.shape[0], (cond["h_atom"].shape, cond["atom_xyz"].shape, af.shape)
            np.savez(ATOM / f"{pid}.npz", ha=cond["h_atom"].float().cpu().numpy().astype(np.float16), af=af.float().cpu().numpy().astype(np.float16),
                     atom_xyz=cond["atom_xyz"].float().cpu().numpy())
            n += 1
            if n % 200 == 0: print(f"  [atomcache {a.shard}] {n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[atomcache] shard {a.shard} DONE {n} ({time.time() - t0:.0f}s)", flush=True)


def phase_labels(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = P92.load(dev); LAB = Path(a.label_dir); LAB.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(a.cache_dir).glob("*.npz")}
    ds = WaterBindDataset(cfg, split=a.split); sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time(); n = 0; bad = 0
    for i in range(len(ds)):
        pid = ds.pdb_ids[i]
        if i % sn != sk or pid not in have or (LAB / f"{pid}.npz").exists(): continue
        it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
        _, cb = m._center_batch(b); water = cb["water_xyz"].float()
        wb, _ = R.bfac_of(pid); wbt = torch.tensor(wb, device=dev)
        wl = water[wbt < a.bfac_max]                                                   # the target rule of scripts/65 phase_cache
        zc = np.load(PROJECT_ROOT / "data/masif_water/clean_npz" / f"{pid}.npz")
        if a.targets == "all": wl = water
        elif a.edia_min > 0 and "water_edia" in zc.files and zc["water_edia"].shape[0] == water.shape[0]:
            ed = torch.tensor(zc["water_edia"].astype(np.float32), device=dev)
            wl = water[torch.where(torch.isfinite(ed), ed >= a.edia_min, wbt < a.bfac_max)]
        z = np.load(Path(a.cache_dir) / f"{pid}.npz"); X = torch.tensor(z["xyz"].astype(np.float32), device=dev)
        dn = torch.cdist(X, wl).min(1).values.cpu().numpy(); err = float(np.abs(dn - z["d_all" if a.targets == "all" else "d_near"].astype(np.float32)).max())
        if err > 0.05:                                                                 # fp16 cache: ~1e-2 at 10 A
            bad += 1; print(f"  [labels] {pid}: recomputed d_near differs from the cache by {err:.3f} A; skipped", flush=True); continue
        shell, share = winner_labels(X, wl, a.shell_b, 1.0, a.share_R, a.share_T)
        site = site_dist(X, wl, a.site_R) if wl.shape[0] else torch.full((X.shape[0],), 99.0, device=dev)
        from model.versions.dcc.losses import _hungarian                                 # the is_win rule of scripts/65 phase_cache
        win = torch.zeros(X.shape[0], device=dev)
        if wl.shape[0]:
            r, c = _hungarian(X, wl, cap=4.0); win[r[(X[r] - wl[c]).norm(dim=-1) <= 1.0]] = 1.0
        np.savez(LAB / f"{pid}.npz", shell=shell.cpu().numpy().astype(np.float16), share=share.cpu().numpy().astype(np.float16),
                 site=site.cpu().numpy().astype(np.float32), win=win.cpu().numpy().astype(np.float16))
        n += 1
        if n % 200 == 0: print(f"  [labels {a.shard}] {n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[labels] shard {a.shard} DONE {n}, mismatched {bad} ({time.time() - t0:.0f}s)", flush=True)


def phase_waters(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = P92.load(dev); WAT = Path(a.water_dir); WAT.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(a.cache_dir).glob("*.npz")}
    ds = WaterBindDataset(cfg, split=a.split); sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time(); n = 0; bad = 0
    for i in range(len(ds)):
        pid = ds.pdb_ids[i]
        if i % sn != sk or pid not in have or (WAT / f"{pid}.npz").exists(): continue
        it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
        _, cb = m._center_batch(b); water = cb["water_xyz"].float()
        wb, _ = R.bfac_of(pid); wb = np.asarray(wb, dtype=np.float32)
        z = np.load(Path(a.cache_dir) / f"{pid}.npz"); X = torch.tensor(z["xyz"].astype(np.float32), device=dev)
        if water.shape[0] == 0 or wb.shape[0] != water.shape[0] or "d_all" not in z.files:
            bad += 1; print(f"  [waters] {pid}: {water.shape[0]} waters, {wb.shape[0]} B values, d_all {'d_all' in z.files}; skipped", flush=True); continue
        err = float(np.abs(torch.cdist(X, water).min(1).values.cpu().numpy() - z["d_all"].astype(np.float32)).max())
        if err > 0.05:                                                                 # same check as phase_labels (fp16 cache)
            bad += 1; print(f"  [waters] {pid}: recomputed d_all differs from the cache by {err:.3f} A; skipped", flush=True); continue
        np.savez(WAT / f"{pid}.npz", xyz=water.cpu().numpy().astype(np.float32), b=wb)
        n += 1
        if n % 200 == 0: print(f"  [waters {a.shard}] {n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[waters] shard {a.shard} DONE {n}, skipped {bad} ({time.time() - t0:.0f}s)", flush=True)


def phase_train(a, dev):
    import numpy as np, torch
    from torch import optim
    m, cfg, R = P92.load(dev); torch.manual_seed(a.seed); np.random.seed(a.seed)
    paths = [p for p in sorted(Path(a.cache_dir).glob("*.npz")) if (P92.SURF / p.name).exists() and (ATOM / p.name).exists()]
    LAB = Path(a.label_dir)
    if a.label != "win" or a.dist_target != "near" or a.targets == "all": paths = [p for p in paths if (LAB / p.name).exists()]
    if a.n_train and a.n_train < len(paths):
        perm = np.random.RandomState(0).permutation(len(paths)); paths = [paths[i] for i in sorted(perm[: a.n_train])]
    WAT = Path(a.water_dir) if a.water_ctx else None
    if a.water_ctx: paths = [p for p in paths if (WAT / p.name).exists()]
    if a.order_target or a.rank2 or a.water_ctx:       # fail at start if the cloud cache lacks the order fields
        def _has(p):
            with np.load(p) as zz: return set(ORDER_KEYS) <= set(zz.files)
        bad = [p.name for p in paths if not _has(p)]
        if bad: raise SystemExit(f"--order-target / --rank2 / --water-ctx: {len(bad)}/{len(paths)} cache files lack {ORDER_KEYS} (e.g. {bad[0]}); "
                                 f"the cache must come from scripts/65 --phase cache")
    z0 = np.load(ATOM / paths[0].name); arm = Arm(a.arm, a.K, a.K_atom, z0["ha"].shape[1], z0["af"].shape[1], dev)
    rk = make_ranker(cfg, arm.dim + (N_SHELL if a.shell_feats else 0) + (N_WCTX if a.water_ctx else 0), dev, a.rk_layers)
    if a.rk_layers: print(f"[d8 train {a.tag}] ranker trunk: {len(rk.layers)} message-passing rounds (--rk-layers; the reference has {int(cfg.ranker_layers)})", flush=True)
    ohead = make_order_head(cfg, dev) if a.order_target else None
    rhead = make_rank_head(cfg, dev) if a.rank2 else None
    wro = build_water_readout(a.K_water, dev) if a.water_ctx else None
    if a.rank2 or a.water_ctx:
        print(f"[d8 train {a.tag}] rank2 {f'on (w {a.rank2_w}, k {a.rank2_k}, order pairs w {a.rank2_ord_w})' if a.rank2 else 'off'}, "
              f"water context {f'on (K {a.K_water}, {len(paths)} structures with waters)' if a.water_ctx else 'off'}", flush=True)
    print(f"[d8 train {a.tag}] targets {a.targets}, winner label {a.label}, distance target {a.dist_target}, shell features {'on' if a.shell_feats else 'off'}", flush=True)
    if a.order_target or a.rank_loss:
        print(f"[d8 train {a.tag}] order target {f'on (w {a.order_w}, R {a.order_R} A)' if a.order_target else 'off'}, "
              f"rank loss {f'on (w {a.rank_w}, T {a.rank_T}, k {a.rank_k})' if a.rank_loss else 'off'}", flush=True)
    params = list(rk.parameters()) + arm.parameters() + (list(ohead.parameters()) if ohead is not None else [])
    params += (list(rhead.parameters()) if rhead is not None else []) + (list(wro.parameters()) if wro is not None else []); steps = a.epochs * len(paths)
    print(f"[d8 train {a.tag}] arm={a.arm} K_surf={a.K} K_atom={a.K_atom} | {len(paths)} structures | ranker+readouts {sum(p.numel() for p in params) / 1e6:.3f}M | epochs {a.epochs}", flush=True)
    opt = optim.AdamW(params, lr=a.lr, weight_decay=1e-4); sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    out = Path(f"{a.ckpt_prefix}{a.tag}/best.pt"); out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        order = np.random.permutation(len(paths)); tl = {}; tx, nx = {}, {}; t0 = time.time(); rk.train(); arm.train()
        if ohead is not None: ohead.train()
        if rhead is not None: rhead.train()
        if wro is not None: wro.train()
        for idx in order:
            z = np.load(paths[idx]); s = np.load(P92.SURF / paths[idx].name); q = np.load(ATOM / paths[idx].name)
            T = lambda arr: torch.tensor(np.asarray(arr), device=dev, dtype=torch.float32)
            X = T(z["xyz"]); A = T(s["atom_xyz"])
            if q["ha"].shape[0] != A.shape[0]: continue
            extra = arm(X, T(s["surf"]), T(s["normal"]), T(s["hv"]), T(s["raw6"]), A, torch.tensor(s["atom_pol"], device=dev, dtype=torch.bool), T(q["ha"]), T(q["af"]))
            if a.shell_feats: extra = torch.cat([extra, shell_feats(X)], 1)
            win = T(z["is_win"]) if (a.label == "win" and a.targets != "all") else T(np.load(LAB / paths[idx].name)[a.label])
            dt = (T(z["d_all"] if a.targets == "all" else z["d_near"]) if a.dist_target == "near"
                  else T(np.load(LAB / paths[idx].name)[a.dist_target]))
            d_tgt = T(z["d_all"] if a.targets == "all" else z["d_near"]) if a.rank_loss else None     # own distance to the nearest target water
            ordt = (T(z["d_all"]), T(z["b_near"]), float(z["bmed"])) if (ohead is not None or rhead is not None) else None
            if wro is not None:
                wz = np.load(WAT / paths[idx].name); Wc = T(wz["xyz"])
                extra = torch.cat([extra, wro(X, sample_ctx(Wc, y_order(T(wz["b"]), float(z["bmed"])), X, T(z["d_all"])))], 1)
            L, comps, cx = ranker_loss(a, cfg, rk, ohead, torch.cat([T(z["feats"]), extra], 1), X, T(z["nrm"]), dt, win, d_tgt, ordt, rhead)
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
            for k, v in comps.items():
                if isinstance(v, float): tl[k] = tl.get(k, 0.0) + v
            for k, v in cx.items(): tx[k] = tx.get(k, 0.0) + v; nx[k] = nx.get(k, 0) + 1    # optional terms: mean over the structures that have them
        print(f"[d8 train {a.tag}] ep{ep} ({time.time() - t0:.0f}s) | " + " ".join(f"{k}={v / len(order):.3f}" for k, v in tl.items())
              + "".join(f" {k}={v / nx[k]:.3f}" for k, v in tx.items()) + "".join(f" n_{k}={nx[k]}" for k in tx if k.startswith("L_")), flush=True)
        ck = {"epoch": ep, "args": vars(a), "ranker": rk.state_dict(), "readout": arm.state(), "d_h": int(z0["ha"].shape[1]), "d_f": int(z0["af"].shape[1])}
        if ohead is not None: ck["order_head"] = ohead.state_dict()
        if rhead is not None: ck["rank_head"] = rhead.state_dict()
        if wro is not None: ck["water_readout"] = wro.state_dict()
        torch.save(ck, out)
        if a.keep_epochs: torch.save(ck, out.parent / f"ep{ep:02d}.pt")      # --keep-epochs: for epoch selection on held-out structures
    print(f"[d8 train {a.tag}] saved -> {out}" + (f" (+ ep00 .. ep{a.epochs - 1:02d}.pt)" if a.keep_epochs else ""), flush=True)


def score_parts(rk, bl, rl, cfg):
    """(--score-parts) the three terms of WaterRanker.score (sharp): ed = E[d] (A), pc = P(d <= cutoff), win = sigmoid(winner);
    score = 0.5 exp(-ed / 0.35) + 0.3 pc + 0.2 win. Stored so that they can be re-weighted without re-running the ranker."""
    import numpy as np, torch
    ed = torch.nan_to_num(rk.expected_dist(bl).clamp(min=0.0), nan=9.0)
    pc = torch.nan_to_num(rk._p_close_at(bl, float(getattr(cfg, "sharp_score_close_cutoff_A", 0.5))), nan=0.0)
    win = torch.nan_to_num(torch.sigmoid(rl.float()), nan=0.0)
    return {k: v.float().cpu().numpy().astype(np.float32) for k, v in (("ed", ed), ("pc", pc), ("win", win))}


def load_order_head(ck, cfg, dev):
    """the trained order head of a 110 checkpoint (--order-target), or None"""
    if "order_head" not in ck: return None
    oh = make_order_head(cfg, dev); oh.load_state_dict(ck["order_head"]); return oh.eval()


def phase_dump(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = P92.load(dev); rk0 = m.ranker.eval(); d1, d8 = {}, {}
    onet = None
    if a.order_out:                                     # also store the B-blind order head of the reference checkpoint (scripts/65)
        from model.versions.order import OrderNet
        ck0 = torch.load(P92.REF_CKPT, map_location="cpu", weights_only=False)
        if "order_state" not in ck0: raise SystemExit(f"--order-out: no order_state in {P92.REF_CKPT}")
        onet = OrderNet(cfg).to(dev).eval(); onet.load_state_dict(ck0["order_state"])
    for tag in [t for t in a.d1_tags.split(",") if t]:
        ck = torch.load(f"{a.d1_ckpt_prefix}{tag}/best.pt", map_location="cpu", weights_only=False); ar = ck["args"]
        ro = P92.build_readout(ar["readout"], ar["phys"], ar["K"], dev); rk = P92.make_ranker(cfg, ro, dev)
        ro.load_state_dict(ck["readout"]); rk.load_state_dict(ck["ranker"]); d1[tag] = (ro.eval(), rk.eval())
    for tag in [t for t in a.tags.split(",") if t]:
        ck = torch.load(f"{a.ckpt_prefix}{tag}/best.pt", map_location="cpu", weights_only=False); ar = ck["args"]
        sf = bool(ar.get("shell_feats", False))
        wc = bool(ar.get("water_ctx", False)); wro = None; rh = None
        arm = Arm(ar["arm"], ar["K"], ar["K_atom"], ck["d_h"], ck["d_f"], dev); rk = make_ranker(cfg, arm.dim + (N_SHELL if sf else 0) + (N_WCTX if wc else 0), dev, int(ar.get("rk_layers", 0) or 0))
        arm.load(ck["readout"]); rk.load_state_dict(ck["ranker"])
        if wc: wro = build_water_readout(int(ar.get("K_water", 8)), dev); wro.load_state_dict(ck["water_readout"]); wro.eval()
        if "rank_head" in ck: rh = make_rank_head(cfg, dev); rh.load_state_dict(ck["rank_head"]); rh.eval()
        oh = load_order_head(ck, cfg, dev)
        if oh is not None:
            print(f"[d8 dump] {tag}: trained order head (--order-target) -> key 'order' of preds/{a.pred_prefix}{tag}_{a.split}"
                  + (" (overrides the --order-out head for this tag)" if a.order_out else ""), flush=True)
        d8[tag] = (arm.eval(), rk.eval(), sf, oh, rh, wro)
    fracs = [float(x) for x in a.ctx_fracs.split(",") if x]
    ctx_keys = {tag: [f"{tag}p1"] + [f"{tag}c{int(round(100 * f)):02d}" for f in fracs] for tag, v in d8.items() if v[5] is not None}
    okeys = {tag: [(mo, f, f"{tag}{mo}{int(round(100 * f)):02d}") for mo, fs in (("o", a.ctx_oracle), ("r", a.ctx_oracle_rand)) for f in (float(x) for x in fs.split(",") if x)]
             for tag in ctx_keys}                       # (--ctx-oracle) pass 2 with true waters as context; empty lists when off
    outs = {k: PRED / f"{a.pred_prefix}{k}_{a.split}" for k in ["ref"] + list(d1) + [t for t in d8 if t not in ctx_keys] + sum(ctx_keys.values(), [])
            + [k for v in okeys.values() for _, _, k in v]}
    for o in outs.values(): o.mkdir(parents=True, exist_ok=True)
    ds = WaterBindDataset(cfg, split=a.split); sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            pid = ds.pdb_ids[i]
            if i % sn != sk or all((o / f"{pid}.npz").exists() for o in outs.values()): continue
            it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
            center, cb = m._center_batch(b); cond, _ = m._encode_cond(cb)
            X0 = m._emit(cond, cb, max_q=int(cfg.dcc_n_samples))
            if X0.shape[0] == 0: continue
            ro_ = m._rollout(X0, cond); Xall = ro_[0]; feats, nrm = m.ranker_features(Xall, ro_[1], ro_[2], cond)
            conf = {}; parts = {}; bl, rl = rk0(feats, Xall, nrm); conf["ref"] = torch.nan_to_num(rk0.score(bl, rl), nan=0.0)
            if a.score_parts: parts["ref"] = score_parts(rk0, bl, rl, cfg)
            af = cb.get("atom_feat"); apol = ((af[:, 1] > 0.5) | (af[:, 2] > 0.5)) if af is not None else torch.zeros(0, dtype=torch.bool, device=dev)
            r6 = torch.tensor(P92.raw6_of(pid), device=dev)
            sargs = (Xall.float(), cond["surface_xyz"].float(), cond["surface_normal"].float(), cond["h_v"].float(), r6, cond["atom_xyz"].float(), apol)
            for tag, (ro, rk) in d1.items():
                b2, r2 = rk(torch.cat([feats, ro(*sargs)], 1), Xall, nrm); conf[tag] = torch.nan_to_num(rk.score(b2, r2), nan=0.0)
            SF = None; ordk = {}; rnkk = {}; ctxk = {}
            for tag, (arm, rk, sf, oh, rh, wro) in d8.items():
                ex = arm(*sargs, cond["h_atom"].float(), af.float())
                if sf:
                    SF = shell_feats(Xall.float()) if SF is None else SF; ex = torch.cat([ex, SF], 1)
                if wro is not None:                     # pass 1 without context waters, then one pass per context fraction
                    b1, r1 = rk(torch.cat([feats, ex, wro(Xall.float(), None)], 1), Xall, nrm); c1 = torch.nan_to_num(rk.score(b1, r1), nan=0.0)
                    conf[ctx_keys[tag][0]] = c1
                    if a.score_parts: parts[ctx_keys[tag][0]] = score_parts(rk, b1, r1, cfg)
                    for f, key in zip(fracs, ctx_keys[tag][1:]):
                        C = peak_sites(Xall.float(), c1, int(round(f * cond["atom_xyz"].shape[0] / 8.0)), R=float(a.ctx_R))
                        b2, r2 = rk(torch.cat([feats, ex, wro(Xall.float(), C)], 1), Xall, nrm); conf[key] = torch.nan_to_num(rk.score(b2, r2), nan=0.0)
                        if a.score_parts: parts[key] = score_parts(rk, b2, r2, cfg)
                    if okeys[tag]:                      # oracle: a part of the true waters as the context (centred frame, as in training)
                        Wc = cb["water_xyz"].float(); wb = np.asarray(R.bfac_of(pid)[0], dtype=np.float32)
                        if Wc.shape[0] == 0 or wb.shape[0] != Wc.shape[0]:
                            print(f"  [d8 dump] {pid}: {Wc.shape[0]} waters, {wb.shape[0]} B values; no oracle context", flush=True)
                        else:
                            for mo, f, key in okeys[tag]:
                                C = Wc[torch.as_tensor(oracle_ctx_idx(wb, f, mo, pid), device=dev)]
                                b2, r2 = rk(torch.cat([feats, ex, wro(Xall.float(), C)], 1), Xall, nrm); conf[key] = torch.nan_to_num(rk.score(b2, r2), nan=0.0)
                                ctxk[key] = (C + center).float().cpu().numpy().astype(np.float32)
                    continue
                b2, r2, h2 = ranker_forward(rk, torch.cat([feats, ex], 1), Xall, nrm, with_h=oh is not None or rh is not None); conf[tag] = torch.nan_to_num(rk.score(b2, r2), nan=0.0)
                if oh is not None: ordk[tag] = oh(h2).squeeze(-1).float().cpu().numpy().astype(np.float32)
                if rh is not None: rnkk[tag] = rh(h2).squeeze(-1).float().cpu().numpy().astype(np.float32)
                if a.score_parts: parts[tag] = score_parts(rk, b2, r2, cfg)
            Pp = (Xall + center).float().cpu().numpy().astype(np.float32); W = b["water_xyz"].float().cpu().numpy().astype(np.float32)
            ex_ = {} if onet is None else {"order": onet(feats, Xall, nrm).float().cpu().numpy().astype(np.float32)}
            for k, o in outs.items():                   # a tag with a trained order head stores its own 'order'; others get the --order-out head (if any)
                if k not in conf: continue              # an oracle key of a structure without usable B values
                exk = {"order": ordk[k]} if k in ordk else ex_
                if k in ctxk: exk = {**exk, "ctx_xyz": ctxk[k]}
                if k in rnkk: exk = {**exk, "rank": rnkk[k]}
                np.savez_compressed(o / f"{pid}.npz", preds=Pp, conf=conf[k].float().cpu().numpy().astype(np.float32), water_xyz=W, **exk, **parts.get(k, {}))
            if i % 50 == sk: print(f"  [d8 dump {a.shard}] {i}/{len(ds)} {pid} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[d8 dump] shard {a.shard} DONE ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["atomcache", "train", "dump", "labels", "waters"])
    ap.add_argument("--cache-dir", default=str(DATA_ROOT / "cloud_cache")); ap.add_argument("--split", default="x27_sa")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", default="sa"); ap.add_argument("--tags", default=""); ap.add_argument("--arm", default="sa", choices=["sa", "a"])
    ap.add_argument("--K", type=int, default=32); ap.add_argument("--K-atom", dest="K_atom", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rk-layers", dest="rk_layers", type=int, default=0, help="train: message-passing rounds of the ranker trunk (0 = the reference's, 3); stored in the checkpoint and read back by dump and scripts/139")
    ap.add_argument("--keep-epochs", dest="keep_epochs", action="store_true", help="train: also save every epoch as epNN.pt beside best.pt (best.pt stays the last epoch)")
    ap.add_argument("--ref-ckpt", default="ckpts/ranker_ref/best.pt"); ap.add_argument("--surf-dir", default=str(DATA_ROOT / "surf_cache"))
    ap.add_argument("--atom-dir", default=str(DATA_ROOT / "atom_cache")); ap.add_argument("--ckpt-prefix", default="ckpts/atom_ranker_"); ap.add_argument("--pred-prefix", default="d8_")
    ap.add_argument("--d1-tags", default=""); ap.add_argument("--d1-ckpt-prefix", default="ckpts/surf_ranker_")
    ap.add_argument("--label", default="win", choices=["win", "shell", "share"]); ap.add_argument("--shell-feats", action="store_true")
    ap.add_argument("--label-dir", default=""); ap.add_argument("--shell-b", type=float, default=0.2)
    ap.add_argument("--share-R", type=float, default=1.5); ap.add_argument("--share-T", type=float, default=0.3)
    ap.add_argument("--dist-target", default="near", choices=["near", "site"]); ap.add_argument("--site-R", type=float, default=1.5)
    ap.add_argument("--score-parts", action="store_true", help="dump: also store the three score terms ed / pc / win per candidate")
    ap.add_argument("--targets", default="ranker", choices=["ranker", "all"]); ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--bfac-max", type=float, default=40.0); ap.add_argument("--edia-min", type=float, default=0.4)
    ap.add_argument("--order-out", action="store_true", help="dump: also store key 'order' (B-blind order head of --ref-ckpt, predicted log(B_w / median B_prot); low = ordered). "
                    "A tag trained with --order-target stores its own head's prediction instead")
    ap.add_argument("--order-target", action="store_true", help="train: extra head on the ranker node embedding predicting log(B_w / median B_prot) of the nearest "
                    "crystal water (cache keys b_near, bmed, d_all), Huber on candidates within --order-R; dump stores it as key 'order'")
    ap.add_argument("--order-w", type=float, default=0.5); ap.add_argument("--order-R", dest="order_R", type=float, default=1.5)
    ap.add_argument("--rank-loss", action="store_true", help="train: + within-structure pairwise loss on the ranker score: positives <= 0.5 A of a target water "
                    "(random <= rank-k), negatives > 1.0 A (top rank-k by score); mean softplus(-(s_pos - s_neg) / rank-T)")
    ap.add_argument("--rank-w", type=float, default=1.0); ap.add_argument("--rank-T", dest="rank_T", type=float, default=0.05); ap.add_argument("--rank-k", type=int, default=256)
    ap.add_argument("--rank2", action="store_true", help="train: + rank head with the second ranking loss (positives within 0.5 A of any crystal water, "
                    "weighted and paired by order; negatives > 1.5 A, hard + random); dump stores the logit as key 'rank'")
    ap.add_argument("--rank2-w", dest="rank2_w", type=float, default=1.0); ap.add_argument("--rank2-k", dest="rank2_k", type=int, default=256)
    ap.add_argument("--rank2-ord-w", dest="rank2_ord_w", type=float, default=0.5)
    ap.add_argument("--water-ctx", action="store_true", help="train: masked-water modelling, candidates read a random part of the crystal waters "
                    "(--water-dir from --phase waters); dump: two passes, tags <tag>p1 and <tag>cNN")
    ap.add_argument("--water-dir", default=""); ap.add_argument("--K-water", dest="K_water", type=int, default=8)
    ap.add_argument("--ctx-fracs", default="0.1,0.2,0.4", help="dump, --water-ctx tags: context sites of pass 2 = this fraction x heavy atoms / 8")
    ap.add_argument("--ctx-R", dest="ctx_R", type=float, default=1.5)
    ap.add_argument("--ctx-oracle", dest="ctx_oracle", default="", help="dump, --water-ctx tags: also pass 2 with this fraction of the TRUE waters "
                    "(lowest B first) as context -> <tag>oNN (oracle check)")
    ap.add_argument("--ctx-oracle-rand", dest="ctx_oracle_rand", default="", help="as --ctx-oracle with a random fraction -> <tag>rNN")
    a = ap.parse_args()
    if a.water_ctx and a.phase in ("train", "waters") and not a.water_dir: ap.error("--water-ctx / --phase waters need --water-dir")
    if a.phase == "waters" and not a.water_dir: ap.error("--phase waters needs --water-dir")
    global ATOM
    ATOM = Path(a.atom_dir); P92.SURF = Path(a.surf_dir); P92.REF_CKPT = a.ref_ckpt
    os.environ.setdefault("MASIF_WATER_PROJECT_ROOT", str(PROJECT_ROOT))
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    {"atomcache": phase_atomcache, "train": phase_train, "dump": phase_dump, "labels": phase_labels, "waters": phase_waters}[a.phase](a, dev)


if __name__ == "__main__":
    main()
