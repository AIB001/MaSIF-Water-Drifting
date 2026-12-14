#!/usr/bin/env python3
"""92_patch_ranker.py — surface caches and a ranker that reads the surface patch under each candidate.

The reference ranker (scripts/65) sees the surface as the mean embedding of the 8 vertices nearest to a candidate. Here every
candidate reads the K vertices around it, each described by the learned vertex embedding and the six MaSIF input features
(Poisson-Boltzmann charge, hydrogen-bond potential, hydropathy, mean and Gaussian curvature, shape index), in the
geometry of the candidate (distance, height above the tangent plane of the vertex, lateral offset, normal agreement):
  --readout attn   multi-head attention over the patch with a geometric bias
  --readout harm   polar read-out: soft radial shells x angular harmonics around the candidate's foot normal;
                   |Fourier coefficient| for m = 1..3 is invariant to the choice of the tangent basis
  --readout none   no patch read-out
  --phys           also give the ranker the six features interpolated at the candidate and four contact descriptors
                   (polar atoms within 3.5 A, distance to the nearest polar atom, atoms within 4.5 and 6.0 A)
Clouds (cloud cache) and loss are those of scripts/65.

phases
  surfcache            vertices, normals, embedding, six features, atoms of every cached structure -> <surf-dir>/<pid>.npz
  train  --tag T       -> <ckpt-prefix><T>/best.pt
  dump   --tags T1,T2  one generator pass per structure; the reference ranker and every tagged ranker score the
                       same candidates -> preds/<pred-prefix>ref_<split>, preds/<pred-prefix><T>_<split>
"""
from __future__ import annotations
import argparse, importlib, os, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
DATA_ROOT = Path(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work")))
SURF = DATA_ROOT / "surf_cache"; PRED = DATA_ROOT / "preds"
# set from the command line in main() : --ref-ckpt, --surf-dir, --ckpt-prefix, --pred-prefix
REF_CKPT = "ckpts/ranker_ref/best.pt"; CKPT_PREFIX = "ckpts/surf_ranker_"; PRED_PREFIX = "d1_"; SURF_DIRNAME = "surfaces_npz_fc80"
MU6 = [-0.023, -0.030, -1.460, 0.066, -0.025, 0.061]; SD6 = [0.916, 0.283, 2.733, 0.276, 0.197, 0.410]
KEYS6 = ("feat_charge", "feat_hbond", "feat_hphob", "feat_curv_mean", "feat_curv_gauss", "feat_shape_idx")


def raw6_of(pid):
    import numpy as np
    s = np.load(PROJECT_ROOT / "data/masif_water" / SURF_DIRNAME / f"{pid}.npz", allow_pickle=True)   # the surfaces of the generator (cfg)
    raw = np.stack([s[k] for k in KEYS6], -1).astype(np.float32)
    return np.clip((raw - np.array(MU6, np.float32)) / np.array(SD6, np.float32), -5.0, 5.0)


def build_readout(mode, phys, K, dev):
    import torch, torch.nn as nn

    class Readout(nn.Module):
        def __init__(s):
            super().__init__()
            s.mode, s.phys, s.K = mode, phys, K
            s.pv = nn.Linear(256, 26); s.pr = nn.Linear(6, 6)                       # channels read from a vertex: 32
            s.geo = nn.Sequential(nn.Linear(16 + 4, 32), nn.SiLU(), nn.Linear(32, 32))
            if mode == "attn":
                s.att = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4))
                s.out = nn.Sequential(nn.Linear(4 * 64, 128), nn.SiLU(), nn.LayerNorm(128))
            elif mode == "harm":
                s.register_buffer("rc", torch.tensor([1.5, 3.0, 4.5, 6.0])); s.hproj = nn.Linear(32, 16)
                s.out = nn.Sequential(nn.Linear(16 * 4 * 4 + 16 * 4, 128), nn.SiLU(), nn.LayerNorm(128))
            s.dim = (128 if mode != "none" else 0) + (10 if phys else 0)

        def forward(s, X, V, Nv, hv, raw6, A, Apol):
            M = X.shape[0]; outs = []
            if s.mode != "none" or s.phys:
                idx = torch.cat([torch.cdist(X[i:i + 6000], V).topk(s.K, largest=False).indices for i in range(0, M, 6000)])   # [M,K]
                dx = V[idx] - X[:, None]; d = dx.norm(dim=-1).clamp_min(1e-4); nj = Nv[idx]
                h = -(dx * nj).sum(-1)                                              # height of the candidate above the tangent plane of vertex j
                lat = (d * d - h * h).clamp_min(0).sqrt(); n0 = Nv[idx[:, 0]]
                cnn = (nj * n0[:, None]).sum(-1); up = -(dx * n0[:, None]).sum(-1) / d
            if s.mode != "none":
                cen = torch.linspace(0.0, 8.0, 16, device=X.device)
                g = s.geo(torch.cat([torch.exp(-((d[..., None] - cen) ** 2) / (2 * 0.5 ** 2)), h[..., None] / 4.0, lat[..., None] / 6.0, cnn[..., None], up[..., None]], -1))
                val = torch.cat([s.pv(hv[idx].float()), s.pr(raw6[idx].float())], -1)                        # [M,K,32]
                if s.mode == "attn":
                    z = torch.cat([val, g], -1); w = torch.softmax(s.att(z), dim=1)                         # [M,K,4]
                    outs.append(s.out(torch.einsum("mkh,mkc->mhc", w, z).reshape(M, -1)))
                else:
                    # polar coordinates in the plane perpendicular to the foot normal, origin under the candidate
                    t1 = torch.linalg.cross(n0, torch.tensor([1.0, 0.0, 0.0], device=X.device).expand_as(n0))
                    bad = t1.norm(dim=-1) < 0.2
                    t1[bad] = torch.linalg.cross(n0[bad], torch.tensor([0.0, 1.0, 0.0], device=X.device).expand_as(n0[bad]))
                    t1 = t1 / t1.norm(dim=-1, keepdim=True); t2 = torch.linalg.cross(n0, t1)
                    px = (dx * t1[:, None]).sum(-1); py = (dx * t2[:, None]).sum(-1); rho = (px * px + py * py).sqrt(); th = torch.atan2(py, px)
                    wsh = torch.exp(-((rho[..., None] - s.rc) ** 2) / 2.0) * torch.exp(-(d[..., None] / 7.0) ** 2)     # [M,K,4] soft radial shells
                    wsh = wsh / wsh.sum(1, keepdim=True).clamp_min(1e-6)
                    f = s.hproj(val + g)                                                                       # [M,K,16]
                    feats = [torch.einsum("mks,mkc->msc", wsh, f)]                                             # m = 0
                    for m_ in (1, 2, 3):
                        re = torch.einsum("mks,mkc->msc", wsh * torch.cos(m_ * th)[..., None], f)
                        im = torch.einsum("mks,mkc->msc", wsh * torch.sin(m_ * th)[..., None], f)
                        feats.append((re * re + im * im + 1e-8).sqrt())
                    geo0 = torch.einsum("mks,mkc->msc", wsh, torch.stack([h / 4.0, cnn, up, d / 6.0], -1).repeat(1, 1, 4))   # shell means of the geometry
                    outs.append(s.out(torch.cat([torch.cat(feats, -1).reshape(M, -1), geo0.reshape(M, -1)], -1)))
            if s.phys:
                wi = torch.exp(-(d / 1.5) ** 2); wi = wi / wi.sum(1, keepdim=True).clamp_min(1e-6)
                r6 = (wi[..., None] * raw6[idx].float()).sum(1)                                              # the six features at the candidate
                if A.shape[0]:
                    da = torch.cat([torch.cdist(X[i:i + 6000], A) for i in range(0, M, 6000)])
                    dp = da[:, Apol] if Apol.any() else da[:, :0]
                    con = torch.stack([(dp < 3.5).float().sum(1) / 4.0, (dp.min(1).values if dp.shape[1] else torch.full((M,), 6.0, device=X.device)).clamp(max=6.0) / 6.0,
                                       (da < 4.5).float().sum(1) / 20.0, (da < 6.0).float().sum(1) / 40.0], -1)
                else:
                    con = torch.zeros(M, 4, device=X.device)
                outs.append(torch.cat([r6, con], -1))
            return torch.cat(outs, -1) if outs else X.new_zeros(M, 0)
    return Readout().to(dev)


def make_ranker(cfg, readout, dev):
    """the reference ranker architecture with a wider input layer"""
    import torch
    from model.versions.ranker.model import WaterRanker
    rk = WaterRanker(cfg).to(dev); lin = rk.node0[0]
    rk.node0[0] = torch.nn.Linear(lin.in_features + readout.dim, lin.out_features).to(dev)
    return rk


def load(dev):
    R = importlib.import_module("65_train_orderrank")
    m, cfg, ck = R.load_model(REF_CKPT, dev, strict_ranker=True)
    global SURF_DIRNAME; SURF_DIRNAME = os.environ.get("MASIF_SURF_DIRNAME") or cfg.surfaces_dirname   # as the loader (model/common/dataset.py)
    for p in m.parameters(): p.requires_grad_(False)
    return m, cfg, R


def phase_surfcache(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = load(dev); SURF.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in Path(a.cache_dir).glob("*.npz")}
    ds = WaterBindDataset(cfg, split=a.split); sk, sn = (int(x) for x in a.shard.split("/")); t0 = time.time(); n = 0
    with torch.no_grad():
        for i in range(len(ds)):
            pid = ds.pdb_ids[i]
            if i % sn != sk or pid not in have or (SURF / f"{pid}.npz").exists(): continue
            it = ds[i]; b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
            center, cb = m._center_batch(b); cond, _ = m._encode_cond(cb)
            af = cb.get("atom_feat")
            np.savez(SURF / f"{pid}.npz", surf=cond["surface_xyz"].float().cpu().numpy(), normal=cond["surface_normal"].float().cpu().numpy().astype(np.float16),
                     hv=cond["h_v"].float().cpu().numpy().astype(np.float16), raw6=raw6_of(pid).astype(np.float16),
                     atom_xyz=cond["atom_xyz"].float().cpu().numpy(), atom_pol=((af[:, 1] > 0.5) | (af[:, 2] > 0.5)).cpu().numpy() if af is not None else np.zeros(0, bool))
            n += 1
            if n % 200 == 0: print(f"  [surfcache {a.shard}] {n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[surfcache] shard {a.shard} DONE {n} ({time.time() - t0:.0f}s)", flush=True)


def phase_train(a, dev):
    import numpy as np, torch
    from torch import optim
    from model.versions.ranker.losses import loss_ranker_sharp
    m, cfg, R = load(dev); torch.manual_seed(a.seed); np.random.seed(a.seed)
    ro = build_readout(a.readout, a.phys, a.K, dev); rk = make_ranker(cfg, ro, dev)
    paths = [p for p in sorted(Path(a.cache_dir).glob("*.npz")) if (SURF / p.name).exists()]
    params = list(rk.parameters()) + list(ro.parameters()); steps = a.epochs * len(paths)
    print(f"[d1 train {a.tag}] readout={a.readout} phys={a.phys} K={a.K} | {len(paths)} structures | ranker+readout {sum(p.numel() for p in params) / 1e6:.3f}M | epochs {a.epochs}", flush=True)
    opt = optim.AdamW(params, lr=a.lr, weight_decay=1e-4); sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    out = Path(f"{CKPT_PREFIX}{a.tag}/best.pt"); out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        order = np.random.permutation(len(paths)); tl = {}; t0 = time.time(); rk.train(); ro.train()
        for idx in order:
            z = np.load(paths[idx]); s = np.load(SURF / paths[idx].name)
            T = lambda arr: torch.tensor(np.asarray(arr), device=dev, dtype=torch.float32)
            X = T(z["xyz"]); extra = ro(X, T(s["surf"]), T(s["normal"]), T(s["hv"]), T(s["raw6"]), T(s["atom_xyz"]), torch.tensor(s["atom_pol"], device=dev, dtype=torch.bool))
            bl, rl = rk(torch.cat([T(z["feats"]), extra], 1), X, T(z["nrm"]))
            L, comps = loss_ranker_sharp(cfg, bl, rl, T(z["d_near"]), T(z["is_win"]))
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step()
            for k, v in comps.items():
                if isinstance(v, float): tl[k] = tl.get(k, 0.0) + v
        print(f"[d1 train {a.tag}] ep{ep} ({time.time() - t0:.0f}s) | " + " ".join(f"{k}={v / len(order):.3f}" for k, v in tl.items()), flush=True)
        torch.save({"epoch": ep, "args": vars(a), "ranker": rk.state_dict(), "readout": ro.state_dict()}, out)
    print(f"[d1 train {a.tag}] saved -> {out}", flush=True)


def phase_dump(a, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    m, cfg, R = load(dev); rk0 = m.ranker.eval(); arms = {}
    for tag in [t for t in a.tags.split(",") if t]:
        ck = torch.load(f"{CKPT_PREFIX}{tag}/best.pt", map_location="cpu", weights_only=False); ar = ck["args"]
        ro = build_readout(ar["readout"], ar["phys"], ar["K"], dev); rk = make_ranker(cfg, ro, dev)
        ro.load_state_dict(ck["readout"]); rk.load_state_dict(ck["ranker"]); arms[tag] = (ro.eval(), rk.eval())
    outs = {k: PRED / f"{PRED_PREFIX}{k}_{a.split}" for k in ["ref"] + list(arms)}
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
            conf = {}; bl, rl = rk0(feats, Xall, nrm); conf["ref"] = torch.nan_to_num(rk0.score(bl, rl), nan=0.0)
            af = cb.get("atom_feat"); apol = ((af[:, 1] > 0.5) | (af[:, 2] > 0.5)) if af is not None else torch.zeros(0, dtype=torch.bool, device=dev)
            r6 = torch.tensor(raw6_of(pid), device=dev)
            for tag, (ro, rk) in arms.items():
                ex = ro(Xall.float(), cond["surface_xyz"].float(), cond["surface_normal"].float(), cond["h_v"].float(), r6, cond["atom_xyz"].float(), apol)
                b2, r2 = rk(torch.cat([feats, ex], 1), Xall, nrm); conf[tag] = torch.nan_to_num(rk.score(b2, r2), nan=0.0)
            Pp = (Xall + center).float().cpu().numpy().astype(np.float32); W = b["water_xyz"].float().cpu().numpy().astype(np.float32)
            for k, o in outs.items(): np.savez_compressed(o / f"{pid}.npz", preds=Pp, conf=conf[k].float().cpu().numpy().astype(np.float32), water_xyz=W)
            if i % 50 == sk: print(f"  [d1 dump {a.shard}] {i}/{len(ds)} {pid} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[d1 dump] shard {a.shard} DONE ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["surfcache", "train", "dump"])
    ap.add_argument("--cache-dir", default=str(DATA_ROOT / "cloud_cache")); ap.add_argument("--split", default="x27_sa")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--tag", default="attn"); ap.add_argument("--tags", default="")
    ap.add_argument("--readout", default="attn", choices=["attn", "harm", "none"]); ap.add_argument("--phys", action="store_true")
    ap.add_argument("--K", type=int, default=32); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref-ckpt", default="ckpts/ranker_ref/best.pt", help="full model (generator + trained ranker) whose clouds and ranker are the reference")
    ap.add_argument("--surf-dir", default=str(DATA_ROOT / "surf_cache")); ap.add_argument("--ckpt-prefix", default="ckpts/surf_ranker_")
    ap.add_argument("--pred-prefix", default="d1_")
    a = ap.parse_args()
    global SURF, REF_CKPT, CKPT_PREFIX, PRED_PREFIX
    SURF = Path(a.surf_dir); REF_CKPT = a.ref_ckpt; CKPT_PREFIX = a.ckpt_prefix; PRED_PREFIX = a.pred_prefix
    os.environ.setdefault("MASIF_WATER_PROJECT_ROOT", str(PROJECT_ROOT))
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    {"surfcache": phase_surfcache, "train": phase_train, "dump": phase_dump}[a.phase](a, dev)


if __name__ == "__main__":
    main()
