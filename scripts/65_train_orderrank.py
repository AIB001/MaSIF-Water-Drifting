#!/usr/bin/env python3
"""65_train_orderrank.py — candidate clouds of a frozen generator, reference ranker and B-factor-blind order head.

  --phase cache : frozen generator -> candidate cloud cache <cache-dir>/<pid>.npz (shardable with --shard k/n)
  --phase train : train WaterRanker (sharp loss) and OrderNet on the cache -> --out
  --phase dump  : generator + ranker + order head on a split -> per-protein clouds for scripts/64

Cache keys: feats, xyz, nrm (ranker inputs), is_win (Hungarian winner within 1 A), and
  d_near : distance to the nearest target water (B < bfac_max, or EDIA >= edia_min where available)
  d_all  : distance to the nearest true water of any B (order-head mask)
  b_near : B-factor of that nearest water;  bmed: median protein-atom B
The order target is log(b_near / bmed) (relative order, predicted from B-blind inputs).
"""
from __future__ import annotations
import argparse, dataclasses, os, re, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


SLICES = dict(ctx=(0, 256), agree=(256, 259), tvar=(259, 260), geom=(260, 263))   # ranker feature layout (see ranker_features)


def drop_cols(feats, drop):
    """zero the named input groups (--drop); feats is a torch tensor [M, 263]"""
    for g in [d for d in (drop or "").split(",") if d]:
        a, b = SLICES[g]; feats[:, a:b] = 0.0
    return feats


def build_cfg(ckcfg, **ov):
    from model import MaSIFWaterConfig
    fields = {f.name for f in dataclasses.fields(MaSIFWaterConfig)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ckcfg.items() if k in fields}
    kw.update(ov); return MaSIFWaterConfig(**kw)


def load_model(ckpt, dev, build_version=None, gen_k=6, clash=2.2, strict_ranker=False, hbgeo=False):
    import torch, model as M
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if build_version is None:   # A drifting (one-step) model must not be rebuilt as the flow class (10-step ODE rollout)
        _c = ck.get("cfg") or {}
        build_version = "drift_core" if (_c.get("_use_drift_gen") or _c.get("_use_drift")) else "base_core"
    ov = {"_use_ranker_gen": False, "_use_hbond": True, "sharp_score": True, "flow_K": gen_k,
          "ranker_clash_distance_A": clash}
    if hbgeo: ov["hbgeo_feats"] = True        # ranker input + 4 explicit H-bond geometry features (donor/acceptor distance, cone cosine)
    cfg = build_cfg(ck["cfg"], **ov)
    sd = ck.get("ema_state") or ck.get("model_state")
    nl = [int(mm.group(1)) for k in sd if (mm := re.match(r"surface_encoder\.layers\.(\d+)\.", k))]
    cfg.surface_layers = (max(nl) + 1) if nl else 1
    cfg.water_bfac_max = 0.0
    m = M.registry.get(build_version).build_model(cfg).to(dev)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("ranker.")]
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    if strict_ranker:
        assert not missing, missing[:5]
    return m.eval(), cfg, ck


def cloud(m, b, cfg):
    """generator rollout + invariant ranker features in the CENTERED frame."""
    center, cb = m._center_batch(b)
    cond, _ = m._encode_cond(cb)
    X0 = m._emit(cond, cb, max_q=int(cfg.dcc_n_samples))
    if X0.shape[0] == 0:
        return None
    ro = m._rollout(X0, cond)
    Xall, draws, tvar = ro[0], ro[1], ro[2]
    feats, nrm = m.ranker_features(Xall, draws, tvar, cond)
    return center, cb, Xall, feats, nrm


def bfac_of(pid):
    import numpy as np
    z = np.load(PROJECT_ROOT / "data/masif_water/clean_npz" / f"{pid}.npz")
    wb = z["water_bfac"].astype(np.float32)
    pb = z["prot_bfac"].astype(np.float32)
    het = z["prot_is_het"].astype(bool) if "prot_is_het" in z.files else np.zeros(len(pb), bool)
    pb = pb[~het] if (~het).sum() > 10 else pb
    return wb, float(np.median(pb))


def phase_cache(args, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    from model.versions.dcc.losses import _hungarian
    m, cfg, _ = load_model(args.gen_ckpt, dev, gen_k=args.gen_k, clash=args.clash, hbgeo=args.hbgeo)
    cdir = Path(args.cache_dir); cdir.mkdir(parents=True, exist_ok=True)
    ds = WaterBindDataset(cfg, split=args.split, max_proteins=(args.n or None))
    sk, sn = (int(x) for x in args.shard.split("/"))
    t0 = time.time(); done = 0
    with torch.no_grad():
        for i in range(len(ds)):
            if i % sn != sk: continue
            if (cdir / f"{ds.pdb_ids[i]}.npz").exists(): continue      # skip finished entries before loading the structure
            it = ds[i]; pid = it["pdb_id"]; cp = cdir / f"{pid}.npz"
            if cp.exists(): continue
            try:
                wb, bmed = bfac_of(pid)
            except Exception:
                continue
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
            out = cloud(m, b, cfg)
            if out is None: continue
            _, cb, Xall, feats, nrm = out
            water = cb["water_xyz"].float()
            if water.shape[0] == 0 or wb.shape[0] != water.shape[0] or bmed <= 0: continue
            wbt = torch.tensor(wb, device=dev)
            dall, iall = torch.cdist(Xall, water).min(1)
            b_near = wbt[iall]
            wl = water[wbt < args.bfac_max]
            if args.edia_min > 0:          # re-refined entries: density-supported waters as ranker targets (the rule of cfg.water_edia_min)
                zc = np.load(PROJECT_ROOT / "data/masif_water/clean_npz" / f"{pid}.npz")
                if "water_edia" in zc.files and zc["water_edia"].shape[0] == water.shape[0]:
                    ed = torch.tensor(zc["water_edia"].astype(np.float32), device=dev)
                    wl = water[torch.where(torch.isfinite(ed), ed >= args.edia_min, wbt < args.bfac_max)]
            if wl.shape[0] == 0: continue
            d_near = torch.cdist(Xall, wl).min(1).values
            is_win = torch.zeros(Xall.shape[0], device=dev)
            r, c = _hungarian(Xall, wl, cap=4.0)
            md = (Xall[r] - wl[c]).norm(dim=-1)
            is_win[r[md <= 1.0]] = 1.0
            f16 = lambda t: t.cpu().numpy().astype(np.float16)
            np.savez(cp, feats=f16(feats), xyz=f16(Xall), nrm=f16(nrm), d_near=f16(d_near),
                     is_win=f16(is_win), d_all=f16(dall), b_near=f16(b_near.clamp(max=500)),
                     bmed=np.float32(bmed))
            done += 1
            if done % 25 == 0:
                print(f"  [cache shard {args.shard}] {done} done, i={i}/{len(ds)} {pid} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[cache] shard {args.shard} DONE {done} new ({time.time()-t0:.0f}s)", flush=True)


def y_order(b_near, bmed):
    import torch
    return torch.log(b_near.clamp(min=2.0) / max(bmed, 1.0)).clamp(-2.5, 2.5)


def phase_train(args, dev):
    import numpy as np, torch
    from torch import optim
    from model.versions.ranker.losses import loss_ranker_sharp
    from model.versions.order import OrderNet
    m, cfg, _ = load_model(args.gen_ckpt, dev, gen_k=args.gen_k, clash=args.clash, hbgeo=args.hbgeo)
    for n, p in m.named_parameters():
        p.requires_grad_(n.startswith("ranker."))
    rk = m.ranker
    rparams = [p for p in rk.parameters()]
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    onet = OrderNet(cfg).to(dev)
    paths = sorted(Path(args.cache_dir).glob("*.npz"))
    if args.n:                                   # random subset (seeded), not the alphabetically first entries
        rs = np.random.default_rng(args.subset_seed); paths = [paths[i] for i in sorted(rs.choice(len(paths), min(args.n, len(paths)), replace=False))]
    print(f"[train] {len(paths)} cached proteins | ranker {sum(p.numel() for p in rparams)/1e6:.3f}M | epochs {args.epochs}", flush=True)
    steps = args.epochs * len(paths)
    opt = optim.AdamW(rparams, lr=args.lr, weight_decay=1e-4)
    oopt = optim.AdamW(onet.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    osch = optim.lr_scheduler.OneCycleLR(oopt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    for ep in range(args.epochs):
        order = np.random.permutation(len(paths)); tl = {}; t0 = time.time()
        rk.train(); onet.train()
        for idx in order:
            z = np.load(paths[idx])
            T = lambda k: torch.tensor(z[k], device=dev, dtype=torch.float32)
            feats, xyz, nrm = drop_cols(T("feats"), args.drop), T("xyz"), T("nrm")
            bin_logits, rep_logit = rk(feats, xyz, nrm)
            L, comps = loss_ranker_sharp(cfg, bin_logits, rep_logit, T("d_near"), T("is_win"))
            opt.zero_grad(); L.backward()
            torch.nn.utils.clip_grad_norm_(rparams, 1.0); opt.step(); sch.step()
            mask = T("d_all") <= args.order_radius
            if int(mask.sum()) > 8:
                y = y_order(T("b_near"), float(z["bmed"]))
                yp = onet(feats, xyz, nrm)
                Lo = torch.nn.functional.smooth_l1_loss(yp[mask], y[mask], beta=0.5)
                oopt.zero_grad(); Lo.backward()
                torch.nn.utils.clip_grad_norm_(onet.parameters(), 1.0); oopt.step()
                tl["L_order"] = tl.get("L_order", 0.0) + float(Lo)
            osch.step()
            for k, v in comps.items():
                if isinstance(v, float): tl[k] = tl.get(k, 0.0) + v
        n = len(order)
        print(f"[train] ep{ep} ({time.time()-t0:.0f}s) | " + " ".join(f"{k}={v/n:.3f}" for k, v in tl.items()), flush=True)
        outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)
        sd = m.state_dict()
        torch.save({"epoch": ep, "version": "base_core", "cfg": dataclasses.asdict(cfg),
                    "args": vars(args), "model_state": sd, "ema_state": sd,
                    "order_state": onet.state_dict(), "best_metric": 0.0, "val_metrics": {}}, outp)
    print(f"[train] saved -> {args.out}", flush=True)


def phase_dump(args, dev):
    import numpy as np, torch
    from model.common.dataset import WaterBindDataset
    from model.versions.order import OrderNet
    m, cfg, ck = load_model(args.ckpt, dev, gen_k=args.gen_k, clash=args.clash, strict_ranker=True)
    drop = (ck.get("args") or {}).get("drop", "") or ""
    print(f"[dump] ranker input groups zeroed: {drop or 'none'}", flush=True)
    onet = None
    if "order_state" in ck:
        onet = OrderNet(cfg).to(dev).eval(); onet.load_state_dict(ck["order_state"])
    out = Path(args.dump_out); out.mkdir(parents=True, exist_ok=True)
    ds = WaterBindDataset(cfg, split=args.split, max_proteins=(args.n or None))
    sk, sn = (int(x) for x in args.shard.split("/"))
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            if i % sn != sk: continue
            it = ds[i]; pid = it["pdb_id"]; f = out / f"{pid}.npz"
            if f.exists(): continue
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in it.items()}
            o = cloud(m, b, cfg)
            if o is None: continue
            center, cb, Xall, feats, nrm = o
            feats = drop_cols(feats, drop)
            bl, rl = m.ranker(feats, Xall, nrm)
            conf = torch.nan_to_num(m.ranker.score(bl, rl), nan=0.0)
            sv = dict(preds=(Xall + center).float().cpu().numpy().astype(np.float32),
                      conf=conf.float().cpu().numpy().astype(np.float32),
                      water_xyz=b["water_xyz"].float().cpu().numpy().astype(np.float32))
            if onet is not None:
                sv["order"] = onet(feats, Xall, nrm).float().cpu().numpy().astype(np.float32)
            np.savez_compressed(f, **sv)
            if i % 50 == sk:
                print(f"  [dump {args.shard}] {i}/{len(ds)} {pid} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[dump] shard {args.shard} DONE ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["cache", "train", "dump"])
    ap.add_argument("--gen-ckpt", default="ckpts/generator/best.pt")
    ap.add_argument("--ckpt", default="ckpts/ranker_ref/best.pt")
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work")), "cloud_cache"))
    ap.add_argument("--split", default="x27_sa")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gen-k", type=int, default=6)
    ap.add_argument("--clash", type=float, default=2.2)
    ap.add_argument("--bfac-max", type=float, default=40.0)
    ap.add_argument("--edia-min", type=float, default=0.0, help="cache: on entries with PDB-REDO density scores the ranker targets are the waters with EDIA >= this (0 = B rule everywhere)")
    ap.add_argument("--order-radius", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop", default="", help="comma list of ranker input groups to zero: ctx,agree,tvar,geom")
    ap.add_argument("--subset-seed", type=int, default=0, help="seed of the random subset taken with --n in the train phase")
    ap.add_argument("--hbgeo", action="store_true", help="cache/train: add explicit H-bond geometry features to the ranker input")
    ap.add_argument("--out", default="ckpts/ranker_ref/best.pt")
    ap.add_argument("--dump-out", default=os.path.join(os.environ.get("MW_DATA_ROOT", str(PROJECT_ROOT / "work")), "preds", "rank_dump"))
    args = ap.parse_args()
    os.environ.setdefault("MASIF_WATER_PROJECT_ROOT", str(PROJECT_ROOT))
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    {"cache": phase_cache, "train": phase_train, "dump": phase_dump}[args.phase](args, dev)


if __name__ == "__main__":
    main()
