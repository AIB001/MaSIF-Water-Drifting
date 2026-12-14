"""Unified trainer. Dispatches model/loss/curriculum through the registry.

Run:  python scripts/train.py --version drift_gen --ckpt-dir ckpts/gen --run-name gen
"""
from __future__ import annotations
import argparse, math, shutil, signal, sys, time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .. import MaSIFWaterConfig, PROJECT_ROOT as _PR, registry
from .dataset import WaterBindDataset, masif_collate


# --------------------------------------------------------------------------- #
class EMA:
    def __init__(self, model, decay=0.9995, warmup=2000):
        self.decay, self.warmup = decay, warmup
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step)) if step < self.warmup else self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)
    def state_dict(self): return self.shadow
    def load_state_dict(self, sd): self.shadow = {k: v.clone() for k, v in sd.items()}
    class _Swap:
        def __init__(self, ema, model): self.ema, self.model = ema, model
        def __enter__(self):
            self.backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.ema.shadow)
        def __exit__(self, *a): self.model.load_state_dict(self.backup)
    def apply(self, model): return EMA._Swap(self, model)


def lr_at(step, total, base, warm, min_ratio=0.05):
    if step < warm:
        return base * step / max(1, warm)
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def to_device(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in b.items()}


@torch.no_grad()
def validate(model, loss_fn, spec, loader, cfg, device, epoch, max_n=None):
    model.eval()
    sums, n = {}, 0
    for i, batch in enumerate(loader):
        if max_n and i >= max_n:
            break
        b = to_device(batch, device)
        lam = spec.stage_lambdas(epoch, cfg) if spec.stage_lambdas else None
        out = model(b)
        _, comps = loss_fn(cfg, out, b, epoch, lam)
        for k, v in comps.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def eval_contract(model, loader, device, max_n=None):
    """Validation with the evaluation metric: model.predict() -> compute_metrics.

    Returns median cov@1.0 / prec@1.0 / matched_rmsd; used to select best.pt.
    """
    from .metrics import compute_metrics
    model.eval()
    covs, precs, rmsds = [], [], []
    n = 0
    for i, batch in enumerate(loader):
        if max_n and i >= max_n:
            break
        b = to_device(batch, device)
        pred = model.predict(b)
        px = pred["water_xyz"].detach().float().cpu().numpy()
        tx = b["water_xyz"].detach().float().cpu().numpy()
        m = compute_metrics(px, tx)
        covs.append(m["cov@1.0"]); precs.append(m["prec@1.0"])
        if not math.isnan(m["matched_rmsd"]):
            rmsds.append(m["matched_rmsd"])
        n += 1
    model.train()
    _med = lambda a: float(sorted(a)[len(a) // 2]) if a else 0.0
    return {
        "median_cov@1.0": _med(covs),
        "median_prec@1.0": _med(precs),
        "median_matched_rmsd": (_med(rmsds) if rmsds else float("nan")),
        "n_val": n,
    }


def build_config(args, spec) -> MaSIFWaterConfig:
    """MaSIFWaterConfig defaults <- version default_config <- CLI overrides."""
    overrides = dict(spec.default_config())
    # CLI options that map onto config fields; options left at None keep the
    # version's default_config value.
    for k in ("surface_layers", "surface_hidden", "patch_label_k", "vote_k_v",
              "vote_nll_warmup_epochs", "use_geodesic", "lr", "weight_decay", "grad_accum",
              "refine_rounds", "atom_hidden", "water_bfac_max", "water_edia_min"):
        v = getattr(args, k, None)
        if v is not None:
            overrides[k] = v
    for kv in (getattr(args, "set", None) or []):          # generic --set overrides, recorded in the checkpoint's cfg
        import ast
        k, v = kv.split("=", 1)
        if k not in MaSIFWaterConfig.__dataclass_fields__: raise SystemExit(f"--set: unknown config field {k}")
        try: overrides[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError): overrides[k] = v
    # dual-distance only meaningful with real geodesic edges
    if "encoder_dual_distance" in overrides:
        overrides["encoder_dual_distance"] = overrides["encoder_dual_distance"] and args.use_geodesic
    return MaSIFWaterConfig(**overrides)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, choices=registry.available(),
                    help="model version to train (registered in model.registry)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-subset", type=int, default=400)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--ckpt-dir", default="ckpts/run")
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-from", default="",
                    help="weights-only warm start: load model_state (strict=False); "
                         "optimizer/EMA/epoch start fresh. Ignored if --resume is set.")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--water-bfac-max", type=float, default=None,
                    help="data curation: drop training target waters with B-factor >= this (de-noise)")
    ap.add_argument("--water-edia-min", type=float, default=None,
                    help="target rule for entries with PDB-REDO density scores: keep waters with EDIA >= this instead of the B rule")
    # action="extend": repeated --set flags accumulate
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
                    help="further config overrides, e.g. --set atom_layers=5 atom_hidden=256 (values parsed as Python literals); "
                         "the flag may be repeated, all overrides apply")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="stop at the first epoch boundary after which another epoch would not fit into this many hours (0 = off)")
    ap.add_argument("--init-ema", action="store_true",
                    help="with --init-from: load the checkpoint's EMA weights (the ones every evaluation uses) instead of the raw weights")
    ap.add_argument("--stop-after-epoch", type=int, default=-1,
                    help="stop after this epoch index (0-based) while keeping the --epochs LR schedule (-1 = off)")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="stop at an epoch boundary when less than this many GB are free on the checkpoint disk (0 = off)")
    ap.add_argument("--val-split", default="val_final")
    ap.add_argument("--contract-subset", type=int, default=200,
                    help="eval-CONTRACT pass on at most this many structures of --val-split (default 200)")
    ap.add_argument("--val2-split", default="",
                    help="second validation list, scored after the first at every validation (lines VAL2 / VAL2-CONTRACT); never used "
                         "to select best.pt. Its contract pass takes min(--val2-subset, 200) structures (default: off)")
    ap.add_argument("--val2-subset", type=int, default=400)
    ap.add_argument("--train-split", default="train_final",
                    help="train split name under data/splits/ (e.g. train_x27)")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--surface-layers", type=int, default=4)
    # default None: the version's default_config (else the config default 128) applies
    ap.add_argument("--surface-hidden", type=int, default=None)
    ap.add_argument("--patch-label-k", type=int, default=8)
    ap.add_argument("--vote-k-v", type=int, default=8)
    ap.add_argument("--vote-nll-warmup-epochs", type=int, default=2)
    # default None -> the version's default_config applies unless set
    ap.add_argument("--refine-rounds", type=int, default=None,
                    help="equivariant refinement rounds (default from version's default_config)")
    ap.add_argument("--atom-hidden", type=int, default=None,
                    help="atom-encoder hidden width H_a (default from version's default_config)")
    ap.add_argument("--use-geodesic", action="store_true", default=True)
    ap.add_argument("--no-geodesic", dest="use_geodesic", action="store_false")
    ap.add_argument("--geo-coverage-min", type=float, default=0.0)
    args = ap.parse_args(argv)

    spec = registry.get(args.version)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    print(f"[train:{args.version}] device={device} bf16={use_bf16} geodesic={args.use_geodesic}", flush=True)

    cfg = build_config(args, spec)
    if args.set:                                          # log the --set values in effect
        print(f"[train:{args.version}] --set overrides in effect: "
              + ", ".join(f"{kv.split('=', 1)[0]}={getattr(cfg, kv.split('=', 1)[0])!r}" for kv in args.set), flush=True)
    loss_fn = spec.build_loss()

    ds_train = WaterBindDataset(cfg, args.train_split,
                                max_proteins=args.max_train if args.max_train > 0 else None)
    ds_val = WaterBindDataset(cfg, args.val_split)
    print(f"[train:{args.version}] train={len(ds_train)} val={len(ds_val)} "
          f"D_s={cfg.surface_emb_dim} params_cfg=ok", flush=True)

    if args.use_geodesic and args.geo_coverage_min > 0:
        geo_dir = _PR / cfg.data_root / cfg.geo_dirname
        have = sum((geo_dir / f"{p}.npz").exists() for p in ds_train.pdb_ids)
        frac = have / max(len(ds_train.pdb_ids), 1)
        print(f"[train:{args.version}] geo coverage {have}/{len(ds_train.pdb_ids)}={frac:.3f}", flush=True)
        if frac < args.geo_coverage_min:
            sys.exit(f"ABORT geo coverage {frac:.3f} < {args.geo_coverage_min}")

    tl = DataLoader(ds_train, batch_size=1, shuffle=True, num_workers=args.num_workers,
                    collate_fn=masif_collate, persistent_workers=args.num_workers > 0)
    vl = DataLoader(ds_val, batch_size=1, shuffle=False, num_workers=args.num_workers,
                    collate_fn=masif_collate, persistent_workers=args.num_workers > 0)
    vl2 = None
    if args.val2_split:                                   # second validation list (default off)
        ds_val2 = WaterBindDataset(cfg, args.val2_split); nw2 = min(args.num_workers, 4)
        vl2 = DataLoader(ds_val2, batch_size=1, shuffle=False, num_workers=nw2,
                         collate_fn=masif_collate, persistent_workers=nw2 > 0)
        print(f"[train:{args.version}] second validation list {args.val2_split}: {len(ds_val2)} structures "
              f"(VAL2 on the first {args.val2_subset}, VAL2-CONTRACT on the first {min(args.val2_subset, 200)})", flush=True)

    model = spec.build_model(cfg).to(device)
    print(f"[train:{args.version}] parameters: {model.num_parameters():,}", flush=True)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, decay=cfg.ema_decay, warmup=getattr(cfg, "ema_warmup_steps", 2000))

    steps_per_epoch = max(1, len(ds_train) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(2000, total_steps // 20)
    ckpt_dir = _PR / args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # best.pt: highest median cov@1.0 + prec@1.0 from eval_contract; lowest
    # validation L_total (best_val) when the metric pass is unavailable.
    start_epoch, global_step, best_val = 0, 0, float("inf")
    best_metric = float("-inf")
    val_metrics_holder: dict = {}
    if args.resume:
        rp = Path(args.resume);  rp = rp if rp.is_absolute() else _PR / rp
        if rp.exists():
            ck = torch.load(rp, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"]); optim.load_state_dict(ck["optim_state"])
            ema.load_state_dict(ck["ema_state"])
            start_epoch = ck["epoch"] + 1; global_step = ck["global_step"]
            best_val = ck.get("best_val", float("inf"))
            best_metric = ck.get("best_metric", float("-inf"))
            print(f"[train:{args.version}] resumed {rp} ep{start_epoch} step{global_step}", flush=True)
        else:
            print(f"[train:{args.version}] --resume {rp} missing, fresh", flush=True)
    elif args.init_from:
        ip = Path(args.init_from); ip = ip if ip.is_absolute() else _PR / ip
        if ip.exists():
            ck = torch.load(ip, map_location=device, weights_only=False)
            sd = (ck.get("ema_state") if getattr(args, "init_ema", False) and ck.get("ema_state") else ck.get("model_state", ck))
            res = model.load_state_dict(sd, strict=False)
            print(f"[train:{args.version}] init-from {ip} weights-only "
                  f"(missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}); "
                  f"optimizer/EMA/epoch fresh", flush=True)
            ema = EMA(model, decay=cfg.ema_decay, warmup=getattr(cfg, "ema_warmup_steps", 2000))
        else:
            print(f"[train:{args.version}] --init-from {ip} missing, fresh", flush=True)

    stop = {"flag": False}
    def _save(tag, epoch):
        torch.save({"epoch": epoch, "global_step": global_step, "best_val": best_val,
                    "best_metric": best_metric, "val_metrics": val_metrics_holder,
                    "model_state": model.state_dict(), "ema_state": ema.state_dict(),
                    "optim_state": optim.state_dict(), "cfg": cfg.__dict__,
                    "args": vars(args), "version": args.version}, ckpt_dir / f"{tag}.pt")
    def _h(sig, frame):
        print(f"\n[train:{args.version}] signal {sig} -> last.pt", flush=True)
        _save("last", max(start_epoch, 0)); stop["flag"] = True
    signal.signal(signal.SIGINT, _h); signal.signal(signal.SIGTERM, _h)

    autocast = ((lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
                if use_bf16 else (lambda: torch.amp.autocast("cpu", enabled=False)))
    print(f"[train:{args.version}] {args.epochs}ep × {len(ds_train)} steps/ep={steps_per_epoch}", flush=True)
    t0 = time.time(); n_skip = 0

    for epoch in range(start_epoch, args.epochs):
        if stop["flag"]:
            break
        model.train()
        # optional per-epoch hook (e.g. sigma_max curriculum, confidence warmup)
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        lam = spec.stage_lambdas(epoch, cfg) if spec.stage_lambdas else None
        print(f"[epoch {epoch}] lambdas={lam}", flush=True)
        ep_sums, ep_n = {}, 0; optim.zero_grad()
        for it, batch in enumerate(tl):
            b = to_device(batch, device)
            if not (torch.isfinite(b["surface_xyz"]).all() and torch.isfinite(b["surface_feat"]).all()
                    and torch.isfinite(b["surface_normal"]).all()):
                n_skip += 1; continue
            oom = False
            try:                                   # out of memory: skip the structure and count it
                with autocast():
                    out = model(b)
                    L, comps = loss_fn(cfg, out, b, epoch, lam)
                if not torch.isfinite(L):
                    n_skip += 1; optim.zero_grad(); continue
                (L / args.grad_accum).backward()
            except torch.cuda.OutOfMemoryError:
                oom = True                          # clean up OUTSIDE the except clause (the traceback pins tensors)
            if oom:
                n_oom = globals().get("_N_OOM", 0) + 1; globals()["_N_OOM"] = n_oom
                run = globals().get("_OOM_RUN", 0) + 1; globals()["_OOM_RUN"] = run
                ns = int(b["surface_xyz"].shape[0]); out = L = comps = b = None
                optim.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                print(f"  [OOM #{n_oom}] ep{epoch} it{it} n_surf={ns} skipped; allocated "
                      f"{torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
                if run >= 20:
                    raise RuntimeError("20 consecutive OOM skips: the GPU is too small or shared; aborting so that "
                                       "the run is not silently trained on a biased subset")
                continue
            globals()["_OOM_RUN"] = 0
            if (it + 1) % args.grad_accum == 0:
                for g in optim.param_groups:
                    g["lr"] = lr_at(global_step, total_steps, args.lr, warmup_steps)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                if not torch.isfinite(gn):
                    n_skip += 1; optim.zero_grad(); continue
                optim.step(); optim.zero_grad(); ema.update(model, global_step); global_step += 1
            ep_n += 1
            for k, v in comps.items():
                ep_sums[k] = ep_sums.get(k, 0.0) + float(v)
            if (it + 1) % args.log_every == 0:
                a = {k: v / ep_n for k, v in ep_sums.items()}
                msg = " ".join(f"{k}={a[k]:.3f}" for k in sorted(a) if k.startswith("L_") or k == "frac_pos")
                print(f"  ep{epoch} {it+1}/{len(ds_train)} {msg} "
                      f"lr={lr_at(global_step,total_steps,args.lr,warmup_steps):.2e} "
                      f"t={(time.time()-t0)/60:.1f}m", flush=True)
            if stop["flag"]:
                break
        ea = {k: v / max(ep_n, 1) for k, v in ep_sums.items()}
        msg = " ".join(f"{k}={ea[k]:.3f}" for k in sorted(ea))
        print(f"\n[epoch {epoch}] TRAIN {msg} [{(time.time()-t0)/60:.1f}m]", flush=True)
        # steps dropped since this process started
        print(f"[epoch {epoch}] steps skipped so far: non-finite {n_skip}, out of memory {globals().get('_N_OOM', 0)}", flush=True)
        _save("last", epoch)
        if (epoch + 1) % args.val_every == 0 and not stop["flag"]:
            tv0 = time.time()
            with ema.apply(model):
                val = validate(model, loss_fn, spec, vl, cfg, device, epoch, max_n=args.val_subset)
                # metric pass (predict + compute_metrics) on at most --contract-subset
                # structures; an exception is logged and does not stop training.
                vm = None
                try:
                    vm = eval_contract(model, vl, device,
                                       max_n=min(args.val_subset, args.contract_subset))
                except Exception as e:                                  # noqa: BLE001
                    print(f"[epoch {epoch}] eval_contract skipped: "
                          f"{type(e).__name__}: {e}", flush=True)
                tv1 = time.time(); val2 = vm2 = None
                if vl2 is not None:                       # second list: reported only, never selects best.pt
                    try:
                        val2 = validate(model, loss_fn, spec, vl2, cfg, device, epoch, max_n=args.val2_subset)
                        vm2 = eval_contract(model, vl2, device, max_n=min(args.val2_subset, 200))
                    except Exception as e:                              # noqa: BLE001
                        print(f"[epoch {epoch}] second validation list skipped: "
                              f"{type(e).__name__}: {e}", flush=True)
            if vl2 is not None:
                if val2 is not None:
                    print(f"[epoch {epoch}] VAL2(ema,{args.val2_subset},{args.val2_split}) "
                          + " ".join(f"{k}={val2[k]:.3f}" for k in sorted(val2)), flush=True)
                if vm2 is not None:
                    print(f"[epoch {epoch}] VAL2-CONTRACT cov@1.0={vm2['median_cov@1.0']:.3f} "
                          f"prec@1.0={vm2['median_prec@1.0']:.3f} rmsd={vm2['median_matched_rmsd']:.3f} "
                          f"score={vm2['median_cov@1.0'] + vm2['median_prec@1.0']:.3f} n={vm2['n_val']}", flush=True)
                print(f"[epoch {epoch}] validation time: first list {tv1 - tv0:.0f}s, "
                      f"second list {time.time() - tv1:.0f}s", flush=True)
            vL = val["L_total"]
            print(f"[epoch {epoch}] VAL(ema,{args.val_subset}) "
                  + " ".join(f"{k}={val[k]:.3f}" for k in sorted(val)), flush=True)
            if vm is not None:
                val_metrics_holder.clear(); val_metrics_holder.update(vm)
                score = vm["median_cov@1.0"] + vm["median_prec@1.0"]
                print(f"[epoch {epoch}] VAL-CONTRACT cov@1.0={vm['median_cov@1.0']:.3f} "
                      f"prec@1.0={vm['median_prec@1.0']:.3f} "
                      f"rmsd={vm['median_matched_rmsd']:.3f} score={score:.3f}", flush=True)
                if score > best_metric:
                    best_metric = score; _save("best", epoch)
                    print(f"[epoch {epoch}] new best (contract) score={score:.3f}", flush=True)
            elif vL < best_val:
                # contract unavailable -> fall back to L_total selection
                best_val = vL; _save("best", epoch)
                print(f"[epoch {epoch}] new best val={vL:.3f}", flush=True)
        if (epoch + 1) % args.ckpt_every == 0:
            _save(f"ep{epoch:03d}", epoch)
        # --max-hours: stop at an epoch boundary when another epoch would not fit, so last.pt is a complete epoch
        # (a SIGTERM mid-epoch saves that epoch as done and a resumed run skips its rest)
        if args.max_hours > 0 and not stop["flag"] and epoch + 1 < args.epochs:
            el = time.time() - t0; per = el / max(epoch - start_epoch + 1, 1)
            if el + 1.15 * per > args.max_hours * 3600:
                print(f"[train:{args.version}] --max-hours {args.max_hours}: stop after epoch {epoch} "
                      f"({el/3600:.2f} h elapsed, {per/3600:.2f} h per epoch); resume from last.pt", flush=True)
                break
        # --min-free-gb: stop at an epoch boundary (last.pt complete) before a checkpoint write can fail for lack of space
        if args.min_free_gb > 0 and not stop["flag"] and epoch + 1 < args.epochs:
            free_gb = shutil.disk_usage(ckpt_dir).free / 2**30
            if free_gb < args.min_free_gb:
                print(f"[train:{args.version}] --min-free-gb {args.min_free_gb}: {free_gb:.1f} GB free under {ckpt_dir}; "
                      f"stop after epoch {epoch}; resume from last.pt", flush=True)
                break
        # --stop-after-epoch: stop at a fixed epoch with the LR schedule of --epochs (resume from last.pt continues it)
        if args.stop_after_epoch >= 0 and epoch >= args.stop_after_epoch:
            print(f"[train:{args.version}] --stop-after-epoch {args.stop_after_epoch}: stop after epoch {epoch}; "
                  f"resume from last.pt", flush=True)
            break

    _save("last", min(args.epochs - 1, epoch if "epoch" in dir() else start_epoch))
    print(f"\n[train:{args.version}] DONE {(time.time()-t0)/3600:.2f}h best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
