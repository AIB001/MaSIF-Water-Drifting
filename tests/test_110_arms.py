"""CPU tests of the default-off options of scripts/110 (--order-target, --rank-loss), on tiny synthetic caches.

  python tests/test_110_arms.py

(a) options off: ranker_loss == loss_ranker_sharp exactly; phase_train with the optimiser frozen gives a bit-identical loss trace on
    repeated runs of scripts/110, and trained weights agree within CPU run-to-run noise (backward is not bit-deterministic);
(b) each option on: finite loss, gradients into the new head / ranker, masking (no order term without a candidate within
    order-R, no rank term without positives or negatives), missing cache keys fail at start;
(c) dump side: the trained head is restored from the checkpoint and gives one 'order' value per candidate.
"""
from __future__ import annotations
import importlib, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
S110 = importlib.import_module("110_atom_readout_ranker")
P92 = importlib.import_module("92_patch_ranker")
from model import MaSIFWaterConfig                                    # noqa: E402
from model.versions.ranker.losses import loss_ranker_sharp                 # noqa: E402

CFG = MaSIFWaterConfig(sharp_score=True)
OFF = SimpleNamespace(order_target=False, rank_loss=False)


def cfg_in_dim():
    return int(CFG.surface_hidden) + len(CFG.ranker_agree_radii) + 1 + 3


def toy(M=300, nW=6, seed=0):
    g = np.random.default_rng(seed)
    X = g.uniform(-6, 6, (M, 3)).astype(np.float32); W = g.uniform(-5, 5, (nW, 3)).astype(np.float32)
    X[:nW] = W + g.normal(0, 0.15, (nW, 3))                           # a few candidates near the waters
    D = np.linalg.norm(X[:, None] - W[None], axis=-1); dall = D.min(1); iall = D.argmin(1)
    bw = g.uniform(8, 80, nW).astype(np.float32); tgt = bw < 40
    dnear = D[:, tgt].min(1) if tgt.any() else np.full(M, 9.0, np.float32)
    win = np.zeros(M, np.float32); win[np.unique(D[:, tgt].argmin(0))] = 1.0
    nrm = g.normal(size=(M, 3)).astype(np.float32); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return dict(feats=g.normal(size=(M, cfg_in_dim())).astype(np.float16), xyz=X.astype(np.float16), nrm=nrm.astype(np.float16),
                d_near=dnear.astype(np.float16), is_win=win.astype(np.float16), d_all=dall.astype(np.float16),
                b_near=bw[iall].astype(np.float16), bmed=np.float32(25.0))


def tt(z, k): return torch.tensor(np.asarray(z[k]), dtype=torch.float32)


def make_rk(dim=0, seed=0):
    torch.manual_seed(seed); return S110.make_ranker(CFG, dim, "cpu")


# ------------------------------------------------------------------ (a) options off = loss_ranker_sharp
def test_off_equals_sharp_loss():
    z = toy(); rk = make_rk()
    x, X, n, dt, win = tt(z, "feats"), tt(z, "xyz"), tt(z, "nrm"), tt(z, "d_near"), tt(z, "is_win")
    L0, c0 = loss_ranker_sharp(CFG, *rk(x, X, n), dt, win)
    L1, c1, ex = S110.ranker_loss(OFF, CFG, rk, None, x, X, n, dt, win)
    assert torch.equal(L0, L1) and not ex, (float(L0), float(L1), ex)
    assert {k: v for k, v in c0.items() if k != "L_total"} == {k: v for k, v in c1.items() if k != "L_total"}
    print(f"PASS test_off_equals_sharp_loss  (L = {float(L1):.6f})")


# ------------------------------------------------------------------ (b) each option on
def test_order_head():
    z = toy(); rk = make_rk(); oh = S110.make_order_head(CFG, "cpu")
    a = SimpleNamespace(order_target=True, order_w=0.5, order_R=1.5, rank_loss=False)
    x, X, n, dt, win = tt(z, "feats"), tt(z, "xyz"), tt(z, "nrm"), tt(z, "d_near"), tt(z, "is_win")
    ordt = (tt(z, "d_all"), tt(z, "b_near"), float(z["bmed"]))
    L, _, ex = S110.ranker_loss(a, CFG, rk, oh, x, X, n, dt, win, None, ordt)
    assert torch.isfinite(L) and "L_order" in ex and ex["n_order"] == float((ordt[0] <= 1.5).sum()), ex
    L0, _ = loss_ranker_sharp(CFG, *rk(x, X, n), dt, win)
    assert abs(float(L) - float(L0) - 0.5 * ex["L_order"]) < 1e-5
    L.backward()
    assert oh[0].weight.grad is not None and oh[0].weight.grad.abs().sum() > 0
    assert rk.node0[0].weight.grad.abs().sum() > 0
    # gradient of the order term alone reaches the shared trunk
    rk.zero_grad(); oh.zero_grad()
    bl, rl, h = S110.ranker_forward(rk, x, X, n, with_h=True)
    Lo, _ = S110.order_loss(oh(h).squeeze(-1), *ordt, 1.5); Lo.backward()
    assert rk.layers[0].msg[0].weight.grad.abs().sum() > 0
    # embedding hook gives the input of bin_head and leaves no hook behind
    assert torch.allclose(rk.bin_head(h), bl) and len(rk.bin_head._forward_pre_hooks) == 0
    # masking: no candidate within order-R -> no order term
    far = (torch.full_like(ordt[0], 5.0), ordt[1], ordt[2])
    rk.zero_grad(); oh.zero_grad()
    L2, _, ex2 = S110.ranker_loss(a, CFG, rk, oh, x, X, n, dt, win, None, far)
    assert "L_order" not in ex2 and torch.equal(L2, loss_ranker_sharp(CFG, *rk(x, X, n), dt, win)[0])
    L2.backward(); assert oh[0].weight.grad is None
    # label = scripts/65 y_order
    y = S110.y_order(torch.tensor([1.0, 3.0, 25.0, 250.0, 1e4]), 25.0)   # B floored at 2, y clamped to [-2.5, 2.5]
    assert torch.allclose(y, torch.tensor([-2.5, np.log(3 / 25), 0.0, np.log(10.0), 2.5], dtype=torch.float32))
    print(f"PASS test_order_head  (L_order = {ex['L_order']:.4f} on {int(ex['n_order'])} candidates)")


def test_rank_loss():
    z = toy(); rk = make_rk()
    a = SimpleNamespace(order_target=False, rank_loss=True, rank_w=1.0, rank_T=0.05, rank_k=256)
    x, X, n, dt, win = tt(z, "feats"), tt(z, "xyz"), tt(z, "nrm"), tt(z, "d_near"), tt(z, "is_win")
    L, _, ex = S110.ranker_loss(a, CFG, rk, None, x, X, n, dt, win, dt)
    assert torch.isfinite(L) and "L_rank" in ex, ex
    L.backward(); assert rk.node0[0].weight.grad.abs().sum() > 0 and rk.rep_head.weight.grad.abs().sum() > 0
    # formula on a hand example: k = 2 keeps the two best negatives
    s = torch.tensor([0.9, 0.5, 0.8, 0.7, 0.1]); d = torch.tensor([0.1, 0.3, 2.0, 3.0, 4.0])
    ref = torch.nn.functional.softplus(-(torch.tensor([0.9, 0.5])[:, None] - torch.tensor([0.8, 0.7])[None]) / 0.05).mean()
    assert torch.allclose(S110.rank_loss(s, d, 2, 0.05), ref)
    # 0.5 < d <= 1.0 is neither positive nor negative
    assert torch.allclose(S110.rank_loss(torch.cat([s, torch.tensor([0.99])]), torch.cat([d, torch.tensor([0.8])]), 2, 0.05), ref)
    # skip: no positives / no negatives
    assert S110.rank_loss(s, torch.full_like(d, 3.0), 2, 0.05) is None and S110.rank_loss(s, torch.full_like(d, 0.2), 2, 0.05) is None
    L2, _, ex2 = S110.ranker_loss(a, CFG, rk, None, x, X, n, dt, win, torch.full_like(dt, 3.0))
    assert "L_rank" not in ex2 and torch.equal(L2, loss_ranker_sharp(CFG, *rk(x, X, n), dt, win)[0])
    # the score used is WaterRanker.score
    bl, rl = rk(x, X, n)
    assert torch.allclose(S110.rank_loss(rk.score(bl, rl), dt, 256, 0.05), torch.tensor(ex["L_rank"]), atol=1e-6)
    print(f"PASS test_rank_loss  (L_rank = {ex['L_rank']:.4f})")


# ------------------------------------------------------------------ end-to-end phase_train on synthetic caches
def write_caches(root, n=3, drop_order_keys=False):
    C, Sd, A = root / "cache", root / "surf", root / "atom"
    for d in (C, Sd, A): d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        z = toy(seed=i); g = np.random.default_rng(100 + i); pid = f"t{i:03d}"
        if drop_order_keys: z = {k: v for k, v in z.items() if k not in S110.ORDER_KEYS}
        np.savez(C / f"{pid}.npz", **z)
        V = g.uniform(-7, 7, (80, 3)).astype(np.float32); Nv = g.normal(size=(80, 3)).astype(np.float32); Nv /= np.linalg.norm(Nv, axis=1, keepdims=True)
        Ax = g.uniform(-6, 6, (40, 3)).astype(np.float32)
        np.savez(Sd / f"{pid}.npz", surf=V, normal=Nv.astype(np.float16), hv=g.normal(size=(80, 256)).astype(np.float16),
                 raw6=g.normal(size=(80, 6)).astype(np.float32), atom_xyz=Ax, atom_pol=g.random(40) < 0.3)
        np.savez(A / f"{pid}.npz", ha=g.normal(size=(40, 16)).astype(np.float16), af=(g.random((40, 26)) < 0.2).astype(np.float16), atom_xyz=Ax)
    return C, Sd, A


def run_train(mod, C, Sd, A, prefix, extra=()):
    argv = ["x", "--phase", "train", "--tag", "t", "--arm", "sa", "--epochs", "1", "--cache-dir", str(C), "--surf-dir", str(Sd),
            "--atom-dir", str(A), "--ckpt-prefix", str(prefix), "--ref-ckpt", "none", *extra]
    old = sys.argv; sys.argv = argv
    try: mod.main()
    finally: sys.argv = old
    return torch.load(f"{prefix}t/best.pt", map_location="cpu", weights_only=False)


def maxdiff(x, y):
    parts = lambda c: [("ranker", c["ranker"]), ("surf", c["readout"]["surf"]), ("atom", c["readout"]["atom"])]
    return max((sx[k].float() - sy[k].float()).abs().max().item() for (_, sx), (_, sy) in zip(parts(x), parts(y)) for k in sx)


def recorded_losses(mod, C, Sd, A, prefix):
    """phase_train with the optimiser step disabled (weights stay at their seeded init) and every per-structure
    loss_ranker_sharp output recorded: a forward-only, deterministic trace of inputs, targets and loss"""
    import model.versions.ranker.losses as RLOSS
    rec, orig, ostep = [], RLOSS.loss_ranker_sharp, torch.optim.AdamW.step
    def wrap(*a, **k):
        L, c = orig(*a, **k); rec.append((L.detach().clone(), {kk: v for kk, v in c.items() if kk != "L_total"})); return L, c
    RLOSS.loss_ranker_sharp = wrap; torch.optim.AdamW.step = lambda self, *a, **k: None
    try: ck = run_train(mod, C, Sd, A, prefix)
    finally: RLOSS.loss_ranker_sharp = orig; torch.optim.AdamW.step = ostep
    return rec, ck


def test_train_end_to_end():
    P92.load = lambda dev: (None, CFG, None)                         # no reference checkpoint: the train phase only needs cfg
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:   # npz handles stay open on Windows
        td = Path(td); C, Sd, A = write_caches(td)
        # 1. forward-only trace is deterministic: two runs of the same code give identical losses and weights
        rn, cn = recorded_losses(S110, C, Sd, A, td / "fn_"); ro, co = recorded_losses(S110, C, Sd, A, td / "fo_")
        assert len(rn) == len(ro) == 3 and all(torch.equal(a[0], b[0]) and a[1] == b[1] for a, b in zip(rn, ro))
        assert set(cn) == set(co) and maxdiff(cn, co) == 0.0
        print(f"PASS test_train_end_to_end/off_forward_trace_deterministic  ({len(rn)} structures)")
        # 2. real training: two runs of the same code differ only by CPU run-to-run noise
        #    (backward of the ranker's gather / scatter is not bit-deterministic)
        new = run_train(S110, C, Sd, A, td / "new_"); new2 = run_train(S110, C, Sd, A, td / "new2_")
        noise = maxdiff(new, new2)
        assert noise <= 1e-3, noise
        print(f"PASS test_train_end_to_end/off_training_repeatable  (max |diff| between two runs {noise:.1e})")
        both = run_train(S110, C, Sd, A, td / "both_", ["--order-target", "--rank-loss", "--rank-k", "64"])
        ar = both["args"]
        assert ar["order_target"] and ar["rank_loss"] and ar["order_w"] == 0.5 and ar["order_R"] == 1.5 and ar["rank_T"] == 0.05 and ar["rank_k"] == 64
        assert "order_head" in both and all(torch.isfinite(v).all() for v in both["ranker"].values())
        print("PASS test_train_end_to_end/both_on (checkpoint has order_head and the new args)")
        # (c) dump side: restore the head, one 'order' value per candidate, matches the head applied to the embedding
        oh = S110.load_order_head(both, CFG, "cpu"); assert oh is not None and S110.load_order_head(new, CFG, "cpu") is None
        arm = S110.Arm("sa", 32, 24, both["d_h"], both["d_f"], "cpu"); arm.load(both["readout"])
        rk = S110.make_ranker(CFG, arm.dim, "cpu"); rk.load_state_dict(both["ranker"]); rk.eval(); arm.eval()
        z, s, q = np.load(C / "t000.npz"), np.load(Sd / "t000.npz"), np.load(A / "t000.npz")
        T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
        with torch.no_grad():
            X = T(z["xyz"]); ex = arm(X, T(s["surf"]), T(s["normal"]), T(s["hv"]), T(s["raw6"]), T(s["atom_xyz"]), torch.tensor(s["atom_pol"]), T(q["ha"]), T(q["af"]))
            b2, r2, h2 = S110.ranker_forward(rk, torch.cat([T(z["feats"]), ex], 1), X, T(z["nrm"]), with_h=True)
            o = oh(h2).squeeze(-1).numpy().astype(np.float32)
            b3, r3 = rk(torch.cat([T(z["feats"]), ex], 1), X, T(z["nrm"]))
        assert o.shape == (X.shape[0],) and np.isfinite(o).all() and torch.equal(b2, b3) and torch.equal(r2, r3)
        print(f"PASS test_dump_order_extraction  (order mean {o.mean():+.3f}, sd {o.std():.3f}; scores unchanged by the hook)")
        # --rk-layers / --keep-epochs: the deeper trunk is stored in the checkpoint and rebuilt from its args (dump, scripts/139
        # load_sa); every epoch is kept; without the options nothing changes (no epNN.pt, 3 rounds, shared cfg untouched)
        deep = run_train(S110, C, Sd, A, td / "deep_", ["--rk-layers", "5", "--keep-epochs", "--epochs", "2"])
        rounds = lambda sd: len({k.split(".")[1] for k in sd if k.startswith("layers.")})
        assert deep["args"]["rk_layers"] == 5 and deep["epoch"] == 1 and rounds(deep["ranker"]) == 5 and rounds(new["ranker"]) == 3
        e0, e1 = (torch.load(td / "deep_t" / f"ep0{i}.pt", map_location="cpu", weights_only=False) for i in (0, 1))
        assert e0["epoch"] == 0 and e1["epoch"] == 1 and all(torch.equal(e1["ranker"][k], deep["ranker"][k]) for k in deep["ranker"])
        assert any(not torch.equal(e0["ranker"][k], e1["ranker"][k]) for k in e0["ranker"]) and not (td / "new_t" / "ep00.pt").exists()
        S139 = importlib.import_module("139_site_ranker")
        a5, rk5 = S139.load_sa(SimpleNamespace(sa_ckpt=str(td / "deep_t" / "ep00.pt")), CFG, "cpu"); a3, rk3 = S139.load_sa(SimpleNamespace(sa_ckpt=str(td / "new_t" / "best.pt")), CFG, "cpu")
        assert len(rk5.layers) == 5 and len(rk3.layers) == 3 and int(CFG.ranker_layers) == 3
        with torch.no_grad():
            ex5 = a5(X, T(s["surf"]), T(s["normal"]), T(s["hv"]), T(s["raw6"]), T(s["atom_xyz"]), torch.tensor(s["atom_pol"]), T(q["ha"]), T(q["af"]))
            b5, r5, h5 = S110.ranker_forward(rk5, torch.cat([T(z["feats"]), ex5], 1), X, T(z["nrm"]), with_h=True)
        assert torch.isfinite(rk5.score(b5, r5)).all() and h5.shape == h2.shape
        try:
            S110.make_ranker(CFG, arm.dim, "cpu").load_state_dict(deep["ranker"]); raise AssertionError("a 3-round trunk took 5-round weights")
        except RuntimeError: pass
        print("PASS test_rk_layers_keep_epochs (5 rounds stored and rebuilt by load_sa; ep00 / ep01 kept; defaults unchanged)")
        # missing order fields -> loud failure at start
        td2 = td / "noorder"; C2, S2, A2 = write_caches(td2, drop_order_keys=True)
        try:
            run_train(S110, C2, S2, A2, td2 / "x_", ["--order-target"]); raise AssertionError("expected SystemExit")
        except SystemExit as e:
            assert "lack" in str(e), e
        print("PASS test_train_missing_order_keys_fails_at_start")


if __name__ == "__main__":
    test_off_equals_sharp_loss(); test_order_head(); test_rank_loss(); test_train_end_to_end()
    print("ALL PASS")
