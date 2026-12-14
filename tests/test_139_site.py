"""CPU tests of scripts/139 (site-level second stage), on tiny synthetic data.

  python tests/test_139_site.py

(a) site_tokens: the sites are those of scripts/64 decode_peak + the 5 A solute rule, ordered by score; shapes, finite values;
(b) the site net starts as the stage-1 order with no move; after its heads are perturbed the rank logit is invariant and the
    offset rotates with the structure (rotation + translation of all coordinates);
(c) site_loss: value by hand on a small case, masking, gradients into both heads;
(d) end to end: stage-1 toy checkpoint -> --phase sites (train split) -> --phase train -> --phase eval on a fake clean_npz.
"""
from __future__ import annotations
import importlib, sys, tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
S139 = importlib.import_module("139_site_ranker")
T0 = importlib.import_module("test_110_arms")
S110, P92, s64 = S139.S110, S139.P92, S139.s64
F = torch.nn.functional


def toy_cloud(seed=0, nW=8):
    g = np.random.default_rng(seed); W = g.uniform(-8, 8, (nW, 3)); W[1] = W[0] + [2.9, 0, 0]
    X = np.concatenate([w + 0.45 * g.normal(size=(40, 3)) for w in W] + [g.uniform(-10, 10, (300, 3))])
    d = np.linalg.norm(X[:, None] - W[None], axis=-1).min(1); conf = np.clip(0.9 * np.exp(-d / 0.6) + 0.03 * g.random(len(X)), 0, 1)
    A = np.concatenate([W + [0, 0, -3.0], g.uniform(-10, 10, (60, 3))]); apol = g.random(len(A)) < 0.4; h = g.normal(size=(len(X), 16)).astype(np.float32)
    return X, conf, h, A, apol, W


def test_site_tokens():
    X, conf, h, A, apol, W = toy_cloud(); tok = S139.site_tokens(X, conf, h, A, apol, 0.005)
    c, s, _ = s64.decode_peak(X, conf, 0.005, rmean=1.5, clash=2.2); keep = np.linalg.norm(c[:, None] - A[None], axis=-1).min(1) <= 5.0
    o = np.argsort(-s[keep], kind="stable")
    assert np.allclose(tok["site_xyz"], c[keep][o], atol=1e-5) and np.allclose(tok["site_s"], s[keep][o], atol=1e-6)
    S = len(tok["site_s"]); assert S >= len(W) and tok["sc"].shape == (S, S139.N_SC) and tok["hp"].shape == (S, 32) and tok["V"].shape == (S, 3, 3)
    assert all(np.isfinite(tok[k].astype(np.float64)).all() for k in ("sc", "hp", "V")) and (np.diff(tok["site_s"]) <= 1e-9).all()
    near = np.linalg.norm(tok["site_xyz"][:, None] - W[None], axis=-1).min(1) <= 1.0
    assert near[: len(W)].mean() > 0.7 and tok["sc"][near, 5].mean() > tok["sc"][~near, 5].mean()       # more points around the sites on waters
    assert len(S139.site_tokens(X, conf, h, A, apol, 0.005, max_sites=5)["site_s"]) == 5
    t2 = S139.site_tokens(np.concatenate([X, X]), np.concatenate([conf, conf]), np.concatenate([h, h]), A, apol, 0.005, copies=2)   # the same cloud twice = one cloud
    assert all(np.allclose(t2[k].astype(np.float64), tok[k].astype(np.float64), atol=2e-3) for k in ("site_xyz", "site_s", "sc", "hp", "V"))
    # max_keep: the decode's candidate limit. A limit below the number of candidates above the cap drops the weakest ones
    # (fewer or equal sites, the strongest site unchanged); 0 = no limit = the default result here (the limit of 24,000 is not reached)
    nc = int((conf >= 0.005).sum()); tk = S139.site_tokens(X, conf, h, A, apol, 0.005, max_keep=max(nc // 4, 1)); t0 = S139.site_tokens(X, conf, h, A, apol, 0.005, max_keep=0)
    assert len(tk["site_s"]) <= S and np.isclose(tk["site_s"][0], tok["site_s"][0]) and len(tk["site_s"]) >= 1
    assert all(np.array_equal(t0[k], tok[k]) for k in ("site_xyz", "site_s", "sc", "hp", "V"))
    print(f"PASS test_site_tokens ({S} sites from {len(X)} candidates; equal to decode_peak + solute rule; max_keep {max(nc // 4, 1)} of {nc}: {len(tk['site_s'])} sites)")
    return tok, A, apol, W


def rand_rot(g):
    q, _ = np.linalg.qr(g.normal(size=(3, 3))); q *= np.sign(np.linalg.det(q)); return torch.tensor(q, dtype=torch.float32)


def test_net_start_and_equivariance():
    tok, A, apol, W = test_site_tokens(); g = np.random.default_rng(1); T = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))
    ha, af = T(g.normal(size=(len(A), 16))), T(g.random((len(A), 26)) < 0.2)
    torch.manual_seed(0); net = S139.build_site_net(32, 16, 26, "cpu", D=32, L=2, Ka=8, Ks=4); net.eval()
    args = (T(tok["sc"]), T(tok["hp"]), T(tok["V"]), T(tok["site_xyz"]), T(A), ha, af)
    with torch.no_grad(): r, dl = net(*args)
    assert torch.equal(torch.argsort(-r, stable=True), torch.arange(len(r))) and float(dl.abs().max()) == 0.0        # start: sa's order, no move
    with torch.no_grad():
        for lin in (net.rank[-1], net.oa, net.og[-1]): lin.weight.normal_(0, 0.5); lin.bias.normal_(0, 0.5)
        r1, d1 = net(*args); Q = rand_rot(g); t = torch.tensor([3.0, -7.0, 11.0])
        r2, d2 = net(args[0], args[1], args[2] @ Q.T, args[3] @ Q.T + t, args[4] @ Q.T + t, ha, af)
    assert float(d1.norm(dim=-1).max()) <= 1.0 + 1e-5 and float(d1.abs().max()) > 1e-3
    assert torch.allclose(r1, r2, atol=2e-3) and torch.allclose(d1 @ Q.T, d2, atol=2e-3), (float((r1 - r2).abs().max()), float((d1 @ Q.T - d2).abs().max()))
    one = S139.build_site_net(32, 16, 26, "cpu", D=32, L=1)                                                            # a single site: no site neighbours
    with torch.no_grad(): r0, d0 = one(*(x[:1] for x in args[:4]), args[4], ha, af)
    assert r0.shape == (1,) and d0.shape == (1, 3)
    print("PASS test_net_start_and_equivariance (start = stage-1 order and zero offset; rank invariant, offset rotates)")


def test_site_loss():
    r = torch.tensor([2.0, 0.5, -1.0, 0.0], requires_grad=True); d = torch.tensor([0.3, 0.9, 2.0, 1.2])       # pos, pos, neg, ignored
    dl = torch.zeros(4, 3, requires_grad=True); off = torch.tensor([[0.2, 0, 0], [0, 0.6, 0], [1.0, 1, 1], [0.5, 0, 0]])
    L, c = S139.site_loss(r, dl, d, off, 1.0)
    lp = F.softplus(-(torch.tensor([2.0, 0.5]) - (-1.0))).mean(); lb = F.binary_cross_entropy_with_logits(torch.tensor([2.0, 0.5, -1.0]), torch.tensor([1.0, 1.0, 0.0]))
    lo = F.huber_loss(torch.zeros(2, 3), off[:2], delta=0.3)
    assert abs(float(L) - float(lp + 0.5 * lb + lo)) < 1e-6 and abs(c["off_err0"] - 0.4) < 1e-6
    L.backward(); assert float(r.grad[3]) == 0.0 and float(r.grad[0]) < 0 and float(r.grad[2]) > 0 and float(dl.grad[2:].abs().max()) == 0.0 and float(dl.grad[:2].abs().max()) > 0
    L2, c2 = S139.site_loss(r.detach().requires_grad_(), dl.detach(), torch.full((4,), 3.0), off, 1.0); assert float(L2) == 0.0 and not c2      # no positives: nothing
    L3, c3 = S139.site_loss(r.detach().requires_grad_(), dl.detach().requires_grad_(), torch.full((4,), 0.2), off, 1.0); assert set(c3) == {"L_off", "off_err", "off_err0"}
    L4, c4 = S139.site_loss(r.detach().requires_grad_(), dl.detach().requires_grad_(), d, off, 1.0, rank_w=0.0, off_a=1.5)                # --off-a: the site at 1.2 A joins the offset loss
    assert abs(float(L4) - float(F.huber_loss(torch.zeros(3, 3), off[[0, 1, 3]], delta=0.3))) < 1e-6 and abs(c4["off_err0"] - 1.3 / 3) < 1e-6
    L5, _ = S139.site_loss(r.detach().requires_grad_(), dl.detach().requires_grad_(), d, off, 1.0, rank_w=0.0, off_a=None); assert abs(float(L5) - float(lo)) < 1e-6
    print("PASS test_site_loss (formula, masking, gradients, --off-a)")


def test_end_to_end():
    P92.load = lambda dev: (None, T0.CFG, None); tau0 = list(s64.TAUS); s64.TAUS[0] = 0.0                                  # toy scores are low: keep every site
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td); C, Sd, A = T0.write_caches(td, n=4); WAT = td / "water"; WAT.mkdir(); CL = td / "data/masif_water/clean_npz"; CL.mkdir(parents=True)
            for i in range(4):
                z = T0.toy(seed=i); X = z["xyz"].astype(np.float32); g = np.random.default_rng(i); W = X[:6] + g.normal(0, 0.1, (6, 3)).astype(np.float32)
                np.savez(WAT / f"t{i:03d}.npz", xyz=W, b=g.uniform(8, 60, 6).astype(np.float32)); ax = np.load(Sd / f"t{i:03d}.npz")["atom_xyz"]
                np.savez(CL / f"t{i:03d}.npz", water_xyz=W, prot_xyz=ax, prot_elem=np.array(["C"] * len(ax)))
            T0.run_train(S110, C, Sd, A, td / "sa_")
            def run(*argv):
                old = sys.argv; sys.argv = ["x", *map(str, argv)]
                try: S139.main()
                finally: sys.argv = old
            SD = td / "sites"
            run("--phase", "sites", "--split", "train", "--site-dir", SD, "--sa-ckpt", td / "sa_t/best.pt", "--cache-dir", C, "--surf-dir", Sd, "--atom-dir", A, "--water-dir", WAT, "--ref-ckpt", "none", "--device", "cpu")
            fs = sorted(SD.glob("*.npz")); assert len(fs) == 4; z = np.load(fs[0])
            assert {"site_xyz", "site_s", "sc", "hp", "V", "atom_xyz", "ha", "af", "apol", "water_xyz", "water_b", "center"} <= set(z.files) and z["hp"].shape[1] == 2 * int(T0.CFG.ranker_hidden) and len(z["site_s"]) >= 6
            run("--phase", "train", "--site-dir", SD, "--tag", "t", "--ckpt-prefix", td / "site_", "--epochs", "3", "--D", "32", "--layers", "2", "--Ka", "8", "--Ks", "4", "--val-frac", "0.3", "--device", "cpu")
            ck = torch.load(td / "site_t/best.pt", map_location="cpu", weights_only=False)
            assert ck["epoch"] == 2 and all(torch.isfinite(v).all() for v in ck["net"].values()) and float(ck["net"]["rank.2.weight"].abs().max()) > 0 and float(ck["net"]["og.2.weight"].abs().max()) > 0
            (td / "two.txt").write_text("t000 t001"); import contextlib, io; buf = io.StringIO()
            with contextlib.redirect_stdout(buf): run("--phase", "train", "--site-dir", f"{SD},{td / 'nodir'}", "--ids-train", td / "two.txt", "--tag", "t2", "--ckpt-prefix", td / "site_", "--epochs", "1", "--D", "32", "--layers", "1", "--val-frac", "0", "--device", "cpu")
            assert "2 structures (+ 0 monitored)" in buf.getvalue() and (td / "site_t2/best.pt").exists()                    # --ids-train and several dirs
            S139.PROJECT_ROOT = td; S139.PRED = td / "preds"
            run("--phase", "eval", "--site-dir", SD, "--tag", "t", "--ckpt-prefix", td / "site_", "--split", "toy", "--pred-prefix", "s_", "--device", "cpu")
            o = np.load(sorted((td / "preds/s_t_toy").glob("*.npz"))[0]); o2 = np.load(sorted((td / "preds/s_to_toy").glob("*.npz"))[0])
            assert o["preds"].shape == o2["preds"].shape and o["conf"].min() > 0.05 and np.abs(o2["preds"] - o["preds"]).max() <= 1.0 + 1e-4
            assert (td / "work/results/site_t_toy.json").exists()
            run("--phase", "eval", "--site-dir", SD, "--tag", "t", "--ckpt-prefix", td / "site_", "--split", "toy", "--pred-prefix", "s_", "--device", "cpu", "--out-json", td / "per.json")
            import json as _json
            pj = _json.loads((td / "per.json").read_text()); assert pj["per"] and all(len(v) == 8 for v in pj["per"].values()) and pj["rows"]["toy"]["n"] == len(pj["per"])   # --out-json: per-structure F1
            print("PASS test_end_to_end (sites from a stage-1 checkpoint -> train -> eval, files written)")
    finally:
        s64.TAUS[:] = tau0; S139.PROJECT_ROOT = ROOT


def test_can_learn():
    """one toy structure, sites labelled by their distance to the waters: both losses must fall well below their start"""
    X, conf, h, A, apol, W = toy_cloud(3); g = np.random.default_rng(5); conf = np.clip(conf * g.uniform(0.3, 1.0, len(conf)), 0, 1)      # a noisy stage-1 score
    tok = S139.site_tokens(X, conf, h, A, apol, 0.005); T = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))
    S, Wt = T(tok["site_xyz"]), T(W); D = torch.cdist(S, Wt); d, i = D.min(1); off = Wt[i] - S
    args = (T(tok["sc"]), T(tok["hp"]), T(tok["V"]), S, T(A), T(g.normal(size=(len(A), 16))), T(g.random((len(A), 26)) < 0.2))
    torch.manual_seed(0); net = S139.build_site_net(32, 16, 26, "cpu", D=48, L=2, Ka=8, Ks=6); opt = torch.optim.AdamW(net.parameters(), lr=2e-3); first = None
    for step in range(250):
        r, dl = net(*args); L, c = S139.site_loss(r, dl, d, off, 1.0); opt.zero_grad(); L.backward(); opt.step(); first = first or c
    assert c["L_pair"] < 0.5 * first["L_pair"] and c["off_err"] < 0.8 * first["off_err0"], (first, c)
    print(f"PASS test_can_learn (pair loss {first['L_pair']:.3f} -> {c['L_pair']:.3f}; offset error {first['off_err0']:.3f} -> {c['off_err']:.3f} A)")


def test_split_models():
    """options: atoms-only offset net (start, equivariance, any positions, several steps), rank-w 0, no-emb, dropout"""
    tok, A, apol, W = test_site_tokens(); g = np.random.default_rng(2); T = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))
    ha, af = T(g.normal(size=(len(A), 16))), T(g.random((len(A), 26)) < 0.2); args = (T(tok["sc"]), T(tok["hp"]), T(tok["V"]), T(tok["site_xyz"]), T(A), ha, af)
    torch.manual_seed(0); a = S139.build_site_net(32, 16, 26, "cpu", D=32, L=2, Ka=8, atoms_only=True).eval()
    assert not any(k.startswith(("rs.", "rank.", "og.", "gate")) for k in a.state_dict())
    with torch.no_grad():
        r, dl = a(*args); assert torch.equal(r, args[0][:, 1]) and float(dl.abs().max()) == 0.0                      # start: sa's order, no move
        a.oa.weight.normal_(0, 0.5); a.oa.bias.normal_(0, 0.5); _, d1 = a(*args); Q = rand_rot(g); t = torch.tensor([2.0, 5.0, -4.0])
        _, d2 = a(args[0], args[1], args[2] @ Q.T, args[3] @ Q.T + t, args[4] @ Q.T + t, ha, af); assert torch.allclose(d1 @ Q.T, d2, atol=2e-3) and float(d1.abs().max()) > 1e-3
        Pn = T(W) + 0.5; _, d3 = a(torch.zeros(len(W), S139.N_SC), torch.zeros(len(W), 32), torch.zeros(len(W), 3, 3), Pn, args[4], ha, af)   # any positions, no token
        _, d4 = a(torch.ones(len(W), S139.N_SC), torch.ones(len(W), 32), torch.ones(len(W), 3, 3), Pn, args[4], ha, af); assert torch.equal(d3, d4) and d3.shape == (len(W), 3)
        b = dict(sc=args[0], hp=args[1], V=args[2], S=args[3], A=args[4], ha=ha, af=af); _, m1 = S139.move(a, b, 1); _, m3 = S139.move(a, b, 3)
        assert torch.allclose(m1, d1, atol=1e-5) and not torch.allclose(m3, m1, atol=1e-4) and float(m3.norm(dim=-1).max()) <= 3.0 + 1e-4
    torch.manual_seed(0); n0 = S139.build_site_net(32, 16, 26, "cpu", D=32, L=2, Ka=8, Ks=4); torch.manual_seed(0); n1 = S139.build_site_net(32, 16, 26, "cpu", D=32, L=2, Ka=8, Ks=4, drop=0.3, no_emb=True)
    assert all(torch.equal(v, n1.state_dict()[k]) for k, v in n0.state_dict().items())                                    # same parameters and init as without the options
    with torch.no_grad():
        for n_ in (n0, n1): n_.rank[-1].weight.normal_(0, 0.5)
        n1.rank[-1].weight.copy_(n0.rank[-1].weight); n1.eval(); ra, _ = n1(*args); rb, _ = n1(args[0], args[1] * 0 + 7.0, *args[2:]); assert torch.equal(ra, rb)       # no-emb: the embedding is not read
        n1.train(); rc, _ = n1(*args); assert not torch.allclose(rc, ra)                                              # dropout acts in training only
    r = torch.tensor([2.0, 0.5, -1.0], requires_grad=True); dl = torch.zeros(3, 3, requires_grad=True)
    L, c = S139.site_loss(r, dl, torch.tensor([0.3, 0.9, 2.0]), torch.ones(3, 3) * 0.2, 1.0, rank_w=0.0); L.backward()
    assert set(c) == {"L_off", "off_err", "off_err0"} and float(r.grad.abs().max()) == 0.0 and float(dl.grad.abs().max()) > 0
    print("PASS test_split_models (atoms-only net: start, equivariance, token-free, several steps; no-emb; dropout; rank-w 0)")


def test_offset_can_learn_scatter():
    """atoms-only net trained only on points scattered around the waters must move held-out scattered points towards them"""
    g = np.random.default_rng(6); W = g.uniform(-25, 25, (80, 3)); T = lambda v: torch.tensor(np.asarray(v, dtype=np.float32))                # 60 waters to train on, 20 held out
    A = np.concatenate([W + [0, 0, -3.0], W + [2.5, 0, -1.0], W + [0, 2.6, 0.5], g.uniform(-25, 25, (60, 3))])                 # every water has the same local atom frame
    At, Wt = T(A), T(W); ha = torch.zeros(len(A), 16); ha[: len(W), 0] = 1; ha[len(W): 2 * len(W), 1] = 1; ha[2 * len(W): 3 * len(W), 2] = 1; af = torch.zeros(len(A), 26)
    torch.manual_seed(0); net = S139.build_site_net(32, 16, 26, "cpu", D=48, L=2, Ka=6, atoms_only=True); opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    def batch(n, tr):
        j = torch.randint(0, 60, (n,)) if tr else torch.randint(60, 80, (n,)); u = torch.randn(n, 3); u = u / u.norm(dim=-1, keepdim=True); P = Wt[j] + u * torch.rand(n, 1) * 0.8; return P, Wt[j] - P
    z = lambda n: (torch.zeros(n, S139.N_SC), torch.zeros(n, 32), torch.zeros(n, 3, 3))
    for step in range(600):
        P, t = batch(64, True); _, d = net(*z(64), P, At, ha, af); L = F.huber_loss(d, t, delta=0.3); opt.zero_grad(); L.backward(); opt.step()
    net.eval(); torch.manual_seed(1); P, t = batch(400, False)
    with torch.no_grad():
        _, d = net(*z(400), P, At, ha, af); e0 = float(t.norm(dim=-1).mean()); e1 = float((t - d).norm(dim=-1).mean())
        b = dict(sc=z(400)[0], hp=z(400)[1], V=z(400)[2], S=P, A=At, ha=ha, af=af); _, d3 = S139.move(net, b, 3); e3 = float((t - d3).norm(dim=-1).mean())
    assert e1 < 0.6 * e0 and e3 < e1 + 0.02, (e0, e1, e3)
    print(f"PASS test_offset_can_learn_scatter (held-out waters: distance {e0:.3f} -> {e1:.3f} A in one step, {e3:.3f} A in three)")


def test_end_to_end_split():
    """train: offset model (atoms only, scatter, steps, select offset, val-ids) -> rank model on the moved sites (select rank, no-emb,
    dropout, last.pt) -> tree -> eval of each; best.pt is the best monitored epoch"""
    import contextlib, io
    P92.load = lambda dev: (None, T0.CFG, None); tau0 = list(s64.TAUS); s64.TAUS[0] = 0.0
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td); C, Sd, A = T0.write_caches(td, n=6); WAT = td / "water"; WAT.mkdir(); CL = td / "data/masif_water/clean_npz"; CL.mkdir(parents=True)
            for i in range(6):
                z = T0.toy(seed=i); X = z["xyz"].astype(np.float32); g = np.random.default_rng(i); W = X[:6] + g.normal(0, 0.1, (6, 3)).astype(np.float32)
                np.savez(WAT / f"t{i:03d}.npz", xyz=W, b=g.uniform(8, 60, 6).astype(np.float32)); ax = np.load(Sd / f"t{i:03d}.npz")["atom_xyz"]
                np.savez(CL / f"t{i:03d}.npz", water_xyz=W, prot_xyz=ax, prot_elem=np.array(["C"] * len(ax)))
            T0.run_train(S110, C, Sd, A, td / "sa_")
            def run(*argv):
                old = sys.argv; sys.argv = ["x", *map(str, argv)]; buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf): S139.main()
                finally: sys.argv = old
                return buf.getvalue()
            SD = td / "sites"; K = td / "site_"; (td / "val.txt").write_text("t004 t005"); (td / "tr.txt").write_text("t000 t001 t002 t003 t004")
            run("--phase", "sites", "--split", "train", "--site-dir", SD, "--sa-ckpt", td / "sa_t/best.pt", "--cache-dir", C, "--surf-dir", Sd, "--atom-dir", A, "--water-dir", WAT, "--ref-ckpt", "none", "--device", "cpu")
            common = ("--site-dir", SD, "--ckpt-prefix", K, "--D", "32", "--layers", "1", "--Ka", "8", "--device", "cpu", "--val-ids", td / "val.txt", "--ids-train", td / "tr.txt")
            o = run("--phase", "train", "--tag", "off", "--epochs", "3", "--rank-w", "0", "--atoms-only", "--scatter", "32", "--steps", "2", "--select", "offset", "--lr", "3e-3", *common)
            assert "4 structures (+ 2 monitored)" in o and "atoms only" in o and "L_sc=" in o and "L_pair" not in o and "sa order + offset" in o and "monitored: val.txt" in o, o   # t004 is monitored, not trained on
            ck = torch.load(td / "site_off/best.pt", map_location="cpu", weights_only=False); lk = torch.load(td / "site_off/last.pt", map_location="cpu", weights_only=False)
            assert lk["epoch"] == 2 and 0 <= ck["epoch"] <= 2 and f"best.pt (epoch {ck['epoch']}," in o and float(lk["net"]["oa.weight"].abs().max()) > 0
            o = run("--phase", "train", "--tag", "rk", "--epochs", "3", "--off-w", "0", "--Ks", "4", "--select", "rank", "--no-emb", "--dropout", "0.2", "--wd", "0.01", "--offset-tag", "off", *common)
            assert "sites moved by off" in o and "no sa embedding" in o and "dropout 0.2" in o and "L_off" not in o and "best ep" in o, o
            rk = torch.load(td / "site_rk/best.pt", map_location="cpu", weights_only=False); assert rk["args"]["offset_tag"] == "off" and (td / "site_rk/last.pt").exists()
            o = run("--phase", "tree", "--tag", "tr", "--tree-iter", "20", *common[:4], "--val-ids", td / "val.txt"); assert "4 structures" in o and (td / "site_tr/tree.pkl").exists()
            S139.PROJECT_ROOT = td; S139.PRED = td / "preds"; ev = ("--phase", "eval", "--site-dir", SD, "--ckpt-prefix", K, "--split", "toy", "--pred-prefix", "s_", "--device", "cpu")
            o1 = run(*ev, "--tag", "off"); o2 = run(*ev, "--tag", "rk", "--offset-tag", "off"); o3 = run(*ev, "--tag", "tr", "--tree", "--offset-tag", "off"); o4 = run(*ev, "--tag", "tr", "--tree")
            tail = lambda s: s.split("sa order + offset diff")[1]; assert "[139 eval rk after off]" in o2 and tail(o1) == tail(o2) == tail(o3)            # same positions in all three: the offset model's
            assert "sa order + offset diff +0.0000 [+0.0000,+0.0000] / +0.0000" in o4                                                                # the tree alone moves nothing
            a_ = np.load(sorted((td / "preds/s_offo_toy").glob("*.npz"))[0])["preds"]; b_ = np.load(sorted((td / "preds/s_rko_toy").glob("*.npz"))[0])["preds"]; c_ = np.load(sorted((td / "preds/s_rk_toy").glob("*.npz"))[0])["preds"]
            assert np.allclose(a_, b_, atol=1e-5) and np.abs(a_ - c_).max() > 1e-4 and np.abs(a_ - c_).max() <= 2.0 + 1e-3
            assert (td / "work/results/site_rk_after_off_toy.json").exists()
            o5 = run(*ev, "--tag", "rk+rk", "--offset-tag", "off+off"); nums = lambda s_: s_.split("(n=")[1]                              # a model averaged with itself = the model
            assert "[139 eval rk+rk after off+off]" in o5 and nums(o5) == nums(o2), (o5, o2)
            o6 = run("--phase", "train", "--tag", "offr", "--epochs", "1", "--rank-w", "0", "--select", "offset", "--off-a", "1.5", *common); assert "offset loss within 1.5 A" in o6 and "L_off=" in o6, o6
            o7 = run(*ev, "--tag", "rk", "--offset-tag", "off+offr"); d_ = np.load(sorted((td / "preds/s_rko_toy").glob("*.npz"))[0])["preds"]
            assert "[139 eval rk after off+offr]" in o7 and np.abs(d_ - a_).max() > 1e-6                                              # a real average moves the sites differently
            print("PASS test_end_to_end_split (offset model -> rank model on the moved sites -> tree -> eval; best / last checkpoints)")
    finally:
        s64.TAUS[:] = tau0; S139.PROJECT_ROOT = ROOT


if __name__ == "__main__":
    test_net_start_and_equivariance(); test_site_loss(); test_can_learn(); test_end_to_end()
    test_split_models(); test_offset_can_learn_scatter(); test_end_to_end_split()
    print("ALL PASS")
