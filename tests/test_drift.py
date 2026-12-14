"""CPU tests for the drifting field and registration. Run: python tests/test_drift.py (or pytest)."""
from __future__ import annotations
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.versions.drift.drift import compute_drift, drift_field, drifting_loss  # noqa: E402


def _sites(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, generator=g) * 6.0          # water sites spread over ~12 A


def test_zero_when_distributions_match():
    p = _sites()
    x = torch.randn(200, 3) * 6.0
    v = compute_drift(x, p, p.clone(), tau=0.7, neg_is_x=False)
    assert v.abs().max() < 1e-5, v.abs().max()


def test_antisymmetry():
    p, q = _sites(seed=1), _sites(seed=2)
    x = torch.randn(150, 3) * 6.0
    for tau in (0.3, 0.7, 1.5):
        v_pq = compute_drift(x, p, q, tau, neg_is_x=False)
        v_qp = compute_drift(x, q, p, tau, neg_is_x=False)
        assert torch.allclose(v_pq, -v_qp, atol=1e-5)


def test_attraction_direction():
    """A lone sample next to a single water is pulled toward it."""
    p = torch.tensor([[0.0, 0.0, 0.0]])
    x = torch.tensor([[1.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    v = compute_drift(x, p, x, tau=0.7, neg_is_x=True)
    assert v[0, 0] < 0, v


def _toy_run(normalize: bool, iters=600, n_gen=400, seed=0):
    torch.manual_seed(seed)
    p = _sites(40, seed=3)
    x = (torch.randn(n_gen, 3) * 8.0).requires_grad_(True)      # particles = a free "generator"
    opt = torch.optim.Adam([x], lr=0.05)
    for _ in range(iters):
        V, _ = drift_field(x, p, (0.3, 0.7, 1.5), normalize=normalize)
        loss = drifting_loss(x, V)
        opt.zero_grad(); loss.backward(); opt.step()
    # Known equilibrium: samples do not collapse onto a site but form a symmetric halo around it
    # (median distance ~0.35 A; ~25 % stay between sites). The decode clusters samples and takes centroids, so
    # what matters is coverage, the centroid error per site, and an even spread over sites (no mode collapse).
    with torch.no_grad():
        d = torch.cdist(x, p)
        dmin, nn = d.min(1)
        cov05 = float((d.min(0).values <= 0.5).float().mean())   # waters with a sample within 0.5 A
        prec1 = float((dmin <= 1.0).float().mean())               # samples within 1 A of a water (printed, not asserted)
        errs = [float((x[(nn == j) & (dmin <= 1.0)].mean(0) - p[j]).norm())
                for j in range(p.shape[0]) if ((nn == j) & (dmin <= 1.0)).any()]
        cen = float(torch.tensor(errs).median()) if errs else 9.9
        per_site = torch.bincount(nn, minlength=p.shape[0]).float()
    return cov05, prec1, cen, float(per_site.std() / per_site.mean())


def _check(tag, cov05, prec1, cen, cv):
    print(f"  {tag}: cov@0.5={cov05:.3f} prec@1.0={prec1:.3f} centroid err median={cen:.3f} A per-site CV={cv:.2f}")
    assert cov05 >= 0.9 and cen <= 0.15 and cv <= 0.5


def test_toy_convergence_normalized():
    _check("normalized", *_toy_run(normalize=True))


def test_toy_convergence_angstrom():
    _check("angstrom  ", *_toy_run(normalize=False, iters=1500))


def test_registry_and_same_architecture_as_cavity_gen():
    from model import registry
    from model.config import MaSIFWaterConfig
    assert "drift_gen" in registry.available() and "drift_core" in registry.available()
    n = {}
    for name in ("cavity_gen", "drift_gen"):
        cfg = MaSIFWaterConfig(**registry.get(name).default_config())
        m = registry.get(name).build_model(cfg)
        n[name] = sum(p.numel() for p in m.parameters())
        if name == "drift_gen":
            assert cfg._use_drift_gen and cfg.surfaces_dirname == "surfaces_npz_cav" and cfg.water_bfac_max == 40.0
            assert type(m).__name__ == "MaSIFWaterDrift"
    assert n["cavity_gen"] == n["drift_gen"], n
    print(f"  parameters: cavity_gen {n['cavity_gen']:,} == drift_gen {n['drift_gen']:,}")




def _drift(**over):
    from model import registry
    from model.config import MaSIFWaterConfig
    s = registry.get("drift_gen"); c = s.default_config(); c.update(over)
    return s.build_model(MaSIFWaterConfig(**c))


def test_conf_labels():
    """within / shell / share targets on a hand-made cloud: a shell of 8 points at 0.6 A around water A, nothing near water B."""
    import math
    wA, wB = torch.tensor([0.0, 0.0, 0.0]), torch.tensor([10.0, 0.0, 0.0])
    shell = torch.stack([torch.tensor([0.6 * math.cos(a), 0.6 * math.sin(a), 0.0]) for a in torch.linspace(0, 6.0, 8)])
    far = torch.tensor([[5.0, 5.0, 5.0], [10.0, 3.0, 0.0]])
    x = torch.cat([shell, torch.tensor([[1.3, 0.0, 0.0]]), far]); W = torch.stack([wA, wB])
    t_in = _drift(drift_conf_label="within")._conf_target(x, W)
    t_sh = _drift(drift_conf_label="shell", drift_conf_shell_b=0.2)._conf_target(x, W)
    t_sa = _drift(drift_conf_label="share")._conf_target(x, W)
    assert t_in[:8].eq(1).all() and t_in[8] == 0 and t_in[9:].eq(0).all()
    assert t_sh[:8].eq(1).all() and t_sh[8] == 0           # 1.3 A > 0.6 + 0.2
    assert abs(float(t_sa[:9].sum()) - 1.0) < 1e-5          # water A spreads exactly 1 over its points within 1.5 A
    assert float(t_sa[9:].sum()) == 0.0                     # nothing within 1.5 A of water B -> no share
    print(f"  shares: shell points {t_sa[0]:.3f} each, the 1.3 A point {t_sa[8]:.3f}")


def test_conf_only_freezes_all_but_head():
    m = _drift(drift_train_conf_only=True)
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("refiner.confidence_head.") for n in trainable), trainable[:3]
    print(f"  trainable tensors: {len(trainable)} ({sum(p.numel() for p in m.parameters() if p.requires_grad):,} parameters)")

if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print(f"PASS {k}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL {k}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
