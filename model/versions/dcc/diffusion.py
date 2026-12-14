"""VE noise schedule (x0-parameterised, small sigma: the EGNN refiner is a local
denoiser, so sigma_max stays around 1.5 A)."""
from __future__ import annotations
import torch


def ve_sigma_ladder(cfg, device) -> torch.Tensor:
    """Geometric decreasing sigma ladder over dcc_n_steps_infer steps (inference)."""
    n = int(getattr(cfg, "dcc_n_steps_infer", 12))
    s_min = float(getattr(cfg, "dcc_sigma_min", 0.3))
    s_max = float(getattr(cfg, "dcc_sigma_max", 1.5))
    ramp = torch.linspace(0.0, 1.0, n, device=device)
    return s_max * (s_min / s_max) ** ramp                 # [n] decreasing, ends at s_min


def sample_train_sigma(cfg, device, generator=None) -> float:
    """One log-uniform VE noise level in [sigma_min, sigma_max] per train forward."""
    s_min = float(getattr(cfg, "dcc_sigma_min", 0.3))
    s_max = float(getattr(cfg, "dcc_sigma_max", 1.5))
    u = torch.rand(1, device=device, generator=generator).item()
    return s_max * (s_min / s_max) ** u
