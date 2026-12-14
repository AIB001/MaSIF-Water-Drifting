"""Model version registry.

A version is a `model/versions/<name>/` package that calls `register(...)` in its
`__init__.py`. The shared trainer and evaluation dispatch through this registry.

Each version provides a `VersionSpec`:
  build_model(cfg)            -> nn.Module
  build_loss()               -> fn(cfg, out, batch, epoch, lam) -> (loss, comps_dict)
  default_config()           -> dict of cfg overrides (the shared dataset/encoder
                                are config-driven, e.g. emit_vote_targets)
  stage_lambdas(epoch, cfg)  -> optional dict of per-epoch loss-weight overrides;
                                None = no curriculum.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Any

_REGISTRY: Dict[str, "VersionSpec"] = {}


@dataclass
class VersionSpec:
    name: str
    build_model: Callable[[Any], Any]
    build_loss: Callable[[], Callable]
    default_config: Callable[[], Dict[str, Any]]
    stage_lambdas: Optional[Callable[[int, Any], Optional[Dict[str, float]]]] = None
    description: str = ""


def register(spec: VersionSpec) -> None:
    _REGISTRY[spec.name] = spec


def get(name: str) -> VersionSpec:
    _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"unknown model version '{name}'. "
                       f"registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list:
    _ensure_loaded()
    return sorted(_REGISTRY)


_loaded = False
def _ensure_loaded() -> None:
    """Import the versions package once so every version registers itself."""
    global _loaded
    if not _loaded:
        _loaded = True
        from . import versions  # noqa: F401  (triggers __init__ registration)
