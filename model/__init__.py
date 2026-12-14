"""MaSIF-Water-Drifting: protein bound-water prediction.

  model/common/      shared encoder / graph ops / heads / dataset / trainer
  model/versions/    model components and the registered model versions
  model/registry.py  version registry

`PROJECT_ROOT` = $MASIF_WATER_PROJECT_ROOT if set, else the repository root.
"""
import os as _os
from pathlib import Path as _Path

PROJECT_ROOT = _Path(_os.environ.get(
    "MASIF_WATER_PROJECT_ROOT",
    _Path(__file__).resolve().parents[1],
))

from .config import MaSIFWaterConfig                # noqa: E402
from . import registry                               # noqa: E402

__all__ = ["MaSIFWaterConfig", "PROJECT_ROOT", "registry"]
