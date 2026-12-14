"""Drifting registry: the all-component-surface generator trained as a one-step drifting generator.

Configuration = cavity_gen (all-component surfaces with the internal flag, six MaSIF features, trunk and
refiner, B < 40 training targets) + the drifting fields in model/config.py.

  drift_gen   stage-1 drifting generator (scripts/train.py)
  drift_core  generator + ranker slot; built by `load_model` in scripts/65_train_orderrank.py for Drifting checkpoints

Config fields can be overridden with the trainer's `--set key=value` (recorded in the checkpoint cfg), e.g.
  --set "drift_taus=(0.5,1.0,2.0)"  --set drift_normalize=False  --set drift_train_subsample=water
"""
from __future__ import annotations

from ...registry import VersionSpec, register
from ..base import _c_gen, _c_core
from ..cavity import _cav


def _drift(base, flag):
    def f():
        c = _cav(base)(); c.update({flag: True}); return c
    return f


def _build_drift(cfg):
    from .model import MaSIFWaterDrift
    return MaSIFWaterDrift(cfg)


def _loss_gen_drift(cfg, out, batch, epoch, lambdas=None):
    from .losses import loss_gen_drift
    return loss_gen_drift(cfg, out, batch, epoch, lambdas)


for _name, _fn, _desc in (
        ("drift_gen", _drift(_c_gen, "_use_drift_gen"), "One-step drifting generator on all-component surfaces (= cavity_gen with drifting instead of flow matching)."),
        ("drift_core", _drift(_c_core, "_use_drift"), "Drifting generator + ranker (rank stage)."),
):
    register(VersionSpec(name=_name, build_model=(lambda cfg: _build_drift(cfg)), build_loss=lambda: _loss_gen_drift,
                         default_config=(lambda _f=_fn: _f()), stage_lambdas=None, description=_desc))
