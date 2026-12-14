"""Base configuration shared by the generator and the full (generator + ranker) model.

`_c_gen` is the generator configuration and `_c_core` the full model with a frozen ranker slot; the Drifting
variants and the all-component-surface variant build on them. Targets are filtered to B < 40 at
training time only (evaluation forces the filter off), atoms carry a ligand label, candidates are seeded in the
H-bond cone of every polar atom, and decoding uses a 2.2 A clash distance.
"""
from __future__ import annotations
from typing import Any, Dict

from ...registry import VersionSpec, register
from ..query.atom_features import ATOM_FEAT_DIM_LIG


def _base_config() -> Dict[str, Any]:
    return {
        "_use_query_field": True, "emit_atoms": True, "atom_residue_free": True,
        "use_geodesic": True, "encoder_dual_distance": True,
        "surface_layers": 1, "surface_hidden": 256,
        # training-target filter: waters with B-factor >= 40 are dropped (training only)
        "water_bfac_max": 40.0,
        # ligand label + atom-anchored candidate seeds
        "atom_feat_dim": ATOM_FEAT_DIM_LIG, "atom_resclass_dim": 0, "atom_hidden": 128,
        "n_entity_types": 3,                       # water=0, protein=1, ligand=2
        "atom_ligand_label": True, "atom_emit": True,
        "atom_emit_cone_deg": 30.0, "atom_emit_radii": (2.5, 2.8, 3.1), "atom_emit_cone_n": 4,
        # refiner: H-bond direction edges + fine RBF on water-atom edges
        "refine_rounds": 2, "refine_edge_rbf_max_A": 12.0,
        "hbond_neighbor_A": 1.9,
        "atom_anchor_rbf": True, "atom_rbf_min_A": 1.2, "atom_rbf_max_A": 4.5,
        # generator sampling
        "dcc_n_samples": 8000, "flow_n_samples": 8000, "flow_train_max_q": 3000,
        "flow_K": 3, "flow_n_steps": 10, "flow_prior_sigma_min": 0.5, "flow_prior_sigma_max": 4.0,
        # decode
        "ranker_cluster_distance_A": 0.7, "ranker_clash_distance_A": 2.2,
    }


def _c_gen():  c = _base_config(); c.update({"_use_hbond_gen": True, "_use_ranker_gen": True}); return c
def _c_core(): c = _base_config(); c.update({"_use_hbond": True, "_use_ranker_gen": False}); return c


def _build_base(cfg):
    from ..hbond.model import MaSIFWaterHbond
    return MaSIFWaterHbond(cfg)


def _loss_gen_base(cfg, out, batch, epoch, lambdas=None):
    from ..flow.losses import loss_gen_flow
    return loss_gen_flow(cfg, out, batch, epoch, lambdas)


register(VersionSpec(
    name="base_core",
    build_model=lambda cfg: _build_base(cfg),
    build_loss=lambda: _loss_gen_base,
    default_config=lambda: _c_core(),
    stage_lambdas=None,
    description="Full model: generator + frozen WaterRanker (rank stage).",
))
