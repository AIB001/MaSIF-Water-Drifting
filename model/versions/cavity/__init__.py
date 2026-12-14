"""Generator on all-component surfaces: the outer surface of every body (protein, ligands, cofactors, ions,
glycans, nucleic acids) plus internal cavities, six hand-crafted MaSIF features (charge, hydrogen-bond potential,
hydropathy, mean and Gaussian curvature, shape index) zero-padded to the 80 input channels, and an internal flag.
The surface directories and the feature set are config fields, so a checkpoint knows what it needs.
"""
from ...registry import VersionSpec, register
from ..base import _c_gen, _build_base, _loss_gen_base


def _cav(base):
    def f():
        c = base(); c.update({"surfaces_dirname": "surfaces_npz_cav", "geo_dirname": "surfaces_geo_cav", "surf_feat": "raw6c"}); return c
    return f


register(VersionSpec(
    name="cavity_gen",
    build_model=lambda cfg: _build_base(cfg),
    build_loss=lambda: _loss_gen_base,
    default_config=lambda: _cav(_c_gen)(),
    stage_lambdas=None,
    description="Generator on all-component surfaces (flow-matching reference of the Drifting generator).",
))
