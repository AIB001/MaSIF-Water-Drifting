"""WaterBindDataset: pairs a surface npz with a water-label npz per PDB entry.

Surface (`<surfaces_dirname>/<pdb>.npz`), label (`clean_npz/<pdb>.npz`) and
geodesic-edge files live under PROJECT_ROOT/<cfg.data_root>; split lists under
PROJECT_ROOT/<cfg.splits_dirname>.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import PROJECT_ROOT
from ..config import MaSIFWaterConfig

# Standardisation (mean, s.d.) of the water-layer potentials feat_charge_w14 / w28 (raw8), computed over
# the vertices of 2,000 fast-pass surfaces. Must stay fixed for a trained model.
RAW8_MU14, RAW8_SD14, RAW8_MU28, RAW8_SD28 = -0.20, 0.52, -0.20, 0.52


def _read_split(path: Path) -> List[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


# ===========================================================================
# Atom featurization (typed-entity, element-keyed)
# ===========================================================================
# H-bond roles are assigned per element (clean_npz has no atom names):
# N => donor, O => acceptor, S => weak.
DONOR_ELEMS = frozenset({"N"})
ACCEPTOR_ELEMS = frozenset({"O"})
WEAK_ELEMS = frozenset({"S"})

# resnames that are monatomic ions / metals -> entity_type 3 (context, NOT ligand)
ION_RESNAMES = frozenset({
    "ZN", "CL", "NA", "CA", "MG", "MN", "CU", "FE", "K", "CO", "NI", "CD",
    "HG", "BR", "IOD", "I", "CS", "RB", "SR", "BA", "LI", "AL", "PT", "AU",
})
# common crystallization additives / buffers -> entity_type 3 (context, NOT "ligand")
ADDITIVE_BLOCKLIST = frozenset({
    "SO4", "GOL", "EOH", "EDO", "PEG", "PG4", "PGE", "1PE", "DMS", "ACT",
    "PO4", "MPD", "BEN", "FMT", "ACY", "TRS", "IMD", "MES", "EPE", "CIT",
    "TLA", "MLI", "BME", "DTT", "NO3", "NH4", "FLC", "CAC", "BOG",
})

# coarse residue-class buckets by chemical character (index into a 10-d
# one-hot); hetero residues use indices 7-9.
_RESCLASS_BUCKETS = {
    # 0 nonpolar/aliphatic
    "GLY": 0, "ALA": 0, "VAL": 0, "LEU": 0, "ILE": 0, "PRO": 0, "MET": 0,
    # 1 aromatic
    "PHE": 1, "TYR": 1, "TRP": 1,
    # 2 polar/hydroxyl
    "SER": 2, "THR": 2, "CYS": 2, "ASN": 3, "GLN": 3,  # 3 amide
    # 4 acidic
    "ASP": 4, "GLU": 4,
    # 5 basic
    "LYS": 5, "ARG": 5, "HIS": 5,
}
# remaining indices: 6 nucleic (rare), 7 ion, 8 additive/buffer, 9 other/ligand


def _featurize_atoms(prot_xyz: np.ndarray,
                     prot_elem: np.ndarray,
                     prot_resname: np.ndarray,
                     prot_is_het: np.ndarray,
                     prot_bfac: np.ndarray,
                     prot_resnum: np.ndarray,
                     prot_chain: np.ndarray,
                     cfg: MaSIFWaterConfig):
    """Typed-entity, element-keyed heavy-atom featurizer.

    Returns
    -------
    atom_xyz          : FloatTensor [N_a, 3]
    atom_feat         : FloatTensor [N_a, F]  (F == cfg.atom_feat_dim)
    atom_entity_type  : LongTensor  [N_a]     {1=protein, 2=ligand, 3=ion}

    Feature layout (concatenated, F = len(atom_elements)+3+1+1+resclass_dim):
        [ element one-hot (len(atom_elements)) ]
        [ donor, acceptor, weak (3) ]            <- element-level H-bond role
        [ is_het (1) ]
        [ bfac_z (1) ]                           <- per-protein z-scored B-factor
        [ resclass one-hot (resclass_dim) ]

    Ligand and protein atoms share the same element-keyed features; metals have
    their own element rows, unknown elements map to 'X'.
    """
    elements = list(cfg.atom_elements)
    # uppercase keys: prot_elem is uppercased below, the vocab is mixed case ('Cl', 'Zn', ...)
    elem_to_idx = {e.upper(): i for i, e in enumerate(elements)}
    x_idx = elem_to_idx.get("X", len(elements) - 1)   # fallback bucket

    n = prot_xyz.shape[0]
    # ---- drop hydrogens / deuterium (present in some clean_npz files) ----
    keep = np.ones(n, dtype=bool)
    if cfg.atom_drop_hydrogen:
        elem_str = np.char.upper(prot_elem.astype("U2"))
        keep &= (elem_str != "H") & (elem_str != "D")
    # ---- exclude waters from the atom set ----
    resn_u = np.char.upper(prot_resname.astype("U4"))
    keep &= (resn_u != "HOH") & (resn_u != "WAT") & (resn_u != "DOD")
    # ---- optionally drop all HETATM rows (protein-only atoms) ----
    is_het = prot_is_het.astype(bool)
    if not cfg.atom_emit_het:
        keep &= ~is_het

    xyz = prot_xyz[keep].astype(np.float32)
    elem = np.char.upper(prot_elem[keep].astype("U2"))
    resn = resn_u[keep]
    is_het = is_het[keep]
    bfac = prot_bfac[keep].astype(np.float32)
    resnum = prot_resnum[keep]
    chain = prot_chain[keep].astype("U4")
    n_a = xyz.shape[0]

    F = cfg.atom_feat_dim
    feat = np.zeros((n_a, F), dtype=np.float32)
    if n_a == 0:
        # empty atom set
        assert feat.shape[-1] == F, f"atom_feat dim {feat.shape[-1]} != {F}"
        return (torch.from_numpy(xyz), torch.from_numpy(feat),
                torch.zeros(0, dtype=torch.long))

    n_elem = len(elements)
    off_don = n_elem            # donor/acceptor/weak start
    off_het = n_elem + 3        # is_het
    off_bz = n_elem + 4         # bfac_z
    off_rc = n_elem + 5         # resclass one-hot start
    rc_dim = cfg.atom_resclass_dim
    assert off_rc + rc_dim == F, (
        f"atom_feat layout mismatch: off_rc({off_rc})+resclass({rc_dim}) != "
        f"atom_feat_dim({F}). Check cfg.atom_elements / atom_resclass_dim.")

    # ---- element one-hot (metals own rows; unknown -> 'X') ----
    n_fallback = 0
    for i, e in enumerate(elem):
        idx = elem_to_idx.get(str(e).upper(), x_idx)
        if idx == x_idx and str(e).upper() != "X":
            n_fallback += 1
        feat[i, idx] = 1.0
        if str(e) in DONOR_ELEMS:
            feat[i, off_don + 0] = 1.0
        if str(e) in ACCEPTOR_ELEMS:
            feat[i, off_don + 1] = 1.0
        if str(e) in WEAK_ELEMS:
            feat[i, off_don + 2] = 1.0
    # ---- is_het ----
    feat[:, off_het] = is_het.astype(np.float32)
    # ---- per-protein B-factor z-score (robust to all-equal) ----
    mu = float(bfac.mean()) if n_a else 0.0
    sd = float(bfac.std()) if n_a else 1.0
    feat[:, off_bz] = (bfac - mu) / (sd + 1e-6)

    # ---- entity_type + resclass via residue grouping (chain, resnum, resname) ----
    # A het residue is entity_type=2 (ligand) only if it has >= atom_ligand_min_heavy
    # heavy atoms and is not an ion/additive; else 3 (ion/additive). Protein rows are 1.
    entity = np.ones(n_a, dtype=np.int64)             # default protein=1
    # group key per atom
    res_keys = np.array(
        [f"{chain[i]}|{int(resnum[i])}|{resn[i]}" for i in range(n_a)])
    uniq, inv = np.unique(res_keys, return_inverse=True)
    heavy_count = np.bincount(inv, minlength=uniq.shape[0])
    for g in range(uniq.shape[0]):
        members = np.where(inv == g)[0]
        rname = resn[members[0]]
        if not is_het[members[0]]:
            ent = 1                                    # protein
        elif rname in ION_RESNAMES or heavy_count[g] == 1:
            ent = 3                                    # ion / lone metal
        elif (rname not in ADDITIVE_BLOCKLIST
              and heavy_count[g] >= cfg.atom_ligand_min_heavy):
            ent = 2                                    # bona-fide ligand
        else:
            ent = 3                                    # additive/buffer -> context
        entity[members] = ent
        # resclass bucket
        if rname in _RESCLASS_BUCKETS:
            rc = _RESCLASS_BUCKETS[rname]
        elif ent == 3 and (rname in ION_RESNAMES or heavy_count[g] == 1):
            rc = 7                                     # ion
        elif ent == 3:
            rc = 8                                     # additive/buffer
        else:
            rc = 9                                     # other/ligand
        rc = min(rc, rc_dim - 1)
        feat[members, off_rc + rc] = 1.0

    # warn if more than 2% of heavy atoms fall into the 'X' element bucket
    if n_a > 0 and n_fallback / n_a > 0.02:
        import warnings
        warnings.warn(
            f"_featurize_atoms: {n_fallback}/{n_a} ({100*n_fallback/n_a:.1f}%) "
            f"heavy atoms fell to the 'X' element bucket — extend cfg.atom_elements "
            f"(e.g. F/Br/I/Se) before relying on their chemistry.",
            stacklevel=2,
        )

    assert feat.shape[-1] == cfg.atom_feat_dim, (
        f"atom_feat dim {feat.shape[-1]} != cfg.atom_feat_dim "
        f"{cfg.atom_feat_dim}")
    return (torch.from_numpy(xyz),
            torch.from_numpy(feat),
            torch.from_numpy(entity))


class WaterBindDataset(Dataset):
    """Yields a dict per protein. All tensors are float32 / int64; coords in Å."""

    def __init__(
        self,
        cfg: MaSIFWaterConfig,
        split: str,
        project_root: Optional[Path] = None,
        max_proteins: Optional[int] = None,
        require_water: bool = True,
        shuffle: bool = False,
        shuffle_seed: int = 0,
    ):
        self.cfg = cfg
        root = Path(project_root or PROJECT_ROOT)
        # env MASIF_SURF_DIRNAME / MASIF_GEO_DIRNAME override the surface / geodesic directories of the config
        # (e.g. the all-component surfaces surfaces_npz_cav / surfaces_geo_cav).
        self.surf_dir = root / cfg.data_root / (os.environ.get("MASIF_SURF_DIRNAME") or cfg.surfaces_dirname)
        self.clean_dir = root / cfg.data_root / cfg.clean_dirname
        self.geo_dir = root / cfg.data_root / (os.environ.get("MASIF_GEO_DIRNAME") or cfg.geo_dirname)
        split_file = root / cfg.splits_dirname / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(f"split file missing: {split_file}")

        ids = _read_split(split_file)
        # keep entries for which both npz files exist
        usable = []
        for pid in ids:
            if (self.surf_dir / f"{pid}.npz").exists() and \
               (self.clean_dir / f"{pid}.npz").exists():
                usable.append(pid)
        # optional seeded shuffle before truncation, so max_proteins takes a random subset
        if shuffle:
            import random as _random
            _random.Random(shuffle_seed).shuffle(usable)
        self.pdb_ids = usable[: max_proteins] if max_proteins else usable
        self.split = split
        self.require_water = require_water

        if not self.pdb_ids:
            raise RuntimeError(
                f"no usable PDBs for split '{split}' under {root} "
                f"({self.surf_dir} and {self.clean_dir})"
            )

        # ---- FC80 per-dim standardization stats (optional) ----
        # Applied to surface_feat in __getitem__; missing file -> no standardization.
        self.fc80_mean = None
        self.fc80_std = None
        if cfg.using_fc80:
            stats_path = root / cfg.fc80_stats_path
            if stats_path.exists():
                st = np.load(stats_path)
                self.fc80_mean = torch.from_numpy(st["mean"].astype(np.float32))
                self.fc80_std = torch.from_numpy(st["std"].astype(np.float32)).clamp_min(1e-6)
            else:
                print(f"[dataset] WARNING: fc80 stats not found at {stats_path}; "
                      f"running WITHOUT input standardization. Provide the fc80 statistics file.")

    def _foreign_fc80(self, pid, n):
        """Standardised FC80 rows of another protein of the split (deterministic donor), resampled to n rows."""
        import random as _r
        ids = [p for p in self.pdb_ids if p != pid]
        if not ids: return None
        donor = ids[_r.Random(str(pid)).randrange(len(ids))]
        f = torch.from_numpy(np.load(self.surf_dir / f"{donor}.npz", allow_pickle=True)["fc80"]).float()
        if self.fc80_mean is not None: f = (f - self.fc80_mean) / self.fc80_std
        seed = int.from_bytes(str(pid).encode(), "little") % 2**32
        idx = torch.from_numpy(np.random.default_rng(seed).integers(0, f.shape[0], n))
        return f[idx]

    def __len__(self) -> int:
        return len(self.pdb_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        pid = self.pdb_ids[idx]
        surf = np.load(self.surf_dir / f"{pid}.npz", allow_pickle=True)
        clean = np.load(self.clean_dir / f"{pid}.npz", allow_pickle=True)

        xyz = torch.from_numpy(surf["surface_xyz"]).float()         # [N_s, 3]
        normal = torch.from_numpy(surf["surface_normal"]).float()   # [N_s, 3]
        faces = torch.from_numpy(surf["faces"]).long()              # [N_f, 3]

        # ---- build surface feature tensor ----
        if self.cfg.using_fc80:
            _abl = os.environ.get("MASIF_ABLATE_FC80", "")
            _sf = getattr(self.cfg, "surf_feat", "") or os.environ.get("MASIF_SURF_FEAT", "")   # config, else environment
            if "fc80" in surf.files:
                feats = torch.from_numpy(surf["fc80"]).float()      # [N_s, 80]
                if self.fc80_mean is not None:
                    feats = (feats - self.fc80_mean) / self.fc80_std    # per-dim z-score
            elif _sf in ("raw6", "raw6c", "raw8", "raw_geom", "raw_chem") or _abl == "1":
                feats = torch.zeros(xyz.shape[0], 80)               # fast-pass surfaces carry no fingerprint
            else:
                raise KeyError(f"{pid}: the surface file has no fingerprint (fc80) and this model needs it (surf_feat={_sf!r})")
            if _abl == "1":                                                 # input ablation: no surface fingerprint
                feats = torch.zeros_like(feats)
            elif _abl == "shuffle":                                         # test-time control: fingerprints of the same protein,
                g = torch.Generator().manual_seed(int.from_bytes(str(pid).encode(), "little") % 2**31)  # on random vertices
                feats = feats[torch.randperm(feats.shape[0], generator=g)]
            elif _abl == "foreign":                                         # test-time control: fingerprints of ANOTHER protein
                other = self._foreign_fc80(pid, feats.shape[0])
                if other is not None: feats = other
            elif _sf in ("raw_geom", "raw_chem"):   # three geometric or three chemical hand-crafted features
                keys = (("feat_curv_mean", "feat_curv_gauss", "feat_shape_idx") if _sf == "raw_geom"
                        else ("feat_charge", "feat_hbond", "feat_hphob"))
                mu6 = dict(feat_charge=-0.023, feat_hbond=-0.030, feat_hphob=-1.460, feat_curv_mean=0.066, feat_curv_gauss=-0.025, feat_shape_idx=0.061)
                sd6 = dict(feat_charge=0.916, feat_hbond=0.283, feat_hphob=2.733, feat_curv_mean=0.276, feat_curv_gauss=0.197, feat_shape_idx=0.410)
                raw = np.stack([(surf[k].astype(np.float32) - mu6[k]) / sd6[k] for k in keys], -1)
                feats = torch.zeros_like(feats); feats[:, :3] = torch.from_numpy(np.clip(raw, -5.0, 5.0))
            elif _sf == "raw6":         # the six hand-crafted MaSIF input features
                # (charge, H-bond, hydropathy, mean / Gaussian curvature, shape index) instead of the fingerprint;
                # standardised with fixed constants, clipped to [-5, 5], zero-padded to 80-d (same architecture).
                raw = np.stack([surf[k] for k in ("feat_charge", "feat_hbond", "feat_hphob",
                                                  "feat_curv_mean", "feat_curv_gauss", "feat_shape_idx")], -1).astype(np.float32)
                mu = np.array([-0.023, -0.030, -1.460, 0.066, -0.025, 0.061], np.float32)
                sd = np.array([0.916, 0.283, 2.733, 0.276, 0.197, 0.410], np.float32)
                feats = torch.zeros_like(feats)
                feats[:, :6] = torch.from_numpy(np.clip((raw - mu) / sd, -5.0, 5.0))
            elif _sf == "raw6c":        # all-component surfaces: the six features (as raw6) + a flag for vertices of internal
                # components (cavities, channels; comp_kind > 0 in the surface file) in the seventh channel. Files without the key
                # (outer surface only) give a zero flag, so the same model reads both kinds of surface.
                raw = np.stack([surf[k] for k in ("feat_charge", "feat_hbond", "feat_hphob",
                                                  "feat_curv_mean", "feat_curv_gauss", "feat_shape_idx")], -1).astype(np.float32)
                mu = np.array([-0.023, -0.030, -1.460, 0.066, -0.025, 0.061], np.float32)
                sd = np.array([0.916, 0.283, 2.733, 0.276, 0.197, 0.410], np.float32)
                feats = torch.zeros_like(feats)
                feats[:, :6] = torch.from_numpy(np.clip((raw - mu) / sd, -5.0, 5.0))
                if "comp_kind" in surf.files:
                    feats[:, 6] = torch.from_numpy((surf["comp_kind"] > 0).astype(np.float32))
            elif _sf == "raw8":         # the six features + the electrostatic potential in the water layer
                # (APBS potential 1.4 A and 2.8 A above the vertex along the normal, same units as feat_charge; fast-pass
                # surfaces only).
                raw = np.stack([surf[k] for k in ("feat_charge", "feat_hbond", "feat_hphob", "feat_curv_mean", "feat_curv_gauss",
                                                  "feat_shape_idx", "feat_charge_w14", "feat_charge_w28")], -1).astype(np.float32)
                mu = np.array([-0.023, -0.030, -1.460, 0.066, -0.025, 0.061, RAW8_MU14, RAW8_MU28], np.float32)
                sd = np.array([0.916, 0.283, 2.733, 0.276, 0.197, 0.410, RAW8_SD14, RAW8_SD28], np.float32)
                feats = torch.zeros_like(feats)
                feats[:, :8] = torch.from_numpy(np.clip((raw - mu) / sd, -5.0, 5.0))
        else:
            feats = torch.stack(
                [torch.from_numpy(surf[k]).float() for k in self.cfg.feature_keys],
                dim=-1,
            )                                                       # [N_s, D_s]
        if self.cfg.surface_emb_dim == 86 and feats.shape[-1] == 80:      # FC80 + six hand-crafted input features
            raw = np.stack([surf[k] for k in ("feat_charge", "feat_hbond", "feat_hphob",
                                              "feat_curv_mean", "feat_curv_gauss", "feat_shape_idx")], -1).astype(np.float32)
            mu = np.array([-0.023, -0.030, -1.460, 0.066, -0.025, 0.061], np.float32)
            sd = np.array([0.916, 0.283, 2.733, 0.276, 0.197, 0.410], np.float32)
            feats = torch.cat([feats, torch.from_numpy(np.clip((raw - mu) / sd, -5.0, 5.0))], dim=-1)
        assert feats.shape[-1] == self.cfg.surface_emb_dim, \
            f"{pid}: feats dim {feats.shape[-1]} != cfg.surface_emb_dim {self.cfg.surface_emb_dim}"

        # ---- water ground truth + patch occupancy label ----
        water = torch.from_numpy(clean["water_xyz"]).float()        # [N_w, 3]
        # training targets: drop high-B (disordered) waters; evaluation sets water_bfac_max = 0 and keeps all waters
        bmax = float(getattr(self.cfg, "water_bfac_max", 0.0))
        # Entries with PDB-REDO density scores (water_edia): keep waters with EDIA >= water_edia_min regardless of B
        # (B factors grow with resolution). Entries or waters without a score use the B rule. Active only together
        # with the B rule: water_bfac_max = 0 switches all target filtering off.
        emin = float(getattr(self.cfg, "water_edia_min", 0.0))
        if emin > 0 and bmax > 0 and water.shape[0] > 0 and "water_edia" in clean.files and clean["water_edia"].shape[0] == water.shape[0]:
            ed = torch.from_numpy(clean["water_edia"].astype("float32"))
            keep = ed >= emin
            if "water_bfac" in clean.files and clean["water_bfac"].shape[0] == water.shape[0]:
                keep = torch.where(torch.isfinite(ed), keep, torch.from_numpy(clean["water_bfac"].astype("float32")) < bmax)
            if bool(keep.any()):
                water = water[keep]
        elif bmax > 0 and water.shape[0] > 0 and "water_bfac" in clean.files:
            bf = torch.from_numpy(clean["water_bfac"].astype("float32"))
            if bf.shape[0] == water.shape[0]:
                wf = water[bf < bmax]
                if wf.shape[0] > 0:          # never leave 0 targets (a constant loss breaks backward)
                    water = wf
        if water.numel() == 0 and self.require_water:
            # cleaned entries have >= 1 water; guard anyway
            water = torch.zeros((0, 3), dtype=torch.float32)

        patch_has_water = torch.zeros(xyz.shape[0], dtype=torch.float32)
        if water.shape[0] > 0:
            dmat = torch.cdist(xyz, water)                          # [N_s, N_w]
            K = self.cfg.patch_label_k
            if K and K > 0:
                # union of each water's K nearest vertices -> positive (every water has a footprint)
                k = min(K, xyz.shape[0])
                nn_idx = torch.topk(dmat, k, dim=0, largest=False).indices  # [k, N_w]
                patch_has_water[nn_idx.reshape(-1)] = 1.0
            else:
                # fallback: fixed-radius rule
                min_to_water = dmat.min(dim=1).values               # [N_s]
                patch_has_water = (min_to_water <= self.cfg.patch_water_cutoff_A).float()

        sample = {
            "pdb_id": str(surf["pdb_id"]),
            "chains": str(surf["chains"]),
            "surface_xyz": xyz,
            "surface_normal": normal,
            "surface_feat": feats,
            "faces": faces,
            "water_xyz": water,
            "patch_has_water": patch_has_water,
        }

        # ---- vote targets (per-water k_v-NN assignment) ----
        # Each water claims its k_v nearest vertices as voters; a voter's target is
        # the nearest water that claimed it, so every water has voters. Euclidean
        # distance: waters lie off the surface, geodesic distance is undefined.
        if getattr(self.cfg, "emit_vote_targets", False):
            n_s = xyz.shape[0]
            voter_mask = torch.zeros(n_s, dtype=torch.bool)
            vote_target = torch.zeros(n_s, 3, dtype=torch.float32)
            if water.shape[0] > 0:
                dmat = torch.cdist(xyz, water)                         # [N_s, N_w]
                k_v = min(self.cfg.vote_k_v, n_s)
                nn_idx = torch.topk(dmat, k_v, dim=0, largest=False).indices  # [k_v, N_w]
                voter_mask[nn_idx.reshape(-1)] = True
                # claim mask: claim[i, w] = True iff vertex i is in water w's top-k_v
                claim = torch.zeros(n_s, water.shape[0], dtype=torch.bool)
                cols = torch.arange(water.shape[0]).repeat(k_v)        # matches nn_idx.reshape(-1)
                claim[nn_idx.reshape(-1), cols] = True
                # each voter's target = nearest CLAIMING water (per-vertex reduction)
                masked_d = torch.where(claim, dmat, torch.full_like(dmat, float("inf")))
                tgt_w = masked_d.argmin(dim=1)                         # [N_s]
                vote_target[voter_mask] = water[tgt_w[voter_mask]]
            sample["voter_mask"] = voter_mask
            sample["vote_target"] = vote_target

        # ---- heavy-atom branch (emit_atoms) ----
        # Adds the solute heavy atoms as a typed-entity set (water=0/protein=1/
        # ligand=2/ion=3): atom_xyz, atom_feat, atom_entity_type.
        if getattr(self.cfg, "emit_atoms", False):
            if getattr(self.cfg, "atom_residue_free", False) and getattr(self.cfg, "atom_ligand_label", False):
                # residue-free element + geometry features + an is_ligand column
                # (from prot_is_het); entity {protein=1, ligand=2}.
                from ..versions.query.atom_features import featurize_atoms_resfree_lig
                _px, _pe, _ph = clean["prot_xyz"], clean["prot_elem"], clean["prot_is_het"]
                if os.environ.get("MASIF_DROP_HET", "") == "1":
                    # test-time ablation: no hetero groups in the atom stream (ligands, cofactors, ions,
                    # buffers); selenomethionine stays, with its flag unchanged
                    _rn = np.char.upper(np.asarray(clean["prot_resname"]).astype("U4"))
                    _keep = ~(np.asarray(_ph).astype(bool) & (_rn != "MSE"))
                    _px, _pe, _ph = _px[_keep], _pe[_keep], _ph[_keep]
                if os.environ.get("MASIF_HET_NOFLAG", "") == "1":
                    # test-time ablation: hetero atoms kept but labelled as polypeptide
                    # (is_ligand column 0, entity type protein) -> isolates the flag from the atoms themselves
                    _ph = np.zeros(len(_px), dtype=bool)
                _aw = os.environ.get("MASIF_ADD_WATER", "")
                if _aw:
                    # test-time diagnostic: given waters join the solute as hetero O atoms (as ligand oxygens).
                    #   first      true waters with a polar solute atom (N/O) within 3.5 A  (oracle first shell)
                    #   file:DIR   sites from DIR/<pid>.npy  (e.g. the confident sites of a first pass)
                    if _aw == "first":
                        _w = np.asarray(clean["water_xyz"], dtype=np.float32).reshape(-1, 3)
                        _el = np.char.upper(np.char.strip(np.asarray(_pe).astype("U2")))
                        _pol = np.asarray(_px, dtype=np.float32)[np.isin(_el, ["N", "O"])]
                        if len(_w) and len(_pol):
                            from scipy.spatial import cKDTree
                            _w = _w[cKDTree(_pol).query(_w)[0] <= 3.5]
                        else:
                            _w = _w[:0]
                    elif _aw.startswith("file:"):
                        _f = os.path.join(_aw[5:], f"{pid}.npy")
                        _w = np.load(_f).astype(np.float32).reshape(-1, 3) if os.path.exists(_f) else np.zeros((0, 3), np.float32)
                    else:
                        raise ValueError(f"MASIF_ADD_WATER={_aw!r}: expected 'first' or 'file:DIR'")
                    if len(_w):
                        _px = np.concatenate([np.asarray(_px, dtype=np.float32), _w], 0)
                        _pe = np.concatenate([np.asarray(_pe).astype("U2"), np.full(len(_w), "O", dtype="U2")])
                        _ph = np.concatenate([np.asarray(_ph).astype(bool), np.ones(len(_w), dtype=bool)])
                atom_xyz, atom_feat, atom_entity_type = featurize_atoms_resfree_lig(_px, _pe, _ph, self.cfg)
            elif getattr(self.cfg, "atom_residue_free", False):
                # element + local geometry only (reads prot_xyz, prot_elem);
                # entity_type = 1 for all atoms.
                from ..versions.query.atom_features import featurize_atoms_resfree
                atom_xyz, atom_feat, atom_entity_type = featurize_atoms_resfree(
                    clean["prot_xyz"], clean["prot_elem"], self.cfg,
                )
            else:
                atom_xyz, atom_feat, atom_entity_type = _featurize_atoms(
                    clean["prot_xyz"], clean["prot_elem"], clean["prot_resname"],
                    clean["prot_is_het"], clean["prot_bfac"], clean["prot_resnum"],
                    clean["prot_chain"], self.cfg,
                )
            sample["atom_xyz"] = atom_xyz                 # [N_a, 3]
            sample["atom_feat"] = atom_feat               # [N_a, F]
            sample["atom_entity_type"] = atom_entity_type # [N_a] (long)

        # geodesic encoder edges (optional); the encoder falls back to Euclidean kNN if the file is missing
        if self.cfg.use_geodesic:
            geo_path = self.geo_dir / f"{pid}.npz"
            if geo_path.exists():
                geo = np.load(geo_path)
                sample["surface_geo_edges"] = torch.from_numpy(geo["surface_geo_edges"]).long()
                sample["surface_geo_dist"] = torch.from_numpy(geo["surface_geo_dist"]).float()
        return sample


def masif_collate(samples: List[Dict]):
    """batch_size 1: return the sample unwrapped; otherwise return the list (caller iterates)."""
    if len(samples) == 1:
        return samples[0]
    return samples
