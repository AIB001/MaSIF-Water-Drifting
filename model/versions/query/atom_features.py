"""Residue-identity-free atom featurizer.

Features depend only on element and local geometry, so a protein, ligand or cofactor atom of the
same element is featurized identically; water positions are set by H-bond donor/acceptor geometry,
not by residue identity. Residue names and B-factors are never read.
  * featurize_atoms_resfree: entity_type is {water=0, heavy=1}; every atom is heavy (1), water
    candidates carry 0 in the refiner.
  * featurize_atoms_resfree_lig: additionally reads the HETATM flag and appends an is_ligand column
    (entity_type ligand = 2).

Feature layout (F = len(ATOM_ELEMENTS) + 5):
    [0 : E]   element one-hot (E = len(ATOM_ELEMENTS); unknown -> 'X')
    [E + 0]   donor capacity      (element-level: N)
    [E + 1]   acceptor capacity   (element-level: O)
    [E + 2]   weak donor/acceptor (element-level: S)
    [E + 3]   heavy-degree        (# heavy neighbours within HEAVY_BOND_A, /6)
    [E + 4]   is_metal            (element in METAL_ELEMS)

`query_emit` reads the donor/acceptor columns at DON_IDX / ACC_IDX to place
polar (lone-pair-directed) seeds.
"""
from __future__ import annotations

import numpy as np
import torch

# Residue-free element vocabulary. Common metals get their own rows; halogens,
# B and Se are included so ligand atoms rarely fall to 'X'.
ATOM_ELEMENTS = (
    "C", "N", "O", "S", "P",
    "F", "CL", "BR", "I", "B", "SE",
    "FE", "ZN", "MG", "CA", "MN", "CU", "NA", "K",
    "X",
)
_ELEM_TO_IDX = {e: i for i, e in enumerate(ATOM_ELEMENTS)}
_X_IDX = _ELEM_TO_IDX["X"]

DONOR_ELEMS = frozenset({"N"})
ACCEPTOR_ELEMS = frozenset({"O"})
WEAK_ELEMS = frozenset({"S"})
METAL_ELEMS = frozenset({"FE", "ZN", "MG", "CA", "MN", "CU", "NA", "K",
                         "CO", "NI", "CD", "HG", "LI", "AL", "PT", "AU", "SR",
                         "BA", "CS", "RB"})

HEAVY_BOND_A = 1.9          # covalent-ish neighbour radius for heavy-degree
_DEG_NORM = 6.0             # heavy-degree normaliser

# feature-vector column indices (used by query_emit and hbond)
N_ELEM = len(ATOM_ELEMENTS)
DON_IDX = N_ELEM + 0
ACC_IDX = N_ELEM + 1
WEAK_IDX = N_ELEM + 2
DEG_IDX = N_ELEM + 3
METAL_IDX = N_ELEM + 4
ATOM_FEAT_DIM = N_ELEM + 5          # == cfg.atom_feat_dim

ENTITY_WATER = 0
ENTITY_HEAVY = 1


def featurize_atoms_resfree(prot_xyz: np.ndarray, prot_elem: np.ndarray, cfg):
    """Element + geometry heavy-atom featurizer (no residue identity).

    Parameters
    ----------
    prot_xyz  : [N, 3] float    heavy + H atom coordinates from clean_npz
    prot_elem : [N]    <U2      element symbols (case-insensitive)
    cfg       : MaSIFWaterConfig

    Returns
    -------
    atom_xyz         : FloatTensor [N_a, 3]
    atom_feat        : FloatTensor [N_a, ATOM_FEAT_DIM]
    atom_entity_type : LongTensor  [N_a]  (all == ENTITY_HEAVY == 1)
    """
    xyz = np.ascontiguousarray(prot_xyz).astype(np.float32)
    elem = np.char.upper(np.asarray(prot_elem).astype("U2"))

    # ---- drop hydrogens (element-level; never residue-level) ----
    keep = (elem != "H") & (elem != "D")
    xyz = xyz[keep]
    elem = elem[keep]
    n_a = xyz.shape[0]

    F = ATOM_FEAT_DIM
    feat = np.zeros((n_a, F), dtype=np.float32)
    if n_a == 0:
        return (torch.from_numpy(xyz),
                torch.from_numpy(feat),
                torch.zeros(0, dtype=torch.long))

    # ---- element one-hot + element-level H-bond role + is_metal ----
    for i, e in enumerate(elem):
        idx = _ELEM_TO_IDX.get(str(e), _X_IDX)
        feat[i, idx] = 1.0
        if str(e) in DONOR_ELEMS:
            feat[i, DON_IDX] = 1.0
        if str(e) in ACCEPTOR_ELEMS:
            feat[i, ACC_IDX] = 1.0
        if str(e) in WEAK_ELEMS:
            feat[i, WEAK_IDX] = 1.0
        if str(e) in METAL_ELEMS:
            feat[i, METAL_IDX] = 1.0

    # ---- heavy-degree (geometry; same for protein and ligand atoms) ----
    # chunked distances to bound memory on large complexes.
    deg = np.zeros(n_a, dtype=np.float32)
    r2 = HEAVY_BOND_A * HEAVY_BOND_A
    CH = 2048
    for i in range(0, n_a, CH):
        q = xyz[i:i + CH]
        d2 = ((q[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)   # [c, N_a]
        deg[i:i + q.shape[0]] = ((d2 <= r2).sum(1) - 1).clip(min=0)  # exclude self
    feat[:, DEG_IDX] = np.minimum(deg / _DEG_NORM, 2.0)

    entity = np.full(n_a, ENTITY_HEAVY, dtype=np.int64)
    return (torch.from_numpy(xyz),
            torch.from_numpy(feat.astype(np.float32)),
            torch.from_numpy(entity))


# one extra feature column = is_ligand (the small-molecule label).
ENTITY_LIGAND = 2
IS_LIG_IDX = ATOM_FEAT_DIM            # the appended column index
ATOM_FEAT_DIM_LIG = ATOM_FEAT_DIM + 1     # 26


def featurize_atoms_resfree_lig(prot_xyz, prot_elem, prot_is_het, cfg):
    """Residue-free element + geometry featurizer with a ligand label.

    Same element one-hot / donor-acceptor / heavy-degree as featurize_atoms_resfree, plus:
      * an appended `is_ligand` column (1.0 for HETATM atoms), and
      * entity_type {protein-heavy = 1, ligand = 2} for the refiner's entity-typed edges.
    H-bond roles stay element-keyed (a ligand carbonyl O is an acceptor).
    Returns atom_xyz [N_a,3], atom_feat [N_a, ATOM_FEAT_DIM_LIG=26], atom_entity_type [N_a].
    """
    xyz = np.ascontiguousarray(prot_xyz).astype(np.float32)
    elem = np.char.upper(np.asarray(prot_elem).astype("U2"))
    is_het = np.asarray(prot_is_het).astype(bool)
    keep = (elem != "H") & (elem != "D")
    xyz = xyz[keep]; elem = elem[keep]; is_het = is_het[keep]
    n_a = xyz.shape[0]
    feat = np.zeros((n_a, ATOM_FEAT_DIM_LIG), dtype=np.float32)
    if n_a == 0:
        return torch.from_numpy(xyz), torch.from_numpy(feat), torch.zeros(0, dtype=torch.long)
    for i, e in enumerate(elem):
        idx = _ELEM_TO_IDX.get(str(e), _X_IDX)
        feat[i, idx] = 1.0
        if str(e) in DONOR_ELEMS:    feat[i, DON_IDX] = 1.0
        if str(e) in ACCEPTOR_ELEMS: feat[i, ACC_IDX] = 1.0
        if str(e) in WEAK_ELEMS:     feat[i, WEAK_IDX] = 1.0
        if str(e) in METAL_ELEMS:    feat[i, METAL_IDX] = 1.0
    deg = np.zeros(n_a, dtype=np.float32)
    r2 = HEAVY_BOND_A * HEAVY_BOND_A
    for i in range(0, n_a, 2048):
        q = xyz[i:i + 2048]
        d2 = ((q[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
        deg[i:i + q.shape[0]] = ((d2 <= r2).sum(1) - 1).clip(min=0)
    feat[:, DEG_IDX] = np.minimum(deg / _DEG_NORM, 2.0)
    feat[:, IS_LIG_IDX] = is_het.astype(np.float32)              # ligand label
    entity = np.where(is_het, ENTITY_LIGAND, ENTITY_HEAVY).astype(np.int64)
    return (torch.from_numpy(xyz), torch.from_numpy(feat), torch.from_numpy(entity))
