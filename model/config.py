"""Hyperparameter configuration."""
from __future__ import annotations
from dataclasses import dataclass, field, fields
from typing import Tuple



@dataclass
class MaSIFWaterConfig:
    # ---------- I/O / data paths (project-relative; absolute resolved at runtime) ----------
    data_root: str = "data/masif_water"               # under PROJECT_ROOT
    surfaces_dirname: str = "surfaces_npz_fc80"        # surfaces with the 80-d MaSIF fingerprint (FC80)
    clean_dirname: str = "clean_npz"
    splits_dirname: str = "data/splits"

    # ---------- surface input feature set ----------
    # Default: the 80-d MaSIF fingerprint (FC80). To use scalar per-vertex
    # features instead, list their npz keys in feature_keys and set
    # surface_emb_dim to their count.
    surface_emb_dim: int = 80
    feature_keys: Tuple[str, ...] = ("fc80",)
    # per-dim standardization stats for FC80 (computed offline)
    fc80_stats_path: str = "data/masif_water/fc80_stats.npz"

    # ---------- surface encoder (Graph Transformer) ----------
    surface_hidden: int = 128
    surface_layers: int = 4
    surface_heads: int = 4
    surface_dropout: float = 0.15
    surface_knn: int = 16                              # Euclidean kNN on surface vertices
    surface_edge_rbf_dim: int = 16                     # RBF features for distance bias
    # When True, the encoder graph uses precomputed on-surface geodesic kNN
    # (surfaces_geo/<pdb>.npz) instead of Euclidean kNN, so edges do not cross
    # clefts. Falls back to Euclidean per protein if the file is missing.
    use_geodesic: bool = False
    geo_dirname: str = "surfaces_geo"

    # ---------- patch occupancy head ----------
    # Label rule: a vertex is positive if it is among the K nearest surface
    # vertices of any water (per-water K-nearest, density-invariant).
    # K=8 corresponds to an effective radius of ~1.9 Å.
    # patch_water_cutoff_A is used only when patch_label_k <= 0.
    patch_label_k: int = 8
    patch_water_cutoff_A: float = 2.5                  # fallback radius if patch_label_k<=0

    # ---------- anchor generation ----------
    anchor_r_normal: float = 1.8                       # Å, along outward normal

    # ---------- local heterogeneous EGNN ----------
    egnn_hidden: int = 96
    egnn_layers: int = 4
    egnn_ww_radius_A: float = 3.2                      # water-water edge radius
    egnn_ws_knn: int = 8                               # water -> nearest surface (active subset)
    egnn_ss_knn: int = 8                               # surface-surface within active subset
    # heterogeneous-graph type awareness: node type (surface/water) + edge type
    # (ss/ws/ww) embeddings so the shared message MLP can distinguish them
    # instead of inferring type from feature statistics.
    node_type_embed_dim: int = 8
    edge_type_embed_dim: int = 8

    # ---------- time / anchor-kind embeddings ----------
    time_embed_dim: int = 32
    anchor_kind_embed_dim: int = 8                     # one-hot then project

    # ---------- optimizer / training ----------
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.9995
    ema_warmup_steps: int = 5000
    batch_size: int = 1
    grad_accum: int = 4
    bf16: bool = True

    vote_k_v: int = 8                      # each water claims its k_v nearest vertices as voters
    normal_prior_A: float = 1.8            # per-vertex prior: vote_xyz = xyz + this*normal + disp
    # GeodesicVotePool: fine and coarse Gaussian sigmas (A) over the same 1-hop
    # geodesic edge set (reach ~5.5 A).
    pool_geo_sigma: Tuple[float, float] = (2.0, 4.5)
    encoder_dual_distance: bool = False
    emit_vote_targets: bool = False        # dataset: compute per-water k_v-NN voter_mask + vote_target
    vote_nll_warmup_epochs: int = 2        # run L_vote as plain Huber first, then switch to Gaussian NLL
    # inference decode
    vote_obj_threshold: float = 0.3        # tau_obj: soft gate over all vertices
    vote_cluster_eps_A: float = 1.0        # DBSCAN eps (waters can be ~1 A apart)
    vote_cluster_min_samples: int = 1
    vote_det_threshold: float = 0.3        # tau_det on noisy-OR cluster confidence

    emit_atoms: bool = False               # dataset: emit atom_xyz/atom_feat/atom_entity_type
    atom_emit_het: bool = True             # include HETATM rows (ligand=2 / ion=3 via classifier)
    atom_drop_hydrogen: bool = True        # drop hydrogen atoms (heavy-atom graph only)
    atom_ligand_min_heavy: int = 6         # het residue is entity_type=2 only if >= this many heavy atoms AND not blocklisted
    atom_elements: Tuple[str, ...] = (
        "C", "N", "O", "S", "P", "Cl", "Ca", "Zn", "Fe", "Mg", "Mn", "Cu", "X"
    )                                      # element vocab; metals have their own rows, unknown -> 'X'
    # atom_feat layout (asserted in _featurize_atoms):
    #   len(atom_elements) one-hot + donor/acceptor/weak(3) + is_het(1) + bfac_z(1) + resclass(10)
    atom_feat_dim: int = 28                # = 13 + 3 + 1 + 1 + 10  (must match atom_elements above)
    atom_resclass_dim: int = 10            # coarse residue-class one-hot buckets

    # --- typed-entity embedding (shared by AtomGraphEncoder + refiner; ligand-compat) ---
    n_entity_types: int = 4                # {0=water, 1=protein, 2=ligand, 3=ion}
    entity_embed_dim: int = 16

    # --- AtomGraphEncoder (frozen-coord EGNN over heavy atoms) ---
    atom_self_radius_A: float = 4.5        # atom-atom self graph radius
    atom_self_max_nbr: int = 16            # neighbour cap for atom self graph
    atom_layers: int = 3                   # EGNN message passes (coords frozen)
    atom_hidden: int = 64

    # --- AtomToSurfaceFusion (atom H-bond geometry -> surface vertices) ---
    atom_to_surface_knn: int = 8           # k for atom->surface bipartite cross-attention
    atom_to_surface_max_d_A: float = 8.0   # RBF max range for atom->surface edges
    _atom_branch_off: bool = False
    _surface_branch_off: bool = False      # atom-only mode: no surface information reaches the candidates
    surf_feat: str = ""                    # "" = fingerprint (or env MASIF_SURF_FEAT); raw6/raw6c/raw8/raw_geom/raw_chem = hand-crafted MaSIF input features (see dataset.py)

    # --- EquivariantRefiner (sole coordinate-motion channel) ---
    refine_rounds: int = 1
    refine_w_atom_knn: int = 8             # k for candidate->atom edges
    refine_w_surf_knn: int = 8             # k for candidate->surface edges
    edge_type_embed_dim: int = 8           # refiner edge-type embedding width
    refine_edge_rbf_dim: int = 16          # refiner edge RBF feature dim
    refine_edge_rbf_max_A: float = 8.0     # refiner edge RBF max range
    egnn_ww_radius_A: float = 3.2          # water<->water radius-graph radius
    refine_ww_max_nbr: int = 32            # water<->water neighbour cap
    time_embed_dim: int = 32               # fourier time embedding dim (diffusion/flow)


    diff_sigma_min: float = 0.1            # Å, smallest noise level
    diff_sigma_max: float = 3.0            # Å, largest noise level
    diff_n_steps_infer: int = 20           # reverse steps in predict()
    set_nms_radius_A: float = 0.5           # sub-0.5 Å NMS to drop near-duplicate candidates
    set_det_threshold: float = 0.3          # tau on learned candidate confidence


    _use_query_field: bool = False
    atom_residue_free: bool = False
    # --- query emission ---
    query_radial_offsets: Tuple[float, ...] = (1.6, 2.2, 2.8, 3.4, 4.0)  # 2nd-shell normal-fan offsets (A)
    query_hbond_len_A: float = 2.8            # water-O to donor/acceptor projection length for polar seeds
    query_cavity_pair_lo_A: float = 4.0       # polar-pair separation band for cavity-bridge midpoints
    query_cavity_pair_hi_A: float = 6.0
    query_grid_dedup_A: float = 0.7           # voxel grid-dedup edge length on the emitted cloud
    query_infer_max_q: int = 20000            # hard query cap at inference
    query_train_max_q: int = 6000             # subsampled query budget at train (positives kept + neg cap)
    query_emit_normal: bool = True
    query_emit_polar: bool = True
    query_emit_cavity: bool = True
    query_angular_per_cone: int = 1
    query_cone_half_angle_deg: float = 35.0
    # --- iterative converger (reuses the refiner) ---
    query_rounds: int = 4                     # iterative equivariant refine rounds
    # --- targets / losses ---
    query_soft_label_s_A: float = 0.7         # soft occupancy target bandwidth: t_q = exp(-(d_q/s)^2)
    query_r_cap_A: float = 1.5               # offset loss gate: only queries with d_q<r_cap pull toward a water
    query_k_rec: int = 8                      # per-true-water nearest-query count for the recall term
    query_sal_lo_A: float = 1.0               # saliency label band: water in [lo,hi] off a vertex -> positive
    query_sal_hi_A: float = 3.5
    query_neg_per_pos: float = 3.0            # hard-negative cap (neg:pos ratio) in L_occ + train query subsample
    # --- decode (cap-filter BEFORE cluster -> conf-weighted centroid -> NMS) ---
    query_cap: float = 0.10
    query_cluster_distance_A: float = 1.52    # single-link cluster radius on the converged cloud
    query_clash_distance_A: float = 2.2       # global NMS radius (physical water-water spacing ~2.8A)
    query_center: bool = True                 # per-protein centering (bf16 numerics); undone at predict exit


    dcc_n_samples: int = 8000               # emitter cloud cap M at inference (bounded by reach, not decode)
    dcc_K: int = 3                          # multi-sample draws
    dcc_n_steps_infer: int = 12             # x0-predict/renoise reverse steps
    dcc_sigma_min: float = 0.3              # VE schedule min (A)
    dcc_sigma_max: float = 1.5              # VE schedule max (A)
    dcc_train_max_q: int = 3000             # water-aware subsampled train query budget
    dcc_neg_per_pos: float = 3.0            # hard-negative cap in the train subsample
    dcc_p_roll: float = 0.5                 # 2-step rollout probability in training (matches the inference input distribution)
    dcc_conf_bins: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)  # UPPER edges; +1 overflow/null bin
    dcc_conf_pos_cutoff_A: float = 1.0      # all_conf = P(d_near <= this)
    dcc_cluster_distance_A: float = 1.0     # decode single-link radius
    dcc_clash_distance_A: float = 2.2       # decode NMS radius (physical water spacing)
    dcc_cap: float = 0.0                    # tau on all_conf at decode
    dcc_fape_clamp_A: float = 4.0           # FAPE-clamped denoise loss clamp
    dcc_match_cutoff_A: float = 4.0         # Hungarian gate (same cap as metrics.py)
    dcc_decode_max_keep: int = 8000
    lambda_denoise_dcc: float = 1.0
    lambda_conf_dcc: float = 0.5            # pLDDT-style binned-distance CE
    lambda_spacing_dcc: float = 0.3
    lambda_rec_dcc: float = 0.5             # per-true-water coverage (miss -> gradient)
    lambda_card_dcc: float = 0.1            # advisory cardinality regularizer
    lambda_sal_dcc: float = 0.1

    _use_ranker_gen: bool = False
    ranker_hidden: int = 128            # WaterRanker H_B
    ranker_layers: int = 3              # invariant message-passing rounds
    ranker_knn: int = 16                # candidate kNN graph for the ranker
    ranker_conf_bins: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0)
    ranker_agree_radii: Tuple[float, ...] = (1.0, 1.8, 2.8)   # cross-draw consensus radii
    ranker_conf_pos_cutoff_A: float = 1.0      # s = P(d_near <= this)
    ranker_cluster_distance_A: float = 0.7     # decode single-link radius (sub-Hbond -> dedupe only)
    ranker_clash_distance_A: float = 2.8       # decode NMS radius (Hbond spacing)
    ranker_cap: float = 0.0                    # tau on ranker score at decode
    ranker_decode_max_keep: int = 24000
    lambda_denoise_ranker: float = 1.0         # Stage-1 generator FAPE
    lambda_sal_ranker: float = 0.2             # Stage-1 trunk stabilizer
    lambda_plddt_ranker: float = 1.0           # Stage-2 binned-distance CE
    lambda_rep_ranker: float = 1.0             # Stage-2 representative BCE (candidate is a Hungarian-matched winner)
    lambda_ent_ranker: float = 0.05            # Stage-2 entropy floor (anti-collapse)

    sharp_score: bool = False                # enable the sub-A sharp score path in WaterRanker.score
    sharp_score_tau_A: float = 0.35          # sharpness of exp(-E[d]/tau): 0.2A->0.56, 0.9A->0.08
    sharp_score_close_cutoff_A: float = 0.5  # P(d<=this) term in the sharp score (sub-A gate)
    lambda_reg_sharp: float = 1.0            # SmoothL1(E[d], d_near) — sharpens the continuous estimate
    lambda_plddt_sharp: float = 1.0
    lambda_rep_sharp: float = 0.5
    lambda_ent_sharp: float = 0.05           # entropy floor

    atom_anchor_rbf: bool = False          # fine banded RBF on water<->atom edges
    atom_rbf_min_A: float = 1.2        # band lower edge (below vdW contact)
    atom_rbf_max_A: float = 4.5        # band upper edge (2nd-shell H-bond)
    refine_reknn: bool = False
    hbgeo_feats: bool = False
    atom_ligand_label: bool = False
    atom_emit: bool = False
    atom_emit_cone_deg: float = 30.0
    atom_emit_radii: Tuple[float, ...] = (2.5, 2.8, 3.1)
    atom_emit_cone_n: int = 4
    # Training targets: drop waters with B-factor >= this (0 = off).
    water_bfac_max: float = 0.0
    water_edia_min: float = 0.0            # entries with PDB-REDO density scores: keep waters with EDIA >= this instead of the B rule (0 = off)


    flow_prior_sigma_min: float = 0.5       # anchor prior = emitter + U(min,max)*N(0,1)
    flow_prior_sigma_max: float = 4.0
    flow_match_cutoff_A: float = 2.0        # coupling: anchor is positive iff a GT water within this
    flow_k_per_water: int = 8               # OT-style: each water claims <=k nearest anchors (straighter flows)
    flow_sigma_min_path: float = 0.01       # tiny along-path noise channel (sigma_min)
    flow_n_steps: int = 10                  # Euler-ODE inference steps per draw
    flow_t_eps: float = 0.05                # floor on (1-t) in endpoint->velocity v=(x1_hat-x_t)/(1-t)
    flow_K: int = 3                         # ensemble draws at inference (pooled cloud)
    flow_n_samples: int = 8000
    flow_train_max_q: int = 3000
    lambda_flow: float = 1.0           # endpoint SmoothL1 (the flow-matching coordinate loss)
    lambda_conf_flow: float = 0.1           # aux focal-BCE on the refiner conf logit (warm signal for ranker)
    lambda_sal_flow: float = 0.2            # trunk saliency stabilizer


    _use_hbond: bool = False
    _use_hbond_gen: bool = False
    hbond_neighbor_A: float = 1.9      # covalent-neighbour radius for the anti-bond H-bond direction

    # =================================================================
    # One-step drifting generator (Deng et al. 2026, arXiv 2602.04770). Shares trunk / emitter / refiner /
    # ranker / decode with the flow generator; the refiner maps a prior point a = X0 + sigma * eps to a water
    # position in one pass. Training: per structure, positives = crystallographic waters, negatives = the
    # generated points; loss || x - sg(x + V) ||^2. Also reads flow_K / flow_n_samples / flow_prior_sigma_min|max.
    # =================================================================
    _use_drift: bool = False                 # full model (drifting generator + frozen ranker): rank stage / eval
    _use_drift_gen: bool = False             # stage 1: drifting generator (trainer.py)
    drift_taus: Tuple[float, ...] = (0.3, 0.7, 1.5)   # kernel temperatures in Angstrom, exp(-d / tau)
    drift_normalize: bool = True       # Deng et al. App. A.6: each V_tau divided by its RMS, then summed; False = mean, in A
    drift_clamp_A: float = 0.0         # optional per-point cap on |V| (0 = off)
    drift_sigma_cond: bool = True            # feed the prior width sigma (scaled to [0,1]) into the refiner's t input
    drift_train_subsample: str = "uniform"
    drift_train_max_q: int = 3000            # points per structure per step
    drift_pos_cutoff_A: float = 1.0          # conf-head label + frac_pos: generated point within this of a water
    # conf-head label of the drifting generator:
    #   "within" generated point within drift_pos_cutoff_A of a water (default)
    #   "shell"  point within (distance of the water's nearest generated point + drift_conf_shell_b) of that water
    #   "share"  soft label: every water spreads a total of 1 over the points within drift_conf_share_R of it,
    #            softmax(-d / drift_conf_share_T); a point's target = its summed share, clipped to 1 (pairs with a cluster-sum decode)
    drift_conf_label: str = "within"
    drift_conf_shell_b: float = 0.2
    drift_conf_share_R: float = 1.5
    drift_conf_share_T: float = 0.3
    drift_train_conf_only: bool = False      # freeze everything except refiner.confidence_head (positions unchanged)
    lambda_drift: float = 1.0
    lambda_conf_drift: float = 0.1
    lambda_sal_drift: float = 0.2


    # ---------- runtime ----------
    seed: int = 0
    device: str = "cuda"                               # falls back to cpu in scripts if unavailable
    num_workers: int = 0                               # DataLoader workers

    def __post_init__(self):
        # non-FC80 features: one key per input dimension
        if self.feature_keys != ("fc80",) and len(self.feature_keys) != self.surface_emb_dim:
            raise ValueError(
                f"feature_keys has {len(self.feature_keys)} entries but "
                f"surface_emb_dim={self.surface_emb_dim}. For FC80 use "
                f"feature_keys=('fc80',) and surface_emb_dim=80."
            )

    @property
    def using_fc80(self) -> bool:
        return self.feature_keys == ("fc80",) and self.surface_emb_dim in (80, 86)

    @classmethod
    def from_dict(cls, d):
        # build a config from a stored dict; keys that are not fields are ignored
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
