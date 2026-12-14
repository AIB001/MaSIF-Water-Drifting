"""Generator + separate frozen-cloud ranker.

Two separate models:
  * generator = the diffusion decoder without confidence/coverage terms
    (loss = FAPE denoise + saliency, ranker/losses.py).
  * `WaterRanker` = a separate SE(3)-invariant GNN trained offline on a disk-cached cloud with
    binned distance-to-nearest-water + a rep head. It shares no trunk with the generator.

MaSIFWaterRanker subclasses MaSIFWaterDCC to reuse the trunk, emitter, EGNN refiner and rollout.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import torch
from torch import nn, Tensor

from ..query.model import MaSIFWaterQuery  # noqa: F401
from ..dcc.model import MaSIFWaterDCC
from ..dcc.decode import find_centroids_dcc as _find_centroids   # voxel single-link + member-MAX + NMS
from ..dcc.diffusion import ve_sigma_ladder
from ...common.graph_ops import knn_graph_xy, scatter_mean


# --------------------------------------------------------------------------- #
# WaterRanker: a separate SE(3)-invariant GNN over the frozen cloud
# --------------------------------------------------------------------------- #
class _RankerMP(nn.Module):
    """One invariant message-passing round over a candidate kNN graph (coords frozen)."""
    def __init__(self, h: int, e: int):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * h + e, h), nn.GELU(), nn.Linear(h, h))
        self.upd = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.LayerNorm(h))

    def forward(self, h: Tensor, edges: Tensor, edge_attr: Tensor) -> Tensor:
        src, dst = edges[0], edges[1]
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        agg = scatter_mean(m, dst, dim_size=h.shape[0])
        return self.upd(torch.cat([h, agg], dim=-1))


class WaterRanker(nn.Module):
    """Predicts, per cloud point, a distance-bin distribution + an 'am-I-the-winner'
    rep logit, from rotation-INVARIANT scalar inputs only. Score s = exp(-E[d])*sigmoid(rep)."""
    def __init__(self, cfg):
        super().__init__()
        H = int(cfg.surface_hidden); HB = int(cfg.ranker_hidden)
        self.cfg = cfg
        self.radii = tuple(cfg.ranker_agree_radii)
        self.bins = tuple(cfg.ranker_conf_bins)
        self.n_bins = len(self.bins) + 1
        self.rbf_dim = 16
        in_dim = H + len(self.radii) + 1 + 3        # ctx + agree + tvar + geom(3)
        # optional per-candidate H-bond geometry, 4 features:
        # [d_nearest_donor, cone_cos_donor, d_nearest_acceptor, cone_cos_acceptor].
        self.n_hbgeo = 4 if bool(getattr(cfg, "hbgeo_feats", False)) else 0
        in_dim += self.n_hbgeo
        self.node0 = nn.Sequential(nn.Linear(in_dim, HB), nn.GELU(), nn.LayerNorm(HB))
        e_dim = self.rbf_dim + 1                     # RBF(||dx||) + dx.n_hat
        self.layers = nn.ModuleList([_RankerMP(HB, e_dim) for _ in range(int(cfg.ranker_layers))])
        self.bin_head = nn.Sequential(nn.Linear(HB, HB), nn.GELU(), nn.Linear(HB, self.n_bins))
        self.rep_head = nn.Linear(HB, 1)
        self.register_buffer("_bin_centers", torch.tensor(
            [b for b in self.bins] + [self.bins[-1] + 1.0]), persistent=False)

    @staticmethod
    def _rbf(d: Tensor, n: int, dmax: float) -> Tensor:
        centers = torch.linspace(0, dmax, n, device=d.device)
        return torch.exp(-((d.unsqueeze(-1) - centers) ** 2) / (2 * (dmax / n) ** 2))

    def forward(self, node_feats: Tensor, xyz: Tensor, nrm_nn: Tensor) -> Tuple[Tensor, Tensor]:
        """node_feats [M, in_dim], xyz [M,3] (frozen), nrm_nn [M,3] nearest-surface normal."""
        M = xyz.shape[0]
        h = self.node0(node_feats)
        if M > 1:
            e = knn_graph_xy(xyz.float(), xyz.float(), min(int(self.cfg.ranker_knn), M))
            dx = xyz[e[0]] - xyz[e[1]]
            d = dx.norm(dim=-1)
            ndot = (dx * nrm_nn[e[1]]).sum(-1, keepdim=True)
            edge_attr = torch.cat([self._rbf(d, self.rbf_dim, 8.0), ndot], dim=-1)
            for layer in self.layers:
                h = layer(h, e, edge_attr)
        bin_logits = self.bin_head(h)
        rep_logit = self.rep_head(h).squeeze(-1)
        return bin_logits, rep_logit

    def expected_dist(self, bin_logits: Tensor) -> Tensor:
        return (torch.softmax(bin_logits.float(), -1) * self._bin_centers).sum(-1)

    def _p_close_at(self, bin_logits: Tensor, cutoff_A: float) -> Tensor:
        """P(d_near <= cutoff_A): softmax mass in bins within cutoff_A. Spread in [0,1]."""
        nle = int((torch.tensor(self.bins) <= float(cutoff_A) + 1e-6).sum().item())
        return torch.softmax(bin_logits.float(), -1)[:, :max(nle, 1)].sum(-1).clamp(1e-6, 1.0)

    def p_close(self, bin_logits: Tensor) -> Tensor:
        """Calibrated P(d_near <= ranker_conf_pos_cutoff_A)."""
        return self._p_close_at(bin_logits, float(self.cfg.ranker_conf_pos_cutoff_A))

    def score(self, bin_logits: Tensor, rep_logit: Tensor) -> Tensor:
        # Terms are combined additively in [0,1], so no single term can drive the score to ~0.
        if bool(getattr(self.cfg, "sharp_score", False)):
            # sharp: rank by the continuous predicted distance, exp(-E[d]/tau) + P(d<=0.5),
            # so a 0.2 A candidate outranks a 0.9 A one; the winner head adds a low-weight dedup prior.
            ed = self.expected_dist(bin_logits).clamp(min=0.0)
            tau = float(getattr(self.cfg, "sharp_score_tau_A", 0.35))
            sharp = torch.exp(-ed / max(tau, 1e-3))
            pc = self._p_close_at(bin_logits, float(getattr(self.cfg, "sharp_score_close_cutoff_A", 0.5)))
            return (0.5 * sharp + 0.3 * pc + 0.2 * torch.sigmoid(rep_logit.float())).clamp(1e-6, 1.0)
        return (0.5 * self.p_close(bin_logits) + 0.5 * torch.sigmoid(rep_logit.float())).clamp(1e-6, 1.0)


# --------------------------------------------------------------------------- #
# ranker model
# --------------------------------------------------------------------------- #
class MaSIFWaterRanker(MaSIFWaterDCC):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.gen_mode = bool(getattr(cfg, "_use_ranker_gen", False))
        if not self.gen_mode:
            self.ranker = WaterRanker(cfg)

    # ---- generator rollout (reuses _refine/_emit); stores per-step x0 for tvar ----
    @torch.no_grad()
    def _rollout(self, X0: Tensor, cond: Dict, generator=None):
        cfg = self.cfg; dev = X0.device
        sigmas = ve_sigma_ladder(cfg, dev); T = sigmas.shape[0]; K = int(getattr(cfg, "dcc_K", 3))
        draws, tvars = [], []
        for d in range(K):
            g = torch.Generator(device=dev); g.manual_seed(1234 + d)
            x = X0 + float(sigmas[0]) * torch.randn(X0.shape, device=dev, generator=g)
            stack = []
            for k in range(T):
                x0, _ = self._refine(x, cond, k / max(T - 1, 1), generator=g)
                stack.append(x0)
                x = x0 + float(sigmas[k + 1]) * torch.randn(x0.shape, device=dev, generator=g) if k < T - 1 else x0
            draws.append(x)
            tvars.append(torch.stack(stack, 0).std(0).norm(dim=-1))   # [Q] x0-trajectory spread
        return torch.cat(draws, 0), draws, torch.cat(tvars, 0)

    # ---- invariant ranker features on the (frozen) cloud (shared by eval and ranker training) ----
    @torch.no_grad()
    def ranker_features(self, Xall: Tensor, draws: List[Tensor], tvar: Tensor, cond: Dict):
        dev = Xall.device
        from scipy.spatial import cKDTree
        ctx = self._cand_ctx_knn(Xall, cond["h_v"], cond["surface_xyz"], 8)        # [M,256] FC80 chem
        K = len(draws); Q = draws[0].shape[0]
        Xn = [d.cpu().numpy() for d in draws]
        trees = [cKDTree(x) for x in Xn]
        radii = tuple(self.cfg.ranker_agree_radii)
        agree = torch.zeros(Xall.shape[0], len(radii), device=dev)
        for d in range(K):
            for ri, r in enumerate(radii):
                cnt = torch.zeros(Q)
                for d2 in range(K):
                    if d2 == d: continue
                    near = trees[d2].query_ball_point(Xn[d], r)
                    cnt += torch.tensor([1.0 if len(nl) else 0.0 for nl in near])
                agree[d * Q:(d + 1) * Q, ri] = (cnt / max(K - 1, 1)).to(dev)
        surf = cond["surface_xyz"]; nrm = cond["surface_normal"]
        stree = cKDTree(surf.cpu().numpy())
        dvert_np, vidx = stree.query(Xall.cpu().numpy(), k=1)
        vidx_t = torch.as_tensor(vidx, device=dev, dtype=torch.long)
        dvert = torch.as_tensor(dvert_np, device=dev, dtype=torch.float32)
        nrm_nn = nrm[vidx_t]
        ndot = (Xall - surf[vidx_t]).mul(nrm_nn).sum(-1) / (dvert + 1e-6)
        acount = torch.zeros(Xall.shape[0], device=dev)
        if cond["atom_xyz"].shape[0]:
            atree = cKDTree(cond["atom_xyz"].cpu().numpy())
            ac = atree.query_ball_point(Xall.cpu().numpy(), 3.4)
            acount = torch.tensor([len(a) for a in ac], device=dev, dtype=torch.float32) / 10.0
        geom = torch.stack([dvert.clamp(max=6.0) / 6.0, ndot.clamp(-1, 1), acount.clamp(max=5.0)], dim=-1)
        tvarf = torch.nan_to_num(tvar, nan=3.0, posinf=3.0).clamp(max=3.0).unsqueeze(-1)
        feats = torch.cat([ctx, agree, tvarf, geom], dim=-1)
        if bool(getattr(self.cfg, "hbgeo_feats", False)):
            feats = torch.cat([feats, self._hbgeo_feats(Xall, cond)], dim=-1)   # + H-bond cone geometry
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)   # guard against non-finite features
        return feats, nrm_nn

    @torch.no_grad()
    def _hbgeo_feats(self, Xall: Tensor, cond: Dict) -> Tensor:
        """Per-candidate H-bond geometry. For the nearest donor (N) and nearest acceptor (O):
        [normalised distance, cone-cos = alignment of (cand - atom) with that atom's anti-bond
        H-bond direction]. A water ~2.8 A out along the lone-pair axis gives small d, cos ~1. Returns [M,4]."""
        import numpy as np
        from scipy.spatial import cKDTree
        from ..query.atom_features import DON_IDX, ACC_IDX
        from ..hbond.model import compute_atom_hbond_dir          # lazy: avoid an import cycle
        dev = Xall.device; M = Xall.shape[0]
        out = torch.zeros(M, 4, device=dev)
        ax = cond.get("atom_xyz"); af = cond.get("atom_feat")
        if ax is None or af is None or ax.shape[0] == 0 or M == 0:
            out[:, 0] = 1.0; out[:, 2] = 1.0                    # donors/acceptors "far"
            return out
        af = af.to(ax.device)
        hbd = compute_atom_hbond_dir(ax, af, float(getattr(self.cfg, "hbond_neighbor_A", 1.9)))
        Xn = Xall.detach().cpu().numpy()
        axn = ax.detach().cpu().numpy(); hbn = hbd.detach().cpu().numpy()
        don = (af[:, DON_IDX] > 0.5).detach().cpu().numpy()
        acc = (af[:, ACC_IDX] > 0.5).detach().cpu().numpy()
        for mask, off in ((don, 0), (acc, 2)):
            if int(mask.sum()) == 0:
                out[:, off] = 1.0; continue
            sub = axn[mask]; subdir = hbn[mask]
            t = cKDTree(sub)
            dd, ii = t.query(Xn, k=1)
            out[:, off] = torch.tensor(np.clip(dd / 3.5, 0.0, 2.0), device=dev, dtype=torch.float32)
            vec = Xn - sub[ii]; vn = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-6
            cosang = np.nan_to_num((vec / vn * subdir[ii]).sum(1))
            out[:, off + 1] = torch.tensor(cosang, device=dev, dtype=torch.float32)
        return torch.nan_to_num(out, 0.0)

    @torch.no_grad()
    def predict(self, batch: Dict[str, Tensor], generator=None) -> Dict[str, Tensor]:
        cfg = self.cfg
        center, cb = self._center_batch(batch)
        cond, patch_logit = self._encode_cond(cb)
        dev = cond["surface_xyz"].device
        X0 = self._emit(cond, cb, max_q=int(getattr(cfg, "dcc_n_samples", 8000)), generator=generator)
        if X0.shape[0] == 0:
            empty = torch.zeros(0, 3, device=dev)
            return {"water_xyz": empty, "confidence": torch.zeros(0, device=dev),
                    "patch_logit": patch_logit, "all_preds": empty, "all_conf": torch.zeros(0, device=dev)}
        Xall, draws, tvar = self._rollout(X0, cond, generator)
        if self.gen_mode:
            all_conf = torch.ones(Xall.shape[0], device=dev)          # uniform: generator coverage proxy
        else:
            feats, nrm_nn = self.ranker_features(Xall, draws, tvar, cond)
            bin_logits, rep_logit = self.ranker(feats, Xall, nrm_nn)
            all_conf = torch.nan_to_num(self.ranker.score(bin_logits, rep_logit), nan=0.0)
        cents, conf = _find_centroids(
            Xall, all_conf, cap=float(getattr(cfg, "ranker_cap", 0.0)),
            cluster_distance=float(cfg.ranker_cluster_distance_A),
            clash_distance=float(cfg.ranker_clash_distance_A),
            max_keep=int(getattr(cfg, "ranker_decode_max_keep", 24000)))
        return {"water_xyz": cents + center, "confidence": conf, "patch_logit": patch_logit,
                "all_preds": Xall + center, "all_conf": all_conf}
