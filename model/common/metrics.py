"""Water-prediction metric: Hungarian-matched precision/coverage + RMSD.

Matcher: cost = where(d <= 2*max_cutoff, d, 1e6 + d); one-to-one
linear_sum_assignment; precision/coverage counted per cutoff (A) on the matched
distances; matched RMSD over pairs within 2 A.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_metrics(pred_xyz: np.ndarray, true_xyz: np.ndarray,
                    cutoffs=(0.5, 1.0, 1.5, 2.0)):
    """Hungarian-matched precision/coverage and matched RMSD."""
    out = {f"prec@{c}": 0.0 for c in cutoffs}
    out.update({f"cov@{c}": 0.0 for c in cutoffs})
    out["matched_rmsd"] = float("nan")
    out["n_pred"] = int(pred_xyz.shape[0])
    out["n_true"] = int(true_xyz.shape[0])
    out["n_matched_2A"] = 0
    if pred_xyz.size == 0 or true_xyz.size == 0:
        return out
    d = np.linalg.norm(pred_xyz[:, None, :] - true_xyz[None, :, :], axis=-1)
    # one-to-one Hungarian matching; pairs beyond 2*max cutoff get a large cost
    cap = max(cutoffs) * 2
    cost = np.where(d <= cap, d, 1e6 + d)
    row_idx, col_idx = linear_sum_assignment(cost)
    matched_d = d[row_idx, col_idx]
    for c in cutoffs:
        good = matched_d <= c
        out[f"prec@{c}"] = float(good.sum() / max(pred_xyz.shape[0], 1))
        out[f"cov@{c}"] = float(good.sum() / max(true_xyz.shape[0], 1))
    matched_2 = matched_d[matched_d <= 2.0]
    out["n_matched_2A"] = int(matched_2.size)
    if matched_2.size:
        out["matched_rmsd"] = float(np.sqrt((matched_2 ** 2).mean()))
    return out
