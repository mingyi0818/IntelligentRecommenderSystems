from typing import Dict, Tuple

import numpy as np
from scipy.stats import wilcoxon


def aligned_ndcg(
    left: Dict[str, dict],
    right: Dict[str, dict],
    metric: str = "ndcg@10",
) -> Tuple[np.ndarray, np.ndarray]:
    common = sorted(set(left.keys()) & set(right.keys()), key=int)
    a = np.array([left[u][metric] for u in common], dtype=np.float64)
    b = np.array([right[u][metric] for u in common], dtype=np.float64)
    return a, b


def one_sided_wilcoxon(a: np.ndarray, b: np.ndarray):
    """H1: mean(a) > mean(b), paired on users."""
    if len(a) == 0:
        return {"n_users": 0, "mean_diff": 0.0, "p_value": 1.0, "statistic": 0.0}
    stat, p = wilcoxon(a, b, alternative="greater", zero_method="wilcox")
    return {
        "n_users": len(a),
        "mean_diff": float(np.mean(a - b)),
        "p_value": float(p),
        "statistic": float(stat),
    }


def cohen_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if diff.std(ddof=1) == 0:
        return 0.0
    return float(diff.mean() / diff.std(ddof=1))
