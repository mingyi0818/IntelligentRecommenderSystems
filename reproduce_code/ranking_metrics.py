import math
from typing import Callable, Dict, Set

import numpy as np

from settings import TOP_K


def dcg_at_k(hits_in_order, k):
    return sum(1.0 / math.log2(rank + 2) for rank, hit in enumerate(hits_in_order[:k]) if hit)


def single_user_metrics(relevant: Set[int], ranked_items, k=TOP_K):
    top = ranked_items[:k]
    hits = len(set(top) & relevant)
    prec = hits / k
    rec = hits / len(relevant) if relevant else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    hit_flags = [1 if item in relevant else 0 for item in top]
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    ndcg = dcg_at_k(hit_flags, k) / idcg if idcg > 0 else 0.0
    return {
        f"precision@{k}": prec,
        f"recall@{k}": rec,
        f"f1@{k}": f1,
        f"ndcg@{k}": ndcg,
    }


def macro_average(per_user: Dict[int, dict], k=TOP_K) -> dict:
    if not per_user:
        z = 0.0
        return {
            f"precision@{k}": z,
            f"recall@{k}": z,
            f"f1@{k}": z,
            f"ndcg@{k}": z,
            "n_eval_users": 0,
        }
    keys = [f"precision@{k}", f"recall@{k}", f"f1@{k}", f"ndcg@{k}"]
    out = {key: float(np.mean([m[key] for m in per_user.values()])) for key in keys}
    out["n_eval_users"] = len(per_user)
    return out


def evaluate_from_scores(
    test_relevant: Dict[int, Set[int]],
    train_items: Dict[int, Set[int]],
    val_items: Dict[int, Set[int]],
    score_fn: Callable[[int], np.ndarray],
    k=TOP_K,
) -> tuple:
    per_user = {}
    for uid, relevant in test_relevant.items():
        scores = np.asarray(score_fn(uid), dtype=np.float64)
        mask = train_items.get(uid, set()) | val_items.get(uid, set())
        for item_id in mask:
            scores[item_id] = -1e9
        ranked = np.argsort(-scores)[:k]
        per_user[uid] = single_user_metrics(relevant, ranked.tolist(), k=k)
    return per_user, macro_average(per_user, k=k)
