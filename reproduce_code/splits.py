from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

from settings import POSITIVE_LABEL, SEED, TRAIN_FRAC, VAL_FRAC

Interaction = Tuple[int, int, float]


def group_by_user(rows: Iterable[Interaction]) -> Dict[int, List[Interaction]]:
    buckets: Dict[int, List[Interaction]] = defaultdict(list)
    for row in rows:
        buckets[row[0]].append(row)
    return dict(buckets)


def per_user_811(rows: List[Interaction], seed: int = SEED) -> Tuple[List[Interaction], List[Interaction], List[Interaction]]:
    """Per-user 80/10/10 split with the same edge cases as the paper pipeline."""
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []

    for _uid, user_rows in group_by_user(rows).items():
        chunk = list(user_rows)
        rng.shuffle(chunk)
        n = len(chunk)
        if n == 1:
            train.extend(chunk)
            continue

        n_train = max(1, int(n * TRAIN_FRAC))
        n_val = max(0, int(n * VAL_FRAC))
        n_test = n - n_train - n_val
        if n_test == 0 and n_val > 0:
            n_test = 1
            n_val -= 1
        elif n_test == 0:
            n_test = 1
            n_train = max(1, n_train - 1)

        train.extend(chunk[:n_train])
        val.extend(chunk[n_train : n_train + n_val])
        test.extend(chunk[n_train + n_val :])

    return train, val, test


def item_sets(rows: List[Interaction]) -> Dict[int, Set[int]]:
    out: Dict[int, Set[int]] = defaultdict(set)
    for u, i, _ in rows:
        out[u].add(i)
    return dict(out)


def test_users_with_yes(test_rows: List[Interaction]) -> Dict[int, Set[int]]:
    rel: Dict[int, Set[int]] = defaultdict(set)
    for u, i, r in test_rows:
        if r >= POSITIVE_LABEL:
            rel[u].add(i)
    return {u: items for u, items in rel.items() if items}


def split_summary(train, val, test, n_users_total: int) -> dict:
    test_rel = test_users_with_yes(test)
    pos_train = sum(1 for _, _, r in train if r >= POSITIVE_LABEL)
    return {
        "n_users_registered": n_users_total,
        "n_train_rows": len(train),
        "n_val_rows": len(val),
        "n_test_rows": len(test),
        "n_positive_train": pos_train,
        "n_eval_users": len(test_rel),
        "n_positive_test": sum(len(v) for v in test_rel.values()),
    }
