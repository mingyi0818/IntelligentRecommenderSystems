#!/usr/bin/env python3
"""Paired Wilcoxon tests on per-user NDCG@10 (§3.1)."""

import json

from paths import OUTPUT_DIR
from significance import aligned_ndcg, cohen_d_paired, one_sided_wilcoxon

PAIRS = [
    ("CV-CLER", "BPR"),
    ("CV-CLER", "CLER"),
    ("CLER", "BPR"),
]


def main():
    src = OUTPUT_DIR / "stravl_metrics.json"
    if not src.is_file():
        raise SystemExit(f"Run run_stravl_train_eval.py first ({src} missing)")

    data = json.loads(src.read_text(encoding="utf-8"))
    blocks = data["results"]
    rows = []

    for a_name, b_name in PAIRS:
        pu_a = blocks[a_name]["per_user_metrics"]
        pu_b = blocks[b_name]["per_user_metrics"]
        vec_a, vec_b = aligned_ndcg(pu_a, pu_b)
        test = one_sided_wilcoxon(vec_a, vec_b)
        rows.append(
            {
                "comparison": f"{a_name} > {b_name}",
                "delta_ndcg@10": test["mean_diff"],
                "wilcoxon_p": test["p_value"],
                "cohen_d": cohen_d_paired(vec_a, vec_b),
                "n_users": test["n_users"],
            }
        )

    out_path = OUTPUT_DIR / "significance_stravl.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    for row in rows:
        print(
            f"{row['comparison']:22s}  dNDCG={row['delta_ndcg@10']:+.6f}  "
            f"p={row['wilcoxon_p']:.2e}  d={row['cohen_d']:.3f}  n={row['n_users']}"
        )
    print(f"\nwritten {out_path}")


if __name__ == "__main__":
    main()
