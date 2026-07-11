#!/usr/bin/env python3
"""Print Stravl split statistics (§2.1 / §3.1)."""

import json

import repo_imports  # noqa: F401
from paths import OUTPUT_DIR, STRAVL_CSV
from splits import split_summary

from travel_recommender.paper_pipeline import load_rec_data


def main():
    if not STRAVL_CSV.is_file():
        raise SystemExit(f"Stravl CSV not found: {STRAVL_CSV}")

    data = load_rec_data(str(STRAVL_CSV))
    summary = split_summary(data.train, data.val, data.test, data.n_users)
    summary["form_feat_dim"] = int(data.user_features.shape[1])
    summary["n_items"] = data.n_items
    summary["split"] = "per-user 80/10/10, seed=42"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "split_summary_stravl.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nwritten {out_path}")


if __name__ == "__main__":
    main()
