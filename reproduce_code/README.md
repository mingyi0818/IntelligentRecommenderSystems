# Reproduction code (ESWA manuscript §2–§3)

Scripts here rebuild the **per-user 80/10/10 splits**, **Top-10 ranking metrics** (user macro-average P/R/NDCG), and **paired Wilcoxon tests** reported for Stravl-Data.

## Layout

| File | Role |
|------|------|
| `settings.py` | Hyper-parameters and split seed (42) |
| `splits.py` | Per-user 8:1:1 logic |
| `ranking_metrics.py` | NDCG / P / R from score vectors |
| `significance.py` | Wilcoxon + Cohen *d* on paired users |
| `verify_splits.py` | Split counts vs §3.1 |
| `run_stravl_train_eval.py` | BPR, CLER, CV-CLER training + evaluation |
| `run_all_methods.py` | All 12 methods (BPR through ARFusion-Rec) |
| `run_significance.py` | Significance table from saved per-user metrics |

Model training reuses `travel_recommender/paper_pipeline.py` in the repository root (same code used for the paper runs). Split and metric definitions are duplicated in this folder so reviewers can read them without tracing the full project.

## Data

Place Stravl-Data at:

```
<repo>/dataset/Stravl_Travel_Preference_Data.csv
```

Download: https://github.com/Stravl/Stravl-Data

MovieLens-1M and Amazon loaders live in `travel_recommender/public_dataset_loaders.py` and follow the same split routine (`splits.per_user_811`).

## Usage

From the repository root (`d:\tourism` on our machine):

```bash
pip install -r submission_ESWA_Q1_EN/reproduce_code/requirements.txt

python submission_ESWA_Q1_EN/reproduce_code/verify_splits.py
python submission_ESWA_Q1_EN/reproduce_code/run_all_methods.py     # full 12-method comparison
python submission_ESWA_Q1_EN/reproduce_code/run_significance.py
```

Outputs go to `submission_ESWA_Q1_EN/reproduce_code/output/`:

- `split_summary_stravl.json` — expect `n_eval_users`: 24614
- `stravl_metrics.json` — BPR/CLER/CV-CLER macro P@10/R@10/NDCG@10 (quick run)
- `stravl_all_methods_metrics.json` — all 12 methods (full comparison matching Table 6)
- `significance_stravl.json` — paired Wilcoxon *p*-values

Training uses GPU when available; CPU works but is slower. Full Stravl training takes on the order of minutes on a single GPU.

## Expected numbers (paper Table 4, rounded)

| Method | NDCG@10 |
|--------|---------|
| BPR | 0.0488 |
| CLER | 0.0527 |
| CV-CLER | 0.0557 |

Small drift (<0.001) can appear across hardware / PyTorch builds because early stopping tracks validation BPR loss, not NDCG.
