#!/usr/bin/env python3
"""Train BPR / CLER / CV-CLER on Stravl and write macro + per-user Top-10 metrics."""

import json
import time

import repo_imports  # noqa: F401
from paths import OUTPUT_DIR, STRAVL_CSV
from settings import (
    BATCH_SIZE,
    EARLY_STOP_PATIENCE,
    EMBED_DIM,
    LAMBDA_CV,
    LAMBDA_UI,
    LEARNING_RATE,
    MAX_EPOCHS,
    SEED,
    TEMPERATURE,
    TOP_K,
)

from travel_recommender.paper_pipeline import (
    CLERModel,
    CVCLERModel,
    MFModel,
    TrainConfig,
    evaluate_topk,
    evaluate_topk_per_user,
    init_cvcler_from_cler,
    load_rec_data,
    set_seed,
    train_bpr_model,
)


def run_method(name, model, data, cfg, **train_kw):
    t0 = time.time()
    trained, history = train_bpr_model(model, data, cfg, method_name=name, **train_kw)
    metrics = evaluate_topk(trained, data, k=TOP_K, device=cfg.device)
    per_user = evaluate_topk_per_user(trained, data, k=TOP_K, device=cfg.device)
    elapsed = time.time() - t0
    return {
        "method": name,
        "metrics": metrics,
        "per_user_metrics": {str(u): v for u, v in per_user.items()},
        "history": history,
        "train_time_sec": elapsed,
    }, trained


def main():
    set_seed(SEED)
    if not STRAVL_CSV.is_file():
        raise SystemExit(f"Stravl CSV not found: {STRAVL_CSV}")

    data = load_rec_data(str(STRAVL_CSV))
    feat_dim = data.user_features.shape[1]
    cfg = TrainConfig(
        embed_dim=EMBED_DIM,
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        max_epochs=MAX_EPOCHS,
        patience=EARLY_STOP_PATIENCE,
        cl_weight=LAMBDA_UI,
        cv_weight=LAMBDA_CV,
        cv_temperature=TEMPERATURE,
        ui_temperature=TEMPERATURE,
    )

    results = {}
    results["BPR"], _ = run_method("BPR", MFModel(data.n_users, data.n_items, cfg.embed_dim), data, cfg)

    cler = CLERModel(data.n_users, data.n_items, cfg.embed_dim, use_cl=True, ui_temperature=cfg.ui_temperature)
    results["CLER"], cler_trained = run_method(
        "CLER",
        cler,
        data,
        cfg,
        use_cl=True,
        cl_fn=lambda u, i, m=cler: m.contrastive_loss(u, i),
    )

    cv = CVCLERModel(
        data.n_users,
        data.n_items,
        feat_dim,
        cfg.embed_dim,
        use_cross_view=True,
        use_ui_cl=True,
        cv_temperature=cfg.cv_temperature,
        ui_temperature=cfg.ui_temperature,
    )
    init_cvcler_from_cler(cv, cler_trained)
    results["CV-CLER"], _ = run_method("CV-CLER", cv, data, cfg)

    payload = {
        "config": {
            "embed_dim": cfg.embed_dim,
            "form_feat_dim": int(feat_dim),
            "split": "per-user 80/10/10",
            "cv_weight": cfg.cv_weight,
            "cl_weight": cfg.cl_weight,
            "seed": SEED,
        },
        "results": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "stravl_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, block in results.items():
        m = block["metrics"]
        print(
            f"{name:8s}  P@10={m['precision@10']:.4f}  "
            f"R@10={m['recall@10']:.4f}  NDCG@10={m['ndcg@10']:.4f}  "
            f"users={m['n_eval_users']}"
        )
    print(f"\nwritten {out_path}")


if __name__ == "__main__":
    main()
