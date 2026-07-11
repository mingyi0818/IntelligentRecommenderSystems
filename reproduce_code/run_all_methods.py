#!/usr/bin/env python3
"""Train all 13 methods on Stravl and write macro + per-user Top-10 metrics.

Methods: BPR, MultimodalCF, LightGCN, SimGCL, LightGCL, SGL, CL4SRec,
         MMSSL, MMSSL-decoupled, MMGCL, CLER, CV-CLER, ARFusion-Rec.
"""

import json
import sys
import time
from pathlib import Path

import repo_imports  # noqa: F401
from paths import OUTPUT_DIR, STRAVL_CSV, REPO_ROOT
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

import torch
from torch.utils.data import DataLoader

from travel_recommender.paper_pipeline import (
    BPRDataset,
    CL4SRecModel,
    CLERModel,
    CVCLERModel,
    LightGCLModel,
    LightGCNModel,
    MFModel,
    MMGCLModel,
    MMSSLDecoupledModel,
    MMSSLModel,
    MultimodalCFModel,
    SGLModel,
    SimGCLModel,
    TrainConfig,
    bpr_loss,
    build_bipartite_adj,
    build_train_adj,
    evaluate_topk,
    evaluate_topk_per_user,
    init_cvcler_from_cler,
    load_rec_data,
    set_seed,
    train_bpr_model,
)

# ── ARFusion-Rec imports ──────────────────────────────────────────────
_ARFUSION_DIR = REPO_ROOT / "ARFusion_Research"
if str(_ARFUSION_DIR) not in sys.path:
    sys.path.insert(0, str(_ARFUSION_DIR))

from arfusion_recommender.arfusion_model import (
    ARFusionModel,
    warm_start_from_cler,
)
from arfusion_recommender.configs import STRAVL_BEST
from arfusion_recommender.pipeline import (
    build_bipartite_adj as arf_build_adj,
    user_positive_counts,
)

# ── Helpers ───────────────────────────────────────────────────────────


def run_method(name, model, data, cfg, **train_kw):
    """Train via train_bpr_model (handles MF, GNN, CL types automatically)."""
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


def run_arfusion(name, data, cfg, cler_trained):
    """Train ARFusion-Rec warm-started from CLER using dataset-specific best config."""
    t0 = time.time()
    device = torch.device(cfg.device)

    arf_cfg = STRAVL_BEST
    arf = ARFusionModel(
        data.n_users, data.n_items, data.user_features.shape[1],
        dim=cfg.embed_dim,
        n_gnn_layers=arf_cfg.n_gnn_layers,
        use_graph=arf_cfg.use_graph,
        score_mode=arf_cfg.score_mode,
    )
    warm_start_from_cler(arf, cler_trained)
    arf = arf.to(device)
    arf.set_user_features(data.user_features)
    arf.set_user_log_counts(user_positive_counts(data))
    arf.set_adj(arf_build_adj(data, device))

    train_loader = DataLoader(BPRDataset(data, "train"), batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(BPRDataset(data, "val"), batch_size=cfg.batch_size, shuffle=False)

    optimizer = torch.optim.Adam(arf.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    best_val = float("inf")
    patience_counter = 0
    best_state = None
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(arf_cfg.max_epochs):
        arf.train()
        arf.clear_cache()
        train_losses = []
        for batch in train_loader:
            users, pos, neg = [x.to(device) for x in batch]
            optimizer.zero_grad()
            if arf.use_graph:
                arf.clear_cache()
                arf.propagate()
            loss = bpr_loss(arf.score(users, pos), arf.score(users, neg))
            loss = loss + arf_cfg.cl_weight * arf.ui_contrastive_loss(users, pos)
            loss = loss + arf_cfg.cv_weight * arf.cross_view_loss(users)
            loss = loss + arf_cfg.pbd_weight * arf.profile_distillation_loss(users)
            loss.backward()
            optimizer.step()
            if arf.use_graph:
                arf.clear_cache()
            train_losses.append(loss.item())

        arf.eval()
        if arf.use_graph:
            with torch.no_grad():
                arf.propagate()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                users, pos, neg = [x.to(device) for x in batch]
                val_losses.append(bpr_loss(arf.score(users, pos), arf.score(users, neg)).item())

        t_loss = float(sum(train_losses) / max(len(train_losses), 1))
        v_loss = float(sum(val_losses) / max(len(val_losses), 1))
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        scheduler.step(v_loss)
        print(f"  [{name}] Epoch {epoch + 1}/{arf_cfg.max_epochs} train={t_loss:.4f} val={v_loss:.4f}", flush=True)

        if v_loss < best_val:
            best_val = v_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in arf.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= arf_cfg.patience:
                print(f"  [{name}] Early stop at epoch {epoch + 1}", flush=True)
                break

    if best_state is not None:
        arf.load_state_dict(best_state)
        arf = arf.to(device)
        arf.set_user_features(data.user_features)
        arf.set_user_log_counts(user_positive_counts(data))
        arf.set_adj(arf_build_adj(data, device))

    metrics = evaluate_topk(arf, data, k=TOP_K, device=str(device))
    per_user = evaluate_topk_per_user(arf, data, k=TOP_K, device=str(device))
    elapsed = time.time() - t0
    return {
        "method": name,
        "metrics": metrics,
        "per_user_metrics": {str(u): v for u, v in per_user.items()},
        "history": history,
        "train_time_sec": elapsed,
    }


# ── Main ──────────────────────────────────────────────────────────────


def main():
    set_seed(SEED)
    if not STRAVL_CSV.is_file():
        raise SystemExit(f"Stravl CSV not found: {STRAVL_CSV}")

    print("Loading Stravl data...", flush=True)
    data = load_rec_data(str(STRAVL_CSV))
    feat_dim = data.user_features.shape[1]
    print(f"  n_users={data.n_users}, n_items={data.n_items}, feat_dim={feat_dim}", flush=True)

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
    trained = {}

    # ── 1. BPR ────────────────────────────────────────────────────────
    print("\n=== BPR ===", flush=True)
    results["BPR"], trained["BPR"] = run_method(
        "BPR", MFModel(data.n_users, data.n_items, cfg.embed_dim), data, cfg)

    # ── 2. Multimodal CF ──────────────────────────────────────────────
    print("\n=== Multimodal CF ===", flush=True)
    results["MultimodalCF"], trained["MultimodalCF"] = run_method(
        "MultimodalCF",
        MultimodalCFModel(data.n_users, data.n_items, feat_dim, dim=cfg.embed_dim),
        data, cfg)

    # ── 3. LightGCN ───────────────────────────────────────────────────
    print("\n=== LightGCN ===", flush=True)
    results["LightGCN"], trained["LightGCN"] = run_method(
        "LightGCN", LightGCNModel(data.n_users, data.n_items, cfg.embed_dim, n_layers=3), data, cfg)

    # ── 4. SimGCL ─────────────────────────────────────────────────────
    print("\n=== SimGCL ===", flush=True)
    results["SimGCL"], trained["SimGCL"] = run_method(
        "SimGCL", SimGCLModel(data.n_users, data.n_items, cfg.embed_dim, n_layers=3), data, cfg)

    # ── 5. LightGCL ───────────────────────────────────────────────────
    print("\n=== LightGCL ===", flush=True)
    results["LightGCL"], trained["LightGCL"] = run_method(
        "LightGCL", LightGCLModel(data.n_users, data.n_items, cfg.embed_dim, n_layers=3), data, cfg)

    # ── 6. SGL ────────────────────────────────────────────────────────
    print("\n=== SGL ===", flush=True)
    results["SGL"], trained["SGL"] = run_method(
        "SGL", SGLModel(data.n_users, data.n_items, cfg.embed_dim, n_layers=3), data, cfg)

    # ── 7. CL4SRec ────────────────────────────────────────────────────
    print("\n=== CL4SRec ===", flush=True)
    cl4s = CL4SRecModel(data.n_users, data.n_items, cfg.embed_dim, temperature=cfg.ui_temperature)
    results["CL4SRec"], trained["CL4SRec"] = run_method(
        "CL4SRec", cl4s, data, cfg,
        use_cl=True, cl_fn=lambda u, i, m=cl4s: m.contrastive_loss(u, i))

    # ── 8. MMSSL ──────────────────────────────────────────────────────
    print("\n=== MMSSL ===", flush=True)
    results["MMSSL"], trained["MMSSL"] = run_method(
        "MMSSL",
        MMSSLModel(data.n_users, data.n_items, feat_dim, cfg.embed_dim, n_layers=3, temperature=cfg.cv_temperature),
        data, cfg)

    # ── 9. MMSSL-decoupled ────────────────────────────────────────────
    print("\n=== MMSSL-decoupled ===", flush=True)
    results["MMSSL-decoupled"], trained["MMSSL-decoupled"] = run_method(
        "MMSSL-decoupled",
        MMSSLDecoupledModel(data.n_users, data.n_items, feat_dim, cfg.embed_dim, n_layers=3, temperature=cfg.cv_temperature),
        data, cfg)

    # ── 10. MMGCL ─────────────────────────────────────────────────────
    print("\n=== MMGCL ===", flush=True)
    results["MMGCL"], trained["MMGCL"] = run_method(
        "MMGCL",
        MMGCLModel(data.n_users, data.n_items, feat_dim, cfg.embed_dim, n_layers=3, temperature=cfg.cv_temperature),
        data, cfg)

    # ── 11. CLER ──────────────────────────────────────────────────────
    print("\n=== CLER ===", flush=True)
    cler = CLERModel(data.n_users, data.n_items, cfg.embed_dim, use_cl=True, ui_temperature=cfg.ui_temperature)
    results["CLER"], trained["CLER"] = run_method(
        "CLER", cler, data, cfg,
        use_cl=True, cl_fn=lambda u, i, m=cler: m.contrastive_loss(u, i))

    # ── 12. CV-CLER ───────────────────────────────────────────────────
    print("\n=== CV-CLER ===", flush=True)
    cv = CVCLERModel(
        data.n_users, data.n_items, feat_dim, cfg.embed_dim,
        use_cross_view=True, use_ui_cl=True,
        cv_temperature=cfg.cv_temperature, ui_temperature=cfg.ui_temperature)
    init_cvcler_from_cler(cv, trained["CLER"])
    results["CV-CLER"], trained["CV-CLER"] = run_method("CV-CLER", cv, data, cfg)

    # ── 13. ARFusion-Rec ──────────────────────────────────────────────
    print("\n=== ARFusion-Rec ===", flush=True)
    results["ARFusion-Rec"] = run_arfusion("ARFusion-Rec", data, cfg, trained["CLER"])

    # ── Save ──────────────────────────────────────────────────────────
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
    out_path = OUTPUT_DIR / "stravl_all_methods_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Results Summary ===", flush=True)
    for name, block in results.items():
        m = block["metrics"]
        print(
            f"{name:18s}  P@10={m['precision@10']:.4f}  "
            f"R@10={m['recall@10']:.4f}  NDCG@10={m['ndcg@10']:.4f}  "
            f"users={m['n_eval_users']}",
            flush=True,
        )
    print(f"\nwritten {out_path}", flush=True)


if __name__ == "__main__":
    main()