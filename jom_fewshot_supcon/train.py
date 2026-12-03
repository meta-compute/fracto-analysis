from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from jom_fewshot_supcon.config import JOMSupConConfig
from jom_fewshot_supcon.dataset import (
    EvalJOMDataset,
    TwoViewJOMDataset,
    build_eval_transform,
    build_train_transform,
    class_counts,
    discover_jom_records,
    save_split_manifest,
    stratified_split,
    validate_contrastive_ready,
    write_class_distribution,
)
from jom_fewshot_supcon.losses import combined_jom_loss
from jom_fewshot_supcon.model import build_jom_supcon_model, param_groups


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    preds = logits.argmax(dim=1)
    y_true = labels.cpu().numpy()
    y_pred = preds.cpu().numpy()
    # Lightweight metrics without depending on fracto_analysis.export behaviour
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    all_logits, all_labels = [], []
    for images, labels, _paths in loader:
        images = images.to(device)
        labels = labels.to(device)
        _features, _proj, logits = model(images)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    metrics = _metrics_from_logits(logits, labels)
    metrics["note"] = (
        "Metrics measure agreement with provisional pseudo-labels, "
        "not verified ground-truth accuracy."
    )
    return metrics


def train_one_epoch(model, loader, optimizer, device, cfg: JOMSupConConfig, ce_criterion):
    model.train()
    # Keep frozen backbone parts in eval for BN stability when head-only
    if not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()

    totals = {"ce": 0.0, "supcon": 0.0, "total": 0.0, "invalid_batches": 0}
    n = 0
    for view1, view2, labels, _paths in tqdm(loader, desc="train", leave=False):
        view1 = view1.to(device)
        view2 = view2.to(device)
        labels = labels.to(device)
        images = torch.cat([view1, view2], dim=0)
        dual_labels = torch.cat([labels, labels], dim=0)

        optimizer.zero_grad(set_to_none=True)
        _features, projections, logits = model(images)
        loss, info = combined_jom_loss(
            logits,
            projections,
            dual_labels,
            temperature=cfg.TEMPERATURE,
            lambda_supcon=cfg.LAMBDA_SUPCON,
            ce_criterion=ce_criterion,
        )
        if info.get("invalid_batch"):
            totals["invalid_batches"] += 1
            # Still train CE so the run continues, but surface the issue.
            print("WARNING invalid SupCon batch:", info.get("error"))
        loss.backward()
        if cfg.GRAD_CLIP_NORM:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.GRAD_CLIP_NORM,
            )
        optimizer.step()
        totals["ce"] += info["ce"]
        totals["supcon"] += info["supcon"]
        totals["total"] += info["total"]
        n += 1
    return {key: (value / max(n, 1) if key != "invalid_batches" else value) for key, value in totals.items()}


def save_checkpoint(path: Path, model, cfg: JOMSupConConfig, meta: dict, metrics: dict, phase: str):
    payload = {
        "experiment": "jom_fewshot_supcon",
        "phase": phase,
        "config": cfg.to_dict(),
        "steel_meta": meta,
        "metrics": metrics,
        "backbone_state_dict": {
            k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()
        },
        "projection_state_dict": {
            k: v.detach().cpu().clone() for k, v in model.projection.state_dict().items()
        },
        "jom_classifier_state_dict": {
            k: v.detach().cpu().clone() for k, v in model.jom_classifier.state_dict().items()
        },
        "note": "Experiment-local checkpoint. Does not replace the Steel TinyViT weights file.",
    }
    torch.save(payload, path)
    return path


def run_jom_supcon_experiment(cfg: JOMSupConConfig) -> dict:
    set_seed(cfg.RANDOM_SEED)
    device = cfg.resolve_device()
    run_dir = cfg.make_run_dir()
    cfg.save(run_dir / "config.json")

    readable, unreadable = discover_jom_records(cfg.DATASET_DIR)
    if unreadable:
        print(f"WARNING: {len(unreadable)} unreadable image(s):")
        for row in unreadable:
            print(" -", row["path"], row.get("error"))
    validate_contrastive_ready(readable, min_per_class=2)
    print("Readable class counts:", class_counts(readable))

    train_records, val_records = stratified_split(
        readable,
        train_per_class=cfg.TRAIN_PER_CLASS,
        val_per_class=cfg.VAL_PER_CLASS,
        seed=cfg.RANDOM_SEED,
    )
    save_split_manifest(train_records, val_records, run_dir / "split_manifest.csv")
    write_class_distribution(
        readable, unreadable, train_records, val_records, run_dir / "class_distribution.json"
    )
    print("Train counts:", class_counts(train_records))
    print("Val counts:", class_counts(val_records))
    print(
        "NOTE: Validation metrics only measure agreement with provisional pseudo-labels."
    )

    train_loader = DataLoader(
        TwoViewJOMDataset(train_records, build_train_transform(cfg.IMAGE_SIZE)),
        batch_size=min(cfg.BATCH_SIZE, len(train_records)),
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        drop_last=len(train_records) >= cfg.BATCH_SIZE,
    )
    val_loader = DataLoader(
        EvalJOMDataset(val_records, build_eval_transform(cfg.IMAGE_SIZE)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )

    model, steel_meta = build_jom_supcon_model(
        cfg.STEEL_CHECKPOINT,
        device,
        projection_dim=cfg.PROJECTION_DIM,
        projection_hidden=cfg.PROJECTION_HIDDEN,
    )
    (run_dir / "steel_checkpoint_reference.json").write_text(
        json.dumps(steel_meta, indent=2), encoding="utf-8"
    )

    ce_criterion = nn.CrossEntropyLoss()
    history = []
    best_score = -1.0
    best_state = None
    epochs_no_improve = 0

    def _run_phase(phase: str, n_epochs: int):
        nonlocal best_score, best_state, epochs_no_improve
        optimizer = torch.optim.AdamW(
            param_groups(model, cfg.HEAD_LR, cfg.BACKBONE_LR, cfg.WEIGHT_DECAY)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_epochs, 1), eta_min=1e-7
        )
        for epoch in range(1, n_epochs + 1):
            train_stats = train_one_epoch(
                model, train_loader, optimizer, device, cfg, ce_criterion
            )
            val_metrics = evaluate(model, val_loader, device)
            scheduler.step()
            row = {
                "phase": phase,
                "epoch": epoch,
                **{f"train_{k}": v for k, v in train_stats.items()},
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            history.append(row)
            print(
                f"[{phase}] epoch {epoch}/{n_epochs} "
                f"loss={row['train_total']:.4f} ce={row['train_ce']:.4f} "
                f"supcon={row['train_supcon']:.4f} val_macro_f1={row['val_macro_f1']:.4f}"
            )
            if val_metrics["macro_f1"] > best_score:
                best_score = val_metrics["macro_f1"]
                best_state = {
                    "backbone": {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()},
                    "projection": {
                        k: v.detach().cpu().clone() for k, v in model.projection.state_dict().items()
                    },
                    "jom_classifier": {
                        k: v.detach().cpu().clone()
                        for k, v in model.jom_classifier.state_dict().items()
                    },
                    "metrics": val_metrics,
                    "phase": phase,
                    "epoch": epoch,
                }
                epochs_no_improve = 0
                save_checkpoint(
                    run_dir / "checkpoints" / "best_model.pth",
                    model,
                    cfg,
                    steel_meta,
                    val_metrics,
                    phase,
                )
            else:
                epochs_no_improve += 1
                if (
                    cfg.EARLY_STOPPING_PATIENCE
                    and epochs_no_improve >= cfg.EARLY_STOPPING_PATIENCE
                ):
                    print(f"Early stopping in phase {phase} at epoch {epoch}")
                    break

    # Phase 1: heads only
    model.freeze_backbone()
    _run_phase("head_only", cfg.NUM_EPOCHS_HEAD)

    # Phase 2: optional last-stage fine-tune
    if cfg.UNFREEZE_LAST_STAGE and cfg.NUM_EPOCHS_FINETUNE > 0:
        model.unfreeze_last_stage()
        epochs_no_improve = 0
        _run_phase("last_stage_ft", cfg.NUM_EPOCHS_FINETUNE)

    save_checkpoint(
        run_dir / "checkpoints" / "final_model.pth",
        model,
        cfg,
        steel_meta,
        evaluate(model, val_loader, device),
        "final",
    )

    if best_state is not None:
        model.backbone.load_state_dict(best_state["backbone"])
        model.projection.load_state_dict(best_state["projection"])
        model.jom_classifier.load_state_dict(best_state["jom_classifier"])

    final_val = evaluate(model, val_loader, device)
    history_path = run_dir / "training_log.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_val_macro_f1": best_score,
                "final_val": final_val,
                "disclaimer": final_val["note"],
                "train_counts": class_counts(train_records),
                "val_counts": class_counts(val_records),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Confusion matrix plot
    try:
        import matplotlib.pyplot as plt

        cm = np.asarray(final_val["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), ["Brittle", "Ductile", "Mixed"])
        ax.set_yticks(range(3), ["Brittle", "Ductile", "Mixed"])
        ax.set_xlabel("Predicted (pseudo)")
        ax.set_ylabel("Actual (pseudo)")
        ax.set_title("JOM SupCon — pseudo-label agreement")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(run_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print("Could not save confusion matrix plot:", exc)

    # Embedding export for optional visualisation
    model.eval()
    with torch.no_grad():
        emb_rows = []
        for images, labels, paths in val_loader:
            images = images.to(device)
            features, projections, _logits = model(images)
            for path, label, feat, proj in zip(
                paths, labels.tolist(), features.cpu(), projections.cpu()
            ):
                emb_rows.append(
                    {
                        "path": path,
                        "pseudo_label_idx": int(label),
                        "feature": feat.numpy(),
                        "projection": proj.numpy(),
                    }
                )
        torch.save(emb_rows, run_dir / "embeddings" / "val_embeddings.pt")

    return {
        "run_dir": run_dir,
        "history": history,
        "final_val": final_val,
        "best_val_macro_f1": best_score,
        "train_counts": class_counts(train_records),
        "val_counts": class_counts(val_records),
        "unreadable": len(unreadable),
        "steel_meta": steel_meta,
    }
