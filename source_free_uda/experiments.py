from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from source_free_uda.augment import TwoViewSEMDataset, build_strong_transform, build_weak_transform
from source_free_uda.config import UDAConfig
from source_free_uda.predict import (
    load_adapted_student,
    run_adapted_inference,
    run_baseline_inference,
)
from source_free_uda.student_teacher import build_student, build_teacher, summarize_trainability
from source_free_uda.train import train_adaptation
from source_free_uda.validate import run_label_free_validation


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loaders(train_paths, val_paths, cfg: UDAConfig):
    strong = build_strong_transform(cfg)
    weak = build_weak_transform(cfg)
    train_loader = DataLoader(
        TwoViewSEMDataset(train_paths, strong, weak),
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        drop_last=len(train_paths) >= cfg.BATCH_SIZE,
    )
    val_loader = DataLoader(
        TwoViewSEMDataset(val_paths, strong, weak),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )
    return train_loader, val_loader


def run_experiment_suite(
    cfg: UDAConfig,
    train_paths: list,
    val_paths: list,
    all_paths: list,
    experiment_ids: list[str] | None = None,
) -> pd.DataFrame:
    """
    E0: original baseline only
    E1: projection-head-only SimSiam
    E2: last encoder stage + SimSiam (alpha=0, lambda=0)
    E3: last stage + SimSiam + teacher consistency + weight reg
    Each experiment re-initialises from the original checkpoint.
    """
    experiment_ids = experiment_ids or list(cfg.experiments)
    set_seed(cfg.RANDOM_SEED)
    device = cfg.resolve_device()
    cfg.ensure_dirs()

    # Preserve untouched original checkpoint copy
    original_copy = Path(cfg.OUTPUT_DIR) / "checkpoints" / "original_checkpoint_copy.pth"
    original_copy.parent.mkdir(parents=True, exist_ok=True)
    if not original_copy.exists():
        shutil.copy2(cfg.CHECKPOINT_PATH, original_copy)

    baseline_df, baseline_emb = run_baseline_inference(cfg.CHECKPOINT_PATH, all_paths, cfg)
    baseline_path = Path(cfg.OUTPUT_DIR) / "baseline_predictions.csv"
    baseline_df.to_csv(baseline_path, index=False)

    rows = []
    teacher, _ = build_teacher(cfg.CHECKPOINT_PATH, device)

    for exp_id in experiment_ids:
        set_seed(cfg.RANDOM_SEED)
        print(f"\n===== Running {exp_id} =====")
        if exp_id == "E0":
            rows.append(
                {
                    "experiment": "E0",
                    "description": "Original TinyViT baseline",
                    "best_val_loss": None,
                    "teacher_student_agreement": None,
                    "prediction_changed_rate": 0.0,
                    "collapse_warning": False,
                    "checkpoint": str(original_copy),
                    "notes": "No adaptation",
                }
            )
            continue

        local_cfg = copy.deepcopy(cfg)
        if exp_id == "E1":
            train_projection_only = True
            local_cfg.TEACHER_CONSISTENCY_WEIGHT = 0.0
            local_cfg.REGULARIZATION_WEIGHT = 0.0
            description = "Projection-head-only SimSiam"
        elif exp_id == "E2":
            train_projection_only = False
            local_cfg.TEACHER_CONSISTENCY_WEIGHT = 0.0
            local_cfg.REGULARIZATION_WEIGHT = 0.0
            description = "Final encoder stage + SimSiam"
        elif exp_id == "E3":
            train_projection_only = False
            description = "Final stage + SimSiam + consistency + weight reg"
        else:
            raise ValueError(f"Unknown experiment id: {exp_id}")

        student, _meta, original_weights = build_student(
            cfg.CHECKPOINT_PATH,
            device,
            projection_dim=cfg.PROJECTION_DIM,
            projection_hidden=cfg.PROJECTION_HIDDEN,
            predictor_hidden=cfg.PREDICTOR_HIDDEN,
            train_projection_only=train_projection_only,
        )
        summary = summarize_trainability(student)
        print(
            f"{exp_id} params total={summary['total']:,} "
            f"trainable={summary['trainable']:,} frozen={summary['frozen']:,}"
        )

        train_loader, val_loader = _make_loaders(train_paths, val_paths, local_cfg)
        result = train_adaptation(
            student,
            teacher,
            train_loader,
            val_loader,
            local_cfg,
            original_weights,
            experiment_id=exp_id,
        )
        val_report = run_label_free_validation(
            student, teacher, val_paths, local_cfg, original_weights
        )

        adapted_student = load_adapted_student(
            result["best_checkpoint"], cfg.CHECKPOINT_PATH, cfg, device=device
        )
        adapted_df, _ = run_adapted_inference(adapted_student, baseline_df, cfg)
        adapted_df.to_csv(
            Path(cfg.OUTPUT_DIR) / f"adapted_predictions_{exp_id}.csv", index=False
        )
        changed_rate = float(adapted_df["prediction_changed"].mean()) if len(adapted_df) else 0.0

        rows.append(
            {
                "experiment": exp_id,
                "description": description,
                "best_val_loss": result["best_val_loss"],
                "best_epoch": result["best_epoch"],
                "teacher_student_agreement": val_report["teacher_student_agreement"],
                "prediction_stability": val_report["prediction_stability"],
                "param_drift": val_report["param_drift"],
                "feature_variance_mean": val_report["feature_variance_mean"],
                "collapse_warning": val_report["collapse_warning"],
                "prediction_changed_rate": changed_rate,
                "checkpoint": str(result["best_checkpoint"]),
                "trainable_params": summary["trainable"],
                "notes": val_report["note"],
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_path = Path(cfg.OUTPUT_DIR) / "experiment_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    return summary_df
