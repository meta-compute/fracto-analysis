from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from source_free_uda.augment import TwoViewSEMDataset, build_strong_transform, build_weak_transform
from source_free_uda.config import UDAConfig
from source_free_uda.predict import prediction_stability
from source_free_uda.student_teacher import parameter_drift
from source_free_uda.train import evaluate_ssl


@torch.no_grad()
def embedding_collapse_stats(student, loader, device) -> dict:
    student.eval()
    feats = []
    for view1, _view2, _weak, _paths in loader:
        view1 = view1.to(device)
        z = student.encode(view1)
        feats.append(z.cpu())
    if not feats:
        return {"feature_variance_mean": None, "feature_std_mean": None, "collapse_warning": True}
    matrix = torch.cat(feats, dim=0)
    var = matrix.var(dim=0)
    std = matrix.std(dim=0)
    collapse = bool(var.mean().item() < 1e-4)
    return {
        "feature_variance_mean": float(var.mean().item()),
        "feature_std_mean": float(std.mean().item()),
        "collapse_warning": collapse,
        "n_embeddings": int(matrix.size(0)),
    }


def run_label_free_validation(
    student,
    teacher,
    val_paths: list,
    cfg: UDAConfig,
    original_weights: dict,
) -> dict:
    """
    Label-free validation only.
    Does NOT report accuracy/F1 — target labels are unavailable.
    """
    if len(val_paths) < 5:
        warning = (
            f"Held-out set has only {len(val_paths)} images; "
            "prefer repeated-seed experiments for more stable SSL validation."
        )
    else:
        warning = None

    device = cfg.resolve_device()
    loader = DataLoader(
        TwoViewSEMDataset(
            val_paths,
            build_strong_transform(cfg),
            build_weak_transform(cfg),
        ),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )
    ssl = evaluate_ssl(student, teacher, loader, device, cfg, original_weights)
    collapse = embedding_collapse_stats(student, loader, device)
    stability = prediction_stability(student, val_paths, cfg, n_views=3)

    # class distribution on val weak/eval via student classifier
    from source_free_uda.augment import EvalSEMDataset, build_eval_transform
    import torch.nn.functional as F
    from collections import Counter

    eval_loader = DataLoader(
        EvalSEMDataset(val_paths, build_eval_transform(cfg)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )
    preds = []
    for images, _ in eval_loader:
        images = images.to(device)
        preds.extend(student.classify(images).argmax(dim=1).cpu().tolist())
    dist = Counter(preds)

    return {
        "warning": warning,
        "ssl_val_loss": ssl["loss"],
        "ssl_simsiam": ssl["simsiam"],
        "teacher_student_agreement": ssl["teacher_student_agreement"],
        "prediction_stability": stability,
        "param_drift": parameter_drift(student, original_weights),
        "class_pred_counts": {str(k): int(v) for k, v in sorted(dist.items())},
        **collapse,
        "note": (
            "These metrics are label-free. They do not establish target "
            "classification accuracy, F1, or precision."
        ),
    }
