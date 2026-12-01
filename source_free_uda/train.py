from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from source_free_uda.config import UDAConfig
from source_free_uda.losses import total_adaptation_loss
from source_free_uda.student_teacher import (
    parameter_drift,
    teacher_probabilities,
)


def _optimizer_param_groups(student, encoder_lr: float, projection_lr: float, weight_decay: float):
    encoder_params = []
    head_params = []
    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            encoder_params.append(param)
        else:
            head_params.append(param)
    groups = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": encoder_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": projection_lr, "weight_decay": weight_decay})
    return groups


def train_one_epoch(
    student,
    teacher,
    loader,
    optimizer,
    device,
    cfg: UDAConfig,
    original_weights: dict,
    scaler: GradScaler | None,
):
    student.train()
    # keep BN in projector/predictor in train; backbone partially frozen
    teacher.eval()

    totals = {"loss": 0.0, "simsiam": 0.0, "consistency": 0.0, "regularization": 0.0}
    n_batches = 0

    for view1, view2, weak, _paths in tqdm(loader, desc="train", leave=False):
        view1 = view1.to(device)
        view2 = view2.to(device)
        weak = weak.to(device)
        optimizer.zero_grad(set_to_none=True)

        use_amp = scaler is not None
        with autocast(enabled=use_amp):
            _f1, z1, p1 = student.forward_simsiam(view1)
            _f2, z2, p2 = student.forward_simsiam(view2)
            student_logits = student.classify(weak)
            with torch.no_grad():
                teacher_probs = teacher_probabilities(teacher, weak)
            losses = total_adaptation_loss(
                p1=p1,
                z1=z1,
                p2=p2,
                z2=z2,
                student_logits=student_logits,
                teacher_probs=teacher_probs,
                student=student,
                original_weights=original_weights,
                alpha=cfg.TEACHER_CONSISTENCY_WEIGHT,
                lam=cfg.REGULARIZATION_WEIGHT,
                confidence_threshold=cfg.CONFIDENCE_THRESHOLD,
            )
            loss = losses["loss"]

        if use_amp:
            scaler.scale(loss).backward()
            if cfg.GRAD_CLIP_NORM:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad],
                    cfg.GRAD_CLIP_NORM,
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad],
                    cfg.GRAD_CLIP_NORM,
                )
            optimizer.step()

        totals["loss"] += float(loss.detach())
        totals["simsiam"] += float(losses["simsiam"])
        totals["consistency"] += float(losses["consistency"])
        totals["regularization"] += float(losses["regularization"])
        n_batches += 1

    return {key: value / max(n_batches, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_ssl(
    student,
    teacher,
    loader,
    device,
    cfg: UDAConfig,
    original_weights: dict,
):
    student.eval()
    teacher.eval()
    totals = {"loss": 0.0, "simsiam": 0.0, "consistency": 0.0, "regularization": 0.0}
    agreement = 0
    n_images = 0
    n_batches = 0

    for view1, view2, weak, _paths in tqdm(loader, desc="val", leave=False):
        view1 = view1.to(device)
        view2 = view2.to(device)
        weak = weak.to(device)
        _f1, z1, p1 = student.forward_simsiam(view1)
        _f2, z2, p2 = student.forward_simsiam(view2)
        student_logits = student.classify(weak)
        teacher_probs = teacher_probabilities(teacher, weak)
        losses = total_adaptation_loss(
            p1=p1,
            z1=z1,
            p2=p2,
            z2=z2,
            student_logits=student_logits,
            teacher_probs=teacher_probs,
            student=student,
            original_weights=original_weights,
            alpha=cfg.TEACHER_CONSISTENCY_WEIGHT,
            lam=cfg.REGULARIZATION_WEIGHT,
            confidence_threshold=cfg.CONFIDENCE_THRESHOLD,
        )
        totals["loss"] += float(losses["loss"])
        totals["simsiam"] += float(losses["simsiam"])
        totals["consistency"] += float(losses["consistency"])
        totals["regularization"] += float(losses["regularization"])
        student_pred = student_logits.argmax(dim=1)
        teacher_pred = teacher_probs.argmax(dim=1)
        agreement += int((student_pred == teacher_pred).sum().item())
        n_images += weak.size(0)
        n_batches += 1

    metrics = {key: value / max(n_batches, 1) for key, value in totals.items()}
    metrics["teacher_student_agreement"] = agreement / max(n_images, 1)
    metrics["param_drift"] = parameter_drift(student, original_weights)
    return metrics


def save_student_checkpoint(
    path: Path,
    student,
    cfg: UDAConfig,
    epoch: int,
    metrics: dict,
    experiment_id: str,
):
    path = Path(path)
    payload = {
        "experiment_id": experiment_id,
        "epoch": epoch,
        "metrics": metrics,
        "config": cfg.to_dict(),
        "backbone_state_dict": {
            k: v.detach().cpu().clone() for k, v in student.backbone.state_dict().items()
        },
        "projector_state_dict": {
            k: v.detach().cpu().clone() for k, v in student.projector.state_dict().items()
        },
        "predictor_state_dict": {
            k: v.detach().cpu().clone() for k, v in student.predictor.state_dict().items()
        },
        "model_name": cfg.TINYVIT_TIMM_NAME,
        "model_key": "tinyvit_21m",
    }
    torch.save(payload, path)
    return path


def train_adaptation(
    student,
    teacher,
    train_loader,
    val_loader,
    cfg: UDAConfig,
    original_weights: dict,
    experiment_id: str = "E3",
):
    device = cfg.resolve_device()
    groups = _optimizer_param_groups(
        student, cfg.ENCODER_LR, cfg.PROJECTION_LR, cfg.WEIGHT_DECAY
    )
    if not groups:
        raise RuntimeError("No trainable parameters found on student")
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.NUM_EPOCHS, eta_min=1e-7
    )
    use_amp = bool(cfg.USE_AMP and device.type == "cuda")
    scaler = GradScaler(enabled=use_amp)

    history = []
    best_metric = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    ckpt_dir = Path(cfg.OUTPUT_DIR) / "checkpoints" / experiment_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        started = time.perf_counter()
        train_metrics = train_one_epoch(
            student,
            teacher,
            train_loader,
            optimizer,
            device,
            cfg,
            original_weights,
            scaler if use_amp else None,
        )
        val_metrics = evaluate_ssl(
            student, teacher, val_loader, device, cfg, original_weights
        )
        scheduler.step()
        drift = parameter_drift(student, original_weights)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_simsiam": train_metrics["simsiam"],
            "train_consistency": train_metrics["consistency"],
            "train_regularization": train_metrics["regularization"],
            "val_loss": val_metrics["loss"],
            "val_simsiam": val_metrics["simsiam"],
            "val_consistency": val_metrics["consistency"],
            "val_regularization": val_metrics["regularization"],
            "val_teacher_student_agreement": val_metrics["teacher_student_agreement"],
            "param_drift": drift,
            "elapsed_s": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"[{experiment_id}] epoch {epoch}/{cfg.NUM_EPOCHS} "
            f"train={row['train_loss']:.4f} val={row['val_loss']:.4f} "
            f"agree={row['val_teacher_student_agreement']:.3f} drift={drift:.4f}"
        )

        save_student_checkpoint(
            ckpt_dir / "adapted_last_checkpoint.pth",
            student,
            cfg,
            epoch,
            row,
            experiment_id,
        )

        if row["val_loss"] < best_metric:
            best_metric = row["val_loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(student.state_dict())
            epochs_without_improvement = 0
            save_student_checkpoint(
                ckpt_dir / "adapted_best_checkpoint.pth",
                student,
                cfg,
                epoch,
                row,
                experiment_id,
            )
        else:
            epochs_without_improvement += 1
            if (
                cfg.EARLY_STOPPING_PATIENCE
                and epochs_without_improvement >= cfg.EARLY_STOPPING_PATIENCE
            ):
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        student.load_state_dict(best_state)

    history_path = Path(cfg.OUTPUT_DIR) / f"training_history_{experiment_id}.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    return {
        "history": history,
        "history_path": history_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_metric,
        "best_checkpoint": ckpt_dir / "adapted_best_checkpoint.pth",
        "last_checkpoint": ckpt_dir / "adapted_last_checkpoint.pth",
    }
