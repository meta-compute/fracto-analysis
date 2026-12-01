from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from source_free_uda.augment import EvalSEMDataset, build_eval_transform, build_weak_transform
from source_free_uda.backbone import (
    create_tinyvit21m,
    extract_embeddings,
    load_checkpoint,
)
from source_free_uda.config import UDAConfig
from source_free_uda.student_teacher import TinyViTStudent


CLASSES = ("Brittle", "Ductile", "Mixed")


@torch.inference_mode()
def run_baseline_inference(
    checkpoint_path: Path | str,
    image_paths: list,
    cfg: UDAConfig,
) -> pd.DataFrame:
    device = cfg.resolve_device()
    model = create_tinyvit21m(pretrained=False)
    load_checkpoint(model, checkpoint_path, map_device="cpu", strict=False)
    model = model.to(device).eval()

    loader = DataLoader(
        EvalSEMDataset(image_paths, build_eval_transform(cfg)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )

    rows = []
    embeddings = []
    for images, paths in tqdm(loader, desc="baseline infer"):
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        emb = extract_embeddings(model, images).cpu().numpy()
        embeddings.append(emb)
        for path, pred, prob in zip(paths, preds.cpu().tolist(), probs.cpu()):
            rows.append(
                {
                    "image_path": path,
                    "predicted_class": CLASSES[int(pred)],
                    "predicted_index": int(pred),
                    "prob_brittle": float(prob[0]),
                    "prob_ductile": float(prob[1]),
                    "prob_mixed": float(prob[2]),
                    "confidence": float(prob[int(pred)]),
                }
            )
    frame = pd.DataFrame(rows)
    emb_matrix = np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, 576))
    return frame, emb_matrix


def load_adapted_student(
    adapted_checkpoint: Path | str,
    original_checkpoint: Path | str,
    cfg: UDAConfig,
    device=None,
) -> TinyViTStudent:
    device = device or cfg.resolve_device()
    backbone = create_tinyvit21m(pretrained=False)
    # Start from original architecture then overwrite with adapted backbone weights
    load_checkpoint(backbone, original_checkpoint, map_device="cpu", strict=False)
    student = TinyViTStudent(
        backbone,
        projection_dim=cfg.PROJECTION_DIM,
        projection_hidden=cfg.PROJECTION_HIDDEN,
        predictor_hidden=cfg.PREDICTOR_HIDDEN,
        train_last_stage_only=True,
        train_projection_only=False,
    )
    payload = torch.load(adapted_checkpoint, map_location="cpu", weights_only=False)
    if "backbone_state_dict" in payload:
        student.backbone.load_state_dict(payload["backbone_state_dict"], strict=False)
        if "projector_state_dict" in payload:
            student.projector.load_state_dict(payload["projector_state_dict"], strict=False)
        if "predictor_state_dict" in payload:
            student.predictor.load_state_dict(payload["predictor_state_dict"], strict=False)
    else:
        student.load_state_dict(payload, strict=False)
    return student.to(device).eval()


@torch.inference_mode()
def run_adapted_inference(
    student: TinyViTStudent,
    baseline_df: pd.DataFrame,
    cfg: UDAConfig,
) -> pd.DataFrame:
    device = cfg.resolve_device()
    student = student.to(device).eval()
    paths = baseline_df["image_path"].tolist()
    loader = DataLoader(
        EvalSEMDataset(paths, build_eval_transform(cfg)),
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
    )

    adapted_rows = []
    embeddings = []
    for images, batch_paths in tqdm(loader, desc="adapted infer"):
        images = images.to(device)
        logits = student.classify(images)
        probs = F.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        emb = student.encode(images).cpu().numpy()
        embeddings.append(emb)
        for path, pred, prob in zip(batch_paths, preds.cpu().tolist(), probs.cpu()):
            adapted_rows.append(
                {
                    "image_path": path,
                    "adapted_predicted_class": CLASSES[int(pred)],
                    "adapted_predicted_index": int(pred),
                    "adapted_brittle_probability": float(prob[0]),
                    "adapted_ductile_probability": float(prob[1]),
                    "adapted_mixed_probability": float(prob[2]),
                    "adapted_confidence": float(prob[int(pred)]),
                }
            )

    adapted = pd.DataFrame(adapted_rows)
    merged = baseline_df.merge(adapted, on="image_path", how="left")
    merged = merged.rename(
        columns={
            "predicted_class": "original_predicted_class",
            "prob_brittle": "original_brittle_probability",
            "prob_ductile": "original_ductile_probability",
            "prob_mixed": "original_mixed_probability",
            "confidence": "original_confidence",
        }
    )
    merged["prediction_changed"] = (
        merged["original_predicted_class"] != merged["adapted_predicted_class"]
    )
    emb_matrix = np.concatenate(embeddings, axis=0) if embeddings else np.zeros((0, 576))
    return merged, emb_matrix


@torch.inference_mode()
def prediction_stability(
    model,
    image_paths: list,
    cfg: UDAConfig,
    n_views: int = 3,
) -> float:
    """Fraction of images whose argmax is stable across mild weak augs."""
    device = cfg.resolve_device()
    weak = build_weak_transform(cfg)
    stable = 0
    for path in image_paths:
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("RGB")
        preds = []
        for _ in range(n_views):
            tensor = weak(image).unsqueeze(0).to(device)
            if hasattr(model, "classify"):
                logits = model.classify(tensor)
            else:
                logits = model(tensor)
            preds.append(int(logits.argmax(dim=1).item()))
        if len(set(preds)) == 1:
            stable += 1
    return stable / max(len(image_paths), 1)
