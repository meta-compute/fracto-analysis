from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from fracto_analysis.constants import INDEX_TO_CLASS
from fracto_analysis.data import TargetSEMDataset, load_unlabeled_images, sample_support_query
from fracto_analysis.metrics import compute_metrics
from fracto_analysis.models import (
    create_tinyvit21m,
    estimate_state_nbytes,
    extract_embeddings,
    load_checkpoint,
    quantize_int4_weight_only,
    torchao_available,
)


@torch.inference_mode()
def run_classifier_inference(model, loader, device, desc: str = "infer") -> dict:
    model.eval()
    y_true, y_pred = [], []
    started = time.perf_counter()
    count = 0
    for batch in tqdm(loader, desc=desc):
        if len(batch) == 3:
            images, labels, _paths = batch
        else:
            images, labels = batch
        images = images.to(device)
        preds = model(images).argmax(dim=1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.cpu().tolist())
        count += images.size(0)
    elapsed = time.perf_counter() - started
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "metrics": compute_metrics(y_true, y_pred),
        "latency_ms_per_image": (elapsed / max(count, 1)) * 1000.0,
        "n_images": count,
        "elapsed_s": elapsed,
    }


@torch.inference_mode()
def predict_unlabeled(
    checkpoint_path: Path | str,
    image_dir: Path | str,
    transform,
    device,
    batch_size: int = 32,
    num_workers: int = 0,
    quantized_int4: bool = False,
) -> list[dict]:
    """Zero-shot predictions for unlabeled images (no metrics)."""
    paths = load_unlabeled_images(image_dir)
    records = [
        {"path": path, "label": "Brittle", "label_idx": 0}  # dummy label unused for preds
        for path in paths
    ]
    model = create_tinyvit21m(pretrained=False)
    load_checkpoint(model, checkpoint_path)
    if quantized_int4:
        if not torchao_available():
            raise RuntimeError("torchao is required for quantized_int4=True")
        model = quantize_int4_weight_only(model, device)
    else:
        model = model.to(device)
    model.eval()

    loader = DataLoader(
        TargetSEMDataset(records, transform=transform, return_path=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    rows: list[dict] = []
    for images, _labels, batch_paths in tqdm(loader, desc="unlabeled zero-shot"):
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        for path, pred, prob in zip(batch_paths, preds.cpu().tolist(), probs.cpu()):
            rows.append(
                {
                    "path": path,
                    "filename": Path(path).name,
                    "predicted": INDEX_TO_CLASS[int(pred)],
                    "predicted_index": int(pred),
                    "prob_brittle": float(prob[0]),
                    "prob_ductile": float(prob[1]),
                    "prob_mixed": float(prob[2]),
                    "confidence": float(prob[int(pred)]),
                }
            )
    return rows


def run_fp_zeroshot(
    checkpoint_path: Path | str,
    records: list[dict],
    transform,
    device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    model = create_tinyvit21m(pretrained=False)
    checkpoint = load_checkpoint(model, checkpoint_path)
    model = model.to(device)
    loader = DataLoader(
        TargetSEMDataset(records, transform=transform, return_path=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    result = run_classifier_inference(model, loader, device, desc="Route2 FP zero-shot")
    result["route"] = "2_fp_zeroshot"
    result["model_nbytes"] = estimate_state_nbytes(model)
    if isinstance(checkpoint, dict):
        result["checkpoint_meta"] = {
            key: checkpoint.get(key)
            for key in ("model_key", "model_name", "epoch", "val_macro_f1", "val_accuracy")
        }
    return result


def run_int4_zeroshot(
    checkpoint_path: Path | str,
    records: list[dict],
    transform,
    device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    if not torchao_available():
        return {"route": "1_int4_zeroshot", "skipped": True, "error": "torchao not installed"}
    try:
        model = create_tinyvit21m(pretrained=False)
        load_checkpoint(model, checkpoint_path)
        model = quantize_int4_weight_only(model, device)
        loader = DataLoader(
            TargetSEMDataset(records, transform=transform, return_path=True),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        result = run_classifier_inference(
            model, loader, device, desc="Route1 INT4 zero-shot"
        )
        result["route"] = "1_int4_zeroshot"
        result["model_nbytes"] = estimate_state_nbytes(model)
        return result
    except Exception as exc:
        return {
            "route": "1_int4_zeroshot",
            "skipped": True,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


@torch.inference_mode()
def embed_records(model, records, transform, device, batch_size: int = 32, num_workers: int = 0):
    loader = DataLoader(
        TargetSEMDataset(records, transform=transform, return_path=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    model.eval()
    embeddings, labels = [], []
    for images, targets in loader:
        images = images.to(device)
        features = F.normalize(extract_embeddings(model, images).float(), dim=1)
        embeddings.append(features.cpu())
        labels.append(targets)
    return torch.cat(embeddings, dim=0), torch.cat(labels, dim=0)


def prototypical_predict(support_emb, support_y, query_emb, metric: str = "cosine"):
    prototypes = []
    for class_index in range(3):
        prototypes.append(support_emb[support_y == class_index].mean(dim=0))
    prototypes = torch.stack(prototypes, dim=0)
    if metric == "cosine":
        prototypes = F.normalize(prototypes, dim=1)
        query_emb = F.normalize(query_emb, dim=1)
        return (query_emb @ prototypes.T).argmax(dim=1)
    distances = torch.cdist(query_emb, prototypes, p=2)
    return distances.argmin(dim=1)


def train_linear_probe(
    train_emb,
    train_y,
    num_classes: int = 3,
    epochs: int = 50,
    lr: float = 1e-2,
    device=None,
):
    if device is None:
        device = train_emb.device
    head = nn.Linear(train_emb.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
    features = train_emb.to(device)
    targets = train_y.to(device)
    head.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(features), targets)
        loss.backward()
        optimizer.step()
    head.eval()
    return head


def _aggregate(seed_metrics: list[dict], key: str) -> dict:
    values = [metrics[key] for metrics in seed_metrics]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "values": values,
    }


def _load_frozen_backbone(checkpoint_path, device):
    model = create_tinyvit21m(pretrained=False)
    load_checkpoint(model, checkpoint_path)
    model = model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def run_prototypical_fewshot(
    checkpoint_path: Path | str,
    records: list[dict],
    transform,
    device,
    support_per_class: int = 2,
    seeds: Optional[list[int]] = None,
    metric: str = "cosine",
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    seeds = seeds or [42]
    backbone = _load_frozen_backbone(checkpoint_path, device)
    seed_metrics = []
    per_seed = []
    last_true = last_pred = None

    for seed in seeds:
        support, query = sample_support_query(records, support_per_class, seed)
        if not query:
            continue
        support_emb, support_y = embed_records(
            backbone, support, transform, device, batch_size, num_workers
        )
        query_emb, query_y = embed_records(
            backbone, query, transform, device, batch_size, num_workers
        )
        preds = prototypical_predict(support_emb, support_y, query_emb, metric=metric)
        metrics = compute_metrics(query_y.numpy(), preds.numpy())
        seed_metrics.append(metrics)
        per_seed.append(
            {
                "seed": seed,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
        last_true, last_pred = query_y.tolist(), preds.tolist()

    if not seed_metrics:
        return {"route": "3A_prototypical", "skipped": True, "error": "no valid seeds"}

    return {
        "route": "3A_prototypical",
        "metric": metric,
        "seeds": seeds,
        "per_seed": per_seed,
        "accuracy": _aggregate(seed_metrics, "accuracy"),
        "balanced_accuracy": _aggregate(seed_metrics, "balanced_accuracy"),
        "macro_f1": _aggregate(seed_metrics, "macro_f1"),
        "last_y_true": last_true,
        "last_y_pred": last_pred,
        "last_confusion_matrix": compute_metrics(last_true, last_pred)["confusion_matrix"],
    }


def run_linear_probe_fewshot(
    checkpoint_path: Path | str,
    records: list[dict],
    transform,
    device,
    support_per_class: int = 2,
    seeds: Optional[list[int]] = None,
    epochs: int = 50,
    lr: float = 1e-2,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    seeds = seeds or [42]
    backbone = _load_frozen_backbone(checkpoint_path, device)
    seed_metrics = []
    per_seed = []
    last_true = last_pred = None

    for seed in seeds:
        support, query = sample_support_query(records, support_per_class, seed)
        if not query:
            continue
        support_emb, support_y = embed_records(
            backbone, support, transform, device, batch_size, num_workers
        )
        query_emb, query_y = embed_records(
            backbone, query, transform, device, batch_size, num_workers
        )
        head = train_linear_probe(support_emb, support_y, epochs=epochs, lr=lr, device=device)
        with torch.inference_mode():
            preds = head(query_emb.to(device)).argmax(dim=1).cpu()
        metrics = compute_metrics(query_y.numpy(), preds.numpy())
        seed_metrics.append(metrics)
        per_seed.append(
            {
                "seed": seed,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
        last_true, last_pred = query_y.tolist(), preds.tolist()

    if not seed_metrics:
        return {"route": "3B_linear_probe", "skipped": True, "error": "no valid seeds"}

    return {
        "route": "3B_linear_probe",
        "epochs": epochs,
        "lr": lr,
        "seeds": seeds,
        "per_seed": per_seed,
        "accuracy": _aggregate(seed_metrics, "accuracy"),
        "balanced_accuracy": _aggregate(seed_metrics, "balanced_accuracy"),
        "macro_f1": _aggregate(seed_metrics, "macro_f1"),
        "last_y_true": last_true,
        "last_y_pred": last_pred,
        "last_confusion_matrix": compute_metrics(last_true, last_pred)["confusion_matrix"],
    }
