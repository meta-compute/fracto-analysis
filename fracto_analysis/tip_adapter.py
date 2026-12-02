"""Training-free Tip-Adapter-style visual cache for frozen TinyViT-21M.

This is not CLIP Tip-Adapter: there are no text prompts. Query embeddings
are scored only against labelled reference embeddings.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from fracto_analysis.constants import INDEX_TO_CLASS
from fracto_analysis.data import load_target_records, load_unlabeled_images, sample_support_query
from fracto_analysis.inference import _aggregate, _load_frozen_backbone, embed_records
from fracto_analysis.metrics import compute_metrics


def affinity_from_similarity(similarity: torch.Tensor, beta: float) -> torch.Tensor:
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")
    return torch.exp(-beta * (1.0 - similarity))


def class_scores_from_affinity(
    affinity: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int = 3,
    class_balanced: bool = False,
) -> torch.Tensor:
    """Weighted class votes.

    Default (class_balanced=False): Tip-Adapter sum ``affinity @ one_hot``.
    class_balanced=True: divide each class column by that class's reference
    count so larger classes do not dominate. Callers must report which mode
    was used; this function does not switch modes on its own.
    """
    if affinity.ndim != 2:
        raise ValueError(f"affinity must be [N, R], got {tuple(affinity.shape)}")
    labels = labels.long().view(-1)
    if labels.numel() != affinity.shape[1]:
        raise ValueError("labels length must match the number of reference keys")
    one_hot = F.one_hot(labels, num_classes=num_classes).to(dtype=affinity.dtype)
    scores = affinity @ one_hot
    if class_balanced:
        counts = one_hot.sum(dim=0).clamp_min(1.0)
        scores = scores / counts.unsqueeze(0)
    return scores


def _require_all_classes(labels: torch.Tensor, num_classes: int = 3) -> None:
    present = set(int(value) for value in labels.view(-1).tolist())
    missing = [index for index in range(num_classes) if index not in present]
    if missing:
        names = [INDEX_TO_CLASS[index] for index in missing]
        raise ValueError(f"Reference cache is missing classes: {names}")


def reference_counts(labels: torch.Tensor, num_classes: int = 3) -> dict[str, int]:
    counts = Counter(int(value) for value in labels.view(-1).tolist())
    return {INDEX_TO_CLASS[index]: int(counts.get(index, 0)) for index in range(num_classes)}


def tip_adapter_predict(
    query_embeddings: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_labels: torch.Tensor,
    beta: float = 5.0,
    class_balanced: bool = False,
    reference_paths: Optional[list[str]] = None,
    top_k: int = 3,
) -> dict:
    if query_embeddings.ndim != 2 or cache_keys.ndim != 2:
        raise ValueError("query embeddings and cache keys must be 2D")
    if query_embeddings.shape[1] != cache_keys.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch: query {query_embeddings.shape[1]} "
            f"vs cache {cache_keys.shape[1]}"
        )
    query = F.normalize(query_embeddings.float(), dim=1)
    keys = F.normalize(cache_keys.float(), dim=1)
    labels = cache_labels.long().view(-1)
    _require_all_classes(labels)

    similarity = query @ keys.T
    affinity = affinity_from_similarity(similarity, beta)
    scores = class_scores_from_affinity(
        affinity, labels, num_classes=3, class_balanced=class_balanced
    )
    normalised = scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-8)
    order = torch.argsort(normalised, dim=1, descending=True)
    predicted = order[:, 0]
    second = order[:, 1]
    confidence = normalised.gather(1, predicted.unsqueeze(1)).squeeze(1)
    second_score = normalised.gather(1, second.unsqueeze(1)).squeeze(1)
    margin = confidence - second_score
    best_reference = similarity.argmax(dim=1)
    best_similarity = similarity.gather(1, best_reference.unsqueeze(1)).squeeze(1)

    top_k = min(top_k, similarity.shape[1])
    top_values, top_indices = torch.topk(similarity, k=top_k, dim=1)
    top3 = []
    for row in range(query.shape[0]):
        matches = []
        for rank in range(top_k):
            ref_index = int(top_indices[row, rank])
            matches.append(
                {
                    "reference_index": ref_index,
                    "reference_path": (
                        reference_paths[ref_index] if reference_paths is not None else None
                    ),
                    "reference_class": INDEX_TO_CLASS[int(labels[ref_index])],
                    "cosine_similarity": float(top_values[row, rank]),
                }
            )
        top3.append(matches)

    counts = reference_counts(labels)
    return {
        "predicted_index": predicted,
        "class_scores": scores,
        "normalised_scores": normalised,
        "confidence": confidence,
        "margin": margin,
        "best_reference_index": best_reference,
        "best_similarity": best_similarity,
        "top3": top3,
        "class_balanced": class_balanced,
        "beta": beta,
        "reference_counts": counts,
        "imbalanced": len(set(counts.values())) > 1,
    }


def build_reference_cache(
    model,
    records: list[dict],
    transform,
    device,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    if not records:
        raise ValueError("Reference cache requires at least one labelled image")
    embeddings, labels = embed_records(
        model, records, transform, device, batch_size=batch_size, num_workers=num_workers
    )
    _require_all_classes(labels)
    return {
        "keys": embeddings,
        "labels": labels,
        "paths": [str(record["path"]) for record in records],
        "counts": reference_counts(labels),
    }


def prediction_rows(
    query_records: list[dict],
    prediction: dict,
    *,
    unlabeled: bool = False,
) -> list[dict]:
    scores = prediction["class_scores"]
    rows = []
    for index, record in enumerate(query_records):
        pred = int(prediction["predicted_index"][index])
        best = int(prediction["best_reference_index"][index])
        top = prediction["top3"][index]
        row = {
            "image_path": str(record["path"]),
            "predicted_class": INDEX_TO_CLASS[pred],
            "brittle_score": float(scores[index, 0]),
            "ductile_score": float(scores[index, 1]),
            "mixed_score": float(scores[index, 2]),
            "confidence": float(prediction["confidence"][index]),
            "top_two_margin": float(prediction["margin"][index]),
            "highest_similarity_reference_path": top[0]["reference_path"] if top else None,
            "highest_similarity_reference_class": top[0]["reference_class"] if top else None,
            "highest_cosine_similarity": float(prediction["best_similarity"][index]),
            "evaluation": "unlabeled_no_ground_truth" if unlabeled else "labelled_query",
        }
        if not unlabeled:
            row["actual_class"] = record["label"]
            row["correct"] = record["label_idx"] == pred
        if len(top) >= 3:
            row["top3_references"] = json.dumps(top[:3])
        rows.append(row)
        _ = best
    return rows


def run_tip_adapter_fewshot(
    checkpoint_path: Path | str,
    records: list[dict],
    transform,
    device,
    support_per_class: int = 2,
    seeds: Optional[list[int]] = None,
    beta: float = 5.0,
    class_balanced: bool = False,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    seeds = list(seeds or [42])
    backbone = _load_frozen_backbone(checkpoint_path, device)
    seed_metrics = []
    per_seed = []
    last = None
    latencies = []

    for seed in seeds:
        support, query = sample_support_query(records, support_per_class, seed)
        if not query:
            continue
        cache = build_reference_cache(
            backbone, support, transform, device, batch_size, num_workers
        )
        query_paths = {str(row["path"]) for row in query}
        leaked = query_paths.intersection(cache["paths"])
        if leaked:
            raise RuntimeError(f"Query images leaked into the cache: {sorted(leaked)[:3]}")
        query_emb, query_y = embed_records(
            backbone, query, transform, device, batch_size, num_workers
        )
        started = time.perf_counter()
        prediction = tip_adapter_predict(
            query_emb,
            cache["keys"],
            cache["labels"],
            beta=beta,
            class_balanced=class_balanced,
            reference_paths=cache["paths"],
        )
        elapsed = time.perf_counter() - started
        latencies.append((elapsed / max(len(query), 1)) * 1000.0)
        preds = prediction["predicted_index"]
        metrics = compute_metrics(query_y.numpy(), preds.numpy())
        seed_metrics.append(metrics)
        per_seed.append(
            {
                "seed": seed,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "support_counts": cache["counts"],
                "imbalanced": prediction["imbalanced"],
            }
        )
        last = {
            "support": support,
            "query": query,
            "cache": cache,
            "prediction": prediction,
            "y_true": query_y.tolist(),
            "y_pred": preds.tolist(),
            "rows": prediction_rows(query, prediction, unlabeled=False),
        }

    if not seed_metrics:
        return {"route": "3C_tip_adapter", "skipped": True, "error": "no valid seeds"}

    return {
        "route": "3C_tip_adapter",
        "beta": beta,
        "class_balanced": class_balanced,
        "support_per_class": support_per_class,
        "seeds": seeds,
        "per_seed": per_seed,
        "accuracy": _aggregate(seed_metrics, "accuracy"),
        "balanced_accuracy": _aggregate(seed_metrics, "balanced_accuracy"),
        "macro_f1": _aggregate(seed_metrics, "macro_f1"),
        "latency_ms_per_image": float(np.mean(latencies)),
        "last_y_true": last["y_true"],
        "last_y_pred": last["y_pred"],
        "last_confusion_matrix": compute_metrics(last["y_true"], last["y_pred"])[
            "confusion_matrix"
        ],
        "last_rows": last["rows"],
        "last_cache_paths": last["cache"]["paths"],
        "last_reference_counts": last["cache"]["counts"],
        "imbalanced": last["prediction"]["imbalanced"],
    }


def predict_unlabeled_with_cache(
    checkpoint_path: Path | str,
    reference_dir: Path | str,
    unlabeled_dir: Path | str,
    transform,
    device,
    beta: float = 5.0,
    class_balanced: bool = False,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict:
    reference_records = load_target_records(reference_dir)
    unlabeled_paths = load_unlabeled_images(unlabeled_dir)
    backbone = _load_frozen_backbone(checkpoint_path, device)
    cache = build_reference_cache(
        backbone, reference_records, transform, device, batch_size, num_workers
    )
    query_records = [
        {"path": path, "label": "Brittle", "label_idx": 0} for path in unlabeled_paths
    ]
    query_emb, _labels = embed_records(
        backbone, query_records, transform, device, batch_size, num_workers
    )
    prediction = tip_adapter_predict(
        query_emb,
        cache["keys"],
        cache["labels"],
        beta=beta,
        class_balanced=class_balanced,
        reference_paths=cache["paths"],
    )
    return {
        "rows": prediction_rows(query_records, prediction, unlabeled=True),
        "cache": cache,
        "beta": beta,
        "class_balanced": class_balanced,
        "imbalanced": prediction["imbalanced"],
        "note": "Unlabelled predictions have no ground-truth accuracy.",
    }


def write_tip_adapter_outputs(
    output_dir: Path | str,
    *,
    fewshot_result: Optional[dict] = None,
    unlabeled_result: Optional[dict] = None,
    metadata: Optional[dict] = None,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if fewshot_result and not fewshot_result.get("skipped"):
        (output_dir / "tip_adapter_evaluation.json").write_text(
            json.dumps(
                {
                    key: value
                    for key, value in fewshot_result.items()
                    if key not in {"last_rows"}
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        pd.DataFrame(fewshot_result.get("last_rows") or []).to_csv(
            output_dir / "tip_adapter_predictions.csv", index=False
        )
    if unlabeled_result:
        pd.DataFrame(unlabeled_result["rows"]).to_csv(
            output_dir / "tip_adapter_unlabeled_predictions.csv", index=False
        )
        cache = unlabeled_result["cache"]
        (output_dir / "tip_adapter_reference_cache_metadata.json").write_text(
            json.dumps(
                {
                    "beta": unlabeled_result["beta"],
                    "class_balanced": unlabeled_result["class_balanced"],
                    "reference_counts": cache["counts"],
                    "imbalanced": unlabeled_result["imbalanced"],
                    "n_references": len(cache["paths"]),
                    "paths": cache["paths"],
                    **(metadata or {}),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    elif metadata is not None:
        (output_dir / "tip_adapter_reference_cache_metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str),
            encoding="utf-8",
        )
    return output_dir
