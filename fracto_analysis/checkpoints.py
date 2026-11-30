from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch

from fracto_analysis.models import (
    count_parameters,
    create_tinyvit21m,
    extract_state_dict,
    load_checkpoint,
)


def classify_architecture(checkpoint: dict, state: dict, rel_path: Path) -> str:
    model_key = str(checkpoint.get("model_key", "")).lower()
    model_name = str(checkpoint.get("model_name", "")).lower()
    keys = list(state.keys())
    folder = str(rel_path.parent).lower()

    if any(key.startswith("mil_head.") for key in keys) or "dual_attention" in model_key or "dual" in folder:
        return "TinyViT-21M dual-attention / modified"
    if "dinov2" in model_key or "resnet" in model_key or "deit" in model_key:
        return "Other architecture"
    if (
        model_key == "tinyvit_21m"
        or "tiny_vit_21m" in model_name
        or any(key.startswith("patch_embed.") for key in keys)
    ):
        if "aug" in folder:
            return "TinyViT-21M (augmentation experiment)"
        if "loss" in folder:
            return "TinyViT-21M (modified / class-balanced loss)"
        return "Standard TinyViT-21M"
    return "Unidentified"


def looks_like_tinyvit21m_state(state: dict) -> bool:
    needed = ("patch_embed.conv1.conv.weight", "head.fc.weight")
    if all(key in state for key in needed):
        weight = state["head.fc.weight"]
        return tuple(weight.shape) == (3, 576) or (
            weight.ndim == 2 and weight.shape[0] == 3
        )
    return any(key.startswith("stages.3") for key in state) and any(
        key.startswith("head.") for key in state
    )


def read_sidecar_metrics(ckpt_path: Path) -> dict:
    metrics: dict = {}
    for name in ("experiment_summary.json", "validation_evaluation.json"):
        for candidate in (ckpt_path.parent / name, ckpt_path.parent.parent / name):
            if not candidate.is_file():
                continue
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "val_macro_f1" in data:
                metrics["val_macro_f1"] = float(data["val_macro_f1"])
            if "val_accuracy" in data:
                metrics["val_accuracy"] = float(data["val_accuracy"])
            nested = data.get("metrics") or {}
            if "macro_f1" in nested:
                metrics.setdefault("val_macro_f1", float(nested["macro_f1"]))
            if "accuracy" in nested:
                metrics.setdefault("val_accuracy", float(nested["accuracy"]))
    return metrics


def discover_checkpoints(model_dir: Path | str) -> list[dict]:
    model_dir = Path(model_dir)
    rows: list[dict] = []
    if not model_dir.exists():
        return rows

    for path in sorted(model_dir.rglob("*.pth")):
        rel = path.relative_to(model_dir)
        row = {
            "experiment_folder": str(rel.parent),
            "checkpoint_path": str(path),
            "relative_path": str(rel),
            "architecture": "Unidentified",
            "validation_metric": None,
            "val_macro_f1": None,
            "val_accuracy": None,
            "val_balanced_accuracy": None,
            "compatible": False,
            "selected": False,
            "error": None,
            "file_size_mb": path.stat().st_size / (1024 * 1024),
            "param_count": None,
        }
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            state = extract_state_dict(checkpoint)
            row["architecture"] = classify_architecture(
                checkpoint if isinstance(checkpoint, dict) else {},
                state,
                rel,
            )
            if isinstance(checkpoint, dict):
                if "val_macro_f1" in checkpoint:
                    row["val_macro_f1"] = float(checkpoint["val_macro_f1"])
                if "val_accuracy" in checkpoint:
                    row["val_accuracy"] = float(checkpoint["val_accuracy"])
                if "val_balanced_accuracy" in checkpoint:
                    row["val_balanced_accuracy"] = float(
                        checkpoint["val_balanced_accuracy"]
                    )
            for key, value in read_sidecar_metrics(path).items():
                if row.get(key) is None:
                    row[key] = value

            parts = []
            if row["val_macro_f1"] is not None:
                parts.append(f"macro-F1={row['val_macro_f1']:.4f}")
            if row["val_balanced_accuracy"] is not None:
                parts.append(f"bal-acc={row['val_balanced_accuracy']:.4f}")
            if row["val_accuracy"] is not None:
                parts.append(f"acc={row['val_accuracy']:.4f}")
            row["validation_metric"] = "; ".join(parts) if parts else "n/a"

            is_dual = "dual-attention" in row["architecture"].lower()
            if is_dual or not looks_like_tinyvit21m_state(state):
                row["compatible"] = False
            else:
                model = create_tinyvit21m(pretrained=False)
                try:
                    load_checkpoint(model, path)
                    row["compatible"] = True
                    row["param_count"] = count_parameters(model)
                    if "TinyViT-21M" not in row["architecture"]:
                        row["architecture"] = "Standard TinyViT-21M"
                except Exception as exc:
                    row["compatible"] = False
                    row["error"] = f"load failed: {exc}"
                finally:
                    del model
        except Exception as exc:
            row["error"] = str(exc)
            row["compatible"] = False
        rows.append(row)
    return rows


def _selection_key(row: dict):
    def score(value):
        return float(value) if value is not None else float("-inf")

    return (
        score(row.get("val_macro_f1")),
        score(row.get("val_balanced_accuracy")),
        score(row.get("val_accuracy")),
    )


def select_best_checkpoint(
    rows: list[dict],
    manual_path: Optional[Path | str] = None,
) -> Optional[dict]:
    for row in rows:
        row["selected"] = False

    if manual_path is not None:
        manual_path = Path(manual_path)
        for row in rows:
            if Path(row["checkpoint_path"]).resolve() == manual_path.resolve():
                if not row["compatible"]:
                    raise ValueError(
                        f"Manual CHECKPOINT_PATH is not compatible: {manual_path}"
                    )
                row["selected"] = True
                return row
        raise FileNotFoundError(f"CHECKPOINT_PATH not in catalogue: {manual_path}")

    compatible = [row for row in rows if row["compatible"]]
    if not compatible:
        return None

    with_metric = [
        row
        for row in compatible
        if row.get("val_macro_f1") is not None or row.get("val_accuracy") is not None
    ]
    if not with_metric:
        return None

    best = sorted(with_metric, key=_selection_key, reverse=True)[0]
    best["selected"] = True
    return best
