from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from fracto_analysis.constants import CLASS_TO_INDEX, INDEX_TO_CLASS


def save_predictions(
    y_true,
    y_pred,
    path: Path | str,
    records: Optional[list[dict]] = None,
) -> Path:
    path = Path(path)
    rows = []
    if records is not None and len(records) == len(y_true):
        for record, actual, predicted in zip(records, y_true, y_pred):
            rows.append(
                {
                    "path": str(record["path"]),
                    "actual": INDEX_TO_CLASS[int(actual)],
                    "predicted": INDEX_TO_CLASS[int(predicted)],
                    "correct": int(actual) == int(predicted),
                }
            )
    else:
        for actual, predicted in zip(y_true, y_pred):
            rows.append(
                {
                    "actual": INDEX_TO_CLASS[int(actual)],
                    "predicted": INDEX_TO_CLASS[int(predicted)],
                    "correct": int(actual) == int(predicted),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def comparison_table(results: dict[str, Any]) -> pd.DataFrame:
    rows = []

    def add_zero_shot(name: str, key: str):
        result = results.get(key)
        if not result or result.get("skipped") or "metrics" not in result:
            rows.append(
                {
                    "method": name,
                    "accuracy": None,
                    "balanced_accuracy": None,
                    "macro_f1": None,
                    "notes": (result or {}).get("error", "not run"),
                }
            )
            return
        metrics = result["metrics"]
        rows.append(
            {
                "method": name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "notes": f"{result.get('n_images', '')} images",
            }
        )

    add_zero_shot("1 INT4 zero-shot", "route1_int4_zeroshot")
    add_zero_shot("2 FP zero-shot", "route2_fp_zeroshot")

    for key, name in (
        ("route3a_prototypical", "3A prototypical 2-shot"),
        ("route3b_linear_probe", "3B linear probe 2-shot"),
        ("route3c_tip_adapter", "3C tip-adapter cache"),
    ):
        result = results.get(key)
        if not result or result.get("skipped"):
            rows.append(
                {
                    "method": name,
                    "accuracy": None,
                    "balanced_accuracy": None,
                    "macro_f1": None,
                    "notes": (result or {}).get("error", "not run"),
                }
            )
        else:
            rows.append(
                {
                    "method": name,
                    "accuracy": result["accuracy"]["mean"],
                    "balanced_accuracy": result["balanced_accuracy"]["mean"],
                    "macro_f1": result["macro_f1"]["mean"],
                    "notes": (
                        "mean±std over seeds; "
                        f"macro-F1 std={result['macro_f1']['std']:.4f}"
                    ),
                }
            )
    return pd.DataFrame(rows)


def size_latency_table(results: dict[str, Any], selected: dict, device) -> pd.DataFrame:
    rows = []
    fp = results.get("route2_fp_zeroshot")
    if fp and "model_nbytes" in fp:
        rows.append(
            {
                "model": "FP TinyViT-21M",
                "state_dict_mb": fp["model_nbytes"] / (1024 * 1024),
                "checkpoint_file_mb": selected.get("file_size_mb"),
                "latency_ms_per_image": fp["latency_ms_per_image"],
                "device": str(device),
            }
        )
    int4 = results.get("route1_int4_zeroshot")
    if int4 and not int4.get("skipped") and "model_nbytes" in int4:
        rows.append(
            {
                "model": "INT4 weight-only TinyViT-21M",
                "state_dict_mb": int4["model_nbytes"] / (1024 * 1024),
                "checkpoint_file_mb": None,
                "latency_ms_per_image": int4["latency_ms_per_image"],
                "device": str(device),
            }
        )
    return pd.DataFrame(rows)


def _fmt_metric_block(name: str, result: Optional[dict]) -> str:
    if not result:
        return f"### {name}\n\nNot run.\n"
    if result.get("skipped") or result.get("error"):
        return f"### {name}\n\nSkipped: {result.get('error')}\n"
    if "metrics" in result:
        metrics = result["metrics"]
        return (
            f"### {name}\n\n"
            f"- Accuracy: {metrics['accuracy']:.4f}\n"
            f"- Balanced accuracy: {metrics['balanced_accuracy']:.4f}\n"
            f"- Macro-F1: {metrics['macro_f1']:.4f}\n"
            f"- Latency: {result.get('latency_ms_per_image', float('nan')):.2f} ms/image\n"
        )
    return (
        f"### {name}\n\n"
        f"- Accuracy: {result['accuracy']['mean']:.4f} ± {result['accuracy']['std']:.4f}\n"
        f"- Balanced accuracy: "
        f"{result['balanced_accuracy']['mean']:.4f} ± {result['balanced_accuracy']['std']:.4f}\n"
        f"- Macro-F1: {result['macro_f1']['mean']:.4f} ± {result['macro_f1']['std']:.4f}\n"
    )


def write_research_report(
    path: Path | str,
    *,
    selected: dict,
    checkpoint_path: Path | str,
    target_dir: Path | str,
    records: list[dict],
    results: dict[str, Any],
    image_size: int,
    few_shot_seeds: list[int],
    support_per_class: int,
    output_dir: Path | str,
) -> str:
    report = f"""# Cross-Dataset TinyViT-21M SEM Fracture Transfer Report

## Objective
Evaluate cross-dataset generalisation of a source-trained TinyViT-21M classifier
(Brittle / Ductile / Mixed) on an independent target SEM fracture dataset.

## Selected source checkpoint
- Path: `{checkpoint_path}`
- Architecture: {selected.get("architecture")}
- Source validation: {selected.get("validation_metric")}
- Parameters: {selected.get("param_count")}
- Original file size: {selected.get("file_size_mb"):.2f} MB

## Preprocessing
- Resize: bilinear {image_size}x{image_size} (no letterboxing; matches source training)
- Normalize: ImageNet mean/std
- Color: RGB

## Class mapping
```json
{json.dumps(CLASS_TO_INDEX, indent=2)}
```

## Target dataset
- Root: `{Path(target_dir).resolve()}`
- Counts: {dict(Counter(record["label"] for record in records))}

## Results

{_fmt_metric_block("Route 1 — INT4 weight-only zero-shot (torchao)", results.get("route1_int4_zeroshot"))}
{_fmt_metric_block("Route 2 — FP zero-shot", results.get("route2_fp_zeroshot"))}
{_fmt_metric_block("Route 3A — Prototypical 2-shot (cosine)", results.get("route3a_prototypical"))}
{_fmt_metric_block("Route 3B — Linear probe 2-shot", results.get("route3b_linear_probe"))}

## Notes
- Source model weights were not retrained.
- Dual-attention / non-TinyViT-21M checkpoints were excluded from auto-selection.
- Few-shot routes use seeds {few_shot_seeds} with {support_per_class} labelled images per class.
- Artifacts written to `{Path(output_dir).resolve()}`.
"""
    path = Path(path)
    path.write_text(report, encoding="utf-8")
    return report


def dump_results_json(results: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    serializable = {}
    for key, value in results.items():
        if not isinstance(value, dict):
            continue
        serializable[key] = {
            nested_key: nested_value
            for nested_key, nested_value in value.items()
            if nested_key != "traceback"
        }
    path.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
    return path
