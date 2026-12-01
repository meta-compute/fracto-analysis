from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA

from source_free_uda.config import UDAConfig


CLASSES = ("Brittle", "Ductile", "Mixed")


def plot_class_distribution(series: pd.Series, title: str, out_path: Path):
    counts = series.value_counts().reindex(CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    counts.plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confidence_distribution(values, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(values, bins=20, color="#F58518", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel("confidence")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_embedding_pca(embeddings: np.ndarray, labels, title: str, out_path: Path):
    if embeddings.shape[0] < 3:
        return
    coords = PCA(n_components=2, random_state=0).fit_transform(embeddings)
    fig, ax = plt.subplots(figsize=(5, 4))
    for class_name in CLASSES:
        mask = np.asarray(labels) == class_name
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1], label=class_name, s=18, alpha=0.8)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_transitions(merged: pd.DataFrame, out_path: Path):
    matrix = pd.crosstab(
        merged["original_predicted_class"],
        merged["adapted_predicted_class"],
    ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(range(3), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Adapted")
    ax.set_ylabel("Original")
    ax.set_title("Prediction transitions")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(matrix.values[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def contact_sheet(
    merged: pd.DataFrame,
    out_path: Path,
    n: int = 12,
    seed: int = 42,
):
    sample = merged.sample(n=min(n, len(merged)), random_state=seed)
    cols = 4
    rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (_, row) in zip(axes, sample.iterrows()):
        with Image.open(row["image_path"]) as image:
            ax.imshow(image.convert("RGB"))
        changed = "★" if row.get("prediction_changed") else ""
        ax.set_title(
            f"{Path(row['image_path']).name[:18]}\n"
            f"{row['original_predicted_class']}→{row['adapted_predicted_class']} {changed}",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes[len(sample) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def show_augmentation_pairs(paths: list, cfg: UDAConfig, out_path: Path, n: int = 4):
    from source_free_uda.augment import (
        build_strong_transform,
        build_weak_transform,
        denormalize,
    )

    strong = build_strong_transform(cfg)
    weak = build_weak_transform(cfg)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    for i, path in enumerate(paths[:n]):
        with Image.open(path) as source:
            original = source.convert("RGB")
        axes[i, 0].imshow(original)
        axes[i, 0].set_title("original")
        axes[i, 0].axis("off")
        axes[i, 1].imshow(denormalize(weak(original), cfg.IMAGENET_MEAN, cfg.IMAGENET_STD))
        axes[i, 1].set_title("weak")
        axes[i, 1].axis("off")
        axes[i, 2].imshow(denormalize(strong(original), cfg.IMAGENET_MEAN, cfg.IMAGENET_STD))
        axes[i, 2].set_title("strong")
        axes[i, 2].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
