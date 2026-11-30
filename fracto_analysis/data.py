from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from fracto_analysis.constants import (
    CLASSES,
    CLASS_TO_INDEX,
    IMAGE_EXTENSIONS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def build_eval_transform(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu().clone()
    for channel, mean, std in zip(image, IMAGENET_MEAN, IMAGENET_STD):
        channel.mul_(std).add_(mean)
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def canonical_label(name: str) -> str:
    key = name.strip().lower()
    mapping = {"brittle": "Brittle", "ductile": "Ductile", "mixed": "Mixed"}
    if key not in mapping:
        raise ValueError(
            f"Unknown class label/folder: {name!r}. Expected one of {list(mapping)}"
        )
    return mapping[key]


def list_images_in_dir(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_unlabeled_images(root: Path | str) -> list[Path]:
    """Collect image files from a flat folder or nested tree (no labels required)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Unlabeled image folder not found: {root.resolve()}")
    if root.is_file():
        if root.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Not a supported image file: {root}")
        return [root]
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {root.resolve()}")
    return paths


def load_target_records(
    root: Path | str,
    manifest_csv: Optional[Path | str] = None,
) -> list[dict]:
    root = Path(root)
    records: list[dict] = []

    if manifest_csv is not None:
        manifest_csv = Path(manifest_csv)
        with manifest_csv.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("Manifest CSV is empty")
            fields = {column.lower(): column for column in reader.fieldnames}
            path_col = fields.get("path") or fields.get("filename") or fields.get("image")
            label_col = fields.get("label") or fields.get("class")
            if not path_col or not label_col:
                raise ValueError(
                    "Manifest must include path/filename and label/class columns"
                )
            for row in reader:
                path = Path(row[path_col])
                if not path.is_absolute():
                    path = root / path
                label = canonical_label(row[label_col])
                records.append(
                    {
                        "path": path,
                        "label": label,
                        "label_idx": CLASS_TO_INDEX[label],
                    }
                )
        return records

    if not root.exists():
        raise FileNotFoundError(
            f"Target dataset not found: {root.resolve()}. "
            "Create brittle/ductile/mixed folders or set a manifest CSV."
        )

    found_any = False
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        try:
            label = canonical_label(entry.name)
        except ValueError:
            continue
        found_any = True
        for image_path in list_images_in_dir(entry):
            records.append(
                {
                    "path": image_path,
                    "label": label,
                    "label_idx": CLASS_TO_INDEX[label],
                }
            )

    if not found_any:
        raise FileNotFoundError(
            f"No class folders found under {root}. Expected brittle/, ductile/, mixed/."
        )
    return records


def label_counts(records: list[dict]) -> dict[str, int]:
    return dict(Counter(record["label"] for record in records))


def dataset_ready(records: list[dict], min_per_class: int = 1) -> bool:
    counts = label_counts(records)
    return all(counts.get(label, 0) >= min_per_class for label in CLASSES)


class TargetSEMDataset(Dataset):
    def __init__(self, records: list[dict], transform=None, return_path: bool = False):
        self.records = records
        self.transform = transform
        self.return_path = return_path

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        if self.return_path:
            return image, row["label_idx"], str(row["path"])
        return image, row["label_idx"]


def records_by_class(records: list[dict]) -> dict[str, list[dict]]:
    grouped = {label: [] for label in CLASSES}
    for record in records:
        grouped[record["label"]].append(record)
    return grouped


def sample_support_query(records: list[dict], k: int, seed: int):
    grouped = records_by_class(records)
    for label, items in grouped.items():
        if len(items) < k:
            raise ValueError(f"Class {label} has {len(items)} images; need >= {k}")
    rng = random.Random(seed)
    support, query = [], []
    for label in CLASSES:
        items = list(grouped[label])
        rng.shuffle(items)
        support.extend(items[:k])
        query.extend(items[k:])
    return support, query


def preprocessing_config(image_size: int = 224) -> dict:
    return {
        "image_size": image_size,
        "interpolation": "bilinear",
        "letterbox": False,
        "reason_no_letterbox": "Source TinyViT-21M training used plain Resize(224,224).",
        "normalize_mean": IMAGENET_MEAN,
        "normalize_std": IMAGENET_STD,
        "color_conversion": "RGB",
        "eval_augmentations": None,
    }
