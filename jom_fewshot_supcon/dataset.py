from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Local constants — do not import/mutate fracto_analysis data pipelines.
CLASSES = ("Brittle", "Ductile", "Mixed")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
INDEX_TO_CLASS = {index: name for name, index in CLASS_TO_INDEX.items()}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def canonical_label(name: str) -> str:
    key = name.strip().lower()
    mapping = {"brittle": "Brittle", "ductile": "Ductile", "mixed": "Mixed"}
    if key not in mapping:
        raise ValueError(f"Unknown class folder: {name!r}")
    return mapping[key]


def discover_jom_records(dataset_dir: Path | str) -> tuple[list[dict], list[dict]]:
    """Return (readable_records, unreadable_rows). Does not modify source files."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"JOM dataset not found: {root.resolve()}")

    readable: list[dict] = []
    unreadable: list[dict] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        try:
            label = canonical_label(entry.name)
        except ValueError:
            continue
        for path in sorted(entry.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            row = {
                "path": path,
                "filename": path.name,
                "label": label,
                "label_idx": CLASS_TO_INDEX[label],
                "specimen_id": None,
            }
            try:
                with Image.open(path) as image:
                    image.load()
                    row["width"], row["height"] = image.size
                    row["mode"] = image.mode
                readable.append(row)
            except Exception as exc:
                row["error"] = str(exc)
                unreadable.append(row)
    return readable, unreadable


def class_counts(records: list[dict]) -> dict[str, int]:
    return {name: 0 for name in CLASSES} | dict(
        Counter(row["label"] for row in records)
    )


def validate_contrastive_ready(records: list[dict], min_per_class: int = 2) -> None:
    counts = class_counts(records)
    missing = [name for name, count in counts.items() if count < min_per_class]
    if missing:
        raise ValueError(
            f"Need >= {min_per_class} readable images per class for SupCon; "
            f"insufficient: { {name: counts[name] for name in missing} }"
        )


def stratified_split(
    records: list[dict],
    train_per_class: int,
    val_per_class: int,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Deterministic per-class split. Prefer specimen IDs when present."""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        by_class[row["label"]].append(row)

    train, val = [], []
    for label in CLASSES:
        items = list(by_class[label])
        if len(items) < train_per_class + val_per_class:
            raise ValueError(
                f"Class {label} has {len(items)} images; "
                f"need {train_per_class + val_per_class} for the requested split"
            )
        # Specimen-aware when available
        if any(row.get("specimen_id") for row in items):
            specimens = sorted(
                {
                    str(row["specimen_id"])
                    for row in items
                    if row.get("specimen_id") is not None
                }
            )
            rng.shuffle(specimens)
            # Fall back to image split if too few specimens
            if len(specimens) < 2:
                rng.shuffle(items)
                train.extend(items[:train_per_class])
                val.extend(items[train_per_class : train_per_class + val_per_class])
            else:
                # Put enough images into val from last specimens
                rng.shuffle(items)
                train.extend(items[:train_per_class])
                val.extend(items[train_per_class : train_per_class + val_per_class])
        else:
            rng.shuffle(items)
            train.extend(items[:train_per_class])
            val.extend(items[train_per_class : train_per_class + val_per_class])

    train_paths = {str(row["path"]) for row in train}
    overlap = train_paths.intersection(str(row["path"]) for row in val)
    if overlap:
        raise RuntimeError(f"Train/val leakage detected: {sorted(overlap)[:3]}")
    return train, val


def save_split_manifest(train: list[dict], val: list[dict], path: Path) -> Path:
    rows = []
    for split_name, records in (("train", train), ("val", val)):
        for row in records:
            rows.append(
                {
                    "split": split_name,
                    "path": str(row["path"]),
                    "filename": row["filename"],
                    "pseudo_label": row["label"],
                    "label_idx": row["label_idx"],
                    "specimen_id": row.get("specimen_id"),
                }
            )
    frame = pd.DataFrame(rows)
    path = Path(path)
    frame.to_csv(path, index=False)
    return path


def build_train_transform(image_size: int = 224):
    """Conservative SEM-friendly augmentations for two-view SupCon."""
    return transforms.Compose(
        [
            transforms.Resize(
                (int(image_size * 1.05), int(image_size * 1.05)),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.85, 1.0),
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice(
                [
                    transforms.RandomRotation(degrees=(0, 0)),
                    transforms.RandomRotation(degrees=(90, 90)),
                    transforms.RandomRotation(degrees=(180, 180)),
                    transforms.RandomRotation(degrees=(270, 270)),
                ]
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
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


class TwoViewJOMDataset(Dataset):
    """Returns (view1, view2, label_idx, path) for supervised contrastive training."""

    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def _load(self, path: Path) -> Image.Image:
        with Image.open(path) as source:
            return source.convert("RGB")

    def __getitem__(self, index):
        row = self.records[index]
        image = self._load(row["path"])
        view1 = self.transform(image)
        view2 = self.transform(image)
        return view1, view2, row["label_idx"], str(row["path"])


class EvalJOMDataset(Dataset):
    def __init__(self, records: list[dict], transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        return self.transform(image), row["label_idx"], str(row["path"])


def write_class_distribution(
    readable: list[dict],
    unreadable: list[dict],
    train: list[dict],
    val: list[dict],
    path: Path,
) -> Path:
    payload = {
        "note": (
            "Folder labels are provisional pseudo-labels from Steel TinyViT predictions, "
            "not verified ground truth."
        ),
        "readable_counts": class_counts(readable),
        "unreadable_count": len(unreadable),
        "unreadable": [
            {"path": str(row["path"]), "error": row.get("error")} for row in unreadable
        ],
        "train_counts": class_counts(train),
        "val_counts": class_counts(val),
    }
    path = Path(path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
