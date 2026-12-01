from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover_images(root: Path | str) -> list[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root.resolve()}")
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> dict:
    row = {
        "image_path": str(path),
        "filename": path.name,
        "suffix": path.suffix.lower(),
        "readable": False,
        "width": None,
        "height": None,
        "mode": None,
        "error": None,
        "md5": None,
    }
    try:
        row["md5"] = file_md5(path)
        with Image.open(path) as image:
            image.load()
            row["width"], row["height"] = image.size
            row["mode"] = image.mode
            row["readable"] = True
    except Exception as exc:
        row["error"] = str(exc)
    return row


def build_inventory(
    root: Path | str,
    metadata_csv: Optional[Path | str] = None,
    infer_labels_from_folders: bool = False,
) -> pd.DataFrame:
    paths = discover_images(root)
    rows = [inspect_image(path) for path in paths]

    if infer_labels_from_folders:
        root = Path(root)
        for row, path in zip(rows, paths):
            try:
                rel = path.relative_to(root)
                row["folder_label"] = rel.parts[0] if len(rel.parts) > 1 else None
            except Exception:
                row["folder_label"] = None

    frame = pd.DataFrame(rows)
    if metadata_csv is not None:
        meta = pd.read_csv(metadata_csv)
        if "image_path" not in meta.columns and "filename" in meta.columns:
            frame = frame.merge(meta, on="filename", how="left")
        elif "image_path" in meta.columns:
            meta = meta.copy()
            meta["image_path"] = meta["image_path"].astype(str)
            frame["image_path"] = frame["image_path"].astype(str)
            frame = frame.merge(meta, on="image_path", how="left")

    if "md5" in frame.columns:
        counts = frame["md5"].value_counts()
        duplicates = set(counts[counts > 1].index)
        frame["is_duplicate"] = frame["md5"].isin(duplicates)
    else:
        frame["is_duplicate"] = False
    return frame


def inventory_summary(frame: pd.DataFrame) -> dict:
    readable = frame[frame["readable"] == True]  # noqa: E712
    return {
        "n_images": int(len(frame)),
        "n_readable": int(len(readable)),
        "n_corrupted": int((~frame["readable"]).sum()),
        "n_duplicates": int(frame.get("is_duplicate", pd.Series(dtype=bool)).sum()),
        "formats": dict(Counter(readable["suffix"].tolist())),
        "modes": dict(Counter(readable["mode"].dropna().tolist())),
        "mean_width": float(readable["width"].mean()) if len(readable) else None,
        "mean_height": float(readable["height"].mean()) if len(readable) else None,
        "has_specimen_id": "specimen_id" in frame.columns
        and frame["specimen_id"].notna().any(),
    }


def save_inventory(frame: pd.DataFrame, path: Path | str) -> Path:
    path = Path(path)
    frame.to_csv(path, index=False)
    return path


def split_indices_by_specimen(
    frame: pd.DataFrame,
    validation_split: float,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Return train/val row indices. Prefer specimen split when specimen_id exists."""
    import random

    rng = random.Random(seed)
    readable_idx = frame.index[frame["readable"] == True].tolist()  # noqa: E712
    if not readable_idx:
        raise ValueError("No readable images available for splitting")

    if "specimen_id" in frame.columns and frame.loc[readable_idx, "specimen_id"].notna().any():
        specimens = sorted(
            {
                str(value)
                for value in frame.loc[readable_idx, "specimen_id"].dropna().tolist()
            }
        )
        rng.shuffle(specimens)
        n_val = max(1, int(round(len(specimens) * validation_split))) if specimens else 0
        val_specimens = set(specimens[:n_val])
        train, val = [], []
        for index in readable_idx:
            specimen = frame.at[index, "specimen_id"]
            if pd.isna(specimen):
                train.append(index)
            elif str(specimen) in val_specimens:
                val.append(index)
            else:
                train.append(index)
        if not val:
            # fall back to image split
            return split_indices_by_image(readable_idx, validation_split, seed)
        return train, val
    return split_indices_by_image(readable_idx, validation_split, seed)


def split_indices_by_image(
    indices: list[int],
    validation_split: float,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    import random

    rng = random.Random(seed)
    indices = list(indices)
    rng.shuffle(indices)
    if len(indices) < 10 and validation_split > 0:
        # warn handled by caller; still produce a tiny holdout if possible
        n_val = max(1, min(len(indices) // 5, len(indices) - 1)) if len(indices) > 1 else 0
    else:
        n_val = int(round(len(indices) * validation_split))
        n_val = min(max(n_val, 0), max(len(indices) - 1, 0))
    val = indices[:n_val]
    train = indices[n_val:]
    return train, val
