"""Predict on an unknown image folder with a trained JOM SupCon checkpoint.

Inference uses the experiment-local JOM classification head (trained with
CE + SupCon). This is NOT CLIP-style retrieval (no query-vs-gallery matching).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from jom_fewshot_supcon.dataset import (
    IMAGE_EXTENSIONS,
    INDEX_TO_CLASS,
    build_eval_transform,
)
from jom_fewshot_supcon.model import JOMSupConModel, build_jom_supcon_model


def discover_unknown_images(root: Path | str) -> list[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Unknown image directory not found: {root.resolve()}")
    if root.is_file():
        if root.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {root}")
        return [root]
    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {root.resolve()}")
    return paths


class UnknownImageDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = [Path(path) for path in paths]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.transform(image), str(path)


def load_jom_supcon_checkpoint(
    checkpoint_path: Path | str,
    steel_checkpoint: Path | str,
    device,
) -> JOMSupConModel:
    """Rebuild the JOM wrapper from Steel init weights, then load experiment heads/backbone."""
    model, _meta = build_jom_supcon_model(steel_checkpoint, device)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "backbone_state_dict" not in payload:
        raise ValueError(
            f"Not a JOM SupCon checkpoint (missing backbone_state_dict): {checkpoint_path}"
        )
    model.backbone.load_state_dict(payload["backbone_state_dict"], strict=False)
    model.projection.load_state_dict(payload["projection_state_dict"], strict=False)
    model.jom_classifier.load_state_dict(payload["jom_classifier_state_dict"], strict=False)
    model.eval()
    return model


@torch.inference_mode()
def predict_unknown_directory(
    checkpoint_path: Path | str,
    steel_checkpoint: Path | str,
    unknown_dir: Path | str,
    *,
    device=None,
    image_size: int = 224,
    batch_size: int = 8,
    num_workers: int = 0,
    output_csv: Optional[Path | str] = None,
) -> pd.DataFrame:
    """
    Classify every image under ``unknown_dir`` with the trained JOM classifier.

    Uses softmax over the JOM classification head. Does not compare the query
    against a gallery of images (not CLIP / Tip-Adapter retrieval).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths = discover_unknown_images(unknown_dir)
    model = load_jom_supcon_checkpoint(checkpoint_path, steel_checkpoint, device)
    loader = DataLoader(
        UnknownImageDataset(paths, build_eval_transform(image_size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    rows = []
    for images, batch_paths in tqdm(loader, desc="JOM SupCon predict"):
        images = images.to(device)
        _features, _projections, logits = model(images)
        probs = F.softmax(logits.float(), dim=1)
        preds = probs.argmax(dim=1)
        for path, pred, prob in zip(batch_paths, preds.cpu().tolist(), probs.cpu()):
            rows.append(
                {
                    "path": path,
                    "filename": Path(path).name,
                    "predicted_class": INDEX_TO_CLASS[int(pred)],
                    "predicted_index": int(pred),
                    "prob_brittle": float(prob[0]),
                    "prob_ductile": float(prob[1]),
                    "prob_mixed": float(prob[2]),
                    "confidence": float(prob[int(pred)]),
                    "method": "jom_supcon_classifier",
                    "note": (
                        "Prediction from JOM CE head trained with CE+SupCon. "
                        "Not CLIP-style image-to-image retrieval. "
                        "No ground-truth accuracy without labels."
                    ),
                }
            )

    frame = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_csv, index=False)
    return frame


def latest_jom_run_dir(output_root: Path | str) -> Path:
    output_root = Path(output_root)
    runs = sorted(output_root.glob("run_*"))
    if not runs:
        raise FileNotFoundError(
            f"No JOM SupCon runs under {output_root}. Train first with RUN_JOM_SUPCON=True."
        )
    return runs[-1]
