from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch


@dataclass
class UDAConfig:
    """Central configuration for source-free TinyViT-21M adaptation."""

    DATASET_DIR: Path = Path("../unknown_images")
    CHECKPOINT_PATH: Path = Path("../models/loss_modifed/tinyvit_21m_finetune_best.pth")
    OUTPUT_DIR: Path = Path("../uda_outputs")
    METADATA_CSV: Optional[Path] = None

    IMAGE_SIZE: int = 224
    BATCH_SIZE: int = 8
    NUM_EPOCHS: int = 25
    ENCODER_LR: float = 1e-5
    PROJECTION_LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    REGULARIZATION_WEIGHT: float = 1e-3  # lambda
    TEACHER_CONSISTENCY_WEIGHT: float = 0.1  # alpha
    CONFIDENCE_THRESHOLD: float = 0.5
    RANDOM_SEED: int = 42
    VALIDATION_SPLIT: float = 0.15
    NUM_WORKERS: int = 0
    DEVICE: str = "auto"
    GRAD_CLIP_NORM: float = 1.0
    EARLY_STOPPING_PATIENCE: int = 8
    USE_AMP: bool = True
    PROJECTION_DIM: int = 512
    PROJECTION_HIDDEN: int = 1024
    PREDICTOR_HIDDEN: int = 256
    TRAINABLE_STAGE: str = "last"  # last TinyViT stage only
    INFER_LABELS_FROM_FOLDERS: bool = False

    # Augmentation knobs
    WEAK_BRIGHTNESS: float = 0.1
    WEAK_CONTRAST: float = 0.1
    STRONG_BRIGHTNESS: float = 0.25
    STRONG_CONTRAST: float = 0.25
    STRONG_NOISE_STD: float = 0.02
    STRONG_CROP_SCALE: tuple = (0.85, 1.0)

    CLASSES: tuple = ("Brittle", "Ductile", "Mixed")
    IMAGENET_MEAN: tuple = (0.485, 0.456, 0.406)
    IMAGENET_STD: tuple = (0.229, 0.224, 0.225)
    TINYVIT_TIMM_NAME: str = "tiny_vit_21m_224.in1k"

    experiments: list = field(
        default_factory=lambda: ["E0", "E1", "E2", "E3"]
    )

    def resolve_device(self) -> torch.device:
        if self.DEVICE == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.DEVICE)

    def ensure_dirs(self) -> None:
        self.OUTPUT_DIR = Path(self.OUTPUT_DIR)
        self.DATASET_DIR = Path(self.DATASET_DIR)
        self.CHECKPOINT_PATH = Path(self.CHECKPOINT_PATH)
        if self.METADATA_CSV is not None:
            self.METADATA_CSV = Path(self.METADATA_CSV)
        (self.OUTPUT_DIR / "plots").mkdir(parents=True, exist_ok=True)
        (self.OUTPUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, Path):
                data[key] = str(value)
        return data

    def save_json(self, path: Path | None = None) -> Path:
        path = Path(path or (Path(self.OUTPUT_DIR) / "configuration.json"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path
