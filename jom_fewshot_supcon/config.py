from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch


@dataclass
class JOMSupConConfig:
    """Configuration for the independent JOM few-shot SupCon experiment."""

    DATASET_DIR: Path = Path("jom_dataset")
    STEEL_CHECKPOINT: Path = Path("models/loss_modifed/tinyvit_21m_finetune_best.pth")
    OUTPUT_ROOT: Path = Path("experiments/jom_fewshot_supcon")

    IMAGE_SIZE: int = 224
    TRAIN_PER_CLASS: int = 8
    VAL_PER_CLASS: int = 2
    BATCH_SIZE: int = 6  # needs >=2 images of same class when possible
    NUM_EPOCHS_HEAD: int = 40
    NUM_EPOCHS_FINETUNE: int = 20
    UNFREEZE_LAST_STAGE: bool = True
    HEAD_LR: float = 1e-3
    BACKBONE_LR: float = 1e-5
    WEIGHT_DECAY: float = 1e-4
    TEMPERATURE: float = 0.07
    LAMBDA_SUPCON: float = 0.5
    EARLY_STOPPING_PATIENCE: int = 10
    RANDOM_SEED: int = 42
    NUM_WORKERS: int = 0
    DEVICE: str = "auto"
    GRAD_CLIP_NORM: float = 1.0
    PROJECTION_DIM: int = 128
    PROJECTION_HIDDEN: int = 512

    def resolve_device(self) -> torch.device:
        if self.DEVICE == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.DEVICE)

    def make_run_dir(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(self.OUTPUT_ROOT) / f"run_{stamp}"
        for sub in ("checkpoints", "embeddings", "plots"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)
        return run_dir

    def to_dict(self) -> dict:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, Path):
                data[key] = str(value)
        return data

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path
