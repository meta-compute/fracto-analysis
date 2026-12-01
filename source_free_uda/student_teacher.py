from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from source_free_uda.backbone import (
    clone_state_dict,
    count_parameters,
    create_tinyvit21m,
    deep_copy_model,
    extract_embeddings,
    feature_dim,
    freeze_module,
    inspect_module_tree,
    load_checkpoint,
    unfreeze_module,
)


class ProjectionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
            nn.BatchNorm1d(out_dim, affine=False),
        )

    def forward(self, x):
        return self.net(x)


class PredictionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class TinyViTStudent(nn.Module):
    """TinyViT encoder + frozen classifier + SimSiam projector/predictor."""

    def __init__(
        self,
        backbone: nn.Module,
        projection_dim: int = 512,
        projection_hidden: int = 1024,
        predictor_hidden: int = 256,
        train_last_stage_only: bool = True,
        train_projection_only: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        dim = feature_dim(backbone)
        self.projector = ProjectionMLP(dim, projection_hidden, projection_dim)
        self.predictor = PredictionMLP(projection_dim, predictor_hidden, projection_dim)
        self._configure_trainable(
            train_last_stage_only=train_last_stage_only,
            train_projection_only=train_projection_only,
        )

    def _configure_trainable(self, train_last_stage_only: bool, train_projection_only: bool):
        freeze_module(self.backbone)
        if not train_projection_only and train_last_stage_only:
            if hasattr(self.backbone, "stages"):
                unfreeze_module(self.backbone.stages[-1])
            else:
                # fallback: unfreeze last named child before head
                children = list(self.backbone.named_children())
                for name, module in reversed(children):
                    if name != "head":
                        unfreeze_module(module)
                        break
        # classifier stays frozen
        if hasattr(self.backbone, "head"):
            freeze_module(self.backbone.head)
        unfreeze_module(self.projector)
        unfreeze_module(self.predictor)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return extract_embeddings(self.backbone, images)

    def forward_simsiam(self, images: torch.Tensor):
        features = self.encode(images)
        projected = self.projector(features)
        predicted = self.predictor(projected)
        return features, projected, predicted

    def classify(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)

    def trainable_named_parameters(self):
        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]


def build_teacher(checkpoint_path: Path | str, device) -> tuple[nn.Module, dict]:
    teacher = create_tinyvit21m(pretrained=False)
    meta = load_checkpoint(teacher, checkpoint_path, map_device="cpu", strict=False)
    teacher = teacher.to(device)
    freeze_module(teacher)
    teacher.eval()
    return teacher, meta


def build_student(
    checkpoint_path: Path | str,
    device,
    *,
    projection_dim: int = 512,
    projection_hidden: int = 1024,
    predictor_hidden: int = 256,
    train_projection_only: bool = False,
) -> tuple[TinyViTStudent, dict, dict]:
    backbone = create_tinyvit21m(pretrained=False)
    meta = load_checkpoint(backbone, checkpoint_path, map_device="cpu", strict=False)
    original_weights = clone_state_dict(backbone)
    student = TinyViTStudent(
        backbone,
        projection_dim=projection_dim,
        projection_hidden=projection_hidden,
        predictor_hidden=predictor_hidden,
        train_last_stage_only=not train_projection_only,
        train_projection_only=train_projection_only,
    ).to(device)
    return student, meta, original_weights


def summarize_trainability(student: TinyViTStudent) -> dict:
    counts = count_parameters(student)
    trainable_names = [name for name, param in student.named_parameters() if param.requires_grad]
    return {
        **counts,
        "trainable_modules": trainable_names,
        "backbone_tree": inspect_module_tree(student.backbone),
    }


def parameter_drift(student: TinyViTStudent, original_weights: dict) -> float:
    """Mean L2 drift of trainable backbone params vs original checkpoint values."""
    total = 0.0
    count = 0
    current = student.backbone.state_dict()
    for name, param in student.backbone.named_parameters():
        if not param.requires_grad:
            continue
        if name not in original_weights:
            continue
        ref = original_weights[name].to(param.device)
        total += torch.norm(param.detach() - ref, p=2).item()
        count += 1
    return total / max(count, 1)


@torch.no_grad()
def teacher_probabilities(teacher: nn.Module, images: torch.Tensor) -> torch.Tensor:
    teacher.eval()
    return F.softmax(teacher(images).float(), dim=1)
