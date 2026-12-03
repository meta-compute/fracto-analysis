from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse existing TinyViT create/load without modifying those modules.
from fracto_analysis.models import create_tinyvit21m, extract_embeddings, load_checkpoint


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)


class JOMSupConModel(nn.Module):
    """
    Wrapper around a frozen/partially-trainable TinyViT for the JOM experiment.

    - Steel backbone weights loaded via existing load_checkpoint.
    - Original Steel classification head is kept on the backbone but unused for JOM CE.
    - Separate JOM classification head + SupCon projection head are experiment-local.
    """

    def __init__(
        self,
        backbone: nn.Module,
        projection_dim: int = 128,
        projection_hidden: int = 512,
        num_classes: int = 3,
    ):
        super().__init__()
        self.backbone = backbone
        in_dim = int(backbone.head.fc.in_features)
        self.projection = ProjectionHead(in_dim, projection_hidden, projection_dim)
        self.jom_classifier = nn.Linear(in_dim, num_classes)
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

    def unfreeze_last_stage(self) -> None:
        if hasattr(self.backbone, "stages"):
            for parameter in self.backbone.stages[-1].parameters():
                parameter.requires_grad = True
        # Keep original Steel head frozen
        if hasattr(self.backbone, "head"):
            for parameter in self.backbone.head.parameters():
                parameter.requires_grad = False

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return extract_embeddings(self.backbone, images)

    def forward(self, images: torch.Tensor):
        features = self.encode(images)
        projections = self.projection(features)
        logits = self.jom_classifier(features)
        return features, projections, logits


def build_jom_supcon_model(
    steel_checkpoint: Path | str,
    device,
    projection_dim: int = 128,
    projection_hidden: int = 512,
) -> tuple[JOMSupConModel, dict]:
    backbone = create_tinyvit21m(pretrained=False)
    meta = load_checkpoint(backbone, steel_checkpoint, map_device="cpu")
    model = JOMSupConModel(
        backbone,
        projection_dim=projection_dim,
        projection_hidden=projection_hidden,
    ).to(device)
    return model, {
        "steel_checkpoint": str(steel_checkpoint),
        "steel_val_macro_f1": meta.get("val_macro_f1") if isinstance(meta, dict) else None,
        "steel_model_key": meta.get("model_key") if isinstance(meta, dict) else None,
    }


def param_groups(model: JOMSupConModel, head_lr: float, backbone_lr: float, weight_decay: float):
    head_params = list(model.projection.parameters()) + list(model.jom_classifier.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": head_params, "lr": head_lr, "weight_decay": weight_decay}]
    if backbone_params:
        groups.append(
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay}
        )
    return groups
