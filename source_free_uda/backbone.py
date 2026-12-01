"""Self-contained TinyViT-21M create/load (no import from fracto_analysis)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

TINYVIT_TIMM_NAME = "tiny_vit_21m_224.in1k"


def create_tinyvit21m(num_classes: int = 3, pretrained: bool = False) -> nn.Module:
    import timm

    return timm.create_model(
        TINYVIT_TIMM_NAME,
        pretrained=pretrained,
        num_classes=num_classes,
    )


def strip_module_prefix(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def extract_state_dict(checkpoint: Any) -> dict:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return strip_module_prefix(checkpoint[key])
        tensor_vals = sum(1 for value in checkpoint.values() if torch.is_tensor(value))
        if tensor_vals >= max(3, len(checkpoint) // 2):
            return strip_module_prefix(checkpoint)
    raise ValueError("Could not locate a state dict in checkpoint")


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: Path | str,
    map_device="cpu",
    strict: bool = False,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=map_device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")
    state = extract_state_dict(checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=strict)
    bad_missing = [key for key in missing if key.startswith("head.")]
    if bad_missing:
        raise RuntimeError(f"Incompatible classifier keys missing: {bad_missing[:5]}")
    if unexpected and strict:
        raise RuntimeError(f"Unexpected keys: {unexpected[:5]}")
    model.eval()
    return {
        "checkpoint": checkpoint,
        "state_dict": state,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }


def clone_state_dict(model: nn.Module) -> dict:
    return {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def extract_embeddings(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    spatial = model.forward_features(images)
    return model.forward_head(spatial, pre_logits=True)


def feature_dim(model: nn.Module) -> int:
    if hasattr(model, "head") and hasattr(model.head, "fc"):
        return int(model.head.fc.in_features)
    return 576


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def unfreeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = True


def inspect_module_tree(model: nn.Module, max_depth: int = 2) -> list[str]:
    rows = []
    for name, module in model.named_children():
        rows.append(f"{name}: {module.__class__.__name__}")
        if max_depth > 1:
            for child_name, child in module.named_children():
                rows.append(f"  {name}.{child_name}: {child.__class__.__name__}")
    return rows


def deep_copy_model(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)
