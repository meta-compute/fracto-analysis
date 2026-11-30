from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from fracto_analysis.constants import TINYVIT_TIMM_NAME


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


def load_checkpoint(model: nn.Module, checkpoint_path: Path | str, map_device="cpu") -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=map_device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint type: {type(checkpoint)}")
    state = extract_state_dict(checkpoint)
    missing, _unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [key for key in missing if key.startswith("head.")]
    if bad_missing:
        raise RuntimeError(f"Incompatible head keys missing: {bad_missing[:5]}")
    model.eval()
    return checkpoint


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def extract_embeddings(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    spatial = model.forward_features(images)
    return model.forward_head(spatial, pre_logits=True)


def estimate_state_nbytes(model: nn.Module) -> int:
    total = 0
    for value in model.state_dict().values():
        if torch.is_tensor(value):
            total += value.numel() * value.element_size()
    return total


def quantize_int4_weight_only(model: nn.Module, device: torch.device) -> nn.Module:
    from torchao.quantization import Int4WeightOnlyConfig, quantize_

    model = model.to(device)
    model.eval()
    if device.type == "cuda":
        config = Int4WeightOnlyConfig(
            group_size=32,
            int4_packing_format="tile_packed_to_4d",
            int4_choose_qparams_algorithm="hqq",
        )
    else:
        config = Int4WeightOnlyConfig(group_size=32)
    quantize_(model, config)
    return model


def torchao_available() -> bool:
    try:
        from torchao.quantization import Int4WeightOnlyConfig, quantize_  # noqa: F401

        return True
    except Exception:
        return False
