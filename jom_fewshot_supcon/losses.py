from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def supervised_contrastive_loss(
    projections: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, dict]:
    """
    Supervised contrastive loss (Khosla et al.).

    Expects L2-normalised projections of shape [N, D] and integer labels [N].
    For two-view batches, N = 2B with duplicated labels.

    Returns (loss, info). If an anchor has no other positive, that anchor is
    skipped and reported; if no valid anchors remain, raises ValueError.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if projections.ndim != 2:
        raise ValueError("projections must be [N, D]")
    labels = labels.view(-1)
    if labels.numel() != projections.shape[0]:
        raise ValueError("labels length must match projections")

    projections = F.normalize(projections.float(), dim=1)
    device = projections.device
    batch_size = projections.shape[0]
    similarity = torch.matmul(projections, projections.T) / temperature

    logits_mask = torch.ones((batch_size, batch_size), device=device) - torch.eye(
        batch_size, device=device
    )
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    positive_mask = label_eq.float() * logits_mask

    positives_per_anchor = positive_mask.sum(dim=1)
    valid = positives_per_anchor > 0
    n_invalid = int((~valid).sum().item())
    if int(valid.sum().item()) == 0:
        raise ValueError(
            "No valid SupCon anchors: every sample lacks another positive "
            "(same pseudo-label). Increase batch size or ensure class diversity."
        )

    # For numerical stability
    logits_max, _ = similarity.max(dim=1, keepdim=True)
    logits = similarity - logits_max.detach()
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))

    mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / positives_per_anchor.clamp_min(
        1.0
    )
    loss = -(mean_log_prob_pos[valid]).mean()
    return loss, {
        "n_invalid_anchors": n_invalid,
        "n_valid_anchors": int(valid.sum().item()),
        "mean_positives": float(positives_per_anchor[valid].mean().item()),
    }


def combined_jom_loss(
    logits: torch.Tensor,
    projections: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    lambda_supcon: float,
    ce_criterion: nn.Module | None = None,
) -> tuple[torch.Tensor, dict]:
    if ce_criterion is None:
        ce_criterion = nn.CrossEntropyLoss()
    ce = ce_criterion(logits, labels)
    try:
        supcon, info = supervised_contrastive_loss(
            projections, labels, temperature=temperature
        )
        total = ce + lambda_supcon * supcon
        invalid_batch = False
    except ValueError as exc:
        # Do not silently rewrite the loss — fall back to CE only and flag the batch.
        supcon = torch.zeros((), device=logits.device)
        total = ce
        info = {"n_invalid_anchors": labels.numel(), "n_valid_anchors": 0, "error": str(exc)}
        invalid_batch = True
    return total, {
        "ce": float(ce.detach()),
        "supcon": float(supcon.detach()) if torch.is_tensor(supcon) else 0.0,
        "total": float(total.detach()),
        "invalid_batch": invalid_batch,
        **info,
    }
