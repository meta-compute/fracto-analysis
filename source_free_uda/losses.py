from __future__ import annotations

import torch
import torch.nn.functional as F


def negative_cosine_similarity(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = F.normalize(prediction, dim=1)
    target = F.normalize(target.detach(), dim=1)
    return -(prediction * target).sum(dim=1).mean()


def simsiam_loss(p1, z2, p2, z1) -> torch.Tensor:
    """Symmetric SimSiam loss with stop-gradient on projected targets."""
    return 0.5 * (
        negative_cosine_similarity(p1, z2) + negative_cosine_similarity(p2, z1)
    )


def teacher_consistency_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    confidence_threshold: float = 0.5,
) -> torch.Tensor:
    """
    KL(teacher || student) with confidence filtering.
    Teacher probs are treated as a soft regulariser, not ground truth.
    """
    student_log_probs = F.log_softmax(student_logits.float(), dim=1)
    conf, _ = teacher_probs.max(dim=1)
    mask = conf >= confidence_threshold
    if mask.sum() == 0:
        # no confident teacher predictions — return zero that still connects graph
        return (student_logits * 0.0).sum()
    kl = F.kl_div(
        student_log_probs[mask],
        teacher_probs[mask],
        reduction="batchmean",
    )
    return kl


def weight_regularization_loss(student, original_weights: dict) -> torch.Tensor:
    """Penalise drift of currently trainable backbone parameters only."""
    device = next(student.parameters()).device
    loss = torch.zeros((), device=device)
    count = 0
    for name, param in student.backbone.named_parameters():
        if not param.requires_grad:
            continue
        if name not in original_weights:
            continue
        ref = original_weights[name].to(device=device, dtype=param.dtype)
        loss = loss + torch.sum((param - ref) ** 2)
        count += 1
    if count == 0:
        return loss
    return loss / count


def total_adaptation_loss(
    *,
    p1,
    z1,
    p2,
    z2,
    student_logits,
    teacher_probs,
    student,
    original_weights,
    alpha: float,
    lam: float,
    confidence_threshold: float,
) -> dict:
    l_sim = simsiam_loss(p1, z2, p2, z1)
    l_cons = teacher_consistency_loss(
        student_logits, teacher_probs, confidence_threshold=confidence_threshold
    )
    l_reg = weight_regularization_loss(student, original_weights)
    total = l_sim + alpha * l_cons + lam * l_reg
    return {
        "loss": total,
        "simsiam": l_sim.detach(),
        "consistency": l_cons.detach(),
        "regularization": l_reg.detach(),
    }
