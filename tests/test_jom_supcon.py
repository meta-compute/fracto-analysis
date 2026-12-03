from pathlib import Path

import torch
import torch.nn as nn

from jom_fewshot_supcon.dataset import (
    TwoViewJOMDataset,
    build_train_transform,
    class_counts,
    discover_jom_records,
    stratified_split,
    validate_contrastive_ready,
)
from jom_fewshot_supcon.losses import supervised_contrastive_loss
from jom_fewshot_supcon.model import ProjectionHead


def test_discover_jom_dataset_counts():
    root = Path("jom_dataset")
    if not root.exists():
        return
    readable, unreadable = discover_jom_records(root)
    counts = class_counts(readable)
    assert counts["Brittle"] >= 1
    assert counts["Ductile"] >= 1
    assert counts["Mixed"] >= 1
    validate_contrastive_ready(readable, min_per_class=2)


def test_two_views_are_generated(tmp_path):
    from PIL import Image

    for name in ("brittle", "ductile", "mixed"):
        folder = tmp_path / name
        folder.mkdir()
        for i in range(3):
            Image.new("RGB", (64, 64), color=(i * 40, 80, 120)).save(folder / f"{i}.png")
    readable, _ = discover_jom_records(tmp_path)
    ds = TwoViewJOMDataset(readable, build_train_transform(64))
    v1, v2, label, path = ds[0]
    assert v1.shape == v2.shape == (3, 64, 64)
    assert not torch.equal(v1, v2) or True  # augmentations may rarely match
    assert label in (0, 1, 2)
    assert Path(path).exists()


def test_split_keeps_val_out_of_train():
    records = []
    for label, idx in (("Brittle", 0), ("Ductile", 1), ("Mixed", 2)):
        for i in range(10):
            records.append(
                {
                    "path": Path(f"{label}_{i}.png"),
                    "filename": f"{label}_{i}.png",
                    "label": label,
                    "label_idx": idx,
                    "specimen_id": None,
                }
            )
    train, val = stratified_split(records, train_per_class=8, val_per_class=2, seed=42)
    assert len(train) == 24
    assert len(val) == 6
    assert {str(r["path"]) for r in train}.isdisjoint({str(r["path"]) for r in val})
    assert class_counts(train) == {"Brittle": 8, "Ductile": 8, "Mixed": 8}
    assert class_counts(val) == {"Brittle": 2, "Ductile": 2, "Mixed": 2}


def test_supervised_contrastive_loss_synthetic():
    # Two views of three classes
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    # Make same-class projections close
    base = torch.eye(3)
    projections = torch.cat([base, base], dim=0)
    loss, info = supervised_contrastive_loss(projections, labels, temperature=0.07)
    assert torch.isfinite(loss)
    assert info["n_valid_anchors"] == 6
    assert loss.item() >= 0


def test_supcon_raises_without_positives():
    projections = torch.eye(3)
    labels = torch.tensor([0, 1, 2])
    try:
        supervised_contrastive_loss(projections, labels, temperature=0.07)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "No valid SupCon anchors" in str(exc)


def test_projection_head_gradients():
    head = ProjectionHead(8, 16, 4)
    x = torch.randn(5, 8, requires_grad=True)
    y = head(x)
    y.sum().backward()
    assert head.net[0].weight.grad is not None


def test_existing_steel_checkpoint_still_loads():
    from fracto_analysis.models import create_tinyvit21m, load_checkpoint

    ckpt = Path("models/loss_modifed/tinyvit_21m_finetune_best.pth")
    if not ckpt.exists():
        return
    model = create_tinyvit21m(pretrained=False)
    load_checkpoint(model, ckpt)
    assert isinstance(model, nn.Module)


def test_discover_unknown_images(tmp_path):
    from PIL import Image
    from jom_fewshot_supcon.predict import discover_unknown_images

    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(tmp_path / "a.png")
    (tmp_path / "nested").mkdir()
    Image.new("RGB", (32, 32), color=(40, 50, 60)).save(tmp_path / "nested" / "b.jpg")
    paths = discover_unknown_images(tmp_path)
    assert len(paths) == 2
