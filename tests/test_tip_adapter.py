import torch
import pytest

from fracto_analysis.tip_adapter import (
    affinity_from_similarity,
    build_reference_cache,
    class_scores_from_affinity,
    run_tip_adapter_fewshot,
    tip_adapter_predict,
)
from fracto_analysis.export import comparison_table


def _unit(*values):
    vector = torch.tensor(values, dtype=torch.float32)
    return vector / vector.norm()


def test_cache_keys_are_l2_normalised_by_predict():
    keys = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    labels = torch.tensor([0, 1, 2])
    # third key so all classes exist
    keys = torch.tensor([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
    query = torch.tensor([[2.0, 0.0, 0.0]])
    result = tip_adapter_predict(query, keys, labels, beta=5.0)
    assert result["predicted_index"].tolist() == [0]
    assert torch.allclose(result["best_similarity"], torch.tensor([1.0]), atol=1e-5)


def test_cosine_similarity_is_dot_product_of_normalised_vectors():
    query = _unit(1.0, 0.0).unsqueeze(0)
    keys = torch.stack([_unit(1.0, 0.0), _unit(0.0, 1.0)])
    similarity = torch.nn.functional.normalize(query, dim=1) @ torch.nn.functional.normalize(keys, dim=1).T
    assert torch.allclose(similarity, torch.tensor([[1.0, 0.0]]), atol=1e-5)


def test_affinity_uses_beta():
    similarity = torch.tensor([[1.0, 0.0]])
    affinity = affinity_from_similarity(similarity, beta=5.0)
    expected = torch.exp(-5.0 * (1.0 - similarity))
    assert torch.allclose(affinity, expected)


def test_weighted_vote_picks_closest_class():
    # Two references per class in 2D is awkward; use 3D one-hot references.
    keys = torch.eye(3)
    labels = torch.tensor([0, 1, 2])
    query = torch.tensor([[0.0, 0.9, 0.1]])
    result = tip_adapter_predict(query, keys, labels, beta=5.0)
    assert int(result["predicted_index"]) == 1
    assert result["class_scores"].shape == (1, 3)


def test_batch_output_shape():
    keys = torch.eye(3)
    labels = torch.tensor([0, 1, 2])
    query = torch.eye(3)
    result = tip_adapter_predict(query, keys, labels, beta=5.0)
    assert result["class_scores"].shape == (3, 3)
    assert result["predicted_index"].tolist() == [0, 1, 2]


def test_missing_class_raises():
    keys = torch.eye(2)
    labels = torch.tensor([0, 1])
    query = torch.tensor([[1.0, 0.0]])
    with pytest.raises(ValueError, match="missing classes"):
        tip_adapter_predict(query, keys, labels, beta=5.0)


def test_non_positive_beta_raises():
    similarity = torch.tensor([[1.0]])
    with pytest.raises(ValueError):
        affinity_from_similarity(similarity, beta=0)
    with pytest.raises(ValueError):
        affinity_from_similarity(similarity, beta=-1.0)


def test_unequal_counts_raw_sum_vs_balanced():
    keys = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    labels = torch.tensor([0, 0, 1, 2])
    query = torch.tensor([[1.0, 0.0, 0.0]])
    raw = class_scores_from_affinity(
        affinity_from_similarity(torch.nn.functional.normalize(query, dim=1) @ torch.nn.functional.normalize(keys, dim=1).T, 5.0),
        labels,
        class_balanced=False,
    )
    balanced = class_scores_from_affinity(
        affinity_from_similarity(torch.nn.functional.normalize(query, dim=1) @ torch.nn.functional.normalize(keys, dim=1).T, 5.0),
        labels,
        class_balanced=True,
    )
    assert raw[0, 0] > balanced[0, 0]
    assert torch.allclose(balanced[0, 0], raw[0, 0] / 2)


def test_query_images_are_not_in_the_support_cache(monkeypatch):
    embedded = []

    def fake_embed(model, records, transform, device, batch_size=32, num_workers=0):
        embedded.append([str(row["path"]) for row in records])
        labels = torch.tensor([row["label_idx"] for row in records])
        # deterministic embedding from label index
        eye = torch.eye(3)
        return eye[labels], labels

    monkeypatch.setattr("fracto_analysis.tip_adapter.embed_records", fake_embed)
    monkeypatch.setattr(
        "fracto_analysis.tip_adapter._load_frozen_backbone",
        lambda *args, **kwargs: object(),
    )
    records = []
    for label, index in (("Brittle", 0), ("Ductile", 1), ("Mixed", 2)):
        for n in range(3):
            records.append({"path": f"{label}_{n}.png", "label": label, "label_idx": index})

    result = run_tip_adapter_fewshot(
        "unused.pth",
        records,
        transform=None,
        device="cpu",
        support_per_class=2,
        seeds=[42],
        beta=5.0,
    )
    support_paths = set(result["last_cache_paths"])
    query_paths = {row["image_path"] for row in result["last_rows"]}
    assert support_paths.isdisjoint(query_paths)
    # first embed call is the support cache; later calls are queries
    assert set(embedded[0]) == support_paths


def test_cache_embeddings_are_reused(monkeypatch):
    calls = {"n": 0}

    def fake_embed(model, records, transform, device, batch_size=32, num_workers=0):
        calls["n"] += 1
        labels = torch.tensor([row["label_idx"] for row in records])
        return torch.eye(3)[labels], labels

    monkeypatch.setattr("fracto_analysis.tip_adapter.embed_records", fake_embed)
    cache = build_reference_cache(
        model=object(),
        records=[
            {"path": "b.png", "label": "Brittle", "label_idx": 0},
            {"path": "d.png", "label": "Ductile", "label_idx": 1},
            {"path": "m.png", "label": "Mixed", "label_idx": 2},
        ],
        transform=None,
        device="cpu",
    )
    tip_adapter_predict(torch.eye(3)[:1], cache["keys"], cache["labels"], beta=5.0)
    tip_adapter_predict(torch.eye(3)[1:2], cache["keys"], cache["labels"], beta=5.0)
    assert calls["n"] == 1


def test_comparison_table_keeps_existing_rows_and_adds_3c():
    existing = comparison_table({})
    assert list(existing["method"]) == [
        "1 INT4 zero-shot",
        "2 FP zero-shot",
        "3A prototypical 2-shot",
        "3B linear probe 2-shot",
        "3C tip-adapter cache",
    ]
    assert existing.loc[existing["method"] == "3C tip-adapter cache", "notes"].iloc[0] == "not run"
    with_3c = comparison_table(
        {
            "route3c_tip_adapter": {
                "accuracy": {"mean": 0.5, "std": 0.1},
                "balanced_accuracy": {"mean": 0.4, "std": 0.1},
                "macro_f1": {"mean": 0.3, "std": 0.1},
            }
        }
    )
    assert list(with_3c["method"])[:4] == list(existing["method"])[:4]
    row = with_3c.loc[with_3c["method"] == "3C tip-adapter cache"].iloc[0]
    assert row["macro_f1"] == 0.3
