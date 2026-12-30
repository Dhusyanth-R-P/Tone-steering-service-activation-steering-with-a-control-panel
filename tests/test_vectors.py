"""Unit tests for steering vector math and persistence."""

import json
import pytest
import torch

from app.core.vector_builder import (
    compute_steering_vector_from_activations,
    delete_vector,
    list_vectors,
    load_vector,
)


def test_compute_steering_vector_difference():
    target = [torch.tensor([3.0, 5.0]), torch.tensor([5.0, 7.0])]  # mean = [4, 6]
    contrast = [torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])]  # mean = [1, 2]
    vec = compute_steering_vector_from_activations(target, contrast, normalize=False)
    assert torch.allclose(vec, torch.tensor([3.0, 4.0]))


def test_compute_steering_vector_normalized():
    target = [torch.tensor([3.0, 4.0])]
    contrast = [torch.tensor([0.0, 0.0])]
    vec = compute_steering_vector_from_activations(target, contrast, normalize=True)
    assert torch.isclose(torch.norm(vec, p=2), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(vec, torch.tensor([0.6, 0.8]), atol=1e-5)


def test_compute_steering_vector_empty_raises():
    with pytest.raises(ValueError):
        compute_steering_vector_from_activations([], [torch.tensor([1.0, 2.0])])


def test_vector_store_load_list_delete(tmp_path):
    vec = torch.tensor([0.5, -0.5, 1.0])
    vec_id = "friendly_l8_test1234"
    torch.save(vec, tmp_path / f"{vec_id}.pt")
    meta = {
        "vector_id": vec_id,
        "name": "Test Friendly",
        "target_tone": "Friendly",
        "contrast_tone": "Formal",
        "layer_idx": 8,
        "created_at": "2026-12-30T00:00:00+00:00",
    }
    (tmp_path / f"{vec_id}.json").write_text(json.dumps(meta), encoding="utf-8")

    items = list_vectors(vectors_dir=tmp_path)
    assert len(items) == 1
    assert items[0]["vector_id"] == vec_id

    loaded_vec, loaded_meta = load_vector(vec_id, vectors_dir=tmp_path)
    assert torch.allclose(loaded_vec, vec)
    assert loaded_meta["target_tone"] == "Friendly"

    assert delete_vector(vec_id, vectors_dir=tmp_path) is True
    assert list_vectors(vectors_dir=tmp_path) == []
