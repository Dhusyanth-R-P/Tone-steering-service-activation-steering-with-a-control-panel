"""Unit tests for PyTorch forward hook registration, math, and cleanup."""

import pytest
import torch

from app.core.steering_engine import SteeringHook, validate_layer_index


class DummyTupleLayer(torch.nn.Module):
    """Simulates a Hugging Face decoder layer returning (hidden_states, past_kv)."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, str]:
        return (x * 2.0, "cache")


class DummyTensorLayer(torch.nn.Module):
    """Simulates a layer returning a bare tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0


def test_steering_hook_modifies_tuple_output_and_cleans_up():
    layer = DummyTupleLayer()
    x = torch.ones(1, 3, 4)  # layer output before hook = all 2.0
    vec = torch.tensor([1.0, 2.0, -1.0, 0.5])

    with SteeringHook(layer, vec, strength=2.0) as hook:
        out, cache = layer(x)
        assert cache == "cache"
        assert hook.calls_count == 1
        expected = torch.full((1, 3, 4), 2.0) + (2.0 * vec.view(1, 1, 4))
        assert torch.allclose(out, expected)

    # After context exit, hook must be removed
    assert len(layer._forward_hooks) == 0
    unsteered_out, _ = layer(x)
    assert torch.allclose(unsteered_out, torch.full((1, 3, 4), 2.0))


def test_steering_hook_modifies_tensor_output():
    layer = DummyTensorLayer()
    x = torch.zeros(2, 2, 3)
    vec = torch.tensor([0.5, 1.0, -0.5])

    with SteeringHook(layer, vec, strength=3.0):
        out = layer(x)
        expected = torch.ones(2, 2, 3) + (3.0 * vec.view(1, 1, 3))
        assert torch.allclose(out, expected)

    assert len(layer._forward_hooks) == 0


def test_steering_hook_dimension_mismatch_raises_and_cleans_up():
    layer = DummyTensorLayer()
    x = torch.zeros(1, 2, 4)
    wrong_vec = torch.tensor([1.0, 2.0])  # dim 2 != 4

    with pytest.raises(ValueError, match="does not match"):
        with SteeringHook(layer, wrong_vec, strength=1.0):
            layer(x)

    assert len(layer._forward_hooks) == 0


def test_validate_layer_index():
    assert validate_layer_index(24, 0) == 0
    assert validate_layer_index(24, 23) == 23
    with pytest.raises(ValueError):
        validate_layer_index(24, -1)
    with pytest.raises(ValueError):
        validate_layer_index(24, 24)
