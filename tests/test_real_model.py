"""Real-model integration test verifying actual PyTorch activation modification."""

import pytest
import torch

from app.core.model_loader import ModelManager
from app.core.steering_engine import SteeringHook, generate_text


@pytest.mark.integration
def test_real_model_hook_modifies_activation_and_cleans_up():
    manager = ModelManager()
    manager.load()

    layers = manager.get_decoder_layers()
    target_layer = layers[12]
    hidden_size = manager.get_hidden_size()
    steering_vec = torch.ones(hidden_size, dtype=torch.float32) * 0.5

    # 1. Capture activation without hook vs. with hook
    inputs = manager.tokenizer("Hello world", return_tensors="pt")
    captured_normal = []
    captured_steered = []

    def _cap(lst):
        def fn(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            lst.append(h.detach().clone())
        return fn

    h1 = target_layer.register_forward_hook(_cap(captured_normal))
    with torch.no_grad():
        manager.model(**inputs)
    h1.remove()

    with SteeringHook(target_layer, steering_vec, strength=2.0) as hook:
        h2 = target_layer.register_forward_hook(_cap(captured_steered))
        with torch.no_grad():
            manager.model(**inputs)
        h2.remove()
        assert hook.calls_count == 1

    # Verify hook is removed and activation actually changed
    assert len(target_layer._forward_hooks) == 0
    assert not torch.allclose(captured_normal[0], captured_steered[0])

    # 2. Verify strength=0.0 matches baseline under deterministic greedy decoding
    base = generate_text(manager, "Say hello.", max_new_tokens=16, strength=0.0)
    zero_steered = generate_text(
        manager,
        "Say hello.",
        max_new_tokens=16,
        steering_vector=steering_vec,
        layer_idx=12,
        strength=0.0,
    )
    assert base.text == zero_steered.text
