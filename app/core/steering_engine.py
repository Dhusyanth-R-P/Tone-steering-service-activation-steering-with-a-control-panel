"""Activation steering engine using PyTorch forward hooks.

Applies the steering formula during the model's forward pass:
    Steered Activation = Original Activation + (Steering Strength * Steering Vector)

The hook is registered before generation and always removed afterwards.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import torch

from app.core.model_loader import ModelManager


@dataclass
class GenerationResult:
    """Structured result from a single model generation call."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_ms: float
    steered: bool
    layer_idx: Optional[int] = None
    strength: float = 0.0


class SteeringHook:
    """Context manager that attaches and cleanly removes a PyTorch forward hook."""

    def __init__(
        self,
        layer_module: torch.nn.Module,
        steering_vector: torch.Tensor,
        strength: float = 1.0,
    ) -> None:
        self.layer_module = layer_module
        self.steering_vector = steering_vector
        self.strength = float(strength)
        self._handle: Optional[Any] = None
        self.calls_count: int = 0

    def _hook_fn(self, module: torch.nn.Module, inputs: Any, output: Any) -> Any:
        """Modify the layer output hidden states in-flight during forward pass."""
        if self.strength == 0.0:
            return output

        self.calls_count += 1

        if isinstance(output, tuple):
            hidden_states = output[0]
            rest = output[1:]
        else:
            hidden_states = output
            rest = None

        if not isinstance(hidden_states, torch.Tensor):
            return output

        # Match vector device and dtype to the layer's hidden states
        vec = self.steering_vector.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        # Broadcast [hidden_size] -> [1, 1, hidden_size] across batch and sequence
        if vec.dim() == 1:
            vec = vec.view(1, 1, -1)
        elif vec.dim() == 2:
            vec = vec.unsqueeze(1)

        if hidden_states.shape[-1] != vec.shape[-1]:
            raise ValueError(
                f"Steering vector dimension ({vec.shape[-1]}) does not match "
                f"model hidden size ({hidden_states.shape[-1]})."
            )

        steered_hidden = hidden_states + (self.strength * vec)

        if rest is not None:
            return (steered_hidden, *rest)
        return steered_hidden

    def __enter__(self) -> "SteeringHook":
        self._handle = self.layer_module.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()

    def remove(self) -> None:
        """Remove the forward hook if it is currently registered."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def validate_layer_index(num_layers: int, layer_idx: int) -> int:
    """Validate that the requested layer index is within [0, num_layers - 1]."""
    if num_layers <= 0:
        raise RuntimeError("Model has no decoder layers available.")
    if layer_idx < 0 or layer_idx >= num_layers:
        raise ValueError(
            f"Layer index {layer_idx} is out of range. Valid range: 0 to {num_layers - 1}."
        )
    return layer_idx


def generate_text(
    manager: ModelManager,
    prompt: str,
    max_new_tokens: int = 128,
    steering_vector: Optional[torch.Tensor] = None,
    layer_idx: Optional[int] = None,
    strength: float = 0.0,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: Optional[int] = None,
    do_sample: bool = False,
) -> GenerationResult:
    """Generate text from the model, optionally applying an activation steering hook."""
    manager.ensure_loaded()
    assert manager.model is not None and manager.tokenizer is not None

    use_steering = steering_vector is not None and strength != 0.0 and layer_idx is not None

    formatted = manager.format_prompt(prompt)
    inputs = manager.tokenizer(formatted, return_tensors="pt")
    inputs = {k: v.to(manager.device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[-1])

    start_time = time.perf_counter()

    with manager.lock:
        if seed is not None:
            torch.manual_seed(seed)

        layers = manager.get_decoder_layers()
        hook: Optional[SteeringHook] = None

        if use_steering:
            assert layer_idx is not None and steering_vector is not None
            validate_layer_index(len(layers), layer_idx)
            hook = SteeringHook(
                layer_module=layers[layer_idx],
                steering_vector=steering_vector,
                strength=strength,
            )

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": manager.tokenizer.pad_token_id,
            "eos_token_id": manager.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with torch.no_grad():
            if hook is not None:
                with hook:
                    output_ids = manager.model.generate(**inputs, **gen_kwargs)
            else:
                output_ids = manager.model.generate(**inputs, **gen_kwargs)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    generated_ids = output_ids[0][prompt_len:]
    decoded_text = manager.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return GenerationResult(
        text=decoded_text,
        prompt_tokens=prompt_len,
        generated_tokens=int(generated_ids.shape[-1]),
        latency_ms=round(elapsed_ms, 2),
        steered=use_steering,
        layer_idx=layer_idx if use_steering else None,
        strength=float(strength) if use_steering else 0.0,
    )
