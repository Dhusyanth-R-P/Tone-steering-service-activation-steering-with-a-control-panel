"""Layer sweep evaluation for finding effective steering layers.

Tests a range of decoder layers on a given prompt and paired tone examples,
recording generated outputs and tone scores for each layer.
"""

from __future__ import annotations

from typing import Any

import torch

from app.core.evaluator import compare_outputs
from app.core.model_loader import ModelManager
from app.core.steering_engine import generate_text, validate_layer_index
from app.core.vector_builder import (
    compute_steering_vector_from_activations,
    extract_last_token_activation,
)


def run_layer_sweep(
    manager: ModelManager,
    prompt: str,
    target_tone: str,
    contrast_tone: str,
    target_examples: list[str],
    contrast_examples: list[str],
    layers: list[int],
    strength: float = 1.5,
    max_new_tokens: int = 64,
    normalize: bool = True,
) -> dict[str, Any]:
    """Evaluate steering across multiple decoder layers and return comparison data."""
    if not layers:
        raise ValueError("At least one layer must be specified for layer sweep.")
    if not target_examples or not contrast_examples:
        raise ValueError("Target examples and contrast examples cannot be empty.")

    manager.ensure_loaded()
    num_layers = manager.get_num_layers()
    for layer_idx in layers:
        validate_layer_index(num_layers, layer_idx)

    # 1. Generate normal baseline once for fair comparison
    baseline = generate_text(
        manager=manager,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        steering_vector=None,
        layer_idx=None,
        strength=0.0,
    )

    results: list[dict[str, Any]] = []

    for layer_idx in layers:
        # 2. Extract activations for this layer
        with manager.lock:
            target_acts = [
                extract_last_token_activation(manager, ex, layer_idx)
                for ex in target_examples
            ]
            contrast_acts = [
                extract_last_token_activation(manager, ex, layer_idx)
                for ex in contrast_examples
            ]

        vector = compute_steering_vector_from_activations(
            target_acts, contrast_acts, normalize=normalize
        )
        vec_norm = round(float(torch.norm(vector, p=2).item()), 4)

        # 3. Generate steered output at this layer
        steered = generate_text(
            manager=manager,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            steering_vector=vector,
            layer_idx=layer_idx,
            strength=strength,
        )

        # 4. Evaluate tone change
        comparison = compare_outputs(baseline.text, steered.text, target_tone)

        results.append(
            {
                "layer_idx": layer_idx,
                "vector_norm": vec_norm,
                "steered_output": steered.text,
                "normal_score": comparison["normal_score"],
                "steered_score": comparison["steered_score"],
                "score_delta": comparison["score_delta"],
                "improved": comparison["improved"],
                "latency_ms": steered.latency_ms,
                "generated_tokens": steered.generated_tokens,
            }
        )

    best_entry = max(results, key=lambda r: (r["score_delta"], r["steered_score"]))

    return {
        "prompt": prompt,
        "target_tone": target_tone,
        "contrast_tone": contrast_tone,
        "strength": strength,
        "normalize": normalize,
        "normal_output": baseline.text,
        "normal_score": results[0]["normal_score"] if results else 0.0,
        "normal_latency_ms": baseline.latency_ms,
        "recommended_layer": best_entry["layer_idx"],
        "recommended_note": (
            f"Layer {best_entry['layer_idx']} achieved the highest heuristic delta "
            f"({best_entry['score_delta']:+.4f}) in this sweep. Inspect outputs manually "
            "to confirm fluency."
        ),
        "results": results,
    }
