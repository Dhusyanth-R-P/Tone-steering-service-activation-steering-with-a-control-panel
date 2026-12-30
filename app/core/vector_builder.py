"""Paired prompt steering vector builder and local file store.

Extracts hidden-state activations for Target Tone vs. Contrast Tone examples
and computes:
    Steering Vector = Mean(Target Activations) - Mean(Contrast Activations)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from app.config import settings
from app.core.model_loader import ModelManager
from app.core.steering_engine import validate_layer_index


def extract_last_token_activation(
    manager: ModelManager,
    text: str,
    layer_idx: int,
) -> torch.Tensor:
    """Run a single text through the model and capture the last token activation at layer_idx."""
    assert manager.model is not None and manager.tokenizer is not None

    formatted = manager.format_prompt(text)
    inputs = manager.tokenizer(formatted, return_tensors="pt")
    inputs = {k: v.to(manager.device) for k, v in inputs.items()}

    captured: list[torch.Tensor] = []

    def capture_hook(module: torch.nn.Module, mod_in: Any, mod_out: Any) -> None:
        hidden = mod_out[0] if isinstance(mod_out, tuple) else mod_out
        # Last token hidden state: shape [hidden_size]
        captured.append(hidden[0, -1, :].detach().cpu().to(torch.float32))

    layers = manager.get_decoder_layers()
    validate_layer_index(len(layers), layer_idx)
    handle = layers[layer_idx].register_forward_hook(capture_hook)
    try:
        with torch.no_grad():
            manager.model(**inputs)
    finally:
        handle.remove()

    if not captured:
        raise RuntimeError(f"Failed to capture activation at layer {layer_idx}.")
    return captured[0]


def compute_steering_vector_from_activations(
    target_activations: list[torch.Tensor],
    contrast_activations: list[torch.Tensor],
    normalize: bool = False,
) -> torch.Tensor:
    """Compute Mean(target) - Mean(contrast), optionally L2-normalizing the vector."""
    if not target_activations or not contrast_activations:
        raise ValueError("Both target_activations and contrast_activations must be non-empty.")

    target_mean = torch.stack(target_activations, dim=0).mean(dim=0)
    contrast_mean = torch.stack(contrast_activations, dim=0).mean(dim=0)
    vector = target_mean - contrast_mean

    if normalize:
        norm = torch.norm(vector, p=2)
        if norm > 0:
            vector = vector / norm

    return vector


def build_and_save_vector(
    manager: ModelManager,
    name: str,
    target_tone: str,
    contrast_tone: str,
    target_examples: list[str],
    contrast_examples: list[str],
    layer_idx: int,
    normalize: bool = False,
    vectors_dir: Path = settings.vectors_dir,
) -> dict[str, Any]:
    """Extract activations for paired examples, compute the steering vector, and save it."""
    if not target_examples or not contrast_examples:
        raise ValueError("Target examples and contrast examples cannot be empty.")

    manager.ensure_loaded()

    with manager.lock:
        num_layers = manager.get_num_layers()
        validate_layer_index(num_layers, layer_idx)

        target_acts = [
            extract_last_token_activation(manager, ex, layer_idx) for ex in target_examples
        ]
        contrast_acts = [
            extract_last_token_activation(manager, ex, layer_idx) for ex in contrast_examples
        ]

    vector = compute_steering_vector_from_activations(
        target_acts, contrast_acts, normalize=normalize
    )

    vector_id = f"{target_tone.lower().replace(' ', '_')}_l{layer_idx}_{uuid.uuid4().hex[:8]}"
    vectors_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = vectors_dir / f"{vector_id}.pt"
    meta_path = vectors_dir / f"{vector_id}.json"

    torch.save(vector, tensor_path)

    metadata: dict[str, Any] = {
        "vector_id": vector_id,
        "name": name,
        "target_tone": target_tone,
        "contrast_tone": contrast_tone,
        "model_name": manager.model_name,
        "layer_idx": layer_idx,
        "hidden_size": int(vector.shape[0]),
        "norm": round(float(torch.norm(vector, p=2).item()), 4),
        "normalized": normalize,
        "num_target_examples": len(target_examples),
        "num_contrast_examples": len(contrast_examples),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tensor_file": tensor_path.name,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_vector(vector_id: str, vectors_dir: Path = settings.vectors_dir) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load a steering vector tensor and its metadata by vector_id."""
    meta_path = vectors_dir / f"{vector_id}.json"
    tensor_path = vectors_dir / f"{vector_id}.pt"
    if not meta_path.exists() or not tensor_path.exists():
        raise FileNotFoundError(f"Steering vector '{vector_id}' not found.")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    tensor = torch.load(tensor_path, map_location="cpu", weights_only=True)
    return tensor, metadata


def list_vectors(vectors_dir: Path = settings.vectors_dir) -> list[dict[str, Any]]:
    """List all saved steering vectors sorted newest first."""
    if not vectors_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for meta_file in vectors_dir.glob("*.json"):
        try:
            items.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except Exception:
            continue
    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return items


def delete_vector(vector_id: str, vectors_dir: Path = settings.vectors_dir) -> bool:
    """Delete a saved steering vector and its metadata."""
    meta_path = vectors_dir / f"{vector_id}.json"
    tensor_path = vectors_dir / f"{vector_id}.pt"
    deleted = False
    if meta_path.exists():
        meta_path.unlink()
        deleted = True
    if tensor_path.exists():
        tensor_path.unlink()
        deleted = True
    return deleted
