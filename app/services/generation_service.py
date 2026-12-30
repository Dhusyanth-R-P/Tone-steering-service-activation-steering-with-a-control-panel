"""Service layer for normal, steered, and streaming text generation."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Iterator, Optional

import torch
from transformers import TextIteratorStreamer

from app.core.model_loader import ModelManager, model_manager
from app.core.steering_engine import SteeringHook, generate_text, validate_layer_index
from app.core.vector_builder import load_vector
from app.database.models import add_history_entry, get_preset
from app.schemas.request_models import GenerateRequest


def _resolve_steering_config(req: GenerateRequest) -> dict[str, Any]:
    """Resolve effective tone, vector_id, layer_idx, strength, and max_new_tokens."""
    from app.database.models import list_presets

    tone = req.tone or ""
    vector_id = req.vector_id
    layer_idx = req.layer_idx
    strength = 1.0 if req.strength is None else req.strength
    max_new_tokens = req.max_new_tokens

    preset = None
    if req.preset_id is not None:
        preset = get_preset(req.preset_id)
        if preset is None:
            available = [f"{p['id']}:{p['name']}" for p in list_presets()]
            raise ValueError(
                f"Unknown preset id={req.preset_id}. Available presets: {available or 'none'}"
            )
    elif req.preset_name:
        all_presets = list_presets()
        preset = next(
            (p for p in all_presets if p["name"].lower() == req.preset_name.strip().lower()),
            None,
        )
        if preset is None:
            available = [p["name"] for p in all_presets]
            raise ValueError(
                f"Unknown preset '{req.preset_name}'. Available presets: {available or 'none'}"
            )

    if preset is not None:
        tone = tone or preset["target_tone"]
        vector_id = vector_id or preset.get("vector_id") or None
        if layer_idx is None:
            layer_idx = preset.get("layer_idx")
        if req.strength is None:
            strength = float(preset.get("strength", 1.0))

    return {
        "tone": tone,
        "vector_id": vector_id,
        "layer_idx": layer_idx,
        "strength": strength,
        "max_new_tokens": max_new_tokens,
    }


def run_comparison_generation(
    req: GenerateRequest,
    manager: ModelManager = model_manager,
) -> dict[str, Any]:
    """Generate normal and/or steered responses and persist to history."""
    cfg = _resolve_steering_config(req)
    steering_vector: Optional[torch.Tensor] = None
    effective_layer: Optional[int] = cfg["layer_idx"]

    if req.steering_enabled and cfg["vector_id"]:
        steering_vector, meta = load_vector(cfg["vector_id"])
        if effective_layer is None:
            effective_layer = int(meta["layer_idx"])
        if not cfg["tone"]:
            cfg["tone"] = meta.get("target_tone", "")

    normal_res = None
    if req.compare_normal:
        normal_res = generate_text(
            manager=manager,
            prompt=req.prompt,
            max_new_tokens=cfg["max_new_tokens"],
            steering_vector=None,
            layer_idx=None,
            strength=0.0,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
            do_sample=req.do_sample,
        )

    steered_res = None
    if req.steering_enabled and steering_vector is not None and effective_layer is not None:
        steered_res = generate_text(
            manager=manager,
            prompt=req.prompt,
            max_new_tokens=cfg["max_new_tokens"],
            steering_vector=steering_vector,
            layer_idx=effective_layer,
            strength=cfg["strength"],
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
            do_sample=req.do_sample,
        )
    elif not req.compare_normal:
        # Steering disabled and compare_normal disabled -> still return a normal generation
        normal_res = generate_text(
            manager=manager,
            prompt=req.prompt,
            max_new_tokens=cfg["max_new_tokens"],
            steering_vector=None,
            layer_idx=None,
            strength=0.0,
            temperature=req.temperature,
            top_p=req.top_p,
            seed=req.seed,
            do_sample=req.do_sample,
        )

    history_row = add_history_entry(
        {
            "prompt": req.prompt,
            "tone": cfg["tone"],
            "vector_id": cfg["vector_id"] or "",
            "layer_idx": effective_layer,
            "strength": cfg["strength"] if steered_res else 0.0,
            "steering_enabled": bool(steered_res),
            "normal_output": normal_res.text if normal_res else "",
            "steered_output": steered_res.text if steered_res else "",
            "normal_latency_ms": normal_res.latency_ms if normal_res else 0.0,
            "steered_latency_ms": steered_res.latency_ms if steered_res else 0.0,
        }
    )

    return {
        "history_id": history_row["id"],
        "prompt": req.prompt,
        "tone": cfg["tone"],
        "vector_id": cfg["vector_id"],
        "layer_idx": effective_layer,
        "strength": cfg["strength"] if steered_res else 0.0,
        "steering_applied": bool(steered_res),
        "normal_output": normal_res.text if normal_res else None,
        "normal_latency_ms": normal_res.latency_ms if normal_res else None,
        "steered_output": steered_res.text if steered_res else None,
        "steered_latency_ms": steered_res.latency_ms if steered_res else None,
    }


def _sse_event(event_type: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def stream_generation_events(
    req: GenerateRequest,
    manager: ModelManager = model_manager,
) -> Iterator[str]:
    """Stream generated tokens via SSE for normal and/or steered generation."""
    cfg = _resolve_steering_config(req)
    steering_vector: Optional[torch.Tensor] = None
    effective_layer: Optional[int] = cfg["layer_idx"]

    if req.steering_enabled and cfg["vector_id"]:
        steering_vector, meta = load_vector(cfg["vector_id"])
        if effective_layer is None:
            effective_layer = int(meta["layer_idx"])
        if not cfg["tone"]:
            cfg["tone"] = meta.get("target_tone", "")

    manager.ensure_loaded()
    assert manager.model is not None and manager.tokenizer is not None

    phases: list[tuple[str, bool]] = []
    if req.compare_normal:
        phases.append(("normal", False))
    if req.steering_enabled and steering_vector is not None and effective_layer is not None:
        phases.append(("steered", True))
    if not phases:
        phases.append(("normal", False))

    outputs: dict[str, str] = {"normal": "", "steered": ""}
    latencies: dict[str, float] = {"normal": 0.0, "steered": 0.0}

    for mode, use_hook in phases:
        yield _sse_event("phase_start", {"mode": mode, "layer_idx": effective_layer if use_hook else None})
        formatted = manager.format_prompt(req.prompt)
        inputs = manager.tokenizer(formatted, return_tensors="pt")
        inputs = {k: v.to(manager.device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(
            manager.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": cfg["max_new_tokens"],
            "pad_token_id": manager.tokenizer.pad_token_id,
            "eos_token_id": manager.tokenizer.eos_token_id,
            "do_sample": req.do_sample,
            "streamer": streamer,
        }
        if req.do_sample and req.temperature > 0:
            gen_kwargs["temperature"] = req.temperature

        error_holder: list[Exception] = []
        start_time = time.perf_counter()

        def _worker() -> None:
            try:
                with manager.lock:
                    hook: Optional[SteeringHook] = None
                    if use_hook and steering_vector is not None and effective_layer is not None:
                        layers = manager.get_decoder_layers()
                        validate_layer_index(len(layers), effective_layer)
                        hook = SteeringHook(
                            layer_module=layers[effective_layer],
                            steering_vector=steering_vector,
                            strength=cfg["strength"],
                        )
                    with torch.no_grad():
                        if hook is not None:
                            with hook:
                                manager.model.generate(**gen_kwargs)  # type: ignore[union-attr]
                        else:
                            manager.model.generate(**gen_kwargs)  # type: ignore[union-attr]
            except Exception as exc:
                error_holder.append(exc)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        collected: list[str] = []
        for token_text in streamer:
            if token_text:
                collected.append(token_text)
                yield _sse_event("token", {"mode": mode, "token": token_text})

        thread.join()
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if error_holder:
            yield _sse_event("error", {"mode": mode, "detail": str(error_holder[0])})
            return

        outputs[mode] = "".join(collected).strip()
        latencies[mode] = elapsed_ms
        yield _sse_event("phase_end", {"mode": mode, "latency_ms": elapsed_ms, "text": outputs[mode]})

    history_row = add_history_entry(
        {
            "prompt": req.prompt,
            "tone": cfg["tone"],
            "vector_id": cfg["vector_id"] or "",
            "layer_idx": effective_layer,
            "strength": cfg["strength"] if outputs["steered"] else 0.0,
            "steering_enabled": bool(outputs["steered"]),
            "normal_output": outputs["normal"],
            "steered_output": outputs["steered"],
            "normal_latency_ms": latencies["normal"],
            "steered_latency_ms": latencies["steered"],
        }
    )

    yield _sse_event(
        "done",
        {
            "history_id": history_row["id"],
            "normal_output": outputs["normal"] or None,
            "steered_output": outputs["steered"] or None,
            "normal_latency_ms": latencies["normal"] or None,
            "steered_latency_ms": latencies["steered"] or None,
        },
    )
