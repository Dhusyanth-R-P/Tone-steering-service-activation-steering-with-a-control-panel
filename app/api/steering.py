"""Steering vector construction, application, listing, and layer sweep routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.layer_sweep import run_layer_sweep
from app.core.model_loader import model_manager
from app.core.steering_engine import generate_text
from app.core.vector_builder import (
    build_and_save_vector,
    delete_vector,
    list_vectors,
    load_vector,
)
from app.database.models import save_vector_record
from app.schemas.request_models import (
    LayerSweepRequest,
    SteeringApplyRequest,
    SteeringBuildRequest,
)

router = APIRouter(prefix="/api/steering", tags=["Steering"])


@router.post("/build")
def build_steering_vector(req: SteeringBuildRequest) -> dict:
    """Build and save a steering vector from paired target/contrast examples."""
    try:
        metadata = build_and_save_vector(
            manager=model_manager,
            name=req.name,
            target_tone=req.target_tone,
            contrast_tone=req.contrast_tone,
            target_examples=req.target_examples,
            contrast_examples=req.contrast_examples,
            layer_idx=req.layer_idx,
            normalize=req.normalize,
        )
        save_vector_record(metadata)
        return {"status": "created", "vector": metadata}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Vector build failed: {exc}") from exc


@router.post("/apply")
def apply_steering_vector(req: SteeringApplyRequest) -> dict:
    """Apply a saved steering vector during text generation."""
    try:
        vector, meta = load_vector(req.vector_id)
        layer_idx = req.layer_idx if req.layer_idx is not None else int(meta["layer_idx"])
        result = generate_text(
            manager=model_manager,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            steering_vector=vector,
            layer_idx=layer_idx,
            strength=req.strength,
            temperature=req.temperature,
            do_sample=req.do_sample,
        )
        return {
            "vector_id": req.vector_id,
            "target_tone": meta.get("target_tone"),
            "layer_idx": result.layer_idx,
            "strength": result.strength,
            "steered": result.steered,
            "output": result.text,
            "prompt_tokens": result.prompt_tokens,
            "generated_tokens": result.generated_tokens,
            "latency_ms": result.latency_ms,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Steering apply failed: {exc}") from exc


@router.get("/vectors")
def get_steering_vectors() -> dict:
    """List all available saved steering vectors."""
    vectors = list_vectors()
    return {"count": len(vectors), "vectors": vectors}


@router.delete("/vectors/{vector_id}")
def remove_steering_vector(vector_id: str) -> dict:
    """Delete a saved steering vector by ID."""
    deleted = delete_vector(vector_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Vector '{vector_id}' not found.")
    return {"status": "deleted", "vector_id": vector_id}


@router.post("/layer-sweep")
def layer_sweep_endpoint(req: LayerSweepRequest) -> dict:
    """Evaluate steering across a list of layers and return a comparison table."""
    try:
        return run_layer_sweep(
            manager=model_manager,
            prompt=req.prompt,
            target_tone=req.target_tone,
            contrast_tone=req.contrast_tone,
            target_examples=req.target_examples,
            contrast_examples=req.contrast_examples,
            layers=req.layers,
            strength=req.strength,
            max_new_tokens=req.max_new_tokens,
            normalize=req.normalize,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Layer sweep failed: {exc}") from exc
