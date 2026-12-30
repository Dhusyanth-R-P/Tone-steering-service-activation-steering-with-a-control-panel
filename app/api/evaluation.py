"""Tone evaluation API routes."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.evaluator import compare_outputs
from app.database.models import list_evaluation_results, save_evaluation_result
from app.schemas.request_models import EvaluateRequest

router = APIRouter(prefix="/api/evaluate", tags=["Evaluation"])


@router.post("")
def evaluate_outputs_endpoint(req: EvaluateRequest) -> dict:
    """Evaluate normal vs. steered outputs against the target tone."""
    comparison = compare_outputs(
        normal_text=req.normal_output,
        steered_text=req.steered_output,
        target_tone=req.target_tone,
    )
    saved_record = None
    if req.save:
        saved_record = save_evaluation_result(
            {
                "prompt": req.prompt,
                "vector_id": req.vector_id,
                "layer_idx": req.layer_idx,
                "strength": req.strength,
                "normal_output": req.normal_output,
                "steered_output": req.steered_output,
                **comparison,
            }
        )
    return {
        "evaluation": comparison,
        "saved_id": saved_record["id"] if saved_record else None,
    }


@router.get("/results")
def get_evaluation_results(limit: int = 50) -> dict:
    """Return stored evaluation results."""
    results = list_evaluation_results(limit=max(1, min(limit, 200)))
    return {"count": len(results), "results": results}
