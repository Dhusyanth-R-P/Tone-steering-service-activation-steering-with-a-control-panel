"""Tone evaluation API routes."""

from __future__ import annotations

from fastapi import APIRouter

from app.core.evaluator import compare_outputs, evaluate_task_accuracy
from app.database.models import (
    list_evaluation_results,
    list_task_accuracy_results,
    save_evaluation_result,
    save_task_accuracy_result,
)
from app.schemas.request_models import EvaluateRequest, TaskAccuracyRequest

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


@router.post("/task")
def evaluate_task_accuracy_endpoint(req: TaskAccuracyRequest) -> dict:
    """Compare generated output with a reference answer using a transparent heuristic."""
    result = evaluate_task_accuracy(req.reference_answer, req.generated_output)
    saved_record = None
    if req.save:
        saved_record = save_task_accuracy_result(
            {
                "prompt": req.prompt,
                "reference_answer": req.reference_answer,
                "generated_output": req.generated_output,
                **result,
            }
        )
    return {
        "evaluation": result,
        "saved_id": saved_record["id"] if saved_record else None,
    }


@router.get("/task/results")
def get_task_accuracy_results(limit: int = 50) -> dict:
    """Return stored task-accuracy heuristic results."""
    results = list_task_accuracy_results(limit=max(1, min(limit, 200)))
    return {"count": len(results), "results": results}
