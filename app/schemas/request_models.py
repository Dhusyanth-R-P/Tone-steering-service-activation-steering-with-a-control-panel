"""Pydantic request and response schemas for the Tone Steering Service API."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class SteeringBuildRequest(BaseModel):
    """Request payload for building a steering vector from paired examples."""

    name: str = Field(..., min_length=1, max_length=100)
    target_tone: str = Field(..., min_length=1, max_length=50)
    contrast_tone: str = Field(..., min_length=1, max_length=50)
    target_examples: list[str] = Field(..., min_length=1)
    contrast_examples: list[str] = Field(..., min_length=1)
    layer_idx: int = Field(default=8, ge=0)
    normalize: bool = Field(default=True)


class SteeringApplyRequest(BaseModel):
    """Request payload for applying an existing steering vector during generation."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    vector_id: str = Field(..., min_length=1)
    strength: float = Field(default=1.5, ge=-10.0, le=10.0)
    layer_idx: Optional[int] = Field(default=None, ge=0)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    seed: Optional[int] = Field(default=None, ge=0)
    do_sample: bool = Field(default=False)


class GenerateRequest(BaseModel):
    """Request payload for normal + steered text generation."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    tone: Optional[str] = Field(default=None, max_length=50)
    vector_id: Optional[str] = Field(default=None)
    preset_id: Optional[int] = Field(default=None, ge=1)
    preset_name: Optional[str] = Field(default=None, max_length=80)
    strength: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    layer_idx: Optional[int] = Field(default=None, ge=0)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    steering_enabled: bool = Field(default=True)
    compare_normal: bool = Field(default=True)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    seed: Optional[int] = Field(default=None, ge=0)
    do_sample: bool = Field(default=False)


class LayerSweepRequest(BaseModel):
    """Request payload for running a layer sweep across multiple decoder layers."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    target_tone: str = Field(..., min_length=1, max_length=50)
    contrast_tone: str = Field(..., min_length=1, max_length=50)
    target_examples: list[str] = Field(..., min_length=1)
    contrast_examples: list[str] = Field(..., min_length=1)
    layers: list[int] = Field(..., min_length=1)
    strength: float = Field(default=1.5, ge=-10.0, le=10.0)
    max_new_tokens: int = Field(default=64, ge=8, le=256)
    normalize: bool = Field(default=True)


class PresetCreateRequest(BaseModel):
    """Request payload for creating a reusable tone preset."""

    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    target_tone: str = Field(..., min_length=1, max_length=50)
    contrast_tone: str = Field(default="", max_length=50)
    vector_id: str = Field(default="")
    layer_idx: int = Field(default=8, ge=0)
    strength: float = Field(default=1.5, ge=-10.0, le=10.0)
    max_new_tokens: int = Field(default=128, ge=8, le=512)
    measured: bool = Field(default=False)
    measurement_notes: str = Field(default="", max_length=1000)


class PresetUpdateRequest(BaseModel):
    """Request payload for updating an existing tone preset."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    description: Optional[str] = Field(default=None, max_length=300)
    target_tone: Optional[str] = Field(default=None, min_length=1, max_length=50)
    contrast_tone: Optional[str] = Field(default=None, max_length=50)
    vector_id: Optional[str] = Field(default=None)
    layer_idx: Optional[int] = Field(default=None, ge=0)
    strength: Optional[float] = Field(default=None, ge=-10.0, le=10.0)
    max_new_tokens: Optional[int] = Field(default=None, ge=8, le=512)
    measured: Optional[bool] = Field(default=None)
    measurement_notes: Optional[str] = Field(default=None, max_length=1000)


class EvaluateRequest(BaseModel):
    """Request payload for evaluating normal vs. steered outputs."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    target_tone: str = Field(..., min_length=1, max_length=50)
    normal_output: str = Field(..., min_length=1)
    steered_output: str = Field(..., min_length=1)
    vector_id: str = Field(default="")
    layer_idx: Optional[int] = Field(default=None, ge=0)
    strength: float = Field(default=0.0)
    save: bool = Field(default=True)


class TaskAccuracyRequest(BaseModel):
    """Request payload for comparing generated output with a reference answer."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    reference_answer: str = Field(..., min_length=1, max_length=10000)
    generated_output: str = Field(..., min_length=1, max_length=10000)
    save: bool = Field(default=True)
