"""Pydantic schemas for the SVD Neural Network Compression API."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class ExperimentRequest(BaseModel):
    method: Literal["truncated", "randomized"] = Field(
        default="truncated",
        description="SVD decomposition algorithm to execute.",
    )
    target_rank: int = Field(
        default=20,
        ge=1,
        le=128,
        description="Target rank k retained for each selected layer.",
    )
    selected_layers: List[Literal["conv2", "fc1"]] = Field(
        default_factory=lambda: ["conv2", "fc1"],
        min_length=1,
        description="Layers to compress using SVD.",
    )
    oversampling: int = Field(
        default=10,
        ge=0,
        le=64,
        description="Randomized SVD oversampling parameter p.",
    )
    power_iterations: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Randomized SVD power iteration count q.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=999999,
        description="Random seed for reproducible Gaussian sketching.",
    )
    timing_repeats: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Median decomposition timing repeats per layer.",
    )


class LayerResultDTO(BaseModel):
    layer_name: str
    matrix_shape: List[int]
    target_rank: int
    original_params: int
    compressed_params: int
    compression_ratio: float
    frobenius_error: float
    relative_error: float
    decomposition_time_s: float


class ExperimentResponse(BaseModel):
    method: str
    method_key: str
    target_rank: int
    selected_layers: List[str]
    oversampling: Optional[int] = None
    power_iterations: Optional[int] = None
    seed: int
    original_total_params: int
    compressed_total_params: int
    selected_orig_params: int
    selected_comp_params: int
    compression_ratio: float
    selected_compression_ratio: float
    parameter_reduction_pct: float
    frobenius_error: float
    relative_error: float
    baseline_accuracy_pct: float
    test_accuracy_pct: float
    accuracy_drop_pct: float
    test_loss: float
    decomposition_time_s: float
    inference_time_s: float
    device: str
    layer_results: List[LayerResultDTO]


class CustomDigitRequest(BaseModel):
    image_base64: str = Field(
        ...,
        description="Data URL or raw base64 PNG/JPG from drawing canvas or file upload.",
    )
    rank: int = Field(default=20, ge=1, le=64, description="Target rank k for SVD models.")
    oversampling: int = Field(default=10, ge=0, le=32)
    power_iterations: int = Field(default=2, ge=0, le=10)
    seed: int = Field(default=42, ge=0, le=999999)
