"""Layer reshaping, SVD factorization, and low-rank CNN compression.

How convolutional and linear weight tensors are mapped to 2D matrices:

1. Fully connected layer (nn.Linear):
   - Weight tensor shape: (out_features, in_features) — already a 2D matrix W.
   - Rank-k factorization: W_k = A @ B where
       A has shape (out_features, k)
       B has shape (k, in_features)
   - Factorized PyTorch replacement (mathematically identical to W_k = A @ B):
       nn.Sequential(
           nn.Linear(in_features, k, bias=False),  # weight = B
           nn.Linear(k, out_features, bias=True),  # weight = A, bias = orig bias
       )

2. Convolutional layer (nn.Conv2d):
   - Weight tensor shape: (C_out, C_in, kH, kW).
   - Flattened row-major (C-order) into 2D matrix W of shape (C_out, C_in * kH * kW):
     each row holds all kernel weights for one output filter.
   - Inverse reshape maps W_k back from (C_out, C_in * kH * kW) -> (C_out, C_in, kH, kW).
   - Rank-k factorization: W_k = A @ B where
       A has shape (C_out, k)
       B has shape (k, C_in * kH * kW)
   - Factorized PyTorch replacement (mathematically identical to using W_k = A @ B):
       B_reshaped = B.reshape(k, C_in, kH, kW)
       A_reshaped = A.reshape(C_out, k, 1, 1)
       nn.Sequential(
           nn.Conv2d(C_in, k, (kH, kW), stride, padding, dilation, bias=False),
           nn.Conv2d(k, C_out, kernel_size=1, stride=1, padding=0, bias=True),
       )
     This genuinely reduces the number of stored parameters in the PyTorch model
     while producing the exact same mathematical output as the reconstructed W_k.
"""

import copy
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

import config
from model import count_parameters
from randomized_svd import randomized_svd
from truncated_svd import SVDResult, truncated_svd


@dataclass
class CompressedModelRecord:
    """Metadata produced when compressing a copy of the baseline CNN."""

    method: str
    target_rank: int
    model: nn.Module
    original_total_params: int
    compressed_total_params: int
    selected_orig_params: int
    selected_comp_params: int
    total_frobenius_error: float
    total_relative_error: float
    total_decomposition_time: float
    layer_results: Dict[str, SVDResult] = field(default_factory=dict)


def weight_tensor_to_matrix(weight: torch.Tensor) -> np.ndarray:
    """Reshape a Linear (2D) or Conv2d (4D) weight tensor into a 2D NumPy matrix."""
    arr = weight.detach().cpu().numpy()
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim == 4:
        # (C_out, C_in, kH, kW) -> (C_out, C_in * kH * kW) in C (row-major) order
        c_out = arr.shape[0]
        return arr.reshape(c_out, -1).copy()
    raise ValueError(f"Unsupported weight tensor rank {arr.ndim} for shape {arr.shape}.")


def matrix_to_weight_tensor(
    matrix: np.ndarray,
    original_shape: tuple,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Inverse-reshape a 2D matrix back to the original PyTorch weight shape."""
    if len(original_shape) == 2:
        reshaped = matrix
    elif len(original_shape) == 4:
        c_out, c_in, kh, kw = original_shape
        if matrix.shape != (c_out, c_in * kh * kw):
            raise ValueError(
                f"Cannot inverse-reshape matrix {matrix.shape} to {original_shape}."
            )
        reshaped = matrix.reshape(c_out, c_in, kh, kw)
    else:
        raise ValueError(f"Unsupported target shape {original_shape}.")

    return torch.tensor(reshaped, dtype=dtype, device=device)


def _run_svd_method(
    W: np.ndarray,
    method: str,
    rank: int,
    seed: int,
    oversampling: int,
    power_iterations: int,
) -> SVDResult:
    """Dispatch matrix decomposition to Truncated or Randomized SVD."""
    if method == "truncated":
        return truncated_svd(W, k=rank)
    if method == "randomized":
        return randomized_svd(
            W,
            k=rank,
            oversampling=oversampling,
            power_iterations=power_iterations,
            seed=seed,
        )
    raise ValueError(f"Unknown SVD method '{method}'. Use 'truncated' or 'randomized'.")


def _build_factorized_linear(
    layer: nn.Linear,
    A: np.ndarray,
    B: np.ndarray,
    device: torch.device,
) -> nn.Sequential:
    """Create a 2-layer factorized nn.Linear equivalent to W_k = A @ B."""
    rank = A.shape[1]
    dtype = layer.weight.dtype
    has_bias = layer.bias is not None

    first = nn.Linear(layer.in_features, rank, bias=False).to(device=device, dtype=dtype)
    second = nn.Linear(rank, layer.out_features, bias=has_bias).to(
        device=device, dtype=dtype
    )

    with torch.no_grad():
        first.weight.copy_(torch.tensor(B, dtype=dtype, device=device))
        second.weight.copy_(torch.tensor(A, dtype=dtype, device=device))
        if has_bias:
            second.bias.copy_(layer.bias.detach().to(device=device, dtype=dtype))

    return nn.Sequential(first, second)


def _build_factorized_conv2d(
    layer: nn.Conv2d,
    A: np.ndarray,
    B: np.ndarray,
    device: torch.device,
) -> nn.Sequential:
    """Create a 2-layer factorized nn.Conv2d equivalent to W_k = A @ B."""
    if layer.groups != 1:
        raise ValueError("Grouped convolutions are not supported by this factorization.")

    rank = A.shape[1]
    c_out, c_in, kh, kw = layer.weight.shape
    dtype = layer.weight.dtype
    has_bias = layer.bias is not None

    # Spatial convolution using B reshaped to (k, C_in, kH, kW)
    conv_spatial = nn.Conv2d(
        in_channels=c_in,
        out_channels=rank,
        kernel_size=(kh, kw),
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        bias=False,
    ).to(device=device, dtype=dtype)

    # Pointwise 1x1 convolution mixing channels using A reshaped to (C_out, k, 1, 1)
    conv_pointwise = nn.Conv2d(
        in_channels=rank,
        out_channels=c_out,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=has_bias,
    ).to(device=device, dtype=dtype)

    with torch.no_grad():
        B_tensor = torch.tensor(
            B.reshape(rank, c_in, kh, kw), dtype=dtype, device=device
        )
        A_tensor = torch.tensor(
            A.reshape(c_out, rank, 1, 1), dtype=dtype, device=device
        )
        conv_spatial.weight.copy_(B_tensor)
        conv_pointwise.weight.copy_(A_tensor)
        if has_bias:
            conv_pointwise.bias.copy_(layer.bias.detach().to(device=device, dtype=dtype))

    return nn.Sequential(conv_spatial, conv_pointwise)


def compress_model(
    baseline_model: nn.Module,
    method: str,
    target_rank: int,
    selected_layers: List[str] = config.SELECTED_LAYERS,
    oversampling: int = config.RSVD_OVERSAMPLING,
    power_iterations: int = config.RSVD_POWER_ITERATIONS,
    seed: int = config.RSVD_SEED,
    device: torch.device = config.DEVICE,
    decomposition_repeats: int = config.DECOMPOSITION_REPEATS,
) -> CompressedModelRecord:
    """Create a separate compressed copy of the baseline CNN using SVD.

    The original baseline model is never mutated.

    Args:
        baseline_model: Trained baseline CNN.
        method: 'truncated' or 'randomized'.
        target_rank: Target rank k applied identically to each selected layer.
        selected_layers: Names of direct child layers (Conv2d/Linear) to compress.
        oversampling: Oversampling parameter p for Randomized SVD.
        power_iterations: Power iterations q for Randomized SVD.
        seed: Random seed for Randomized SVD.
        device: Torch device for the resulting compressed model.
        decomposition_repeats: Repeat decomposition this many times and average
            wall-clock time to reduce OS jitter in timing comparisons.

    Returns:
        CompressedModelRecord containing the compressed PyTorch model and metrics.
    """
    compressed_model = copy.deepcopy(baseline_model).to(device)
    compressed_model.eval()

    original_total_params = count_parameters(baseline_model)
    selected_orig_params = 0
    selected_comp_params = 0

    sq_error_sum = 0.0
    sq_orig_norm_sum = 0.0
    total_decomp_time = 0.0
    layer_results: Dict[str, SVDResult] = {}

    display_method = "Truncated SVD" if method == "truncated" else "Randomized SVD"

    for layer_idx, layer_name in enumerate(selected_layers):
        if not hasattr(compressed_model, layer_name):
            raise AttributeError(f"Model has no layer named '{layer_name}'.")

        layer = getattr(compressed_model, layer_name)
        if not isinstance(layer, (nn.Conv2d, nn.Linear)):
            raise TypeError(
                f"Layer '{layer_name}' is {type(layer).__name__}; expected Conv2d or Linear."
            )

        # Reshape weight tensor -> 2D matrix W
        W = weight_tensor_to_matrix(layer.weight)
        orig_shape = tuple(layer.weight.shape)

        # Verify reshape/inverse-reshape consistency before compression
        roundtrip = matrix_to_weight_tensor(
            W, orig_shape, dtype=layer.weight.dtype, device=layer.weight.device
        )
        assert torch.allclose(roundtrip, layer.weight.detach()), (
            f"Reshape round-trip mismatch on layer '{layer_name}'."
        )

        # Use a deterministic per-layer seed for Randomized SVD
        layer_seed = seed + layer_idx * 100 + target_rank

        # Average decomposition time over repeats for reliable timing measurements
        repeats = max(1, decomposition_repeats)
        times = []
        svd_res: SVDResult | None = None
        for _ in range(repeats):
            svd_res = _run_svd_method(
                W=W,
                method=method,
                rank=target_rank,
                seed=layer_seed,
                oversampling=oversampling,
                power_iterations=power_iterations,
            )
            times.append(svd_res.decomposition_time)

        assert svd_res is not None
        svd_res.decomposition_time = float(np.median(times))

        # Replace layer with exact factorized low-rank representation (A, B)
        if isinstance(layer, nn.Linear):
            factorized = _build_factorized_linear(layer, svd_res.A, svd_res.B, device)
        else:
            factorized = _build_factorized_conv2d(layer, svd_res.A, svd_res.B, device)

        # Sanity check: factorized layer forward output equals reconstructed W_k output
        with torch.no_grad():
            if isinstance(layer, nn.Linear):
                test_x = torch.randn(2, layer.in_features, device=device, dtype=layer.weight.dtype)
                W_k_t = matrix_to_weight_tensor(svd_res.W_reconstructed, orig_shape, layer.weight.dtype, device)
                out_recon = nn.functional.linear(test_x, W_k_t, layer.bias)
            else:
                test_x = torch.randn(2, layer.in_channels, 14, 14, device=device, dtype=layer.weight.dtype)
                W_k_t = matrix_to_weight_tensor(svd_res.W_reconstructed, orig_shape, layer.weight.dtype, device)
                out_recon = nn.functional.conv2d(
                    test_x, W_k_t, layer.bias,
                    stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
                )
            out_fact = factorized(test_x)
            max_diff = float((out_recon - out_fact).abs().max().item())
            assert max_diff < 1e-4, (
                f"Factorized vs reconstructed output mismatch on '{layer_name}': {max_diff}"
            )

        setattr(compressed_model, layer_name, factorized)

        # Accumulate error norms across layers: ||E_total||_F = sqrt(sum ||E_i||_F^2)
        sq_error_sum += svd_res.frobenius_error ** 2
        layer_fro = float(np.linalg.norm(W.astype(np.float64), ord="fro"))
        sq_orig_norm_sum += layer_fro ** 2
        total_decomp_time += svd_res.decomposition_time

        selected_orig_params += svd_res.original_params
        selected_comp_params += svd_res.compressed_params
        layer_results[layer_name] = svd_res

    compressed_total_params = count_parameters(compressed_model)
    total_fro_error = float(np.sqrt(sq_error_sum))
    total_orig_norm = float(np.sqrt(sq_orig_norm_sum))
    total_rel_error = total_fro_error / total_orig_norm if total_orig_norm > 0 else 0.0

    return CompressedModelRecord(
        method=display_method,
        target_rank=target_rank,
        model=compressed_model,
        original_total_params=original_total_params,
        compressed_total_params=compressed_total_params,
        selected_orig_params=selected_orig_params,
        selected_comp_params=selected_comp_params,
        total_frobenius_error=total_fro_error,
        total_relative_error=total_rel_error,
        total_decomposition_time=total_decomp_time,
        layer_results=layer_results,
    )
