"""Exact Truncated Singular Value Decomposition (Truncated SVD).

Mathematical formulation for a matrix W in R^{m x n}:
    Full/thin SVD:      W = U * Sigma * V^T
    Rank-k truncation:  W_k = U_k * Sigma_k * V_k^T
    Factorized form:    A = U_k * Sigma_k   (shape: m x k)
                        B = V_k^T           (shape: k x n)
                        W_k = A @ B
    Frobenius error:    E = ||W - W_k||_F
                          = sqrt(sum_{i=k+1}^{r} sigma_i^2)  (Eckart-Young-Mirsky)
    Parameter count:    original   = m * n
                        compressed = k * (m + n)
"""

from dataclasses import dataclass
import time
import numpy as np


@dataclass
class SVDResult:
    """Container for low-rank SVD factorization results and diagnostics."""

    method: str
    target_rank: int
    matrix_shape: tuple
    A: np.ndarray
    B: np.ndarray
    W_reconstructed: np.ndarray
    singular_values: np.ndarray
    frobenius_error: float
    relative_error: float
    original_params: int
    compressed_params: int
    decomposition_time: float


def truncated_svd(
    W: np.ndarray,
    k: int,
    compute_in_float64: bool = True,
) -> SVDResult:
    """Compute the exact rank-k Truncated SVD of a 2D matrix W.

    Args:
        W: Input 2D matrix of shape (m, n).
        k: Target rank, must satisfy 1 <= k <= min(m, n).
        compute_in_float64: Perform linear algebra in double precision for
            numerical accuracy, matching standard scientific computing practice.

    Returns:
        SVDResult containing factors A, B, reconstruction W_k, errors,
        parameter counts, and wall-clock decomposition time (seconds).
    """
    if W.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {W.shape}.")

    m, n = W.shape
    max_rank = min(m, n)
    if not (1 <= k <= max_rank):
        raise ValueError(
            f"Target rank k={k} is invalid for matrix shape {W.shape}; "
            f"must satisfy 1 <= k <= {max_rank}."
        )

    W_work = np.asarray(W, dtype=np.float64 if compute_in_float64 else W.dtype)

    # Time ONLY the mathematical decomposition and factor construction
    start_time = time.perf_counter()

    # Thin SVD: U is (m, r), S is (r,), Vt is (r, n) where r = min(m, n)
    U, S, Vt = np.linalg.svd(W_work, full_matrices=False)

    # Step 1: Retain only the leading k singular values and singular vectors
    U_k = U[:, :k]       # shape: (m, k)
    S_k = S[:k]          # shape: (k,)
    Vt_k = Vt[:k, :]     # shape: (k, n)

    # Step 2: Form the two smaller factor matrices A = U_k @ diag(S_k), B = V_k^T
    # Broadcasting U_k * S_k avoids explicitly allocating a k x k diagonal matrix
    A = U_k * S_k        # shape: (m, k)
    B = Vt_k             # shape: (k, n)

    decomposition_time = time.perf_counter() - start_time

    # Step 3: Reconstruct rank-k approximation W_k = A @ B
    W_k = A @ B

    # Step 4: Measure reconstruction error using the Frobenius norm
    fro_error = float(np.linalg.norm(W_work - W_k, ord="fro"))
    orig_norm = float(np.linalg.norm(W_work, ord="fro"))
    rel_error = fro_error / orig_norm if orig_norm > 0.0 else 0.0

    # Parameter counts for the weight matrix alone
    original_params = m * n
    compressed_params = k * (m + n)

    return SVDResult(
        method="Truncated SVD",
        target_rank=k,
        matrix_shape=(m, n),
        A=A,
        B=B,
        W_reconstructed=W_k,
        singular_values=S_k,
        frobenius_error=fro_error,
        relative_error=rel_error,
        original_params=original_params,
        compressed_params=compressed_params,
        decomposition_time=decomposition_time,
    )
