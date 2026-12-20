"""Randomized Singular Value Decomposition (Randomized SVD).

Implements the randomized range-finding algorithm of:
    Halko, Martinsson, and Tropp (2011),
    "Finding Structure with Randomness: Probabilistic Algorithms for
     Constructing Approximate Matrix Decompositions", SIAM Review 53(2).

Algorithm for a matrix W in R^{m x n}, target rank k, oversampling p,
and number of power (subspace) iterations q:
    1. Choose sketch dimension l = min(k + p, min(m, n)).
    2. Draw a random Gaussian test matrix Omega in R^{n x l}.
    3. Sketch the range of W:           Y = W @ Omega          (shape: m x l).
    4. Orthonormalize via reduced QR:   Q, _ = qr(Y)           (shape: m x l).
    5. (Optional) Power iterations (q times) with QR re-orthonormalization:
           Z, _ = qr(W^T @ Q)
           Q, _ = qr(W @ Z)
       This sharpens the alignment of Q with the top singular subspace when
       singular values decay slowly.
    6. Project W onto the subspace:     B_small = Q^T @ W      (shape: l x n).
    7. Compute exact thin SVD of B_small:
           U_hat, S_full, Vt_full = svd(B_small)
    8. Lift left singular vectors:      U_full = Q @ U_hat     (shape: m x l).
    9. Truncate to target rank k:
           A = U_full[:, :k] * S_full[:k]   (shape: m x k)
           B = Vt_full[:k, :]               (shape: k x n)
           W_k = A @ B
"""

import time
import numpy as np

from truncated_svd import SVDResult


def randomized_svd(
    W: np.ndarray,
    k: int,
    oversampling: int = 10,
    power_iterations: int = 2,
    seed: int = 42,
    compute_in_float64: bool = True,
) -> SVDResult:
    """Compute a rank-k approximation of W using Randomized SVD.

    Args:
        W: Input 2D matrix of shape (m, n).
        k: Target rank, must satisfy 1 <= k <= min(m, n).
        oversampling: Extra random sketch columns p >= 0. Larger p reduces
            approximation error at the cost of a slightly wider QR and SVD.
        power_iterations: Number of subspace iterations q >= 0. Improves
            accuracy for matrices with slowly decaying singular values.
        seed: Random seed for generating the Gaussian test matrix Omega.
        compute_in_float64: Perform linear algebra in double precision.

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
    if oversampling < 0:
        raise ValueError(f"oversampling must be >= 0, got {oversampling}.")
    if power_iterations < 0:
        raise ValueError(f"power_iterations must be >= 0, got {power_iterations}.")

    W_work = np.asarray(W, dtype=np.float64 if compute_in_float64 else W.dtype)

    # Sketch dimension l = min(k + p, min(m, n))
    sketch_dim = min(k + oversampling, max_rank)

    rng = np.random.default_rng(seed)

    # Time ONLY the randomized range finding, SVD of small matrix, and factors
    start_time = time.perf_counter()

    # Step 1: Generate random Gaussian test matrix Omega (n x l)
    Omega = rng.standard_normal((n, sketch_dim), dtype=W_work.dtype)

    # Step 2: Project W into the lower-dimensional random subspace Y = W @ Omega
    Y = W_work @ Omega

    # Step 3: Orthonormalize columns of Y using reduced QR decomposition
    Q, _ = np.linalg.qr(Y, mode="reduced")

    # Step 4: Power (subspace) iterations to capture dominant singular subspace
    # Re-orthonormalizing after each multiplication prevents floating-point drift
    for _ in range(power_iterations):
        Z, _ = np.linalg.qr(W_work.T @ Q, mode="reduced")
        Q, _ = np.linalg.qr(W_work @ Z, mode="reduced")

    # Step 5: Form smaller matrix B_small = Q^T @ W (shape: l x n)
    B_small = Q.T @ W_work

    # Step 6: Compute exact SVD of the smaller matrix B_small
    U_hat, S_full, Vt_full = np.linalg.svd(B_small, full_matrices=False)

    # Step 7: Project left singular vectors back to R^m
    U_full = Q @ U_hat

    # Step 8: Truncate to target rank k and form factor matrices A and B
    U_k = U_full[:, :k]       # shape: (m, k)
    S_k = S_full[:k]          # shape: (k,)
    Vt_k = Vt_full[:k, :]     # shape: (k, n)

    A = U_k * S_k             # shape: (m, k)
    B = Vt_k                  # shape: (k, n)

    decomposition_time = time.perf_counter() - start_time

    # Step 9: Reconstruct approximated weight matrix W_k = A @ B
    W_k = A @ B

    # Step 10: Measure Frobenius reconstruction error E = ||W - W_k||_F
    fro_error = float(np.linalg.norm(W_work - W_k, ord="fro"))
    orig_norm = float(np.linalg.norm(W_work, ord="fro"))
    rel_error = fro_error / orig_norm if orig_norm > 0.0 else 0.0

    original_params = m * n
    compressed_params = k * (m + n)

    return SVDResult(
        method="Randomized SVD",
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
