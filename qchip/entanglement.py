"""Entanglement analysis via the singular value decomposition.

Split n qubits into a left block (first `cut` qubits) and a right block.
Reshaping the state vector into a (2**cut) x (2**(n-cut)) matrix and taking its
SVD gives the Schmidt decomposition:

    |psi> = sum_k  s_k |left_k> |right_k>

The singular values s_k are the Schmidt coefficients. One nonzero value means
the halves are independent (a product state); more nonzero values means more
entanglement. The same SVD, truncated to the largest values, is the core step
of matrix-product-state simulators.
"""

import numpy as np


def schmidt_coefficients(state: np.ndarray, cut: int) -> np.ndarray:
    state = np.asarray(state).reshape(-1)
    n = int(round(np.log2(state.size)))
    if 2 ** n != state.size:
        raise ValueError("state length must be a power of 2")
    if not 0 < cut < n:
        raise ValueError(f"cut must be between 1 and {n - 1}")
    matrix = state.reshape(2 ** cut, 2 ** (n - cut))
    return np.linalg.svd(matrix, compute_uv=False)


def entanglement_entropy(state: np.ndarray, cut: int, tol: float = 1e-12) -> float:
    """Von Neumann entanglement entropy across the cut, in bits."""
    s = schmidt_coefficients(state, cut)
    p = s ** 2
    p = p[p > tol]
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())
