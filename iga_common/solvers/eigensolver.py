"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from numpy.typing import NDArray
from scipy import linalg
from scipy.sparse import spmatrix
from scipy.sparse.linalg import lobpcg as scipy_lobpcg

FloatArray = NDArray[np.float64]

Preconditioner = Callable[[FloatArray], FloatArray] | None

@dataclass(frozen=True)
class LobpcgResult:
    """Store the generalized LOBPCG eigensolver result."""

    eigenvalues: FloatArray
    eigenvectors: FloatArray
    iterations: int
    converged: bool
    initial_residual: float
    final_residual: float
    residuals: FloatArray
    residual_history: FloatArray
    eigenvalue_history: FloatArray
    elapsed_seconds: float

def orthonormalize_orbitals(orbitals: FloatArray, mass: spmatrix, free_dofs: NDArray[np.int64]) -> FloatArray:
    """Enforce homogeneous boundary values and mass orthonormality."""

    result = np.zeros_like(orbitals)
    free_block = np.asarray(orbitals[free_dofs], dtype=np.float64)
    result[free_dofs] = _m_orthonormal_basis(free_block, mass[free_dofs][:, free_dofs])
    return result

def _rayleigh_quotients(operator: spmatrix, mass: spmatrix, vectors: FloatArray) -> FloatArray:
    numerator = np.sum(vectors * (operator @ vectors), axis=0)
    denominator = np.sum(vectors * (mass @ vectors), axis=0)
    return np.real(numerator / denominator)

def _m_orthonormal_basis(vectors: FloatArray, mass: spmatrix) -> FloatArray:
    gram = vectors.T @ (mass @ vectors)
    gram = 0.5 * (gram + gram.T)
    lower = linalg.cholesky(gram, lower=True, check_finite=False)
    upper = lower.T
    return linalg.solve_triangular(upper, vectors.T, trans="T", check_finite=False).T

def deterministic_initial_block(row_count: int, column_count: int) -> FloatArray:
    """Construct the deterministic full-rank occupied block."""

    indices = np.arange(1, row_count + 1, dtype=np.float64)[:, None]
    columns = np.arange(1, column_count + 1, dtype=np.float64)[None, :]
    return np.sin(indices * (0.071 * columns + 0.013))

def generalized_lobpcg(
    operator: spmatrix,
    mass: spmatrix,
    initial_block: FloatArray,
    eigenpair_count: int,
    preconditioner: Preconditioner,
    tolerance: float,
    maximum_iterations: int,
) -> LobpcgResult:
    """Solve the occupied generalized eigenproblem with SciPy LOBPCG."""

    start = perf_counter()
    vectors = _m_orthonormal_basis(initial_block[:, :eigenpair_count], mass)
    eigenvalues = _rayleigh_quotients(operator, mass, vectors)
    order = np.argsort(eigenvalues)
    vectors = vectors[:, order]
    (eigenvalues, vectors, eigenvalue_history, residual_norm_history) = scipy_lobpcg(
        operator,
        vectors.copy(),
        B=mass,
        M=preconditioner,
        tol=tolerance,
        maxiter=maximum_iterations,
        largest=False,
        retLambdaHistory=True,
        retResidualNormsHistory=True,
    )
    eigenvalues = np.asarray(np.real(eigenvalues), dtype=np.float64)
    vectors = np.asarray(np.real(vectors), dtype=np.float64)
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    vectors = vectors[:, order]
    eigenvalue_history_array = np.asarray(eigenvalue_history, dtype=np.float64).reshape(-1, eigenpair_count)
    residual_norm_history_array = np.asarray(residual_norm_history, dtype=np.float64).reshape(-1, eigenpair_count)
    iterations = max(residual_norm_history_array.shape[0] - 3, 0)
    residuals = residual_norm_history_array[-1].copy()
    initial_residual = float(np.max(residual_norm_history_array[0]))
    final_residual = float(np.max(residuals))
    return LobpcgResult(
        eigenvalues=eigenvalues,
        eigenvectors=vectors,
        iterations=iterations,
        converged=final_residual < tolerance,
        initial_residual=initial_residual,
        final_residual=final_residual,
        residuals=residuals,
        residual_history=np.max(residual_norm_history_array, axis=1),
        eigenvalue_history=eigenvalue_history_array.T.copy(),
        elapsed_seconds=perf_counter() - start,
    )
