"Record the internal LOBPCG residuals."

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from methane_adaptive.solvers.eigensolver import _m_orthonormal_basis, _rayleigh_quotients
from .lobpcg_internal import lobpcg

@dataclass(frozen=True)
class TrackedSolve:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    residual_history: np.ndarray
    updates: int
    converged: bool
    elapsed_seconds: float
    curve: tuple[dict, ...]

def solve_block(hamiltonian, mass, initial, inverse, tolerance, maximum_updates, curve_cap):
    start = perf_counter()
    vectors = _m_orthonormal_basis(initial, mass)
    order = np.argsort(_rayleigh_quotients(hamiltonian, mass, vectors))
    vectors = vectors[:, order]
    curve = []
    last_updates = 0

    def observe(phase, updates, residuals, _eigenvalues):
        nonlocal last_updates
        last_updates = int(updates)
        if curve_cap and phase != "postprocessing" and updates <= curve_cap:
            if not curve or curve[-1]["iteration"] != updates:
                curve.append({
                    "iteration": last_updates,
                    "maximum_internal_residual": float(np.max(residuals)),
                })

    values, vectors, residual_history = lobpcg(
        hamiltonian,
        vectors.copy(),
        B=mass,
        M=inverse,
        tol=tolerance,
        maxiter=maximum_updates - 1,
        largest=False,
        retResidualNormsHistory=True,
        residualObserver=observe,
    )
    elapsed = perf_counter() - start
    history = np.asarray(residual_history, dtype=float)
    residuals = history[-1].copy()
    return TrackedSolve(
        np.asarray(values, dtype=float),
        np.asarray(vectors, dtype=float),
        residuals,
        np.max(history, axis=1),
        last_updates,
        bool(np.max(residuals) < tolerance),
        elapsed,
        tuple(curve),
    )
