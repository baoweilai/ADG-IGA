"""Define the paper's three-dimensional linear single-atom case."""

from dataclasses import dataclass

import numpy as np

from study import ADAPTIVE_LEVELS, DEGREES, LOBPCG_MAX_ITERATIONS, LOBPCG_TOLERANCE

MAIN_ITERATIONS = max(ADAPTIVE_LEVELS.values())
EIGENSOLVER_TOLERANCE = LOBPCG_TOLERANCE

@dataclass(frozen=True)
class AtomConfig:
    "Store the single-atom calculation parameters."

    p: int
    domain: np.ndarray
    centers: np.ndarray
    charges: np.ndarray
    occupied_orbitals: int = 1
    penalty_constant: float = 30.0
    quadrature_order: int = 8
    singular_quadrature_order: int = 10
    dft_quadrature_order: int = 8
    eigensolver_tolerance: float = EIGENSOLVER_TOLERANCE
    eigensolver_max_iterations: int = LOBPCG_MAX_ITERATIONS
    preconditioner_shift: float = -1.0
    complete_cholesky_shift_growth: float = 10.0
    structural_zero_tolerance: float = 1.0e-12
    marking_theta: float = 0.3

def build_atom_config(degree: int) -> AtomConfig:
    "Build the selected polynomial degree."
    return AtomConfig(p=degree, domain=np.array([-2.0, 2.0] * 3), centers=np.zeros((1, 3)), charges=np.ones(1))
