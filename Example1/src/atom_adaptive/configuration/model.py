"""Define the paper's three-dimensional linear single-atom case."""

from dataclasses import dataclass

import numpy as np

MAIN_ITERATIONS = 11
REFERENCE_ITERATION = 11
MAIN_ITERATIONS_BY_DEGREE = {p: 12 if p == 3 else MAIN_ITERATIONS for p in range(1, 6)}
EIGENSOLVER_TOLERANCE = 5.0e-10
EIGENSOLVER_TOLERANCES = (*(1.0e-6,) * 3, *(1.0e-7,) * 3, *(1.0e-8,) * 3, 1.0e-9, *(EIGENSOLVER_TOLERANCE,) * 2)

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
    eigensolver_max_iterations: int = 100_000
    preconditioner_shift: float = -1.0
    complete_cholesky_shift_growth: float = 10.0
    structural_zero_tolerance: float = 1.0e-12
    marking_theta: float = 0.3

def build_atom_config(degree: int) -> AtomConfig:
    "Build the selected polynomial degree."
    return AtomConfig(p=degree, domain=np.array([-2.0, 2.0] * 3), centers=np.zeros((1, 3)), charges=np.ones(1))

def eigensolver_tolerance_for_level(level: int) -> float:
    """Use the same progressive tolerance schedule for all five degrees."""

    return EIGENSOLVER_TOLERANCES[level - 1]
