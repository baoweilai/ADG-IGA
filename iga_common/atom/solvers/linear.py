"""Apply the methane occupied-state solve to the single-atom operator."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from atom_adaptive.configuration.model import AtomConfig
from atom_adaptive.discretization.assembly import StaticOperators
from atom_adaptive.runtime.parallel import sparse_blas_threads
from atom_adaptive.solvers.eigensolver import generalized_lobpcg, orthonormalize_orbitals
from atom_adaptive.solvers.preconditioner import TbdgPreconditionerInfo, build_ks_tbdg_preconditioner, TbdgSymbolicCache

FloatArray = NDArray[np.float64]
SparseMatrix = sparse.csc_matrix

@dataclass(frozen=True)
class OccupiedState:
    """Store the occupied orbitals and their solver timings."""

    orbitals: FloatArray
    eigenvalues: FloatArray
    iterations: int
    residuals: FloatArray
    preconditioner_info: TbdgPreconditionerInfo
    matrix_restriction_seconds: float
    preconditioner_seconds: float
    lobpcg_seconds: float
    orthonormalization_seconds: float
    residual_history: FloatArray
    eigensolver_converged: bool

def solve_occupied_state(
    hamiltonian: SparseMatrix,
    static: StaticOperators,
    initial_orbitals: FloatArray,
    config: AtomConfig,
    symbolic_cache: TbdgSymbolicCache,
) -> OccupiedState:
    """Build one shifted KS TB-DG factorization and solve the occupied block."""

    restriction_start = perf_counter()
    free = static.free_dofs
    reduced_hamiltonian = hamiltonian[free, :][:, free].tocsc()
    reduced_mass = static.free_mass
    matrix_restriction_seconds = perf_counter() - restriction_start
    with sparse_blas_threads():
        preconditioner_start = perf_counter()
        preconditioner, preconditioner_info = build_ks_tbdg_preconditioner(
            reduced_hamiltonian, reduced_mass, static.trace_flags[free], static.patch_ids[free], config, symbolic_cache
        )
        preconditioner_seconds = perf_counter() - preconditioner_start
        lobpcg_start = perf_counter()
        eigensolver = generalized_lobpcg(
            reduced_hamiltonian,
            reduced_mass,
            initial_orbitals[free, :],
            config.occupied_orbitals,
            preconditioner,
            config.eigensolver_tolerance,
            config.eigensolver_max_iterations,
        )
        lobpcg_seconds = perf_counter() - lobpcg_start
    orbitals = np.zeros((static.total_dofs, config.occupied_orbitals))
    orbitals[free, :] = eigensolver.eigenvectors
    orthonormalization_start = perf_counter()
    orbitals = orthonormalize_orbitals(orbitals, static.mass, free)
    orthonormalization_seconds = perf_counter() - orthonormalization_start
    return OccupiedState(
        orbitals=orbitals,
        eigenvalues=eigensolver.eigenvalues,
        iterations=eigensolver.iterations,
        residuals=eigensolver.residuals,
        preconditioner_info=preconditioner_info,
        matrix_restriction_seconds=matrix_restriction_seconds,
        preconditioner_seconds=preconditioner_seconds,
        lobpcg_seconds=lobpcg_seconds,
        orthonormalization_seconds=orthonormalization_seconds,
        residual_history=eigensolver.residual_history,
        eigensolver_converged=eigensolver.converged,
    )
