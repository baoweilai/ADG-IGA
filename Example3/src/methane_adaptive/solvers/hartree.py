"""Solve this example's Hartree system."""

from dataclasses import dataclass
from functools import partial
from math import pi
from typing import Tuple

import numpy as np
from scipy import sparse

from iga_common.molecular import hartree
from iga_common.molecular.hartree import FloatArray, HartreeCoupling, HartreeSolver, apply_adaptive_hartree_operator
from iga_common.solvers.preconditioner import TbdgPreconditioner
from methane_adaptive.runtime.parallel import map_element_blocks, sparse_blas_threads

prepare_adaptive_hartree_solver = partial(
    hartree.prepare_adaptive_hartree_solver,
    map_element_blocks=map_element_blocks, sparse_blas_threads=sparse_blas_threads,
)
build_independent_hartree_coupling = partial(hartree.build_independent_hartree_coupling, map_element_blocks=map_element_blocks)
assemble_independent_hartree_rhs = partial(hartree.assemble_independent_hartree_rhs, map_element_blocks=map_element_blocks)
evaluate_independent_hartree_cache_points = partial(
    hartree.evaluate_independent_hartree_cache_points, map_element_blocks=map_element_blocks,
)

def assemble_independent_hartree_matrix(
    coupling: HartreeCoupling, hartree_coefficients: FloatArray
) -> Tuple[sparse.csc_matrix, float]:
    matrix = hartree.assemble_independent_hartree_matrix(
        coupling, hartree_coefficients, map_element_blocks=map_element_blocks,
    )
    return matrix, 0.0


@dataclass(frozen=True)
class HartreeBoundary:
    """Store strong multipole Dirichlet data and its matrix action."""

    coefficients: FloatArray
    action: FloatArray
    electron_count: float


@dataclass(frozen=True)
class HartreeSolution:
    """Store the Poisson solution and PCG iteration counts."""

    coefficients: FloatArray
    rhs: FloatArray
    linear_iterations: int
    residual_history: FloatArray


@dataclass(frozen=True)
class HartreeResult:
    """Store one density-to-Poisson Hartree solve."""

    rhs: FloatArray
    coefficients: FloatArray
    energy: float
    solution: HartreeSolution
    boundary: HartreeBoundary
    density_coefficients: Tuple[FloatArray, ...]

    @property
    def right_hand_side(self) -> FloatArray:
        """Expose the Poisson load through the SCF endpoint contract."""
        return self.rhs

    @property
    def linear_iterations(self) -> int:
        """Expose the PCG count through the SCF endpoint contract."""
        return self.solution.linear_iterations


def project_prepared_adaptive_boundary(
    solver: HartreeSolver, moments: FloatArray) -> HartreeBoundary:
    """Project complete Cartesian moments onto the external Hartree trace."""

    moment_values = np.asarray(moments, dtype=np.float64).reshape(-1)
    model = solver.boundary_model
    coefficients = np.zeros(solver.total_dofs)
    for patch_model in model.patch_models:
        coefficients[patch_model.global_dofs] = patch_model.projection @ moment_values
    return HartreeBoundary(
        coefficients=coefficients,
        action=apply_adaptive_hartree_operator(solver, coefficients),
        electron_count=float(moment_values[0]),
    )


def solve_adaptive_hartree(solver: HartreeSolver, rhs: FloatArray, boundary: HartreeBoundary) -> HartreeSolution:
    """Solve the strong-boundary Poisson system by shared-TB-DG PCG."""

    load = np.asarray(rhs, dtype=np.float64).reshape(-1)
    boundary_coefficients = np.asarray(boundary.coefficients, dtype=np.float64).reshape(-1)
    boundary_action = np.asarray(boundary.action, dtype=np.float64).reshape(-1)

    free = solver.free_dofs
    coefficients = boundary_coefficients.copy()
    reduced_rhs = load[free] - boundary_action[free]
    initial_free = np.zeros(free.size)
    if solver.initial_coefficients is not None:
        previous = np.asarray(solver.initial_coefficients, dtype=np.float64).reshape(-1)
        initial_free = previous[free].copy()
        initial_coefficients = boundary_coefficients.copy()
        initial_coefficients[free] = initial_free
        initial_residual = (solver.operator_matrix @ initial_coefficients - load)[free]
        initial_relative = float(
            np.linalg.norm(initial_residual) / max(np.linalg.norm(reduced_rhs), np.finfo(np.float64).tiny)
        )
        if initial_relative <= solver.linear_tolerance:
            return HartreeSolution(
                coefficients=initial_coefficients,
                rhs=load,
                linear_iterations=0,
                residual_history=np.array([initial_relative]),
            )

    free_solution, flag, iterative_relative, iterations, history = _preconditioned_cg(
        solver.free_operator_matrix,
        reduced_rhs,
        solver.preconditioner,
        solver.linear_tolerance,
        solver.linear_max_iterations,
        initial_free,
    )
    coefficients[free] = free_solution
    reduced_norm = max(np.linalg.norm(reduced_rhs), np.finfo(np.float64).tiny)
    return HartreeSolution(
        coefficients=coefficients,
        rhs=load,
        linear_iterations=iterations,
        residual_history=history / reduced_norm,
    )


def _preconditioned_cg(
    operator: sparse.csc_matrix,
    rhs: FloatArray,
    preconditioner: TbdgPreconditioner,
    tolerance: float,
    maximum_iterations: int,
    initial_solution: FloatArray,
) -> Tuple[FloatArray, int, float, int, FloatArray]:
    load = np.asarray(rhs, dtype=np.float64).reshape(-1)
    solution = np.asarray(initial_solution, dtype=np.float64).reshape(-1).copy()
    rhs_norm = float(np.linalg.norm(load))
    if rhs_norm == 0.0:
        return solution, 0, 0.0, 0, np.array([0.0])
    residual = load - operator @ solution
    residual_norm = float(np.linalg.norm(residual))
    history = np.empty(maximum_iterations + 1)
    history[0] = residual_norm
    relative_residual = residual_norm / rhs_norm
    if relative_residual <= tolerance:
        return solution, 0, relative_residual, 0, history[:1]

    preconditioned = preconditioner(residual)
    inner_product = float(np.dot(residual, preconditioned))
    if inner_product <= 0.0 or not np.isfinite(inner_product):
        return solution, 2, relative_residual, 0, history[:1]
    direction = preconditioned.copy()
    flag = 1
    iteration_count = 0
    for iteration in range(1, maximum_iterations + 1):
        operator_direction = operator @ direction
        curvature = float(np.dot(direction, operator_direction))
        if curvature <= 0.0 or not np.isfinite(curvature):
            flag = 2
            break
        step = inner_product / curvature
        solution += step * direction
        residual -= step * operator_direction
        iteration_count = iteration
        residual_norm = float(np.linalg.norm(residual))
        history[iteration] = residual_norm
        relative_residual = residual_norm / rhs_norm
        if relative_residual <= tolerance:
            flag = 0
            break
        preconditioned = preconditioner(residual)
        next_inner_product = float(np.dot(residual, preconditioned))
        if next_inner_product <= 0.0 or not np.isfinite(next_inner_product):
            flag = 2
            break
        direction = preconditioned + (next_inner_product / inner_product) * direction
        inner_product = next_inner_product
    return (solution, flag, relative_residual, iteration_count, history[: iteration_count + 1])


def solve_hartree_step(
    solver: HartreeSolver, coupling: HartreeCoupling, density: FloatArray
) -> HartreeResult:
    """Solve the independent adaptive Poisson problem for one density."""
    rhs, density_coefficients, moments = assemble_independent_hartree_rhs(coupling, density)
    boundary = project_prepared_adaptive_boundary(solver, moments)
    solution = solve_adaptive_hartree(solver, rhs, boundary)
    energy = float(np.dot(solution.coefficients, rhs) / (8.0 * pi))
    return HartreeResult(
        rhs=rhs,
        coefficients=solution.coefficients,
        energy=energy,
        solution=solution,
        boundary=boundary,
        density_coefficients=density_coefficients,
    )
