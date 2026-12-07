from collections.abc import Callable
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from methane_adaptive.configuration import MethaneConfig
from methane_adaptive.discretization.assembly import StaticOperators, assemble_local_potential
from methane_adaptive.discretization.quadrature import QuadratureCache
from methane_adaptive.physics.functionals import (
    EnergyComponents,
    compute_density,
    compute_total_energy,
    density_matrix_energy,
    density_residual,
    pz81_lda,
)
from methane_adaptive.runtime.parallel import sparse_blas_threads
from methane_adaptive.solvers.eigensolver import generalized_lobpcg, orthonormalize_orbitals
from methane_adaptive.solvers.hartree import (
    HartreeCoupling,
    HartreeResult,
    HartreeSolver,
    assemble_independent_hartree_matrix,
    evaluate_independent_hartree_cache_points,
    solve_hartree_step,
)
from methane_adaptive.solvers.mixing import PulayHistory, optimal_damping_step, pulay_mix
from methane_adaptive.solvers.preconditioner import (
    KsTbdgPreconditioner,
    TbdgPreconditionerInfo,
    build_ks_tbdg_preconditioner,
    TbdgSymbolicCache,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
SparseMatrix = sparse.csc_matrix

@dataclass
class KsPreconditionerCache:
    """Retain the complete first-SCF preconditioner within one fixed space."""

    symbolic: TbdgSymbolicCache = field(default_factory=TbdgSymbolicCache)
    preconditioner: KsTbdgPreconditioner | None = None
    info: TbdgPreconditionerInfo | None = None

@dataclass(frozen=True)
class OccupiedState:
    """Store the occupied eigenpairs, iteration count, and solve times."""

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

@dataclass(frozen=True)
class ScfKernels:
    "Bind the numerical SCF kernels."

    solve_hartree: Callable[[HartreeSolver, HartreeCoupling, FloatArray], HartreeResult]
    assemble_hartree_matrix: Callable[[HartreeCoupling, FloatArray], tuple[SparseMatrix, float]]
    evaluate_hartree_points: Callable[[HartreeCoupling, FloatArray], FloatArray]
    assemble_local_potential: Callable[[QuadratureCache, FloatArray, int], SparseMatrix]
    compute_density: Callable[[QuadratureCache, FloatArray, FloatArray], FloatArray]
    solve_occupied: Callable[
        [SparseMatrix, StaticOperators, FloatArray, MethaneConfig, KsPreconditionerCache], OccupiedState
    ]

@dataclass(frozen=True)
class ScfIteration:
    "Record an ODA-to-DIIS SCF iteration."

    iteration: int
    phase: str
    density_residual: float
    energy_monitor: float
    first_eigenvalue: float
    oda_step: float
    diis_history_depth: int

@dataclass(frozen=True)
class ScfResult:
    """Store one converged independent-Hartree Kohn-Sham solution."""

    orbitals: FloatArray
    eigenvalues: FloatArray
    density: FloatArray
    hartree_coefficients: FloatArray
    hartree_density_coefficients: tuple[FloatArray, ...]
    effective_potential: FloatArray
    energy: EnergyComponents
    electron_count: float
    hamiltonian: SparseMatrix

def formal_scf_kernels() -> ScfKernels:
    "Bind the independent-Hartree SCF kernels."

    return ScfKernels(
        solve_hartree=solve_hartree_step,
        assemble_hartree_matrix=assemble_independent_hartree_matrix,
        evaluate_hartree_points=evaluate_independent_hartree_cache_points,
        assemble_local_potential=assemble_local_potential,
        compute_density=compute_density,
        solve_occupied=solve_occupied_state,
    )

def solve_occupied_state(
    hamiltonian: SparseMatrix,
    static: StaticOperators,
    initial_orbitals: FloatArray,
    config: MethaneConfig,
    preconditioner_cache: KsPreconditionerCache,
    eig_solver: Callable = generalized_lobpcg,
) -> OccupiedState:
    """Reuse the first-SCF shifted KS factorization for the current space."""

    restriction_start = perf_counter()
    free = static.free_dofs
    reduced_hamiltonian = hamiltonian[free, :][:, free].tocsc()
    reduced_mass = static.free_mass
    matrix_restriction_seconds = perf_counter() - restriction_start
    with sparse_blas_threads():
        if preconditioner_cache.preconditioner is None:
            preconditioner_start = perf_counter()
            preconditioner_cache.preconditioner, preconditioner_cache.info = build_ks_tbdg_preconditioner(
                reduced_hamiltonian,
                reduced_mass,
                static.trace_flags[free],
                static.patch_ids[free],
                config,
                preconditioner_cache.symbolic,
            )
            preconditioner_seconds = perf_counter() - preconditioner_start
            preconditioner_info = preconditioner_cache.info
        else:
            preconditioner_seconds = 0.0
            preconditioner_info = replace(
                preconditioner_cache.info,
                setup_time=0.0,
            )
        lobpcg_start = perf_counter()
        eigensolver = eig_solver(
            reduced_hamiltonian,
            reduced_mass,
            initial_orbitals[free, :],
            config.occupied_orbitals,
            preconditioner_cache.preconditioner,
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

def solve_independent_scf(
    static: StaticOperators,
    cache: QuadratureCache,
    initial_orbitals: FloatArray,
    config: MethaneConfig,
    hartree_solver: HartreeSolver,
    coupling: HartreeCoupling,
    adaptive_iteration: int,
    kernels: ScfKernels,
    ks_preconditioner_cache: KsPreconditionerCache | None = None,
) -> ScfResult:
    "Solve the fixed-space KS-LDA problem with ODA-to-DIIS."
    occupancies = np.full(config.occupied_orbitals, config.occupancy, dtype=np.float64)
    orbitals = orthonormalize_orbitals(np.asarray(initial_orbitals, dtype=np.float64), static.mass, static.free_dofs)
    density = kernels.compute_density(cache, orbitals, occupancies)
    one_body = _canonical_csc(static.kinetic + static.external)
    static_energy = _orbital_trace_energy(one_body, orbitals, config.occupancy)
    phase = "oda"
    hybrid_switch_iteration = 0
    recovery_active = False
    oscillation_count = 0
    pulay_history: PulayHistory | None = None
    records: list[ScfIteration] = []
    converged = False
    if ks_preconditioner_cache is None:
        ks_preconditioner_cache = KsPreconditionerCache()

    def timed_hartree(input_density: FloatArray) -> HartreeResult:
        return kernels.solve_hartree(hartree_solver, coupling, input_density)

    def timed_hartree_matrix(coefficients: FloatArray) -> tuple[SparseMatrix, float]:
        return kernels.assemble_hartree_matrix(coupling, coefficients)

    for iteration in range(1, config.scf_max_iterations + 1):
        reanchor = False
        current_hartree = timed_hartree(density)
        hartree_solver.initial_coefficients = current_hartree.coefficients.copy()
        hartree_matrix, _ = timed_hartree_matrix(current_hartree.coefficients)
        epsilon_xc_input, v_xc = pz81_lda(density)
        xc_matrix = kernels.assemble_local_potential(cache, v_xc, static.total_dofs)
        hamiltonian = _canonical_csc(one_body + hartree_matrix + xc_matrix)
        occupied = kernels.solve_occupied(hamiltonian, static, orbitals, config, ks_preconditioner_cache)
        output_density = kernels.compute_density(cache, occupied.orbitals, occupancies)
        output_static_energy = _orbital_trace_energy(one_body, occupied.orbitals, config.occupancy)
        residual = density_residual(output_density, density, cache.weights)
        energy_monitor = _energy_monitor(
            occupied.eigenvalues, density, epsilon_xc_input, v_xc, current_hartree.energy, cache.weights, config
        )
        if records:
            energy_change = abs(energy_monitor - records[-1].energy_monitor)
        else:
            energy_change = np.inf
        if phase == "oda" and not recovery_active and residual <= config.oda_diis_switch_absolute_residual:
            phase = "diis"
            hybrid_switch_iteration = iteration
            pulay_history = None
        recovery_enabled = adaptive_iteration >= config.diis_oscillation_start_iteration
        if (
            recovery_enabled
            and phase == "diis"
            and iteration > hybrid_switch_iteration
            and residual >= config.scf_tolerance
            and residual > records[-1].density_residual
        ):
            oscillation_count += 1
            if oscillation_count >= config.diis_oscillation_recovery_count:
                phase = "oda"
                recovery_active = True
                reanchor = True

        output_hartree = None
        oda_input_energy = 0.0
        oda_output_energy = 0.0
        iteration_hartree_iterations = current_hartree.linear_iterations
        if phase == "oda" and not reanchor:
            output_hartree = timed_hartree(output_density)
            iteration_hartree_iterations += output_hartree.linear_iterations
            hartree_solver.initial_coefficients = output_hartree.coefficients.copy()
            oda_input_energy = (
                static_energy
                + current_hartree.energy
                + float(np.dot(cache.weights, density * epsilon_xc_input))
                + config.nuclear_repulsion
            )
            oda_output_energy = density_matrix_energy(
                output_static_energy, output_density, output_hartree.energy, cache.weights, config.nuclear_repulsion
            )

        orbitals = occupied.orbitals
        stop_reached = iteration > 1 and energy_change < config.scf_energy_tolerance and residual < config.scf_tolerance
        oda_step = 0.0
        diis_history_depth = 0
        if stop_reached:
            density = output_density
            static_energy = output_static_energy
            if phase == "oda":
                oda_step = 1.0
            converged = True
        elif reanchor:
            density = output_density
            static_energy = output_static_energy
            oda_step = 1.0
        elif phase == "oda":

            oda_config = _oda_mixing_config(records, residual, config)

            def solve_trial_density(trial_density: FloatArray) -> HartreeResult:
                trial = timed_hartree(trial_density)
                hartree_solver.initial_coefficients = trial.coefficients.copy()
                return trial

            oda_result = optimal_damping_step(
                density,
                output_density,
                static_energy,
                output_static_energy,
                current_hartree,
                output_hartree,
                oda_input_energy,
                oda_output_energy,
                cache.weights,
                solve_trial_density,
                oda_config,
            )
            density = oda_result.density
            static_energy = oda_result.static_energy
            hartree_solver.initial_coefficients = (
                1.0 - oda_result.step
            ) * current_hartree.coefficients + oda_result.step * output_hartree.coefficients
            iteration_hartree_iterations += oda_result.trial_iterations
            oda_step = oda_result.step
        else:
            pulay_result = pulay_mix(
                density,
                output_density,
                static_energy,
                output_static_energy,
                cache.weights,
                config.electron_count,
                pulay_history,
                config,
            )
            density = pulay_result.density
            static_energy = pulay_result.static_energy
            pulay_history = pulay_result.history
            diis_history_depth = pulay_result.history_depth
        records.append(
            ScfIteration(
                iteration=iteration,
                phase=phase,
                density_residual=residual,
                energy_monitor=energy_monitor,
                first_eigenvalue=float(occupied.eigenvalues[0]),
                oda_step=oda_step,
                diis_history_depth=diis_history_depth,
            )
        )
        print(
            f"[ITER {adaptive_iteration}/{config.maximum_adaptive_iterations}]"
            f"[SCF {iteration}/{config.scf_max_iterations}]"
            f"[{phase.upper()}] density {residual:.3e} "
            f"dE {energy_change:.3e} LOBPCG {occupied.iterations} "
            f"Hartree-PCG {iteration_hartree_iterations}",
            flush=True,
        )
        if converged:
            break
    if not converged:
        raise RuntimeError("SCF reached its iteration limit before convergence")

    final_density = output_density
    final_hartree = timed_hartree(final_density)
    hartree_solver.initial_coefficients = final_hartree.coefficients.copy()
    final_hartree_matrix, _ = timed_hartree_matrix(final_hartree.coefficients)
    hartree_values = kernels.evaluate_hartree_points(coupling, final_hartree.coefficients)
    epsilon_xc, v_xc = pz81_lda(final_density)
    xc_matrix = kernels.assemble_local_potential(cache, v_xc, static.total_dofs)
    hamiltonian = _canonical_csc(one_body + final_hartree_matrix + xc_matrix)
    eigenvalues = np.real(np.diag(orbitals.T @ (hamiltonian @ orbitals)))
    ordering = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[ordering]
    orbitals = orbitals[:, ordering]
    energy = compute_total_energy(
        static.kinetic,
        static.external,
        final_hartree_matrix,
        orbitals,
        eigenvalues,
        final_density,
        epsilon_xc,
        v_xc,
        final_hartree.right_hand_side,
        final_hartree.coefficients,
        cache.weights,
        config.occupancy,
        config.nuclear_repulsion,
    )
    electron_count = float(np.dot(cache.weights, final_density))
    return ScfResult(
        orbitals=orbitals,
        eigenvalues=eigenvalues,
        density=final_density,
        hartree_coefficients=final_hartree.coefficients,
        hartree_density_coefficients=final_hartree.density_coefficients,
        effective_potential=cache.external_values + hartree_values + v_xc,
        energy=energy,
        electron_count=electron_count,
        hamiltonian=hamiltonian,
    )

def _oda_mixing_config(
    records: list[ScfIteration], current_residual: float, config: MethaneConfig
) -> MethaneConfig:
    """Bypass forced polishing after two strongly contracting near-full steps."""

    if len(records) < 2:
        return config
    previous = records[-2]
    latest = records[-1]
    strong_full_step_contraction = (
        previous.oda_step >= config.oda_full_step_minimum_step
        and latest.oda_step >= config.oda_full_step_minimum_step
        and latest.density_residual <= config.oda_strong_contraction_ratio * previous.density_residual
        and current_residual <= config.oda_strong_contraction_ratio * latest.density_residual
    )
    bypass_forced_polishing = (
        strong_full_step_contraction
        and current_residual > config.scf_tolerance
        and current_residual <= config.oda_forced_polishing_residual_threshold
    )
    if not bypass_forced_polishing:
        return config
    return replace(config, oda_forced_polishing_residual_threshold=config.scf_tolerance)

def _orbital_trace_energy(operator: SparseMatrix, orbitals: FloatArray, occupancy: float) -> float:
    return occupancy * float(np.trace(orbitals.T @ (operator @ orbitals)))

def _energy_monitor(
    eigenvalues: FloatArray,
    density: FloatArray,
    epsilon_xc: FloatArray,
    potential_xc: FloatArray,
    hartree_energy: float,
    weights: FloatArray,
    config: MethaneConfig,
) -> float:
    exchange_correlation = float(np.dot(weights, density * epsilon_xc))
    potential_integral = float(np.dot(weights, density * potential_xc))
    return float(
        config.occupancy * np.sum(eigenvalues)
        - hartree_energy
        + exchange_correlation
        - potential_integral
        + config.nuclear_repulsion
    )

def _canonical_csc(matrix: sparse.spmatrix) -> SparseMatrix:
    result = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result
