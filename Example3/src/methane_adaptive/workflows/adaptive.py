import gc
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from methane_adaptive.adaptivity.refinement import mark_support_indicator_dorfler, replace_marked_support_regions
from methane_adaptive.configuration import MethaneConfig
from methane_adaptive.discretization.assembly import (
    assemble_static_operators,
    patch_matrix_key,
    trim_interface_cache,
    trim_volume_cache,
)
from methane_adaptive.solvers.eigensolver import deterministic_initial_block, orthonormalize_orbitals
from methane_adaptive.adaptivity.estimators import (
    compute_independent_hartree_support_indicator,
    compute_methane_support_indicator,
)
from methane_adaptive.solvers.hartree import build_independent_hartree_coupling, prepare_adaptive_hartree_solver
from methane_adaptive.solvers.preconditioner import CholmodSymbolicBlock, TbdgSymbolicCache
from methane_adaptive.discretization.mesh import (
    active_total_dofs,
    build_hartree_root_mesh,
    build_methane_root_mesh,
    project_hartree_coefficients,
    project_orbitals,
)
from methane_adaptive.discretization.quadrature import build_quadrature_cache
from methane_adaptive.persistence.storage import IterationResult, AdaptiveState, write_iteration_history, iteration_summary
from methane_adaptive.runtime.parallel import configured_worker_count
from methane_adaptive.solvers.accuracy import ks_preconditioner_shift, scf_targets
from methane_adaptive.solvers.scf import KsPreconditionerCache, ScfKernels, formal_scf_kernels, solve_independent_scf

def run_calculation(
    output_directory: Path, config: MethaneConfig, iteration_observer=None, kernel_factory=None
) -> dict[str, Any]:
    """Run the adaptive calculation and save the Kohn-Sham and Hartree results."""

    print(f"[parallel] element workers={configured_worker_count()}", flush=True)
    output = output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    history = ()
    ks_patches = tuple(build_methane_root_mesh(config))
    hartree_patches = tuple(build_hartree_root_mesh(config))
    previous_ks_patches = ks_patches
    previous_orbitals = np.empty((0, config.occupied_orbitals))
    previous_hartree_patches = hartree_patches
    previous_hartree_coefficients = np.empty(0)
    volume_cache = {}
    template_cache = {}
    singular_cache = {}
    nuclear_templates = {}
    ks_estimator_face_cache = {}
    hartree_estimator_face_cache = {}
    hartree_estimator_axis_cache = {}
    interface_cache = {}
    interface_face_cache = {}
    interface_operator_cache = {}
    hartree_volume_cache = {}
    hartree_interface_cache = {}
    hartree_interface_face_cache = {}
    hartree_interface_operator_cache = {}
    hartree_boundary_cache = {}
    coupling_cache = ({}, {})
    quadrature_patch_cache = {}
    projection_cache = {}

    hartree_solver_cache = {"preconditioner": TbdgSymbolicCache()}
    for iteration in range(1, config.maximum_adaptive_iterations + 1):
        kernels = kernel_factory(output, iteration, config) if kernel_factory is not None else formal_scf_kernels()
        iteration_result = _solve_adaptive_iteration(
            iteration,
            tuple(ks_patches),
            tuple(previous_ks_patches),
            previous_orbitals,
            tuple(hartree_patches),
            tuple(previous_hartree_patches),
            previous_hartree_coefficients,
            history,
            config,
            kernels,
            volume_cache,
            template_cache,
            singular_cache,
            nuclear_templates,
            ks_estimator_face_cache,
            hartree_estimator_face_cache,
            hartree_estimator_axis_cache,
            interface_cache,
            interface_face_cache,
            interface_operator_cache,
            hartree_volume_cache,
            hartree_interface_cache,
            hartree_interface_face_cache,
            hartree_interface_operator_cache,
            hartree_boundary_cache,
            coupling_cache,
            quadrature_patch_cache,
            projection_cache,
            hartree_solver_cache,
        )
        if iteration_observer is not None:
            iteration_observer(output, iteration_result, config)
        write_iteration_history(output, iteration_result)
        final = iteration_result.history[-1]
        print(
            f"[adaptive {iteration:02d}] complete: "
            f"E={final['total_energy']:.12f}, "
            f"lambda1={final['first_eigenvalue']:.12e}, "
            f"elapsed={final['elapsed_seconds']:.1f}s",
            flush=True,
        )
        if iteration_result.terminal:
            break
        previous_ks_patches = iteration_result.state.ks_patches
        previous_orbitals = iteration_result.state.orbitals
        ks_patches = iteration_result.state.next_ks_patches
        previous_hartree_patches = iteration_result.state.hartree_patches
        previous_hartree_coefficients = iteration_result.state.hartree_coefficients
        hartree_patches = iteration_result.state.next_hartree_patches
        history = iteration_result.history
    volume_cache.clear()
    template_cache.clear()
    singular_cache.clear()
    nuclear_templates.clear()
    ks_estimator_face_cache.clear()
    hartree_estimator_face_cache.clear()
    hartree_estimator_axis_cache.clear()
    interface_cache.clear()
    interface_face_cache.clear()
    interface_operator_cache.clear()
    hartree_volume_cache.clear()
    hartree_interface_cache.clear()
    hartree_interface_face_cache.clear()
    hartree_interface_operator_cache.clear()
    for retained_cache in coupling_cache:
        retained_cache.clear()
    quadrature_patch_cache.clear()
    projection_cache.clear()
    hartree_solver_cache.clear()
    gc.collect()
    return iteration_summary(iteration_result)

def _solve_adaptive_iteration(
    iteration: int,
    ks_patches: tuple,
    previous_ks_patches: tuple,
    previous_orbitals: np.ndarray,
    hartree_patches: tuple,
    previous_hartree_patches: tuple,
    previous_hartree_coefficients: np.ndarray,
    history: tuple[dict[str, Any], ...],
    config: MethaneConfig,
    kernels: ScfKernels,
    volume_cache: dict,
    template_cache: dict,
    singular_cache: dict,
    nuclear_templates: dict,
    ks_estimator_face_cache: dict,
    hartree_estimator_face_cache: dict,
    hartree_estimator_axis_cache: dict,
    interface_cache: dict,
    interface_face_cache: dict,
    interface_operator_cache: dict,
    hartree_volume_cache: dict,
    hartree_interface_cache: dict,
    hartree_interface_face_cache: dict,
    hartree_interface_operator_cache: dict,
    hartree_boundary_cache: dict,
    coupling_cache: tuple[dict, dict],
    quadrature_patch_cache: dict,
    projection_cache: dict,
    hartree_solver_cache: dict,
) -> IterationResult:
    iteration_start = perf_counter()
    ks_dofs = active_total_dofs(ks_patches)
    hartree_dofs = active_total_dofs(hartree_patches)
    current_dof_ratio = hartree_dofs / ks_dofs
    print(
        f"[adaptive {iteration:02d}/{config.maximum_adaptive_iterations}] "
        f"start: KS={ks_dofs}, Hartree={hartree_dofs}, "
        f"Hartree/KS={current_dof_ratio:.6f}",
        flush=True,
    )

    quadrature_start = perf_counter()
    cache = build_quadrature_cache(ks_patches, config, quadrature_patch_cache)
    quadrature_seconds = perf_counter() - quadrature_start
    static_start = perf_counter()
    static = assemble_static_operators(
        ks_patches,
        config,
        volume_cache,
        template_cache,
        singular_cache,
        interface_cache,
        interface_face_cache,
        interface_operator_cache,
        cache,
    )
    static_seconds = perf_counter() - static_start
    projection_start = perf_counter()
    if iteration == 1:
        initial_orbitals = _initial_orbitals(static, config)
    else:
        initial_orbitals = project_orbitals(
            previous_ks_patches, previous_orbitals, ks_patches, static, projection_cache
        )
    projection_seconds = perf_counter() - projection_start
    print(
        f"[adaptive {iteration:02d}] KS static {static_seconds:.1f}s, "
        f"cache {quadrature_seconds:.1f}s, projection {projection_seconds:.1f}s",
        flush=True,
    )

    hartree_start = perf_counter()
    hartree_solver_reused = "solver" in hartree_solver_cache and _same_patch_space(
        hartree_solver_cache["solver"].patches, hartree_patches
    )
    if hartree_solver_reused:
        hartree_solver = hartree_solver_cache["solver"]
        hartree_solver.initial_coefficients = None
    else:
        hartree_solver_cache.pop("solver", None)
        preconditioner_cache = hartree_solver_cache["preconditioner"]
        preconditioner_cache.trace = CholmodSymbolicBlock()
        hartree_solver = prepare_adaptive_hartree_solver(
            hartree_patches,
            config,
            hartree_volume_cache,
            hartree_boundary_cache,
            hartree_interface_cache,
            hartree_interface_face_cache,
            hartree_interface_operator_cache,
            preconditioner_cache,
        )
        hartree_solver_cache["solver"] = hartree_solver
    hartree_build_seconds = perf_counter() - hartree_start
    hartree_projection_start = perf_counter()
    if previous_hartree_coefficients.size:
        if _same_patch_space(previous_hartree_patches, hartree_patches):
            retained_coefficients = np.asarray(previous_hartree_coefficients, dtype=np.float64).reshape(-1)
            hartree_solver.initial_coefficients = retained_coefficients
        else:
            hartree_solver.initial_coefficients = project_hartree_coefficients(
                previous_hartree_patches,
                previous_hartree_coefficients,
                hartree_patches,
                config.structural_zero_tolerance,
            )
    hartree_projection_seconds = perf_counter() - hartree_projection_start
    print(
        f"[adaptive {iteration:02d}] Hartree shared operator/TB-DG "
        f"{hartree_build_seconds:.1f}s, reused={hartree_solver_reused}",
        flush=True,
    )

    coupling_start = perf_counter()
    coupling = build_independent_hartree_coupling(ks_patches, cache, hartree_solver, config, coupling_cache)
    coupling_seconds = perf_counter() - coupling_start
    reached_limit = iteration >= config.maximum_adaptive_iterations
    ks_preconditioner_cache = KsPreconditionerCache()
    strict_accuracy = iteration >= config.reported_adaptive_iterations or reached_limit
    targets = scf_targets(config, history, strict_accuracy)
    accuracy_config = replace(
        config,
        scf_tolerance=targets.density,
        scf_energy_tolerance=targets.energy,
        eigensolver_tolerance=targets.eigenvalue,
        preconditioner_shift=ks_preconditioner_shift(config, history),
    )
    print(
        f"[accuracy] density target={targets.density:.3e}, "
        f"energy target={targets.energy:.3e}, "
        f"LOBPCG target={targets.eigenvalue:.3e}, strict={strict_accuracy}, "
        f"KS requested shift={accuracy_config.preconditioner_shift:.12g}",
        flush=True,
    )
    scf_start = perf_counter()
    solution = solve_independent_scf(
        static,
        cache,
        initial_orbitals,
        accuracy_config,
        hartree_solver,
        coupling,
        iteration,
        kernels,
        ks_preconditioner_cache,
    )
    scf_seconds = perf_counter() - scf_start
    terminal = reached_limit
    stop_reason = "maximum_iterations" if reached_limit else "running"
    ks_estimator_start = perf_counter()
    ks_estimator = compute_methane_support_indicator(
        ks_patches,
        cache,
        static.interface_plan,
        solution.orbitals,
        solution.eigenvalues,
        solution.effective_potential,
        hartree_solver,
        coupling,
        solution.hartree_coefficients,
        config,
        iteration,
        nuclear_templates,
        ks_estimator_face_cache,
    )
    ks_estimator_seconds = perf_counter() - ks_estimator_start
    hartree_estimator_seconds = 0.0
    marking_seconds = 0.0
    refinement_seconds = 0.0
    next_ks_patches = ks_patches
    next_hartree_patches = hartree_patches
    if not terminal:
        marking_start = perf_counter()
        ks_marking = mark_support_indicator_dorfler(ks_estimator, config.ks_marking_theta)
        marking_seconds = perf_counter() - marking_start
        refinement_start = perf_counter()
        next_ks_patches, ks_refinement = replace_marked_support_regions(ks_patches, ks_marking.selected_indicators)
        refinement_seconds = perf_counter() - refinement_start
        if (
            iteration <= config.hartree_initial_refinement_levels
            or ks_refinement.predicted_total_dofs > hartree_solver.total_dofs
        ):
            hartree_estimator_start = perf_counter()
            hartree_estimator = compute_independent_hartree_support_indicator(
                hartree_solver,
                coupling,
                solution.hartree_density_coefficients,
                solution.hartree_coefficients,
                config,
                iteration,
                hartree_estimator_face_cache,
                hartree_estimator_axis_cache,
            )
            hartree_estimator_seconds = perf_counter() - hartree_estimator_start
            marking_start = perf_counter()
            hartree_marking = mark_support_indicator_dorfler(hartree_estimator, config.hartree_marking_theta)
            marking_seconds += perf_counter() - marking_start
            refinement_start = perf_counter()
            next_hartree_patches, _ = replace_marked_support_regions(hartree_patches, hartree_marking.selected_indicators)
            refinement_seconds += perf_counter() - refinement_start
    row = _history_row(
        iteration,
        static,
        hartree_solver,
        solution,
        ks_estimator,
        static_seconds,
        quadrature_seconds,
        projection_seconds,
        hartree_build_seconds,
        hartree_projection_seconds,
        coupling_seconds,
        scf_seconds,
        ks_estimator_seconds,
        hartree_estimator_seconds,
        marking_seconds,
        refinement_seconds,
        perf_counter() - iteration_start,
    )
    row["scf_target_estimator_ratio"] = targets.estimator_ratio
    state = AdaptiveState(
        iteration=iteration,
        ks_patches=tuple(ks_patches),
        next_ks_patches=tuple(next_ks_patches),
        hartree_patches=tuple(hartree_patches),
        next_hartree_patches=tuple(next_hartree_patches),
        orbitals=solution.orbitals,
        hartree_coefficients=solution.hartree_coefficients,
    )
    trim_volume_cache(volume_cache, tuple(next_ks_patches))
    trim_interface_cache(interface_cache, tuple(next_ks_patches))
    retained_hartree_keys = {patch_matrix_key(patch) for patch in next_hartree_patches}
    for key in tuple(hartree_volume_cache):
        if key not in retained_hartree_keys:
            del hartree_volume_cache[key]
    trim_interface_cache(hartree_interface_cache, tuple(next_hartree_patches))
    del static, cache, hartree_solver, coupling, solution
    del ks_estimator
    gc.collect()
    return IterationResult(state=state, history=history + (row,), terminal=terminal, stop_reason=stop_reason)

def _same_patch_space(first: tuple, second: tuple) -> bool:
    """Compare the patch geometry, active cells and DoF numbering."""
    return len(first) == len(second) and all(
        a.uid == b.uid
        and a.level == b.level
        and a.degree == b.degree
        and np.array_equal(a.active_cells, b.active_cells)
        and np.array_equal(a.box, b.box)
        and np.array_equal(a.element_counts, b.element_counts)
        and np.array_equal(a.full_dofs, b.full_dofs)
        for a, b in zip(first, second)
    )

def _initial_orbitals(static: Any, config: MethaneConfig) -> np.ndarray:
    orbitals = np.zeros((static.total_dofs, config.occupied_orbitals))
    orbitals[static.free_dofs, :] = deterministic_initial_block(static.free_dofs.size, config.occupied_orbitals)
    return orthonormalize_orbitals(orbitals, static.mass, static.free_dofs)

def _history_row(
    iteration: int,
    static: Any,
    hartree_solver: Any,
    solution: Any,
    ks_estimator: Any,
    static_seconds: float,
    quadrature_seconds: float,
    projection_seconds: float,
    hartree_build_seconds: float,
    hartree_projection_seconds: float,
    coupling_seconds: float,
    scf_seconds: float,
    ks_estimator_seconds: float,
    hartree_estimator_seconds: float,
    marking_seconds: float,
    refinement_seconds: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        'iteration': iteration,
        'ks_total_dofs': int(static.total_dofs),
        'ks_patches': static.patch_count,
        'hartree_total_dofs': int(hartree_solver.total_dofs),
        'hartree_patches': len(hartree_solver.patches),
        'total_energy': float(solution.energy.total),
        'first_eigenvalue': float(solution.eigenvalues[0]),
        'ks_estimator': float(ks_estimator.eta_support_total),
        'static_seconds': float(static_seconds),
        'quadrature_cache_seconds': float(quadrature_seconds),
        'ks_projection_seconds': float(projection_seconds),
        'hartree_build_seconds': float(hartree_build_seconds),
        'hartree_projection_seconds': float(hartree_projection_seconds),
        'coupling_build_seconds': float(coupling_seconds),
        'scf_seconds': float(scf_seconds),
        'ks_estimator_seconds': float(ks_estimator_seconds),
        'hartree_estimator_seconds': float(hartree_estimator_seconds),
        'marking_seconds': float(marking_seconds),
        'refinement_seconds': float(refinement_seconds),
        'elapsed_seconds': float(elapsed_seconds),
    }
