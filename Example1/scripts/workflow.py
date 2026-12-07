"Solve the single-center eigenproblem with three-dimensional DG adaptivity."

from __future__ import annotations

import csv
import os
import pickle
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from atom_adaptive.adaptivity.estimators import (
    _build_nuclear_template,
    _regular_support_residual_block,
    compute_dg_interface_support_terms,
)
from atom_adaptive.adaptivity.refinement import (
    make_support_indicator,
    mark_support_indicator_dorfler,
    replace_marked_support_regions,
)
from atom_adaptive.configuration.model import build_atom_config, eigensolver_tolerance_for_level
from atom_adaptive.discretization.assembly import assemble_static_operators, external_potential
from atom_adaptive.discretization.mesh import (
    assign_dofs,
    make_patch,
    project_orbitals,
)
from atom_adaptive.discretization.quadrature import build_quadrature_cache
from atom_adaptive.solvers.preconditioner import TbdgSymbolicCache
from atom_adaptive.solvers.linear import solve_occupied_state

def example_config(degree: int):
    "Build the single-atom parameters."

    return build_atom_config(degree)

def initial_mesh(config):
    """Use 27 patches with the article's 1.5 and 0.25 initial cell widths."""

    intervals = ((-2.0, -0.5), (-0.5, 0.5), (0.5, 2.0))
    counts = (1, 4, 1)
    patches = []
    for uid, index in enumerate(product(range(3), repeat=3)):
        box = np.array([coordinate for axis in index for coordinate in intervals[axis]])
        patches.append(
            make_patch(uid, np.asarray(index, dtype=np.int64), box, [counts[axis] for axis in index], config.p, 0)
        )
    patches = tuple(assign_dofs(patches))
    return patches

def linear_support_estimate(patches, cache, static, orbitals, eigenvalue, config, iteration, face_matrix_cache):
    """Evaluate volume, flux, and solution-jump terms on active DG supports."""

    volume = [np.zeros(patch.local_basis_count) for patch in patches]
    active_basis = [np.flatnonzero(patch.basis_active) for patch in patches]
    regular = []

    def add_regular(elements):
        if not elements:
            return
        contributions = _regular_support_residual_block(
            elements, orbitals, np.array([eigenvalue]), cache.external_values, cache.weights
        )
        for element, contribution in zip(elements, contributions, strict=True):
            patch = patches[element.patch_index]
            diameter = float(np.linalg.norm(element.box[1::2] - element.box[0::2]))
            scale = diameter**2
            local_ids = active_basis[element.patch_index][element.dofs - patch.dofs[0]]
            volume[element.patch_index][local_ids] += contribution * scale

    for element in cache.elements:
        if element.nuclear_indices.size == 0:
            regular.append(element)
            if len(regular) == 64:
                add_regular(regular)
                regular.clear()
            continue
        add_regular(regular)
        regular.clear()
        patch = patches[element.patch_index]
        sizes = element.box[1::2] - element.box[0::2]
        length = float(np.max(sizes))
        cell_volume = float(np.prod(sizes))
        template = _build_nuclear_template(
            patch,
            element.cell_indices,
            element.box,
            np.asarray(element.nuclear_indices, dtype=np.int64),
            config,
            length,
            cell_volume,
        )
        points = element.box[0::2] + sizes * template.point_offsets
        weights = cell_volume * template.weights
        coefficients = orbitals[element.dofs, 0]
        values = template.basis @ coefficients
        laplacian = (template.laplacian_basis @ coefficients) / length**2
        potential = external_potential(points, config.centers, config.charges)
        residual = eigenvalue * values + 0.5 * laplacian - potential * values
        contribution = template.basis.T @ (weights * residual**2)
        diameter = float(np.linalg.norm(sizes))
        local_ids = active_basis[element.patch_index][element.dofs - patch.dofs[0]]
        volume[element.patch_index][local_ids] += contribution * diameter**2
    add_regular(regular)
    flux, jump = compute_dg_interface_support_terms(
        patches,
        orbitals,
        static.interface_plan,
        config.penalty_constant,
        0.5,
        1.0,
        face_matrix_cache,
    )
    return make_support_indicator(patches, volume, flux, jump, iteration)

def write_history(path: Path, records: list[dict]) -> None:
    "Save completed adaptive levels."

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        columns = list(records[0])
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)

def run(degree: int, levels: int, output: Path, solution_output: Path | None = None) -> None:
    """Advance one degree through the requested adaptive levels."""

    config = example_config(degree)
    patches = initial_mesh(config)
    previous_patches = patches
    previous_orbitals = None
    records = []
    volume_cache = {}
    template_cache = {}
    singular_cache = {}
    interface_cache = {}
    interface_face_cache = {}
    interface_operator_cache = {}
    estimator_face_cache = {}
    quadrature_patch_cache = {}
    transfer_cache = {}
    preconditioner_cache = TbdgSymbolicCache()
    output.mkdir(parents=True, exist_ok=True)
    if solution_output is not None:
        solution_output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.csv"
    for level in range(1, levels + 1):
        config = replace(config, eigensolver_tolerance=eigensolver_tolerance_for_level(level))
        started = perf_counter()

        phase_start = perf_counter()
        cache = build_quadrature_cache(patches, config, quadrature_patch_cache)
        quadrature_seconds = perf_counter() - phase_start
        phase_start = perf_counter()
        static = assemble_static_operators(
            patches,
            config,
            volume_cache,
            template_cache,
            singular_cache,
            interface_cache,
            interface_face_cache,
            interface_operator_cache,
            cache,
        )
        static_seconds = perf_counter() - phase_start
        if level == levels:
            for retained_cache in (
                volume_cache,
                template_cache,
                singular_cache,
                interface_cache,
                interface_face_cache,
                interface_operator_cache,
                quadrature_patch_cache,
            ):
                retained_cache.clear()
        phase_start = perf_counter()
        if previous_orbitals is None:
            initial = np.ones((static.total_dofs, 1))
        else:
            initial = project_orbitals(previous_patches, previous_orbitals, patches, static, transfer_cache)
        hamiltonian = (static.kinetic + static.external).tocsc()
        projection_seconds = perf_counter() - phase_start
        phase_start = perf_counter()
        state = solve_occupied_state(hamiltonian, static, initial, config, preconditioner_cache)
        solver_seconds = perf_counter() - phase_start
        eigenvalue = float(state.eigenvalues[0])
        phase_start = perf_counter()
        estimate = linear_support_estimate(
            patches, cache, static, state.orbitals, eigenvalue, config, level, estimator_face_cache
        )
        estimator_seconds = perf_counter() - phase_start
        phase_start = perf_counter()
        marking = mark_support_indicator_dorfler(estimate, config.marking_theta)
        marking_seconds = perf_counter() - phase_start
        phase_start = perf_counter()
        next_patches, _ = replace_marked_support_regions(patches, marking.selected_indicators)
        refinement_seconds = perf_counter() - phase_start
        stop = level == levels
        elapsed_seconds = perf_counter() - started
        record = {
            'level': level,
            'degree': degree,
            'dofs': static.free_dofs.size,
            'eigenvalue': eigenvalue,
            'estimator': estimate.eta_support_total,
            'quadrature_seconds': quadrature_seconds,
            'static_seconds': static_seconds,
            'projection_seconds': projection_seconds,
            'solver_seconds': solver_seconds,
            'estimator_seconds': estimator_seconds,
            'marking_seconds': marking_seconds,
            'refinement_seconds': refinement_seconds,
        }
        if solution_output is not None:
            with (solution_output / f"p{degree}_q{level}.pkl").open("wb") as stream:
                pickle.dump({"patches": patches, "orbitals": state.orbitals}, stream, protocol=pickle.HIGHEST_PROTOCOL)
        records.append(record)
        write_history(history_path, records)
        print(
            f"p={degree} Q{level}: N={record['dofs']}, "
            f"lambda={eigenvalue:.10f}, eta={record['estimator']:.6e}, time={elapsed_seconds:.3f} s",
            flush=True,
        )
        if stop:
            break
        previous_patches = patches
        previous_orbitals = state.orbitals
        patches = tuple(next_patches)
        del static, cache, hamiltonian, initial, state, estimate, marking
