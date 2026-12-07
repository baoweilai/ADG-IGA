"Evaluate hp-SIPDG Kohn-Sham and Hartree support estimators."

from __future__ import annotations

from iga_common.adaptivity.estimators import (
    FloatArray,
    IntArray,
    FaceMatrixCache,
    _face_template_matrices,
    _split_nuclear_element,
    _nonnegative_contribution,
    _hartree_residual_overlap_block,
    _estimator_axis_factors,
    _estimator_axis_pattern_key,
)

from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from iga_common.molecular.interior_faces import InteriorFaces
from iga_common.molecular.refinement import SupportEstimate, make_support_indicator
from iga_common.discretization.assembly import InterfacePlan, external_potential
from iga_common.discretization.bspline import (
    open_uniform_knots,
    tensor_basis_laplacian_on_cell,
    tensor_basis_values_on_cell,
)
from iga_common.discretization.mesh import element_basis_ids
from iga_common.discretization.model import Patch
from iga_common.discretization.quadrature import (
    build_duffy_box_volume_rule,
    gauss_legendre_rule,
    tensor_product_rule,
)
from iga_common.molecular.hartree import HartreeCoupling, HartreeCouplingEntry, HartreeSolver

@dataclass(frozen=True)
class _NuclearTemplate:
    """Store one scale-free partitioned Duffy rule and KS basis table."""

    point_offsets: FloatArray
    weights: FloatArray
    basis: FloatArray
    laplacian_basis: FloatArray

NuclearTemplateCache = dict[tuple, _NuclearTemplate]

def compute_ks_support_indicator(
    patches: Sequence[Patch],
    cache,
    interface_plan: InterfacePlan,
    orbitals: ArrayLike,
    eigenvalues: ArrayLike,
    effective_potential: ArrayLike,
    hartree_solver: HartreeSolver,
    hartree_coupling: HartreeCoupling,
    hartree_coefficients: ArrayLike,
    config,
    iteration: int,
    nuclear_templates: NuclearTemplateCache,
    face_matrices: FaceMatrixCache,
    *, map_element_blocks, interior_faces: InteriorFaces, pz81_lda,
) -> SupportEstimate:
    """Accumulate hp-SIPDG KS volume and interface residuals on supports."""

    orbital_values = np.asarray(orbitals, dtype=np.float64)
    eigenvalue_values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    potential = np.asarray(effective_potential, dtype=np.float64).reshape(-1)
    hartree_values = np.asarray(hartree_coefficients, dtype=np.float64).reshape(-1)

    integrals = [np.zeros(patch.local_basis_count) for patch in patches]

    def compute_volume_block(
        first: int, stop: int
    ) -> list[tuple[int, IntArray, FloatArray]]:
        elements = cache.elements[first:stop]
        results = [None] * len(elements)
        regular_elements = []
        regular_metadata = []
        for block_index, element in enumerate(elements):
            patch_index = int(element.patch_index)
            patch = patches[patch_index]
            nuclear_indices = np.asarray(element.nuclear_indices, dtype=np.int64).reshape(-1)
            local_ids = element_basis_ids(patch, element.cell_indices)
            element_lengths = element.box[1::2] - element.box[0::2]
            element_diameter = float(np.linalg.norm(element_lengths))
            scale = element_diameter**2
            if nuclear_indices.size:
                contribution = integrate_nuclear_ks_support_residual_duffy(
                    patch,
                    element.cell_indices,
                    orbital_values[element.dofs],
                    eigenvalue_values,
                    hartree_solver,
                    hartree_coupling.entries[first + block_index],
                    hartree_values,
                    config,
                    nuclear_indices,
                    nuclear_templates,
                    pz81_lda=pz81_lda,
                )
                contribution = _nonnegative_contribution(contribution) * scale
                results[block_index] = (patch_index, local_ids, contribution)
            else:
                regular_elements.append(element)
                regular_metadata.append((block_index, patch_index, local_ids, scale))
        if regular_elements:
            regular_contributions = _regular_support_residual_block(
                tuple(regular_elements), orbital_values, eigenvalue_values, potential, cache.weights
            )
            for metadata, contribution in zip(regular_metadata, regular_contributions):
                block_index, patch_index, local_ids, scale = metadata
                results[block_index] = (
                    patch_index,
                    local_ids,
                    _nonnegative_contribution(contribution) * scale,
                )
        return results

    for volume_block in map_element_blocks(compute_volume_block, len(cache.elements), 4):
        for patch_index, local_ids, contribution in volume_block:
            integrals[patch_index][local_ids] += contribution
    cell_diameters = [float(np.linalg.norm(patch.cell_sizes)) for patch in patches]
    flux_integrals, jump_integrals = compute_dg_interface_support_terms(
        patches,
        orbital_values,
        interface_plan,
        config.penalty_constant,
        0.5,
        1.0,
        face_matrices,
        map_element_blocks=map_element_blocks, interior_faces=interior_faces,
        face_flux_weight=lambda piece: min(cell_diameters[piece.patch_i], cell_diameters[piece.patch_j]),
    )
    return make_support_indicator(patches, integrals, flux_integrals, jump_integrals, iteration)


def compute_independent_hartree_support_indicator(
    solver: HartreeSolver,
    coupling: HartreeCoupling,
    density_coefficients: Sequence[FloatArray],
    hartree_coefficients: ArrayLike,
    config,
    iteration: int,
    face_matrices: FaceMatrixCache,
    axis_factor_cache: dict,
    *, map_element_blocks, interior_faces: InteriorFaces,
) -> SupportEstimate:
    """Compute the independent Hartree hp-SIPDG support indicator."""

    coefficient_values = np.asarray(hartree_coefficients, dtype=np.float64).reshape(-1)
    support_integrals = [np.zeros(patch.local_basis_count) for patch in solver.patches]
    rule_points, rule_weights = gauss_legendre_rule(config.hartree_estimator_quadrature_order)
    density_degree = coupling.density_degree
    density_knots = open_uniform_knots(1, density_degree)
    axis_factor_lock = Lock()
    def cached_estimator_axis_factors(
        ks_interval: FloatArray, overlap: FloatArray, hartree_patch: Patch, axis: int, hartree_element: int
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        key = _estimator_axis_pattern_key(
            ks_interval,
            overlap,
            hartree_patch,
            axis,
            hartree_element,
            int(config.hartree_estimator_quadrature_order),
            density_degree,
        )
        with axis_factor_lock:
            factors = axis_factor_cache.get(key)
            if factors is None:
                factors = _estimator_axis_factors(
                    ks_interval,
                    overlap,
                    hartree_patch,
                    axis,
                    hartree_element,
                    rule_points,
                    rule_weights,
                    density_degree,
                    density_knots,
                )
                axis_factor_cache[key] = factors
            return factors

    def compute_hartree_volume_block(first: int, stop: int) -> list[tuple[int, IntArray, FloatArray]]:
        density_blocks = []
        hartree_blocks = []
        density_factor_blocks = ([], [], [])
        hartree_factor_blocks = ([], [], [])
        second_factor_blocks = ([], [], [])
        weight_factor_blocks = ([], [], [])
        metadata = []
        for entry_index in range(first, stop):
            entry = coupling.entries[entry_index]
            density_element = np.asarray(density_coefficients[entry_index], dtype=np.float64)
            for overlap in entry.overlaps:
                hartree_element = solver.mesh.elements[overlap.hartree_element_index]
                hartree_patch = solver.patches[hartree_element.patch_index]
                density_factors: list[FloatArray] = []
                hartree_factors: list[FloatArray] = []
                second_factors: list[FloatArray] = []
                weight_factors: list[FloatArray] = []
                for axis in range(3):
                    density_basis, hartree_basis, hartree_second, weights = cached_estimator_axis_factors(
                        entry.box[2 * axis : 2 * axis + 2],
                        overlap.box[2 * axis : 2 * axis + 2],
                        hartree_patch,
                        axis,
                        hartree_element.indices[axis],
                    )
                    density_factors.append(density_basis)
                    hartree_factors.append(hartree_basis)
                    second_factors.append(hartree_second)
                    weight_factors.append(weights)
                element_lengths = hartree_element.box[1::2] - hartree_element.box[0::2]
                element_diameter = float(np.linalg.norm(element_lengths))
                density_blocks.append(density_element)
                hartree_blocks.append(
                    coefficient_values[overlap.hartree_dofs].reshape((hartree_patch.degree + 1,) * 3, order="F")
                )
                for axis in range(3):
                    density_factor_blocks[axis].append(density_factors[axis])
                    hartree_factor_blocks[axis].append(hartree_factors[axis])
                    second_factor_blocks[axis].append(second_factors[axis])
                    weight_factor_blocks[axis].append(weight_factors[axis])
                metadata.append(
                    (
                        hartree_element.patch_index,
                        hartree_element.local_ids,
                        (element_diameter / (hartree_patch.degree + 1)) ** 2,
                    )
                )
        if not metadata:
            return []
        contributions, _, _ = _hartree_residual_overlap_block(
            np.stack(density_blocks),
            np.stack(hartree_blocks),
            tuple(np.stack(values) for values in density_factor_blocks),
            tuple(np.stack(values) for values in hartree_factor_blocks),
            tuple(np.stack(values) for values in second_factor_blocks),
            tuple(np.stack(values) for values in weight_factor_blocks),
        )
        return [
            (patch_index, local_ids, _nonnegative_contribution(contribution) * scale)
            for (patch_index, local_ids, scale), contribution in zip(metadata, contributions)
        ]

    for volume_block in map_element_blocks(compute_hartree_volume_block, len(coupling.entries), 2):
        for patch_index, local_ids, contribution in volume_block:
            support_integrals[patch_index][local_ids] += contribution
    flux_integrals, jump_integrals = compute_dg_interface_support_terms(
        solver.patches,
        coefficient_values,
        solver.interface_plan,
        config.penalty_constant,
        1.0,
        2.0,
        face_matrices,
        map_element_blocks=map_element_blocks, interior_faces=interior_faces,
        face_flux_weight=lambda piece: piece.face_size / piece.face_degree,
    )
    return make_support_indicator(solver.patches, support_integrals, flux_integrals, jump_integrals, iteration)

def compute_dg_interface_support_terms(
    patches: Sequence[Patch],
    coefficients: ArrayLike,
    plan: InterfacePlan,
    penalty_constant: float,
    diffusion_coefficient: float,
    penalty_multiplier: float,
    face_matrices: FaceMatrixCache,
    *, map_element_blocks, interior_faces: InteriorFaces, face_flux_weight,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Distribute hp-SIPDG face residuals to one-sided active supports."""

    coefficient_values = np.asarray(coefficients, dtype=np.float64)
    if coefficient_values.ndim == 1:
        coefficient_values = coefficient_values[:, np.newaxis]
    flux_integrals = [np.zeros(patch.local_basis_count) for patch in patches]
    jump_integrals = [np.zeros(patch.local_basis_count) for patch in patches]
    plan = interior_faces.augment(patches, plan)
    active_keys = set(plan.templates)
    for key in tuple(face_matrices):
        if key not in active_keys:
            del face_matrices[key]
    missing_keys = [key for key in plan.templates if key not in face_matrices]
    for key in missing_keys:
        face_matrices[key] = _face_template_matrices(plan.templates[key])
    groups: dict[tuple, list] = defaultdict(list)
    for piece in plan.pieces:
        groups[(piece.key_i, piece.key_j)].append(piece)
    tasks = []
    for group in groups.values():
        for first in range(0, len(group), 64):
            tasks.append(group[first : first + 64])
    groups.clear()

    def compute_piece_block(first: int, stop: int) -> list[tuple]:
        results = []
        for batch in tasks[first:stop]:
            sample = batch[0]
            first_basis, first_normal, weights = face_matrices[sample.key_i]
            second_basis, second_normal, _ = face_matrices[sample.key_j]
            flux_weight = face_flux_weight(sample)
            penalty = penalty_multiplier * penalty_constant / sample.face_size
            jump_weight = penalty
            if len(batch) < 5:
                values = []
                for piece in batch:
                    first_coefficients = coefficient_values[piece.dofs_i]
                    second_coefficients = coefficient_values[piece.dofs_j]
                    flux_sq = (
                        np.abs(
                            diffusion_coefficient
                            * (first_normal @ first_coefficients - second_normal @ second_coefficients)
                        )
                        ** 2
                    )
                    jump_sq = np.abs(first_basis @ first_coefficients - second_basis @ second_coefficients) ** 2
                    flux_density = np.sum(flux_sq, axis=1)
                    jump_density = np.sum(jump_sq, axis=1)
                    weighted_flux = weights * flux_density
                    weighted_jump = weights * jump_density
                    values.append(
                        (
                            0.5 * flux_weight * (first_basis.T @ weighted_flux),
                            0.5 * jump_weight * (first_basis.T @ weighted_jump),
                            0.5 * flux_weight * (second_basis.T @ weighted_flux),
                            0.5 * jump_weight * (second_basis.T @ weighted_jump),
                        )
                    )
                results.append(
                    (batch, *(_nonnegative_contribution(np.stack(block)) for block in zip(*values, strict=True)))
                )
                continue
            first_dofs = np.stack([piece.dofs_i for piece in batch])
            second_dofs = np.stack([piece.dofs_j for piece in batch])
            first_coefficients = coefficient_values[first_dofs]
            second_coefficients = coefficient_values[second_dofs]
            first_values = np.einsum("ql,bls->bqs", first_basis, first_coefficients, optimize=True)
            second_values = np.einsum("ql,bls->bqs", second_basis, second_coefficients, optimize=True)
            first_flux = diffusion_coefficient * np.einsum(
                "ql,bls->bqs", first_normal, first_coefficients, optimize=True
            )
            second_flux = diffusion_coefficient * np.einsum(
                "ql,bls->bqs", second_normal, second_coefficients, optimize=True
            )
            flux_sq = np.abs(first_flux - second_flux) ** 2
            jump_sq = np.abs(first_values - second_values) ** 2
            flux_density = np.sum(flux_sq, axis=2)
            jump_density = np.sum(jump_sq, axis=2)
            weighted_flux = weights[np.newaxis, :] * flux_density
            weighted_jump = weights[np.newaxis, :] * jump_density
            results.append(
                (
                    batch,
                    _nonnegative_contribution(
                        0.5 * flux_weight * np.einsum("ql,bq->bl", first_basis, weighted_flux, optimize=True)
                    ),
                    _nonnegative_contribution(
                        0.5 * jump_weight * np.einsum("ql,bq->bl", first_basis, weighted_jump, optimize=True)
                    ),
                    _nonnegative_contribution(
                        0.5 * flux_weight * np.einsum("ql,bq->bl", second_basis, weighted_flux, optimize=True)
                    ),
                    _nonnegative_contribution(
                        0.5 * jump_weight * np.einsum("ql,bq->bl", second_basis, weighted_jump, optimize=True)
                    ),
                )
            )
        return results

    for piece_block in map_element_blocks(compute_piece_block, len(tasks), 1):
        for batch, first_flux, first_jump, second_flux, second_jump in piece_block:
            for index, piece in enumerate(batch):
                flux_integrals[piece.patch_i][piece.local_i] += first_flux[index]
                flux_integrals[piece.patch_j][piece.local_j] += second_flux[index]
                jump_integrals[piece.patch_i][piece.local_i] += first_jump[index]
                jump_integrals[piece.patch_j][piece.local_j] += second_jump[index]
    return flux_integrals, jump_integrals

def integrate_nuclear_ks_support_residual_duffy(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    orbital_coefficients: ArrayLike,
    eigenvalues: ArrayLike,
    hartree_solver: HartreeSolver,
    hartree_entry: HartreeCouplingEntry,
    hartree_coefficients: ArrayLike,
    config,
    incident_indices: ArrayLike,
    nuclear_templates: NuclearTemplateCache,
    *, pz81_lda,
) -> FloatArray:
    """Integrate one nuclear-cell KS residual with a partitioned Duffy rule."""

    coefficients = np.asarray(orbital_coefficients, dtype=np.float64)
    eigenvalue_values = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    element = np.array(
        [
            patch.nodes[0][cell_indices[0]],
            patch.nodes[0][cell_indices[0] + 1],
            patch.nodes[1][cell_indices[1]],
            patch.nodes[1][cell_indices[1] + 1],
            patch.nodes[2][cell_indices[2]],
            patch.nodes[2][cell_indices[2] + 1],
        ],
        dtype=np.float64,
    )
    incident = np.asarray(incident_indices, dtype=np.int64).reshape(-1)
    sizes = element[1::2] - element[0::2]
    length = float(np.max(sizes))
    volume = float(np.prod(sizes))
    pattern = tuple(
        (
            min(cell_indices[axis], patch.degree),
            min(int(patch.element_counts[axis]) - 1 - cell_indices[axis], patch.degree),
        )
        for axis in range(3)
    )
    key = (
        int(patch.degree),
        pattern,
        tuple(np.round(sizes / length, 14)),
        tuple(tuple(np.round((config.centers[index] - element[0::2]) / sizes, 14)) for index in incident),
        int(config.singular_quadrature_order),
    )
    template = nuclear_templates.get(key)
    if template is None:
        template = _build_nuclear_template(patch, cell_indices, element, incident, config, length, volume)
        nuclear_templates[key] = template
    all_points = element[0::2] + sizes * template.point_offsets
    all_weights = volume * template.weights
    contribution = _integrate_ks_residual_points(
        coefficients,
        eigenvalue_values,
        hartree_solver,
        hartree_entry,
        np.asarray(hartree_coefficients, dtype=np.float64).reshape(-1),
        config,
        all_points,
        all_weights,
        template.basis,
        template.laplacian_basis,
        length,
        pz81_lda=pz81_lda,
    )
    return _nonnegative_contribution(contribution)

def _build_nuclear_template(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    element: FloatArray,
    incident: IntArray,
    config,
    length: float,
    volume: float,
) -> _NuclearTemplate:
    """Build one scale-free partitioned Duffy rule and basis table."""

    coordinate_scale = max(1.0, float(np.max(np.abs(element))), float(np.max(np.abs(config.centers))))
    tolerance = 100.0 * np.finfo(np.float64).eps * coordinate_scale
    subboxes = _split_nuclear_element(element, config.centers[incident])
    point_blocks: list[FloatArray] = []
    weight_blocks: list[FloatArray] = []
    for subbox in subboxes:
        local_mask = np.all(
            (config.centers[incident] >= subbox[0::2] - tolerance)
            & (config.centers[incident] <= subbox[1::2] + tolerance),
            axis=1,
        )
        local_incident = incident[local_mask]
        if local_incident.size == 1:
            points, weights, _ = build_duffy_box_volume_rule(
                subbox, config.centers[local_incident[0]], config.singular_quadrature_order
            )
        else:
            points, weights = tensor_product_rule(subbox, config.singular_quadrature_order)
        point_blocks.append(points)
        weight_blocks.append(weights)
    all_points = np.vstack(point_blocks)
    all_weights = np.concatenate(weight_blocks)
    local_basis_count = (patch.degree + 1) ** 3
    basis = np.empty((all_points.shape[0], local_basis_count))
    laplacian_basis = np.empty_like(basis)
    for first in range(0, all_points.shape[0], 8192):
        selected = slice(first, min(first + 8192, all_points.shape[0]))
        local_basis, local_laplacian, _ = tensor_basis_laplacian_on_cell(patch, cell_indices, all_points[selected])
        basis[selected] = local_basis
        laplacian_basis[selected] = local_laplacian * length**2
    sizes = element[1::2] - element[0::2]
    return _NuclearTemplate(
        point_offsets=(all_points - element[0::2]) / sizes,
        weights=all_weights / volume,
        basis=basis,
        laplacian_basis=laplacian_basis,
    )

def _regular_support_residual_block(
    elements: Sequence[object],
    orbitals: FloatArray,
    eigenvalues: FloatArray,
    potential: FloatArray,
    weights: FloatArray,
) -> FloatArray:
    """Contract regular KS residuals for a homogeneous cell block."""

    first = elements[0]
    axis_basis_count = first.basis_x.shape[1]
    quadrature_count = first.basis_x.shape[0]
    orbital_count = orbitals.shape[1]
    basis_x = np.stack([element.basis_x for element in elements])
    basis_y = np.stack([element.basis_y for element in elements])
    basis_z = np.stack([element.basis_z for element in elements])
    second_x = np.stack([element.second_x for element in elements])
    second_y = np.stack([element.second_y for element in elements])
    second_z = np.stack([element.second_z for element in elements])
    dofs = np.stack([element.dofs for element in elements])
    coefficients = (
        orbitals[dofs]
        .reshape(len(elements), axis_basis_count, axis_basis_count, axis_basis_count, orbital_count)
        .transpose(0, 3, 2, 1, 4)
    )

    value_x = np.einsum("nai,nijko->najko", basis_x, coefficients, optimize=True)
    laplacian_x = np.einsum("nai,nijko->najko", second_x, coefficients, optimize=True)
    value_xy = np.einsum("nbj,najko->nabko", basis_y, value_x, optimize=True)
    laplacian_xy = np.einsum("nbj,najko->nabko", basis_y, laplacian_x, optimize=True)
    laplacian_xy += np.einsum("nbj,najko->nabko", second_y, value_x, optimize=True)
    values = np.einsum("nck,nabko->nabco", basis_z, value_xy, optimize=True)
    laplacian = np.einsum("nck,nabko->nabco", basis_z, laplacian_xy, optimize=True)
    laplacian += np.einsum("nck,nabko->nabco", second_z, value_xy, optimize=True)
    potential_tensors = np.stack(
        [potential[element.qslice].reshape((quadrature_count,) * 3, order="F") for element in elements]
    )
    weight_tensors = np.stack(
        [weights[element.qslice].reshape((quadrature_count,) * 3, order="F") for element in elements]
    )
    residual = (
        values * eigenvalues[np.newaxis, np.newaxis, np.newaxis, np.newaxis, :]
        + 0.5 * laplacian
        - potential_tensors[..., np.newaxis] * values
    )
    weighted_residual = weight_tensors * np.sum(residual**2, axis=4)
    contribution_x = np.einsum("nai,nijk->najk", basis_x.transpose(0, 2, 1), weighted_residual, optimize=True)
    contribution_xy = np.einsum("nbj,najk->nabk", basis_y.transpose(0, 2, 1), contribution_x, optimize=True)
    contribution = np.einsum("nck,nabk->nabc", basis_z.transpose(0, 2, 1), contribution_xy, optimize=True)
    return contribution.transpose(0, 3, 2, 1).reshape(len(elements), -1)

def _integrate_ks_residual_points(
    orbital_coefficients: FloatArray,
    eigenvalues: FloatArray,
    hartree_solver: HartreeSolver,
    hartree_entry: HartreeCouplingEntry,
    hartree_coefficients: FloatArray,
    config,
    points: FloatArray,
    weights: FloatArray,
    basis_table: FloatArray,
    laplacian_table: FloatArray,
    cell_length: float,
    *, pz81_lda,
) -> FloatArray:
    local_basis_count = orbital_coefficients.shape[0]
    contribution = np.zeros(local_basis_count)
    points_per_block = 8192
    for first_point in range(0, points.shape[0], points_per_block):
        point_slice = slice(first_point, min(first_point + points_per_block, points.shape[0]))
        block_points = points[point_slice]
        basis = basis_table[point_slice]
        laplacian_basis = laplacian_table[point_slice] / cell_length**2
        orbital_values = basis @ orbital_coefficients
        orbital_laplacians = laplacian_basis @ orbital_coefficients
        density = config.occupancy * np.sum(np.abs(orbital_values) ** 2, axis=1)
        _, exchange_correlation_potential = pz81_lda(density)
        hartree_values = _evaluate_hartree_entry_points(
            hartree_solver, hartree_entry, hartree_coefficients, block_points
        )
        effective_potential = (
            external_potential(block_points, config.centers, config.charges)
            + hartree_values
            + exchange_correlation_potential
        )
        residual = (
            orbital_values * eigenvalues[np.newaxis, :]
            + 0.5 * orbital_laplacians
            - effective_potential[:, np.newaxis] * orbital_values
        )
        residual_density = np.sum(np.abs(residual) ** 2, axis=1)
        contribution += basis.T @ (weights[point_slice] * residual_density)
    return contribution

def _evaluate_hartree_entry_points(
    solver: HartreeSolver, entry: HartreeCouplingEntry, coefficients: FloatArray, points: FloatArray
) -> FloatArray:
    tolerance = 1000.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(entry.box))))
    values = np.empty(points.shape[0])
    assigned = np.zeros(points.shape[0], dtype=np.bool_)
    for overlap in entry.overlaps:
        selected = np.flatnonzero(
            ~assigned
            & np.all((points >= overlap.box[0::2] - tolerance) & (points <= overlap.box[1::2] + tolerance), axis=1)
        )
        if selected.size == 0:
            continue
        element = solver.mesh.elements[overlap.hartree_element_index]
        patch = solver.patches[element.patch_index]
        basis, _ = tensor_basis_values_on_cell(patch, element.indices, points[selected])
        values[selected] = basis @ coefficients[overlap.hartree_dofs]
        assigned[selected] = True
    return values
