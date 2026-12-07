"Evaluate hp-SIPDG Kohn-Sham and Hartree support estimators."

from __future__ import annotations

from iga_common.adaptivity.estimators import (
    FloatArray,
    IntArray,
    FaceMatrixCache,
    _face_template_matrices,
    _split_nuclear_element,
    _nonnegative_contribution,
)
from iga_common.molecular.interior_faces import InteriorFaces

from collections import defaultdict

from dataclasses import dataclass

from typing import Sequence

import numpy as np

from numpy.typing import ArrayLike

from atom_adaptive.configuration import AtomConfig

from atom_adaptive.discretization.assembly import InterfacePlan

from atom_adaptive.discretization.bspline import tensor_basis_laplacian_on_cell

from atom_adaptive.discretization.model import Patch

from atom_adaptive.discretization.quadrature import build_duffy_box_volume_rule, tensor_product_rule

from atom_adaptive.runtime.parallel import map_element_blocks

@dataclass(frozen=True)
class _NuclearTemplate:
    """Store one scale-free partitioned Duffy rule and KS basis table."""

    point_offsets: FloatArray
    weights: FloatArray
    basis: FloatArray
    laplacian_basis: FloatArray

def compute_dg_interface_support_terms(
    patches: Sequence[Patch],
    coefficients: ArrayLike,
    plan: InterfacePlan,
    penalty_constant: float,
    diffusion_coefficient: float,
    penalty_multiplier: float,
    face_matrices: FaceMatrixCache,
) -> tuple[list[FloatArray], list[FloatArray]]:
    """Distribute hp-SIPDG face residuals to one-sided active supports."""

    coefficient_values = np.asarray(coefficients, dtype=np.float64)
    if coefficient_values.ndim == 1:
        coefficient_values = coefficient_values[:, np.newaxis]
    flux_integrals = [np.zeros(patch.local_basis_count) for patch in patches]
    jump_integrals = [np.zeros(patch.local_basis_count) for patch in patches]
    cell_diameters = [float(np.linalg.norm(patch.cell_sizes)) for patch in patches]
    plan = InteriorFaces().augment(patches, plan)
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
            flux_weight = min(cell_diameters[sample.patch_i], cell_diameters[sample.patch_j])
            penalty = penalty_multiplier * penalty_constant / sample.face_size
            jump_weight = penalty if sample.patch_i != sample.patch_j else 0.0
            if len(batch) < 5:
                values = []
                for piece in batch:
                    first_coefficients = coefficient_values[piece.dofs_i]
                    second_coefficients = coefficient_values[piece.dofs_j]
                    flux_density = np.sum(
                        np.abs(
                            diffusion_coefficient
                            * (first_normal @ first_coefficients - second_normal @ second_coefficients)
                        )
                        ** 2,
                        axis=1,
                    )
                    jump_density = np.sum(
                        np.abs(first_basis @ first_coefficients - second_basis @ second_coefficients) ** 2, axis=1
                    )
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
            flux_density = np.sum(np.abs(first_flux - second_flux) ** 2, axis=2)
            jump_density = np.sum(np.abs(first_values - second_values) ** 2, axis=2)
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

def _build_nuclear_template(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    element: FloatArray,
    incident: IntArray,
    config: AtomConfig,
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

    value_x = np.einsum("nai,nijko->najko", basis_x, coefficients)
    laplacian_x = np.einsum("nai,nijko->najko", second_x, coefficients)
    value_xy = np.einsum("nbj,najko->nabko", basis_y, value_x)
    laplacian_xy = np.einsum("nbj,najko->nabko", basis_y, laplacian_x)
    laplacian_xy += np.einsum("nbj,najko->nabko", second_y, value_x)
    values = np.einsum("nck,nabko->nabco", basis_z, value_xy)
    laplacian = np.einsum("nck,nabko->nabco", basis_z, laplacian_xy)
    laplacian += np.einsum("nck,nabko->nabco", second_z, value_xy)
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
    contribution_x = np.einsum("nai,nijk->najk", basis_x.transpose(0, 2, 1), weighted_residual)
    contribution_xy = np.einsum("nbj,najk->nabk", basis_y.transpose(0, 2, 1), contribution_x)
    contribution = np.einsum("nck,nabk->nabc", basis_z.transpose(0, 2, 1), contribution_xy)
    return contribution.transpose(0, 3, 2, 1).reshape(len(elements), -1)
