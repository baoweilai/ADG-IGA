"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from iga_common.discretization.assembly import FaceTemplate
from iga_common.discretization.bspline import bspline_local_values
from iga_common.discretization.model import Patch

FloatArray = NDArray[np.float64]

IntArray = NDArray[np.int64]

FaceMatrixCache = dict[tuple, tuple[FloatArray, FloatArray, FloatArray]]

def _face_template_matrices(template: FaceTemplate) -> tuple[FloatArray, FloatArray, FloatArray]:
    "Expand weighted axis factors."

    factors = template.factors
    order, axis_count, _ = factors.shape
    point_count = order**2
    normal_axis = template.axis
    tangent_axes = tuple(axis for axis in range(3) if axis != normal_axis)
    values = []
    normal = []
    for axis in range(3):
        if axis == normal_axis:
            value = np.broadcast_to(factors[0, :, axis], (point_count, axis_count))
            derivative = np.broadcast_to(template.normal, (point_count, axis_count))
            values.append(value)
            normal.append(derivative)
        elif axis == tangent_axes[0]:
            value = np.tile(factors[:, :, axis], (order, 1))
            values.append(value)
            normal.append(value)
        else:
            value = np.repeat(factors[:, :, axis], order, axis=0)
            values.append(value)
            normal.append(value)
    scale = np.sqrt(template.weights)[:, np.newaxis]
    if normal_axis == 0:
        tangent = values[2][:, :, None] * values[1][:, None, :]
        basis = tangent[:, :, :, None] * values[0][:, None, None, :]
        derivative = tangent[:, :, :, None] * normal[0][:, None, None, :]
    elif normal_axis == 1:
        tangent = values[2][:, :, None] * values[0][:, None, :]
        basis = tangent[:, :, None, :] * values[1][:, None, :, None]
        derivative = tangent[:, :, None, :] * normal[1][:, None, :, None]
    else:
        tangent = values[1][:, :, None] * values[0][:, None, :]
        basis = values[2][:, :, None, None] * tangent[:, None, :, :]
        derivative = normal[2][:, :, None, None] * tangent[:, None, :, :]
    basis = basis.reshape(point_count, -1) / scale
    derivative = derivative.reshape(point_count, -1) / scale
    return basis, derivative, template.weights

def _split_nuclear_element(element: FloatArray, centers: FloatArray) -> FloatArray:
    cuts = []
    for axis in range(3):
        bounds = element[2 * axis : 2 * axis + 2]
        coordinates = np.unique(centers[:, axis])
        midpoints = 0.5 * (coordinates[:-1] + coordinates[1:])
        interior = midpoints[(midpoints > bounds[0]) & (midpoints < bounds[1])]
        cuts.append(np.unique(np.concatenate((bounds[:1], interior, bounds[1:]))))
    subboxes = []
    for z_index in range(cuts[2].size - 1):
        for y_index in range(cuts[1].size - 1):
            for x_index in range(cuts[0].size - 1):
                subboxes.append(
                    np.array(
                        [
                            cuts[0][x_index],
                            cuts[0][x_index + 1],
                            cuts[1][y_index],
                            cuts[1][y_index + 1],
                            cuts[2][z_index],
                            cuts[2][z_index + 1],
                        ]
                    )
                )
    return np.asarray(subboxes, dtype=np.float64)

def _nonnegative_contribution(contribution: ArrayLike) -> FloatArray:
    values = np.asarray(contribution, dtype=np.float64)
    return np.maximum(values, 0.0)

def _hartree_residual_overlap_block(
    density_coefficients: FloatArray,
    hartree_coefficients: FloatArray,
    density_factors: tuple[FloatArray, FloatArray, FloatArray],
    hartree_factors: tuple[FloatArray, FloatArray, FloatArray],
    second_factors: tuple[FloatArray, FloatArray, FloatArray],
    weight_factors: tuple[FloatArray, FloatArray, FloatArray],
) -> tuple[FloatArray, FloatArray, int]:
    """Contract a homogeneous block of common-cell Hartree residuals."""

    density_tensors = np.asarray(density_coefficients, dtype=np.float64)
    hartree_tensors = np.asarray(hartree_coefficients, dtype=np.float64)
    density_values = _batched_tensor_transform(density_tensors, density_factors)
    value_x = np.einsum("nai,nijk->najk", hartree_factors[0], hartree_tensors, optimize=True)
    second_x = np.einsum("nai,nijk->najk", second_factors[0], hartree_tensors, optimize=True)
    value_xy = np.einsum("nbj,najk->nabk", hartree_factors[1], value_x, optimize=True)
    laplacian_xy = np.einsum("nbj,najk->nabk", hartree_factors[1], second_x, optimize=True)
    laplacian_xy += np.einsum("nbj,najk->nabk", second_factors[1], value_x, optimize=True)
    laplacian = np.einsum("nck,nabk->nabc", hartree_factors[2], laplacian_xy, optimize=True)
    laplacian += np.einsum("nck,nabk->nabc", second_factors[2], value_xy, optimize=True)
    residual = laplacian + 4.0 * np.pi * density_values
    weights = (
        weight_factors[0][:, :, np.newaxis, np.newaxis]
        * weight_factors[1][:, np.newaxis, :, np.newaxis]
        * weight_factors[2][:, np.newaxis, np.newaxis, :]
    )
    weighted_residual_squared = weights * residual**2
    contribution = _batched_tensor_transform(
        weighted_residual_squared, tuple(factor.transpose(0, 2, 1) for factor in hartree_factors)
    )
    flattened = contribution.transpose(0, 3, 2, 1).reshape(contribution.shape[0], -1)
    residual_integrals = np.sum(weighted_residual_squared, axis=(1, 2, 3))
    return flattened, residual_integrals, int(np.prod(residual.shape[1:]))

def _batched_tensor_transform(values: FloatArray, matrices: tuple[FloatArray, FloatArray, FloatArray]) -> FloatArray:
    """Apply three per-cell matrices to a block of tensor values."""

    tensors = np.asarray(values, dtype=np.float64)
    factors = tuple(np.asarray(matrix, dtype=np.float64) for matrix in matrices)
    transformed_x = np.einsum("nai,nijk->najk", factors[0], tensors, optimize=True)
    transformed_xy = np.einsum("nbj,najk->nabk", factors[1], transformed_x, optimize=True)
    return np.einsum("nck,nabk->nabc", factors[2], transformed_xy, optimize=True)

def _estimator_axis_factors(
    ks_interval: FloatArray,
    overlap: FloatArray,
    hartree_patch: Patch,
    axis: int,
    hartree_element: int,
    rule_points: FloatArray,
    rule_weights: FloatArray,
    density_degree: int,
    density_knots: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    points = 0.5 * ((1.0 - rule_points) * overlap[0] + (1.0 + rule_points) * overlap[1])
    weights = 0.5 * (overlap[1] - overlap[0]) * rule_weights
    density_coordinates = (points - ks_interval[0]) / (ks_interval[1] - ks_interval[0])
    density_basis, _, _ = bspline_local_values(
        density_knots, density_degree, np.arange(density_degree + 1), density_coordinates
    )
    patch_interval = hartree_patch.box[2 * axis : 2 * axis + 2]
    patch_length = patch_interval[1] - patch_interval[0]
    hartree_coordinates = (points - patch_interval[0]) / patch_length
    hartree_ids = np.arange(hartree_element, hartree_element + hartree_patch.degree + 1)
    hartree_basis, _, hartree_second = bspline_local_values(
        hartree_patch.knots[axis], hartree_patch.degree, hartree_ids, hartree_coordinates
    )
    return density_basis, hartree_basis, hartree_second / patch_length**2, weights

def _estimator_axis_pattern_key(
    ks_interval: FloatArray,
    overlap: FloatArray,
    hartree_patch: Patch,
    axis: int,
    hartree_element: int,
    quadrature_order: int,
    density_degree: int,
) -> tuple:
    """Identify translated Hartree residual factors on common-refinement cells."""

    ks_cell = np.asarray(ks_interval, dtype=np.float64)
    overlap_values = np.asarray(overlap, dtype=np.float64)
    hartree_cell = np.asarray(hartree_patch.nodes[axis][hartree_element : hartree_element + 2], dtype=np.float64)
    ks_relative = tuple(round(float((value - ks_cell[0]) / (ks_cell[1] - ks_cell[0])), 14) for value in overlap_values)
    hartree_relative = tuple(
        round(float((value - hartree_cell[0]) / (hartree_cell[1] - hartree_cell[0])), 14) for value in overlap_values
    )
    return (
        int(density_degree),
        float(ks_cell[1] - ks_cell[0]).hex(),
        ks_relative,
        int(hartree_patch.degree),
        float(hartree_cell[1] - hartree_cell[0]).hex(),
        min(int(hartree_element), int(hartree_patch.degree)),
        min(int(hartree_patch.element_counts[axis]) - 1 - int(hartree_element), int(hartree_patch.degree)),
        hartree_relative,
        int(quadrature_order),
    )
