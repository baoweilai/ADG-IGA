"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from iga_common.discretization.bspline import (
    BasisEvaluationCache,
    axis_basis,
    bspline_trace,
    tensor_basis_values_on_cell,
)
from iga_common.discretization.mesh import Interface
from iga_common.discretization.model import Patch
from iga_common.discretization.quadrature import _duffy_rule_from_legendre, gauss_legendre_rule

FloatArray = NDArray[np.float64]

IntArray = NDArray[np.int64]

BoolArray = NDArray[np.bool_]

SparseMatrix = sparse.csc_matrix

@dataclass(frozen=True)
class FaceTemplate:
    """Store reusable weighted tensor factors for one face pattern."""

    factors: FloatArray
    normal: FloatArray
    weights: FloatArray
    axis: int

@dataclass(frozen=True)
class FacePiecePlan:
    """Store one interface piece already resolved to local and global DoFs."""

    patch_i: int
    patch_j: int
    local_i: IntArray
    local_j: IntArray
    dofs_i: IntArray
    dofs_j: IntArray
    key_i: tuple[Any, ...]
    key_j: tuple[Any, ...]
    face_size: float
    face_degree: int

@dataclass(frozen=True)
class InterfacePlan:
    """Pass assembly face topology and tensor factors to the estimator."""

    interfaces: tuple[Interface, ...]
    pieces: tuple[FacePiecePlan, ...]
    templates: dict[tuple[Any, ...], FaceTemplate]
    quadrature_order: int

@dataclass(frozen=True)
class _VolumeCell:
    """Store one active cell and its fixed triplet-array position."""

    ordinal: int
    patch_index: int
    patch_ordinal: int
    cell: tuple[int, int, int]
    box: FloatArray
    basis_ids: IntArray

@dataclass(frozen=True)
class _TensorTemplate:
    """Store scale-free tensor data for one 3-D cell pattern."""

    point_offsets: FloatArray
    weights: FloatArray
    pair_x: FloatArray
    pair_y: FloatArray
    pair_z: FloatArray
    axis_pairs: NDArray[np.int32]
    local_rows: IntArray
    local_columns: IntArray
    mass: FloatArray
    kinetic_x: FloatArray
    kinetic_y: FloatArray
    kinetic_z: FloatArray

VolumeTemplateCache = dict[tuple[Any, ...], _TensorTemplate]

SingularTemplateCache = dict[tuple[Any, ...], FloatArray]

def external_potential(points: FloatArray, centers: FloatArray, charges: FloatArray) -> FloatArray:
    """Evaluate the all-electron Coulomb potential at physical points."""

    physical_points = np.asarray(points, dtype=np.float64)
    if physical_points.ndim == 1:
        physical_points = physical_points.reshape(1, -1)
    nuclear_centers = np.asarray(centers, dtype=np.float64)
    nuclear_charges = np.asarray(charges, dtype=np.float64).reshape(-1)
    displacements = physical_points[:, np.newaxis, :] - nuclear_centers[np.newaxis, :, :]
    distances = np.linalg.norm(displacements, axis=2)
    with np.errstate(divide="ignore"):
        return -np.sum(nuclear_charges[np.newaxis, :] / distances, axis=1)

def singular_coulomb_matrix(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    box: FloatArray,
    center: FloatArray,
    nuclear_charge: float,
    rule_points: FloatArray,
    rule_weights: FloatArray,
) -> FloatArray:
    """Assemble one cell's Duffy-transformed Coulomb potential matrix."""

    physical_box = np.asarray(box, dtype=np.float64).reshape(-1)
    singular_center = np.asarray(center, dtype=np.float64).reshape(-1)
    points = np.asarray(rule_points, dtype=np.float64).reshape(-1)
    weights = np.asarray(rule_weights, dtype=np.float64).reshape(-1)
    scale = max(1.0, float(np.max(np.abs(physical_box))))
    tolerance = 100.0 * np.finfo(np.float64).eps * scale
    duffy_points, volume_weights, _ = _duffy_rule_from_legendre(
        physical_box, singular_center, points, weights, tolerance
    )
    basis, _ = tensor_basis_values_on_cell(patch, cell_indices, duffy_points)
    distances = np.linalg.norm(duffy_points - singular_center, axis=1)
    weighted_potential = -float(nuclear_charge) * volume_weights / distances
    matrix = basis.T @ (basis * weighted_potential[:, None])
    return _symmetric_dense(matrix)

def patch_matrix_key(patch: Patch) -> tuple[Any, ...]:
    "Identify a patch and its active cells."

    return (
        patch.uid,
        patch.level,
        patch.degree,
        tuple(int(value) for value in patch.active_cells.shape),
        patch.active_cells.tobytes(order="F"),
    )

def _block_diagonal_csc(blocks: list[SparseMatrix]) -> SparseMatrix:
    "Join canonical square CSC blocks."

    size = sum(block.shape[0] for block in blocks)
    nonzeros = sum(block.nnz for block in blocks)
    index_dtype = np.int32 if max(size, nonzeros) <= np.iinfo(np.int32).max else np.int64
    data = np.empty(nonzeros)
    indices = np.empty(nonzeros, dtype=index_dtype)
    indptr = np.empty(size + 1, dtype=index_dtype)
    indptr[0] = 0
    row_offset = entry_offset = 0
    for block in blocks:
        stop = entry_offset + block.nnz
        data[entry_offset:stop] = block.data
        indices[entry_offset:stop] = np.add(block.indices, row_offset, dtype=index_dtype)
        indptr[row_offset + 1 : row_offset + block.shape[0] + 1] = np.add(
            block.indptr[1:], entry_offset, dtype=index_dtype
        )
        row_offset += block.shape[0]
        entry_offset = stop
    return sparse.csc_matrix((data, indices, indptr), shape=(size, size))

def _volume_pattern_key(patch: Patch, cell: tuple[int, int, int]) -> tuple[Any, ...]:
    """Group cells with the same scale-free open-knot boundary pattern."""

    return (
        int(patch.degree),
        tuple(
            (min(cell[axis], patch.degree), min(int(patch.element_counts[axis]) - 1 - cell[axis], patch.degree))
            for axis in range(3)
        ),
    )

def _tensor_template(
    patch: Patch, cell: tuple[int, int, int], box: FloatArray, order: int, basis_cache: BasisEvaluationCache
) -> _TensorTemplate:
    """Form one unit-cell tensor template for a spline boundary pattern."""

    rule_points, rule_weights = gauss_legendre_rule(order)
    unit_points = 0.5 * (1.0 + rule_points)
    unit_weights = 0.5 * rule_weights
    sizes = box[1::2] - box[0::2]
    polynomial_points, polynomial_weights = gauss_legendre_rule(patch.degree + 1)
    polynomial_points = 0.5 * (1.0 + polynomial_points)
    polynomial_weights = 0.5 * polynomial_weights
    axis_values: list[FloatArray] = []
    axis_mass: list[FloatArray] = []
    axis_kinetic: list[FloatArray] = []
    for axis in range(3):
        values, _, _ = axis_basis(
            patch,
            axis,
            cell[axis],
            box[2 * axis] + sizes[axis] * unit_points,
            derivative_order=0,
            cache=basis_cache,
            points_are_distinct=True,
        )
        axis_values.append(values)
        polynomial_values, first, _ = axis_basis(
            patch,
            axis,
            cell[axis],
            box[2 * axis] + sizes[axis] * polynomial_points,
            derivative_order=1,
            cache=basis_cache,
            points_are_distinct=True,
        )
        first = first * sizes[axis]
        axis_mass.append(polynomial_values.T @ (polynomial_weights[:, None] * polynomial_values))
        axis_kinetic.append(first.T @ (polynomial_weights[:, None] * first))
    mass = np.kron(axis_mass[2], np.kron(axis_mass[1], axis_mass[0]))
    axis_count = axis_values[0].shape[1]
    axis_rows, axis_columns = np.triu_indices(axis_count)
    pair_values = [values[:, axis_rows] * values[:, axis_columns] for values in axis_values]
    local_count = axis_count**3
    local_rows, local_columns = np.triu_indices(local_count)
    local_axes = np.unravel_index(np.arange(local_count), (axis_count,) * 3, order="F")
    pair_ids = np.empty((axis_count, axis_count), dtype=np.int32)
    pair_ids[axis_rows, axis_columns] = np.arange(axis_rows.size, dtype=np.int32)
    pair_ids[axis_columns, axis_rows] = pair_ids[axis_rows, axis_columns]
    axis_pairs = np.stack([pair_ids[axis[local_rows], axis[local_columns]] for axis in local_axes])
    points = np.empty((order**3, 3))
    points[:, 0] = np.tile(unit_points, order**2)
    points[:, 1] = np.tile(np.repeat(unit_points, order), order)
    points[:, 2] = np.repeat(unit_points, order**2)
    weights = (
        np.tile(unit_weights, order**2)
        * np.tile(np.repeat(unit_weights, order), order)
        * np.repeat(unit_weights, order**2)
    )
    return _TensorTemplate(
        point_offsets=points,
        weights=weights,
        pair_x=pair_values[0],
        pair_y=pair_values[1],
        pair_z=pair_values[2],
        axis_pairs=np.asarray(axis_pairs, dtype=np.int32),
        local_rows=local_rows,
        local_columns=local_columns,
        mass=mass[local_rows, local_columns],
        kinetic_x=(0.5 * np.kron(axis_mass[2], np.kron(axis_mass[1], axis_kinetic[0])))[local_rows, local_columns],
        kinetic_y=(0.5 * np.kron(axis_mass[2], np.kron(axis_kinetic[1], axis_mass[0])))[local_rows, local_columns],
        kinetic_z=(0.5 * np.kron(axis_kinetic[2], np.kron(axis_mass[1], axis_mass[0])))[local_rows, local_columns],
    )

def _interface_face_factors(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    normal_axis: int,
    fixed_coordinate: float,
    tangent_axes: tuple[int, int],
    tangent_bounds: FloatArray,
    rule_points: FloatArray,
    rule_weights: FloatArray,
    basis_cache: BasisEvaluationCache,
) -> tuple[FloatArray, FloatArray, IntArray, IntArray, FloatArray]:
    """Evaluate a face with exact topology masks and cached axis factors."""

    axis_count = patch.degree + 1
    quadrature_count = rule_points.size
    factors = np.zeros((quadrature_count, axis_count, 3))
    normal_derivative = np.empty(axis_count)
    tangent_weights: list[FloatArray] = []
    tangent_axis_tuple = tuple(int(axis) for axis in tangent_axes)
    bounds_array = np.asarray(tangent_bounds, dtype=np.float64)
    for axis in range(3):
        if axis == normal_axis:
            normal_cell = cell_indices[axis]
            ends = patch.nodes[axis][normal_cell : normal_cell + 2]
            side = int(np.argmin(np.abs(ends - fixed_coordinate)))
            basis, derivative, trace_mask, active_mask = bspline_trace(
                int(patch.element_counts[axis]), patch.degree, normal_cell, side
            )
            factors[0, :, axis] = basis
            normal_derivative[:] = derivative / float(patch.box[2 * axis + 1] - patch.box[2 * axis])
        else:
            tangent_index = tangent_axis_tuple.index(axis)
            bounds = bounds_array[tangent_index, :]
            physical_points = 0.5 * ((1.0 - rule_points) * bounds[0] + (1.0 + rule_points) * bounds[1])
            physical_weights = 0.5 * (bounds[1] - bounds[0]) * rule_weights
            tangent_weights.append(physical_weights)
            basis, _, _ = axis_basis(
                patch,
                axis,
                cell_indices[axis],
                physical_points,
                derivative_order=0,
                cache=basis_cache,
                points_are_distinct=True,
            )
            factors[:, :, axis] = np.sqrt(physical_weights)[:, None] * basis
    local_ids = np.arange(axis_count**3, dtype=np.int64).reshape((axis_count, axis_count, axis_count), order="F")
    active_ids = _selected_normal_ids(local_ids, normal_axis, active_mask)
    trace_ids = _selected_normal_ids(local_ids, normal_axis, trace_mask)
    weights = np.kron(tangent_weights[1], tangent_weights[0])
    return factors, normal_derivative, active_ids, trace_ids, weights

def _face_pattern_key(
    patch: Patch,
    cell: tuple[int, int, int],
    normal_axis: int,
    fixed: float,
    tangent_axes: tuple[int, int],
    tangent_bounds: FloatArray,
) -> tuple[Any, ...]:
    """Identify translated faces with identical spline and quadrature geometry."""

    normal_cell = cell[normal_axis]
    ends = patch.nodes[normal_axis][normal_cell : normal_cell + 2]
    side = int(np.argmin(np.abs(ends - fixed)))
    bounds = np.asarray(tangent_bounds, dtype=np.float64)
    normalized_bounds = []
    for tangent_index, axis in enumerate(tangent_axes):
        cell_lower = float(patch.nodes[axis][cell[axis]])
        cell_size = float(patch.cell_sizes[axis])
        normalized_bounds.extend(round(float((bound - cell_lower) / cell_size), 14) for bound in bounds[tangent_index])
    return (
        int(patch.degree),
        int(normal_axis),
        side,
        tuple(float(value).hex() for value in patch.cell_sizes),
        tuple(
            (min(cell[axis], patch.degree), min(int(patch.element_counts[axis]) - 1 - cell[axis], patch.degree))
            for axis in range(3)
        ),
        tuple(normalized_bounds),
    )

def _face_tangent_gram(
    first_factors: FloatArray, second_factors: FloatArray, normal_axis: int, first_ids: IntArray, second_ids: IntArray
) -> tuple[FloatArray, IntArray, IntArray]:
    """Form the two tangential Gram factors on selected tensor indices."""

    first_count = first_factors.shape[1]
    second_count = second_factors.shape[1]
    first_axes = (first_ids % first_count, (first_ids // first_count) % first_count, first_ids // first_count**2)
    second_axes = (
        second_ids % second_count,
        (second_ids // second_count) % second_count,
        second_ids // second_count**2,
    )
    selected = np.ones((first_ids.size, second_ids.size))
    for axis in range(3):
        if axis == normal_axis:
            continue
        gram = first_factors[:, :, axis].T @ second_factors[:, :, axis]
        selected *= gram[first_axes[axis][:, None], second_axes[axis][None, :]]
    return selected, first_axes[normal_axis], second_axes[normal_axis]

def _selected_normal_ids(local_ids: IntArray, normal_axis: int, selected: BoolArray) -> IntArray:
    ids = np.take(local_ids, np.flatnonzero(selected), axis=normal_axis)
    return np.sort(ids.reshape(-1)).astype(np.int64, copy=False)

def _triplet_matrix(rows: IntArray, columns: IntArray, values: FloatArray, size: int) -> SparseMatrix:
    """Build one canonical CSC matrix from preallocated triplet arrays."""

    if values.size == 0:
        return sparse.csc_matrix((size, size), dtype=np.float64)
    data, indices, indptr = _compress_triplets(rows, columns, np.asarray(values, dtype=np.float64), size)
    return sparse.csc_matrix((data, indices, indptr), shape=(size, size))

def _compress_triplets(
    rows: IntArray, columns: IntArray, values: NDArray, size: int
) -> tuple[NDArray, NDArray[np.int32], NDArray[np.int32]]:
    """Compress duplicate triplets through SciPy's native CSC conversion."""

    matrix = sparse.coo_matrix((np.asarray(values), (rows, columns)), shape=(size, size)).tocsc()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix.data, matrix.indices, matrix.indptr

def _paired_triplet_matrix(
    rows: IntArray, columns: IntArray, first: FloatArray, second: FloatArray, size: int
) -> tuple[SparseMatrix, SparseMatrix]:
    """Merge two identical sparse patterns with one index sort."""

    values = np.asarray(first) + 1j * np.asarray(second)
    data, indices, indptr = _compress_triplets(rows, columns, values, size)
    return (
        sparse.csc_matrix((data.real.copy(), indices.copy(), indptr.copy()), shape=(size, size)),
        sparse.csc_matrix((data.imag.copy(), indices.copy(), indptr.copy()), shape=(size, size)),
    )

def _symmetric_dense(matrix: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (matrix + matrix.T), dtype=np.float64)

def _local_interface_operator(
    first_factors: FloatArray,
    first_derivative: FloatArray,
    first_active: IntArray,
    second_factors: FloatArray,
    second_derivative: FloatArray,
    second_active: IntArray,
    normal_axis: int,
    penalty: float,
) -> FloatArray:
    tangent_11, normal_1, _ = _face_tangent_gram(first_factors, first_factors, normal_axis, first_active, first_active)
    tangent_12, _, normal_2 = _face_tangent_gram(
        first_factors, second_factors, normal_axis, first_active, second_active
    )
    tangent_22, _, _ = _face_tangent_gram(second_factors, second_factors, normal_axis, second_active, second_active)
    first_value = first_factors[0, normal_1, normal_axis]
    second_value = second_factors[0, normal_2, normal_axis]
    first_normal = first_derivative[normal_1]
    second_normal = second_derivative[normal_2]
    bb11 = tangent_11 * first_value[:, None] * first_value[None, :]
    bb12 = tangent_12 * first_value[:, None] * second_value[None, :]
    bb22 = tangent_22 * second_value[:, None] * second_value[None, :]
    bn11 = tangent_11 * first_value[:, None] * first_normal[None, :]
    bn12 = tangent_12 * first_value[:, None] * second_normal[None, :]
    bn21 = (tangent_12 * first_normal[:, None] * second_value[None, :]).T
    bn22 = tangent_22 * second_value[:, None] * second_normal[None, :]
    jump_gram = np.block([[bb11, -bb12], [-bb12.T, bb22]])
    jump_normal = np.block([[bn11, bn12], [-bn21, -bn22]])
    return -0.25 * (jump_normal + jump_normal.T) + penalty * jump_gram
