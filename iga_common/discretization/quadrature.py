"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import numpy as np
from numpy.typing import NDArray
from iga_common.discretization.bspline import bspline_local_values
from iga_common.discretization.model import Patch

FloatArray = NDArray[np.float64]

IntArray = NDArray[np.int64]

@dataclass(frozen=True)
class QuadratureElement:
    """Store one active cell's separable basis and quadrature restriction."""

    patch_index: int
    cell_indices: tuple[int, int, int]
    box: FloatArray
    dofs: IntArray
    nuclear_indices: IntArray
    basis_x: FloatArray
    basis_y: FloatArray
    basis_z: FloatArray
    second_x: FloatArray
    second_y: FloatArray
    second_z: FloatArray
    qslice: slice

@dataclass(frozen=True)
class SymmetricAssemblyPlan:
    """Store one fixed upper-triangular sparse assembly pattern."""

    local_rows: IntArray
    local_columns: IntArray
    axis_pairs: NDArray[np.int32]
    scatter: NDArray[np.int32]
    indices: NDArray[np.int32]
    indptr: NDArray[np.int32]
    full_source: NDArray[np.int32]
    full_indices: NDArray[np.int32]
    full_indptr: NDArray[np.int32]

@dataclass(frozen=True)
class _PatchQuadratureElement:
    """Store one cached element with patch-local active DoF indices."""

    cell_indices: tuple[int, int, int]
    box: FloatArray
    local_dofs: IntArray
    nuclear_indices: IntArray
    basis_x: FloatArray
    basis_y: FloatArray
    basis_z: FloatArray
    second_x: FloatArray
    second_y: FloatArray
    second_z: FloatArray
    qslice: slice

def gauss_legendre_rule(order: int) -> tuple[FloatArray, FloatArray]:
    """Return the order-point Gauss-Legendre rule on [-1, 1]."""

    points, weights = _cached_gauss_legendre(int(order))
    return points.copy(), weights.copy()

@lru_cache(maxsize=None)
def _cached_gauss_legendre(order: int) -> tuple[FloatArray, FloatArray]:
    """Cache immutable source arrays for repeated quadrature requests."""

    points, weights = np.polynomial.legendre.leggauss(order)
    cached_points = np.asarray(points, dtype=np.float64)
    cached_weights = np.asarray(weights, dtype=np.float64)
    cached_points.setflags(write=False)
    cached_weights.setflags(write=False)
    return cached_points, cached_weights

def tensor_product_rule(box: FloatArray, order: int) -> tuple[FloatArray, FloatArray]:
    """Map a tensor-product Gauss rule to one physical three-dimensional box."""

    rule_points, rule_weights = gauss_legendre_rule(order)
    return map_tensor_product_rule(box, rule_points, rule_weights)

@lru_cache(maxsize=None)
def _tensor_rule_indices(order: int) -> tuple[IntArray, IntArray, IntArray]:
    """Reuse the Fortran-order tensor indices shared by all cells."""

    axis = np.arange(order, dtype=np.int64)
    return (np.tile(axis, order * order), np.tile(np.repeat(axis, order), order), np.repeat(axis, order * order))

def map_tensor_product_rule(
    box: FloatArray, rule_points: FloatArray, rule_weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Map one common one-dimensional rule to a physical box."""

    physical_box = np.asarray(box, dtype=np.float64).reshape(-1)
    points_1d = np.asarray(rule_points, dtype=np.float64).reshape(-1)
    weights_1d = np.asarray(rule_weights, dtype=np.float64).reshape(-1)
    axis_points: list[FloatArray] = []
    axis_weights: list[FloatArray] = []
    for axis in range(3):
        left = physical_box[2 * axis]
        right = physical_box[2 * axis + 1]
        midpoint = 0.5 * (left + right)
        scale = 0.5 * (right - left)
        axis_points.append(midpoint + scale * points_1d)
        axis_weights.append(scale * weights_1d)
    x_index, y_index, z_index = _tensor_rule_indices(points_1d.size)
    points = np.column_stack((axis_points[0][x_index], axis_points[1][y_index], axis_points[2][z_index])).astype(
        np.float64, copy=False
    )
    weights = axis_weights[0][x_index] * axis_weights[1][y_index] * axis_weights[2][z_index]
    return points, np.asarray(weights, dtype=np.float64)

def _map_tensor_product_rule_batch(
    boxes: FloatArray, rule_points: FloatArray, rule_weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Map cell boxes with the scalar rule's arithmetic and ordering."""

    midpoint = 0.5 * (boxes[:, 0::2] + boxes[:, 1::2])
    scale = 0.5 * (boxes[:, 1::2] - boxes[:, 0::2])
    axis_points = midpoint[:, :, None] + scale[:, :, None] * rule_points
    axis_weights = scale[:, :, None] * rule_weights
    x_index, y_index, z_index = _tensor_rule_indices(rule_points.size)
    points = np.stack((axis_points[:, 0, x_index], axis_points[:, 1, y_index], axis_points[:, 2, z_index]), axis=-1)
    weights = axis_weights[:, 0, x_index] * axis_weights[:, 1, y_index] * axis_weights[:, 2, z_index]
    return points, weights

def build_duffy_box_volume_rule(
    box: FloatArray, center: FloatArray, quadrature_order: int
) -> tuple[FloatArray, FloatArray, int]:
    """Build a volume Duffy rule for a box containing one singular point."""

    physical_box = np.asarray(box, dtype=np.float64).reshape(-1)
    singular_center = np.asarray(center, dtype=np.float64).reshape(-1)
    coordinate_scale = max(1.0, float(np.max(np.abs(physical_box))), float(np.max(np.abs(singular_center))))
    tolerance = 100.0 * np.finfo(np.float64).eps * coordinate_scale
    rule_points, rule_weights = gauss_legendre_rule(quadrature_order)
    points, weights, tetrahedron_count = _duffy_rule_from_legendre(
        physical_box, singular_center, rule_points, rule_weights, tolerance
    )
    return points, weights, tetrahedron_count

def _quadrature_patch_key(patch: Patch, order: int) -> tuple:
    "Identify the patch and DFT quadrature order."

    return (
        patch.uid,
        patch.level,
        patch.degree,
        order,
        tuple(int(value) for value in patch.active_cells.shape),
        patch.active_cells.tobytes(order="F"),
    )

def _axis_factors(
    patch: Patch, axis: int, cell_index: int, physical_points: FloatArray
) -> tuple[FloatArray, FloatArray]:
    knots = patch.knots[axis]
    degree = int(patch.degree)
    basis_ids = np.arange(cell_index, cell_index + degree + 1, dtype=np.int64)
    domain_left = float(patch.box[2 * axis])
    domain_right = float(patch.box[2 * axis + 1])
    domain_length = domain_right - domain_left
    coordinates = np.clip((physical_points - domain_left) / domain_length, 0.0, 1.0)
    basis, _, second = bspline_local_values(knots, degree, basis_ids, coordinates)
    cell_size = float(patch.cell_sizes[axis])
    return (
        np.asarray(basis, dtype=np.float64),
        np.asarray(second, dtype=np.float64) * (cell_size / domain_length) ** 2,
    )

def _axis_pattern_key(patch: Patch, axis: int, cell_index: int) -> tuple:
    """Identify one scale-free one-dimensional open-knot pattern."""

    element_count = int(patch.element_counts[axis])
    return (
        int(patch.degree),
        min(int(cell_index), int(patch.degree)),
        min(element_count - 1 - int(cell_index), int(patch.degree)),
    )

def _duffy_rule_from_legendre(
    box: FloatArray, center: FloatArray, rule_points: FloatArray, rule_weights: FloatArray, tolerance: float
) -> tuple[FloatArray, FloatArray, int]:
    unit_points = 0.5 * (rule_points + 1.0)
    unit_weights = 0.5 * rule_weights
    tetrahedra: list[tuple[FloatArray, FloatArray, FloatArray, float]] = []
    ends = (box[0:2], box[2:4], box[4:6])
    for x_end in ends[0]:
        dx = float(x_end - center[0])
        if abs(dx) <= tolerance:
            continue
        for y_end in ends[1]:
            dy = float(y_end - center[1])
            if abs(dy) <= tolerance:
                continue
            for z_end in ends[2]:
                dz = float(z_end - center[2])
                if abs(dz) <= tolerance:
                    continue
                axes = np.diag(np.array([dx, dy, dz], dtype=np.float64))
                for ordering in permutations(range(3)):
                    vertex_a = axes[:, ordering[0]]
                    vertex_b = vertex_a + axes[:, ordering[1]]
                    vertex_c = vertex_b + axes[:, ordering[2]]
                    determinant = abs(float(np.linalg.det(np.column_stack((vertex_a, vertex_b, vertex_c)))))
                    tetrahedra.append((vertex_a, vertex_b, vertex_c, determinant))
    radial, face_radius, face_angle = np.meshgrid(unit_points, unit_points, unit_points, indexing="ij")
    radial_weight, face_radius_weight, face_angle_weight = np.meshgrid(
        unit_weights, unit_weights, unit_weights, indexing="ij"
    )
    radial = radial.reshape(-1)
    face_radius = face_radius.reshape(-1)
    face_angle = face_angle.reshape(-1)
    reference_weights = (
        radial_weight.reshape(-1)
        * face_radius_weight.reshape(-1)
        * face_angle_weight.reshape(-1)
        * radial**2
        * face_radius
    )
    vertex_a = np.stack([tetrahedron[0] for tetrahedron in tetrahedra])
    vertex_b = np.stack([tetrahedron[1] for tetrahedron in tetrahedra])
    vertex_c = np.stack([tetrahedron[2] for tetrahedron in tetrahedra])
    determinants = np.asarray([tetrahedron[3] for tetrahedron in tetrahedra], dtype=np.float64)
    direction = (
        (1.0 - face_radius)[None, :, None] * vertex_a[:, None, :]
        + (face_radius * (1.0 - face_angle))[None, :, None] * vertex_b[:, None, :]
        + (face_radius * face_angle)[None, :, None] * vertex_c[:, None, :]
    )
    points = center[None, None, :] + radial[None, :, None] * direction
    weights = determinants[:, None] * reference_weights[None, :]
    return points.reshape(-1, 3), weights.reshape(-1), len(tetrahedra)

def accumulate_sparse_values(data, indices, values):
    """Accumulate one cell batch over its touched sparse-storage interval."""

    first = int(indices.min())
    stop = int(indices.max()) + 1
    data[first:stop] += np.bincount(indices - first, weights=values, minlength=stop - first)
