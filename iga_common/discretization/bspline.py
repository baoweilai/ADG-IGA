"""Evaluate open-uniform tensor-product B-spline bases in three dimensions."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from iga_common.discretization.model import Patch

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
AxisCacheKey = tuple[int, int, int, tuple[int, ...], bytes]
AxisCacheValue = tuple[int, FloatArray, FloatArray, FloatArray]
BasisEvaluationCache = dict[AxisCacheKey, AxisCacheValue]

def open_uniform_knots(element_count: int, degree: int) -> FloatArray:
    """Return an open-uniform knot vector on the unit interval."""

    interior = np.arange(1, element_count, dtype=np.float64) / element_count
    endpoint = np.zeros(degree + 1)
    return np.concatenate((endpoint, interior, np.ones_like(endpoint)))

def bspline_local_values(
    knots: ArrayLike, degree: int, basis_ids: ArrayLike, coordinates: ArrayLike, derivative_order: int = 2
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate one cell's consecutive local basis functions."""

    local_ids = np.asarray(basis_ids, dtype=np.int64)
    span = int(local_ids[-1])
    coordinate_array = np.asarray(coordinates, dtype=np.float64)
    scalar_input = coordinate_array.ndim == 0
    points = np.atleast_1d(coordinate_array)
    computed_order = min(derivative_order, degree)
    derivatives = _ders_basis_funs_batch(span, points, degree, computed_order, knots)
    values = derivatives[:, 0, :]
    first = np.zeros_like(values)
    if computed_order >= 1:
        first = derivatives[:, 1, :]
    second = np.zeros_like(values)
    if computed_order >= 2:
        second = derivatives[:, 2, :]
    if scalar_input:
        return values[0], first[0], second[0]
    return values, first, second

@lru_cache(maxsize=None)
def bspline_trace(
    element_count: int, degree: int, cell: int, side: int
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_], NDArray[np.bool_]]:
    """Evaluate a one-sided knot trace with topology-defined zero support."""

    knots = open_uniform_knots(element_count, degree)
    ids = np.arange(cell, cell + degree + 1, dtype=np.int64)
    edge = cell + side
    values, first, _ = bspline_local_values(knots, degree, ids, knots[degree + edge], derivative_order=1)
    if edge == 0:
        trace = ids == 0
        derivative = ids <= 1
    elif edge == element_count:
        trace = ids == element_count + degree - 1
        derivative = ids >= element_count + degree - 2
    else:
        left = np.maximum(ids - degree, 0)
        right = np.minimum(ids + 1, element_count)
        trace = (left < edge) & (edge < right)
        derivative = np.ones_like(trace) if degree == 1 else trace
    values[~trace] = 0.0
    first[~derivative] = 0.0
    active = trace | derivative
    for array in (values, first, trace, active):
        array.setflags(write=False)
    return values, first, trace, active

def axis_basis(
    patch: Patch,
    axis: int,
    cell: int,
    points: ArrayLike,
    derivative_order: int = 2,
    cache: BasisEvaluationCache | None = None,
    points_are_distinct: bool = False,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Evaluate one physical spline axis and optionally reuse it this iteration."""

    length = float(patch.box[2 * axis + 1] - patch.box[2 * axis])
    parameters = np.atleast_1d(np.clip((np.asarray(points, dtype=np.float64) - patch.box[2 * axis]) / length, 0.0, 1.0))
    if points_are_distinct:
        coordinates = parameters
        inverse = None
    else:
        coordinates, inverse = np.unique(parameters, return_inverse=True)
    key = (id(patch), int(axis), int(cell), tuple(coordinates.shape), coordinates.tobytes())
    cached = None if cache is None else cache.get(key)
    if cached is not None and cached[0] >= derivative_order:
        _, values, first, second = cached
    else:
        ids = np.arange(cell, cell + patch.degree + 1, dtype=np.int64)
        values, first, second = bspline_local_values(
            patch.knots[axis], patch.degree, ids, coordinates, derivative_order=derivative_order
        )
        if cache is not None:
            cache[key] = (derivative_order, values, first, second)
    physical_first = first / length
    physical_second = second / length**2
    if inverse is None:
        return values, physical_first, physical_second
    return values[inverse], physical_first[inverse], physical_second[inverse]

def _ders_basis_funs_batch(
    span: int, coordinates: FloatArray, degree: int, derivative_order: int, knots: ArrayLike
) -> FloatArray:
    """Vectorize Algorithm A2.3 across coordinates in one fixed knot span."""

    knot_vector = np.asarray(knots, dtype=np.float64)
    points = np.asarray(coordinates, dtype=np.float64).reshape(-1)

    point_count = points.size
    ndu = np.zeros((point_count, degree + 1, degree + 1))
    left = np.zeros((point_count, degree + 1))
    right = np.zeros_like(left)
    ndu[:, 0, 0] = 1.0
    for current_degree in range(1, degree + 1):
        left[:, current_degree] = points - knot_vector[span + 1 - current_degree]
        right[:, current_degree] = knot_vector[span + current_degree] - points
        saved = np.zeros(point_count)
        for basis_index in range(current_degree):
            denominator = right[:, basis_index + 1] + left[:, current_degree - basis_index]
            ndu[:, current_degree, basis_index] = denominator
            temporary = ndu[:, basis_index, current_degree - 1] / denominator
            ndu[:, basis_index, current_degree] = saved + right[:, basis_index + 1] * temporary
            saved = left[:, current_degree - basis_index] * temporary
        ndu[:, current_degree, current_degree] = saved

    derivatives = np.zeros((point_count, derivative_order + 1, degree + 1))
    derivatives[:, 0, :] = ndu[:, :, degree]
    for basis_index in range(degree + 1):
        work = np.zeros((point_count, 2, degree + 1))
        previous_row = 0
        current_row = 1
        work[:, previous_row, 0] = 1.0
        for derivative_index in range(1, derivative_order + 1):
            work[:, current_row, :] = 0.0
            value = np.zeros(point_count)
            shifted_index = basis_index - derivative_index
            reduced_degree = degree - derivative_index
            if basis_index >= derivative_index:
                work[:, current_row, 0] = work[:, previous_row, 0] / ndu[:, reduced_degree + 1, shifted_index]
                value = work[:, current_row, 0] * ndu[:, shifted_index, reduced_degree]
            first_term = 1 if shifted_index >= -1 else -shifted_index
            last_term = derivative_index - 1 if basis_index - 1 <= reduced_degree else degree - basis_index
            for term_index in range(first_term, last_term + 1):
                work[:, current_row, term_index] = (
                    work[:, previous_row, term_index] - work[:, previous_row, term_index - 1]
                ) / ndu[:, reduced_degree + 1, shifted_index + term_index]
                value += work[:, current_row, term_index] * ndu[:, shifted_index + term_index, reduced_degree]
            if basis_index <= reduced_degree:
                work[:, current_row, derivative_index] = (
                    -work[:, previous_row, derivative_index - 1] / ndu[:, reduced_degree + 1, basis_index]
                )
                value += work[:, current_row, derivative_index] * ndu[:, basis_index, reduced_degree]
            derivatives[:, derivative_index, basis_index] = value
            previous_row, current_row = current_row, previous_row

    factor = degree
    for derivative_index in range(1, derivative_order + 1):
        derivatives[:, derivative_index, :] *= factor
        factor *= degree - derivative_index
    return derivatives

def bspline_local_basis_values(
    knots: ArrayLike, degree: int, basis_ids: ArrayLike, coordinates: ArrayLike
) -> FloatArray:
    "Evaluate local basis values on a fixed knot span."

    local_ids = np.asarray(basis_ids, dtype=np.int64)
    span = int(local_ids[-1])
    coordinate_array = np.asarray(coordinates, dtype=np.float64)
    scalar_input = coordinate_array.ndim == 0
    points = np.atleast_1d(coordinate_array)
    values = _ders_basis_funs_batch(span, points, degree, 0, knots)[:, 0, :]
    if scalar_input:
        return values[0]
    return values

def tensor_basis_on_cell(
    patch: Patch, cell_indices: tuple[int, int, int], points: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
    """Evaluate value, gradient, and pure second derivatives on one cell."""

    from iga_common.discretization.mesh import element_basis_ids

    cell = tuple(int(index) for index in cell_indices)
    point_array = np.asarray(points, dtype=np.float64)
    if point_array.ndim == 1:
        point_array = point_array[np.newaxis, :]

    lengths = patch.box[1::2] - patch.box[0::2]
    parameters = np.clip((point_array - patch.box[0::2]) / lengths, 0.0, 1.0)
    axis_values: list[FloatArray] = []
    axis_first: list[FloatArray] = []
    axis_second: list[FloatArray] = []
    for axis in range(3):
        ids = np.arange(cell[axis], cell[axis] + patch.degree + 1)
        values, first, second = bspline_local_values(patch.knots[axis], patch.degree, ids, parameters[:, axis])
        axis_values.append(values)
        axis_first.append(first / lengths[axis])
        axis_second.append(second / lengths[axis] ** 2)

    bx, by, bz = axis_values
    dx, dy, dz = axis_first
    dxx, dyy, dzz = axis_second
    point_count = point_array.shape[0]

    def tensor_product(x_factor: FloatArray, y_factor: FloatArray, z_factor: FloatArray) -> FloatArray:
        return np.einsum("qi,qj,qk->qkji", x_factor, y_factor, z_factor, optimize=True).reshape(point_count, -1)

    values = tensor_product(bx, by, bz)
    gradients = np.stack((tensor_product(dx, by, bz), tensor_product(bx, dy, bz), tensor_product(bx, by, dz)), axis=2)
    second_derivatives = np.stack(
        (tensor_product(dxx, by, bz), tensor_product(bx, dyy, bz), tensor_product(bx, by, dzz)), axis=2
    )
    return values, gradients, second_derivatives, element_basis_ids(patch, cell)

def tensor_basis_laplacian_on_cell(
    patch: Patch, cell_indices: tuple[int, int, int], points: ArrayLike
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Evaluate basis values and their physical Laplacian on one cell."""

    from iga_common.discretization.mesh import element_basis_ids

    cell = tuple(int(index) for index in cell_indices)
    point_array = np.asarray(points, dtype=np.float64)
    if point_array.ndim == 1:
        point_array = point_array[np.newaxis, :]
    lengths = patch.box[1::2] - patch.box[0::2]
    parameters = np.clip((point_array - patch.box[0::2]) / lengths, 0.0, 1.0)
    values = []
    second = []
    for axis in range(3):
        ids = np.arange(cell[axis], cell[axis] + patch.degree + 1)
        basis, _, derivative = bspline_local_values(patch.knots[axis], patch.degree, ids, parameters[:, axis])
        values.append(basis)
        second.append(derivative / lengths[axis] ** 2)

    def product(factors: tuple[FloatArray, FloatArray, FloatArray]) -> FloatArray:
        return np.einsum("qi,qj,qk->qkji", *factors, optimize=True).reshape(point_array.shape[0], -1)

    basis = product((values[0], values[1], values[2]))
    laplacian = product((second[0], values[1], values[2]))
    laplacian += product((values[0], second[1], values[2]))
    laplacian += product((values[0], values[1], second[2]))
    return basis, laplacian, element_basis_ids(patch, cell)

def tensor_basis_values_on_cell(
    patch: Patch, cell_indices: tuple[int, int, int], points: ArrayLike
) -> tuple[FloatArray, IntArray]:
    "Evaluate tensor-product basis values."

    from iga_common.discretization.mesh import element_basis_ids

    cell = tuple(int(index) for index in cell_indices)
    point_array = np.asarray(points, dtype=np.float64)
    if point_array.ndim == 1:
        point_array = point_array[np.newaxis, :]

    lengths = patch.box[1::2] - patch.box[0::2]
    parameters = np.clip((point_array - patch.box[0::2]) / lengths, 0.0, 1.0)
    axis_values = []
    for axis in range(3):
        ids = np.arange(cell[axis], cell[axis] + patch.degree + 1)
        values = bspline_local_basis_values(patch.knots[axis], patch.degree, ids, parameters[:, axis])
        axis_values.append(values)
    basis = np.einsum("qi,qj,qk->qkji", *axis_values, optimize=True).reshape(point_array.shape[0], -1)
    return basis, element_basis_ids(patch, cell)

def tensor_basis_values_normal_on_face(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    points: ArrayLike,
    normal_axis: int,
    fixed: float,
    cache: BasisEvaluationCache | None = None,
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Evaluate basis values and one physical normal derivative on a face."""

    from iga_common.discretization.mesh import element_basis_ids

    cell = tuple(int(index) for index in cell_indices)
    point_array = np.asarray(points, dtype=np.float64)
    normal_cell = cell[normal_axis]
    ends = patch.nodes[normal_axis][normal_cell : normal_cell + 2]
    side = int(np.argmin(np.abs(ends - fixed)))
    normal_values, normal_first, _, _ = bspline_trace(
        int(patch.element_counts[normal_axis]), patch.degree, normal_cell, side
    )
    normal_length = float(patch.box[2 * normal_axis + 1] - patch.box[2 * normal_axis])
    normal_first = normal_first / normal_length
    values_by_axis: list[FloatArray] = []
    normal_by_axis: list[FloatArray] = []
    for axis in range(3):
        if axis == normal_axis:
            values_by_axis.append(np.broadcast_to(normal_values, (point_array.shape[0], normal_values.size)))
            normal_by_axis.append(np.broadcast_to(normal_first, (point_array.shape[0], normal_first.size)))
        else:
            values, _, _ = axis_basis(patch, axis, cell[axis], point_array[:, axis], derivative_order=0, cache=cache)
            values_by_axis.append(values)
            normal_by_axis.append(values)

    def product(factors: list[FloatArray]) -> FloatArray:
        return np.einsum("qi,qj,qk->qkji", *factors, optimize=True).reshape(point_array.shape[0], -1)

    normal_factors = list(values_by_axis)
    normal_factors[normal_axis] = normal_by_axis[normal_axis]
    return (product(values_by_axis), product(normal_factors), element_basis_ids(patch, cell))
