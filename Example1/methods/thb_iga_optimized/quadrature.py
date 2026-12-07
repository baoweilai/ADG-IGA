"""Evaluate local tensor splines and integrate the unregularized Coulomb kernel."""

from functools import lru_cache
from itertools import permutations, product

import numpy as np
from scipy.interpolate import BSpline

@lru_cache(maxsize=32)
def gauss_rule(order):
    """Return a Gauss-Legendre rule on the unit interval."""

    points, weights = np.polynomial.legendre.leggauss(order)
    return (points + 1.0) * 0.5, weights * 0.5

@lru_cache(maxsize=2048)
def local_spline(degree, pattern):
    """Cache the vector-valued local B-spline polynomial on one knot span."""

    return BSpline(np.asarray(pattern), np.eye(degree + 1), degree, extrapolate=False)

def axis_pattern(knots, first, degree, lower, upper):
    """Describe the local knot pattern in the cell's unit coordinates."""

    return tuple((knots[first : first + 2 * degree + 2] - lower) / (upper - lower))

@lru_cache(maxsize=4096)
def axis_template(degree, pattern, order, derivative):
    """Cache reference values or derivatives at tensor Gauss abscissae."""

    points, _ = gauss_rule(order)
    return local_spline(degree, pattern)(points, nu=derivative)

def axis_values(knots, first, degree, lower, upper, points, derivative=0):
    """Evaluate a physical-coordinate spline and its physical derivatives."""

    width = upper - lower
    pattern = axis_pattern(knots, first, degree, lower, upper)
    return local_spline(degree, pattern)((points - lower) / width, nu=derivative) / width**derivative

def tensor_values(space, cell, rows, points, derivative=(0, 0, 0)):
    """Evaluate the cell's nonzero fine-level tensor-product background basis."""

    degree = space.p
    bounds = space.cell_bounds(cell)
    first = rows.min(axis=0)
    axes = [
        axis_values(
            space.knots[cell[0]][axis],
            int(first[axis]),
            degree,
            bounds[axis, 0],
            bounds[axis, 1],
            points[:, axis],
            derivative[axis],
        )
        for axis in range(3)
    ]
    local = rows - first
    return axes[0][:, local[:, 0]] * axes[1][:, local[:, 1]] * axes[2][:, local[:, 2]]

def tensor_laplacian(space, cell, rows, points):
    """Evaluate the physical Laplacian of the local background splines."""

    return sum(tensor_values(space, cell, rows, points, derivative) for derivative in ((2, 0, 0), (0, 2, 0), (0, 0, 2)))

def contains_nucleus(bounds, nucleus):
    """Include every active cell whose closure contains the nucleus."""

    return bool(np.all(bounds[:, 0] <= nucleus) and np.all(nucleus <= bounds[:, 1]))

def duffy_rule(bounds, nucleus, order):
    """Integrate orthant-box tetrahedra with the full u-squared-v Jacobian."""

    abscissae, weights = gauss_rule(order)
    a, b, c = np.meshgrid(abscissae, abscissae, abscissae, indexing="ij")
    a, b, c = a.ravel(), b.ravel(), c.ravel()
    wa, wb, wc = np.meshgrid(weights, weights, weights, indexing="ij")
    jacobian_weights = (wa * wb * wc).ravel() * a**2 * b
    axes = []
    for lower, upper, coordinate in zip(bounds[:, 0], bounds[:, 1], nucleus):
        intervals = []
        if lower < coordinate:
            intervals.append((lower, coordinate))
        if coordinate < upper:
            intervals.append((coordinate, upper))
        axes.append(intervals)
    coordinates = np.column_stack((a, a * b, a * b * c))
    for intervals in product(*axes):
        box = np.asarray(intervals)
        widths = box[:, 1] - box[:, 0]
        signs = np.where(box[:, 0] == nucleus, 1.0, -1.0)
        for order_axes in permutations(range(3)):
            scaled = np.empty_like(coordinates)
            scaled[:, order_axes] = coordinates
            points = nucleus + scaled * (signs * widths)
            yield points, jacobian_weights * np.prod(widths)

def regular_axes(space, cell, rows, order):
    """Prepare cached tensor quadrature values for one regular active cell."""

    bounds = space.cell_bounds(cell)
    widths = bounds[:, 1] - bounds[:, 0]
    points, weights = gauss_rule(order)
    first = rows.min(axis=0)
    patterns = tuple(
        axis_pattern(space.knots[cell[0]][axis], int(first[axis]), space.p, bounds[axis, 0], bounds[axis, 1])
        for axis in range(3)
    )
    values = tuple(axis_template(space.p, pattern, order, 0) for pattern in patterns)
    second = tuple(
        axis_template(space.p, pattern, order, 2) / widths[axis] ** 2 for axis, pattern in enumerate(patterns)
    )
    physical = tuple(bounds[axis, 0] + widths[axis] * points for axis in range(3))
    grids = np.meshgrid(*physical, indexing="ij")
    xyz = np.stack(grids, axis=-1)
    tensor_weights = np.einsum("i,j,k->ijk", weights, weights, weights) * np.prod(widths)
    return values, second, xyz, tensor_weights
