"""Integrate conforming C0 flux jumps on actual THB interior face pieces."""

from itertools import product

import numpy as np

from .quadrature import gauss_rule, tensor_values

def _face_descendants(space, cell, axis):
    "Visit descendants touching the negative cell face."

    level, *indices = cell
    indices = tuple(indices)
    if indices in space.active[level]:
        yield cell
        return
    choices = [
        (2 * index,) if direction == axis else (2 * index, 2 * index + 1) for direction, index in enumerate(indices)
    ]
    for child in product(*choices):
        yield from _face_descendants(space, (level + 1, *child), axis)

def interior_faces(space):
    """Yield each interior face once, splitting coarse/fine faces locally."""

    for left in space.cells:
        level, *indices = left
        shape = space._shape(level)
        for axis in range(3):
            if indices[axis] == shape[axis] - 1:
                continue
            neighbor = list(indices)
            neighbor[axis] += 1
            adjacent = None
            for coarse in range(level, -1, -1):
                ancestor = tuple(index // 2 ** (level - coarse) for index in neighbor)
                if ancestor in space.active[coarse]:
                    adjacent = (coarse, *ancestor)
                    break
            if adjacent is not None:
                yield left, adjacent, axis
            else:
                for right in _face_descendants(space, (level, *neighbor), axis):
                    yield left, right, axis

def face_rule(space, left, right, axis, order):
    """Return physical Gauss points and area weights on one face piece."""

    left_bounds = space.cell_bounds(left)
    right_bounds = space.cell_bounds(right)
    tangential = [direction for direction in range(3) if direction != axis]
    lower = np.maximum(left_bounds[:, 0], right_bounds[:, 0])
    upper = np.minimum(left_bounds[:, 1], right_bounds[:, 1])
    abscissae, weights = gauss_rule(order)
    first, second = np.meshgrid(abscissae, abscissae, indexing="ij")
    points = np.empty((order**2, 3))
    points[:, axis] = left_bounds[axis, 1]
    for direction, coordinates in zip(tangential, (first, second)):
        points[:, direction] = lower[direction] + (upper[direction] - lower[direction]) * coordinates.ravel()
    area = np.prod(upper[tangential] - lower[tangential])
    return points, np.outer(weights, weights).ravel() * area

def flux_jump_integrals(space, coefficients, order):
    """Distribute integral of squared kinetic flux jump over the full THB trace."""

    integrals = np.zeros(len(space.labels))
    for left, right, axis in interior_faces(space):
        points, weights = face_rule(space, left, right, axis, order)
        left_rows, left_ids, left_extraction = space.cell_data(left)
        right_rows, right_ids, right_extraction = space.cell_data(right)
        derivative = tuple(int(direction == axis) for direction in range(3))
        left_local = left_extraction @ coefficients[left_ids]
        right_local = right_extraction @ coefficients[right_ids]
        left_gradient = tensor_values(space, left, left_rows, points, derivative) @ left_local
        right_gradient = tensor_values(space, right, right_rows, points, derivative) @ right_local
        jump = 0.5 * (left_gradient - right_gradient)
        values = tensor_values(space, left, left_rows, points)
        integrals[left_ids] += left_extraction.T @ (values.T @ (weights * jump**2))
    return integrals
