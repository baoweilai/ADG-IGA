"""Integrate function values and gradients on the common active cells."""

import numpy as np

from atom_adaptive.discretization.mesh import element_basis_ids
from IGA.dg_reference import axis_factors

def common_axes(first, second):
    """Intersect two patch boxes and merge their one-dimensional knot cuts."""

    lower = np.maximum(first.box[0::2], second.box[0::2])
    upper = np.minimum(first.box[1::2], second.box[1::2])
    if np.any(upper <= lower):
        return ()
    return tuple(
        np.union1d(
            np.concatenate(([lo, hi], first.nodes[axis][(first.nodes[axis] > lo) & (first.nodes[axis] < hi)])),
            second.nodes[axis][(second.nodes[axis] > lo) & (second.nodes[axis] < hi)],
        )
        for axis, (lo, hi) in enumerate(zip(lower, upper, strict=True))
    )

def axis_restrictions(patch, axis, cuts, order):
    "Tabulate each common interval."

    cells = np.searchsorted(patch.nodes[axis], (cuts[:-1] + cuts[1:]) / 2, side="right") - 1
    size = patch.cell_sizes[axis]
    offsets = (cuts[:-1] - patch.nodes[axis][cells]) / size
    widths = np.diff(cuts) / size
    factors = [
        axis_factors(
            (
                patch.degree,
                min(int(cell), patch.degree),
                min(int(patch.element_counts[axis]) - 1 - int(cell), patch.degree),
                round(float(offset), 13),
                round(float(width), 13),
                order,
            )
        )
        for cell, offset, width in zip(cells, offsets, widths, strict=True)
    ]
    return (cells, np.stack([factor[0] for factor in factors]), np.stack([factor[1] for factor in factors]) / size)

def tensor_field(patch, orbitals, indices, restrictions):
    """Gather coefficients and evaluate values and gradients in tensor batches."""

    cells = [data[0][index] for data, index in zip(restrictions, indices, strict=True)]
    first = cells[0] + patch.dof_shape[0] * (cells[1] + patch.dof_shape[1] * cells[2])
    offsets = element_basis_ids(patch, (0, 0, 0))
    coefficients = orbitals[patch.full_dofs[first[:, None] + offsets], 0].reshape(
        (-1, patch.degree + 1, patch.degree + 1, patch.degree + 1)
    )
    factors = [data[1][index] for data, index in zip(restrictions, indices, strict=True)]
    derivatives = [data[2][index] for data, index in zip(restrictions, indices, strict=True)]
    x = np.einsum("nai,nkji->nkja", factors[0], coefficients)
    dx = np.einsum("nai,nkji->nkja", derivatives[0], coefficients)
    xy = np.einsum("nbj,nkja->nkba", factors[1], x)
    dx_y = np.einsum("nbj,nkja->nkba", factors[1], dx)
    x_dy = np.einsum("nbj,nkja->nkba", derivatives[1], x)
    values = np.stack(
        (
            np.einsum("nck,nkba->ncba", factors[2], xy),
            np.einsum("nck,nkba->ncba", factors[2], dx_y),
            np.einsum("nck,nkba->ncba", factors[2], x_dy),
            np.einsum("nck,nkba->ncba", derivatives[2], xy),
        ),
        axis=1,
    )
    return values.reshape(len(first), 4, -1)

def volume_integrals(solution, reference):
    """Integrate active common cells with serial batched tensor contractions."""

    order = max(4, max(patch.degree for field in (solution, reference) for patch in field["patches"]) + 1)
    _, gauss_weights = np.polynomial.legendre.leggauss(order)
    unit_weights = np.kron(gauss_weights / 2, np.kron(gauss_weights / 2, gauss_weights / 2))
    total = np.zeros(8)
    for second in reference["patches"]:
        for first in solution["patches"]:
            axes = common_axes(first, second)
            if not axes:
                continue
            shape = tuple(len(axis) - 1 for axis in axes)
            widths = tuple(np.diff(axis) for axis in axes)
            restrictions_a = tuple(axis_restrictions(first, axis, cuts, order) for axis, cuts in enumerate(axes))
            restrictions_b = tuple(axis_restrictions(second, axis, cuts, order) for axis, cuts in enumerate(axes))
            for start in range(0, int(np.prod(shape)), 4096):
                indices = np.unravel_index(np.arange(start, min(start + 4096, int(np.prod(shape)))), shape, order="F")
                cells_a = tuple(data[0][index] for data, index in zip(restrictions_a, indices, strict=True))
                cells_b = tuple(data[0][index] for data, index in zip(restrictions_b, indices, strict=True))
                active = first.active_cells[cells_a] & second.active_cells[cells_b]
                if not np.any(active):
                    continue
                indices = tuple(index[active] for index in indices)
                volumes = widths[0][indices[0]] * widths[1][indices[1]] * widths[2][indices[2]]
                weights = volumes[:, None] * unit_weights
                a = tensor_field(first, solution["orbitals"], indices, restrictions_a)
                b = tensor_field(second, reference["orbitals"], indices, restrictions_b)
                total[:5] += [
                    np.sum(weights * a[:, 0] ** 2),
                    np.sum(weights * b[:, 0] ** 2),
                    np.sum(weights * a[:, 0] * b[:, 0]),
                    np.sum(weights * (a[:, 0] - b[:, 0]) ** 2),
                    np.sum(weights * (a[:, 0] + b[:, 0]) ** 2),
                ]
                total[5] += np.sum(weights[:, None, :] * (a[:, 1:] - b[:, 1:]) ** 2)
                total[6] += np.sum(weights[:, None, :] * (a[:, 1:] + b[:, 1:]) ** 2)
                total[7] += np.sum(volumes)
    return total
