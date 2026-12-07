"""Evaluate patch residuals, flux jumps, and the patchwise Doerfler marking set."""

from functools import lru_cache
from itertools import product

import bootstrap
import numpy as np

from atom_adaptive.discretization.bspline import tensor_basis_laplacian_on_cell, tensor_basis_on_cell
from atom_adaptive.discretization.mesh import element_basis_ids, make_patch
from atom_adaptive.discretization.quadrature import build_duffy_box_volume_rule, tensor_product_rule

@lru_cache(maxsize=320)
def regular_template(degree, counts, cell, order):
    """Tabulate residual quadrature once on a unit tensor patch."""

    patch = make_patch(0, (0, 0, 0), np.array([0.0, 1.0] * 3), counts, degree, 0)
    box = np.array([x for i, count in zip(cell, counts, strict=True) for x in (i / count, (i + 1) / count)])
    points, weights = tensor_product_rule(box, order)
    basis, _, second, ids = tensor_basis_on_cell(patch, cell, points)
    return points, weights, basis, second, ids

def evaluate(patch, coefficients, points):
    """Evaluate values and gradients with deterministic one-sided cell ownership."""

    cells = np.column_stack(
        [
            np.clip(np.searchsorted(patch.nodes[a], points[:, a], side="right") - 1, 0, patch.element_counts[a] - 1)
            for a in range(3)
        ]
    )
    result = np.empty((len(points), 4))
    if patch.degree == 1:
        unit = (points - np.column_stack([patch.nodes[a][cells[:, a]] for a in range(3)])) / patch.cell_sizes
        factors = [np.column_stack((1 - unit[:, a], unit[:, a])) for a in range(3)]
        derivatives = [np.broadcast_to(np.array([-1.0, 1.0]) / patch.cell_sizes[a], (len(points), 2)) for a in range(3)]
        first = cells[:, 0] + patch.dof_shape[0] * (cells[:, 1] + patch.dof_shape[1] * cells[:, 2])
        offsets = element_basis_ids(patch, (0, 0, 0))
        local = coefficients[patch.full_dofs[first[:, None] + offsets], 0].reshape(-1, 2, 2, 2)
        result[:, 0] = np.einsum("ni,nj,nk,nkji->n", *factors, local)
        for axis in range(3):
            selected = factors.copy()
            selected[axis] = derivatives[axis]
            result[:, axis + 1] = np.einsum("ni,nj,nk,nkji->n", *selected, local)
        return result
    shape = tuple(patch.element_counts)
    keys = np.ravel_multi_index(cells.T, shape)
    for key in np.unique(keys):
        selected = keys == key
        cell = tuple(np.unravel_index(key, shape))
        values, gradient, _, ids = tensor_basis_on_cell(patch, cell, points[selected])
        local = coefficients[patch.full_dofs[ids], 0]
        result[selected, 0] = values @ local
        result[selected, 1:] = np.einsum("qia,i->qa", gradient, local)
    return result

def face_rule(first, second, axis, fixed, bounds, order):
    """Integrate on the knot union of two nonmatching trace meshes."""

    tangents = [i for i in range(3) if i != axis]
    cuts = []
    for tangent, (lo, hi) in zip(tangents, bounds, strict=True):
        grid = np.union1d(first.nodes[tangent], second.nodes[tangent])
        cuts.append(np.concatenate(([lo], grid[(grid > lo) & (grid < hi)], [hi])))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    first_index, second_index = np.meshgrid(np.arange(order), np.arange(order), indexing="ij")
    for i, j in product(range(len(cuts[0]) - 1), range(len(cuts[1]) - 1)):
        lower = np.array([cuts[0][i], cuts[1][j]])
        width = np.array([cuts[0][i + 1], cuts[1][j + 1]]) - lower
        points = np.full((order * order, 3), fixed)
        points[:, tangents[0]] = lower[0] + width[0] * (nodes[first_index.ravel()] + 1) / 2
        points[:, tangents[1]] = lower[1] + width[1] * (nodes[second_index.ravel()] + 1) / 2
        quad = np.prod(width) * (weights[first_index] * weights[second_index]).ravel() / 4
        yield points, quad

def face_batch(first, second, axis, fixed, bounds, order):
    """Evaluate all common face cells in one coefficient contraction batch."""

    rules = tuple(face_rule(first, second, axis, fixed, bounds, order))
    return np.vstack([rule[0] for rule in rules]), np.concatenate([rule[1] for rule in rules])

def indicators(solution, eigenvalue, config, topology):
    """Use the Coulomb residual and diffusion-flux jump on every relevant face."""

    patches, coefficients = solution["patches"], solution["orbitals"]
    volume = np.zeros(len(patches))
    flux = np.zeros(len(patches))
    order = max(4, config.p + 1)
    for k, patch in enumerate(patches):
        lengths = patch.box[1::2] - patch.box[0::2]
        counts = tuple(patch.element_counts)
        h = float(np.max(patch.cell_sizes))
        for cell in product(*(range(count) for count in counts)):
            unit_points, unit_weights, basis, second, ids = regular_template(config.p, counts, cell, order)
            points = patch.box[0::2] + lengths * unit_points
            weights = np.prod(lengths) * unit_weights
            lower = patch.box[0::2] + patch.cell_sizes * cell
            upper = lower + patch.cell_sizes
            if np.all(lower <= 0) and np.all(upper >= 0):
                box = np.column_stack((lower, upper)).ravel()
                points, weights, _ = build_duffy_box_volume_rule(box, np.zeros(3), config.singular_quadrature_order)
                basis, local_lap, ids = tensor_basis_laplacian_on_cell(patch, cell, points)
            else:
                local_lap = np.sum(second / lengths**2, axis=2)
            values = coefficients[patch.full_dofs[ids], 0]
            residual = (eigenvalue + 1 / np.linalg.norm(points, axis=1)) * (basis @ values)
            residual += 0.5 * (local_lap @ values)
            volume[k] += h**2 * np.dot(weights, residual**2)
        if config.p == 1:
            for axis, cut in ((axis, cut) for axis in range(3) for cut in range(1, int(patch.element_counts[axis]))):
                tangents = [i for i in range(3) if i != axis]
                bounds = patch.box.reshape(3, 2)[tangents]
                fixed = float(patch.nodes[axis][cut])
                points, weights = face_batch(patch, patch, axis, fixed, bounds, order)
                left, right = points.copy(), points.copy()
                left[:, axis] = np.nextafter(fixed, -np.inf)
                right[:, axis] = np.nextafter(fixed, np.inf)
                jump = 0.5 * (
                    evaluate(patch, coefficients, left)[:, axis + 1] - evaluate(patch, coefficients, right)[:, axis + 1]
                )
                flux[k] += patch.cell_sizes[axis] * np.dot(weights, jump**2)
    for i, j, axis, fixed, bounds in topology:
        first, second = patches[i], patches[j]
        points, weights = face_batch(first, second, axis, fixed, bounds, order)
        jump = 0.5 * (
            evaluate(first, coefficients, points)[:, axis + 1] - evaluate(second, coefficients, points)[:, axis + 1]
        )
        integral = np.dot(weights, jump**2)
        flux[i] += 0.5 * first.cell_sizes[axis] * integral
        flux[j] += 0.5 * second.cell_sizes[axis] * integral
    return volume + flux, float(np.sqrt(np.sum(volume))), float(np.sqrt(np.sum(flux)))

def mark(indicators_squared, theta):
    """Take the shortest descending prefix meeting the patchwise bulk criterion."""

    order = np.argsort(-indicators_squared, kind="stable")
    count = int(np.searchsorted(np.cumsum(indicators_squared[order]), theta * np.sum(indicators_squared))) + 1
    return order[:count]
