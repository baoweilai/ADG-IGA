"""Integrate phase-aligned broken H1 errors on the dyadic common refinement."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

from atom_adaptive.discretization.bspline import bspline_local_values, open_uniform_knots
from atom_adaptive.discretization.mesh import active_cell_geometry, element_basis_ids

class DyadicTree:
    "Index active volume cells and interface rectangles."

    def __init__(self, grid, dimensions):
        self.grid = np.asarray(grid, dtype=np.float64)
        self.grid_widths = np.diff(self.grid)
        self.dimensions = dimensions
        self.leaves = {}
        self.nodes = set()
        self.roots = set()

    def insert(self, bounds, payload, prefix=()):
        "Insert one dyadic cell into the geometry index."

        self.insert_many(np.asarray(bounds)[None], (payload,), prefix)

    def insert_many(self, bounds, payloads, prefix=()):
        """Index the active dyadic cells."""

        midpoint = bounds.mean(axis=2)
        base = np.searchsorted(self.grid, midpoint, side="right") - 1
        lower = self.grid[base]
        widths = self.grid_widths[base]
        sizes = bounds[:, :, 1] - bounds[:, :, 0]
        depths = np.rint(np.log2(widths / sizes)).astype(int)
        indices = np.rint((bounds[:, :, 0] - lower) / sizes).astype(int)
        for cell_base, cell_depth, cell_index, payload in zip(base, depths[:, 0], indices, payloads, strict=True):
            root = (*prefix, *(int(x) for x in cell_base))
            depth = int(cell_depth)
            index = tuple(int(x) for x in cell_index)
            key = (root, depth, index)
            self.leaves[key] = payload
            self.roots.add(root)
            while key not in self.nodes:
                self.nodes.add(key)
                if depth == 0:
                    break
                depth -= 1
                index = tuple(x // 2 for x in index)
                key = (root, depth, index)

def common_cells(first, second):
    """Yield each common-refinement cell exactly once, including one-sided faces."""

    dimension = first.dimensions
    children = tuple(product((0, 1), repeat=dimension))

    def visit(root, base_lower, base_sizes, depth, index, left, right):
        key = (root, depth, index)
        left = first.leaves.get(key, left)
        right = second.leaves.get(key, right)
        left_branch = left is None and key in first.nodes
        right_branch = right is None and key in second.nodes
        if not left_branch and not right_branch:
            if left is not None or right is not None:
                sizes = base_sizes / 2**depth
                lower = base_lower + np.array(index) * sizes
                yield np.column_stack((lower, lower + sizes)), left, right, root
            return
        for child in children:
            selected = tuple(2 * x + offset for x, offset in zip(index, child, strict=True))
            yield from visit(root, base_lower, base_sizes, depth + 1, selected, left, right)

    for root in sorted(first.roots | second.roots):
        base = np.array(root[-dimension:])
        yield from visit(root, first.grid[base], first.grid_widths[base], 0, (0,) * dimension, None, None)

def volume_tree(solution, grid):
    """Collect polynomial restrictions of all active volume cells."""

    tree = DyadicTree(grid, 3)
    for patch in solution["patches"]:
        coordinates, boxes = active_cell_geometry(patch, "F")
        payloads = [
            (patch, tuple(int(axis[ordinal]) for axis in coordinates), solution["orbitals"])
            for ordinal in range(len(boxes))
        ]
        tree.insert_many(boxes.reshape(-1, 3, 2), payloads)
    return tree

@lru_cache(maxsize=8192)
def axis_factors(key):
    """Cache scale-free open-knot polynomials on one common subinterval."""

    degree, left, right, offset, width, order = key
    count = left + right + 1
    nodes, weights = np.polynomial.legendre.leggauss(order)
    coordinates = (left + offset + width * (nodes + 1) / 2) / count
    values, first, _ = bspline_local_values(
        open_uniform_knots(count, degree), degree, np.arange(left, left + degree + 1), coordinates, derivative_order=1
    )
    return values, first / count, weights / 2

def restriction(payload, bounds, order):
    "Restrict one polynomial cell to the common integration box."

    patch, cell, orbitals = payload
    keys = []
    for axis in range(3):
        size = patch.cell_sizes[axis]
        offset = (bounds[axis, 0] - patch.nodes[axis][cell[axis]]) / size
        width = (bounds[axis, 1] - bounds[axis, 0]) / size
        keys.append(
            (
                patch.degree,
                min(cell[axis], patch.degree),
                min(int(patch.element_counts[axis]) - 1 - cell[axis], patch.degree),
                round(float(offset), 13),
                round(float(width), 13),
                order,
            )
        )
    ids = element_basis_ids(patch, cell)
    coefficients = orbitals[patch.full_dofs[ids], 0].reshape((patch.degree + 1,) * 3)
    return tuple(keys), coefficients, patch.cell_sizes

def field_values(coefficients, factors):
    "Evaluate batched tensor coefficients."

    values = np.einsum("ai,nkji->nkja", factors[0], coefficients)
    values = np.einsum("bj,nkja->nkba", factors[1], values)
    return np.einsum("ck,nkba->ncba", factors[2], values).reshape(len(coefficients), -1)

def volume_sums(batch):
    """Accumulate both sign choices and the mass inner product on exact overlaps."""

    groups = defaultdict(list)
    for bounds, left, right, _ in batch:
        order = max(left[0].degree, right[0].degree) + 1
        first = restriction(left, bounds, order)
        second = restriction(right, bounds, order)
        groups[(first[0], second[0])].append((first, second, np.prod(np.diff(bounds, axis=1))))
    total = np.zeros(8)
    for (keys_a, keys_b), items in groups.items():
        factors_a = [axis_factors(key) for key in keys_a]
        factors_b = [axis_factors(key) for key in keys_b]
        coefficients_a = np.stack([item[0][1] for item in items])
        coefficients_b = np.stack([item[1][1] for item in items])
        values_a = field_values(coefficients_a, [x[0] for x in factors_a])
        values_b = field_values(coefficients_b, [x[0] for x in factors_b])
        unit_weights = np.kron(factors_a[2][2], np.kron(factors_a[1][2], factors_a[0][2]))
        weights = np.array([item[2] for item in items])[:, None] * unit_weights
        total[:5] += [
            np.sum(weights * values_a**2),
            np.sum(weights * values_b**2),
            np.sum(weights * values_a * values_b),
            np.sum(weights * (values_a - values_b) ** 2),
            np.sum(weights * (values_a + values_b) ** 2),
        ]
        for axis in range(3):
            first = [x[0] for x in factors_a]
            second = [x[0] for x in factors_b]
            first[axis] = factors_a[axis][1]
            second[axis] = factors_b[axis][1]
            gradient_a = field_values(coefficients_a, first) / np.array([item[0][2][axis] for item in items])[:, None]
            gradient_b = field_values(coefficients_b, second) / np.array([item[1][2][axis] for item in items])[:, None]
            total[5] += np.sum(weights * (gradient_a - gradient_b) ** 2)
            total[6] += np.sum(weights * (gradient_a + gradient_b) ** 2)
        total[7] += np.sum([item[2] for item in items])
    return total

def integrate_batches(cells, function, length):
    """Bound temporary quadrature storage independently of the mesh size."""

    sums = np.zeros(length)
    batch = []
    for cell in cells:
        batch.append(cell)
        if len(batch) == 256:
            sums += function(batch)
            batch.clear()
    if batch:
        sums += function(batch)
    return sums

def reference_error(solution, grid, prepared):
    """Measure L2 and broken-gradient differences after sign alignment."""
    first = volume_tree(solution, grid)
    volume = integrate_batches(common_cells(first, prepared), volume_sums, 8)
    choice = 0 if volume[2] >= 0 else 1
    l2_squared = float(volume[3 + choice])
    gradient_sq = float(volume[5 + choice])
    return {
        "dg_error": float(np.sqrt(l2_squared + gradient_sq)),
        "l2_error": float(np.sqrt(l2_squared)),
        "gradient_error": float(np.sqrt(gradient_sq)),
    }
