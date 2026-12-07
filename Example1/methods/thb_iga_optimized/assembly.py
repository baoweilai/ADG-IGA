"""Assemble conforming THB Galerkin operators and full-basis residual indicators."""

from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .faces import flux_jump_integrals
from .quadrature import (
    axis_pattern,
    axis_template,
    contains_nucleus,
    duffy_rule,
    gauss_rule,
    regular_axes,
    tensor_laplacian,
    tensor_values,
)

@lru_cache(maxsize=64)
def einsum_plan(expression, shapes):
    """Reuse the same NumPy contraction plan for identical operand shapes."""

    arrays = tuple(np.empty(shape) for shape in shapes)
    return np.einsum_path(expression, *arrays, optimize=True)[0]

def tensor_einsum(expression, *arrays):
    "Apply the cached tensor contraction order."

    plan = einsum_plan(expression, tuple(array.shape for array in arrays))
    return np.einsum(expression, *arrays, optimize=plan)

def tensor_contract(values, axes):
    """Integrate a tensor grid using three small one-dimensional factors."""

    return tensor_einsum("ijk,ia,jb,kc->abc", values, *axes)

@lru_cache
def upper_triangle(count):
    """Cache the complete local symmetric assembly index template."""

    first, second = np.triu_indices(count)
    return first, second, first != second

@lru_cache
def pair_indices(degree, row_order):
    """Cache symmetric one-dimensional pair IDs in local tensor ordering."""

    count = degree + 1
    first, second, _ = upper_triangle(count)
    lookup = np.empty((count, count), dtype=int)
    lookup[first, second] = np.arange(first.size)
    lookup[second, first] = np.arange(first.size)
    local = np.column_stack(np.unravel_index(row_order, (count, count, count)))
    return tuple(lookup[local[:, axis, None], local[None, :, axis]] for axis in range(3))

@lru_cache(maxsize=2048)
def pair_template(degree, pattern, order):
    """Cache the symmetric basis products at the fixed tensor abscissae."""

    first, second, _ = upper_triangle(degree + 1)
    values = axis_template(degree, pattern, order, 0)
    return values[:, first] * values[:, second]

def tensor_order(rows, degree):
    "Identify cell-local tensor rows."

    local = rows - rows.min(axis=0)
    width = degree + 1
    return tuple((local[:, 0] * width + local[:, 1]) * width + local[:, 2])

def unit_extraction_rows(extraction):
    """Recognize exact unit-column restrictions or permutations of a tensor basis."""

    columns = np.arange(extraction.shape[1])
    rows = np.argmax(extraction, axis=0)
    if (
        np.count_nonzero(extraction) == len(columns)
        and np.all(extraction[rows, columns] == 1.0)
        and np.unique(rows).size == len(columns)
    ):
        return rows
    return None

class AssemblyBackend:
    """Reuse bounded local-integral caches while updating every THB extraction."""

    def __init__(self, config):
        self.regular_order = int(config["quadrature_order"])
        self.singular_order = int(config["singular_quadrature_order"])
        self.nucleus = np.asarray(config["nucleus"], dtype=float)
        self.charge = float(config["charge"])
        self.local_integrals = OrderedDict()
        self.tensor_integrals = OrderedDict()
        self.singular_templates = OrderedDict()
        self.local_cache_capacity = 256
        self.singular_cache_capacity = 8
        self.local_cache_limit_bytes = int(config["integral_cache_limit_mb"] * 1024**2)
        self.local_cache_bytes = 0
        self.block_cells = int(config["assembly_block_cells"])

    def _key(self, space, cell, rows):
        bounds = space.cell_bounds(cell)
        first = rows.min(axis=0)
        patterns = tuple(
            axis_pattern(space.knots[cell[0]][axis], int(first[axis]), space.p, bounds[axis, 0], bounds[axis, 1])
            for axis in range(3)
        )
        return (space.p, tuple(bounds.ravel()), patterns)

    def _singular_data(self, space, cell, rows, key):
        """Retain the eight nuclear-neighbor templates shared by solve and estimate."""

        if key in self.singular_templates:
            self.singular_templates.move_to_end(key)
            return self.singular_templates[key]
        data = []
        for points, weights in duffy_rule(space.cell_bounds(cell), self.nucleus, self.singular_order):
            values = tensor_values(space, cell, rows, points)
            laplacian = tensor_laplacian(space, cell, rows, points)
            potential = -self.charge / np.linalg.norm(points - self.nucleus, axis=1)
            data.append((values, laplacian, potential, weights))
        self.singular_templates[key] = data
        while len(self.singular_templates) > self.singular_cache_capacity:
            self.singular_templates.popitem(last=False)
        return data

    def _tensor_matrices(self, space, cell, rows, patterns):
        """Form exact K and M from one-dimensional p-plus-one Gauss products."""

        _, weights = gauss_rule(space.p + 1)
        widths = np.diff(space.cell_bounds(cell), axis=1).ravel()
        row_order = tensor_order(rows, space.p)
        key = (space.p, tuple(widths), patterns, row_order)
        if key in self.tensor_integrals:
            self.tensor_integrals.move_to_end(key)
            return self.tensor_integrals[key]
        mass = []
        stiffness = []
        for axis, pattern in enumerate(patterns):
            values = axis_template(space.p, pattern, space.p + 1, 0)
            derivatives = axis_template(space.p, pattern, space.p + 1, 1)
            mass.append(values.T @ (weights[:, None] * values) * widths[axis])
            stiffness.append(derivatives.T @ (weights[:, None] * derivatives) / widths[axis])
        matrix_m = np.kron(mass[0], np.kron(mass[1], mass[2]))
        matrix_k = 0.5 * sum(
            np.kron(
                stiffness[axis] if axis == 0 else mass[0],
                np.kron(stiffness[axis] if axis == 1 else mass[1], stiffness[axis] if axis == 2 else mass[2]),
            )
            for axis in range(3)
        )
        indices = np.ix_(row_order, row_order)
        result = matrix_k[indices], matrix_m[indices]
        self.tensor_integrals[key] = result
        while len(self.tensor_integrals) > self.local_cache_capacity:
            self.tensor_integrals.popitem(last=False)
        return result

    def _regular_potential(self, space, cell, rows, patterns):
        """Use symmetric one-dimensional basis-pair moment tensor contractions."""

        _, _, xyz, weights = regular_axes(space, cell, rows, self.regular_order)
        potential = -self.charge / np.linalg.norm(xyz - self.nucleus, axis=-1)
        pairs = tuple(pair_template(space.p, pattern, self.regular_order) for pattern in patterns)
        moments = tensor_contract(weights * potential, pairs)
        return moments[pair_indices(space.p, tensor_order(rows, space.p))]

    def _local(self, space, cell, rows):
        "Reuse fine-background integrals with matching geometry and knots."

        key = self._key(space, cell, rows)
        if key in self.local_integrals:
            self.local_integrals.move_to_end(key)
            return self.local_integrals[key]
        kinetic, mass = self._tensor_matrices(space, cell, rows, key[2])
        if contains_nucleus(space.cell_bounds(cell), self.nucleus):
            potential = np.zeros_like(mass)
            for values, _, external, weights in self._singular_data(space, cell, rows, key):
                potential += values.T @ ((weights * external)[:, None] * values)
        else:
            potential = self._regular_potential(space, cell, rows, key[2])
        result = kinetic, potential, mass
        self.local_integrals[key] = result
        self.local_cache_bytes += sum(matrix.nbytes for matrix in result)
        while (
            len(self.local_integrals) > self.local_cache_capacity
            or self.local_cache_bytes > self.local_cache_limit_bytes
        ):
            _, removed = self.local_integrals.popitem(last=False)
            self.local_cache_bytes -= sum(matrix.nbytes for matrix in removed)
        return result

    def assemble(self, space):
        """Assemble bounded symmetric COO batches with balanced sparse merges."""

        count = len(space.labels)
        partial_sums = []
        row_blocks, column_blocks = [], []
        value_blocks = [[], [], []]
        batch_size = 0
        block_count = 0

        def flush():
            nonlocal batch_size, block_count
            if not row_blocks:
                return
            row = np.concatenate(row_blocks)
            column = np.concatenate(column_blocks)
            batch = []
            for blocks in value_blocks:
                assembled = coo_matrix((np.concatenate(blocks), (row, column)), shape=(count, count)).tocsr()
                assembled.sum_duplicates()
                batch.append(assembled)
                blocks.clear()
            level = 0
            while level < len(partial_sums) and partial_sums[level] is not None:
                batch = [left + right for left, right in zip(partial_sums[level], batch)]
                partial_sums[level] = None
                level += 1
            if level == len(partial_sums):
                partial_sums.append(batch)
            else:
                partial_sums[level] = batch
            row_blocks.clear()
            column_blocks.clear()
            batch_size = 0
            block_count = 0

        for cell in space.cells:
            rows, ids, extraction = space.cell_data(cell)
            local_matrices = self._local(space, cell, rows)
            upper_i, upper_j, off_diagonal = upper_triangle(len(ids))
            row = np.concatenate((ids[upper_i], ids[upper_j[off_diagonal]])).astype(np.int32)
            column = np.concatenate((ids[upper_j], ids[upper_i[off_diagonal]])).astype(np.int32)
            row_blocks.append(row)
            column_blocks.append(column)
            unit_rows = unit_extraction_rows(extraction)
            restriction = np.ix_(unit_rows, unit_rows) if unit_rows is not None else None
            for index, local in enumerate(local_matrices):
                transformed = local[restriction] if restriction is not None else extraction.T @ local @ extraction
                values = transformed[upper_i, upper_j]
                value_blocks[index].append(np.concatenate((values, values[off_diagonal])))
            batch_size += row.size
            block_count += 1
            if batch_size >= 1_000_000 or block_count >= self.block_cells:
                flush()
        flush()
        matrices = [csr_matrix((count, count)) for _ in range(3)]
        for batch in reversed(partial_sums):
            if batch is not None:
                matrices = [left + right for left, right in zip(matrices, batch)]
        for matrix in matrices:
            matrix.eliminate_zeros()
        return tuple(matrices)

    def indicators(self, space, coefficients, eigenvalue):
        """Distribute volume residual and p1 kinetic flux jumps over full THB weights."""

        contributions = np.zeros(len(space.labels))
        diameters = np.zeros(len(space.labels))
        count = space.p + 1
        for cell in space.cells:
            rows, ids, extraction = space.cell_data(cell)
            bounds = space.cell_bounds(cell)
            diameters[ids] = np.maximum(diameters[ids], np.linalg.norm(np.diff(bounds, axis=1)))
            local_coefficients = extraction @ coefficients[ids]
            if contains_nucleus(bounds, self.nucleus):
                integral = np.zeros(len(rows))
                for values, laplacian, potential, weights in self._singular_data(
                    space, cell, rows, self._key(space, cell, rows)
                ):
                    field = values @ local_coefficients
                    residual = (eigenvalue - potential) * field + 0.5 * (laplacian @ local_coefficients)
                    integral += values.T @ (weights * residual**2)
            else:
                values, second, xyz, weights = regular_axes(space, cell, rows, self.regular_order)
                local = rows - rows.min(axis=0)
                tensor = np.zeros((count, count, count))
                tensor[local[:, 0], local[:, 1], local[:, 2]] = local_coefficients
                field = tensor_einsum("abc,ia,jb,kc->ijk", tensor, *values)
                laplacian = sum(
                    tensor_einsum(
                        "abc,ia,jb,kc->ijk",
                        tensor,
                        *(second[direction] if axis == direction else values[axis] for axis in range(3)),
                    )
                    for direction in range(3)
                )
                potential = -self.charge / np.linalg.norm(xyz - self.nucleus, axis=-1)
                residual = (eigenvalue - potential) * field + 0.5 * laplacian
                integral_tensor = tensor_contract(weights * residual**2, values)
                integral = integral_tensor[local[:, 0], local[:, 1], local[:, 2]]
            contributions[ids] += extraction.T @ integral
        indicators = contributions * diameters**2
        if space.p == 1:
            indicators += diameters * flux_jump_integrals(space, coefficients, self.regular_order)
        return indicators

def assemble(space, config):
    """Build full-space operators with a fresh numerical cache."""

    return AssemblyBackend(config).assemble(space)
