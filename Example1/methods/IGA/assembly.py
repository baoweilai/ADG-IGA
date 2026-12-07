"Assemble fixed tensor-product meshes."

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from atom_adaptive.discretization.assembly import _block_diagonal_csc, _tensor_template, singular_coulomb_matrix
from atom_adaptive.discretization.bspline import bspline_local_values, bspline_trace
from atom_adaptive.discretization.quadrature import gauss_legendre_rule

from IGA.mesh import apply_axis

@dataclass(frozen=True)
class Operators:
    """Retain one shifted sparse matrix and matrix-free tensor mass factors."""

    shifted: object
    mass: object
    hamiltonian: object
    trace_flags: np.ndarray

def tensor_kron(first, second):
    "Form sorted CSC Kronecker products."

    first = first.tocsc()
    second = second.tocsc()
    sizes = np.multiply.outer(np.diff(first.indptr), np.diff(second.indptr)).ravel()
    indptr = np.empty(sizes.size + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(sizes, out=indptr[1:])
    rows = first.shape[0] * second.shape[0]
    dtype = np.int32 if rows < 2**31 else np.int64
    indices = np.empty(indptr[-1], dtype=dtype)
    data = np.empty(indptr[-1])
    for column in range(first.shape[1]):
        start, stop = first.indptr[column : column + 2]
        width = stop - start
        if width == 0:
            continue
        counts = np.diff(second.indptr)
        selected = np.repeat(np.arange(second.shape[1]), width * counts)
        local = np.arange(selected.size) - np.repeat(np.cumsum(width * counts) - width * counts, width * counts)
        first_ids = start + local // counts[selected]
        second_ids = second.indptr[selected] + local % counts[selected]
        target = slice(indptr[column * second.shape[1]], indptr[(column + 1) * second.shape[1]])
        indices[target] = first.indices[first_ids] * second.shape[0] + second.indices[second_ids]
        data[target] = first.data[first_ids] * second.data[second_ids]
    return sparse.csc_matrix((data, indices, indptr), shape=(rows, sizes.size))

@lru_cache(maxsize=64)
def axis_operators(count, degree, length, order):
    """Assemble one-dimensional mass and derivative Gram matrices."""

    from atom_adaptive.discretization.bspline import open_uniform_knots

    knots = open_uniform_knots(count, degree)
    points, weights = gauss_legendre_rule(order)
    rows, columns, masses, derivatives = [], [], [], []
    cell_size = length / count
    for cell in range(count):
        ids = np.arange(cell, cell + degree + 1)
        coordinates = (cell + (points + 1) / 2) / count
        basis, first, _ = bspline_local_values(knots, degree, ids, coordinates, 1)
        weighted = cell_size * weights / 2
        masses.append((basis.T @ (weighted[:, None] * basis)).ravel())
        derivatives.append((first.T @ (weighted[:, None] * first) / length**2).ravel())
        rows.append(np.repeat(ids, ids.size))
        columns.append(np.tile(ids, ids.size))
    shape = (count + degree,) * 2
    pattern = (np.concatenate(rows), np.concatenate(columns))
    mass = sparse.coo_matrix((np.concatenate(masses), pattern), shape=shape).tocsc()
    derivative = sparse.coo_matrix((np.concatenate(derivatives), pattern), shape=shape).tocsc()
    return mass, derivative

def patch_tensor_operators(space, config):
    """Assemble kinetic and shift terms on the tensor free-DOF stencil once."""

    patch = space.patch
    factors = []
    ratios = []
    for axis, ids in enumerate(space.axes):
        length = float(patch.box[2 * axis + 1] - patch.box[2 * axis])
        mass, derivative = axis_operators(
            int(patch.element_counts[axis]), patch.degree, length, config.quadrature_order
        )
        mass = mass[ids][:, ids].tocsc()
        derivative = derivative[ids][:, ids].tocsc()
        factors.append(mass)
        dense = mass.toarray()
        ratio = np.zeros_like(dense)
        np.divide(derivative.toarray(), dense, out=ratio, where=dense != 0)
        ratios.append(ratio)
    matrix = tensor_kron(factors[2], tensor_kron(factors[1], factors[0]))
    shape = np.array([len(ids) for ids in space.axes])
    for first in range(0, matrix.shape[1], 512):
        stop = min(matrix.shape[1], first + 512)
        columns = np.repeat(np.arange(first, stop), np.diff(matrix.indptr[first : stop + 1]))
        target = slice(matrix.indptr[first], matrix.indptr[stop])
        rows = matrix.indices[target]
        row_axes = (rows % shape[0], rows // shape[0] % shape[1], rows // (shape[0] * shape[1]))
        col_axes = (columns % shape[0], columns // shape[0] % shape[1], columns // (shape[0] * shape[1]))
        values = sum(ratio[r, c] for ratio, r, c in zip(ratios, row_axes, col_axes, strict=True))
        matrix.data[target] *= 0.5 * values - config.preconditioner_shift
    return matrix, tuple(factors)

def potential_batches(patch):
    """Group translated cells by spline boundary patterns, in bounded batches."""

    axis_groups = []
    for count in patch.element_counts:
        groups = {}
        for cell in range(int(count)):
            key = (min(cell, patch.degree), min(int(count) - cell - 1, patch.degree))
            groups.setdefault(key, []).append(cell)
        axis_groups.append(tuple(np.asarray(cells) for cells in groups.values()))
    for groups in product(*axis_groups):
        length = int(np.prod([len(group) for group in groups]))
        for start in range(0, length, 64):
            selected = np.arange(start, min(start + 64, length))
            coordinates = np.unravel_index(selected, tuple(len(group) for group in groups))
            yield np.column_stack([group[ids] for group, ids in zip(groups, coordinates, strict=True)])

def stencil_positions(matrix, columns, rows, shape, degree):
    """Locate entries arithmetically in the sorted tensor CSC stencil."""

    lower = np.maximum(columns - degree, 0)
    upper = np.minimum(columns + degree + 1, shape)
    widths = upper - lower
    offsets = rows - lower
    position = offsets[..., 0] + widths[..., 0] * (offsets[..., 1] + widths[..., 1] * offsets[..., 2])
    linear = columns[..., 0] + shape[0] * (columns[..., 1] + shape[1] * columns[..., 2])
    return matrix.indptr[linear] + position

def add_coulomb(matrix, space, config, templates):
    "Integrate regular and Duffy potential contributions."

    patch = space.patch
    shape = np.array([len(ids) for ids in space.axes])
    origin = np.array([ids[0] for ids in space.axes])
    offsets = np.array(list(product(range(patch.degree + 1), repeat=3)))[:, ::-1]
    sizes = patch.cell_sizes
    volume = float(np.prod(sizes))
    singular_points, singular_weights = gauss_legendre_rule(config.singular_quadrature_order)
    for cells in potential_batches(patch):
        exemplar = tuple(cells[0])
        lower = patch.box[0::2] + cells * sizes
        box = np.column_stack((lower[0], lower[0] + sizes)).reshape(-1)
        key = (
            patch.degree,
            tuple(patch.element_counts),
            tuple(sizes),
            tuple(
                (min(int(cell), patch.degree), min(int(size) - int(cell) - 1, patch.degree))
                for cell, size in zip(exemplar, patch.element_counts, strict=True)
            ),
        )
        if key not in templates:
            templates[key] = _tensor_template(patch, exemplar, box, config.quadrature_order, {})
        template = templates[key]
        coordinates = lower[:, None] + sizes * template.point_offsets
        distances = np.linalg.norm(coordinates, axis=2)
        weighted = -volume * template.weights[None] / distances
        order = config.quadrature_order
        weighted = weighted.reshape(len(cells), order, order, order).transpose(0, 3, 2, 1)
        values = np.einsum("nabc,ap->nbcp", weighted, template.pair_x, optimize=True)
        values = np.einsum("nbcp,bq->ncpq", values, template.pair_y, optimize=True)
        values = np.einsum("ncpq,cr->npqr", values, template.pair_z, optimize=True)
        entries = values[:, template.axis_pairs[0], template.axis_pairs[1], template.axis_pairs[2]]
        singular = np.all((lower <= 0) & (lower + sizes >= 0), axis=1)
        for index in np.flatnonzero(singular):
            cell_box = np.column_stack((lower[index], lower[index] + sizes)).reshape(-1)
            full = singular_coulomb_matrix(
                patch,
                tuple(cells[index]),
                cell_box,
                config.centers[0],
                config.charges[0],
                singular_points,
                singular_weights,
            )
            entries[index] = full[template.local_rows, template.local_columns]
        ids = cells[:, None] + offsets[None] - origin
        rows = ids[:, template.local_rows]
        columns = ids[:, template.local_columns]
        keep = np.all((rows >= 0) & (rows < shape) & (columns >= 0) & (columns < shape), axis=2)
        positions = stencil_positions(matrix, columns[keep], rows[keep], shape, patch.degree)
        np.add.at(matrix.data, positions, entries[keep])
        off_diagonal = keep & (template.local_rows != template.local_columns)[None]
        positions = stencil_positions(matrix, rows[off_diagonal], columns[off_diagonal], shape, patch.degree)
        np.add.at(matrix.data, positions, entries[off_diagonal])

@lru_cache
def cross_mass(count_a, count_b, degree, length, order):
    """Integrate nonmatching tangential factors on their exact knot union."""

    from atom_adaptive.discretization.bspline import open_uniform_knots

    knots_a = open_uniform_knots(count_a, degree)
    knots_b = open_uniform_knots(count_b, degree)
    grid = np.union1d(np.linspace(0, 1, count_a + 1), np.linspace(0, 1, count_b + 1))
    points, weights = gauss_legendre_rule(order)
    rows, columns, data = [], [], []
    for lower, upper in zip(grid[:-1], grid[1:], strict=True):
        midpoint = (lower + upper) / 2
        ids_a = np.arange(
            min(int(midpoint * count_a), count_a - 1), min(int(midpoint * count_a), count_a - 1) + degree + 1
        )
        ids_b = np.arange(
            min(int(midpoint * count_b), count_b - 1), min(int(midpoint * count_b), count_b - 1) + degree + 1
        )
        coordinates = lower + (upper - lower) * (points + 1) / 2
        first = bspline_local_values(knots_a, degree, ids_a, coordinates, 0)[0]
        second = bspline_local_values(knots_b, degree, ids_b, coordinates, 0)[0]
        gram = first.T @ ((length * (upper - lower) * weights / 2)[:, None] * second)
        rows.append(np.repeat(ids_a, ids_b.size))
        columns.append(np.tile(ids_b, ids_a.size))
        data.append(gram.ravel())
    return sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
        shape=(count_a + degree, count_b + degree),
    ).tocsc()

def adjacent_pairs(spaces):
    "Match the fixed patch boxes."

    for first, second in product(spaces, repeat=2):
        if first.offset >= second.offset:
            continue
        for axis in range(3):
            a, b = first.patch, second.patch
            tangents = [i for i in range(3) if i != axis]
            if a.box[2 * axis + 1] == b.box[2 * axis] and all(
                np.array_equal(a.box[2 * i : 2 * i + 2], b.box[2 * i : 2 * i + 2]) for i in tangents
            ):
                yield first, second, axis

def normal_vectors(space, axis, side):
    """Use exact endpoint trace flags and physical normal derivatives."""

    patch = space.patch
    count = int(patch.element_counts[axis])
    cell = count - 1 if side else 0
    value, derivative, _, _ = bspline_trace(count, patch.degree, cell, side)
    trace = np.zeros(int(patch.dof_shape[axis]))
    normal = np.zeros_like(trace)
    selected = slice(cell, cell + patch.degree + 1)
    trace[selected] = value
    normal[selected] = derivative / (patch.box[2 * axis + 1] - patch.box[2 * axis])
    return trace[space.axes[axis]], normal[space.axes[axis]]

def interface_block(first, second, axis, normal, order):
    """Compose a whole fixed-patch face from two tangential Gram matrices."""

    factors = []
    for tangent in range(3):
        if tangent == axis:
            factors.append(sparse.csc_matrix(normal))
            continue
        a, b = first.patch, second.patch
        length = float(a.box[2 * tangent + 1] - a.box[2 * tangent])
        factor = cross_mass(int(a.element_counts[tangent]), int(b.element_counts[tangent]), a.degree, length, order)
        factors.append(factor[first.axes[tangent]][:, second.axes[tangent]])
    return tensor_kron(factors[2], tensor_kron(factors[1], factors[0]))

def assemble_interfaces(spaces, config, size):
    "Build the SIPDG flux and penalty on fixed patch faces."

    rows, columns, values = [], [], []
    flags = np.zeros(size, dtype=bool)
    faces = 0
    for first, second, axis in adjacent_pairs(spaces):
        faces += 1
        vi, di = normal_vectors(first, axis, 1)
        vj, dj = normal_vectors(second, axis, 0)
        penalty = config.penalty_constant * (1 / first.patch.cell_sizes[axis] + 1 / second.patch.cell_sizes[axis])
        normal_ii = penalty * np.outer(vi, vi) - 0.25 * (np.outer(vi, di) + np.outer(di, vi))
        normal_jj = penalty * np.outer(vj, vj) + 0.25 * (np.outer(vj, dj) + np.outer(dj, vj))
        normal_ij = -penalty * np.outer(vi, vj) - 0.25 * np.outer(vi, dj) + 0.25 * np.outer(di, vj)
        blocks = ((first, first, normal_ii), (second, second, normal_jj), (first, second, normal_ij))
        for left, right, normal in blocks:
            block = interface_block(left, right, axis, normal, config.quadrature_order).tocoo()
            rows.append(block.row + left.offset)
            columns.append(block.col + right.offset)
            values.append(block.data)
            if left is not right:
                rows.append(block.col + right.offset)
                columns.append(block.row + left.offset)
                values.append(block.data)
        for space, trace in ((first, vi), (second, vj)):
            shape = tuple(reversed([len(ids) for ids in space.axes]))
            mask_shape = [1, 1, 1]
            mask_shape[2 - axis] = len(trace)
            mask = np.broadcast_to((trace != 0).reshape(mask_shape), shape).reshape(-1)
            flags[space.offset : space.offset + space.size] |= mask
    if not values:
        return sparse.csc_matrix((size, size)), flags, faces
    interface = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(size, size)
    ).tocsc()
    interface.eliminate_zeros()
    return interface, flags, faces

class TensorMass(LinearOperator):
    "Apply the mass operator through one-dimensional factors."

    def __init__(self, spaces, factors):
        self.spaces = spaces
        self.factors = factors
        size = sum(space.size for space in spaces)
        super().__init__(dtype=np.float64, shape=(size, size))

    def _matmat(self, values):
        result = np.empty_like(values, dtype=float)
        for space, factors in zip(self.spaces, self.factors, strict=True):
            selected = slice(space.offset, space.offset + space.size)
            shape = tuple(reversed([len(ids) for ids in space.axes]))
            block = values[selected].reshape((*shape, values.shape[1]))
            for axis, factor in enumerate(factors):
                block = apply_axis(factor, block, 2 - axis)
            result[selected] = block.reshape(space.size, values.shape[1])
        return result

    def _matvec(self, values):
        return self._matmat(np.asarray(values).reshape(-1, 1))[:, 0]

class Hamiltonian(LinearOperator):
    """Recover the physical operator A = (A-tau M) + tau M."""

    def __init__(self, shifted, mass, shift):
        self.shifted, self.mass, self.shift = shifted, mass, shift
        super().__init__(dtype=np.float64, shape=shifted.shape)

    def _matmat(self, values):
        return self.shifted @ values + self.shift * (self.mass @ values)

    def _matvec(self, values):
        return self._matmat(np.asarray(values).reshape(-1, 1))[:, 0]

def assemble(spaces, config):
    """Store the shifted operator for Jacobi or trace-block DG."""

    blocks, factors = [], []
    templates = {}
    for space in spaces:
        matrix, mass = patch_tensor_operators(space, config)
        add_coulomb(matrix, space, config, templates)
        blocks.append(matrix)
        factors.append(mass)
    size = sum(space.size for space in spaces)
    shifted = _block_diagonal_csc(blocks)
    del blocks
    interface, flags, faces = assemble_interfaces(spaces, config, size)
    if faces:
        shifted = (shifted + interface).tocsc()
    del interface
    shifted.eliminate_zeros()
    shifted.sort_indices()
    mass = TensorMass(spaces, tuple(factors))
    return Operators(shifted, mass, Hamiltonian(shifted, mass, config.preconditioner_shift), flags)
