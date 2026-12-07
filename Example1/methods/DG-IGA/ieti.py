"""Apply multiplicity-scaled IETI-DP with exact shared local factorizations."""

from collections import deque
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import linalg, sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import LinearOperator, cg, splu
from sksparse.cholmod import analyze

from constraints import RANK_TOLERANCE
from mesh import axis_knots

INNER_TOLERANCE = 1e-11
INNER_MAXIMUM = 1000

class CoarseFactor:
    """Solve the symmetric coarse problem with simplicial sparse LDL transpose."""

    def __init__(self, matrix):
        self.shape = matrix.shape
        matrix.indices = matrix.indices.astype(np.int64)
        matrix.indptr = matrix.indptr.astype(np.int64)
        self.factor = analyze(matrix, mode="simplicial", ordering_method="amd", use_long=True)
        self.factor.cholesky_inplace(matrix)

    def solve(self, rhs):
        return self.factor.solve_A(rhs)

def local_constraints(space, features):
    """Evaluate shared point values and exact one-dimensional spline moments."""

    splines = []
    for axis in range(3):
        knots = axis_knots(space.patch, axis)
        count = len(knots) - space.patch.degree - 1
        splines.append(BSpline(knots, np.eye(count), space.patch.degree))
    rows = []
    for feature in sorted(features):
        if feature[0] == 0:
            point = feature[1:]
            factors = [spline(point[axis])[space.axes[axis]] for axis, spline in enumerate(splines)]
        else:
            moving, *point, upper = feature[1:]
            factors = []
            for axis, spline in enumerate(splines):
                if axis == moving:
                    values = spline.integrate(point[axis], upper) / (upper - point[axis])
                else:
                    values = spline(point[axis])
                factors.append(values[space.axes[axis]])
        row = np.kron(factors[2], np.kron(factors[1], factors[0]))
        if np.any(row):
            rows.append(row)
    matrix = np.asarray(rows).reshape(-1, space.size)
    _, triangular, pivots = linalg.qr(matrix.T, pivoting=True, mode="economic")
    diagonal = np.abs(np.diag(triangular))
    rank = int(np.count_nonzero(diagonal > RANK_TOLERANCE * diagonal.max())) if diagonal.size else 0
    return matrix[pivots[:rank]]

def compact_mapping(mapping, numbering, coarse_size):
    "Renumber the stored local coarse-column entries."

    rows = np.repeat(np.arange(mapping.shape[0]), np.diff(mapping.indptr))
    columns = numbering[mapping.indices]
    keep = columns >= 0
    return sparse.coo_matrix(
        (mapping.data[keep], (rows[keep], columns[keep])), shape=(mapping.shape[0], coarse_size)
    ).tocsr()

def interface_features(patches, topology):
    """Attach overlap corner and edge functionals using the shared topology."""

    features = [set() for _ in patches]
    for first, second, axis, fixed, overlap in topology:
        tangents = [i for i in range(3) if i != axis]
        for sides in product((0, 1), repeat=2):
            point = np.empty(3)
            point[axis] = fixed
            point[tangents] = overlap[np.arange(2), sides]
            feature = (0, *point)
            features[first].add(feature)
            features[second].add(feature)
        for moving in range(2):
            other = 1 - moving
            for side in (0, 1):
                point = np.empty(3)
                point[axis] = fixed
                point[tangents[other]] = overlap[other, side]
                point[tangents[moving]] = overlap[moving, 0]
                feature = (1, tangents[moving], *point, overlap[moving, 1])
                features[first].add(feature)
                features[second].add(feature)
    return features

def coarse_columns(matrix):
    "Select a sparse coordinate basis for the primal-constraint image."

    rows = matrix.tocsr().copy()
    rows.data[np.abs(rows.data) <= RANK_TOLERANCE] = 0
    rows.eliminate_zeros()
    rows.sort_indices()
    row_count = rows.shape[0]
    distinct = {}
    retained_rows = []
    for row in range(row_count):
        start, stop = rows.indptr[row : row + 2]
        if stop == start:
            continue
        values = rows.data[start:stop]
        normalized = values / values[np.argmax(np.abs(values))]
        key = rows.indices[start:stop].tobytes(), normalized.tobytes()
        if key not in distinct:
            distinct[key] = row
            retained_rows.append(row)
    rows = rows[retained_rows].tocsr()
    del distinct, retained_rows
    columns = rows.tocsc()
    counts = np.diff(rows.indptr).copy()
    selected = np.zeros(rows.shape[1], dtype=bool)
    pending_rows = deque(np.flatnonzero(counts == 1).tolist())
    while pending_rows:
        row = pending_rows.popleft()
        if counts[row] != 1:
            continue
        ids = rows.indices[rows.indptr[row] : rows.indptr[row + 1]]
        pivot = ids[~selected[ids]][0]
        selected[pivot] = True
        touched = columns.indices[columns.indptr[pivot] : columns.indptr[pivot + 1]]
        counts[touched] -= 1
        pending_rows.extend(touched[counts[touched] == 1].tolist())
    active = np.unique(rows.indices)
    pending = active[~selected[active]]
    retained = np.flatnonzero(selected).tolist()
    remainder = rows[:, pending].tocsr()
    pivot_order = np.full(len(pending), -1, dtype=np.int64)
    pivots = {}
    order = np.argsort(np.diff(remainder.indptr), kind="stable")
    for row in order:
        start, stop = remainder.indptr[row : row + 2]
        if start == stop:
            continue
        values = remainder.data[start:stop]
        values = values / np.max(np.abs(values))
        equation = dict(zip(remainder.indices[start:stop].tolist(), values.tolist(), strict=True))
        while equation:
            known = [column for column in equation if pivot_order[column] >= 0]
            if not known:
                pivot = max(equation, key=lambda column: (abs(equation[column]), -column))
                scale = equation.pop(pivot)
                pivots[pivot] = {column: value / scale for column, value in equation.items()}
                pivot_order[pivot] = len(pivots) - 1
                retained.append(int(pending[pivot]))
                break
            pivot = min(known, key=lambda column: pivot_order[column])
            multiplier = equation.pop(pivot)
            for column, value in pivots[pivot].items():
                result = equation.get(column, 0.0) - multiplier * value
                if abs(result) <= RANK_TOLERANCE:
                    equation.pop(column, None)
                else:
                    equation[column] = result
    return np.sort(np.asarray(retained, dtype=np.int64))

def partition(space):
    """Separate physical tensor interior coefficients from patch traces."""

    indices = np.array(np.unravel_index(np.arange(space.size), tuple(len(axis) for axis in space.axes), order="F")).T
    boundary = np.zeros(space.size, dtype=bool)
    for axis in range(3):
        full = space.axes[axis][indices[:, axis]]
        boundary |= (full == 0) | (full == space.patch.dof_shape[axis] - 1)
    return np.flatnonzero(boundary), np.flatnonzero(~boundary)

@dataclass
class LocalGroup:
    """Apply the shared saddle-point factor to equal patch systems."""

    factor: object
    scale: float
    size: int
    rank: int
    indices: object
    psi: object
    energy: object
    buffer: object = None

    def prepare(self):
        self.indices = np.asarray(self.indices, dtype=np.int64).T
        self.buffer = np.zeros((self.size + self.rank, self.indices.shape[1]), order="F")

    def apply(self, rhs, result):
        self.buffer[: self.size] = rhs[self.indices] / self.scale
        result[self.indices] = self.factor.solve(self.buffer)[: self.size]

@dataclass
class SchurGroup:
    """Apply harmonic Schur complements to equal patch traces."""

    boundary_block: object
    coupling: object
    transpose_coupling: object
    factor: object
    indices: object

    def prepare(self):
        self.indices = np.asarray(self.indices, dtype=np.int64).T

    def apply(self, rhs, result):
        boundary = rhs[self.indices]
        applied = self.boundary_block @ boundary
        if self.factor is not None:
            applied -= self.coupling @ self.factor.solve(self.transpose_coupling @ boundary)
        result[self.indices] = applied

class IETI:
    "Batch primal constraints with multiplicity scaling."

    def __init__(self, operators):
        self.operators = operators
        self.dual = operators.constraints.tocsr()
        self.dual_transpose = self.dual.T
        # Group equal local matrices and constraints before factorization.
        features = interface_features(operators.patches, operators.topology)
        local_groups, schur_groups = {}, {}
        mappings, local_data = [], []
        for space, matrix, shared in zip(operators.spaces, operators.local_elliptic, features, strict=True):
            constraints = local_constraints(space, shared)
            size, rank = space.size, len(constraints)
            identity = matrix.shape, matrix.nnz, constraints.shape
            for saved_matrix, saved_constraints, group in local_groups.get(identity, ()):
                if (
                    np.array_equal(saved_matrix.indptr, matrix.indptr)
                    and np.array_equal(saved_matrix.indices, matrix.indices)
                    and np.array_equal(saved_matrix.data, matrix.data)
                    and np.array_equal(saved_constraints, constraints)
                ):
                    break
            else:
                scale = float(np.max(matrix.diagonal()))
                rows = sparse.csc_matrix(constraints)
                saddle = sparse.bmat([[matrix / scale, rows.T], [rows, None]], format="csc")
                factor = splu(saddle)
                rhs = np.vstack((np.zeros((size, rank)), np.eye(rank)))
                psi = factor.solve(rhs)[:size]
                energy = psi.T @ (matrix @ psi)
                energy = (energy + energy.T) / 2
                group = LocalGroup(factor, scale, size, rank, [], psi, energy)
                local_groups.setdefault(identity, []).append((matrix, constraints, group))
            group.indices.append(np.arange(space.offset, space.offset + size))
            selected = slice(space.offset, space.offset + size)
            mappings.append((sparse.csr_matrix(constraints) @ operators.basis[selected]).tocsr())
            local_data.append((size, group.psi, group.energy))
            boundary, interior = partition(space)
            identity = matrix.shape, matrix.nnz, boundary.size
            for saved_matrix, saved_boundary, group in schur_groups.get(identity, ()):
                if (
                    np.array_equal(saved_matrix.indptr, matrix.indptr)
                    and np.array_equal(saved_matrix.indices, matrix.indices)
                    and np.array_equal(saved_matrix.data, matrix.data)
                    and np.array_equal(saved_boundary, boundary)
                ):
                    break
            else:
                boundary_block = matrix[boundary][:, boundary].tocsr()
                coupling = matrix[boundary][:, interior].tocsr()
                transpose_coupling = matrix[interior][:, boundary].tocsr()
                factor = (
                    splu(matrix[interior][:, interior].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
                    if interior.size
                    else None
                )
                group = SchurGroup(boundary_block, coupling, transpose_coupling, factor, [])
                schur_groups.setdefault(identity, []).append((matrix, boundary, group))
            group.indices.append(space.offset + boundary)
        self.groups = tuple(group for bucket in local_groups.values() for _, _, group in bucket)
        self.schur_groups = tuple(group for bucket in schur_groups.values() for _, _, group in bucket)
        for group in (*self.groups, *self.schur_groups):
            group.prepare()
        del local_groups, schur_groups, features
        # Select compatible coarse coordinates and assemble prolongation.
        stacked = sparse.vstack(mappings, format="csc")
        columns = coarse_columns(stacked)
        coarse_size = len(columns)
        numbering = np.full(stacked.shape[1], -1, dtype=np.int64)
        numbering[columns] = np.arange(coarse_size)
        coarse_rows, coarse_cols, coarse_values, harmonic = [], [], [], []
        for (size, psi, energy), mapping in zip(local_data, mappings, strict=True):
            local = compact_mapping(mapping, numbering, coarse_size)
            ids, inverse = np.unique(local.indices, return_inverse=True)
            values = sparse.csr_matrix((local.data, inverse, local.indptr), shape=(local.shape[0], len(ids))).toarray()
            coarse_energy = values.T @ energy @ values
            row_ids, column_ids = np.tril_indices(len(ids))
            coarse_rows.append(ids[row_ids])
            coarse_cols.append(ids[column_ids])
            coarse_values.append(coarse_energy[row_ids, column_ids])
            block = sparse.csr_matrix(psi @ values)
            harmonic.append(
                sparse.csr_matrix((block.data, ids[block.indices], block.indptr), shape=(size, coarse_size))
            )
        coarse_matrix = sparse.coo_matrix(
            (np.concatenate(coarse_values), (np.concatenate(coarse_rows), np.concatenate(coarse_cols))),
            shape=(coarse_size, coarse_size),
        ).tocsc()
        coarse_matrix.eliminate_zeros()
        self.harmonic = sparse.vstack(harmonic, format="csr")
        self.harmonic_transpose = self.harmonic.T
        for group in self.groups:
            group.psi = None
            group.energy = None
        del mappings, local_data, stacked, harmonic, coarse_rows, coarse_cols, coarse_values
        # Factor the symmetric coarse matrix and define multiplicity weights.
        self.coarse_factor = CoarseFactor(coarse_matrix)
        counts = np.diff(self.dual.tocsc().indptr)
        self.selection = 1.0 / (1.0 + counts)
        self.f = LinearOperator((self.dual.shape[0],) * 2, matvec=self.dual_operator, dtype=float)
        self.m = LinearOperator(self.f.shape, matvec=self.dirichlet, dtype=float)

    def partial_inverse(self, rhs):
        """Apply batched local inverses and one sparse global harmonic prolongation."""

        values = np.empty_like(rhs)
        for group in self.groups:
            group.apply(rhs, values)
        coarse = self.coarse_factor.solve(self.harmonic_transpose @ rhs)
        values += self.harmonic @ coarse
        return values

    def dual_operator(self, values):
        """Apply the dual operator."""

        return np.asarray(self.dual @ self.partial_inverse(self.dual_transpose @ values)).ravel()

    def dirichlet(self, values):
        """Apply multiplicity scaling and grouped exact harmonic Schur actions."""

        lifted = np.asarray(self.dual_transpose @ values).ravel() * self.selection
        result = np.zeros_like(lifted)
        for group in self.schur_groups:
            group.apply(lifted, result)
        return np.asarray(self.dual @ (self.selection * result)).ravel()

    def __call__(self, rhs):
        """Lift a global residual, solve the dual problem, and recover coefficients."""

        rhs = np.asarray(rhs)
        if rhs.ndim == 2:
            return np.column_stack([self(rhs[:, i]) for i in range(rhs.shape[1])])
        lifted = np.zeros(self.operators.basis.shape[0])
        lifted[self.operators.masters] = rhs
        unconstrained = self.partial_inverse(lifted)
        dual_rhs = np.asarray(self.dual @ unconstrained).ravel()
        multipliers, status = cg(
            self.f, dual_rhs, M=self.m, rtol=INNER_TOLERANCE, maxiter=INNER_MAXIMUM
        )
        relative = np.linalg.norm(self.f @ multipliers - dual_rhs) / max(np.linalg.norm(dual_rhs), 1e-300)
        if status != 0 or relative > 5 * INNER_TOLERANCE:
            raise ArithmeticError(f"IETI-DP PCG failed: status={status}, relative residual={relative:.3e}")
        result = unconstrained - self.partial_inverse(self.dual.T @ multipliers)
        return result[self.operators.masters]
