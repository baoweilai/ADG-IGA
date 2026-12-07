"""Build exact face constraints and sparse bases for their kernels."""

from collections import deque

import bootstrap
import numpy as np
from scipy import sparse

from mesh import axis_knots, restriction

RANK_TOLERANCE = 2e-12

def continuity(patches, spaces, topology):
    """Enforce continuity at the finer face knots."""

    size = sum(s.size for s in spaces)
    rows, columns, values = [], [], []
    numbering = []
    for space in spaces:
        ids = np.full(int(np.prod(space.patch.dof_shape)), -1, dtype=np.int64)
        ids[space.full_ids - space.patch.full_dofs[0]] = np.arange(space.offset, space.offset + space.size)
        numbering.append(ids)
    count = 0
    for first, second, axis, _, _ in topology:
        a, b = patches[first], patches[second]
        coarse, fine = (first, second) if (a.level, a.uid) < (b.level, b.uid) else (second, first)
        cp, fp = patches[coarse], patches[fine]
        tangents = [i for i in range(3) if i != axis]
        transfers = [restriction(axis_knots(cp, t), axis_knots(fp, t), fp.degree) for t in tangents]
        embedding = sparse.kron(transfers[1], transfers[0], format="csr")
        coarse_side = 1 if coarse == first else 0
        fine_side = 1 - coarse_side
        coarse_normal = int(cp.dof_shape[axis]) - 1 if coarse_side else 0
        fine_normal = int(fp.dof_shape[axis]) - 1 if fine_side else 0
        coarse_ids = []
        for j in range(int(cp.dof_shape[tangents[1]])):
            for i in range(int(cp.dof_shape[tangents[0]])):
                loc = [0, 0, 0]
                loc[axis], loc[tangents[0]], loc[tangents[1]] = coarse_normal, i, j
                coarse_ids.append(numbering[coarse][np.ravel_multi_index(loc, tuple(cp.dof_shape), order="F")])
        coarse_ids = np.array(coarse_ids)
        for j in range(int(fp.dof_shape[tangents[1]])):
            for i in range(int(fp.dof_shape[tangents[0]])):
                loc = [0, 0, 0]
                loc[axis], loc[tangents[0]], loc[tangents[1]] = fine_normal, i, j
                positive = numbering[fine][np.ravel_multi_index(loc, tuple(fp.dof_shape), order="F")]
                row = embedding.getrow(i + int(fp.dof_shape[tangents[0]]) * j)
                masters = coarse_ids[row.indices]
                keep = masters >= 0
                if positive < 0 and not np.any(keep):
                    continue
                rows.append(count)
                columns.append(int(positive))
                values.append(1.0)
                rows.extend([count] * np.count_nonzero(keep))
                columns.extend(masters[keep])
                values.extend(-row.data[keep])
                count += 1
    return sparse.coo_matrix((values, (rows, columns)), shape=(count, size)).tocsr()

def kernel(matrix):
    """Eliminate singleton-sign rows and retain an identity on master coefficients."""

    matrix = matrix.tocsr()
    equations = []
    occurrences = [set() for _ in range(matrix.shape[1])]
    pending = deque()
    for i in range(matrix.shape[0]):
        row = matrix.getrow(i)
        equation = dict(zip(row.indices.tolist(), row.data.tolist(), strict=True))
        equations.append(equation)
        for column in equation:
            occurrences[column].add(i)
        pending.append(i)
    eliminations = []
    removed = set()
    while pending:
        row_id = pending.popleft()
        row = equations[row_id]
        if not row:
            continue
        positive = [j for j, v in row.items() if v > RANK_TOLERANCE]
        negative = [j for j, v in row.items() if v < -RANK_TOLERANCE]
        if len(positive) == 1:
            pivot = positive[0]
        elif len(negative) == 1:
            pivot = negative[0]
        else:
            continue
        scale = row[pivot]
        relation = {j: -value / scale for j, value in row.items() if j != pivot}
        eliminations.append((pivot, relation))
        removed.add(pivot)
        for other in tuple(occurrences[pivot]):
            target = equations[other]
            multiplier = target.pop(pivot)
            occurrences[pivot].discard(other)
            if other == row_id:
                for j in tuple(target):
                    occurrences[j].discard(other)
                target.clear()
                continue
            for j, value in relation.items():
                target[j] = target.get(j, 0.0) + multiplier * value
                if abs(target[j]) <= RANK_TOLERANCE:
                    target.pop(j)
                    occurrences[j].discard(other)
                else:
                    occurrences[j].add(other)
            pending.append(other)
    masters = np.array([i for i in range(matrix.shape[1]) if i not in removed], dtype=np.int64)
    expansions = {int(i): {j: 1.0} for j, i in enumerate(masters)}
    for pivot, relation in reversed(eliminations):
        expansion = {}
        for parent, factor in relation.items():
            for j, value in expansions[parent].items():
                expansion[j] = expansion.get(j, 0.0) + factor * value
        expansions[pivot] = expansion
    rows, columns, data = [], [], []
    for i in range(matrix.shape[1]):
        for j, value in expansions[i].items():
            if abs(value) > RANK_TOLERANCE:
                rows.append(i)
                columns.append(j)
                data.append(value)
    basis = sparse.coo_matrix((data, (rows, columns)), shape=(matrix.shape[1], len(masters))).tocsr()
    return basis, masters
