"""Build sparse assembly maps for the molecular tensor-product quadrature."""

import numpy as np
from numpy.typing import NDArray

from iga_common.discretization.mesh import active_total_dofs
from iga_common.discretization.model import Patch
from iga_common.discretization.quadrature import IntArray, SymmetricAssemblyPlan

def _symmetric_assembly_plan(dofs: IntArray, total_dofs: int) -> SymmetricAssemblyPlan:
    """Map repeated cell entries onto one canonical CSC upper triangle."""

    local_dofs = dofs.shape[1]
    local_rows, local_columns = np.triu_indices(local_dofs)
    axis_count = round(local_dofs ** (1.0 / 3.0))
    axis_rows, axis_columns = np.triu_indices(axis_count)
    pair_ids = np.empty((axis_count, axis_count), dtype=np.int32)
    pair_ids[axis_rows, axis_columns] = np.arange(axis_rows.size, dtype=np.int32)
    pair_ids[axis_columns, axis_rows] = pair_ids[axis_rows, axis_columns]
    local_axes = np.unravel_index(np.arange(local_dofs), (axis_count,) * 3, order="F")
    axis_pairs = np.stack([pair_ids[axis[local_rows], axis[local_columns]] for axis in local_axes])
    rows = dofs[:, local_rows].reshape(-1)
    columns = dofs[:, local_columns].reshape(-1)
    keys = rows + total_dofs * columns
    unique_keys, scatter = np.unique(keys, return_inverse=True)
    indices = np.asarray(unique_keys % total_dofs, dtype=np.int32)
    column_ids = np.asarray(unique_keys // total_dofs, dtype=np.int64)
    counts = np.bincount(column_ids, minlength=total_dofs)
    indptr = np.empty(total_dofs + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return SymmetricAssemblyPlan(
        local_rows=local_rows,
        local_columns=local_columns,
        axis_pairs=np.asarray(axis_pairs, dtype=np.int32),
        scatter=np.asarray(scatter, dtype=np.int32),
        indices=indices,
        indptr=indptr,
        full_source=np.empty(0, dtype=np.int32),
        full_indices=np.empty(0, dtype=np.int32),
        full_indptr=np.empty(0, dtype=np.int32),
    )

def _combine_symmetric_plans(
    plans: list[SymmetricAssemblyPlan], patches: tuple[Patch, ...] | list[Patch]
) -> SymmetricAssemblyPlan:
    """Combine independent patch plans into one global block-diagonal plan."""

    total_dofs = active_total_dofs(patches)
    indptr = np.empty(total_dofs + 1, dtype=np.int32)
    indptr[0] = 0
    scatter: list[NDArray[np.int32]] = []
    indices: list[NDArray[np.int32]] = []
    dof_offset = 0
    entry_offset = 0
    for patch, plan in zip(patches, plans, strict=True):
        patch_dofs = patch.dofs.size
        scatter.append(np.asarray(plan.scatter + entry_offset, dtype=np.int32))
        indices.append(np.asarray(plan.indices + dof_offset, dtype=np.int32))
        indptr[dof_offset + 1 : dof_offset + patch_dofs + 1] = plan.indptr[1:] + entry_offset
        dof_offset += patch_dofs
        entry_offset += plan.indices.size
    first = plans[0]
    combined_indices = np.concatenate(indices)
    full_source, full_indices, full_indptr = _full_symmetric_pattern(combined_indices, indptr)
    return SymmetricAssemblyPlan(
        local_rows=first.local_rows,
        local_columns=first.local_columns,
        axis_pairs=first.axis_pairs,
        scatter=np.concatenate(scatter),
        indices=combined_indices,
        indptr=indptr,
        full_source=full_source,
        full_indices=full_indices,
        full_indptr=full_indptr,
    )

def _full_symmetric_pattern(
    indices: IntArray, indptr: IntArray
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Map one upper CSC data vector directly onto its full symmetric pattern."""

    size = indptr.size - 1
    columns = np.repeat(np.arange(size, dtype=np.int64), np.diff(indptr))
    rows = np.asarray(indices, dtype=np.int64)
    upper_ids = np.arange(rows.size, dtype=np.int32)
    off_diagonal = rows != columns
    full_rows = np.concatenate((rows, columns[off_diagonal]))
    full_columns = np.concatenate((columns, rows[off_diagonal]))
    full_source = np.concatenate((upper_ids, upper_ids[off_diagonal]))
    order = np.argsort(full_rows + size * full_columns, kind="stable")
    counts = np.bincount(full_columns, minlength=size)
    full_indptr = np.empty(size + 1, dtype=np.int32)
    full_indptr[0] = 0
    np.cumsum(counts, out=full_indptr[1:])
    return (np.asarray(full_source[order], dtype=np.int32), np.asarray(full_rows[order], dtype=np.int32), full_indptr)
