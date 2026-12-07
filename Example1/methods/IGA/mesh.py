"""Construct the two prescribed nested tensor-product mesh families."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline

def restriction(source, target, degree):
    """Represent a coarse spline exactly on a nested, reclamped target interval."""

    if source.shape == target.shape and np.array_equal(source, target):
        return sparse.eye(len(source) - degree - 1, format="csr")
    spline = BSpline(source, np.eye(len(source) - degree - 1), degree)
    for knot in np.unique(target):
        existing = np.count_nonzero(spline.t == knot)
        required = np.count_nonzero(target == knot)
        if required > existing:
            spline = spline.insert_knot(float(knot), int(required - existing))
    start = int(np.flatnonzero(spline.t == target[0])[0])
    result = sparse.csr_matrix(spline.c[start : start + len(target) - degree - 1])
    result.data[np.abs(result.data) < 2e-15] = 0
    result.eliminate_zeros()
    return result

@dataclass(frozen=True)
class PatchSpace:
    """Store tensor-axis free coefficients in the global reduced ordering."""

    patch: object
    axes: tuple
    full_ids: np.ndarray
    offset: int

    @property
    def size(self):
        return self.full_ids.size

def free_spaces(patches, domain):
    "Remove physical Dirichlet-boundary coefficients."

    spaces = []
    offset = 0
    for patch in patches:
        axes = []
        for axis in range(3):
            first = int(patch.box[2 * axis] == domain[2 * axis])
            last = int(patch.dof_shape[axis]) - int(patch.box[2 * axis + 1] == domain[2 * axis + 1])
            axes.append(np.arange(first, last, dtype=np.int64))
        x, y, z = np.meshgrid(*axes, indexing="ij")
        ids = (x + patch.dof_shape[0] * (y + patch.dof_shape[1] * z)).ravel(order="F")
        spaces.append(PatchSpace(patch, tuple(axes), patch.full_dofs[ids], offset))
        offset += ids.size
    return tuple(spaces)

def apply_axis(matrix, values, axis):
    """Apply one small sparse factor to a tensor with any number of RHS columns."""

    moved = np.moveaxis(values, axis, 0)
    result = matrix @ moved.reshape(moved.shape[0], -1)
    return np.moveaxis(result.reshape((matrix.shape[0], *moved.shape[1:])), 0, axis)

def expand_solution(patches, spaces, reduced):
    """Restore zero boundary coefficients in the saved field schema."""

    orbitals = np.zeros((sum(patch.dofs.size for patch in patches), 1))
    for space in spaces:
        orbitals[space.full_ids, 0] = reduced[space.offset : space.offset + space.size, 0]
    return {"patches": patches, "orbitals": orbitals}
