"""Build and refine the active tensor-product patch partition."""

from __future__ import annotations

from iga_common.discretization.mesh import (
    IntArray,
    InterfacePiece,
    Interface,
    _ExposedFace,
    _ProjectionPatchMap,
    make_patch,
    clone_patch,
    element_basis_ids,
    element_box,
    active_cell_geometry,
    update_active_basis,
    assign_dofs,
    number_dofs,
    active_total_dofs,
    project_orbitals,
    list_matching_interfaces,
)

from itertools import product

from typing import Sequence

import numpy as np

from numpy.typing import ArrayLike

from scipy import linalg

from atom_adaptive.discretization.model import Patch

def free_dof_indices(patches: Sequence[Patch], domain: ArrayLike) -> tuple[IntArray, IntArray]:
    """Identify strong Dirichlet DoFs on the external active boundary."""

    physical_domain = np.asarray(domain, dtype=np.float64).reshape(-1)
    total_dofs = active_total_dofs(patches)
    boundary_mask = np.zeros(total_dofs, dtype=np.bool_)
    tolerance = 1.0e3 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(physical_domain))))
    for patch in patches:
        active_ids = np.flatnonzero(patch.basis_active)
        on_boundary = np.zeros(active_ids.size, dtype=np.bool_)
        stride = 1
        for axis in range(3):
            indices = (active_ids // stride) % patch.dof_shape[axis]
            if abs(patch.nodes[axis][0] - physical_domain[2 * axis]) <= tolerance:
                on_boundary |= indices == 0
            if abs(patch.nodes[axis][-1] - physical_domain[2 * axis + 1]) <= tolerance:
                on_boundary |= indices == patch.dof_shape[axis] - 1
            stride *= int(patch.dof_shape[axis])
        boundary_mask[patch.full_dofs[active_ids[on_boundary]]] = True
    boundary_dofs = np.flatnonzero(boundary_mask).astype(np.int64)
    free_dofs = np.flatnonzero(~boundary_mask).astype(np.int64)
    return free_dofs, boundary_dofs
