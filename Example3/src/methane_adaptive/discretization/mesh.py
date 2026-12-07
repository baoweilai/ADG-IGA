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
    element_basis_dofs,
    element_box,
    update_active_basis,
    assign_dofs,
    number_dofs,
    active_total_dofs,
    project_orbitals,
    list_matching_interfaces,
    enumerate_active_elements,
    project_hartree_coefficients,
)
from iga_common.molecular.assembly import free_dof_indices

import numpy as np
from scipy import linalg

from methane_adaptive.configuration import MethaneConfig
from methane_adaptive.discretization.model import ActiveMesh, Element, Patch

def build_methane_root_mesh(config: MethaneConfig) -> list[Patch]:
    """Build the single continuous degree-p methane root patch."""

    cuts = np.asarray(config.root_cuts, dtype=np.float64).reshape(-1)
    elements_per_axis = cuts.size - 1
    domain = np.asarray(config.domain, dtype=np.float64).reshape(-1)
    patches = assign_dofs(
        [make_patch(0, np.zeros(3, dtype=np.int64), domain, np.repeat(elements_per_axis, 3), config.p, 0)]
    )
    return patches

def build_hartree_root_mesh(config: MethaneConfig) -> list[Patch]:
    """Build the independent configured-degree Hartree root patch."""

    element_count = config.root_cuts.size - 1
    patches = assign_dofs(
        [
            make_patch(
                0, np.zeros(3, dtype=np.int64), config.domain, np.repeat(element_count, 3), config.hartree_degree, 0
            )
        ]
    )
    return patches
