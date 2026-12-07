"""Import the shared single-atom IGA implementation."""

from iga_common.atom.discretization.mesh import (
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
    product,
    linalg,
    Patch,
    list_matching_interfaces,
    free_dof_indices,
    project_orbitals,
)
