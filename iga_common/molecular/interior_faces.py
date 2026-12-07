"""Complete estimator face plans with same-patch p1 knot faces."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from iga_common.discretization.assembly import (
    FacePiecePlan,
    FaceTemplate,
    InterfacePlan,
    _face_pattern_key,
    _interface_face_factors,
    patch_matrix_key,
)
from iga_common.discretization.mesh import Interface, InterfacePiece, element_basis_dofs, element_basis_ids
from iga_common.discretization.model import Patch
from iga_common.discretization.quadrature import gauss_legendre_rule

class InteriorFaces:
    "Cache the internal-face geometry."

    def __init__(self):
        self._cached = None

    def augment(self, patches: Sequence[Patch], plan: InterfacePlan) -> InterfacePlan:
        "Append active-active p1 knot faces to the estimator plan."
        if not any(patch.degree == 1 for patch in patches):
            return plan
        key = (
            int(plan.quadrature_order),
            tuple(
                (
                    patch_matrix_key(patch),
                    patch.box.tobytes(),
                    patch.element_counts.tobytes(),
                    patch.full_dofs.tobytes(),
                    tuple(nodes.tobytes() for nodes in patch.nodes),
                    tuple(knots.tobytes() for knots in patch.knots),
                )
                for patch in patches
            ),
        )
        cached = self._cached
        if cached is None or key != cached[0]:
            internal = _build_internal_plan(patches, plan.quadrature_order)
            self._cached = (key, internal)
        else:
            internal = cached[1]
        templates = dict(plan.templates)
        templates.update(internal.templates)
        return InterfacePlan(
            tuple(plan.interfaces) + internal.interfaces,
            tuple(plan.pieces) + internal.pieces,
            templates,
            plan.quadrature_order,
        )

def _build_internal_plan(patches: Sequence[Patch], quadrature_order: int) -> InterfacePlan:
    """Resolve one-sided traces and global numbering on the active cell skeleton."""
    points, weights = gauss_legendre_rule(quadrature_order)
    interfaces, pieces, templates, basis_cache = [], [], {}, {}
    for patch_index, patch in enumerate(patches):
        if patch.degree != 1:
            continue
        shape = tuple(patch.element_counts)
        for linear in np.flatnonzero(patch.active_cells.ravel(order="F")):
            cell = tuple(int(value) for value in np.unravel_index(linear, shape, order="F"))
            for axis in range(3):
                neighbor = list(cell)
                neighbor[axis] += 1
                neighbor = tuple(neighbor)
                if neighbor[axis] >= shape[axis] or not patch.active_cells[neighbor]:
                    continue
                fixed = float(patch.nodes[axis][cell[axis] + 1])
                tangent_axes = tuple(value for value in range(3) if value != axis)
                bounds = np.array([patch.nodes[value][cell[value] : cell[value] + 2] for value in tangent_axes])
                keys = []
                for side_cell in (cell, neighbor):
                    pattern = _face_pattern_key(patch, side_cell, axis, fixed, tangent_axes, bounds)
                    key = ("same_patch_C0", int(quadrature_order), pattern)
                    keys.append(key)
                    if key not in templates:
                        factors, normal, _, _, face_weights = _interface_face_factors(
                            patch, side_cell, axis, fixed, tangent_axes, bounds, points, weights, basis_cache
                        )
                        templates[key] = FaceTemplate(factors, normal, face_weights, axis)
                spacing = float(patch.cell_sizes[axis])
                pieces.append(
                    FacePiecePlan(
                        patch_i=patch_index,
                        patch_j=patch_index,
                        local_i=element_basis_ids(patch, cell),
                        local_j=element_basis_ids(patch, neighbor),
                        dofs_i=element_basis_dofs(patch, cell),
                        dofs_j=element_basis_dofs(patch, neighbor),
                        key_i=keys[0],
                        key_j=keys[1],
                        face_size=1.0 / (1.0 / spacing + 1.0 / spacing),
                        face_degree=patch.degree + 1,
                    )
                )
                normal = np.zeros(3)
                normal[axis] = 1.0
                interfaces.append(
                    Interface(
                        patch_i=patch_index,
                        patch_j=patch_index,
                        axis=axis,
                        normal=normal,
                        fixed=fixed,
                        tangent_axes=tangent_axes,
                        tangent_bounds=bounds,
                        cell_i=cell,
                        cell_j=neighbor,
                        pieces=[InterfacePiece(cell, neighbor, bounds)],
                    )
                )
    return InterfacePlan(tuple(interfaces), tuple(pieces), templates, int(quadrature_order))
