"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg
from scipy.interpolate import BSpline
from iga_common.discretization.bspline import bspline_local_values, open_uniform_knots
from iga_common.discretization.model import ActiveMesh, Element, Patch

FloatArray = NDArray[np.float64]

IntArray = NDArray[np.int64]

BoolArray = NDArray[np.bool_]

@dataclass(frozen=True)
class InterfacePiece:
    """Represent one overlapping pair of exposed active-cell faces."""

    cell_i: tuple[int, int, int]
    cell_j: tuple[int, int, int]
    tangent_bounds: FloatArray

@dataclass
class Interface:
    """Group all face pieces shared by one ordered pair of patches."""

    patch_i: int
    patch_j: int
    axis: int
    normal: FloatArray
    fixed: float
    tangent_axes: tuple[int, int]
    tangent_bounds: FloatArray
    cell_i: tuple[int, int, int]
    cell_j: tuple[int, int, int]
    pieces: list[InterfacePiece]

    @property
    def i(self) -> int:
        """Return the positive-face patch index."""

        return self.patch_i

    @property
    def j(self) -> int:
        """Return the negative-face patch index."""

        return self.patch_j

@dataclass(frozen=True)
class _ExposedFace:
    patch_index: int
    axis: int
    side: int
    fixed: float
    tangent_axes: tuple[int, int]
    tangent_bounds: FloatArray
    cell: tuple[int, int, int]

@dataclass(frozen=True)
class _ProjectionPatchMap:
    source_patch_index: int
    source_cell_offset: tuple[int, int, int]
    refinement_ratio: int

def make_patch(
    patch_uid: int, coarse_index: ArrayLike, box: ArrayLike, element_counts: ArrayLike, degree: int, dof_offset: int
) -> Patch:
    """Build one tensor-product background patch with all cells active."""

    counts_input = np.asarray(element_counts)
    if counts_input.ndim == 0:
        counts_input = np.repeat(counts_input, 3)
    counts_float = np.asarray(counts_input, dtype=np.float64).reshape(-1)
    counts = counts_float.astype(np.int64)
    physical_box = np.asarray(box, dtype=np.float64).reshape(-1)
    coarse = np.asarray(coarse_index, dtype=np.int64).reshape(-1)

    cell_sizes = (physical_box[1::2] - physical_box[0::2]) / counts
    nodes = tuple(
        np.linspace(physical_box[2 * axis], physical_box[2 * axis + 1], counts[axis] + 1) for axis in range(3)
    )
    dof_shape = counts + degree
    local_basis_count = int(np.prod(dof_shape))
    full_dofs = np.arange(dof_offset, dof_offset + local_basis_count, dtype=np.int64)
    return Patch(
        uid=int(patch_uid),
        parent_uid=-1,
        level=0,
        coarse_index=coarse,
        box=physical_box,
        element_counts=counts,
        degree=int(degree),
        knots=tuple(open_uniform_knots(int(count), degree) for count in counts),
        cell_sizes=cell_sizes,
        nodes=nodes,
        dof_shape=dof_shape,
        active_cells=np.ones(tuple(counts), dtype=np.bool_, order="F"),
        basis_active=np.ones(local_basis_count, dtype=np.bool_),
        full_dofs=full_dofs,
        dofs=full_dofs.copy(),
    )

def clone_patch(patch: Patch) -> Patch:
    """Copy a patch and every mutable NumPy field."""

    return Patch(
        uid=patch.uid,
        parent_uid=patch.parent_uid,
        level=patch.level,
        coarse_index=patch.coarse_index.copy(),
        box=patch.box.copy(),
        element_counts=patch.element_counts.copy(),
        degree=patch.degree,
        knots=tuple(knots.copy() for knots in patch.knots),
        cell_sizes=patch.cell_sizes.copy(),
        nodes=tuple(nodes.copy() for nodes in patch.nodes),
        dof_shape=patch.dof_shape.copy(),
        active_cells=patch.active_cells.copy(order="F"),
        basis_active=patch.basis_active.copy(),
        full_dofs=patch.full_dofs.copy(),
        dofs=patch.dofs.copy(),
    )

def element_basis_ids(patch: Patch, cell_indices: tuple[int, int, int]) -> IntArray:
    """Return zero-based local basis IDs in MATLAB column-major order."""

    cell = np.asarray(cell_indices, dtype=np.int64).reshape(-1)
    x_count = int(patch.dof_shape[0])
    y_count = int(patch.dof_shape[1])
    first = int(cell[0] + x_count * cell[1] + x_count * y_count * cell[2])
    return first + _element_basis_offsets(x_count, y_count, patch.degree)

@lru_cache(maxsize=None)
def _element_basis_offsets(x_count: int, y_count: int, degree: int) -> IntArray:
    """Cache local tensor offsets shared by cells with one basis shape."""

    axis = np.arange(degree + 1, dtype=np.int64)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    offsets = (x + x_count * y + x_count * y_count * z).ravel(order="F")
    offsets.setflags(write=False)
    return offsets

def element_basis_dofs(patch: Patch, cell_indices: tuple[int, int, int]) -> IntArray:
    """Return positive active global DoFs on one active knot cell."""

    cell = tuple(int(index) for index in cell_indices)
    dofs = patch.full_dofs[element_basis_ids(patch, cell)]
    return dofs

def element_box(patch: Patch, cell_indices: tuple[int, int, int]) -> FloatArray:
    """Return the physical box of one zero-based knot cell."""

    cell = np.asarray(cell_indices, dtype=np.int64).reshape(-1)
    return np.array(
        [
            patch.nodes[0][cell[0]],
            patch.nodes[0][cell[0] + 1],
            patch.nodes[1][cell[1]],
            patch.nodes[1][cell[1] + 1],
            patch.nodes[2][cell[2]],
            patch.nodes[2][cell[2] + 1],
        ],
        dtype=np.float64,
    )

def active_cell_geometry(patch: Patch, order: str) -> tuple[tuple[IntArray, ...], FloatArray]:
    """Enumerate active cell coordinates and physical boxes in the requested order."""

    active = np.flatnonzero(patch.active_cells.ravel(order=order))
    coordinates = np.unravel_index(active, tuple(patch.element_counts), order=order)
    boxes = np.column_stack([patch.nodes[axis][coordinates[axis] + side] for axis in range(3) for side in (0, 1)])
    return coordinates, np.asarray(boxes, dtype=np.float64)

def update_active_basis(patch: Patch) -> Patch:
    """Activate exactly the background bases nonzero on active cells."""

    nx, ny, nz = (int(value) for value in patch.element_counts)
    p = int(patch.degree)
    x_flags = np.zeros((nx + p, ny, nz), dtype=np.bool_, order="F")
    for offset in range(p + 1):
        x_flags[offset : offset + nx, :, :] |= patch.active_cells
    y_flags = np.zeros((nx + p, ny + p, nz), dtype=np.bool_, order="F")
    for offset in range(p + 1):
        y_flags[:, offset : offset + ny, :] |= x_flags
    flags = np.zeros(tuple(patch.dof_shape), dtype=np.bool_, order="F")
    for offset in range(p + 1):
        flags[:, :, offset : offset + nz] |= y_flags
    flags = flags.ravel(order="F")
    patch.basis_active = flags
    return patch

def assign_dofs(patches: Sequence[Patch]) -> list[Patch]:
    "Assign contiguous global DoFs to active basis restrictions."

    assigned = list(patches)
    for patch in assigned:
        update_active_basis(patch)
    return number_dofs(assigned)

def number_dofs(patches: Sequence[Patch]) -> list[Patch]:
    """Number patches whose active basis masks are already current."""

    offset = 0
    assigned = list(patches)
    for patch in assigned:
        active_ids = np.flatnonzero(patch.basis_active)
        full_dofs = np.full(patch.local_basis_count, -1, dtype=np.int64)
        active_dofs = np.arange(offset, offset + active_ids.size, dtype=np.int64)
        full_dofs[active_ids] = active_dofs
        patch.full_dofs = full_dofs
        patch.dofs = active_dofs
        offset += active_ids.size
    return assigned

def active_total_dofs(patches: Sequence[Patch]) -> int:
    """Count the active DoFs assigned by number_dofs."""

    total_dofs = sum(patch.dofs.size for patch in patches)
    return int(total_dofs)

def list_matching_interfaces(patches: Sequence[Patch]) -> tuple[Interface, ...]:
    """Match exposed active-cell faces belonging to different patches."""

    scale = max(1.0, max(float(np.max(np.abs(patch.box))) for patch in patches))
    tolerance = 1.0e3 * np.finfo(np.float64).eps * scale
    faces = _build_exposed_faces(patches)
    interfaces: list[Interface] = []
    interface_map: dict[tuple[int, int, int, float], int] = {}
    for axis in range(3):
        positive = sorted((face for face in faces if face.axis == axis and face.side == 1), key=lambda face: face.fixed)
        negative = sorted(
            (face for face in faces if face.axis == axis and face.side == -1), key=lambda face: face.fixed
        )
        positive_index = 0
        negative_index = 0
        while positive_index < len(positive) and negative_index < len(negative):
            positive_fixed = positive[positive_index].fixed
            negative_fixed = negative[negative_index].fixed
            if positive_fixed < negative_fixed - tolerance:
                positive_index = _fixed_group_end(positive, positive_index, tolerance) + 1
                continue
            if negative_fixed < positive_fixed - tolerance:
                negative_index = _fixed_group_end(negative, negative_index, tolerance) + 1
                continue
            positive_end = _fixed_group_end(positive, positive_index, tolerance)
            negative_end = _fixed_group_end(negative, negative_index, tolerance)
            negative_group = negative[negative_index : negative_end + 1]
            ordered_negative = sorted(enumerate(negative_group), key=lambda item: item[1].tangent_bounds[0, 0])
            negative_starts = [float(face.tangent_bounds[0, 0]) for _, face in ordered_negative]
            ordered_positions = np.asarray([index for index, _ in ordered_negative], dtype=np.int64)
            negative_bounds = np.stack([face.tangent_bounds for face in negative_group])
            negative_patches = np.asarray([face.patch_index for face in negative_group], dtype=np.int64)
            maximum_end = -np.inf
            prefix_ends = []
            for _, face in ordered_negative:
                maximum_end = max(maximum_end, float(face.tangent_bounds[0, 1]))
                prefix_ends.append(maximum_end)
            for first in positive[positive_index : positive_end + 1]:
                first_bounds = first.tangent_bounds
                # Restrict the search to faces whose first tangent intervals overlap.
                stop = bisect_left(negative_starts, float(first_bounds[0, 1]) - tolerance)
                start = bisect_right(prefix_ends, float(first_bounds[0, 0]) + tolerance, 0, stop)
                candidates = ordered_positions[start:stop]
                bounds = negative_bounds[candidates]
                lower = np.maximum(first_bounds[:, 0], bounds[:, :, 0])
                upper = np.minimum(first_bounds[:, 1], bounds[:, :, 1])
                overlapping = (negative_patches[candidates] != first.patch_index) & np.all(
                    upper > lower + tolerance, axis=1
                )
                # Filter tangential non-overlaps in the face batch.
                candidates = np.sort(candidates[overlapping])
                for candidate in candidates:
                    second = negative_group[candidate]
                    if first.patch_index == second.patch_index:
                        continue
                    second_bounds = second.tangent_bounds
                    lower_0 = max(first_bounds[0, 0], second_bounds[0, 0])
                    upper_0 = min(first_bounds[0, 1], second_bounds[0, 1])
                    if upper_0 <= lower_0 + tolerance:
                        continue
                    lower_1 = max(first_bounds[1, 0], second_bounds[1, 0])
                    upper_1 = min(first_bounds[1, 1], second_bounds[1, 1])
                    if upper_1 <= lower_1 + tolerance:
                        continue
                    overlap = np.array(((lower_0, upper_0), (lower_1, upper_1)), dtype=np.float64)
                    piece = InterfacePiece(first.cell, second.cell, overlap)
                    key = (first.patch_index, second.patch_index, first.axis, first.fixed)
                    if key not in interface_map:
                        normal = np.zeros(3)
                        normal[first.axis] = 1.0
                        interfaces.append(
                            Interface(
                                patch_i=first.patch_index,
                                patch_j=second.patch_index,
                                axis=first.axis,
                                normal=normal,
                                fixed=first.fixed,
                                tangent_axes=first.tangent_axes,
                                tangent_bounds=overlap.copy(),
                                cell_i=first.cell,
                                cell_j=second.cell,
                                pieces=[piece],
                            )
                        )
                        interface_map[key] = len(interfaces) - 1
                    else:
                        interface = interfaces[interface_map[key]]
                        interface.pieces.append(piece)
                        interface.tangent_bounds[:, 0] = np.minimum(interface.tangent_bounds[:, 0], overlap[:, 0])
                        interface.tangent_bounds[:, 1] = np.maximum(interface.tangent_bounds[:, 1], overlap[:, 1])
            positive_index = positive_end + 1
            negative_index = negative_end + 1
    return tuple(interfaces)

def _build_exposed_faces(patches: Sequence[Patch]) -> list[_ExposedFace]:
    """List exposed faces in cell, axis and side order."""

    faces: list[_ExposedFace] = []
    tangents = ((1, 2), (0, 2), (0, 1))
    tangent_columns = tuple(tuple(2 * axis + side for axis in axes for side in (0, 1)) for axes in tangents)
    for patch_index, patch in enumerate(patches):
        active_linear = np.flatnonzero(patch.active_cells.ravel(order="F"))
        coordinates, boxes = active_cell_geometry(patch, "F")
        exposed = np.empty((active_linear.size, 6), dtype=np.bool_)
        for axis in range(3):
            lower = [slice(None)] * 3
            upper = [slice(None)] * 3
            lower[axis] = slice(None, -1)
            upper[axis] = slice(1, None)
            for side_index, (target, source) in enumerate(((upper, lower), (lower, upper))):
                neighbors = np.zeros_like(patch.active_cells)
                neighbors[tuple(target)] = patch.active_cells[tuple(source)]
                exposed[:, 2 * axis + side_index] = ~neighbors.ravel(order="F")[active_linear]
        # Enumerate faces in cell, axis and minus-plus order.
        face_cells, directions = np.nonzero(exposed)
        for ordinal, direction in zip(face_cells, directions, strict=True):
            axis, side_index = divmod(int(direction), 2)
            tangent_axes = tangents[axis]
            faces.append(
                _ExposedFace(
                    patch_index=patch_index,
                    axis=axis,
                    side=2 * side_index - 1,
                    fixed=float(boxes[ordinal, 2 * axis + side_index]),
                    tangent_axes=tangent_axes,
                    tangent_bounds=boxes[ordinal, tangent_columns[axis]].reshape(2, 2),
                    cell=tuple(int(coordinates[index][ordinal]) for index in range(3)),
                )
            )
    return faces

def _fixed_group_end(faces: Sequence[_ExposedFace], first_index: int, tolerance: float) -> int:
    fixed = faces[first_index].fixed
    final_index = first_index
    while final_index + 1 < len(faces) and abs(faces[final_index + 1].fixed - fixed) <= tolerance:
        final_index += 1
    return final_index

def _knot_insertion_transfer(
    source: Patch, target: Patch, axis: int, mapping: _ProjectionPatchMap, cache: dict[tuple[int, ...], FloatArray]
) -> FloatArray:
    """Restrict a source spline to a nested child using Boehm insertion."""

    degree = source.degree
    source_count = int(source.element_counts[axis])
    target_count = int(target.element_counts[axis])
    offset = mapping.source_cell_offset[axis]
    ratio = mapping.refinement_ratio
    key = (degree, source_count, target_count, offset, ratio)
    if key not in cache:
        target_grid = np.concatenate(
            (np.zeros(degree + 1), np.arange(1, target_count), np.full(degree + 1, target_count))
        )
        mapped_knots = (offset + target_grid / ratio) / source_count
        spline = BSpline(source.knots[axis], np.eye(source_count + degree), degree)
        for knot, count in zip(*np.unique(mapped_knots, return_counts=True)):
            missing = int(count - np.count_nonzero(spline.t == knot))
            if missing > 0:
                spline = spline.insert_knot(float(knot), missing)
        first = int(np.searchsorted(spline.t, mapped_knots[0]))
        cache[key] = spline.c[first : first + target_count + degree, : source_count + degree].copy()
    return cache[key]

def _tensor_transform(values: FloatArray, matrices: tuple[FloatArray, FloatArray, FloatArray]) -> FloatArray:
    transformed = values
    for axis, matrix in enumerate(matrices):
        transformed = np.moveaxis(transformed, axis, 0)
        transformed = (matrix @ transformed.reshape(transformed.shape[0], -1, order="F")).reshape(
            (matrix.shape[0],) + transformed.shape[1:], order="F"
        )
        transformed = np.moveaxis(transformed, 0, axis)
    return transformed

def enumerate_active_elements(patches: Sequence[Patch], root_cuts: ArrayLike) -> ActiveMesh:
    """Enumerate active cells and group them by Cartesian root cell."""

    cuts = np.asarray(root_cuts, dtype=np.float64).reshape(-1)
    root_count = cuts.size - 1
    elements: list[Element] = []
    buckets: list[list[int]] = [[] for _ in range(root_count**3)]
    for patch_index, patch in enumerate(patches):
        active_linear = np.flatnonzero(patch.active_cells.ravel(order="F"))
        for linear_index in active_linear:
            cell = tuple(int(index) for index in np.unravel_index(linear_index, tuple(patch.element_counts), order="F"))
            box = element_box(patch, cell)
            midpoint = 0.5 * (box[0::2] + box[1::2])
            root_indices = np.searchsorted(cuts[1:], midpoint, side="right")
            root_indices = np.minimum(root_indices, root_count - 1)
            root_id = int(np.ravel_multi_index(tuple(root_indices), (root_count,) * 3, order="F"))
            local_ids = element_basis_ids(patch, cell)
            element = Element(
                patch_index=patch_index,
                indices=cell,
                box=box,
                local_ids=local_ids,
                dofs=patch.full_dofs[local_ids],
                root_id=root_id,
            )
            buckets[root_id].append(len(elements))
            elements.append(element)
    return ActiveMesh(
        elements=tuple(elements),
        buckets=tuple(np.asarray(bucket, dtype=np.int64) for bucket in buckets),
        root_cuts=cuts,
        total_dofs=active_total_dofs(patches),
    )

def project_hartree_coefficients(
    old_patches: Sequence[Patch], old_coefficients: ArrayLike, new_patches: Sequence[Patch], tolerance: float
) -> FloatArray:
    """Prolong a hierarchical DG Hartree field to a nested patch mesh."""

    old_values = np.asarray(old_coefficients, dtype=np.float64).reshape(-1)
    new_total_dofs = active_total_dofs(new_patches)
    old_uid_indices = {patch.uid: index for index, patch in enumerate(old_patches)}
    coefficients = np.zeros(new_total_dofs)
    for new_patch in new_patches:
        if new_patch.uid in old_uid_indices:
            old_patch = old_patches[old_uid_indices[new_patch.uid]]
            active_ids = np.flatnonzero(new_patch.basis_active)
            coefficients[new_patch.full_dofs[active_ids]] = old_values[old_patch.full_dofs[active_ids]]
            continue
        old_patch = old_patches[old_uid_indices[new_patch.parent_uid]]
        old_local = np.zeros(tuple(old_patch.dof_shape), order="F")
        old_active_ids = np.flatnonzero(old_patch.basis_active)
        old_local.ravel(order="F")[old_active_ids] = old_values[old_patch.full_dofs[old_active_ids]]
        transfers = tuple(_build_axis_transfer(old_patch, new_patch, axis, tolerance) for axis in range(3))
        new_local = _tensor_transform(old_local, transfers)
        new_active_ids = np.flatnonzero(new_patch.basis_active)
        coefficients[new_patch.full_dofs[new_active_ids]] = new_local.ravel(order="F")[new_active_ids]
    return coefficients

def _build_axis_transfer(source_patch: Patch, target_patch: Patch, axis: int, tolerance: float) -> FloatArray:
    degree = source_patch.degree
    target_count = int(target_patch.element_counts[axis])
    target_dofs = target_count + degree
    target_knots = target_patch.knots[axis]
    target_coordinates = np.array(
        [np.mean(target_knots[basis_index + 1 : basis_index + degree + 1]) for basis_index in range(target_dofs)]
    )
    target_collocation = _evaluate_full_axis_basis(target_knots, degree, target_count, target_coordinates)
    target_interval = target_patch.box[2 * axis : 2 * axis + 2]
    physical_points = target_interval[0] + np.diff(target_interval)[0] * target_coordinates
    source_interval = source_patch.box[2 * axis : 2 * axis + 2]
    source_coordinates = (physical_points - source_interval[0]) / np.diff(source_interval)[0]
    source_values = _evaluate_full_axis_basis(
        source_patch.knots[axis], degree, int(source_patch.element_counts[axis]), source_coordinates
    )
    transfer = linalg.solve(target_collocation, source_values)
    scale = float(np.max(np.abs(transfer)))
    transfer[np.abs(transfer) <= tolerance * max(scale, np.finfo(float).tiny)] = 0.0
    return transfer

def _evaluate_full_axis_basis(
    knots: FloatArray, degree: int, element_count: int, coordinates: FloatArray
) -> FloatArray:
    axis_dofs = element_count + degree
    matrix = np.zeros((coordinates.size, axis_dofs))
    for point_index, coordinate_input in enumerate(coordinates):
        coordinate = float(np.clip(coordinate_input, 0.0, 1.0))
        element = min(int(np.floor(coordinate * element_count)), element_count - 1)
        ids = np.arange(element, element + degree + 1, dtype=np.int64)
        values, _, _ = bspline_local_values(knots, degree, ids, coordinate)
        matrix[point_index, ids] = values
    return matrix

def project_orbitals(
    old_patches: Sequence[Patch],
    old_orbitals: ArrayLike,
    new_patches: Sequence[Patch],
    new_static: Any,
    transfer_cache: dict[tuple[int, ...], FloatArray],
) -> FloatArray:
    """Prolong occupied orbitals by exact tensor-product knot insertion."""

    old_coefficients = np.asarray(old_orbitals, dtype=np.float64)
    new_total_dofs = active_total_dofs(new_patches)
    orbital_count = old_coefficients.shape[1]
    projected = np.zeros((new_total_dofs, orbital_count))
    patch_maps = _build_projection_patch_maps(old_patches, new_patches)
    for target, mapping in zip(new_patches, patch_maps, strict=True):
        source = old_patches[mapping.source_patch_index]
        target_ids = np.flatnonzero(target.basis_active)
        if mapping.refinement_ratio == 1:
            projected[target.full_dofs[target_ids]] = old_coefficients[source.full_dofs[target_ids]]
            continue
        source_values = np.zeros((source.local_basis_count, orbital_count))
        source_ids = np.flatnonzero(source.basis_active)
        source_values[source_ids] = old_coefficients[source.full_dofs[source_ids]]
        matrices = tuple(_knot_insertion_transfer(source, target, axis, mapping, transfer_cache) for axis in range(3))
        target_values = _tensor_transform(
            source_values.reshape(tuple(source.dof_shape) + (orbital_count,), order="F"), matrices
        ).reshape((target.local_basis_count, orbital_count), order="F")
        projected[target.full_dofs[target_ids]] = target_values[target_ids]
    projected[new_static.boundary_dofs] = 0.0
    free_dofs = np.asarray(new_static.free_dofs, dtype=np.int64)
    free_mass = new_static.free_mass
    gram = projected[free_dofs].T @ (free_mass @ projected[free_dofs])
    gram = 0.5 * (gram + gram.T)
    cholesky = linalg.cholesky(gram)
    projected[free_dofs, :] = linalg.solve_triangular(
        cholesky.T, projected[free_dofs, :].T, lower=True
    ).T
    return projected

def _build_projection_patch_maps(
    old_patches: Sequence[Patch], new_patches: Sequence[Patch]
) -> tuple[_ProjectionPatchMap, ...]:
    "Map a target patch to its source patch and dyadic refinement."

    old_uid_indices = {patch.uid: index for index, patch in enumerate(old_patches)}
    mappings: list[_ProjectionPatchMap] = []
    for target in new_patches:
        if target.uid in old_uid_indices:
            source_index = old_uid_indices[target.uid]
            mappings.append(_ProjectionPatchMap(source_index, (0, 0, 0), 1))
            continue
        source_index = old_uid_indices[target.parent_uid]
        source = old_patches[source_index]
        refinement_depth = target.level - source.level
        refinement_ratio = 2**refinement_depth
        offsets: list[int] = []
        for axis in range(3):
            nodes = source.nodes[axis]
            lower = float(target.box[2 * axis])
            upper = float(target.box[2 * axis + 1])
            scale = max(1.0, abs(lower), abs(upper), float(np.max(np.abs(nodes))))
            tolerance = 1.0e3 * np.finfo(np.float64).eps * scale
            lower_matches = np.flatnonzero(np.abs(nodes - lower) <= tolerance)
            lower_index = int(lower_matches[0])
            offsets.append(lower_index)
        mappings.append(_ProjectionPatchMap(source_index, tuple(offsets), refinement_ratio))
    return tuple(mappings)
