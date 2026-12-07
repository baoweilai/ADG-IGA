from iga_common.discretization.quadrature import (
    FloatArray,
    IntArray,
    QuadratureElement,
    _PatchQuadratureElement,
    gauss_legendre_rule,
    tensor_product_rule,
    map_tensor_product_rule,
    _map_tensor_product_rule_batch,
    build_duffy_box_volume_rule,
    _quadrature_patch_key,
    _axis_factors,
    _axis_pattern_key,
)

from dataclasses import dataclass

from time import perf_counter

import numpy as np

from atom_adaptive.configuration import AtomConfig

from atom_adaptive.discretization.mesh import active_cell_geometry, element_basis_ids

from atom_adaptive.discretization.model import Patch

from atom_adaptive.runtime.parallel import map_element_blocks

@dataclass(frozen=True)
class QuadratureCache:
    """Store physical DFT quadrature and separable cell basis factors."""

    elements: tuple[QuadratureElement, ...]
    weights: FloatArray
    points: FloatArray
    external_values: FloatArray
    total_points: int
    quadrature_order: int
    basis_storage: str
    axis_pattern_count: int
    enumeration_seconds: float
    axis_basis_seconds: float
    element_build_seconds: float
    external_seconds: float
    reused_patch_count: int
    assembled_patch_count: int

@dataclass(frozen=True)
class _PatchQuadrature:
    "Cache the patch quadrature data."

    elements: tuple[_PatchQuadratureElement, ...]
    weights: FloatArray
    points: FloatArray
    external_values: FloatArray
    axis_keys: tuple[tuple, ...]

QuadraturePatchCache = dict[tuple, _PatchQuadrature]

def build_quadrature_cache(
    patches: tuple[Patch, ...] | list[Patch],
    config: AtomConfig,
    patch_cache: QuadraturePatchCache | None = None,
) -> QuadratureCache:
    """Cache physical DFT quadrature and separable one-dimensional factors."""

    build_start = perf_counter()
    order = int(config.dft_quadrature_order)
    rule_points, rule_weights = gauss_legendre_rule(order)
    active_cell_count = sum(int(np.count_nonzero(patch.active_cells)) for patch in patches)
    points_per_cell = order**3
    total_points = active_cell_count * points_per_cell
    points = np.empty((total_points, 3))
    weights = np.empty(total_points)
    external_values = np.empty(total_points)
    elements: list[QuadratureElement | None] = [None] * active_cell_count
    element_tasks: list[tuple[int, int, tuple[int, int, int], FloatArray, slice, IntArray]] = []
    patch_records: list[tuple[tuple, int, int, int, int, _PatchQuadrature | None]] = []
    offset = 0
    element_offset = 0
    centers = np.asarray(config.centers, dtype=np.float64)
    patch_keys = [_quadrature_patch_key(patch, order) for patch in patches]
    if patch_cache is not None:
        retained = set(patch_keys)
        for key in tuple(patch_cache):
            if key not in retained:
                del patch_cache[key]

    for patch_index, patch in enumerate(patches):
        key = patch_keys[patch_index]
        entry = patch_cache.get(key) if patch_cache is not None else None
        point_start = offset
        element_start = element_offset
        if entry is not None:
            element_offset += len(entry.elements)
            offset += len(entry.elements) * points_per_cell
            patch_records.append((key, point_start, offset, element_start, element_offset, entry))
            continue
        coordinates, boxes = active_cell_geometry(patch, "F")
        first_ids = (
            coordinates[0]
            + patch.dof_shape[0] * coordinates[1]
            + patch.dof_shape[0] * patch.dof_shape[1] * coordinates[2]
        )
        local_offsets = element_basis_ids(patch, (0, 0, 0))
        cell_dofs = patch.full_dofs[first_ids[:, None] + local_offsets]
        for ordinal, indices in enumerate(zip(*coordinates, strict=True)):
            qslice = slice(offset, offset + points_per_cell)
            element_tasks.append(
                (
                    element_offset,
                    patch_index,
                    tuple(int(index) for index in indices),
                    boxes[ordinal],
                    qslice,
                    cell_dofs[ordinal],
                )
            )
            element_offset += 1
            offset += points_per_cell
        patch_records.append((key, point_start, offset, element_start, element_offset, None))
    enumeration_seconds = perf_counter() - build_start
    axis_start = perf_counter()
    axis_factor_cache: dict[tuple, tuple[FloatArray, FloatArray]] = {}
    used_axis_keys: set[tuple] = set()
    patch_axis_keys = [set() for patch in patches]
    patch_factors = {
        index: tuple({} for axis in range(3)) for index, record in enumerate(patch_records) if record[-1] is None
    }
    for _, patch_index, indices, cell_box, _, _ in element_tasks:
        patch = patches[patch_index]
        for axis in range(3):
            key = _axis_pattern_key(patch, axis, indices[axis])
            used_axis_keys.add(key)
            patch_axis_keys[patch_index].add(key)
            if key not in axis_factor_cache:
                axis_points = 0.5 * (
                    (1.0 - rule_points) * cell_box[2 * axis] + (1.0 + rule_points) * cell_box[2 * axis + 1]
                )
                axis_factor_cache[key] = _axis_factors(patch, axis, indices[axis], axis_points)
            factors = patch_factors[patch_index][axis]
            if indices[axis] not in factors:
                basis, second = axis_factor_cache[key]
                factors[indices[axis]] = (basis, second / patch.cell_sizes[axis] ** 2)
    for record in patch_records:
        entry = record[-1]
        if entry is not None:
            used_axis_keys.update(entry.axis_keys)
    axis_basis_seconds = perf_counter() - axis_start

    element_build_start = perf_counter()
    for patch_index, record in enumerate(patch_records):
        _, point_start, point_stop, element_start, element_stop, entry = record
        if entry is None:
            continue
        points[point_start:point_stop] = entry.points
        weights[point_start:point_stop] = entry.weights
        external_values[point_start:point_stop] = entry.external_values
        patch = patches[patch_index]
        for local_index, template in enumerate(entry.elements):
            qstart = point_start + local_index * points_per_cell
            elements[element_start + local_index] = QuadratureElement(
                patch_index=patch_index,
                cell_indices=template.cell_indices,
                box=template.box,
                dofs=patch.dofs[template.local_dofs],
                nuclear_indices=template.nuclear_indices,
                basis_x=template.basis_x,
                basis_y=template.basis_y,
                basis_z=template.basis_z,
                second_x=template.second_x,
                second_y=template.second_y,
                second_z=template.second_z,
                qslice=slice(qstart, qstart + points_per_cell),
            )

    def build_element_block(first: int, stop: int) -> None:
        for block_start in range(first, stop, 128):
            tasks = element_tasks[block_start : min(block_start + 128, stop)]
            boxes = np.stack([task[3] for task in tasks])
            cell_points, cell_weights = _map_tensor_product_rule_batch(boxes, rule_points, rule_weights)
            tolerance = (
                100.0
                * np.finfo(np.float64).eps
                * np.maximum(np.max(np.abs(boxes), axis=1), max(1.0, float(np.max(np.abs(centers)))))
            )
            nuclear_mask = np.all(
                (centers[None] >= boxes[:, None, 0::2] - tolerance[:, None, None])
                & (centers[None] <= boxes[:, None, 1::2] + tolerance[:, None, None]),
                axis=2,
            )
            for ordinal, task in enumerate(tasks):
                element_index, patch_index, indices, cell_box, qslice, dofs = task
                factors = patch_factors[patch_index]
                x, y, z = (factors[axis][indices[axis]] for axis in range(3))
                points[qslice, :] = cell_points[ordinal]
                weights[qslice] = cell_weights[ordinal]
                elements[element_index] = QuadratureElement(
                    patch_index=patch_index,
                    cell_indices=indices,
                    box=cell_box,
                    dofs=dofs,
                    nuclear_indices=np.flatnonzero(nuclear_mask[ordinal]),
                    basis_x=x[0],
                    basis_y=y[0],
                    basis_z=z[0],
                    second_x=x[1],
                    second_y=y[1],
                    second_z=z[1],
                    qslice=qslice,
                )

    for _ in map_element_blocks(build_element_block, len(element_tasks), 2):
        pass
    retained_elements = tuple(element for element in elements if element is not None)
    element_build_seconds = perf_counter() - element_build_start
    axis_pattern_count = len(used_axis_keys)
    axis_factor_cache.clear()
    from atom_adaptive.discretization.assembly import external_potential

    external_start = perf_counter()
    for _, point_start, point_stop, _, _, entry in patch_records:
        if entry is None:
            external_values[point_start:point_stop] = external_potential(
                points[point_start:point_stop], centers, config.charges
            )
    external_seconds = perf_counter() - external_start
    if patch_cache is not None:
        for patch_index, record in enumerate(patch_records):
            key, point_start, point_stop, element_start, element_stop, entry = record
            if entry is not None:
                continue
            patch_dof_offset = int(patches[patch_index].dofs[0])
            templates = tuple(
                _PatchQuadratureElement(
                    cell_indices=element.cell_indices,
                    box=element.box,
                    local_dofs=np.asarray(element.dofs - patch_dof_offset, dtype=np.int64),
                    nuclear_indices=element.nuclear_indices,
                    basis_x=element.basis_x,
                    basis_y=element.basis_y,
                    basis_z=element.basis_z,
                    second_x=element.second_x,
                    second_y=element.second_y,
                    second_z=element.second_z,
                    qslice=slice(element.qslice.start - point_start, element.qslice.stop - point_start),
                )
                for element in retained_elements[element_start:element_stop]
            )
            patch_cache[key] = _PatchQuadrature(
                elements=templates,
                weights=weights[point_start:point_stop].copy(),
                points=points[point_start:point_stop].copy(),
                external_values=external_values[point_start:point_stop].copy(),
                axis_keys=tuple(patch_axis_keys[patch_index]),
            )
    return QuadratureCache(
        elements=retained_elements,
        weights=weights,
        points=points,
        external_values=external_values,
        total_points=total_points,
        quadrature_order=order,
        basis_storage="separable_1d",
        axis_pattern_count=axis_pattern_count,
        enumeration_seconds=enumeration_seconds,
        axis_basis_seconds=axis_basis_seconds,
        element_build_seconds=element_build_seconds,
        external_seconds=external_seconds,
        reused_patch_count=sum(record[-1] is not None for record in patch_records),
        assembled_patch_count=sum(record[-1] is None for record in patch_records),
    )
