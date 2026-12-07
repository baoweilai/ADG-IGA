from iga_common.discretization.quadrature import (
    FloatArray,
    IntArray,
    QuadratureElement,
    SymmetricAssemblyPlan,
    gauss_legendre_rule,
    tensor_product_rule,
    map_tensor_product_rule,
    build_duffy_box_volume_rule,
    _quadrature_patch_key,
    _axis_factors,
    _axis_pattern_key,
    accumulate_sparse_values,
)

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from iga_common.molecular.quadrature import _combine_symmetric_plans, _symmetric_assembly_plan
from lih_adaptive.configuration import LiHConfig
from lih_adaptive.discretization.mesh import active_total_dofs, element_basis_dofs, element_box
from lih_adaptive.discretization.model import Patch
from lih_adaptive.runtime.parallel import map_element_blocks

@dataclass(frozen=True)
class QuadratureCache:
    """Store physical DFT quadrature and separable cell basis factors."""

    elements: tuple[QuadratureElement, ...]
    weights: FloatArray
    points: FloatArray
    external_values: FloatArray
    dofs: IntArray
    basis_x: FloatArray
    basis_y: FloatArray
    basis_z: FloatArray
    pair_x: FloatArray
    pair_y: FloatArray
    pair_z: FloatArray
    matrix_plan: SymmetricAssemblyPlan
    total_points: int
    quadrature_order: int
    basis_storage: str
    axis_pattern_count: int
    enumeration_seconds: float
    axis_basis_seconds: float
    element_build_seconds: float
    external_seconds: float
    matrix_plan_seconds: float
    reused_patch_count: int
    assembled_patch_count: int

@dataclass(frozen=True)
class _PatchQuadrature:
    "Cache the patch quadrature data."

    elements: tuple[QuadratureElement, ...]
    weights: FloatArray
    points: FloatArray
    external_values: FloatArray
    matrix_plan: SymmetricAssemblyPlan

QuadraturePatchCache = dict[tuple, _PatchQuadrature]

def build_quadrature_cache(
    patches: tuple[Patch, ...] | list[Patch], config: LiHConfig, patch_cache: QuadraturePatchCache | None = None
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
    element_tasks: list[tuple[int, int, tuple[int, int, int], FloatArray, slice]] = []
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
        counts = np.asarray(patch.element_counts, dtype=np.int64)
        for z_index in range(int(counts[2])):
            for y_index in range(int(counts[1])):
                for x_index in range(int(counts[0])):
                    indices = (x_index, y_index, z_index)
                    if not bool(patch.active_cells[indices]):
                        continue
                    cell_box = np.asarray(element_box(patch, indices), dtype=np.float64)
                    qslice = slice(offset, offset + points_per_cell)
                    element_tasks.append((element_offset, patch_index, indices, cell_box, qslice))
                    element_offset += 1
                    offset += points_per_cell
        patch_records.append((key, point_start, offset, element_start, element_offset, None))
    enumeration_seconds = perf_counter() - build_start
    axis_start = perf_counter()
    axis_factor_cache: dict[tuple, tuple[FloatArray, FloatArray]] = {}
    used_axis_keys: set[tuple] = set()
    for _, patch_index, indices, cell_box, _ in element_tasks:
        patch = patches[patch_index]
        for axis in range(3):
            key = _axis_pattern_key(patch, axis, indices[axis])
            used_axis_keys.add(key)
            if key in axis_factor_cache:
                continue
            axis_points = 0.5 * (
                (1.0 - rule_points) * cell_box[2 * axis] + (1.0 + rule_points) * cell_box[2 * axis + 1]
            )
            axis_factor_cache[key] = _axis_factors(patch, axis, indices[axis], axis_points)
    for patch_index, record in enumerate(patch_records):
        _, _, _, _, _, entry = record
        if entry is None:
            continue
        patch = patches[patch_index]
        for element in entry.elements:
            for axis in range(3):
                used_axis_keys.add(_axis_pattern_key(patch, axis, element.cell_indices[axis]))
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
                dofs=np.asarray(element_basis_dofs(patch, template.cell_indices), dtype=np.int64),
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
        for task_index in range(first, stop):
            element_index, patch_index, indices, cell_box, qslice = element_tasks[task_index]
            patch = patches[patch_index]
            cell_points, cell_weights = map_tensor_product_rule(cell_box, rule_points, rule_weights)
            points[qslice, :] = cell_points
            weights[qslice] = cell_weights
            basis_factors: list[FloatArray] = []
            second_factors: list[FloatArray] = []
            for axis in range(3):
                basis, second = axis_factor_cache[_axis_pattern_key(patch, axis, indices[axis])]
                basis_factors.append(basis)
                second_factors.append(second / patch.cell_sizes[axis] ** 2)
            geometry_scale = max(1.0, float(np.max(np.abs(cell_box))), float(np.max(np.abs(centers))))
            tolerance = 100.0 * np.finfo(np.float64).eps * geometry_scale
            nuclear_mask = np.all(
                (centers >= cell_box[0::2] - tolerance) & (centers <= cell_box[1::2] + tolerance), axis=1
            )
            elements[element_index] = QuadratureElement(
                patch_index=patch_index,
                cell_indices=indices,
                box=cell_box,
                dofs=np.asarray(element_basis_dofs(patch, indices), dtype=np.int64),
                nuclear_indices=np.flatnonzero(nuclear_mask).astype(np.int64, copy=False),
                basis_x=basis_factors[0],
                basis_y=basis_factors[1],
                basis_z=basis_factors[2],
                second_x=second_factors[0],
                second_y=second_factors[1],
                second_z=second_factors[2],
                qslice=qslice,
            )

    for _ in map_element_blocks(build_element_block, len(element_tasks), 2):
        pass
    retained_elements = tuple(element for element in elements if element is not None)
    element_build_seconds = perf_counter() - element_build_start
    dofs = np.stack([element.dofs for element in retained_elements])
    basis_x = np.stack([element.basis_x for element in retained_elements])
    basis_y = np.stack([element.basis_y for element in retained_elements])
    basis_z = np.stack([element.basis_z for element in retained_elements])
    axis_rows, axis_columns = np.triu_indices(basis_x.shape[2])
    pair_x = basis_x[:, :, axis_rows] * basis_x[:, :, axis_columns]
    pair_y = basis_y[:, :, axis_rows] * basis_y[:, :, axis_columns]
    pair_z = basis_z[:, :, axis_rows] * basis_z[:, :, axis_columns]
    plan_start = perf_counter()
    local_plans: list[SymmetricAssemblyPlan] = []
    for patch_index, record in enumerate(patch_records):
        _, _, _, element_start, element_stop, entry = record
        if entry is not None:
            local_plans.append(entry.matrix_plan)
            continue
        patch = patches[patch_index]
        local_plans.append(
            _symmetric_assembly_plan(dofs[element_start:element_stop] - int(patch.dofs[0]), patch.dofs.size)
        )
    matrix_plan = _combine_symmetric_plans(local_plans, patches)
    matrix_plan_seconds = perf_counter() - plan_start
    axis_pattern_count = len(used_axis_keys)
    axis_factor_cache.clear()
    from lih_adaptive.discretization.assembly import external_potential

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
            templates = tuple(
                QuadratureElement(
                    patch_index=patch_index,
                    cell_indices=element.cell_indices,
                    box=element.box,
                    dofs=element.dofs,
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
                matrix_plan=local_plans[patch_index],
            )
    return QuadratureCache(
        elements=retained_elements,
        weights=weights,
        points=points,
        external_values=external_values,
        dofs=dofs,
        basis_x=basis_x,
        basis_y=basis_y,
        basis_z=basis_z,
        pair_x=pair_x,
        pair_y=pair_y,
        pair_z=pair_z,
        matrix_plan=matrix_plan,
        total_points=total_points,
        quadrature_order=order,
        basis_storage="separable_1d",
        axis_pattern_count=axis_pattern_count,
        enumeration_seconds=enumeration_seconds,
        axis_basis_seconds=axis_basis_seconds,
        element_build_seconds=element_build_seconds,
        external_seconds=external_seconds,
        matrix_plan_seconds=matrix_plan_seconds,
        reused_patch_count=sum(record[-1] is not None for record in patch_records),
        assembled_patch_count=sum(record[-1] is None for record in patch_records),
    )
