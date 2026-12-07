"""Assemble the molecular volume and SIPDG interface operators."""

from iga_common.discretization.assembly import (
    FloatArray,
    IntArray,
    BoolArray,
    SparseMatrix,
    FaceTemplate,
    FacePiecePlan,
    InterfacePlan,
    _VolumeCell,
    _TensorTemplate,
    VolumeTemplateCache,
    SingularTemplateCache,
    external_potential,
    singular_coulomb_matrix,
    patch_matrix_key,
    _volume_pattern_key,
    _tensor_template,
    _interface_face_factors,
    _face_pattern_key,
    _triplet_matrix,
    _paired_triplet_matrix,
    _symmetric_dense,
    _local_interface_operator,
)

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from iga_common.discretization.bspline import (
    BasisEvaluationCache,
    tensor_basis_values_on_cell,
)
from iga_common.discretization.mesh import (
    Interface,
    active_total_dofs,
    clone_patch,
    element_basis_ids,
    element_basis_dofs,
    element_box,
    list_matching_interfaces,
    number_dofs,
)
from iga_common.discretization.model import Patch
from iga_common.discretization.quadrature import (
    accumulate_sparse_values,
    gauss_legendre_rule,
    map_tensor_product_rule,
)
from numpy.typing import ArrayLike

@dataclass(frozen=True)
class StaticOperators:
    """Store static Kohn-Sham volume and SIPDG operators."""

    kinetic: SparseMatrix
    external: SparseMatrix
    mass: SparseMatrix
    free_mass: SparseMatrix
    trace_flags: BoolArray
    patch_ids: IntArray
    free_dofs: IntArray
    boundary_dofs: IntArray
    total_dofs: int
    patch_count: int
    interface_plan: "InterfacePlan"

@dataclass(frozen=True)
class _PatchMatrices:
    "Cache the patch volume matrices."

    kinetic: SparseMatrix
    external: SparseMatrix
    mass: SparseMatrix

@dataclass(frozen=True)
class _InterfacePair:
    "Cache the compressed SIPDG patch-pair contribution."

    operator: SparseMatrix
    trace_flags: BoolArray
    plan: InterfacePlan

VolumeCache = dict[tuple[Any, ...], _PatchMatrices]
InterfaceCache = dict[tuple[Any, ...], _InterfacePair]

def _assemble_interfaces_core(
    patches: tuple[Patch, ...] | list[Patch],
    config,
    total_dofs: int,
    interfaces: tuple[Interface, ...] | None = None,
    retained_faces: dict | None = None,
    retained_operators: dict | None = None,
    *,
    map_element_blocks,
) -> tuple[SparseMatrix, BoolArray, InterfacePlan]:
    """Assemble SIPDG faces from reusable level/orientation trace patterns."""

    if interfaces is None:
        interfaces = list_matching_interfaces(patches)
    trace_flags = np.zeros(total_dofs, dtype=np.bool_)
    rule_points, rule_weights = gauss_legendre_rule(config.quadrature_order)
    face_specs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    local_specs: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    piece_groups: list[list[tuple[Any, ...]]] = []
    plan_pieces: list[FacePiecePlan] = []
    for interface in interfaces:
        piece_specs: list[tuple[Any, ...]] = []
        first_patch = patches[interface.patch_i]
        second_patch = patches[interface.patch_j]
        normal_axis = int(interface.axis)
        first_spacing = float(first_patch.cell_sizes[normal_axis])
        second_spacing = float(second_patch.cell_sizes[normal_axis])
        face_degree = max(first_patch.degree, second_patch.degree) + 1
        face_size = 1.0 / (1.0 / first_spacing + 1.0 / second_spacing)
        penalty = float(config.penalty_constant) / face_size
        for piece in interface.pieces:
            first_key = _face_pattern_key(
                first_patch,
                piece.cell_i,
                normal_axis,
                float(interface.fixed),
                interface.tangent_axes,
                piece.tangent_bounds,
            )
            second_key = _face_pattern_key(
                second_patch,
                piece.cell_j,
                normal_axis,
                float(interface.fixed),
                interface.tangent_axes,
                piece.tangent_bounds,
            )
            face_specs.setdefault(
                first_key,
                (
                    first_patch,
                    piece.cell_i,
                    normal_axis,
                    float(interface.fixed),
                    interface.tangent_axes,
                    piece.tangent_bounds,
                ),
            )
            face_specs.setdefault(
                second_key,
                (
                    second_patch,
                    piece.cell_j,
                    normal_axis,
                    float(interface.fixed),
                    interface.tangent_axes,
                    piece.tangent_bounds,
                ),
            )
            local_key = (first_key, second_key, float(penalty).hex())
            local_specs.setdefault(local_key, (first_key, second_key, normal_axis, penalty))
            first_local = element_basis_ids(first_patch, piece.cell_i)
            second_local = element_basis_ids(second_patch, piece.cell_j)
            first_dofs = element_basis_dofs(first_patch, piece.cell_i)
            second_dofs = element_basis_dofs(second_patch, piece.cell_j)
            piece_specs.append((first_key, second_key, local_key, first_dofs, second_dofs))
            plan_pieces.append(
                FacePiecePlan(
                    patch_i=interface.patch_i,
                    patch_j=interface.patch_j,
                    local_i=first_local,
                    local_j=second_local,
                    dofs_i=first_dofs,
                    dofs_j=second_dofs,
                    key_i=first_key,
                    key_j=second_key,
                    face_size=face_size,
                    face_degree=face_degree,
                )
            )
        piece_groups.append(piece_specs)

    face_keys = tuple(face_specs)
    face_cache = {} if retained_faces is None else retained_faces
    face_spec_items = [item for item in face_specs.items() if item[0] not in face_cache]
    face_specs.clear()

    def evaluate_face_patterns(first: int, stop: int) -> list[tuple[tuple[Any, ...], tuple[Any, ...]]]:
        basis_cache: BasisEvaluationCache = {}
        results = []
        try:
            for key, spec in face_spec_items[first:stop]:
                estimator_factors = _interface_face_factors(*spec, rule_points, rule_weights, basis_cache)
                polynomial_points, polynomial_weights = gauss_legendre_rule(spec[0].degree + 1)
                polynomial_factors = _interface_face_factors(*spec, polynomial_points, polynomial_weights, basis_cache)
                results.append((key, estimator_factors + (polynomial_factors,)))
        finally:
            basis_cache.clear()
        return results

    for face_block in map_element_blocks(evaluate_face_patterns, len(face_spec_items), 1):
        face_cache.update(face_block)
    face_spec_items.clear()

    local_cache = {} if retained_operators is None else retained_operators
    local_spec_items = [item for item in local_specs.items() if item[0] not in local_cache]
    local_specs.clear()

    def evaluate_local_patterns(first: int, stop: int) -> list[tuple[tuple[Any, ...], FloatArray]]:
        results = []
        for key, (first_key, second_key, normal_axis, penalty) in local_spec_items[first:stop]:
            first_factors = face_cache[first_key][5]
            second_factors = face_cache[second_key][5]
            results.append(
                (
                    key,
                    _local_interface_operator(
                        first_factors[0],
                        first_factors[1],
                        first_factors[2],
                        second_factors[0],
                        second_factors[1],
                        second_factors[2],
                        normal_axis,
                        penalty,
                    ),
                )
            )
        return results

    for local_block in map_element_blocks(evaluate_local_patterns, len(local_spec_items), 1):
        local_cache.update(local_block)
    local_spec_items.clear()

    plan = InterfacePlan(
        interfaces=tuple(interfaces),
        pieces=tuple(plan_pieces),
        templates={
            key: FaceTemplate(face_cache[key][0], face_cache[key][1], face_cache[key][4], int(key[1]))
            for key in face_keys
        },
        quadrature_order=int(config.quadrature_order),
    )

    triplet_batches = []
    batch_specs = []
    batch_count = 0
    maximum_batch_entries = 4_000_000
    for piece_specs in piece_groups:
        for spec in piece_specs:
            first_key, second_key, _, _, _ = spec
            count = face_cache[first_key][2].size + face_cache[second_key][2].size
            local_count = count * (count + 1) // 2
            if batch_specs and batch_count + local_count > maximum_batch_entries:
                triplet_batches.append((batch_specs, batch_count))
                batch_specs = []
                batch_count = 0
            batch_specs.append(spec)
            batch_count += local_count
    if batch_specs:
        triplet_batches.append((batch_specs, batch_count))
    triangle_cache: dict[int, tuple[IntArray, IntArray]] = {}
    upper = sparse.csc_matrix((total_dofs, total_dofs), dtype=np.float64)
    for batch_specs, entry_count in triplet_batches:
        rows = np.empty(entry_count, dtype=np.int32)
        columns = np.empty(entry_count, dtype=np.int32)
        values = np.empty(entry_count)
        cursor = 0
        for first_key, second_key, local_key, first_global, second_global in batch_specs:
            first_factors = face_cache[first_key]
            second_factors = face_cache[second_key]
            selected = np.concatenate((first_global[first_factors[2]], second_global[second_factors[2]]))
            count = selected.size
            triangle = triangle_cache.get(count)
            if triangle is None:
                triangle = np.triu_indices(count)
                triangle_cache[count] = triangle
            local_rows, local_columns = triangle
            local_count = local_rows.size
            selected_entries = slice(cursor, cursor + local_count)
            rows[selected_entries] = selected[local_rows]
            columns[selected_entries] = selected[local_columns]
            values[selected_entries] = local_cache[local_key][local_rows, local_columns]
            trace_flags[first_global[first_factors[3]]] = True
            trace_flags[second_global[second_factors[3]]] = True
            cursor += local_count
        upper += _triplet_matrix(rows, columns, values, total_dofs)
    piece_groups.clear()
    triplet_batches.clear()
    interface_operator = _canonical_sparse(upper + upper.T - sparse.diags(upper.diagonal(), format="csc"))
    return interface_operator, trace_flags, plan

def assemble_interfaces(
    patches: tuple[Patch, ...] | list[Patch],
    config,
    total_dofs: int,
    cache: InterfaceCache | None = None,
    face_cache: dict | None = None,
    operator_cache: dict | None = None,
    *,
    map_element_blocks,
) -> tuple[SparseMatrix, BoolArray, InterfacePlan]:
    "Assemble faces using cached patch-pair blocks."

    retained = tuple(patches)
    if cache is None or len(retained) < 2:
        return _assemble_interfaces_core(
            retained, config, total_dofs, retained_faces=face_cache, retained_operators=operator_cache,
            map_element_blocks=map_element_blocks,
        )

    interfaces = list_matching_interfaces(retained)
    groups: dict[tuple[int, int], list[Interface]] = defaultdict(list)
    for interface in interfaces:
        pair = tuple(sorted((interface.patch_i, interface.patch_j)))
        groups[pair].append(interface)

    entries = []
    for (first, second), pair_interfaces in groups.items():
        first_patch = retained[first]
        second_patch = retained[second]
        key = (
            patch_matrix_key(first_patch),
            patch_matrix_key(second_patch),
            int(config.quadrature_order),
            float(config.penalty_constant).hex(),
        )
        entry = cache.get(key)
        if entry is None:
            pair_patches = number_dofs([clone_patch(first_patch), clone_patch(second_patch)])
            local = {first: 0, second: 1}
            local_interfaces = tuple(
                Interface(
                    patch_i=local[interface.patch_i],
                    patch_j=local[interface.patch_j],
                    axis=interface.axis,
                    normal=interface.normal,
                    fixed=interface.fixed,
                    tangent_axes=interface.tangent_axes,
                    tangent_bounds=interface.tangent_bounds,
                    cell_i=interface.cell_i,
                    cell_j=interface.cell_j,
                    pieces=interface.pieces,
                )
                for interface in pair_interfaces
            )
            pair_total = pair_patches[0].dofs.size + pair_patches[1].dofs.size
            operator, trace_flags, plan = _assemble_interfaces_core(
                pair_patches, config, pair_total, local_interfaces, face_cache, operator_cache,
                map_element_blocks=map_element_blocks,
            )
            entry = _InterfacePair(sparse.triu(operator, format="csc"), trace_flags, plan)
            cache[key] = entry
        entries.append((first, second, entry))

    templates: dict[tuple[Any, ...], FaceTemplate] = {}
    plan_pieces = []
    rows = []
    columns = []
    values = []
    trace_flags = np.zeros(total_dofs, dtype=np.bool_)
    for first, second, entry in entries:
        global_dofs = np.concatenate((retained[first].dofs, retained[second].dofs))
        trace_flags[global_dofs[entry.trace_flags]] = True
        coo = entry.operator.tocoo(copy=False)
        rows.append(global_dofs[coo.row])
        columns.append(global_dofs[coo.col])
        values.append(coo.data)
        templates.update(entry.plan.templates)
        global_patches = (first, second)
        for piece in entry.plan.pieces:
            plan_pieces.append(
                FacePiecePlan(
                    patch_i=global_patches[piece.patch_i],
                    patch_j=global_patches[piece.patch_j],
                    local_i=piece.local_i,
                    local_j=piece.local_j,
                    dofs_i=global_dofs[piece.dofs_i],
                    dofs_j=global_dofs[piece.dofs_j],
                    key_i=piece.key_i,
                    key_j=piece.key_j,
                    face_size=piece.face_size,
                    face_degree=piece.face_degree,
                )
            )
    plan = InterfacePlan(
        interfaces=interfaces,
        pieces=tuple(plan_pieces),
        templates=templates,
        quadrature_order=int(config.quadrature_order),
    )

    if values:
        operator = _mirror_upper(
            _triplet_matrix(np.concatenate(rows), np.concatenate(columns), np.concatenate(values), total_dofs)
        )
    else:
        operator = sparse.csc_matrix((total_dofs, total_dofs), dtype=np.float64)
    return operator, trace_flags, plan

def trim_volume_cache(cache: VolumeCache, patches: tuple[Patch, ...]) -> None:
    """Discard matrices belonging to replaced or modified patches."""

    retained = {patch_matrix_key(patch) for patch in patches}
    for key in tuple(cache):
        if key not in retained:
            del cache[key]

def trim_interface_cache(cache: InterfaceCache, patches: tuple[Patch, ...]) -> None:
    """Discard pair blocks touching a replaced or modified patch."""

    retained = {patch_matrix_key(patch) for patch in patches}
    for key in tuple(cache):
        if key[0] not in retained or key[1] not in retained:
            del cache[key]

def assemble_static_operators(
    patches: tuple[Patch, ...],
    config,
    volume_cache: VolumeCache,
    template_cache: VolumeTemplateCache,
    singular_cache: SingularTemplateCache,
    interface_cache: InterfaceCache | None = None,
    interface_face_cache: dict | None = None,
    interface_operator_cache: dict | None = None,
    quadrature_cache = None,
    *,
    map_element_blocks,
) -> StaticOperators:
    "Assemble the three-dimensional operators with patch caches."
    total_dofs = active_total_dofs(patches)
    patch_ids = np.empty(total_dofs, dtype=np.int64)
    rule_points, rule_weights = gauss_legendre_rule(config.quadrature_order)
    singular_points, singular_weights = gauss_legendre_rule(config.singular_quadrature_order)
    keys = tuple(patch_matrix_key(patch) for patch in patches)
    trim_volume_cache(volume_cache, patches)
    reused = np.asarray([key in volume_cache for key in keys], dtype=np.bool_)
    local_count = (int(patches[0].degree) + 1) ** 3
    local_rows, local_columns = np.triu_indices(local_count)
    entries_per_cell = local_rows.size
    groups: dict[tuple[Any, ...], list[_VolumeCell]] = defaultdict(list)
    work: dict[int, tuple[FloatArray, FloatArray, FloatArray, IntArray, IntArray]] = {}
    element_count = 0
    for patch_index, patch in enumerate(patches):
        patch_ids[patch.dofs] = patch_index
        active_linear = np.flatnonzero(patch.active_cells.ravel(order="F"))
        element_offset = element_count
        element_count += active_linear.size
        if reused[patch_index]:
            continue
        count = active_linear.size * entries_per_cell
        work[patch_index] = (
            np.empty(count),
            np.empty(count),
            np.empty(count),
            np.empty(count, dtype=np.int64),
            np.empty(count, dtype=np.int64),
        )
        for patch_ordinal, linear_index in enumerate(active_linear):
            cell = tuple(int(index) for index in np.unravel_index(linear_index, tuple(patch.element_counts), order="F"))
            pattern = _volume_pattern_key(patch, cell)
            basis_ids = element_basis_ids(patch, cell)
            record = _VolumeCell(
                ordinal=element_offset + patch_ordinal,
                patch_index=patch_index,
                patch_ordinal=patch_ordinal,
                cell=cell,
                box=element_box(patch, cell),
                basis_ids=basis_ids,
            )
            groups[pattern].append(record)
            first_entry = patch_ordinal * entries_per_cell
            selected = slice(first_entry, first_entry + entries_per_cell)
            work[patch_index][3][selected] = basis_ids[local_rows]
            work[patch_index][4][selected] = basis_ids[local_columns]

    basis_cache: BasisEvaluationCache = {}
    templates: dict[tuple[Any, ...], _TensorTemplate] = {}
    for key, group in groups.items():
        template = template_cache.get(key)
        if template is None:
            exemplar = group[0]
            template = _tensor_template(
                patches[exemplar.patch_index], exemplar.cell, exemplar.box, config.quadrature_order, basis_cache
            )
            template_cache[key] = template
        templates[key] = template
    basis_cache.clear()
    external_values = None
    if quadrature_cache is not None and quadrature_cache.quadrature_order == config.quadrature_order:
        external_values = quadrature_cache.external_values

    batch_tasks: list[tuple[list[_VolumeCell], _TensorTemplate]] = []
    for key, group in groups.items():
        patch_groups: dict[int, list[_VolumeCell]] = defaultdict(list)
        for record in group:
            patch_groups[record.patch_index].append(record)
        for patch_group in patch_groups.values():
            for start in range(0, len(patch_group), 16):
                batch_tasks.append((patch_group[start : start + 16], templates[key]))

    def assemble_batch_task_block(
        first: int, stop: int
    ) -> list[tuple[list[_VolumeCell], FloatArray, FloatArray, FloatArray]]:
        results = []
        for batch, template in batch_tasks[first:stop]:
            results.append(
                (
                    batch,
                    *_static_element_matrices_batch(
                        patches,
                        batch,
                        config,
                        template,
                        rule_points,
                        rule_weights,
                        singular_points,
                        singular_weights,
                        singular_cache,
                        external_values,
                    ),
                )
            )
        return results

    for result_block in map_element_blocks(assemble_batch_task_block, len(batch_tasks), 1):
        for (
            batch,
            block_kinetic,
            block_external,
            block_mass,
        ) in result_block:
            for batch_index, record in enumerate(batch):
                first_entry = record.patch_ordinal * entries_per_cell
                selected = slice(first_entry, first_entry + entries_per_cell)
                work[record.patch_index][0][selected] = block_kinetic[batch_index].ravel(order="F")
                work[record.patch_index][1][selected] = block_external[batch_index].ravel(order="F")
                work[record.patch_index][2][selected] = block_mass[batch_index].ravel(order="F")

    for patch_index, patch in enumerate(patches):
        if reused[patch_index]:
            continue
        kinetic_values, external_values, mass_values, rows, columns = work[patch_index]
        kinetic_upper, external_upper = _paired_triplet_matrix(
            rows, columns, kinetic_values, external_values, patch.local_basis_count
        )
        mass_upper = _triplet_matrix(rows, columns, mass_values, patch.local_basis_count)
        volume_cache[keys[patch_index]] = _PatchMatrices(
            kinetic=_mirror_upper(kinetic_upper),
            external=_mirror_upper(external_upper),
            mass=_mirror_upper(mass_upper),
        )
    kinetic_blocks = []
    external_blocks = []
    mass_blocks = []
    for patch, key in zip(patches, keys, strict=True):
        entry = volume_cache[key]
        active_ids = np.flatnonzero(patch.basis_active)
        kinetic_blocks.append(entry.kinetic[active_ids][:, active_ids])
        external_blocks.append(entry.external[active_ids][:, active_ids])
        mass_blocks.append(entry.mass[active_ids][:, active_ids])
    kinetic_volume = sparse.block_diag(kinetic_blocks, format="csc")
    external = sparse.block_diag(external_blocks, format="csc")
    mass = sparse.block_diag(mass_blocks, format="csc")
    interface_kinetic, trace_flags, interface_plan = assemble_interfaces(
        patches, config, total_dofs, interface_cache, interface_face_cache, interface_operator_cache,
        map_element_blocks=map_element_blocks,
    )
    kinetic = _canonical_sparse(kinetic_volume + interface_kinetic)
    external = _canonical_sparse(external)
    mass = _canonical_sparse(mass)
    free_dofs, boundary_dofs = free_dof_indices(patches, config.domain)
    free_mass = mass[free_dofs, :][:, free_dofs].tocsc()
    return StaticOperators(
        kinetic=kinetic,
        external=external,
        mass=mass,
        free_mass=free_mass,
        trace_flags=trace_flags,
        patch_ids=patch_ids,
        free_dofs=free_dofs,
        boundary_dofs=boundary_dofs,
        total_dofs=total_dofs,
        patch_count=len(patches),
        interface_plan=interface_plan,
    )

def assemble_local_potential(
    cache, values: FloatArray, total_dofs: int, elements_per_block: int = 4096,
    *,
    map_element_blocks,
) -> SparseMatrix:
    """Assemble a finite local potential in bounded active-cell blocks."""

    potential_values = np.asarray(values, dtype=np.float64).reshape(-1)
    block_size = int(elements_per_block)

    def assemble_block(first: int, stop: int) -> tuple[int, FloatArray]:
        return first, _assemble_local_potential_block(cache, potential_values, first, stop)

    plan = cache.matrix_plan
    data = np.zeros(plan.indices.size)
    entries_per_element = plan.local_rows.size
    for first, entries in map_element_blocks(
        assemble_block, len(cache.elements), min(block_size, 8), maximum_items_per_task=block_size
    ):
        start = first * entries_per_element
        stop = start + entries.size
        accumulate_sparse_values(data, plan.scatter[start:stop], entries)
    matrix = sparse.csc_matrix((data, plan.indices, plan.indptr), shape=(total_dofs, total_dofs))
    matrix = matrix + matrix.T - sparse.diags(matrix.diagonal(), format="csc")
    return _canonical_sparse(matrix)

def _assemble_local_potential_block(
    cache, potential_values: FloatArray, first: int, stop: int
) -> FloatArray:
    "Contract a contiguous block of cell matrices."

    quadrature_count = cache.quadrature_order
    points_per_element = quadrature_count**3
    first_point = first * points_per_element
    stop_point = stop * points_per_element
    weighted_flat = cache.weights[first_point:stop_point] * potential_values[first_point:stop_point]
    weighted_values = weighted_flat.reshape(
        stop - first, quadrature_count, quadrature_count, quadrature_count
    ).transpose(0, 3, 2, 1)
    pair_x = cache.pair_x[first:stop]
    pair_y = cache.pair_y[first:stop]
    pair_z = cache.pair_z[first:stop]
    contracted_x = np.einsum("nabc,nap->nbcp", weighted_values, pair_x, optimize=True)
    contracted_xy = np.einsum("nbcp,nbq->ncpq", contracted_x, pair_y, optimize=True)
    local_tensor = np.einsum("ncpq,ncr->npqr", contracted_xy, pair_z, optimize=True)
    plan = cache.matrix_plan
    return local_tensor[:, plan.axis_pairs[0], plan.axis_pairs[1], plan.axis_pairs[2]].reshape(-1)

def _static_element_matrices_batch(
    patches: tuple[Patch, ...] | list[Patch],
    records: list[_VolumeCell],
    config,
    template: _TensorTemplate,
    rule_points: FloatArray,
    rule_weights: FloatArray,
    singular_points: FloatArray,
    singular_weights: FloatArray,
    singular_cache: SingularTemplateCache,
    external_values: FloatArray | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Batch all regular translated cells and isolate Duffy singular cells."""

    batch_size = len(records)
    entry_count = template.mass.size
    sizes = np.asarray([record.box[1::2] - record.box[0::2] for record in records])
    volumes = np.prod(sizes, axis=1)
    kinetic = volumes[:, None] * (
        template.kinetic_x[None, :] / sizes[:, 0, None] ** 2
        + template.kinetic_y[None, :] / sizes[:, 1, None] ** 2
        + template.kinetic_z[None, :] / sizes[:, 2, None] ** 2
    )
    mass = volumes[:, None] * template.mass
    external = np.empty((batch_size, entry_count))
    regular_ids: list[int] = []
    singular_masks: list[BoolArray] = []
    for record in records:
        tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(record.box))))
        singular_masks.append(
            np.all(
                (config.centers >= record.box[0::2] - tolerance) & (config.centers <= record.box[1::2] + tolerance),
                axis=1,
            )
        )
    for batch_index, (record, singular_mask) in enumerate(zip(records, singular_masks, strict=True)):
        if not np.any(singular_mask):
            regular_ids.append(batch_index)
            continue
        local_external = _singular_element_potential(
            patches[record.patch_index],
            record.cell,
            record.box,
            rule_points,
            rule_weights,
            singular_points,
            singular_weights,
            config,
            singular_cache,
        )
        selected_rows = template.local_rows
        selected_columns = template.local_columns
        external[batch_index] = local_external[selected_rows, selected_columns]
    if regular_ids:
        selected = np.asarray(regular_ids, dtype=np.int64)
        sizes = np.asarray([records[index].box[1::2] - records[index].box[0::2] for index in regular_ids])
        volumes = np.prod(sizes, axis=1)
        if external_values is None:
            lower = np.asarray([records[index].box[0::2] for index in regular_ids], dtype=np.float64)
            points = lower[:, None, :] + sizes[:, None, :] * template.point_offsets
            distances = np.linalg.norm(points[:, :, None, :] - config.centers[None, None, :, :], axis=3)
            potential = -np.sum(config.charges[None, None, :] / distances, axis=2)
        else:
            points_per_cell = template.weights.size
            potential = np.stack(
                [
                    external_values[
                        records[index].ordinal * points_per_cell : (records[index].ordinal + 1) * points_per_cell
                    ]
                    for index in regular_ids
                ]
            )
        weighted = (
            (volumes[:, None] * template.weights[None, :] * potential)
            .reshape(selected.size, config.quadrature_order, config.quadrature_order, config.quadrature_order)
            .transpose(0, 3, 2, 1)
        )
        contracted_x = np.einsum("nabc,ap->nbcp", weighted, template.pair_x, optimize=True)
        contracted_xy = np.einsum("nbcp,bq->ncpq", contracted_x, template.pair_y, optimize=True)
        local_external = np.einsum("ncpq,cr->npqr", contracted_xy, template.pair_z, optimize=True)
        external[selected] = local_external[:, template.axis_pairs[0], template.axis_pairs[1], template.axis_pairs[2]]
    return kinetic, external, mass

def _singular_element_potential(
    patch: Patch,
    cell_indices: tuple[int, int, int],
    box: FloatArray,
    rule_points: FloatArray,
    rule_weights: FloatArray,
    singular_points: FloatArray,
    singular_weights: FloatArray,
    config,
    singular_cache: SingularTemplateCache,
) -> FloatArray:
    "Integrate Coulomb terms with regular and Duffy quadrature."

    physical_points, physical_weights = map_tensor_product_rule(box, rule_points, rule_weights)
    basis, _ = tensor_basis_values_on_cell(patch, cell_indices, physical_points)
    tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(box))))
    singular_mask = np.all(
        (config.centers >= box[0::2] - tolerance) & (config.centers <= box[1::2] + tolerance), axis=1
    )
    external = np.zeros((basis.shape[1], basis.shape[1]))
    regular_mask = ~singular_mask
    if np.any(regular_mask):
        regular_potential = external_potential(
            physical_points, config.centers[regular_mask, :], config.charges[regular_mask]
        )
        weighted_potential = physical_weights * regular_potential
        external += basis.T @ (basis * weighted_potential[:, None])
    for center_index in np.flatnonzero(singular_mask):
        center = config.centers[center_index, :]
        charge = float(config.charges[center_index])
        sizes = box[1::2] - box[0::2]
        length = float(np.max(sizes))
        scale = float(np.prod(sizes) / length)
        key = (
            _volume_pattern_key(patch, cell_indices),
            tuple(np.round((center - box[0::2]) / sizes, 14)),
            tuple(np.round(sizes / length, 14)),
            charge.hex(),
            singular_points.size,
        )
        entry = singular_cache.get(key)
        if entry is None:
            singular_matrix = singular_coulomb_matrix(
                patch, cell_indices, box, center, charge, singular_points, singular_weights
            )
            singular_cache[key] = singular_matrix / scale
        else:
            singular_matrix = scale * entry
        external += singular_matrix
    return _symmetric_dense(external)

def _mirror_upper(matrix: sparse.spmatrix) -> SparseMatrix:
    upper = sparse.csc_matrix(matrix)
    return _canonical_sparse(upper + upper.T - sparse.diags(upper.diagonal(), format="csc"))

def _canonical_sparse(matrix: sparse.spmatrix) -> SparseMatrix:
    result = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result

def free_dof_indices(patches: Sequence[Patch], domain: ArrayLike) -> tuple[IntArray, IntArray]:
    """Identify strong Dirichlet DoFs on the external active boundary."""

    physical_domain = np.asarray(domain, dtype=np.float64).reshape(-1)
    total_dofs = active_total_dofs(patches)
    boundary_mask = np.zeros(total_dofs, dtype=np.bool_)
    tolerance = 1.0e3 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(physical_domain))))
    for patch in patches:
        active_linear = np.flatnonzero(patch.active_cells.ravel(order="F"))
        for linear_index in active_linear:
            cell = tuple(int(index) for index in np.unravel_index(linear_index, tuple(patch.element_counts), order="F"))
            local_ids = element_basis_ids(patch, cell)
            basis_indices = np.column_stack(np.unravel_index(local_ids, tuple(patch.dof_shape), order="F"))
            on_boundary = np.zeros(local_ids.size, dtype=np.bool_)
            for axis in range(3):
                if cell[axis] == 0 and abs(patch.nodes[axis][0] - physical_domain[2 * axis]) <= tolerance:
                    on_boundary |= basis_indices[:, axis] == 0
                if (
                    cell[axis] == patch.element_counts[axis] - 1
                    and abs(patch.nodes[axis][-1] - physical_domain[2 * axis + 1]) <= tolerance
                ):
                    on_boundary |= basis_indices[:, axis] == patch.dof_shape[axis] - 1
            boundary_mask[patch.full_dofs[local_ids[on_boundary]]] = True
    boundary_dofs = np.flatnonzero(boundary_mask).astype(np.int64)
    free_dofs = np.flatnonzero(~boundary_mask).astype(np.int64)
    return free_dofs, boundary_dofs
