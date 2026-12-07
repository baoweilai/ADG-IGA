"""Independent adaptive Hartree discretization and Kohn-Sham coupling."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import comb, factorial, pi
from threading import Lock
from typing import Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from sksparse.cholmod import cholesky

from iga_common.discretization.assembly import InterfacePlan, patch_matrix_key
from iga_common.discretization.mesh import active_total_dofs, element_basis_ids, enumerate_active_elements
from iga_common.discretization.bspline import (
    BasisEvaluationCache,
    bspline_local_values,
    open_uniform_knots,
    tensor_basis_values_normal_on_face,
)
from iga_common.discretization.model import ActiveMesh, Patch
from iga_common.discretization.quadrature import (
    SymmetricAssemblyPlan,
    accumulate_sparse_values,
    gauss_legendre_rule,
)
from iga_common.molecular.assembly import assemble_interfaces, free_dof_indices
from iga_common.solvers.preconditioner import (
    TbdgPreconditioner,
    TbdgPreconditionerInfo,
    build_hartree_tbdg_preconditioner,
    TbdgSymbolicCache,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

@dataclass(frozen=True)
class BoundaryPatchModel:
    """Map complete Cartesian moments to one patch boundary trace."""

    patch_index: int
    global_dofs: IntArray
    projection: FloatArray
    face_count: int

@dataclass(frozen=True)
class _BoundaryPatchTemplate:
    boundary_ids: IntArray
    projection: FloatArray
    face_count: int
    target_count: int

BoundaryCache = dict[tuple, _BoundaryPatchTemplate]

@dataclass(frozen=True)
class MultipoleBoundaryModel:
    """Store the precomputed complete Cartesian L6 trace projection."""

    patch_models: Tuple[BoundaryPatchModel, ...]
    multi_indices: IntArray
    center: FloatArray
    target_count: int

    @property
    def moment_count(self) -> int:
        return self.multi_indices.shape[0]

@dataclass
class HartreeSolver:
    """Own the explicit matrix reused by TB-DG and every SCF Poisson solve."""

    patches: Tuple[Patch, ...]
    mesh: ActiveMesh
    domain: FloatArray
    degree: int
    total_dofs: int
    free_dofs: IntArray
    boundary_dofs: IntArray
    operator_matrix: sparse.csc_matrix
    free_operator_matrix: sparse.csc_matrix
    free_scaling: FloatArray
    trace_flags: NDArray[np.bool_]
    preconditioner: TbdgPreconditioner
    preconditioner_info: TbdgPreconditionerInfo
    interface_plan: InterfacePlan
    boundary_model: MultipoleBoundaryModel
    linear_tolerance: float
    linear_max_iterations: int
    initial_coefficients: Optional[FloatArray] = None

@dataclass(frozen=True)
class AxisCross:
    """Store one common-cell density and triple-product transform."""

    density_cross: FloatArray
    triple: FloatArray
    ks_point_indices: IntArray
    hartree_values_at_ks_points: FloatArray

@dataclass(frozen=True)
class HartreeOverlap:
    """Store one positive-volume KS/Hartree common-refinement cell."""

    hartree_element_index: int
    hartree_dofs: IntArray
    box: FloatArray
    x: AxisCross
    y: AxisCross
    z: AxisCross

@dataclass(frozen=True)
class HartreeCouplingEntry:
    """Store all Hartree overlaps of one Kohn-Sham quadrature cell."""
    qslice: slice
    box: FloatArray
    moment_x: FloatArray
    moment_y: FloatArray
    moment_z: FloatArray
    overlaps: Tuple[HartreeOverlap, ...]

@dataclass(frozen=True)
class HartreeCouplingArrays:
    """Pack fixed common-refinement factors used throughout SCF."""

    overlap_offsets: IntArray
    overlap_owners: IntArray
    hartree_dofs: IntArray
    overlap_patterns: IntArray
    triple_factors: FloatArray
    density_factors: FloatArray
    moment_patterns: IntArray
    moment_factors: FloatArray

@dataclass(frozen=True)
class HartreeEvaluationBatch:
    """Pack one fixed-shape Hartree-to-KS evaluation batch."""

    overlap_indices: IntArray
    point_indices: IntArray
    pattern_x: IntArray
    pattern_y: IntArray
    pattern_z: IntArray
    factors_x: FloatArray
    factors_y: FloatArray
    factors_z: FloatArray

@dataclass(frozen=True)
class HartreeCoupling:
    """Store separable common-refinement maps between KS and Hartree meshes."""

    entries: Tuple[HartreeCouplingEntry, ...]
    ks_total_dofs: int
    hartree_total_dofs: int
    hartree_local_axis_count: int
    quadrature_order: int
    density_degree: int
    density_recovery: FloatArray
    multi_indices: IntArray
    arrays: HartreeCouplingArrays
    evaluation_batches: Tuple[HartreeEvaluationBatch, ...]
    matrix_plan: SymmetricAssemblyPlan

@dataclass(frozen=True)
class _BoundaryFace:
    axis: int
    fixed: float
    cell_indices: Tuple[int, int, int]
    tangent_bounds: FloatArray
    boundary_local_ids: IntArray

def prepare_adaptive_hartree_solver(
    patches: Sequence[Patch],
    config,
    volume_cache: dict,
    boundary_cache: BoundaryCache,
    interface_cache: dict | None = None,
    interface_face_cache: dict | None = None,
    interface_operator_cache: dict | None = None,
    preconditioner_cache: TbdgSymbolicCache | None = None,
    *, map_element_blocks, sparse_blas_threads,
) -> HartreeSolver:
    """Assemble one configured-degree SIPDG operator for all SCF solves."""

    retained_patches = tuple(patches)
    mesh = enumerate_active_elements(retained_patches, config.root_cuts)
    total_dofs = mesh.total_dofs
    keys = tuple(patch_matrix_key(patch) for patch in retained_patches)
    retained_keys = set(keys)
    for key in tuple(volume_cache):
        if key not in retained_keys:
            del volume_cache[key]
    reused = np.asarray([key in volume_cache for key in keys], dtype=np.bool_)

    def assemble_patch_block(first: int, stop: int) -> list[tuple[int, sparse.csc_matrix]]:
        assembled = []
        for patch_index in range(first, stop):
            if reused[patch_index]:
                continue
            patch = retained_patches[patch_index]
            background = _assemble_patch_volume_matrix(patch)
            assembled.append((patch_index, background))
        return assembled

    for patch_block in map_element_blocks(assemble_patch_block, len(retained_patches), 1):
        for patch_index, background in patch_block:
            volume_cache[keys[patch_index]] = background
    volume_blocks = []
    volume_block_dofs = []
    for patch, key in zip(retained_patches, keys, strict=True):
        active_ids = np.flatnonzero(patch.basis_active)
        global_dofs = patch.full_dofs[active_ids]
        active = volume_cache[key][active_ids][:, active_ids]
        volume_blocks.append(_canonical_csc(active))
        volume_block_dofs.append(global_dofs)
    volume_operator = sparse.block_diag(volume_blocks, format="csc")
    interface_operator, trace_flags, interface_plan = _assemble_hartree_interfaces(
        retained_patches, config, total_dofs, interface_cache, interface_face_cache, interface_operator_cache,
        map_element_blocks=map_element_blocks,
    )
    raw_operator = _canonical_csc(volume_operator + interface_operator)
    operator = raw_operator
    diagonal = operator.diagonal()

    free_dofs, boundary_dofs = free_dof_indices(retained_patches, config.domain)
    preconditioner, preconditioner_info, free_operator = build_hartree_tbdg_preconditioner(
        operator,
        tuple(volume_block_dofs),
        free_dofs,
        trace_flags,
        config.structural_zero_tolerance,
        config.complete_cholesky_shift_growth,
        config.complete_cholesky_maximum_shift,
        preconditioner_cache,
    )
    boundary_model = _prepare_multipole_boundary_model(
        retained_patches, config, boundary_cache,
        map_element_blocks=map_element_blocks, sparse_blas_threads=sparse_blas_threads,
    )
    return HartreeSolver(
        patches=retained_patches,
        mesh=mesh,
        domain=np.asarray(config.domain, dtype=np.float64).copy(),
        degree=config.hartree_degree,
        total_dofs=total_dofs,
        free_dofs=np.asarray(free_dofs, dtype=np.int64),
        boundary_dofs=np.asarray(boundary_dofs, dtype=np.int64),
        operator_matrix=operator,
        free_operator_matrix=free_operator,
        free_scaling=1.0 / np.sqrt(diagonal[free_dofs]),
        trace_flags=trace_flags,
        preconditioner=preconditioner,
        preconditioner_info=preconditioner_info,
        interface_plan=interface_plan,
        boundary_model=boundary_model,
        linear_tolerance=config.hartree_pcg_tolerance,
        linear_max_iterations=config.hartree_pcg_max_iterations,
    )

def apply_adaptive_hartree_operator(solver: HartreeSolver, coefficients: FloatArray) -> FloatArray:
    """Apply the shared explicit physical Hartree matrix."""

    values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    return np.asarray(solver.operator_matrix @ values, dtype=np.float64)

def _prepare_multipole_boundary_model(
    patches: Tuple[Patch, ...], config, cache: BoundaryCache,
    *, map_element_blocks, sparse_blas_threads,
) -> MultipoleBoundaryModel:
    order = config.hartree_boundary_order
    multi_indices = cartesian_multi_indices(order)
    moment_count = multi_indices.shape[0]
    index_map = np.full((order + 1, order + 1, order + 1), -1, dtype=np.int64)
    for moment_index, alpha in enumerate(multi_indices):
        index_map[tuple(alpha)] = moment_index
    indices_by_degree = tuple(multi_indices[np.sum(multi_indices, axis=1) == degree] for degree in range(order + 1))
    half_binomial = np.empty(order + 1)
    half_binomial[0] = 1.0
    for degree in range(1, order + 1):
        half_binomial[degree] = half_binomial[degree - 1] * (-0.5 - (degree - 1)) / degree
    rule_points, rule_weights = gauss_legendre_rule(config.hartree_boundary_quadrature_order)
    center = np.zeros(3)
    tolerance = 1000.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(config.domain))))
    boundary_tasks = []
    for patch_index, patch in enumerate(patches):
        faces = _external_active_faces(patch, config.domain, tolerance)
        if not faces:
            continue
        key = _boundary_template_key(patch, faces, config)
        boundary_tasks.append((patch_index, patch, faces, key))
    retained_keys = {task[3] for task in boundary_tasks}
    for key in tuple(cache):
        if key not in retained_keys:
            del cache[key]

    def build_boundary_block(first: int, stop: int) -> list[tuple[int, tuple, _BoundaryPatchTemplate]]:
        block_models = []
        for patch_index, patch, faces, key in boundary_tasks[first:stop]:
            template = cache.get(key)
            if template is not None:
                block_models.append((patch_index, key, template))
                continue
            boundary_ids = np.unique(np.concatenate([face.boundary_local_ids for face in faces]))
            positions = np.full(patch.local_basis_count, -1, dtype=np.int64)
            positions[boundary_ids] = np.arange(boundary_ids.size)
            capacity = len(faces) * (patch.degree + 1) ** 4
            rows = np.empty(capacity, dtype=np.int32)
            columns = np.empty(capacity, dtype=np.int32)
            values = np.empty(capacity)
            entry_offset = 0
            moment_rhs = np.zeros((boundary_ids.size, moment_count))
            basis_cache: BasisEvaluationCache = {}
            polynomial_points, polynomial_weights = gauss_legendre_rule(patch.degree + 1)
            for face_first in range(0, len(faces), 64):
                face_records = []
                point_blocks = []
                for face in faces[face_first : face_first + 64]:
                    points, weights = _face_quadrature(
                        face.axis, face.fixed, face.tangent_bounds, rule_points, rule_weights
                    )
                    basis, _, local_ids = tensor_basis_values_normal_on_face(
                        patch, face.cell_indices, points, face.axis, face.fixed, cache=basis_cache
                    )
                    local_positions = positions[local_ids]
                    active = local_positions >= 0
                    selected_positions = local_positions[active]
                    face_basis = basis[:, active]
                    nonzero = np.any(face_basis != 0.0, axis=0)
                    selected_positions = selected_positions[nonzero]
                    face_basis = face_basis[:, nonzero]
                    mass_points, mass_weights = _face_quadrature(
                        face.axis, face.fixed, face.tangent_bounds, polynomial_points, polynomial_weights
                    )
                    mass_basis, _, _ = tensor_basis_values_normal_on_face(
                        patch, face.cell_indices, mass_points, face.axis, face.fixed, cache=basis_cache
                    )
                    mass_basis = mass_basis[:, active][:, nonzero]
                    face_mass = mass_basis.T @ (mass_weights[:, None] * mass_basis)
                    face_records.append((selected_positions, face_basis, weights, points.shape[0], face_mass))
                    point_blocks.append(points)
                all_points = np.vstack(point_blocks)
                all_coefficients = _multipole_trace_coefficients(
                    all_points, center, order, multi_indices, index_map, indices_by_degree, half_binomial
                )
                point_offset = 0
                for selected_positions, face_basis, weights, point_count, face_mass in face_records:
                    point_slice = slice(point_offset, point_offset + point_count)
                    coefficients = all_coefficients[point_slice]
                    count = selected_positions.size
                    stop = entry_offset + count**2
                    rows[entry_offset:stop] = np.repeat(selected_positions, count)
                    columns[entry_offset:stop] = np.tile(selected_positions, count)
                    values[entry_offset:stop] = face_mass.ravel()
                    moment_rhs[selected_positions] += face_basis.T @ (weights[:, None] * coefficients)
                    entry_offset = stop
                    point_offset += point_count
            basis_cache.clear()
            mass = sparse.coo_matrix(
                (values[:entry_offset], (rows[:entry_offset], columns[:entry_offset])),
                shape=(boundary_ids.size, boundary_ids.size),
            ).tocsc()
            mass = 0.5 * (mass + mass.T)
            mass.eliminate_zeros()
            with sparse_blas_threads():
                factor = cholesky(mass)
                projection = np.asarray(factor(moment_rhs))
            del factor, mass, moment_rhs, rows, columns, values
            template = _BoundaryPatchTemplate(
                boundary_ids=boundary_ids,
                projection=projection,
                face_count=len(faces),
                target_count=len(faces) * rule_points.size**2,
            )
            block_models.append((patch_index, key, template))
        return block_models

    templates = {}
    for model_block in map_element_blocks(build_boundary_block, len(boundary_tasks), 1):
        for patch_index, key, template in model_block:
            cache[key] = template
            templates[patch_index] = template
    patch_models = []
    target_count = 0
    for patch_index, patch, _, _ in boundary_tasks:
        template = templates[patch_index]
        global_dofs = np.asarray(patch.full_dofs, dtype=np.int64).ravel(order="F")[template.boundary_ids]
        patch_models.append(
            BoundaryPatchModel(
                patch_index=patch_index,
                global_dofs=global_dofs,
                projection=template.projection,
                face_count=template.face_count,
            )
        )
        target_count += template.target_count
    return MultipoleBoundaryModel(
        patch_models=tuple(patch_models),
        multi_indices=multi_indices,
        center=center,
        target_count=target_count,
    )

def _boundary_template_key(patch: Patch, faces: Tuple[_BoundaryFace, ...], config) -> tuple:
    return (
        patch.uid,
        patch.degree,
        config.hartree_boundary_order,
        config.hartree_boundary_quadrature_order,
        tuple(
            (
                face.axis,
                face.cell_indices,
                float(face.fixed).hex(),
                face.tangent_bounds.tobytes(),
                face.boundary_local_ids.tobytes(),
            )
            for face in faces
        ),
    )

def _external_active_faces(patch: Patch, domain: FloatArray, tolerance: float) -> Tuple[_BoundaryFace, ...]:
    faces = []
    shape = tuple(int(value) for value in patch.dof_shape)
    counts = tuple(int(value) for value in patch.element_counts)
    candidate_cells = np.zeros(counts, dtype=np.bool_, order="F")
    for axis in range(3):
        for side in range(2):
            if abs(float(patch.box[2 * axis + side]) - config_domain_value(domain, axis, side)) > tolerance:
                continue
            boundary_slice = [slice(None)] * 3
            boundary_slice[axis] = 0 if side == 0 else counts[axis] - 1
            candidate_cells[tuple(boundary_slice)] = True
    active_boundary = candidate_cells & np.asarray(patch.active_cells, dtype=np.bool_)
    for linear_index in np.flatnonzero(active_boundary.ravel(order="F")):
        cell = tuple(int(index) for index in np.unravel_index(linear_index, counts, order="F"))
        local_ids = np.asarray(element_basis_ids(patch, cell), dtype=np.int64)
        basis_indices = np.column_stack(np.unravel_index(local_ids, shape, order="F"))
        for axis in range(3):
            for side in range(2):
                node_index = cell[axis] + side
                fixed = float(patch.nodes[axis][node_index])
                if abs(fixed - config_domain_value(domain, axis, side)) > tolerance:
                    continue
                required_basis = 0 if side == 0 else shape[axis] - 1
                tangent_axes = [value for value in range(3) if value != axis]
                tangent_bounds = np.vstack(
                    [
                        patch.nodes[tangent_axis][cell[tangent_axis] : cell[tangent_axis] + 2]
                        for tangent_axis in tangent_axes
                    ]
                ).astype(np.float64)
                faces.append(
                    _BoundaryFace(
                        axis=axis,
                        fixed=fixed,
                        cell_indices=cell,
                        tangent_bounds=tangent_bounds,
                        boundary_local_ids=local_ids[basis_indices[:, axis] == required_basis],
                    )
                )
    return tuple(faces)

def config_domain_value(domain: FloatArray, axis: int, side: int) -> float:
    """Return one Cartesian domain endpoint."""

    return float(domain[2 * axis + side])

def _face_quadrature(
    normal_axis: int, fixed: float, tangent_bounds: FloatArray, rule_points: FloatArray, rule_weights: FloatArray
) -> Tuple[FloatArray, FloatArray]:
    tangent_axes = [axis for axis in range(3) if axis != normal_axis]
    axis_points = []
    axis_weights = []
    for tangent_index in range(2):
        bounds = tangent_bounds[tangent_index]
        axis_points.append(0.5 * ((1.0 - rule_points) * bounds[0] + (1.0 + rule_points) * bounds[1]))
        axis_weights.append(0.5 * (bounds[1] - bounds[0]) * rule_weights)
    first_grid, second_grid = np.meshgrid(axis_points[0], axis_points[1], indexing="ij")
    first_weights, second_weights = np.meshgrid(axis_weights[0], axis_weights[1], indexing="ij")
    points = np.empty((rule_points.size**2, 3))
    points[:, normal_axis] = fixed
    points[:, tangent_axes[0]] = first_grid.ravel(order="F")
    points[:, tangent_axes[1]] = second_grid.ravel(order="F")
    weights = (first_weights * second_weights).ravel(order="F")
    return points, weights

def cartesian_multi_indices(order: int) -> IntArray:
    """List nonnegative Cartesian multi-indices through total order L."""

    indices = np.empty((comb(order + 3, 3), 3), dtype=np.int64)
    entry = 0
    for degree in range(order + 1):
        for first in range(degree + 1):
            for second in range(degree - first + 1):
                indices[entry] = (first, second, degree - first - second)
                entry += 1
    return indices

def _multipole_trace_coefficients(
    points: FloatArray,
    center: FloatArray,
    order: int,
    multi_indices: IntArray,
    index_map: IntArray,
    indices_by_degree: Tuple[IntArray, ...],
    half_binomial: FloatArray,
) -> FloatArray:
    relative = points - center
    radius_squared = np.sum(relative**2, axis=1)
    coefficients = np.zeros((points.shape[0], multi_indices.shape[0]))
    for binomial_degree in range(order + 1):
        maximum_radial_pairs = min(binomial_degree, order - binomial_degree)
        radial_factor = half_binomial[binomial_degree] / radius_squared ** (binomial_degree + 0.5)
        for radial_pairs in range(maximum_radial_pairs + 1):
            linear_degree = binomial_degree - radial_pairs
            expansion_factor = radial_factor * comb(binomial_degree, radial_pairs) * (-2.0) ** linear_degree
            for beta in indices_by_degree[linear_degree]:
                linear_factor = _multinomial(linear_degree, beta) * np.prod(relative**beta, axis=1)
                for gamma in indices_by_degree[radial_pairs]:
                    alpha = beta + 2 * gamma
                    moment_index = index_map[tuple(alpha)]
                    coefficients[:, moment_index] += (
                        expansion_factor * linear_factor * _multinomial(radial_pairs, gamma)
                    )
    return coefficients

def _multinomial(degree: int, multi_index: IntArray) -> float:
    denominator = 1
    for value in multi_index:
        denominator *= factorial(int(value))
    return factorial(degree) / denominator

def _assemble_patch_volume_matrix(patch: Patch) -> sparse.csc_matrix:
    """Integrate polynomial Poisson terms with the Hartree degree plus one."""

    points, weights = gauss_legendre_rule(patch.degree + 1)
    local_dofs = (patch.degree + 1) ** 3
    axis_cache = {
        (axis, element): _axis_matrices(patch, axis, element, points, weights)
        for axis in range(3)
        for element in range(int(patch.element_counts[axis]))
    }
    active_cells = np.asarray(patch.active_cells, dtype=np.bool_)
    inactive_cells = ~active_cells
    if np.count_nonzero(active_cells) <= np.count_nonzero(inactive_cells):
        matrix = _assemble_cell_subset(patch, active_cells, local_dofs, axis_cache)
    else:
        matrix = _tensor_patch_poisson(patch, axis_cache)
        matrix -= _assemble_cell_subset(patch, inactive_cells, local_dofs, axis_cache)
    axis_cache.clear()
    return _canonical_csc(matrix)

def _tensor_patch_poisson(
    patch: Patch, axis_cache: dict[tuple[int, int], Tuple[FloatArray, FloatArray]]
) -> sparse.csc_matrix:
    mass = []
    stiffness = []
    for axis in range(3):
        axis_mass, axis_stiffness = _global_axis_matrices(patch, axis, axis_cache)
        mass.append(axis_mass)
        stiffness.append(axis_stiffness)
    matrix = (
        sparse.kron(mass[2], sparse.kron(mass[1], stiffness[0]))
        + sparse.kron(mass[2], sparse.kron(stiffness[1], mass[0]))
        + sparse.kron(stiffness[2], sparse.kron(mass[1], mass[0]))
    )
    return _canonical_csc(matrix)

def _global_axis_matrices(
    patch: Patch, axis: int, axis_cache: dict[tuple[int, int], Tuple[FloatArray, FloatArray]]
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix]:
    degree = patch.degree
    element_count = int(patch.element_counts[axis])
    local_rows, local_columns = np.triu_indices(degree + 1)
    local_entries = local_rows.size
    rows = np.empty(element_count * local_entries, dtype=np.int64)
    columns = np.empty_like(rows)
    mass_values = np.empty(rows.size)
    stiffness_values = np.empty(rows.size)
    offset = 0
    for element in range(element_count):
        local_mass, local_stiffness = axis_cache[(axis, element)]
        ids = np.arange(element, element + degree + 1, dtype=np.int64)
        target = slice(offset, offset + local_entries)
        rows[target] = ids[local_rows]
        columns[target] = ids[local_columns]
        mass_values[target] = local_mass[local_rows, local_columns]
        stiffness_values[target] = local_stiffness[local_rows, local_columns]
        offset += local_entries
    axis_dofs = element_count + degree
    mass = _mirror_upper(_triplet_csc(rows, columns, mass_values, (axis_dofs, axis_dofs)))
    stiffness = _mirror_upper(_triplet_csc(rows, columns, stiffness_values, (axis_dofs, axis_dofs)))
    return mass, stiffness

def _axis_matrices(
    patch: Patch, axis: int, element: int, rule_points: FloatArray, rule_weights: FloatArray
) -> Tuple[FloatArray, FloatArray]:
    interval = np.asarray(patch.nodes[axis][element : element + 2])
    points = 0.5 * ((1.0 - rule_points) * interval[0] + (1.0 + rule_points) * interval[1])
    weights = 0.5 * (interval[1] - interval[0]) * rule_weights
    patch_interval = patch.box[2 * axis : 2 * axis + 2]
    patch_length = patch_interval[1] - patch_interval[0]
    coordinates = (points - patch_interval[0]) / patch_length
    ids = np.arange(element, element + patch.degree + 1, dtype=np.int64)
    basis, first, _ = bspline_local_values(patch.knots[axis], patch.degree, ids, coordinates)
    derivative = first / patch_length
    mass = basis.T @ (weights[:, None] * basis)
    stiffness = derivative.T @ (weights[:, None] * derivative)
    return mass, stiffness

def _assemble_cell_subset(
    patch: Patch,
    cell_mask: NDArray[np.bool_],
    local_dof_count: int,
    axis_cache: dict[tuple[int, int], Tuple[FloatArray, FloatArray]],
) -> sparse.csc_matrix:
    background_dofs = int(np.prod(patch.dof_shape))
    matrix = sparse.csc_matrix((background_dofs, background_dofs))
    selected = [
        (x_index, y_index, z_index)
        for z_index in range(cell_mask.shape[2])
        for y_index in range(cell_mask.shape[1])
        for x_index in range(cell_mask.shape[0])
        if bool(cell_mask[x_index, y_index, z_index])
    ]
    local_rows, local_columns = np.triu_indices(local_dof_count)
    entries_per_cell = local_rows.size
    cells_per_block = max(1, int(2.0e6 // entries_per_cell))
    for first_cell in range(0, len(selected), cells_per_block):
        block = selected[first_cell : first_cell + cells_per_block]
        rows = np.empty(len(block) * entries_per_cell, dtype=np.int64)
        columns = np.empty_like(rows)
        values = np.empty(rows.size)
        offset = 0
        for indices in block:
            axis_matrices = [axis_cache[(axis, indices[axis])] for axis in range(3)]
            mass = []
            stiffness = []
            for axis_mass, axis_stiffness in axis_matrices:
                mass.append(axis_mass)
                stiffness.append(axis_stiffness)
            local = (
                np.kron(mass[2], np.kron(mass[1], stiffness[0]))
                + np.kron(mass[2], np.kron(stiffness[1], mass[0]))
                + np.kron(stiffness[2], np.kron(mass[1], mass[0]))
            )
            ids = np.asarray(element_basis_ids(patch, indices), dtype=np.int64)
            target = slice(offset, offset + entries_per_cell)
            rows[target] = ids[local_rows]
            columns[target] = ids[local_columns]
            values[target] = local[local_rows, local_columns]
            offset += entries_per_cell
        matrix = _canonical_csc(
            matrix + _mirror_upper(_triplet_csc(rows, columns, values, (background_dofs, background_dofs)))
        )
    return matrix

def _assemble_hartree_interfaces(
    patches: Tuple[Patch, ...],
    config,
    total_dofs: int,
    interface_cache: dict | None = None,
    face_cache: dict | None = None,
    operator_cache: dict | None = None,
    *, map_element_blocks,
) -> Tuple[sparse.csc_matrix, NDArray[np.bool_], InterfacePlan]:
    hartree_interface_config = replace(config, quadrature_order=config.hartree_quadrature_order)
    kinetic_interface, trace_flags, interface_plan = assemble_interfaces(
        patches, hartree_interface_config, total_dofs, interface_cache, face_cache, operator_cache,
        map_element_blocks=map_element_blocks,
    )
    return (_canonical_csc(2.0 * kinetic_interface), trace_flags, interface_plan)

def build_independent_hartree_coupling(
    ks_patches: Sequence[Patch],
    ks_cache,
    hartree_solver: HartreeSolver,
    config,
    coupling_cache: tuple[dict, dict] | None = None,
    *, map_element_blocks,
) -> HartreeCoupling:
    """Build separable common-refinement maps for independent KS/H meshes."""

    retained_ks_patches = tuple(ks_patches)
    quadrature_order = config.dft_quadrature_order
    density_degree = 2 * config.p
    density_recovery = _density_recovery(quadrature_order, density_degree)
    rule_points, _ = gauss_legendre_rule(quadrature_order)
    density_knots = open_uniform_knots(1, density_degree)
    tolerance = 1000.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(config.domain))))
    hartree_boxes = np.stack([element.box for element in hartree_solver.mesh.elements])
    local_cache = coupling_cache is None
    if local_cache:
        axis_cache, moment_cache = {}, {}
    else:
        axis_cache, moment_cache = coupling_cache
    cache_lock = Lock()

    def cached_axis_cross(
        ks_patch: Patch,
        axis: int,
        ks_element: int,
        ks_interval: FloatArray,
        hartree_patch: Patch,
        hartree_element: int,
        overlap: FloatArray,
    ) -> AxisCross:
        key = _axis_cross_pattern_key(
            ks_patch,
            axis,
            ks_element,
            ks_interval,
            hartree_patch,
            hartree_element,
            overlap,
            quadrature_order,
            density_degree,
        )
        with cache_lock:
            value = axis_cache.get(key)
            if value is None:
                value = _axis_cross(
                    ks_patch,
                    axis,
                    ks_element,
                    ks_interval,
                    hartree_patch,
                    hartree_element,
                    overlap,
                    rule_points,
                    density_degree,
                    density_knots,
                )
                axis_cache[key] = value
            return value

    def cached_moment_cross(interval: FloatArray) -> FloatArray:
        values = np.asarray(interval, dtype=np.float64)
        key = (
            float(values[0]).hex(),
            float(values[1]).hex(),
            quadrature_order,
            density_degree,
            int(config.hartree_boundary_order),
        )
        with cache_lock:
            value = moment_cache.get(key)
            if value is None:
                value = _moment_cross(values, density_degree, config.hartree_boundary_order, density_knots)
                moment_cache[key] = value
            return value

    def build_coupling_block(first: int, stop: int) -> list[HartreeCouplingEntry]:
        block_entries = []
        for ks_element_index in range(first, stop):
            ks_element = ks_cache.elements[ks_element_index]
            ks_patch = retained_ks_patches[ks_element.patch_index]
            root_id = _root_id(ks_element.box, config.root_cuts)
            candidate_indices = np.asarray(hartree_solver.mesh.buckets[root_id], dtype=np.int64)
            candidate_boxes = hartree_boxes[candidate_indices]
            lower = np.maximum(ks_element.box[np.newaxis, 0::2], candidate_boxes[:, 0::2])
            upper = np.minimum(ks_element.box[np.newaxis, 1::2], candidate_boxes[:, 1::2])
            retained = np.all(upper - lower > tolerance, axis=1)
            selected_indices = candidate_indices[retained]
            selected_lower = lower[retained]
            selected_upper = upper[retained]

            overlaps = []
            for hartree_element_index, overlap_lower, overlap_upper in zip(
                selected_indices, selected_lower, selected_upper
            ):
                hartree_element_index = int(hartree_element_index)
                hartree_element = hartree_solver.mesh.elements[hartree_element_index]
                hartree_patch = hartree_solver.patches[hartree_element.patch_index]
                overlap_box = np.empty(6)
                overlap_box[0::2] = overlap_lower
                overlap_box[1::2] = overlap_upper
                axis_data = []
                for axis in range(3):
                    axis_data.append(
                        cached_axis_cross(
                            ks_patch,
                            axis,
                            ks_element.cell_indices[axis],
                            ks_element.box[2 * axis : 2 * axis + 2],
                            hartree_patch,
                            hartree_element.indices[axis],
                            overlap_box[2 * axis : 2 * axis + 2],
                        )
                    )
                overlaps.append(
                    HartreeOverlap(
                        hartree_element_index=hartree_element_index,
                        hartree_dofs=np.asarray(hartree_element.dofs, dtype=np.int64),
                        box=overlap_box,
                        x=axis_data[0],
                        y=axis_data[1],
                        z=axis_data[2],
                    )
                )
            entry = HartreeCouplingEntry(
                qslice=ks_element.qslice,
                box=np.asarray(ks_element.box, dtype=np.float64),
                moment_x=cached_moment_cross(ks_element.box[0:2]),
                moment_y=cached_moment_cross(ks_element.box[2:4]),
                moment_z=cached_moment_cross(ks_element.box[4:6]),
                overlaps=tuple(overlaps),
            )
            block_entries.append(entry)
        return block_entries

    entries = []
    for block_entries in map_element_blocks(build_coupling_block, len(ks_cache.elements), 4):
        entries.extend(block_entries)
    retained_entries = tuple(entries)
    overlap_counts = np.fromiter(
        (len(entry.overlaps) for entry in retained_entries), dtype=np.int64, count=len(retained_entries)
    )
    overlap_offsets = np.empty(len(retained_entries) + 1, dtype=np.int64)
    overlap_offsets[0] = 0
    np.cumsum(overlap_counts, out=overlap_offsets[1:])
    overlaps = tuple(overlap for entry in retained_entries for overlap in entry.overlaps)
    evaluation_groups: dict[tuple[int, int, int], list[tuple]] = defaultdict(list)
    for entry_index, entry in enumerate(retained_entries):
        for local_index, overlap in enumerate(entry.overlaps):
            key = tuple(factor.hartree_values_at_ks_points.shape[0] for factor in (overlap.x, overlap.y, overlap.z))
            overlap_index = int(overlap_offsets[entry_index]) + local_index
            evaluation_groups[key].append((int(entry.qslice.start), overlap_index, overlap))
    evaluation_batches = []
    index_dtype = np.int32 if ks_cache.total_points <= np.iinfo(np.int32).max else np.int64
    for group in evaluation_groups.values():
        banks = []
        indices = []
        for axis in ("x", "y", "z"):
            factors = {}
            unique = []
            pattern = np.empty(len(group), dtype=np.int32)
            for index, (_, _, overlap) in enumerate(group):
                factor = getattr(overlap, axis)
                key = id(factor)
                if key not in factors:
                    factors[key] = len(unique)
                    unique.append(factor.hartree_values_at_ks_points)
                pattern[index] = factors[key]
            banks.append(np.stack(unique))
            indices.append(pattern)
        for first in range(0, len(group), 128):
            batch = group[first : first + 128]
            point_indices = np.stack(
                [
                    start
                    + (
                        overlap.x.ks_point_indices[:, None, None]
                        + quadrature_order * overlap.y.ks_point_indices[None, :, None]
                        + quadrature_order**2 * overlap.z.ks_point_indices[None, None, :]
                    ).ravel(order="F")
                    for start, _, overlap in batch
                ]
            ).astype(index_dtype, copy=False)
            evaluation_batches.append(
                HartreeEvaluationBatch(
                    overlap_indices=np.array([index for _, index, _ in batch], dtype=np.int64),
                    point_indices=point_indices,
                    pattern_x=indices[0][first : first + len(batch)],
                    pattern_y=indices[1][first : first + len(batch)],
                    pattern_z=indices[2][first : first + len(batch)],
                    factors_x=banks[0],
                    factors_y=banks[1],
                    factors_z=banks[2],
                )
            )
    evaluation_groups.clear()
    axis_patterns = {}
    unique_axes = []
    overlap_patterns = np.empty((len(overlaps), 3), dtype=np.int32)
    for index, overlap in enumerate(overlaps):
        for axis, factor in enumerate((overlap.x, overlap.y, overlap.z)):
            key = id(factor)
            if key not in axis_patterns:
                axis_patterns[key] = len(unique_axes)
                unique_axes.append(factor)
            overlap_patterns[index, axis] = axis_patterns[key]
    moment_patterns = {}
    unique_moments = []
    entry_patterns = np.empty((len(retained_entries), 3), dtype=np.int32)
    for index, entry in enumerate(retained_entries):
        for axis, factor in enumerate((entry.moment_x, entry.moment_y, entry.moment_z)):
            key = id(factor)
            if key not in moment_patterns:
                moment_patterns[key] = len(unique_moments)
                unique_moments.append(factor)
            entry_patterns[index, axis] = moment_patterns[key]
    dof_dtype = np.int32 if hartree_solver.total_dofs <= np.iinfo(np.int32).max else np.int64
    overlap_dofs = np.empty((len(overlaps), overlaps[0].hartree_dofs.size), dtype=dof_dtype)
    for index, overlap in enumerate(overlaps):
        overlap_dofs[index] = overlap.hartree_dofs
    arrays = HartreeCouplingArrays(
        overlap_offsets=overlap_offsets,
        overlap_owners=np.repeat(np.arange(len(retained_entries), dtype=np.int64), overlap_counts),
        hartree_dofs=overlap_dofs,
        overlap_patterns=overlap_patterns,
        triple_factors=np.stack([factor.triple for factor in unique_axes]),
        density_factors=np.stack([factor.density_cross for factor in unique_axes]),
        moment_patterns=entry_patterns,
        moment_factors=np.stack(unique_moments),
    )
    if local_cache:
        axis_cache.clear()
        moment_cache.clear()
    return HartreeCoupling(
        entries=retained_entries,
        ks_total_dofs=active_total_dofs(retained_ks_patches),
        hartree_total_dofs=hartree_solver.total_dofs,
        hartree_local_axis_count=hartree_solver.degree + 1,
        quadrature_order=quadrature_order,
        density_degree=density_degree,
        density_recovery=density_recovery,
        multi_indices=hartree_solver.boundary_model.multi_indices,
        arrays=arrays,
        evaluation_batches=tuple(evaluation_batches),
        matrix_plan=ks_cache.matrix_plan,
    )

def assemble_independent_hartree_rhs(
    coupling: HartreeCoupling, density: FloatArray,
    *, map_element_blocks,
) -> Tuple[FloatArray, Tuple[FloatArray, ...], FloatArray]:
    """Assemble the adaptive Poisson load and complete L6 moments."""

    density_values = np.asarray(density, dtype=np.float64).reshape(-1)
    q = coupling.quadrature_order
    moment_indices = tuple(coupling.multi_indices[:, axis] for axis in range(3))

    def assemble_rhs_block(first: int, stop: int) -> tuple[FloatArray, FloatArray, list[FloatArray]]:
        block_rhs = np.zeros(coupling.hartree_total_dofs)
        block_moments = np.zeros(coupling.multi_indices.shape[0])
        count = stop - first
        q3 = q**3
        density_tensors = density_values[first * q3 : stop * q3].reshape(count, q, q, q).transpose(0, 3, 2, 1)
        recovery = coupling.density_recovery
        recovered_x = np.einsum("ai,nijk->najk", recovery, density_tensors, optimize=True)
        recovered_xy = np.einsum("bj,najk->nabk", recovery, recovered_x, optimize=True)
        recovered = np.einsum("ck,nabk->nabc", recovery, recovered_xy, optimize=True)
        arrays = coupling.arrays
        pattern = arrays.moment_patterns[first:stop]
        moment_x = arrays.moment_factors[pattern[:, 0]]
        moment_y = arrays.moment_factors[pattern[:, 1]]
        moment_z = arrays.moment_factors[pattern[:, 2]]
        transformed_x = np.einsum("nai,nijk->najk", moment_x, recovered, optimize=True)
        transformed_xy = np.einsum("nbj,najk->nabk", moment_y, transformed_x, optimize=True)
        moment_tensors = np.einsum("nck,nabk->nabc", moment_z, transformed_xy, optimize=True)
        block_moments += np.sum(moment_tensors[(slice(None),) + moment_indices], axis=0)
        block_density_coefficients = list(recovered)
        overlap_first = int(arrays.overlap_offsets[first])
        overlap_stop = int(arrays.overlap_offsets[stop])
        overlap_slice = slice(overlap_first, overlap_stop)
        owners = arrays.overlap_owners[overlap_slice] - first
        overlap_coefficients = recovered[owners]
        pattern = arrays.overlap_patterns[overlap_slice]
        cross_x = arrays.density_factors[pattern[:, 0]]
        cross_y = arrays.density_factors[pattern[:, 1]]
        cross_z = arrays.density_factors[pattern[:, 2]]
        local_x = np.einsum("nai,nijk->najk", cross_x, overlap_coefficients, optimize=True)
        local_xy = np.einsum("nbj,najk->nabk", cross_y, local_x, optimize=True)
        local_rhs = np.einsum("nck,nabk->nabc", cross_z, local_xy, optimize=True)
        overlap_dofs = arrays.hartree_dofs[overlap_slice]
        rhs_values = local_rhs.transpose(0, 3, 2, 1).reshape(overlap_stop - overlap_first, -1)
        np.add.at(block_rhs, overlap_dofs, 4.0 * pi * rhs_values)
        return block_rhs, block_moments, block_density_coefficients

    rhs = np.zeros(coupling.hartree_total_dofs)
    moments = np.zeros(coupling.multi_indices.shape[0])
    density_coefficients = []
    for block_rhs, block_moments, block_coefficients in map_element_blocks(
        assemble_rhs_block, len(coupling.entries), 16, 64
    ):
        rhs += block_rhs
        moments += block_moments
        density_coefficients.extend(block_coefficients)
    return rhs, tuple(density_coefficients), moments

def assemble_independent_hartree_matrix(
    coupling: HartreeCoupling, hartree_coefficients: FloatArray,
    *, map_element_blocks,
) -> sparse.csc_matrix:
    """Assemble the common-refinement Hartree potential on KS DoFs."""

    coefficients = np.asarray(hartree_coefficients, dtype=np.float64).reshape(-1)
    hartree_axis_count = coupling.hartree_local_axis_count
    plan = coupling.matrix_plan
    entries_per_element = plan.local_rows.size

    def assemble_matrix_block(first: int, stop: int) -> tuple[int, FloatArray]:
        arrays = coupling.arrays
        overlap_first = int(arrays.overlap_offsets[first])
        overlap_stop = int(arrays.overlap_offsets[stop])
        overlap_slice = slice(overlap_first, overlap_stop)
        overlap_dofs = arrays.hartree_dofs[overlap_slice]
        local_coefficients = (
            coefficients[overlap_dofs]
            .reshape(overlap_stop - overlap_first, hartree_axis_count, hartree_axis_count, hartree_axis_count)
            .transpose(0, 3, 2, 1)
        )
        pattern = arrays.overlap_patterns[overlap_slice]
        triple_x = arrays.triple_factors[pattern[:, 0]]
        triple_y = arrays.triple_factors[pattern[:, 1]]
        triple_z = arrays.triple_factors[pattern[:, 2]]
        paired_x = np.einsum("npi,nijk->npjk", triple_x, local_coefficients, optimize=True)
        paired_xy = np.einsum("nqj,npjk->npqk", triple_y, paired_x, optimize=True)
        paired = np.einsum("nrk,npqk->npqr", triple_z, paired_xy, optimize=True)
        overlap_values = paired[:, plan.axis_pairs[0], plan.axis_pairs[1], plan.axis_pairs[2]]
        starts = arrays.overlap_offsets[first:stop] - overlap_first
        local_values = np.add.reduceat(overlap_values, starts, axis=0)
        return first, local_values.reshape(-1)

    data = np.zeros(plan.indices.size)
    for first, values in map_element_blocks(assemble_matrix_block, len(coupling.entries), 8, 64):
        start = first * entries_per_element
        stop = start + values.size
        accumulate_sparse_values(data, plan.scatter[start:stop], values)
    matrix = sparse.csc_matrix(
        (data[plan.full_source], plan.full_indices, plan.full_indptr),
        shape=(coupling.ks_total_dofs, coupling.ks_total_dofs),
    )
    matrix.eliminate_zeros()
    return matrix

def evaluate_independent_hartree_cache_points(
    coupling: HartreeCoupling, coefficients: FloatArray, *, map_element_blocks
) -> FloatArray:
    "Evaluate Hartree values through common-cell maps."

    coefficient_values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    total_points = int(coupling.entries[-1].qslice.stop)
    values = np.empty(total_points)
    hartree_axis_count = int(coupling.hartree_local_axis_count)

    def evaluate_batch_block(first: int, stop: int) -> None:
        for batch in coupling.evaluation_batches[first:stop]:
            batch_size = batch.overlap_indices.size
            dofs = coupling.arrays.hartree_dofs[batch.overlap_indices]
            local_coefficients = (
                coefficient_values[dofs]
                .reshape(batch_size, hartree_axis_count, hartree_axis_count, hartree_axis_count)
                .transpose(0, 3, 2, 1)
            )
            local_x = np.einsum("nai,nijk->najk", batch.factors_x[batch.pattern_x], local_coefficients, optimize=True)
            local_xy = np.einsum("nbj,najk->nabk", batch.factors_y[batch.pattern_y], local_x, optimize=True)
            local_values = np.einsum("nck,nabk->nabc", batch.factors_z[batch.pattern_z], local_xy, optimize=True)
            values[batch.point_indices] = local_values.transpose(0, 3, 2, 1).reshape(batch_size, -1)

    for _ in map_element_blocks(evaluate_batch_block, len(coupling.evaluation_batches), 1):
        pass
    return values

def _axis_cross(
    ks_patch: Patch,
    axis: int,
    ks_element: int,
    ks_interval: FloatArray,
    hartree_patch: Patch,
    hartree_element: int,
    overlap: FloatArray,
    rule_points: FloatArray,
    density_degree: int,
    density_knots: FloatArray,
) -> AxisCross:
    integration_order = (max(2 * ks_patch.degree, density_degree) + hartree_patch.degree + 2) // 2
    cross_points, cross_weights = gauss_legendre_rule(integration_order)
    points = 0.5 * ((1.0 - cross_points) * overlap[0] + (1.0 + cross_points) * overlap[1])
    weights = 0.5 * (overlap[1] - overlap[0]) * cross_weights
    ks_patch_interval = ks_patch.box[2 * axis : 2 * axis + 2]
    hartree_patch_interval = hartree_patch.box[2 * axis : 2 * axis + 2]
    ks_coordinates = (points - ks_patch_interval[0]) / np.diff(ks_patch_interval)[0]
    hartree_coordinates = (points - hartree_patch_interval[0]) / np.diff(hartree_patch_interval)[0]
    density_coordinates = (points - ks_interval[0]) / np.diff(ks_interval)[0]
    ks_ids = np.arange(ks_element, ks_element + ks_patch.degree + 1)
    hartree_ids = np.arange(hartree_element, hartree_element + hartree_patch.degree + 1)
    ks_basis, _, _ = bspline_local_values(ks_patch.knots[axis], ks_patch.degree, ks_ids, ks_coordinates)
    hartree_basis, _, _ = bspline_local_values(
        hartree_patch.knots[axis], hartree_patch.degree, hartree_ids, hartree_coordinates
    )
    density_basis, _, _ = bspline_local_values(
        density_knots, density_degree, np.arange(density_degree + 1), density_coordinates
    )
    pair_rows, pair_columns = np.triu_indices(ks_basis.shape[1])
    pair_basis = ks_basis[:, pair_rows] * ks_basis[:, pair_columns]
    ks_points = 0.5 * ((1.0 - rule_points) * ks_interval[0] + (1.0 + rule_points) * ks_interval[1])
    unit_points = 0.5 * (1.0 + rule_points)
    unit_overlap = (overlap - ks_interval[0]) / np.diff(ks_interval)[0]
    tolerance = 1.0e3 * np.finfo(np.float64).eps
    upper_owned = (unit_points < unit_overlap[1] - tolerance) | (unit_overlap[1] >= 1.0 - tolerance)
    ks_point_indices = np.flatnonzero((unit_points >= unit_overlap[0] - tolerance) & upper_owned).astype(np.int64)
    evaluation_coordinates = (ks_points[ks_point_indices] - hartree_patch_interval[0]) / np.diff(
        hartree_patch_interval
    )[0]
    hartree_values, _, _ = bspline_local_values(
        hartree_patch.knots[axis], hartree_patch.degree, hartree_ids, evaluation_coordinates, derivative_order=0
    )
    return AxisCross(
        density_cross=hartree_basis.T @ (weights[:, None] * density_basis),
        triple=pair_basis.T @ (weights[:, None] * hartree_basis),
        ks_point_indices=ks_point_indices,
        hartree_values_at_ks_points=hartree_values,
    )

def _moment_cross(
    interval: FloatArray, density_degree: int, moment_order: int, density_knots: FloatArray
) -> FloatArray:
    integration_order = (density_degree + moment_order + 2) // 2
    rule_points, rule_weights = gauss_legendre_rule(integration_order)
    points = 0.5 * ((1.0 - rule_points) * interval[0] + (1.0 + rule_points) * interval[1])
    weights = 0.5 * (interval[1] - interval[0]) * rule_weights
    coordinates = (points - interval[0]) / (interval[1] - interval[0])
    density_basis, _, _ = bspline_local_values(
        density_knots, density_degree, np.arange(density_degree + 1), coordinates
    )
    powers = np.column_stack([points**degree for degree in range(moment_order + 1)])
    return powers.T @ (weights[:, None] * density_basis)

def _axis_cross_pattern_key(
    ks_patch: Patch,
    axis: int,
    ks_element: int,
    ks_interval: FloatArray,
    hartree_patch: Patch,
    hartree_element: int,
    overlap: FloatArray,
    quadrature_order: int,
    density_degree: int,
) -> tuple:
    """Identify translation-equivalent common-refinement contractions."""

    ks_cell = np.asarray(ks_interval, dtype=np.float64)
    hartree_cell = np.asarray(hartree_patch.nodes[axis][hartree_element : hartree_element + 2], dtype=np.float64)
    overlap_values = np.asarray(overlap, dtype=np.float64)
    ks_relative = tuple(round(float((value - ks_cell[0]) / (ks_cell[1] - ks_cell[0])), 14) for value in overlap_values)
    hartree_relative = tuple(
        round(float((value - hartree_cell[0]) / (hartree_cell[1] - hartree_cell[0])), 14) for value in overlap_values
    )
    return (
        int(ks_patch.degree),
        float(ks_cell[1] - ks_cell[0]).hex(),
        min(int(ks_element), int(ks_patch.degree)),
        min(int(ks_patch.element_counts[axis]) - 1 - int(ks_element), int(ks_patch.degree)),
        int(hartree_patch.degree),
        float(hartree_cell[1] - hartree_cell[0]).hex(),
        min(int(hartree_element), int(hartree_patch.degree)),
        min(int(hartree_patch.element_counts[axis]) - 1 - int(hartree_element), int(hartree_patch.degree)),
        ks_relative,
        hartree_relative,
        int(quadrature_order),
        int(density_degree),
    )

def _density_recovery(quadrature_order: int, density_degree: int) -> FloatArray:
    rule_points, rule_weights = gauss_legendre_rule(quadrature_order)
    points = 0.5 * (1.0 + rule_points)
    weights = 0.5 * rule_weights
    basis, _, _ = bspline_local_values(
        open_uniform_knots(1, density_degree), density_degree, np.arange(density_degree + 1), points
    )
    mass_points, mass_weights = gauss_legendre_rule(density_degree + 1)
    mass_basis, _, _ = bspline_local_values(
        open_uniform_knots(1, density_degree), density_degree, np.arange(density_degree + 1), 0.5 * (1.0 + mass_points)
    )
    mass = mass_basis.T @ (0.5 * mass_weights[:, None] * mass_basis)
    return np.linalg.solve(mass, basis.T * weights[None, :])

def _root_id(box: FloatArray, cuts: FloatArray) -> int:
    midpoint = 0.5 * (box[0::2] + box[1::2])
    return _root_id_from_point(midpoint, cuts)

def _root_id_from_point(point: FloatArray, cuts: FloatArray) -> int:
    root_count = cuts.size - 1
    indices = np.searchsorted(cuts[1:], point, side="right")
    indices = np.minimum(indices, root_count - 1)
    return int(np.ravel_multi_index(tuple(indices), (root_count, root_count, root_count), order="F"))

def _triplet_csc(rows: IntArray, columns: IntArray, values: FloatArray, shape: Tuple[int, int]) -> sparse.csc_matrix:
    matrix = sparse.coo_matrix(
        (np.asarray(values, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64))),
        shape=shape,
        dtype=np.float64,
    )
    matrix.sum_duplicates()
    result = matrix.tocsc()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result

def _canonical_csc(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    result = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result

def _mirror_upper(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    upper = sparse.csc_matrix(matrix)
    return _canonical_csc(upper + upper.T - sparse.diags(upper.diagonal(), format="csc"))
