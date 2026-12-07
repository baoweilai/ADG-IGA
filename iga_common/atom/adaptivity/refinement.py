"""Construct support estimators, mark them, and refine active regions."""

from __future__ import annotations

from iga_common.adaptivity.refinement import FloatArray, IntArray, RefinementInfo, _active_support_cell_counts

from dataclasses import dataclass, replace

from typing import Sequence

import numpy as np

from numpy.typing import ArrayLike, NDArray

from scipy import ndimage

from atom_adaptive.discretization.mesh import (
    active_total_dofs,
    clone_patch,
    make_patch,
    number_dofs,
    update_active_basis,
)

from atom_adaptive.discretization.model import Patch

@dataclass
class SupportIndicator:
    """Store one active basis-support error contribution."""

    iteration: int
    global_rank: int
    patch_index: int
    patch_id: int
    basis_id: int
    basis_i: int
    basis_j: int
    basis_k: int
    active_cell_count: int
    eta_volume_sq: float
    eta_flux_sq: float
    eta_jump_sq: float
    eta_boundary_sq: float
    eta_beta_sq: float
    cumulative_eta_beta_sq: float
    cumulative_ratio: float
    is_selected: bool

@dataclass(frozen=True)
class SupportEstimate:
    """Collect support-wise and global estimator values."""

    indicators: tuple[SupportIndicator, ...]
    patch_uids: IntArray
    patch_eta_support_sq: FloatArray
    patch_eta_support: FloatArray
    eta_support_total_sq: float
    eta_support_total: float
    volume_total_sq: float
    flux_jump_total_sq: float
    solution_jump_total_sq: float
    boundary_total_sq: float
    volume_total: float
    flux_jump_total: float
    solution_jump_total: float
    boundary_total: float
    includes_jump_terms: bool
    includes_boundary_terms: bool
    iteration: int

@dataclass(frozen=True)
class DorflerMarking:
    """Store the deterministic Dörfler ranking and selected bulk set."""

    strategy: str
    theta: float
    bulk_target_eta_sq: float
    cutoff_eta_sq: float
    ranked_indicators: tuple[SupportIndicator, ...]
    selected_indicators: tuple[SupportIndicator, ...]
    selected_indicator_count: int
    selected_eta_support_sq: float
    selected_bulk_ratio: float
    patch_selected_eta_sq: FloatArray
    patch_selected_support_count: IntArray
    marked_patch_indices: IntArray
    marked_patch_uids: IntArray

def make_support_indicator(
    patches: Sequence[Patch],
    volume_integrals: Sequence[ArrayLike],
    flux_integrals: Sequence[ArrayLike],
    jump_integrals: Sequence[ArrayLike],
    iteration: int,
    boundary_integrals: Sequence[ArrayLike] | None = None,
) -> SupportEstimate:
    """Build active-support indicators from scaled hp-DG components."""

    if boundary_integrals is None:
        boundary_integrals = tuple(np.zeros(patch.local_basis_count) for patch in patches)
    components = (volume_integrals, flux_integrals, jump_integrals, boundary_integrals)
    indicators: list[SupportIndicator] = []
    patch_eta_support_sq = np.zeros(len(patches))
    for patch_index, patch in enumerate(patches):
        patch_components = tuple(np.asarray(values[patch_index], dtype=np.float64).reshape(-1) for values in components)
        active_ids = np.flatnonzero(patch.basis_active)
        basis_coordinates = np.column_stack(np.unravel_index(active_ids, tuple(patch.dof_shape), order="F"))
        support_counts = _active_support_cell_counts(patch)[active_ids]
        for basis_id, basis_indices, support_count in zip(active_ids, basis_coordinates, support_counts, strict=True):
            eta_volume_sq = float(patch_components[0][basis_id])
            eta_flux_sq = float(patch_components[1][basis_id])
            eta_jump_sq = float(patch_components[2][basis_id])
            eta_boundary_sq = float(patch_components[3][basis_id])
            eta_beta_sq = eta_volume_sq + eta_flux_sq + eta_jump_sq + eta_boundary_sq
            indicator = SupportIndicator(
                iteration=int(iteration),
                global_rank=-1,
                patch_index=patch_index,
                patch_id=patch.uid,
                basis_id=int(basis_id),
                basis_i=int(basis_indices[0]),
                basis_j=int(basis_indices[1]),
                basis_k=int(basis_indices[2]),
                active_cell_count=int(support_count),
                eta_volume_sq=eta_volume_sq,
                eta_flux_sq=eta_flux_sq,
                eta_jump_sq=eta_jump_sq,
                eta_boundary_sq=eta_boundary_sq,
                eta_beta_sq=eta_beta_sq,
                cumulative_eta_beta_sq=0.0,
                cumulative_ratio=0.0,
                is_selected=False,
            )
            indicators.append(indicator)
            patch_eta_support_sq[patch_index] += eta_beta_sq
    eta_support_total_sq = float(sum(item.eta_beta_sq for item in indicators))
    volume_total_sq = float(sum(item.eta_volume_sq for item in indicators))
    flux_jump_total_sq = float(sum(item.eta_flux_sq for item in indicators))
    solution_jump_total_sq = float(sum(item.eta_jump_sq for item in indicators))
    boundary_total_sq = float(sum(item.eta_boundary_sq for item in indicators))
    return SupportEstimate(
        indicators=tuple(indicators),
        patch_uids=np.asarray([patch.uid for patch in patches], dtype=np.int64),
        patch_eta_support_sq=patch_eta_support_sq,
        patch_eta_support=np.sqrt(patch_eta_support_sq),
        eta_support_total_sq=eta_support_total_sq,
        eta_support_total=float(np.sqrt(eta_support_total_sq)),
        volume_total_sq=volume_total_sq,
        flux_jump_total_sq=flux_jump_total_sq,
        solution_jump_total_sq=solution_jump_total_sq,
        boundary_total_sq=boundary_total_sq,
        volume_total=float(np.sqrt(volume_total_sq)),
        flux_jump_total=float(np.sqrt(flux_jump_total_sq)),
        solution_jump_total=float(np.sqrt(solution_jump_total_sq)),
        boundary_total=float(np.sqrt(boundary_total_sq)),
        includes_jump_terms=True,
        includes_boundary_terms=boundary_total_sq > 0.0,
        iteration=int(iteration),
    )

def mark_support_indicator_dorfler(estimate: SupportEstimate, theta: float) -> DorflerMarking:
    """Select the deterministic smallest support set meeting the bulk target."""

    ranked_input = sorted(
        estimate.indicators,
        key=lambda item: (-item.eta_beta_sq, item.patch_id, item.basis_i, item.basis_j, item.basis_k, item.basis_id),
    )
    ranked_eta_sq = np.asarray([item.eta_beta_sq for item in ranked_input], dtype=np.float64)
    cumulative_eta_sq = np.cumsum(ranked_eta_sq)
    bulk_target_eta_sq = theta * estimate.eta_support_total_sq
    cutoff_rank = int(np.searchsorted(cumulative_eta_sq, bulk_target_eta_sq))
    cutoff_eta_sq = float(ranked_eta_sq[cutoff_rank])
    selected_count = cutoff_rank + 1
    for rank, item in enumerate(ranked_input):
        item.global_rank = rank
        item.cumulative_eta_beta_sq = float(cumulative_eta_sq[rank])
        item.cumulative_ratio = float(cumulative_eta_sq[rank] / estimate.eta_support_total_sq)
        item.is_selected = rank < selected_count
    ranked = tuple(ranked_input)
    selected = ranked[:selected_count]
    selected_eta_support_sq = float(cumulative_eta_sq[selected_count - 1])
    patch_count = estimate.patch_uids.size
    patch_selected_eta_sq = np.zeros(patch_count)
    patch_selected_support_count = np.zeros(patch_count, dtype=np.int64)
    for item in selected:
        patch_selected_eta_sq[item.patch_index] += item.eta_beta_sq
        patch_selected_support_count[item.patch_index] += 1
    marked_patch_indices = np.flatnonzero(patch_selected_support_count > 0)
    marked_patch_indices = np.asarray(
        sorted(marked_patch_indices, key=lambda index: (estimate.patch_uids[index], index)), dtype=np.int64
    )
    return DorflerMarking(
        strategy="dorfler",
        theta=float(theta),
        bulk_target_eta_sq=float(bulk_target_eta_sq),
        cutoff_eta_sq=cutoff_eta_sq,
        ranked_indicators=ranked,
        selected_indicators=selected,
        selected_indicator_count=selected_count,
        selected_eta_support_sq=selected_eta_support_sq,
        selected_bulk_ratio=selected_eta_support_sq / estimate.eta_support_total_sq,
        patch_selected_eta_sq=patch_selected_eta_sq,
        patch_selected_support_count=patch_selected_support_count,
        marked_patch_indices=marked_patch_indices,
        marked_patch_uids=estimate.patch_uids[marked_patch_indices],
    )

def replace_marked_support_regions(
    patches: Sequence[Patch], selected_indicators: Sequence[SupportIndicator]) -> tuple[list[Patch], RefinementInfo]:
    """Replace connected marked-support unions by locally bisected patches."""

    patch_uids = np.asarray([patch.uid for patch in patches], dtype=np.int64)
    next_uid = int(np.max(patch_uids)) + 1
    refined_patches: list[Patch] = []
    grouped: dict[int, list[SupportIndicator]] = {}
    for indicator in selected_indicators:
        grouped.setdefault(indicator.patch_id, []).append(indicator)
    component_count = 0
    removed_volume = 0.0
    added_volume = 0.0
    for parent in patches:
        local_selection = grouped.get(parent.uid, ())
        if not local_selection:
            refined_patches.append(replace(parent))
            continue
        selected_region = _support_union_mask(parent, local_selection)
        components = _face_connected_components(selected_region)
        retained = clone_patch(parent)
        retained.active_cells[selected_region] = False
        if np.any(retained.active_cells):
            refined_patches.append(update_active_basis(retained))
        for component in components:
            child, next_uid, removed, added = _build_refined_component(parent, component, next_uid)
            refined_patches.append(child)
            component_count += 1
            removed_volume += removed
            added_volume += added
    refined_patches = number_dofs(refined_patches)
    info = RefinementInfo(
        old_patch_count=len(patches),
        new_patch_count=len(refined_patches),
        component_count=component_count,
        removed_volume=removed_volume,
        added_volume=added_volume,
        predicted_total_dofs=active_total_dofs(refined_patches),
        next_uid=next_uid,
    )
    return refined_patches, info

def _support_union_mask(parent: Patch, indicators: Sequence[SupportIndicator]) -> NDArray[np.bool_]:
    """Form the marked support union by exact separable Boolean accumulation."""
    ids = np.asarray([item.basis_id for item in indicators])
    flags = np.zeros(tuple(parent.dof_shape), dtype=np.bool_, order="F")
    flags.ravel(order="F")[ids] = True
    for axis in range(3):
        shape = list(flags.shape)
        shape[axis] -= parent.degree
        selected = np.zeros(shape, dtype=np.bool_, order="F")
        for offset in range(parent.degree + 1):
            slices = [slice(None)] * 3
            slices[axis] = slice(offset, offset + shape[axis])
            selected |= flags[tuple(slices)]
        flags = selected
    selected_region = flags & parent.active_cells
    return selected_region

def _face_connected_components(mask: NDArray[np.bool_]) -> tuple[NDArray[np.bool_], ...]:
    """Label six-neighbor components in their first Fortran-order cell order."""

    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    if count == 0:
        return ()
    flat = labels.ravel(order="F")
    active = np.flatnonzero(flat)
    first = np.full(count + 1, labels.size, dtype=np.int64)
    np.minimum.at(first, flat[active], active)
    ordered = np.argsort(first[1:]) + 1
    return tuple(np.asfortranarray(labels == label) for label in ordered)

def _build_refined_component(
    parent: Patch, component: NDArray[np.bool_], next_uid: int
) -> tuple[Patch, int, float, float]:
    component_linear = np.flatnonzero(component.ravel(order="F"))
    component_indices = np.column_stack(np.unravel_index(component_linear, component.shape, order="F"))
    lower = np.min(component_indices, axis=0)
    upper = np.max(component_indices, axis=0)
    parent_counts = upper - lower + 1
    child_counts = 2 * parent_counts
    child_box = np.array(
        [
            parent.nodes[0][lower[0]],
            parent.nodes[0][upper[0] + 1],
            parent.nodes[1][lower[1]],
            parent.nodes[1][upper[1] + 1],
            parent.nodes[2][lower[2]],
            parent.nodes[2][upper[2] + 1],
        ],
        dtype=np.float64,
    )
    child = make_patch(next_uid, parent.coarse_index, child_box, child_counts, parent.degree, 0)
    child.parent_uid = parent.uid
    child.level = parent.level + 1
    bounds = tuple(slice(lower[axis], upper[axis] + 1) for axis in range(3))
    active = component[bounds]
    for axis in range(3):
        active = np.repeat(active, 2, axis=axis)
    child.active_cells = np.asfortranarray(active)
    update_active_basis(child)
    removed_volume = float(np.count_nonzero(component) * np.prod(parent.cell_sizes))
    added_volume = float(np.count_nonzero(child.active_cells) * np.prod(child.cell_sizes))
    return child, next_uid + 1, removed_volume, added_volume
