"""Extract KS meshes and total-density surfaces from saved benzene fields."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import BSpline
from skimage.measure import marching_cubes
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "Example3" / "src"))

from methane_adaptive.persistence.storage import _read_patches

LEVELS = np.array([0.1, 0.2, 0.3, 1.0])

@dataclass
class Field:
    """Store the KS patches and occupied orbitals."""

    patches: tuple
    orbitals: np.ndarray
    contract: dict

def read_field(path):
    """Load the occupied-orbital field."""
    with h5py.File(path) as handle:
        state = handle["state"]
        contract = json.loads(handle.attrs["contract_json"])
        patches = _read_patches(state["ks_patches"])
        orbitals = state["orbitals"][:]
    return Field(patches, orbitals, contract)

def mesh_cells(field):
    """Retain the physical bounds of every active KS knot cell."""
    blocks = []
    for patch in field.patches:
        indices = np.argwhere(patch.active_cells)
        blocks.append(np.column_stack([patch.nodes[axis][indices[:, axis, None] + (0, 1)] for axis in range(3)]))
    return np.concatenate(blocks)

def sample_density(field):
    """Contract all occupied orbitals on a Cartesian grid in bounded x slabs."""
    axes = (np.linspace(-6.0, 6.0, 241), np.linspace(-6.0, 6.0, 241), np.linspace(-2.5, 2.5, 101))
    shape = tuple(len(axis) for axis in axes)
    density = np.zeros(shape)
    domain = np.asarray(field.contract["domain"])
    level = max(patch.level for patch in field.patches)
    unit = (domain[1::2] - domain[::2]) / ((len(field.contract["root_cuts"]) - 1) * 2**level)
    lattice = [np.round((axis - domain[2 * d]) / unit[d], 10) for d, axis in enumerate(axes)]
    with threadpool_limits(limits=1):
        for patch in field.patches:
            node_indices = [np.rint((patch.nodes[d] - domain[2 * d]) / unit[d]).astype(np.int64) for d in range(3)]
            selected = [
                np.flatnonzero((axis >= nodes[0]) & (axis < nodes[-1])) for axis, nodes in zip(lattice, node_indices)
            ]
            if any(len(index) == 0 for index in selected):
                continue
            points = [axis[index] for axis, index in zip(axes, selected)]
            cells = [
                np.searchsorted(nodes, axis[index], side="right") - 1
                for nodes, axis, index in zip(node_indices, lattice, selected)
            ]
            active = patch.active_cells[np.ix_(*cells)]
            if not np.any(active):
                continue
            basis = [
                BSpline.design_matrix(
                    np.clip((point - patch.box[2 * d]) / (patch.box[2 * d + 1] - patch.box[2 * d]), 0.0, 1.0),
                    patch.knots[d],
                    patch.degree,
                ).toarray()
                for d, point in enumerate(points)
            ]
            coefficients = np.zeros((len(patch.full_dofs), field.orbitals.shape[1]))
            valid = patch.full_dofs >= 0
            coefficients[valid] = field.orbitals[patch.full_dofs[valid]]
            tensor = coefficients.reshape((*patch.dof_shape, field.orbitals.shape[1]), order="F")
            for start in range(0, len(selected[0]), 8):
                end = min(start + 8, len(selected[0]))
                first = np.einsum("ai,ijko->ajko", basis[0][start:end], tensor, optimize=True)
                second = np.einsum("bj,ajko->abko", basis[1], first, optimize=True)
                values = np.einsum("ck,abko->abco", basis[2], second, optimize=True)
                rho = float(field.contract["occupancy"]) * np.sum(values * values, axis=-1)
                mask = active[start:end]
                block = np.ix_(selected[0][start:end], selected[1], selected[2])
                density[block] += np.where(mask, rho, 0.0)
    return axes, density

def extract():
    """Save the mesh geometry and numerical surfaces used by the figures."""
    spec = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))
    degree = spec["reference_degree"]
    iteration = spec["reference_iterations"]
    field_path = PROJECT / "result" / f"p{degree}" / "fields" / f"q{iteration:02d}.h5"
    final = read_field(field_path)
    cells_final = mesh_cells(final)
    axes, density = sample_density(final)
    arrays = {
        "cells_q12": cells_final,
        "levels": LEVELS,
    }
    spacing = tuple(float(axis[1] - axis[0]) for axis in axes)
    origin = np.array([axis[0] for axis in axes])
    for index, level in enumerate(LEVELS):
        vertices, faces, _, _ = marching_cubes(
            density, level=float(level), spacing=spacing, allow_degenerate=False
        )
        vertices = vertices.astype(np.float64) + origin
        arrays[f"vertices_{index}"] = vertices
        arrays[f"faces_{index}"] = faces
    target = PROJECT / "result" / "visualization.npz"
    np.savez_compressed(target, **arrays)
    return target
