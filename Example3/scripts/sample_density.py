"""Sample orbitals and intersect the active mesh with a plane."""

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from methane_adaptive.discretization.bspline import axis_basis

def aligned_boxes(patches, mesh, config):
    """Represent shared dyadic faces consistently for point ownership and slices."""
    domain = np.asarray(config["domain"])
    level = max(patch.level for patch in patches)
    spacing = (domain[1::2] - domain[0::2]) / ((len(config["root_cuts"]) - 1) * 2**level)
    origin = np.repeat(domain[0::2], 2)
    step = np.repeat(spacing, 2)
    boxes = np.array([element.box for element in mesh.elements])
    aligned = origin + np.rint((boxes - origin) / step) * step
    error = float(np.max(np.abs(aligned - boxes)))
    return aligned, error

def sample_indices(axes, box):
    """Assign floating-point face coordinates to the positive-side DG trace."""
    tolerance = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(box))))
    return tuple(
        np.flatnonzero((axis >= box[2 * dim] - tolerance) & (axis < box[2 * dim + 1] - tolerance))
        for dim, axis in enumerate(axes)
    )

def sample_density(patches, mesh, orbitals, axes, occupancy, boxes=None):
    "Evaluate occupied tensor-product orbitals on the sampling grid."
    if boxes is None:
        boxes = np.asarray([element.box for element in mesh.elements])
    shape = tuple(axis.size for axis in axes)
    density = np.zeros(shape)
    cache = {}
    for element, box in zip(mesh.elements, boxes):
        selected = sample_indices(axes, box)
        if any(indices.size == 0 for indices in selected):
            continue
        coordinates = tuple(axis[indices] for axis, indices in zip(axes, selected))
        patch = patches[element.patch_index]
        factors = [
            axis_basis(patch, dim, element.indices[dim], coordinates[dim], 0, cache, True)[0] for dim in range(3)
        ]
        coefficients = orbitals[element.dofs].reshape((patch.degree + 1,) * 3 + (orbitals.shape[1],), order="F")
        values = np.einsum("ai,bj,ck,ijkl->abcl", *factors, coefficients, optimize=True)
        local_density = occupancy * np.sum(np.abs(values) ** 2, axis=3)
        target = np.ix_(*selected)
        density[target] = local_density
    return density

def slice_rectangles(boxes, sign):
    """Intersect active Cartesian cells with y=sign*z in coordinates (x,s)."""
    transverse = boxes[:, 4:6] if sign == 1 else -boxes[:, [5, 4]]
    lower = np.maximum(boxes[:, 2], transverse[:, 0])
    upper = np.minimum(boxes[:, 3], transverse[:, 1])
    selected = upper > lower
    return np.unique(
        np.column_stack([boxes[selected, 0:2], np.sqrt(2.0) * lower[selected], np.sqrt(2.0) * upper[selected]]), axis=0
    )
