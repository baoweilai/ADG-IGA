"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from iga_common.discretization.model import Patch

FloatArray = NDArray[np.float64]

IntArray = NDArray[np.int64]

@dataclass(frozen=True)
class RefinementInfo:
    """Summarize one marked-support replacement."""

    old_patch_count: int
    new_patch_count: int
    component_count: int
    removed_volume: float
    added_volume: float
    predicted_total_dofs: int
    next_uid: int

def _active_support_cell_counts(patch: Patch) -> IntArray:
    """Count active support cells by exact separable integer accumulation."""

    counts = patch.active_cells.astype(np.int64)
    for axis in range(3):
        shape = list(counts.shape)
        shape[axis] += patch.degree
        expanded = np.zeros(shape, dtype=np.int64)
        for offset in range(patch.degree + 1):
            selected = [slice(None)] * 3
            selected[axis] = slice(offset, offset + counts.shape[axis])
            expanded[tuple(selected)] += counts
        counts = expanded
    return counts.ravel(order="F")
