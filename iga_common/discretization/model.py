from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

@dataclass
class Patch:
    """Represent one tensor-product background patch and its active cells."""

    uid: int
    parent_uid: int
    level: int
    coarse_index: IntArray
    box: FloatArray
    element_counts: IntArray
    degree: int
    knots: tuple[FloatArray, FloatArray, FloatArray]
    cell_sizes: FloatArray
    nodes: tuple[FloatArray, FloatArray, FloatArray]
    dof_shape: IntArray
    active_cells: BoolArray
    basis_active: BoolArray
    full_dofs: IntArray
    dofs: IntArray

    @property
    def local_basis_count(self) -> int:
        return int(np.prod(self.dof_shape))

@dataclass(frozen=True)
class Element:
    """Store one active cell and its local-to-global basis restriction."""

    patch_index: int
    indices: tuple[int, int, int]
    box: FloatArray
    local_ids: IntArray
    dofs: IntArray
    root_id: int

@dataclass(frozen=True)
class ActiveMesh:
    """Store the active-cell enumeration and root-cell buckets."""

    elements: tuple[Element, ...]
    buckets: tuple[IntArray, ...]
    root_cuts: FloatArray
    total_dofs: int
