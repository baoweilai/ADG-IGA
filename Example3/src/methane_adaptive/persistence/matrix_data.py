"""Store the matrices used to form the Schur complement."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from methane_adaptive.persistence.storage import _atomic_json


@dataclass(frozen=True)
class MatrixData:
    operator: sparse.csc_matrix
    mass: sparse.csc_matrix
    trace_flags: NDArray[np.bool_]
    structural_zero_tolerance: float


def write_matrices(output: Path, operator, mass, trace_flags, metadata) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, matrix in (("operator", operator), ("mass", mass)):
        temporary = output / f"{name}.tmp.npz"
        sparse.save_npz(temporary, _canonical_symmetric(matrix), compressed=False)
        temporary.replace(output / f"{name}.npz")
    temporary = output / "trace_flags.tmp.npy"
    np.save(temporary, trace_flags, allow_pickle=False)
    temporary.replace(output / "trace_flags.npy")
    _atomic_json(output / "metadata.json", metadata)


def read_matrices(directory: Path) -> MatrixData:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return MatrixData(
        sparse.load_npz(directory / "operator.npz").tocsc(),
        sparse.load_npz(directory / "mass.npz").tocsc(),
        np.load(directory / "trace_flags.npy"),
        metadata["structural_zero_tolerance"],
    )


def _canonical_symmetric(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    result = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    result = sparse.csc_matrix(0.5 * (result + result.T))
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result
