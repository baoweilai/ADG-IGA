"""Form the Q8 Schur complement and save matrix magnitudes for plotting."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "result" / "schur"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["METHANE_SPARSE_THREADS"] = "4"
sys.path.insert(0, str(ROOT.parent / "src"))

import numpy as np
from scipy import io, sparse
from sksparse.cholmod import cholesky

from methane_adaptive.persistence.matrix_data import read_matrices
from methane_adaptive.runtime.parallel import sparse_blas_threads
from methane_adaptive.solvers.preconditioner import cholmod_long_csc

def sparsity_image(matrix, diagonal, tolerance, resolution, batch):
    "Map the largest retained entry magnitude to each display pixel."

    size = matrix.shape[0]
    image = np.zeros((resolution, resolution))
    for start in range(0, size, batch):
        stop = min(start + batch, size)
        values = matrix[:, start:stop]
        if sparse.issparse(values):
            values = values.toarray()
        threshold = tolerance * np.sqrt(diagonal[:, None] * diagonal[None, start:stop])
        rows, columns = np.nonzero(np.abs(values) > threshold)
        pixels = (rows * resolution // size, (columns + start) * resolution // size)
        np.maximum.at(image, pixels, np.abs(values[rows, columns]))
    return image

def symmetrize(matrix, batch):
    """Average matching triangular blocks."""

    for start in range(0, matrix.shape[0], batch):
        stop = min(start + batch, matrix.shape[0])
        diagonal = matrix[start:stop, start:stop]
        diagonal[:] = (diagonal + diagonal.T) * 0.5
        if start:
            upper = matrix[:start, start:stop]
            lower = matrix[start:stop, :start].T
            average = (upper + lower) * 0.5
            upper[:] = average
            lower[:] = average

def main():
    "Read the shifted physical matrix and trace ordering."

    case = json.loads((ROOT / "case.json").read_text(encoding="utf-8"))
    record = json.loads((DATA / "capture.json").read_text(encoding="utf-8"))
    matrices = read_matrices(DATA / "matrices")
    shifted = (matrices.operator - record["shift"] * matrices.mass).tocsc()
    interior_indices = np.flatnonzero(~matrices.trace_flags)
    trace_indices = np.flatnonzero(matrices.trace_flags)
    interior = shifted[interior_indices][:, interior_indices].tocsc()
    coupling = shifted[interior_indices][:, trace_indices].tocsc()
    trace = shifted[trace_indices][:, trace_indices].tocsc()
    size = trace.shape[0]
    diagonal = trace.diagonal()
    batch = case["schur_column_batch"]

    # Form C - B^T D^-1 B through batched Cholesky solves.
    with sparse_blas_threads():
        factor = cholesky(cholmod_long_csc(interior), ordering_method="nesdis", use_long=True)
        schur = np.empty((size, size), order="F")
        for start in range(0, size, batch):
            stop = min(start + batch, size)
            solved = factor.solve_A(coupling[:, start:stop].toarray())
            schur[:, start:stop] = trace[:, start:stop].toarray() - coupling.T @ solved
        symmetrize(schur, batch)

    # Apply the same diagonally scaled display tolerance to both full matrices.
    tolerance = matrices.structural_zero_tolerance
    resolution = case["display_resolution"]
    trace_image = sparsity_image(trace, diagonal, tolerance, resolution, batch)
    schur_image = sparsity_image(schur, diagonal, tolerance, resolution, batch)
    io.savemat(
        DATA / "sparsity.mat",
        {
            "trace_image": trace_image,
            "schur_image": schur_image,
            "trace_dofs": size,
        },
        do_compression=True,
    )

if __name__ == "__main__":
    main()
