"""Solve generalized eigenproblems with stable block LOBPCG.

Basis dropping and complement-based directions follow Sections 4.1 and 4.2
of Duersch et al., SIAM J. Sci. Comput. 40 (2018), C655-C676,
doi:10.1137/17M1129830.
"""

from time import perf_counter

import numpy as np
from scipy import linalg

from methane_adaptive.solvers.eigensolver import LobpcgResult

def orthogonalize(vectors, mass, external):
    """Mass-orthogonalize a block and discard numerically dependent directions."""

    block = np.array(vectors, dtype=np.float64)
    eps = np.finfo(np.float64).eps
    drop_tolerance = eps * max(block.shape)
    for _ in range(3):
        if block.shape[1] == 0:
            return block
        image = mass @ block
        if external.shape[1]:
            block -= external @ (external.T @ image)
            image = mass @ block
        squared_norms = np.einsum("ij,ij->j", block, image)
        nonzero = squared_norms > 0.0
        block = block[:, nonzero] / np.sqrt(squared_norms[nonzero])
        if block.shape[1] == 0:
            return block
        image = mass @ block
        gram = block.T @ image
        values, rotation = linalg.eigh((gram + gram.T) * 0.5, check_finite=False)
        keep = values > drop_tolerance * np.max(np.abs(values))
        block = block @ (rotation[:, keep] / np.sqrt(values[keep]))
        image = mass @ block
        self_defect = np.linalg.norm(block.T @ image - np.eye(block.shape[1]))
        cross_defect = np.linalg.norm(external.T @ image)
        orthogonal_tolerance = 100.0 * eps * max(block.shape[1], external.shape[1], 1)
        if max(self_defect, cross_defect) <= orthogonal_tolerance:
            break
    return block

def rayleigh_ritz(basis, operator, mass, count, locked):
    """Return occupied coefficients and stable orthogonal direction coefficients."""

    a_image = operator @ basis
    m_image = mass @ basis
    projected = basis.T @ a_image
    gram = basis.T @ m_image
    projected = 0.5 * (projected + projected.T)
    gram = 0.5 * (gram + gram.T)
    values, coefficients = linalg.eigh(projected, gram, check_finite=False)
    upper = linalg.cholesky(gram, check_finite=False)
    primitive = upper @ coefficients
    complement_dimension = basis.shape[1] - count
    direction_count = min(count - locked, complement_dimension)
    directions = np.empty((basis.shape[1], 0))
    if direction_count:
        complement_top = primitive[locked:count, count:].T
        orthogonal_factor, _ = linalg.qr(complement_top, mode="economic", check_finite=False)
        directions = coefficients[:, count:] @ orthogonal_factor[:, :direction_count]
    return values[:count], coefficients[:, :count], directions

def generalized_lobpcg(operator, mass, initial_block, eigenpair_count, preconditioner, tolerance, maximum_iterations):
    """Solve the occupied block with LOBPCG."""

    started = perf_counter()
    empty = np.empty((operator.shape[0], 0))
    vectors = orthogonalize(initial_block[:, :eigenpair_count], mass, empty)
    values, coefficients, _ = rayleigh_ritz(vectors, operator, mass, eigenpair_count, 0)
    vectors = vectors @ coefficients
    directions = empty
    eigenvalue_history = []
    residual_history = []
    for iteration in range(maximum_iterations + 1):
        a_image = operator @ vectors
        m_image = mass @ vectors
        residual = a_image - m_image * values
        residual_norms = np.linalg.norm(residual, axis=0)
        eigenvalue_history.append(values.copy())
        residual_history.append(float(np.max(residual_norms)))
        if np.all(residual_norms <= tolerance) or iteration == maximum_iterations:
            break
        unresolved = np.flatnonzero(residual_norms > tolerance)
        locked = int(unresolved[0])
        correction = preconditioner(residual[:, locked:])
        external = np.column_stack((vectors, directions))
        correction = orthogonalize(correction, mass, external)
        basis = np.column_stack((external, correction))
        if basis.shape[1] == eigenpair_count:
            raise ArithmeticError("no independent LOBPCG correction direction remains")
        values, occupied_coefficients, direction_coefficients = rayleigh_ritz(
            basis, operator, mass, eigenpair_count, locked
        )
        vectors = basis @ occupied_coefficients
        directions = basis @ direction_coefficients
    return LobpcgResult(
        eigenvalues=values,
        eigenvectors=vectors,
        iterations=iteration,
        converged=bool(np.all(residual_norms <= tolerance)),
        initial_residual=residual_history[0],
        final_residual=residual_history[-1],
        residuals=residual_norms,
        residual_history=np.asarray(residual_history),
        eigenvalue_history=np.asarray(eigenvalue_history).T,
        elapsed_seconds=perf_counter() - started,
    )
