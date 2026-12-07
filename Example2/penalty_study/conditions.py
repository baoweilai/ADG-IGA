"""Estimate absolute generalized condition numbers using the actual TI-SGS factors."""

import numpy as np
from scipy.sparse import linalg as sparse_linalg
from sksparse.cholmod import analyze

from lih_adaptive.solvers.preconditioner import TbdgConditionMetric, cholmod_long_csc, prepare_tbdg_blocks

def scale(values, diagonal):
    """Apply a diagonal to either a vector or a block of vectors."""
    return diagonal * values if values.ndim == 1 else diagonal[:, None] * values

class FactorRoot:
    """Apply a square root of an inverse CHOLMOD factor in physical ordering."""

    def __init__(self, factor):
        self.factor = factor
        self.lower, diagonal = factor.L_D()
        self.sqrt_diagonal = np.sqrt(diagonal.diagonal())
        self.inverse_sqrt_diagonal = 1.0 / self.sqrt_diagonal

    def apply(self, values):
        solved = self.factor.solve_Lt(scale(values, self.inverse_sqrt_diagonal))
        return self.factor.apply_Pt(solved)

    def transpose(self, values):
        solved = self.factor.solve_L(self.factor.apply_P(values))
        return scale(solved, self.inverse_sqrt_diagonal)

    def invert(self, values):
        return scale(self.lower.T @ self.factor.apply_P(values), self.sqrt_diagonal)

    def invert_transpose(self, values):
        return self.factor.apply_Pt(self.lower @ scale(values, self.sqrt_diagonal))

class TiSgsRoot:
    """Represent R R^T = B^-1 for the coupled trace/interior metric."""

    def __init__(self, metric):
        self.metric = metric
        core = metric.inverse_preconditioner.core
        self.groups = tuple(metric.eta[indices] for indices in core.interior_factor.groups)
        self.roots = tuple(FactorRoot(factor) for factor in core.interior_factor.factors)
        if metric.gamma.size:
            self.groups += (metric.gamma,)
            self.roots += (FactorRoot(core.trace_factor),)
        self.interior_factor = core.interior_factor

    def blocks(self, values, operation):
        result = np.empty_like(values)
        for indices, root in zip(self.groups, self.roots, strict=True):
            result[indices] = getattr(root, operation)(values[indices])
        return result

    def apply(self, values):
        result = self.blocks(values, "apply")
        result[self.metric.eta] -= self.interior_factor.solve_A(self.metric.coupling @ result[self.metric.gamma])
        return scale(result, self.metric.scaling)

    def transpose(self, values):
        result = scale(values, self.metric.scaling)
        result[self.metric.gamma] -= self.metric.coupling.T @ self.interior_factor.solve_A(result[self.metric.eta])
        return self.blocks(result, "transpose")

    def invert(self, values):
        result = scale(values, 1.0 / self.metric.scaling)
        result[self.metric.eta] += self.interior_factor.solve_A(self.metric.coupling @ result[self.metric.gamma])
        return self.blocks(result, "invert")

    def invert_transpose(self, values):
        result = self.blocks(values, "invert_transpose")
        result[self.metric.gamma] += self.metric.coupling.T @ self.interior_factor.solve_A(result[self.metric.eta])
        return scale(result, 1.0 / self.metric.scaling)

def retained_metric(operator, mass, flags, cache, config):
    """Read the preconditioner metric constructed at the first SCF step."""
    info = cache.info
    prepared = prepare_tbdg_blocks(operator - info.shift * mass, flags, config.structural_zero_tolerance)
    return TbdgConditionMetric(
        cache.preconditioner,
        prepared.scaling,
        prepared.eta,
        prepared.gamma,
        prepared.interior,
        prepared.coupling,
        prepared.trace,
        0.0,
        0.0,
    )

def shifted_inverse(matrix):
    "Factor the shifted operator for condition estimation."
    matrix = cholmod_long_csc(matrix)
    permutation = np.asarray(analyze(matrix, ordering_method="nesdis", use_long=True).P(), dtype=np.int64)
    factor = sparse_linalg.splu(matrix[permutation][:, permutation].tocsc(), permc_spec="NATURAL")

    def action(values):
        result = np.empty_like(values)
        result[permutation] = factor.solve(values[permutation])
        return result

    return sparse_linalg.LinearOperator(matrix.shape, matvec=action, dtype=float)

def estimate_condition(operator, mass, shift, metric, tolerance, maximum_iterations):
    """Estimate max|mu|/min|mu| for (H-shift*M)v = mu Bv."""
    shifted = (operator - shift * mass).tocsc()
    physical_inverse = shifted_inverse(shifted)
    root = TiSgsRoot(metric) if metric is not None else None

    def action(values):
        return shifted @ values if root is None else root.transpose(shifted @ root.apply(values))

    def inverse(values):
        return (
            physical_inverse @ values if root is None else root.invert(physical_inverse @ root.invert_transpose(values))
        )

    transformed = sparse_linalg.LinearOperator(shifted.shape, matvec=action, dtype=float)
    transformed_inverse = sparse_linalg.LinearOperator(shifted.shape, matvec=inverse, dtype=float)
    initial = np.sin(np.arange(1, shifted.shape[0] + 1, dtype=float) * 0.137)
    if root is not None:
        initial = root.invert(initial)
    options = {
        "k": 1,
        "tol": tolerance,
        "maxiter": maximum_iterations,
        "ncv": min(40, shifted.shape[0] - 1),
        "v0": initial,
    }
    small_values, small_vectors = sparse_linalg.eigsh(
        transformed, OPinv=transformed_inverse, sigma=0.0, **options
    )
    large_values, large_vectors = sparse_linalg.eigsh(transformed, **options)
    smallest, largest = float(small_values[0]), float(large_values[0])
    return {"condition_number": abs(largest) / abs(smallest)}
