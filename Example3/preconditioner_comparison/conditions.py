"Estimate the generalized spectrum in symmetric Euclidean coordinates."

from dataclasses import dataclass

import numpy as np
from scipy.sparse import linalg as sparse_linalg

from .preconditioners import DiagonalMetric, PaperTbDgMetric

CONDITION_MAXIMUM_ITERATIONS = 100_000

def scale(values, diagonal):
    return diagonal * values if values.ndim == 1 else diagonal[:, None] * values

@dataclass(frozen=True)
class DiagonalRoot:
    "Apply the factors satisfying R R^T = B^{-1}."

    diagonal: np.ndarray

    def apply(self, values):
        return scale(values, self.diagonal)

    transpose = apply

    def invert(self, values):
        return scale(values, 1.0 / self.diagonal)

    invert_transpose = invert

class FactorRoot:
    """Reuse a CHOLMOD factor, including its nested-dissection permutation."""

    def __init__(self, factor):
        self.factor = factor.copy()
        self.lower, diagonal = self.factor.L_D()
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

class BlockRoot:
    "Apply eta and trace roots in free-DoF order."

    def __init__(self, groups, roots):
        self.groups = groups
        self.roots = roots

    def action(self, values, name):
        result = np.empty_like(values)
        for indices, root in zip(self.groups, self.roots, strict=True):
            result[indices] = getattr(root, name)(values[indices])
        return result

    def apply(self, values):
        return self.action(values, "apply")

    def transpose(self, values):
        return self.action(values, "transpose")

    def invert(self, values):
        return self.action(values, "invert")

    def invert_transpose(self, values):
        return self.action(values, "invert_transpose")

class TiSgsRoot:
    "Factor the coupled TI-SGS metric."

    def __init__(self, metric):
        self.metric = metric
        core = metric.inverse_preconditioner.core
        groups = tuple(metric.eta[indices] for indices in core.interior_factor.groups)
        roots = tuple(FactorRoot(factor) for factor in core.interior_factor.factors)
        if metric.gamma.size:
            groups += (metric.gamma,)
            roots += (FactorRoot(core.trace_factor),)
        self.blocks = BlockRoot(groups, roots)
        self.interior_factor = core.interior_factor
        self.inverse_scaling = 1.0 / metric.scaling

    def apply(self, values):
        result = self.blocks.apply(values)
        result[self.metric.eta] -= self.interior_factor.solve_A(self.metric.coupling @ result[self.metric.gamma])
        return scale(result, self.metric.scaling)

    def transpose(self, values):
        result = scale(values, self.metric.scaling)
        result[self.metric.gamma] -= self.metric.coupling.T @ self.interior_factor.solve_A(result[self.metric.eta])
        return self.blocks.transpose(result)

    def invert(self, values):
        result = scale(values, self.inverse_scaling)
        result[self.metric.eta] += self.interior_factor.solve_A(self.metric.coupling @ result[self.metric.gamma])
        return self.blocks.invert(result)

    def invert_transpose(self, values):
        result = self.blocks.invert_transpose(values)
        result[self.metric.gamma] += self.metric.coupling.T @ self.interior_factor.solve_A(result[self.metric.eta])
        return scale(result, self.inverse_scaling)

def metric_root(metric):
    "Apply square roots from the LOBPCG factorization."
    if isinstance(metric, DiagonalMetric):
        return DiagonalRoot(1.0 / np.sqrt(metric.diagonal))
    if isinstance(metric, PaperTbDgMetric):
        groups = (metric.eta,)
        roots = (DiagonalRoot(1.0 / np.sqrt(metric.diagonal[metric.eta])),)
        if metric.gamma.size:
            groups += (metric.gamma,)
            roots += (FactorRoot(metric.trace_factor),)
        return BlockRoot(groups, roots)
    return TiSgsRoot(metric)

def eigenresidual(shifted, metric, vector, value):
    applied = shifted @ vector
    weighted = metric.metric_action(vector)
    return float(
        np.linalg.norm(applied - value * weighted)
        / (np.linalg.norm(applied) + abs(value) * np.linalg.norm(weighted) + np.finfo(float).eps)
    )

def absolute_condition(shifted, metric, shifted_inverse, tolerance):
    """Solve R^T A R with shift-invert and record the generalized eigenpair residuals."""
    root = metric_root(metric)

    def action(values):
        return root.transpose(shifted @ root.apply(values))

    def inverse(values):
        return root.invert(shifted_inverse @ root.invert_transpose(values))

    operator = sparse_linalg.LinearOperator(shifted.shape, matvec=action, dtype=float)
    inverse_operator = sparse_linalg.LinearOperator(shifted.shape, matvec=inverse, dtype=float)
    initial = np.sin(np.arange(1, shifted.shape[0] + 1, dtype=float) * 0.137)
    arguments = {
        "k": 1,
        "tol": tolerance,
        "maxiter": CONDITION_MAXIMUM_ITERATIONS,
        "ncv": min(40, shifted.shape[0] - 1),
        "v0": root.invert(initial),
    }
    smallest_values, smallest_vectors = sparse_linalg.eigsh(
        operator, OPinv=inverse_operator, sigma=0.0, **arguments
    )
    largest_values, largest_vectors = sparse_linalg.eigsh(operator, **arguments)
    smallest = float(smallest_values[0])
    largest = float(largest_values[0])
    largest_residual = eigenresidual(shifted, metric, root.apply(largest_vectors[:, 0]), largest)
    smallest_residual = eigenresidual(shifted, metric, root.apply(smallest_vectors[:, 0]), smallest)
    return abs(largest) / abs(smallest), largest, smallest, largest_residual, smallest_residual
