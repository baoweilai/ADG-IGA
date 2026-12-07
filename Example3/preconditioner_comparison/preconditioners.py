"""Four inverses and their matching SPD condition-number metrics."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

from methane_adaptive.solvers.preconditioner import (
    TbdgConditionMetric,
    TbdgPreconditionerInfo,
    _canonical_csc,
    _factor_cholmod_block,
    cholmod_long_csc,
    prepare_tbdg_blocks,
)

@dataclass(frozen=True)
class DiagonalMetric:
    diagonal: np.ndarray

    def metric_action(self, values):
        array = np.asarray(values, dtype=np.float64)
        return self.diagonal * array if array.ndim == 1 else self.diagonal[:, None] * array

    def inverse_action(self, values):
        array = np.asarray(values, dtype=np.float64)
        return array / self.diagonal if array.ndim == 1 else array / self.diagonal[:, None]

@dataclass(frozen=True)
class PaperTbDgMetric:
    """Equation (4.8): absolute diagonal in eta, exact trace block in gamma."""

    diagonal: np.ndarray
    eta: np.ndarray
    gamma: np.ndarray
    trace: sparse.csc_matrix
    trace_factor: object

    def inverse_action(self, values):
        array = np.asarray(values, dtype=np.float64)
        vector = array.ndim == 1
        block = array[:, None] if vector else array
        result = np.empty_like(block)
        result[self.eta] = block[self.eta] / self.diagonal[self.eta, None]
        if self.gamma.size:
            result[self.gamma] = self.trace_factor.solve_A(block[self.gamma])
        return result[:, 0] if vector else result

    def metric_action(self, values):
        array = np.asarray(values, dtype=np.float64)
        vector = array.ndim == 1
        block = array[:, None] if vector else array
        result = np.empty_like(block)
        result[self.eta] = self.diagonal[self.eta, None] * block[self.eta]
        if self.gamma.size:
            result[self.gamma] = self.trace @ block[self.gamma]
        return result[:, 0] if vector else result

def build_jacobi(hamiltonian, mass, shift):
    start = perf_counter()
    diagonal = np.abs((hamiltonian - shift * mass).diagonal())
    metric = DiagonalMetric(diagonal)
    elapsed = perf_counter() - start
    return metric, TbdgPreconditionerInfo(setup_time=elapsed, shift=shift)

def build_paper_tb_dg(hamiltonian, mass, flags, shift, config, symbolic, delta):
    "Apply the block-diagonal inverse."

    start = perf_counter()
    shifted = _canonical_csc(hamiltonian - shift * mass)
    eta = np.flatnonzero(~flags)
    gamma = np.flatnonzero(flags)
    diagonal = np.abs(shifted.diagonal())
    trace = shifted[gamma][:, gamma].tocsc()
    if delta:
        trace = _canonical_csc(trace + delta * sparse.eye(gamma.size, format="csc"))
    factor, _ = _factor_cholmod_block(
        trace, config.complete_cholesky_shift_growth, 0.0, symbolic.trace, initial_shift=0.0
    )
    metric = PaperTbDgMetric(diagonal, eta, gamma, trace, factor)
    elapsed = perf_counter() - start
    info = TbdgPreconditionerInfo(setup_time=elapsed, shift=shift)
    return metric, info

def ti_sgs_metric(hamiltonian, mass, flags, inverse, info, config):
    "Build the metric from the patchwise TI-SGS factors."

    prepared = prepare_tbdg_blocks(hamiltonian - info.shift * mass, flags, config.structural_zero_tolerance)
    return TbdgConditionMetric(
        inverse,
        prepared.scaling,
        prepared.eta,
        prepared.gamma,
        prepared.interior,
        prepared.coupling,
        prepared.trace,
        0.0,
        0.0,
    )

def shifted_inverse(shifted):
    """Nested-dissection LU supports either sign of the physical shifted operator."""

    from sksparse.cholmod import analyze

    matrix = cholmod_long_csc(shifted)
    permutation = np.asarray(analyze(matrix, ordering_method="nesdis", use_long=True).P(), dtype=np.int64)
    permuted = matrix[permutation][:, permutation].tocsc()
    factor = sparse_linalg.splu(permuted, permc_spec="NATURAL")

    def action(values):
        array = np.asarray(values, dtype=np.float64)
        result = np.empty_like(array)
        result[permutation] = factor.solve(array[permutation])
        return result

    return sparse_linalg.LinearOperator(matrix.shape, matvec=action, matmat=action, dtype=float)
