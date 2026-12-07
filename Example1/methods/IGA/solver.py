"""Use Jacobi and the paper's diagonal-interior, coupled-trace TB-DG inverse."""

import numpy as np

from atom_adaptive.runtime.parallel import sparse_blas_threads
from atom_adaptive.solvers.eigensolver import generalized_lobpcg
from atom_adaptive.solvers.preconditioner import _factor_cholmod_block, CholmodSymbolicBlock

class Jacobi:
    "Apply the reciprocal diagonal of A-tau M."

    def __init__(self, diagonal):
        self.inverse = 1.0 / diagonal

    def __call__(self, values):
        return self.inverse * values if values.ndim == 1 else self.inverse[:, None] * values

class TraceBlockDG:
    """Apply diagonal interior scaling and solve the trace block."""

    def __init__(self, eta, gamma, interior_inverse, trace_scaling, trace_factor):
        self.eta = eta
        self.gamma = gamma
        self.interior_inverse = interior_inverse
        self.trace_scaling = trace_scaling
        self.trace_factor = trace_factor

    def __call__(self, values):
        result = np.empty_like(values)
        if values.ndim == 1:
            result[self.eta] = self.interior_inverse * values[self.eta]
            result[self.gamma] = self.trace_scaling * self.trace_factor.solve_A(self.trace_scaling * values[self.gamma])
        else:
            result[self.eta] = self.interior_inverse[:, None] * values[self.eta]
            result[self.gamma] = self.trace_scaling[:, None] * self.trace_factor.solve_A(
                self.trace_scaling[:, None] * values[self.gamma]
            )
        return result

def build_preconditioner(method, operators, config):
    "Factor the trace block."

    if method == "uniform":
        return Jacobi(operators.shifted.diagonal())
    eta = np.flatnonzero(~operators.trace_flags)
    gamma = np.flatnonzero(operators.trace_flags)
    interior_inverse = 1.0 / np.abs(operators.shifted.diagonal()[eta])
    trace = operators.shifted[gamma][:, gamma].tocsc()
    scaling = 1.0 / np.sqrt(trace.diagonal())
    trace.data *= scaling[trace.indices]
    trace.data *= np.repeat(scaling, np.diff(trace.indptr))
    factor = _factor_cholmod_block(
        trace, config.complete_cholesky_shift_growth, 0.0, CholmodSymbolicBlock(), initial_shift=0.0,
    )
    return TraceBlockDG(eta, gamma, interior_inverse, scaling, factor[0])

def solve(method, operators, initial, config):
    "Solve with the native LOBPCG stopping criterion."

    with sparse_blas_threads():
        preconditioner = build_preconditioner(method, operators, config)
        if operators.mass.shape[0] == 1:
            vector = initial / np.sqrt(float((initial.T @ (operators.mass @ initial))[0, 0]))
            eigenvalue = float((vector.T @ (operators.hamiltonian @ vector))[0, 0])
        else:
            result = generalized_lobpcg(
                operators.hamiltonian,
                operators.mass,
                initial,
                1,
                preconditioner,
                config.eigensolver_tolerance,
                config.eigensolver_max_iterations,
            )
            vector = result.eigenvectors
            eigenvalue = float(result.eigenvalues[0])
    vector /= np.sqrt(float((vector.T @ (operators.mass @ vector))[0, 0]))
    return vector, eigenvalue
