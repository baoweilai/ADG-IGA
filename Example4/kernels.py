"""Bind the stable occupied eigensolver to the shared molecular SCF kernels."""

from dataclasses import replace
from functools import partial

from methane_adaptive.solvers.scf import formal_scf_kernels, solve_occupied_state

from Example4.stable_lobpcg import generalized_lobpcg

def kernel_factory(output, iteration, config):
    """Use the stable block solver and the first-SCF preconditioner."""

    return replace(formal_scf_kernels(), solve_occupied=partial(solve_occupied_state, eig_solver=generalized_lobpcg))
