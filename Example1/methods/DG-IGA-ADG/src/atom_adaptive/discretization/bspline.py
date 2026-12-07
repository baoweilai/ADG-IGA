"""Import the shared three-dimensional IGA implementation."""

from iga_common.discretization.bspline import (
    Patch,
    BasisEvaluationCache,
    open_uniform_knots,
    bspline_local_values,
    bspline_trace,
    tensor_basis_on_cell,
    tensor_basis_laplacian_on_cell,
    tensor_basis_values_on_cell,
)
