"""Import the shared three-dimensional IGA implementation."""

from iga_common.discretization.bspline import (
    BasisEvaluationCache,
    open_uniform_knots,
    bspline_local_values,
    axis_basis,
    tensor_basis_laplacian_on_cell,
    tensor_basis_values_on_cell,
    tensor_basis_values_normal_on_face,
)
