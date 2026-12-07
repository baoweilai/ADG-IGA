"""Import the shared single-atom IGA implementation."""

from iga_common.atom.discretization.quadrature import (
    QuadratureElement,
    _PatchQuadratureElement,
    gauss_legendre_rule,
    tensor_product_rule,
    map_tensor_product_rule,
    build_duffy_box_volume_rule,
    perf_counter,
    AtomConfig,
    Patch,
    QuadratureCache,
    _PatchQuadrature,
    build_quadrature_cache,
)
