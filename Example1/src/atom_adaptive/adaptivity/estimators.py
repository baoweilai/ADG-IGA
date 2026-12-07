"""Import the shared single-atom IGA implementation."""

from iga_common.atom.adaptivity.estimators import (
    AtomConfig,
    InterfacePlan,
    Patch,
    _NuclearTemplate,
    compute_dg_interface_support_terms,
    _build_nuclear_template,
    _regular_support_residual_block,
)
