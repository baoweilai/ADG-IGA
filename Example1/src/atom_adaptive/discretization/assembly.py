"""Import the shared single-atom IGA implementation."""

from iga_common.atom.discretization.assembly import (
    FaceTemplate,
    FacePiecePlan,
    InterfacePlan,
    _VolumeCell,
    _TensorTemplate,
    external_potential,
    singular_coulomb_matrix,
    _block_diagonal_csc,
    _tensor_template,
    replace,
    sparse,
    AtomConfig,
    Interface,
    Patch,
    QuadratureCache,
    StaticOperators,
    _PatchMatrices,
    _InterfacePair,
    assemble_static_operators,
)
