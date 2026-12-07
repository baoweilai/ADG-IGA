"""Import the shared three-dimensional IGA implementation."""

from iga_common.solvers.preconditioner import (
    TbdgNotPositiveDefiniteError,
    PatchInteriorFactor,
    TbdgPreparedBlocks,
    TbdgPreconditionerInfo,
    TbdgPreconditioner,
    KsTbdgPreconditioner,
    build_ks_tbdg_preconditioner,
    _factor_cholmod_block,
    CholmodSymbolicBlock,
    PatchCholmodBlock,
    TbdgSymbolicCache,
)
