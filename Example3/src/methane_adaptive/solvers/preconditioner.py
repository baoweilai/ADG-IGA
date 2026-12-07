"""Import the shared three-dimensional IGA implementation."""

from iga_common.solvers.preconditioner import (
    TbdgNotPositiveDefiniteError,
    PatchInteriorFactor,
    TbdgPreparedBlocks,
    TbdgPreconditionerInfo,
    TbdgPreconditioner,
    KsTbdgPreconditioner,
    TbdgConditionMetric,
    build_hartree_tbdg_preconditioner,
    prepare_tbdg_blocks,
    build_ks_tbdg_preconditioner,
    _factor_cholmod_block,
    _canonical_csc,
    cholmod_long_csc,
    CholmodSymbolicBlock,
    PatchCholmodBlock,
    TbdgSymbolicCache,
)
