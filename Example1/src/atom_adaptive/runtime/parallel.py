"""Import the shared single-atom IGA implementation."""

from iga_common.atom.runtime.parallel import (
    local,
    ResultType,
    _SparseBlasThreads,
    sparse_blas_threads,
    map_element_blocks,
)
