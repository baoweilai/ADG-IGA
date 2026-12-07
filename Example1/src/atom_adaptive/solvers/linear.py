"""Import the shared single-atom IGA implementation."""

from iga_common.atom.solvers.linear import (
    perf_counter,
    sparse,
    AtomConfig,
    StaticOperators,
    TbdgPreconditionerInfo,
    OccupiedState,
    solve_occupied_state,
    TbdgSymbolicCache,
)
