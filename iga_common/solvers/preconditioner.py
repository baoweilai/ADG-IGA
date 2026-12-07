"""TB-DG preconditioning backed by CHOLMOD nested dissection."""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

class TbdgNotPositiveDefiniteError(RuntimeError):
    """Identify a nonpositive TB-DG block during spectral-shift selection."""

@dataclass
class CholmodSymbolicBlock:
    """Retain one CHOLMOD symbolic factor while its CSC pattern is unchanged."""

    factor: Any | None = None
    shape: tuple[int, int] = (0, 0)
    indices: IntArray | None = None
    indptr: IntArray | None = None

@dataclass
class PatchCholmodBlock:
    """Retain one exact patch factor and the values used to construct it."""

    symbolic: CholmodSymbolicBlock = field(default_factory=CholmodSymbolicBlock)
    values: FloatArray | None = None
    shift: float = 0.0

@dataclass(frozen=True)
class PatchInteriorFactor:
    """Solve independent interior blocks in the complete eta ordering."""

    size: int
    groups: tuple[IntArray, ...]
    factors: tuple[Any, ...]

    def solve_A(self, rhs):
        """Solve the patch interior blocks."""

        values = np.asarray(rhs, dtype=np.float64)
        vector_input = values.ndim == 1
        if vector_input:
            values = values[:, None]
        result = np.empty_like(values)
        for indices, factor in zip(self.groups, self.factors, strict=True):
            result[indices] = factor.solve_A(values[indices])
        return result[:, 0] if vector_input else result

@dataclass
class TbdgSymbolicCache:
    """Retain the interior and trace symbolic analyses within one SCF solve."""

    interior: CholmodSymbolicBlock = field(default_factory=CholmodSymbolicBlock)
    trace: CholmodSymbolicBlock = field(default_factory=CholmodSymbolicBlock)
    patches: dict[int, PatchCholmodBlock] = field(default_factory=dict)
    ks_shift: float | None = None

@dataclass(frozen=True)
class TbdgPreparedBlocks:
    """Store the normalized blocks shared by all TB-DG inverse variants."""

    scaling: FloatArray
    eta: IntArray
    gamma: IntArray
    interior: sparse.csc_matrix
    coupling: sparse.csc_matrix
    trace: sparse.csc_matrix

@dataclass(frozen=True)
class TbdgPreconditionerInfo:
    """Store the shift and setup time."""

    setup_time: float
    shift: float

@dataclass(frozen=True)
class TbdgPreconditioner:
    """Apply the normalized trace/interior TB-DG block inverse."""

    scaling: FloatArray
    eta: IntArray
    gamma: IntArray
    coupling: sparse.csc_matrix
    interior_factor: Optional[Any]
    trace_factor: Optional[Any]

    def apply(self, residual: FloatArray) -> FloatArray:
        """Apply one symmetric TB-DG preconditioner step."""

        values = np.asarray(residual, dtype=np.float64)
        vector_input = values.ndim == 1
        if vector_input:
            values = values[:, None]

        scaled_residual = self.scaling[:, None] * values
        interior_predictor = _factor_solve(self.interior_factor, scaled_residual[self.eta])
        trace_rhs = scaled_residual[self.gamma] - self.coupling.T @ interior_predictor
        trace_solution = _factor_solve(self.trace_factor, trace_rhs)
        interior_solution = interior_predictor - _factor_solve(self.interior_factor, self.coupling @ trace_solution)
        scaled_values = np.zeros_like(values)
        scaled_values[self.eta] = interior_solution
        scaled_values[self.gamma] = trace_solution
        result = self.scaling[:, None] * scaled_values
        if vector_input:
            return result[:, 0]
        return result

    def __call__(self, residual: FloatArray) -> FloatArray:
        """Apply the preconditioner through the callable interface."""

        return self.apply(residual)

@dataclass(frozen=True)
class KsTbdgPreconditioner:
    """Expose the shared TB-DG core through SciPy's LOBPCG contract."""

    core: TbdgPreconditioner

    def __call__(self, residual: FloatArray) -> FloatArray:
        """Apply the eigenvalue-independent shifted-KS block inverse."""

        return self.core(residual)

@dataclass(frozen=True)
class TbdgConditionMetric:
    """Expose the exact SPD matrix whose inverse is one TI-SGS action."""

    inverse_preconditioner: KsTbdgPreconditioner
    scaling: FloatArray
    eta: IntArray
    gamma: IntArray
    interior: sparse.csc_matrix
    coupling: sparse.csc_matrix
    trace: sparse.csc_matrix
    interior_shift: float
    trace_shift: float

    @property
    def size(self) -> int:
        return self.scaling.size

    def inverse_action(self, residual: FloatArray) -> FloatArray:
        return self.inverse_preconditioner(residual)

    def metric_action(self, values: FloatArray) -> FloatArray:
        """Apply the scaled block-LDL metric represented by TI-SGS."""

        array = np.asarray(values, dtype=np.float64)
        vector_input = array.ndim == 1
        if vector_input:
            array = array[:, None]
        inverse_scaling = 1.0 / self.scaling
        normalized = inverse_scaling[:, None] * array
        eta_values = normalized[self.eta]
        gamma_values = normalized[self.gamma]
        eta_result = self.interior @ eta_values + self.coupling @ gamma_values
        interior_correction = _factor_solve(
            self.inverse_preconditioner.core.interior_factor, self.coupling @ gamma_values
        )
        gamma_result = self.coupling.T @ eta_values + self.trace @ gamma_values + self.coupling.T @ interior_correction
        normalized_result = np.zeros_like(array)
        normalized_result[self.eta] = eta_result
        normalized_result[self.gamma] = gamma_result
        result = inverse_scaling[:, None] * normalized_result
        return result[:, 0] if vector_input else result

def build_hartree_tbdg_preconditioner(
    operator: sparse.spmatrix,
    volume_block_dofs: Sequence[IntArray],
    free_dofs: IntArray,
    trace_flags: NDArray[np.bool_],
    zero_tolerance: float,
    shift_growth: float,
    maximum_shift: float,
    symbolic_cache: TbdgSymbolicCache | None = None,
) -> Tuple[TbdgPreconditioner, TbdgPreconditionerInfo, sparse.csc_matrix]:
    """Build TB-DG factors from the same explicit matrix used by PCG."""

    setup_start = perf_counter()
    retained_symbolic = symbolic_cache if symbolic_cache is not None else TbdgSymbolicCache()
    matrix = _canonical_csc(operator)
    free = np.asarray(free_dofs, dtype=np.int64).reshape(-1)
    flags = np.asarray(trace_flags, dtype=np.bool_).reshape(-1)
    owners = np.full(matrix.shape[0], -1, dtype=np.int64)
    for patch_index, block in enumerate(volume_block_dofs):
        block_dofs = np.asarray(block, dtype=np.int64).reshape(-1)
        owners[block_dofs] = patch_index

    free_operator = matrix[free][:, free].tocsc()
    free_operator.sum_duplicates()
    prepared = prepare_tbdg_blocks(free_operator, flags[free], zero_tolerance)
    scaling = prepared.scaling
    eta = prepared.eta
    gamma = prepared.gamma
    interior = prepared.interior
    coupling = prepared.coupling
    trace = prepared.trace

    interior_factor, _ = _factor_patch_interiors(
        interior, owners[free][eta], shift_growth, maximum_shift, retained_symbolic.patches
    )
    trace_factor, _ = _factor_cholmod_block(trace, shift_growth, maximum_shift, retained_symbolic.trace)

    preconditioner = TbdgPreconditioner(
        scaling=scaling,
        eta=eta,
        gamma=gamma,
        coupling=coupling,
        interior_factor=interior_factor,
        trace_factor=trace_factor,
    )
    info = TbdgPreconditionerInfo(setup_time=perf_counter() - setup_start, shift=0.0)
    return preconditioner, info, free_operator

def prepare_tbdg_blocks(
    free_operator: sparse.spmatrix, trace_flags: NDArray[np.bool_], zero_tolerance: float
) -> TbdgPreparedBlocks:
    """Partition, prune and scale the TB-DG blocks."""

    matrix = _canonical_csc(free_operator)
    flags = np.asarray(trace_flags, dtype=np.bool_).reshape(-1)
    gamma = np.flatnonzero(flags).astype(np.int64)
    eta = np.flatnonzero(~flags).astype(np.int64)
    interior = matrix[eta][:, eta].tocsc()
    coupling = matrix[eta][:, gamma].tocsc()
    trace = matrix[gamma][:, gamma].tocsc()

    interior, interior_modification = _prune_symmetric_entries_psd(interior, zero_tolerance)
    coupling, coupling_interior, coupling_trace = _prune_coupling_entries_psd(coupling, zero_tolerance)
    trace, trace_modification = _prune_symmetric_entries_psd(trace, zero_tolerance)
    interior_modification += coupling_interior
    trace_modification += coupling_trace
    interior = _add_diagonal(interior, interior_modification)
    trace = _add_diagonal(trace, trace_modification)

    diagonal = np.empty(matrix.shape[0])
    diagonal[eta] = interior.diagonal()
    diagonal[gamma] = trace.diagonal()
    if np.any(diagonal <= 0.0):
        raise TbdgNotPositiveDefiniteError("The pruned TB-DG diagonal must be positive.")
    scaling = 1.0 / np.sqrt(diagonal)
    interior = _scale_block(interior, scaling[eta], scaling[eta])
    coupling = _scale_block(coupling, scaling[eta], scaling[gamma])
    trace = _scale_block(trace, scaling[gamma], scaling[gamma])
    return TbdgPreparedBlocks(
        scaling=scaling,
        eta=eta,
        gamma=gamma,
        interior=interior,
        coupling=coupling,
        trace=trace,
    )

def build_ks_tbdg_preconditioner(
    hamiltonian: sparse.spmatrix,
    mass: sparse.spmatrix,
    trace_flags: NDArray[np.bool_],
    patch_ids: IntArray,
    config: Any,
    symbolic_cache: TbdgSymbolicCache | None = None,
) -> Tuple[KsTbdgPreconditioner, TbdgPreconditionerInfo]:
    """Construct the shifted Kohn-Sham preconditioner."""

    hamiltonian_matrix = _canonical_csc(hamiltonian)
    mass_matrix = _canonical_csc(mass)
    total_dofs = hamiltonian_matrix.shape[0]
    flags = np.asarray(trace_flags, dtype=np.bool_).reshape(-1)
    owners = np.asarray(patch_ids, dtype=np.int64).reshape(-1)
    setup_start = perf_counter()
    retained_symbolic = symbolic_cache if symbolic_cache is not None else TbdgSymbolicCache()
    shift = float(config.preconditioner_shift)
    if retained_symbolic.ks_shift is not None:
        shift = min(shift, retained_symbolic.ks_shift)
    unique_owners = np.unique(owners)
    ownership_blocks = tuple(np.flatnonzero(owners == owner).astype(np.int64) for owner in unique_owners)
    while True:
        shifted = _canonical_csc(hamiltonian_matrix - shift * mass_matrix)
        try:
            core, _, _ = build_hartree_tbdg_preconditioner(
                shifted,
                ownership_blocks,
                np.arange(total_dofs, dtype=np.int64),
                flags,
                float(config.structural_zero_tolerance),
                float(config.complete_cholesky_shift_growth),
                0.0,
                retained_symbolic,
            )
        except TbdgNotPositiveDefiniteError:
            shift -= max(abs(shift), 1.0)
            if not np.isfinite(shift):
                raise RuntimeError("no finite positive KS TB-DG spectral shift was found")
            continue
        break
    retained_symbolic.ks_shift = shift
    info = TbdgPreconditionerInfo(setup_time=perf_counter() - setup_start, shift=shift)
    return KsTbdgPreconditioner(core), info

def _factor_patch_interiors(block, owners, shift_growth, maximum_shift, cache):
    """Factor the exact block diagonal eta matrix with one common shift."""

    if block.shape[0] == 0:
        cache.clear()
        return None, 0.0
    ordered = np.arange(owners.size) if np.all(owners[1:] >= owners[:-1]) else np.argsort(owners, kind="stable")
    owner_values, firsts = np.unique(owners[ordered], return_index=True)
    groups = tuple(np.split(ordered, firsts[1:]))
    blocks = (block,) if len(groups) == 1 else tuple(block[indices][:, indices].tocsc() for indices in groups)
    active_owners = set(int(owner) for owner in owner_values)
    for owner in tuple(cache):
        if owner not in active_owners:
            del cache[owner]
    column_sums = np.asarray(np.abs(block).sum(axis=0)).reshape(-1)
    common_shift = min(32.0 * np.finfo(np.float64).eps * max(1.0, float(column_sums.max())), maximum_shift)
    while True:
        results = []
        for owner, patch_block in zip(owner_values, blocks, strict=True):
            retained = cache.setdefault(int(owner), PatchCholmodBlock())
            numeric_match = (
                _symbolic_pattern_matches(retained.symbolic, patch_block)
                and retained.values is not None
                and retained.shift == common_shift
                and np.array_equal(retained.values, patch_block.data)
            )
            if numeric_match:
                result = retained.symbolic.factor, common_shift
            else:
                retained.values = None
                result = _factor_cholmod_block(
                    patch_block, shift_growth, maximum_shift, retained.symbolic, initial_shift=common_shift
                )
                retained.values = patch_block.data.copy()
                retained.shift = result[1]
            results.append(result)
        retained_shift = max(result[1] for result in results)
        if all(result[1] == retained_shift for result in results):
            break
        common_shift = retained_shift
    factor = PatchInteriorFactor(block.shape[0], groups, tuple(result[0] for result in results))
    return factor, retained_shift

def _prune_symmetric_entries_psd(matrix: sparse.spmatrix, tolerance: float) -> Tuple[sparse.csc_matrix, FloatArray]:
    symmetric = _canonical_csc(matrix).tocoo()
    magnitudes = np.abs(symmetric.data)
    discarded = magnitudes < tolerance
    diagonal_discarded = discarded & (symmetric.row == symmetric.col)
    modification = np.bincount(
        symmetric.row[discarded], weights=magnitudes[discarded], minlength=symmetric.shape[0]
    ).astype(np.float64)
    modification -= np.bincount(
        symmetric.row[diagonal_discarded], weights=magnitudes[diagonal_discarded], minlength=symmetric.shape[0]
    )
    retained = sparse.coo_matrix(
        (symmetric.data[~discarded], (symmetric.row[~discarded], symmetric.col[~discarded])),
        shape=symmetric.shape,
        dtype=np.float64,
    )
    return _canonical_csc(retained), modification

def _prune_coupling_entries_psd(
    matrix: sparse.spmatrix, tolerance: float
) -> Tuple[sparse.csc_matrix, FloatArray, FloatArray]:
    values = _canonical_csc(matrix).tocoo()
    magnitudes = np.abs(values.data)
    discarded = magnitudes < tolerance
    row_modification = np.bincount(
        values.row[discarded], weights=magnitudes[discarded], minlength=values.shape[0]
    ).astype(np.float64)
    column_modification = np.bincount(
        values.col[discarded], weights=magnitudes[discarded], minlength=values.shape[1]
    ).astype(np.float64)
    retained = sparse.coo_matrix(
        (values.data[~discarded], (values.row[~discarded], values.col[~discarded])),
        shape=values.shape,
        dtype=np.float64,
    )
    return _canonical_csc(retained), row_modification, column_modification

def _add_diagonal(matrix: sparse.spmatrix, modification: FloatArray) -> sparse.csc_matrix:
    return _canonical_csc(matrix + sparse.diags(modification, format="csc"))

def _scale_block(matrix: sparse.spmatrix, row_scaling: FloatArray, column_scaling: FloatArray) -> sparse.csc_matrix:
    result = _canonical_csc(matrix)
    rows = np.asarray(row_scaling, dtype=np.float64).reshape(-1)
    columns = np.asarray(column_scaling, dtype=np.float64).reshape(-1)
    column_indices = np.repeat(np.arange(result.shape[1], dtype=np.int64), np.diff(result.indptr))
    result.data *= rows[result.indices] * columns[column_indices]
    return result

def _factor_cholmod_block(
    block: sparse.csc_matrix,
    shift_growth: float,
    maximum_shift: float,
    symbolic: CholmodSymbolicBlock,
    ordering_method: str = "nesdis",
    initial_shift: float | None = None,
) -> tuple[Any | None, float]:
    if block.shape[0] == 0:
        return None, 0.0

    from sksparse.cholmod import CholmodNotPositiveDefiniteError, analyze

    block = cholmod_long_csc(block)
    if initial_shift is None or (initial_shift == 0.0 and maximum_shift > 0.0):
        column_sums = np.asarray(np.abs(block).sum(axis=0)).reshape(-1)
        roundoff_shift = min(32.0 * np.finfo(np.float64).eps * max(1.0, float(column_sums.max())), maximum_shift)
    else:
        roundoff_shift = float(initial_shift)
    shift = roundoff_shift if initial_shift is None else float(initial_shift)
    if _symbolic_pattern_matches(symbolic, block):
        factor = symbolic.factor
    else:
        factor = analyze(block, ordering_method=ordering_method, use_long=True)
        symbolic.factor = factor
        symbolic.shape = block.shape
        symbolic.indices = block.indices.copy()
        symbolic.indptr = block.indptr.copy()
    while True:
        try:
            factor.cholesky_inplace(block, beta=shift)
            if maximum_shift == 0.0:
                pivots = np.asarray(factor.D(), dtype=np.float64)
                if np.any(pivots <= 0.0):
                    raise TbdgNotPositiveDefiniteError("the KS factor contains a nonpositive LDL pivot")
        except CholmodNotPositiveDefiniteError:
            if shift >= maximum_shift:
                raise TbdgNotPositiveDefiniteError("CHOLMOD failed to factor a shifted TB-DG block.")
            shift = min(roundoff_shift if shift == 0.0 else shift_growth * shift, maximum_shift)
            continue
        break
    return factor, shift

def _symbolic_pattern_matches(symbolic: CholmodSymbolicBlock, block: sparse.csc_matrix) -> bool:
    """Return whether a cached CHOLMOD factor matches one canonical CSC pattern."""

    return (
        symbolic.factor is not None
        and symbolic.shape == block.shape
        and symbolic.indices is not None
        and symbolic.indptr is not None
        and np.array_equal(symbolic.indices, block.indices)
        and np.array_equal(symbolic.indptr, block.indptr)
    )

def _factor_solve(factor: Optional[Any], rhs: FloatArray) -> FloatArray:
    if factor is None:
        return np.zeros((0, rhs.shape[1]))
    return np.asarray(factor.solve_A(rhs), dtype=np.float64)

def _canonical_csc(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    result = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    return result

def cholmod_long_csc(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    """Return canonical CSC storage with SuiteSparse long indices."""

    result = _canonical_csc(matrix)
    result.indices = result.indices.astype(np.int64, copy=False)
    result.indptr = result.indptr.astype(np.int64, copy=False)
    return result
