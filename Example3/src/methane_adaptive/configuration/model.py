from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
PAPER_BOND_BOHR = 2.081731

@dataclass(frozen=True)
class MethaneConfig:
    "Store the methane Kohn-Sham and Hartree parameters."

    dimension: int
    p: int
    hartree_degree: int
    domain: FloatArray
    root_cuts: FloatArray
    centers: FloatArray
    charges: FloatArray
    electron_count: int
    occupied_orbitals: int
    occupancy: float
    nuclear_repulsion: float
    penalty_constant: float
    quadrature_order: int
    singular_quadrature_order: int
    dft_quadrature_order: int
    hartree_quadrature_order: int
    hartree_estimator_quadrature_order: int
    hartree_boundary_quadrature_order: int
    hartree_boundary_order: int
    scf_tolerance: float
    scf_energy_tolerance: float
    scf_observable_tolerance: float
    scf_coarse_density_tolerance: float
    scf_coarse_energy_tolerance: float
    coarse_eigensolver_tolerance: float
    scf_max_iterations: int
    eigensolver_tolerance: float
    eigensolver_max_iterations: int
    hartree_pcg_tolerance: float
    hartree_pcg_max_iterations: int
    preconditioner_shift: float
    complete_cholesky_shift_growth: float
    complete_cholesky_maximum_shift: float
    oda_diis_switch_absolute_residual: float
    diis_history_depth: int
    diis_beta: float
    diis_relative_regularization: float
    diis_minimum_kkt_rcond: float
    diis_maximum_coefficient_l1: float
    diis_maximum_step_ratio: float
    diis_minimum_positivity_damping: float
    diis_electron_count_tolerance: float
    diis_oscillation_start_iteration: int
    diis_oscillation_recovery_count: int
    oda_line_search_tolerance: float
    oda_minimum_step: float
    oda_max_backtracking_steps: int
    oda_energy_increase_tolerance: float
    oda_state_energy_consistency_tolerance: float
    oda_final_energy_tolerance: float
    oda_electron_count_tolerance: float
    oda_polishing_residual_threshold: float
    oda_forced_polishing_residual_threshold: float
    oda_polishing_step: float
    oda_forced_polishing_step: float
    oda_full_step_minimum_step: float
    oda_strong_contraction_ratio: float
    density_guard: float
    pure_state_orthogonality_tolerance: float
    pure_state_subspace_tolerance: float
    pure_state_eigenvalue_tolerance: float
    pure_state_gap_residual_factor: float
    hartree_reciprocity_energy_tolerance: float
    ks_marking_theta: float
    hartree_marking_theta: float
    hartree_initial_refinement_levels: int
    maximum_adaptive_iterations: int
    reported_adaptive_iterations: int
    structural_zero_tolerance: float
    preconditioner_eigenvalue_margin: float | None = None
    molecule: str = "CH4"

    def contract(self) -> dict[str, Any]:
        """Return the calculation parameters as JSON-compatible values."""

        values = asdict(self)
        for key, value in values.items():
            if isinstance(value, np.ndarray):
                values[key] = value.tolist()
        return values

def build_methane_config(
    bond_length: float = PAPER_BOND_BOHR,
    half_extent: float = 10.0,
    root_elements_per_axis: int = 12,
    ks_marking_theta: float = 0.3,
    hartree_marking_theta: float = 0.3,
    degree: int = 3,
) -> MethaneConfig:
    """Set the methane geometry and solver parameters."""
    p = int(degree)
    domain = np.tile(np.array([-half_extent, half_extent]), 3)
    coordinate = bond_length / np.sqrt(3.0)
    centers = coordinate * np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
    )
    charges = np.array([6.0, 1.0, 1.0, 1.0, 1.0])
    nuclear_repulsion = 0.0
    for first_atom in range(centers.shape[0] - 1):
        for second_atom in range(first_atom + 1, centers.shape[0]):
            separation = np.linalg.norm(centers[first_atom] - centers[second_atom])
            nuclear_repulsion += charges[first_atom] * charges[second_atom] / separation
    return MethaneConfig(
        dimension=3,
        p=p,
        hartree_degree=p,
        domain=domain,
        root_cuts=np.linspace(domain[0], domain[1], root_elements_per_axis + 1),
        centers=centers,
        charges=charges,
        electron_count=10,
        occupied_orbitals=5,
        occupancy=2.0,
        nuclear_repulsion=nuclear_repulsion,
        penalty_constant=50.0,
        quadrature_order=8,
        singular_quadrature_order=10,
        dft_quadrature_order=max(8, 2 * p + 1),
        hartree_quadrature_order=8,
        hartree_estimator_quadrature_order=10,
        hartree_boundary_quadrature_order=10,
        hartree_boundary_order=6,
        scf_tolerance=1.0e-7,
        scf_energy_tolerance=1.0e-9,
        scf_observable_tolerance=1.0e-6,
        scf_coarse_density_tolerance=0.1,
        scf_coarse_energy_tolerance=1.0e-3,
        coarse_eigensolver_tolerance=1.0e-6,
        scf_max_iterations=300,
        eigensolver_tolerance=1.0e-10,
        eigensolver_max_iterations=100_000,
        hartree_pcg_tolerance=1.0e-11,
        hartree_pcg_max_iterations=1000,
        preconditioner_shift=-10.0,
        complete_cholesky_shift_growth=10.0,
        complete_cholesky_maximum_shift=1.0,
        oda_diis_switch_absolute_residual=1.0e-1,
        diis_history_depth=2,
        diis_beta=0.618,
        diis_relative_regularization=1.0e-10,
        diis_minimum_kkt_rcond=1.0e-12,
        diis_maximum_coefficient_l1=10.0,
        diis_maximum_step_ratio=3.0,
        diis_minimum_positivity_damping=0.05,
        diis_electron_count_tolerance=1.0e-10,
        diis_oscillation_start_iteration=6,
        diis_oscillation_recovery_count=2,
        oda_line_search_tolerance=1.0e-6,
        oda_minimum_step=1.0e-12,
        oda_max_backtracking_steps=20,
        oda_energy_increase_tolerance=1.0e-10,
        oda_state_energy_consistency_tolerance=1.0e-9,
        oda_final_energy_tolerance=1.0e-8,
        oda_electron_count_tolerance=1.0e-8,
        oda_polishing_residual_threshold=1.0e-4,
        oda_forced_polishing_residual_threshold=1.0e-7,
        oda_polishing_step=0.3,
        oda_forced_polishing_step=0.03,
        oda_full_step_minimum_step=0.9,
        oda_strong_contraction_ratio=0.75,
        density_guard=1.0e-8,
        pure_state_orthogonality_tolerance=1.0e-10,
        pure_state_subspace_tolerance=1.0e-6,
        pure_state_eigenvalue_tolerance=1.0e-8,
        pure_state_gap_residual_factor=100.0,
        hartree_reciprocity_energy_tolerance=1.0e-6,
        ks_marking_theta=ks_marking_theta,
        hartree_marking_theta=hartree_marking_theta,
        hartree_initial_refinement_levels=9,
        maximum_adaptive_iterations=12,
        reported_adaptive_iterations=12,
        structural_zero_tolerance=1.0e-12,
    )
