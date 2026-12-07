"""Shared three-dimensional IGA numerical components."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import spmatrix

FloatArray = NDArray[np.float64]

@dataclass(frozen=True)
class EnergyComponents:
    """Store the converged discrete Kohn-Sham energy components."""

    kinetic: float
    external: float
    hartree: float
    hartree_from_orbitals: float
    hartree_consistency_error: float
    exchange_correlation: float
    nuclear_repulsion: float
    total: float
    eigenvalue_identity: float
    identity_error: float

def density_residual(output_density: FloatArray, input_density: FloatArray, weights: FloatArray) -> float:
    """Compute the absolute quadrature-weighted L2 density residual."""

    difference = output_density - input_density
    return float(np.sqrt(np.dot(weights, difference * difference)))

def compute_total_energy(
    kinetic_operator: spmatrix,
    external_operator: spmatrix,
    hartree_matrix: spmatrix,
    orbitals: FloatArray,
    eigenvalues: FloatArray,
    density: FloatArray,
    epsilon_xc: FloatArray,
    potential_xc: FloatArray,
    hartree_right_hand_side: FloatArray,
    hartree_coefficients: FloatArray,
    weights: FloatArray,
    occupancy: float,
    nuclear_repulsion: float,
) -> EnergyComponents:
    """Evaluate the converged discrete KS-LDA energy decomposition."""

    kinetic = occupancy * float(np.trace(orbitals.T @ (kinetic_operator @ orbitals)))
    external = occupancy * float(np.trace(orbitals.T @ (external_operator @ orbitals)))
    hartree = float(np.real(np.dot(hartree_coefficients, hartree_right_hand_side)) / (8.0 * np.pi))
    hartree_from_orbitals = 0.5 * occupancy * float(np.trace(orbitals.T @ (hartree_matrix @ orbitals)))
    exchange_correlation = float(np.dot(weights, density * epsilon_xc))
    total = kinetic + external + hartree + exchange_correlation + nuclear_repulsion
    potential_integral = float(np.dot(weights, density * potential_xc))
    eigenvalue_identity = (
        occupancy * float(np.sum(eigenvalues)) - hartree + exchange_correlation - potential_integral + nuclear_repulsion
    )
    return EnergyComponents(
        kinetic=kinetic,
        external=external,
        hartree=hartree,
        hartree_from_orbitals=hartree_from_orbitals,
        hartree_consistency_error=abs(hartree - hartree_from_orbitals),
        exchange_correlation=exchange_correlation,
        nuclear_repulsion=nuclear_repulsion,
        total=total,
        eigenvalue_identity=eigenvalue_identity,
        identity_error=abs(total - eigenvalue_identity),
    )

def pz81_lda(density: FloatArray, *, map_element_blocks) -> tuple[FloatArray, FloatArray]:
    """Evaluate the spin-unpolarized PZ81 LDA energy and potential."""

    epsilon_xc = np.zeros_like(density)
    potential_xc = np.zeros_like(density)

    def compute_block(first: int, stop: int) -> None:
        rho_block = density[first:stop]
        positive = rho_block > 0.0
        rho = rho_block[positive]
        exchange_scale = (3.0 / np.pi) ** (1.0 / 3.0)
        rho_third = np.cbrt(rho)
        epsilon_exchange = -0.75 * exchange_scale * rho_third
        potential_exchange = -exchange_scale * rho_third
        radius = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho_third
        epsilon_correlation = np.zeros_like(radius)
        potential_correlation = np.zeros_like(radius)
        high_density = radius < 1.0
        high_radius = radius[high_density]
        high_log = np.log(high_radius)
        epsilon_correlation[high_density] = (
            0.0311 * high_log - 0.048 + 0.0020 * high_radius * high_log - 0.0116 * high_radius
        )
        potential_correlation[high_density] = (
            epsilon_correlation[high_density]
            - (0.0311 + 0.0020 * high_radius * (high_log + 1.0) - 0.0116 * high_radius) / 3.0
        )
        low_density = ~high_density
        low_radius = radius[low_density]
        square_root = np.sqrt(low_radius)
        denominator = 1.0 + 1.0529 * square_root + 0.3334 * low_radius
        epsilon_correlation[low_density] = -0.1423 / denominator
        potential_correlation[low_density] = (
            -0.1423 * (1.0 + (7.0 / 6.0) * 1.0529 * square_root + (4.0 / 3.0) * 0.3334 * low_radius) / denominator**2
        )
        epsilon = epsilon_xc[first:stop]
        potential = potential_xc[first:stop]
        epsilon[positive] = epsilon_exchange + epsilon_correlation
        potential[positive] = potential_exchange + potential_correlation

    for _ in map_element_blocks(compute_block, density.size, 1 << 17):
        pass
    return epsilon_xc, potential_xc

def compute_density(cache, coefficients: FloatArray, occupancies: FloatArray, *, map_element_blocks) -> FloatArray:
    """Evaluate the orbital density one active cell at a time."""

    occupancy = np.asarray(occupancies, dtype=np.float64).reshape(-1)
    density = np.zeros(cache.total_points)

    def compute_block(first: int, stop: int) -> None:
        basis_x = cache.basis_x[first:stop]
        basis_y = cache.basis_y[first:stop]
        basis_z = cache.basis_z[first:stop]
        dofs = cache.dofs[first:stop]
        axis_basis_count = basis_x.shape[2]
        local_coefficients = coefficients[dofs]
        coefficient_tensors = local_coefficients.reshape(
            stop - first, axis_basis_count, axis_basis_count, axis_basis_count, occupancy.size
        ).transpose(0, 3, 2, 1, 4)
        transformed_x = np.einsum("nxi,nijko->nxjko", basis_x, coefficient_tensors, optimize=True)
        transformed_xy = np.einsum("nyj,nxjko->nxyko", basis_y, transformed_x, optimize=True)
        orbital_values = np.einsum("nzk,nxyko->nxyzo", basis_z, transformed_xy, optimize=True)
        np.square(orbital_values, out=orbital_values)
        local_density = np.einsum("nxyzo,o->nxyz", orbital_values, occupancy, optimize=True)
        points_per_element = cache.quadrature_order**3
        first_point = first * points_per_element
        stop_point = stop * points_per_element
        density[first_point:stop_point] = local_density.transpose(0, 3, 2, 1).reshape(-1)

    for _ in map_element_blocks(compute_block, len(cache.elements), 16):
        pass
    return density

def density_matrix_energy(
    static_energy: float, density: FloatArray, hartree_energy: float, weights: FloatArray,
    nuclear_repulsion: float, *, map_element_blocks
) -> float:
    """Evaluate the discrete KS-LDA energy of one density matrix."""

    exchange_correlation = _exchange_correlation_energy(density, weights, map_element_blocks=map_element_blocks)
    total = static_energy + hartree_energy + exchange_correlation + nuclear_repulsion
    if not np.isfinite(total):
        raise FloatingPointError("the density-matrix energy is not finite")
    return float(total)

def _exchange_correlation_energy(density: FloatArray, weights: FloatArray, *, map_element_blocks) -> float:
    def compute_block(first: int, stop: int) -> float:
        rho_block = density[first:stop]
        positive = rho_block > 0.0
        rho = rho_block[positive]
        weighted_density = weights[first:stop][positive] * rho
        exchange_scale = (3.0 / np.pi) ** (1.0 / 3.0)
        rho_third = np.cbrt(rho)
        epsilon = -0.75 * exchange_scale * rho_third
        radius = (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) / rho_third
        high = radius < 1.0
        high_radius = radius[high]
        high_log = np.log(high_radius)
        epsilon[high] += 0.0311 * high_log - 0.048 + 0.0020 * high_radius * high_log - 0.0116 * high_radius
        low = ~high
        low_radius = radius[low]
        epsilon[low] -= 0.1423 / (1.0 + 1.0529 * np.sqrt(low_radius) + 0.3334 * low_radius)
        return float(np.dot(weighted_density, epsilon))

    return float(sum(map_element_blocks(compute_block, density.size, 1 << 17)))
