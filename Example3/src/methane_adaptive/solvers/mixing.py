from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from methane_adaptive.configuration import MethaneConfig
from methane_adaptive.physics.functionals import density_matrix_energy, density_residual

FloatArray = NDArray[np.float64]

class HartreeEndpoint(Protocol):
    """Describe the Hartree data required by the ODA line search."""

    coefficients: FloatArray
    right_hand_side: FloatArray
    energy: float
    linear_iterations: int

@dataclass
class PulayHistory:
    """Store the fixed-depth circular Pulay-DIIS history."""

    densities: FloatArray
    residuals: FloatArray
    static_energies: FloatArray
    static_residuals: FloatArray
    count: int
    next_index: int

@dataclass(frozen=True)
class PulayResult:
    """Store one accepted Pulay-DIIS density update."""

    density: FloatArray
    static_energy: float
    history: PulayHistory
    method: str
    history_depth: int
    kkt_reciprocal_condition: float
    coefficient_l1_norm: float
    positivity_damping: float
    step_limited: bool
    restarted: bool

@dataclass(frozen=True)
class OdaResult:
    """Store one optimal-damping density update."""

    step: float
    density: FloatArray
    static_energy: float
    hartree: HartreeEndpoint
    total_energy: float
    predicted_energy: float
    backtracking_count: int
    trial_iterations: int
    used_polishing_step: bool

def pulay_mix(
    density: FloatArray,
    output_density: FloatArray,
    density_static_energy: float,
    output_static_energy: float,
    weights: FloatArray,
    electron_count: float,
    history: PulayHistory | None,
    config: MethaneConfig,
) -> PulayResult:
    "Apply the weighted Pulay-DIIS update."

    density, density_scale = _normalize_density(density, weights, electron_count)
    density_static_energy *= density_scale
    output_density, output_scale = _normalize_density(output_density, weights, electron_count)
    output_static_energy *= output_scale
    residual = output_density - density
    static_residual = output_static_energy - density_static_energy
    if history is None:
        history = _initialize_history(density.size, config.diis_history_depth)
    _append_history(history, density, residual, density_static_energy, static_residual)
    linear_density, linear_scale = _normalize_density(density + config.diis_beta * residual, weights, electron_count)
    linear_static_energy = linear_scale * (density_static_energy + config.diis_beta * static_residual)
    mixed_density = linear_density
    mixed_static_energy = linear_static_energy
    method = "linear_warmup"
    kkt_reciprocal_condition = 1.0
    coefficient_l1_norm = 1.0
    positivity_damping = 1.0
    step_limited = False
    restarted = False
    if history.count >= 2:
        indices = _ordered_history_indices(history)
        densities = history.densities[:, indices]
        residuals = history.residuals[:, indices]
        static_energies = history.static_energies[indices]
        static_residuals = history.static_residuals[indices]
        weighted_residuals = np.sqrt(weights)[:, None] * residuals
        gram = weighted_residuals.T @ weighted_residuals
        gram_scale = max(float(np.max(np.abs(gram))), np.finfo(np.float64).eps)
        scaled_gram = gram / gram_scale
        regularization = config.diis_relative_regularization * max(
            float(np.trace(scaled_gram)) / history.count, np.finfo(np.float64).eps
        )
        kkt = np.block(
            [
                [scaled_gram + regularization * np.eye(history.count), np.ones((history.count, 1))],
                [np.ones((1, history.count)), np.zeros((1, 1))],
            ]
        )
        reciprocal_condition = 1.0 / np.linalg.cond(kkt, p=1)
        kkt_reciprocal_condition = float(reciprocal_condition)
        fallback = reciprocal_condition < config.diis_minimum_kkt_rcond
        if not fallback:
            right_hand_side = np.zeros(history.count + 1)
            right_hand_side[-1] = 1.0
            coefficients = np.linalg.solve(kkt, right_hand_side)[:-1]
            coefficient_l1_norm = float(np.linalg.norm(coefficients, ord=1))
            fallback = (
                not np.all(np.isfinite(coefficients))
                or abs(float(np.sum(coefficients)) - 1.0) > 1.0e-10
                or coefficient_l1_norm > config.diis_maximum_coefficient_l1
            )
        if not fallback:
            damped_outputs = densities + config.diis_beta * residuals
            damped_static = static_energies + config.diis_beta * static_residuals
            candidate = damped_outputs @ coefficients
            candidate_static_energy = float(damped_static @ coefficients)
            candidate, positivity_damping, valid = _enforce_nonnegative(
                linear_density, candidate, config.diis_minimum_positivity_damping
            )
            fallback = not valid
        if not fallback:
            candidate_static_energy = linear_static_energy + positivity_damping * (
                candidate_static_energy - linear_static_energy
            )
            candidate, candidate_scale = _normalize_density(candidate, weights, electron_count)
            candidate_static_energy *= candidate_scale
            linear_step_norm = _weighted_norm(linear_density - density, weights)
            candidate_step = candidate - density
            candidate_step_norm = _weighted_norm(candidate_step, weights)
            step_limit = config.diis_maximum_step_ratio * max(
                linear_step_norm, np.finfo(np.float64).eps * _weighted_norm(density, weights)
            )
            if candidate_step_norm > step_limit:
                fraction = step_limit / candidate_step_norm
                candidate = density + fraction * candidate_step
                candidate_static_energy = density_static_energy + fraction * (
                    candidate_static_energy - density_static_energy
                )
                candidate, candidate_scale = _normalize_density(candidate, weights, electron_count)
                candidate_static_energy *= candidate_scale
                step_limited = True
            mixed_density = candidate
            mixed_static_energy = candidate_static_energy
            method = "pulay_diis"
        else:
            _restart_history(history, density, residual, density_static_energy, static_residual)
            restarted = True
            method = "linear_restart"
    electron_error = abs(float(np.dot(weights, mixed_density)) - electron_count)
    if (
        not np.all(np.isfinite(mixed_density))
        or np.any(mixed_density < 0.0)
        or not np.isfinite(mixed_static_energy)
        or electron_error > config.diis_electron_count_tolerance
    ):
        raise FloatingPointError("the Pulay-DIIS update is not admissible")
    return PulayResult(
        density=mixed_density,
        static_energy=float(mixed_static_energy),
        history=history,
        method=method,
        history_depth=history.count,
        kkt_reciprocal_condition=kkt_reciprocal_condition,
        coefficient_l1_norm=coefficient_l1_norm,
        positivity_damping=positivity_damping,
        step_limited=step_limited,
        restarted=restarted,
    )

def optimal_damping_step(
    current_density: FloatArray,
    output_density: FloatArray,
    current_static_energy: float,
    output_static_energy: float,
    current_hartree: HartreeEndpoint,
    output_hartree: HartreeEndpoint,
    current_total: float,
    output_total: float,
    weights: FloatArray,
    solve_hartree: Callable[[FloatArray], HartreeEndpoint],
    config: MethaneConfig,
) -> OdaResult:
    """Select the zero-temperature optimal-damping step."""

    predicted_cache = {0.0: current_total, 1.0: output_total}

    def predicted_total(step: float) -> float:
        step = float(step)
        retained = predicted_cache.get(step)
        if retained is not None:
            return retained
        density = (1.0 - step) * current_density + step * output_density
        static_energy = (1.0 - step) * current_static_energy + step * output_static_energy
        hartree_energy = _interpolate_hartree_energy(step, current_hartree, output_hartree)
        total = density_matrix_energy(static_energy, density, hartree_energy, weights, config.nuclear_repulsion)
        predicted_cache[step] = total
        return total

    minimizer = minimize_scalar(
        predicted_total, bounds=(0.0, 1.0), method="bounded", options={"xatol": config.oda_line_search_tolerance}
    )
    candidate_steps = np.array([0.0, float(minimizer.x), 1.0])
    candidate_energies = np.array([current_total, float(minimizer.fun), predicted_total(1.0)])
    selected_step = float(candidate_steps[int(np.argmin(candidate_energies))])
    absolute_residual = density_residual(output_density, current_density, weights)
    used_polishing = False
    if absolute_residual <= config.oda_forced_polishing_residual_threshold:
        selected_step = config.oda_forced_polishing_step
        used_polishing = True
    elif selected_step <= config.oda_minimum_step:
        if absolute_residual <= config.oda_polishing_residual_threshold:
            selected_step = config.oda_polishing_step
            used_polishing = True
        else:
            selected_step = 1.0
    trial_iterations = 0
    for backtracking_count in range(config.oda_max_backtracking_steps + 1):
        step = selected_step / 2.0**backtracking_count
        density = (1.0 - step) * current_density + step * output_density
        electron_error = abs(float(np.dot(weights, density)) - config.electron_count)
        if np.any(density < 0.0) or electron_error > config.oda_electron_count_tolerance:
            raise FloatingPointError("the ODA trial violates density admissibility")
        static_energy = (1.0 - step) * current_static_energy + step * output_static_energy
        predicted_energy = predicted_total(step)
        if step == 1.0:
            hartree = output_hartree
            total_energy = output_total
        else:
            hartree = solve_hartree(density)
            trial_iterations += hartree.linear_iterations
            total_energy = density_matrix_energy(
                static_energy, density, hartree.energy, weights, config.nuclear_repulsion
            )
        if total_energy <= current_total + config.oda_energy_increase_tolerance:
            return OdaResult(
                step=step,
                density=density,
                static_energy=float(static_energy),
                hartree=hartree,
                total_energy=total_energy,
                predicted_energy=predicted_energy,
                backtracking_count=backtracking_count,
                trial_iterations=trial_iterations,
                used_polishing_step=used_polishing,
            )
    raise RuntimeError("ODA backtracking found no energy decrease")

def _initialize_history(vector_length: int, history_depth: int) -> PulayHistory:
    return PulayHistory(
        densities=np.zeros((vector_length, history_depth)),
        residuals=np.zeros((vector_length, history_depth)),
        static_energies=np.zeros(history_depth),
        static_residuals=np.zeros(history_depth),
        count=0,
        next_index=0,
    )

def _append_history(
    history: PulayHistory, density: FloatArray, residual: FloatArray, static_energy: float, static_residual: float
) -> None:
    column = history.next_index
    history.densities[:, column] = density
    history.residuals[:, column] = residual
    history.static_energies[column] = static_energy
    history.static_residuals[column] = static_residual
    history.count = min(history.count + 1, history.densities.shape[1])
    history.next_index = (column + 1) % history.densities.shape[1]

def _ordered_history_indices(history: PulayHistory) -> NDArray[np.int64]:
    depth = history.densities.shape[1]
    if history.count < depth:
        return np.arange(history.count, dtype=np.int64)
    return np.concatenate(
        (np.arange(history.next_index, depth, dtype=np.int64), np.arange(history.next_index, dtype=np.int64))
    )

def _restart_history(
    history: PulayHistory, density: FloatArray, residual: FloatArray, static_energy: float, static_residual: float
) -> None:
    history.densities.fill(0.0)
    history.residuals.fill(0.0)
    history.static_energies.fill(0.0)
    history.static_residuals.fill(0.0)
    history.count = 0
    history.next_index = 0
    _append_history(history, density, residual, static_energy, static_residual)

def _normalize_density(density: FloatArray, weights: FloatArray, electron_count: float) -> tuple[FloatArray, float]:
    current_count = float(np.dot(weights, density))
    if not np.isfinite(current_count) or current_count <= 0.0:
        raise FloatingPointError("a density must have positive finite electron mass")
    scale = electron_count / current_count
    return np.real(density) * scale, scale

def _enforce_nonnegative(
    linear_density: FloatArray, candidate: FloatArray, minimum_damping: float
) -> tuple[FloatArray, float, bool]:
    if not np.all(np.isfinite(candidate)):
        return linear_density, 0.0, False
    if np.all(candidate >= 0.0):
        return candidate, 1.0, True
    direction = candidate - linear_density
    negative_direction = direction < 0.0
    maximum_damping = float(np.min(linear_density[negative_direction] / (-direction[negative_direction])))
    damping = min(1.0, 0.99 * maximum_damping)
    if not np.isfinite(damping) or damping < minimum_damping:
        return linear_density, damping, False
    return np.maximum(linear_density + damping * direction, 0.0), damping, True

def _weighted_norm(vector: FloatArray, weights: FloatArray) -> float:
    return float(np.sqrt(np.dot(weights, np.abs(vector) ** 2)))

def _interpolate_hartree_energy(step: float, current: HartreeEndpoint, output: HartreeEndpoint) -> float:
    coefficients = (1.0 - step) * current.coefficients + step * output.coefficients
    right_hand_side = (1.0 - step) * current.right_hand_side + step * output.right_hand_side
    return float(np.real(np.dot(coefficients, right_hand_side)) / (8.0 * np.pi))
