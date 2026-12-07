"""Set the molecular SCF tolerances for the current mesh."""

from dataclasses import dataclass

@dataclass(frozen=True)
class ScfTargets:
    """Store the stopping targets fixed within one adaptive mesh."""

    density: float
    energy: float
    eigenvalue: float
    estimator_ratio: float

def scf_targets(config, history, strict: bool) -> ScfTargets:
    """Tighten the tolerances as the accepted KS estimate falls."""

    if strict:
        ratio = 0.0
    elif history:
        ratio = min(
            1.0,
            float(history[-1]["ks_estimator"]) / float(history[0]["ks_estimator"]),
            float(history[-1]["scf_target_estimator_ratio"]),
        )
    else:
        ratio = 1.0
    return ScfTargets(
        max(config.scf_tolerance, config.scf_coarse_density_tolerance * ratio),
        max(config.scf_energy_tolerance, config.scf_coarse_energy_tolerance * ratio**2),
        max(config.eigensolver_tolerance, config.coarse_eigensolver_tolerance * ratio**2),
        ratio,
    )
