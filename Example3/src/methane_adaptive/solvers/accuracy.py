from iga_common.molecular.accuracy import ScfTargets, scf_targets

def ks_preconditioner_shift(config, history) -> float:
    """Choose the mesh shift from the preceding accepted lowest eigenvalue."""

    if history and config.preconditioner_eigenvalue_margin is not None:
        return float(history[-1]["first_eigenvalue"]) - config.preconditioner_eigenvalue_margin
    return float(config.preconditioner_shift)
