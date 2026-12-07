"""Define the planar benzene geometry and SCF parameters."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from methane_adaptive.configuration import build_methane_config

PROJECT = Path(__file__).resolve().parent
SPEC = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))

def build_config(degree):
    """Reuse the molecular SCF kernel with twelve nuclei and 21 occupied states."""

    geometry = SPEC["geometry"]
    radius_x = np.sqrt(3.0) / 2.0
    directions = np.array(
        [
            [0.0, 1.0, 0.0],
            [radius_x, 0.5, 0.0],
            [radius_x, -0.5, 0.0],
            [0.0, -1.0, 0.0],
            [-radius_x, -0.5, 0.0],
            [-radius_x, 0.5, 0.0],
        ]
    )
    cc = geometry["cc_angstrom"] / geometry["bohr_angstrom"]
    ch = geometry["ch_angstrom"] / geometry["bohr_angstrom"]
    centers = np.vstack((cc * directions, (cc + ch) * directions))
    charges = np.r_[np.full(6, 6.0), np.ones(6)]
    first, second = np.triu_indices(12, 1)
    repulsion = np.sum(charges[first] * charges[second] / np.linalg.norm(centers[first] - centers[second], axis=1))
    base = build_methane_config(
        half_extent=SPEC["half_extent_bohr"],
        root_elements_per_axis=SPEC["root_elements_per_axis"],
        degree=degree,
        ks_marking_theta=SPEC["theta"],
        hartree_marking_theta=SPEC["theta"],
    )
    return replace(
        base,
        molecule=SPEC["molecule"],
        centers=centers,
        charges=charges,
        nuclear_repulsion=float(repulsion),
        electron_count=SPEC["electron_count"],
        occupied_orbitals=SPEC["occupied_orbitals"],
        occupancy=SPEC["occupancy"],
        diis_oscillation_start_iteration=1,
        maximum_adaptive_iterations=(
            SPEC["reference_iterations"] if degree == SPEC["reference_degree"] else SPEC["main_iterations"]
        ),
        reported_adaptive_iterations=SPEC["main_iterations"],
        hartree_initial_refinement_levels=SPEC["hartree_initial_refinement_levels"],
    )
