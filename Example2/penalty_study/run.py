"""Run independent LiH penalty and KS-preconditioner experiments through level ten."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np

from conditions import estimate_condition, retained_metric
from lih_adaptive.configuration import build_lih_config
from lih_adaptive.persistence.storage import OutputDirectoryLock
from lih_adaptive.runtime.parallel import sparse_blas_threads
from lih_adaptive.solvers.eigensolver import generalized_lobpcg, orthonormalize_orbitals
from lih_adaptive.solvers.scf import OccupiedState, formal_scf_kernels, solve_occupied_state
from lih_adaptive.workflows.adaptive import run_calculation

def write_json(path, values):
    """Commit one complete numerical record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def read_settings():
    """Read the experiment and its existing molecular settings."""
    return (
        json.loads((ROOT / "study.json").read_text(encoding="utf-8")),
        json.loads((PROJECT / "study.json").read_text(encoding="utf-8")),
    )

def task_settings(index, settings, molecule):
    "Set the penalty prefactor and adaptive endpoint."
    method = settings["methods"][index % len(settings["methods"])]
    penalty = settings["penalty_constants"][index // len(settings["methods"])]
    config = build_lih_config(
        molecule["bond_bohr"],
        half_extent=molecule["half_extent"],
        root_elements_per_axis=molecule["root_elements_per_axis"],
        degree=settings["degree"],
        ks_marking_theta=settings["theta"],
        hartree_marking_theta=settings["theta"],
    )
    config = replace(
        config,
        penalty_constant=float(penalty),
        maximum_adaptive_iterations=settings["adaptive_iterations"],
        reported_adaptive_iterations=settings["adaptive_iterations"],
    )
    return penalty, method, config

def unpreconditioned_solve(hamiltonian, static, initial, config):
    """Solve the same occupied eigenproblem with no KS residual preconditioner."""
    free = static.free_dofs
    operator = hamiltonian[free][:, free].tocsc()
    with sparse_blas_threads():
        solved = generalized_lobpcg(
            operator,
            static.free_mass,
            initial[free],
            config.occupied_orbitals,
            None,
            config.eigensolver_tolerance,
            config.eigensolver_max_iterations,
        )
    orbitals = np.zeros((static.total_dofs, config.occupied_orbitals))
    orbitals[free] = solved.eigenvectors
    orbitals = orthonormalize_orbitals(orbitals, static.mass, free)
    return OccupiedState(orbitals, solved.eigenvalues, solved.iterations, config.preconditioner_shift)

class OccupiedSolve:
    """Select the KS branch and retain its actual first-SCF metric on each grid."""

    def __init__(self, method):
        self.method = method
        self.metric = None
        self.calls = 0

    def __call__(self, hamiltonian, static, initial, config, cache):
        self.calls += 1
        if self.method == "ti_sgs":
            result = solve_occupied_state(hamiltonian, static, initial, config, cache)
            if self.calls == 1:
                free = static.free_dofs
                self.metric = retained_metric(
                    hamiltonian[free][:, free], static.free_mass, static.trace_flags[free], cache, config
                )
        else:
            result = unpreconditioned_solve(hamiltonian, static, initial, config)
        self.shift = result.shift
        return result

class Experiment:
    """Record one independent SCF trajectory and its converged-system conditions."""

    def __init__(self, directory, method, settings, reference):
        self.directory = directory
        self.method = method
        self.settings = settings
        self.reference = reference
        self.points = []

    def kernels(self, output, iteration, config):
        self.solver = OccupiedSolve(self.method)
        return replace(formal_scf_kernels(), solve_occupied=self.solver)

    def system(self, output, iteration, static, solution, config):
        free = static.free_dofs
        with sparse_blas_threads():
            self.condition = estimate_condition(
                solution.hamiltonian[free][:, free],
                static.free_mass,
                self.solver.shift,
                self.solver.metric,
                self.settings["condition_tolerance"],
                self.settings["condition_max_iterations"],
            )
        self.solver.metric = None

    def accepted(self, output, result, config):
        row = result.history[-1]
        point = {
            "KS_dofs": int(row["ks_total_dofs"]),
            "energy_error_Ha": abs(float(row["total_energy"]) - self.reference["total_energy_Ha"]),
            **self.condition,
        }
        self.points.append(point)
        write_json(self.directory / "points.json", self.points)

def main():
    """Compute one penalty and preconditioner combination."""
    settings, molecule = read_settings()
    count = len(settings["methods"]) * len(settings["penalty_constants"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, choices=range(count), required=True)
    arguments = parser.parse_args()
    reference = json.loads((ROOT / "reference.json").read_text(encoding="utf-8"))
    penalty, method, config = task_settings(arguments.index, settings, molecule)
    directory = ROOT.parent / "result" / "penalty" / f"c{penalty}" / method
    experiment = Experiment(directory, method, settings, reference)
    with OutputDirectoryLock(directory):
        run_calculation(
            directory,
            config,
            kernel_factory=experiment.kernels,
            system_observer=experiment.system,
            iteration_observer=experiment.accepted,
        )

if __name__ == "__main__":
    main()
