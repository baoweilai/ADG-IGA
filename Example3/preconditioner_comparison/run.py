"""Compare four preconditioners on the same methane SCF trajectory."""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

PROJECT = Path(__file__).resolve().parent.parent
METHODS = ("none", "jacobi", "tb_dg", "ti_sgs")
sys.path[:0] = [str(PROJECT.parent), str(PROJECT / "src")]

import numpy as np

from Example3.preconditioner_comparison.conditions import absolute_condition
from Example3.preconditioner_comparison.preconditioners import DiagonalMetric, build_jacobi, build_paper_tb_dg, shifted_inverse, ti_sgs_metric
from Example3.preconditioner_comparison.tracked_solver import solve_block
from methane_adaptive.configuration import build_methane_config
from methane_adaptive.runtime.parallel import sparse_blas_threads
from methane_adaptive.solvers.eigensolver import orthonormalize_orbitals
from methane_adaptive.solvers.preconditioner import TbdgSymbolicCache, build_ks_tbdg_preconditioner
from methane_adaptive.solvers.scf import OccupiedState, formal_scf_kernels
from methane_adaptive.workflows.adaptive import run_calculation

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = ("degree", "Q", "free_dofs", "method", "condition_number",
                  "construction_plus_solve_seconds", "iteration", "maximum_internal_residual")
        columns = [key for key in fields if key in rows[0]]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

class ComparisonSolve:
    """Advance the shared SCF trajectory with TI-SGS."""

    def __init__(self, iteration, specification):
        self.iteration = iteration
        self.specification = specification
        self.solve_count = 0
        self.seconds = dict.fromkeys(METHODS, 0.0)
        self.condition_rows = []
        self.tb_symbolic = TbdgSymbolicCache()

    def __call__(self, hamiltonian, static, initial, config, preconditioner_cache):
        self.solve_count += 1
        restriction_start = perf_counter()
        free = static.free_dofs
        operator = hamiltonian[free][:, free].tocsc()
        mass = static.free_mass
        initial_block = initial[free].copy()
        flags = np.asarray(static.trace_flags[free], dtype=bool)
        owners = static.patch_ids[free]
        restriction_seconds = perf_counter() - restriction_start
        first_scf = self.solve_count == 1
        metrics = {}
        with sparse_blas_threads():
            setup_start = perf_counter()
            ti_inverse, ti_info = build_ks_tbdg_preconditioner(
                operator, mass, flags, owners, config, preconditioner_cache.symbolic
            )
            ti_setup_seconds = perf_counter() - setup_start
            common_shift = ti_info.shift
            for method in METHODS:
                if method == "ti_sgs":
                    inverse = ti_inverse
                    setup_seconds = ti_setup_seconds
                elif method == "none":
                    inverse = None
                    setup_seconds = 0.0
                    if first_scf:
                        metrics[method] = DiagonalMetric(np.ones(free.size))
                elif method == "jacobi":
                    metric, info = build_jacobi(operator, mass, common_shift)
                    inverse = metric.inverse_action
                    setup_seconds = info.setup_time
                    if first_scf:
                        metrics[method] = metric
                elif method == "tb_dg":
                    metric, info = build_paper_tb_dg(operator, mass, flags, common_shift, config, self.tb_symbolic, 0.0)
                    inverse = metric.inverse_action
                    setup_seconds = info.setup_time
                    if first_scf:
                        metrics[method] = metric
                solved = solve_block(
                    operator,
                    mass,
                    initial_block,
                    inverse,
                    config.eigensolver_tolerance,
                    self.specification["full_scf_maximum_updates"],
                    0,
                )
                self.seconds[method] += setup_seconds + solved.elapsed_seconds
                if method == "ti_sgs":
                    retained = solved
            if first_scf:
                metrics["ti_sgs"] = ti_sgs_metric(operator, mass, flags, ti_inverse, ti_info, config)
                self.condition_rows = self.conditions(operator, mass, common_shift, metrics)
        orthonormalization_start = perf_counter()
        orbitals = np.zeros((static.total_dofs, config.occupied_orbitals))
        orbitals[free] = retained.eigenvectors
        orbitals = orthonormalize_orbitals(orbitals, static.mass, free)
        orthonormalization_seconds = perf_counter() - orthonormalization_start
        return OccupiedState(
            orbitals,
            retained.eigenvalues,
            retained.updates,
            retained.residuals,
            ti_info,
            restriction_seconds,
            ti_setup_seconds,
            retained.elapsed_seconds,
            orthonormalization_seconds,
            retained.residual_history,
            retained.converged,
        )

    def conditions(self, operator, mass, shift, metrics):
        shifted = (operator - shift * mass).tocsc()
        common_inverse = shifted_inverse(shifted)
        rows = []
        for method in METHODS:
            metric = metrics[method]
            condition, _, _, _, _ = absolute_condition(
                shifted, metric, common_inverse, self.specification["condition_tolerance"]
            )
            rows.append(
                {
                    "degree": self.specification["degree"],
                    "Q": self.iteration,
                    "free_dofs": operator.shape[0],
                    "method": method,
                    "condition_number": condition,
                }
            )
        return rows

class ComparisonStudy:
    def __init__(self, output, specification):
        self.output = output
        self.specification = specification
        self.timing_rows = []
        self.condition_rows = []

    def kernels(self, output, iteration, config):
        self.solver = ComparisonSolve(iteration, self.specification)
        return replace(formal_scf_kernels(), solve_occupied=self.solver)

    def accepted(self, output, iteration_result, config):
        rows = self.solver.condition_rows
        self.condition_rows.extend(rows)
        for row in rows:
            self.timing_rows.append({
                "degree": row["degree"],
                "Q": row["Q"],
                "free_dofs": row["free_dofs"],
                "method": row["method"],
                "construction_plus_solve_seconds": self.solver.seconds[row["method"]],
            })

    def save(self):
        write_csv(self.output / "data" / "condition.csv", self.condition_rows)
        write_csv(self.output / "data" / "full_scf_timing.csv", self.timing_rows)

def configuration(specification):
    paper = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))
    config = build_methane_config(
        bond_length=paper["bond_bohr"],
        half_extent=paper["half_extent"],
        root_elements_per_axis=paper["root_elements_per_axis"],
        ks_marking_theta=specification["theta"],
        hartree_marking_theta=specification["theta"],
        degree=specification["degree"],
    )
    return replace(
        config,
        maximum_adaptive_iterations=specification["adaptive_iterations"],
        reported_adaptive_iterations=specification["adaptive_iterations"],
        hartree_degree=config.p + paper["hartree_degree_offset"],
        hartree_initial_refinement_levels=paper["hartree_initial_refinement_levels"],
        preconditioner_eigenvalue_margin=paper["ks_preconditioner_eigenvalue_margin"],
        eigensolver_max_iterations=specification["full_scf_maximum_updates"],
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "result" / "preconditioners")
    arguments = parser.parse_args()
    specification = json.loads((Path(__file__).parent / "benchmark.json").read_text(encoding="utf-8"))
    config = configuration(specification)
    output = arguments.output
    study = ComparisonStudy(output, specification)
    run_calculation(output / "trajectory", config, kernel_factory=study.kernels, iteration_observer=study.accepted)
    study.save()

if __name__ == "__main__":
    main()
