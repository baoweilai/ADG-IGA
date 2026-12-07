"""Run the local methane trajectory and retain the first Q8 eigensystem."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "result" / "schur"
PROJECT = ROOT.parent
os.environ["METHANE_PARALLEL_WORKERS"] = "1"
os.environ["METHANE_SPARSE_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np

from methane_adaptive.configuration import build_methane_config
from methane_adaptive.persistence.matrix_data import write_matrices
from methane_adaptive.solvers.preconditioner import build_ks_tbdg_preconditioner
from methane_adaptive.solvers.scf import formal_scf_kernels
from methane_adaptive.workflows.adaptive import run_calculation

def configuration(case):
    "Build the comparison geometry and accuracy settings."

    paper = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))
    benchmark = json.loads((PROJECT / "preconditioner_comparison" / "benchmark.json").read_text(encoding="utf-8"))
    config = build_methane_config(
        bond_length=paper["bond_bohr"],
        half_extent=paper["half_extent"],
        root_elements_per_axis=paper["root_elements_per_axis"],
        ks_marking_theta=benchmark["theta"],
        hartree_marking_theta=benchmark["theta"],
        degree=case["degree"],
    )
    return replace(
        config,
        maximum_adaptive_iterations=benchmark["adaptive_iterations"],
        reported_adaptive_iterations=benchmark["adaptive_iterations"],
        hartree_degree=config.p + paper["hartree_degree_offset"],
        hartree_initial_refinement_levels=paper["hartree_initial_refinement_levels"],
        preconditioner_eigenvalue_margin=paper["ks_preconditioner_eigenvalue_margin"],
        eigensolver_max_iterations=benchmark["full_scf_maximum_updates"],
    )

def capture_system(hamiltonian, static, _initial, config, preconditioner_cache):
    """Save the native free matrix and partition at the requested SCF solve."""

    free = static.free_dofs
    operator = hamiltonian[free][:, free].tocsc()
    mass = static.free_mass
    flags = np.asarray(static.trace_flags[free], dtype=bool)
    owners = static.patch_ids[free]
    _, info = build_ks_tbdg_preconditioner(operator, mass, flags, owners, config, preconditioner_cache.symbolic)
    write_matrices(
        DATA / "matrices",
        operator,
        mass,
        flags,
        {"structural_zero_tolerance": config.structural_zero_tolerance},
    )
    record = {"shift": float(info.shift)}
    (DATA / "capture.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    raise SystemExit(0)

def main():
    """Compute Q1--Q7 and stop after capturing the first Q8 Hamiltonian."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    case = json.loads((ROOT / "case.json").read_text(encoding="utf-8"))
    config = configuration(case)
    DATA.mkdir(parents=True, exist_ok=True)

    def kernels(output, iteration, current_config):
        result = formal_scf_kernels()
        if iteration == case["adaptive_iteration"]:
            return replace(result, solve_occupied=capture_system)
        return result

    run_calculation(DATA / "trajectory", config, kernel_factory=kernels)

if __name__ == "__main__":
    main()
