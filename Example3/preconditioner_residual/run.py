"""Measure the paper's Q12 LOBPCG residual curves from the initial mesh."""

import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT.parent), str(PROJECT / "src")]

from Example3.preconditioner_comparison.preconditioners import build_jacobi, build_paper_tb_dg
from Example3.preconditioner_comparison.run import configuration, write_csv
from Example3.preconditioner_comparison.tracked_solver import solve_block
from iga_common.study import run_degrees
from methane_adaptive.runtime.parallel import sparse_blas_threads
from methane_adaptive.solvers.preconditioner import TbdgSymbolicCache, build_ks_tbdg_preconditioner
from methane_adaptive.solvers.scf import formal_scf_kernels
from methane_adaptive.workflows.adaptive import run_calculation

class ResidualStudy:
    """Use the first SCF eigensystem at the requested adaptive level."""

    def __init__(self, output, specification):
        self.output = output
        self.specification = specification

    def kernels(self, output, iteration, config):
        kernels = formal_scf_kernels()
        if iteration == self.specification["target_iteration"]:
            return replace(kernels, solve_occupied=self.solve)
        return kernels

    def solve(self, hamiltonian, static, initial, config, preconditioner_cache):
        free = static.free_dofs
        operator = hamiltonian[free][:, free].tocsc()
        mass = static.free_mass
        initial_block = initial[free]
        flags = static.trace_flags[free]
        owners = static.patch_ids[free]
        degree_path = self.output / f"p{config.p}"
        level_path = Path("data") / f"q{self.specification['target_iteration']:02d}"
        limit = self.specification["maximum_updates"]
        tolerance = self.specification["eigensolver_tolerance"]
        with sparse_blas_threads():
            ti_inverse, info = build_ks_tbdg_preconditioner(
                operator, mass, flags, owners, config, preconditioner_cache.symbolic
            )
            methods = [(degree_path, "ti_sgs", ti_inverse)]
            if config.p == 3:
                jacobi, _ = build_jacobi(operator, mass, info.shift)
                tb_dg, _ = build_paper_tb_dg(
                    operator, mass, flags, info.shift, config, TbdgSymbolicCache(), 0.0
                )
                methods.extend((
                    (self.output, "none", None),
                    (self.output, "jacobi", jacobi.inverse_action),
                    (self.output / "tb_dg" / "p3", "tb_dg", tb_dg.inverse_action),
                ))
            curves = [
                (folder / level_path / f"residual_{method}.csv",
                 solve_block(operator, mass, initial_block, inverse, tolerance, limit, limit).curve)
                for folder, method, inverse in methods
            ]
        for path, curve in curves:
            write_csv(path, curve)
        raise SystemExit(0)

def run_case(degree):
    specification = json.loads(Path(__file__).with_name("residual.json").read_text(encoding="utf-8"))
    config = configuration({
        "degree": degree,
        "theta": specification["theta"],
        "adaptive_iterations": specification["target_iteration"],
        "full_scf_maximum_updates": specification["trajectory_maximum_updates"],
    })
    output = PROJECT / "result" / "residual"
    study = ResidualStudy(output, specification)
    run_calculation(output / f"p{degree}" / "trajectory", config, kernel_factory=study.kernels)
    raise RuntimeError(f"Q{specification['target_iteration']} was not reached")

if __name__ == "__main__":
    run_degrees(__file__, run_case, (1, 2, 3))
