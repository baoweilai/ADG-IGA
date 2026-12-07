"""Run the benzene polynomial-degree convergence study."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / "Example3" / "src")]

from Example4.configuration import SPEC, build_config
from Example4.kernels import kernel_factory
from iga_common.results import read_history
from iga_common.study import run_degrees

RESULTS = ROOT / "result"
DEGREES = tuple(SPEC["degrees"])
ROOTS = {p: RESULTS / f"p{p}" for p in DEGREES}

def run_case(degree):
    """Compute one degree with the stable occupied eigensolver."""
    from methane_adaptive.persistence.storage import FieldRecorder, OutputDirectoryLock
    from methane_adaptive.workflows.adaptive import run_calculation

    config = build_config(degree)
    output = ROOTS[degree]
    levels = (SPEC["reference_iterations"],) if degree == SPEC["reference_degree"] else ()
    recorder = FieldRecorder(levels)
    with OutputDirectoryLock(output):
        run_calculation(
            output, config,
            iteration_observer=recorder.save_fields,
            kernel_factory=kernel_factory,
        )

def energy_results():
    """Save the energy sequences used by the benzene convergence plot."""
    histories = {degree: read_history(folder / "adaptive_history.csv") for degree, folder in ROOTS.items()}
    degrees = {}
    for degree, history in histories.items():
        last_level = SPEC["energy_plot_iterations"][str(degree)]
        degrees[str(degree)] = {
            "rows": [
                [int(row["iteration"]), int(row["ks_total_dofs"]), float(row["total_energy"])]
                for row in history if int(row["iteration"]) <= last_level
            ]
        }
    reference_degree, reference_level = SPEC["reference_degree"], SPEC["reference_iterations"]
    reference = next(
        row for row in histories[reference_degree]
        if int(row["iteration"]) == reference_level
    )
    document = {"degrees": degrees, "reference": {
        "p": reference_degree, "Q": reference_level, "total_energy_Ha": float(reference["total_energy"]),
    }}
    (RESULTS / "energy_convergence.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    if run_degrees(__file__, run_case, DEGREES):
        energy_results()
