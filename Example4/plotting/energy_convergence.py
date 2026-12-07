"""Plot benzene energy errors and nominal convergence orders."""

import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT.parent))

from Example3.plotting.common.style import apply_style
from Example3.plotting.convergence.plots import plot_energy_error
from iga_common.plotting import FinalOutput

DATA = PROJECT / "result" / "energy_convergence.json"
OUTPUT = PROJECT / "figures" / "energy_convergence.pdf"
SPEC = json.loads((PROJECT / "study.json").read_text(encoding="utf-8"))

def main(source=DATA, destination=OUTPUT):
    """Plot the absolute energy error."""
    data = json.loads(source.read_text(encoding="utf-8"))
    reference = float(data["reference"]["total_energy_Ha"])
    rows = []
    for degree in SPEC["degrees"]:
        key = str(degree)
        last_level = SPEC["energy_plot_iterations"][key]
        rows.extend(
            {"p": degree, "Q": level, "DOF_KS": dofs, "energy_error": abs(float(energy) - reference)}
            for level, dofs, energy in data["degrees"][key]["rows"]
            if level <= last_level
        )
    apply_style()
    output = FinalOutput(destination.parent, {"energy_convergence.pdf": destination.name})
    plot_energy_error(rows, output, extra_dof_tick=5e4, long_legend=False)

if __name__ == "__main__":
    main()
