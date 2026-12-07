"""Draw LiH total-energy errors and condition numbers for the penalty experiment."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from Example2.plotting.common.style import apply_style, decorate
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#DF7A5E", "#3C405B", "#82B29A")
MARKERS = ("s", "^", "d")
FIGURE_SIZE = (6.4, 4.0)
AXIS_POSITION = (0.16, 0.20, 0.81, 0.74)
LEGEND_FONT_SIZE = 11
LEGEND_HANDLE_LENGTH = 26 / LEGEND_FONT_SIZE

def plot(output, result):
    """Read the saved adaptive levels and export the two PDF panels."""
    settings = json.loads((ROOT / "study.json").read_text(encoding="utf-8"))
    apply_style()
    output.mkdir(parents=True, exist_ok=True)
    series = []
    for method in ("none", "ti_sgs"):
        for index, penalty in enumerate(settings["penalty_constants"]):
            directory = result / f"c{penalty}" / method
            points = json.loads((directory / "points.json").read_text(encoding="utf-8"))
            label = rf"$C_\sigma={penalty}$" + (", TI-SGS" if method == "ti_sgs" else "")
            series.append((points, COLORS[index], MARKERS[index], "-" if method == "ti_sgs" else "--", label))
    for field, ylabel, filename, legend_anchor in (
        ("energy_error_Ha", r"$|E-E^{\mathrm{DG}}|$", "energy_error.pdf", (0.0, 0.0)),
        ("condition_number", "Condition number", "condition_number.pdf", (0.18, 0.18)),
    ):
        figure, axis = plt.subplots(figsize=FIGURE_SIZE)
        axis.set_position(AXIS_POSITION)
        for points, color, marker, linestyle, label in series:
            dofs = np.array([point["KS_dofs"] for point in points])
            values = np.array([point[field] for point in points])
            axis.loglog(dofs, values, color=color, marker=marker, linestyle=linestyle, label=label)
        decorate(axis, "Degrees of Freedom", ylabel)
        axis.legend(
            loc="lower left",
            bbox_to_anchor=legend_anchor,
            fontsize=LEGEND_FONT_SIZE,
            ncol=2,
            frameon=False,
            handlelength=LEGEND_HANDLE_LENGTH,
            handletextpad=0.5,
            columnspacing=1.1,
        )
        figure.savefig(output / filename)
        plt.close(figure)

if __name__ == "__main__":
    plot(ROOT.parent / "figures", ROOT.parent / "result" / "penalty")
