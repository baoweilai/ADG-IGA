"""Plot first-eigenvalue errors against cumulative numerical time."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator
import numpy as np

from Example1.plotting.eigenvalue import EXCLUDED_PLOT_POINTS

COLORS = ("#DF7A5E", "#3C405B", "#82B29A", "#F2CC8E", "#219EBC")
MARKERS = ("o", "s", "^", "d", "v")
ERROR_LABEL = r"$|\lambda_1-\lambda_1^{\mathrm{DG}}|$"

def read_points(rows):
    """Select the degree sequences and cumulative times."""
    return [
        {
            "p": int(row["degree"]),
            "level": int(row["level"]),
            "dofs": int(row["dofs"]),
            "error": float(row["energy_error"]),
            "time_s": float(row["time_cumulative_s"]),
            "is_reference": row["is_reference"] == "True",
        }
        for row in rows
    ]


def plot_work_precision(records):
    """Draw the same saved levels as the eigenvalue convergence panel."""
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.8,
            "lines.markersize": 8,
            "lines.markeredgewidth": 1.3,
            "lines.markerfacecolor": "white",
            "legend.fontsize": 10,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    for degree, color, marker in zip(range(1, 6), COLORS, MARKERS):
        rows = sorted(
            (
                row
                for row in records
                if row["p"] == degree
                and not row["is_reference"]
                and row["error"] > 0
                and (row["p"], row["level"]) not in EXCLUDED_PLOT_POINTS
            ),
            key=lambda row: row["level"],
        )
        times = np.array([row["time_s"] for row in rows])
        errors = np.array([row["error"] for row in rows])
        axis.loglog(times, errors, color=color, marker=marker, label=rf"$p={degree}$")
    axis.set_xlabel("Cumulative time (s)", labelpad=7)
    axis.set_ylabel(ERROR_LABEL, labelpad=7)
    axis.set_xlim(0.8, 3000)
    axis.set_ylim(5e-12, 1.2)
    axis.xaxis.set_major_locator(LogLocator())
    axis.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-10, 1, 2)))
    axis.xaxis.set_major_formatter(LogFormatterMathtext())
    axis.yaxis.set_major_formatter(LogFormatterMathtext())
    axis.minorticks_off()
    axis.grid(False, which="both")
    axis.tick_params(direction="out", width=1.0, length=4)
    axis.legend(loc="lower left", borderaxespad=0.5, handlelength=2.7, labelspacing=0.25)
    figure.subplots_adjust(left=0.17, bottom=0.22, right=0.97, top=0.96)
    figure.canvas.draw()
    return figure
