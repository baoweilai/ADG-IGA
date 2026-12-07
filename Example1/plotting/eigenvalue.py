"""Plot first-eigenvalue convergence from the saved single-atom scalar data."""

import csv
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator
import numpy as np

COLORS = ("#DF7A5E", "#3C405B", "#82B29A", "#F2CC8E", "#219EBC")
MARKERS = ("o", "s", "^", "d", "x")
REFERENCE_COLORS = ("#219EBC", "#EF4143", "#9C6AA6", "#2B6CB0", "#5E9277")
EXCLUDED_PLOT_POINTS = {(5, 10)}

def read_points(path):
    """Read the eigenvalue sequences and compute reference errors."""
    with path.open(encoding="utf-8", newline="") as stream:
        points = [
            {"p": int(row["p"]), "Q": int(row["Q"]), "Ndof": int(row["Ndof"]), "lambda_1": float(row["lambda_1"])}
            for row in csv.DictReader(stream)
        ]
    points.sort(key=lambda point: (point["p"], point["Q"]))
    reference = min(points, key=lambda point: point["lambda_1"])
    for point in points:
        point["error"] = abs(point["lambda_1"] - reference["lambda_1"])
    return points, reference

def apply_style():
    """Set the project's serif typography, open markers and PDF text settings."""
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
            "mathtext.fontset": "stix",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "savefig.transparent": False,
        }
    )

def draw_reference_order(axis, dofs, errors, degree, color):
    """Offset the nominal guides and lower the quartic guide by half a decade."""
    order = Fraction(2 * degree, 3)
    x = np.geomspace(dofs[0], dofs[-1], 200)
    scaled_errors = errors * (dofs / dofs[0]) ** float(order)
    scale = 0.55 * np.min(scaled_errors) if degree == 5 else 1.8 * np.max(scaled_errors)
    if degree == 4:
        scale *= 10 ** (-0.5)
    y = scale * (x / dofs[0]) ** (-float(order))
    axis.loglog(x, y, color=color, linestyle="--", marker="none", label=rf"$\mathrm{{Slope}}=-{order}$", zorder=1)

def make_figure(points):
    """Plot the requested saved observations against the free-system dimension."""
    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    degrees = sorted({point["p"] for point in points})
    for degree, color, marker, reference_color in zip(degrees, COLORS, MARKERS, REFERENCE_COLORS):
        rows = sorted(
            (point for point in points if point["p"] == degree and point["error"] > 0), key=lambda point: point["Q"]
        )
        dofs = np.array([point["Ndof"] for point in rows])
        errors = np.array([point["error"] for point in rows])
        visible = np.array([(degree, point["Q"]) not in EXCLUDED_PLOT_POINTS for point in rows])
        plotted_dofs, plotted_errors = dofs[visible], errors[visible]
        axis.loglog(plotted_dofs, plotted_errors, color=color, marker=marker, zorder=3)
        draw_reference_order(axis, dofs, errors, degree, reference_color)
        label_offset = {4: (8, -8), 5: (-2, -18)}.get(degree, (8, 0))
        axis.annotate(
            rf"$p={degree}$",
            (plotted_dofs[-1], plotted_errors[-1]),
            xytext=label_offset,
            textcoords="offset points",
            color=color,
            va="center",
            ha="center" if degree == 5 else "left",
        )
    axis.set_xlabel("Degrees of Freedom", labelpad=8)
    axis.set_ylabel(r"$|\lambda_1-{\lambda_1}^{\mathrm{DG}}|$", labelpad=8)
    dofs = np.array([point["Ndof"] for point in points])
    span = np.log10(dofs.max() / dofs.min())
    axis.set_xlim(dofs.min() / 10 ** (0.065 * span), dofs.max() * 10 ** (0.17 * span))
    axis.margins(y=0.10)
    lower, upper = np.log10(axis.get_ylim())
    tick_step = max(1, int(np.ceil((np.floor(upper) - np.ceil(lower) + 1) / 6)))
    first_tick = int(np.ceil(lower / tick_step)) * tick_step
    last_tick = int(np.floor(upper / tick_step)) * tick_step
    axis.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6]))
    axis.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(first_tick, last_tick + 1, tick_step)))
    for coordinate in (axis.xaxis, axis.yaxis):
        coordinate.set_major_formatter(LogFormatterMathtext())
        coordinate.set_minor_locator(NullLocator())
    axis.tick_params(direction="out", width=1.0, length=4, top=False, right=False)
    axis.grid(False, which="both")
    axis.legend(
        loc="lower left", borderaxespad=0.3, handlelength=1.6, handletextpad=0.5, labelspacing=0.2, borderpad=0.1
    )
    axis.set_position([0.172, 0.233, 0.8025, 0.726])
    return figure
