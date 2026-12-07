"""Plot five methods against free degrees of freedom and cumulative time."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np

METHODS = (
    ("IGA", "iga.json", "#DF7A5E", "o"),
    ("DG-IGA", "fixed_dg.json", "#3C405B", "s"),
    ("MR-IGA", "ieti.json", "#82B29A", "^"),
    ("THB-IGA", "thb.json", "#F2CC8E", "d"),
    ("ADG-IGA", "adg.json", "#219EBC", "v"),
)
ERROR_LABEL = r"$\|u_1-u_1^{\mathrm{DG}}\|_{\widetilde{H}^{1}}$"

def read_comparison(data, degree):
    """Read each method's completed levels and broken H1 errors."""
    folder = data / ("methods/p4/comparison" if degree == 4 else "methods/comparison")
    series = {}
    for method, filename, _, _ in METHODS:
        document = json.loads((folder / filename).read_text(encoding="utf-8"))
        rows = sorted((row for row in document["records"] if row["degree"] == degree), key=lambda row: row["level"])
        times = np.array([row["T_s"] if "T_s" in row else row["compute_seconds"] for row in rows])
        if method in ("IGA", "DG-IGA"):
            times = np.cumsum(times)
        series[method] = {
            "dofs": [row["dofs"] for row in rows],
            "cumulative_time": times,
            "error": [np.hypot(row["l2_error"], row["gradient_error"]) for row in rows],
        }
    return series

def plot_comparison(series, coordinate, label):
    """Draw the completed levels on logarithmic axes."""
    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    for method, _, color, marker in METHODS:
        points = series[method]
        axis.loglog(
            points[coordinate], points["error"], color=color, marker=marker,
            linestyle="-", markersize=6, label=method,
        )
    axis.set_xlabel(label, labelpad=7)
    axis.set_ylabel(ERROR_LABEL, labelpad=7)
    axis.margins(x=0.055, y=0.12)
    for coordinate_axis in (axis.xaxis, axis.yaxis):
        coordinate_axis.set_major_locator(LogLocator())
        coordinate_axis.set_major_formatter(LogFormatterMathtext())
    axis.minorticks_off()
    axis.grid(False, which="both")
    axis.tick_params(direction="out", width=1.0, length=4, top=False, right=False)
    axis.legend(loc="lower left", borderaxespad=0.5, handlelength=2.9, handletextpad=0.6, labelspacing=0.25)
    figure.subplots_adjust(left=0.17, bottom=0.20, right=0.97, top=0.96)
    figure.canvas.draw()
    return figure
